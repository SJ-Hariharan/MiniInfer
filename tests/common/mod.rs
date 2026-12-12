//! Shared test helpers.
//!
//! * [`tiny_gguf`] writes a small, deterministic, random-weight Llama GGUF so the loader, the
//!   forward pass, the caches and the session logic run on every fresh clone and in CI without
//!   downloading anything. It is not a language model: it only exercises the code.
//! * [`model_paths`] locates the real checkpoint for the `#[ignore]`d model tests. Those tests
//!   are opt-in (`cargo test -- --ignored`) and **fail** when the files are missing, instead of
//!   printing SKIP and passing.

#![allow(dead_code)]

use std::path::{Path, PathBuf};

use candle_core::quantized::gguf_file::{self, Value};
use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{Device, Tensor};

/// Reason string shared by every `#[ignore]` on a real-model test.
pub const NEEDS_MODEL: &str =
    "needs models/smollm2-360m-instruct-q8_0.gguf + tokenizer.json (scripts/fetch_model)";

/// Paths of the real checkpoint. Panics (test failure) if they are missing: a test that needs
/// the model is only run when explicitly requested, so a missing file is an error.
pub fn model_paths() -> (PathBuf, PathBuf) {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let m = std::env::var_os("MININFER_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("models").join("smollm2-360m-instruct-q8_0.gguf"));
    let t = std::env::var_os("MININFER_TOKENIZER")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("models").join("tokenizer.json"));
    assert!(
        m.exists() && t.exists(),
        "model files not found ({} / {}). Run scripts/fetch_model.sh (or \
         scripts\\fetch_model.ps1 on Windows), or set MININFER_MODEL / MININFER_TOKENIZER.",
        m.display(),
        t.display()
    );
    (m, t)
}

/// Geometry of the synthetic model: GQA with 2 query heads per KV head, two layers.
#[derive(Debug, Clone, Copy)]
pub struct TinySpec {
    pub n_layer: u32,
    pub n_embd: u32,
    pub n_head: u32,
    pub n_kv_head: u32,
    pub n_ff: u32,
    pub vocab: u32,
    pub ctx: u32,
    pub tied: bool,
    /// Write a `rope_freqs.weight` tensor with this value in every frequency slot.
    pub rope_factor: Option<f32>,
}

impl Default for TinySpec {
    fn default() -> Self {
        Self {
            n_layer: 2,
            n_embd: 64,
            n_head: 4,
            n_kv_head: 2,
            n_ff: 128,
            vocab: 96,
            ctx: 256,
            tied: false,
            rope_factor: None,
        }
    }
}

/// Deterministic uniform values in [-scale, scale) (splitmix64; no extra dependency).
fn values(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

/// Write the synthetic GGUF to `dir` (once per spec/dtype) and return its path. Matrices use
/// `dtype` (F32 for exact comparisons, Q8_0 to exercise the quantized kernels); norms are F32.
pub fn tiny_gguf(spec: TinySpec, dtype: GgmlDType) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let path = dir.join(format!(
        "tiny-llama-{}l-{}e-{}h-{}kv-{}v-{}{}{}.gguf",
        spec.n_layer,
        spec.n_embd,
        spec.n_head,
        spec.n_kv_head,
        spec.vocab,
        format!("{dtype:?}").to_lowercase(),
        if spec.tied { "-tied" } else { "" },
        spec.rope_factor
            .map(|f| format!("-ropef{f}"))
            .unwrap_or_default()
    ));
    // Write to a unique temp name and rename, so concurrently running test binaries never
    // read a half-written file.
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = path.with_extension(format!("{}-{n}.part", std::process::id()));
    if !path.exists() {
        write_tiny(&tmp, spec, dtype);
        std::fs::rename(&tmp, &path).unwrap();
    }
    path
}

fn write_tiny(path: &Path, s: TinySpec, dtype: GgmlDType) {
    let dev = Device::Cpu;
    let head_dim = s.n_embd / s.n_head;
    let kv = s.n_kv_head * head_dim;
    let mut seed = 1u64;
    let mut mat = |rows: u32, cols: u32, scale: f32, dt: GgmlDType| -> QTensor {
        seed += 1;
        let t = Tensor::from_vec(
            values((rows * cols) as usize, seed, scale),
            (rows as usize, cols as usize),
            &dev,
        )
        .unwrap();
        QTensor::quantize(&t, dt).unwrap()
    };
    let norm = |seed: u64| -> QTensor {
        let v: Vec<f32> = values(s.n_embd as usize, seed, 0.2)
            .into_iter()
            .map(|x| 1.0 + x)
            .collect();
        QTensor::quantize(
            &Tensor::from_vec(v, s.n_embd as usize, &dev).unwrap(),
            GgmlDType::F32,
        )
        .unwrap()
    };
    let w = 1.0 / (s.n_embd as f32).sqrt();
    let wf = 1.0 / (s.n_ff as f32).sqrt();
    let mut tensors: Vec<(String, QTensor)> = vec![
        (
            "token_embd.weight".into(),
            mat(s.vocab, s.n_embd, 1.0, dtype),
        ),
        ("output_norm.weight".into(), norm(1000)),
    ];
    if !s.tied {
        tensors.push((
            "output.weight".into(),
            mat(s.vocab, s.n_embd, w * 4.0, dtype),
        ));
    }
    if let Some(f) = s.rope_factor {
        let v = vec![f; (head_dim / 2) as usize];
        tensors.push((
            "rope_freqs.weight".into(),
            QTensor::quantize(
                &Tensor::from_vec(v, (head_dim / 2) as usize, &dev).unwrap(),
                GgmlDType::F32,
            )
            .unwrap(),
        ));
    }
    for i in 0..s.n_layer {
        let p = |n: &str| format!("blk.{i}.{n}.weight");
        tensors.push((p("attn_norm"), norm(2000 + i as u64)));
        // Larger Q/K scale so attention is far from uniform (tests masking and positions).
        tensors.push((p("attn_q"), mat(s.n_embd, s.n_embd, w * 3.0, dtype)));
        tensors.push((p("attn_k"), mat(kv, s.n_embd, w * 3.0, dtype)));
        tensors.push((p("attn_v"), mat(kv, s.n_embd, w, dtype)));
        tensors.push((p("attn_output"), mat(s.n_embd, s.n_embd, w, dtype)));
        tensors.push((p("ffn_norm"), norm(3000 + i as u64)));
        tensors.push((p("ffn_gate"), mat(s.n_ff, s.n_embd, w, dtype)));
        tensors.push((p("ffn_up"), mat(s.n_ff, s.n_embd, w, dtype)));
        tensors.push((p("ffn_down"), mat(s.n_embd, s.n_ff, wf, dtype)));
    }
    let md: Vec<(&str, Value)> = vec![
        ("general.architecture", Value::String("llama".into())),
        (
            "general.name",
            Value::String("mininfer-tiny-fixture".into()),
        ),
        ("llama.block_count", Value::U32(s.n_layer)),
        ("llama.embedding_length", Value::U32(s.n_embd)),
        ("llama.attention.head_count", Value::U32(s.n_head)),
        ("llama.attention.head_count_kv", Value::U32(s.n_kv_head)),
        ("llama.feed_forward_length", Value::U32(s.n_ff)),
        ("llama.context_length", Value::U32(s.ctx)),
        ("llama.rope.dimension_count", Value::U32(head_dim)),
        ("llama.rope.freq_base", Value::F32(10_000.0)),
        ("llama.attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ("llama.vocab_size", Value::U32(s.vocab)),
        ("tokenizer.ggml.bos_token_id", Value::U32(1)),
        ("tokenizer.ggml.eos_token_id", Value::U32(2)),
    ];
    let md_refs: Vec<(&str, &Value)> = md.iter().map(|(k, v)| (*k, v)).collect();
    let t_refs: Vec<(&str, &QTensor)> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let mut f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    gguf_file::write(&mut f, &md_refs, &t_refs).unwrap();
    use std::io::Write;
    f.flush().unwrap();
}

/// Max |a - b| over all elements.
pub fn max_abs(a: &Tensor, b: &Tensor) -> f32 {
    (a - b)
        .unwrap()
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .max(0)
        .unwrap()
        .to_scalar::<f32>()
        .unwrap()
}

/// A word-level `tokenizer.json` for the fixture: tokens `t0`..`t{vocab-1}`, whitespace
/// pre-tokenizer. Lets the CLI (`run`, `bench`, `perplexity`) run end to end without a
/// download. Returns its path.
pub fn tiny_tokenizer(vocab: u32) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("tiny-tokenizer-{vocab}.json"));
    let entries: Vec<String> = (0..vocab).map(|i| format!("\"t{i}\": {i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],
"normalizer":null,"pre_tokenizer":{{"type":"Whitespace"}},"post_processor":null,
"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = path.with_extension(format!("{}-{n}.part", std::process::id()));
    std::fs::write(&tmp, json).unwrap();
    std::fs::rename(&tmp, &path).unwrap();
    path
}
