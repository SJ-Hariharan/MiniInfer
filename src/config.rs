//! Model configuration read from GGUF metadata, with validation.
//!
//! MiniInfer supports dense decoders of the architectures in [`ARCHITECTURES`]. Everything else is
//! rejected with a clear error instead of being silently run with wrong assumptions.

use std::collections::HashMap;

use candle_core::quantized::gguf_file::Value;
use serde::Serialize;

use crate::error::{MiError, Result};

/// Accepted values of `general.architecture`. `qwen2` (also Qwen2.5) adds biases to Q, K and V, `qwen3` normalizes Q and
/// K per head; both order the rotary pairs differently ([`LlamaConfig::half_split_rope`]).
pub const ARCHITECTURES: [&str; 3] = ["llama", "qwen2", "qwen3"];

/// Hyper-parameters of a dense Llama-family decoder.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LlamaConfig {
    pub architecture: String,
    pub model_name: Option<String>,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub vocab_size: usize,
    /// Training context length from the file (`llama.context_length`).
    pub train_ctx: usize,
    pub rms_eps: f64,
    pub rope_theta: f32,
    pub rope_dim: usize,
    /// GGUF `general.file_type` (llama.cpp ftype enum), when present.
    pub file_type: Option<u32>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
}

impl LlamaConfig {
    /// Query heads per KV head (GQA group size).
    pub fn gqa_groups(&self) -> usize {
        self.n_head / self.n_kv_head
    }

    /// Width of the K (and V) projection output.
    pub fn kv_dim(&self) -> usize {
        self.n_kv_head * self.head_dim
    }

    /// Whether the file's Q and K rows are ordered for RoPE on the pairs `(i, i + head_dim / 2)`. llama.cpp's converter
    /// reorders `llama` files for the pairs `(2i, 2i + 1)`; for the others the loader does it.
    pub fn half_split_rope(&self) -> bool {
        self.architecture != "llama"
    }

    /// Whether the Q, K and V projections add a bias.
    pub fn qkv_bias(&self) -> bool {
        self.architecture == "qwen2"
    }

    /// Whether Q and K are normalized per head before RoPE.
    pub fn qk_norm(&self) -> bool {
        self.architecture == "qwen3"
    }

    /// Parse and validate from GGUF metadata.
    pub fn from_gguf_metadata(md: &HashMap<String, Value>) -> Result<Self> {
        let arch = get_str(md, "general.architecture")?;
        if !ARCHITECTURES.contains(&arch.as_str()) {
            return Err(MiError::Unsupported(format!(
                "architecture '{arch}' (supported: {})",
                ARCHITECTURES.join(", ")
            )));
        }
        let key = |k: &str| format!("{arch}.{k}");
        if let Some(n) = opt_u32(md, &key("expert_count"))? {
            if n > 1 {
                return Err(MiError::Unsupported(format!(
                    "mixture-of-experts {arch} ({n} experts)"
                )));
            }
        }
        if let Some(Value::String(t)) = md.get(&key("rope.scaling.type")) {
            if t != "none" {
                return Err(MiError::Unsupported(format!("RoPE scaling type '{t}'")));
            }
        }
        let n_layer = get_u32(md, &key("block_count"))? as usize;
        let n_embd = get_u32(md, &key("embedding_length"))? as usize;
        let n_head = get_u32(md, &key("attention.head_count"))? as usize;
        let n_kv_head =
            opt_u32(md, &key("attention.head_count_kv"))?.unwrap_or(n_head as u32) as usize;
        let n_ff = get_u32(md, &key("feed_forward_length"))? as usize;
        let train_ctx = get_u32(md, &key("context_length"))? as usize;
        let rms_eps = get_f32(md, &key("attention.layer_norm_rms_epsilon"))? as f64;
        let rope_theta = opt_f32(md, &key("rope.freq_base"))?.unwrap_or(10_000.0);
        // Qwen3 heads are wider than n_embd / n_head.
        let head_dim = match opt_u32(md, &key("attention.key_length"))? {
            Some(d) => d as usize,
            None if n_head > 0 && !n_embd.is_multiple_of(n_head) => {
                return Err(MiError::Config(format!(
                    "n_embd {n_embd} not divisible by n_head {n_head}"
                )));
            }
            None => n_embd.checked_div(n_head).unwrap_or(0),
        };
        if let Some(v) = opt_u32(md, &key("attention.value_length"))? {
            if v as usize != head_dim {
                return Err(MiError::Unsupported(format!(
                    "value length {v} differs from key length {head_dim}"
                )));
            }
        }
        let rope_dim = opt_u32(md, &key("rope.dimension_count"))?
            .map(|v| v as usize)
            .unwrap_or(head_dim);
        let vocab_size = match opt_u32(md, &key("vocab_size"))? {
            Some(v) => v as usize,
            None => match md.get("tokenizer.ggml.tokens") {
                Some(Value::Array(a)) => a.len(),
                _ => return Err(MiError::Config("vocab size not found in metadata".into())),
            },
        };
        let cfg = Self {
            architecture: arch,
            model_name: md
                .get("general.name")
                .and_then(|v| v.to_string().ok())
                .cloned(),
            n_layer,
            n_embd,
            n_head,
            n_kv_head,
            head_dim,
            n_ff,
            vocab_size,
            train_ctx,
            rms_eps,
            rope_theta,
            rope_dim,
            file_type: opt_u32(md, "general.file_type")?,
            bos_token_id: opt_u32(md, "tokenizer.ggml.bos_token_id")?,
            eos_token_id: opt_u32(md, "tokenizer.ggml.eos_token_id")?,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        let bad = |m: String| Err(MiError::Config(m));
        if self.n_layer == 0 || self.n_embd == 0 || self.n_head == 0 || self.n_kv_head == 0 {
            return bad(format!("zero-sized dimension in {self:?}"));
        }
        if !self.n_head.is_multiple_of(self.n_kv_head) {
            return bad(format!(
                "n_head {} not divisible by n_kv_head {}",
                self.n_head, self.n_kv_head
            ));
        }
        if self.head_dim == 0 || !self.head_dim.is_multiple_of(2) {
            return bad(format!("zero or odd head_dim {}", self.head_dim));
        }
        if self.rope_dim != self.head_dim {
            return Err(MiError::Unsupported(format!(
                "partial RoPE (rope_dim {} != head_dim {})",
                self.rope_dim, self.head_dim
            )));
        }
        Ok(())
    }
}

fn get<'a>(md: &'a HashMap<String, Value>, k: &str) -> Result<&'a Value> {
    md.get(k)
        .ok_or_else(|| MiError::Config(format!("missing GGUF metadata key '{k}'")))
}
fn get_str(md: &HashMap<String, Value>, k: &str) -> Result<String> {
    Ok(get(md, k)?.to_string()?.clone())
}
fn get_u32(md: &HashMap<String, Value>, k: &str) -> Result<u32> {
    Ok(get(md, k)?.to_u32()?)
}
fn get_f32(md: &HashMap<String, Value>, k: &str) -> Result<f32> {
    Ok(get(md, k)?.to_f32()?)
}
fn opt_u32(md: &HashMap<String, Value>, k: &str) -> Result<Option<u32>> {
    md.get(k)
        .map(|v| v.to_u32())
        .transpose()
        .map_err(Into::into)
}
fn opt_f32(md: &HashMap<String, Value>, k: &str) -> Result<Option<f32>> {
    md.get(k)
        .map(|v| v.to_f32())
        .transpose()
        .map_err(Into::into)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> HashMap<String, Value> {
        let mut m = HashMap::new();
        m.insert("general.architecture".into(), Value::String("llama".into()));
        m.insert("llama.block_count".into(), Value::U32(2));
        m.insert("llama.embedding_length".into(), Value::U32(64));
        m.insert("llama.attention.head_count".into(), Value::U32(4));
        m.insert("llama.attention.head_count_kv".into(), Value::U32(2));
        m.insert("llama.feed_forward_length".into(), Value::U32(128));
        m.insert("llama.context_length".into(), Value::U32(256));
        m.insert(
            "llama.attention.layer_norm_rms_epsilon".into(),
            Value::F32(1e-5),
        );
        m.insert("llama.vocab_size".into(), Value::U32(100));
        m
    }

    #[test]
    fn parses_valid_llama() {
        let c = LlamaConfig::from_gguf_metadata(&base()).unwrap();
        assert_eq!(c.head_dim, 16);
        assert_eq!(c.gqa_groups(), 2);
        assert_eq!(c.kv_dim(), 32);
        assert_eq!(c.rope_theta, 10_000.0);
    }

    #[test]
    fn rejects_other_arch() {
        let mut m = base();
        m.insert(
            "general.architecture".into(),
            Value::String("qwen2moe".into()),
        );
        assert!(matches!(
            LlamaConfig::from_gguf_metadata(&m),
            Err(MiError::Unsupported(_))
        ));
    }

    #[test]
    fn rejects_bad_gqa() {
        let mut m = base();
        m.insert("llama.attention.head_count_kv".into(), Value::U32(3));
        assert!(matches!(
            LlamaConfig::from_gguf_metadata(&m),
            Err(MiError::Config(_))
        ));
    }

    #[test]
    fn rejects_moe_and_rope_scaling() {
        let mut m = base();
        m.insert("llama.expert_count".into(), Value::U32(8));
        assert!(LlamaConfig::from_gguf_metadata(&m).is_err());
        let mut m = base();
        m.insert(
            "llama.rope.scaling.type".into(),
            Value::String("yarn".into()),
        );
        assert!(LlamaConfig::from_gguf_metadata(&m).is_err());
    }

    #[test]
    fn missing_key_is_clear_error() {
        let mut m = base();
        m.remove("llama.block_count");
        let e = LlamaConfig::from_gguf_metadata(&m).unwrap_err().to_string();
        assert!(e.contains("llama.block_count"), "{e}");
    }

    #[test]
    fn reads_the_keys_of_the_files_architecture() {
        let with = |arch: &str, extra: &[(&str, u32)]| {
            let mut m: HashMap<String, Value> = base()
                .into_iter()
                .map(|(k, v)| (k.replace("llama.", &format!("{arch}.")), v))
                .collect();
            m.insert("general.architecture".into(), Value::String(arch.into()));
            for (k, v) in extra {
                m.insert(format!("{arch}.attention.{k}"), Value::U32(*v));
            }
            LlamaConfig::from_gguf_metadata(&m)
        };
        let c = with("qwen2", &[]).unwrap();
        assert_eq!((c.head_dim, c.qkv_bias(), c.qk_norm()), (16, true, false));
        let c = with("qwen3", &[("key_length", 32), ("value_length", 32)]).unwrap();
        assert_eq!((c.head_dim, c.rope_dim, c.kv_dim()), (32, 32, 64));
        assert!(c.qk_norm() && c.half_split_rope() && !c.qkv_bias());
        assert!(with("qwen3", &[("key_length", 32), ("value_length", 16)]).is_err());
        assert!(with("qwen3", &[("key_length", 0)]).is_err());
        assert!(with("qwen3moe", &[]).is_err());
    }
}
