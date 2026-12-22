//! How far the logits move when K/V is stored in a smaller format.
//!
//! `kv_error <model.gguf> <tokenizer.json> <text file> <prompt lengths, comma separated> [start token id]`
//!
//! For each prompt length `n`, takes windows of `n + 16` tokens from the text (with a start token id, that token replaces
//! the first one of each window, as a chat prompt or BOS would), runs `n` tokens as the prompt and the
//! rest one by one, and compares every step's logits with the same run over `f32` K/V. CSV on stdout: the median and
//! the largest over the steps of max |dlogit|, the mean KL divergence, and how often the most likely token is the same.
use candle_core::{DType, Device};
use mininfer::kv_cache::{build_cache, CacheKind, KV_INT8};
use mininfer::model::{LlamaModel, Logits};

type Res<T> = Result<T, Box<dyn std::error::Error>>;
const STEPS: usize = 16;
const WINDOWS: usize = 16;

/// Logits of the last prompt token and of each forced token.
fn run(m: &LlamaModel, tokens: &[u32], dtype: DType) -> Res<Vec<Vec<f32>>> {
    let geom = m.kv_geometry(tokens.len(), dtype);
    let mut c = build_cache(CacheKind::Kvcachex, geom, &Device::Cpu)?;
    let (prompt, forced) = tokens.split_at(tokens.len() - STEPS);
    let mut out = Vec::new();
    for chunk in std::iter::once(prompt).chain(forced.chunks(1)) {
        let logits = m.forward(chunk, &mut *c, Logits::Last)?;
        out.push(logits.ok_or("no logits")?.flatten_all()?.to_vec1()?);
    }
    Ok(out)
}

fn log_softmax(x: &[f32]) -> Vec<f64> {
    let max = x.iter().fold(f32::MIN, |m, &x| m.max(x)) as f64;
    let sum: f64 = x.iter().map(|&x| (x as f64 - max).exp()).sum();
    x.iter().map(|&x| x as f64 - max - sum.ln()).collect()
}

fn main() -> Res<()> {
    let a: Vec<String> = std::env::args().collect();
    let path = std::path::Path::new(&a[1]);
    let m = LlamaModel::load(path, &Device::Cpu)?;
    let gguf = mininfer::model::read_gguf_header(path)?;
    let tok = mininfer::tokenizer::Tokenizer::load(std::path::Path::new(&a[2]), &gguf.metadata)?;
    let ids = tok.encode(&std::fs::read_to_string(&a[3])?)?;
    println!("prompt_tokens,kv,steps,median_max_dlogit,largest_max_dlogit,mean_kl,same_top1");
    for n in a[4].split(',') {
        let n: usize = n.parse()?;
        let stride = (ids.len() - n - STEPS) / WINDOWS;
        let mut windows: Vec<Vec<u32>> = (0..WINDOWS)
            .map(|w| ids[w * stride..][..n + STEPS].to_vec())
            .collect();
        if let Some(start) = a.get(5) {
            let start = start.parse()?;
            windows.iter_mut().for_each(|w| w[0] = start);
        }
        let want: Vec<_> = windows
            .iter()
            .map(|w| run(&m, w, DType::F32))
            .collect::<Res<_>>()?;
        for (name, dtype) in [("f16", DType::F16), ("int8", KV_INT8)] {
            let (mut dl, mut kl, mut same) = (Vec::new(), 0f64, 0);
            for (w, want) in windows.iter().zip(&want) {
                for (x, y) in want.iter().zip(run(&m, w, dtype)?) {
                    dl.push(
                        x.iter()
                            .zip(&y)
                            .fold(0f32, |d, (x, y)| d.max((x - y).abs())),
                    );
                    let (p, q) = (log_softmax(x), log_softmax(&y));
                    kl += p
                        .iter()
                        .zip(&q)
                        .map(|(p, q)| p.exp() * (p - q))
                        .sum::<f64>();
                    let top = mininfer::sampling::argmax;
                    same += usize::from(top(x) == top(&y));
                }
            }
            dl.sort_by(f32::total_cmp);
            let (steps, worst) = (dl.len(), dl[dl.len() - 1]);
            println!(
                "{n},{name},{steps},{:.3},{worst:.3},{:.2e},{:.3}",
                dl[steps / 2],
                kl / steps as f64,
                same as f64 / steps as f64
            );
        }
    }
    Ok(())
}
