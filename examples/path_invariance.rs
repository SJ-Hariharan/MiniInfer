//! Probe: are the logits of a position bit-identical however its K/V got there?
//!
//! `path_invariance <model.gguf> <tokenizer.json> <text file> [n_tokens]`. Every path is compared
//! with a cold run in one chunk size, at every position, as f32 bit patterns.
use std::time::Instant;

use candle_core::{DType, Device};
use mininfer::kv_cache::{build_cache, CacheKind, KvCache};
use mininfer::kvx_adapter::KvxPool;
use mininfer::model::{read_gguf_header, LlamaModel, Logits};
use mininfer::tokenizer::Tokenizer;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// Logits of positions `cache.len()..toks.len()`, fed in chunks of `chunk`.
fn feed(m: &LlamaModel, c: &mut dyn KvCache, toks: &[u32], chunk: usize) -> Res<Vec<Vec<f32>>> {
    let mut out = Vec::new();
    while c.len() < toks.len() {
        let a = c.len();
        let b = (a + chunk).min(toks.len());
        let l = m.forward(&toks[a..b], c, Logits::All)?.ok_or("no logits")?;
        out.extend(l.to_vec2::<f32>()?);
    }
    Ok(out)
}

fn report(name: &str, reference: &[Vec<f32>], got: &[Vec<f32>], ms: f64) {
    let r = &reference[reference.len() - got.len()..];
    let (mut rows, mut max, mut flips) = (0, 0f32, 0);
    let arg = |v: &[f32]| (0..v.len()).fold(0, |b, i| if v[i] > v[b] { i } else { b });
    for (x, y) in r.iter().zip(got) {
        let d = x
            .iter()
            .zip(y)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        rows += usize::from(x.iter().zip(y).any(|(a, b)| a.to_bits() != b.to_bits()));
        max = max.max(d);
        flips += usize::from(arg(x) != arg(y));
    }
    let v = if rows == 0 { "EXACT " } else { "DIFFER" };
    println!("  {v} {name:<34} rows differing {rows:>4}/{:<4} max|d| {max:<10.3e} top-1 flips {flips:<3} {ms:>8.0} ms", got.len());
}

fn main() -> Res<()> {
    let a: Vec<String> = std::env::args().collect();
    let path = std::path::Path::new(&a[1]);
    let n: usize = a.get(4).map_or(Ok(300), |s| s.parse())?;
    let tok = Tokenizer::load(
        std::path::Path::new(&a[2]),
        &read_gguf_header(path)?.metadata,
    )?;
    let mut toks = tok.encode(&std::fs::read_to_string(&a[3])?)?;
    toks.truncate(n);
    let m = LlamaModel::load(path, &Device::Cpu)?;
    println!(
        "{} tokens, prefill={:?}",
        toks.len(),
        std::env::var("MININFER_KVX_PREFILL").ok()
    );
    for dt in [DType::F32, DType::F16] {
        let g = m.kv_geometry(n + 64, dt);
        println!("contiguous {dt:?} (reference: chunk 64)");
        let mut reference = Vec::new();
        for chunk in [64, n, 100, 7, 1] {
            let mut c = build_cache(CacheKind::Contiguous, g, &Device::Cpu)?;
            let t = Instant::now();
            let got = feed(&m, &mut *c, &toks, chunk)?;
            let ms = t.elapsed().as_secs_f64() * 1e3;
            if reference.is_empty() {
                reference = got.clone();
            }
            report(&format!("cold, chunk {chunk}"), &reference, &got, ms);
        }
        println!("kvcachex {dt:?} (reference: chunk 64)");
        let new_pool = || KvxPool::new(g, &Device::Cpu, 16, 4 * (n + 64).div_ceil(16), true);
        let mut reference = Vec::new();
        for chunk in [64, n, 100, 7, 1] {
            let mut c = new_pool()?.sequence(false);
            let t = Instant::now();
            let got = feed(&m, &mut c, &toks, chunk)?;
            let ms = t.elapsed().as_secs_f64() * 1e3;
            if reference.is_empty() {
                reference = got.clone();
            }
            report(&format!("cold, chunk {chunk}"), &reference, &got, ms);
        }
        // Prefix hit: another request already left a shared prefix of about 60% in the pool.
        let pool = new_pool()?;
        let cut = n * 6 / 10;
        let mut first = pool.sequence(false);
        first.start_request(&toks[..cut])?;
        feed(&m, &mut first, &toks[..cut], 33)?;
        // Mid-block fork of the live sequence, then divergent chunking.
        let mut child = pool.fork(&first)?;
        let t = Instant::now();
        let got = feed(&m, &mut child, &toks, 50)?;
        report(
            &format!("fork at {cut}, chunk 50"),
            &reference,
            &got,
            t.elapsed().as_secs_f64() * 1e3,
        );
        drop((first, child));
        let mut hit = pool.sequence(false);
        let kept = hit.start_request(&toks)?.unwrap_or(0);
        let t = Instant::now();
        let got = feed(&m, &mut hit, &toks, 64)?;
        report(
            &format!("prefix hit of {kept}, chunk 64"),
            &reference,
            &got,
            t.elapsed().as_secs_f64() * 1e3,
        );
        // Batched decode of the last 8 tokens in a batch of 3 against unrelated neighbours.
        let pool = KvxPool::new(g, &Device::Cpu, 16, 6 * (n + 64).div_ceil(16), true)?;
        let mut seqs: Vec<_> = (0..3).map(|_| pool.sequence(false)).collect();
        let streams = [
            toks[..n].to_vec(),
            toks[40..n - 60].to_vec(),
            toks[90..n - 9].to_vec(),
        ];
        for (s, t) in seqs.iter_mut().zip(&streams) {
            feed(&m, s, &t[..t.len() - 8], 64)?;
        }
        let t = Instant::now();
        let mut got = Vec::new();
        for i in (1..=8).rev() {
            let step: Vec<u32> = streams.iter().map(|t| t[t.len() - i]).collect();
            let mut refs: Vec<&mut (dyn KvCache + 'static)> =
                seqs.iter_mut().map(|s| s as _).collect();
            got.push(
                m.forward_decode_batch(&step, &mut refs)?
                    .to_vec2::<f32>()?
                    .swap_remove(0),
            );
        }
        report(
            "batched decode, batch 3",
            &reference,
            &got,
            t.elapsed().as_secs_f64() * 1e3,
        );
    }
    Ok(())
}
