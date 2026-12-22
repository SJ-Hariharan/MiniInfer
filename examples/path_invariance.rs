//! Is a position's K/V, hidden state and logits bit-identical however it got into the cache?
//!
//! `path_invariance <model.gguf> <tokenizer.json> <text file> [n_tokens] [f32|f16]`, with
//! `MININFER_KVX_PREFILL=paged|gather`. Every path is compared with a cold run in chunks of 64.
//! Equal logits alone prove little: int8-quantized activations can round a K/V difference away.
use candle_core::{DType, Device, Tensor};
use mininfer::kv_cache::KvCache;
use mininfer::kvx_adapter::{KvxPool, KvxSeq};
use mininfer::model::{read_gguf_header, LlamaModel, Logits};
use mininfer::tokenizer::Tokenizer;

type Res<T> = Result<T, Box<dyn std::error::Error>>;
type Rows = Vec<Vec<f32>>;

fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Feeds `toks[c.len()..]` in chunks; returns their hidden states.
fn feed(m: &LlamaModel, c: &mut dyn KvCache, toks: &[u32], chunk: usize) -> Res<Rows> {
    let mut out = Vec::new();
    while c.len() < toks.len() {
        let a = c.len();
        let b = (a + chunk).min(toks.len());
        let h = m
            .forward(&toks[a..b], c, Logits::Hidden)?
            .ok_or("no hidden")?;
        out.extend(h.to_vec2::<f32>()?);
    }
    Ok(out)
}

/// `[layer][position]` K and V of a sequence.
fn kv(pool: &KvxPool, s: &KvxSeq) -> Res<Vec<Rows>> {
    let g = s.geometry();
    (0..g.n_layer)
        .map(|l| {
            (0..s.len())
                .map(|p| {
                    let (mut k, v) = pool.read_position(s, p, l)?;
                    k.extend(v);
                    Ok(k)
                })
                .collect()
        })
        .collect()
}

struct Reference {
    kv: Vec<Rows>,
    hidden: Rows,
    logits: Rows,
}

/// Prints one line; returns whether everything matched. `logits` defaults to projecting `hidden`.
fn check(
    m: &LlamaModel,
    name: &str,
    r: &Reference,
    kv: &[Vec<Vec<f32>>],
    hidden: &Rows,
    logits: Option<Rows>,
) -> Res<bool> {
    let bad_kv: Vec<usize> = kv
        .iter()
        .zip(&r.kv)
        .map(|(a, b)| a.iter().zip(b).filter(|(x, y)| !same(x, y)).count())
        .collect();
    let logits = match logits {
        Some(l) => l,
        // One row at a time, so the head's own row-count dependence would show too.
        None => hidden
            .iter()
            .map(|h| {
                Ok(
                    m.project(&Tensor::from_slice(h, (1, h.len()), &Device::Cpu)?)?
                        .to_vec2::<f32>()?
                        .swap_remove(0),
                )
            })
            .collect::<Res<_>>()?,
    };
    let tail = |full: &Rows, got: &Rows| {
        full[full.len() - got.len()..]
            .iter()
            .zip(got)
            .filter(|(a, b)| !same(a, b))
            .count()
    };
    let (h, l) = (tail(&r.hidden, hidden), tail(&r.logits, &logits));
    let total: usize = bad_kv.iter().sum();
    let first = bad_kv
        .iter()
        .position(|&n| n > 0)
        .map_or("-".into(), |i| i.to_string());
    let ok = total + h + l == 0;
    println!(
        "  {} {name:<26} K/V {total}/{} (first layer {first})  hidden {h}/{}  logits {l}/{}",
        if ok { "EXACT " } else { "DIFFER" },
        kv.len() * kv[0].len(),
        hidden.len(),
        logits.len()
    );
    Ok(ok)
}

fn main() -> Res<()> {
    let a: Vec<String> = std::env::args().collect();
    let path = std::path::Path::new(&a[1]);
    let n: usize = a.get(4).map_or(Ok(200), |s| s.parse())?;
    let dt = if a.get(5).is_some_and(|s| s == "f16") {
        DType::F16
    } else {
        DType::F32
    };
    let tok = Tokenizer::load(
        std::path::Path::new(&a[2]),
        &read_gguf_header(path)?.metadata,
    )?;
    let mut toks = tok.encode(&std::fs::read_to_string(&a[3])?)?;
    toks.truncate(n);
    let m = LlamaModel::load(path, &Device::Cpu)?;
    let g = m.kv_geometry(n + 64, dt);
    let blocks = (n + 64).div_ceil(16);
    println!(
        "{} tokens, K/V {dt:?}, prefill {:?}",
        toks.len(),
        std::env::var("MININFER_KVX_PREFILL").ok()
    );
    let mut all = true;

    let pool = KvxPool::new(g, &Device::Cpu, 16, blocks, false)?;
    let mut c = pool.sequence(false);
    let hidden = feed(&m, &mut c, &toks, 64)?;
    let hs = Tensor::new(hidden.clone(), &Device::Cpu)?;
    let r = Reference {
        kv: kv(&pool, &c)?,
        hidden,
        logits: m.project(&hs)?.to_vec2()?,
    };
    drop((c, pool));

    for chunk in [n, 100, 33, 7, 1] {
        let pool = KvxPool::new(g, &Device::Cpu, 16, blocks, false)?;
        let mut c = pool.sequence(false);
        let h = feed(&m, &mut c, &toks, chunk)?;
        all &= check(
            &m,
            &format!("cold, chunk {chunk}"),
            &r,
            &kv(&pool, &c)?,
            &h,
            None,
        )?;
    }
    let pool = KvxPool::new(g, &Device::Cpu, 16, 4 * blocks, true)?;
    let cut = n * 6 / 10 + 3; // mid-block
    let mut first = pool.sequence(false);
    first.start_request(&toks[..cut])?;
    feed(&m, &mut first, &toks[..cut], 33)?;
    let mut child = pool.fork(&first)?;
    let h = feed(&m, &mut child, &toks, 50)?;
    all &= check(
        &m,
        &format!("fork at {cut}, chunk 50"),
        &r,
        &kv(&pool, &child)?,
        &h,
        None,
    )?;
    drop((first, child));
    let mut hit = pool.sequence(false);
    let kept = hit.start_request(&toks)?.unwrap_or(0);
    let h = feed(&m, &mut hit, &toks, 64)?;
    all &= check(
        &m,
        &format!("prefix hit of {kept}, chunk 64"),
        &r,
        &kv(&pool, &hit)?,
        &h,
        None,
    )?;
    drop(hit);

    // Decode the last 8 tokens in a batch of 3 with unrelated neighbours.
    let pool = KvxPool::new(g, &Device::Cpu, 16, 4 * blocks, false)?;
    let mut seqs: Vec<_> = (0..3).map(|_| pool.sequence(false)).collect();
    let streams = [&toks[..], &toks[40..n - 60], &toks[90..n - 9]];
    let mut h = Vec::new();
    for (s, t) in seqs.iter_mut().zip(streams) {
        let x = feed(&m, s, &t[..t.len() - 8], 64)?;
        if h.is_empty() {
            h = x;
        }
    }
    let mut logits = Vec::new();
    for i in (1..=8).rev() {
        let step: Vec<u32> = streams.iter().map(|t| t[t.len() - i]).collect();
        let mut refs: Vec<&mut (dyn KvCache + 'static)> = seqs.iter_mut().map(|s| s as _).collect();
        logits.push(
            m.forward_decode_batch(&step, &mut refs)?
                .to_vec2::<f32>()?
                .swap_remove(0),
        );
    }
    let head = Reference {
        kv: r.kv,
        hidden: r.hidden[..n - 8].to_vec(),
        logits: r.logits,
    };
    all &= check(
        &m,
        "batched decode, batch 3",
        &head,
        &kv(&pool, &seqs[0])?,
        &h,
        Some(logits),
    )?;
    println!("{}", if all { "ALL EXACT" } else { "NOT EXACT" });
    Ok(())
}
