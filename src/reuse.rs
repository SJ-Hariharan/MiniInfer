//! Does reusing K/V change the output? [`verify`] feeds the same tokens through every way a position
//! can enter a cache (prefill chunks of several sizes, resuming a truncated cache, batched decode,
//! and with the `kvcachex` feature block storage, forks and prefix hits) and compares each with one
//! cold run, bit for bit: the stored K/V of every layer and position, the final hidden states and
//! the logits.
//!
//! Equal logits alone would prove little: int8 activations can round a K/V difference away, and it
//! resurfaces some tokens later.

use candle_core::{DType, Device, Tensor};
use serde::Serialize;

use crate::error::{MiError, Result};
use crate::kv_cache::{ContiguousKvCache, KvCache};
use crate::model::{LlamaModel, Logits};

/// `verify` needs at least this many tokens.
pub const MIN_TOKENS: usize = 96;

type Rows = Vec<Vec<f32>>;

/// Rows compared and rows that differ in at least one bit.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct Rowwise {
    pub rows: usize,
    pub differ: usize,
}

/// One way of filling the cache, compared with the cold run.
#[derive(Debug, Clone, Serialize)]
pub struct PathReport {
    pub path: String,
    /// One row per layer and position (K and V together).
    pub kv: Rowwise,
    /// First layer whose K/V differ.
    pub first_layer: Option<usize>,
    pub hidden: Rowwise,
    pub logits: Rowwise,
}

impl PathReport {
    pub fn exact(&self) -> bool {
        self.kv.differ + self.hidden.differ + self.logits.differ == 0
    }
}

impl std::fmt::Display for PathReport {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let verdict = if self.exact() { "exact " } else { "DIFFER" };
        let show = |r: Rowwise| format!("{}/{}", r.differ, r.rows);
        write!(
            f,
            "{verdict} {:<34} K/V {:<12} hidden {:<8} logits {}",
            self.path,
            show(self.kv),
            show(self.hidden),
            show(self.logits)
        )?;
        match self.first_layer {
            Some(l) => write!(f, "  (from layer {l})"),
            None => Ok(()),
        }
    }
}

/// The result of [`verify`].
#[derive(Debug, Clone, Serialize)]
pub struct Verification {
    /// SHA-256 over the bits of the cold run's K/V, hidden states and logits: compares runs of
    /// different processes (thread counts, builds) with each other.
    pub digest: String,
    pub paths: Vec<PathReport>,
}

impl Verification {
    pub fn exact(&self) -> bool {
        self.paths.iter().all(PathReport::exact)
    }
}

/// What a run left behind: `kv[layer][position]`, and hidden states and logits of its last rows.
struct Outcome {
    kv: Vec<Rows>,
    hidden: Rows,
    logits: Rows,
}

impl Outcome {
    fn digest(&self) -> String {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        for row in self.kv.iter().chain([&self.hidden, &self.logits]).flatten() {
            row.iter().for_each(|x| h.update(x.to_bits().to_le_bytes()));
        }
        h.finalize().iter().map(|b| format!("{b:02x}")).collect()
    }
}

fn compare_rows(full: &Rows, last: &Rows) -> Rowwise {
    let same = |a: &[f32], b: &[f32]| {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    };
    let tail = &full[full.len().saturating_sub(last.len())..];
    let equal = tail.iter().zip(last).filter(|(a, b)| same(a, b)).count();
    Rowwise {
        rows: last.len(),
        differ: last.len() - equal,
    }
}

fn compare(path: String, cold: &Outcome, got: &Outcome) -> PathReport {
    let layers: Vec<Rowwise> = cold
        .kv
        .iter()
        .zip(&got.kv)
        .map(|(a, b)| compare_rows(a, b))
        .collect();
    PathReport {
        path,
        kv: Rowwise {
            rows: layers.iter().map(|l| l.rows).sum(),
            differ: layers.iter().map(|l| l.differ).sum(),
        },
        first_layer: layers.iter().position(|l| l.differ > 0),
        hidden: compare_rows(&cold.hidden, &got.hidden),
        logits: compare_rows(&cold.logits, &got.logits),
    }
}

fn rows(t: &Tensor) -> Result<Rows> {
    Ok(t.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.to_vec2()?)
}

/// Feeds `tokens[cache.len()..]` in chunks and returns their hidden states.
fn feed(m: &LlamaModel, c: &mut dyn KvCache, tokens: &[u32], chunk: usize) -> Result<Rows> {
    let mut out = Vec::new();
    while c.len() < tokens.len() {
        let a = c.len();
        let b = (a + chunk).min(tokens.len());
        if let Some(h) = m.forward(&tokens[a..b], c, Logits::Hidden)? {
            out.extend(rows(&h)?);
        }
    }
    Ok(out)
}

/// Logits of each hidden state, one row at a time so that a row-count dependence of the output head
/// shows too.
fn project(m: &LlamaModel, hidden: &Rows) -> Result<Rows> {
    let one = |h: &Vec<f32>| {
        let h = Tensor::from_slice(h, (1, h.len()), &m.device)?;
        Ok(rows(&m.project(&h)?)?.swap_remove(0))
    };
    hidden.iter().map(one).collect()
}

/// `[layer][position]` K and V of a contiguous cache.
fn contiguous_kv(c: &ContiguousKvCache) -> Result<Vec<Rows>> {
    let g = c.geometry();
    let by_position = |t: Tensor| -> Result<Rows> { rows(&t.transpose(0, 1)?.flatten_from(1)?) };
    (0..g.n_layer)
        .map(|l| {
            let (k, v) = c.committed(l)?;
            let mut k = by_position(k)?;
            for (k, v) in k.iter_mut().zip(by_position(v)?) {
                k.extend(v);
            }
            Ok(k)
        })
        .collect()
}

/// Runs every path over `tokens` with K/V stored as `kv_dtype` (f32 or f16) and compares it with a
/// cold run in chunks of 64.
pub fn verify(m: &LlamaModel, tokens: &[u32], kv_dtype: DType) -> Result<Verification> {
    let n = tokens.len();
    if n < MIN_TOKENS {
        return Err(MiError::Config(format!(
            "verify needs at least {MIN_TOKENS} tokens, got {n}"
        )));
    }
    let geom = m.kv_geometry(n + 16, kv_dtype);
    let new = || -> Result<ContiguousKvCache> {
        Ok(ContiguousKvCache::with_layout(geom, &m.device, false)?.with_in_place_attention(true))
    };
    let run = |c: &mut ContiguousKvCache, chunk: usize| -> Result<Outcome> {
        let hidden = feed(m, c, tokens, chunk)?;
        Ok(Outcome {
            logits: project(m, &hidden)?,
            kv: contiguous_kv(c)?,
            hidden,
        })
    };
    let mut cold = run(&mut new()?, 64)?;
    // The reference takes the head's many-row path; the others project row by row.
    let h: Vec<f32> = cold.hidden.concat();
    let h = Tensor::from_vec(h, (n, cold.hidden[0].len()), &m.device)?;
    cold.logits = rows(&m.project(&h)?)?;

    let mut out = Vec::new();
    for chunk in [n, 100, 33, 7, 1] {
        if chunk <= n {
            let got = run(&mut new()?, chunk)?;
            out.push(compare(format!("cold, chunks of {chunk}"), &cold, &got));
        }
    }
    let cut = n * 6 / 10 + 3;
    let mut c = new()?;
    feed(m, &mut c, tokens, 33)?;
    c.truncate(cut)?;
    let got = run(&mut c, 50)?;
    out.push(compare(
        format!("cut back to {cut}, then resumed"),
        &cold,
        &got,
    ));

    // The last 8 tokens decoded in a batch with two unrelated neighbours.
    const DECODED: usize = 8;
    let streams = [tokens, &tokens[n / 3..n - n / 4], &tokens[n / 2..n - 5]];
    let mut caches = [new()?, new()?, new()?];
    for (c, t) in caches.iter_mut().zip(streams) {
        feed(m, c, &t[..t.len() - DECODED], 64)?;
    }
    let logits = decode_batch(m, &mut caches.each_mut().map(|c| c as _), streams, DECODED)?;
    let got = Outcome {
        kv: contiguous_kv(&caches[0])?,
        hidden: Vec::new(),
        logits,
    };
    out.push(compare("last 8 tokens in a batch of 3".into(), &cold, &got));

    #[cfg(feature = "kvcachex")]
    blocks::verify(m, tokens, geom, cut, streams, &cold, &mut out)?;
    Ok(Verification {
        digest: cold.digest(),
        paths: out,
    })
}

/// Decodes the last `steps` tokens of all `streams` together; returns the first stream's logits.
fn decode_batch(
    m: &LlamaModel,
    caches: &mut [&mut (dyn KvCache + 'static); 3],
    streams: [&[u32]; 3],
    steps: usize,
) -> Result<Rows> {
    let mut out = Vec::new();
    for i in (1..=steps).rev() {
        let step: Vec<u32> = streams.iter().map(|t| t[t.len() - i]).collect();
        out.push(rows(&m.forward_decode_batch(&step, caches)?)?.swap_remove(0));
    }
    Ok(out)
}

/// The same checks over KVCacheX block storage.
#[cfg(feature = "kvcachex")]
mod blocks {
    use super::*;
    use crate::kv_cache::KvGeometry;
    use crate::kvx_adapter::{KvxPool, KvxSeq};

    fn kv(pool: &KvxPool, s: &KvxSeq) -> Result<Vec<Rows>> {
        let at = |l: usize, p: usize| -> Result<Vec<f32>> {
            let (mut k, v) = pool.read_position(s, p, l)?;
            k.extend(v);
            Ok(k)
        };
        (0..s.geometry().n_layer)
            .map(|l| (0..s.len()).map(|p| at(l, p)).collect())
            .collect()
    }

    pub fn verify(
        m: &LlamaModel,
        tokens: &[u32],
        geom: KvGeometry,
        cut: usize,
        streams: [&[u32]; 3],
        cold: &Outcome,
        out: &mut Vec<PathReport>,
    ) -> Result<()> {
        const BLOCK: usize = 16;
        const DECODED: usize = 8;
        let blocks = 4 * geom.max_ctx.div_ceil(BLOCK);
        let run = |pool: &KvxPool, s: &mut KvxSeq, chunk: usize| -> Result<Outcome> {
            let hidden = feed(m, s, tokens, chunk)?;
            Ok(Outcome {
                logits: project(m, &hidden)?,
                kv: kv(pool, s)?,
                hidden,
            })
        };
        let pool = KvxPool::new(geom, &m.device, BLOCK, blocks, true)?;
        let mut first = pool.sequence(false);
        first.start_request(&tokens[..cut])?;
        feed(m, &mut first, &tokens[..cut], 33)?;
        let mut child = pool.fork(&first)?;
        let got = run(&pool, &mut child, 50)?;
        out.push(compare(format!("blocks: forked at {cut}"), cold, &got));
        drop((first, child));
        let mut hit = pool.sequence(false);
        let kept = hit.start_request(tokens)?.unwrap_or(0);
        let got = run(&pool, &mut hit, 64)?;
        out.push(compare(format!("blocks: prefix hit of {kept}"), cold, &got));
        drop((hit, pool));

        let pool = KvxPool::new(geom, &m.device, BLOCK, blocks, false)?;
        let mut seqs = [(); 3].map(|_| pool.sequence(false));
        for (s, t) in seqs.iter_mut().zip(streams) {
            feed(m, s, &t[..t.len() - DECODED], 7)?;
        }
        let logits = decode_batch(m, &mut seqs.each_mut().map(|s| s as _), streams, DECODED)?;
        let got = Outcome {
            kv: kv(&pool, &seqs[0])?,
            hidden: Vec::new(),
            logits,
        };
        out.push(compare(
            "blocks: 8 tokens in a batch of 3".into(),
            cold,
            &got,
        ));
        Ok(())
    }
}
