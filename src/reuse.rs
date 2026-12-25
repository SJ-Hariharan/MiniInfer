//! Does reusing K/V change the output? [`verify`] feeds the same tokens through every way a position
//! can enter a cache (prefill chunks of several sizes, resuming a truncated cache, batched decode,
//! and with the `kvcachex` feature block storage, forks, prefix hits, and prefixes evicted to host
//! memory and restored) and compares each with one cold run, bit for bit: the stored K/V of every
//! layer and position, the final hidden states and the logits.
//!
//! Equal logits alone would prove little: int8 activations can round a K/V difference away, and it
//! resurfaces some tokens later.

use candle_core::{DType, Device, Tensor};
use serde::Serialize;

use crate::error::{MiError, Result};
use crate::kv_cache::{ContiguousKvCache, KvCache, KvGeometry, KV_INT8};
use crate::model::{LlamaModel, Logits, MixedSegment};

/// `verify` needs at least this many tokens.
pub const MIN_TOKENS: usize = 96;

type Rows = Vec<Vec<f32>>;
/// Bits of the rows of something.
type Bits = Vec<Vec<u32>>;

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
        let show = |r: Rowwise| match r.rows {
            0 => "-".to_string(), // this path does not expose them
            n => format!("{}/{n}", r.differ),
        };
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
    kv: Vec<Bits>,
    hidden: Bits,
    logits: Bits,
}

impl Outcome {
    fn digest(&self) -> String {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        for row in self.kv.iter().chain([&self.hidden, &self.logits]).flatten() {
            row.iter().for_each(|x| h.update(x.to_le_bytes()));
        }
        h.finalize().iter().map(|b| format!("{b:02x}")).collect()
    }
}

fn compare_rows(full: &Bits, last: &Bits) -> Rowwise {
    let tail = &full[full.len().saturating_sub(last.len())..];
    let equal = tail.iter().zip(last).filter(|(a, b)| a == b).count();
    Rowwise {
        rows: last.len(),
        differ: last.len() - equal,
    }
}

fn compare(path: String, cold: &Outcome, got: &Outcome) -> PathReport {
    let layers = cold.kv.iter().zip(&got.kv);
    let layers: Vec<Rowwise> = layers.map(|(a, b)| compare_rows(a, b)).collect();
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

fn bits(rows: &Rows) -> Bits {
    let row = |r: &Vec<f32>| r.iter().map(|x| x.to_bits()).collect();
    rows.iter().map(row).collect()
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

/// Logits of the hidden states, `group` rows at a time.
fn project(m: &LlamaModel, hidden: &Rows, group: usize) -> Result<Rows> {
    let mut out = Vec::new();
    for h in hidden.chunks(group) {
        let h = Tensor::from_vec(h.concat(), (h.len(), h[0].len()), &m.device)?;
        out.extend(rows(&m.project(&h)?)?);
    }
    Ok(out)
}

/// A kind of K/V storage to check.
trait Storage {
    type Cache: KvCache + 'static;
    /// Goes in front of the names of its paths.
    const NAME: &'static str;
    fn cache(&self) -> Result<Self::Cache>;
    /// The stored bits, `[layer][position]`.
    fn kv(&self, c: &Self::Cache) -> Result<Vec<Bits>>;
}

struct Contiguous<'a>(&'a LlamaModel, KvGeometry);

impl Storage for Contiguous<'_> {
    type Cache = ContiguousKvCache;
    const NAME: &'static str = "";

    fn cache(&self) -> Result<ContiguousKvCache> {
        Ok(
            ContiguousKvCache::with_layout(self.1, &self.0.device, false)?
                .with_in_place_attention(true),
        )
    }

    fn kv(&self, c: &ContiguousKvCache) -> Result<Vec<Bits>> {
        let by_position =
            |t: Tensor| -> Result<Bits> { Ok(bits(&rows(&t.transpose(0, 1)?.flatten_from(1)?)?)) };
        let layer = |l: usize| -> Result<Bits> {
            let (k, v) = c.committed(l)?;
            let mut k = by_position(k)?;
            for (k, v) in k.iter_mut().zip(by_position(v)?) {
                k.extend(v);
            }
            Ok(k)
        };
        (0..self.1.n_layer).map(layer).collect()
    }
}

struct Check<'a> {
    m: &'a LlamaModel,
    tokens: &'a [u32],
    paths: Vec<PathReport>,
}

/// Tokens decoded one at a time in the batch path.
const DECODED: usize = 8;

impl Check<'_> {
    /// Continues `c` to the end of the tokens.
    fn run<S: Storage>(&self, s: &S, c: &mut S::Cache, chunk: usize) -> Result<Outcome> {
        let hidden = feed(self.m, c, self.tokens, chunk)?;
        Ok(Outcome {
            // One row at a time, so that a row-count dependence of the output head shows too.
            logits: bits(&project(self.m, &hidden, 1)?),
            kv: s.kv(c)?,
            hidden: bits(&hidden),
        })
    }

    /// The reference: chunks of 64, and the output head on all rows at once.
    fn cold<S: Storage>(&self, s: &S) -> Result<Outcome> {
        let mut c = s.cache()?;
        let hidden = feed(self.m, &mut c, self.tokens, 64)?;
        Ok(Outcome {
            logits: bits(&project(self.m, &hidden, self.tokens.len())?),
            kv: s.kv(&c)?,
            hidden: bits(&hidden),
        })
    }

    fn report<S: Storage>(&mut self, _: &S, path: String, cold: &Outcome, got: &Outcome) {
        let path = format!("{}{path}", S::NAME);
        self.paths.push(compare(path, cold, got));
    }

    fn chunk_sizes<S: Storage>(&mut self, s: &S, cold: &Outcome) -> Result<()> {
        let n = self.tokens.len();
        for chunk in [n, 100, 33, 7, 1].into_iter().filter(|&c| c <= n) {
            let got = self.run(s, &mut s.cache()?, chunk)?;
            self.report(s, format!("cold, chunks of {chunk}"), cold, &got);
        }
        Ok(())
    }

    /// The last tokens decoded in a batch with two unrelated neighbours.
    fn batch<S: Storage>(&mut self, s: &S, cold: &Outcome) -> Result<()> {
        let (t, n) = (self.tokens, self.tokens.len());
        let streams = [t, &t[n / 3..n - n / 4], &t[n / 2..n - 5]];
        let mut caches = [s.cache()?, s.cache()?, s.cache()?];
        for (c, t) in caches.iter_mut().zip(streams) {
            feed(self.m, c, &t[..t.len() - DECODED], 33)?;
        }
        let mut logits = Rows::new();
        for i in (1..=DECODED).rev() {
            let step: Vec<u32> = streams.iter().map(|t| t[t.len() - i]).collect();
            let mut refs = caches.each_mut().map(|c| c as &mut (dyn KvCache + 'static));
            let all = rows(&self.m.forward_decode_batch(&step, &mut refs)?)?;
            logits.extend(all.into_iter().next());
        }
        let got = Outcome {
            kv: s.kv(&caches[0])?,
            hidden: Vec::new(),
            logits: bits(&logits),
        };
        self.report(
            s,
            format!("last {DECODED} tokens in a batch of 3"),
            cold,
            &got,
        );
        Ok(())
    }

    /// Chunks of the prompt computed in the same forward as another sequence's decode step and a third
    /// one's prompt chunk (the `mixed` schedule). Compares all K/V and the logits of the last token.
    fn mixed<S: Storage>(&mut self, s: &S, cold: &Outcome) -> Result<()> {
        let (t, n) = (self.tokens, self.tokens.len());
        let streams = [t, &t[n / 3..], &t[n / 2..]];
        let mut caches = [s.cache()?, s.cache()?, s.cache()?];
        for ((c, t), start) in caches.iter_mut().zip(streams).zip([n / 3, 10, 5]) {
            feed(self.m, c, &t[..start], 33)?;
        }
        let mut last = None;
        for chunk in [40, 1, 17].into_iter().cycle() {
            let at = caches.each_ref().map(|c| c.len());
            if at[0] == n {
                break;
            }
            let sizes = [chunk.min(n - at[0]), 1, 5];
            let mut segs: Vec<MixedSegment> = Vec::new();
            for (i, c) in caches.iter_mut().enumerate() {
                segs.push(MixedSegment {
                    tokens: &streams[i][at[i]..at[i] + sizes[i]],
                    cache: c,
                    want_logits: i == 0,
                    guesses: false,
                });
            }
            last = self.m.forward_mixed(&mut segs)?.swap_remove(0);
        }
        let last = last.expect("at least one step").flatten_all()?;
        let got = Outcome {
            kv: s.kv(&caches[0])?,
            hidden: Vec::new(),
            logits: bits(&rows(&last.unsqueeze(0)?)?),
        };
        self.report(s, "chunks mixed with two others".into(), cold, &got);
        Ok(())
    }

    /// A position inside a chunk and inside a block.
    fn cut(&self) -> usize {
        self.tokens.len() * 6 / 10 + 3
    }
}

/// Only the digest of the cold run of [`verify`], to compare processes with other thread counts.
pub fn cold_digest(m: &LlamaModel, tokens: &[u32], kv_dtype: DType) -> Result<String> {
    let check = Check {
        m,
        tokens,
        paths: Vec::new(),
    };
    let geom = m.kv_geometry(tokens.len() + 16, kv_dtype);
    #[cfg(feature = "kvcachex")]
    if kv_dtype == KV_INT8 {
        return Ok(check.cold(&blocks::Blocks::new(m, geom, false)?)?.digest());
    }
    Ok(check.cold(&Contiguous(m, geom))?.digest())
}

/// Runs every path over `tokens` with K/V stored as `kv_dtype` and compares it with a cold run in chunks
/// of 64. Int8 K/V needs the `kvcachex` feature and is checked in block storage only.
pub fn verify(m: &LlamaModel, tokens: &[u32], kv_dtype: DType) -> Result<Verification> {
    let n = tokens.len();
    if n < MIN_TOKENS {
        return Err(MiError::Config(format!(
            "verify needs at least {MIN_TOKENS} tokens, got {n}"
        )));
    }
    let geom = m.kv_geometry(n + 16, kv_dtype);
    let mut check = Check {
        m,
        tokens,
        paths: Vec::new(),
    };
    #[cfg(feature = "kvcachex")]
    let blocks = blocks::Blocks::new(m, geom, false)?;
    let cold = if kv_dtype == KV_INT8 {
        #[cfg(not(feature = "kvcachex"))]
        return Err(MiError::Unsupported(
            "int8 K/V needs the kvcachex feature".into(),
        ));
        #[cfg(feature = "kvcachex")]
        {
            let cold = check.cold(&blocks)?;
            check.chunk_sizes(&blocks, &cold)?;
            cold
        }
    } else {
        let s = Contiguous(m, geom);
        let cold = check.cold(&s)?;
        check.chunk_sizes(&s, &cold)?;
        check.batch(&s, &cold)?;
        check.mixed(&s, &cold)?;
        let (mut c, cut) = (s.cache()?, check.cut());
        feed(m, &mut c, tokens, 33)?;
        c.truncate(cut)?;
        let got = check.run(&s, &mut c, 50)?;
        check.report(&s, format!("cut back to {cut}, then resumed"), &cold, &got);
        cold
    };
    #[cfg(feature = "kvcachex")]
    {
        check.batch(&blocks, &cold)?;
        check.mixed(&blocks, &cold)?;
        drop(blocks);
        check.shared_blocks(geom, &cold)?;
    }
    Ok(Verification {
        digest: cold.digest(),
        paths: check.paths,
    })
}

/// KVCacheX block storage.
#[cfg(feature = "kvcachex")]
mod blocks {
    use super::*;
    use crate::kvx_adapter::{KvxPool, KvxSeq};

    const BLOCK: usize = 16;

    /// One pool; its sequences are the caches.
    pub struct Blocks(KvxPool);

    impl Blocks {
        pub fn new(m: &LlamaModel, geom: KvGeometry, prefix_caching: bool) -> Result<Self> {
            let blocks = 4 * geom.max_ctx.div_ceil(BLOCK);
            let pool = KvxPool::new(geom, &m.device, BLOCK, blocks, prefix_caching)?;
            Ok(Blocks(pool))
        }
    }

    impl Storage for Blocks {
        type Cache = KvxSeq;
        const NAME: &'static str = "blocks: ";

        fn cache(&self) -> Result<KvxSeq> {
            Ok(self.0.sequence(false))
        }

        fn kv(&self, c: &KvxSeq) -> Result<Vec<Bits>> {
            let layer = |l| (0..c.len()).map(|p| self.0.stored_bits(c, p, l)).collect();
            (0..c.geometry().n_layer).map(layer).collect()
        }
    }

    impl Check<'_> {
        /// Forks, prefix hits, and prefixes that were evicted to host memory in between.
        pub fn shared_blocks(&mut self, geom: KvGeometry, cold: &Outcome) -> Result<()> {
            let (m, tokens, cut) = (self.m, self.tokens, self.cut());
            let s = Blocks::new(m, geom, true)?;
            let mut first = s.cache()?;
            first.start_request(&tokens[..cut])?;
            feed(m, &mut first, &tokens[..cut], 33)?;
            let mut child = s.0.fork(&first)?;
            let got = self.run(&s, &mut child, 50)?;
            self.report(&s, format!("forked at {cut}"), cold, &got);
            drop((first, child));
            let mut hit = s.cache()?;
            let kept = hit.start_request(tokens)?.unwrap_or(0);
            if kept == 0 {
                return Err(MiError::Cache("verify: the prefix was not found".into()));
            }
            let got = self.run(&s, &mut hit, 64)?;
            self.report(&s, format!("prefix hit of {kept}"), cold, &got);
            drop((hit, s));

            // Room for one sequence: the second prompt evicts the first.
            let blocks = geom.max_ctx.div_ceil(BLOCK);
            let s = Blocks(KvxPool::new(geom, &m.device, BLOCK, blocks, true)?);
            s.0.enable_host_tier(blocks)?;
            let vocab = m.cfg.vocab_size as u32;
            let other: Vec<u32> = tokens.iter().map(|t| (t + 1) % vocab).collect();
            for t in [tokens, &other] {
                let mut c = s.cache()?;
                c.start_request(t)?;
                feed(m, &mut c, t, 64)?;
            }
            let mut c = s.cache()?;
            c.start_request(tokens)?;
            let restored = s.0.host_tier_stats().map_or(0, |t| t.restored_blocks);
            if restored == 0 {
                return Err(MiError::Cache(
                    "verify: no evicted block was restored".into(),
                ));
            }
            let got = self.run(&s, &mut c, 64)?;
            let path = format!("{restored} blocks evicted, restored");
            self.report(&s, path, cold, &got);
            Ok(())
        }
    }
}
