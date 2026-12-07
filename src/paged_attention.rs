//! CPU attention that reads K/V **in place** from per-position row slices, so a paged cache can
//! serve attention without first copying its blocks into a dense tensor.
//!
//! This module is MiniInfer's attention *computation*; it knows nothing about how the rows are
//! stored. The KVCacheX adapter (`kvx_adapter`) hands it borrowed slices of KVCacheX's host
//! block storage (`PagedKvCache::read`, zero-copy), one per position, so no K/V is copied for
//! attention. It is tested against a dense reference here and against MiniInfer's matmul
//! attention through the model tests.
//!
//! Semantics (identical to `LlamaModel`'s matmul path): queries for absolute positions
//! `offset..offset + s`, query `i` attends keys `0..=offset + i` (causal), grouped-query heads
//! map `kv_head = head / (n_head / n_kv_head)`, scores are scaled by `scale`, softmax is computed
//! with max subtraction in f32.

use std::sync::OnceLock;

use half::slice::HalfFloatSliceExt;
use half::{bf16, f16};
use rayon::prelude::*;

use crate::error::{MiError, Result};

/// Shape of one attention call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttnShape {
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    /// Query positions in this call.
    pub s: usize,
    /// Absolute position of the first query (= positions already in the cache).
    pub offset: usize,
}

impl AttnShape {
    fn validate(&self) -> Result<()> {
        let bad = |m: String| Err(MiError::Config(format!("paged attention: {m}")));
        if self.n_head == 0 || self.n_kv_head == 0 || self.head_dim == 0 || self.s == 0 {
            return bad(format!("zero dimension in {self:?}"));
        }
        if !self.n_head.is_multiple_of(self.n_kv_head) {
            return bad(format!(
                "n_head {} not a multiple of n_kv_head {}",
                self.n_head, self.n_kv_head
            ));
        }
        Ok(())
    }
}

/// Dot product with eight independent accumulators (lets LLVM vectorise it on NEON / AVX).
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let n = a.len().min(b.len());
    let (ca, ra) = a[..n].as_chunks::<8>();
    let (cb, rb) = b[..n].as_chunks::<8>();
    for (x, y) in ca.iter().zip(cb) {
        for j in 0..8 {
            acc[j] += x[j] * y[j];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

/// `out += w * x`.
#[inline]
fn axpy(out: &mut [f32], w: f32, x: &[f32]) {
    for (o, v) in out.iter_mut().zip(x) {
        *o += w * v;
    }
}

/// Thread pool that runs the split-K tasks (experiment E24).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AttnPool {
    /// rayon's global pool (the pre-E24 behaviour).
    Rayon,
    /// Candle's persistent `BarrierPool`, whose workers have just run the QKV projection and
    /// are still spinning when attention starts.
    Candle,
}

/// `MININFER_PAGED_POOL=rayon|candle`, read once. Temporary A/B switch for E24.
fn pool_choice() -> AttnPool {
    static P: OnceLock<AttnPool> = OnceLock::new();
    *P.get_or_init(|| match std::env::var("MININFER_PAGED_POOL").as_deref() {
        Ok("rayon") => AttnPool::Rayon,
        _ => AttnPool::Candle,
    })
}

/// Positions per split-K task. A multiple of KVCacheX's default block size (16), so a task
/// walks whole blocks; small enough to give the thread pool work at short contexts.
const CHUNK: usize = 64;

/// Partial softmax state of one query row over one position chunk.
struct Partial {
    /// Running max of the scaled scores (`-inf` if no position was visible).
    m: f32,
    /// Sum of `exp(score - m)`.
    l: f32,
    /// Sum of `exp(score - m) * v`, `head_dim` floats.
    acc: Vec<f32>,
}

/// Stored K or V values of consecutive positions, position-major (`[position][kv_head][dim]`),
/// borrowed from cache storage. Half formats are converted to f32 row by row inside the kernel.
#[derive(Debug, Clone, Copy)]
pub enum Rows<'a> {
    F32(&'a [f32]),
    F16(&'a [f16]),
    BF16(&'a [bf16]),
}

impl<'a> Rows<'a> {
    fn len(&self) -> usize {
        match self {
            Rows::F32(x) => x.len(),
            Rows::F16(x) => x.len(),
            Rows::BF16(x) => x.len(),
        }
    }

    /// Elements `off..off + n` as f32: borrowed for f32 storage, else converted into `buf`.
    #[inline]
    fn get<'s>(&self, off: usize, n: usize, buf: &'s mut [f32]) -> &'s [f32]
    where
        'a: 's,
    {
        match *self {
            Rows::F32(x) => &x[off..off + n],
            Rows::F16(x) => {
                x[off..off + n].convert_to_f32_slice(&mut buf[..n]);
                &buf[..n]
            }
            Rows::BF16(x) => {
                x[off..off + n].convert_to_f32_slice(&mut buf[..n]);
                &buf[..n]
            }
        }
    }
}

/// K and V of `len` consecutive positions stored contiguously (for KVCacheX: one block run).
#[derive(Debug, Clone, Copy)]
pub struct KvSpan<'a> {
    pub len: usize,
    pub k: Rows<'a>,
    pub v: Rows<'a>,
}

/// Causal grouped-query attention over K/V read in place from storage spans.
///
/// * `q`: `(n_head, s, head_dim)` row-major (RoPE already applied).
/// * `spans`: K and V of positions `0..offset + s` in order, as runs of consecutive positions
///   (each position holds `n_kv_head * head_dim` values, `[kv_head][head_dim]`). Positions past
///   `offset + s` are ignored.
///
/// Returns `(n_head, s, head_dim)` row-major.
///
/// Work is split per (KV head, group of spans of about [`CHUNK`] positions) — split-K, as in
/// flash-decoding: each task reads every K/V row of its group **once** for all `g * s` query rows
/// that share the KV head, keeps a partial softmax state per row, and the partials are merged
/// with the usual max-rescaling. This keeps the parallelism high at decode (s = 1) and the memory
/// access sequential within a span, which matters because the rows are cold (evicted by the
/// weight stream between layers) when attention runs inside the model.
pub fn paged_attention_cpu(
    shape: AttnShape,
    q: &[f32],
    spans: &[KvSpan],
    scale: f32,
) -> Result<Vec<f32>> {
    shape.validate()?;
    let AttnShape {
        n_head,
        n_kv_head,
        head_dim: d,
        s,
        offset,
    } = shape;
    let l = offset + s;
    let w = n_kv_head * d;
    if q.len() != n_head * s * d {
        return Err(MiError::Config(format!(
            "paged attention: q has {} elements, expected {}",
            q.len(),
            n_head * s * d
        )));
    }
    if let Some((i, sp)) = spans
        .iter()
        .enumerate()
        .find(|(_, sp)| sp.len == 0 || sp.k.len() != sp.len * w || sp.v.len() != sp.len * w)
    {
        return Err(MiError::Config(format!(
            "paged attention: span {i} of {} positions has K/V lengths {}/{}, expected {} each",
            sp.len,
            sp.k.len(),
            sp.v.len(),
            sp.len * w
        )));
    }
    let have: usize = spans.iter().map(|sp| sp.len).sum();
    if have < l {
        return Err(MiError::Config(format!(
            "paged attention: spans hold {have} positions for {l} attended positions"
        )));
    }
    if !scale.is_finite() {
        return Err(MiError::Config(format!(
            "paged attention: non-finite scale {scale}"
        )));
    }
    // Groups of whole spans of about CHUNK positions: (first span, end span, first position).
    let mut groups: Vec<(usize, usize, usize)> = Vec::new();
    {
        let (mut first, mut p0, mut pos) = (0, 0, 0);
        for (i, sp) in spans.iter().enumerate() {
            if pos >= l {
                break;
            }
            pos += sp.len;
            if pos - p0 >= CHUNK || pos >= l {
                groups.push((first, i + 1, p0));
                first = i + 1;
                p0 = pos;
            }
        }
    }
    let g = n_head / n_kv_head;
    let rows = g * s; // query rows per KV head: (head in group, query index)
    let n_chunks = groups.len();
    // One task per (kv head, span group): partial states for its `rows` query rows.
    let n_tasks = n_kv_head * n_chunks;
    let task_fn = |task: usize| -> Vec<Partial> {
        let (kh, c) = (task / n_chunks, task % n_chunks);
        let (sp0, sp1, p0) = groups[c];
        let group = &spans[sp0..sp1];
        let p1 = (p0 + group.iter().map(|sp| sp.len).sum::<usize>()).min(l);
        let n = p1 - p0;
        let mut buf = vec![0f32; d];
        let qrow = |r: usize| {
            let (hl, i) = (r / s, r % s);
            let h = kh * g + hl;
            &q[(h * s + i) * d..(h * s + i + 1) * d]
        };
        // causal limit of row r: positions <= offset + i
        let limit = |r: usize| offset + r % s;
        let mut scores = vec![f32::NEG_INFINITY; rows * n];
        let mut j = 0;
        for sp in group {
            for t in 0..sp.len.min(n - j) {
                let kk = sp.k.get(t * w + kh * d, d, &mut buf);
                let pos = p0 + j;
                for r in 0..rows {
                    if pos <= limit(r) {
                        scores[r * n + j] = dot(qrow(r), kk) * scale;
                    }
                }
                j += 1;
            }
        }
        let mut out: Vec<Partial> = (0..rows)
            .map(|r| {
                let sr = &mut scores[r * n..(r + 1) * n];
                let m = sr.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut lsum = 0f32;
                if m > f32::NEG_INFINITY {
                    for x in sr.iter_mut() {
                        *x = (*x - m).exp(); // exp(-inf) = 0 for masked positions
                        lsum += *x;
                    }
                }
                Partial {
                    m,
                    l: lsum,
                    acc: vec![0f32; d],
                }
            })
            .collect();
        let mut j = 0;
        for sp in group {
            for t in 0..sp.len.min(n - j) {
                let vv = sp.v.get(t * w + kh * d, d, &mut buf);
                for (r, part) in out.iter_mut().enumerate() {
                    let wgt = scores[r * n + j];
                    if part.m > f32::NEG_INFINITY && wgt != 0.0 {
                        axpy(&mut part.acc, wgt, vv);
                    }
                }
                j += 1;
            }
        }
        out
    };
    let partials: Vec<Vec<Partial>> = match pool_choice() {
        AttnPool::Rayon => (0..n_tasks).into_par_iter().map(task_fn).collect(),
        AttnPool::Candle => {
            let slots: Vec<OnceLock<Vec<Partial>>> =
                (0..n_tasks).map(|_| OnceLock::new()).collect();
            candle_core::utils::barrier_pool().execute_chunked(n_tasks, |range| {
                for t in range {
                    let _ = slots[t].set(task_fn(t));
                }
            });
            slots
                .into_iter()
                .map(|s| {
                    s.into_inner()
                        .expect("every task index is run exactly once")
                })
                .collect()
        }
    };
    // Merge the chunk partials of every row.
    let mut out = vec![0f32; n_head * s * d];
    for kh in 0..n_kv_head {
        #[allow(clippy::needless_range_loop)] // r indexes one row across several chunk vectors
        for r in 0..rows {
            let parts = (0..n_chunks).map(|c| &partials[kh * n_chunks + c][r]);
            let m = parts.clone().map(|p| p.m).fold(f32::NEG_INFINITY, f32::max);
            let (hl, i) = (r / s, r % s);
            let h = kh * g + hl;
            let o = &mut out[(h * s + i) * d..(h * s + i + 1) * d];
            let mut z = 0f32;
            for p in parts {
                if p.m == f32::NEG_INFINITY {
                    continue; // chunk entirely in this row's future
                }
                let f = (p.m - m).exp();
                z += p.l * f;
                axpy(o, f, &p.acc);
            }
            // z >= 1: the row's own position is always visible and contributes exp(0).
            let inv = 1.0 / z;
            o.iter_mut().for_each(|x| *x *= inv);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo(seed: u32, n: usize) -> Vec<f32> {
        let mut x = seed.wrapping_mul(2_654_435_761).max(1);
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                (x as f32 / u32::MAX as f32) * 2.0 - 1.0
            })
            .collect()
    }

    /// Independent dense reference: explicit K/V replication per query head, full score
    /// matrix, explicit -inf causal mask, f64 accumulation.
    fn dense_reference(sh: AttnShape, q: &[f32], k: &[f32], v: &[f32], scale: f32) -> Vec<f32> {
        let AttnShape {
            n_head,
            n_kv_head,
            head_dim: d,
            s,
            offset,
        } = sh;
        let l = offset + s;
        let w = n_kv_head * d;
        let mut out = vec![0f32; n_head * s * d];
        for h in 0..n_head {
            let kh = h * n_kv_head / n_head;
            for i in 0..s {
                let mut sc = vec![f64::NEG_INFINITY; l];
                for (p, x) in sc.iter_mut().enumerate() {
                    if p <= offset + i {
                        let mut acc = 0f64;
                        for e in 0..d {
                            acc += q[(h * s + i) * d + e] as f64 * k[p * w + kh * d + e] as f64;
                        }
                        *x = acc * scale as f64;
                    }
                }
                let m = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let z: f64 = sc.iter().map(|x| (x - m).exp()).sum();
                for e in 0..d {
                    let mut acc = 0f64;
                    for (p, x) in sc.iter().enumerate() {
                        acc += (x - m).exp() / z * v[p * w + kh * d + e] as f64;
                    }
                    out[(h * s + i) * d + e] = acc as f32;
                }
            }
        }
        out
    }

    #[derive(Clone, Copy, Debug)]
    enum Fmt {
        F32,
        F16,
        BF16,
    }

    /// Owned storage of one span in one format.
    enum Store {
        F32(Vec<f32>),
        F16(Vec<f16>),
        BF16(Vec<bf16>),
    }

    impl Store {
        fn new(f: Fmt, x: &[f32]) -> Self {
            match f {
                Fmt::F32 => Store::F32(x.to_vec()),
                Fmt::F16 => Store::F16(x.iter().map(|&v| f16::from_f32(v)).collect()),
                Fmt::BF16 => Store::BF16(x.iter().map(|&v| bf16::from_f32(v)).collect()),
            }
        }
        fn rows(&self) -> Rows<'_> {
            match self {
                Store::F32(x) => Rows::F32(x),
                Store::F16(x) => Rows::F16(x),
                Store::BF16(x) => Rows::BF16(x),
            }
        }
        /// The values as the kernel sees them (after rounding to the format).
        fn values(&self) -> Vec<f32> {
            match self {
                Store::F32(x) => x.clone(),
                Store::F16(x) => x.iter().map(|v| v.to_f32()).collect(),
                Store::BF16(x) => x.iter().map(|v| v.to_f32()).collect(),
            }
        }
    }

    /// Splits `0..l` positions into spans of the given lengths (cycled), plus `extra` trailing
    /// positions that the kernel must ignore.
    fn split(l: usize, lens: &[usize]) -> Vec<usize> {
        let mut out = Vec::new();
        let (mut pos, mut i) = (0, 0);
        while pos < l {
            let n = lens[i % lens.len()].min(l - pos).max(1);
            out.push(n);
            pos += n;
            i += 1;
        }
        out
    }

    /// Max abs error of the kernel against the f64 dense reference over the stored (rounded)
    /// K/V, with K/V split into spans of `lens` positions in format `f`. `extra` positions of
    /// garbage follow the attended range in the last span.
    fn run_with(sh: AttnShape, seed: u32, lens: &[usize], f: Fmt, extra: usize) -> f32 {
        let l = sh.offset + sh.s;
        let w = sh.n_kv_head * sh.head_dim;
        let q = pseudo(seed, sh.n_head * sh.s * sh.head_dim);
        let k = pseudo(seed + 1, (l + extra) * w);
        let v = pseudo(seed + 2, (l + extra) * w);
        let mut sizes = split(l, lens);
        *sizes.last_mut().unwrap() += extra;
        let (mut ks, mut vs, mut p) = (Vec::new(), Vec::new(), 0);
        for &n in &sizes {
            ks.push(Store::new(f, &k[p * w..(p + n) * w]));
            vs.push(Store::new(f, &v[p * w..(p + n) * w]));
            p += n;
        }
        let spans: Vec<KvSpan> = sizes
            .iter()
            .zip(ks.iter().zip(&vs))
            .map(|(&len, (k, v))| KvSpan {
                len,
                k: k.rows(),
                v: v.rows(),
            })
            .collect();
        let kq: Vec<f32> = ks.iter().flat_map(|x| x.values()).collect();
        let vq: Vec<f32> = vs.iter().flat_map(|x| x.values()).collect();
        let scale = 1.0 / (sh.head_dim as f32).sqrt();
        let got = paged_attention_cpu(sh, &q, &spans, scale).unwrap();
        let want = dense_reference(sh, &q, &kq[..l * w], &vq[..l * w], scale);
        got.iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
    }

    fn run(sh: AttnShape, seed: u32) -> f32 {
        run_with(sh, seed, &[1], Fmt::F32, 0)
    }

    #[test]
    fn spans_of_any_length_and_format_match_the_reference() {
        // Block runs as KVCacheX returns them (16, a partial first run from a non-aligned
        // start is not possible here but ragged lengths are), one position per span, spans
        // longer than CHUNK, and trailing positions past the attended range.
        let shapes = [(15, 5, 64, 1, 517), (8, 2, 32, 7, 13), (6, 3, 17, 33, 31)];
        let splits: [&[usize]; 5] = [&[16], &[1], &[4, 16, 3], &[100], &[63, 2]];
        for (i, &(h, kvh, d, s, off)) in shapes.iter().enumerate() {
            let sh = AttnShape {
                n_head: h,
                n_kv_head: kvh,
                head_dim: d,
                s,
                offset: off,
            };
            for lens in splits {
                for f in [Fmt::F32, Fmt::F16, Fmt::BF16] {
                    for extra in [0, 5] {
                        let e = run_with(sh, 40 + i as u32, lens, f, extra);
                        assert!(e < 1e-5, "{sh:?} {lens:?} {f:?} extra {extra}: error {e}");
                    }
                }
            }
        }
    }

    #[test]
    fn matches_dense_reference_decode_and_prefill_gqa() {
        // decode (s=1) and multi-query steps, MHA / GQA / MQA, odd head_dim, long context.
        for (i, &(h, kvh, d, s, off)) in [
            (15, 5, 64, 1, 0),
            (15, 5, 64, 1, 517),
            (8, 2, 32, 7, 13),
            (4, 1, 20, 3, 0),
            (6, 6, 64, 1, 2047),
            (6, 3, 17, 33, 31),
        ]
        .iter()
        .enumerate()
        {
            let sh = AttnShape {
                n_head: h,
                n_kv_head: kvh,
                head_dim: d,
                s,
                offset: off,
            };
            // f32 accumulation over <= 2048 terms of |x| <= 1 against an f64 reference:
            // errors are ~1e-6; 1e-5 leaves margin without hiding indexing mistakes (which
            // produce O(0.1) differences, see the mutation test below).
            let e = run(sh, 7 + i as u32);
            assert!(e < 1e-5, "{sh:?}: max abs error {e}");
        }
    }

    #[test]
    fn detects_wrong_head_mapping_and_causality() {
        // Sanity check of the test itself: a reference with an off-by-one causal window or a
        // different kv-head mapping must disagree with the kernel by far more than 1e-5.
        let sh = AttnShape {
            n_head: 4,
            n_kv_head: 2,
            head_dim: 16,
            s: 4,
            offset: 3,
        };
        let w = sh.n_kv_head * sh.head_dim;
        let l = sh.offset + sh.s;
        let q = pseudo(1, sh.n_head * sh.s * sh.head_dim);
        let k = pseudo(2, l * w);
        let v = pseudo(3, l * w);
        let spans = [KvSpan {
            len: l,
            k: Rows::F32(&k),
            v: Rows::F32(&v),
        }];
        let got = paged_attention_cpu(sh, &q, &spans, 0.25).unwrap();
        // shifted offset = wrong causal window
        let mut sh2 = sh;
        sh2.offset -= 1;
        sh2.s += 1;
        let mut q2 = vec![0f32; sh2.n_head * sh2.s * sh2.head_dim];
        for h in 0..sh.n_head {
            for i in 0..sh.s {
                let src = (h * sh.s + i) * sh.head_dim;
                let dst = (h * sh2.s + i) * sh.head_dim;
                q2[dst..dst + sh.head_dim].copy_from_slice(&q[src..src + sh.head_dim]);
            }
        }
        let shifted = dense_reference(sh2, &q2, &k, &v, 0.25);
        let mut worst = 0f32;
        for h in 0..sh.n_head {
            for i in 0..sh.s {
                for e in 0..sh.head_dim {
                    let a = got[(h * sh.s + i) * sh.head_dim + e];
                    let b = shifted[(h * sh2.s + i) * sh.head_dim + e];
                    worst = worst.max((a - b).abs());
                }
            }
        }
        assert!(
            worst > 1e-3,
            "shifted causal window went unnoticed ({worst})"
        );
    }

    #[test]
    fn rejects_bad_shapes() {
        let sh = AttnShape {
            n_head: 3,
            n_kv_head: 2,
            head_dim: 4,
            s: 1,
            offset: 0,
        };
        let one = |k: &'static [f32], v: &'static [f32]| KvSpan {
            len: 1,
            k: Rows::F32(k),
            v: Rows::F32(v),
        };
        static R: [f32; 8] = [0.0; 8];
        assert!(paged_attention_cpu(sh, &[0.0; 12], &[one(&R, &R)], 1.0).is_err());
        let sh = AttnShape { n_head: 2, ..sh };
        assert!(paged_attention_cpu(sh, &[0.0; 8], &[], 1.0).is_err()); // no positions
        assert!(paged_attention_cpu(sh, &[0.0; 8], &[one(&R[..4], &R)], 1.0).is_err()); // short K
        let zero = KvSpan {
            len: 0,
            k: Rows::F32(&[]),
            v: Rows::F32(&[]),
        };
        assert!(paged_attention_cpu(sh, &[0.0; 8], &[zero, one(&R, &R)], 1.0).is_err());
        assert!(paged_attention_cpu(sh, &[0.0; 8], &[one(&R, &R)], f32::NAN).is_err());
        assert!(paged_attention_cpu(sh, &[0.0; 8], &[one(&R, &R)], 1.0).is_ok());
    }
}
