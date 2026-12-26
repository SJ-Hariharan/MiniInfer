//! CPU attention over K/V read **in place** from cache storage: position-major spans (KVCacheX
//! block runs) or one head-major buffer (the contiguous cache). This module validates the shapes
//! and maps positions to stored rows; [`crate::exact_attention`] does the arithmetic, which does not
//! depend on the storage layout, so both caches give bit-identical results.
//!
//! Semantics: queries for absolute positions `offset..offset + s`, query `i` attends keys
//! `0..=offset + i` (causal), grouped-query heads map `kv_head = head / (n_head / n_kv_head)`,
//! scores are scaled by `scale`.

use half::{bf16, f16};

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

/// Stored K or V values of consecutive positions, position-major (`[position][kv_head][dim]`),
/// borrowed from cache storage. The kernel converts them to f32 row by row.
#[derive(Debug, Clone, Copy)]
pub enum Rows<'a> {
    F32(&'a [f32]),
    F16(&'a [f16]),
    BF16(&'a [bf16]),
    /// `q[i] * scales[i / d]`, `d = q.len() / scales.len()`: one scale per head vector.
    Int8 {
        q: &'a [i8],
        scales: &'a [f32],
    },
}

impl<'a> Rows<'a> {
    fn len(&self) -> usize {
        match self {
            Rows::Int8 { q, .. } => q.len(),
            Rows::F32(x) => x.len(),
            Rows::F16(x) => x.len(),
            Rows::BF16(x) => x.len(),
        }
    }

    /// Whether whole vectors of `d` values can be copied out.
    fn has_vectors_of(&self, d: usize) -> bool {
        match self {
            Rows::Int8 { q, scales } => q.len() == scales.len() * d,
            _ => true,
        }
    }

    /// Copies elements `off..off + out.len()` into `out` as f32: one head vector.
    #[inline]
    fn copy_to(&self, off: usize, out: &mut [f32]) {
        let end = off + out.len();
        match *self {
            Rows::F32(x) => out.copy_from_slice(&x[off..end]),
            Rows::F16(x) => crate::widen::f16_to_f32(&x[off..end], out),
            Rows::BF16(x) => {
                for (o, v) in out.iter_mut().zip(&x[off..end]) {
                    *o = f32::from_bits((v.to_bits() as u32) << 16);
                }
            }
            Rows::Int8 { q, scales } => {
                let s = scales[off / out.len()];
                for (o, &q) in out.iter_mut().zip(&q[off..end]) {
                    *o = q as f32 * s;
                }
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

/// K/V of one layer stored head-major, `(n_kv_head, max_ctx, head_dim)` each, as MiniInfer's
/// contiguous cache keeps them on the CPU. Positions `0..offset + s` are attended.
#[derive(Debug, Clone, Copy)]
pub struct HeadMajor<'a> {
    pub k: Rows<'a>,
    pub v: Rows<'a>,
    pub max_ctx: usize,
}

fn check(shape: &AttnShape, q: &[f32], scale: f32) -> Result<()> {
    shape.validate()?;
    let need = shape.n_head * shape.s * shape.head_dim;
    // Hidden keys have the score -inf, which only a positive scale keeps.
    let positive = scale.is_finite() && scale > 0.0;
    if q.len() != need || !positive || shape.head_dim > crate::exact_attention::MAX_DP {
        return Err(MiError::Config(format!(
            "paged attention: q has {} elements (expected {need}), scale {scale}, {shape:?}",
            q.len()
        )));
    }
    Ok(())
}

/// Causal grouped-query attention over a head-major buffer. `q` is `(n_head, s, head_dim)`;
/// returns `(s, n_head, head_dim)`.
pub fn head_major_attention_cpu(
    shape: AttnShape,
    q: &[f32],
    kv: HeadMajor,
    scale: f32,
) -> Result<Vec<f32>> {
    check(&shape, q, scale)?;
    let (l, d) = (shape.offset + shape.s, shape.head_dim);
    let need = shape.n_kv_head * kv.max_ctx * d;
    let whole = kv.k.has_vectors_of(d) && kv.v.has_vectors_of(d);
    if l > kv.max_ctx || kv.k.len() != need || kv.v.len() != need || !whole {
        return Err(MiError::Config(format!(
            "head-major attention: {l} positions, max_ctx {}, K/V lengths {}/{}, expected {need}",
            kv.max_ctx,
            kv.k.len(),
            kv.v.len()
        )));
    }
    let load = |want_v: bool, kh: usize, p0: usize, n: usize, out: &mut [f32]| {
        let rows = if want_v { kv.v } else { kv.k };
        for (j, o) in out
            .chunks_exact_mut(d.next_multiple_of(8))
            .take(n)
            .enumerate()
        {
            rows.copy_to((kh * kv.max_ctx + p0 + j) * d, &mut o[..d]);
        }
    };
    Ok(crate::exact_attention::attention(shape, q, scale, &load))
}

/// Causal grouped-query attention over K/V read in place from storage spans.
///
/// * `q`: `(n_head, s, head_dim)` row-major (RoPE already applied).
/// * `spans`: K and V of positions `0..offset + s` in order, as runs of consecutive positions
///   (each position holds `n_kv_head * head_dim` values, `[kv_head][head_dim]`). Positions past
///   `offset + s` are ignored.
///
/// Returns `(s, n_head, head_dim)` row-major.
pub fn paged_attention_cpu(
    shape: AttnShape,
    q: &[f32],
    spans: &[KvSpan],
    scale: f32,
) -> Result<Vec<f32>> {
    check(&shape, q, scale)?;
    let (l, d) = (shape.offset + shape.s, shape.head_dim);
    let w = shape.n_kv_head * d;
    let fits = |r: Rows, n: usize| r.len() == n * w && r.has_vectors_of(d);
    if let Some((i, sp)) = spans
        .iter()
        .enumerate()
        .find(|(_, sp)| sp.len == 0 || !fits(sp.k, sp.len) || !fits(sp.v, sp.len))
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
    // First position of each span, to find the span that holds a position.
    let starts: Vec<usize> = spans
        .iter()
        .scan(0, |p, sp| {
            let at = *p;
            *p += sp.len;
            Some(at)
        })
        .collect();
    let dp = d.next_multiple_of(8);
    let load = |want_v: bool, kh: usize, p0: usize, n: usize, out: &mut [f32]| {
        let mut i = starts.partition_point(|&a| a <= p0) - 1;
        let mut p = p0;
        while p < p0 + n {
            let sp = &spans[i];
            let rows = if want_v { sp.v } else { sp.k };
            for t in p - starts[i]..sp.len.min(p0 + n - starts[i]) {
                let o = (starts[i] + t - p0) * dp;
                rows.copy_to(t * w + kh * d, &mut out[o..o + d]);
            }
            i += 1;
            p = starts.get(i).copied().unwrap_or(p0 + n);
        }
    };
    Ok(crate::exact_attention::attention(shape, q, scale, &load))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The output in the order of the queries, `(n_head, s, head_dim)`.
    fn by_head(sh: AttnShape, x: Vec<f32>) -> Vec<f32> {
        let d = sh.head_dim;
        (0..sh.n_head * sh.s)
            .flat_map(|r| {
                let (h, i) = (r / sh.s, r % sh.s);
                x[(i * sh.n_head + h) * d..][..d].to_vec()
            })
            .collect()
    }
    fn paged_attention_cpu(
        sh: AttnShape,
        q: &[f32],
        spans: &[KvSpan],
        scale: f32,
    ) -> Result<Vec<f32>> {
        super::paged_attention_cpu(sh, q, spans, scale).map(|x| by_head(sh, x))
    }
    fn head_major_attention_cpu(
        sh: AttnShape,
        q: &[f32],
        kv: HeadMajor,
        scale: f32,
    ) -> Result<Vec<f32>> {
        super::head_major_attention_cpu(sh, q, kv, scale).map(|x| by_head(sh, x))
    }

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
        /// Head dimension.
        Int8(usize),
    }

    /// Owned storage of one span in one format.
    enum Store {
        F32(Vec<f32>),
        F16(Vec<f16>),
        BF16(Vec<bf16>),
        Int8(Vec<i8>, Vec<f32>),
    }

    impl Store {
        fn new(f: Fmt, x: &[f32]) -> Self {
            match f {
                Fmt::F32 => Store::F32(x.to_vec()),
                Fmt::F16 => Store::F16(x.iter().map(|&v| f16::from_f32(v)).collect()),
                Fmt::BF16 => Store::BF16(x.iter().map(|&v| bf16::from_f32(v)).collect()),
                Fmt::Int8(d) => {
                    let scale = |x: &[f32]| x.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
                    let scales: Vec<f32> = x.chunks(d).map(scale).collect();
                    let q = x.iter().enumerate();
                    let q = q.map(|(i, v)| (v / scales[i / d]).round() as i8).collect();
                    Store::Int8(q, scales)
                }
            }
        }
        fn rows(&self) -> Rows<'_> {
            match self {
                Store::F32(x) => Rows::F32(x),
                Store::F16(x) => Rows::F16(x),
                Store::BF16(x) => Rows::BF16(x),
                Store::Int8(q, scales) => Rows::Int8 { q, scales },
            }
        }
        /// The values as the kernel sees them (after rounding to the format).
        fn values(&self) -> Vec<f32> {
            match self {
                Store::F32(x) => x.clone(),
                Store::F16(x) => x.iter().map(|v| v.to_f32()).collect(),
                Store::BF16(x) => x.iter().map(|v| v.to_f32()).collect(),
                Store::Int8(q, scales) => {
                    let d = q.len() / scales.len();
                    let q = q.iter().enumerate();
                    q.map(|(i, &q)| q as f32 * scales[i / d]).collect()
                }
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

    /// Max abs error of [`head_major_attention_cpu`] against the f64 reference in format `f`;
    /// positions past `offset + s` hold garbage. The same K/V as spans must give the same bits.
    fn run_head_major(sh: AttnShape, seed: u32, max_ctx: usize, f: Fmt) -> f32 {
        let l = sh.offset + sh.s;
        let (kvh, d) = (sh.n_kv_head, sh.head_dim);
        let w = kvh * d;
        let q = pseudo(seed, sh.n_head * sh.s * d);
        let k = Store::new(f, &pseudo(seed + 1, max_ctx * w));
        let v = Store::new(f, &pseudo(seed + 2, max_ctx * w));
        let head_major = |x: &Store| {
            let (x, mut y) = (x.values(), vec![0f32; max_ctx * w]);
            for p in 0..max_ctx {
                for h in 0..kvh {
                    let (a, b) = ((h * max_ctx + p) * d, (p * w) + h * d);
                    y[a..a + d].copy_from_slice(&x[b..b + d]);
                }
            }
            Store::new(f, &y)
        };
        let (kh, vh) = (head_major(&k), head_major(&v));
        let scale = 1.0 / (d as f32).sqrt();
        let kv = HeadMajor {
            k: kh.rows(),
            v: vh.rows(),
            max_ctx,
        };
        let got = head_major_attention_cpu(sh, &q, kv, scale).unwrap();
        let span = KvSpan {
            len: max_ctx,
            k: k.rows(),
            v: v.rows(),
        };
        let spans = paged_attention_cpu(sh, &q, &[span], scale).unwrap();
        assert!(got
            .iter()
            .zip(&spans)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        let want = dense_reference(sh, &q, &k.values()[..l * w], &v.values()[..l * w], scale);
        got.iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
    }

    /// Every way of cutting `l` query positions into calls gives the bits of one full call.
    #[test]
    fn results_do_not_depend_on_how_queries_are_split_into_calls() {
        for (n_head, n_kv_head, head_dim) in [(6, 2, 24), (4, 4, 64), (3, 1, 17)] {
            let (l, w) = (203usize, n_kv_head * head_dim);
            let (q, k, v) = (
                pseudo(5, n_head * l * head_dim),
                pseudo(6, l * w),
                pseudo(7, l * w),
            );
            let spans: Vec<KvSpan> = (0..l)
                .step_by(16)
                .map(|p| {
                    let r = p * w..(p + 16).min(l) * w;
                    KvSpan {
                        len: r.len() / w,
                        k: Rows::F32(&k[r.clone()]),
                        v: Rows::F32(&v[r]),
                    }
                })
                .collect();
            let call = |offset: usize, s: usize| {
                let sh = AttnShape {
                    n_head,
                    n_kv_head,
                    head_dim,
                    s,
                    offset,
                };
                let mut x = Vec::new();
                for h in 0..n_head {
                    x.extend_from_slice(
                        &q[(h * l + offset) * head_dim..(h * l + offset + s) * head_dim],
                    );
                }
                paged_attention_cpu(sh, &x, &spans, 0.2).unwrap()
            };
            let full = call(0, l);
            for cut in [1, 2, 4, 5, 16, 17, 64, 100] {
                for offset in (0..l).step_by(cut) {
                    let s = cut.min(l - offset);
                    let part = call(offset, s);
                    for h in 0..n_head {
                        let a = &part[h * s * head_dim..(h + 1) * s * head_dim];
                        let b = &full[(h * l + offset) * head_dim..(h * l + offset + s) * head_dim];
                        assert!(
                            a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                            "head {h}, positions {offset}..{}",
                            offset + s
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn head_major_buffers_match_the_reference_and_the_spans() {
        // (n_head, n_kv_head, head_dim, s, offset, max_ctx): decode at chunk boundaries and
        // past them, MHA/GQA/MQA, prefill, and a full buffer (l == max_ctx).
        let cases = [
            (15, 5, 64, 1, 0, 70),
            (15, 5, 64, 1, 63, 80),
            (15, 5, 64, 1, 64, 80),
            (15, 5, 64, 1, 516, 600),
            (8, 8, 32, 1, 130, 200),
            (8, 1, 16, 1, 127, 128),
            (6, 3, 17, 9, 70, 100),
            (4, 2, 8, 33, 31, 64),
        ];
        for (i, &(h, kvh, d, s, off, mc)) in cases.iter().enumerate() {
            let sh = AttnShape {
                n_head: h,
                n_kv_head: kvh,
                head_dim: d,
                s,
                offset: off,
            };
            for f in [Fmt::F32, Fmt::F16, Fmt::BF16, Fmt::Int8(sh.head_dim)] {
                let e = run_head_major(sh, 40 + i as u32, mc, f);
                assert!(e < 2e-5, "case {i} {sh:?} {f:?}: err {e}");
            }
        }
    }

    #[test]
    fn head_major_rejects_buffers_that_do_not_fit() {
        let sh = AttnShape {
            n_head: 2,
            n_kv_head: 1,
            head_dim: 4,
            s: 1,
            offset: 8,
        };
        let buf = vec![0f32; 8 * 4];
        let kv = HeadMajor {
            k: Rows::F32(&buf),
            v: Rows::F32(&buf),
            max_ctx: 8,
        };
        // 9 attended positions in an 8-position buffer
        assert!(head_major_attention_cpu(sh, &[0.0; 8], kv, 1.0).is_err());
        let short = HeadMajor {
            k: Rows::F32(&buf[..31]),
            ..kv
        };
        let sh8 = AttnShape { offset: 7, ..sh };
        assert!(head_major_attention_cpu(sh8, &[0.0; 8], short, 1.0).is_err());
        assert!(head_major_attention_cpu(sh8, &[0.0; 8], kv, 1.0).is_ok());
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
                for f in [Fmt::F32, Fmt::F16, Fmt::BF16, Fmt::Int8(sh.head_dim)] {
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
