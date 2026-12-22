//! CPU attention whose result for a query row depends only on that row and on the K/V values of
//! the positions it may see: not on how many rows share the call, how the prompt was chunked, how
//! the K/V are laid out, or the thread count.
//!
//! # The arithmetic of one row (what must not change with scheduling)
//!
//! Positions are grouped into chunks of [`CHUNK`] by **absolute** position. For a query row:
//!
//! 1. `score[j] = scale * hsum(sum over e of q[e] * k[j][e])`, accumulated in 8 lanes over `e`
//!    (rows are zero-padded to a multiple of 8 dims), lanes reduced in a fixed order;
//! 2. per chunk: `m` = max visible score, `w[j] = exp(score[j] - m)` with `w[j] = 0` for positions
//!    the row may not see, `l = sum w` in 8 lanes over the zero-padded chunk, and
//!    `acc[e] = sum over j ascending of w[j] * v[j][e]`;
//! 3. chunks are folded into a running `(m, l, acc)` in ascending order, rescaled to the larger max.
//!
//! Computing several rows or keys at once ([`dots`], [`accumulate`]) interleaves these sums without
//! reordering any of them. Everything else (row tiles, which thread, where K/V are read) is free.

#![allow(clippy::needless_range_loop)] // parallel arrays of registers read better indexed
#![allow(unsafe_code)] // SIMD kernels; each is checked bit for bit against its portable twin.

use std::sync::OnceLock;

use crate::paged_attention::AttnShape;

/// Positions per softmax chunk.
pub const CHUNK: usize = 64;
/// Query positions per prefill task.
const TILE: usize = 16;
/// Query rows and keys per dot-product block (4 x 3 pairs, 2 vectors each, fit 24 registers).
pub(crate) const R: usize = 4;
pub(crate) const J: usize = 3;

/// `a * b + c`, rounded once. An instruction on aarch64 and in the AVX2 + FMA builds of the kernels
/// below; without those it is a slow library call with the same result.
#[inline(always)]
pub(crate) fn fma(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

/// Whether to run the builds of the kernels for AVX2 + FMA.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn use_avx2() -> bool {
    crate::packed::Isa::current() != crate::packed::Isa::Scalar
}

/// `exp(x)` for `x <= 0`, about 2 ulp, 0 below -87. Written without calls or lane-dependent tails so
/// that it vectorises and gives the same bits in and out of a vector. NaN stays NaN.
#[inline(always)]
fn exp_neg(x: f32) -> f32 {
    let y = if x < -87.0 { -87.0 } else { x };
    let n = (y * std::f32::consts::LOG2_E + 0.5).floor();
    let r = fma(n, -0.693_359_4, y);
    let r = fma(n, 2.121_944_4e-4, r);
    let mut p = 1.987_569_1e-4;
    for c in [
        1.398_199_9e-3,
        8.333_452e-3,
        4.166_579_6e-2,
        1.666_666_5e-1,
        0.5,
        1.0,
        1.0,
    ] {
        p = fma(p, r, c);
    }
    let two_n = f32::from_bits(((n as i32 + 127) as u32) << 23);
    if x < -87.0 {
        0.0
    } else {
        p * two_n
    }
}

/// Lane reduction shared by scores and weight sums.
#[inline(always)]
fn hsum(a: &[f32; 8]) -> f32 {
    let b = [a[0] + a[4], a[1] + a[5], a[2] + a[6], a[3] + a[7]];
    (b[0] + b[1]) + (b[2] + b[3])
}

/// Dot products of `NR` query rows with `NJ` keys, all padded to `dp` (a multiple of 8). Portable
/// definition; the SIMD modules have the same arithmetic.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[inline(always)]
fn dots_ref<const NR: usize, const NJ: usize>(
    q: [&[f32]; NR],
    k: [&[f32]; NJ],
    dp: usize,
) -> [[f32; NJ]; NR] {
    let q = q.map(|x| x[..dp].as_chunks::<8>().0);
    let k = k.map(|x| x[..dp].as_chunks::<8>().0);
    let mut acc = [[[0f32; 8]; NJ]; NR];
    for e in 0..dp / 8 {
        for r in 0..NR {
            for j in 0..NJ {
                for i in 0..8 {
                    acc[r][j][i] = fma(q[r][e][i], k[j][e][i], acc[r][j][i]);
                }
            }
        }
    }
    acc.map(|row| row.map(|a| hsum(&a)))
}

/// `acc[r] = sum over j ascending of w[j][r] * v[j]` for `NR` rows over dims `e0..e0 + S`. Portable
/// definition; the SIMD modules have the same arithmetic.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[inline(always)]
fn accumulate_ref<const NR: usize, const S: usize>(
    w: &[[f32; NR]],
    v: &[f32],
    dp: usize,
    e0: usize,
    acc: &mut [f32],
) {
    let mut a = [[0f32; S]; NR];
    for (wj, vj) in w.iter().zip(v.chunks_exact(dp)) {
        let vj: &[f32; S] = vj[e0..e0 + S].try_into().expect("slab");
        for r in 0..NR {
            for i in 0..S {
                a[r][i] = fma(wj[r], vj[i], a[r][i]);
            }
        }
    }
    for (r, x) in a.iter().enumerate() {
        acc[r * dp + e0..r * dp + e0 + S].copy_from_slice(x);
    }
}

/// The two inner loops with NEON intrinsics (baseline on aarch64). LLVM spills the accumulators of
/// the portable versions, which costs about 5x.
#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{J, R};
    use std::arch::aarch64::*;

    /// [`super::dots_ref`], `NR <= R`, `NJ <= J`.
    #[inline(always)]
    pub fn dots<const NR: usize, const NJ: usize>(
        q: [&[f32]; NR],
        k: [&[f32]; NJ],
        dp: usize,
    ) -> [[f32; NJ]; NR] {
        const { assert!(NR <= R && NJ <= J) };
        assert!(dp.is_multiple_of(8) && q.iter().chain(&k).all(|x| x.len() >= dp));
        let mut out = [[0f32; NJ]; NR];
        // SAFETY: every load reads lanes `e..e + 4` with `e + 4 <= dp`, in bounds by the assert.
        unsafe {
            let mut acc = [[[vdupq_n_f32(0.0); 2]; NJ]; NR];
            for e in (0..dp).step_by(8) {
                for h in 0..2 {
                    let kv: [float32x4_t; NJ] =
                        std::array::from_fn(|j| vld1q_f32(k[j].as_ptr().add(e + 4 * h)));
                    for r in 0..NR {
                        let qv = vld1q_f32(q[r].as_ptr().add(e + 4 * h));
                        for j in 0..NJ {
                            acc[r][j][h] = vfmaq_f32(acc[r][j][h], qv, kv[j]);
                        }
                    }
                }
            }
            for r in 0..NR {
                for j in 0..NJ {
                    let b = vaddq_f32(acc[r][j][0], acc[r][j][1]);
                    let c = vpaddq_f32(b, b);
                    out[r][j] = vpadds_f32(vget_low_f32(c));
                }
            }
        }
        out
    }

    /// [`super::accumulate_ref`]`::<R, S>` with `S = 4 * N`.
    #[inline(always)]
    pub fn accumulate<const N: usize>(
        w: &[[f32; R]],
        v: &[f32],
        dp: usize,
        e0: usize,
        acc: &mut [f32],
    ) {
        assert!(e0 + 4 * N <= dp && v.len() >= w.len() * dp && acc.len() >= R * dp);
        // SAFETY: rows `j < w.len()` of `v` and `r < R` of `acc` are `dp` long and hold
        // `e0..e0 + 4 * N`, by the assert.
        unsafe {
            let mut a = [[vdupq_n_f32(0.0); N]; R];
            for (j, wj) in w.iter().enumerate() {
                let wv = vld1q_f32(wj.as_ptr());
                let p = v.as_ptr().add(j * dp + e0);
                let x: [float32x4_t; N] = std::array::from_fn(|i| vld1q_f32(p.add(4 * i)));
                for i in 0..N {
                    a[0][i] = vfmaq_laneq_f32::<0>(a[0][i], x[i], wv);
                    a[1][i] = vfmaq_laneq_f32::<1>(a[1][i], x[i], wv);
                    a[2][i] = vfmaq_laneq_f32::<2>(a[2][i], x[i], wv);
                    a[3][i] = vfmaq_laneq_f32::<3>(a[3][i], x[i], wv);
                }
            }
            for (r, row) in a.iter().enumerate() {
                for (i, x) in row.iter().enumerate() {
                    vst1q_f32(acc.as_mut_ptr().add(r * dp + e0 + 4 * i), *x);
                }
            }
        }
    }
}

/// The same two loops with AVX2 + FMA.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{hsum, J, R};
    use std::arch::x86_64::*;

    /// [`super::dots_ref`], `NR <= R`, `NJ <= J`.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub fn dots<const NR: usize, const NJ: usize>(
        q: [&[f32]; NR],
        k: [&[f32]; NJ],
        dp: usize,
    ) -> [[f32; NJ]; NR] {
        const { assert!(NR <= R && NJ <= J) };
        assert!(dp.is_multiple_of(8) && q.iter().chain(&k).all(|x| x.len() >= dp));
        let mut acc = [[_mm256_setzero_ps(); NJ]; NR];
        for e in (0..dp).step_by(8) {
            // SAFETY: lanes `e..e + 8` are below `dp`, in bounds by the assert.
            let kv: [__m256; NJ] =
                std::array::from_fn(|j| unsafe { _mm256_loadu_ps(k[j].as_ptr().add(e)) });
            for r in 0..NR {
                // SAFETY: as above.
                let qv = unsafe { _mm256_loadu_ps(q[r].as_ptr().add(e)) };
                for j in 0..NJ {
                    acc[r][j] = _mm256_fmadd_ps(qv, kv[j], acc[r][j]);
                }
            }
        }
        let mut out = [[0f32; NJ]; NR];
        for r in 0..NR {
            for j in 0..NJ {
                let mut a = [0f32; 8];
                // SAFETY: `a` is 8 floats.
                unsafe { _mm256_storeu_ps(a.as_mut_ptr(), acc[r][j]) };
                out[r][j] = hsum(&a);
            }
        }
        out
    }

    /// [`super::accumulate_ref`]`::<R, S>` with `S = 8 * N`.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub fn accumulate<const N: usize>(
        w: &[[f32; R]],
        v: &[f32],
        dp: usize,
        e0: usize,
        acc: &mut [f32],
    ) {
        assert!(e0 + 8 * N <= dp && v.len() >= w.len() * dp && acc.len() >= R * dp);
        let mut a = [[_mm256_setzero_ps(); N]; R];
        for (j, wj) in w.iter().enumerate() {
            // SAFETY: row `j < w.len()` of `v` holds `e0..e0 + 8 * N`, by the assert.
            let x: [__m256; N] = std::array::from_fn(|i| unsafe {
                _mm256_loadu_ps(v.as_ptr().add(j * dp + e0 + 8 * i))
            });
            for r in 0..R {
                let wv = _mm256_set1_ps(wj[r]);
                for i in 0..N {
                    a[r][i] = _mm256_fmadd_ps(wv, x[i], a[r][i]);
                }
            }
        }
        for (r, row) in a.iter().enumerate() {
            for (i, x) in row.iter().enumerate() {
                // SAFETY: row `r < R` of `acc` holds `e0..e0 + 8 * N`, by the assert.
                unsafe { _mm256_storeu_ps(acc.as_mut_ptr().add(r * dp + e0 + 8 * i), *x) };
            }
        }
    }
}

/// Dot products over the first `dp` (a multiple of 8) values. Each is the same function of its two
/// rows whatever `NR`, `NJ` and `AVX2` are.
///
/// `AVX2 = true` must only be used by callers built for (and checked for) AVX2 + FMA.
#[inline(always)]
pub(crate) fn dots<const AVX2: bool, const NR: usize, const NJ: usize>(
    q: [&[f32]; NR],
    k: [&[f32]; NJ],
    dp: usize,
) -> [[f32; NJ]; NR] {
    #[cfg(target_arch = "aarch64")]
    return neon::dots::<NR, NJ>(q, k, dp);
    #[cfg(target_arch = "x86_64")]
    if AVX2 {
        // SAFETY: the caller checked for the features.
        return unsafe { avx2::dots::<NR, NJ>(q, k, dp) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    dots_ref::<NR, NJ>(q, k, dp)
}

/// All `dp` dims of [`accumulate_ref`] for `R` rows; `AVX2` as for [`dots`].
#[inline(always)]
fn accumulate<const AVX2: bool>(w: &[[f32; R]], v: &[f32], dp: usize, acc: &mut [f32]) {
    let wide = dp - dp % 16;
    let mut slab = |e: usize, last: bool| {
        #[cfg(target_arch = "aarch64")]
        match last {
            false => neon::accumulate::<4>(w, v, dp, e, acc),
            true => neon::accumulate::<2>(w, v, dp, e, acc),
        }
        #[cfg(target_arch = "x86_64")]
        if AVX2 {
            // SAFETY: the caller checked for the features.
            unsafe {
                match last {
                    false => avx2::accumulate::<2>(w, v, dp, e, acc),
                    true => avx2::accumulate::<1>(w, v, dp, e, acc),
                }
            }
            return;
        }
        #[cfg(not(target_arch = "aarch64"))]
        match last {
            false => accumulate_ref::<R, 16>(w, v, dp, e, acc),
            true => accumulate_ref::<R, 8>(w, v, dp, e, acc),
        }
    };
    (0..wide).step_by(16).for_each(|e| slab(e, false));
    if wide < dp {
        slab(wide, true);
    }
}

/// Softmax state of some query rows: over one chunk, or folded over all chunks so far.
struct State {
    m: Vec<f32>,
    l: Vec<f32>,
    /// `rows x dp`
    acc: Vec<f32>,
}

impl State {
    fn new(rows: usize, dp: usize) -> Self {
        State {
            m: vec![f32::NEG_INFINITY; rows],
            l: vec![0.0; rows],
            acc: vec![0.0; rows * dp],
        }
    }

    /// Folds the next chunk in. Rows that see nothing of it (`m = -inf`) are left untouched.
    fn fold(&mut self, c: &State, dp: usize) {
        #[cfg(target_arch = "x86_64")]
        if use_avx2() {
            #[target_feature(enable = "avx2,fma")]
            fn fold_avx2(s: &mut State, c: &State, dp: usize) {
                s.fold_in(c, dp)
            }
            // SAFETY: `use_avx2` checks for the features.
            return unsafe { fold_avx2(self, c, dp) };
        }
        self.fold_in(c, dp)
    }

    #[inline(always)]
    fn fold_in(&mut self, c: &State, dp: usize) {
        for r in 0..c.m.len() {
            if c.m[r] == f32::NEG_INFINITY {
                continue;
            }
            let a = &mut self.acc[r * dp..(r + 1) * dp];
            let b = &c.acc[r * dp..(r + 1) * dp];
            if self.m[r] == f32::NEG_INFINITY {
                (self.m[r], self.l[r]) = (c.m[r], c.l[r]);
                a.copy_from_slice(b);
                continue;
            }
            let m = self.m[r].max(c.m[r]);
            let (fa, fb) = (exp_neg(self.m[r] - m), exp_neg(c.m[r] - m));
            self.l[r] = fma(self.l[r], fa, c.l[r] * fb);
            for (x, y) in a.iter_mut().zip(b) {
                *x = fma(*x, fa, y * fb);
            }
            self.m[r] = m;
        }
    }
}

/// K/V of one chunk as `n x dp` zero-padded f32 rows, plus per-task work space.
struct Scratch {
    k: Vec<f32>,
    v: Vec<f32>,
    w: Vec<[f32; R]>,
}

/// One chunk of `n` keys against `q` (`rows x dp`); row `r` sees its first `visible(r)` keys.
fn chunk_state(
    q: &[f32],
    s: &mut Scratch,
    n: usize,
    dp: usize,
    scale: f32,
    visible: &dyn Fn(usize) -> usize,
    out: &mut State,
) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2() {
        #[target_feature(enable = "avx2,fma")]
        fn chunk_state_avx2(
            q: &[f32],
            s: &mut Scratch,
            n: usize,
            dp: usize,
            scale: f32,
            visible: &dyn Fn(usize) -> usize,
            out: &mut State,
        ) {
            chunk_state_in::<true>(q, s, n, dp, scale, visible, out)
        }
        // SAFETY: `use_avx2` checks for the features.
        return unsafe { chunk_state_avx2(q, s, n, dp, scale, visible, out) };
    }
    chunk_state_in::<false>(q, s, n, dp, scale, visible, out)
}

#[inline(always)]
fn chunk_state_in<const AVX2: bool>(
    q: &[f32],
    s: &mut Scratch,
    n: usize,
    dp: usize,
    scale: f32,
    visible: &dyn Fn(usize) -> usize,
    out: &mut State,
) {
    let rows = out.m.len();
    for r0 in (0..rows).step_by(R) {
        let nr = R.min(rows - r0);
        // A short last block repeats its last row; the copies are not written back.
        let row = |r: usize| (r0 + r).min(rows - 1);
        let qs: [&[f32]; R] = std::array::from_fn(|r| &q[row(r) * dp..(row(r) + 1) * dp]);
        let mut sc = [[f32::NEG_INFINITY; CHUNK]; R];
        let key = |j: usize| &s.k[j * dp..(j + 1) * dp];
        let mut j = 0;
        while j + J <= n {
            let d = dots::<AVX2, R, J>(qs, std::array::from_fn(|i| key(j + i)), dp);
            for r in 0..R {
                sc[r][j..j + J].copy_from_slice(&d[r]);
            }
            j += J;
        }
        while j < n {
            let d = dots::<AVX2, R, 1>(qs, [key(j)], dp);
            for r in 0..R {
                sc[r][j] = d[r][0];
            }
            j += 1;
        }
        s.w.iter_mut().for_each(|x| *x = [0.0; R]);
        for r in 0..R {
            let vis = visible(row(r)).min(n);
            let x = &mut sc[r];
            x[vis..].fill(f32::NEG_INFINITY);
            x[..vis].iter_mut().for_each(|x| *x *= scale);
            let m = x[..vis].iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut lanes = [0f32; 8];
            if vis > 0 {
                x.iter_mut().for_each(|x| *x = exp_neg(*x - m));
                for c in x.as_chunks::<8>().0 {
                    for i in 0..8 {
                        lanes[i] += c[i];
                    }
                }
                for (wj, x) in s.w.iter_mut().zip(x.iter()) {
                    wj[r] = *x;
                }
            }
            if r < nr {
                out.m[r0 + r] = m;
                out.l[r0 + r] = hsum(&lanes);
            }
        }
        let mut acc = [0f32; R * MAX_DP];
        accumulate::<AVX2>(&s.w[..n], &s.v, dp, &mut acc);
        out.acc[r0 * dp..(r0 + nr) * dp].copy_from_slice(&acc[..nr * dp]);
    }
}

/// Largest supported head dimension.
pub const MAX_DP: usize = 512;

/// Reads K or V rows of one chunk; see [`attention`].
pub(crate) type Load<'a> = dyn Fn(bool, usize, usize, usize, &mut [f32]) + Sync + 'a;

/// Causal grouped-query attention. `load(want_v, kv_head, p0, n, out)` writes K (or V) of positions
/// `p0..p0 + n` as rows of `head_dim.next_multiple_of(8)` f32 values, leaving the padding alone.
/// `q` is `(n_head, s, head_dim)`; returns the same shape. `shape` is already validated.
pub(crate) fn attention(shape: AttnShape, q: &[f32], scale: f32, load: &Load) -> Vec<f32> {
    let AttnShape {
        n_head,
        n_kv_head,
        head_dim: d,
        s,
        offset,
    } = shape;
    let (l, g, dp) = (offset + s, n_head / n_kv_head, d.next_multiple_of(8));
    let n_chunks = l.div_ceil(CHUNK);
    // Rows of query positions i0..i1 for KV head `kh`: `g` heads x (i1 - i0) positions.
    let queries = |kh: usize, i0: usize, i1: usize| {
        let mut x = vec![0f32; g * (i1 - i0) * dp];
        for (r, row) in x.chunks_exact_mut(dp).enumerate() {
            let (h, i) = (kh * g + r / (i1 - i0), i0 + r % (i1 - i0));
            row[..d].copy_from_slice(&q[(h * s + i) * d..(h * s + i + 1) * d]);
        }
        x
    };
    let scratch = || Scratch {
        k: vec![0.0; CHUNK * dp],
        v: vec![0.0; CHUNK * dp],
        w: vec![[0.0; R]; CHUNK],
    };
    let run = |kh: usize,
               i0: usize,
               i1: usize,
               c: usize,
               q: &[f32],
               sx: &mut Scratch,
               out: &mut State| {
        let p0 = c * CHUNK;
        let n = CHUNK.min(l - p0);
        load(false, kh, p0, n, &mut sx.k);
        load(true, kh, p0, n, &mut sx.v);
        let visible = |r: usize| (offset + i0 + r % (i1 - i0) + 1).saturating_sub(p0);
        chunk_state(q, sx, n, dp, scale, &visible, out);
    };
    // Few query rows: parallel over chunks (split-K). Many: parallel over row tiles.
    let split_k = s <= 4;
    let (n_tiles, per_tile) = if split_k {
        (1, s)
    } else {
        (s.div_ceil(TILE), TILE)
    };
    let bounds = |t: usize| (t * per_tile, ((t + 1) * per_tile).min(s));
    let parts = if split_k { n_chunks } else { n_tiles };
    let slots: Vec<OnceLock<State>> = (0..n_kv_head * parts).map(|_| OnceLock::new()).collect();
    candle_core::utils::barrier_pool().execute_chunked(slots.len(), |range| {
        let mut sx = scratch();
        for task in range {
            let (kh, part) = (task / parts, task % parts);
            let (i0, i1) = bounds(if split_k { 0 } else { part });
            let (rows, qx) = (g * (i1 - i0), queries(kh, i0, i1));
            let mut one = State::new(rows, dp);
            let state = if split_k {
                run(kh, i0, i1, part, &qx, &mut sx, &mut one);
                one
            } else {
                let mut total = State::new(rows, dp);
                for c in 0..(offset + i1).div_ceil(CHUNK) {
                    run(kh, i0, i1, c, &qx, &mut sx, &mut one);
                    total.fold(&one, dp);
                }
                total
            };
            let _ = slots[task].set(state);
        }
    });
    let mut done = slots
        .into_iter()
        .map(|x| x.into_inner().expect("every task runs once"));
    let mut out = vec![0f32; n_head * s * d];
    for kh in 0..n_kv_head {
        for t in 0..n_tiles {
            let (i0, i1) = bounds(t);
            let state = if split_k {
                let mut total = State::new(g * s, dp);
                for one in done.by_ref().take(n_chunks) {
                    total.fold(&one, dp);
                }
                total
            } else {
                done.next().expect("one state per tile")
            };
            for r in 0..g * (i1 - i0) {
                let (h, i) = (kh * g + r / (i1 - i0), i0 + r % (i1 - i0));
                // l >= 1: a row always sees its own position, and the max contributes exp(0).
                let inv = 1.0 / state.l[r];
                let o = &mut out[(h * s + i) * d..(h * s + i + 1) * d];
                for (o, a) in o.iter_mut().zip(&state.acc[r * dp..]) {
                    *o = a * inv;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_is_accurate_and_the_same_alone_and_in_a_loop() {
        let xs: Vec<f32> = (0..200_000).map(|i| -(i as f32) * 4.5e-4).collect();
        let mut ys = xs.clone();
        ys.iter_mut().for_each(|x| *x = exp_neg(*x));
        for (&x, &y) in xs.iter().zip(&ys) {
            assert_eq!(y.to_bits(), exp_neg(std::hint::black_box(x)).to_bits());
            let want = (x as f64).exp();
            let ok = if x < -87.0 {
                y == 0.0
            } else {
                ((y as f64 - want) / want).abs() < 3e-7
            };
            assert!(ok, "exp({x}) = {y}, want {want}");
        }
        assert_eq!(
            (exp_neg(0.0), exp_neg(-0.0), exp_neg(f32::NEG_INFINITY)),
            (1.0, 1.0, 0.0)
        );
        assert!(exp_neg(f32::NAN).is_nan());
    }

    fn noise(seed: u32, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32 + 0.5) * 12.9898 + seed as f32).sin() * 3.7)
            .collect()
    }

    #[test]
    fn blocked_kernels_equal_their_portable_definitions_bit_for_bit() {
        for dp in [8usize, 16, 24, 64, 128] {
            let (q, k, v) = (noise(1, R * dp), noise(2, J * dp), noise(3, CHUNK * dp));
            let row = |x: &'static str, r: usize| match x {
                "q" => &q[r * dp..(r + 1) * dp],
                _ => &k[r * dp..(r + 1) * dp],
            };
            let qs: [&[f32]; R] = std::array::from_fn(|r| row("q", r));
            let ks: [&[f32]; J] = std::array::from_fn(|j| row("k", j));
            #[cfg(target_arch = "x86_64")]
            if !use_avx2() {
                eprintln!("no AVX2 + FMA: SIMD kernels not tested");
                return;
            }
            let many = dots::<true, R, J>(qs, ks, dp);
            for r in 0..R {
                for j in 0..J {
                    // one row against one key, by the definition
                    let one = dots_ref::<1, 1>([qs[r]], [row("k", j)], dp)[0][0];
                    assert_eq!(
                        many[r][j].to_bits(),
                        one.to_bits(),
                        "dp {dp} row {r} key {j}"
                    );
                }
            }
            for n in [1, 5, CHUNK] {
                let w: Vec<[f32; R]> = noise(4, n * R).as_chunks::<R>().0.to_vec();
                let mut got = vec![0f32; R * dp];
                accumulate::<true>(&w, &v, dp, &mut got);
                for r in 0..R {
                    for e in 0..dp {
                        let want = (0..n).fold(0f32, |a, j| fma(w[j][r], v[j * dp + e], a));
                        assert_eq!(
                            got[r * dp + e].to_bits(),
                            want.to_bits(),
                            "dp {dp} n {n} row {r} dim {e}"
                        );
                    }
                }
            }
        }
    }

    /// The build of the chunk kernel this CPU runs gives the bits of the portable one.
    #[test]
    fn chunk_kernel_equals_the_portable_build() {
        let (rows, dp) = (7, 40);
        let q = noise(1, rows * dp);
        for n in [1, 13, CHUNK] {
            let mut out: Vec<Vec<u32>> = Vec::new();
            for portable in [false, true] {
                let mut s = Scratch {
                    k: noise(2, CHUNK * dp),
                    v: noise(3, CHUNK * dp),
                    w: vec![[0.0; R]; CHUNK],
                };
                let mut st = State::new(rows, dp);
                let visible = |r: usize| r * 11;
                let f = if portable {
                    chunk_state_in::<false>
                } else {
                    chunk_state
                };
                f(&q, &mut s, n, dp, 0.05, &visible, &mut st);
                let mut sum = State::new(rows, dp);
                for _ in 0..2 {
                    if portable {
                        sum.fold_in(&st, dp);
                    } else {
                        sum.fold(&st, dp);
                    }
                    st.m.iter_mut().for_each(|m| *m += 0.3);
                }
                let all = sum.m.iter().chain(&sum.l).chain(&sum.acc);
                out.push(all.map(|x| x.to_bits()).collect());
            }
            assert!(out[0] == out[1], "n = {n}");
        }
    }
}
