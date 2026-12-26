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
//!    `acc[e] = sum over j ascending of w[j] * v[j][e]`; positions that no row of a block may see
//!    are skipped, which can change only the sign of a zero (removed at the end);
//! 3. chunks are folded into a running `(m, l, acc)` in ascending order, rescaled to the larger max.
//!
//! Computing several rows or keys at once ([`dots`], [`accumulate`]) interleaves these sums without
//! reordering any of them. Everything else (row tiles, which thread, where K/V are read) is free.

#![allow(clippy::needless_range_loop)] // parallel arrays of registers read better indexed
#![allow(unsafe_code)] // SIMD kernels; each is checked bit for bit against its portable twin.

use std::sync::OnceLock;

use crate::packed::Isa;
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
    Isa::current() != Isa::Scalar
}

/// Constants of [`exp_neg`]: minus ln 2 in two parts, and the polynomial.
const LN2_HIGH: f32 = -0.693_359_4;
const LN2_LOW: f32 = 2.121_944_4e-4;
const EXP_FIRST: f32 = 1.987_569_1e-4;
const EXP_REST: [f32; 7] = [
    1.398_199_9e-3,
    8.333_452e-3,
    4.166_579_6e-2,
    1.666_666_5e-1,
    0.5,
    1.0,
    1.0,
];

/// `exp(x)` for `x <= 0`, about 2 ulp, 0 below -87. Written without calls or lane-dependent tails so
/// that it vectorises and gives the same bits in and out of a vector. NaN stays NaN.
#[inline(always)]
pub(crate) fn exp_neg(x: f32) -> f32 {
    let y = if x < -87.0 { -87.0 } else { x };
    let n = (y * std::f32::consts::LOG2_E + 0.5).floor();
    let r = fma(n, LN2_HIGH, y);
    let r = fma(n, LN2_LOW, r);
    let mut p = EXP_FIRST;
    for c in EXP_REST {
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

    /// [`dots`]`::<4, 3>` with the pairs the other way round, `out[key][row]`. Its 24 sums, 6 key and 2 query vectors fill
    /// the 32 registers exactly; from intrinsics the compiler moves and spills them, which takes half as long again.
    #[inline(always)]
    pub fn scores(q: [&[f32]; 4], k: [&[f32]; 3], dp: usize) -> [[f32; 4]; 3] {
        assert!(dp > 0 && dp.is_multiple_of(8) && q.iter().chain(&k).all(|x| x.len() >= dp));
        let (a, b, c): (float32x4_t, float32x4_t, float32x4_t);
        // The sums of row r and key j are v(6r + 2j) for lanes 0..4 and v(6r + 2j + 1) for lanes 4..8.
        macro_rules! row {
            ($q:literal, $a:literal, $b:literal, $c:literal, $d:literal, $e:literal, $f:literal) => {
                concat!(
                    "ldp q30, q31, [{",
                    $q,
                    "}], #32\n",
                    "fmla v",
                    $a,
                    ".4s, v30.4s, v24.4s\n",
                    "fmla v",
                    $b,
                    ".4s, v31.4s, v25.4s\n",
                    "fmla v",
                    $c,
                    ".4s, v30.4s, v26.4s\n",
                    "fmla v",
                    $d,
                    ".4s, v31.4s, v27.4s\n",
                    "fmla v",
                    $e,
                    ".4s, v30.4s, v28.4s\n",
                    "fmla v",
                    $f,
                    ".4s, v31.4s, v29.4s\n",
                )
            };
        }
        // Halves together, then neighbours twice: `hsum` of four rows at once.
        macro_rules! reduce {
            ($a0:literal, $a1:literal, $b0:literal, $b1:literal, $c0:literal, $c1:literal, $d0:literal, $d1:literal) => {
                concat!(
                    "fadd v", $a0, ".4s, v", $a0, ".4s, v", $a1, ".4s\n", "fadd v", $b0, ".4s, v",
                    $b0, ".4s, v", $b1, ".4s\n", "fadd v", $c0, ".4s, v", $c0, ".4s, v", $c1,
                    ".4s\n", "fadd v", $d0, ".4s, v", $d0, ".4s, v", $d1, ".4s\n", "faddp v", $a0,
                    ".4s, v", $a0, ".4s, v", $b0, ".4s\n", "faddp v", $c0, ".4s, v", $c0, ".4s, v",
                    $d0, ".4s\n", "faddp v", $a0, ".4s, v", $a0, ".4s, v", $c0, ".4s\n",
                )
            };
        }
        // SAFETY: `dp / 8` rounds read 8 values each from all 7 rows, which hold `dp` by the assert.
        unsafe {
            std::arch::asm!(
                "movi v0.16b, #0", "movi v1.16b, #0", "movi v2.16b, #0", "movi v3.16b, #0",
                "movi v4.16b, #0", "movi v5.16b, #0", "movi v6.16b, #0", "movi v7.16b, #0",
                "movi v8.16b, #0", "movi v9.16b, #0", "movi v10.16b, #0", "movi v11.16b, #0",
                "movi v12.16b, #0", "movi v13.16b, #0", "movi v14.16b, #0", "movi v15.16b, #0",
                "movi v16.16b, #0", "movi v17.16b, #0", "movi v18.16b, #0", "movi v19.16b, #0",
                "movi v20.16b, #0", "movi v21.16b, #0", "movi v22.16b, #0", "movi v23.16b, #0",
                "2:",
                "ldp q24, q25, [{k0}], #32",
                "ldp q26, q27, [{k1}], #32",
                "ldp q28, q29, [{k2}], #32",
                row!("q0", "0", "1", "2", "3", "4", "5"),
                row!("q1", "6", "7", "8", "9", "10", "11"),
                "subs {n}, {n}, #1",
                row!("q2", "12", "13", "14", "15", "16", "17"),
                row!("q3", "18", "19", "20", "21", "22", "23"),
                "b.ne 2b",
                reduce!("0", "1", "6", "7", "12", "13", "18", "19"),
                reduce!("2", "3", "8", "9", "14", "15", "20", "21"),
                reduce!("4", "5", "10", "11", "16", "17", "22", "23"),
                n = inout(reg) dp / 8 => _,
                q0 = inout(reg) q[0].as_ptr() => _,
                q1 = inout(reg) q[1].as_ptr() => _,
                q2 = inout(reg) q[2].as_ptr() => _,
                q3 = inout(reg) q[3].as_ptr() => _,
                k0 = inout(reg) k[0].as_ptr() => _,
                k1 = inout(reg) k[1].as_ptr() => _,
                k2 = inout(reg) k[2].as_ptr() => _,
                out("v0") a, out("v2") b, out("v4") c,
                out("v1") _, out("v3") _, out("v5") _, out("v6") _, out("v7") _, out("v8") _,
                out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _,
                out("v15") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _,
                out("v21") _, out("v22") _, out("v23") _, out("v24") _, out("v25") _, out("v26") _,
                out("v27") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                options(readonly, nostack)
            );
            let mut out = [[0f32; 4]; 3];
            vst1q_f32(out[0].as_mut_ptr(), a);
            vst1q_f32(out[1].as_mut_ptr(), b);
            vst1q_f32(out[2].as_mut_ptr(), c);
            out
        }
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

/// The inner loops in 512-bit registers, which hold two groups of eight lanes. The order of additions is that of the portable versions.
#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::{avx2, J, R};
    use std::arch::x86_64::*;

    /// [`super::scores`] for twice as many keys: the eight lanes of key `2 * p` in the lower half of a register, those of the next key in
    /// the upper half.
    #[inline]
    #[target_feature(enable = "avx2,fma,avx512f")]
    pub fn scores(q: [&[f32]; R], k: [&[f32]; 2 * J], dp: usize) -> [[f32; R]; 2 * J] {
        assert!(dp.is_multiple_of(8) && q.iter().chain(&k).all(|x| x.len() >= dp));
        let mut acc = [[_mm512_setzero_ps(); J]; R];
        // SAFETY (this loop): lanes `e..e + 8` are below `dp`, in bounds by the assert.
        for e in (0..dp).step_by(8) {
            let eight = |x: &[f32]| unsafe { _mm256_castps_pd(_mm256_loadu_ps(x.as_ptr().add(e))) };
            let kv: [__m512; J] = std::array::from_fn(|p| {
                let low = _mm512_castpd256_pd512(eight(k[2 * p]));
                _mm512_castpd_ps(_mm512_insertf64x4::<1>(low, eight(k[2 * p + 1])))
            });
            for r in 0..R {
                let qv = _mm512_castpd_ps(_mm512_broadcast_f64x4(eight(q[r])));
                for p in 0..J {
                    acc[r][p] = _mm512_fmadd_ps(qv, kv[p], acc[r][p]);
                }
            }
        }
        // `hsum` of all eight sums of a pair of keys at once. In quarters of a register, `a` is key 0 and `b` key 1:
        // row r is [a0-3, a4-7, b0-3, b4-7].
        let mut out = [[0f32; R]; 2 * J];
        for p in 0..J {
            // [a, b] of row r, then [a, b] of row s, with lanes i and i + 4 added.
            let halves = |r: __m512, s: __m512| {
                _mm512_add_ps(
                    _mm512_shuffle_f32x4::<0b10_00_10_00>(r, s),
                    _mm512_shuffle_f32x4::<0b11_01_11_01>(r, s),
                )
            };
            // Neighbouring lanes added, those of `x` before those of `y` in each quarter.
            let neighbours = |x: __m512, y: __m512| {
                _mm512_add_ps(
                    _mm512_shuffle_ps::<0b10_00_10_00>(x, y),
                    _mm512_shuffle_ps::<0b11_01_11_01>(x, y),
                )
            };
            let x = neighbours(halves(acc[0][p], acc[1][p]), halves(acc[2][p], acc[3][p]));
            // Quarters: key 0 of rows 0 and 2, key 1 of rows 0 and 2, key 0 of rows 1 and 3, key 1 of rows 1 and 3.
            let x = neighbours(x, x);
            let order = _mm512_setr_epi32(0, 8, 1, 9, 4, 12, 5, 13, 0, 0, 0, 0, 0, 0, 0, 0);
            let mut two = [0f32; 2 * R];
            // SAFETY: `two` is 8 floats.
            unsafe {
                _mm256_storeu_ps(
                    two.as_mut_ptr(),
                    _mm512_castps512_ps256(_mm512_permutexvar_ps(order, x)),
                )
            };
            out[2 * p].copy_from_slice(&two[..R]);
            out[2 * p + 1].copy_from_slice(&two[R..]);
        }
        out
    }

    /// [`super::exp_neg`] of sixteen values.
    #[inline]
    #[target_feature(enable = "avx512f")]
    pub fn exp_neg(x: __m512) -> __m512 {
        let low = _mm512_set1_ps(-87.0);
        let tiny = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(x, low);
        let y = _mm512_mask_blend_ps(tiny, x, low);
        let n = _mm512_mul_ps(y, _mm512_set1_ps(std::f32::consts::LOG2_E));
        let n = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(
            _mm512_add_ps(n, _mm512_set1_ps(0.5)),
        );
        let r = _mm512_fmadd_ps(n, _mm512_set1_ps(super::LN2_HIGH), y);
        let r = _mm512_fmadd_ps(n, _mm512_set1_ps(super::LN2_LOW), r);
        let mut p = _mm512_set1_ps(super::EXP_FIRST);
        for c in super::EXP_REST {
            p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
        }
        let two_n = _mm512_add_epi32(_mm512_cvttps_epi32(n), _mm512_set1_epi32(127));
        _mm512_maskz_mul_ps(
            !tiny,
            p,
            _mm512_castsi512_ps(_mm512_slli_epi32::<23>(two_n)),
        )
    }

    /// The step from scores to weights in [`super::chunk_state_in`], for pairs of pairs of keys; returns how many pairs that were.
    #[inline]
    #[target_feature(enable = "avx512f")]
    pub fn weights(
        pairs: &mut [[f32; 2 * R]],
        from: &[f32; 2 * R],
        lanes: &mut [[f32; 2 * R]; 4],
    ) -> usize {
        let (fours, _) = pairs.as_flattened_mut().as_chunks_mut::<16>();
        let (halves, _) = lanes.as_flattened_mut().as_chunks_mut::<16>();
        // SAFETY (all blocks): `from` is 8 floats, the others 16.
        let from = unsafe {
            _mm512_castpd_ps(_mm512_broadcast_f64x4(_mm256_loadu_pd(
                from.as_ptr().cast(),
            )))
        };
        let mut sums = [_mm512_setzero_ps(); 2];
        for (i, w) in fours.iter_mut().enumerate() {
            let x = exp_neg(_mm512_sub_ps(unsafe { _mm512_loadu_ps(w.as_ptr()) }, from));
            sums[i % 2] = _mm512_add_ps(sums[i % 2], x);
            unsafe { _mm512_storeu_ps(w.as_mut_ptr(), x) };
        }
        for (h, s) in halves.iter_mut().zip(sums) {
            unsafe { _mm512_storeu_ps(h.as_mut_ptr(), s) };
        }
        2 * fours.len()
    }

    /// All `dp` dims of [`super::accumulate_ref`] for `R` rows.
    #[inline]
    #[target_feature(enable = "avx2,fma,avx512f")]
    pub fn accumulate(w: &[[f32; R]], v: &[f32], dp: usize, acc: &mut [f32]) {
        let mut e = 0;
        while e < dp {
            e += match dp - e {
                64.. => slab::<4>(w, v, dp, e, acc),
                32.. => slab::<2>(w, v, dp, e, acc),
                16.. => slab::<1>(w, v, dp, e, acc),
                _ => {
                    avx2::accumulate::<1>(w, v, dp, e, acc);
                    8
                }
            };
        }
    }

    /// Dims `e0..e0 + 16 * N`; returns their number.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn slab<const N: usize>(
        w: &[[f32; R]],
        v: &[f32],
        dp: usize,
        e0: usize,
        acc: &mut [f32],
    ) -> usize {
        assert!(e0 + 16 * N <= dp && v.len() >= w.len() * dp && acc.len() >= R * dp);
        let mut a = [[_mm512_setzero_ps(); N]; R];
        for (j, wj) in w.iter().enumerate() {
            // SAFETY: row `j < w.len()` of `v` holds `e0..e0 + 16 * N`, by the assert.
            let x: [__m512; N] = std::array::from_fn(|i| unsafe {
                _mm512_loadu_ps(v.as_ptr().add(j * dp + e0 + 16 * i))
            });
            for r in 0..R {
                let wv = _mm512_set1_ps(wj[r]);
                for i in 0..N {
                    a[r][i] = _mm512_fmadd_ps(wv, x[i], a[r][i]);
                }
            }
        }
        for (r, row) in a.iter().enumerate() {
            for (i, x) in row.iter().enumerate() {
                // SAFETY: row `r < R` of `acc` holds `e0..e0 + 16 * N`, by the assert.
                unsafe { _mm512_storeu_ps(acc.as_mut_ptr().add(r * dp + e0 + 16 * i), *x) };
            }
        }
        16 * N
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

/// [`dots`] of `R` rows and `J` keys as `out[key][row]`.
#[inline(always)]
fn scores<const AVX2: bool>(q: [&[f32]; R], k: [&[f32]; J], dp: usize) -> [[f32; R]; J] {
    #[cfg(target_arch = "aarch64")]
    return neon::scores(q, k, dp);
    #[cfg(not(target_arch = "aarch64"))]
    {
        let d = dots::<AVX2, R, J>(q, k, dp);
        std::array::from_fn(|j| std::array::from_fn(|r| d[r][j]))
    }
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

/// K/V of one chunk as `n x dp` zero-padded f32 rows.
struct Scratch {
    k: Vec<f32>,
    v: Vec<f32>,
}

/// One chunk of `n` keys against `q` (`rows x dp`); row `r` sees its first `visible(r)` keys.
#[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
fn chunk_state(
    isa: Isa,
    q: &[f32],
    s: &mut Scratch,
    n: usize,
    scale: f32,
    visible: &dyn Fn(usize) -> usize,
    out: &mut State,
) {
    let dp = q.len() / out.m.len();
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx512 {
        #[target_feature(enable = "avx2,fma,avx512f")]
        fn chunk_state_avx512(
            q: &[f32],
            s: &mut Scratch,
            n: usize,
            dp: usize,
            scale: f32,
            visible: &dyn Fn(usize) -> usize,
            out: &mut State,
        ) {
            chunk_state_in::<true, true>(q, s, n, dp, scale, visible, out)
        }
        // SAFETY: `isa` comes from `Isa::supported`.
        return unsafe { chunk_state_avx512(q, s, n, dp, scale, visible, out) };
    }
    #[cfg(target_arch = "x86_64")]
    if isa != Isa::Scalar {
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
            chunk_state_in::<true, false>(q, s, n, dp, scale, visible, out)
        }
        // SAFETY: as above.
        return unsafe { chunk_state_avx2(q, s, n, dp, scale, visible, out) };
    }
    chunk_state_in::<false, false>(q, s, n, dp, scale, visible, out)
}

/// `AVX2` and `AVX512` select the kernels; the caller checked for the features.
#[inline(always)]
fn chunk_state_in<const AVX2: bool, const AVX512: bool>(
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
        let vis: [usize; R] = std::array::from_fn(|r| visible(row(r)).min(n));
        // Keys that no row of the block may see are left out: they would add `0 * v`.
        let seen = vis.into_iter().max().unwrap_or(0);
        let key = |j: usize| &s.k[j * dp..(j + 1) * dp];
        // Scores, then weights: `[key][row]`.
        let mut w = [[f32::NEG_INFINITY; R]; CHUNK];
        let mut j = 0;
        #[cfg(target_arch = "x86_64")]
        while AVX512 && j + 2 * J <= seen {
            // SAFETY: the caller checked for the features.
            let d = unsafe { avx512::scores(qs, std::array::from_fn(|i| key(j + i)), dp) };
            w[j..j + 2 * J].copy_from_slice(&d);
            j += 2 * J;
        }
        while j + J <= seen {
            let d = scores::<AVX2>(qs, std::array::from_fn(|i| key(j + i)), dp);
            w[j..j + J].copy_from_slice(&d);
            j += J;
        }
        while j < seen {
            let d = dots::<AVX2, R, 1>(qs, [key(j)], dp);
            w[j] = d.map(|[x]| x);
            j += 1;
        }
        for r in 0..R {
            w[vis[r]..seen]
                .iter_mut()
                .for_each(|w| w[r] = f32::NEG_INFINITY);
        }
        // Two keys at a time (8 values), and whole such pairs: the rest of `w` is minus infinity, so its weight is 0.
        let pairs = &mut w.as_flattened_mut().as_chunks_mut::<{ 2 * R }>().0[..seen.div_ceil(2)];
        let mut m = [f32::NEG_INFINITY; 2 * R];
        for w in pairs.iter_mut() {
            for i in 0..2 * R {
                w[i] *= scale;
                m[i] = m[i].max(w[i]);
            }
        }
        let m: [f32; R] = std::array::from_fn(|r| m[r].max(m[R + r]));
        // A row that sees nothing keeps m = -inf and gets no weights.
        let from: [f32; 2 * R] =
            std::array::from_fn(|i| if vis[i % R] > 0 { m[i % R] } else { 0.0 });
        let mut lanes = [[0f32; 2 * R]; 4];
        let done = 0;
        #[cfg(target_arch = "x86_64")]
        let done = match AVX512 {
            // SAFETY: the caller checked for the features.
            true => unsafe { avx512::weights(pairs, &from, &mut lanes) },
            false => done,
        };
        for (p, w) in pairs.iter_mut().enumerate().skip(done) {
            for i in 0..2 * R {
                w[i] = exp_neg(w[i] - from[i]);
                lanes[p % 4][i] += w[i];
            }
        }
        for r in 0..nr {
            out.m[r0 + r] = m[r];
            // Lane i adds up keys i, i + 8, ..
            out.l[r0 + r] = hsum(&std::array::from_fn(|i| lanes[i / 2][i % 2 * R + r]));
        }
        let add_up = |acc: &mut [f32]| {
            #[cfg(target_arch = "x86_64")]
            if AVX512 {
                // SAFETY: the caller checked for the features.
                return unsafe { avx512::accumulate(&w[..seen], &s.v, dp, acc) };
            }
            accumulate::<AVX2>(&w[..seen], &s.v, dp, acc)
        };
        let acc = &mut out.acc[r0 * dp..(r0 + nr) * dp];
        if nr == R {
            add_up(acc);
        } else {
            let mut all = [0f32; R * MAX_DP];
            add_up(&mut all[..R * dp]);
            acc.copy_from_slice(&all[..nr * dp]);
        }
    }
}

/// Largest supported head dimension.
pub const MAX_DP: usize = 512;

/// Reads K or V rows of one chunk; see [`attention`].
pub(crate) type Load<'a> = dyn Fn(bool, usize, usize, usize, &mut [f32]) + Sync + 'a;

/// Causal grouped-query attention. `load(want_v, kv_head, p0, n, out)` writes K (or V) of positions
/// `p0..p0 + n` as rows of `head_dim.next_multiple_of(8)` f32 values, leaving the padding alone.
/// `q` is `(n_head, s, head_dim)`; returns `(s, n_head, head_dim)`. `shape` is already validated.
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
    let isa = Isa::current();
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
        chunk_state(isa, q, sx, n, scale, &visible, out);
    };
    // Few query rows: parallel over chunks (split-K). Many: parallel over row tiles.
    let split_k = s <= 4;
    let parts = if split_k { n_chunks } else { s.div_ceil(TILE) };
    let bounds = |t: usize| (t * TILE, ((t + 1) * TILE).min(s));
    let mut out = vec![0f32; n_head * s * d];
    // Writes the finished rows of `state` (query positions `i0..i1` of KV head `kh`).
    let finish = |state: &State, kh: usize, i0: usize, i1: usize, out: &RowsOut| {
        for r in 0..g * (i1 - i0) {
            let (h, i) = (kh * g + r / (i1 - i0), i0 + r % (i1 - i0));
            // l >= 1: a row always sees its own position, and the max contributes exp(0).
            let inv = 1.0 / state.l[r];
            // SAFETY: each (head, position) belongs to one task.
            let o = unsafe { out.row(i * n_head + h) };
            for (o, a) in o.iter_mut().zip(&state.acc[r * dp..]) {
                // Adding 0 turns -0 into +0. Without it, the sign of a sum of products that all vanished could depend on
                // whether keys that the row may not see were left out or added as 0.
                *o = a * inv + 0.0;
            }
        }
    };
    let rows_out = RowsOut {
        p: out.as_mut_ptr(),
        rows: n_head * s,
        d,
    };
    let slots: Vec<OnceLock<State>> = (0..if split_k { n_kv_head * parts } else { 0 })
        .map(|_| OnceLock::new())
        .collect();
    candle_core::utils::barrier_pool().execute_chunked(n_kv_head * parts, |range| {
        let mut sx = scratch();
        for task in range {
            if split_k {
                let (kh, c) = (task / parts, task % parts);
                let mut one = State::new(g * s, dp);
                run(kh, 0, s, c, &queries(kh, 0, s), &mut sx, &mut one);
                let _ = slots[task].set(one);
                continue;
            }
            // Later rows see more keys: the longest tasks first, so that the threads finish together.
            let (kh, (i0, i1)) = (task % n_kv_head, bounds(parts - 1 - task / n_kv_head));
            let (rows, qx) = (g * (i1 - i0), queries(kh, i0, i1));
            let (mut one, mut total) = (State::new(rows, dp), State::new(rows, dp));
            for c in 0..(offset + i1).div_ceil(CHUNK) {
                run(kh, i0, i1, c, &qx, &mut sx, &mut one);
                total.fold(&one, dp);
            }
            finish(&total, kh, i0, i1, &rows_out);
        }
    });
    let mut done = slots
        .into_iter()
        .map(|x| x.into_inner().expect("every task runs once"));
    for kh in 0..if split_k { n_kv_head } else { 0 } {
        let mut total = State::new(g * s, dp);
        for one in done.by_ref().take(n_chunks) {
            total.fold(&one, dp);
        }
        finish(&total, kh, 0, s, &rows_out);
    }
    out
}

/// The output, written by several threads, each its own rows of `d` values.
struct RowsOut {
    p: *mut f32,
    rows: usize,
    d: usize,
}
// SAFETY: the pointer is only used through `row`, whose contract excludes sharing.
unsafe impl Sync for RowsOut {}

impl RowsOut {
    /// # Safety
    /// The buffer is alive and nothing else uses row `i` meanwhile.
    #[allow(clippy::mut_from_ref)]
    unsafe fn row(&self, i: usize) -> &mut [f32] {
        assert!(i < self.rows);
        // SAFETY: in bounds by the assert, exclusive by the caller.
        unsafe { std::slice::from_raw_parts_mut(self.p.add(i * self.d), self.d) }
    }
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
            let block = scores::<true>(qs, ks, dp);
            for r in 0..R {
                for j in 0..J {
                    // one row against one key, by the definition
                    let one = dots_ref::<1, 1>([qs[r]], [row("k", j)], dp)[0][0];
                    assert_eq!(
                        many[r][j].to_bits(),
                        one.to_bits(),
                        "dp {dp} row {r} key {j}"
                    );
                    assert_eq!(block[j][r].to_bits(), one.to_bits(), "block, dp {dp}");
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

    /// Every build of the chunk kernel that this CPU runs gives the bits of the portable one.
    #[test]
    fn chunk_kernels_equal_the_portable_build() {
        let rows = 7;
        for (dp, n) in [8, 40, 64, 120, 128]
            .into_iter()
            .flat_map(|dp| [1, 7, 13, CHUNK].map(|n| (dp, n)))
        {
            let q = noise(1, rows * dp);
            let run = |isa: Isa, visible: &dyn Fn(usize) -> usize| -> Vec<u32> {
                let mut s = Scratch {
                    k: noise(2, CHUNK * dp),
                    v: noise(3, CHUNK * dp),
                };
                let mut st = State::new(rows, dp);
                chunk_state(isa, &q, &mut s, n, 0.05, visible, &mut st);
                let mut sum = State::new(rows, dp);
                for _ in 0..2 {
                    match isa {
                        Isa::Scalar => sum.fold_in(&st, dp),
                        _ => sum.fold(&st, dp),
                    }
                    st.m.iter_mut().for_each(|m| *m += 0.3);
                }
                let all = sum.m.iter().chain(&sum.l).chain(&sum.acc);
                all.map(|x| x.to_bits()).collect()
            };
            // Rows that see nothing, a part or all of the chunk; and all rows all of it.
            let (some, all) = (|r: usize| r * 11, |_: usize| CHUNK);
            for visible in [&some as &dyn Fn(usize) -> usize, &all] {
                let want = run(Isa::Scalar, visible);
                for isa in Isa::supported() {
                    assert!(run(isa, visible) == want, "{isa:?}, dp {dp}, n {n}");
                }
            }
        }
    }

    /// Sixteen exponentials at once are the bits of one, also at the ends of the range.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn wide_exp_equals_the_portable_one() {
        if !Isa::supported().contains(&Isa::Avx512) {
            eprintln!("no AVX-512: not tested");
            return;
        }
        #[target_feature(enable = "avx512f")]
        fn wide(x: &[f32; 16]) -> [f32; 16] {
            use std::arch::x86_64::*;
            let mut y = [0f32; 16];
            // SAFETY: both are 16 floats.
            unsafe {
                _mm512_storeu_ps(y.as_mut_ptr(), avx512::exp_neg(_mm512_loadu_ps(x.as_ptr())))
            };
            y
        }
        let mut xs: Vec<f32> = (0..200_000).map(|i| -(i as f32) * 4.5e-4).collect();
        xs.extend([
            -0.0,
            f32::NEG_INFINITY,
            -87.0,
            (-87f32).next_down(),
            (-87f32).next_up(),
            -1e30,
            -f32::MIN_POSITIVE,
        ]);
        for x in xs
            .as_chunks::<16>()
            .0
            .iter()
            .chain([xs.last_chunk::<16>().expect("many")])
        {
            // SAFETY: checked above.
            let y = unsafe { wide(x) };
            for (x, y) in x.iter().zip(y) {
                assert_eq!(y.to_bits(), exp_neg(*x).to_bits(), "exp({x})");
            }
        }
    }
}
