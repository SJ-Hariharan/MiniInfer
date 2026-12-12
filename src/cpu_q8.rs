//! Register-tiled Q8_0 x Q8_0 matmul for x86-64 CPUs with AVX2 (MiniInfer's own kernel,
//! 2026-12-12).
//!
//! Why: on CPUs with AVX2 but without AVX-VNNI (most pre-2021 Intel desktops and servers, many
//! cloud VMs, all AMD before Zen 4), Candle 0.11.1 does not use its repacked x86 kernels for
//! Q8_0 (`repack_x86::select`) and falls back to `k_quants::matmul`, which computes every output
//! element as an independent 32-wide dot product: each weight block is re-read once per
//! activation row. Prefill then runs at about decode speed (Kaggle 4-vCPU Xeon, SmolLM2-360M:
//! 24.7 prefill vs 18.2 decode tok/s; llama.cpp 117.6 prefill, record c1).
//!
//! What: `Y = X * W^T` with `W` the GGUF Q8_0 weight (n rows of k/32 blocks of
//! `f16 d, [i8; 32] qs`, read in place, never copied) and `X` (m x k, f32) quantized to Q8_0
//! rows exactly as Candle's scalar `BlockQ8_0::from_float` does. A 4 x 3 register tile keeps
//! 12 f32x8 accumulators: each 32-byte weight block is loaded once per 4 activation rows and
//! each activation block once per 3 weight rows. Per block pair the int8 dot product uses the
//! sign trick (`sign` + `maddubs` + `madd`), exact for Q8_0 values in [-127, 127] (a pair sum is
//! at most 2 * 127 * 127 < 2^15), like Candle's own AVX2 `vec_dot_q8_0_q8_0`.
//!
//! Work is split over Candle's persistent `BarrierPool` (not rayon: rayon workers compete with
//! Candle's spinning pool threads, see `paged_attention.rs`), in (column tile, row tile) items.
//!
//! Selection: `MININFER_CPU_Q8_GEMM=off|prefill|all|force` (default `prefill`: x86-64 with AVX2
//! and FMA but neither AVX-VNNI nor AVX-512 VNNI, detected at run time, m >= 2 rows; with VNNI
//! Candle has its own tiled Q8_0 kernel). `all` also takes single-row (decode) products;
//! `force` is `all` without CPUID detection, only for testing under emulators that execute AVX2
//! but hide it from CPUID (Rosetta 2). Everything else goes to Candle's `QMatMul::forward`.

// The SIMD kernel and the in-place view of the weight bytes need `unsafe`; every block is
// confined to this module with its own SAFETY argument.
#![allow(unsafe_code)]

use std::sync::atomic::{AtomicU8, Ordering};

use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{DType, Result, Tensor};

const QK: usize = 32;
/// Tile: activation rows x weight rows per microkernel call.
#[cfg(target_arch = "x86_64")]
const RM: usize = 4;
#[cfg(target_arch = "x86_64")]
const RN: usize = 3;
/// Work item: this many activation rows x weight rows.
#[cfg(target_arch = "x86_64")]
const ITEM_M: usize = 16 * RM;
#[cfg(target_arch = "x86_64")]
const ITEM_N: usize = 32 * RN;

/// One Q8_0 block as stored in GGUF and in Candle's `BlockQ8_0` (`#[repr(C)]`, 34 bytes).
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Block {
    pub d: half::f16,
    pub qs: [i8; QK],
}
const _: () = assert!(std::mem::size_of::<Block>() == 34);
const _: () = assert!(std::mem::align_of::<Block>() == 2);

/// Which matmuls the kernel takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Off,
    /// m >= 2, AVX2 + FMA detected.
    Prefill,
    /// Every m, AVX2 + FMA detected.
    All,
    /// Every m, no detection (tests under Rosetta 2 only).
    Force,
}

static MODE_OVERRIDE: AtomicU8 = AtomicU8::new(0);

impl Mode {
    /// Overrides the environment for this process (`None` restores it); for tests and A/Bs.
    pub fn set_override(m: Option<Mode>) {
        let v = match m {
            None => 0,
            Some(Mode::Off) => 1,
            Some(Mode::Prefill) => 2,
            Some(Mode::All) => 3,
            Some(Mode::Force) => 4,
        };
        MODE_OVERRIDE.store(v, Ordering::Relaxed);
    }

    pub fn current() -> Mode {
        match MODE_OVERRIDE.load(Ordering::Relaxed) {
            1 => return Mode::Off,
            2 => return Mode::Prefill,
            3 => return Mode::All,
            4 => return Mode::Force,
            _ => {}
        }
        static ENV: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
        *ENV.get_or_init(|| match std::env::var("MININFER_CPU_Q8_GEMM").as_deref() {
            Ok("off") | Ok("0") => Mode::Off,
            Ok("all") => Mode::All,
            Ok("force") => Mode::Force,
            _ => Mode::Prefill,
        })
    }

    fn min_rows(self) -> usize {
        match self {
            Mode::Prefill => 2,
            _ => 1,
        }
    }
}

/// True when this process would run the AVX2 kernel for an `m`-row product.
pub fn kernel_available(m: usize) -> bool {
    let mode = Mode::current();
    mode != Mode::Off && m >= mode.min_rows() && simd_ok(mode)
}

/// `Prefill` and `All` take only CPUs with AVX2 + FMA where Candle has no tiled Q8_0 kernel:
/// with AVX-VNNI or AVX-512 VNNI, Candle 0.11.1 repacks Q8_0 weights and runs `vpdpbusd`
/// kernels (`repack_x86::select`), which this kernel does not try to beat.
#[cfg(target_arch = "x86_64")]
fn simd_ok(mode: Mode) -> bool {
    use std::is_x86_feature_detected as has;
    match mode {
        Mode::Off => false,
        Mode::Force => true,
        Mode::Prefill | Mode::All => {
            has!("avx2")
                && has!("fma")
                && !has!("avxvnni")
                && !(has!("avx512f") && has!("avx512vnni"))
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn simd_ok(_: Mode) -> bool {
    false
}

/// `w.forward(x)`, through the AVX2 kernel when it applies (see the module docs).
pub fn matmul(w: &QMatMul, x: &Tensor) -> Result<Tensor> {
    if let QMatMul::QTensor(q) = w {
        if let Some(y) = try_kernel(q, x)? {
            return Ok(y);
        }
    }
    candle_core::Module::forward(w, x)
}

fn try_kernel(q: &QTensor, x: &Tensor) -> Result<Option<Tensor>> {
    if q.dtype() != GgmlDType::Q8_0 || !q.device().is_cpu() || !x.device().is_cpu() {
        return Ok(None);
    }
    if x.dtype() != DType::F32 || !x.is_contiguous() || x.rank() < 1 {
        return Ok(None);
    }
    let Ok((n, k)) = q.shape().dims2() else {
        return Ok(None);
    };
    if k == 0 || !k.is_multiple_of(QK) || x.dims()[x.rank() - 1] != k {
        return Ok(None);
    }
    let m = x.elem_count() / k;
    if m == 0 || !kernel_available(m) {
        return Ok(None);
    }
    let bytes = q.data()?;
    let w = blocks_of(&bytes, n * (k / QK))?;
    let xs = x.flatten_all()?.to_vec1::<f32>()?;
    let mut y = vec![0f32; m * n];
    run(w, &xs, m, n, k, &mut y);
    let mut shape = x.dims().to_vec();
    *shape.last_mut().expect("rank >= 1") = n;
    Ok(Some(Tensor::from_vec(y, shape, x.device())?))
}

/// Reinterprets GGUF Q8_0 bytes as blocks (checks length and alignment).
pub fn blocks_of(bytes: &[u8], n_blocks: usize) -> Result<&[Block]> {
    if bytes.len() != n_blocks * std::mem::size_of::<Block>() {
        candle_core::bail!(
            "q8_0 weight holds {} bytes, expected {} blocks",
            bytes.len(),
            n_blocks
        );
    }
    if !(bytes.as_ptr() as usize).is_multiple_of(std::mem::align_of::<Block>()) {
        candle_core::bail!("q8_0 weight bytes are not 2-byte aligned");
    }
    // SAFETY: `Block` is `repr(C)` plain data (u16 + 32 x i8, every bit pattern valid), the
    // length and alignment were checked above, and the slice borrows `bytes`.
    Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const Block, n_blocks) })
}

/// Quantizes `xs` (a multiple of 32 values) to Q8_0 exactly like Candle's scalar
/// `BlockQ8_0::from_float` (the path Candle takes on x86-64): `d = amax / 127` stored as f16,
/// `q = round(x / d)` computed as `round(x * (1 / d))` with round-half-away-from-zero.
pub fn quantize_row(xs: &[f32], out: &mut [Block]) {
    assert_eq!(xs.len(), out.len() * QK);
    for (b, xs) in out.iter_mut().zip(xs.as_chunks::<QK>().0) {
        let amax = xs.iter().fold(0f32, |a, &x| a.max(x.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        b.d = half::f16::from_f32(d);
        for (q, &x) in b.qs.iter_mut().zip(xs) {
            *q = f32::round(x * id) as i8;
        }
    }
}

/// `y (m x n) = x (m x k) * w^T` with `w` as n rows of k/32 Q8_0 blocks: the AVX2 kernel when
/// the CPU (or [`Mode::Force`]) allows it, else [`matmul_ref`]. Does not consult the mode's
/// row threshold (callers decide).
pub fn run(w: &[Block], x: &[f32], m: usize, n: usize, k: usize, y: &mut [f32]) {
    let nb = k / QK;
    assert!(k.is_multiple_of(QK) && w.len() == n * nb && x.len() == m * k && y.len() == m * n);
    let mut xq = vec![
        Block {
            d: half::f16::ZERO,
            qs: [0; QK]
        };
        m * nb
    ];
    for (row, out) in x.chunks_exact(k).zip(xq.chunks_exact_mut(nb)) {
        quantize_row(row, out);
    }
    #[cfg(target_arch = "x86_64")]
    if simd_ok(Mode::current()) {
        let (items_m, items_n) = (m.div_ceil(ITEM_M), n.div_ceil(ITEM_N));
        let y_ptr = y.as_mut_ptr() as usize;
        let xq = &xq;
        candle_core::utils::barrier_pool().execute_chunked(items_m * items_n, |range| {
            for item in range {
                // column tile major: consecutive items of one worker share weight rows
                let (jt, it) = (item / items_m, item % items_m);
                let (i0, j0) = (it * ITEM_M, jt * ITEM_N);
                let (i1, j1) = ((i0 + ITEM_M).min(m), (j0 + ITEM_N).min(n));
                // SAFETY: items cover disjoint (row, column) ranges of `y`, so no two workers
                // write the same element; `y` outlives `execute_chunked`, which joins.
                unsafe { avx2::tile_range(w, xq, nb, n, i0..i1, j0..j1, y_ptr as *mut f32) };
            }
        });
        return;
    }
    ref_from_quantized(w, &xq, m, n, nb, y);
}

/// Portable reference: the same quantized operands, scalar f32 math with the same per-block
/// order (integer dot, then `+= d_w * d_x * dot`). The oracle for the AVX2 kernel.
pub fn matmul_ref(w: &[Block], x: &[f32], m: usize, n: usize, k: usize, y: &mut [f32]) {
    let nb = k / QK;
    assert!(k.is_multiple_of(QK) && w.len() == n * nb && x.len() == m * k && y.len() == m * n);
    let mut xq = vec![
        Block {
            d: half::f16::ZERO,
            qs: [0; QK]
        };
        m * nb
    ];
    for (row, out) in x.chunks_exact(k).zip(xq.chunks_exact_mut(nb)) {
        quantize_row(row, out);
    }
    ref_from_quantized(w, &xq, m, n, nb, y);
}

fn ref_from_quantized(w: &[Block], xq: &[Block], m: usize, n: usize, nb: usize, y: &mut [f32]) {
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0f32;
            for b in 0..nb {
                let (wb, xb) = (&w[j * nb + b], &xq[i * nb + b]);
                let dot: i32 = wb
                    .qs
                    .iter()
                    .zip(&xb.qs)
                    .map(|(&a, &c)| a as i32 * c as i32)
                    .sum();
                acc += wb.d.to_f32() * xb.d.to_f32() * dot as f32;
            }
            y[i * n + j] = acc;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{Block, RM, RN};
    use std::arch::x86_64::*;

    /// Computes `y[i][j]` for `i in rows`, `j in cols` (row stride `n`) in RM x RN tiles.
    ///
    /// # Safety
    /// AVX2 and FMA must be executable; `y` must point to an `m x n` f32 buffer containing the
    /// given ranges, and no other thread may write those elements concurrently.
    pub(super) unsafe fn tile_range(
        w: &[Block],
        xq: &[Block],
        nb: usize,
        n: usize,
        rows: std::ops::Range<usize>,
        cols: std::ops::Range<usize>,
        y: *mut f32,
    ) {
        assert!(cols.end * nb <= w.len() && rows.end * nb <= xq.len());
        let mut i = rows.start;
        while i < rows.end {
            let rm = (rows.end - i).min(RM);
            let mut j = cols.start;
            while j < cols.end {
                let rn = (cols.end - j).min(RN);
                let xr = &xq[i * nb..(i + rm) * nb];
                let wr = &w[j * nb..(j + rn) * nb];
                let mut out = [[0f32; RN]; RM];
                // SAFETY: caller guarantees AVX2/FMA; slices hold rm (rn) rows of nb blocks.
                unsafe {
                    match (rm, rn) {
                        (4, 3) => tile::<4, 3>(wr, xr, nb, &mut out),
                        (4, 2) => tile::<4, 2>(wr, xr, nb, &mut out),
                        (4, 1) => tile::<4, 1>(wr, xr, nb, &mut out),
                        (3, 3) => tile::<3, 3>(wr, xr, nb, &mut out),
                        (3, 2) => tile::<3, 2>(wr, xr, nb, &mut out),
                        (3, 1) => tile::<3, 1>(wr, xr, nb, &mut out),
                        (2, 3) => tile::<2, 3>(wr, xr, nb, &mut out),
                        (2, 2) => tile::<2, 2>(wr, xr, nb, &mut out),
                        (2, 1) => tile::<2, 1>(wr, xr, nb, &mut out),
                        (1, 3) => tile::<1, 3>(wr, xr, nb, &mut out),
                        (1, 2) => tile::<1, 2>(wr, xr, nb, &mut out),
                        _ => tile::<1, 1>(wr, xr, nb, &mut out),
                    }
                }
                for (a, row) in out.iter().enumerate().take(rm) {
                    for (b, v) in row.iter().enumerate().take(rn) {
                        // SAFETY: (i + a, j + b) lies inside the caller's ranges.
                        unsafe { *y.add((i + a) * n + j + b) = *v };
                    }
                }
                j += rn;
            }
            i += rm;
        }
    }

    /// One M x N tile over all `nb` blocks: `out[a][b] = sum_blk d_w d_x dot(w[b], x[a])`.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn tile<const M: usize, const N: usize>(
        w: &[Block],
        x: &[Block],
        nb: usize,
        out: &mut [[f32; RN]; RM],
    ) {
        debug_assert!(w.len() >= N * nb && x.len() >= M * nb);
        // SAFETY (whole body): AVX2/FMA enabled by the attribute and promised by the caller;
        // every unchecked index is below N * nb (weights) or M * nb (activations).
        unsafe {
            let ones = _mm256_set1_epi16(1);
            let mut acc = [[_mm256_setzero_ps(); N]; M];
            for blk in 0..nb {
                let mut wq = [_mm256_setzero_si256(); N];
                let mut wa = [_mm256_setzero_si256(); N];
                let mut wd = [0f32; N];
                for b in 0..N {
                    let wb = w.get_unchecked(b * nb + blk);
                    // SAFETY: a block's qs is 32 readable bytes; unaligned load.
                    wq[b] = _mm256_loadu_si256(wb.qs.as_ptr() as *const __m256i);
                    wa[b] = _mm256_sign_epi8(wq[b], wq[b]); // |w| as u8
                    wd[b] = wb.d.to_f32();
                }
                for (a, acc_row) in acc.iter_mut().enumerate() {
                    let xb = x.get_unchecked(a * nb + blk);
                    let xv = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
                    let xd = xb.d.to_f32();
                    for (b, acc_ab) in acc_row.iter_mut().enumerate() {
                        // x * sign(w): |w| (u8) * (x sign-adjusted) == w * x pairwise
                        let sx = _mm256_sign_epi8(xv, wq[b]);
                        let p16 = _mm256_maddubs_epi16(wa[b], sx);
                        let p32 = _mm256_madd_epi16(p16, ones);
                        let pf = _mm256_cvtepi32_ps(p32);
                        *acc_ab = _mm256_fmadd_ps(_mm256_set1_ps(wd[b] * xd), pf, *acc_ab);
                    }
                }
            }
            for (o, ac) in out.iter_mut().zip(&acc) {
                for (ov, av) in o.iter_mut().zip(ac) {
                    *ov = hsum(*av);
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    fn hsum(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps(v, 1);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        _mm_cvtss_f32(s)
    }
}
