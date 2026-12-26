//! f16 -> f32 for slices. The conversion is exact, so how it is done cannot change a result.
//!
//! `half`'s slice conversion calls a function that is not inlined for every 4 (Arm) or 8 (x86) values,
//! which made it the most expensive part of attention over an f16 cache.
#![allow(unsafe_code)] // SIMD loops; checked against the scalar conversion for every f16 value.
use half::f16;

/// Writes `x` to `out`, which has the same length.
#[inline]
pub(crate) fn f16_to_f32(x: &[f16], out: &mut [f32]) {
    assert_eq!(x.len(), out.len());
    #[cfg(target_arch = "aarch64")]
    let done = neon(x, out);
    #[cfg(target_arch = "x86_64")]
    let done = if std::arch::is_x86_feature_detected!("f16c") {
        // SAFETY: the CPU has F16C, and with it AVX.
        unsafe { f16c(x, out) }
    } else {
        0
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let done = 0;
    for (o, v) in out[done..].iter_mut().zip(&x[done..]) {
        *o = v.to_f32();
    }
}

/// Converts whole groups of 8 and returns how many values that was.
#[cfg(target_arch = "aarch64")]
#[inline]
fn neon(x: &[f16], out: &mut [f32]) -> usize {
    use std::arch::{aarch64::*, asm};
    for (x, o) in x.as_chunks::<8>().0.iter().zip(out.as_chunks_mut::<8>().0) {
        // SAFETY: `x` and `o` hold 8 values each. FCVTL from half precision is part of the
        // Advanced SIMD baseline of AArch64 (only half-precision arithmetic is optional).
        unsafe {
            let h = vld1q_u16(x.as_ptr().cast());
            let (lo, hi): (float32x4_t, float32x4_t);
            asm!(
                "fcvtl {lo:v}.4s, {h:v}.4h",
                "fcvtl2 {hi:v}.4s, {h:v}.8h",
                h = in(vreg) h,
                lo = out(vreg) lo,
                hi = lateout(vreg) hi,
                options(pure, nomem, nostack, preserves_flags)
            );
            vst1q_f32(o.as_mut_ptr(), lo);
            vst1q_f32(o.as_mut_ptr().add(4), hi);
        }
    }
    x.len() / 8 * 8
}

/// Converts whole groups of 8 and returns how many values that was.
///
/// # Safety
/// The CPU must support F16C.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
unsafe fn f16c(x: &[f16], out: &mut [f32]) -> usize {
    use std::arch::x86_64::*;
    for (x, o) in x.as_chunks::<8>().0.iter().zip(out.as_chunks_mut::<8>().0) {
        // SAFETY: `x` and `o` hold 8 values each; the caller vouches for F16C.
        unsafe {
            let h = _mm_loadu_si128(x.as_ptr().cast());
            _mm256_storeu_ps(o.as_mut_ptr(), _mm256_cvtph_ps(h));
        }
    }
    x.len() / 8 * 8
}

/// Writes `x` to `out`, rounded to the nearest f16 (ties to even) like `half`, and returns whether every result is finite.
pub(crate) fn f32_to_f16(x: &[f32], out: &mut [f16]) -> bool {
    assert_eq!(x.len(), out.len());
    let mut done = 0;
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::{aarch64::*, asm};
        for (x, o) in x.as_chunks::<8>().0.iter().zip(out.as_chunks_mut::<8>().0) {
            // SAFETY: `x` and `o` hold 8 values each; FCVTN is in the baseline like FCVTL above.
            unsafe {
                let (lo, hi) = (vld1q_f32(x.as_ptr()), vld1q_f32(x.as_ptr().add(4)));
                let h: uint16x8_t;
                asm!(
                    "fcvtn {h:v}.4h, {lo:v}.4s",
                    "fcvtn2 {h:v}.8h, {hi:v}.4s",
                    lo = in(vreg) lo,
                    hi = in(vreg) hi,
                    h = out(vreg) h,
                    options(pure, nomem, nostack, preserves_flags)
                );
                vst1q_u16(o.as_mut_ptr().cast(), h);
            }
            done += 8;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("f16c") {
        #[target_feature(enable = "avx,f16c")]
        fn f16c(x: &[f32], out: &mut [f16]) -> usize {
            use std::arch::x86_64::*;
            for (x, o) in x.as_chunks::<8>().0.iter().zip(out.as_chunks_mut::<8>().0) {
                // SAFETY: `x` and `o` hold 8 values each.
                unsafe {
                    let h =
                        _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(x.as_ptr()));
                    _mm_storeu_si128(o.as_mut_ptr().cast(), h);
                }
            }
            x.len() / 8 * 8
        }
        // SAFETY: the CPU has F16C, and with it AVX.
        done = unsafe { f16c(x, out) };
    }
    for (o, v) in out[done..].iter_mut().zip(&x[done..]) {
        *o = f16::from_f32(*v);
    }
    // Without an early exit, so that the loop vectorizes. An exponent of all ones is infinite or NaN.
    out.iter()
        .fold(true, |ok, x| ok & (x.to_bits() & 0x7c00 != 0x7c00))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_f16_value_converts_exactly() {
        // 65536 values in runs of 61, so both the 8-wide loop and the remainder see many of them.
        let all: Vec<f16> = (0..=u16::MAX).map(f16::from_bits).collect();
        for shift in 0..8 {
            for x in all[shift..].chunks(61) {
                let mut y = vec![0f32; x.len()];
                f16_to_f32(x, &mut y);
                for (&x, &y) in x.iter().zip(&y) {
                    if x.is_nan() {
                        assert!(y.is_nan(), "{:#x}", x.to_bits());
                    } else {
                        assert_eq!(
                            y.to_bits(),
                            x.to_f32_const().to_bits(),
                            "{:#x}",
                            x.to_bits()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn narrowing_rounds_like_half() {
        // Every f16 value, the points halfway to the next one, and their neighbours.
        let mut x: Vec<f32> = Vec::new();
        for b in 0..=u16::MAX {
            let (a, next) = (f16::from_bits(b), f16::from_bits(b.wrapping_add(1)));
            if a.is_finite() && next.is_finite() && b != 0x7fff {
                let mid = (a.to_f32() + next.to_f32()) / 2.0;
                let near = |d: i32| f32::from_bits((mid.to_bits() as i32 + d) as u32);
                x.extend([a.to_f32(), mid, near(1), near(-1)]);
            }
        }
        x.extend([65519.0, -65519.0, 1e-30, -1e-30, 0.0, -0.0, 1e-45]);
        for shift in 0..8 {
            let mut out = vec![f16::ONE; x.len() - shift];
            assert!(f32_to_f16(&x[shift..], &mut out));
            for (x, y) in x[shift..].iter().zip(&out) {
                assert_eq!(y.to_bits(), f16::from_f32(*x).to_bits(), "{x:e}");
            }
        }
        for bad in [65520.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            for at in 0..11 {
                let mut x = [1f32; 11];
                x[at] = bad;
                assert!(!f32_to_f16(&x, &mut [f16::ZERO; 11]), "{bad} at {at}");
            }
        }
    }
}
