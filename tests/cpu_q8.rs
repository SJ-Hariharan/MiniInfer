//! The x86 AVX2 Q8_0 matmul (`mininfer::cpu_q8`) against an f64 oracle and Candle.
//!
//! On aarch64 only the portable reference and the dispatcher's fallback run. On x86-64 the
//! AVX2 kernel runs when the CPU reports AVX2+FMA, or under `MININFER_CPU_Q8_GEMM=force` (the
//! way to test it under Rosetta 2, which executes AVX2 but hides it from CPUID).

use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{Device, Module, Tensor};
use mininfer::cpu_q8::{self, Block, Mode};

/// The mode override is process-wide; tests that set it hold this lock.
static MODE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Deterministic pseudo-random values in [-1, 1).
fn rand_vec(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn weight(n: usize, k: usize, seed: u64) -> QTensor {
    let w = Tensor::from_vec(rand_vec(n * k, seed), (n, k), &Device::Cpu).unwrap();
    QTensor::quantize(&w, GgmlDType::Q8_0).unwrap()
}

/// A quantized `QMatMul` regardless of `CANDLE_DEQUANTIZE_ALL` (which makes
/// `QMatMul::from_qtensor` dequantize, so the kernel would never engage).
fn qmatmul(q: QTensor) -> QMatMul {
    QMatMul::QTensor(std::sync::Arc::new(q))
}

fn activations(m: usize, k: usize, seed: u64) -> Vec<f32> {
    let mut x = rand_vec(m * k, seed);
    if m > 2 {
        x[k..2 * k].iter_mut().for_each(|v| *v = 0.0); // an all-zero row (d = 0)
        x[2 * k] = 300.0; // an outlier that flattens its block
    }
    x
}

/// f64 dot products of the same quantized operands.
fn oracle(w: &[Block], x: &[f32], m: usize, n: usize, k: usize) -> Vec<f64> {
    let nb = k / 32;
    let mut xq = vec![
        Block {
            d: half::f16::ZERO,
            qs: [0; 32]
        };
        m * nb
    ];
    for (row, out) in x.chunks_exact(k).zip(xq.chunks_exact_mut(nb)) {
        cpu_q8::quantize_row(row, out);
    }
    let mut y = vec![0f64; m * n];
    for i in 0..m {
        for j in 0..n {
            y[i * n + j] = (0..nb)
                .map(|b| {
                    let (wb, xb) = (&w[j * nb + b], &xq[i * nb + b]);
                    let dot: i64 = wb
                        .qs
                        .iter()
                        .zip(&xb.qs)
                        .map(|(&a, &c)| a as i64 * c as i64)
                        .sum();
                    wb.d.to_f64() * xb.d.to_f64() * dot as f64
                })
                .sum();
        }
    }
    y
}

fn check(got: &[f32], want: &[f64], what: &str) {
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let tol = 1e-3 * (1.0 + w.abs());
        assert!(
            (g as f64 - w).abs() <= tol,
            "{what}: element {i}: got {g}, want {w}"
        );
    }
}

const MS: [usize; 9] = [1, 2, 3, 4, 5, 7, 8, 17, 129];
const NS: [usize; 7] = [1, 3, 4, 5, 64, 97, 960];
const KS: [usize; 3] = [32, 960, 2048];

#[test]
fn reference_matches_f64_oracle() {
    for (si, &m) in MS.iter().enumerate() {
        for &n in &NS {
            for &k in &KS {
                let q = weight(n, k, 7 + si as u64);
                let bytes = q.data().unwrap();
                let w = cpu_q8::blocks_of(&bytes, n * k / 32).unwrap();
                let x = activations(m, k, 99 + n as u64);
                let mut y = vec![0f32; m * n];
                cpu_q8::matmul_ref(w, &x, m, n, k, &mut y);
                check(&y, &oracle(w, &x, m, n, k), &format!("ref m{m} n{n} k{k}"));
            }
        }
    }
}

#[test]
fn off_mode_is_candle_exactly() {
    let _g = MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    Mode::set_override(Some(Mode::Off));
    let (m, n, k) = (5, 64, 960);
    let q = weight(n, k, 3);
    let x = Tensor::from_vec(activations(m, k, 4), (1, m, k), &Device::Cpu).unwrap();
    let qm = qmatmul(q);
    let a = cpu_q8::matmul(&qm, &x)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let b = qm
        .forward(&x)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    Mode::set_override(None);
    assert_eq!(a, b);
}

#[test]
fn rejects_misaligned_or_short_weight_bytes() {
    let q = weight(4, 64, 1);
    let bytes = q.data().unwrap();
    assert!(cpu_q8::blocks_of(&bytes, 4 * 2 + 1).is_err());
    let mut v = vec![0u8; bytes.len() + 1];
    v[1..].copy_from_slice(&bytes);
    let off = if (v.as_ptr() as usize).is_multiple_of(2) {
        &v[1..]
    } else {
        &v[..bytes.len()]
    };
    assert!(cpu_q8::blocks_of(off, 8).is_err());
}

/// The AVX2 kernel, forced (works under Rosetta 2), against the f64 oracle, the scalar
/// reference and Candle's `QMatMul::forward`, through the public dispatcher.
#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_kernel_matches_oracle_reference_and_candle() {
    let _g = MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    Mode::set_override(Some(Mode::Force));
    let mut skipped = 0usize;
    for (si, &m) in MS.iter().enumerate() {
        for &n in &NS {
            for &k in &KS {
                let q = weight(n, k, 11 + si as u64);
                let x = activations(m, k, 5 + k as u64);
                let want = {
                    let bytes = q.data().unwrap();
                    let w = cpu_q8::blocks_of(&bytes, n * k / 32).unwrap();
                    let mut r = vec![0f32; m * n];
                    cpu_q8::matmul_ref(w, &x, m, n, k, &mut r);
                    check(&r, &oracle(w, &x, m, n, k), "ref");
                    (oracle(w, &x, m, n, k), r)
                };
                let xt = Tensor::from_vec(x.clone(), (m, k), &Device::Cpu).unwrap();
                let qm = qmatmul(q);
                let got = cpu_q8::matmul(&qm, &xt).unwrap();
                assert_eq!(got.dims(), &[m, n]);
                let got = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                let what = format!("avx2 m{m} n{n} k{k}");
                check(&got, &want.0, &what);
                let r64: Vec<f64> = want.1.iter().map(|&v| v as f64).collect();
                check(&got, &r64, &format!("{what} vs ref"));
                Mode::set_override(Some(Mode::Off));
                let candle = qm
                    .forward(&xt)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                Mode::set_override(Some(Mode::Force));
                if candle_quantizes_activations_as_q8_0(n, k) {
                    let c64: Vec<f64> = candle.iter().map(|&v| v as f64).collect();
                    check(&got, &c64, &format!("{what} vs candle"));
                } else {
                    skipped += 1;
                }
            }
        }
    }
    if skipped > 0 {
        eprintln!(
            "Candle comparison skipped for {skipped} shapes: this CPU has AVX-VNNI/AVX512-VNNI and \
             Candle runs those shapes through its repacked kernel with BlockQ8K activations (one \
             scale per 256 values), a different quantization; oracle and reference still checked"
        );
    }
    Mode::set_override(None);
}

/// Whether Candle 0.11.1 computes a Q8_0 matmul of this shape with Q8_0-quantized activations
/// (`k_quants::matmul`), the scheme `cpu_q8` reproduces. On AVX-VNNI / AVX512-VNNI CPUs
/// (`repack_x86::level`, unless `MISTRALRS_FORCE_AVX2=1`) it instead repacks the weights when
/// `n % 16 == 0 && k % 256 == 0` (`repack_x86::select`) and quantizes activations to BlockQ8K;
/// MiniInfer's kernel is not used by default on those CPUs (`cpu_q8::simd_ok`).
#[cfg(target_arch = "x86_64")]
fn candle_quantizes_activations_as_q8_0(n: usize, k: usize) -> bool {
    use std::is_x86_feature_detected as has;
    let forced_avx2 = std::env::var("MISTRALRS_FORCE_AVX2").as_deref() == Ok("1");
    let vnni = !forced_avx2 && ((has!("avx512f") && has!("avx512vnni")) || has!("avxvnni"));
    !(vnni && n.is_multiple_of(16) && k.is_multiple_of(256))
}
