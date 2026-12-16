//! Memory accounting: pre-flight estimates and process measurements.
//!
//! The estimate is computed from the GGUF header alone (no weights loaded), so an oversized
//! configuration is rejected before any large allocation happens.

use serde::Serialize;

use crate::config::LlamaConfig;
use crate::error::{MiError, Result};
use crate::kv_cache::KvGeometry;

/// Breakdown of the expected peak memory of one session, in bytes.
#[derive(Debug, Clone, Serialize)]
pub struct MemoryEstimate {
    pub weights: usize,
    /// A second copy of the weight matrices. CPU: Candle 0.11.1 lazily repacks
    /// Q4_0/Q8_0/Q4K/Q5K/Q6K matrices into an interleaved layout on first use and keeps the
    /// original too (measured +312 MiB for SmolLM2-360M Q8_0 on M1). CUDA: the E32 `q8r` GEMV
    /// keeps a repacked copy of every Q8_0 decode matrix (`MININFER_CUDA_GEMV=candle` drops it).
    /// Zero for Metal.
    pub repack_copy: usize,
    pub kv_cache: usize,
    /// Transient activations for one prefill chunk at full context (upper bound).
    pub activations: usize,
    pub rope_tables: usize,
    /// The prefill score model the activation term assumed.
    pub scores: ScoreMemory,
    pub total: usize,
}

/// How the prefill attention of one chunk holds its scores, which decides whether the
/// estimate must count a `(n_head, chunk, max_ctx)` f32 score tensor.
///
/// E43: the estimate used to assume [`ScoreMemory::Materialized`] on every backend. That is
/// true only for the matmul path; on the CPU the E37 row tiles bound the scores, and the fused
/// Metal SDPA and CUDA flash kernels never write them to memory. For Llama-3.2-1B at 32K
/// positions with 512-token chunks the old term alone was 6.0 GiB (3 copies x 32 heads x 512 x
/// 32768 x 4 B), which rejected 8K on an 8 GB M1 whose measured peak footprint at 8K was
/// 2.64 GB.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum ScoreMemory {
    /// Matmul + mask + softmax over the whole chunk: three live f32 score tensors.
    Materialized,
    /// CPU row tiles (E37): each live score tensor is at most `budget_bytes`, but never less
    /// than one query row.
    Tiled { budget_bytes: usize },
    /// A fused kernel keeps scores on chip; at most an explicit `(chunk, max_ctx)` f32 mask is
    /// materialized (Metal SDPA for the shapes whose in-kernel causal mask is unsafe).
    Fused,
}

/// Estimate peak memory for `max_ctx` positions with prefill chunks of `chunk` tokens.
pub fn estimate(
    cfg: &LlamaConfig,
    weight_bytes: usize,
    repack_copy: usize,
    kv: &KvGeometry,
    chunk: usize,
    scores: ScoreMemory,
) -> MemoryEstimate {
    let f = 4; // activations are f32
    let c = chunk.min(kv.max_ctx).max(1);
    let l = kv.max_ctx;
    let full_scores = cfg.n_head * c * l * f;
    let score_bytes = match scores {
        ScoreMemory::Materialized => 3 * full_scores,
        ScoreMemory::Tiled { budget_bytes } if budget_bytes > 0 => {
            3 * budget_bytes.min(full_scores).max(cfg.n_head * l * f)
        }
        ScoreMemory::Tiled { .. } => 3 * full_scores,
        ScoreMemory::Fused => c * l * f,
    };
    // live at once inside one layer: residual + norm + q/k/v + attention scores + gate/up/product
    // + output; plus final logits for one row.
    let per_layer = c * cfg.n_embd * f * 4
        + c * (cfg.n_head + 2 * cfg.n_kv_head) * cfg.head_dim * f * 2
        + score_bytes
        + 3 * c * cfg.n_ff * f;
    let logits = cfg.vocab_size * f;
    let rope = 2 * cfg.train_ctx * cfg.head_dim / 2 * f;
    let kv_cache = kv.bytes_full();
    let activations = per_layer + logits;
    MemoryEstimate {
        weights: weight_bytes,
        repack_copy,
        kv_cache,
        activations,
        rope_tables: rope,
        scores,
        total: weight_bytes + repack_copy + kv_cache + activations + rope,
    }
}

/// Fail with a clear message if the estimate exceeds the budget.
pub fn check_budget(est: &MemoryEstimate, budget_bytes: usize) -> Result<()> {
    if est.total > budget_bytes {
        return Err(MiError::OutOfMemory(format!(
            "estimated peak {} (weights {}, repack copy {}, KV cache {}, activations {}) exceeds \
             the budget {}; lower --max-ctx or --prefill-chunk, use --kv-dtype f16, or raise --mem-budget-mb",
            mib(est.total),
            mib(est.weights),
            mib(est.repack_copy),
            mib(est.kv_cache),
            mib(est.activations),
            mib(budget_bytes)
        )));
    }
    Ok(())
}

pub fn mib(b: usize) -> String {
    format!("{:.1} MiB", b as f64 / (1024.0 * 1024.0))
}

/// Physical memory of the machine in bytes, if the OS reports it.
pub fn physical_memory() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let mut v: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        let name = c"hw.memsize";
        // SAFETY: `name` is a valid NUL-terminated C string; `v`/`len` are valid for writes of
        // `len` bytes and `len` is initialised to the size of `v`; no new value is set.
        #[allow(unsafe_code)]
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                (&mut v as *mut u64).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        (rc == 0).then_some(v)
    }
    #[cfg(target_os = "linux")]
    {
        let s = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kb: u64 = s
            .lines()
            .find(|l| l.starts_with("MemTotal:"))?
            .split_whitespace()
            .nth(1)?
            .parse()
            .ok()?;
        Some(kb * 1024)
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut m = std::mem::MaybeUninit::<MEMORYSTATUSEX>::zeroed();
        // SAFETY: dwLength must be set to the struct size before the call; `m` is writable.
        #[allow(unsafe_code)]
        let ok = unsafe {
            (*m.as_mut_ptr()).dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
            GlobalMemoryStatusEx(m.as_mut_ptr())
        };
        // SAFETY: the call succeeded and filled the struct.
        #[allow(unsafe_code)]
        (ok != 0).then(|| unsafe { m.assume_init() }.ullTotalPhys)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
    {
        None
    }
}

/// Peak resident set size of this process so far, in bytes (peak working set on Windows).
#[cfg(unix)]
pub fn peak_rss() -> Option<u64> {
    let ru = rusage_self()?;
    let v = ru.ru_maxrss as u64;
    // macOS reports bytes, Linux reports kilobytes.
    Some(if cfg!(target_os = "macos") {
        v
    } else {
        v * 1024
    })
}

/// User + system CPU time of this process, in seconds.
#[cfg(unix)]
pub fn cpu_time_s() -> Option<f64> {
    let ru = rusage_self()?;
    let t = |tv: libc::timeval| tv.tv_sec as f64 + tv.tv_usec as f64 * 1e-6;
    Some(t(ru.ru_utime) + t(ru.ru_stime))
}

#[cfg(unix)]
fn rusage_self() -> Option<libc::rusage> {
    let mut ru = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: `ru` points to writable memory of the right size for `getrusage` to fill.
    #[allow(unsafe_code)]
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, ru.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }
    // SAFETY: getrusage returned 0, so it initialised the struct.
    #[allow(unsafe_code)]
    Some(unsafe { ru.assume_init() })
}

#[cfg(windows)]
pub fn peak_rss() -> Option<u64> {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    let mut c = std::mem::MaybeUninit::<PROCESS_MEMORY_COUNTERS>::zeroed();
    // SAFETY: GetCurrentProcess returns a pseudo-handle that needs no closing; `c` is a
    // writable PROCESS_MEMORY_COUNTERS of `cb` bytes.
    #[allow(unsafe_code)]
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), c.as_mut_ptr(), cb) };
    if ok == 0 {
        return None;
    }
    // SAFETY: the call succeeded and filled the struct.
    #[allow(unsafe_code)]
    let c = unsafe { c.assume_init() };
    Some(c.PeakWorkingSetSize as u64)
}

#[cfg(windows)]
pub fn cpu_time_s() -> Option<f64> {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let z = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let (mut c, mut e, mut k, mut u) = (z, z, z, z);
    // SAFETY: pseudo-handle of the current process; four valid FILETIME out-pointers.
    #[allow(unsafe_code)]
    let ok = unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) };
    if ok == 0 {
        return None;
    }
    // FILETIME counts 100 ns intervals.
    let s = |f: FILETIME| ((f.dwHighDateTime as u64) << 32 | f.dwLowDateTime as u64) as f64 * 1e-7;
    Some(s(k) + s(u))
}

#[cfg(not(any(unix, windows)))]
pub fn peak_rss() -> Option<u64> {
    None
}

#[cfg(not(any(unix, windows)))]
pub fn cpu_time_s() -> Option<f64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::DType;

    fn cfg() -> LlamaConfig {
        LlamaConfig {
            architecture: "llama".into(),
            model_name: None,
            n_layer: 32,
            n_embd: 960,
            n_head: 15,
            n_kv_head: 5,
            head_dim: 64,
            n_ff: 2560,
            vocab_size: 49152,
            train_ctx: 8192,
            rms_eps: 1e-5,
            rope_theta: 100000.0,
            rope_dim: 64,
            file_type: None,
            bos_token_id: None,
            eos_token_id: None,
        }
    }

    #[test]
    fn kv_bytes_match_hand_computation() {
        let g = KvGeometry {
            n_layer: 32,
            n_kv_head: 5,
            head_dim: 64,
            max_ctx: 2048,
            dtype: DType::F32,
        };
        // 2 (K,V) * 32 layers * 5 heads * 64 dims * 4 bytes = 81920 B per position
        assert_eq!(g.bytes_per_position(), 81_920);
        assert_eq!(g.bytes_full(), 81_920 * 2048);
        let g16 = KvGeometry {
            dtype: DType::F16,
            ..g
        };
        assert_eq!(g16.bytes_full() * 2, g.bytes_full());
    }

    #[test]
    fn budget_rejects_oversized() {
        let g = KvGeometry {
            n_layer: 32,
            n_kv_head: 5,
            head_dim: 64,
            max_ctx: 8192,
            dtype: DType::F32,
        };
        let m = ScoreMemory::Materialized;
        let e = estimate(&cfg(), 386 << 20, 0, &g, 512, m);
        assert!(e.total > e.weights + e.kv_cache);
        assert!(check_budget(&e, 512 << 20).is_err());
        assert!(check_budget(&e, 8 << 30).is_ok());
        // smaller chunks shrink transient activations
        assert!(estimate(&cfg(), 0, 0, &g, 64, m).activations < e.activations);
        assert_eq!(
            estimate(&cfg(), 386 << 20, 300 << 20, &g, 512, m).total,
            e.total + (300 << 20)
        );
    }

    #[test]
    fn score_models_order_and_bounds() {
        let g = KvGeometry {
            n_layer: 32,
            n_kv_head: 5,
            head_dim: 64,
            max_ctx: 32768,
            dtype: DType::F32,
        };
        let c = cfg();
        let est = |s| estimate(&c, 0, 0, &g, 512, s).activations;
        let full = 3 * c.n_head * 512 * 32768 * 4;
        let (mat, fused) = (est(ScoreMemory::Materialized), est(ScoreMemory::Fused));
        let tiled = est(ScoreMemory::Tiled {
            budget_bytes: 16 << 20,
        });
        assert!(fused < mat && tiled < mat);
        // only the score term differs between the models
        assert_eq!(mat - fused, full - 512 * 32768 * 4);
        assert_eq!(mat - tiled, full - 3 * (16 << 20));
        // budget 0 = tiling off; a budget below one row is raised to one row
        assert_eq!(est(ScoreMemory::Tiled { budget_bytes: 0 }), mat);
        let one_row = 3 * c.n_head * 32768 * 4;
        assert_eq!(
            mat - est(ScoreMemory::Tiled { budget_bytes: 1 }),
            full - one_row
        );
    }

    #[test]
    fn process_measurements_available() {
        assert!(peak_rss().unwrap() > 0);
        assert!(cpu_time_s().is_some());
        assert!(physical_memory().unwrap() > (1 << 30));
    }
}
