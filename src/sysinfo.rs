//! Host and run metadata recorded with every benchmark (never uploaded anywhere).

use std::io::Read;
use std::path::Path;

use serde::Serialize;
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Serialize)]
pub struct HostInfo {
    pub os: String,
    pub os_version: Option<String>,
    pub arch: String,
    pub cpu: Option<String>,
    pub perf_cores: Option<u64>,
    pub efficiency_cores: Option<u64>,
    pub memory_bytes: Option<u64>,
    pub candle_threads: usize,
    pub mininfer_version: String,
    pub candle_version: String,
    pub features: Vec<String>,
}

impl HostInfo {
    pub fn collect() -> Self {
        let mut features = Vec::new();
        if cfg!(feature = "metal") {
            features.push("metal".into());
        }
        if cfg!(feature = "cuda") {
            features.push("cuda (experimental)".into());
        }
        if cfg!(feature = "accelerate") {
            features.push("accelerate".into());
        }
        Self {
            os: std::env::consts::OS.into(),
            os_version: os_version(),
            arch: std::env::consts::ARCH.into(),
            cpu: sysctl_string("machdep.cpu.brand_string"),
            perf_cores: sysctl_u64("hw.perflevel0.physicalcpu"),
            efficiency_cores: sysctl_u64("hw.perflevel1.physicalcpu"),
            memory_bytes: crate::memory::physical_memory(),
            candle_threads: candle_core::utils::get_num_threads(),
            mininfer_version: env!("CARGO_PKG_VERSION").into(),
            candle_version: "0.11.1".into(),
            features,
        }
    }
}

fn os_version() -> Option<String> {
    if cfg!(target_os = "macos") {
        sysctl_string("kern.osproductversion")
    } else if cfg!(target_os = "linux") {
        std::fs::read_to_string("/proc/sys/kernel/osrelease")
            .ok()
            .map(|s| s.trim().to_string())
    } else {
        None
    }
}

#[cfg(target_os = "macos")]
fn sysctl_raw(name: &str) -> Option<Vec<u8>> {
    let cname = std::ffi::CString::new(name).ok()?;
    let mut len = 0usize;
    // SAFETY: valid C string; a null output pointer asks only for the size.
    #[allow(unsafe_code)]
    let rc = unsafe {
        libc::sysctlbyname(
            cname.as_ptr(),
            std::ptr::null_mut(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || len == 0 {
        return None;
    }
    let mut buf = vec![0u8; len];
    // SAFETY: `buf` has `len` writable bytes, matching the size reported by the first call.
    #[allow(unsafe_code)]
    let rc = unsafe {
        libc::sysctlbyname(
            cname.as_ptr(),
            buf.as_mut_ptr().cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0).then(|| {
        buf.truncate(len);
        buf
    })
}

#[cfg(not(target_os = "macos"))]
fn sysctl_raw(_name: &str) -> Option<Vec<u8>> {
    None
}

fn sysctl_string(name: &str) -> Option<String> {
    let Some(b) = sysctl_raw(name) else {
        // Non-macOS fallbacks for the CPU name.
        return (name == "machdep.cpu.brand_string")
            .then(other_cpu_name)
            .flatten();
    };
    let s = String::from_utf8_lossy(&b)
        .trim_end_matches('\0')
        .trim()
        .to_string();
    if s.is_empty() {
        // Linux fallback for the CPU name
        if name == "machdep.cpu.brand_string" {
            return linux_cpu_name();
        }
        return None;
    }
    Some(s)
}

fn other_cpu_name() -> Option<String> {
    if cfg!(windows) {
        // Set by Windows for every process, e.g. "Intel64 Family 6 Model 154 Stepping 3,
        // GenuineIntel" (the marketing name needs WMI, which is not worth a dependency).
        return std::env::var("PROCESSOR_IDENTIFIER").ok();
    }
    linux_cpu_name()
}

fn linux_cpu_name() -> Option<String> {
    let s = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    s.lines()
        .find(|l| l.starts_with("model name"))?
        .split(':')
        .nth(1)
        .map(|v| v.trim().to_string())
}

fn sysctl_u64(name: &str) -> Option<u64> {
    let b = sysctl_raw(name)?;
    match b.len() {
        4 => Some(u32::from_ne_bytes(b[..4].try_into().ok()?) as u64),
        8 => Some(u64::from_ne_bytes(b[..8].try_into().ok()?)),
        _ => None,
    }
}

/// Default CPU thread count: performance cores when the OS reports them, else all cores.
pub fn default_threads() -> usize {
    sysctl_u64("hw.perflevel0.physicalcpu")
        .map(|n| n as usize)
        .or_else(|| std::thread::available_parallelism().ok().map(|n| n.get()))
        .unwrap_or(1)
}

/// SHA-256 of a file, hex encoded.
pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}
