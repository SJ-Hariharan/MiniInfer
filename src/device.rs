//! Execution device selection. Requesting Metal without the `metal` feature, or on a machine
//! without a Metal device, is an error: MiniInfer never silently falls back to the CPU.

use candle_core::Device;

use crate::error::{MiError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    Cpu,
    Metal,
    /// EXPERIMENTAL: `--features cuda` has never been built or run (no CUDA toolkit or NVIDIA
    /// GPU was available during development). Treat any result as unvalidated.
    Cuda,
}

pub fn open(backend: Backend) -> Result<Device> {
    match backend {
        Backend::Cpu => Ok(Device::Cpu),
        Backend::Metal => {
            if !cfg!(feature = "metal") {
                return Err(MiError::Device(
                    "this build has no Metal support; rebuild with `--features metal`".into(),
                ));
            }
            Device::new_metal(0)
                .map_err(|e| MiError::Device(format!("cannot open Metal device 0: {e}")))
        }
        Backend::Cuda => {
            if !cfg!(feature = "cuda") {
                return Err(MiError::Device(
                    "this build has no CUDA support; rebuild with `--features cuda` (experimental, untested)".into(),
                ));
            }
            Device::new_cuda(0)
                .map_err(|e| MiError::Device(format!("cannot open CUDA device 0: {e}")))
        }
    }
}
