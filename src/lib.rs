//! MiniInfer: a compact, memory-aware, single-user LLM inference runtime.
//!
//! Layers (see `docs/architecture.md`):
//! - [`config`] / [`model`]: GGUF metadata, weight validation, the Llama forward pass;
//! - [`kv_cache`]: the cache interface and the baseline implementations;
//! - `kvx_adapter` (feature `kvcachex`): KVCacheX block pools as paged KV caches;
//! - [`paged_attention`]: CPU attention reading K/V rows in place (used by the paged cache);
//! - `cuda_decode` (feature `cuda`): device-resident, graph-capturable greedy decode (E31);
//! - [`batch`]: multi-sequence execution (batched decode with iteration-level scheduling);
//! - [`generate`]: sessions, chunked prefill, decode loop, stop conditions;
//! - [`tokenizer`], [`sampling`]: text <-> ids and token selection;
//! - [`memory`], [`sysinfo`]: pre-flight estimates, measurements and run metadata.

pub mod batch;
pub mod config;
pub mod cpu_q8;
#[cfg(feature = "cuda")]
pub mod cuda_decode;
pub mod device;
pub mod error;
pub mod eval;
pub mod exact_attention;
pub mod generate;
pub mod kv_cache;
#[cfg(feature = "kvcachex")]
pub mod kvx_adapter;
pub mod memory;
pub mod model;
pub mod paged_attention;
pub mod sampling;
pub mod sysinfo;
pub mod tokenizer;

pub use error::{MiError, Result};
