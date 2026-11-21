//! MiniInfer: a compact, memory-aware, single-user LLM inference runtime.
//!
//! Layers (see `docs/architecture.md`):
//! - [`config`] / [`model`]: GGUF metadata, weight validation, the Llama forward pass;
//! - [`kv_cache`]: the cache interface and the baseline implementations;
//! - [`generate`]: sessions, chunked prefill, decode loop, stop conditions;
//! - [`tokenizer`], [`sampling`]: text <-> ids and token selection;
//! - [`memory`], [`sysinfo`]: pre-flight estimates, measurements and run metadata.

pub mod config;
pub mod device;
pub mod error;
pub mod eval;
pub mod generate;
pub mod kv_cache;
#[cfg(feature = "kvcachex")]
pub mod kvx_adapter;
pub mod memory;
pub mod model;
pub mod sampling;
pub mod sysinfo;
pub mod tokenizer;

pub use error::{MiError, Result};
