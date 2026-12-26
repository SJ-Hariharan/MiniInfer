//! MiniInfer: a compact, memory-aware, single-user LLM inference runtime.
//!
//! Layers (see `docs/architecture.md`):
//! - [`config`] / [`model`]: GGUF metadata, weight validation, the Llama forward pass;
//! - [`kv_cache`]: the cache interface and the baseline implementations;
//! - `kvx_adapter` (feature `kvcachex`): KVCacheX block pools as paged KV caches;
//! - [`exact_attention`], [`paged_attention`], [`row_matmul`]: CPU attention and weight products whose
//!   results do not depend on how positions are grouped into calls;
//! - `cuda_decode` (feature `cuda`): device-resident, graph-capturable greedy decode (E31);
//! - [`batch`]: multi-sequence execution (batched decode with iteration-level scheduling);
//! - [`reuse`]: checks that reusing K/V does not change a single bit;
//! - [`generate`]: sessions, chunked prefill, decode loop, stop conditions;
//! - [`tokenizer`], [`sampling`]: text <-> ids and token selection;
//! - [`serve`]: a small HTTP server with the OpenAI chat API, open to other machines only with an API key;
//! - [`memory`], [`sysinfo`]: pre-flight estimates, measurements and run metadata.

pub mod access;
pub mod batch;
pub mod config;
mod cpu_layer;
#[cfg(feature = "cuda")]
pub mod cuda_decode;
pub mod device;
pub mod draft;
pub mod error;
pub mod eval;
pub mod exact_attention;
pub mod generate;
pub mod json;
pub mod kv_cache;
#[cfg(feature = "kvcachex")]
pub mod kvx_adapter;
pub mod memory;
pub mod model;
pub mod packed;
pub mod paged_attention;
pub mod reuse;
mod rope;
pub mod row_matmul;
pub mod sampling;
pub mod schema;
pub mod serve;
pub mod sysinfo;
pub mod tokenizer;
mod widen;

pub use error::{MiError, Result};
