//! Model configuration read from GGUF metadata, with validation.
//!
//! MiniInfer supports exactly one architecture family: `general.architecture = "llama"`
//! (dense, no MoE). Everything else is rejected with a clear error instead of being
//! silently run with wrong assumptions.

use std::collections::HashMap;

use candle_core::quantized::gguf_file::Value;
use serde::Serialize;

use crate::error::{MiError, Result};

/// Hyper-parameters of a dense Llama-family decoder.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LlamaConfig {
    pub architecture: String,
    pub model_name: Option<String>,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub vocab_size: usize,
    /// Training context length from the file (`llama.context_length`).
    pub train_ctx: usize,
    pub rms_eps: f64,
    pub rope_theta: f32,
    pub rope_dim: usize,
    /// GGUF `general.file_type` (llama.cpp ftype enum), when present.
    pub file_type: Option<u32>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
}

impl LlamaConfig {
    /// Query heads per KV head (GQA group size).
    pub fn gqa_groups(&self) -> usize {
        self.n_head / self.n_kv_head
    }

    /// Width of the K (and V) projection output.
    pub fn kv_dim(&self) -> usize {
        self.n_kv_head * self.head_dim
    }

    /// Parse and validate from GGUF metadata.
    pub fn from_gguf_metadata(md: &HashMap<String, Value>) -> Result<Self> {
        let arch = get_str(md, "general.architecture")?;
        if arch != "llama" {
            return Err(MiError::Unsupported(format!(
                "architecture '{arch}' (MiniInfer v0.1 supports only 'llama')"
            )));
        }
        if let Some(n) = opt_u32(md, "llama.expert_count")? {
            if n > 1 {
                return Err(MiError::Unsupported(format!(
                    "mixture-of-experts llama ({n} experts)"
                )));
            }
        }
        if let Some(Value::String(t)) = md.get("llama.rope.scaling.type") {
            if t != "none" {
                return Err(MiError::Unsupported(format!("RoPE scaling type '{t}'")));
            }
        }
        let n_layer = get_u32(md, "llama.block_count")? as usize;
        let n_embd = get_u32(md, "llama.embedding_length")? as usize;
        let n_head = get_u32(md, "llama.attention.head_count")? as usize;
        let n_kv_head =
            opt_u32(md, "llama.attention.head_count_kv")?.unwrap_or(n_head as u32) as usize;
        let n_ff = get_u32(md, "llama.feed_forward_length")? as usize;
        let train_ctx = get_u32(md, "llama.context_length")? as usize;
        let rms_eps = get_f32(md, "llama.attention.layer_norm_rms_epsilon")? as f64;
        let rope_theta = opt_f32(md, "llama.rope.freq_base")?.unwrap_or(10_000.0);
        let head_dim = n_embd.checked_div(n_head).unwrap_or(0);
        let rope_dim = opt_u32(md, "llama.rope.dimension_count")?
            .map(|v| v as usize)
            .unwrap_or(head_dim);
        let vocab_size = match opt_u32(md, "llama.vocab_size")? {
            Some(v) => v as usize,
            None => match md.get("tokenizer.ggml.tokens") {
                Some(Value::Array(a)) => a.len(),
                _ => return Err(MiError::Config("vocab size not found in metadata".into())),
            },
        };
        let cfg = Self {
            architecture: arch,
            model_name: md
                .get("general.name")
                .and_then(|v| v.to_string().ok())
                .cloned(),
            n_layer,
            n_embd,
            n_head,
            n_kv_head,
            head_dim,
            n_ff,
            vocab_size,
            train_ctx,
            rms_eps,
            rope_theta,
            rope_dim,
            file_type: opt_u32(md, "general.file_type")?,
            bos_token_id: opt_u32(md, "tokenizer.ggml.bos_token_id")?,
            eos_token_id: opt_u32(md, "tokenizer.ggml.eos_token_id")?,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        let bad = |m: String| Err(MiError::Config(m));
        if self.n_layer == 0 || self.n_embd == 0 || self.n_head == 0 || self.n_kv_head == 0 {
            return bad(format!("zero-sized dimension in {self:?}"));
        }
        if !self.n_embd.is_multiple_of(self.n_head) {
            return bad(format!(
                "n_embd {} not divisible by n_head {}",
                self.n_embd, self.n_head
            ));
        }
        if !self.n_head.is_multiple_of(self.n_kv_head) {
            return bad(format!(
                "n_head {} not divisible by n_kv_head {}",
                self.n_head, self.n_kv_head
            ));
        }
        if !self.head_dim.is_multiple_of(2) {
            return bad(format!("odd head_dim {}", self.head_dim));
        }
        if self.rope_dim != self.head_dim {
            return Err(MiError::Unsupported(format!(
                "partial RoPE (rope_dim {} != head_dim {})",
                self.rope_dim, self.head_dim
            )));
        }
        Ok(())
    }
}

fn get<'a>(md: &'a HashMap<String, Value>, k: &str) -> Result<&'a Value> {
    md.get(k)
        .ok_or_else(|| MiError::Config(format!("missing GGUF metadata key '{k}'")))
}
fn get_str(md: &HashMap<String, Value>, k: &str) -> Result<String> {
    Ok(get(md, k)?.to_string()?.clone())
}
fn get_u32(md: &HashMap<String, Value>, k: &str) -> Result<u32> {
    Ok(get(md, k)?.to_u32()?)
}
fn get_f32(md: &HashMap<String, Value>, k: &str) -> Result<f32> {
    Ok(get(md, k)?.to_f32()?)
}
fn opt_u32(md: &HashMap<String, Value>, k: &str) -> Result<Option<u32>> {
    md.get(k)
        .map(|v| v.to_u32())
        .transpose()
        .map_err(Into::into)
}
fn opt_f32(md: &HashMap<String, Value>, k: &str) -> Result<Option<f32>> {
    md.get(k)
        .map(|v| v.to_f32())
        .transpose()
        .map_err(Into::into)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> HashMap<String, Value> {
        let mut m = HashMap::new();
        m.insert("general.architecture".into(), Value::String("llama".into()));
        m.insert("llama.block_count".into(), Value::U32(2));
        m.insert("llama.embedding_length".into(), Value::U32(64));
        m.insert("llama.attention.head_count".into(), Value::U32(4));
        m.insert("llama.attention.head_count_kv".into(), Value::U32(2));
        m.insert("llama.feed_forward_length".into(), Value::U32(128));
        m.insert("llama.context_length".into(), Value::U32(256));
        m.insert(
            "llama.attention.layer_norm_rms_epsilon".into(),
            Value::F32(1e-5),
        );
        m.insert("llama.vocab_size".into(), Value::U32(100));
        m
    }

    #[test]
    fn parses_valid_llama() {
        let c = LlamaConfig::from_gguf_metadata(&base()).unwrap();
        assert_eq!(c.head_dim, 16);
        assert_eq!(c.gqa_groups(), 2);
        assert_eq!(c.kv_dim(), 32);
        assert_eq!(c.rope_theta, 10_000.0);
    }

    #[test]
    fn rejects_other_arch() {
        let mut m = base();
        m.insert("general.architecture".into(), Value::String("qwen2".into()));
        assert!(matches!(
            LlamaConfig::from_gguf_metadata(&m),
            Err(MiError::Unsupported(_))
        ));
    }

    #[test]
    fn rejects_bad_gqa() {
        let mut m = base();
        m.insert("llama.attention.head_count_kv".into(), Value::U32(3));
        assert!(matches!(
            LlamaConfig::from_gguf_metadata(&m),
            Err(MiError::Config(_))
        ));
    }

    #[test]
    fn rejects_moe_and_rope_scaling() {
        let mut m = base();
        m.insert("llama.expert_count".into(), Value::U32(8));
        assert!(LlamaConfig::from_gguf_metadata(&m).is_err());
        let mut m = base();
        m.insert(
            "llama.rope.scaling.type".into(),
            Value::String("yarn".into()),
        );
        assert!(LlamaConfig::from_gguf_metadata(&m).is_err());
    }

    #[test]
    fn missing_key_is_clear_error() {
        let mut m = base();
        m.remove("llama.block_count");
        let e = LlamaConfig::from_gguf_metadata(&m).unwrap_err().to_string();
        assert!(e.contains("llama.block_count"), "{e}");
    }
}
