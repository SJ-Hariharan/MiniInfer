//! Tokenizer wrapper: HF `tokenizer.json` (the model's own), cross-checked against the GGUF
//! vocabulary, plus stop-token resolution, ChatML prompt formatting and streaming decode.

use std::collections::HashMap;
use std::path::Path;

use candle_core::quantized::gguf_file::Value;

use crate::error::{MiError, Result};

pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    stop_ids: Vec<u32>,
    chat: Option<ChatFormat>,
}

/// The chat formats MiniInfer can apply without a Jinja engine.
#[derive(Debug, Clone, PartialEq)]
pub enum ChatFormat {
    /// `<|im_start|>role\ncontent<|im_end|>\n`, with the template's default system prompt.
    ChatMl { default_system: Option<String> },
    /// Llama-3 headers: `<|start_header_id|>role<|end_header_id|>\n\ncontent<|eot_id|>`, laid
    /// out as llama.cpp's built-in `llama3` template does (no injected default system prompt;
    /// Llama-3.1/3.2 Jinja templates add a "Cutting Knowledge Date" system block that llama.cpp
    /// only reproduces with `--jinja`). BOS comes from the GGUF's add_bos_token handling.
    Llama3,
}

impl Tokenizer {
    /// Load `tokenizer.json` and validate it against the GGUF metadata.
    ///
    /// Validation: every GGUF vocabulary entry must map to the same id in `tokenizer.json`
    /// (catches a tokenizer from a different model). Stop ids come from the GGUF EOS id plus,
    /// for ChatML models, `<|im_end|>`.
    pub fn load(path: &Path, gguf_md: &HashMap<String, Value>) -> Result<Self> {
        let inner = tokenizers::Tokenizer::from_file(path)
            .map_err(|e| MiError::Tokenizer(format!("{}: {e}", path.display())))?;
        if let Some(Value::Array(tokens)) = gguf_md.get("tokenizer.ggml.tokens") {
            let mut mismatches = 0usize;
            let mut first = None;
            for (id, t) in tokens.iter().enumerate() {
                let Value::String(s) = t else { continue };
                if inner.token_to_id(s) != Some(id as u32) {
                    mismatches += 1;
                    first.get_or_insert((id, s.clone()));
                }
            }
            if mismatches > 0 {
                return Err(MiError::Tokenizer(format!(
                    "tokenizer.json disagrees with the GGUF vocabulary on {mismatches} of {} tokens \
                     (first: id {} = {:?}); use the tokenizer that belongs to this model",
                    tokens.len(),
                    first.as_ref().map(|f| f.0).unwrap_or(0),
                    first.map(|f| f.1).unwrap_or_default()
                )));
            }
        }
        let chat = gguf_md
            .get("tokenizer.chat_template")
            .and_then(|v| v.to_string().ok())
            .and_then(|t| detect_chat_format(t));
        let mut stop_ids = Vec::new();
        if let Some(id) = gguf_md
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.to_u32().ok())
        {
            stop_ids.push(id);
        }
        let chat_stops: &[&str] = match chat {
            Some(ChatFormat::ChatMl { .. }) => &["<|im_end|>"],
            Some(ChatFormat::Llama3) => &["<|eot_id|>", "<|eom_id|>"],
            None => &[],
        };
        for t in chat_stops {
            if let Some(id) = inner.token_to_id(t) {
                stop_ids.push(id);
            }
        }
        stop_ids.sort_unstable();
        stop_ids.dedup();
        if stop_ids.is_empty() {
            return Err(MiError::Tokenizer(
                "no end-of-sequence token id found".into(),
            ));
        }
        Ok(Self {
            inner,
            stop_ids,
            chat,
        })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        // Special tokens in the text (e.g. ChatML markers) are parsed as special tokens.
        // `add_special_tokens = false`: nothing is prepended. SmolLM2's ChatML template uses
        // no BOS token (the prompt starts with `<|im_start|>`), matching llama.cpp's output.
        Ok(self
            .inner
            .encode(text, false)
            .map_err(|e| MiError::Tokenizer(e.to_string()))?
            .get_ids()
            .to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.inner
            .decode(ids, true)
            .map_err(|e| MiError::Tokenizer(e.to_string()))
    }

    pub fn is_stop(&self, id: u32) -> bool {
        self.stop_ids.contains(&id)
    }

    pub fn stop_ids(&self) -> &[u32] {
        &self.stop_ids
    }

    pub fn chat_format(&self) -> Option<&ChatFormat> {
        self.chat.as_ref()
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    /// Format a single-turn chat prompt with the model's template.
    pub fn chat_prompt(&self, user: &str, system: Option<&str>) -> Result<String> {
        let system = system.map(|s| ("system", s));
        self.chat_messages(
            &system
                .into_iter()
                .chain([("user", user)])
                .collect::<Vec<_>>(),
        )
    }

    /// Format a conversation of `(role, content)` pairs with the model's template, ready for the assistant's next turn.
    /// Without a system message first, the template's default one is used, if it has one.
    pub fn chat_messages(&self, messages: &[(&str, &str)]) -> Result<String> {
        if let Some((role, _)) = messages
            .iter()
            .find(|m| !["system", "user", "assistant"].contains(&m.0))
        {
            return Err(MiError::Tokenizer(format!("unknown role '{role}'")));
        }
        if messages.last().is_none_or(|m| m.0 != "user") {
            return Err(MiError::Tokenizer(
                "the last message must be the user's".into(),
            ));
        }
        let mut s = String::new();
        match &self.chat {
            Some(ChatFormat::ChatMl { default_system }) => {
                let mut turn = |role: &str, text: &str| {
                    s.push_str(&format!("<|im_start|>{role}\n{text}<|im_end|>\n"));
                };
                if let (Some(sys), true) = (default_system, messages[0].0 != "system") {
                    turn("system", sys);
                }
                messages.iter().for_each(|(role, text)| turn(role, text));
                s.push_str("<|im_start|>assistant\n");
            }
            Some(ChatFormat::Llama3) => {
                for (role, text) in messages {
                    s.push_str(&format!("<|start_header_id|>{role}<|end_header_id|>\n\n{text}<|eot_id|>"));
                }
                s.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            }
            None => {
                return Err(MiError::Tokenizer(
                    "model has no chat template MiniInfer understands; pass --raw to use the prompt as-is".into(),
                ))
            }
        }
        Ok(s)
    }
}

/// Recognise ChatML templates (extracting the default system prompt if the template has one) and
/// Llama-3 header templates.
pub fn detect_chat_format(template: &str) -> Option<ChatFormat> {
    if template.contains("<|start_header_id|>") && template.contains("<|eot_id|>") {
        return Some(ChatFormat::Llama3);
    }
    if !(template.contains("<|im_start|>") && template.contains("<|im_end|>")) {
        return None;
    }
    let marker = "<|im_start|>system\n";
    let default_system = template.find(marker).and_then(|i| {
        let rest = &template[i + marker.len()..];
        rest.find("<|im_end|>").map(|j| rest[..j].to_string())
    });
    Some(ChatFormat::ChatMl { default_system })
}

/// Incremental detokenizer: emits only text that is stable (no partial UTF-8 / merge pieces).
pub struct TokenStream<'a> {
    tok: &'a Tokenizer,
    ids: Vec<u32>,
    prev: usize,
    cur: usize,
}

impl<'a> TokenStream<'a> {
    pub fn new(tok: &'a Tokenizer) -> Self {
        Self {
            tok,
            ids: Vec::new(),
            prev: 0,
            cur: 0,
        }
    }

    /// Push one token; returns newly completed text, if any.
    pub fn push(&mut self, id: u32) -> Result<Option<String>> {
        let before = self.tok.decode(&self.ids[self.prev..self.cur])?;
        self.ids.push(id);
        let after = self.tok.decode(&self.ids[self.prev..])?;
        if after.len() > before.len() && !after.ends_with('\u{fffd}') && after.starts_with(&before)
        {
            let out = after[before.len()..].to_string();
            self.prev = self.cur;
            self.cur = self.ids.len();
            Ok(Some(out))
        } else {
            Ok(None)
        }
    }

    /// Flush any remaining text.
    pub fn finish(&mut self) -> Result<Option<String>> {
        let before = self.tok.decode(&self.ids[self.prev..self.cur])?;
        let after = self.tok.decode(&self.ids[self.prev..])?;
        if after.len() > before.len() && after.starts_with(&before) {
            self.prev = self.ids.len();
            self.cur = self.ids.len();
            Ok(Some(after[before.len()..].to_string()))
        } else {
            Ok(None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_chatml_and_default_system() {
        let t = "{% if x %}{{ '<|im_start|>system\nYou are X<|im_end|>\n' }}{% endif %}{{'<|im_start|>' + r}}";
        assert_eq!(
            detect_chat_format(t),
            Some(ChatFormat::ChatMl {
                default_system: Some("You are X".into())
            })
        );
        assert_eq!(detect_chat_format("{{ bos_token }}[INST]"), None);
        let l3 = "{{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' }}{{ '<|eot_id|>' }}";
        assert_eq!(detect_chat_format(l3), Some(ChatFormat::Llama3));
    }
}
