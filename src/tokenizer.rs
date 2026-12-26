//! Tokenizer wrapper: built from the GGUF itself, or an HF `tokenizer.json` (the model's own), cross-checked against the
//! GGUF vocabulary, plus stop-token resolution, ChatML prompt formatting and streaming decode.

use std::collections::HashMap;
use std::path::Path;

use candle_core::quantized::gguf_file::Value;

use crate::error::{MiError, Result};

/// `LLAMA_TOKEN_TYPE_CONTROL`, `_USER_DEFINED` and `_UNUSED` in llama.cpp.
const TOKEN_TYPE_CONTROL: i32 = 3;
const TOKEN_TYPE_USER_DEFINED: i32 = 4;
const TOKEN_TYPE_UNUSED: i32 = 5;

/// The `tokenizer.json` that says what the GGUF's metadata says. A GGUF has the vocabulary and the merges, but only a name for
/// the rule that cuts text into words (`tokenizer.ggml.pre`), so this works for the names whose rule is known here. The tests
/// compare the result with the official files, token by token.
fn json_from_gguf(md: &HashMap<String, Value>) -> Result<serde_json::Value> {
    use serde_json::json;
    let missing = |k: &str| MiError::Tokenizer(format!("the GGUF has no usable {k}"));
    let text = |k: &str| md.get(k).and_then(|v| v.to_string().ok());
    let list = |k: &str| match md.get(k) {
        Some(Value::Array(a)) => Ok(a),
        _ => Err(missing(k)),
    };
    let kind = text("tokenizer.ggml.model").map_or("", |s| s);
    let pre = text("tokenizer.ggml.pre").map_or("", |s| s);
    let split = |digits: &str| {
        let words = format!(
            "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{{L}}\\p{{N}}]?\\p{{L}}+|{digits}| ?[^\\s\\p{{L}}\\p{{N}}]+[\\r\\n]*|\
             \\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
        );
        json!({"type": "Split", "pattern": {"Regex": words}, "behavior": "Isolated", "invert": false})
    };
    let (first, normalizer) = match (kind, pre) {
        ("gpt2", "smollm") => (json!({"type": "Digits", "individual_digits": true}), json!(null)),
        ("gpt2", "qwen2") => (split("\\p{N}"), json!({"type": "NFC"})),
        ("gpt2", "llama-bpe" | "llama3" | "llama-v3") => (split("\\p{N}{1,3}"), json!(null)),
        _ => {
            return Err(MiError::Tokenizer(format!(
                "this GGUF's tokenizer (model '{kind}', pre '{pre}') is not built in; pass the model's tokenizer.json with --tokenizer"
            )))
        }
    };
    let bytes = |use_regex: bool| json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": use_regex});
    let types = list("tokenizer.ggml.token_type")?;
    let mut vocab = serde_json::Map::new();
    let mut added = Vec::new();
    for (id, t) in list("tokenizer.ggml.tokens")?.iter().enumerate() {
        let t = t
            .to_string()
            .map_err(|_| missing("tokenizer.ggml.tokens"))?;
        let kind = types.get(id).and_then(|t| t.to_i32().ok());
        let kind = kind.ok_or_else(|| missing("tokenizer.ggml.token_type"))?;
        if kind == TOKEN_TYPE_UNUSED {
            continue;
        }
        if kind == TOKEN_TYPE_CONTROL || kind == TOKEN_TYPE_USER_DEFINED {
            added.push(json!({
                "id": id, "content": t, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false,
                "special": kind == TOKEN_TYPE_CONTROL,
            }));
        }
        vocab.insert(t.clone(), json!(id));
    }
    let mut merges = Vec::new();
    for m in list("tokenizer.ggml.merges")? {
        let m = m
            .to_string()
            .map_err(|_| missing("tokenizer.ggml.merges"))?;
        // Neither part holds a space: the byte-level alphabet writes it as another character.
        let pair = m
            .split_once(' ')
            .ok_or_else(|| missing("tokenizer.ggml.merges"))?;
        merges.push(json!([pair.0, pair.1]));
    }
    Ok(json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": added, "normalizer": normalizer,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [first, bytes(pre == "smollm")]},
        "post_processor": null, "decoder": bytes(false),
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "fuse_unk": false, "byte_fallback": false, "ignore_merges": normalizer.is_null() && pre != "smollm",
            "vocab": vocab, "merges": merges,
        },
    }))
}

pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    stop_ids: Vec<u32>,
    chat: Option<ChatFormat>,
}

/// The chat formats MiniInfer can apply without a Jinja engine.
#[derive(Debug, Clone, PartialEq)]
pub enum ChatFormat {
    /// `<|im_start|>role\ncontent<|im_end|>\n`, with the template's default system prompt.
    ChatMl {
        default_system: Option<String>,
        /// Earlier answers go into the prompt without their `<think>` part, as the template does it (Qwen3).
        drop_thinking: bool,
        /// The template opens the answer with `<think>` itself (QwQ).
        opens_thinking: bool,
        /// The template can ask for an answer without a `<think>` part (`enable_thinking`, Qwen3).
        can_skip_thinking: bool,
    },
    /// Llama-3 headers: `<|start_header_id|>role<|end_header_id|>\n\ncontent<|eot_id|>`, laid
    /// out as llama.cpp's built-in `llama3` template does (no injected default system prompt;
    /// Llama-3.1/3.2 Jinja templates add a "Cutting Knowledge Date" system block that llama.cpp
    /// only reproduces with `--jinja`). BOS comes from the GGUF's add_bos_token handling.
    Llama3,
}

impl Tokenizer {
    /// Builds the tokenizer from the GGUF's own metadata. An error if its kind is not known here.
    pub fn from_gguf(gguf_md: &HashMap<String, Value>) -> Result<Self> {
        let json = json_from_gguf(gguf_md)?;
        let inner = serde_json::from_value(json)
            .map_err(|e| MiError::Tokenizer(format!("the GGUF's tokenizer: {e}")))?;
        Self::new(inner, gguf_md)
    }

    /// Load `tokenizer.json` and validate it against the GGUF metadata.
    ///
    /// Validation: every GGUF vocabulary entry must map to the same id in `tokenizer.json`
    /// (catches a tokenizer from a different model). Stop ids come from the GGUF EOS id plus,
    /// for ChatML models, `<|im_end|>`.
    pub fn load(path: &Path, gguf_md: &HashMap<String, Value>) -> Result<Self> {
        let inner = tokenizers::Tokenizer::from_file(path)
            .map_err(|e| MiError::Tokenizer(format!("{}: {e}", path.display())))?;
        Self::new(inner, gguf_md)
    }

    fn new(inner: tokenizers::Tokenizer, gguf_md: &HashMap<String, Value>) -> Result<Self> {
        if let Some(Value::Array(tokens)) = gguf_md.get("tokenizer.ggml.tokens") {
            let mut mismatches = 0usize;
            let mut first = None;
            // Converters fill a vocabulary that is smaller than the embedding matrix with entries of type "unused".
            let types = match gguf_md.get("tokenizer.ggml.token_type") {
                Some(Value::Array(t)) => t.as_slice(),
                _ => &[],
            };
            let filler = |id: usize| {
                let unused = types.get(id).and_then(|t| t.to_i32().ok()) == Some(TOKEN_TYPE_UNUSED);
                unused && inner.id_to_token(id as u32).is_none()
            };
            for (id, t) in tokens.iter().enumerate() {
                let Value::String(s) = t else { continue };
                if inner.token_to_id(s) != Some(id as u32) && !filler(id) {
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
            Some(ChatFormat::ChatMl { .. }) => &["<|im_end|>", "<|endoftext|>"],
            Some(ChatFormat::Llama3) => &["<|eot_id|>", "<|eom_id|>", "<|end_of_text|>"],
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

    /// Like [`Self::decode`], with the special tokens written out.
    pub fn decode_raw(&self, ids: &[u32]) -> Result<String> {
        self.inner
            .decode(ids, false)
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
        self.chat_messages_thinking(messages, true)
    }

    /// The bytes of every token, for answers in JSON. An error for tokenizers that do not split text into bytes.
    pub fn json_tokens(&self) -> Result<crate::json::Tokens> {
        // GPT-2 writes a byte as a character: the visible ones as themselves, the others as the characters from 256 on.
        let visible = |b: &u8| matches!(b, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff);
        let hidden = (0..=255u8).filter(|b| !visible(b)).zip(256..);
        let bytes: HashMap<char, u8> = (0..=255u8)
            .filter(visible)
            .map(|b| (b as char, b))
            .chain(hidden.filter_map(|(b, c)| Some((char::from_u32(c)?, b))))
            .collect();
        let single = |b: u8| {
            let c = bytes.iter().find(|(_, x)| **x == b);
            c.is_some_and(|(c, _)| self.inner.token_to_id(&c.to_string()).is_some())
        };
        // Every byte that JSON can need: then there is a token for every way on. 0xf1 and 0xf2 only begin characters that were never
        // assigned. SmolLM2 has no tokens for them, and no schema may ask for them.
        let needed =
            |b: &u8| matches!(b, b'\n' | 0x20..=0x7e | 0x80..=0xbf | 0xc2..=0xf0 | 0xf3 | 0xf4);
        if !(0..=255u8).filter(needed).all(single) {
            return Err(MiError::Tokenizer(
                "JSON answers need a tokenizer that works on bytes".into(),
            ));
        }
        let added = self.inner.get_added_tokens_decoder();
        let text = |id: u32| {
            let t = self
                .inner
                .id_to_token(id)
                .filter(|_| !added.contains_key(&id))?;
            t.chars().map(|c| bytes.get(&c).copied()).collect()
        };
        Ok(crate::json::Tokens::new(
            (0..self.vocab_size() as u32).map(text).collect(),
            self.stop_ids.clone(),
        ))
    }

    /// Whether the model writes its thoughts first, and cannot be told not to.
    pub fn always_thinks(&self) -> bool {
        matches!(
            &self.chat,
            Some(ChatFormat::ChatMl {
                opens_thinking: true,
                ..
            })
        )
    }

    /// Whether [`Self::chat_messages_thinking`] can ask for an answer without thoughts.
    pub fn can_skip_thinking(&self) -> bool {
        matches!(
            &self.chat,
            Some(ChatFormat::ChatMl {
                can_skip_thinking: true,
                ..
            })
        )
    }

    /// [`Self::chat_messages`]; with `think == false`, asks a model that can think first to answer at once. An error for a
    /// model whose template has no such switch.
    pub fn chat_messages_thinking(&self, messages: &[(&str, &str)], think: bool) -> Result<String> {
        if !think && !self.can_skip_thinking() {
            return Err(MiError::Tokenizer(
                "this model's template cannot switch thinking off".into(),
            ));
        }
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
            Some(ChatFormat::ChatMl {
                default_system,
                drop_thinking,
                opens_thinking,
                can_skip_thinking: _,
            }) => {
                let mut turn = |role: &str, text: &str| {
                    s.push_str(&format!("<|im_start|>{role}\n{text}<|im_end|>\n"));
                };
                if let (Some(sys), true) = (default_system, messages[0].0 != "system") {
                    turn("system", sys);
                }
                for (role, text) in messages {
                    turn(
                        role,
                        match text.rsplit_once("</think>") {
                            Some((_, answer)) if *drop_thinking && *role == "assistant" => {
                                answer.trim_start_matches('\n')
                            }
                            _ => text,
                        },
                    );
                }
                s.push_str("<|im_start|>assistant\n");
                if *opens_thinking {
                    s.push_str("<think>\n");
                } else if !think {
                    // What Qwen3's template writes.
                    s.push_str("<think>\n\n</think>\n\n");
                }
            }
            Some(ChatFormat::Llama3) => {
                for (role, text) in messages {
                    // The template does it, and so does llama.cpp.
                    let text = text.trim();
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
    // The line break may be written out as `\n`. A system turn whose text the template puts together from parts is not a
    // default: such a text would hold the quote that ends the string literal.
    let default_system = ["<|im_start|>system\n", "<|im_start|>system\\n"]
        .iter()
        .flat_map(|marker| {
            template
                .match_indices(marker)
                .map(|(i, m)| (i, i + m.len()))
        })
        .filter_map(|(start, text)| {
            let before = template[..start].chars().next_back();
            let text = template[text..].split("<|im_end|>").next()?;
            match before.filter(|q| "'\"".contains(*q)) {
                Some(quote) => (!text.contains(quote)).then(|| (start, unescape(text))),
                None => (!text.contains("{{") && !text.contains("{%"))
                    .then(|| (start, text.to_string())),
            }
        })
        .min_by_key(|(start, _)| *start)
        .map(|(_, text)| text);
    Some(ChatFormat::ChatMl {
        default_system,
        drop_thinking: template.contains("</think>"),
        opens_thinking: [
            "<|im_start|>assistant\n<think>\n",
            "<|im_start|>assistant\\n<think>\\n",
        ]
        .iter()
        .any(|open| template.contains(open)),
        can_skip_thinking: template.contains("enable_thinking"),
    })
}

/// The value of a string literal of a template: `\n` is a line break, any other escaped character is itself.
fn unescape(literal: &str) -> String {
    let mut out = String::new();
    let mut chars = literal.chars();
    while let Some(c) = chars.next() {
        out.push(match c {
            '\\' => match chars.next() {
                Some('n') => '\n',
                Some(other) => other,
                None => c,
            },
            c => c,
        });
    }
    out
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
    fn prompts_are_written_as_the_templates_do_it() {
        let prompt = |chat: ChatFormat, think: bool| {
            let tok = Tokenizer {
                inner: tokenizers::Tokenizer::new(tokenizers::models::bpe::BPE::default()),
                stop_ids: vec![0],
                chat: Some(chat),
            };
            let turns = [
                ("user", " a\n"),
                ("assistant", "<think>\nx\n</think>\n\nb"),
                ("user", "c"),
            ];
            tok.chat_messages_thinking(&turns, think)
        };
        let chatml = |opens_thinking, can_skip_thinking| ChatFormat::ChatMl {
            default_system: None,
            drop_thinking: true,
            opens_thinking,
            can_skip_thinking,
        };
        let turns = "<|im_start|>user\n a\n<|im_end|>\n<|im_start|>assistant\nb<|im_end|>\n<|im_start|>user\nc<|im_end|>\n<|im_start|>assistant\n";
        assert_eq!(prompt(chatml(false, true), true).unwrap(), turns);
        // Qwen3 without thoughts, and QwQ, which always has them.
        let quiet = format!("{turns}<think>\n\n</think>\n\n");
        assert_eq!(prompt(chatml(false, true), false).unwrap(), quiet);
        assert_eq!(
            prompt(chatml(true, false), true).unwrap(),
            format!("{turns}<think>\n")
        );
        assert!(prompt(chatml(true, false), false).is_err());
        // Llama 3 removes white space around a message.
        let head = |role: &str| format!("<|start_header_id|>{role}<|end_header_id|>\n\n");
        let text = prompt(ChatFormat::Llama3, true).unwrap();
        assert!(
            text.starts_with(&format!("{}a<|eot_id|>{}", head("user"), head("assistant"))),
            "{text}"
        );
        assert!(
            text.ends_with(&format!("{}c<|eot_id|>{}", head("user"), head("assistant"))),
            "{text}"
        );
    }

    #[test]
    fn detects_chatml_and_default_system() {
        let chatml = |default: Option<&str>, drop_thinking, opens_thinking, can_skip_thinking| {
            Some(ChatFormat::ChatMl {
                default_system: default.map(String::from),
                drop_thinking,
                opens_thinking,
                can_skip_thinking,
            })
        };
        let t = "{% if x %}{{ '<|im_start|>system\nYou are X<|im_end|>\n' }}{% endif %}{{'<|im_start|>' + r}}";
        assert_eq!(
            detect_chat_format(t),
            chatml(Some("You are X"), false, false, false)
        );
        // Qwen2.5: the first system turn is put together from parts, and line breaks are written out.
        let t = r#"{%- if tools %}{{- '<|im_start|>system\n' }}{{- messages[0]['content'] }}{{- "<|im_end|>\n" }}{%- else %}
            {{- '<|im_start|>system\n' + messages[0]['content'] + '<|im_end|>\n' }}{{- '<|im_start|>system\nYou are Q.\nBe kind.<|im_end|>\n' }}"#;
        assert_eq!(
            detect_chat_format(t),
            chatml(Some("You are Q.\nBe kind."), false, false, false)
        );
        // Qwen2.5-Math: braces and an escaped backslash belong to the text.
        let t = r"{{- '<|im_start|>system\nPut it within \\boxed{}.<|im_end|>\n' }}";
        assert_eq!(
            detect_chat_format(t),
            chatml(Some(r"Put it within \boxed{}."), false, false, false)
        );
        // Outside a literal, braces are the template's.
        let t = "<|im_start|>system\n{{ system }}<|im_end|>\n";
        assert_eq!(detect_chat_format(t), chatml(None, false, false, false));
        // Qwen3 has no default, drops earlier thoughts, and can be told not to think.
        let t = r"{{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' }}{{ content.split('</think>') }}
            {{- '<|im_start|>assistant\n' }}{%- if enable_thinking is false %}{{- '<think>\n\n</think>\n\n' }}{%- endif %}";
        assert_eq!(detect_chat_format(t), chatml(None, true, false, true));
        // QwQ opens the answer with a thought.
        let t = r"{{ content.split('</think>') }}{{- '<|im_start|>x<|im_end|><|im_start|>assistant\n<think>\n' }}";
        assert_eq!(detect_chat_format(t), chatml(None, true, true, false));
        assert_eq!(detect_chat_format("{{ bos_token }}[INST]"), None);
        let l3 = "{{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' }}{{ '<|eot_id|>' }}";
        assert_eq!(detect_chat_format(l3), Some(ChatFormat::Llama3));
    }
}
