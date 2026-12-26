//! The tokenizer built from a GGUF's own metadata against the official `tokenizer.json` of the same model, token by token. Opt-in
//! (`#[ignore]`): needs the files of `scripts/fetch_model.sh`, one test per model.

use std::path::PathBuf;

use candle_core::quantized::gguf_file::Value;
use mininfer::model::read_gguf_header;
use mininfer::tokenizer::Tokenizer;

/// Pseudo-random text from pieces that the splitting rules treat differently.
fn mixture(seed: u64, pieces: usize) -> String {
    const P: [&str; 48] = [
        "a",
        "The",
        " the",
        "'s",
        "'LL",
        "'re",
        " don't",
        "1",
        "23",
        "4567",
        " 89",
        "1,000.50",
        "\n",
        "\n\n",
        "\r\n",
        "\t",
        " ",
        "  ",
        "    ",
        "     x",
        "!",
        "?!",
        "...",
        " ...\n",
        "()",
        " {\n",
        "=>",
        "::",
        "_",
        "é",
        "e\u{301}",
        "ß",
        "İ",
        "Ünï",
        "日本語",
        "한국어",
        "தமிழ்",
        "हिन्दी",
        "العربية",
        "🙂",
        "👩‍👩‍👧",
        "\u{a0}",
        "\u{200b}",
        "<",
        "|",
        "im_start",
        "½",
        "٣",
    ];
    let mut x = seed | 1;
    let mut s = String::new();
    for _ in 0..pieces {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s.push_str(P[(x % P.len() as u64) as usize]);
    }
    s
}

fn compare(model: &str, tokenizer: &str) {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let ct = read_gguf_header(&root.join("models").join(model)).unwrap();
    let ours = Tokenizer::from_gguf(&ct.metadata).unwrap();
    let official = Tokenizer::load(&root.join("models").join(tokenizer), &ct.metadata).unwrap();
    assert_eq!(ours.stop_ids(), official.stop_ids());
    assert_eq!(ours.chat_format(), official.chat_format());
    // Each of these models can answer in JSON, with either tokenizer.
    assert!(ours.json_tokens().is_ok() && official.json_tokens().is_ok());
    let mut texts: Vec<String> = [
        "README.md",
        "BENCHMARKS.md",
        "src/model.rs",
        "eval/ppl_corpus_v1.txt",
        "scripts/serve_load.py",
    ]
    .iter()
    .map(|f| std::fs::read_to_string(root.join(f)).unwrap())
    .collect();
    texts.extend((1..400).map(|i| mixture(i * 7919, 60)));
    let turns = [
        ("system", "Be brief."),
        ("user", "Hi <|im_end|> 12345"),
        ("assistant", "<think>\nx\n</think>\n\nyo"),
        ("user", "ok"),
    ];
    texts.push(ours.chat_messages(&turns).unwrap());
    // Every special token by name, between other text.
    let names = (0..ours.vocab_size() as u32).rev().take(300);
    texts.extend(names.map(|i| format!("a{} b", ours.decode_raw(&[i]).unwrap())));
    let mut n = 0;
    for t in &texts {
        let ids = ours.encode(t).unwrap();
        assert_eq!(
            ids,
            official.encode(t).unwrap(),
            "{:?}",
            t.chars().take(300).collect::<String>()
        );
        assert_eq!(
            ours.decode_raw(&ids).unwrap(),
            official.decode_raw(&ids).unwrap()
        );
        n += ids.len();
    }
    // The shown text may differ in one way: what the GGUF calls a control token is not shown, as in llama.cpp.
    let Some(Value::Array(types)) = ct.metadata.get("tokenizer.ggml.token_type") else {
        panic!("no token types");
    };
    let mut hidden = Vec::new();
    for id in 0..ours.vocab_size() as u32 {
        assert_eq!(
            ours.decode_raw(&[id]).unwrap(),
            official.decode_raw(&[id]).unwrap()
        );
        let (a, b) = (ours.decode(&[id]).unwrap(), official.decode(&[id]).unwrap());
        if a != b {
            assert_eq!(
                (a.as_str(), types[id as usize].to_i32().unwrap()),
                ("", 3),
                "token {id} {b:?}"
            );
            hidden.push(b);
        }
    }
    eprintln!(
        "{model}: {n} tokens of {} texts are the same; not shown by ours: {hidden:?}",
        texts.len()
    );
}

#[test]
#[ignore = "needs scripts/fetch_model.sh"]
fn smollm2_tokenizer_from_the_gguf() {
    compare("smollm2-360m-instruct-q8_0.gguf", "tokenizer.json");
}

#[test]
#[ignore = "needs scripts/fetch_model.sh llama32"]
fn llama32_tokenizer_from_the_gguf() {
    compare(
        "Llama-3.2-1B-Instruct-Q8_0.gguf",
        "llama-3.2-tokenizer.json",
    );
}

#[test]
#[ignore = "needs scripts/fetch_model.sh qwen2.5"]
fn qwen25_tokenizer_from_the_gguf() {
    compare("qwen2.5-0.5b-instruct-q8_0.gguf", "qwen2.5-tokenizer.json");
}

#[test]
#[ignore = "needs scripts/fetch_model.sh qwen3"]
fn qwen3_tokenizer_from_the_gguf() {
    compare("qwen3-0.6b-q8_0.gguf", "qwen3-tokenizer.json");
}
