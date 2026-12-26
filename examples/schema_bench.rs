//! JSON schemas against MaskBench (<https://github.com/guidance-ai/jsonschemabench>, directory `maskbench/data`): which schemas are
//! understood, whether a document that a schema forbids is ever let through, and what the choice of tokens costs.
//!
//!     cargo run --release --example schema_bench -- DATA-DIRECTORY [tokenizer.json model.gguf]
//!
//! A forbidden document must be refused in every order of its names that is tried. An allowed one may be refused, for example
//! because its names come in another order than in the schema, so it is also tried in the order of the schema.
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use mininfer::json::{Json, Tokens};
use mininfer::schema::{Schema, Tree};

fn takes(schema: &Arc<Schema>, text: &str) -> bool {
    let mut j = Json::new(schema.clone());
    text.bytes().all(|b| j.push(b)) && j.is_complete()
}

/// Every name in the schema, in the order in which they appear.
fn names(t: &Tree, out: &mut Vec<String>) {
    match t {
        Tree::Object(v) => v.iter().for_each(|(k, x)| {
            if !out.contains(k) {
                out.push(k.clone());
            }
            names(x, out);
        }),
        Tree::Array(v) => v.iter().for_each(|x| names(x, out)),
        _ => {}
    }
}

fn text(t: &Tree, order: Option<&[String]>, out: &mut String) {
    let quoted = |s: &str| serde_json::Value::from(s).to_string();
    match t {
        Tree::Null => out.push_str("null"),
        Tree::Bool(b) => out.push_str(&b.to_string()),
        Tree::Number(n) => out.push_str(&n.to_string()),
        Tree::Text(s) => out.push_str(&quoted(s)),
        Tree::Array(v) => {
            out.push('[');
            for (i, x) in v.iter().enumerate() {
                out.push_str(if i > 0 { "," } else { "" });
                text(x, order, out);
            }
            out.push(']');
        }
        Tree::Object(v) => {
            let mut v: Vec<_> = v.iter().collect();
            if let Some(o) = order {
                v.sort_by_key(|(k, _)| o.iter().position(|n| n == k).unwrap_or(usize::MAX));
            }
            out.push('{');
            for (i, (k, x)) in v.into_iter().enumerate() {
                out.push_str(if i > 0 { "," } else { "" });
                out.push_str(&quoted(k));
                out.push(':');
                text(x, order, out);
            }
            out.push('}');
        }
    }
}

fn percentile(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(((v.len() as f64 * p) as usize).min(v.len().saturating_sub(1)))
        .copied()
        .unwrap_or(f64::NAN)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let dir = a
        .get(1)
        .ok_or("schema_bench DATA-DIRECTORY [tokenizer.json model.gguf]")?;
    let mut files: Vec<_> = std::fs::read_dir(dir)?
        .map(|e| e.map(|e| e.path()))
        .collect::<Result<_, _>>()?;
    files.retain(|f| f.extension().is_some_and(|e| e == "json"));
    files.sort();
    let tokens: Option<(Tokens, usize, mininfer::tokenizer::Tokenizer)> = match (a.get(2), a.get(3))
    {
        (Some(t), Some(m)) => {
            let head = mininfer::model::read_gguf_header(m.as_ref())?;
            let t = mininfer::tokenizer::Tokenizer::load(t.as_ref(), &head.metadata)?;
            Some((t.json_tokens()?, t.vocab_size(), t))
        }
        _ => None,
    };
    let (mut understood, mut unreadable) = (0, 0);
    let mut refused: BTreeMap<String, usize> = BTreeMap::new();
    let (mut good, mut good_taken, mut bad, mut wrong) = (0, 0, 0, Vec::new());
    let mut missed = Vec::new();
    let (mut compile, mut masks) = (Vec::new(), Vec::new());
    for f in &files {
        let Ok(t) = serde_json::from_str::<Tree>(&std::fs::read_to_string(f)?) else {
            unreadable += 1;
            continue;
        };
        let (Some(s), Some(Tree::Array(tests))) = (t.get("schema"), t.get("tests")) else {
            unreadable += 1;
            continue;
        };
        let start = Instant::now();
        let schema = match Schema::new(s) {
            Ok(s) => Arc::new(s),
            Err(e) => {
                // The message without the place.
                let e = e.to_string();
                let words = e.split_once(": ").map_or(e.as_str(), |(_, x)| x);
                *refused.entry(words.chars().take(90).collect()).or_default() += 1;
                continue;
            }
        };
        compile.push(start.elapsed().as_secs_f64() * 1e6);
        understood += 1;
        let mut order = Vec::new();
        names(s, &mut order);
        let name = f.file_stem().unwrap_or_default().to_string_lossy();
        for (i, t) in tests.iter().enumerate() {
            let (Some(Tree::Bool(valid)), Some(data)) = (t.get("valid"), t.get("data")) else {
                continue;
            };
            let (mut given, mut sorted) = (String::new(), String::new());
            text(data, None, &mut given);
            text(data, Some(&order), &mut sorted);
            let taken = [&given, &sorted].into_iter().find(|x| takes(&schema, x));
            match (valid, taken) {
                (true, Some(x)) => {
                    good += 1;
                    good_taken += 1;
                    // The cost of a choice, at every token of the document (every tenth schema).
                    if let Some((tokens, vocab, tok)) =
                        tokens.as_ref().filter(|_| understood % 10 == 0)
                    {
                        let mut j = Json::new(schema.clone());
                        for id in tok.encode(x)? {
                            let mut logits = vec![0f32; *vocab];
                            let start = Instant::now();
                            tokens.mask(&j, &mut logits)?;
                            masks.push(start.elapsed().as_secs_f64() * 1e6);
                            // A token that the mask forbids must be refused as well, and the other way round.
                            let next = tokens.next(&j, id);
                            assert_eq!(
                                next.is_some(),
                                logits[id as usize] == 0.0,
                                "{name} test {i}"
                            );
                            let Some(next) = next else { break };
                            j = next;
                        }
                    }
                }
                (true, None) => {
                    good += 1;
                    missed.push(format!("{name} test {i}"));
                }
                (false, Some(_)) => {
                    bad += 1;
                    wrong.push(format!("{name} test {i}"));
                }
                (false, None) => bad += 1,
            }
        }
    }
    println!(
        "schemas {} (unreadable {unreadable}), understood {understood}",
        files.len()
    );
    println!(
        "documents that the understood schemas forbid: {bad}, let through: {}",
        wrong.len()
    );
    wrong
        .iter()
        .take(40)
        .for_each(|w| println!("  LET THROUGH {w}"));
    println!("documents that they allow: {good}, taken: {good_taken}");
    missed
        .iter()
        .take(40)
        .for_each(|w| println!("  not taken {w}"));
    println!(
        "reading a schema: median {:.0} us, 99% {:.0} us, longest {:.0} us",
        percentile(&mut compile, 0.5),
        percentile(&mut compile, 0.99),
        percentile(&mut compile, 1.0)
    );
    if !masks.is_empty() {
        println!(
            "choice of tokens: {} places, median {:.1} us, 99% {:.0} us, longest {:.0} us",
            masks.len(),
            percentile(&mut masks, 0.5),
            percentile(&mut masks, 0.99),
            percentile(&mut masks, 1.0)
        );
    }
    println!("refused schemas by reason:");
    let mut refused: Vec<_> = refused.into_iter().collect();
    refused.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
    refused
        .iter()
        .take(45)
        .for_each(|(why, n)| println!("  {n:5} {why}"));
    Ok(())
}
