//! End-to-end CLI smoke tests on the synthetic fixture (no download): `info`, `run`, `bench`
//! and `perplexity` must succeed and produce well-formed output on every OS (paths are passed
//! as native `PathBuf`s, so Windows paths with drive letters and backslashes are exercised in
//! Windows CI).

mod common;

use std::path::Path;
use std::process::{Command, Output};

use candle_core::quantized::GgmlDType;
use common::{tiny_gguf, tiny_tokenizer, TinySpec};

fn mininfer(args: &[&std::ffi::OsStr]) -> Output {
    let out = Command::new(env!("CARGO_BIN_EXE_mininfer"))
        .args(args)
        .output()
        .expect("spawn mininfer");
    assert!(
        out.status.success(),
        "mininfer {:?} failed: {}\n{}",
        args,
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    out
}

fn os(s: &str) -> &std::ffi::OsStr {
    s.as_ref()
}

fn files() -> (std::path::PathBuf, std::path::PathBuf) {
    (
        tiny_gguf(TinySpec::default(), GgmlDType::Q8_0),
        tiny_tokenizer(TinySpec::default().vocab),
    )
}

#[test]
fn info_reports_config_and_estimate() {
    let (m, _) = files();
    let out = mininfer(&[os("info"), os("--model"), m.as_os_str()]);
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(s.contains("\"n_kv_head\": 2"), "{s}");
    assert!(s.contains("mininfer-tiny-fixture"), "{s}");
}

/// E48: the estimate counts every context the KVCacheX pool holds (`--kvx-pool-contexts`).
#[cfg(feature = "kvcachex")]
#[test]
fn info_estimate_counts_the_kvcachex_pool() {
    let (m, _) = files();
    let kv = |extra: &[&str]| -> u64 {
        let mut args = vec![
            os("info"),
            os("--model"),
            m.as_os_str(),
            os("--max-ctx"),
            os("256"),
        ];
        args.extend(extra.iter().map(|a| os(a)));
        let v: serde_json::Value = serde_json::from_slice(&mininfer(&args).stdout).unwrap();
        v["estimate"]["kv_cache"].as_u64().unwrap()
    };
    let base = kv(&["--cache", "contiguous"]);
    assert!(base > 0);
    assert_eq!(
        kv(&["--cache", "kvcachex"]),
        2 * base,
        "default pool holds 2 contexts"
    );
    assert_eq!(
        kv(&["--cache", "kvcachex", "--kvx-pool-contexts", "3"]),
        3 * base
    );
    assert_eq!(
        kv(&["--cache", "kvcachex", "--kvx-pool-contexts", "1"]),
        base
    );
}

#[test]
fn run_generates_and_reports_json_stats() {
    let (m, t) = files();
    let out = mininfer(&[
        os("run"),
        os("--model"),
        m.as_os_str(),
        os("--tokenizer"),
        t.as_os_str(),
        os("--raw"),
        os("--prompt"),
        os("t5 t17 t33 t40 t41"),
        os("--max-tokens"),
        os("8"),
        os("--max-ctx"),
        os("64"),
        os("--json"),
    ]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    // the stats object is pretty-printed: it starts at the first line that is exactly "{"
    let start = stderr
        .lines()
        .position(|l| l.trim_end() == "{")
        .unwrap_or_else(|| panic!("no JSON stats on stderr: {stderr}"));
    let json: Vec<&str> = stderr.lines().skip(start).collect();
    let v: serde_json::Value = serde_json::from_str(&json.join("\n")).expect("stats JSON");
    assert_eq!(v["stats"]["generated_tokens"].as_u64(), Some(8), "{v}");
    assert_eq!(v["stats"]["prompt_tokens"].as_u64(), Some(5), "{v}");
    assert!(v["peak_rss_bytes"].as_u64().unwrap() > 0, "peak RSS: {v}");
    assert!(!out.stdout.is_empty(), "generated text on stdout");
}

#[test]
fn bench_writes_json_results() {
    let (m, t) = files();
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("cli-bench");
    std::fs::create_dir_all(&dir).unwrap();
    let out_file = dir.join("bench.json");
    let _ = std::fs::remove_file(&out_file);
    mininfer(&[
        os("bench"),
        os("--model"),
        m.as_os_str(),
        os("--tokenizer"),
        t.as_os_str(),
        os("--max-ctx"),
        os("128"),
        os("--prompt-tokens"),
        os("16,48"),
        os("--gen-tokens"),
        os("4"),
        os("--runs"),
        os("2"),
        os("--warmup"),
        os("1"),
        os("--out"),
        out_file.as_os_str(),
    ]);
    let v: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&out_file).expect("bench JSON written")).unwrap();
    assert!(v.is_object(), "{v}");
    let s = v.to_string();
    assert!(s.contains("decode_tok_s") || s.contains("decode"), "{s}");
}

#[cfg(feature = "kvcachex")]
#[test]
fn cache_decode_ab_reuses_block_aligned_prefix_on_both_arms() {
    let (m, t) = files();
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("cli-cache-decode-ab");
    std::fs::create_dir_all(&dir).unwrap();
    let out_file = dir.join("cache-decode-ab.json");
    let _ = std::fs::remove_file(&out_file);
    mininfer(&[
        os("bench"),
        os("--scenario"),
        os("cache-decode-ab"),
        os("--model"),
        m.as_os_str(),
        os("--tokenizer"),
        t.as_os_str(),
        os("--max-ctx"),
        os("64"),
        os("--prompt-tokens"),
        os("17"),
        os("--gen-tokens"),
        os("2"),
        os("--runs"),
        os("2"),
        os("--warmup"),
        os("1"),
        os("--out"),
        out_file.as_os_str(),
    ]);
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&out_file).unwrap()).unwrap();
    let raw = v["extra"]["raw"].as_array().unwrap();
    for arm in ["Contiguous", "Kvcachex"] {
        let records: Vec<_> = raw
            .iter()
            .filter(|r| r["arm"] == arm && r["measured"] == true)
            .collect();
        assert_eq!(records.len(), 2, "{arm}: {raw:?}");
        assert!(
            records
                .iter()
                .all(|r| r["reused_tokens"] == 16 && r["same_output_as_first_round"] == true),
            "{arm}: {records:?}"
        );
    }
}

#[test]
fn perplexity_runs_on_a_text_file() {
    let (m, t) = files();
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("cli-ppl");
    std::fs::create_dir_all(&dir).unwrap();
    let text = dir.join("text.txt");
    let words: Vec<String> = (0..400).map(|i| format!("t{}", 3 + (i * 7) % 90)).collect();
    std::fs::write(&text, words.join(" ")).unwrap();
    let out = mininfer(&[
        os("perplexity"),
        os("--model"),
        m.as_os_str(),
        os("--tokenizer"),
        t.as_os_str(),
        os("--file"),
        text.as_os_str(),
        os("--ctx"),
        os("64"),
        os("--max-ctx"),
        os("64"),
    ]);
    let s = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        s.to_lowercase().contains("ppl") || s.contains("perplexity"),
        "{s}"
    );
}

#[test]
fn missing_model_is_a_clear_error() {
    let out = Command::new(env!("CARGO_BIN_EXE_mininfer"))
        .args(["info", "--model"])
        .arg(Path::new("does-not-exist").join("model.gguf"))
        .output()
        .unwrap();
    assert!(!out.status.success());
    let e = String::from_utf8_lossy(&out.stderr);
    assert!(e.contains("model.gguf"), "error names the file: {e}");
}

#[test]
fn batch_schedules_give_the_same_tokens_and_bad_values_fail() {
    let (m, t) = files();
    let dir = std::env::temp_dir().join(format!("mininfer-cli-batch-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let prompts = dir.join("prompts.txt");
    std::fs::write(&prompts, "t5 t17 t33 t40 t41 t7 t9\nt3 t4\nt50 t51 t52\n").unwrap();
    let run = |schedule: &str| {
        let out = mininfer(&[
            os("batch"),
            os("--model"),
            m.as_os_str(),
            os("--tokenizer"),
            t.as_os_str(),
            os("--raw"),
            os("--prompts-file"),
            prompts.as_os_str(),
            os("--max-tokens"),
            os("6"),
            os("--max-batch"),
            os("2"),
            os("--max-ctx"),
            os("64"),
            os("--schedule"),
            os(schedule),
        ]);
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter_map(|l| {
                let v: serde_json::Value = serde_json::from_str(l).ok()?;
                Some((v["id"].as_u64()?, v["tokens"].clone()))
            })
            .collect::<Vec<_>>()
    };
    let serial = run("serial");
    assert_eq!(serial.len(), 3, "{serial:?}");
    let mut sorted = serial.clone();
    sorted.sort_by_key(|(id, _)| *id);
    for s in ["chunked:2", "mixed:3"] {
        let mut got = run(s);
        got.sort_by_key(|(id, _)| *id);
        assert_eq!(got, sorted, "{s}");
    }
    let bad = Command::new(env!("CARGO_BIN_EXE_mininfer"))
        .args(["batch", "--model"])
        .arg(&m)
        .arg("--prompts-file")
        .arg(&prompts)
        .args(["--max-ctx", "64", "--schedule", "chunked:0"])
        .output()
        .unwrap();
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("--schedule"));
    std::fs::remove_dir_all(&dir).ok();
}
