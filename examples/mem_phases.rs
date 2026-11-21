//! Peak RSS after each phase (load, KV allocation, first prefill, decode), to attribute memory.
//! Usage: mem_phases <model.gguf> [cpu|metal] [max_ctx] [prompt_tokens]
use candle_core::DType;
use mininfer::kv_cache::{build_cache, CacheKind};
use mininfer::memory::{mib, peak_rss};
use mininfer::model::{LlamaModel, Logits};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let backend = if a.get(2).map(String::as_str) == Some("metal") {
        mininfer::device::Backend::Metal
    } else {
        mininfer::device::Backend::Cpu
    };
    let max_ctx: usize = a.get(3).map(|s| s.parse()).transpose()?.unwrap_or(2048);
    let n: usize = a.get(4).map(|s| s.parse()).transpose()?.unwrap_or(512);
    let p = |label: &str| {
        println!(
            "{label:<28} peak RSS {}",
            mib(peak_rss().unwrap_or(0) as usize)
        )
    };
    p("start");
    let dev = mininfer::device::open(backend)?;
    let m = LlamaModel::load(a[1].as_ref(), &dev)?;
    p(&format!("loaded (weights {})", mib(m.report.weight_bytes)));
    let mut c = build_cache(
        CacheKind::Contiguous,
        m.kv_geometry(max_ctx, DType::F32),
        &dev,
    )?;
    p(&format!("kv allocated ({})", mib(c.allocated_bytes())));
    let ids: Vec<u32> = (0..n as u32).map(|i| 100 + i % 1000).collect();
    m.forward(&ids[..1], c.as_mut(), Logits::Last)?;
    p("first 1-token forward");
    m.forward(&ids[1..], c.as_mut(), Logits::Last)?;
    p(&format!("prefill {} tokens", n - 1));
    for _ in 0..16 {
        m.forward(&[7], c.as_mut(), Logits::Last)?;
    }
    p("16 decode steps");
    Ok(())
}
