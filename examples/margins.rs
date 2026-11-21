//! Diagnostic: greedy-decode a raw prompt and print, per step, the chosen token, the runner-up
//! and the top-2 logit margin. Used to tell real divergences from near-ties when comparing
//! against other runtimes. Usage: margins <model.gguf> <tokenizer.json> <prompt> [n]
use candle_core::{DType, Device};
use mininfer::kv_cache::{build_cache, CacheKind};
use mininfer::model::{LlamaModel, Logits};
use mininfer::tokenizer::Tokenizer;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a.get(4).map(|s| s.parse()).transpose()?.unwrap_or(48);
    let model = LlamaModel::load(a[1].as_ref(), &Device::Cpu)?;
    let ct = mininfer::model::read_gguf_header(a[1].as_ref())?;
    let tok = Tokenizer::load(a[2].as_ref(), &ct.metadata)?;
    let ids = tok.encode(&a[3])?;
    let mut cache = build_cache(
        CacheKind::Contiguous,
        model.kv_geometry(ids.len() + n + 1, DType::F32),
        &Device::Cpu,
    )?;
    let mut l = model.forward(&ids, cache.as_mut(), Logits::Last)?.unwrap();
    for i in 0..n {
        let v: Vec<f32> = l.to_vec1()?;
        let mut idx: Vec<usize> = (0..v.len()).collect();
        idx.sort_by(|&x, &y| v[y].total_cmp(&v[x]));
        let (t1, t2) = (idx[0] as u32, idx[1] as u32);
        println!(
            "{i:3} {:>14?} {:>14?} margin {:.3}",
            tok.decode(&[t1])?,
            tok.decode(&[t2])?,
            v[idx[0]] - v[idx[1]]
        );
        l = model.forward(&[t1], cache.as_mut(), Logits::Last)?.unwrap();
    }
    Ok(())
}
