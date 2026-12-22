//! Attention kernel alone, one thread count, one layer: `attn_bench [n_head kv_head head_dim]`.
use half::f16;
use mininfer::paged_attention::{paged_attention_cpu, AttnShape, KvSpan, Rows};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<usize> = std::env::args()
        .skip(1)
        .map(|s| s.parse())
        .collect::<Result<_, _>>()?;
    let (n_head, n_kv_head, head_dim) = if a.len() == 3 {
        (a[0], a[1], a[2])
    } else {
        (15, 5, 64)
    };
    for (s, offset) in [(512, 1536), (1, 2047)] {
        let shape = AttnShape {
            n_head,
            n_kv_head,
            head_dim,
            s,
            offset,
        };
        let w = n_kv_head * head_dim;
        let f = |i: usize| ((i as f32 * 0.7391).sin()) * 0.9;
        let q: Vec<f32> = (0..n_head * s * head_dim).map(f).collect();
        let kv: Vec<f16> = (0..(offset + s) * w)
            .map(|i| f16::from_f32(f(i + 7)))
            .collect();
        let spans: Vec<KvSpan> = kv
            .chunks(16 * w)
            .map(|c| KvSpan {
                len: c.len() / w,
                k: Rows::F16(c),
                v: Rows::F16(c),
            })
            .collect();
        let reps = if s == 1 { 400 } else { 8 };
        let mut best = f64::MAX;
        let mut sink = 0f32;
        for _ in 0..reps {
            let t = Instant::now();
            sink += paged_attention_cpu(shape, &q, &spans, 0.125)?[0];
            best = best.min(t.elapsed().as_secs_f64());
        }
        let visible: usize = (0..s).map(|i| offset + i + 1).sum();
        let gfma = (2 * n_head * visible * head_dim) as f64 / best / 1e9;
        println!(
            "s={s:<4} ctx={:<5} best {:.3} ms  {gfma:.1} GFMA/s  ({sink:.3})",
            offset + s,
            best * 1e3
        );
    }
    Ok(())
}
