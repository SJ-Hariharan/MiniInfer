//! Microbenchmark of the KVCacheX adapter's per-layer operations, without the model:
//! pool allocation, K/V append (write), dense gather, in-place slot lookup, and decode attention
//! (paged in place vs Candle matmul over a contiguous cache), at SmolLM2-360M geometry
//! (5 KV heads, 15 query heads, head_dim 64). One layer per call; multiply by 32 layers for a
//! per-token figure. Median of `--reps` repetitions after warm-up.
//!
//! cargo run --release --features kvcachex --example kvx_ops_bench -- [--reps 200] [--out f.json]

use std::time::Instant;

use candle_core::{DType, Device, Tensor};
use mininfer::kv_cache::{ContiguousKvCache, KvAccess, KvCache, KvGeometry};
use mininfer::kvx_adapter::KvxPool;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// With `COLD`, 64 MiB are streamed through the caches before every timed repetition, as the
/// weight stream does between two layers' attention inside the model.
static COLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn evict(buf: &mut [u64]) {
    for (i, x) in buf.iter_mut().enumerate().step_by(16) {
        *x = x.wrapping_add(i as u64);
    }
    std::hint::black_box(&buf);
}

fn time<F: FnMut()>(reps: usize, mut f: F) -> (f64, f64, f64) {
    let cold = COLD.load(std::sync::atomic::Ordering::Relaxed);
    let mut junk = if cold {
        vec![0u64; 8 << 20]
    } else {
        Vec::new()
    };
    for _ in 0..reps.min(20) {
        f();
    }
    let mut t = Vec::with_capacity(reps);
    for _ in 0..reps {
        if cold {
            evict(&mut junk);
        }
        let t0 = Instant::now();
        f();
        t.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let lo = t.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = t.iter().copied().fold(0.0, f64::max);
    (median(t), lo, hi)
}

fn main() -> mininfer::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| {
        args.iter()
            .position(|a| a == k)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let reps: usize = get("--reps").and_then(|s| s.parse().ok()).unwrap_or(200);
    let out = get("--out");
    if args.iter().any(|a| a == "--cold") {
        COLD.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    // `--layers 32` reproduces the model's storage layout: KVCacheX stores a block's layers
    // together, so one layer's blocks are `layers * 2 * 16 * kvh * d * 4` bytes apart.
    let layers: usize = get("--layers").and_then(|s| s.parse().ok()).unwrap_or(32);
    let (n_head, kvh, d) = (15usize, 5usize, 64usize);
    let scale = 1.0 / (d as f32).sqrt();
    let dev = Device::Cpu;
    let mut rows = Vec::new();
    println!("layers in storage: {layers} (timings are for layer 0)");
    println!(
        "{:>6} {:>12} {:>12} {:>12} {:>12} {:>14} {:>14}",
        "L", "write us", "gather us", "lookup us", "paged us", "contig attn us", "pool alloc us"
    );
    for l in [128usize, 512, 1024, 2048] {
        let geom = KvGeometry {
            n_layer: layers,
            n_kv_head: kvh,
            head_dim: d,
            max_ctx: l + 1,
            dtype: DType::F32,
        };
        let blocks = 2 * (l + 1).div_ceil(16); // two sequences
        let (alloc, _, _) = time(reps.min(50), || {
            let _ = KvxPool::new(geom, &dev, 16, blocks, false).unwrap();
        });
        let pool = KvxPool::new(geom, &dev, 16, blocks, false)?;
        let mut paged = pool.sequence(false);
        let mut gather = pool.sequence(true);
        let mut contig = ContiguousKvCache::new(geom, &dev)?;
        let k = Tensor::randn(0f32, 1.0, (kvh, l, d), &dev)?;
        let v = Tensor::randn(0f32, 1.0, (kvh, l, d), &dev)?;
        let toks: Vec<u32> = (0..l as u32).collect();
        for c in [&mut paged as &mut dyn KvCache, &mut gather, &mut contig] {
            c.begin_step(&toks)?;
            for layer in 0..layers {
                c.append(layer, &k, &v)?;
            }
            c.commit(l)?;
        }
        // one decode position
        let k1 = Tensor::randn(0f32, 1.0, (kvh, 1, d), &dev)?;
        let v1 = Tensor::randn(0f32, 1.0, (kvh, 1, d), &dev)?;
        let q = Tensor::randn(0f32, 1.0, (1, n_head, 1, d), &dev)?;
        for c in [&mut paged as &mut dyn KvCache, &mut gather, &mut contig] {
            c.begin_step(&[0])?;
        }
        // write: the append of one new position (KVCacheX write_range) without attention
        let (write, _, _) = time(reps, || {
            paged.append(0, &k1, &v1).unwrap();
        });
        let (gath, _, _) = time(reps, || {
            let _ = gather.append(0, &k1, &v1).unwrap();
        });
        let seq = paged.seq_id().unwrap();
        let _ = seq;
        let (lookup, _, _) = time(reps, || {
            for pos in 0..=l {
                let _ = pool.read_position(&paged, pos.min(l - 1), 0);
            }
        });
        let (pg, _, _) = time(reps, || {
            paged.attend(0, &q, scale).unwrap();
        });
        let KvAccess::Dense(view) = contig.append(0, &k1, &v1)? else {
            unreachable!()
        };
        let g = n_head / kvh;
        let (ct, _, _) = time(reps, || {
            // the model's CPU matmul path for s = 1
            let qg = q.reshape((kvh, g, d)).unwrap();
            let att = (qg.matmul(&view.k_t().unwrap()).unwrap() * scale as f64).unwrap();
            let att = candle_nn::ops::softmax_last_dim(&att).unwrap();
            let _ = att.matmul(&view.v).unwrap();
        });
        // `lookup` above copies via read_position (Vec allocations): an upper bound on the
        // slot-lookup part of `paged`; reported for transparency.
        println!(
            "{:>6} {:>12.1} {:>12.1} {:>12.1} {:>12.1} {:>14.1} {:>14.1}",
            l, write, gath, lookup, pg, ct, alloc
        );
        rows.push(
            serde_json::json!({"positions": l, "write_us": write, "gather_append_us": gath,
            "lookup_copy_us": lookup, "paged_attend_us": pg, "contiguous_attend_us": ct,
            "pool_alloc_us": alloc, "pool_blocks": blocks}),
        );
    }
    if let Some(p) = out {
        let v = serde_json::json!({"geometry": {"n_head": n_head, "kv_heads": kvh, "head_dim": d},
            "reps": reps, "layers": layers, "cold": COLD.load(std::sync::atomic::Ordering::Relaxed), "unit": "microseconds per layer, median", "rows": rows,
            "host": mininfer::sysinfo::HostInfo::collect()});
        std::fs::write(&p, serde_json::to_string_pretty(&v).unwrap())?;
        println!("wrote {p}");
    }
    Ok(())
}
