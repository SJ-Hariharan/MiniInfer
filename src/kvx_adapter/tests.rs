//! Adapter tests against KVCacheX directly, without a model: block mapping, placement, reads
//! across blocks, partial blocks, isolation, reclamation, allocation failure, prefix reuse,
//! fork / copy-on-write, stale handles, and a seeded model-based random operation sequence.

use std::collections::HashMap;

use candle_core::{DType, Device, Tensor};

use super::*;
use crate::kv_cache::{KvAccess, KvCache, KvGeometry};

const L: usize = 3; // layers
const H: usize = 2; // kv heads
const D: usize = 4; // head dim

fn geom(max_ctx: usize) -> KvGeometry {
    KvGeometry {
        n_layer: L,
        n_kv_head: H,
        head_dim: D,
        max_ctx,
        dtype: DType::F32,
    }
}

fn pool(max_ctx: usize, bs: usize, blocks: usize, prefix: bool) -> KvxPool {
    KvxPool::new(geom(max_ctx), &Device::Cpu, bs, blocks, prefix).unwrap()
}

/// Value of K (v = false) or V (v = true) element for (tag, layer, pos, head, dim): unique per
/// argument tuple, so any misplacement is detected exactly.
fn val(tag: u32, layer: usize, pos: usize, h: usize, e: usize, v: bool) -> f32 {
    (tag as f32) * 1e5 + (layer * 10_000 + pos * 10 + h * 4 + e) as f32 + if v { 0.5 } else { 0.0 }
}

fn kv_tensor(tag: u32, layer: usize, start: usize, s: usize, v: bool) -> Tensor {
    let mut data = Vec::with_capacity(H * s * D);
    for h in 0..H {
        for p in start..start + s {
            for e in 0..D {
                data.push(val(tag, layer, p, h, e, v));
            }
        }
    }
    Tensor::from_vec(data, (H, s, D), &Device::Cpu).unwrap()
}

/// One forward step of `s` positions written with `tag`, through the full KvCache protocol.
/// Returns the access kinds the cache chose per layer.
fn step(c: &mut KvxSeq, tokens: &[u32], tag: u32) -> Result<Vec<bool>> {
    let start = c.len();
    let s = tokens.len();
    c.begin_step(tokens)?;
    let mut paged = Vec::new();
    for layer in 0..L {
        let acc = c.append(
            layer,
            &kv_tensor(tag, layer, start, s, false),
            &kv_tensor(tag, layer, start, s, true),
        )?;
        let is_paged = matches!(acc, KvAccess::Paged);
        if is_paged {
            let q = Tensor::ones((1, 2 * H, s, D), DType::F32, &Device::Cpu)?;
            c.attend(layer, &q, 0.5)?;
        }
        paged.push(is_paged);
    }
    c.commit(s)?;
    Ok(paged)
}

/// Asserts positions `0..n` of `c` hold the values written with `tags[pos]`.
fn check_contents(p: &KvxPool, c: &KvxSeq, tags: &[u32]) {
    for (pos, &tag) in tags.iter().enumerate() {
        for layer in 0..L {
            let (k, v) = p.read_position(c, pos, layer).unwrap();
            for h in 0..H {
                for e in 0..D {
                    assert_eq!(
                        k[h * D + e],
                        val(tag, layer, pos, h, e, false),
                        "K l{layer} p{pos}"
                    );
                    assert_eq!(
                        v[h * D + e],
                        val(tag, layer, pos, h, e, true),
                        "V l{layer} p{pos}"
                    );
                }
            }
        }
    }
}

fn toks(start: u32, n: usize) -> Vec<u32> {
    (start..start + n as u32).collect()
}

#[test]
fn placement_across_block_boundaries_and_partial_blocks() {
    let p = pool(40, 4, 20, false);
    let mut c = p.sequence(false);
    let mut tags = Vec::new();
    let mut t = 0u32;
    for (i, &s) in [5usize, 1, 1, 3, 4, 1, 7].iter().enumerate() {
        let tag = i as u32 + 1;
        let paged = step(&mut c, &toks(t, s), tag).unwrap();
        // CPU: every step attends in place.
        assert!(paged.iter().all(|&x| x), "s={s}: {paged:?}");
        t += s as u32;
        tags.extend(std::iter::repeat_n(tag, s));
        assert_eq!(c.len(), tags.len());
        assert_eq!(c.block_table().unwrap().len(), tags.len().div_ceil(4));
        check_contents(&p, &c, &tags);
    }
    assert_eq!(c.used_bytes(), 6 * p.inner.borrow().block_bytes);
    p.check_invariants().unwrap();
    let counters = p.counters();
    assert_eq!(counters.paged_attention_calls, 7 * L as u64);
    assert_eq!(counters.gather_calls, 0);
    drop(c);
    assert_eq!(p.stats().used_blocks, 0);
    assert_eq!(p.num_sequences(), 0);
}

#[test]
fn paged_attention_matches_attention_over_the_gathered_tensors() {
    let p = pool(64, 4, 40, false);
    let mut a = p.sequence(false); // paged decode
    let mut b = p.sequence(true); // gather every step
    for c in [&mut a, &mut b] {
        step(c, &toks(0, 9), 1).unwrap(); // positions 0..9 (partial third block)
        c.begin_step(&[9]).unwrap();
    }
    // Same K/V for the decode position in both sequences.
    let (k9, v9) = (kv_tensor(2, 0, 9, 1, false), kv_tensor(2, 0, 9, 1, true));
    assert!(matches!(a.append(0, &k9, &v9).unwrap(), KvAccess::Paged));
    let KvAccess::Dense(view) = b.append(0, &k9, &v9).unwrap() else {
        panic!("gather-only sequence returned paged access");
    };
    // Deterministic query (scores stay O(1e3): the softmax is not one-hot).
    let qv: Vec<f32> = (0..2 * H * D)
        .map(|i| ((i as f32) * 0.7).sin() * 1e-2)
        .collect();
    let q = Tensor::from_vec(qv, (1, 2 * H, 1, D), &Device::Cpu).unwrap();
    let scale = 1.0 / (D as f32).sqrt();
    let got = a.attend(0, &q, scale).unwrap(); // (1, 1, 2H*D)
                                               // Reference over the dense view: replicate kv heads (g = 2), softmax(q K^T) V.
    let k = view.k_rows().unwrap(); // (H, 10, D)
    let v = view.v.clone();
    let mut want = Vec::new();
    for h in 0..2 * H {
        let kh = h / 2;
        let qh = q.get(0).unwrap().get(h).unwrap(); // (1, D)
        let kk = k.get(kh).unwrap(); // (10, D)
        let sc = (qh.matmul(&kk.t().unwrap()).unwrap() * scale as f64).unwrap();
        let pr = candle_nn::ops::softmax_last_dim(&sc).unwrap();
        want.push(pr.matmul(&v.get(kh).unwrap()).unwrap()); // (1, D)
    }
    let want = Tensor::cat(&want, 1).unwrap().unsqueeze(0).unwrap(); // (1, 1, 2H*D)
    let peak = want
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .max(0)
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    let diff = (got - want)
        .unwrap()
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .max(0)
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    // The synthetic V values are ~1e5 (they encode tag/layer/position), so compare relative to
    // the output magnitude: two f32 weighted sums over 10 positions agree to a few ulp
    // (f32 eps = 1.2e-7); 1e-6 relative leaves margin; reading a wrong slot, head or plane shifts values by >= 0.5,
    // i.e. >= 5e-6 relative.
    assert!(
        diff / peak < 1e-6,
        "max abs diff {diff} at magnitude {peak}"
    );
}

#[test]
fn sequences_are_isolated_and_reclaimed() {
    let p = pool(32, 4, 30, false);
    let mut seqs: Vec<(KvxSeq, Vec<u32>)> =
        (0..3).map(|_| (p.sequence(false), Vec::new())).collect();
    // Interleaved steps of different sizes per sequence.
    for round in 0..5u32 {
        for (i, (c, tags)) in seqs.iter_mut().enumerate() {
            let s = 1 + (i + round as usize) % 3;
            let tag = 10 * (i as u32 + 1) + round;
            step(c, &toks(100 * i as u32 + tags.len() as u32, s), tag).unwrap();
            tags.extend(std::iter::repeat_n(tag, s));
        }
    }
    let tables: Vec<Vec<u32>> = seqs.iter().map(|(c, _)| c.block_table().unwrap()).collect();
    for i in 0..3 {
        for j in i + 1..3 {
            assert!(
                tables[i].iter().all(|b| !tables[j].contains(b)),
                "seqs {i},{j} share blocks"
            );
        }
    }
    for (c, tags) in &seqs {
        check_contents(&p, c, tags);
    }
    let used: usize = tables.iter().map(Vec::len).sum();
    assert_eq!(p.stats().used_blocks as usize, used);
    let (gone, _) = seqs.remove(1);
    let freed = gone.block_table().unwrap().len();
    drop(gone);
    assert_eq!(p.stats().used_blocks as usize, used - freed);
    for (c, tags) in &seqs {
        check_contents(&p, c, tags);
    }
    p.check_invariants().unwrap();
    seqs.clear();
    assert_eq!(p.stats().used_blocks, 0);
}

#[test]
fn allocation_failure_leaves_everything_intact() {
    let p = pool(16, 4, 3, false);
    let mut a = p.sequence(false);
    step(&mut a, &toks(0, 8), 1).unwrap(); // 2 of 3 blocks
    let mut b = p.sequence(false);
    let e = step(&mut b, &toks(50, 8), 2).unwrap_err();
    assert!(matches!(e, MiError::OutOfMemory(_)), "{e}");
    assert_eq!(b.len(), 0);
    check_contents(&p, &a, &[1; 8]);
    p.check_invariants().unwrap();
    // decode growth failure of a running sequence is also clean
    step(&mut a, &toks(8, 4), 3).unwrap(); // fills block 3
    let e = step(&mut a, &[12], 4).unwrap_err();
    assert!(matches!(e, MiError::OutOfMemory(_)), "{e}");
    assert_eq!(a.len(), 12);
    let mut tags = vec![1; 8];
    tags.extend([3; 4]);
    check_contents(&p, &a, &tags);
    // freeing capacity lets the other sequence proceed
    drop(a);
    step(&mut b, &toks(50, 8), 2).unwrap();
    check_contents(&p, &b, &[2; 8]);
    p.check_invariants().unwrap();
}

#[test]
fn prefix_reuse_is_exact_and_block_granular() {
    let p = pool(32, 4, 20, true);
    let prompt: Vec<u32> = toks(7, 10);
    let mut a = p.sequence(false);
    assert_eq!(a.start_request(&prompt).unwrap(), Some(0));
    step(&mut a, &prompt, 1).unwrap();
    drop(a); // released; its two full blocks stay cached
    let mut b = p.sequence(false);
    // 2 full blocks (8 positions) are reused; the partial third block is not.
    assert_eq!(b.start_request(&prompt).unwrap(), Some(8));
    check_contents(&p, &b, &[1; 8]);
    step(&mut b, &prompt[8..], 2).unwrap(); // only the suffix is computed and written
    let mut tags = vec![1; 8];
    tags.extend([2; 2]);
    check_contents(&p, &b, &tags);
    // A prompt differing at position 5 can reuse only the first block.
    let mut other = prompt.clone();
    other[5] = 999;
    let mut c = p.sequence(false);
    assert_eq!(c.start_request(&other).unwrap(), Some(4));
    // A prompt equal to a cached full-block prefix keeps one token to recompute.
    let mut d = p.sequence(false);
    assert_eq!(d.start_request(&prompt[..8]).unwrap(), Some(7));
    step(&mut d, &prompt[7..8], 3).unwrap(); // position 7 is already stored and not rewritten
    check_contents(&p, &d, &[1; 8]);
    p.check_invariants().unwrap();
}

#[test]
fn fork_shares_blocks_and_copies_on_write() {
    let p = pool(32, 4, 20, false);
    let mut a = p.sequence(false);
    step(&mut a, &toks(0, 6), 1).unwrap(); // block 0 full, block 1 holds 2 of 4
    let used = p.stats().used_blocks;
    let mut b = p.fork(&a).unwrap();
    assert_eq!(p.stats().used_blocks, used, "fork copies nothing");
    assert_eq!(b.block_table().unwrap(), a.block_table().unwrap());
    step(&mut b, &[6], 2).unwrap(); // write into the shared partial block -> COW copy
    step(&mut a, &[6], 3).unwrap();
    let ta = a.block_table().unwrap();
    let tb = b.block_table().unwrap();
    assert_eq!(ta[0], tb[0], "full block still shared");
    assert_ne!(ta[1], tb[1], "partial block copied on write");
    check_contents(&p, &a, &[1, 1, 1, 1, 1, 1, 3]);
    check_contents(&p, &b, &[1, 1, 1, 1, 1, 1, 2]);
    drop(a);
    check_contents(&p, &b, &[1, 1, 1, 1, 1, 1, 2]);
    p.check_invariants().unwrap();
    drop(b);
    assert_eq!(p.stats().used_blocks, 0);
}

/// The pool publishes K/V under the tokens a slot was reserved for, so another token must not take the slot: a later
/// prompt would hit it and read the K/V of the wrong token.
#[test]
fn a_reserved_position_accepts_only_its_token() {
    let p = pool(32, 4, 16, true);
    let prompt = toks(0, 8);
    let mut c = p.sequence(false);
    c.start_request(&prompt).unwrap();
    step(&mut c, &prompt, 1).unwrap();
    drop(c);
    // Fully cached: the last token is run again. It must be the one of the prompt.
    let mut c = p.sequence(false);
    assert_eq!(c.start_request(&prompt).unwrap(), Some(7));
    let e = step(&mut c, &[99], 2).unwrap_err();
    assert!(e.to_string().contains("reserved for token"), "{e}");
    assert_eq!(c.len(), 7);
    // The rest of the prompt may come with new tokens after it.
    step(&mut c, &[prompt[7], 50, 51], 1).unwrap();
    // A step that did not finish reserves its token too.
    c.begin_step(&[60]).unwrap();
    assert!(c.begin_step(&[77]).is_err());
    assert!(c.begin_step(&[60, 61]).is_ok());
    step(&mut c, &[60, 61], 1).unwrap();
    assert_eq!(c.len(), 12);
    p.check_invariants().unwrap();
}

/// A fork of a request whose whole prompt was cached (and whose last token is run again) can run that token.
#[test]
fn a_fork_of_a_fully_cached_request_can_continue() {
    let p = pool(32, 4, 16, true);
    let prompt = toks(0, 8);
    let mut c = p.sequence(false);
    c.start_request(&prompt).unwrap();
    step(&mut c, &prompt, 1).unwrap();
    c.start_request(&prompt).unwrap();
    let mut child = p.fork(&c).unwrap();
    step(&mut child, &[prompt[7], 50], 1).unwrap();
    step(&mut c, &[prompt[7], 60], 1).unwrap();
    check_contents(&p, &child, &[1; 9]);
    check_contents(&p, &c, &[1; 9]);
}

/// After a first step that failed, `truncate(0)` frees its positions for other tokens.
#[test]
fn truncating_to_zero_drops_reserved_positions() {
    let p = pool(32, 4, 16, true);
    let mut c = p.sequence(false);
    c.begin_step(&toks(0, 5)).unwrap();
    assert!(c.begin_step(&toks(9, 5)).is_err());
    c.truncate(0).unwrap();
    assert_eq!(p.stats().used_blocks, 0);
    step(&mut c, &toks(9, 5), 1).unwrap();
}

#[test]
fn invalid_use_is_rejected() {
    let p = pool(8, 4, 10, false);
    let mut c = p.sequence(false);
    step(&mut c, &toks(0, 3), 1).unwrap();
    // append without begin_step
    let e = c.append(
        0,
        &kv_tensor(1, 0, 3, 1, false),
        &kv_tensor(1, 0, 3, 1, true),
    );
    assert!(e.is_err());
    // commit before all layers appended
    c.begin_step(&[3]).unwrap();
    c.append(
        0,
        &kv_tensor(1, 0, 3, 1, false),
        &kv_tensor(1, 0, 3, 1, true),
    )
    .unwrap();
    assert!(c.commit(1).is_err());
    assert_eq!(c.len(), 3);
    // attend for a layer that was not appended in this step
    let q = Tensor::ones((1, 2 * H, 1, D), DType::F32, &Device::Cpu).unwrap();
    assert!(c.attend(1, &q, 1.0).is_err());
    // wrong kv shape
    let bad = Tensor::zeros((H + 1, 1, D), DType::F32, &Device::Cpu).unwrap();
    assert!(c.append(1, &bad, &bad).is_err());
    // the step can still be completed after the errors
    for layer in 1..L {
        c.append(
            layer,
            &kv_tensor(1, layer, 3, 1, false),
            &kv_tensor(1, layer, 3, 1, true),
        )
        .unwrap();
    }
    c.commit(1).unwrap();
    check_contents(&p, &c, &[1; 4]);
    // context limit
    let e = c.begin_step(&toks(4, 5)).unwrap_err();
    assert!(
        matches!(
            e,
            MiError::ContextFull {
                needed: 9,
                max_ctx: 8
            }
        ),
        "{e}"
    );
    // partial truncation is unsupported; truncate(0) releases
    assert!(c.truncate(2).is_err());
    c.truncate(0).unwrap();
    assert_eq!(p.stats().used_blocks, 0);
    // a released handle cannot be read
    assert!(p.read_position(&c, 0, 0).is_err());
    // geometry / dtype / device validation
    assert!(KvxPool::new(geom(8), &Device::Cpu, 0, 4, false).is_err());
    let mut g = geom(8);
    g.dtype = DType::BF16; // host storage holds f32 or f16 only
    assert!(KvxPool::new(g, &Device::Cpu, 4, 4, false).is_err());
}

/// xorshift64* for reproducible random operation sequences.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Model-based test: random interleavings of create / step (prefill or decode) / fork / drop
/// with allocation failures, checked against a plain reference of what every live sequence
/// must contain, plus KVCacheX's invariant check after every operation.
#[test]
fn random_operation_sequences_match_the_reference() {
    let (mut n_steps, mut n_oom, mut n_forks, mut n_cow) = (0, 0, 0, 0);
    for seed in 1..=12u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let bs = 1 + rng.below(5);
        let blocks = 8 + rng.below(32);
        let max_ctx = 24;
        let p = pool(max_ctx, bs, blocks, seed % 2 == 0);
        let mut live: HashMap<usize, (KvxSeq, Vec<u32>)> = HashMap::new();
        let mut next_id = 0usize;
        let mut tag = 1u32;
        for _ in 0..200 {
            match rng.below(10) {
                0 | 1 => {
                    live.insert(next_id, (p.sequence(rng.below(4) == 0), Vec::new()));
                    next_id += 1;
                }
                2 | 3 if !live.is_empty() => {
                    let k = *live.keys().nth(rng.below(live.len())).unwrap();
                    live.remove(&k);
                }
                4 if !live.is_empty() => {
                    let k = *live.keys().nth(rng.below(live.len())).unwrap();
                    let (parent, tags) = &live[&k];
                    if parent.seq_id().is_some() {
                        let child = p.fork(parent).unwrap();
                        n_forks += 1;
                        if tags.len() % bs != 0 {
                            n_cow += 1; // shared partial tail: the next write copies it
                        }
                        let tags = tags.clone();
                        live.insert(next_id, (child, tags));
                        next_id += 1;
                    }
                }
                _ if !live.is_empty() => {
                    let k = *live.keys().nth(rng.below(live.len())).unwrap();
                    let (c, tags) = live.get_mut(&k).unwrap();
                    let room = max_ctx - tags.len();
                    if room == 0 {
                        continue;
                    }
                    let s = 1 + rng.below(room.min(5));
                    let t = toks(1000 * k as u32 + tags.len() as u32, s);
                    tag += 1;
                    match step(c, &t, tag) {
                        Ok(_) => {
                            n_steps += 1;
                            tags.extend(std::iter::repeat_n(tag, s))
                        }
                        // must leave the sequence unchanged
                        Err(MiError::OutOfMemory(_)) => n_oom += 1,
                        Err(e) => panic!("seed {seed}: unexpected error {e}"),
                    }
                    assert_eq!(c.len(), tags.len(), "seed {seed}");
                }
                _ => {}
            }
            p.check_invariants()
                .unwrap_or_else(|e| panic!("seed {seed}: {e}"));
            for (c, tags) in live.values() {
                if c.seq_id().is_some() {
                    check_contents(&p, c, tags);
                }
            }
        }
        live.clear();
        assert_eq!(p.stats().used_blocks, 0, "seed {seed}: blocks leaked");
        assert_eq!(p.num_sequences(), 0, "seed {seed}");
    }
    eprintln!("random ops: {n_steps} steps, {n_oom} allocation failures, {n_forks} forks ({n_cow} with a shared partial block)");
    assert!(n_steps > 200 && n_oom > 10 && n_forks > 10 && n_cow > 3);
}

/// Small, f16-representable K/V values (distinct per element, not exactly representable, so the
/// storage really rounds).
fn small_kv(layer: usize, start: usize, s: usize, v: bool) -> Tensor {
    let mut data = Vec::with_capacity(H * s * D);
    for h in 0..H {
        for p in start..start + s {
            for e in 0..D {
                let x = ((layer * 131 + p * 17 + h * 7 + e) as f32 * 0.37).sin();
                data.push(if v { x * 3.1 } else { x * 0.9 + 0.01 });
            }
        }
    }
    Tensor::from_vec(data, (H, s, D), &Device::Cpu).unwrap()
}

#[test]
fn f16_storage_halves_memory_and_paged_attention_matches_its_gather() {
    let g16 = KvGeometry {
        dtype: DType::F16,
        ..geom(64)
    };
    let p16 = KvxPool::new(g16, &Device::Cpu, 4, 40, false).unwrap();
    let p32 = pool(64, 4, 40, false);
    assert_eq!(p16.storage_bytes() * 2, p32.storage_bytes());
    let mut a = p16.sequence(false); // paged decode over f16 rows
    let mut b = p16.sequence(true); // gather (decoded to f32) every step
    let n = 13; // three full blocks and a partial one
    for c in [&mut a, &mut b] {
        c.begin_step(&toks(0, n)).unwrap();
        for layer in 0..L {
            c.append(
                layer,
                &small_kv(layer, 0, n, false),
                &small_kv(layer, 0, n, true),
            )
            .unwrap();
        }
        c.commit(n).unwrap();
        c.begin_step(&[n as u32]).unwrap();
    }
    let qv: Vec<f32> = (0..2 * H * D).map(|i| ((i as f32) * 0.3).cos()).collect();
    let q = Tensor::from_vec(qv, (1, 2 * H, 1, D), &Device::Cpu).unwrap();
    let scale = 1.0 / (D as f32).sqrt();
    for layer in 0..L {
        let (k, v) = (small_kv(layer, n, 1, false), small_kv(layer, n, 1, true));
        assert!(matches!(a.append(layer, &k, &v).unwrap(), KvAccess::Paged));
        let KvAccess::Dense(view) = b.append(layer, &k, &v).unwrap() else {
            panic!("gather-only sequence returned paged access");
        };
        // The gathered view holds the f16-rounded values, decoded to f32.
        assert_eq!(view.k.dtype(), DType::F32);
        let kd = view.k_rows().unwrap(); // (H, n+1, D)
        let exact = small_kv(layer, 0, n + 1, false);
        let rounded = exact
            .to_dtype(DType::F16)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let err = (kd.clone() - &rounded)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(
            err, 0.0,
            "layer {layer}: stored K is not the f16 rounding of the input"
        );
        let got = a.attend(layer, &q, scale).unwrap(); // (1, 1, 2H*D)
        let mut want = Vec::new();
        for h in 0..2 * H {
            let kh = h / 2;
            let qh = q.get(0).unwrap().get(h).unwrap();
            let sc =
                (qh.matmul(&kd.get(kh).unwrap().t().unwrap()).unwrap() * scale as f64).unwrap();
            let pr = candle_nn::ops::softmax_last_dim(&sc).unwrap();
            want.push(pr.matmul(&view.v.get(kh).unwrap()).unwrap());
        }
        let want = Tensor::cat(&want, 1).unwrap().unsqueeze(0).unwrap();
        let diff = (got - want)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        // Both sides compute in f32 over the same rounded values: only summation order differs.
        assert!(
            diff < 1e-5,
            "layer {layer}: paged f16 attention differs by {diff}"
        );
    }
    a.commit(1).unwrap();
    b.commit(1).unwrap();
}

#[test]
fn f16_storage_rejects_unrepresentable_values_without_corrupting() {
    let g16 = KvGeometry {
        dtype: DType::F16,
        ..geom(32)
    };
    let p = KvxPool::new(g16, &Device::Cpu, 4, 16, false).unwrap();
    let mut a = p.sequence(false);
    a.begin_step(&toks(0, 2)).unwrap();
    let ok = small_kv(0, 0, 2, false);
    let big = (small_kv(0, 0, 2, false) * 1e6).unwrap(); // beyond f16's 65504
    assert!(a.append(0, &big, &ok).is_err());
    // A later valid write of the same positions succeeds and reads back the rounded values.
    a.append(0, &ok, &ok).unwrap();
    let (k, _) = p.read_position(&a, 1, 0).unwrap(); // position 1, layer 0
    let want = ok
        .to_dtype(DType::F16)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .narrow(1, 1, 1)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert_eq!(k, want, "stored {k:?} want {want:?}");
}

#[test]
fn half_storage_is_host_only_and_bf16_is_rejected() {
    let bf = KvGeometry {
        dtype: DType::BF16,
        ..geom(32)
    };
    assert!(matches!(
        KvxPool::new(bf, &Device::Cpu, 4, 16, false),
        Err(MiError::Unsupported(_))
    ));
}
