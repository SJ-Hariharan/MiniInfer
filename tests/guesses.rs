//! Guessing tokens ahead ([`mininfer::draft`]) must change nothing but the speed: right, wrong and random guesses, against plain
//! decoding. Compared are the stored K/V bit for bit, the logits, the answers, and what a later request finds in the cache.

mod common;

use candle_core::quantized::GgmlDType;
use candle_core::{DType, Device, Tensor};
use common::{tiny_gguf, TinySpec};
use mininfer::draft::{Drafter, Lookup, MAX_GUESSES};
use mininfer::generate::{Session, SessionConfig, StopReason};
use mininfer::kv_cache::{build_cache, CacheKind, KvCache};
use mininfer::model::{LlamaModel, Logits, MixedSegment};
use mininfer::sampling::{Sampler, SamplingParams};

const CTX: usize = 96;
#[cfg(feature = "kvcachex")]
const BLOCK: usize = 8;

fn models() -> Vec<(TinySpec, LlamaModel)> {
    [("llama", 0), ("qwen2", 0), ("qwen3", 32)]
        .into_iter()
        .map(|(arch, own_head_dim)| {
            let spec = TinySpec {
                arch,
                own_head_dim,
                ..TinySpec::default()
            };
            let path = tiny_gguf(spec, GgmlDType::Q8_0);
            (spec, LlamaModel::load(&path, &Device::Cpu).unwrap())
        })
        .collect()
}

/// Knows the whole text, and guesses it right, wrong, or wrong from the third token on. Always sure of itself.
struct Knows {
    texts: Vec<Vec<u32>>,
    how: How,
    calls: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum How {
    Right,
    Wrong,
    Turns,
    Random,
    /// Sometimes a token that does not exist, so that the step fails.
    Broken,
}

const ALL: [How; 5] = [How::Right, How::Wrong, How::Turns, How::Random, How::Broken];

impl Drafter for Knows {
    fn guess(&mut self, text: &[u32], max: usize) -> (Vec<u32>, f32) {
        self.calls += 1;
        let whole = self.texts.iter().find(|t| t.starts_with(text));
        let mut g: Vec<u32> = whole.map_or(&[][..], |t| &t[text.len()..]).to_vec();
        g.resize(max, 5);
        let calls = self.calls as usize;
        for (i, t) in g.iter_mut().enumerate() {
            let wrong = match self.how {
                How::Right => false,
                How::Wrong => true,
                How::Turns => i >= 2,
                How::Random => (calls * 7 + i * 3) % 5 < 2,
                How::Broken => false,
            };
            if self.how == How::Broken && calls % 3 == 1 && i == 1 {
                *t = 1 << 20;
            }
            if wrong {
                *t = 3 + (*t + 1) % 50;
            }
        }
        (g, 1.0)
    }
}

fn bits(t: &Tensor) -> Vec<u32> {
    let t = t.to_dtype(DType::F32).unwrap().flatten_all().unwrap();
    let v: Vec<f32> = t.to_vec1().unwrap();
    v.iter().map(|x| x.to_bits()).collect()
}

/// Feeds a prompt, then the same tokens one by one and in guessed steps of which 1 to 8 tokens are kept. `kv` reads the bits of
/// a cache.
fn steps_store_the_same<C: KvCache + 'static>(
    model: &LlamaModel,
    vocab: u32,
    what: &str,
    mut cache: impl FnMut() -> C,
    kv: impl Fn(&C) -> Vec<Vec<u32>>,
) {
    let text: Vec<u32> = (0..70).map(|i| 3 + (i * i + 5 * i) % (vocab - 3)).collect();
    let start = 13;
    let mut plain = cache();
    model
        .forward(&text[..start], &mut plain, Logits::None)
        .unwrap();
    let mut want = Vec::new();
    for t in &text[start..] {
        let l = model.forward(&[*t], &mut plain, Logits::Last).unwrap();
        want.push(bits(&l.unwrap()));
    }
    for how in 0..2 {
        let mut c = cache();
        model.forward(&text[..start], &mut c, Logits::None).unwrap();
        let mut keep = 0;
        'steps: while c.len() < text.len() {
            let at = c.len();
            keep = keep % (MAX_GUESSES + 1) + 1;
            let n = keep.min(text.len() - at);
            // The kept tokens are the right ones; the ones after them are not.
            let mut tokens = text[at..at + n].to_vec();
            tokens.resize(MAX_GUESSES + 1, 3 + how);
            if keep == 5 {
                // A plain step in between.
                let l = model.forward(&tokens[..n], &mut c, Logits::Last).unwrap();
                assert_eq!(bits(&l.unwrap()), want[at + n - 1 - start], "{what}");
                continue;
            }
            for retry in [true, false] {
                let seg = MixedSegment {
                    tokens: &tokens,
                    cache: &mut c,
                    want_logits: true,
                    guesses: true,
                };
                let rows = model.forward_mixed(&mut [seg]).unwrap().remove(0).unwrap();
                assert_eq!(c.len(), at, "{what}: a guess was committed");
                if retry && keep == 4 {
                    // Given up, and a plain step goes on from there.
                    let l = model.forward(&tokens[..n], &mut c, Logits::Last).unwrap();
                    assert_eq!(bits(&l.unwrap()), want[at + n - 1 - start], "{what}");
                    continue 'steps;
                }
                if retry && keep == 3 {
                    // Given up without a word: the next step starts from the same place.
                    continue;
                }
                for i in 0..n {
                    let got = bits(&rows.get(i).unwrap());
                    assert_eq!(got, want[at + i - start], "{what}: row {i} of {n} at {at}");
                }
                break;
            }
            c.commit_first(n).unwrap();
            assert_eq!(c.len(), at + n);
            assert!(c.commit_first(1).is_err(), "{what}: committed twice");
        }
        assert!(kv(&c) == kv(&plain), "{what}: stored K/V differ");
    }
}

#[test]
fn the_caches_store_what_plain_steps_store() {
    for (spec, model) in models() {
        for dtype in [DType::F32, DType::F16] {
            let what = format!("contiguous {} {dtype:?}", spec.arch);
            let geom = model.kv_geometry(CTX, dtype);
            let new = || {
                mininfer::kv_cache::ContiguousKvCache::with_layout(geom, &Device::Cpu, false)
                    .unwrap()
                    .with_in_place_attention(true)
            };
            steps_store_the_same(&model, spec.vocab, &what, new, |c| {
                (0..geom.n_layer)
                    .map(|l| c.committed(l).unwrap())
                    .map(|(k, v)| [bits(&k), bits(&v)].concat())
                    .collect()
            });
        }
        #[cfg(feature = "kvcachex")]
        for dtype in [DType::F32, DType::F16, mininfer::kv_cache::KV_INT8] {
            let what = format!("kvcachex {} {dtype:?}", spec.arch);
            let geom = model.kv_geometry(CTX, dtype);
            // Without prefix caching, so that nothing is found instead of computed.
            let new = || mininfer::kvx_adapter::KvxPool::new(geom, &Device::Cpu, BLOCK, 24, false);
            let pool = new().unwrap();
            let seq = || pool.sequence(false);
            steps_store_the_same(&model, spec.vocab, &what, seq, |c| {
                pool.check_invariants().unwrap();
                (0..c.len() * geom.n_layer)
                    .map(|i| pool.stored_bits(c, i / geom.n_layer, i % geom.n_layer))
                    .collect::<Result<_, _>>()
                    .unwrap()
            });
            assert_eq!(pool.used_blocks(), 0, "{what}: blocks were not given back");
        }
    }
}

fn caches() -> Vec<CacheKind> {
    let mut c = vec![CacheKind::Contiguous];
    if cfg!(feature = "kvcachex") {
        c.push(CacheKind::Kvcachex);
    }
    c
}

fn session(model: &LlamaModel, cache: CacheKind, max_ctx: usize) -> Session<'_> {
    let cfg = SessionConfig {
        max_ctx,
        cache,
        kv_dtype: DType::F16,
        prefill_chunk: 512,
        reuse_prefix: true,
        kvx_pool_contexts: 3,
    };
    Session::new(model, cfg).unwrap()
}

/// Answers, the reason they ended, the tokens in the cache afterwards and how many of them the next turn found.
type Run = Vec<(Vec<u32>, StopReason, Vec<u32>, usize)>;

/// A conversation of three turns. Ends an answer at a token (`stop`), by the caller (`leave`) or by the limits.
fn talk(s: &mut Session, vocab: u32, temperature: f32, stop: u32, leave: usize) -> Run {
    let mut prompt: Vec<u32> = (0..19).map(|i| 3 + (i * 7) % (vocab - 3)).collect();
    let mut run = Vec::new();
    for turn in 0..3 {
        let mut sampler = Sampler::new(SamplingParams {
            temperature,
            top_p: 0.95,
            top_k: 0,
            seed: 11 + turn,
        });
        let mut n = 0;
        let on = |_| {
            n += 1;
            Ok(n != leave)
        };
        let done = s.generate(&prompt, 27, &mut sampler, on, |t| t == stop);
        let (out, stats) = done.unwrap();
        prompt.extend(&out);
        prompt.extend([4, 9 + turn as u32]);
        run.push((out, stats.stop, s.history().to_vec(), stats.reused_tokens));
        if prompt.len() >= s.cache().geometry().max_ctx {
            break;
        }
    }
    run
}

#[test]
fn a_session_gives_the_same_answers_with_any_guesses() {
    let mut right = 0;
    for (spec, model) in models() {
        for cache in caches() {
            for temperature in [0.0, 1.0] {
                for (max_ctx, leave) in [(CTX, 0), (CTX, 6), (60, 0), (43, 0)] {
                    let plain = |stop| {
                        let mut s = session(&model, cache, max_ctx);
                        talk(&mut s, spec.vocab, temperature, stop, leave)
                    };
                    let free = plain(u32::MAX);
                    // Now with a stop token in the middle of the first answer.
                    let stop = free[0].0[free[0].0.len() / 2];
                    for stop in [u32::MAX, stop] {
                        let want = plain(stop);
                        // The whole text of every turn, for the drafters that know it.
                        let mut texts: Vec<Vec<u32>> = Vec::new();
                        for (i, (out, ..)) in want.iter().enumerate() {
                            let mut t: Vec<u32> = match texts.last() {
                                None => (0..19).map(|i| 3 + (i * 7) % (spec.vocab - 3)).collect(),
                                Some(t) => [t.as_slice(), &[4, 8 + i as u32]].concat(),
                            };
                            t.extend(out);
                            texts.push(t);
                        }
                        texts.reverse();
                        let mut drafters: Vec<(String, Box<dyn Drafter>)> =
                            vec![("Lookup".into(), Box::new(Lookup::default()))];
                        for how in ALL {
                            let texts = texts.clone();
                            let d = Knows {
                                texts,
                                how,
                                calls: 0,
                            };
                            drafters.push((format!("{how:?}"), Box::new(d)));
                        }
                        for (name, d) in drafters {
                            let mut s = session(&model, cache, max_ctx);
                            assert!(s.set_drafter(Some(d)));
                            let got = talk(&mut s, spec.vocab, temperature, stop, leave);
                            let what = format!(
                                "{} {cache:?} temperature {temperature} ctx {max_ctx} leave {leave} stop {stop} {name}",
                                spec.arch
                            );
                            assert!(got == want, "{what}:\n{got:?}\n{want:?}");
                            let prompt = &want[0].2[..19];
                            let mut sampler = Sampler::new(SamplingParams {
                                temperature,
                                top_p: 0.95,
                                top_k: 0,
                                seed: 11,
                            });
                            let (_, st) = s
                                .generate(prompt, 20, &mut sampler, |_| Ok(true), |_| false)
                                .unwrap();
                            assert!(st.right_guesses <= st.guessed_tokens);
                            match name.as_str() {
                                "Right" => right += st.right_guesses,
                                "Wrong" => assert!(st.guessed_tokens > 0, "{what}"),
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(
        right > 100,
        "only {right} right guesses: nothing was tested"
    );
}

/// The rules for JSON follow the answer, not the guesses.
#[test]
fn answers_in_json_stay_the_same() {
    use mininfer::json::{Json, Tokens};
    let (spec, model) = models().remove(0);
    // Every token is a visible character, but the first ends the answer.
    let bytes = |id: u32| (id > 0).then(|| Box::from([0x20 + id as u8]));
    let tokens = std::sync::Arc::new(Tokens::new((0..spec.vocab).map(bytes).collect(), vec![0]));
    let prompt: Vec<u32> = (0..19).map(|i| 3 + (i * 7) % (spec.vocab - 3)).collect();
    let (mut whole, mut right) = (0, 0);
    for cache in caches() {
        for seed in 0..12 {
            let mut ask = |d: Option<Box<dyn Drafter>>| {
                let mut s = session(&model, cache, 200);
                assert!(s.set_drafter(d));
                let mut sampler = Sampler::new(SamplingParams {
                    temperature: (seed % 3) as f32,
                    seed,
                    ..Default::default()
                })
                .json(tokens.clone(), Json::default());
                let run = s.generate(&prompt, 150, &mut sampler, |_| Ok(true), |t| t == 0);
                let (out, stats) = run.unwrap();
                right += stats.right_guesses;
                (out, stats.stop)
            };
            let want = ask(None);
            let visible = want.0.iter().filter(|t| **t > 0);
            let mut json = Json::default();
            assert!(visible.into_iter().all(|t| json.push(0x20 + *t as u8)));
            // An object that is closed by the last token allowed has no room for the token that ends the answer.
            let closed_last = want.0.len() == 150 && want.0.last() != Some(&0);
            let ended = want.1 == StopReason::Eos;
            assert!(
                json.is_complete() == ended || json.is_complete() && closed_last,
                "{want:?}"
            );
            whole += usize::from(json.is_complete());
            for how in ALL {
                let d = Knows {
                    texts: vec![[prompt.as_slice(), &want.0].concat()],
                    how,
                    calls: 0,
                };
                assert!(
                    ask(Some(Box::new(d))) == want,
                    "{cache:?} seed {seed} {how:?}"
                );
            }
        }
    }
    assert!(whole > 0 && right > 100, "{whole} {right}");
}

/// An answer that the caller breaks off with an error leaves a session that can go on.
#[test]
fn an_error_in_the_middle_of_a_guessed_step_loses_nothing() {
    let (spec, model) = models().remove(0);
    let prompt: Vec<u32> = (0..19).map(|i| 3 + (i * 7) % (spec.vocab - 3)).collect();
    for cache in caches() {
        let greedy = || Sampler::new(SamplingParams::default());
        let mut plain = session(&model, cache, CTX);
        let run = plain.generate(&prompt, 30, &mut greedy(), |_| Ok(true), |_| false);
        let want = run.unwrap().0;
        let mut s = session(&model, cache, CTX);
        assert!(s.set_drafter(Some(Box::new(Knows {
            texts: vec![[prompt.as_slice(), &want].concat()],
            how: How::Right,
            calls: 0,
        }))));
        let mut n = 0;
        let fail = |_| {
            n += 1;
            match n {
                5 => Err(mininfer::error::MiError::Config("gone".into())),
                _ => Ok(true),
            }
        };
        assert!(s
            .generate(&prompt, 30, &mut greedy(), fail, |_| false)
            .is_err());
        assert_eq!(s.history().len(), s.cache().len());
        let run = s.generate(&prompt, 30, &mut greedy(), |_| Ok(true), |_| false);
        assert_eq!(run.unwrap().0, want);
    }
}

#[test]
fn caches_that_are_not_exact_take_no_guesses() {
    let (spec, model) = models().remove(0);
    for kind in [CacheKind::ContiguousMatmul, CacheKind::Concat] {
        let cfg = SessionConfig {
            max_ctx: CTX,
            cache: kind,
            kv_dtype: DType::F32,
            prefill_chunk: 512,
            reuse_prefix: false,
            kvx_pool_contexts: 1,
        };
        let mut s = Session::new(&model, cfg).unwrap();
        assert!(!s.set_drafter(Some(Box::new(Lookup::default()))));
        let prompt = [vec![5; 9], vec![spec.vocab - 1]].concat();
        let mut greedy = Sampler::new(SamplingParams::default());
        let run = s.generate(&prompt, 20, &mut greedy, |_| Ok(true), |_| false);
        assert_eq!(run.unwrap().1.guessed_tokens, 0);
        let geom = model.kv_geometry(CTX, DType::F32);
        let mut c = build_cache(kind, geom, &Device::Cpu).unwrap();
        assert!(c.begin_guess(&[1, 2]).is_err() && c.commit_first(1).is_err());
    }
}

#[cfg(feature = "kvcachex")]
mod company {
    use super::*;
    use mininfer::batch::{
        BatchConfig, BatchEngine, BatchOptions, CacheSource, Request, RequestResult, Schedule,
    };
    use mininfer::kvx_adapter::KvxPool;
    use std::rc::Rc;

    /// Ten requests with a shared beginning; they wait for each other and for blocks.
    fn requests(vocab: u32) -> Vec<Request> {
        (0..10)
            .map(|id| Request {
                id,
                prompt: (0..24 + 5 * (id as u32 % 3))
                    .map(|i| 3 + (i * 7 + if i > 20 { id as u32 } else { 0 }) % (vocab - 3))
                    .collect(),
                max_new: 9 + 8 * (id % 4),
                sampling: SamplingParams {
                    temperature: (id % 2) as f32,
                    seed: id as u64,
                    ..Default::default()
                },
                namespace: 0,
            })
            .collect()
    }

    #[test]
    fn a_batch_gives_the_same_answers_with_any_guesses() {
        let mut right = 0;
        for (spec, model) in models() {
            for kv_dtype in [DType::F16, mininfer::kv_cache::KV_INT8] {
                for (max_batch, schedule) in [
                    (4, Schedule::Serial),
                    (4, Schedule::Chunked { budget: 16 }),
                    (3, Schedule::Mixed { budget: 16 }),
                    (1, Schedule::Chunked { budget: 16 }),
                ] {
                    let run = |d: Option<Rc<mininfer::batch::NewDrafter>>, stop: u32| {
                        let geom = model.kv_geometry(CTX, kv_dtype);
                        // Tight: only two or three of these fit, so a guess that took a block too many would show.
                        let pool = KvxPool::new(geom, &Device::Cpu, BLOCK, 15, true).unwrap();
                        let cfg = BatchConfig {
                            max_batch,
                            max_ctx: 52,
                            prefill_chunk: 512,
                            schedule,
                        };
                        let source = CacheSource::Kvx {
                            pool: pool.clone(),
                            gather_only: false,
                        };
                        let opts = BatchOptions {
                            kv_dtype,
                            ..Default::default()
                        };
                        let mut e = BatchEngine::with_options(&model, cfg, source, opts).unwrap();
                        assert!(e.set_drafter(d).unwrap());
                        for r in requests(spec.vocab) {
                            e.submit(r).unwrap();
                        }
                        while e.step(&|t| t == stop).unwrap() {
                            pool.check_invariants().unwrap();
                        }
                        assert_eq!(pool.used_blocks(), 0);
                        let mut done = e.take_finished();
                        done.sort_by_key(|r| r.id);
                        (done, e.stats())
                    };
                    let short = |d: &[RequestResult]| -> Vec<(Vec<u32>, StopReason)> {
                        d.iter().map(|r| (r.tokens.clone(), r.stop)).collect()
                    };
                    let free = run(None, u32::MAX).0;
                    let stop = free[3].tokens[free[3].tokens.len() / 2];
                    for stop in [u32::MAX, stop] {
                        let want = run(None, stop).0;
                        assert_eq!(want.len(), 10);
                        let texts: Vec<Vec<u32>> = requests(spec.vocab)
                            .iter()
                            .zip(&want)
                            .map(|(r, d)| [r.prompt.as_slice(), &d.tokens].concat())
                            .collect();
                        for how in ALL {
                            let texts = texts.clone();
                            let new = move || -> Box<dyn Drafter> {
                                Box::new(Knows {
                                    texts: texts.clone(),
                                    how,
                                    calls: 0,
                                })
                            };
                            let (got, st) = run(Some(Rc::new(new)), stop);
                            let what = format!(
                                "{} {kv_dtype:?} {} of {max_batch} stop {stop} {how:?}",
                                spec.arch,
                                schedule.label()
                            );
                            assert_eq!(short(&got), short(&want), "{what}");
                            assert!(st.guessed_tokens > 0, "{what}");
                            right += st.right_guesses;
                        }
                        let new = || -> Box<dyn Drafter> { Box::new(Lookup::default()) };
                        assert_eq!(short(&run(Some(Rc::new(new)), stop).0), short(&want));
                    }
                }
            }
        }
        assert!(
            right > 500,
            "only {right} right guesses: nothing was tested"
        );
    }
}
