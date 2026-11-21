//! Optional adapter: KVCacheX (a separate project) as a MiniInfer KV cache.
//!
//! KVCacheX owns block allocation, the exact token-level prefix index and K/V storage
//! (`PagedKvCache<CpuKvStorage>`, f32 host memory). MiniInfer keeps the forward pass.
//!
//! Boundary and its copies, per layer and step:
//! - write: new K/V `(kv_heads, s, d)` -> position-major `(s, kv_heads * d)` host rows -> `write_range`;
//! - read: `read_range_into` gathers all `L` positions into a scratch buffer, which is then
//!   re-laid out into the `(kv_heads, L, d)` / `(kv_heads, d, L)` tensors attention needs.
//!
//! In `gather` mode the read side copies O(L) per layer per decode step (like the concat
//! baseline), because Candle's attention needs dense tensors and KVCacheX's CPU storage is
//! block-major; measured -60..-70% decode throughput. The default `mirror` mode keeps a
//! MiniInfer contiguous cache for the active sequence: the reused prefix is gathered from
//! KVCacheX once per request, new positions go to both, and attention reads the mirror.
//! KVCacheX then acts as the cross-request prefix store. Costs: one O(prefix) gather per
//! request and the mirror's memory. See docs/kvcachex-evaluation.md.

use candle_core::{DType, Device, Tensor};
use kvcachex::{CacheConfig, CpuKvStorage, ModelGeometry, PagedKvCache, SeqId};

use crate::error::{MiError, Result};
use crate::kv_cache::{CacheOptions, ContiguousKvCache, KvCache, KvGeometry, KvView};

fn kvx_err(e: kvcachex::CacheError) -> MiError {
    MiError::Config(format!("kvcachex: {e}"))
}

pub struct KvxCache {
    geom: KvGeometry,
    k_transposed: bool,
    cache: PagedKvCache<CpuKvStorage>,
    seq: Option<SeqId>,
    /// Committed positions of the current request.
    len: usize,
    /// Positions below this were served by the prefix cache and are already stored.
    computed_floor: usize,
    pending: Vec<usize>,
    kbuf: Vec<f32>,
    vbuf: Vec<f32>,
    block_bytes: usize,
    total_bytes: usize,
    /// Dense copy of the active sequence served to attention (`None` = gather mode).
    mirror: Option<ContiguousKvCache>,
}

impl KvxCache {
    pub fn new(geom: KvGeometry, device: &Device, opts: CacheOptions) -> Result<Self> {
        if !device.is_cpu() {
            return Err(MiError::Unsupported(
                "the KVCacheX adapter supports the CPU backend only".into(),
            ));
        }
        if geom.dtype != DType::F32 {
            return Err(MiError::Unsupported(
                "the KVCacheX adapter stores f32 K/V only".into(),
            ));
        }
        let bs = opts.block_size.max(1);
        let num_blocks = (geom.max_ctx.div_ceil(bs) * opts.pool_contexts.max(1)) as u32;
        let mg = ModelGeometry {
            name: "mininfer".into(),
            num_layers: geom.n_layer as u32,
            num_query_heads: geom.n_kv_head as u32, // only kv heads matter for storage
            num_kv_heads: geom.n_kv_head as u32,
            head_dim: geom.head_dim as u32,
            dtype: kvcachex::DType::F32,
        };
        let cfg = CacheConfig {
            block_size: bs as u32,
            num_blocks,
            enable_prefix_caching: opts.prefix_caching,
        };
        let cache = PagedKvCache::new_cpu(&mg, cfg);
        let layout = *kvcachex::KvStorage::layout(cache.storage());
        let block_bytes = layout.block_elems() * 4;
        let total_bytes = layout
            .total_bytes()
            .map_err(|e| MiError::Config(e.to_string()))?;
        let w = geom.n_kv_head * geom.head_dim;
        Ok(Self {
            geom,
            k_transposed: true,
            cache,
            seq: None,
            len: 0,
            computed_floor: 0,
            pending: vec![0; geom.n_layer],
            kbuf: vec![0.0; geom.max_ctx * w],
            vbuf: vec![0.0; geom.max_ctx * w],
            block_bytes,
            total_bytes,
            mirror: if opts.kvx_mirror {
                Some(ContiguousKvCache::new(geom, device)?)
            } else {
                None
            },
        })
    }

    /// Copy positions `0..n` of the active sequence from KVCacheX into the mirror.
    fn fill_mirror(&mut self, n: usize) -> Result<()> {
        let Some(mirror) = self.mirror.as_mut() else {
            return Ok(());
        };
        mirror.truncate(0)?;
        if n == 0 {
            return Ok(());
        }
        let seq = self
            .seq
            .ok_or_else(|| MiError::Config("kvcachex: no active sequence".into()))?;
        let (h, d) = (self.geom.n_kv_head, self.geom.head_dim);
        let w = h * d;
        for layer in 0..self.geom.n_layer {
            let (kb, vb) = (&mut self.kbuf[..n * w], &mut self.vbuf[..n * w]);
            self.cache
                .read_range_into(seq, 0, layer as u32, kb, vb)
                .map_err(kvx_err)?;
            let k = Tensor::from_slice(kb, (n, h, d), &Device::Cpu)?.transpose(0, 1)?;
            let v = Tensor::from_slice(vb, (n, h, d), &Device::Cpu)?.transpose(0, 1)?;
            mirror.append(layer, &k, &v)?;
        }
        mirror.commit(n)
    }

    fn release(&mut self) -> Result<()> {
        if let Some(seq) = self.seq.take() {
            self.cache.release(seq).map_err(kvx_err)?;
        }
        self.len = 0;
        self.computed_floor = 0;
        if let Some(m) = self.mirror.as_mut() {
            m.truncate(0)?;
        }
        Ok(())
    }

    fn seq(&self) -> Result<SeqId> {
        self.seq
            .ok_or_else(|| MiError::Config("kvcachex: no active sequence".into()))
    }
}

impl Drop for KvxCache {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

impl KvCache for KvxCache {
    fn geometry(&self) -> KvGeometry {
        self.geom
    }
    fn len(&self) -> usize {
        self.len
    }

    fn start_request(&mut self, prompt: &[u32]) -> Result<Option<usize>> {
        if prompt.len() > self.geom.max_ctx {
            return Err(MiError::ContextFull {
                needed: prompt.len(),
                max_ctx: self.geom.max_ctx,
            });
        }
        self.release()?;
        let adm = self.cache.create_sequence(0, prompt).map_err(|e| match e {
            kvcachex::CacheError::OutOfBlocks { needed, available } => MiError::OutOfMemory(
                format!("kvcachex pool: need {needed} blocks, {available} free"),
            ),
            e => kvx_err(e),
        })?;
        self.seq = Some(adm.seq);
        self.computed_floor = adm.cached_tokens;
        self.len = adm.cached_tokens.min(prompt.len().saturating_sub(1));
        self.fill_mirror(self.len)?;
        Ok(Some(self.len))
    }

    fn begin_step(&mut self, tokens: &[u32]) -> Result<()> {
        if self.seq.is_none() {
            // used without start_request (direct forward calls): open a sequence for these tokens
            let adm = self.cache.create_sequence(0, tokens).map_err(kvx_err)?;
            self.seq = Some(adm.seq);
            self.computed_floor = 0;
            self.len = 0;
            // a direct caller computes everything; ignore any prefix hit
            if adm.cached_tokens > 0 {
                self.computed_floor = adm.cached_tokens;
            }
            return Ok(());
        }
        let seq = self.seq()?;
        let have = self.cache.manager().len(seq).map_err(kvx_err)?;
        let end = self.len + tokens.len();
        if end > self.geom.max_ctx {
            return Err(MiError::ContextFull {
                needed: end,
                max_ctx: self.geom.max_ctx,
            });
        }
        if end > have {
            self.cache
                .append_tokens(seq, &tokens[have - self.len..])
                .map_err(kvx_err)?;
        }
        Ok(())
    }

    fn append(&mut self, layer: usize, k: &Tensor, v: &Tensor) -> Result<KvView> {
        let (h, s, d) = k.dims3()?;
        if layer >= self.geom.n_layer || (h, d) != (self.geom.n_kv_head, self.geom.head_dim) {
            return Err(MiError::Config(format!(
                "kv shape mismatch: {:?} for layer {layer}",
                k.dims()
            )));
        }
        let seq = self.seq()?;
        let w = h * d;
        let total = self.len + s;
        // write positions not already present from the prefix cache
        let start = self.len.max(self.computed_floor);
        if start < total {
            let rows = |t: &Tensor| -> Result<Vec<f32>> {
                Ok(t.to_dtype(DType::F32)?
                    .transpose(0, 1)?
                    .contiguous()?
                    .flatten_all()?
                    .to_vec1::<f32>()?)
            };
            let (kr, vr) = (rows(k)?, rows(v)?);
            let off = (start - self.len) * w;
            self.cache
                .write_range(seq, start, layer as u32, &kr[off..], &vr[off..])
                .map_err(kvx_err)?;
        }
        if let Some(m) = self.mirror.as_mut() {
            self.pending[layer] = s;
            return m.append(layer, k, v);
        }
        // gather 0..total in position order
        let (kb, vb) = (&mut self.kbuf[..total * w], &mut self.vbuf[..total * w]);
        self.cache
            .read_range_into(seq, 0, layer as u32, kb, vb)
            .map_err(kvx_err)?;
        let kt = Tensor::from_slice(kb, (total, h, d), &Device::Cpu)?;
        let vt = Tensor::from_slice(vb, (total, h, d), &Device::Cpu)?;
        let v = vt.transpose(0, 1)?.contiguous()?;
        let k = if self.k_transposed {
            kt.permute((1, 2, 0))?.contiguous()?
        } else {
            kt.transpose(0, 1)?.contiguous()?
        };
        self.pending[layer] = s;
        Ok(KvView {
            k,
            v,
            k_transposed: self.k_transposed,
        })
    }

    fn commit(&mut self, s: usize) -> Result<()> {
        if self.pending.iter().any(|&p| p != s) {
            return Err(MiError::Config(format!(
                "commit({s}) but layers appended {:?}",
                self.pending
            )));
        }
        let seq = self.seq()?;
        let new_len = self.len + s;
        if new_len > self.computed_floor {
            self.cache.mark_computed(seq, new_len).map_err(kvx_err)?;
            self.computed_floor = new_len;
        }
        if let Some(m) = self.mirror.as_mut() {
            m.commit(s)?;
        }
        self.len = new_len;
        self.pending.iter_mut().for_each(|p| *p = 0);
        Ok(())
    }

    fn truncate(&mut self, len: usize) -> Result<()> {
        match len {
            l if l == self.len => Ok(()),
            0 => self.release(),
            _ => Err(MiError::Unsupported(
                "kvcachex sequences cannot be truncated; use start_request".into(),
            )),
        }
    }

    fn allocated_bytes(&self) -> usize {
        self.total_bytes + self.mirror.as_ref().map_or(0, |m| m.allocated_bytes())
    }

    fn used_bytes(&self) -> usize {
        self.cache.manager().stats().used_blocks as usize * self.block_bytes
    }

    fn name(&self) -> &'static str {
        if self.mirror.is_some() {
            "kvcachex"
        } else {
            "kvcachex-gather"
        }
    }

    fn stats_json(&self) -> serde_json::Value {
        let st = self.cache.manager().stats();
        let c = &st.counters;
        serde_json::json!({
            "block_size": st.block_size, "total_blocks": st.total_blocks, "used_blocks": st.used_blocks,
            "cached_free_blocks": st.cached_free_blocks, "evictions": c.evictions,
            "prefix_query_blocks": c.prefix_query_blocks, "prefix_hit_blocks": c.prefix_hit_blocks,
            "prefix_hit_tokens": c.prefix_hit_tokens, "prompt_tokens": c.prompt_tokens,
        })
    }
}
