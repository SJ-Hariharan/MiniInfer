// Graph-capturable single-sequence decode kernels for MiniInfer's CUDA path (NVRTC, no headers).
//
// Every launch has a FIXED grid and reads the current position from device memory (`pos[0]` =
// index of the token being decoded), so one captured CUDA graph serves every decode step:
//   mi_kv_write_*     K/V of the new token -> the contiguous cache at pos[0]
//   mi_attn_part_*    split-K attention: grid (kvh, n_part), one block per KV head serving its
//                     G = n_head / kvh query heads; partition y covers positions
//                     [y*PART, (y+1)*PART) clipped to len = pos[0] + 1; empty partitions write
//                     (m = -inf, l = 0) and return
//   mi_attn_combine   merges the partitions of each head (online-softmax rescaling)
//   mi_pos_inc        pos[0] += 1 (last node of the graph)
// Cache layouts are MiniInfer's ContiguousKvCache: V (kvh, max_ctx, d); K (kvh, d, max_ctx) when
// k_transposed, else (kvh, max_ctx, d). "_f16" kernels store K/V as IEEE half bit patterns.
// Shared-memory sizes are static: d <= MI_MAX_D, PART == MI_PART, blockDim.x == MI_THREADS.

#ifndef MI_EXTERN_C
#define MI_EXTERN_C extern "C"
#endif
#define MI_PART 64
#define MI_THREADS 128
#if MI_THREADS != 2 * MI_PART
#error "mi_attn_part splits each position's head dims over 2 threads: MI_THREADS == 2 * MI_PART"
#endif
#define MI_MAX_D 256
#define MI_MAX_G 8
#define MI_NEG_INF __int_as_float(0xff800000u)

__device__ __forceinline__ float mi_h2f(unsigned short h) {
#ifdef MI_EMULATION
    return mi_emu_h2f(h);
#else
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
#endif
}

__device__ __forceinline__ unsigned short mi_f2h(float f) {
#ifdef MI_EMULATION
    return mi_emu_f2h(f);
#else
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
#endif
}

__device__ __forceinline__ float mi_ld(const float* p, unsigned long long i) { return p[i]; }
__device__ __forceinline__ float mi_ld(const unsigned short* p, unsigned long long i) { return mi_h2f(p[i]); }
__device__ __forceinline__ void mi_st(float* p, unsigned long long i, float v) { p[i] = v; }
__device__ __forceinline__ void mi_st(unsigned short* p, unsigned long long i, float v) { p[i] = mi_f2h(v); }

// Interleaved RoPE (Candle's rope_i) of element dd of the row x: pairs (2i, 2i+1) are rotated by
// the angle whose cos/sin are rc[i]/rs[i] (the cos/sin rows of the token's position, d/2 each).
__device__ __forceinline__ float mi_rope_at(const float* __restrict__ x, const float* __restrict__ rc,
                                            const float* __restrict__ rs, unsigned dd) {
    const unsigned i = dd / 2;
    return (dd & 1u) ? x[dd - 1] * rs[i] + x[dd] * rc[i] : x[dd] * rc[i] - x[dd + 1] * rs[i];
}

// grid (kvh), block (MI_THREADS); k, v: (kvh, d) f32 rows of the new token, k before RoPE
// (applied here from rc/rs).
template <typename T>
__device__ void mi_kv_write(const float* __restrict__ k, const float* __restrict__ v, T* __restrict__ kc,
                            T* __restrict__ vc, const unsigned* __restrict__ pos, const float* __restrict__ rc,
                            const float* __restrict__ rs, unsigned d,
                            unsigned max_ctx, int k_transposed) {
    const unsigned h = blockIdx.x;
    const unsigned long long p = pos[0];
    for (unsigned dd = threadIdx.x; dd < d; dd += blockDim.x) {
        const unsigned long long kidx = k_transposed ? ((unsigned long long)h * d + dd) * max_ctx + p
                                                     : ((unsigned long long)h * max_ctx + p) * d + dd;
        mi_st(kc, kidx, mi_rope_at(k + h * d, rc, rs, dd));
        mi_st(vc, ((unsigned long long)h * max_ctx + p) * d + dd, v[h * d + dd]);
    }
}

// Block-wide reduction over MI_THREADS values (op 0 = max, 1 = sum). All threads get the result,
// combined in the same order on every thread. Warp shuffles, then one value per warp in `red`.
__device__ __forceinline__ float mi_block_reduce(float x, float* red, int op) {
    for (unsigned o = 16; o > 0; o >>= 1) {
        const float y = __shfl_xor_sync(0xffffffffu, x, o);
        x = op == 0 ? fmaxf(x, y) : x + y;
    }
    const unsigned w = threadIdx.x / 32, lane = threadIdx.x % 32;
    __syncthreads();  // `red` may still be read by the caller's previous use
    if (lane == 0) red[w] = x;
    __syncthreads();
    float r = red[0];
    for (unsigned k = 1; k < MI_THREADS / 32; ++k) r = op == 0 ? fmaxf(r, red[k]) : r + red[k];
    __syncthreads();
    return r;
}

// Warp-wide reduction (op 0 = max, 1 = sum); every lane gets the result.
__device__ __forceinline__ float mi_warp_reduce(float x, int op) {
    for (unsigned o = 16; o > 0; o >>= 1) {
        const float y = __shfl_xor_sync(0xffffffffu, x, o);
        x = op == 0 ? fmaxf(x, y) : x + y;
    }
    return x;
}

// grid (kvh, n_part), block (MI_THREADS). q: (n_head, d) f32 before RoPE (applied here).
// One block serves the G = n_head / kvh query heads that share KV head blockIdx.x, so each K and V
// element of the partition is read once per group, not once per query head (G <= MI_MAX_G).
// part_acc: (n_head, n_part, d) unnormalised sums; part_ml: (n_head, n_part, 2) = (max, sum exp).
template <typename T>
__device__ void mi_attn_part(const float* __restrict__ q, const T* __restrict__ kc, const T* __restrict__ vc,
                             const unsigned* __restrict__ pos, const float* __restrict__ rc,
                             const float* __restrict__ rs, float* __restrict__ part_acc,
                             float* __restrict__ part_ml, unsigned n_head, unsigned kvh, unsigned d,
                             unsigned max_ctx, int k_transposed, float scale) {
    __shared__ float qs[MI_MAX_G * MI_MAX_D];
    __shared__ float sc[MI_MAX_G * MI_PART];
    __shared__ float gred[MI_MAX_G * MI_THREADS];
    const unsigned g = blockIdx.x, y = blockIdx.y, n_part = gridDim.y, t = threadIdx.x;
    const unsigned G = n_head / kvh, h0 = g * G;
    const unsigned len = pos[0] + 1;
    const unsigned start = y * MI_PART;
    if (start >= len) {
        for (unsigned i = t; i < G * d; i += blockDim.x)
            part_acc[((unsigned long long)(h0 + i / d) * n_part + y) * d + i % d] = 0.0f;
        if (t < G) {
            const unsigned long long pb = (unsigned long long)(h0 + t) * n_part + y;
            part_ml[pb * 2] = MI_NEG_INF;
            part_ml[pb * 2 + 1] = 0.0f;
        }
        return;
    }
    const unsigned end = min(start + MI_PART, len), np = end - start;
    for (unsigned i = t; i < G * d; i += blockDim.x)
        qs[(i / d) * MI_MAX_D + i % d] = mi_rope_at(q + (h0 + i / d) * d, rc, rs, i % d) * scale;
    __syncthreads();
    // Scores: thread t takes position start + t % MI_PART and half t / MI_PART of the head
    // dimensions (coalesced across threads when K is transposed); each K element it loads is used
    // for all G heads. The halves are summed below.
    {
        const unsigned pl = t % MI_PART, half = t / MI_PART;
        const unsigned dh = (d + 1) / 2, d0 = half * dh, d1 = min(d, d0 + dh);
        float s[MI_MAX_G];
#pragma unroll
        for (unsigned gi = 0; gi < MI_MAX_G; ++gi) s[gi] = 0.0f;
        if (pl < np) {
            const unsigned p = start + pl;
            const unsigned long long base = k_transposed ? (unsigned long long)g * d * max_ctx + p
                                                         : ((unsigned long long)g * max_ctx + p) * d;
            const unsigned long long stride = k_transposed ? max_ctx : 1;
#pragma unroll 4
            for (unsigned dd = d0; dd < d1; ++dd) {
                const float kv = mi_ld(kc, base + (unsigned long long)dd * stride);
#pragma unroll
                for (unsigned gi = 0; gi < MI_MAX_G; ++gi)
                    if (gi < G) s[gi] += qs[gi * MI_MAX_D + dd] * kv;
            }
        }
#pragma unroll
        for (unsigned gi = 0; gi < MI_MAX_G; ++gi)
            if (gi < G) gred[gi * MI_THREADS + t] = s[gi];
    }
    __syncthreads();
    // Softmax of each head's scores: warp w takes heads w, w + 4, ... (no block-wide barriers).
    {
        const unsigned w = t / 32, lane = t % 32;
        for (unsigned gi = w; gi < G; gi += MI_THREADS / 32) {
            const float* gr = gred + gi * MI_THREADS;
            float* scg = sc + gi * MI_PART;
            float mx = MI_NEG_INF;
            for (unsigned pl = lane; pl < np; pl += 32) {
                const float s = gr[pl] + gr[pl + MI_PART];
                scg[pl] = s;
                mx = fmaxf(mx, s);
            }
            mx = mi_warp_reduce(mx, 0);
            float sum = 0.0f;
            for (unsigned pl = lane; pl < np; pl += 32) {
                const float e = expf(scg[pl] - mx);
                scg[pl] = e;
                sum += e;
            }
            sum = mi_warp_reduce(sum, 1);
            if (lane == 0) {
                const unsigned long long pb = (unsigned long long)(h0 + gi) * n_part + y;
                part_ml[pb * 2] = mx;
                part_ml[pb * 2 + 1] = sum;
            }
        }
    }
    __syncthreads();  // sc[] complete; gred[] free for reuse
    // Weighted V sum, each V element loaded once for all G heads. With d < MI_THREADS, `grp_n`
    // thread groups each take every grp_n-th position for one output element, summed via gred.
    const unsigned grp_n = d < MI_THREADS ? MI_THREADS / d : 1;
    const unsigned long long vg = (unsigned long long)g * max_ctx * d;
    if (grp_n == 1) {
        for (unsigned dd = t; dd < d; dd += blockDim.x) {
            float acc[MI_MAX_G];
#pragma unroll
            for (unsigned gi = 0; gi < MI_MAX_G; ++gi) acc[gi] = 0.0f;
#pragma unroll 4
            for (unsigned p = start; p < end; ++p) {
                const float v = mi_ld(vc, vg + (unsigned long long)p * d + dd);
#pragma unroll
                for (unsigned gi = 0; gi < MI_MAX_G; ++gi)
                    if (gi < G) acc[gi] += sc[gi * MI_PART + p - start] * v;
            }
#pragma unroll
            for (unsigned gi = 0; gi < MI_MAX_G; ++gi)
                if (gi < G) part_acc[((unsigned long long)(h0 + gi) * n_part + y) * d + dd] = acc[gi];
        }
    } else {
        const unsigned dd = t % d, grp = t / d;
        float acc[MI_MAX_G];
#pragma unroll
        for (unsigned gi = 0; gi < MI_MAX_G; ++gi) acc[gi] = 0.0f;
        if (grp < grp_n) {
#pragma unroll 4
            for (unsigned p = start + grp; p < end; p += grp_n) {
                const float v = mi_ld(vc, vg + (unsigned long long)p * d + dd);
#pragma unroll
                for (unsigned gi = 0; gi < MI_MAX_G; ++gi)
                    if (gi < G) acc[gi] += sc[gi * MI_PART + p - start] * v;
            }
        }
#pragma unroll
        for (unsigned gi = 0; gi < MI_MAX_G; ++gi)
            if (gi < G) gred[gi * MI_THREADS + t] = acc[gi];
        __syncthreads();
        for (unsigned i = t; i < G * d; i += blockDim.x) {
            const unsigned gi = i / d, e = i % d;
            float a = 0.0f;
            for (unsigned k = 0; k < grp_n; ++k) a += gred[gi * MI_THREADS + k * d + e];
            part_acc[((unsigned long long)(h0 + gi) * n_part + y) * d + e] = a;
        }
    }
}

// grid (n_head), block (MI_THREADS). out: (n_head, d) f32.
MI_EXTERN_C __global__ void mi_attn_combine(const float* __restrict__ part_acc, const float* __restrict__ part_ml,
                                           const unsigned* __restrict__ pos, float* __restrict__ out,
                                           unsigned d, unsigned n_part) {
    const unsigned h = blockIdx.x;
    const unsigned used = min(n_part, (pos[0] + 1 + MI_PART - 1) / MI_PART);
    float m = MI_NEG_INF;
    for (unsigned i = 0; i < used; ++i) m = fmaxf(m, part_ml[((unsigned long long)h * n_part + i) * 2]);
    float l = 0.0f;
    for (unsigned i = 0; i < used; ++i) {
        const unsigned long long b = ((unsigned long long)h * n_part + i) * 2;
        l += part_ml[b + 1] * expf(part_ml[b] - m);
    }
    for (unsigned dd = threadIdx.x; dd < d; dd += blockDim.x) {
        float acc = 0.0f;
        for (unsigned i = 0; i < used; ++i) {
            const unsigned long long b = (unsigned long long)h * n_part + i;
            acc += part_acc[b * d + dd] * expf(part_ml[b * 2] - m);
        }
        out[h * d + dd] = acc / l;
    }
}

// grid (rows), block (MI_THREADS). y = x * rsqrt(mean(x^2) + eps) * w for each row of n f32.
// One block per row: Candle's rmsnorm uses a single warp per row when n < 1024, which leaves a
// decode-sized (one row) norm latency-bound (~13.6 us per call on a T4).
MI_EXTERN_C __global__ void mi_rmsnorm_f32(const float* __restrict__ x, const float* __restrict__ w,
                                          float* __restrict__ y, unsigned n, float eps) {
    __shared__ float red[MI_THREADS];
    const unsigned long long base = (unsigned long long)blockIdx.x * n;
    float s = 0.0f;
    for (unsigned i = threadIdx.x; i < n; i += MI_THREADS) {
        const float v = x[base + i];
        s += v * v;
    }
    const float r = rsqrtf(mi_block_reduce(s, red, 1) / (float)n + eps);
    for (unsigned i = threadIdx.x; i < n; i += MI_THREADS) y[base + i] = x[base + i] * r * w[i];
}

// grid (rows), block (MI_THREADS). xo = x + dx (the residual add), y = rmsnorm(xo) * w: the add
// and the norm that always follows it in one launch.
MI_EXTERN_C __global__ void mi_add_rmsnorm_f32(const float* __restrict__ x, const float* __restrict__ dx,
                                              const float* __restrict__ w, float* __restrict__ xo,
                                              float* __restrict__ y, unsigned n, float eps) {
    __shared__ float red[MI_THREADS];
    const unsigned long long base = (unsigned long long)blockIdx.x * n;
    float s = 0.0f;
    for (unsigned i = threadIdx.x; i < n; i += MI_THREADS) {
        const float v = x[base + i] + dx[base + i];
        xo[base + i] = v;
        s += v * v;
    }
    const float r = rsqrtf(mi_block_reduce(s, red, 1) / (float)n + eps);
    for (unsigned i = threadIdx.x; i < n; i += MI_THREADS) y[base + i] = xo[base + i] * r * w[i];
}

// grid (ceil(n / MI_THREADS)), block (MI_THREADS). y = silu(g) * u, the SwiGLU gate (one launch
// instead of Candle's silu and mul).
MI_EXTERN_C __global__ void mi_silu_mul_f32(const float* __restrict__ g, const float* __restrict__ u,
                                           float* __restrict__ y, unsigned n) {
    const unsigned i = blockIdx.x * MI_THREADS + threadIdx.x;
    if (i < n) {
        const float a = g[i];
        y[i] = a / (1.0f + expf(-a)) * u[i];
    }
}

MI_EXTERN_C __global__ void mi_pos_inc(unsigned* pos) {
    if (threadIdx.x == 0 && blockIdx.x == 0) pos[0] += 1;
}

MI_EXTERN_C __global__ void mi_kv_write_f32(const float* k, const float* v, float* kc, float* vc, const unsigned* pos,
                                           const float* rc, const float* rs, unsigned d, unsigned max_ctx,
                                           int k_transposed) {
    mi_kv_write(k, v, kc, vc, pos, rc, rs, d, max_ctx, k_transposed);
}
MI_EXTERN_C __global__ void mi_kv_write_f16(const float* k, const float* v, unsigned short* kc, unsigned short* vc,
                                           const unsigned* pos, const float* rc, const float* rs, unsigned d,
                                           unsigned max_ctx, int k_transposed) {
    mi_kv_write(k, v, kc, vc, pos, rc, rs, d, max_ctx, k_transposed);
}
MI_EXTERN_C __global__ void mi_attn_part_f32(const float* q, const float* kc, const float* vc, const unsigned* pos,
                                            const float* rc, const float* rs, float* part_acc, float* part_ml,
                                            unsigned n_head, unsigned kvh, unsigned d, unsigned max_ctx,
                                            int k_transposed, float scale) {
    mi_attn_part(q, kc, vc, pos, rc, rs, part_acc, part_ml, n_head, kvh, d, max_ctx, k_transposed, scale);
}
MI_EXTERN_C __global__ void mi_attn_part_f16(const float* q, const unsigned short* kc, const unsigned short* vc,
                                            const unsigned* pos, const float* rc, const float* rs, float* part_acc,
                                            float* part_ml, unsigned n_head, unsigned kvh, unsigned d,
                                            unsigned max_ctx, int k_transposed, float scale) {
    mi_attn_part(q, kc, vc, pos, rc, rs, part_acc, part_ml, n_head, kvh, d, max_ctx, k_transposed, scale);
}
