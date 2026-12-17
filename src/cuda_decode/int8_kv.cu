// E47: int8 K/V for MiniInfer's contiguous CUDA cache (NVRTC). Compiled as its OWN module, appended
// to kernels.cu + flash_prefill.cu (whose helpers it uses: mi_h2f / mi_f2h / MI_NEG_INF /
// mi_warp_reduce / mi_mma16816 / mi_pack_* / mi_fa_exp2 / MI_FA_*), and only when an int8 cache is
// built, so nothing here can affect the f32/f16 kernels or their module.
//
// Format: KVCacheX's `int8-absmax-token-head`. Every (layer, K or V, kv head, position) vector of D
// values is stored as D int8 q and one f32 scale s: amax = max |x|; amax == 0 -> s = 0, q = 0; else
// s = amax / 127, q = clamp(round(x * (127 / amax)), -127, 127) (round half away from zero). The
// decoded value is q * s. Bit-identical to kvcachex::QuantizedKvStorage::quantize_into for finite x.
//
// Layout (per layer): q (kvh, max_ctx, D) int8 row-major; s (kvh, max_ctx) f32.
//
// E58 attention-sink protection: the first `sink` positions (0 <= sink <= MI_I8_SINK_MAX) are ALSO
// stored as f16 in side buffers ksk / vsk (kvh, sink, D), and every attention kernel reads those
// positions from them instead of the int8 payload. E56 (tests/quant_noise.rs) located the int8
// format's worst error at the first positions, whose K/V vectors carry outlier channels that make
// one per-128-value scale coarse (the chat-template start token: max |dlogit| 5.29 -> 1.32 with 4
// positions exact, below the f16-vs-f32 floor of 1.92 in the same Q8_0-weight setting). sink == 0
// is the E47 format exactly (the side buffers are then never read or written).
//
//   mi_i8_kv_write      K/V rows of s new positions -> the cache at positions pos0 .. pos0 + s
//   mi_flash_prefill_i8_d{64,128}  E34's tensor-core causal prefill with K/V tiles dequantized while
//                       loaded (q * s rounded to f16 in shared memory: the mma inputs are f16, as with
//                       the f16 cache and as in llama.cpp's flash attention over quantized K/V)
//   mi_attn_part_i8_d{64,128}_g{4,8}  split-K decode of one query row (q after RoPE), f32 math on
//                       the exact decoded values q * s; grid (kvh, n_part), partition y covers
//                       positions [y * MI_PART, ...) clipped to len; every launched partition is
//                       non-empty (n_part = ceil(len / MI_PART))
//   mi_attn_combine_i8  merges the partitions of each head

#define MI_I8_WR_THREADS 128
#define MI_I8_SINK_MAX 16

// grid-stride over warps; one warp per (row i < n_rows, plane): row i of k (plane 0) or v (plane 1)
// is vector i of the (kvh, s, D) input, i = h * s + r -> cache position pos0 + r of kv head h.
// D % 32 == 0 (each lane holds D / 32 values). Inputs finite (the host does not check).
MI_EXTERN_C __global__ void mi_i8_kv_write(const float* __restrict__ k, const float* __restrict__ v,
                                           signed char* __restrict__ kq, signed char* __restrict__ vq,
                                           float* __restrict__ ksc, float* __restrict__ vsc,
                                           unsigned short* __restrict__ ksk, unsigned short* __restrict__ vsk,
                                           unsigned sink, unsigned s, unsigned kvh, unsigned D, unsigned max_ctx,
                                           unsigned pos0) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned long long n_warps = (unsigned long long)s * kvh * 2;
    const unsigned long long stride = (unsigned long long)gridDim.x * (MI_I8_WR_THREADS / 32);
    for (unsigned long long w = (unsigned long long)blockIdx.x * (MI_I8_WR_THREADS / 32) + threadIdx.x / 32;
         w < n_warps; w += stride) {
        const unsigned plane = (unsigned)(w & 1ull);
        const unsigned long long i = w >> 1;  // input row: h * s + r
        const unsigned h = (unsigned)(i / s), r = (unsigned)(i % s);
        const float* src = (plane ? v : k) + i * D;
        const unsigned long long row = (unsigned long long)h * max_ctx + pos0 + r;
        signed char* dst = (plane ? vq : kq) + row * D;
        if (pos0 + r < sink) {  // E58: the f16 copy the attention kernels read for this position
            unsigned short* sd = (plane ? vsk : ksk) + ((unsigned long long)h * sink + pos0 + r) * D;
            for (unsigned d = lane; d < D; d += 32) sd[d] = mi_f2h(src[d]);
        }
        float amax = 0.0f;
        for (unsigned d = lane; d < D; d += 32) amax = fmaxf(amax, fabsf(src[d]));
        amax = mi_warp_reduce(amax, 0);
        if (amax == 0.0f) {
            for (unsigned d = lane; d < D; d += 32) dst[d] = 0;
            if (lane == 0) (plane ? vsc : ksc)[row] = 0.0f;
            continue;
        }
        const float inv = 127.0f / amax;
        for (unsigned d = lane; d < D; d += 32) {
            const float x = roundf(src[d] * inv);
            dst[d] = (signed char)fminf(fmaxf(x, -127.0f), 127.0f);
        }
        if (lane == 0) (plane ? vsc : ksc)[row] = amax / 127.0f;
    }
}

// 8 int8 values (8 bytes, 8-byte aligned when p + i is) times scale, as f16 bit patterns.
__device__ __forceinline__ void mi_i8_ld8_h(const signed char* __restrict__ p, unsigned long long i, float sc,
                                            unsigned short* dst) {
#ifdef MI_EMULATION
    for (unsigned e = 0; e < 8; ++e) dst[e] = mi_f2h((float)p[i + e] * sc);
#else
    const uint2 u = *reinterpret_cast<const uint2*>(p + i);
    const unsigned w[2] = {u.x, u.y};
#pragma unroll
    for (unsigned e = 0; e < 8; ++e) {
        const signed char b = (signed char)((w[e / 4] >> (8 * (e % 4))) & 0xffu);
        dst[e] = mi_f2h((float)b * sc);
    }
#endif
}

// E34's kernel (flash_prefill.cu, same tiling, fragments, masking and online softmax) with the
// K/V tile loads replaced by dequantizing loads from the int8 cache. K is row-major (key-major
// tile only). q f32 (n_head, s, D) after RoPE; out f32 (s, n_head, D).
template <unsigned D>
__device__ void mi_flash_prefill_i8(const float* __restrict__ q, const signed char* __restrict__ kq,
                                    const signed char* __restrict__ vq, const float* __restrict__ ksc,
                                    const float* __restrict__ vsc, const unsigned short* __restrict__ ksk,
                                    const unsigned short* __restrict__ vsk, unsigned sink,
                                    float* __restrict__ out, unsigned n_head, unsigned kvh, unsigned s,
                                    unsigned offset, unsigned max_ctx, float scale_log2) {
    __shared__ __align__(16) unsigned short ks[MI_FA_BK * (D + MI_FA_PAD)];
    __shared__ __align__(16) unsigned short vs[MI_FA_BK * (D + MI_FA_PAD)];

    const unsigned t = threadIdx.x, lane = t % 32, warp = t / 32;
    const unsigned g = lane / 4, tq = lane % 4;
    const unsigned h = blockIdx.y, kh = h / (n_head / kvh);
    const unsigned q0 = blockIdx.x * MI_FA_BQ;
    const unsigned r0 = q0 + warp * 16;
    const unsigned q_end = min(q0 + (unsigned)MI_FA_BQ, s);
    const unsigned kend = offset + q_end;

    unsigned qa[D / 8][2];
    {
        const unsigned ra = r0 + g, rb = r0 + g + 8;
        const float* qh = q + (unsigned long long)h * s * D;
#pragma unroll
        for (unsigned kk = 0; kk < D / 8; ++kk) {
            const unsigned c = kk * 8 + tq * 2;
            float x0 = 0.f, x1 = 0.f, y0 = 0.f, y1 = 0.f;
            if (ra < s) {
                x0 = qh[(unsigned long long)ra * D + c] * scale_log2;
                x1 = qh[(unsigned long long)ra * D + c + 1] * scale_log2;
            }
            if (rb < s) {
                y0 = qh[(unsigned long long)rb * D + c] * scale_log2;
                y1 = qh[(unsigned long long)rb * D + c + 1] * scale_log2;
            }
            qa[kk][0] = mi_pack_h2(x0, x1);
            qa[kk][1] = mi_pack_h2(y0, y1);
        }
    }

    float o[D / 8][4];
#pragma unroll
    for (unsigned i = 0; i < D / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m_a = MI_NEG_INF, m_b = MI_NEG_INF, l_a = 0.f, l_b = 0.f;
    const unsigned pa = offset + r0 + g, pb = pa + 8;

    const unsigned long long row0 = (unsigned long long)kh * max_ctx;  // row of position 0
    const signed char* kbase = kq + row0 * D;
    const signed char* vbase = vq + row0 * D;
    const float* kscb = ksc + row0;
    const float* vscb = vsc + row0;

    for (unsigned k0 = 0; k0 < kend; k0 += MI_FA_BK) {
        const unsigned nk = min((unsigned)MI_FA_BK, kend - k0);
        __syncthreads();
        // ---- load and dequantize K and V tiles (zero beyond nk; positions >= kend never read) ----
        for (unsigned i = t; i < MI_FA_BK * (D / 8); i += MI_FA_THREADS) {
            const unsigned j = i / (D / 8), d0 = (i % (D / 8)) * 8;
            unsigned short* kd = ks + j * (D + MI_FA_PAD) + d0;
            unsigned short* vd = vs + j * (D + MI_FA_PAD) + d0;
            if (j < nk) {
                const unsigned long long p = k0 + j;
                if (p < sink) {  // E58: sink positions come from the f16 side buffers as stored
                    const unsigned long long o = ((unsigned long long)kh * sink + p) * D + d0;
#pragma unroll
                    for (unsigned e = 0; e < 8; ++e) {
                        kd[e] = ksk[o + e];
                        vd[e] = vsk[o + e];
                    }
                } else {
                    mi_i8_ld8_h(kbase, p * D + d0, kscb[p], kd);
                    mi_i8_ld8_h(vbase, p * D + d0, vscb[p], vd);
                }
            } else {
#pragma unroll
                for (unsigned e = 0; e < 8; ++e) kd[e] = vd[e] = (unsigned short)0;
            }
        }
        __syncthreads();

        if (r0 >= q_end || k0 > offset + min(r0 + 15, s - 1)) continue;

        float sc[MI_FA_BK / 8][4];
#pragma unroll
        for (unsigned j = 0; j < MI_FA_BK / 8; ++j) {
            sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
            const unsigned n = j * 8 + g;
#pragma unroll
            for (unsigned kk = 0; kk < D / 8; ++kk) {
                const unsigned d0 = kk * 8 + tq * 2;
                const unsigned b = mi_pack_hh(ks[n * (D + MI_FA_PAD) + d0], ks[n * (D + MI_FA_PAD) + d0 + 1]);
                mi_mma16816(sc[j], qa[kk][0], qa[kk][1], b);
            }
        }
        if (k0 + MI_FA_BK - 1 > offset + r0) {
#pragma unroll
            for (unsigned j = 0; j < MI_FA_BK / 8; ++j) {
                const unsigned c = k0 + j * 8 + tq * 2;
                if (c > pa) sc[j][0] = MI_NEG_INF;
                if (c + 1 > pa) sc[j][1] = MI_NEG_INF;
                if (c > pb) sc[j][2] = MI_NEG_INF;
                if (c + 1 > pb) sc[j][3] = MI_NEG_INF;
            }
        }
        float mx_a = MI_NEG_INF, mx_b = MI_NEG_INF;
#pragma unroll
        for (unsigned j = 0; j < MI_FA_BK / 8; ++j) {
            mx_a = fmaxf(mx_a, fmaxf(sc[j][0], sc[j][1]));
            mx_b = fmaxf(mx_b, fmaxf(sc[j][2], sc[j][3]));
        }
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 1));
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 2));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 1));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 2));
        const float mn_a = fmaxf(m_a, mx_a), mn_b = fmaxf(m_b, mx_b);
        const float al_a = mi_fa_exp2(m_a - mn_a), al_b = mi_fa_exp2(m_b - mn_b);
        m_a = mn_a;
        m_b = mn_b;
        float sum_a = 0.f, sum_b = 0.f;
        unsigned pfrag[MI_FA_BK / 8][2];
#pragma unroll
        for (unsigned j = 0; j < MI_FA_BK / 8; ++j) {
            const float p0 = mi_fa_exp2(sc[j][0] - mn_a), p1 = mi_fa_exp2(sc[j][1] - mn_a);
            const float p2 = mi_fa_exp2(sc[j][2] - mn_b), p3 = mi_fa_exp2(sc[j][3] - mn_b);
            sum_a += p0 + p1;
            sum_b += p2 + p3;
            pfrag[j][0] = mi_pack_h2(p0, p1);
            pfrag[j][1] = mi_pack_h2(p2, p3);
        }
        l_a = l_a * al_a + sum_a;
        l_b = l_b * al_b + sum_b;
#pragma unroll
        for (unsigned i = 0; i < D / 8; ++i) {
            o[i][0] *= al_a;
            o[i][1] *= al_a;
            o[i][2] *= al_b;
            o[i][3] *= al_b;
        }
#pragma unroll
        for (unsigned j = 0; j < MI_FA_BK / 8; ++j) {
            const unsigned kr = j * 8 + tq * 2;
#pragma unroll
            for (unsigned i = 0; i < D / 8; ++i) {
                const unsigned n = i * 8 + g;
                const unsigned b = mi_pack_hh(vs[kr * (D + MI_FA_PAD) + n], vs[(kr + 1) * (D + MI_FA_PAD) + n]);
                mi_mma16816(o[i], pfrag[j][0], pfrag[j][1], b);
            }
        }
    }

    l_a += __shfl_xor_sync(0xffffffffu, l_a, 1);
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 2);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 1);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 2);
    const unsigned ra = r0 + g, rb = r0 + g + 8;
    const unsigned long long row_stride = (unsigned long long)n_head * D;
#pragma unroll
    for (unsigned i = 0; i < D / 8; ++i) {
        const unsigned c = h * D + i * 8 + tq * 2;
        if (ra < s) {
            out[ra * row_stride + c] = o[i][0] / l_a;
            out[ra * row_stride + c + 1] = o[i][1] / l_a;
        }
        if (rb < s) {
            out[rb * row_stride + c] = o[i][2] / l_b;
            out[rb * row_stride + c + 1] = o[i][3] / l_b;
        }
    }
}

#define MI_FA_I8_ENTRY(DV)                                                                                \
    MI_EXTERN_C __global__ void mi_flash_prefill_i8_d##DV(                                               \
        const float* q, const signed char* kq, const signed char* vq, const float* ksc, const float* vsc, \
        const unsigned short* ksk, const unsigned short* vsk, unsigned sink, float* out, unsigned n_head, \
        unsigned kvh, unsigned s, unsigned offset, unsigned max_ctx, float scale_log2) {                 \
        mi_flash_prefill_i8<DV>(q, kq, vq, ksc, vsc, ksk, vsk, sink, out, n_head, kvh, s, offset, max_ctx, \
                                scale_log2);                                                             \
    }
MI_FA_I8_ENTRY(64)
MI_FA_I8_ENTRY(128)

// 8 int8 values times scale, as f32 (exact products: q * s with |q| <= 127 is one rounding).
__device__ __forceinline__ void mi_i8_ld8_f(const signed char* __restrict__ p, unsigned long long i, float sc,
                                            float* o) {
#ifdef MI_EMULATION
    for (unsigned e = 0; e < 8; ++e) o[e] = (float)p[i + e] * sc;
#else
    const uint2 u = *reinterpret_cast<const uint2*>(p + i);
    const unsigned w[2] = {u.x, u.y};
#pragma unroll
    for (unsigned e = 0; e < 8; ++e) o[e] = (float)(signed char)((w[e / 4] >> (8 * (e % 4))) & 0xffu) * sc;
#endif
}

// Split-K decode, adapted from E36's mi_attn_part_vec (same lane mapping: LPR = D / 8 lanes per
// row, one 8-element load each): q (n_head, D) f32 AFTER RoPE, len positions (host value),
// part_acc (n_head, n_part, D), part_ml (n_head, n_part, 2).
template <unsigned D, unsigned GM>
__device__ void mi_attn_part_i8(const float* __restrict__ q, const signed char* __restrict__ kq,
                                const signed char* __restrict__ vq, const float* __restrict__ ksc,
                                const float* __restrict__ vsc, const unsigned short* __restrict__ ksk,
                                const unsigned short* __restrict__ vsk, unsigned sink, float* __restrict__ part_acc,
                                float* __restrict__ part_ml, unsigned n_head, unsigned kvh, unsigned max_ctx,
                                unsigned len, float scale) {
    constexpr unsigned LPR = D / 8, RPP = MI_THREADS / LPR, WARPS = MI_THREADS / 32;
    static_assert(D % 8 == 0 && LPR <= 32 && 32 % LPR == 0, "D / 8 lanes per row must divide a warp");
    __shared__ float sc[GM * MI_PART];
    __shared__ float vred[WARPS * GM * D];
    const unsigned g = blockIdx.x, y = blockIdx.y, n_part = gridDim.y, t = threadIdx.x;
    const unsigned G = n_head / kvh, h0 = g * G;
    const unsigned start = y * MI_PART;
    const unsigned end = min(start + MI_PART, len), np = end - start;  // np >= 1 (host grid)
    const unsigned c = t % LPR, r = t / LPR, e0 = c * 8;
    const unsigned long long row0 = (unsigned long long)g * max_ctx + start;
    float qv[GM][8];
#pragma unroll
    for (unsigned gi = 0; gi < GM; ++gi)
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) qv[gi][j] = gi < G ? q[(h0 + gi) * D + e0 + j] * scale : 0.0f;
    for (unsigned p0 = 0; p0 < np; p0 += RPP) {
        const unsigned pl = p0 + r;
        float s[GM];
#pragma unroll
        for (unsigned gi = 0; gi < GM; ++gi) s[gi] = 0.0f;
        if (pl < np) {
            float kf[8];
            if (start + pl < sink)  // E58: exact f16 sink positions
                mi_ld8_f16(ksk, ((unsigned long long)g * sink + start + pl) * D + e0, kf);
            else
                mi_i8_ld8_f(kq, (row0 + pl) * D + e0, ksc[row0 + pl], kf);
#pragma unroll
            for (unsigned gi = 0; gi < GM; ++gi)
#pragma unroll
                for (unsigned j = 0; j < 8; ++j) s[gi] += qv[gi][j] * kf[j];
        }
#pragma unroll
        for (unsigned o = 1; o < LPR; o <<= 1)
#pragma unroll
            for (unsigned gi = 0; gi < GM; ++gi) s[gi] += __shfl_xor_sync(0xffffffffu, s[gi], o);
        if (c == 0 && pl < np)
#pragma unroll
            for (unsigned gi = 0; gi < GM; ++gi)
                if (gi < G) sc[gi * MI_PART + pl] = s[gi];
    }
    __syncthreads();
    {
        const unsigned w = t / 32, lane = t % 32;
        for (unsigned gi = w; gi < G; gi += WARPS) {
            float* scg = sc + gi * MI_PART;
            float mx = MI_NEG_INF;
            for (unsigned pl = lane; pl < np; pl += 32) mx = fmaxf(mx, scg[pl]);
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
    __syncthreads();
    float acc[GM][8];
#pragma unroll
    for (unsigned gi = 0; gi < GM; ++gi)
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) acc[gi][j] = 0.0f;
    for (unsigned pl = r; pl < np; pl += RPP) {
        float vf[8];
        if (start + pl < sink)
            mi_ld8_f16(vsk, ((unsigned long long)g * sink + start + pl) * D + e0, vf);
        else
            mi_i8_ld8_f(vq, (row0 + pl) * D + e0, vsc[row0 + pl], vf);
#pragma unroll
        for (unsigned gi = 0; gi < GM; ++gi) {
            const float wgt = gi < G ? sc[gi * MI_PART + pl] : 0.0f;
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) acc[gi][j] += wgt * vf[j];
        }
    }
#pragma unroll
    for (unsigned o = LPR; o < 32; o <<= 1)
#pragma unroll
        for (unsigned gi = 0; gi < GM; ++gi)
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) acc[gi][j] += __shfl_xor_sync(0xffffffffu, acc[gi][j], o);
    const unsigned w = t / 32, lane = t % 32;
    if (lane < LPR)
#pragma unroll
        for (unsigned gi = 0; gi < GM; ++gi)
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) vred[(w * GM + gi) * D + e0 + j] = acc[gi][j];
    __syncthreads();
    for (unsigned i = t; i < G * D; i += MI_THREADS) {
        const unsigned gi = i / D, e = i % D;
        float a = 0.0f;
        for (unsigned k = 0; k < WARPS; ++k) a += vred[(k * GM + gi) * D + e];
        part_acc[((unsigned long long)(h0 + gi) * n_part + y) * D + e] = a;
    }
}
#define MI_ATTN_PART_I8(D, GM)                                                                              \
    MI_EXTERN_C __global__ void mi_attn_part_i8_d##D##_g##GM(                                               \
        const float* q, const signed char* kq, const signed char* vq, const float* ksc, const float* vsc,   \
        const unsigned short* ksk, const unsigned short* vsk, unsigned sink, float* part_acc, float* part_ml, \
        unsigned n_head, unsigned kvh, unsigned max_ctx, unsigned len, float scale) {                       \
        mi_attn_part_i8<D, GM>(q, kq, vq, ksc, vsc, ksk, vsk, sink, part_acc, part_ml, n_head, kvh, max_ctx, \
                               len, scale);                                                                 \
    }
MI_ATTN_PART_I8(64, 4)
MI_ATTN_PART_I8(64, 8)
MI_ATTN_PART_I8(128, 4)
MI_ATTN_PART_I8(128, 8)

// grid (n_head), block (MI_THREADS). Merges the n_part partitions of each head; out (n_head, d).
MI_EXTERN_C __global__ void mi_attn_combine_i8(const float* __restrict__ part_acc, const float* __restrict__ part_ml,
                                              float* __restrict__ out, unsigned d, unsigned n_part) {
    const unsigned h = blockIdx.x;
    float m = MI_NEG_INF;
    for (unsigned i = 0; i < n_part; ++i) m = fmaxf(m, part_ml[((unsigned long long)h * n_part + i) * 2]);
    float l = 0.0f;
    for (unsigned i = 0; i < n_part; ++i) {
        const unsigned long long b = ((unsigned long long)h * n_part + i) * 2;
        l += part_ml[b + 1] * expf(part_ml[b] - m);
    }
    for (unsigned dd = threadIdx.x; dd < d; dd += blockDim.x) {
        float acc = 0.0f;
        for (unsigned i = 0; i < n_part; ++i) {
            const unsigned long long b = (unsigned long long)h * n_part + i;
            acc += part_acc[b * d + dd] * expf(part_ml[b * 2] - m);
        }
        out[h * d + dd] = acc / l;
    }
}

// ---------------------------------------------------------------------------------------------
// E59: device-resident (CUDA-graph-capturable) decode over the int8 cache. Same contract as the
// f16 device step in kernels.cu (mi_kv_write_f16 + mi_attn_part_vec + mi_attn_combine): the
// position comes from pos[0] on the device, RoPE is applied inside the kernels (K on write, q on
// load), and the attention grid is fixed while every launch derives its work from pos[0], so one
// captured graph serves every step.
//
//   mi_i8_kv_write_dev   grid (kvh), block (MI_I8_WR_THREADS): warp 0 quantizes the KV head's K row
//                        (after RoPE), warp 1 its V row, at cache position pos[0], with the same
//                        rule (and bits) as mi_i8_kv_write; sink copy when pos[0] < sink. D % 32 == 0.
//   mi_attn_part_vec_i8_d{64,128}_g{4,8}  E36/E53/E55's vectorized split-K partition kernel
//                        (mi_attn_part_vec, PF path) over int8 rows: LPR = D / 8 lanes per row, one
//                        8-byte load of 8 int8 values each plus the row's f32 scale, all of a tile's
//                        K (then V) loads issued before use; positions < sink read the f16 copy.
//                        Partition y takes tiles [y * tpb, (y + 1) * tpb) of the device-side length.
//   (combine: kernels.cu's mi_attn_combine, unchanged.)
MI_EXTERN_C __global__ void mi_i8_kv_write_dev(const float* __restrict__ k, const float* __restrict__ v,
                                               signed char* __restrict__ kq, signed char* __restrict__ vq,
                                               float* __restrict__ ksc, float* __restrict__ vsc,
                                               unsigned short* __restrict__ ksk, unsigned short* __restrict__ vsk,
                                               unsigned sink, const unsigned* __restrict__ pos,
                                               const float* __restrict__ rc, const float* __restrict__ rs, unsigned D,
                                               unsigned max_ctx) {
    const unsigned plane = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (plane > 1) return;  // whole warps leave
    const unsigned h = blockIdx.x, p = pos[0];
    const unsigned long long row = (unsigned long long)h * max_ctx + p;
    const float* src = (plane ? v : k) + (unsigned long long)h * D;
    // The value this lane quantizes at column dd (K after RoPE, as mi_kv_write stores it).
    auto val = [&](unsigned dd) { return plane ? src[dd] : mi_rope_at(src, rc, rs, dd); };
    signed char* dst = (plane ? vq : kq) + row * D;
    if (p < sink) {
        unsigned short* sd = (plane ? vsk : ksk) + ((unsigned long long)h * sink + p) * D;
        for (unsigned dd = lane; dd < D; dd += 32) sd[dd] = mi_f2h(val(dd));
    }
    float amax = 0.0f;
    for (unsigned dd = lane; dd < D; dd += 32) amax = fmaxf(amax, fabsf(val(dd)));
    amax = mi_warp_reduce(amax, 0);
    if (amax == 0.0f) {
        for (unsigned dd = lane; dd < D; dd += 32) dst[dd] = 0;
        if (lane == 0) (plane ? vsc : ksc)[row] = 0.0f;
        return;
    }
    const float inv = 127.0f / amax;
    for (unsigned dd = lane; dd < D; dd += 32) {
        const float x = roundf(val(dd) * inv);
        dst[dd] = (signed char)fminf(fmaxf(x, -127.0f), 127.0f);
    }
    if (lane == 0) (plane ? vsc : ksc)[row] = amax / 127.0f;
}

// 8 raw int8 values of a row (8 bytes, 8-byte aligned).
#ifdef MI_EMULATION
struct mi_raw8i {
    signed char b[8];
};
__device__ __forceinline__ mi_raw8i mi_ld_raw8i(const signed char* __restrict__ p, unsigned long long i) {
    mi_raw8i r;
    for (unsigned j = 0; j < 8; ++j) r.b[j] = p[i + j];
    return r;
}
__device__ __forceinline__ mi_raw8i mi_raw8i_zero() { return mi_raw8i{}; }
__device__ __forceinline__ void mi_raw8i_f32(const mi_raw8i& r, float sc, float* o) {
    for (unsigned j = 0; j < 8; ++j) o[j] = (float)r.b[j] * sc;
}
#else
typedef uint2 mi_raw8i;
__device__ __forceinline__ mi_raw8i mi_ld_raw8i(const signed char* __restrict__ p, unsigned long long i) {
    return *reinterpret_cast<const uint2*>(p + i);
}
__device__ __forceinline__ mi_raw8i mi_raw8i_zero() { return make_uint2(0u, 0u); }
__device__ __forceinline__ void mi_raw8i_f32(const mi_raw8i u, float sc, float* o) {
    const unsigned w[2] = {u.x, u.y};
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) o[j] = (float)(signed char)((w[j / 4] >> (8 * (j % 4))) & 0xffu) * sc;
}
#endif

template <unsigned D, unsigned GM>
__device__ void mi_attn_part_vec_i8(const float* __restrict__ q, const signed char* __restrict__ kq,
                                    const signed char* __restrict__ vq, const float* __restrict__ ksc,
                                    const float* __restrict__ vsc, const unsigned short* __restrict__ ksk,
                                    const unsigned short* __restrict__ vsk, unsigned sink,
                                    const unsigned* __restrict__ pos, const float* __restrict__ rc,
                                    const float* __restrict__ rs, float* __restrict__ part_acc,
                                    float* __restrict__ part_ml, unsigned n_head, unsigned kvh, unsigned max_ctx,
                                    float scale) {
    constexpr unsigned LPR = D / 8, RPP = MI_THREADS / LPR, WARPS = MI_THREADS / 32, NIT = MI_PART / RPP;
    static_assert(D % 8 == 0 && LPR <= 32 && 32 % LPR == 0, "D / 8 lanes per row must divide a warp");
    static_assert(MI_PART % RPP == 0, "a tile is a whole number of row groups");
    __shared__ float sc[GM * MI_PART];
    __shared__ float vred[WARPS * GM * D];
    __shared__ float st_m[GM], st_l[GM], st_a[GM];
    const unsigned g = blockIdx.x, y = blockIdx.y, n_part = gridDim.y, t = threadIdx.x;
    const unsigned G = n_head / kvh, h0 = g * G;
    const unsigned len = pos[0] + 1;
    const unsigned n_tiles = (len + MI_PART - 1) / MI_PART;
    const unsigned tpb = (n_tiles + n_part - 1) / n_part;
    const unsigned tile0 = y * tpb;
    if (tile0 >= n_tiles) return;
    const unsigned tile1 = min(tile0 + tpb, n_tiles);
    const unsigned c = t % LPR, r = t / LPR, e0 = c * 8;
    const unsigned w = t / 32, lane = t % 32;
    float qv[GM][8];
#pragma unroll
    for (unsigned gi = 0; gi < GM; ++gi)
#pragma unroll
        for (unsigned j = 0; j < 8; ++j)
            qv[gi][j] = gi < G ? mi_rope_at(q + (h0 + gi) * D, rc, rs, e0 + j) * scale : 0.0f;
    float acc[GM][8];
#pragma unroll
    for (unsigned gi = 0; gi < GM; ++gi)
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) acc[gi][j] = 0.0f;
    if (t < GM) {
        st_m[t] = MI_NEG_INF;
        st_l[t] = 0.0f;
    }
    mi_raw8i vraw[NIT];
    float vs_[NIT];
    for (unsigned tile = tile0; tile < tile1; ++tile) {
        const unsigned start = tile * MI_PART, np = min((unsigned)MI_PART, len - start);
        const unsigned long long row0 = (unsigned long long)g * max_ctx + start;
        const unsigned long long srow0 = (unsigned long long)g * sink + start;  // sink copy row of `start`
        // Scores. Every lane runs every iteration (np is uniform), so the shuffles are converged.
        {
            mi_raw8i kraw[NIT];
            float ks_[NIT];
#pragma unroll
            for (unsigned it = 0; it < NIT; ++it) {
                const unsigned pl = it * RPP + r;
                const bool use = pl < np && start + pl >= sink;
                kraw[it] = use ? mi_ld_raw8i(kq, (row0 + pl) * D + e0) : mi_raw8i_zero();
                ks_[it] = use ? ksc[row0 + pl] : 0.0f;
            }
#pragma unroll
            for (unsigned it = 0; it < NIT; ++it) {
                const unsigned pl = it * RPP + r;
                float s[GM];
#pragma unroll
                for (unsigned gi = 0; gi < GM; ++gi) s[gi] = 0.0f;
                if (pl < np) {
                    float kf[8];
                    if (start + pl < sink)
                        mi_ld8_f16(ksk, (srow0 + pl) * D + e0, kf);
                    else
                        mi_raw8i_f32(kraw[it], ks_[it], kf);
#pragma unroll
                    for (unsigned gi = 0; gi < GM; ++gi)
#pragma unroll
                        for (unsigned j = 0; j < 8; ++j) s[gi] += qv[gi][j] * kf[j];
                }
#pragma unroll
                for (unsigned o = 1; o < LPR; o <<= 1)
#pragma unroll
                    for (unsigned gi = 0; gi < GM; ++gi) s[gi] += __shfl_xor_sync(0xffffffffu, s[gi], o);
                if (c == 0 && pl < np)
#pragma unroll
                    for (unsigned gi = 0; gi < GM; ++gi)
                        if (gi < G) sc[gi * MI_PART + pl] = s[gi];
            }
#pragma unroll
            for (unsigned it = 0; it < NIT; ++it) {
                const unsigned pl = it * RPP + r;
                const bool use = pl < np && start + pl >= sink;
                vraw[it] = use ? mi_ld_raw8i(vq, (row0 + pl) * D + e0) : mi_raw8i_zero();
                vs_[it] = use ? vsc[row0 + pl] : 0.0f;
            }
        }
        __syncthreads();  // sc[] complete; st_* initialised (first tile)
        for (unsigned gi = w; gi < G; gi += WARPS) {
            float* scg = sc + gi * MI_PART;
            float mx = MI_NEG_INF;
            for (unsigned pl = lane; pl < np; pl += 32) mx = fmaxf(mx, scg[pl]);
            mx = mi_warp_reduce(mx, 0);
            const float m_old = st_m[gi], m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
            for (unsigned pl = lane; pl < np; pl += 32) {
                const float e = expf(scg[pl] - m_new);
                scg[pl] = e;
                sum += e;
            }
            sum = mi_warp_reduce(sum, 1);
            if (lane == 0) {
                const float a = expf(m_old - m_new);
                st_a[gi] = a;
                st_l[gi] = st_l[gi] * a + sum;
                st_m[gi] = m_new;
            }
        }
        __syncthreads();  // weights in sc[], st_a[] set
#pragma unroll
        for (unsigned gi = 0; gi < GM; ++gi) {
            const float a = gi < G ? st_a[gi] : 1.0f;
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) acc[gi][j] *= a;
        }
#pragma unroll
        for (unsigned it = 0; it < NIT; ++it) {
            const unsigned pl = it * RPP + r;
            if (pl < np) {
                float vf[8];
                if (start + pl < sink)
                    mi_ld8_f16(vsk, (srow0 + pl) * D + e0, vf);
                else
                    mi_raw8i_f32(vraw[it], vs_[it], vf);
#pragma unroll
                for (unsigned gi = 0; gi < GM; ++gi) {
                    const float wgt = gi < G ? sc[gi * MI_PART + pl] : 0.0f;
#pragma unroll
                    for (unsigned j = 0; j < 8; ++j) acc[gi][j] += wgt * vf[j];
                }
            }
        }
        __syncthreads();  // sc[] and st_a[] free for the next tile
    }
#pragma unroll
    for (unsigned o = LPR; o < 32; o <<= 1)
#pragma unroll
        for (unsigned gi = 0; gi < GM; ++gi)
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) acc[gi][j] += __shfl_xor_sync(0xffffffffu, acc[gi][j], o);
    if (lane < LPR)
#pragma unroll
        for (unsigned gi = 0; gi < GM; ++gi)
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) vred[(w * GM + gi) * D + e0 + j] = acc[gi][j];
    __syncthreads();
    for (unsigned i = t; i < G * D; i += MI_THREADS) {
        const unsigned gi = i / D, e = i % D;
        float a = 0.0f;
        for (unsigned k = 0; k < WARPS; ++k) a += vred[(k * GM + gi) * D + e];
        part_acc[((unsigned long long)(h0 + gi) * n_part + y) * D + e] = a;
    }
    if (t < G) {
        const unsigned long long pb = (unsigned long long)(h0 + t) * n_part + y;
        part_ml[pb * 2] = st_m[t];
        part_ml[pb * 2 + 1] = st_l[t];
    }
}
#define MI_ATTN_PART_VEC_I8(D, GM)                                                                            \
    MI_EXTERN_C __global__ void mi_attn_part_vec_i8_d##D##_g##GM(                                             \
        const float* q, const signed char* kq, const signed char* vq, const float* ksc, const float* vsc,     \
        const unsigned short* ksk, const unsigned short* vsk, unsigned sink, const unsigned* pos,             \
        const float* rc, const float* rs, float* part_acc, float* part_ml, unsigned n_head, unsigned kvh,     \
        unsigned max_ctx, float scale) {                                                                      \
        mi_attn_part_vec_i8<D, GM>(q, kq, vq, ksc, vsc, ksk, vsk, sink, pos, rc, rs, part_acc, part_ml, n_head, \
                                   kvh, max_ctx, scale);                                                      \
    }
MI_ATTN_PART_VEC_I8(64, 4)
MI_ATTN_PART_VEC_I8(64, 8)
MI_ATTN_PART_VEC_I8(128, 4)
MI_ATTN_PART_VEC_I8(128, 8)

// ---------------------------------------------------------------------------------------------
// E60: E50's flash prefill v2 (flash_prefill2.cu: GQA-packed blocks, transposed V tile, BK 64/32,
// same tiling, fragments, masking and online softmax, copied unchanged) over the int8 cache: the
// K / V tile loads dequantize (q * s rounded to f16, as mi_flash_prefill_i8 does) or copy the f16
// sink rows. A copy rather than a template of the f16 kernel so the GPU-validated f16 v2 path is
// byte-for-byte untouched. q f32 (n_head, s, D) after RoPE; out f32 (s, n_head, D); cache layout as
// above. grid (ceil(s / (16 * wph)), kvh), block (G * wph * 32), G = n_head / kvh <= 8.
#ifndef MI_FA2_PAD
#define MI_FA2_PAD 8
#endif
template <unsigned D, unsigned BK>
__device__ void mi_flash2_prefill_i8(const float* __restrict__ q, const signed char* __restrict__ kq,
                                     const signed char* __restrict__ vq, const float* __restrict__ ksc,
                                     const float* __restrict__ vsc, const unsigned short* __restrict__ ksk,
                                     const unsigned short* __restrict__ vsk, unsigned sink, float* __restrict__ out,
                                     unsigned n_head, unsigned kvh, unsigned s, unsigned offset, unsigned max_ctx,
                                     float scale_log2, unsigned wph) {
    constexpr unsigned KR = D + MI_FA2_PAD;   // K tile row (one key) in halves
    constexpr unsigned VR = BK + MI_FA2_PAD;  // transposed V tile row (one dim) in halves
    __shared__ __align__(16) unsigned short ks[BK * KR];
    __shared__ __align__(16) unsigned short vt[D * VR];

    const unsigned nt = blockDim.x;
    const unsigned t = threadIdx.x, lane = t % 32, warp = t / 32;
    const unsigned g = lane / 4, tq = lane % 4;
    const unsigned G = n_head / kvh, kh = blockIdx.y;
    const unsigned h = kh * G + warp / wph;                 // this warp's query head
    const unsigned rq = 16 * wph;                           // rows per head per block
    const unsigned q0 = blockIdx.x * rq;
    const unsigned r0 = q0 + (warp % wph) * 16;             // first query row of the warp
    const unsigned q_end = min(q0 + rq, s);
    const unsigned kend = offset + q_end;                   // keys 0..kend visible to some row

    unsigned qa[D / 8][2];
    {
        const unsigned ra = r0 + g, rb = r0 + g + 8;
        const float* qh = q + (unsigned long long)h * s * D;
#pragma unroll
        for (unsigned kk = 0; kk < D / 8; ++kk) {
            const unsigned c = kk * 8 + tq * 2;
            float x0 = 0.f, x1 = 0.f, y0 = 0.f, y1 = 0.f;
            if (ra < s) {
                x0 = qh[(unsigned long long)ra * D + c] * scale_log2;
                x1 = qh[(unsigned long long)ra * D + c + 1] * scale_log2;
            }
            if (rb < s) {
                y0 = qh[(unsigned long long)rb * D + c] * scale_log2;
                y1 = qh[(unsigned long long)rb * D + c + 1] * scale_log2;
            }
            qa[kk][0] = mi_pack_h2(x0, x1);
            qa[kk][1] = mi_pack_h2(y0, y1);
        }
    }

    float o[D / 8][4];
#pragma unroll
    for (unsigned i = 0; i < D / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m_a = MI_NEG_INF, m_b = MI_NEG_INF, l_a = 0.f, l_b = 0.f;
    const unsigned pa = offset + r0 + g, pb = pa + 8;

    const unsigned long long row0 = (unsigned long long)kh * max_ctx;  // cache row of position 0
    const signed char* kbase = kq + row0 * D;
    const signed char* vbase = vq + row0 * D;
    const float* kscb = ksc + row0;
    const float* vscb = vsc + row0;
    const unsigned short* kskb = ksk + (unsigned long long)kh * sink * D;
    const unsigned short* vskb = vsk + (unsigned long long)kh * sink * D;

    for (unsigned k0 = 0; k0 < kend; k0 += BK) {
        const unsigned nk = min(BK, kend - k0);
        __syncthreads();  // previous tile consumed
        // K tile, key-major, dequantized while loaded (q * s rounded to f16, as E47's v1 port);
        // positions < sink from the f16 copies (E58).
        for (unsigned i = t; i < BK * (D / 8); i += nt) {
            const unsigned j = i / (D / 8), d0 = (i % (D / 8)) * 8;
            unsigned short* dst = ks + j * KR + d0;
            const unsigned long long p = k0 + j;
            if (j >= nk) {
#pragma unroll
                for (unsigned e = 0; e < 8; ++e) dst[e] = (unsigned short)0;
            } else if (p < sink) {
#pragma unroll
                for (unsigned e = 0; e < 8; ++e) dst[e] = kskb[p * D + d0 + e];
            } else {
                mi_i8_ld8_h(kbase, p * D + d0, kscb[p], dst);
            }
        }
        // V tile, transposed into vt[d][j], dequantized the same way.
        for (unsigned i = t; i < BK * (D / 8); i += nt) {
            const unsigned pp = i / 2, dsub = i % 2;
            const unsigned j = pp % BK, d0 = ((pp / BK) * 2 + dsub) * 8;
            const unsigned long long p = k0 + j;
            unsigned short v8[8];
            if (j >= nk) {
#pragma unroll
                for (unsigned e = 0; e < 8; ++e) v8[e] = (unsigned short)0;
            } else if (p < sink) {
#pragma unroll
                for (unsigned e = 0; e < 8; ++e) v8[e] = vskb[p * D + d0 + e];
            } else {
                mi_i8_ld8_h(vbase, p * D + d0, vscb[p], v8);
            }
#pragma unroll
            for (unsigned e = 0; e < 8; ++e) vt[(d0 + e) * VR + j] = v8[e];
        }
        __syncthreads();

        if (r0 >= q_end || k0 > offset + min(r0 + 15, s - 1)) continue;

        // S = Q K^T over BK / 8 key sub-tiles.
        float sc[BK / 8][4];
#pragma unroll
        for (unsigned j = 0; j < BK / 8; ++j) {
            sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
            const unsigned n = j * 8 + g;
#pragma unroll
            for (unsigned kk = 0; kk < D / 8; ++kk) {
                const unsigned b = *reinterpret_cast<const unsigned*>(ks + n * KR + kk * 8 + tq * 2);
                mi_mma16816(sc[j], qa[kk][0], qa[kk][1], b);
            }
        }
        if (k0 + BK - 1 > offset + r0) {
#pragma unroll
            for (unsigned j = 0; j < BK / 8; ++j) {
                const unsigned c = k0 + j * 8 + tq * 2;
                if (c > pa) sc[j][0] = MI_NEG_INF;
                if (c + 1 > pa) sc[j][1] = MI_NEG_INF;
                if (c > pb) sc[j][2] = MI_NEG_INF;
                if (c + 1 > pb) sc[j][3] = MI_NEG_INF;
            }
        }
        float mx_a = MI_NEG_INF, mx_b = MI_NEG_INF;
#pragma unroll
        for (unsigned j = 0; j < BK / 8; ++j) {
            mx_a = fmaxf(mx_a, fmaxf(sc[j][0], sc[j][1]));
            mx_b = fmaxf(mx_b, fmaxf(sc[j][2], sc[j][3]));
        }
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 1));
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 2));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 1));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 2));
        // Key 0 lies in the first tile and every row sees it, so the running max is finite from
        // the first processed tile on.
        const float mn_a = fmaxf(m_a, mx_a), mn_b = fmaxf(m_b, mx_b);
        const float al_a = mi_fa_exp2(m_a - mn_a), al_b = mi_fa_exp2(m_b - mn_b);
        m_a = mn_a;
        m_b = mn_b;
        float sum_a = 0.f, sum_b = 0.f;
        unsigned pfrag[BK / 8][2];
#pragma unroll
        for (unsigned j = 0; j < BK / 8; ++j) {
            const float p0 = mi_fa_exp2(sc[j][0] - mn_a), p1 = mi_fa_exp2(sc[j][1] - mn_a);
            const float p2 = mi_fa_exp2(sc[j][2] - mn_b), p3 = mi_fa_exp2(sc[j][3] - mn_b);
            sum_a += p0 + p1;
            sum_b += p2 + p3;
            pfrag[j][0] = mi_pack_h2(p0, p1);
            pfrag[j][1] = mi_pack_h2(p2, p3);
        }
        l_a = l_a * al_a + sum_a;
        l_b = l_b * al_b + sum_b;
#pragma unroll
        for (unsigned i = 0; i < D / 8; ++i) {
            o[i][0] *= al_a;
            o[i][1] *= al_a;
            o[i][2] *= al_b;
            o[i][3] *= al_b;
        }
        // O += P V: B[k][n] = V[key kr + k][dim n] = vt[n][kr + k], keys kr, kr + 1 adjacent.
#pragma unroll
        for (unsigned j = 0; j < BK / 8; ++j) {
            const unsigned kr = j * 8 + tq * 2;
#pragma unroll
            for (unsigned i = 0; i < D / 8; ++i) {
                const unsigned n = i * 8 + g;
                const unsigned b = *reinterpret_cast<const unsigned*>(vt + n * VR + kr);
                mi_mma16816(o[i], pfrag[j][0], pfrag[j][1], b);
            }
        }
    }

    l_a += __shfl_xor_sync(0xffffffffu, l_a, 1);
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 2);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 1);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 2);
    const unsigned ra = r0 + g, rb = r0 + g + 8;
    const unsigned long long row_stride = (unsigned long long)n_head * D;
#pragma unroll
    for (unsigned i = 0; i < D / 8; ++i) {
        const unsigned c = h * D + i * 8 + tq * 2;
        if (ra < s) {
            out[ra * row_stride + c] = o[i][0] / l_a;
            out[ra * row_stride + c + 1] = o[i][1] / l_a;
        }
        if (rb < s) {
            out[rb * row_stride + c] = o[i][2] / l_b;
            out[rb * row_stride + c + 1] = o[i][3] / l_b;
        }
    }
}


#define MI_FA2_I8_ENTRY(DV, BKV)                                                                              \
    MI_EXTERN_C __global__ void mi_flash2_prefill_i8_d##DV(                                                  \
        const float* q, const signed char* kq, const signed char* vq, const float* ksc, const float* vsc,      \
        const unsigned short* ksk, const unsigned short* vsk, unsigned sink, float* out, unsigned n_head,      \
        unsigned kvh, unsigned s, unsigned offset, unsigned max_ctx, float scale_log2, unsigned wph) {        \
        mi_flash2_prefill_i8<DV, BKV>(q, kq, vq, ksc, vsc, ksk, vsk, sink, out, n_head, kvh, s, offset, max_ctx, \
                                      scale_log2, wph);                                                       \
    }
MI_FA2_I8_ENTRY(64, 64)
MI_FA2_I8_ENTRY(128, 32)
