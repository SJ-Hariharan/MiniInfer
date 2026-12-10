// E34: flash-attention-style causal prefill for MiniInfer's CUDA path (NVRTC, appended to
// kernels.cu, whose helpers mi_h2f / mi_f2h / MI_NEG_INF it uses).
//
// One block = 64 query rows of one query head (4 warps x 16 rows); it walks the key tiles of 64
// positions that any of its rows can see, keeping the running max / sum / output of each row in
// registers (online softmax), so the (s, L) score matrix never exists in memory. Both products run
// on tensor cores as mma.sync.m16n8k8 (f16 inputs, f32 accumulation; sm_75 and newer):
//   S = (Q * scale * log2 e) K^T     Q from f32 (rounded to f16, as the matmul path's
//                                    q.to_dtype(f16) does), K from the f16 cache
//   O = O * alpha + P V              P rounded to f16 (as the matmul path's att.to_dtype(f16))
// The S accumulator of key sub-tile j is, register for register, the A fragment of the P V
// product's k-step j, so P never leaves registers.
//
// Causality: query row i (absolute position offset + i) sees keys 0..=offset + i (the meaning of
// MiniInfer's causal_mask(s, offset)). Keys at or beyond the block's last visible position are
// never read (their tile entries are zero-filled), so the kernel reads K/V only inside
// [0, offset + s).
//
// Layouts (element strides, so narrowed cache views are used in place):
//   q    f32 (n_head, s, D) contiguous, after RoPE
//   K    f16 element (kh, p, d) at kc[kh * ksh + p * ksp + d * ksd]; either ksp == 1 (MiniInfer's
//        transposed K, (kvh, D, max_ctx)) or ksd == 1 ((kvh, max_ctx, D))
//   V    f16 element (kh, p, d) at vc[kh * vsh + p * vsp + d], i.e. rows of D contiguous halves
//   out  f32 (s, n_head, D) contiguous = (1, s, n_head * D)
// GQA: query head h reads KV head h / (n_head / kvh).
// grid (ceil(s / 64), n_head), block (128).

#define MI_FA_BQ 64
#define MI_FA_BK 64
#define MI_FA_THREADS 128
#define MI_FA_PAD 8

// D (16x8, f32) += A (16x8, f16, row-major) * B (8x8, f16, column-major), one warp.
// Fragments (PTX ISA, mma.m16n8k8 .f16): with g = lane / 4 and t = lane % 4,
//   a0 = {A[g][2t], A[g][2t+1]}, a1 = {A[g+8][2t], A[g+8][2t+1]}  (low half = lower column)
//   b  = {B[2t][g], B[2t+1][g]}
//   c  = {C[g][2t], C[g][2t+1], C[g+8][2t], C[g+8][2t+1]}
__device__ __forceinline__ void mi_mma16816(float* c, unsigned a0, unsigned a1, unsigned b) {
#if defined(MI_EMULATION)
    mi_emu_mma_m16n8k8(c, a0, a1, b);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(b));
#else
    __trap();  // the host never launches this kernel below sm_75
#endif
}

__device__ __forceinline__ unsigned mi_pack_h2(float lo, float hi) {
    return (unsigned)mi_f2h(lo) | ((unsigned)mi_f2h(hi) << 16);
}

__device__ __forceinline__ unsigned mi_pack_hh(unsigned short lo, unsigned short hi) {
    return (unsigned)lo | ((unsigned)hi << 16);
}

// 16-byte aligned (the tile rows in shared memory are: row strides are multiples of 16 bytes).
__device__ __forceinline__ bool mi_al16(const void* p) { return ((unsigned long long)p & 15ull) == 0; }

__device__ __forceinline__ float mi_fa_exp2(float x) {
#if defined(MI_EMULATION)
    return std::exp2(x);
#else
    return exp2f(x);
#endif
}

template <unsigned D>
__device__ void mi_flash_prefill(const float* __restrict__ q, const unsigned short* __restrict__ kc,
                                 const unsigned short* __restrict__ vc, float* __restrict__ out,
                                 unsigned n_head, unsigned kvh, unsigned s, unsigned offset,
                                 unsigned long long ksh, unsigned long long ksp, unsigned long long ksd,
                                 unsigned long long vsh, unsigned long long vsp, float scale_log2) {
    // K tile: [D][BK + PAD] (dims-major) when the cache is transposed (ksp == 1), else
    // [BK][D + PAD] (key-major). V tile: [BK][D + PAD]. Both pads keep the fragment loads below
    // free of bank conflicts.
    constexpr unsigned KS = (D * (MI_FA_BK + MI_FA_PAD) > MI_FA_BK * (D + MI_FA_PAD))
                                ? D * (MI_FA_BK + MI_FA_PAD)
                                : MI_FA_BK * (D + MI_FA_PAD);
    __shared__ __align__(16) unsigned short ks[KS];
    __shared__ __align__(16) unsigned short vs[MI_FA_BK * (D + MI_FA_PAD)];

    const unsigned t = threadIdx.x, lane = t % 32, warp = t / 32;
    const unsigned g = lane / 4, tq = lane % 4;
    const unsigned h = blockIdx.y, kh = h / (n_head / kvh);
    const unsigned q0 = blockIdx.x * MI_FA_BQ;          // first query row of the block
    const unsigned r0 = q0 + warp * 16;                 // first query row of the warp
    const unsigned q_end = min(q0 + (unsigned)MI_FA_BQ, s);       // block's rows are q0..q_end
    const unsigned kend = offset + q_end;               // keys 0..kend are visible to some row
    const bool kt_layout = ksp == 1;                    // transposed K cache

    // Q fragments (pre-scaled by scale * log2 e), rows r0 + g and r0 + g + 8.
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
    float m_a = MI_NEG_INF, m_b = MI_NEG_INF, l_a = 0.f, l_b = 0.f;  // rows g, g + 8
    const unsigned pa = offset + r0 + g, pb = pa + 8;               // absolute query positions

    const unsigned short* kbase = kc + (unsigned long long)kh * ksh;
    const unsigned short* vbase = vc + (unsigned long long)kh * vsh;

    for (unsigned k0 = 0; k0 < kend; k0 += MI_FA_BK) {
        const unsigned nk = min((unsigned)MI_FA_BK, kend - k0);  // keys of this tile that may be read
        __syncthreads();  // previous tile's fragments are consumed
        // ---- load K and V tiles (zero beyond nk) ----
        if (kt_layout) {
            // ks[d][j]: rows of 64 positions, contiguous in the cache.
            for (unsigned i = t; i < D * (MI_FA_BK / 8); i += MI_FA_THREADS) {
                const unsigned dd = i / (MI_FA_BK / 8), j0 = (i % (MI_FA_BK / 8)) * 8;
                unsigned short* dst = ks + dd * (MI_FA_BK + MI_FA_PAD) + j0;
                const unsigned short* src = kbase + (unsigned long long)dd * ksd + k0 + j0;
if (j0 + 8 <= nk && mi_al16(src)) {
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
                } else {
#pragma unroll
                    for (unsigned e = 0; e < 8; ++e) dst[e] = (j0 + e < nk) ? src[e] : (unsigned short)0;
                }
            }
        } else {
            for (unsigned i = t; i < MI_FA_BK * (D / 8); i += MI_FA_THREADS) {
                const unsigned j = i / (D / 8), d0 = (i % (D / 8)) * 8;
                unsigned short* dst = ks + j * (D + MI_FA_PAD) + d0;
                const unsigned short* src = kbase + (unsigned long long)(k0 + j) * ksp + (unsigned long long)d0 * ksd;
#pragma unroll
                for (unsigned e = 0; e < 8; ++e) dst[e] = (j < nk) ? src[(unsigned long long)e * ksd] : (unsigned short)0;
            }
        }
        for (unsigned i = t; i < MI_FA_BK * (D / 8); i += MI_FA_THREADS) {
            const unsigned j = i / (D / 8), d0 = (i % (D / 8)) * 8;
            unsigned short* dst = vs + j * (D + MI_FA_PAD) + d0;
            const unsigned short* src = vbase + (unsigned long long)(k0 + j) * vsp + d0;
if (j < nk && mi_al16(src)) {
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
            } else {
#pragma unroll
                for (unsigned e = 0; e < 8; ++e) dst[e] = (j < nk) ? src[e] : (unsigned short)0;
            }
        }
        __syncthreads();

        // Warp-uniform skip: no row of this warp sees any key of the tile.
        if (r0 >= q_end || k0 > offset + min(r0 + 15, s - 1)) continue;

        // ---- S = Q K^T for the 8 key sub-tiles of 8 ----
        float sc[MI_FA_BK / 8][4];
#pragma unroll
        for (unsigned j = 0; j < MI_FA_BK / 8; ++j) {
            sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
            const unsigned n = j * 8 + g;  // key (B column) this lane loads
#pragma unroll
            for (unsigned kk = 0; kk < D / 8; ++kk) {
                const unsigned d0 = kk * 8 + tq * 2;
                unsigned b;
                if (kt_layout) {
                    b = mi_pack_hh(ks[d0 * (MI_FA_BK + MI_FA_PAD) + n], ks[(d0 + 1) * (MI_FA_BK + MI_FA_PAD) + n]);
                } else {
                    b = mi_pack_hh(ks[n * (D + MI_FA_PAD) + d0], ks[n * (D + MI_FA_PAD) + d0 + 1]);
                }
                mi_mma16816(sc[j], qa[kk][0], qa[kk][1], b);
            }
        }
        // ---- causal mask (only tiles that reach past the warp's first row) ----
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
        // ---- online softmax (base 2); the 4 lanes of a group share rows g and g + 8 ----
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
        // Key 0 is in the first tile and visible to every row, so the running max is finite
        // from the first processed tile on; a fully masked row of a later tile keeps it.
        const float mn_a = fmaxf(m_a, mx_a), mn_b = fmaxf(m_b, mx_b);
        const float al_a = mi_fa_exp2(m_a - mn_a), al_b = mi_fa_exp2(m_b - mn_b);  // 0 when m was -inf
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
        l_a = l_a * al_a + sum_a;  // per-lane partial sums; reduced across the group at the end
        l_b = l_b * al_b + sum_b;
#pragma unroll
        for (unsigned i = 0; i < D / 8; ++i) {
            o[i][0] *= al_a;
            o[i][1] *= al_a;
            o[i][2] *= al_b;
            o[i][3] *= al_b;
        }
        // ---- O += P V ----
#pragma unroll
        for (unsigned j = 0; j < MI_FA_BK / 8; ++j) {
            const unsigned kr = j * 8 + tq * 2;  // keys kr, kr + 1 (B rows)
#pragma unroll
            for (unsigned i = 0; i < D / 8; ++i) {
                const unsigned n = i * 8 + g;  // output dim (B column)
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

#define MI_FA_ENTRY(DV)                                                                                   \
    MI_EXTERN_C __global__ void mi_flash_prefill_f16_d##DV(                                              \
        const float* q, const unsigned short* kc, const unsigned short* vc, float* out, unsigned n_head,  \
        unsigned kvh, unsigned s, unsigned offset, unsigned long long ksh, unsigned long long ksp,       \
        unsigned long long ksd, unsigned long long vsh, unsigned long long vsp, float scale_log2) {     \
        mi_flash_prefill<DV>(q, kc, vc, out, n_head, kvh, s, offset, ksh, ksp, ksd, vsh, vsp, scale_log2); \
    }
MI_FA_ENTRY(64)
MI_FA_ENTRY(128)
