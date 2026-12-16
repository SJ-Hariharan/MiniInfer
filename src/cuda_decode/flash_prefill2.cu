// E50: flash prefill v2 (NVRTC, appended after flash_prefill.cu, whose mi_mma16816 / mi_pack_h2 /
// mi_al16 / mi_fa_exp2 it uses). Same math as E34 (f16 tensor-core products, f32 accumulation,
// online softmax in base 2, P rounded to f16), with three changes aimed at the T4 profile of E34:
//
//   1. GQA packing: one block serves ALL query heads of one KV head (warp w: head w / WPH, rows
//      (w % WPH) * 16 .. + 16 of the block's row tile), so each K/V tile is read from global
//      memory once per group instead of once per query head (3-4x less K/V traffic for Llama-3).
//   2. 32-bit fragment loads: K tile key-major [BK][D + 8]; V tile stored TRANSPOSED [D][BK + 8],
//      so both B fragments ({B[2t][g], B[2t+1][g]}) are one aligned 32-bit shared load, not two
//      16-bit loads. Pads make the fragment loads bank-conflict free (word index n*(row/2) + .. + t
//      covers 32 distinct banks for g, t).
//   3. Smaller footprint: BK = 64 keys for D = 64, 32 for D = 128 (about 18-19 KB of shared memory
//      instead of E34's 35 KB at D = 128), so a T4 SM (64 KB) holds 3 blocks instead of 1.
//
// Requires key-major K (ksd == 1; MiniInfer's CUDA cache) and at most 8 query heads per KV head;
// the host falls back to E34 otherwise.
// Layouts: q f32 (n_head, s, D) after RoPE; K element (kh, p, d) at kc[kh * ksh + p * ksp + d];
// V element (kh, p, d) at vc[kh * vsh + p * vsp + d]; out f32 (s, n_head, D).
// grid (ceil(s / (16 * WPH)), kvh), block (G * WPH * 32), G = n_head / kvh.

#define MI_FA2_PAD 8

template <unsigned D, unsigned BK>
__device__ void mi_flash2_prefill(const float* __restrict__ q, const unsigned short* __restrict__ kc,
                                  const unsigned short* __restrict__ vc, float* __restrict__ out, unsigned n_head,
                                  unsigned kvh, unsigned s, unsigned offset, unsigned long long ksh,
                                  unsigned long long ksp, unsigned long long vsh, unsigned long long vsp,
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

    const unsigned short* kbase = kc + (unsigned long long)kh * ksh;
    const unsigned short* vbase = vc + (unsigned long long)kh * vsh;

    for (unsigned k0 = 0; k0 < kend; k0 += BK) {
        const unsigned nk = min(BK, kend - k0);
        __syncthreads();  // previous tile consumed
        // K tile, key-major: chunk i = (key j, dims d0..d0+7), 16-byte loads and stores.
        for (unsigned i = t; i < BK * (D / 8); i += nt) {
            const unsigned j = i / (D / 8), d0 = (i % (D / 8)) * 8;
            unsigned short* dst = ks + j * KR + d0;
            const unsigned short* src = kbase + (unsigned long long)(k0 + j) * ksp + d0;
            if (j < nk && mi_al16(src)) {
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
            } else {
#pragma unroll
                for (unsigned e = 0; e < 8; ++e) dst[e] = (j < nk) ? src[e] : (unsigned short)0;
            }
        }
        // V tile, transposed into vt[d][j]. Lane pairs read the two 16-byte halves of one 32-byte
        // sector of a V row (coalesced); the 2-byte scatter stores are at most 2-way conflicted.
        for (unsigned i = t; i < BK * (D / 8); i += nt) {
            const unsigned p = i / 2, dsub = i % 2;
            const unsigned j = p % BK, d0 = ((p / BK) * 2 + dsub) * 8;
            const unsigned short* src = vbase + (unsigned long long)(k0 + j) * vsp + d0;
            unsigned short v8[8];
            if (j < nk && mi_al16(src)) {
                const uint4 w = *reinterpret_cast<const uint4*>(src);
                v8[0] = (unsigned short)(w.x & 0xffffu); v8[1] = (unsigned short)(w.x >> 16);
                v8[2] = (unsigned short)(w.y & 0xffffu); v8[3] = (unsigned short)(w.y >> 16);
                v8[4] = (unsigned short)(w.z & 0xffffu); v8[5] = (unsigned short)(w.z >> 16);
                v8[6] = (unsigned short)(w.w & 0xffffu); v8[7] = (unsigned short)(w.w >> 16);
            } else {
#pragma unroll
                for (unsigned e = 0; e < 8; ++e) v8[e] = (j < nk) ? src[e] : (unsigned short)0;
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

#define MI_FA2_ENTRY(DV, BKV)                                                                           \
    MI_EXTERN_C __global__ void mi_flash2_prefill_f16_d##DV(                                            \
        const float* q, const unsigned short* kc, const unsigned short* vc, float* out, unsigned n_head, \
        unsigned kvh, unsigned s, unsigned offset, unsigned long long ksh, unsigned long long ksp,      \
        unsigned long long vsh, unsigned long long vsp, float scale_log2, unsigned wph) {              \
        mi_flash2_prefill<DV, BKV>(q, kc, vc, out, n_head, kvh, s, offset, ksh, ksp, vsh, vsp, scale_log2, wph); \
    }
MI_FA2_ENTRY(64, 64)
MI_FA2_ENTRY(128, 32)
