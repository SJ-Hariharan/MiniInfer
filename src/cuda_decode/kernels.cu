// Graph-capturable single-sequence decode kernels for MiniInfer's CUDA path (NVRTC, no headers).
//
// Every launch has a FIXED grid and reads the current position from device memory (`pos[0]` =
// index of the token being decoded), so one captured CUDA graph serves every decode step:
//   mi_kv_write_*     K/V of the new token -> the contiguous cache at pos[0]
//   mi_attn_part_*    split-K attention: grid (kvh, n_part), one block per KV head serving its
//                     G = n_head / kvh query heads; partition y covers positions
//                     [y*PART, (y+1)*PART) clipped to len = pos[0] + 1; empty partitions write
//                     (m = -inf, l = 0) and return
//   mi_attn_part_vec_* E36: the same for an f16 row-major-K cache and head dim 64/128, with 16-byte
//                     loads shared by D / 8 lanes per row (default; MININFER_CUDA_DECODE_ATTN=scalar off)
//   mi_attn_combine   merges the partitions of each head (online-softmax rescaling)
//   mi_pos_inc        pos[0] += 1 (last node of the graph)
//   mi_gemv_q8_0      y = W x for a Q8_0 matrix W (Candle's 34-byte blocks, read in place) and an
//                     input already quantized to q8 blocks (E32)
//   mi_gemv_q8r       the same over W repacked by mi_q8_0_repack (int8 rows + f16 scales)
//   mi_gemv_q4k_nw*, mi_gemv_q6k_nw*  E57: y = W x for Q4_K / Q6_K W (ggml blocks, read in place)
//                     on the same q8 input; Candle's mmvq arithmetic with 1, 2 or 4 warps per row
// E32 q8 inputs: the kernels that produce a matmul input (rmsnorm, add_rmsnorm, attn_combine,
// silu_mul) also write it quantized when `yq` is non-null: per 32-element block, d = amax / 127
// stored rounded to f16 (as `yd[block]`, f32) and q = round(x / d), Candle's quantize_q8_1.
// Each warp quantizes the 32 consecutive elements it holds, so n (and the head dimension for
// attn_combine) must be a multiple of 32 when yq is set.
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

// One 256-thread block per query row. The score row stays in global memory so long prefixes do
// not consume shared memory; reductions combine one value from each warp.
MI_EXTERN_C __global__ void mi_causal_softmax_f32(float* att, unsigned n_rows, unsigned s, unsigned L,
                                                  unsigned offset, float scale) {
    const unsigned r = blockIdx.x;
    if (r >= n_rows) return;
    const unsigned i = r % s;
    const unsigned end = offset + i + 1;
    const unsigned t = threadIdx.x;
    const unsigned lane = t & 31u;
    const unsigned warp = t >> 5;
    const unsigned n_warps = blockDim.x >> 5;
    __shared__ float red[8];
    float mx = MI_NEG_INF;
    for (unsigned j = t; j < end; j += blockDim.x) mx = fmaxf(mx, scale * att[(unsigned long long)r * L + j]);
    mx = mi_warp_reduce(mx, 0);
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    mx = red[0];
    for (unsigned w = 1; w < n_warps; ++w) mx = fmaxf(mx, red[w]);
    // Every warp must finish reading the maxima before any warp overwrites red[] with its sum
    // (without this barrier warps could see different maxima: found on the T4, s10).
    __syncthreads();
    float sum = 0.0f;
    for (unsigned j = t; j < end; j += blockDim.x) sum += expf(scale * att[(unsigned long long)r * L + j] - mx);
    sum = mi_warp_reduce(sum, 1);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    sum = 0.0f;
    for (unsigned w = 0; w < n_warps; ++w) sum += red[w];
    __syncthreads();
    for (unsigned j = t; j < L; j += blockDim.x) {
        const unsigned long long idx = (unsigned long long)r * L + j;
        att[idx] = j < end ? expf(scale * att[idx] - mx) / sum : 0.0f;
    }
}

// q8 quantization of one 32-element block held by the 32 lanes of a warp (lane l holds element
// i, the block is [i - l, i - l + 32)). Every lane of the warp must call it. Matches Candle's
// quantize_q8_1: d = amax / 127, q = round(x / d) (0 when amax == 0); d is kept as its f16 value.
__device__ __forceinline__ void mi_q8_put(float v, signed char* __restrict__ yq, float* __restrict__ yd,
                                          unsigned long long i) {
    const float amax = mi_warp_reduce(fabsf(v), 0);
    const float d = amax / 127.0f;
    yq[i] = amax == 0.0f ? (signed char)0 : (signed char)roundf(v / d);
    if ((threadIdx.x & 31u) == 0) yd[i / 32] = mi_h2f(mi_f2h(d));
}

// Signed 8-bit dot product of 4 packed lanes, accumulated into c.
__device__ __forceinline__ int mi_dp4a(int a, int b, int c) {
#if defined(MI_EMULATION) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610)
    for (int k = 0; k < 4; ++k) c += (int)(signed char)(a >> (8 * k)) * (int)(signed char)(b >> (8 * k));
    return c;
#else
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#endif
}

// 16-byte load (p 16-byte aligned, global memory, read-only for the kernel's lifetime).
__device__ __forceinline__ void mi_ld16(const void* p, int& a, int& b, int& c, int& d) {
#ifdef MI_EMULATION
    int t[4];
    std::memcpy(t, p, 16);
    a = t[0], b = t[1], c = t[2], d = t[3];
#else
    asm("ld.global.nc.v4.s32 {%0, %1, %2, %3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(p));
#endif
}

// 4 bytes of a Q8_0 block's quants, which are only 2-byte aligned (34-byte blocks).
__device__ __forceinline__ int mi_ld_i32_a2(const unsigned short* p) {
    return (int)((unsigned)p[0] | ((unsigned)p[1] << 16));
}

// grid (ceil(n_rows / (blockDim.x / 32))), block (a multiple of 32): one warp per row.
// w: Candle Q8_0 blocks, row-major, k / 32 blocks of 34 bytes (f16 d, 32 int8) per row.
// xq / xd: the input quantized by mi_q8_put (k int8, k / 32 scales). y: n_rows f32.
// Lane l takes half-blocks l, l + 32, ...: 16 quants against 16 input quants (4 dp4a), scaled by
// d_w * d_x. The f32 partial sums of a row are reduced across the warp.
MI_EXTERN_C __global__ void mi_gemv_q8_0(const unsigned char* __restrict__ w, const signed char* __restrict__ xq,
                                        const float* __restrict__ xd, float* __restrict__ y, unsigned n_rows,
                                        unsigned k) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= n_rows) return;  // the whole warp leaves together
    const unsigned nb = k / 32;
    const unsigned char* wr = w + (unsigned long long)row * nb * 34;
    float acc = 0.0f;
#pragma unroll 2
    for (unsigned c = lane; c < 2 * nb; c += 32) {
        const unsigned b = c >> 1, o = (c & 1u) * 16;
        const unsigned char* blk = wr + (unsigned long long)b * 34;
        const unsigned short* q16 = (const unsigned short*)(blk + 2 + o);
        int x0, x1, x2, x3;
        mi_ld16(xq + (unsigned long long)b * 32 + o, x0, x1, x2, x3);
        int s = mi_dp4a(mi_ld_i32_a2(q16), x0, 0);
        s = mi_dp4a(mi_ld_i32_a2(q16 + 2), x1, s);
        s = mi_dp4a(mi_ld_i32_a2(q16 + 4), x2, s);
        s = mi_dp4a(mi_ld_i32_a2(q16 + 6), x3, s);
        acc += (float)s * (mi_h2f(*(const unsigned short*)blk) * xd[b]);
    }
    acc = mi_warp_reduce(acc, 1);
    if (lane == 0) y[row] = acc;
}

// grid (ceil(n_rows / (blockDim.x / 32))), block (a multiple of 32): one warp per row, over the
// repacked layout: wq int8 (n_rows, k) (k % 32 == 0, so rows are 16-byte aligned), wd f16
// (n_rows, k / 32). Same arithmetic as mi_gemv_q8_0, with 16-byte loads of the weights.
MI_EXTERN_C __global__ void mi_gemv_q8r(const signed char* __restrict__ wq, const unsigned short* __restrict__ wd,
                                       const signed char* __restrict__ xq, const float* __restrict__ xd,
                                       float* __restrict__ y, unsigned n_rows, unsigned k) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= n_rows) return;
    const signed char* wr = wq + (unsigned long long)row * k;
    const unsigned short* dr = wd + (unsigned long long)row * (k / 32);
    float acc = 0.0f;
#pragma unroll 2
    for (unsigned c = lane; c < k / 16; c += 32) {
        int w0, w1, w2, w3, x0, x1, x2, x3;
        mi_ld16(wr + (unsigned long long)c * 16, w0, w1, w2, w3);
        mi_ld16(xq + (unsigned long long)c * 16, x0, x1, x2, x3);
        int s = mi_dp4a(w0, x0, 0);
        s = mi_dp4a(w1, x1, s);
        s = mi_dp4a(w2, x2, s);
        s = mi_dp4a(w3, x3, s);
        acc += (float)s * (mi_h2f(dr[c >> 1]) * xd[c >> 1]);
    }
    acc = mi_warp_reduce(acc, 1);
    if (lane == 0) y[row] = acc;
}

// grid (ceil(n_blocks / MI_THREADS)), block (MI_THREADS): Q8_0 blocks -> (quants, f16 scales).
MI_EXTERN_C __global__ void mi_q8_0_repack(const unsigned char* __restrict__ w, signed char* __restrict__ wq,
                                          unsigned short* __restrict__ wd, unsigned long long n_blocks) {
    const unsigned long long b = (unsigned long long)blockIdx.x * MI_THREADS + threadIdx.x;
    if (b >= n_blocks) return;
    const unsigned char* blk = w + b * 34;
    wd[b] = (unsigned short)(blk[0] | (blk[1] << 8));
    for (unsigned i = 0; i < 32; ++i) wq[b * 32 + i] = (signed char)blk[2 + i];
}

// E57: Q4_K / Q6_K GEMV over the E32 q8 input. The arithmetic is Candle 0.11.1's quantized.cu
// (ggml-derived, MIT): vec_dot_q4_K_q8_1 / vec_dot_q6_K_q8_1 with their _impl_vmmq, the MMVQ VDR
// values, and mul_mat_vec_q's batch-1 structure (one row per block, NWARPS warps per row, f32
// partial sums per thread, then across the warps through shared memory, then a warp reduce),
// with NWARPS a template parameter (Candle: 4). The q8 input is (xq, xd) instead of block_q8_1:
// d8 = xd[b], quants xq[32 b ..], the same values Candle's quantize_q8_1 writes. block_q8_1's sum
// `s` is not stored; Q4_K's min term takes the sum of the q8 quants with dp4a(0x01010101, u),
// as Candle's _impl_vmmq does.
// block_q4_K (144 bytes per 256 weights): half dm[2] (d, dmin); scales[12], 8 (scale, min) pairs
// of 6 bits (ggml's get_scale_min_k4 packing); qs[128]: byte 32 j + l holds weight 64 j + l in its
// low nibble and 64 j + 32 + l in its high nibble. Weight = d * sc * q - dmin * m.
// block_q6_K (210 bytes per 256): ql[128] (low 4 bits), qh[64] (high 2 bits), int8 scales[16]
// (one per 16 weights), half d. Weight = d * sc * (q - 32). Blocks are 2-byte aligned only.
// Preconditions: k % 256 == 0; xq 4-byte aligned; grid (n_rows), block (32 * NWARPS).
#define MI_QK_K 256
#define MI_QI8_1 8
#define MI_QR4_K 2
#define MI_QI4_K 32
#define MI_VDR_Q4_K 2
#define MI_QR6_K 2
#define MI_QI6_K 32
#define MI_VDR_Q6_K 1
#define MI_Q4K_BYTES 144
#define MI_Q6K_BYTES 210

// 4 bytes at a 4-byte-aligned address.
__device__ __forceinline__ int mi_ld_i32_a4(const void* p) {
#ifdef MI_EMULATION
    int v;
    std::memcpy(&v, p, 4);
    return v;
#else
    return *(const int*)p;
#endif
}

// Bytewise x - 0x20 of 4 packed values in 0..63 (Candle: __vsubss4(x, 0x20202020), which
// cannot saturate in that range). Setting bit 7 first keeps every byte from borrowing.
__device__ __forceinline__ int mi_sub32x4(int x) {
    return (int)((((unsigned)x | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
}

// vec_dot_q4_K_q8_1 (+ _impl_vmmq) for the superblock `blk`; xq / xd: the q8 input from the
// superblock's first element (8 q8 blocks); iqs in 0, 2, .., 30.
__device__ __forceinline__ float mi_vec_dot_q4k(const unsigned char* __restrict__ blk,
                                                const signed char* __restrict__ xq,
                                                const float* __restrict__ xd, int iqs) {
    const int bq8_offset = MI_QR4_K * ((iqs / 2) / (MI_QI8_1 / 2));
    const unsigned char* q4 = blk + 16 + 16 * bq8_offset + 4 * ((iqs / 2) % 4);
    int v[2];
    v[0] = mi_ld_i32_a4(q4);
    v[1] = mi_ld_i32_a4(q4 + 16);
    const unsigned short* scales = (const unsigned short*)(blk + 4);
    unsigned short aux[2];
    const int j = bq8_offset / 2;
    if (j < 2) {
        aux[0] = scales[j + 0] & 0x3f3f;
        aux[1] = scales[j + 2] & 0x3f3f;
    } else {
        aux[0] = ((scales[j + 2] >> 0) & 0x0f0f) | ((scales[j - 2] & 0xc0c0) >> 2);
        aux[1] = ((scales[j + 2] >> 4) & 0x0f0f) | ((scales[j - 0] & 0xc0c0) >> 2);
    }
    const unsigned char sc[2] = {(unsigned char)(aux[0] & 0xff), (unsigned char)(aux[0] >> 8)};
    const unsigned char m[2] = {(unsigned char)(aux[1] & 0xff), (unsigned char)(aux[1] >> 8)};
    int u[2 * MI_QR4_K];
    float d8[MI_QR4_K];
#pragma unroll
    for (int i = 0; i < MI_QR4_K; ++i) {
        const signed char* q8 = xq + (bq8_offset + i) * 32 + 4 * ((iqs / 2) % 4);
        d8[i] = xd[bq8_offset + i];
        u[2 * i + 0] = mi_ld_i32_a4(q8);
        u[2 * i + 1] = mi_ld_i32_a4(q8 + 16);
    }
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < MI_QR4_K; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;
        const int dot1 = mi_dp4a(v1i, u[2 * i + 1], mi_dp4a(v0i, u[2 * i + 0], 0));
        const int dot2 = mi_dp4a(0x01010101, u[2 * i + 1], mi_dp4a(0x01010101, u[2 * i + 0], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float dall = mi_h2f(*(const unsigned short*)blk);
    const float dmin = mi_h2f(*(const unsigned short*)(blk + 2));
    return dall * sumf_d - dmin * sumf_m;
}

// vec_dot_q6_K_q8_1 (+ _impl_mmvq) for the superblock `blk`; xq / xd as above; iqs in 0..31.
__device__ __forceinline__ float mi_vec_dot_q6k(const unsigned char* __restrict__ blk,
                                                const signed char* __restrict__ xq,
                                                const float* __restrict__ xd, int iqs) {
    const int bq8_offset = 2 * MI_QR6_K * (iqs / (MI_QI6_K / 2)) + (iqs % (MI_QI6_K / 2)) / (MI_QI6_K / 4);
    const int scale_offset = (MI_QI6_K / 4) * (iqs / (MI_QI6_K / 2)) + (iqs % (MI_QI6_K / 2)) / (MI_QI6_K / 8);
    const int vh_shift = 2 * ((iqs % (MI_QI6_K / 2)) / (MI_QI6_K / 4));
    const int vl = mi_ld_i32_a2((const unsigned short*)(blk + 4 * iqs));
    const int vh = mi_ld_i32_a2((const unsigned short*)(blk + 128 + 4 * ((MI_QI6_K / 4) * (iqs / (MI_QI6_K / 2)) +
                                                                       iqs % (MI_QI6_K / 4)))) >>
                   vh_shift;
    const signed char* scales = (const signed char*)(blk + 192) + scale_offset;
    int u[MI_QR6_K];
    float d8[MI_QR6_K];
#pragma unroll
    for (int i = 0; i < MI_QR6_K; ++i) {
        u[i] = mi_ld_i32_a4(xq + (bq8_offset + 2 * i) * 32 + 4 * (iqs % MI_QI8_1));
        d8[i] = xd[bq8_offset + 2 * i];
    }
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < MI_QR6_K; ++i) {
        const int sc = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = mi_sub32x4(vil | vih);
        sumf += d8[i] * (mi_dp4a(vi, u[i], 0) * sc);
    }
    return mi_h2f(*(const unsigned short*)(blk + 208)) * sumf;
}

// Sums the per-thread partials of one row (mul_mat_vec_q's reduction) and writes y[row].
template <unsigned NW>
__device__ __forceinline__ void mi_gemv_k_finish(float acc, float* __restrict__ y, unsigned row) {
    __shared__ float red[NW > 1 ? NW - 1 : 1][32];
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    if (warp > 0) red[warp - 1][lane] = acc;
    __syncthreads();
    if (warp > 0) return;
#pragma unroll
    for (unsigned l = 0; l + 1 < NW; ++l) acc += red[l][lane];
    acc = mi_warp_reduce(acc, 1);
    if (lane == 0) y[row] = acc;
}

// y[row] = W[row] . x for Q4_K weights w (row-major, k / 256 superblocks per row).
template <unsigned NW>
__device__ void mi_gemv_q4k(const unsigned char* __restrict__ w, const signed char* __restrict__ xq,
                            const float* __restrict__ xd, float* __restrict__ y, unsigned n_rows, unsigned k) {
    const unsigned row = blockIdx.x;
    if (row >= n_rows) return;  // the whole block leaves together
    const unsigned tid = threadIdx.x, nb = k / MI_QK_K;
    const unsigned char* wr = w + (unsigned long long)row * nb * MI_Q4K_BYTES;
    const int kqs = MI_VDR_Q4_K * (tid % (MI_QI4_K / MI_VDR_Q4_K));
    float acc = 0.0f;
    for (unsigned kb = tid / (MI_QI4_K / MI_VDR_Q4_K); kb < nb; kb += MI_VDR_Q4_K * NW * 32 / MI_QI4_K)
        acc += mi_vec_dot_q4k(wr + (unsigned long long)kb * MI_Q4K_BYTES, xq + (unsigned long long)kb * MI_QK_K,
                              xd + (unsigned long long)kb * (MI_QK_K / 32), kqs);
    mi_gemv_k_finish<NW>(acc, y, row);
}

// y[row] = W[row] . x for Q6_K weights w (row-major, k / 256 superblocks per row).
template <unsigned NW>
__device__ void mi_gemv_q6k(const unsigned char* __restrict__ w, const signed char* __restrict__ xq,
                            const float* __restrict__ xd, float* __restrict__ y, unsigned n_rows, unsigned k) {
    const unsigned row = blockIdx.x;
    if (row >= n_rows) return;
    const unsigned tid = threadIdx.x, nb = k / MI_QK_K;
    const unsigned char* wr = w + (unsigned long long)row * nb * MI_Q6K_BYTES;
    const int kqs = MI_VDR_Q6_K * (tid % (MI_QI6_K / MI_VDR_Q6_K));
    float acc = 0.0f;
    for (unsigned kb = tid / (MI_QI6_K / MI_VDR_Q6_K); kb < nb; kb += MI_VDR_Q6_K * NW * 32 / MI_QI6_K)
        acc += mi_vec_dot_q6k(wr + (unsigned long long)kb * MI_Q6K_BYTES, xq + (unsigned long long)kb * MI_QK_K,
                              xd + (unsigned long long)kb * (MI_QK_K / 32), kqs);
    mi_gemv_k_finish<NW>(acc, y, row);
}

#define MI_GEMV_K(T, NW)                                                                                     \
    MI_EXTERN_C __global__ void mi_gemv_##T##_nw##NW(const unsigned char* __restrict__ w,                     \
                                                     const signed char* __restrict__ xq,                     \
                                                     const float* __restrict__ xd, float* __restrict__ y,    \
                                                     unsigned n_rows, unsigned k) {                          \
        mi_gemv_##T<NW>(w, xq, xd, y, n_rows, k);                                                            \
    }
MI_GEMV_K(q4k, 1)
MI_GEMV_K(q4k, 2)
MI_GEMV_K(q4k, 4)
MI_GEMV_K(q6k, 1)
MI_GEMV_K(q6k, 2)
MI_GEMV_K(q6k, 4)

// E53: partitions holding data for a context of `len` positions when the attention grid has
// n_part partitions per KV head. mi_attn_part_vec gives each partition a run of `tpb` tiles of
// MI_PART positions (tpb = 1 whenever n_part covers every tile, as the E36 grid does), so the
// combine merges ceil(tiles / tpb) partitions and never reads the rest.
__device__ __forceinline__ unsigned mi_parts_used(unsigned len, unsigned n_part) {
    const unsigned n_tiles = (len + MI_PART - 1) / MI_PART;
    const unsigned tpb = (n_tiles + n_part - 1) / n_part;
    return (n_tiles + tpb - 1) / tpb;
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
// yq / yd: optional q8 copy of out (see mi_q8_put; d % 32 == 0).
MI_EXTERN_C __global__ void mi_attn_combine(const float* __restrict__ part_acc, const float* __restrict__ part_ml,
                                           const unsigned* __restrict__ pos, float* __restrict__ out,
                                           unsigned d, unsigned n_part, signed char* __restrict__ yq,
                                           float* __restrict__ yd) {
    const unsigned h = blockIdx.x;
    const unsigned used = mi_parts_used(pos[0] + 1, n_part);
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
        if (yq) mi_q8_put(acc / l, yq, yd, (unsigned long long)h * d + dd);
    }
}

// E54: the norms run one block of MI_NORM_THREADS (1024) per row, each thread keeping up to
// MI_NORM_PER of its row's values in registers between the sum-of-squares pass and the output
// pass. E31's 128-thread version walked a 4096-value row in 32 serial steps per pass and read
// the row back from global memory for the second pass: 43 us per call on a T4 (s24 nsys, 8B
// decode at 32K: 64 calls, 2.7 ms per token). The host launches blockDim.x == MI_NORM_THREADS.
#define MI_NORM_THREADS 1024
#define MI_NORM_PER 8
// Sum of squares of the row, in exactly the order of Candle's CUDA rmsnorm (candle-kernels 0.11
// reduce.cu, launched by candle-nn with 32 threads when n < 1024, else 1024), so the device
// step's norms are bit-identical to the ordinary decode path's. s1024 is this thread's sequential
// sum over i = t, t + 1024, ... (Candle's per-thread partial for n >= 1024). x / dx (dx may be
// null: the add variant squares x + dx) are read again for n < 1024, where Candle's 32 threads
// each sum a stride-32 column. Needs blockDim.x == MI_NORM_THREADS; every thread gets the sum.
// s25: the first E54 version summed in another order; the ulp-level differences, through the q8
// activations, moved SmolLM2 Q8_0 greedy decode off the ordinary path at a 0.07 margin.
__device__ __forceinline__ float mi_norm_sumsq(float s1024, const float* __restrict__ x,
                                               const float* __restrict__ dx, unsigned long long base, unsigned n,
                                               float* red /* [32] */) {
    const unsigned w = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (n >= 1024) {
        const float p = mi_warp_reduce(s1024, 1);
        if (lane == 0) red[w] = p;
        __syncthreads();
        return mi_warp_reduce(red[lane], 1);
    }
    if (w == 0) {
        float t = 0.0f;
        for (unsigned col = lane; col < n; col += 32) {
            const float v = dx ? x[base + col] + dx[base + col] : x[base + col];
            t += v * v;
        }
        t = mi_warp_reduce(t, 1);
        if (lane == 0) red[0] = t;
    }
    __syncthreads();
    return red[0];
}

// grid (rows), block (MI_NORM_THREADS). y = x * rsqrt(mean(x^2) + eps) * w for each row of n f32.
// One block per row: Candle's rmsnorm uses a single warp per row when n < 1024, which leaves a
// decode-sized (one row) norm latency-bound (~13.6 us per call on a T4).
// yq / yd: optional q8 copy of y (see mi_q8_put; n % 32 == 0, so each warp's lanes are all inside
// or all outside the row).
MI_EXTERN_C __global__ void mi_rmsnorm_f32(const float* __restrict__ x, const float* __restrict__ w,
                                          float* __restrict__ y, unsigned n, float eps,
                                          signed char* __restrict__ yq, float* __restrict__ yd) {
    __shared__ float red[32];
    const unsigned long long base = (unsigned long long)blockIdx.x * n;
    const unsigned t = threadIdx.x, bd = blockDim.x;
    float vals[MI_NORM_PER];
    float s = 0.0f;
#pragma unroll
    for (unsigned k = 0; k < MI_NORM_PER; ++k) {
        const unsigned i = t + k * bd;
        vals[k] = i < n ? x[base + i] : 0.0f;
        s += vals[k] * vals[k];
    }
    for (unsigned i = t + MI_NORM_PER * bd; i < n; i += bd) {
        const float v = x[base + i];
        s += v * v;
    }
    const float r = rsqrtf(mi_norm_sumsq(s, x, nullptr, base, n, red) / (float)n + eps);
#pragma unroll
    for (unsigned k = 0; k < MI_NORM_PER; ++k) {
        const unsigned i = t + k * bd;
        if (i < n) {
            const float v = r * vals[k] * w[i];
            y[base + i] = v;
            if (yq) mi_q8_put(v, yq, yd, base + i);
        }
    }
    for (unsigned i = t + MI_NORM_PER * bd; i < n; i += bd) {
        const float v = r * x[base + i] * w[i];
        y[base + i] = v;
        if (yq) mi_q8_put(v, yq, yd, base + i);
    }
}

// grid (rows), block (MI_NORM_THREADS). xo = x + dx (the residual add), y = rmsnorm(xo) * w: the
// add and the norm that always follows it in one launch.
MI_EXTERN_C __global__ void mi_add_rmsnorm_f32(const float* __restrict__ x, const float* __restrict__ dx,
                                              const float* __restrict__ w, float* __restrict__ xo,
                                              float* __restrict__ y, unsigned n, float eps,
                                              signed char* __restrict__ yq, float* __restrict__ yd) {
    __shared__ float red[32];
    const unsigned long long base = (unsigned long long)blockIdx.x * n;
    const unsigned t = threadIdx.x, bd = blockDim.x;
    float vals[MI_NORM_PER];
    float s = 0.0f;
#pragma unroll
    for (unsigned k = 0; k < MI_NORM_PER; ++k) {
        const unsigned i = t + k * bd;
        vals[k] = i < n ? x[base + i] + dx[base + i] : 0.0f;
        if (i < n) xo[base + i] = vals[k];
        s += vals[k] * vals[k];
    }
    for (unsigned i = t + MI_NORM_PER * bd; i < n; i += bd) {
        const float v = x[base + i] + dx[base + i];
        xo[base + i] = v;
        s += v * v;
    }
    const float r = rsqrtf(mi_norm_sumsq(s, x, dx, base, n, red) / (float)n + eps);
#pragma unroll
    for (unsigned k = 0; k < MI_NORM_PER; ++k) {
        const unsigned i = t + k * bd;
        if (i < n) {
            const float v = r * vals[k] * w[i];
            y[base + i] = v;
            if (yq) mi_q8_put(v, yq, yd, base + i);
        }
    }
    for (unsigned i = t + MI_NORM_PER * bd; i < n; i += bd) {
        const float v = r * xo[base + i] * w[i];
        y[base + i] = v;
        if (yq) mi_q8_put(v, yq, yd, base + i);
    }
}

// grid (ceil(n / MI_THREADS)), block (MI_THREADS). y = silu(g) * u, the SwiGLU gate (one launch
// instead of Candle's silu and mul).
MI_EXTERN_C __global__ void mi_silu_mul_f32(const float* __restrict__ g, const float* __restrict__ u,
                                           float* __restrict__ y, unsigned n, signed char* __restrict__ yq,
                                           float* __restrict__ yd) {
    const unsigned i = blockIdx.x * MI_THREADS + threadIdx.x;
    if (i < n) {  // with yq set, n % 32 == 0: each warp is entirely inside or outside
        const float a = g[i];
        const float v = a / (1.0f + expf(-a)) * u[i];
        y[i] = v;
        if (yq) mi_q8_put(v, yq, yd, i);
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

// E36: 8 halves (16 bytes) of an f16 row, p + i 16-byte aligned, as f32.
__device__ __forceinline__ void mi_ld8_f16(const unsigned short* __restrict__ p, unsigned long long i, float* o) {
#ifdef MI_EMULATION
    for (unsigned j = 0; j < 8; ++j) o[j] = mi_h2f(p[i + j]);
#else
    const uint4 u = *reinterpret_cast<const uint4*>(p + i);
    const unsigned w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        o[2 * j] = mi_h2f((unsigned short)(w[j] & 0xffffu));
        o[2 * j + 1] = mi_h2f((unsigned short)(w[j] >> 16));
    }
#endif
}

// E55: the same 16 bytes kept raw (loaded now, converted later), so a lane can issue all of a
// tile's loads before using any of them.
#ifdef MI_EMULATION
struct mi_raw8 {
    unsigned short h[8];
};
__device__ __forceinline__ mi_raw8 mi_ld_raw8(const unsigned short* __restrict__ p, unsigned long long i) {
    mi_raw8 r;
    for (unsigned j = 0; j < 8; ++j) r.h[j] = p[i + j];
    return r;
}
__device__ __forceinline__ mi_raw8 mi_raw8_zero() { return mi_raw8{}; }
__device__ __forceinline__ void mi_raw8_f32(const mi_raw8& r, float* o) {
    for (unsigned j = 0; j < 8; ++j) o[j] = mi_h2f(r.h[j]);
}
#else
typedef uint4 mi_raw8;
__device__ __forceinline__ mi_raw8 mi_ld_raw8(const unsigned short* __restrict__ p, unsigned long long i) {
    return *reinterpret_cast<const uint4*>(p + i);
}
__device__ __forceinline__ mi_raw8 mi_raw8_zero() { return make_uint4(0u, 0u, 0u, 0u); }
__device__ __forceinline__ void mi_raw8_f32(const mi_raw8 u, float* o) {
    const unsigned w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        o[2 * j] = mi_h2f((unsigned short)(w[j] & 0xffffu));
        o[2 * j + 1] = mi_h2f((unsigned short)(w[j] >> 16));
    }
}
#endif

// E36: mi_attn_part for an f16 cache with row-major K ((kvh, max_ctx, D), k_transposed == 0) and
// head dim D, at most GM query heads per KV head. Same grid, inputs and outputs as mi_attn_part.
// mi_attn_part gives each thread one position and half a K row (32 scalar 2-byte loads, the warp's
// loads 128 bytes apart) and walks V one position at a time per output element. Here each K or V
// row is read by LPR = D / 8 consecutive lanes with one 16-byte load each, so a warp reads
// 32 / LPR whole rows per load (coalesced). Row group r = t / LPR takes the partition's positions
// r, r + RPP, ... . Scores: the lanes' 8-element partial dot products are summed over the group
// with shuffles. V: each lane accumulates its 8 output elements for all heads over its positions;
// the RPP partial sums are added with shuffles inside each warp, then across warps in shared
// memory. The query elements a lane needs (8 per head) stay in registers. The host checks D,
// GM >= G and 16-byte alignment of the caches.
template <unsigned D, unsigned GM, bool PF>
__device__ void mi_attn_part_vec(const float* __restrict__ q, const unsigned short* __restrict__ kc,
                                 const unsigned short* __restrict__ vc, const unsigned* __restrict__ pos,
                                 const float* __restrict__ rc, const float* __restrict__ rs,
                                 float* __restrict__ part_acc, float* __restrict__ part_ml, unsigned n_head,
                                 unsigned kvh, unsigned max_ctx, float scale) {
    constexpr unsigned LPR = D / 8, RPP = MI_THREADS / LPR, WARPS = MI_THREADS / 32, NIT = MI_PART / RPP;
    static_assert(D % 8 == 0 && LPR <= 32 && 32 % LPR == 0, "D / 8 lanes per row must divide a warp");
    static_assert(MI_PART % RPP == 0, "a tile is a whole number of row groups");
    __shared__ float sc[GM * MI_PART];
    __shared__ float vred[WARPS * GM * D];
    __shared__ float st_m[GM], st_l[GM], st_a[GM];
    // E55 (PF): each lane's NIT K rows of the tile are loaded before any is used, and its V rows
    // are loaded before the softmax (they do not depend on it), so a warp has up to NIT 16-byte
    // loads in flight instead of one. The arithmetic and its order are unchanged.
    mi_raw8 vraw[PF ? NIT : 1];
    const unsigned g = blockIdx.x, y = blockIdx.y, n_part = gridDim.y, t = threadIdx.x;
    const unsigned G = n_head / kvh, h0 = g * G;
    const unsigned len = pos[0] + 1;
    // E53: partition y takes tiles [y * tpb, (y + 1) * tpb) of MI_PART positions, clipped to the
    // context, merging them with an online softmax (running max st_m, sum st_l; the accumulators
    // are rescaled by st_a when the max grows). tpb is computed from the device-side length, so a
    // grid captured in a CUDA graph serves every context; with one tile per partition (n_part >=
    // tiles, the E36 grid) the result is bit-identical to E36's (st_a = exp(-inf) = 0 on the first
    // tile). Partitions past the last run write nothing (see mi_parts_used).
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
    for (unsigned tile = tile0; tile < tile1; ++tile) {
        const unsigned start = tile * MI_PART, np = min((unsigned)MI_PART, len - start);
        const unsigned long long row0 = (unsigned long long)g * max_ctx + start;
        // Scores. Every lane runs every iteration (np is uniform), so the shuffles are converged.
        if constexpr (PF) {
            mi_raw8 kraw[NIT];
#pragma unroll
            for (unsigned it = 0; it < NIT; ++it) {
                const unsigned pl = it * RPP + r;
                kraw[it] = pl < np ? mi_ld_raw8(kc, (row0 + pl) * D + e0) : mi_raw8_zero();
            }
#pragma unroll
            for (unsigned it = 0; it < NIT; ++it) {
                const unsigned pl = it * RPP + r;
                float s[GM];
#pragma unroll
                for (unsigned gi = 0; gi < GM; ++gi) s[gi] = 0.0f;
                if (pl < np) {
                    float kf[8];
                    mi_raw8_f32(kraw[it], kf);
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
                vraw[it] = pl < np ? mi_ld_raw8(vc, (row0 + pl) * D + e0) : mi_raw8_zero();
            }
        } else {
            for (unsigned p0 = 0; p0 < np; p0 += RPP) {
                const unsigned pl = p0 + r;
                float s[GM];
#pragma unroll
                for (unsigned gi = 0; gi < GM; ++gi) s[gi] = 0.0f;
                if (pl < np) {
                    float kf[8];
                    mi_ld8_f16(kc, (row0 + pl) * D + e0, kf);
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
        }
        __syncthreads();  // sc[] complete; st_* initialised (first tile)
        // Softmax of each head's scores against the running max: warp w takes heads w, w + WARPS,
        // ... (every lane reads st_m[gi] before the reductions; lane 0 writes it after them).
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
        // Weighted V sum.
#pragma unroll
        for (unsigned gi = 0; gi < GM; ++gi) {
            const float a = gi < G ? st_a[gi] : 1.0f;
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) acc[gi][j] *= a;
        }
        if constexpr (PF) {
#pragma unroll
            for (unsigned it = 0; it < NIT; ++it) {
                const unsigned pl = it * RPP + r;
                if (pl < np) {
                    float vf[8];
                    mi_raw8_f32(vraw[it], vf);
#pragma unroll
                    for (unsigned gi = 0; gi < GM; ++gi) {
                        const float wgt = gi < G ? sc[gi * MI_PART + pl] : 0.0f;
#pragma unroll
                        for (unsigned j = 0; j < 8; ++j) acc[gi][j] += wgt * vf[j];
                    }
                }
            }
        } else {
            for (unsigned pl = r; pl < np; pl += RPP) {
                float vf[8];
                mi_ld8_f16(vc, (row0 + pl) * D + e0, vf);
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
#define MI_ATTN_PART_VEC(D, GM, PF, SUFFIX)                                                                  \
    MI_EXTERN_C __global__ void mi_attn_part_vec_d##D##_g##GM##SUFFIX(                                       \
        const float* q, const unsigned short* kc, const unsigned short* vc, const unsigned* pos, const float* rc, \
        const float* rs, float* part_acc, float* part_ml, unsigned n_head, unsigned kvh, unsigned max_ctx,     \
        float scale) {                                                                                       \
        mi_attn_part_vec<D, GM, PF>(q, kc, vc, pos, rc, rs, part_acc, part_ml, n_head, kvh, max_ctx, scale); \
    }
MI_ATTN_PART_VEC(64, 4, false, )
MI_ATTN_PART_VEC(64, 8, false, )
MI_ATTN_PART_VEC(128, 4, false, )
MI_ATTN_PART_VEC(128, 8, false, )
MI_ATTN_PART_VEC(64, 4, true, _pf)
MI_ATTN_PART_VEC(64, 8, true, _pf)
MI_ATTN_PART_VEC(128, 4, true, _pf)
MI_ATTN_PART_VEC(128, 8, true, _pf)
