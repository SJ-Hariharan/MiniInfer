// Matrix products for a decode step that checks guessed tokens: MI_ROWS input vectors at once. This file follows kernels.cu in
// its own module, compiled with -DMI_ROWS=<rows> when the first guess is made.
//
// Every weight is read once for all the vectors, which is what makes the step cheaper than MI_ROWS steps. For each vector the
// operations and their order are those of the kernel for one vector (mi_gemv_q8_0, mi_gemv_q8r, mi_gemv_q4k, mi_gemv_q6k), so
// that a checked token gets the bits that it would get alone; emu_gemv_rows.cpp and tests/cuda.rs compare them bit for bit. Grids,
// blocks and warps must therefore be those of the other kernels too.
// xq / xd: vector r begins at r * k quants and r * k / 32 scales. y: (MI_ROWS, n_rows).

MI_EXTERN_C __global__ void mi_gemv_q8_0_rows(const unsigned char* __restrict__ w, const signed char* __restrict__ xq,
                                             const float* __restrict__ xd, float* __restrict__ y, unsigned n_rows,
                                             unsigned k) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= n_rows) return;
    const unsigned nb = k / 32;
    const unsigned char* wr = w + (unsigned long long)row * nb * 34;
    float acc[MI_ROWS];
#pragma unroll
    for (unsigned r = 0; r < MI_ROWS; ++r) acc[r] = 0.0f;
    for (unsigned c = lane; c < 2 * nb; c += 32) {
        const unsigned b = c >> 1, o = (c & 1u) * 16;
        const unsigned char* blk = wr + (unsigned long long)b * 34;
        const unsigned short* q16 = (const unsigned short*)(blk + 2 + o);
        const int w0 = mi_ld_i32_a2(q16), w1 = mi_ld_i32_a2(q16 + 2);
        const int w2 = mi_ld_i32_a2(q16 + 4), w3 = mi_ld_i32_a2(q16 + 6);
        const float dw = mi_h2f(*(const unsigned short*)blk);
#pragma unroll
        for (unsigned r = 0; r < MI_ROWS; ++r) {
            int x0, x1, x2, x3;
            mi_ld16(xq + (unsigned long long)r * k + (unsigned long long)b * 32 + o, x0, x1, x2, x3);
            int s = mi_dp4a(w0, x0, 0);
            s = mi_dp4a(w1, x1, s);
            s = mi_dp4a(w2, x2, s);
            s = mi_dp4a(w3, x3, s);
            acc[r] += (float)s * (dw * xd[(unsigned long long)r * nb + b]);
        }
    }
#pragma unroll
    for (unsigned r = 0; r < MI_ROWS; ++r) {
        const float a = mi_warp_reduce(acc[r], 1);
        if (lane == 0) y[(unsigned long long)r * n_rows + row] = a;
    }
}

MI_EXTERN_C __global__ void mi_gemv_q8r_rows(const signed char* __restrict__ wq, const unsigned short* __restrict__ wd,
                                            const signed char* __restrict__ xq, const float* __restrict__ xd,
                                            float* __restrict__ y, unsigned n_rows, unsigned k) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= n_rows) return;
    const signed char* wr = wq + (unsigned long long)row * k;
    const unsigned short* dr = wd + (unsigned long long)row * (k / 32);
    float acc[MI_ROWS];
#pragma unroll
    for (unsigned r = 0; r < MI_ROWS; ++r) acc[r] = 0.0f;
    for (unsigned c = lane; c < k / 16; c += 32) {
        int w0, w1, w2, w3;
        mi_ld16(wr + (unsigned long long)c * 16, w0, w1, w2, w3);
        const float dw = mi_h2f(dr[c >> 1]);
#pragma unroll
        for (unsigned r = 0; r < MI_ROWS; ++r) {
            int x0, x1, x2, x3;
            mi_ld16(xq + (unsigned long long)r * k + (unsigned long long)c * 16, x0, x1, x2, x3);
            int s = mi_dp4a(w0, x0, 0);
            s = mi_dp4a(w1, x1, s);
            s = mi_dp4a(w2, x2, s);
            s = mi_dp4a(w3, x3, s);
            acc[r] += (float)s * (dw * xd[(unsigned long long)r * (k / 32) + (c >> 1)]);
        }
    }
#pragma unroll
    for (unsigned r = 0; r < MI_ROWS; ++r) {
        const float a = mi_warp_reduce(acc[r], 1);
        if (lane == 0) y[(unsigned long long)r * n_rows + row] = a;
    }
}

// mi_gemv_k_finish for every vector.
template <unsigned NW>
__device__ __forceinline__ void mi_gemv_k_finish_rows(float* acc, float* __restrict__ y, unsigned n_rows, unsigned row) {
    __shared__ float red[MI_ROWS][NW > 1 ? NW - 1 : 1][32];
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    if (warp > 0)
#pragma unroll
        for (unsigned r = 0; r < MI_ROWS; ++r) red[r][warp - 1][lane] = acc[r];
    __syncthreads();
    if (warp > 0) return;
#pragma unroll
    for (unsigned r = 0; r < MI_ROWS; ++r) {
        float a = acc[r];
#pragma unroll
        for (unsigned l = 0; l + 1 < NW; ++l) a += red[r][l][lane];
        a = mi_warp_reduce(a, 1);
        if (lane == 0) y[(unsigned long long)r * n_rows + row] = a;
    }
}

template <unsigned NW>
__device__ void mi_gemv_q4k_rows(const unsigned char* __restrict__ w, const signed char* __restrict__ xq,
                                 const float* __restrict__ xd, float* __restrict__ y, unsigned n_rows, unsigned k) {
    const unsigned row = blockIdx.x;
    if (row >= n_rows) return;
    const unsigned tid = threadIdx.x, nb = k / MI_QK_K;
    const unsigned char* wr = w + (unsigned long long)row * nb * MI_Q4K_BYTES;
    const int kqs = MI_VDR_Q4_K * (tid % (MI_QI4_K / MI_VDR_Q4_K));
    float acc[MI_ROWS];
#pragma unroll
    for (unsigned r = 0; r < MI_ROWS; ++r) acc[r] = 0.0f;
    for (unsigned kb = tid / (MI_QI4_K / MI_VDR_Q4_K); kb < nb; kb += MI_VDR_Q4_K * NW * 32 / MI_QI4_K)
#pragma unroll
        for (unsigned r = 0; r < MI_ROWS; ++r)
            acc[r] += mi_vec_dot_q4k(wr + (unsigned long long)kb * MI_Q4K_BYTES,
                                     xq + (unsigned long long)r * k + (unsigned long long)kb * MI_QK_K,
                                     xd + (unsigned long long)r * (k / 32) + (unsigned long long)kb * (MI_QK_K / 32), kqs);
    mi_gemv_k_finish_rows<NW>(acc, y, n_rows, row);
}

template <unsigned NW>
__device__ void mi_gemv_q6k_rows(const unsigned char* __restrict__ w, const signed char* __restrict__ xq,
                                 const float* __restrict__ xd, float* __restrict__ y, unsigned n_rows, unsigned k) {
    const unsigned row = blockIdx.x;
    if (row >= n_rows) return;
    const unsigned tid = threadIdx.x, nb = k / MI_QK_K;
    const unsigned char* wr = w + (unsigned long long)row * nb * MI_Q6K_BYTES;
    const int kqs = MI_VDR_Q6_K * (tid % (MI_QI6_K / MI_VDR_Q6_K));
    float acc[MI_ROWS];
#pragma unroll
    for (unsigned r = 0; r < MI_ROWS; ++r) acc[r] = 0.0f;
    for (unsigned kb = tid / (MI_QI6_K / MI_VDR_Q6_K); kb < nb; kb += MI_VDR_Q6_K * NW * 32 / MI_QI6_K)
#pragma unroll
        for (unsigned r = 0; r < MI_ROWS; ++r)
            acc[r] += mi_vec_dot_q6k(wr + (unsigned long long)kb * MI_Q6K_BYTES,
                                     xq + (unsigned long long)r * k + (unsigned long long)kb * MI_QK_K,
                                     xd + (unsigned long long)r * (k / 32) + (unsigned long long)kb * (MI_QK_K / 32), kqs);
    mi_gemv_k_finish_rows<NW>(acc, y, n_rows, row);
}

#define MI_GEMV_K_ROWS(T, NW)                                                                                 \
    MI_EXTERN_C __global__ void mi_gemv_##T##_nw##NW##_rows(                                                  \
        const unsigned char* __restrict__ w, const signed char* __restrict__ xq, const float* __restrict__ xd, \
        float* __restrict__ y, unsigned n_rows, unsigned k) {                                                 \
        mi_gemv_##T##_rows<NW>(w, xq, xd, y, n_rows, k);                                                      \
    }
MI_GEMV_K_ROWS(q4k, 1)
MI_GEMV_K_ROWS(q4k, 2)
MI_GEMV_K_ROWS(q4k, 4)
MI_GEMV_K_ROWS(q6k, 1)
MI_GEMV_K_ROWS(q6k, 2)
MI_GEMV_K_ROWS(q6k, 4)
