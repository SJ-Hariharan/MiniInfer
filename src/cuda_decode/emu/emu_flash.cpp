// CPU emulation test of src/cuda_decode/flash_prefill.cu (E34): the kernel SOURCE compiled as C++
// with cuda_emu.hpp, one OS thread per CUDA thread. mma.sync.m16n8k8 is emulated as a warp
// collective from the PTX ISA fragment layout (each lane deposits its fragments, the warp
// synchronises, each lane computes its own outputs). Checks tiling, the fragment index mapping,
// causal masking with cache offsets, GQA head mapping, both K layouts, partial tiles, and that the
// kernel never reads K/V at or beyond offset + s (those cache entries are NaN here).
// It cannot check that the real tensor cores use the layout assumed here: the GPU test
// `cuda_flash_prefill_kernel_matches_matmul_path` does that. No timing, no NVRTC acceptance.
//
//   clang++ -std=c++20 -O2 -pthread src/cuda_decode/emu/emu_flash.cpp -o $TMPDIR/emu_flash && $TMPDIR/emu_flash
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

#include "cuda_emu.hpp"
#define MI_EMULATION 1
#define __align__(n) __attribute__((aligned(n)))
inline float mi_emu_h2f(unsigned short h) {
    _Float16 x;
    std::memcpy(&x, &h, 2);
    return (float)x;
}
inline unsigned short mi_emu_f2h(float f) {
    _Float16 x = (_Float16)f;
    unsigned short h;
    std::memcpy(&h, &x, 2);
    return h;
}
struct uint4 {
    unsigned x, y, z, w;
};
using std::expf;
using std::fabsf;
using std::fmaxf;
using std::roundf;
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline void __trap() { std::abort(); }

namespace mma_emu {
// [warp][lane]: a0, a1, b
inline unsigned frag[4][32][3];
}  // namespace mma_emu

// Warp-collective emulation of mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 (see the
// fragment layout comment in flash_prefill.cu). All 32 lanes of the warp must call it together.
inline void mi_emu_mma_m16n8k8(float* c, unsigned a0, unsigned a1, unsigned b) {
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    mma_emu::frag[warp][lane][0] = a0;
    mma_emu::frag[warp][lane][1] = a1;
    mma_emu::frag[warp][lane][2] = b;
    emu::warp_bar[warp]->arrive_and_wait();
    auto half = [](unsigned reg, unsigned k) { return mi_emu_h2f((unsigned short)(k & 1 ? reg >> 16 : reg & 0xffffu)); };
    auto A = [&](unsigned r, unsigned k) {  // A[r][k], r < 16, k < 8
        const unsigned src = (r % 8) * 4 + k / 2;
        return half(mma_emu::frag[warp][src][r < 8 ? 0 : 1], k);
    };
    auto B = [&](unsigned k, unsigned n) {  // B[k][n], k < 8, n < 8
        return half(mma_emu::frag[warp][n * 4 + k / 2][2], k);
    };
    const unsigned g = lane / 4, t = lane % 4;
    float d[4];
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned r = g + (i >= 2 ? 8 : 0), n = 2 * t + (i & 1);
        float acc = 0.0f;
        for (unsigned k = 0; k < 8; ++k) acc += A(r, k) * B(k, n);
        d[i] = c[i] + acc;
    }
    emu::warp_bar[warp]->arrive_and_wait();
    for (unsigned i = 0; i < 4; ++i) c[i] = d[i];
}

#define MI_EXTERN_C
#include "../kernels.cu"
#include "../flash_prefill.cu"

static unsigned short h(float x) { return mi_emu_f2h(x); }
static double hd(unsigned short x) { return (double)mi_emu_h2f(x); }

struct Case {
    unsigned n_head, kvh, d, s, offset, max_ctx;
    bool k_transposed;
};

// Max |gpu - ref| / max|V| over all outputs; ref in f64 from the same f16-rounded Q (pre-scaled,
// as the kernel rounds it), K and V. The kernel's f16 P adds ~2^-11 relative error per term.
static double run(const Case& c, unsigned seed) {
    const unsigned L = c.offset + c.s, D = c.d;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dq(-3.0f, 3.0f), dv(-1.0f, 1.0f);
    std::vector<float> q((size_t)c.n_head * c.s * D);
    for (auto& x : q) x = dq(rng);
    const unsigned short nan_h = 0x7e00;
    // Cache buffers of max_ctx positions; entries at positions >= L are NaN.
    std::vector<unsigned short> kc((size_t)c.kvh * c.max_ctx * D, nan_h), vc((size_t)c.kvh * c.max_ctx * D, nan_h);
    auto kidx = [&](unsigned kh, unsigned p, unsigned dd) -> size_t {
        return c.k_transposed ? ((size_t)kh * D + dd) * c.max_ctx + p : ((size_t)kh * c.max_ctx + p) * D + dd;
    };
    for (unsigned kh = 0; kh < c.kvh; ++kh)
        for (unsigned p = 0; p < L; ++p)
            for (unsigned dd = 0; dd < D; ++dd) {
                kc[kidx(kh, p, dd)] = h(dq(rng));
                vc[((size_t)kh * c.max_ctx + p) * D + dd] = h(dv(rng));
            }
    const float scale = 1.0f / std::sqrt((float)D);
    const float scale_log2 = scale * 1.4426950408889634f;
    std::vector<float> out((size_t)c.s * c.n_head * D, -12345.0f);
    const unsigned long long ksh = c.k_transposed ? (unsigned long long)D * c.max_ctx : (unsigned long long)c.max_ctx * D;
    const unsigned long long ksp = c.k_transposed ? 1 : D, ksd = c.k_transposed ? c.max_ctx : 1;
    const unsigned long long vsh = (unsigned long long)c.max_ctx * D, vsp = D;
    const dim3 grid{(c.s + MI_FA_BQ - 1) / MI_FA_BQ, c.n_head, 1};
    if (D == 64)
        emu_launch(grid, dim3{MI_FA_THREADS}, mi_flash_prefill_f16_d64, (const float*)q.data(),
                   (const unsigned short*)kc.data(), (const unsigned short*)vc.data(), out.data(), c.n_head, c.kvh,
                   c.s, c.offset, ksh, ksp, ksd, vsh, vsp, scale_log2);
    else
        emu_launch(grid, dim3{MI_FA_THREADS}, mi_flash_prefill_f16_d128, (const float*)q.data(),
                   (const unsigned short*)kc.data(), (const unsigned short*)vc.data(), out.data(), c.n_head, c.kvh,
                   c.s, c.offset, ksh, ksp, ksd, vsh, vsp, scale_log2);
    double worst = 0.0;
    const unsigned G = c.n_head / c.kvh;
    std::vector<double> sc(L);
    for (unsigned hh = 0; hh < c.n_head; ++hh) {
        const unsigned kh = hh / G;
        for (unsigned i = 0; i < c.s; ++i) {
            const unsigned vis = c.offset + i + 1;
            double mx = -INFINITY;
            for (unsigned p = 0; p < vis; ++p) {
                double a = 0.0;
                for (unsigned dd = 0; dd < D; ++dd)
                    a += hd(h(q[((size_t)hh * c.s + i) * D + dd] * scale_log2)) * hd(kc[kidx(kh, p, dd)]);
                sc[p] = a;
                mx = std::max(mx, a);
            }
            double sum = 0.0;
            for (unsigned p = 0; p < vis; ++p) sum += (sc[p] = std::exp2(sc[p] - mx));
            for (unsigned dd = 0; dd < D; ++dd) {
                double want = 0.0;
                for (unsigned p = 0; p < vis; ++p) want += sc[p] * hd(vc[((size_t)kh * c.max_ctx + p) * D + dd]);
                want /= sum;
                const double got = out[((size_t)i * c.n_head + hh) * D + dd];
                const double e = std::fabs(got - want);
                if (!(e <= worst)) worst = std::isnan(e) ? 1e30 : e;
            }
        }
    }
    return worst;  // max|V| == 1
}

int main() {
    const Case cases[] = {
        // SmolLM2-360M (15 heads, 5 KV heads, d 64), Llama-3.2-1B (32 / 8, d 64), d 128 MHA / GQA.
        {15, 5, 64, 1, 0, 200, true},    {15, 5, 64, 7, 0, 200, true},    {15, 5, 64, 64, 0, 200, true},
        {15, 5, 64, 65, 0, 200, true},   {15, 5, 64, 130, 0, 200, true},  {15, 5, 64, 100, 37, 200, true},
        {15, 5, 64, 64, 64, 200, true},  {15, 5, 64, 17, 150, 200, true}, {15, 5, 64, 130, 0, 200, false},
        {15, 5, 64, 100, 37, 200, false}, {32, 8, 64, 96, 70, 300, true}, {32, 8, 64, 33, 0, 64, true},
        {4, 4, 128, 80, 0, 160, true},   {4, 4, 128, 70, 45, 160, false}, {8, 2, 128, 129, 3, 200, true},
        {2, 1, 64, 200, 300, 600, true},
    };
    int fails = 0;
    double worst_all = 0.0;
    unsigned n = 0;
    for (const auto& c : cases) {
        const double e = run(c, 1000 + n++);
        worst_all = std::max(worst_all, e);
        const bool ok = e <= 2e-3;
        if (!ok) ++fails;
        std::printf("flash_prefill h %2u kvh %u d %3u s %3u offset %3u max_ctx %3u %s: max abs err %.3g %s\n", c.n_head,
                    c.kvh, c.d, c.s, c.offset, c.max_ctx, c.k_transposed ? "K^T" : "K  ", e, ok ? "ok" : "FAIL");
    }
    std::printf("%u cases, %d failed, worst %.3g (bound 2e-3 x max|V|)\n", n, fails, worst_all);
    return fails ? 1 : 0;
}
