// CPU emulation test of gemv_rows.cu: a product with MI_ROWS vectors must give each of them the bits of the one-vector kernel
// of kernels.cu, for every weight format and number of warps. Random blocks; the values need no packing rules here, because
// both kernels read the same bytes (emu_decode.cpp and emu_gemv_k.cpp check the one-vector kernels against other sources).
//
//   clang++ -std=c++20 -O2 -ffp-contract=off -pthread src/cuda_decode/emu/emu_gemv_rows.cpp -o $TMPDIR/e && $TMPDIR/e
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

#include "cuda_emu.hpp"
#define MI_EMULATION 1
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
using std::expf;
using std::fabsf;
using std::fmaxf;
using std::roundf;
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
#define MI_EXTERN_C
#ifndef MI_ROWS
#define MI_ROWS 4
#endif
#include "../kernels.cu"
#include "../gemv_rows.cu"

static int g_bad = 0, g_all = 0;

static void same(const char* what, const std::vector<float>& one, const std::vector<float>& rows) {
    int bad = 0;
    for (size_t i = 0; i < one.size(); ++i) bad += std::memcmp(&one[i], &rows[i], 4) != 0 || std::isnan(one[i]);
    g_bad += bad, g_all += (int)one.size();
    std::printf("%-22s %zu values, %d differ\n", what, one.size(), bad);
}

int main() {
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> byte(0, 255), quant(-127, 127);
    std::uniform_real_distribution<float> scale(1e-4f, 0.05f);
    const unsigned shapes[][2] = {{7, 256}, {9, 1024}, {5, 2560}};
    for (auto& sh : shapes) {
        const unsigned n = sh[0], k = sh[1];
        std::vector<int> xs((size_t)MI_ROWS * k / 4), wqs((size_t)n * k / 4);
        signed char *xq = (signed char*)xs.data(), *wq = (signed char*)wqs.data();
        for (unsigned i = 0; i < MI_ROWS * k; ++i) xq[i] = (signed char)quant(rng);
        for (unsigned i = 0; i < n * k; ++i) wq[i] = (signed char)quant(rng);
        std::vector<float> xd((size_t)MI_ROWS * k / 32);
        for (auto& v : xd) v = mi_emu_h2f(mi_emu_f2h(scale(rng)));
        std::vector<unsigned short> wd((size_t)n * k / 32);
        for (auto& v : wd) v = mi_emu_f2h(scale(rng));
        std::vector<int> w8s((size_t)n * k / 32 * 34 / 4 + 4), wks((size_t)n * k / 256 * 210 / 4 + 4);
        unsigned char *w8 = (unsigned char*)w8s.data(), *wk = (unsigned char*)wks.data();
        for (unsigned b = 0; b < n * k / 32; ++b) {
            std::memcpy(w8 + b * 34, &wd[b], 2);
            std::memcpy(w8 + b * 34 + 2, wq + b * 32, 32);
        }
        // `one(r, y)` runs the one-vector kernel for vector r, `all(y)` the other.
        auto both = [&](const char* what, auto one, auto all) {
            std::vector<float> a((size_t)MI_ROWS * n, NAN), b((size_t)MI_ROWS * n, NAN);
            for (unsigned r = 0; r < MI_ROWS; ++r) one(xq + r * k, xd.data() + r * (k / 32), a.data() + r * n);
            all(b.data());
            same(what, a, b);
        };
        const dim3 grid{(n + 3) / 4}, block{128};
        using Q = const signed char*;
        using W = const unsigned char*;
        using D = const float*;
        using H = const unsigned short*;
        both("q8_0", [&](Q q, D d, float* y) { emu_launch(grid, block, mi_gemv_q8_0, (W)w8, q, d, y, n, k); },
             [&](float* y) { emu_launch(grid, block, mi_gemv_q8_0_rows, (W)w8, (Q)xq, (D)xd.data(), y, n, k); });
        both("q8_0 repacked", [&](Q q, D d, float* y) { emu_launch(grid, block, mi_gemv_q8r, (Q)wq, (H)wd.data(), q, d, y, n, k); },
             [&](float* y) { emu_launch(grid, block, mi_gemv_q8r_rows, (Q)wq, (H)wd.data(), (Q)xq, (D)xd.data(), y, n, k); });
        for (unsigned bytes : {144u, 210u}) {
            for (unsigned i = 0; i < n * k / 256 * bytes; ++i) wk[i] = (unsigned char)byte(rng);
            // The scales as f16: positive and finite.
            for (unsigned b = 0; b < n * k / 256; ++b) {
                const unsigned short h[2] = {mi_emu_f2h(scale(rng)), mi_emu_f2h(scale(rng))};
                std::memcpy(wk + b * bytes + (bytes == 210 ? 208 : 0), h, bytes == 210 ? 2 : 4);
            }
#define BOTH(T, NW)                                                                                                  \
    both(#T " warps " #NW,                                                                                           \
         [&](Q q, D d, float* y) { emu_launch(dim3{n}, dim3{32 * NW}, mi_gemv_##T##_nw##NW, (W)wk, q, d, y, n, k); }, \
         [&](float* y) {                                                                                             \
             emu_launch(dim3{n}, dim3{32 * NW}, mi_gemv_##T##_nw##NW##_rows, (W)wk, (Q)xq, (D)xd.data(), y, n, k);    \
         })
            if (bytes == 144) {
                BOTH(q4k, 1);
                BOTH(q4k, 2);
                BOTH(q4k, 4);
            } else {
                BOTH(q6k, 1);
                BOTH(q6k, 2);
                BOTH(q6k, 4);
            }
        }
    }
    std::printf("%d values, %d differ\n", g_all, g_bad);
    return g_bad != 0;
}
