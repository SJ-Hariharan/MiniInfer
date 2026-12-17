// CPU emulation test of E59 (src/cuda_decode/int8_kv.cu device-decode kernels); see the comment
// above main(). Kernel SOURCE compiled as C++ with cuda_emu.hpp, as in emu_int8.cpp.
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
struct uint2 {
    unsigned x, y;
};
using std::expf;
using std::fabsf;
using std::fmaxf;
using std::fminf;
using std::roundf;
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline void __trap() { std::abort(); }

namespace mma_emu {
inline unsigned frag[4][32][3];
}

inline void mi_emu_mma_m16n8k8(float* c, unsigned a0, unsigned a1, unsigned b) {
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    mma_emu::frag[warp][lane][0] = a0;
    mma_emu::frag[warp][lane][1] = a1;
    mma_emu::frag[warp][lane][2] = b;
    emu::warp_bar[warp]->arrive_and_wait();
    auto half = [](unsigned reg, unsigned k) { return mi_emu_h2f((unsigned short)(k & 1 ? reg >> 16 : reg & 0xffffu)); };
    auto A = [&](unsigned r, unsigned k) {
        const unsigned src = (r % 8) * 4 + k / 2;
        return half(mma_emu::frag[warp][src][r < 8 ? 0 : 1], k);
    };
    auto B = [&](unsigned k, unsigned n) { return half(mma_emu::frag[warp][n * 4 + k / 2][2], k); };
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
#include "../int8_kv.cu"

// E59 CPU emulation: mi_i8_kv_write_dev (bit-exact against RoPE (mi_rope_at) + the int8 rule, sink
// copies bit-exact f16) and mi_attn_part_vec_i8 + mi_attn_combine against an f64 reference over the
// stored values (int8 q * s, or the f16 sink copy), for E53 grids (the tile grid, 3 partitions, 1
// partition), sink 0 and 4, contexts crossing tiles. The int8 scales of sink positions are
// poisoned with NaN before attention. Bound: emu_decode's 2e-5 relative to sum p|V|.
//   clang++ -std=c++20 -O2 -pthread src/cuda_decode/emu/emu_int8_dev.cpp -o $TMPDIR/emu_i8d && $TMPDIR/emu_i8d

static void quant_ref(const float* x, unsigned D, signed char* q, float* s) {
    float amax = 0.0f;
    for (unsigned i = 0; i < D; ++i) amax = std::max(amax, std::fabs(x[i]));
    if (amax == 0.0f) {
        *s = 0.0f;
        for (unsigned i = 0; i < D; ++i) q[i] = 0;
        return;
    }
    const float inv = 127.0f / amax;
    *s = amax / 127.0f;
    for (unsigned i = 0; i < D; ++i) q[i] = (signed char)std::clamp(std::round(x[i] * inv), -127.0f, 127.0f);
}

int main() {
    struct Shape {
        unsigned nh, kvh, D;
    };
    const Shape shapes[] = {{15, 5, 64}, {32, 8, 64}, {32, 8, 128}, {24, 8, 128}, {4, 4, 128}};
    int fails = 0, n = 0;
    double worst = 0.0;
    for (const auto& sh : shapes)
        for (unsigned sink : {0u, 4u})
            for (unsigned L : {1u, 63u, 65u, 300u}) {
                const unsigned D = sh.D, kvh = sh.kvh, nh = sh.nh, G = nh / kvh, max_ctx = L + 5;
                const unsigned tiles = (L + MI_PART - 1) / MI_PART;
                std::mt19937 rng(77 + 131 * n);
                std::uniform_real_distribution<float> u(-1.0f, 1.0f);
                std::vector<signed char> kq((size_t)kvh * max_ctx * D, -128), vq(kq.size(), -128);
                std::vector<float> ks((size_t)kvh * max_ctx, NAN), vs(ks.size(), NAN);
                std::vector<unsigned short> ksk((size_t)kvh * std::max(sink, 1u) * D, 0x7e00), vsk(ksk.size(), 0x7e00);
                // Expected stored values (dequantized / f16), (kvh, L, D) in double.
                std::vector<double> kref((size_t)kvh * L * D), vref(kref.size());
                bool wok = true;
                std::vector<float> rc(D / 2), rs(D / 2);
                for (unsigned p = 0; p < L; ++p) {
                    std::vector<float> k((size_t)kvh * D), v(k.size());
                    for (auto& x : k) x = u(rng) * (p < 2 ? 30.0f : 3.0f);
                    for (auto& x : v) x = u(rng);
                    for (unsigned i = 0; i < D / 2; ++i) {
                        const float a = u(rng) * 3.14159f;
                        rc[i] = std::cos(a);
                        rs[i] = std::sin(a);
                    }
                    unsigned pos = p;
                    emu_launch(dim3{kvh}, dim3{MI_I8_WR_THREADS}, mi_i8_kv_write_dev, (const float*)k.data(),
                               (const float*)v.data(), kq.data(), vq.data(), ks.data(), vs.data(), ksk.data(), vsk.data(),
                               sink, (const unsigned*)&pos, (const float*)rc.data(), (const float*)rs.data(), D, max_ctx);
                    for (unsigned h = 0; h < kvh; ++h)
                        for (int plane = 0; plane < 2; ++plane) {
                            std::vector<float> x(D);
                            for (unsigned dd = 0; dd < D; ++dd)
                                x[dd] = plane ? v[h * D + dd] : mi_rope_at(k.data() + h * D, rc.data(), rs.data(), dd);
                            std::vector<signed char> q(D);
                            float s;
                            quant_ref(x.data(), D, q.data(), &s);
                            const size_t row = (size_t)h * max_ctx + p;
                            const float got_s = (plane ? vs : ks)[row];
                            if (std::memcmp(&got_s, &s, 4) != 0 ||
                                std::memcmp((plane ? vq : kq).data() + row * D, q.data(), D) != 0)
                                wok = false;
                            auto& ref = plane ? vref : kref;
                            for (unsigned dd = 0; dd < D; ++dd) {
                                if (p < sink) {
                                    const unsigned short hv = (plane ? vsk : ksk)[((size_t)h * sink + p) * D + dd];
                                    if (hv != mi_emu_f2h(x[dd])) wok = false;
                                    ref[((size_t)h * L + p) * D + dd] = mi_emu_h2f(hv);
                                } else {
                                    ref[((size_t)h * L + p) * D + dd] = (double)((float)q[dd] * s);
                                }
                            }
                        }
                }
                for (unsigned h = 0; h < kvh; ++h)
                    for (unsigned p = 0; p < std::min(sink, L); ++p) ks[(size_t)h * max_ctx + p] = vs[(size_t)h * max_ctx + p] = NAN;
                // Query at position L - 1 (its own cos/sin row: the last rc/rs).
                std::vector<float> q((size_t)nh * D);
                for (auto& x : q) x = u(rng) * 2.0f;
                const float scale = 1.0f / std::sqrt((float)D);
                const unsigned GM = G <= 4 ? 4 : 8;
                auto f = D == 64 ? (GM == 4 ? mi_attn_part_vec_i8_d64_g4 : mi_attn_part_vec_i8_d64_g8)
                                 : (GM == 4 ? mi_attn_part_vec_i8_d128_g4 : mi_attn_part_vec_i8_d128_g8);
                for (unsigned n_part : {tiles, 3u, 1u}) {
                    std::vector<float> acc((size_t)nh * n_part * D, NAN), ml((size_t)nh * n_part * 2, NAN), out((size_t)nh * D, -1.0f);
                    unsigned pos = L - 1;
                    emu_launch(dim3{kvh, n_part, 1}, dim3{MI_THREADS}, f, (const float*)q.data(),
                               (const signed char*)kq.data(), (const signed char*)vq.data(), (const float*)ks.data(),
                               (const float*)vs.data(), (const unsigned short*)ksk.data(), (const unsigned short*)vsk.data(),
                               sink, (const unsigned*)&pos, (const float*)rc.data(), (const float*)rs.data(), acc.data(),
                               ml.data(), nh, kvh, max_ctx, scale);
                    emu_launch(dim3{nh}, dim3{MI_THREADS}, mi_attn_combine, (const float*)acc.data(), (const float*)ml.data(),
                               (const unsigned*)&pos, out.data(), D, n_part, (signed char*)nullptr, (float*)nullptr);
                    double err = 0.0;
                    for (unsigned hh = 0; hh < nh; ++hh) {
                        const unsigned kh = hh / G;
                        std::vector<double> qr(D), sc(L);
                        for (unsigned dd = 0; dd < D; ++dd) qr[dd] = (double)(mi_rope_at(q.data() + hh * D, rc.data(), rs.data(), dd) * scale);
                        double mx = -INFINITY;
                        for (unsigned p = 0; p < L; ++p) {
                            double a = 0.0;
                            for (unsigned dd = 0; dd < D; ++dd) a += qr[dd] * kref[((size_t)kh * L + p) * D + dd];
                            sc[p] = a;
                            mx = std::max(mx, a);
                        }
                        double sum = 0.0;
                        for (unsigned p = 0; p < L; ++p) sum += (sc[p] = std::exp(sc[p] - mx));
                        for (unsigned dd = 0; dd < D; ++dd) {
                            double want = 0.0, mag = 0.0;
                            for (unsigned p = 0; p < L; ++p) {
                                const double vv = vref[((size_t)kh * L + p) * D + dd];
                                want += sc[p] * vv;
                                mag += sc[p] * std::fabs(vv);
                            }
                            const double e = std::fabs(out[hh * D + dd] - want / sum) / std::max(mag / sum, 1e-30);
                            if (!(e <= err)) err = std::isnan(e) ? 1e30 : e;
                        }
                    }
                    const bool ok = wok && err < 2e-5;
                    worst = std::max(worst, err);
                    if (!ok) ++fails;
                    std::printf("i8 dev h %2u kvh %u d %3u sink %u L %3u parts %2u: write %s, attn %.3g %s\n", nh, kvh, D, sink,
                                L, n_part, wok ? "bit-exact" : "MISMATCH", err, ok ? "ok" : "FAIL");
                }
                ++n;
            }
    std::printf("%d failed; worst %.3g (bound 2e-5)\n", fails, worst);
    return fails ? 1 : 0;
}
