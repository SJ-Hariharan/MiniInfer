// CPU emulation test of src/cuda_decode/int8_kv.cu (E47): the kernel SOURCE compiled as C++ with
// cuda_emu.hpp (one OS thread per CUDA thread; mma.sync emulated as in emu_flash.cpp).
//   1. mi_i8_kv_write is bit-exact against the int8-absmax-token-head rule (restated below from
//      kvcachex::QuantizedKvStorage::quantize_into), writes only positions pos0 .. pos0 + s, and the
//      zero vector gives scale 0 / q 0.
//   2. mi_flash_prefill_i8 matches a double reference over the decoded values rounded to f16 (what
//      its tiles hold) at emu_flash's bound (2e-3 x max|V|), never reading positions >= offset + s
//      (their scales are NaN).
//   3. mi_attn_part_i8 + mi_attn_combine_i8 match a double reference over the exact decoded values
//      at emu_decode's bound (2e-5 relative).
//   4. E58 sink protection: every case also runs with sink = 4 (and one with sink = 16 > L): the
//      writer's f16 side copy of positions < sink is bit-exact, the int8 scales of those positions
//      are then poisoned with NaN, and both attention kernels must match references that use the f16
//      values there (so a kernel that read the int8 payload for a sink position would print NaN).
//   5. E60: mi_flash2_prefill_i8 (the int8 copy of E50's v2 prefill, GQA-packed launch) is held to
//      the same reference and bound as mi_flash_prefill_i8 in every case.
// Not covered: NVRTC acceptance, real tensor cores, timing (the GPU tests and the T4 run do that).
//
//   clang++ -std=c++20 -O2 -pthread src/cuda_decode/emu/emu_int8.cpp -o $TMPDIR/emu_int8 && $TMPDIR/emu_int8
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

// kvcachex quantize_into, restated: amax fold, s = amax / 127, q = clamp(round(x * (127 / amax))).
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

struct Cache {
    unsigned kvh, D, max_ctx, sink;
    std::vector<signed char> kq, vq;
    std::vector<float> ks, vs;
    // E58 side buffers (kvh, max(sink, 1), D), f16 NaN (0x7e00) until written.
    std::vector<unsigned short> ksk, vsk;
    Cache(unsigned kvh_, unsigned D_, unsigned max_ctx_, unsigned sink_)
        : kvh(kvh_), D(D_), max_ctx(max_ctx_), sink(sink_), kq((size_t)kvh_ * max_ctx_ * D_, -128), vq(kq.size(), -128),
          ks((size_t)kvh_ * max_ctx_, NAN), vs(ks.size(), NAN), ksk((size_t)kvh_ * std::max(sink_, 1u) * D_, 0x7e00),
          vsk(ksk.size(), 0x7e00) {}
    double kdec(unsigned h, unsigned p, unsigned d) const {
        if (p < sink) return (double)mi_emu_h2f(ksk[((size_t)h * sink + p) * D + d]);
        return (double)((float)kq[((size_t)h * max_ctx + p) * D + d] * ks[(size_t)h * max_ctx + p]);
    }
    double vdec(unsigned h, unsigned p, unsigned d) const {
        if (p < sink) return (double)mi_emu_h2f(vsk[((size_t)h * sink + p) * D + d]);
        return (double)((float)vq[((size_t)h * max_ctx + p) * D + d] * vs[(size_t)h * max_ctx + p]);
    }
};

// Writes positions pos0 .. pos0 + s from (kvh, s, D) inputs, checks them bit-exactly; returns false
// on a mismatch. `written` tracks positions so the untouched check can run at the end.
static bool write_check(Cache& c, unsigned pos0, unsigned s, std::mt19937& rng, float mag, bool zero_first,
                        std::vector<char>& written) {
    std::uniform_real_distribution<float> dk(-mag, mag), dv(-1.0f, 1.0f);
    std::vector<float> k((size_t)c.kvh * s * c.D), v(k.size());
    for (auto& x : k) x = dk(rng);
    for (auto& x : v) x = dv(rng);
    if (zero_first)
        for (unsigned d = 0; d < c.D; ++d) k[d] = 0.0f;  // vector (h 0, r 0) of K
    emu_launch(dim3{3}, dim3{MI_I8_WR_THREADS}, mi_i8_kv_write, (const float*)k.data(), (const float*)v.data(),
               c.kq.data(), c.vq.data(), c.ks.data(), c.vs.data(), c.ksk.data(), c.vsk.data(), c.sink, s, c.kvh, c.D,
               c.max_ctx, pos0);
    std::vector<signed char> q(c.D);
    float sc;
    for (unsigned h = 0; h < c.kvh; ++h)
        for (unsigned r = 0; r < s; ++r) {
            const size_t row = (size_t)h * c.max_ctx + pos0 + r;
            written[row] = 1;
            for (int plane = 0; plane < 2; ++plane) {
                quant_ref((plane ? v : k).data() + ((size_t)h * s + r) * c.D, c.D, q.data(), &sc);
                const float got_s = (plane ? c.vs : c.ks)[row];
                if (std::memcmp(&got_s, &sc, 4) != 0) {
                    std::printf("  scale mismatch h %u pos %u plane %d: %a vs %a\n", h, pos0 + r, plane, got_s, sc);
                    return false;
                }
                const signed char* gq = (plane ? c.vq : c.kq).data() + row * c.D;
                if (std::memcmp(gq, q.data(), c.D) != 0) {
                    std::printf("  q mismatch h %u pos %u plane %d\n", h, pos0 + r, plane);
                    return false;
                }
                if (pos0 + r < c.sink) {
                    const float* x = (plane ? v : k).data() + ((size_t)h * s + r) * c.D;
                    const unsigned short* sk = (plane ? c.vsk : c.ksk).data() + ((size_t)h * c.sink + pos0 + r) * c.D;
                    for (unsigned d = 0; d < c.D; ++d)
                        if (sk[d] != mi_emu_f2h(x[d])) {
                            std::printf("  sink copy mismatch h %u pos %u plane %d\n", h, pos0 + r, plane);
                            return false;
                        }
                }
            }
        }
    return true;
}

static bool untouched_ok(const Cache& c, const std::vector<char>& written) {
    for (size_t row = 0; row < written.size(); ++row) {
        if (written[row]) continue;
        if (!std::isnan(c.ks[row]) || !std::isnan(c.vs[row])) return false;
        for (unsigned d = 0; d < c.D; ++d)
            if (c.kq[row * c.D + d] != -128 || c.vq[row * c.D + d] != -128) return false;
    }
    return true;
}

static double h16(double x) { return (double)mi_emu_h2f(mi_emu_f2h((float)x)); }

struct Case {
    unsigned n_head, kvh, d, s, offset, max_ctx;
    float mag;
};

// Returns {write ok, flash err, decode err, flash2 err}; flash runs the prefill of s rows at offset over a cache
// holding offset + s positions; decode attends the last row alone over all offset + s positions.
static std::array<double, 4> run(const Case& c, unsigned seed, unsigned sink) {
    const unsigned L = c.offset + c.s, D = c.d, G = c.n_head / c.kvh;
    std::mt19937 rng(seed);
    Cache cache(c.kvh, D, c.max_ctx, sink);
    std::vector<char> written((size_t)c.kvh * c.max_ctx, 0);
    bool wok = true;
    if (c.offset) wok &= write_check(cache, 0, c.offset, rng, c.mag, true, written);
    wok &= write_check(cache, c.offset, c.s, rng, c.mag, c.offset == 0, written);
    wok &= untouched_ok(cache, written);
    // Sink positions must be read from the side buffers: poison their int8 scales.
    for (unsigned h = 0; h < c.kvh; ++h)
        for (unsigned p = 0; p < std::min(sink, L); ++p)
            cache.ks[(size_t)h * c.max_ctx + p] = cache.vs[(size_t)h * c.max_ctx + p] = NAN;

    std::uniform_real_distribution<float> dq(-3.0f, 3.0f);
    std::vector<float> q((size_t)c.n_head * c.s * D);
    for (auto& x : q) x = dq(rng);
    const float scale = 1.0f / std::sqrt((float)D), scale_log2 = scale * 1.4426950408889634f;

    // ---- flash prefill: v1 (kernel 0) and E60's v2 (kernel 1), same reference ----
    double fl_worst[2] = {0.0, 0.0};
    for (unsigned kern = 0; kern < 2; ++kern) {
        std::vector<float> out((size_t)c.s * c.n_head * D, -12345.0f);
        if (kern == 0) {
            const dim3 grid{(c.s + MI_FA_BQ - 1) / MI_FA_BQ, c.n_head, 1};
            auto f = D == 64 ? mi_flash_prefill_i8_d64 : mi_flash_prefill_i8_d128;
            emu_launch(grid, dim3{MI_FA_THREADS}, f, (const float*)q.data(), (const signed char*)cache.kq.data(),
                       (const signed char*)cache.vq.data(), (const float*)cache.ks.data(),
                       (const float*)cache.vs.data(), (const unsigned short*)cache.ksk.data(),
                       (const unsigned short*)cache.vsk.data(), sink, out.data(), c.n_head, c.kvh, c.s, c.offset,
                       c.max_ctx, scale_log2);
        } else {
            const unsigned wph = G >= 4 ? 1 : 4 / G;  // as the host (int8.rs prefill)
            const dim3 grid{(c.s + 16 * wph - 1) / (16 * wph), c.kvh, 1};
            auto f = D == 64 ? mi_flash2_prefill_i8_d64 : mi_flash2_prefill_i8_d128;
            emu_launch(grid, dim3{G * wph * 32}, f, (const float*)q.data(), (const signed char*)cache.kq.data(),
                       (const signed char*)cache.vq.data(), (const float*)cache.ks.data(),
                       (const float*)cache.vs.data(), (const unsigned short*)cache.ksk.data(),
                       (const unsigned short*)cache.vsk.data(), sink, out.data(), c.n_head, c.kvh, c.s, c.offset,
                       c.max_ctx, scale_log2, wph);
        }
        double vmax = 0.0;
        for (unsigned kh = 0; kh < c.kvh; ++kh)
            for (unsigned p = 0; p < L; ++p)
                for (unsigned dd = 0; dd < D; ++dd) vmax = std::max(vmax, std::fabs(h16(cache.vdec(kh, p, dd))));
        std::vector<double> sc(L);
        for (unsigned hh = 0; hh < c.n_head; ++hh) {
            const unsigned kh = hh / G;
            for (unsigned i = 0; i < c.s; ++i) {
                const unsigned vis = c.offset + i + 1;
                double mx = -INFINITY;
                for (unsigned p = 0; p < vis; ++p) {
                    double a = 0.0;
                    for (unsigned dd = 0; dd < D; ++dd)
                        a += h16(q[((size_t)hh * c.s + i) * D + dd] * scale_log2) * h16(cache.kdec(kh, p, dd));
                    sc[p] = a;
                    mx = std::max(mx, a);
                }
                double sum = 0.0;
                for (unsigned p = 0; p < vis; ++p) sum += (sc[p] = std::exp2(sc[p] - mx));
                for (unsigned dd = 0; dd < D; ++dd) {
                    double want = 0.0;
                    for (unsigned p = 0; p < vis; ++p) want += sc[p] * h16(cache.vdec(kh, p, dd));
                    want /= sum;
                    const double e = std::fabs(out[((size_t)i * c.n_head + hh) * D + dd] - want) / vmax;
                    if (!(e <= fl_worst[kern])) fl_worst[kern] = std::isnan(e) ? 1e30 : e;
                }
            }
        }
    }

    // ---- decode of the last row (query = row s - 1 of q) over L positions ----
    double dec_worst = 0.0;
    {
        std::vector<float> qd((size_t)c.n_head * D);
        for (unsigned hh = 0; hh < c.n_head; ++hh)
            for (unsigned dd = 0; dd < D; ++dd) qd[(size_t)hh * D + dd] = q[((size_t)hh * c.s + c.s - 1) * D + dd];
        const unsigned n_part = (L + MI_PART - 1) / MI_PART;
        std::vector<float> acc((size_t)c.n_head * n_part * D, NAN), ml((size_t)c.n_head * n_part * 2, NAN),
            out((size_t)c.n_head * D, -12345.0f);
        const unsigned GM = G <= 4 ? 4 : 8;
        auto f = D == 64 ? (GM == 4 ? mi_attn_part_i8_d64_g4 : mi_attn_part_i8_d64_g8)
                         : (GM == 4 ? mi_attn_part_i8_d128_g4 : mi_attn_part_i8_d128_g8);
        emu_launch(dim3{c.kvh, n_part, 1}, dim3{MI_THREADS}, f, (const float*)qd.data(),
                   (const signed char*)cache.kq.data(), (const signed char*)cache.vq.data(),
                   (const float*)cache.ks.data(), (const float*)cache.vs.data(), (const unsigned short*)cache.ksk.data(),
                   (const unsigned short*)cache.vsk.data(), sink, acc.data(), ml.data(), c.n_head, c.kvh, c.max_ctx, L,
                   scale);
        emu_launch(dim3{c.n_head}, dim3{MI_THREADS}, mi_attn_combine_i8, (const float*)acc.data(),
                   (const float*)ml.data(), out.data(), D, n_part);
        std::vector<double> sc(L);
        for (unsigned hh = 0; hh < c.n_head; ++hh) {
            const unsigned kh = hh / G;
            double mx = -INFINITY;
            for (unsigned p = 0; p < L; ++p) {
                double a = 0.0;
                for (unsigned dd = 0; dd < D; ++dd) a += (double)(qd[(size_t)hh * D + dd] * scale) * cache.kdec(kh, p, dd);
                sc[p] = a;
                mx = std::max(mx, a);
            }
            double sum = 0.0;
            for (unsigned p = 0; p < L; ++p) sum += (sc[p] = std::exp(sc[p] - mx));
            for (unsigned dd = 0; dd < D; ++dd) {
                double want = 0.0, mag = 0.0;
                for (unsigned p = 0; p < L; ++p) {
                    want += sc[p] * cache.vdec(kh, p, dd);
                    mag += sc[p] * std::fabs(cache.vdec(kh, p, dd));
                }
                want /= sum;
                mag /= sum;
                const double e = std::fabs(out[(size_t)hh * D + dd] - want) / std::max(mag, 1e-30);
                if (!(e <= dec_worst)) dec_worst = std::isnan(e) ? 1e30 : e;
            }
        }
    }
    return {wok ? 0.0 : 1.0, fl_worst[0], dec_worst, fl_worst[1]};
}

int main() {
    const Case cases[] = {
        // SmolLM2 (15/5, d 64), Llama-3.2-1B (32/8, d 64), Llama-3.2-3B (24/8, d 128),
        // Llama-3.1-8B (32/8, d 128), MHA d 128, partial tiles / partitions, offsets.
        {15, 5, 64, 1, 0, 200, 3.0f},    {15, 5, 64, 7, 0, 200, 3.0f},     {15, 5, 64, 65, 0, 200, 3.0f},
        {15, 5, 64, 100, 37, 200, 3.0f}, {15, 5, 64, 17, 150, 200, 30.0f}, {32, 8, 64, 96, 70, 300, 3.0f},
        {32, 8, 64, 33, 0, 64, 3.0f},    {24, 8, 128, 80, 0, 160, 3.0f},   {24, 8, 128, 70, 45, 160, 3.0f},
        {32, 8, 128, 129, 3, 200, 3.0f}, {4, 4, 128, 64, 64, 200, 3.0f},   {8, 1, 128, 40, 300, 400, 3.0f},
        {2, 1, 64, 200, 300, 600, 3.0f},
    };
    int fails = 0;
    unsigned n = 0;
    double wf = 0, wd = 0, wf2 = 0;
    for (const unsigned sink : {0u, 4u}) {
        unsigned ci = 0;
        for (const auto& c : cases) {
            const unsigned sk = sink && ci++ == 0 ? 16u : sink;  // first case: sink 16 > L = 1
            const auto r = run(c, 4000 + n++, sk);
            const bool ok = r[0] == 0.0 && r[1] <= 2e-3 && r[2] < 2e-5 && r[3] <= 2e-3;
            if (!ok) ++fails;
            wf = std::max(wf, r[1]);
            wd = std::max(wd, r[2]);
            wf2 = std::max(wf2, r[3]);
            std::printf("int8 sink %2u h %2u kvh %u d %3u s %3u offset %3u max_ctx %3u mag %4.0f: write %s, flash %.3g, "
                        "flash2 %.3g, decode %.3g %s\n",
                        sk, c.n_head, c.kvh, c.d, c.s, c.offset, c.max_ctx, c.mag, r[0] == 0.0 ? "bit-exact" : "MISMATCH",
                        r[1], r[3], r[2], ok ? "ok" : "FAIL");
        }
    }
    std::printf("%u cases, %d failed; worst flash %.3g, flash2 %.3g (bound 2e-3 x max|V|), decode %.3g (bound "
                "2e-5 rel)\n",
                n, fails, wf, wf2, wd);
    return fails ? 1 : 0;
}
