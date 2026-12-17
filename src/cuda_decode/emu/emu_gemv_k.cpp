// CPU emulation test of the E57 Q4_K / Q6_K GEMV kernels in src/cuda_decode/kernels.cu
// (mi_gemv_q4k_nw{1,2,4}, mi_gemv_q6k_nw{1,2,4}): the kernel SOURCE compiled as C++ with
// cuda_emu.hpp (one OS thread per CUDA thread).
//   Weights: random ggml blocks packed here from known per-weight quants and per-sub-block
//   (scale, min) values with ggml's quantize_row_q4_K / quantize_row_q6_K packing, plus extreme
//   blocks (f16 d / dmin at the largest normal and the smallest subnormal, 6-bit scales and mins
//   at 0 and 63, Q6_K scales at -128 / 127, all-zero blocks). The Q4_K packing is checked to
//   round-trip through ggml's get_scale_min_k4.
//   Inputs: random x (with some all-zero 32-blocks) quantized by mi_q8_put's rule (restated
//   below): d = amax / 127 in f32, stored as f16; q = round(x / d), 0 when amax == 0.
//   (a) Scalar double port of the ggml dot formula from the generator's own values: per 32 (Q4_K)
//       or 16 (Q6_K) weights, d * sc * d8 * sum(q * u) (- dmin * m * d8 * sum(u) for Q4_K).
//       Bound: |y - ref| <= 1e-5 * sum |terms| (f32 accumulation in a different order).
//   (b) Dequantize to float (ggml's dequantize_row_q4_K / _q6_K, via get_scale_min_k4) in double:
//       (b1) dotted with the quantized x (xq * xd): bound 1e-5 * sum_i (|d sc q_i| + |dmin m|) |x_q,i|
//            (the same terms before grouping);
//       (b2) dotted with the ORIGINAL x: bound sum_i |w_i| * e_i + the (b1) bound, where
//            e_i = 0.5 d_b + 127 |f16(d_b) - d_b| + 1e-6 |x_i| bounds |x_q,i - x_i| (half a step
//            of rounding, plus 127 quants times the f16 rounding of the step d_b = amax_b / 127,
//            plus f32 rounding of x / d).
//   The NWARPS variants must also agree with each other within the (a) bound.
// Not covered: NVRTC acceptance, GPU timing, the host dispatch (tests/cuda.rs does those on a GPU).
//
//   clang++ -std=c++20 -O2 -pthread src/cuda_decode/emu/emu_gemv_k.cpp -o $TMPDIR/emu_gemv_k && $TMPDIR/emu_gemv_k
#include <array>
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
#include "../kernels.cu"

static constexpr unsigned short H_MAX = 0x7bff;  // 65504, largest finite f16
static constexpr unsigned short H_SUB = 0x0001;  // 2^-24, smallest subnormal f16

static void put_h(unsigned char* p, unsigned short h) {
    p[0] = h & 0xff;
    p[1] = h >> 8;
}

// ggml's get_scale_min_k4.
static void get_scale_min_k4(int j, const unsigned char* q, unsigned char* d, unsigned char* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

// One superblock as generated: per-weight quants and per-group scales (the (a) reference's input).
struct Q4kSrc {
    unsigned short d, dmin;
    unsigned char sc[8], m[8], q[256];
};
struct Q6kSrc {
    unsigned short d;
    signed char sc[16];
    unsigned char q[256];  // 0..63; the weight is d * sc * (q - 32)
};

// ggml quantize_row_q4_K packing.
static void pack_q4k(const Q4kSrc& s, unsigned char* b) {
    std::memset(b, 0, MI_Q4K_BYTES);
    put_h(b, s.d);
    put_h(b + 2, s.dmin);
    unsigned char* scales = b + 4;
    for (int j = 0; j < 8; ++j) {
        const unsigned char ls = s.sc[j], lm = s.m[j];
        if (j < 4) {
            scales[j] = ls;
            scales[j + 4] = lm;
        } else {
            scales[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
            scales[j - 4] |= ((ls >> 4) << 6);
            scales[j - 0] |= ((lm >> 4) << 6);
        }
    }
    unsigned char* qs = b + 16;
    for (int j = 0; j < 4; ++j)
        for (int l = 0; l < 32; ++l) qs[32 * j + l] = s.q[64 * j + l] | (s.q[64 * j + 32 + l] << 4);
}

// ggml quantize_row_q6_K packing.
static void pack_q6k(const Q6kSrc& s, unsigned char* b) {
    std::memset(b, 0, MI_Q6K_BYTES);
    unsigned char* ql = b;
    unsigned char* qh = b + 128;
    for (int j = 0; j < 256; j += 128) {
        for (int l = 0; l < 32; ++l) {
            const unsigned char* L = s.q + j;
            ql[l + 0] = (L[l + 0] & 0xF) | ((L[l + 64] & 0xF) << 4);
            ql[l + 32] = (L[l + 32] & 0xF) | ((L[l + 96] & 0xF) << 4);
            qh[l] = (L[l] >> 4) | ((L[l + 32] >> 4) << 2) | ((L[l + 64] >> 4) << 4) | ((L[l + 96] >> 4) << 6);
        }
        ql += 64;
        qh += 32;
    }
    std::memcpy(b + 192, s.sc, 16);
    put_h(b + 208, s.d);
}

// ggml dequantize_row_q4_K, in double.
static void deq_q4k(const unsigned char* b, double* y) {
    const double d = mi_emu_h2f((unsigned short)(b[0] | (b[1] << 8)));
    const double mn = mi_emu_h2f((unsigned short)(b[2] | (b[3] << 8)));
    const unsigned char* scales = b + 4;
    const unsigned char* q = b + 16;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        unsigned char sc, m;
        get_scale_min_k4(is + 0, scales, &sc, &m);
        const double d1 = d * sc, m1 = mn * m;
        get_scale_min_k4(is + 1, scales, &sc, &m);
        const double d2 = d * sc, m2 = mn * m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
        q += 32;
        is += 2;
    }
}

// |d sc q| + |dmin m| per weight (the (b1) magnitude), from the packed block like deq_q4k.
static void mag_q4k(const unsigned char* b, double* y) {
    const double d = mi_emu_h2f((unsigned short)(b[0] | (b[1] << 8)));
    const double mn = mi_emu_h2f((unsigned short)(b[2] | (b[3] << 8)));
    const unsigned char* q = b + 16;
    for (int j = 0; j < 8; ++j) {
        unsigned char sc, m;
        get_scale_min_k4(j, b + 4, &sc, &m);
        for (int l = 0; l < 32; ++l) {
            const int qq = j % 2 ? q[32 * (j / 2) + l] >> 4 : q[32 * (j / 2) + l] & 0xF;
            y[32 * j + l] = std::fabs(d * sc * qq) + std::fabs(mn * m);
        }
    }
}

// ggml dequantize_row_q6_K, in double.
static void deq_q6k(const unsigned char* b, double* y) {
    const double d = mi_emu_h2f((unsigned short)(b[208] | (b[209] << 8)));
    const unsigned char* ql = b;
    const unsigned char* qh = b + 128;
    const signed char* sc = (const signed char*)(b + 192);
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = (int)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = (int)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l + 0] = d * sc[is + 0] * q1;
            y[l + 32] = d * sc[is + 2] * q2;
            y[l + 64] = d * sc[is + 4] * q3;
            y[l + 96] = d * sc[is + 6] * q4;
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

enum Kind { Q4K, Q6K };

struct Case {
    Kind kind;
    unsigned rows, k;
    unsigned seed;
};

// Results across every case.
static int g_pass = 0, g_fail = 0;
static int g_vpass[2][3] = {}, g_vfail[2][3] = {};  // [kind][nw 1, 2, 4]
static double g_worst_a = 0, g_worst_b1 = 0, g_worst_b2 = 0, g_worst_nw = 0;

static void check(bool ok, const char* what, const Case& c, unsigned nw, unsigned row, double err, double bound) {
    const int v = nw == 1 ? 0 : nw == 2 ? 1 : 2;
    if (ok) {
        ++g_pass;
        ++g_vpass[c.kind][v];
        return;
    }
    ++g_fail;
    ++g_vfail[c.kind][v];
    std::printf("FAIL %s %s rows %u k %u nw %u row %u: err %.6g > bound %.6g\n", c.kind == Q4K ? "q4k" : "q6k",
                what, c.rows, c.k, nw, row, err, bound);
}

static void run_case(const Case& c) {
    std::mt19937 rng(c.seed);
    std::uniform_int_distribution<int> byte(0, 255), six(0, 63), sc8(-128, 127), pick(0, 15);
    std::uniform_real_distribution<float> scale(1e-4f, 0.05f);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const unsigned nb = c.k / 256, n_blk = c.rows * nb;
    const unsigned bytes = c.kind == Q4K ? MI_Q4K_BYTES : MI_Q6K_BYTES;
    std::vector<unsigned char> w((size_t)n_blk * bytes + 64);
    std::vector<Q4kSrc> s4(c.kind == Q4K ? n_blk : 0);
    std::vector<Q6kSrc> s6(c.kind == Q6K ? n_blk : 0);
    for (unsigned b = 0; b < n_blk; ++b) {
        // 0..9 ordinary; 10 all zero; 11 largest d (and dmin), 12 subnormal d, 13 extreme
        // scales (all 63 / -128 and 127), 14 largest d with zero mins, 15 subnormal dmin.
        const int sel = pick(rng);
        if (c.kind == Q4K) {
            Q4kSrc& s = s4[b];
            s.d = mi_emu_f2h(scale(rng));
            s.dmin = mi_emu_f2h(scale(rng));
            for (int j = 0; j < 8; ++j) s.sc[j] = six(rng), s.m[j] = six(rng);
            for (int i = 0; i < 256; ++i) s.q[i] = byte(rng) & 0xF;
            if (sel == 10) {
                s.d = s.dmin = 0;
                std::memset(s.sc, 0, 8);
                std::memset(s.m, 0, 8);
                std::memset(s.q, 0, 256);
            } else if (sel == 11) {
                s.d = s.dmin = H_MAX;
            } else if (sel == 12) {
                s.d = H_SUB;
            } else if (sel == 13) {
                for (int j = 0; j < 8; ++j) s.sc[j] = 63, s.m[j] = j % 2 ? 63 : 0;
                for (int i = 0; i < 256; ++i) s.q[i] = i % 3 ? 15 : 0;
            } else if (sel == 14) {
                s.d = H_MAX;
                std::memset(s.m, 0, 8);
            } else if (sel == 15) {
                s.dmin = H_SUB;
            }
            pack_q4k(s, &w[(size_t)b * bytes]);
            for (int j = 0; j < 8; ++j) {
                unsigned char sc, m;
                get_scale_min_k4(j, &w[(size_t)b * bytes + 4], &sc, &m);
                if (sc != s.sc[j] || m != s.m[j]) {
                    std::printf("FAIL q4k packing does not round-trip get_scale_min_k4 (block %u j %d)\n", b, j);
                    ++g_fail;
                    return;
                }
            }
        } else {
            Q6kSrc& s = s6[b];
            s.d = mi_emu_f2h(scale(rng));
            for (int j = 0; j < 16; ++j) s.sc[j] = (signed char)sc8(rng);
            for (int i = 0; i < 256; ++i) s.q[i] = six(rng);
            if (sel == 10) {
                s.d = 0;
                std::memset(s.sc, 0, 16);
                for (int i = 0; i < 256; ++i) s.q[i] = 32;  // weight 0
            } else if (sel == 11 || sel == 14) {
                s.d = H_MAX;
            } else if (sel == 12 || sel == 15) {
                s.d = H_SUB;
            } else if (sel == 13) {
                for (int j = 0; j < 16; ++j) s.sc[j] = j % 2 ? 127 : -128;
                for (int i = 0; i < 256; ++i) s.q[i] = i % 2 ? 63 : 0;
            }
            pack_q6k(s, &w[(size_t)b * bytes]);
        }
    }
    // Input: N(0, 1) with every 5th 32-block zero and a few large values; q8 per mi_q8_put.
    std::vector<float> x(c.k);
    for (unsigned i = 0; i < c.k; ++i) x[i] = (i / 32) % 5 == 3 ? 0.0f : nd(rng) * (i % 97 == 0 ? 50.0f : 1.0f);
    std::vector<int> xq_store(c.k / 4 + 4);  // 16-byte aligned, as cudarc allocations are
    signed char* xq = (signed char*)xq_store.data();
    std::vector<float> xd(c.k / 32), dexact(c.k / 32);
    for (unsigned b = 0; b < c.k / 32; ++b) {
        float amax = 0.0f;
        for (unsigned i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b * 32 + i]));
        const float d = amax / 127.0f;
        dexact[b] = d;
        xd[b] = mi_emu_h2f(mi_emu_f2h(d));
        for (unsigned i = 0; i < 32; ++i)
            xq[b * 32 + i] = amax == 0.0f ? (signed char)0 : (signed char)std::roundf(x[b * 32 + i] / d);
    }
    // The kernels.
    const unsigned nws[3] = {1, 2, 4};
    std::vector<std::vector<float>> ys(3, std::vector<float>(c.rows, NAN));
    for (int v = 0; v < 3; ++v) {
        const unsigned nw = nws[v];
        auto f = c.kind == Q4K ? (nw == 1 ? mi_gemv_q4k_nw1 : nw == 2 ? mi_gemv_q4k_nw2 : mi_gemv_q4k_nw4)
                               : (nw == 1 ? mi_gemv_q6k_nw1 : nw == 2 ? mi_gemv_q6k_nw2 : mi_gemv_q6k_nw4);
        emu_launch(dim3{c.rows}, dim3{32 * nw}, f, (const unsigned char*)w.data(), (const signed char*)xq,
                   (const float*)xd.data(), ys[v].data(), c.rows, c.k);
    }
    // References, per row.
    std::vector<double> wd(c.k), wm(c.k);
    for (unsigned r = 0; r < c.rows; ++r) {
        double ref_a = 0, mag_a = 0;
        for (unsigned sb = 0; sb < nb; ++sb) {
            const unsigned b = r * nb + sb;
            const unsigned x0 = sb * 256;
            if (c.kind == Q4K) {
                const Q4kSrc& s = s4[b];
                const double d = mi_emu_h2f(s.d), dmin = mi_emu_h2f(s.dmin);
                for (int j = 0; j < 8; ++j) {
                    long long squ = 0, su = 0;
                    for (int l = 0; l < 32; ++l) {
                        squ += (long long)s.q[32 * j + l] * xq[x0 + 32 * j + l];
                        su += xq[x0 + 32 * j + l];
                    }
                    const double d8 = xd[(x0 + 32 * j) / 32];
                    const double t1 = d * s.sc[j] * d8 * (double)squ, t2 = dmin * s.m[j] * d8 * (double)su;
                    ref_a += t1 - t2;
                    mag_a += std::fabs(t1) + std::fabs(t2);
                }
            } else {
                const Q6kSrc& s = s6[b];
                const double d = mi_emu_h2f(s.d);
                for (int g = 0; g < 16; ++g) {
                    long long squ = 0;
                    for (int l = 0; l < 16; ++l) squ += (long long)((int)s.q[16 * g + l] - 32) * xq[x0 + 16 * g + l];
                    const double t = d * s.sc[g] * (double)xd[(x0 + 16 * g) / 32] * (double)squ;
                    ref_a += t;
                    mag_a += std::fabs(t);
                }
            }
            if (c.kind == Q4K) {
                deq_q4k(&w[(size_t)b * bytes], &wd[x0]);
                mag_q4k(&w[(size_t)b * bytes], &wm[x0]);
            } else {
                deq_q6k(&w[(size_t)b * bytes], &wd[x0]);
                for (unsigned i = 0; i < 256; ++i) wm[x0 + i] = std::fabs(wd[x0 + i]);
            }
        }
        double ref_b1 = 0, mag_b1 = 0, ref_b2 = 0, qerr_b2 = 0;
        for (unsigned i = 0; i < c.k; ++i) {
            const double xqd = (double)xq[i] * xd[i / 32];
            ref_b1 += wd[i] * xqd;
            mag_b1 += wm[i] * std::fabs(xqd);
            ref_b2 += wd[i] * x[i];
            const double dd = dexact[i / 32];
            const double e = 0.5 * dd + 127.0 * std::fabs((double)xd[i / 32] - dd) + 1e-6 * std::fabs(x[i]);
            qerr_b2 += std::fabs(wd[i]) * e;
        }
        const double bound_a = 1e-5 * mag_a, bound_b1 = 1e-5 * mag_b1, bound_b2 = qerr_b2 + bound_b1;
        for (int v = 0; v < 3; ++v) {
            const double y = ys[v][r];
            const double ea = std::fabs(y - ref_a), eb1 = std::fabs(y - ref_b1), eb2 = std::fabs(y - ref_b2);
            check(std::isfinite(y) && ea <= bound_a, "(a) ggml dot", c, nws[v], r, ea, bound_a);
            check(std::isfinite(y) && eb1 <= bound_b1, "(b1) dequant . x_q", c, nws[v], r, eb1, bound_b1);
            check(std::isfinite(y) && eb2 <= bound_b2, "(b2) dequant . x", c, nws[v], r, eb2, bound_b2);
            if (mag_a > 0) g_worst_a = std::max(g_worst_a, ea / mag_a);
            if (mag_b1 > 0) g_worst_b1 = std::max(g_worst_b1, eb1 / mag_b1);
            if (bound_b2 > 0) g_worst_b2 = std::max(g_worst_b2, eb2 / bound_b2);
            for (int v2 = v + 1; v2 < 3; ++v2) {
                const double en = std::fabs(y - ys[v2][r]);
                check(en <= bound_a, "nw agreement", c, nws[v2], r, en, bound_a);
                if (mag_a > 0) g_worst_nw = std::max(g_worst_nw, en / mag_a);
            }
        }
    }
}

int main() {
    const unsigned shapes[][2] = {{7, 256}, {33, 512}, {64, 4096}, {5, 14336}};
    for (Kind kind : {Q4K, Q6K}) {
        for (auto sh : shapes) {
            for (unsigned rep = 0; rep < 2; ++rep) {
                const int before = g_fail;
                const Case c{kind, sh[0], sh[1], 1000u * (unsigned)kind + 31u * sh[0] + sh[1] + 7919u * rep};
                run_case(c);
                std::printf("%s rows %2u k %5u seed %u: %s\n", kind == Q4K ? "q4k" : "q6k", sh[0], sh[1], c.seed,
                            g_fail == before ? "ok" : "FAIL");
            }
        }
    }
    std::printf("worst (a) err / sum|terms| %.3g; (b1) %.3g; (b2) err / bound %.3g; nw spread / sum|terms| %.3g\n",
                g_worst_a, g_worst_b1, g_worst_b2, g_worst_nw);
    for (int kd = 0; kd < 2; ++kd)
        for (int v = 0; v < 3; ++v)
            std::printf("mi_gemv_%s_nw%d: %d PASS, %d FAIL\n", kd == Q4K ? "q4k" : "q6k", 1 << v, g_vpass[kd][v],
                        g_vfail[kd][v]);
    std::printf("checks: %d PASS, %d FAIL\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
