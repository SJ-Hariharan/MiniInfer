// CPU emulation test of src/cuda_decode/kernels.cu (the kernel SOURCE compiled as C++ with
// cuda_emu.hpp, copied from KVCacheX's paged-attention emulation). Checks the fixed-grid decode
// pipeline (kv_write -> attn_part -> attn_combine -> pos_inc) against a float64 reference over
// the same stored (rounded) cache values. Correctness of indexing, partitioning, masking of
// empty partitions and the softmax merge only: no GPU, no timing, no NVRTC acceptance.
#include <cmath>
#include <cstdio>
#include <array>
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

template <typename T>
static double cached(const std::vector<T>& c, size_t i) {
    if constexpr (sizeof(T) == 2) return mi_emu_h2f(c[i]);
    else return c[i];
}

// Candle's quantize_q8_1 of x (n % 32 == 0) must equal the kernel's (q, d) exactly.
static bool q8_matches(const float* x, const signed char* q, const float* d, unsigned n) {
    for (unsigned b = 0; b < n / 32; ++b) {
        float amax = 0.0f;
        for (unsigned i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b * 32 + i]));
        const float dd = amax / 127.0f;
        if (d[b] != mi_emu_h2f(mi_emu_f2h(dd))) return false;
        for (unsigned i = 0; i < 32; ++i) {
            const signed char want = amax == 0.0f ? 0 : (signed char)std::roundf(x[b * 32 + i] / dd);
            if (q[b * 32 + i] != want) return false;
        }
    }
    return true;
}

// E36: the vectorized f16 kernel for head dim D, instantiated as the host would pick it.
static bool vec_supported(unsigned n_head, unsigned kvh, unsigned d) {
    return (d == 64 || d == 128) && n_head / kvh <= 8;
}
template <unsigned D, bool PF>
static void launch_vec(unsigned n_head, unsigned kvh, unsigned n_part, const float* q, const unsigned short* kc,
                       const unsigned short* vc, const unsigned* pos, const float* rc, const float* rs, float* pacc,
                       float* pml, unsigned max_ctx, float scale) {
    if (n_head / kvh <= 4)
        emu_launch(dim3{kvh, n_part}, dim3{MI_THREADS}, mi_attn_part_vec<D, 4, PF>, q, kc, vc, pos, rc, rs, pacc,
                   pml, n_head, kvh, max_ctx, scale);
    else
        emu_launch(dim3{kvh, n_part}, dim3{MI_THREADS}, mi_attn_part_vec<D, 8, PF>, q, kc, vc, pos, rc, rs, pacc,
                   pml, n_head, kvh, max_ctx, scale);
}

template <typename T>
static double run_case(unsigned n_head, unsigned kvh, unsigned d, unsigned max_ctx, unsigned len, int kt,
                       unsigned seed, bool vec = false, unsigned splits = 0, bool pf = false) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    // splits > 0 (E53, vec kernel only): a grid of that many partitions per KV head, each taking a
    // run of tiles; 0 is the E36 grid (one partition per tile of max_ctx).
    const unsigned n_part = splits ? splits : (max_ctx + MI_PART - 1) / MI_PART;
    if (splits && !vec) return 1e30;
    std::vector<T> kc((size_t)kvh * max_ctx * d), vc((size_t)kvh * max_ctx * d);
    std::vector<float> k(kvh * d), v(kvh * d), q(n_head * d), out(n_head * d, NAN);
    std::vector<float> pacc((size_t)n_head * n_part * d, NAN), pml((size_t)n_head * n_part * 2, NAN);
    // RoPE angles per position (cos/sin rows of d/2); the kernels rotate K on write and q on load.
    std::uniform_real_distribution<float> ang(-3.14159f, 3.14159f);
    std::vector<float> rc((size_t)len * (d / 2)), rs((size_t)len * (d / 2));
    for (size_t i = 0; i < rc.size(); ++i) {
        const float a = ang(rng);
        rc[i] = std::cos(a);
        rs[i] = std::sin(a);
    }
    std::vector<float> k_raw((size_t)len * kvh * d);  // unrotated K per position, for the check
    unsigned pos = 0;
    // Fill positions 0..len-1 through the write kernel, one step at a time (as decode does).
    for (unsigned p = 0; p < len; ++p) {
        for (auto& x : k) x = nd(rng);
        for (auto& x : v) x = nd(rng);
        std::copy(k.begin(), k.end(), k_raw.begin() + (size_t)p * kvh * d);
        emu_launch(dim3{kvh}, dim3{MI_THREADS}, mi_kv_write<T>, (const float*)k.data(), (const float*)v.data(),
                   kc.data(), vc.data(), (const unsigned*)&pos, (const float*)&rc[(size_t)p * (d / 2)],
                   (const float*)&rs[(size_t)p * (d / 2)], d, max_ctx, kt);
        if (p + 1 < len) emu_launch(dim3{1}, dim3{1}, mi_pos_inc, &pos);
    }
    if (pos != len - 1) return 1e30;
    for (auto& x : q) x = nd(rng);
    const float scale = 1.0f / std::sqrt((float)d);
    const float* rcl = &rc[(size_t)(len - 1) * (d / 2)];
    const float* rsl = &rs[(size_t)(len - 1) * (d / 2)];
    if constexpr (sizeof(T) == 2) {
        if (vec) {
            if (kt || !vec_supported(n_head, kvh, d)) return 1e30;
            auto go = [&](auto launch) {
                launch(n_head, kvh, n_part, q.data(), kc.data(), vc.data(), &pos, rcl, rsl, pacc.data(), pml.data(),
                       max_ctx, scale);
            };
            if (d == 64)
                pf ? go(launch_vec<64, true>) : go(launch_vec<64, false>);
            else
                pf ? go(launch_vec<128, true>) : go(launch_vec<128, false>);
        }
    } else if (vec) {
        return 1e30;
    }
    if (!vec)
        emu_launch(dim3{kvh, n_part}, dim3{MI_THREADS}, mi_attn_part<T>, (const float*)q.data(),
                   (const T*)kc.data(), (const T*)vc.data(), (const unsigned*)&pos, rcl, rsl, pacc.data(),
                   pml.data(), n_head, kvh, d, max_ctx, kt, scale);
    // With d % 32 == 0 the combine also writes the q8 copy of `out` (E32), checked below.
    const bool q8 = d % 32 == 0;
    std::vector<signed char> oq(n_head * d, 99);
    std::vector<float> od(n_head * d / 32 + 1, NAN);
    emu_launch(dim3{n_head}, dim3{MI_THREADS}, mi_attn_combine, (const float*)pacc.data(), (const float*)pml.data(),
               (const unsigned*)&pos, out.data(), d, n_part, q8 ? oq.data() : (signed char*)nullptr,
               q8 ? od.data() : (float*)nullptr);
    if (q8 && !q8_matches(out.data(), oq.data(), od.data(), n_head * d)) return 1e30;
    double worst = 0;
    // RoPE of row x (length d) with the cos/sin rows c/s, in double.
    auto rope = [d](const float* x, const float* c, const float* s, unsigned dd) {
        const unsigned i = dd / 2;
        return (dd & 1u) ? (double)x[dd - 1] * s[i] + (double)x[dd] * c[i]
                         : (double)x[dd] * c[i] - (double)x[dd + 1] * s[i];
    };
    // The cache holds RoPE'd K (within the storage dtype's rounding) and V as given.
    const double store_tol = sizeof(T) == 2 ? 1e-3 : 1e-6;
    for (unsigned p = 0; p < len; ++p) {
        for (unsigned g = 0; g < kvh; ++g) {
            const float* kr = &k_raw[((size_t)p * kvh + g) * d];
            for (unsigned dd = 0; dd < d; ++dd) {
                const size_t ki = kt ? ((size_t)g * d + dd) * max_ctx + p : ((size_t)g * max_ctx + p) * d + dd;
                const double want = rope(kr, &rc[(size_t)p * (d / 2)], &rs[(size_t)p * (d / 2)], dd);
                if (!(std::fabs(cached(kc, ki) - want) <= store_tol * (1.0 + std::fabs(want)))) return 1e30;
            }
        }
    }
    std::vector<double> qr(q.size());
    for (unsigned h = 0; h < n_head; ++h)
        for (unsigned dd = 0; dd < d; ++dd)
            qr[h * d + dd] = rope(&q[h * d], &rc[(size_t)(len - 1) * (d / 2)], &rs[(size_t)(len - 1) * (d / 2)], dd);
    for (unsigned h = 0; h < n_head; ++h) {
        const unsigned g = h / (n_head / kvh);
        std::vector<double> s(len);
        double m = -1e300;
        for (unsigned p = 0; p < len; ++p) {
            double acc = 0;
            for (unsigned dd = 0; dd < d; ++dd) {
                const size_t ki = kt ? ((size_t)g * d + dd) * max_ctx + p : ((size_t)g * max_ctx + p) * d + dd;
                acc += qr[h * d + dd] * scale * cached(kc, ki);
            }
            s[p] = acc;
            m = std::max(m, acc);
        }
        double l = 0;
        for (auto& x : s) l += (x = std::exp(x - m));
        for (unsigned dd = 0; dd < d; ++dd) {
            double o = 0;
            for (unsigned p = 0; p < len; ++p) o += s[p] * cached(vc, ((size_t)g * max_ctx + p) * d + dd);
            o /= l;
            const double err = std::fabs(o - out[h * d + dd]) / (1.0 + std::fabs(o));
            if (!(err <= worst)) worst = std::isnan(err) ? 1e30 : std::max(worst, err);
        }
    }
    return worst;
}

// Candle's CUDA rmsnorm (candle-kernels 0.11 reduce.cu; 32 threads when n < 1024, else 1024):
// per-thread strided sums (fused multiply-add), a xor butterfly in each warp, then one over the
// warp partials. The E54 kernels must reproduce it bit for bit (s25), so that the device step's
// norms equal the ordinary decode path's.
static float candle_sumsq(const float* v, unsigned n) {
    const unsigned bs = n < 1024 ? 32 : 1024;
    std::vector<float> part(bs, 0.0f);
    for (unsigned t = 0; t < bs; ++t)
        for (unsigned c = t; c < n; c += bs) part[t] = std::fmaf(v[c], v[c], part[t]);
    auto bfly = [](float* a) {
        for (unsigned m = 16; m > 0; m >>= 1) {
            float b[32];
            for (unsigned l = 0; l < 32; ++l) b[l] = a[l] + a[l ^ m];
            std::copy(b, b + 32, a);
        }
    };
    for (unsigned w = 0; w < bs / 32; ++w) bfly(&part[(size_t)w * 32]);
    if (bs == 32) return part[0];
    float s[32];
    for (unsigned w = 0; w < 32; ++w) s[w] = part[(size_t)w * 32];
    bfly(s);
    return s[0];
}

// y must equal Candle's rmsnorm output exactly: scale * x * w with scale = rsqrt(sum / n + eps).
static bool candle_exact(const float* v, const float* w, const float* y, unsigned n, float eps) {
    const float sc = rsqrtf(candle_sumsq(v, n) / (float)n + eps);
    for (unsigned i = 0; i < n; ++i)
        if (y[i] != sc * v[i] * w[i]) return false;
    return true;
}

static double run_rmsnorm(unsigned rows, unsigned n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::vector<float> x((size_t)rows * n), w(n), y((size_t)rows * n, NAN);
    for (auto& v : x) v = nd(rng);
    for (auto& v : w) v = nd(rng);
    const float eps = 1e-5f;
    const bool q8 = n % 32 == 0;
    std::vector<signed char> yq((size_t)rows * n, 99);
    std::vector<float> yd((size_t)rows * n / 32 + 1, NAN);
    emu_launch(dim3{rows}, dim3{MI_NORM_THREADS}, mi_rmsnorm_f32, (const float*)x.data(), (const float*)w.data(),
               y.data(), n, eps, q8 ? yq.data() : (signed char*)nullptr, q8 ? yd.data() : (float*)nullptr);
    if (q8 && !q8_matches(y.data(), yq.data(), yd.data(), rows * n)) return 1e30;
    for (unsigned r = 0; r < rows; ++r)
        if (!candle_exact(&x[(size_t)r * n], w.data(), &y[(size_t)r * n], n, eps)) return 1e30;
    double worst = 0;
    for (unsigned r = 0; r < rows; ++r) {
        double ss = 0;
        for (unsigned i = 0; i < n; ++i) ss += (double)x[(size_t)r * n + i] * x[(size_t)r * n + i];
        const double sc = 1.0 / std::sqrt(ss / n + eps);
        for (unsigned i = 0; i < n; ++i) {
            const double want = x[(size_t)r * n + i] * sc * w[i];
            const double err = std::fabs(want - y[(size_t)r * n + i]) / (1.0 + std::fabs(want));
            if (!(err <= worst)) worst = std::isnan(err) ? 1e30 : std::max(worst, err);
        }
    }
    return worst;
}

static double run_add_rmsnorm(unsigned rows, unsigned n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::vector<float> x((size_t)rows * n), dx((size_t)rows * n), w(n), xo((size_t)rows * n, NAN),
        y((size_t)rows * n, NAN);
    for (auto& v : x) v = nd(rng);
    for (auto& v : dx) v = nd(rng);
    for (auto& v : w) v = nd(rng);
    const float eps = 1e-5f;
    const bool q8 = n % 32 == 0;
    std::vector<signed char> yq((size_t)rows * n, 99);
    std::vector<float> yd((size_t)rows * n / 32 + 1, NAN);
    emu_launch(dim3{rows}, dim3{MI_NORM_THREADS}, mi_add_rmsnorm_f32, (const float*)x.data(), (const float*)dx.data(),
               (const float*)w.data(), xo.data(), y.data(), n, eps, q8 ? yq.data() : (signed char*)nullptr,
               q8 ? yd.data() : (float*)nullptr);
    if (q8 && !q8_matches(y.data(), yq.data(), yd.data(), rows * n)) return 1e30;
    {
        std::vector<float> v(n);
        for (unsigned r = 0; r < rows; ++r) {
            for (unsigned i = 0; i < n; ++i) v[i] = x[(size_t)r * n + i] + dx[(size_t)r * n + i];
            if (!candle_exact(v.data(), w.data(), &y[(size_t)r * n], n, eps)) return 1e30;
        }
    }
    double worst = 0;
    for (unsigned r = 0; r < rows; ++r) {
        double ss = 0;
        for (unsigned i = 0; i < n; ++i) {
            const size_t j = (size_t)r * n + i;
            const float v = x[j] + dx[j];
            if (xo[j] != v) return 1e30;
            ss += (double)v * v;
        }
        const double sc = 1.0 / std::sqrt(ss / n + eps);
        for (unsigned i = 0; i < n; ++i) {
            const size_t j = (size_t)r * n + i;
            const double want = (double)(x[j] + dx[j]) * sc * w[i];
            const double err = std::fabs(want - y[j]) / (1.0 + std::fabs(want));
            if (!(err <= worst)) worst = std::isnan(err) ? 1e30 : std::max(worst, err);
        }
    }
    return worst;
}

static double run_silu_mul(unsigned n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 4.0f);
    std::vector<float> g(n), u(n), y(n, NAN);
    for (auto& v : g) v = nd(rng);
    for (auto& v : u) v = nd(rng);
    const bool q8 = n % 32 == 0;
    std::vector<signed char> yq(n, 99);
    std::vector<float> yd(n / 32 + 1, NAN);
    emu_launch(dim3{(n + MI_THREADS - 1) / MI_THREADS}, dim3{MI_THREADS}, mi_silu_mul_f32, (const float*)g.data(),
               (const float*)u.data(), y.data(), n, q8 ? yq.data() : (signed char*)nullptr,
               q8 ? yd.data() : (float*)nullptr);
    if (q8 && !q8_matches(y.data(), yq.data(), yd.data(), n)) return 1e30;
    double worst = 0;
    for (unsigned i = 0; i < n; ++i) {
        const double want = (double)g[i] / (1.0 + std::exp(-(double)g[i])) * u[i];
        const double err = std::fabs(want - y[i]) / (1.0 + std::fabs(want));
        if (!(err <= worst)) worst = std::isnan(err) ? 1e30 : std::max(worst, err);
    }
    return worst;
}

// Q8_0 GEMV (E32): random Q8_0 weights (Candle's 34-byte blocks) and a q8 input, through both
// layouts (in place, and repacked by mi_q8_0_repack), against a float64 dot product. Returns the
// worst error relative to sum |terms| of the row (the f32 accumulation order differs).
static double run_gemv(unsigned rows, unsigned k, unsigned block, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::uniform_real_distribution<float> sd(1e-4f, 0.05f);
    const unsigned nb = k / 32;
    std::vector<unsigned char> w((size_t)rows * nb * 34 + 64);  // + Candle-style tail padding
    for (size_t b = 0; b < (size_t)rows * nb; ++b) {
        const unsigned short h = mi_emu_f2h(sd(rng));
        w[b * 34] = h & 0xff;
        w[b * 34 + 1] = h >> 8;
        for (unsigned i = 0; i < 32; ++i) w[b * 34 + 2 + i] = (unsigned char)(signed char)qd(rng);
    }
    // 16-byte aligned input buffers, as cudarc allocations are.
    std::vector<int> xq_store(k / 4 + 4);
    signed char* xq = (signed char*)xq_store.data();
    std::vector<float> xd(nb);
    for (unsigned i = 0; i < k; ++i) xq[i] = (signed char)qd(rng);
    for (auto& v : xd) v = mi_emu_h2f(mi_emu_f2h(sd(rng)));
    std::vector<int> wq_store((size_t)rows * k / 4 + 4);
    signed char* wq = (signed char*)wq_store.data();
    std::vector<unsigned short> wd((size_t)rows * nb);
    const unsigned long long n_blocks = (unsigned long long)rows * nb;
    emu_launch(dim3{(unsigned)((n_blocks + MI_THREADS - 1) / MI_THREADS)}, dim3{MI_THREADS}, mi_q8_0_repack,
               (const unsigned char*)w.data(), wq, wd.data(), n_blocks);
    for (size_t b = 0; b < n_blocks; ++b) {
        if (wd[b] != (unsigned short)(w[b * 34] | (w[b * 34 + 1] << 8))) return 1e30;
        for (unsigned i = 0; i < 32; ++i)
            if (wq[b * 32 + i] != (signed char)w[b * 34 + 2 + i]) return 1e30;
    }
    std::vector<float> y0(rows, NAN), y1(rows, NAN);
    const unsigned grid = (rows + block / 32 - 1) / (block / 32);
    emu_launch(dim3{grid}, dim3{block}, mi_gemv_q8_0, (const unsigned char*)w.data(), (const signed char*)xq,
               (const float*)xd.data(), y0.data(), rows, k);
    emu_launch(dim3{grid}, dim3{block}, mi_gemv_q8r, (const signed char*)wq, (const unsigned short*)wd.data(),
               (const signed char*)xq, (const float*)xd.data(), y1.data(), rows, k);
    double worst = 0;
    for (unsigned r = 0; r < rows; ++r) {
        double want = 0, mag = 0;
        for (unsigned b = 0; b < nb; ++b) {
            const size_t blk = ((size_t)r * nb + b) * 34;
            const double dw = mi_emu_h2f((unsigned short)(w[blk] | (w[blk + 1] << 8)));
            long long si = 0;
            for (unsigned i = 0; i < 32; ++i) si += (long long)(signed char)w[blk + 2 + i] * xq[b * 32 + i];
            want += dw * xd[b] * (double)si;
            mag += std::fabs(dw * xd[b] * (double)si);
        }
        for (float got : {y0[r], y1[r]}) {
            const double err = std::fabs(got - want) / (1e-12 + mag);
            if (!(err <= worst)) worst = std::isnan(err) ? 1e30 : std::max(worst, err);
        }
    }
    return worst;
}

static double run_causal_softmax(unsigned n_rows, unsigned s, unsigned offset, unsigned block, unsigned seed) {
    const unsigned L = offset + s;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-8.0f, 8.0f);
    std::vector<float> att((size_t)n_rows * L), input;
    for (auto& x : att) x = dist(rng);
    input = att;
    const float scale = 0.173f;
    emu_launch(dim3{n_rows}, dim3{block}, mi_causal_softmax_f32, att.data(), n_rows, s, L, offset, scale);
    double worst = 0.0;
    for (unsigned r = 0; r < n_rows; ++r) {
        const unsigned end = offset + r % s + 1;
        double mx = -INFINITY;
        for (unsigned j = 0; j < end; ++j) mx = std::max(mx, (double)scale * input[(size_t)r * L + j]);
        double sum = 0.0;
        for (unsigned j = 0; j < end; ++j) sum += std::exp((double)scale * input[(size_t)r * L + j] - mx);
        for (unsigned j = 0; j < L; ++j) {
            const double want = j < end ? std::exp((double)scale * input[(size_t)r * L + j] - mx) / sum : 0.0;
            worst = std::max(worst, std::fabs((double)att[(size_t)r * L + j] - want));
        }
    }
    return worst;
}

int main() {
    struct Shape { unsigned n_head, kvh, d; const char* name; };
    const Shape shapes[] = {{15, 5, 64, "smollm2-360m"}, {32, 8, 64, "llama-3.2-1b"}, {4, 4, 128, "mha-d128"},
                           {16, 2, 48, "gqa8-d48"}, {16, 2, 256, "gqa8-d256"}, {14, 2, 100, "gqa7-d100"}};
    const unsigned lens[] = {1, 2, 63, 64, 65, 127, 255, 256, 257, 511, 700};
    int fails = 0, cases = 0;
    double worst_all = 0;
    for (auto sh : {std::array<unsigned, 3>{12, 4, 0}, {35, 7, 9}, {66, 33, 0}, {5, 5, 300}}) {
        for (unsigned block : {32u, 256u}) {
            const double e = run_causal_softmax(sh[0], sh[1], sh[2], block, sh[0] + block);
            ++cases;
            worst_all = std::max(worst_all, e);
            const bool ok = e <= 2e-6;
            if (!ok) ++fails;
            std::printf("causal_softmax rows %u s %u offset %u block %u: max abs err %.3g %s\n",
                        sh[0], sh[1], sh[2], block, e, ok ? "ok" : "FAIL");
        }
    }
    for (auto sh : shapes) {
        for (unsigned len : lens) {
            for (int kt = 0; kt < 2; ++kt) {
                for (int f16 = 0; f16 < 2; ++f16) {
                    const double e = f16 ? run_case<unsigned short>(sh.n_head, sh.kvh, sh.d, 769, len, kt, len * 7 + kt)
                                         : run_case<float>(sh.n_head, sh.kvh, sh.d, 769, len, kt, len * 7 + kt);
                    ++cases;
                    worst_all = std::max(worst_all, e);
                    const bool ok = e < 2e-5;
                    if (!ok) ++fails;
                    std::printf("%-13s len %4u k_transposed %d %s: max rel err %.3g %s\n", sh.name, len, kt,
                                f16 ? "f16" : "f32", e, ok ? "ok" : "FAIL");
                }
            }
        }
    }
    // E36 vectorized f16 kernel (row-major K only): the decode shapes above with head dim 64/128,
    // plus GQA groups of 8 at both head dims (the GM = 8 instantiations).
    const Shape vec_shapes[] = {{15, 5, 64, "smollm2-360m"}, {32, 8, 64, "llama-3.2-1b"}, {4, 4, 128, "mha-d128"},
                                {16, 2, 64, "gqa8-d64"},     {16, 2, 128, "gqa8-d128"},    {12, 3, 128, "gqa4-d128"}};
    for (auto sh : vec_shapes) {
        for (unsigned len : lens) {
            const double e = run_case<unsigned short>(sh.n_head, sh.kvh, sh.d, 769, len, 0, len * 7 + 3, true);
            ++cases;
            worst_all = std::max(worst_all, e);
            const bool ok = e < 2e-5;
            if (!ok) ++fails;
            std::printf("vec %-13s len %4u f16: max rel err %.3g %s\n", sh.name, len, e, ok ? "ok" : "FAIL");
        }
    }
    // E53: the vec kernel with fewer partitions than tiles (runs of tiles merged in-block by an
    // online softmax), including runs that end mid-tile, uneven last runs and partitions left
    // empty (13 tiles over 5 partitions: runs of 3, 3, 3, 3, 1; len 65 over 3: 1, 1, -).
    for (auto sh : vec_shapes) {
        for (unsigned len : {1u, 64u, 65u, 129u, 700u, 769u}) {
            for (unsigned splits : {1u, 2u, 3u, 5u}) {
                const double e =
                    run_case<unsigned short>(sh.n_head, sh.kvh, sh.d, 769, len, 0, len * 11 + splits, true, splits);
                ++cases;
                worst_all = std::max(worst_all, e);
                const bool ok = e < 2e-5;
                if (!ok) ++fails;
                std::printf("vec %-13s len %4u splits %u f16: max rel err %.3g %s\n", sh.name, len, splits, e,
                            ok ? "ok" : "FAIL");
            }
        }
    }
    // E55: the prefetching instantiations (all loads of a tile issued first), on the E36 grid and
    // on 3 partitions. Same values as the streaming kernel, so the same bound.
    for (auto sh : vec_shapes) {
        for (unsigned len : {1u, 64u, 65u, 129u, 700u, 769u}) {
            for (unsigned splits : {0u, 3u}) {
                const double e = run_case<unsigned short>(sh.n_head, sh.kvh, sh.d, 769, len, 0, len * 13 + splits,
                                                          true, splits, true);
                ++cases;
                worst_all = std::max(worst_all, e);
                const bool ok = e < 2e-5;
                if (!ok) ++fails;
                std::printf("vec-pf %-13s len %4u splits %u f16: max rel err %.3g %s\n", sh.name, len, splits, e,
                            ok ? "ok" : "FAIL");
            }
        }
    }
    for (unsigned n : {1u, 64u, 127u, 960u, 2048u, 3000u, 4096u, 8192u, 9001u, 10240u}) {
        for (unsigned rows : {1u, 3u}) {
            const double e = run_rmsnorm(rows, n, n + rows);
            ++cases;
            worst_all = std::max(worst_all, e);
            const bool ok = e < 2e-5;
            if (!ok) ++fails;
            std::printf("rmsnorm rows %u n %4u: max rel err %.3g %s\n", rows, n, e, ok ? "ok" : "FAIL");
            const double e2 = run_add_rmsnorm(rows, n, 3 * n + rows);
            ++cases;
            worst_all = std::max(worst_all, e2);
            const bool ok2 = e2 < 2e-5;
            if (!ok2) ++fails;
            std::printf("add_rmsnorm rows %u n %4u: max rel err %.3g %s\n", rows, n, e2, ok2 ? "ok" : "FAIL");
        }
    }
    for (unsigned n : {1u, 127u, 128u, 129u, 2560u, 8192u}) {
        const double e = run_silu_mul(n, n);
        ++cases;
        worst_all = std::max(worst_all, e);
        const bool ok = e < 2e-5;
        if (!ok) ++fails;
        std::printf("silu_mul n %4u: max rel err %.3g %s\n", n, e, ok ? "ok" : "FAIL");
    }
    // (rows, k): SmolLM2-360M and Llama-3.2-1B matrices (shortened rows), odd row counts, k = 32.
    const unsigned gemv_shapes[][2] = {{7, 960}, {5, 2560}, {3, 8192}, {9, 2048}, {1, 32}, {33, 64}, {6, 96}};
    for (auto gs : gemv_shapes) {
        for (unsigned block : {32u, 128u}) {
            const double e = run_gemv(gs[0], gs[1], block, gs[0] * 31 + gs[1] + block);
            ++cases;
            worst_all = std::max(worst_all, e);
            const bool ok = e < 2e-6;
            if (!ok) ++fails;
            std::printf("gemv_q8 rows %2u k %4u block %3u: max err / sum|terms| %.3g %s\n", gs[0], gs[1], block, e,
                        ok ? "ok" : "FAIL");
        }
    }
    std::printf("%d cases, %d failed, worst %.3g\n", cases, fails, worst_all);
    return fails ? 1 : 0;
}
