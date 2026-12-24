// Bit-level path invariance of llama.cpp: chunk size, sequence copy (prefix share), batching.
// Compares the sequence-state bytes (cell metadata + K/V), the output embeddings (hidden state after
// the output norm) and the logits with a cold run in chunks of 64.
// p <model.gguf> <text> <ngl> <n_tokens>. Build: clang++ -std=c++17 -O2 this.cpp -lllama -lggml -lggml-base
#include "llama.h"
#include "ggml-backend.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
typedef std::vector<std::vector<float>> Rows;
static int nv, ne;
static Rows emb;  // embeddings of the rows of the last feed/batched decode
static void add(llama_batch &b, llama_token t, int pos, int seq) {
  int i = b.n_tokens++; b.token[i] = t; b.pos[i] = pos; b.n_seq_id[i] = 1; b.seq_id[i][0] = seq; b.logits[i] = 1;
}
static void feed(llama_context *c, const std::vector<llama_token> &t, int from, int chunk, int seq, Rows *out) {
  llama_batch b = llama_batch_init(chunk, 0, 1); emb.clear();
  for (int a = from; a < (int)t.size(); a += chunk) {
    b.n_tokens = 0; int e = std::min<int>(a + chunk, t.size());
    for (int i = a; i < e; i++) add(b, t[i], i, seq);
    if (llama_decode(c, b)) { puts("decode failed"); exit(1); }
    if (out) for (int i = 0; i < e - a; i++) { float *l = llama_get_logits_ith(c, i); out->emplace_back(l, l + nv); float *x = llama_get_embeddings_ith(c, i); emb.emplace_back(x, x + ne); }
  }
  llama_batch_free(b);
}
struct Ref { Rows logits, emb; std::vector<uint8_t> kv; };
static std::vector<uint8_t> state(llama_context *c, int seq) {
  std::vector<uint8_t> v(llama_state_seq_get_size(c, seq)); v.resize(llama_state_seq_get_data(c, v.data(), v.size(), seq)); return v;
}
static int diff(const Rows &r, const Rows &g, int w) {
  int n = 0; for (size_t i = 0; i < g.size(); i++) n += memcmp(r[r.size() - g.size() + i].data(), g[i].data(), w * 4) != 0; return n;
}
static void report(const std::string &n, const Ref &r, const Rows &lg, const std::vector<uint8_t> &kv) {
  int l = diff(r.logits, lg, nv), e = diff(r.emb, emb, ne), flips = 0; float mx = 0; size_t kb = 0, last = 0;
  if (kv.size() == r.kv.size()) for (size_t i = 0; i < kv.size(); i++) { if (kv[i] != r.kv[i]) { kb++; last = i; } } else kb = -1;
  for (size_t i = 0; i < lg.size(); i++) {
    const auto &x = r.logits[r.logits.size() - lg.size() + i], &y = lg[i]; int ax = 0, ay = 0;
    for (int j = 0; j < nv; j++) { mx = std::max(mx, std::fabs(x[j] - y[j])); if (x[j] > x[ax]) ax = j; if (y[j] > y[ay]) ay = j; }
    flips += ax != ay;
  }
  printf("  %s %-26s state bytes %zd/%zu (last at %zu)  hidden %d/%zu  logits %d/%zu  max|d| %.2e top-1 flips %d\n",
         kb || l || e ? "DIFFER" : "EXACT ", n.c_str(), (ssize_t)kb, r.kv.size(), last, e, emb.size(), l, lg.size(), mx, flips);
}
int main(int ac, char **av) {
  int ngl = atoi(av[3]), n = atoi(av[4]);
  llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
  ggml_backend_load_all(); llama_backend_init();
  auto mp = llama_model_default_params(); mp.n_gpu_layers = ngl;
  // Optional: PROBE_FA=0 (no flash attention), PROBE_REPACK=0, PROBE_UB=<ubatch>, PROBE_THREADS=<n>.
  auto opt = [](const char *k, int d) { const char *v = getenv(k); return v ? atoi(v) : d; };
  const int fa = opt("PROBE_FA", 1), repack = opt("PROBE_REPACK", 1), ub = opt("PROBE_UB", 0);
  mp.use_extra_bufts = repack;
  ggml_backend_dev_t none[] = {nullptr}; if (ngl == 0) mp.devices = none;  // -ngl 0 alone still lets ops run on the GPU
  llama_model *m = llama_model_load_from_file(av[1], mp); if (!m) return puts("load"), 1;
  const llama_vocab *v = llama_model_get_vocab(m); nv = llama_vocab_n_tokens(v); ne = llama_model_n_embd(m);
  std::ifstream f(av[2]); std::stringstream ss; ss << f.rdbuf(); std::string s = ss.str();
  std::vector<llama_token> t(s.size()); t.resize(llama_tokenize(v, s.data(), s.size(), t.data(), t.size(), true, false)); t.resize(n);
  for (ggml_type kv : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
    auto cp = llama_context_default_params();
    cp.n_ctx = 4 * (n + 64); cp.n_batch = n > 512 ? n : 512; cp.n_ubatch = 512; cp.n_seq_max = 4; cp.n_threads = cp.n_threads_batch = opt("PROBE_THREADS", 4);
    cp.kv_unified = true; cp.embeddings = true; cp.pooling_type = LLAMA_POOLING_TYPE_NONE; cp.type_k = cp.type_v = kv; cp.flash_attn_type = fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED; if (ub) cp.n_ubatch = ub;
    printf("llama.cpp ngl=%d kv=%s\n", ngl, ggml_type_name(kv)); Ref ref;
    for (int ch : {64, n, 100, 7, 1}) {
      llama_context *c = llama_init_from_model(m, cp); if (!c) return puts("ctx"), 1; Rows g;
      feed(c, t, 0, ch, 0, &g); if (ref.logits.empty()) ref = {g, emb, state(c, 0)};
      report("cold, chunk " + std::to_string(ch), ref, g, state(c, 0));
      if (ch == 64) {  // same path again (determinism), then prefix share of 60% and batched decode
        llama_memory_t mem = llama_get_memory(c); llama_memory_clear(mem, true); Rows h; feed(c, t, 0, 64, 0, &h); report("cold again, chunk 64", ref, h, state(c, 0));
        int cut = n * 6 / 10; llama_memory_seq_cp(mem, 0, 1, 0, cut); Rows k; feed(c, t, cut, 64, 1, &k); report("shared prefix, chunk 64", ref, k, state(c, 1));
        llama_memory_clear(mem, true);
        std::vector<llama_token> st[3] = {t, {t.begin() + 40, t.end() - 60}, {t.begin() + 90, t.end() - 9}};
        for (int q = 0; q < 3; q++) feed(c, {st[q].begin(), st[q].end() - 8}, 0, 64, q, nullptr);
        Rows bd; emb.clear(); llama_batch b = llama_batch_init(3, 0, 1);
        for (int i = 8; i >= 1; i--) { b.n_tokens = 0; for (int q = 0; q < 3; q++) add(b, st[q][st[q].size() - i], st[q].size() - i, q);
          if (llama_decode(c, b)) return puts("bd"), 1; float *l = llama_get_logits_ith(c, 0); bd.emplace_back(l, l + nv); float *x = llama_get_embeddings_ith(c, 0); emb.emplace_back(x, x + ne); }
        report("batched decode, batch 3", ref, bd, state(c, 0)); llama_batch_free(b);
      }
      llama_free(c);
    }
  }
  llama_model_free(m);
}
