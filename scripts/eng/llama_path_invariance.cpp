// Bit-level path invariance of llama.cpp logits: chunk size, sequence copy (prefix share), batching.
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
static int nv;
static void add(llama_batch &b, llama_token t, int pos, int seq) {
  int i = b.n_tokens++; b.token[i] = t; b.pos[i] = pos; b.n_seq_id[i] = 1; b.seq_id[i][0] = seq; b.logits[i] = 1;
}
static void feed(llama_context *c, const std::vector<llama_token> &t, int from, int chunk, int seq, Rows *out) {
  llama_batch b = llama_batch_init(chunk, 0, 1);
  for (int a = from; a < (int)t.size(); a += chunk) {
    b.n_tokens = 0; int e = std::min<int>(a + chunk, t.size());
    for (int i = a; i < e; i++) add(b, t[i], i, seq);
    if (llama_decode(c, b)) { puts("decode failed"); exit(1); }
    if (out) for (int i = 0; i < e - a; i++) { float *l = llama_get_logits_ith(c, i); out->emplace_back(l, l + nv); }
  }
  llama_batch_free(b);
}
static void report(const char *n, const Rows &ref, const Rows &got) {
  size_t off = ref.size() - got.size(); int rows = 0, flips = 0; float mx = 0;
  for (size_t i = 0; i < got.size(); i++) {
    const auto &x = ref[off + i], &y = got[i]; int ax = 0, ay = 0;
    rows += memcmp(x.data(), y.data(), nv * 4) != 0;
    for (int j = 0; j < nv; j++) { mx = std::max(mx, std::fabs(x[j] - y[j])); if (x[j] > x[ax]) ax = j; if (y[j] > y[ay]) ay = j; }
    flips += ax != ay;
  }
  printf("  %s %-26s rows differing %4d/%-4zu max|d| %.3e top-1 flips %d\n", rows ? "DIFFER" : "EXACT ", n, rows, got.size(), mx, flips);
}
int main(int ac, char **av) {
  int ngl = atoi(av[3]), n = atoi(av[4]);
  llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
  ggml_backend_load_all(); llama_backend_init();
  auto mp = llama_model_default_params(); mp.n_gpu_layers = ngl;
  llama_model *m = llama_model_load_from_file(av[1], mp); if (!m) return puts("load"), 1;
  const llama_vocab *v = llama_model_get_vocab(m); nv = llama_vocab_n_tokens(v);
  std::ifstream f(av[2]); std::stringstream ss; ss << f.rdbuf(); std::string s = ss.str();
  std::vector<llama_token> t(s.size()); t.resize(llama_tokenize(v, s.data(), s.size(), t.data(), t.size(), true, false)); t.resize(n);
  for (ggml_type kv : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
    auto cp = llama_context_default_params();
    cp.n_ctx = 4 * (n + 64); cp.n_batch = cp.n_ubatch = 512; cp.n_seq_max = 4; cp.n_threads = cp.n_threads_batch = 4;
    cp.kv_unified = true; cp.type_k = cp.type_v = kv; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    printf("llama.cpp ngl=%d kv=%s\n", ngl, ggml_type_name(kv)); Rows ref;
    for (int ch : {64, n, 100, 7, 1}) {
      llama_context *c = llama_init_from_model(m, cp); if (!c) return puts("ctx"), 1; Rows g;
      feed(c, t, 0, ch, 0, &g); if (ref.empty()) ref = g;
      report(("cold, chunk " + std::to_string(ch)).c_str(), ref, g);
      if (ch == 64) {  // same path again (determinism), then prefix share of 60% and batched decode
        llama_memory_t mem = llama_get_memory(c); llama_memory_clear(mem, true); Rows h; feed(c, t, 0, 64, 0, &h); report("cold again, chunk 64", ref, h);
        int cut = n * 6 / 10; llama_memory_seq_cp(mem, 0, 1, 0, cut); Rows k; feed(c, t, cut, 64, 1, &k); report("shared prefix, chunk 64", ref, k);
        llama_memory_clear(mem, true);
        std::vector<llama_token> st[3] = {t, {t.begin() + 40, t.end() - 60}, {t.begin() + 90, t.end() - 9}};
        for (int q = 0; q < 3; q++) feed(c, {st[q].begin(), st[q].end() - 8}, 0, 64, q, nullptr);
        Rows bd; llama_batch b = llama_batch_init(3, 0, 1);
        for (int i = 8; i >= 1; i--) { b.n_tokens = 0; for (int q = 0; q < 3; q++) add(b, st[q][st[q].size() - i], st[q].size() - i, q);
          if (llama_decode(c, b)) return puts("bd"), 1; float *l = llama_get_logits_ith(c, 0); bd.emplace_back(l, l + nv); }
        report("batched decode, batch 3", ref, bd); llama_batch_free(b);
      }
      llama_free(c);
    }
  }
  llama_model_free(m);
}
