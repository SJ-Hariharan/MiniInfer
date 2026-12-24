// Does llama.cpp give a token the same bits however the tokens before it were processed?
//
//   probe --model M.gguf --text T.txt [--tokens 600] [--threads 4] [--ub 512] [--kv f16|q8_0|f32] [--unified 0|1]
//         [--repack 0|1] [--fa 0|1] [--only a,b] [--bench ROUNDS]
//
// The reference is a cold run: the whole text in one llama_decode call. Every scenario runs the same tokens another way, and
// the logits and the hidden state of each position are compared with the reference by hash. One JSON line per scenario.
// --unified 1 is what llama-server uses when -np is not given; 0 is its cache for -np 1, and the default of llama-bench and the
// library. --bench measures speed instead (llama-bench cannot switch the unified cache on).
//
// "paths" counts the attention nodes by the code path that ggml-cpu/ops.cpp selects at 06a0bf6 for their shapes. The rule is copied
// from that file (`use_split_kv_path`, `use_tiled`); it is a reading of the source, not a measurement.
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"  // llama_decode and llama_batch at 06a0bf6
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

struct Row { uint64_t logits, hidden; int top; };
typedef std::vector<Row> Rows;
typedef std::vector<llama_token> Tokens;

static std::map<std::string, std::string> opt = {{"tokens", "600"}, {"threads", "4"}, {"ub", "512"}, {"kv", "f16"},
    {"unified", "0"}, {"repack", "1"}, {"fa", "1"}, {"only", ""}, {"bench", "0"}, {"model", ""}, {"text", ""}};
static int num(const char *k) { return atoi(opt[k].c_str()); }
static int nv, ne;
static std::map<std::string, long> paths;

[[noreturn]] static void die(const std::string &m) { fprintf(stderr, "probe: %s\n", m.c_str()); exit(1); }

static uint64_t hash(const void *p, size_t n) {  // FNV-1a over 4-byte words
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i += 4) { uint32_t w; memcpy(&w, (const char *) p + i, 4); h = (h ^ w) * 1099511628211ull; }
    return h;
}

// Only looks: returning false for `ask` keeps the graph in one piece, so nothing is computed differently.
static bool see(ggml_tensor *t, bool ask, void *) {
    if (ask && t->op == GGML_OP_FLASH_ATTN_EXT) {
        const ggml_tensor *q = t->src[0], *k = t->src[1], *v = t->src[2];
        const bool kvf = (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16) && k->type == v->type;
        const bool split = !t->src[5] && q->ne[1] == 1 && q->ne[3] == 1 && kvf && k->ne[1] >= 512;
        std::string p = split ? (num("threads") > 1 ? "split" : "split-1-thread") : q->ne[1] >= 64 ? "tiled" : "row";
        paths[p + (t->src[5] ? "+kv_rows" : "")]++;
    }
    return !ask;
}

static void add(llama_batch &b, llama_token t, int pos, int seq) {
    int i = b.n_tokens++;
    b.token[i] = t; b.pos[i] = pos; b.n_seq_id[i] = 1; b.seq_id[i][0] = seq; b.logits[i] = 1;
}
static Row row(llama_context *c, int i) {
    const float *l = llama_get_logits_ith(c, i), *h = llama_get_embeddings_ith(c, i);
    int top = 0;
    for (int j = 1; j < nv; j++) if (l[j] > l[top]) top = j;
    return {hash(l, nv * 4), hash(h, ne * 4), top};
}
// Tokens [from, to) in calls of `chunk` tokens; appends their rows to `out`.
static void feed(llama_context *c, const Tokens &t, int from, int to, int chunk, int seq, Rows *out) {
    llama_batch b = llama_batch_init(chunk, 0, 1);
    for (int a = from; a < to; a += chunk) {
        const int e = std::min(a + chunk, to);
        b.n_tokens = 0;
        for (int i = a; i < e; i++) add(b, t[i], i, seq);
        if (llama_decode(c, b)) die("llama_decode failed");
        for (int i = 0; out && i < e - a; i++) out->push_back(row(c, i));
    }
    llama_batch_free(b);
}

static Rows ref;
static std::string only;
static bool want(const std::string &s) { return only.empty() || ("," + only + ",").find("," + s + ",") != std::string::npos; }
static void report(const std::string &name, int from, const Rows &g) {  // g[i] belongs to position from + i
    int dl = 0, dh = 0, top = 0, first = -1;
    for (size_t i = 0; i < g.size(); i++) {
        const Row &r = ref.at(from + i);
        const bool d = r.logits != g[i].logits;
        dl += d; dh += r.hidden != g[i].hidden; top += r.top != g[i].top;
        if (d && first < 0) first = from + (int) i;
    }
    printf("{\"scenario\":\"%s\",\"rows\":%zu,\"logits_differ\":%d,\"hidden_differ\":%d,\"first\":%d,\"top1_changed\":%d,\"paths\":{",
           name.c_str(), g.size(), dl, dh, first, top);
    const char *sep = "";
    for (auto &p : paths) { printf("%s\"%s\":%ld", sep, p.first.c_str(), p.second); sep = ","; }
    printf("},\"ub\":%d,\"threads\":%d,\"kv\":\"%s\",\"unified\":%d,\"repack\":%d,\"fa\":%d,\"tokens\":%d}\n", num("ub"), num("threads"),
           opt["kv"].c_str(), num("unified"), num("repack"), num("fa"), num("tokens"));
    fflush(stdout);
    paths.clear();
}

int main(int ac, char **av) {
    for (int i = 1; i + 1 < ac; i += 2) {
        std::string k = av[i];
        if (k.rfind("--", 0) || !opt.count(k.substr(2))) die("unknown option " + k);
        opt[k.substr(2)] = av[i + 1];
    }
    if (ac % 2 == 0 || opt["model"].empty() || opt["text"].empty()) die("needs --model and --text; every option takes a value");
    only = opt["only"];
    const int n = num("tokens"), unified = num("unified"), rounds = num("bench");
    llama_log_set([](ggml_log_level l, const char *s, void *) { if (l == GGML_LOG_LEVEL_ERROR) fputs(s, stderr); }, nullptr);
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = num("repack");
    ggml_backend_dev_t none[] = {nullptr};
    mp.devices = none;
    llama_model *m = llama_model_load_from_file(opt["model"].c_str(), mp);
    if (!m) die("cannot load the model");
    const llama_vocab *vocab = llama_model_get_vocab(m);
    nv = llama_vocab_n_tokens(vocab); ne = llama_model_n_embd(m);
    std::ifstream f(opt["text"]);
    std::stringstream ss; ss << f.rdbuf();
    const std::string s = ss.str();
    Tokens t(s.size() + 8);
    const int got = llama_tokenize(vocab, s.data(), s.size(), t.data(), t.size(), true, false);
    if (got < n + 40) die("the text has too few tokens");
    if (n < 220) die("--tokens must be at least 220");

    auto cp = llama_context_default_params();
    cp.n_seq_max = unified ? 4 : 1;
    cp.n_ctx = unified ? 4 * (n + 64) : n + 64;
    cp.n_batch = std::max(n, 512);
    cp.n_ubatch = num("ub");
    cp.n_threads = cp.n_threads_batch = num("threads");
    cp.kv_unified = unified;
    cp.type_k = cp.type_v = opt["kv"] == "f16" ? GGML_TYPE_F16 : opt["kv"] == "f32" ? GGML_TYPE_F32 : opt["kv"] == "q8_0" ? GGML_TYPE_Q8_0 : GGML_TYPE_COUNT;
    if (cp.type_k == GGML_TYPE_COUNT) die("--kv is f16, f32 or q8_0");
    cp.flash_attn_type = num("fa") ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (!rounds) { cp.embeddings = true; cp.pooling_type = LLAMA_POOLING_TYPE_NONE; cp.cb_eval = see; }
    llama_context *c = llama_init_from_model(m, cp);
    if (!c) die("cannot create the context");
    llama_memory_t mem = llama_get_memory(c);

    if (rounds) {  // prefill of n tokens (only the last one has logits), then 32 tokens one at a time
        auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        for (int r = -1; r < rounds; r++) {  // round -1 warms up
            llama_memory_clear(mem, true);
            llama_batch b = llama_batch_init(n, 0, 1);
            for (int i = 0; i < n; i++) { add(b, t[i], i, 0); b.logits[i] = i == n - 1; }
            const double a = now();
            if (llama_decode(c, b)) die("llama_decode failed");
            llama_synchronize(c);
            const double p = now();
            for (int i = n; i < n + 32; i++) { b.n_tokens = 0; add(b, t[i], i, 0); if (llama_decode(c, b)) die("llama_decode failed"); llama_synchronize(c); }
            const double d = now();
            llama_batch_free(b);
            if (r >= 0) printf("{\"bench\":%d,\"prefill\":%.2f,\"decode\":%.2f,\"ub\":%d,\"threads\":%d,\"kv\":\"%s\",\"unified\":%d,\"repack\":%d,\"fa\":%d,\"tokens\":%d}\n",
                               r, n / (p - a), 32 / (d - p), num("ub"), num("threads"), opt["kv"].c_str(), unified, num("repack"), num("fa"), n);
        }
        return 0;
    }

    auto clear = [&] { llama_memory_clear(mem, true); };
    const int cut = n * 6 / 10;
    feed(c, t, 0, n, n, 0, &ref);
    paths.clear();
    {   Rows g; clear(); feed(c, t, 0, n, n, 0, &g); report("cold again", 0, g);
        for (int i = 0; i < n; i++) if (g[i].logits != ref[i].logits) die("two cold runs differ, so nothing below would mean anything"); }
    if (want("hit")) {        // a cached prefix, then the rest: the cache is cut back to the prefix, as llama-server does
        Rows g; clear(); feed(c, t, 0, n, n, 0, nullptr); llama_memory_seq_rm(mem, 0, cut, -1); paths.clear();
        feed(c, t, cut, n, n, 0, &g); report("hit", cut, g); }
    if (want("odd hit")) {    // "hit" cuts at n * 6 / 10, a multiple of 60 for our lengths: with -ub 60 its micro-batches are those of the cold run. Here they are not.
        Rows g; clear(); feed(c, t, 0, n, n, 0, nullptr); llama_memory_seq_rm(mem, 0, cut + 7, -1); paths.clear();
        feed(c, t, cut + 7, n, n, 0, &g); report("odd hit", cut + 7, g); }
    if (want("odd rest")) {   // 19 new tokens: rows are left over for kernels that take 2 or 4 at once
        Rows g; clear(); feed(c, t, 0, n, n, 0, nullptr); paths.clear();
        for (int a = n - 19; a >= n - 190; a -= 19) { Rows w; llama_memory_seq_rm(mem, 0, a, -1); feed(c, t, a, a + 19, 19, 0, &w); g.insert(g.begin(), w.begin(), w.end()); }
        report("odd rest", n - 190, g); }
    if (want("short rest")) { // a cached prefix and 20 new tokens: tried for the 10 prompts that end 0, 20, 40 ... tokens before the end
        Rows g; clear(); feed(c, t, 0, n, n, 0, nullptr); paths.clear();
        for (int a = n - 20; a >= n - 200; a -= 20) { Rows w; llama_memory_seq_rm(mem, 0, a, -1); feed(c, t, a, a + 20, 20, 0, &w); g.insert(g.begin(), w.begin(), w.end()); }
        report("short rest", n - 200, g); }
    if (want("full hit")) {   // the whole prompt is cached, so only its last token runs again: tried for a prompt ending at every position
        Rows g(n - 1); clear(); feed(c, t, 0, n, n, 0, nullptr); paths.clear();
        for (int p = n - 1; p > 0; p--) { Rows one; llama_memory_seq_rm(mem, 0, p, -1); feed(c, t, p, p + 1, 1, 0, &one); g[p - 1] = one[0]; }
        report("full hit", 1, g); }
    if (want("turn")) {       // a second turn: prompt, 64 generated tokens, new text, all over the first turn's cache
        Rows g; clear(); feed(c, t, 0, cut, n, 0, nullptr); paths.clear();
        feed(c, t, cut, cut + 64, 1, 0, &g); feed(c, t, cut + 64, n, n, 0, &g); report("turn", cut, g); }
    for (int chunk : {1, 7, 64}) if (want("chunk " + std::to_string(chunk))) {
        Rows g; clear(); feed(c, t, 0, n, chunk, 0, &g); report("chunk " + std::to_string(chunk), 0, g); }
    if (unified && want("freed cells")) {  // the end of the text lands in cells before its start, which another sequence has left
        Rows g; clear(); feed(c, t, 0, n - cut + 8, n, 1, nullptr); feed(c, t, 0, cut, n, 0, nullptr); llama_memory_seq_rm(mem, 1, -1, -1); paths.clear();
        feed(c, t, cut, n, n, 0, &g); report("freed cells", cut, g);
        g.clear(); clear(); feed(c, t, 0, n - cut + 8, n, 1, nullptr); feed(c, t, 0, cut, n, 0, nullptr); llama_memory_seq_rm(mem, 1, -1, -1); paths.clear();
        feed(c, t, cut, n, 1, 0, &g); report("freed cells, chunk 1", cut, g); }
    if (unified && want("copy")) {         // the prefix is shared with a second sequence
        Rows g; clear(); feed(c, t, 0, n, n, 0, nullptr); llama_memory_seq_cp(mem, 0, 1, 0, cut); paths.clear();
        feed(c, t, cut, n, n, 1, &g); report("copy", cut, g); }
    if (unified && want("batch 3")) {      // three sequences decode one token each, together
        Rows g; clear(); const int from = n - 32;
        feed(c, t, 0, from, n, 0, nullptr);
        for (int q = 1; q < 3; q++) feed(c, t, 0, from - 37 * q, n, q, nullptr);
        paths.clear();
        llama_batch b = llama_batch_init(3, 0, 1);
        for (int i = 0; i < 32; i++) {
            b.n_tokens = 0;
            for (int q = 0; q < 3; q++) add(b, t[from - 37 * q + i], from - 37 * q + i, q);
            if (llama_decode(c, b)) die("llama_decode failed");
            g.push_back(row(c, 0));
        }
        llama_batch_free(b); report("batch 3", from, g); }
    llama_free(c);
    llama_model_free(m);
}
