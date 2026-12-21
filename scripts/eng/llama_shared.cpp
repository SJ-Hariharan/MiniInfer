// Native llama.cpp concurrent shared-prefix harness (Phase IV arm J): the strongest *engine-level*
// llama.cpp configuration for N requests that share a long prefix, written against the C API
// (llama.h), so that llama.cpp gets the same opportunity to share as KVCacheX:
//
//   * one unified KV buffer (kv_unified = true) of --cells cells, flash attention on, KV type
//     --kv-type (f16 | q8_0), all layers on the GPU;
//   * --share 1: the common prefix (--prefix-len tokens, the longest common prefix of the requests)
//     is prefilled ONCE into a holder sequence, then every request's sequence gets it with
//     llama_memory_seq_cp(holder -> seq, 0, P): in a unified KV the cells are shared, not copied
//     (the mechanism of examples/parallel/parallel.cpp's shared system prompt);
//     --share 0: every request prefills its whole prompt (the no-sharing control);
//   * continuous admission up to --np concurrent requests: a request is admitted when a slot is
//     free and its cells fit the budget (prefix counted once when shared); its own prompt tokens
//     are prefilled (chunks of --batch tokens, logits only for its last token), then it joins the
//     one-token-per-sequence decode batch; a finished request's cells are released with
//     llama_memory_seq_rm;
//   * greedy decoding (argmax over the logits), exactly `gen` tokens per request (EOS ignored), the
//     same work MiniInfer's `bench --scenario concurrent` does on the same token workload.
//
// Timing: t0 just before the first decode call of a round (model loaded, context created, one
// uncounted warm-up round by default). Per request: admission, first token and finish times from t0.
// Engine-level (no HTTP); compare with MiniInfer's engine-level concurrent bench, not with
// llama-server rows.
//
// Input: a text workload (written by shared_prefix.py `native`): line 1 "N P", then per request
// "id gen n_tokens tok0 tok1 ...". Output: one JSON object per round on stdout.
//
// Build: g++ -O2 -std=c++17 llama_shared.cpp -I$L/include -I$L/ggml/include -L$L/build/bin \
//          -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin -Wno-deprecated-declarations -o llama-shared
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

struct Req {
    long id;
    int gen;
    std::vector<llama_token> tokens;
};

struct Live {
    int req = -1;          // index into reqs, -1 = free slot
    int seq = 0;           // llama sequence id
    llama_pos pos = 0;     // next position
    int produced = 0;
    llama_token next = 0;  // token to feed in the next decode step
    double admitted_ms = 0, first_ms = -1, finished_ms = -1;
    std::vector<llama_token> out;
};

static double now_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

static llama_token argmax(const float* l, int n) {
    int b = 0;
    for (int i = 1; i < n; ++i)
        if (l[i] > l[b]) b = i;
    return b;
}

static void die(const char* m) {
    std::fprintf(stderr, "llama-shared: %s\n", m);
    std::exit(2);
}

int main(int argc, char** argv) {
    std::string model, workload, kv = "f16";
    int cells = 49152, np = 64, share = 1, batch = 2048, ubatch = 512, rounds = 1, warmup = 1;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto v = [&]() -> std::string {
            if (i + 1 >= argc) die(("missing value for " + a).c_str());
            return argv[++i];
        };
        if (a == "--model") model = v();
        else if (a == "--workload") workload = v();
        else if (a == "--kv-type") kv = v();
        else if (a == "--cells") cells = std::stoi(v());
        else if (a == "--np") np = std::stoi(v());
        else if (a == "--share") share = std::stoi(v());
        else if (a == "--batch") batch = std::stoi(v());
        else if (a == "--ubatch") ubatch = std::stoi(v());
        else if (a == "--rounds") rounds = std::stoi(v());
        else if (a == "--warmup") warmup = std::stoi(v());
        else die(("unknown argument " + a).c_str());
    }
    if (model.empty() || workload.empty()) die("--model and --workload are required");
    std::ifstream in(workload);
    size_t n_req = 0;
    int prefix = 0;
    if (!(in >> n_req >> prefix)) die("bad workload header");
    std::vector<Req> reqs(n_req);
    for (auto& r : reqs) {
        size_t n = 0;
        if (!(in >> r.id >> r.gen >> n)) die("bad workload line");
        r.tokens.resize(n);
        for (auto& t : r.tokens) in >> t;
        if ((int)n <= prefix || r.gen <= 0) die("each request needs a token after the prefix and gen > 0");
    }
    for (auto& r : reqs)
        if (!std::equal(r.tokens.begin(), r.tokens.begin() + prefix, reqs[0].tokens.begin()))
            die("--prefix-len tokens are not common to every request");
    if (!share) prefix = 0;

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model* m = llama_model_load_from_file(model.c_str(), mp);
    if (!m) die("model load failed");
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(m));
    np = std::min<int>(np, (int)n_req);
    auto cp = llama_context_default_params();
    cp.n_ctx = cells;
    cp.n_batch = batch;
    cp.n_ubatch = ubatch;
    cp.n_seq_max = np + 1;  // + the prefix holder
    cp.kv_unified = true;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.no_perf = true;
    if (kv == "f16") { cp.type_k = GGML_TYPE_F16; cp.type_v = GGML_TYPE_F16; }
    else if (kv == "q8_0") { cp.type_k = GGML_TYPE_Q8_0; cp.type_v = GGML_TYPE_Q8_0; }
    else die("--kv-type: f16 or q8_0");
    llama_context* ctx = llama_init_from_model(m, cp);
    if (!ctx) die("context creation failed (cells too many for the GPU?)");
    llama_memory_t mem = llama_get_memory(ctx);
    const int holder = np;
    llama_batch b = llama_batch_init(std::max(batch, np), 0, 1);

    auto add = [&](llama_token t, llama_pos p, int seq, bool logits) {
        b.token[b.n_tokens] = t;
        b.pos[b.n_tokens] = p;
        b.n_seq_id[b.n_tokens] = 1;
        b.seq_id[b.n_tokens][0] = seq;
        b.logits[b.n_tokens] = logits;
        return b.n_tokens++;
    };
    auto decode = [&]() {
        int rc = llama_decode(ctx, b);
        if (rc != 0) {
            std::fprintf(stderr, "llama-shared: llama_decode returned %d (batch %d tokens)\n", rc, b.n_tokens);
            std::exit(3);
        }
    };

    for (int round = 0; round < warmup + rounds; ++round) {
        llama_memory_clear(mem, true);
        std::vector<Live> slots(np);
        for (int i = 0; i < np; ++i) slots[i].seq = i;
        std::vector<Live> done;
        size_t next_req = 0;
        long used_cells = 0, peak_cells = 0, prompt_tokens_computed = 0;
        int max_active = 0;
        auto t0 = std::chrono::steady_clock::now();
        // Shared prefix: prefilled once into the holder (counted in the budget once).
        for (int s = 0; s < prefix; s += batch) {
            b.n_tokens = 0;
            for (int p = s; p < std::min(prefix, s + batch); ++p) add(reqs[0].tokens[p], p, holder, false);
            decode();
        }
        prompt_tokens_computed += prefix;
        used_cells = prefix;
        // Cells a request occupies: its own prompt positions plus gen - 1 decoded tokens (the last
        // sampled token is never fed back). Reserved at admission, released when it finishes.
        auto cells_of = [&](const Req& r) { return (long)r.tokens.size() - prefix + std::max(r.gen - 1, 0); };
        // Finish requests that have all their tokens and release their cells. Runs right after every
        // decode (and after admission, for gen == 1) so a freed slot is refilled at the next admission
        // and finished_ms does not include other requests' prefill (2026-12-21 review finding F1).
        auto finish = [&]() {
            int active = 0;
            for (auto& sl : slots) {
                if (sl.req < 0) continue;
                if (sl.produced >= reqs[sl.req].gen) {
                    sl.finished_ms = now_ms(t0);
                    llama_memory_seq_rm(mem, sl.seq, -1, -1);
                    used_cells -= cells_of(reqs[sl.req]);
                    done.push_back(sl);
                    sl.req = -1;
                } else {
                    ++active;
                }
            }
            return active;
        };
        while (done.size() < n_req) {
            finish();  // requests completed by the previous decode step
            // Admission: free slot and enough cells for the request's own positions.
            for (auto& sl : slots) {
                if (sl.req >= 0 || next_req >= n_req) continue;
                const Req& r = reqs[next_req];
                long need = cells_of(r);
                if (used_cells + need > cells) break;
                int ri = (int)next_req++;
                sl = Live{};
                sl.seq = (int)(&sl - &slots[0]);
                sl.req = ri;
                sl.admitted_ms = now_ms(t0);
                used_cells += need;
                if (prefix > 0) llama_memory_seq_cp(mem, holder, sl.seq, 0, prefix);
                // Own prompt tokens, chunked; logits for the last one only.
                const int n = (int)r.tokens.size();
                for (int s = prefix; s < n; s += batch) {
                    b.n_tokens = 0;
                    int idx = -1;
                    for (int p = s; p < std::min(n, s + batch); ++p) idx = add(r.tokens[p], p, sl.seq, p == n - 1);
                    decode();
                    if (s + batch >= n) {
                        sl.next = argmax(llama_get_logits_ith(ctx, idx), n_vocab);
                        sl.first_ms = now_ms(t0);
                        sl.out.push_back(sl.next);
                        sl.produced = 1;
                    }
                }
                prompt_tokens_computed += n - prefix;
                sl.pos = n;
            }
            peak_cells = std::max(peak_cells, used_cells);
            int active = finish();
            max_active = std::max(max_active, active);
            if (active == 0) {
                if (next_req >= n_req) break;
                if (std::none_of(slots.begin(), slots.end(), [](const Live& s) { return s.req >= 0; }) &&
                    used_cells + cells_of(reqs[next_req]) > cells)
                    die("a single request does not fit the cell budget");
                continue;
            }
            // One decode step: one token per active sequence.
            b.n_tokens = 0;
            std::vector<std::pair<Live*, int>> rows;
            for (auto& sl : slots)
                if (sl.req >= 0) rows.push_back({&sl, add(sl.next, sl.pos, sl.seq, true)});
            decode();
            for (auto& [sl, idx] : rows) {
                sl->pos += 1;
                sl->next = argmax(llama_get_logits_ith(ctx, idx), n_vocab);
                sl->out.push_back(sl->next);
                sl->produced += 1;
            }
        }
        llama_synchronize(ctx);
        const double wall = now_ms(t0);
        if (round < warmup) continue;
        std::sort(done.begin(), done.end(), [&](const Live& a, const Live& c) { return a.req < c.req; });
        long gen_total = 0;
        double makespan = 0;
        for (auto& d : done) {
            gen_total += (long)d.out.size();
            makespan = std::max(makespan, d.finished_ms);
        }
        std::printf("{\"engine\":\"llama-native\",\"share\":%d,\"kv_type\":\"%s\",\"cells\":%d,\"np\":%d,\"round\":%d,"
                    "\"prefix_len\":%d,\"wall_ms\":%.3f,\"makespan_ms\":%.3f,\"generated_tokens\":%ld,"
                    "\"prompt_tokens_computed\":%ld,\"peak_cells\":%ld,\"max_active\":%d,\"requests\":[",
                    share, kv.c_str(), cells, np, round - warmup, prefix, wall, makespan, gen_total,
                    prompt_tokens_computed, peak_cells, max_active);
        for (size_t i = 0; i < done.size(); ++i) {
            const auto& d = done[i];
            std::printf("%s{\"id\":%ld,\"prompt_tokens\":%zu,\"admitted_ms\":%.3f,\"first_token_ms\":%.3f,"
                        "\"finished_ms\":%.3f,\"generated\":%zu,\"tokens\":[",
                        i ? "," : "", reqs[d.req].id, reqs[d.req].tokens.size(), d.admitted_ms, d.first_ms,
                        d.finished_ms, d.out.size());
            for (size_t j = 0; j < d.out.size(); ++j) std::printf("%s%d", j ? "," : "", d.out[j]);
            std::printf("]}");
        }
        std::printf("]}\n");
        std::fflush(stdout);
    }
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(m);
    llama_backend_free();
    return 0;
}
