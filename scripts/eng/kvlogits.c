// E56 independent reference: replay MiniInfer's token sequences through llama.cpp with K/V cache
// types f32, f16 and q8_0 (flash attention on, as q8_0 V requires), and write the same per-step
// logit metrics as tests/quant_noise.rs::int8_kv_differential_study.
//
// Build (Homebrew llama.cpp):
//   cc -O2 -o kvlogits scripts/eng/kvlogits.c -I/opt/homebrew/include -L/opt/homebrew/lib -lllama -lggml -lggml-base -lm
// Run:
//   ./kvlogits MODEL.gguf OUT.jsonl ENGINE_LABEL NGL seq_a_1.txt seq_b_17.txt ...
// Each seq file: line 1 prompt ids, line 2 forced ids (space separated). The prompt is decoded
// in one batch (logits for its last position), then each forced token alone, exactly like the
// MiniInfer side. NGL 0 = CPU.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llama.h"

static int read_line_ids(FILE *f, llama_token *out, int cap) {
    char buf[1 << 16];
    if (!fgets(buf, sizeof buf, f)) return -1;
    int n = 0;
    char *p = buf;
    while (*p && n < cap) {
        while (*p == ' ') p++;
        if (*p == '\n' || !*p) break;
        out[n++] = (llama_token)strtol(p, &p, 10);
    }
    return n;
}

static void quiet(enum ggml_log_level level, const char *text, void *ud) {
    (void)ud;
    if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

typedef struct {
    const char *name;
    enum ggml_type t;
} arm_t;

static int run_arm(struct llama_model *model, arm_t arm, int ngl, const llama_token *p, int np,
                   const llama_token *forced, int nf, int nv, float *out /* (nf+1) x nv */) {
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)((np + nf + 64 + 255) / 256 * 256);
    cp.n_batch = cp.n_ctx;
    cp.n_ubatch = 512;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    cp.type_k = arm.t;
    cp.type_v = arm.t;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.offload_kqv = ngl != 0;
    cp.op_offload = ngl != 0;
    cp.no_perf = true;
    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    struct llama_batch b = llama_batch_init(np, 0, 1);
    for (int i = 0; i < np; i++) {
        b.token[i] = p[i];
        b.pos[i] = i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = i == np - 1;
    }
    b.n_tokens = np;
    if (llama_decode(ctx, b)) return 2;
    memcpy(out, llama_get_logits_ith(ctx, np - 1), sizeof(float) * nv);
    for (int s = 0; s < nf; s++) {
        b.token[0] = forced[s];
        b.pos[0] = np + s;
        b.n_seq_id[0] = 1;
        b.seq_id[0][0] = 0;
        b.logits[0] = 1;
        b.n_tokens = 1;
        if (llama_decode(ctx, b)) return 3;
        memcpy(out + (size_t)(s + 1) * nv, llama_get_logits_ith(ctx, 0), sizeof(float) * nv);
    }
    llama_batch_free(b);
    llama_free(ctx);
    return 0;
}

static double lse(const float *l, int n) {
    double m = -INFINITY, s = 0;
    for (int i = 0; i < n; i++) m = l[i] > m ? l[i] : m;
    for (int i = 0; i < n; i++) s += exp(l[i] - m);
    return m + log(s);
}

static int amax_i(const float *l, int n) {
    int b = 0;
    for (int i = 1; i < n; i++)
        if (l[i] > l[b]) b = i;
    return b;
}

static double margin(const float *l, int n) {
    double a = -INFINITY, c = -INFINITY;
    for (int i = 0; i < n; i++) {
        if (l[i] > a) {
            c = a;
            a = l[i];
        } else if (l[i] > c) c = l[i];
    }
    return a - c;
}

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s MODEL OUT.jsonl ENGINE NGL seq...\n", argv[0]);
        return 1;
    }
    const char *model_path = argv[1], *outp = argv[2], *engine = argv[3];
    int ngl = atoi(argv[4]);
    llama_log_set(quiet, NULL);
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    struct llama_model *model = llama_model_load_from_file(model_path, mp);
    if (!model) {
        fprintf(stderr, "load failed\n");
        return 1;
    }
    int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const char *mname = strrchr(model_path, '/') ? strrchr(model_path, '/') + 1 : model_path;
    FILE *out = fopen(outp, "a");
    arm_t arms[3] = {{"f32", GGML_TYPE_F32}, {"f16", GGML_TYPE_F16}, {"q8_0", GGML_TYPE_Q8_0}};
    static llama_token p[8192], forced[256];
    for (int a = 5; a < argc; a++) {
        FILE *f = fopen(argv[a], "r");
        if (!f) return 1;
        int np = read_line_ids(f, p, 8192), nf = read_line_ids(f, forced, 256);
        fclose(f);
        // seq_<prompt>_<n>.txt
        char pid[128] = {0};
        const char *base = strrchr(argv[a], '/') ? strrchr(argv[a], '/') + 1 : argv[a];
        const char *us = strrchr(base, '_');
        snprintf(pid, sizeof pid, "%.*s", (int)(us - base - 4), base + 4);
        int steps = nf + 1;
        float *lg[3];
        for (int k = 0; k < 3; k++) {
            lg[k] = malloc(sizeof(float) * (size_t)steps * nv);
            int rc = run_arm(model, arms[k], ngl, p, np, forced, nf, nv, lg[k]);
            if (rc) {
                fprintf(stderr, "%s %s: decode failed (%d)\n", argv[a], arms[k].name, rc);
                return 1;
            }
        }
        for (int k = 0; k < 3; k++) {
            for (int r = 0; r < 2; r++) {
                if (k == r) continue;
                double worst = 0;
                for (int s = 0; s < steps; s++) {
                    const float *g = lg[k] + (size_t)s * nv, *w = lg[r] + (size_t)s * nv;
                    double lg_ = lse(g, nv), lw = lse(w, nv), kl = 0, mx = 0, sum = 0;
                    for (int i = 0; i < nv; i++) {
                        double lpw = w[i] - lw, lpg = g[i] - lg_;
                        kl += exp(lpw) * (lpw - lpg);
                        double d = fabs((double)g[i] - w[i]);
                        mx = d > mx ? d : mx;
                        sum += d;
                    }
                    worst = mx > worst ? mx : worst;
                    fprintf(out,
                            "{\"engine\":\"%s\",\"model\":\"%s\",\"weights\":\"quantized\",\"prompt\":\"%s\","
                            "\"n\":%d,\"arm\":\"%s\",\"ref\":\"%s\",\"step\":%d,\"max_abs\":%.6f,"
                            "\"mean_abs\":%.6f,\"kl\":%.8f,\"top1\":%s,\"ref_margin\":%.4f}\n",
                            engine, mname, pid, np, arms[k].name, arms[r].name, s, mx, sum / nv,
                            kl > 0 ? kl : 0, amax_i(g, nv) == amax_i(w, nv) ? "true" : "false",
                            margin(w, nv));
                }
                fprintf(stderr, "%s n=%d %s vs %s: max |dlogit| %.3f\n", pid, np, arms[k].name,
                        arms[r].name, worst);
            }
        }
        for (int k = 0; k < 3; k++) free(lg[k]);
        fflush(out);
    }
    fclose(out);
    llama_model_free(model);
    return 0;
}
