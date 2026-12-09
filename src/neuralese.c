/* neuralese.c — v1: two agents, text vs latent handoff, on GSM8K.
 *
 *   Agent A (planner) reads the problem and reasons.
 *   Agent B (solver)  reads the problem + A's message and answers.
 *
 *   modes:
 *     single : B alone, no message                       (baseline)
 *     text   : A writes text, B reads it as tokens       (classic multi-agent)
 *     latent : A "thinks" N steps in hidden-state space, B receives those
 *              N vectors as input embeddings — never decoded to text (neuralese)
 *
 * Built against llama.cpp 279ba5e94 (extended batch API: llama_batch_ext / llama_process).
 * One GPU, batch size 1. v2 adds B=64 batching and a shared-memory ring between GPUs.
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include "neuralese_msg.h"

/* ------------------------------------------------------------------ utils */

static void die(const char * fmt, ...) {
    va_list ap; va_start(ap, fmt);
    fprintf(stderr, "error: "); vfprintf(stderr, fmt, ap); fprintf(stderr, "\n");
    va_end(ap); exit(1);
}

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static void * xmalloc(size_t n) { void * p = malloc(n); if (!p) die("out of memory"); return p; }

/* growable string */
typedef struct { char * s; size_t len, cap; } str_t;

static void str_reserve(str_t * b, size_t need) {
    if (b->len + need + 1 <= b->cap) return;
    size_t cap = b->cap ? b->cap : 256;
    while (cap < b->len + need + 1) cap *= 2;
    b->s = realloc(b->s, cap); if (!b->s) die("out of memory");
    b->cap = cap;
}
static void str_append(str_t * b, const char * p, size_t n) {
    str_reserve(b, n); memcpy(b->s + b->len, p, n); b->len += n; b->s[b->len] = 0;
}
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wformat-truncation"   /* the 1-byte probe is a deliberate size query */
static void str_appendf(str_t * b, const char * fmt, ...) {
    va_list ap, ap2; va_start(ap, fmt); va_copy(ap2, ap);
    char probe[1];
    int n = vsnprintf(probe, sizeof probe, fmt, ap); va_end(ap);
    str_reserve(b, (size_t) n); vsnprintf(b->s + b->len, (size_t) n + 1, fmt, ap2); va_end(ap2);
    b->len += (size_t) n;
}
#pragma GCC diagnostic pop
static void str_clear(str_t * b) { b->len = 0; if (b->s) b->s[0] = 0; }

/* ------------------------------------------------------------ JSONL input */

static void utf8_put(str_t * b, uint32_t cp) {
    char t[4]; size_t n;
    if (cp < 0x80)        { t[0] = (char) cp; n = 1; }
    else if (cp < 0x800)  { t[0] = (char)(0xC0 | (cp >> 6));  t[1] = (char)(0x80 | (cp & 0x3F)); n = 2; }
    else if (cp < 0x10000){ t[0] = (char)(0xE0 | (cp >> 12)); t[1] = (char)(0x80 | ((cp >> 6) & 0x3F)); t[2] = (char)(0x80 | (cp & 0x3F)); n = 3; }
    else                  { t[0] = (char)(0xF0 | (cp >> 18)); t[1] = (char)(0x80 | ((cp >> 12) & 0x3F)); t[2] = (char)(0x80 | ((cp >> 6) & 0x3F)); t[3] = (char)(0x80 | (cp & 0x3F)); n = 4; }
    str_append(b, t, n);
}

static uint32_t hex4(const char * p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        char c = p[i]; v <<= 4;
        if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
        else return 0xFFFFFFFF;
    }
    return v;
}

/* extract the string value of "key" from one flat JSON object line */
static bool json_get_string(const char * line, const char * key, str_t * out) {
    char pat[64]; snprintf(pat, sizeof pat, "\"%s\"", key);
    const char * p = strstr(line, pat);
    if (!p) return false;
    p += strlen(pat);
    while (isspace((unsigned char) *p)) p++;
    if (*p++ != ':') return false;
    while (isspace((unsigned char) *p)) p++;
    if (*p++ != '"') return false;
    str_clear(out);
    while (*p && *p != '"') {
        if (*p != '\\') { str_append(out, p, 1); p++; continue; }
        p++;
        switch (*p) {
            case 'n': str_append(out, "\n", 1); break;
            case 't': str_append(out, "\t", 1); break;
            case 'r': break;
            case 'b': case 'f': break;
            case '"': str_append(out, "\"", 1); break;
            case '\\': str_append(out, "\\", 1); break;
            case '/': str_append(out, "/", 1); break;
            case 'u': {
                uint32_t cp = hex4(p + 1);
                if (cp == 0xFFFFFFFF) return false;
                p += 4;
                if (cp >= 0xD800 && cp <= 0xDBFF && p[1] == '\\' && p[2] == 'u') {
                    uint32_t lo = hex4(p + 3);
                    if (lo >= 0xDC00 && lo <= 0xDFFF) { cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00); p += 6; }
                }
                utf8_put(out, cp);
                break;
            }
            default: return false;
        }
        p++;
    }
    return *p == '"';
}

typedef struct { char * question; char * answer; double gold; } problem_t;

/* parse a number starting at p (allows -, commas, one decimal point); returns end or NULL */
static const char * parse_number(const char * p, double * out) {
    char buf[64]; size_t n = 0; bool dot = false, digit = false;
    if (*p == '-') { buf[n++] = '-'; p++; }
    while (*p && n < sizeof buf - 1) {
        if (isdigit((unsigned char) *p)) { buf[n++] = *p; digit = true; }
        else if (*p == ',' && digit && isdigit((unsigned char) p[1])) { /* thousands separator */ }
        else if (*p == '.' && !dot && digit && isdigit((unsigned char) p[1])) { buf[n++] = '.'; dot = true; }
        else break;
        p++;
    }
    if (!digit) return NULL;
    buf[n] = 0; *out = strtod(buf, NULL);
    return p;
}

static int load_gsm8k(const char * path, int offset, int count, problem_t ** out) {
    FILE * f = fopen(path, "r");
    if (!f) die("cannot open data file %s", path);
    problem_t * v = xmalloc(sizeof(problem_t) * (size_t) count);
    int n = 0, line_no = 0;
    char * line = NULL; size_t cap = 0;
    str_t q = {0}, a = {0};
    while (n < count && getline(&line, &cap, f) > 0) {
        if (line_no++ < offset) continue;
        if (!json_get_string(line, "question", &q) || !json_get_string(line, "answer", &a)) continue;
        const char * h = strstr(a.s, "####");
        if (!h) continue;
        h += 4; while (*h == ' ') h++;
        double gold;
        if (!parse_number(h, &gold)) continue;
        v[n].question = strdup(q.s); v[n].answer = strdup(a.s); v[n].gold = gold;
        n++;
    }
    free(line); free(q.s); free(a.s); fclose(f);
    *out = v;
    return n;
}

/* prediction: last \boxed{...}, else number after the last "answer is", else the last number */
static bool extract_answer(const char * text, double * out) {
    const char * boxed = NULL;
    for (const char * p = text; (p = strstr(p, "\\boxed{")) != NULL; p++) boxed = p;
    if (boxed) {
        const char * p = boxed + 7;
        while (*p && *p != '}') {
            if (isdigit((unsigned char) *p) || (*p == '-' && isdigit((unsigned char) p[1])))
                return parse_number(p, out) != NULL;
            p++;
        }
    }
    const char * last = NULL;
    for (const char * p = text; (p = strcasestr(p, "answer is")) != NULL; p++) last = p;
    if (last) {
        const char * p = last + 9;
        while (*p && !(isdigit((unsigned char) *p) || (*p == '-' && isdigit((unsigned char) p[1])))) {
            if (*p == '\n') break;
            p++;
        }
        if (parse_number(p, out)) return true;
    }
    bool found = false;
    for (const char * p = text; *p; ) {
        double v; const char * e = NULL;
        if (isdigit((unsigned char) *p) || (*p == '-' && isdigit((unsigned char) p[1]))) e = parse_number(p, &v);
        if (e) { *out = v; found = true; p = e; } else p++;
    }
    return found;
}

/* ------------------------------------------- alignment: hidden -> input space */
/* The last-layer hidden state (after final norm) is not in the input-embedding
 * space, so it can't be fed back as-is. Three options:
 *
 *   none : feed the raw hidden state (expect garbage; diagnostic only)
 *   norm : rescale h to the mean L2 norm of input-embedding rows. Works on
 *          Qwen2.5-0.5B, breaks 1.5B: its hidden states have a few huge
 *          outlier dimensions, so the direction is unlike any real embedding.
 *   soft : (default) feed the probability-weighted mix of the input embeddings
 *          of A's top-k next-token candidates: x = sum_i softmax(logit_i/T) E_i.
 *          Always inside the hull of real token embeddings, yet carries a whole
 *          distribution rather than one sampled token. T -> 0 reduces to greedy
 *          text generation without decoding.
 *
 * LatentMAS's ridge map W_a = (Wout^T Wout + lambda I)^-1 Wout^T Win is ~identity
 * when input and output embeddings are tied (Qwen2.5 <= 3B), so it would not fix this. */

typedef struct {
    enum ggml_type type;
    int64_t   n_embd, n_rows;
    size_t    row_bytes;
    uint8_t * data;          /* raw token_embd.weight rows, NULL unless kept */
    ggml_to_float_t to_float;
    float     mean_norm;
    bool      tied;
} embtab_t;

static void embtab_row(const embtab_t * t, int64_t r, float * out) {
    const void * src = t->data + (size_t) r * t->row_bytes;
    if (t->type == GGML_TYPE_F32) memcpy(out, src, sizeof(float) * (size_t) t->n_embd);
    else t->to_float(src, out, t->n_embd);
}

/* read token_embd.weight: always computes the mean row norm; keeps the raw rows if keep */
static void embtab_load(const char * model_path, bool keep, embtab_t * t) {
    memset(t, 0, sizeof *t);
    struct ggml_context * meta = NULL;
    struct gguf_init_params gp = { .no_alloc = true, .ctx = &meta };
    struct gguf_context * g = gguf_init_from_file(model_path, gp);
    if (!g) die("gguf: cannot read %s", model_path);

    int64_t tid = gguf_find_tensor(g, "token_embd.weight");
    if (tid < 0) die("gguf: token_embd.weight not found");
    t->tied = gguf_find_tensor(g, "output.weight") < 0;

    t->type = gguf_get_tensor_type(g, tid);
    const int64_t * ne = gguf_get_tensor_ne(g, tid);
    t->n_embd = ne[0]; t->n_rows = ne[1];
    t->row_bytes = ggml_row_size(t->type, t->n_embd);
    const struct ggml_type_traits * tr = ggml_get_type_traits(t->type);
    t->to_float = tr->to_float;
    if (t->type != GGML_TYPE_F32 && !t->to_float) die("gguf: no dequantizer for type %s", ggml_type_name(t->type));

    FILE * f = fopen(model_path, "rb");
    if (!f) die("cannot open %s", model_path);
    const size_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, tid);
    if (fseeko(f, (off_t) off, SEEK_SET) != 0) die("seek failed");

    const int64_t chunk = 4096;
    uint8_t * buf = keep ? xmalloc(t->row_bytes * (size_t) t->n_rows) : xmalloc(t->row_bytes * (size_t) chunk);
    float * row = xmalloc(sizeof(float) * (size_t) t->n_embd);
    double sum = 0.0;
    for (int64_t r0 = 0; r0 < t->n_rows; r0 += chunk) {
        int64_t nr = (t->n_rows - r0 < chunk) ? t->n_rows - r0 : chunk;
        uint8_t * dst = keep ? buf + (size_t) r0 * t->row_bytes : buf;
        if (fread(dst, t->row_bytes, (size_t) nr, f) != (size_t) nr) die("short read on token_embd");
        for (int64_t r = 0; r < nr; r++) {
            const void * src = dst + (size_t) r * t->row_bytes;
            if (t->type == GGML_TYPE_F32) memcpy(row, src, sizeof(float) * (size_t) t->n_embd);
            else t->to_float(src, row, t->n_embd);
            double ss = 0.0;
            for (int64_t i = 0; i < t->n_embd; i++) ss += (double) row[i] * row[i];
            sum += sqrt(ss);
        }
    }
    free(row); fclose(f);
    if (keep) t->data = buf; else free(buf);
    gguf_free(g); ggml_free(meta);
    t->mean_norm = (float)(sum / (double) t->n_rows);
}

/* x = sum over top-k tokens of softmax(logits/T) * E[token]; returns entropy (nats) of the mix */
static float soft_embed(const embtab_t * t, const float * logits, int n_vocab, int k, float temp,
                        float * x, int * top_id, float * top_p, float * row) {
    int n = (n_vocab < t->n_rows) ? n_vocab : (int) t->n_rows;
    int m = 0;                                   /* top-k by insertion, descending */
    for (int i = 0; i < n; i++) {
        float v = logits[i];
        if (m == k && v <= top_p[m - 1]) continue;
        int j = (m < k) ? m++ : k - 1;
        while (j > 0 && top_p[j - 1] < v) { top_p[j] = top_p[j - 1]; top_id[j] = top_id[j - 1]; j--; }
        top_p[j] = v; top_id[j] = i;
    }
    float mx = top_p[0]; double z = 0;
    for (int j = 0; j < m; j++) { top_p[j] = expf((top_p[j] - mx) / temp); z += top_p[j]; }
    double ent = 0;
    for (int j = 0; j < m; j++) { top_p[j] = (float)(top_p[j] / z); if (top_p[j] > 0) ent -= top_p[j] * log(top_p[j]); }
    memset(x, 0, sizeof(float) * (size_t) t->n_embd);
    for (int j = 0; j < m; j++) {
        embtab_row(t, top_id[j], row);
        for (int64_t d = 0; d < t->n_embd; d++) x[d] += top_p[j] * row[d];
    }
    return (float) ent;
}

static float l2(const float * x, int n) {
    double s = 0; for (int i = 0; i < n; i++) s += (double) x[i] * x[i]; return (float) sqrt(s);
}
static float cosine(const float * a, const float * b, int n) {
    double ab = 0, aa = 0, bb = 0;
    for (int i = 0; i < n; i++) { ab += (double) a[i] * b[i]; aa += (double) a[i] * a[i]; bb += (double) b[i] * b[i]; }
    return (aa > 0 && bb > 0) ? (float)(ab / sqrt(aa * bb)) : 0.0f;
}

/* ------------------------------------------------------------ llama glue */

typedef struct {
    struct llama_model       * model;
    const struct llama_vocab * vocab;
    const char               * tmpl;
    int n_embd_in, n_embd_out, n_batch;
    uint64_t hash;
} engine_t;

typedef struct {
    struct llama_context   * ctx;
    struct llama_batch_ext * batch;
    struct llama_sampler   * smpl;
    llama_pos                n_past;
} agent_t;

static bool g_verbose = false;

static void log_cb(enum ggml_log_level level, const char * text, void * ud) {
    (void) ud;
    if (g_verbose || level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

static bool quiet_progress(float p, void * ud) { (void) p; (void) ud; return true; }

static uint64_t model_hash(const engine_t * e) {
    char desc[256]; llama_model_desc(e->model, desc, sizeof desc);
    uint64_t h = 0xcbf29ce484222325ULL;
    h = nl_fnv1a(h, desc, strlen(desc));
    uint64_t np = llama_model_n_params(e->model);  h = nl_fnv1a(h, &np, sizeof np);
    int32_t v[3] = { e->n_embd_in, llama_model_n_layer(e->model), llama_vocab_n_tokens(e->vocab) };
    return nl_fnv1a(h, v, sizeof v);
}

static void agent_init(agent_t * a, engine_t * e, int n_ctx, int n_threads) {
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = (uint32_t) n_ctx;
    cp.n_batch         = (uint32_t) e->n_batch;
    cp.n_ubatch        = (uint32_t) e->n_batch;
    cp.n_seq_max       = 1;
    cp.n_threads       = n_threads;
    cp.n_threads_batch = n_threads;
    cp.pooling_type    = LLAMA_POOLING_TYPE_NONE;  /* per-token hidden states */
    cp.embeddings      = false;                    /* toggled on for latent steps */
    cp.no_perf         = true;
    a->ctx = llama_init_from_model(e->model, cp);
    if (!a->ctx) die("failed to create context");
    a->batch = llama_batch_ext_init(a->ctx);
    a->smpl  = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(a->smpl, llama_sampler_init_greedy());
    a->n_past = 0;
}

static void agent_free(agent_t * a) {
    llama_sampler_free(a->smpl); llama_batch_ext_free(a->batch); llama_free(a->ctx);
}

static void agent_reset(agent_t * a) {
    llama_memory_clear(llama_get_memory(a->ctx), true);
    a->n_past = 0;
}

/* decode tokens in n_batch chunks; output only on the very last token */
static void decode_tokens(agent_t * a, const engine_t * e, const llama_token * t, int n) {
    for (int i0 = 0; i0 < n; i0 += e->n_batch) {
        int nb = (n - i0 < e->n_batch) ? n - i0 : e->n_batch;
        llama_batch_ext_clear(a->batch);
        for (int i = 0; i < nb; i++) {
            int32_t idx = llama_batch_ext_add_token(a->batch, 0, t[i0 + i]);
            if (idx < 0) die("batch add_token failed (%d)", idx);
            llama_pos pos = a->n_past++;
            llama_batch_ext_set_pos(a->batch, idx, &pos);
        }
        if (i0 + nb == n) llama_batch_ext_set_output_logits(a->batch, nb - 1, true);
        int rc = llama_process(a->ctx, LLAMA_PROCESS_TYPE_DECODE, a->batch);
        if (rc != 0) die("llama_process (tokens) failed: %d", rc);
    }
}

/* decode one input-embedding row (a latent vector) with output enabled */
static void decode_embd(agent_t * a, const engine_t * e, const float * x) {
    llama_batch_ext_clear(a->batch);
    struct llama_embd em = { .data = x, .n_rows = 1, .n_embd = (size_t) e->n_embd_in };
    int32_t idx = llama_batch_ext_add_embd(a->batch, 0, em);
    if (idx < 0) die("batch add_embd failed (%d)", idx);
    llama_pos pos = a->n_past++;
    llama_batch_ext_set_pos(a->batch, idx, &pos);
    llama_batch_ext_set_output_embd(a->batch, idx, true);
    int rc = llama_process(a->ctx, LLAMA_PROCESS_TYPE_DECODE, a->batch);
    if (rc != 0) die("llama_process (embd) failed: %d", rc);
}

static int tokenize(const engine_t * e, const char * text, bool add_special, llama_token ** out) {
    int n = -llama_tokenize(e->vocab, text, (int32_t) strlen(text), NULL, 0, add_special, true);
    if (n <= 0) { *out = NULL; return 0; }
    *out = xmalloc(sizeof(llama_token) * (size_t) n);
    int got = llama_tokenize(e->vocab, text, (int32_t) strlen(text), *out, n, add_special, true);
    if (got < 0) die("tokenize failed");
    return got;
}

/* greedy generation after a prompt has been decoded; returns number of tokens generated */
static int generate(agent_t * a, const engine_t * e, int max_tokens, str_t * out) {
    str_clear(out);
    int n = 0;
    for (; n < max_tokens; n++) {
        llama_token t = llama_sampler_sample(a->smpl, a->ctx, -1);
        if (llama_vocab_is_eog(e->vocab, t)) break;
        char piece[256];
        int len = llama_token_to_piece(e->vocab, t, piece, sizeof piece, 0, false);
        if (len > 0) str_append(out, piece, (size_t) len);
        decode_tokens(a, e, &t, 1);
    }
    return n;
}

/* format a system+user chat with the model's template, assistant turn opened */
static void chat_format(const engine_t * e, const char * sys, const char * user, str_t * out) {
    struct llama_chat_message msgs[2] = { { "system", sys }, { "user", user } };
    int cap = (int)(2 * (strlen(sys) + strlen(user)) + 512);
    for (;;) {
        str_clear(out); str_reserve(out, (size_t) cap);
        int n = llama_chat_apply_template(e->tmpl, msgs, 2, true, out->s, cap);
        if (n < 0) die("chat template failed (template not supported by llama_chat_apply_template?)");
        if (n < cap) { out->len = (size_t) n; out->s[n] = 0; return; }
        cap = n + 1;
    }
}

/* --------------------------------------------------------------- prompts */
/* Qwen2.5-Instruct is trained on the "\boxed{}" math format; small models copy
 * literal placeholders, so never put an example answer like "N" in the prompt. */

static const char * SYS_A_PLAN =
    "You are Agent A, a careful planner on a two-agent team. Read the math word problem and "
    "reason step by step about how to solve it. Be concise.";
static const char * SYS_A_FACTS =
    "You are Agent A on a two-agent team. Your teammate cannot see the problem. First restate "
    "every number given in the problem and what it refers to, one per line. Then reason step by "
    "step about how to solve it. Be concise.";
static const char * SYS_A = NULL;   /* chosen by --a-style */
static const char * SYS_B =
    "You are Agent B, the solver on a two-agent team.";
static const char * BOXED =
    "Please reason step by step, and put your final answer within \\boxed{}.";
static const char * LATENT_MARK = "<<LATENT>>";

/* ------------------------------------------------------------------- run */

typedef enum { MODE_SINGLE, MODE_TEXT, MODE_LATENT, MODE_KV, MODE_KVLAT, MODE_COUNT } mode_t_;
static const char * mode_name[] = { "single", "text", "latent", "kv", "kvlat" };
static bool is_latent_mode(int m) { return m == MODE_LATENT || m == MODE_KV || m == MODE_KVLAT; }

typedef struct {
    bool   correct, parsed;
    double pred;
    int    a_units;        /* text: tokens A generated; latent/kv: latent steps */
    int    b_prompt;       /* tokens/rows B prefilled before generating (kv: B's own tokens only) */
    int    b_gen;
    double t_a, t_b_pre, t_b_gen, t_total;
    float  lat_cos;        /* mean cosine between consecutive latent steps (collapse check) */
    float  h_norm;         /* mean raw hidden-state norm before alignment */
    float  soft_ent;       /* soft mode: mean entropy (nats) of the top-k mix; ~0 = A is just picking one token */
    int    facts_total;    /* --split: distinct numbers in the problem that B was NOT shown */
    int    facts_found;    /* ...of those, how many appear in B's answer (they must have come through the message) */
    size_t msg_bytes;      /* size of what A handed to B */
    int    a_prompt;       /* tokens in A's prompt */
    int    a_span0, a_span1; /* token span [a_span0, a_span1) holding the problem text inside A's prompt */
} result_t;

typedef enum { ALIGN_NONE, ALIGN_NORM, ALIGN_SOFT } align_t;

typedef struct {
    int   latent_steps, a_max, b_max;
    align_t align;
    float target_norm;     /* norm mode: mean input-embedding norm */
    int   soft_k;          /* soft mode: top-k candidates mixed per step */
    float soft_temp;       /* soft mode: softmax temperature */
    const embtab_t * emb;  /* soft mode: input-embedding table */
    bool  split;           /* split-information task: B sees only the final question */
} opts_t;

/* A thinks latent_steps steps in hidden-state space. Returns the aligned vectors as a
 * message; A's KV cache (prompt + latent steps) is left in A->ctx seq 0 for kv mode. */
/* Agent A's prompt, tokenized as [scaffold-before][problem text][scaffold-after] so the
 * token span of the problem text is known exactly. kvlat deletes only that span: the
 * scaffold (system prompt, role markers) stays, which keeps the attention-sink tokens at
 * the start of the context that every layer relies on. */
static int tokenize_a_prompt(const engine_t * e, const char * question, llama_token ** out, int * span0, int * span1) {
    str_t user = {0}, prompt = {0};
    str_appendf(&user, "Problem: %s", question);
    chat_format(e, SYS_A, user.s, &prompt);
    char * q = strstr(prompt.s, question);
    if (!q) die("problem text not found in formatted prompt");
    if (q > prompt.s && q[-1] == ' ') q--;          /* keep the leading space with the text (BPE-style) */
    size_t qa = (size_t)(q - prompt.s), qb = (size_t)(strstr(prompt.s, question) - prompt.s) + strlen(question);
    char * pre  = strndup(prompt.s, qa);
    char * mid  = strndup(prompt.s + qa, qb - qa);
    const char * post = prompt.s + qb;
    llama_token *t0, *t1, *t2;
    int n0 = tokenize(e, pre,  true,  &t0);
    int n1 = tokenize(e, mid,  false, &t1);
    int n2 = tokenize(e, post, false, &t2);
    llama_token * all = xmalloc(sizeof(llama_token) * (size_t)(n0 + n1 + n2 + 1));
    if (n0) memcpy(all, t0, sizeof(llama_token) * (size_t) n0);
    if (n1) memcpy(all + n0, t1, sizeof(llama_token) * (size_t) n1);
    if (n2) memcpy(all + n0 + n1, t2, sizeof(llama_token) * (size_t) n2);
    *span0 = n0; *span1 = n0 + n1;
    free(t0); free(t1); free(t2); free(pre); free(mid); free(user.s); free(prompt.s);
    *out = all;
    return n0 + n1 + n2;
}

static nl_msg_t * agent_a_latent(agent_t * A, const engine_t * e, const opts_t * o,
                                 const char * question, uint64_t seq, result_t * r) {
    llama_token * toks; int span0, span1;
    int nt = tokenize_a_prompt(e, question, &toks, &span0, &span1);

    nl_msg_t * m = xmalloc(nl_msg_size((uint32_t) e->n_embd_in, (uint32_t) o->latent_steps));
    m->magic = NL_MSG_MAGIC; m->model_hash = e->hash; m->seq = seq;
    m->n_embd = (uint32_t) e->n_embd_in; m->n_steps = (uint32_t) o->latent_steps; m->reserved = 0;

    double t0 = now_ms();
    agent_reset(A);
    llama_set_embeddings(A->ctx, true);
    decode_tokens(A, e, toks, nt);
    const float * h = llama_get_embeddings_ith(A->ctx, -1);
    if (!h) die("no embeddings returned (embeddings mode not active?)");

    const int n_vocab = llama_vocab_n_tokens(e->vocab);
    int   * top_id = xmalloc(sizeof(int)   * (size_t)(o->soft_k > 0 ? o->soft_k : 1));
    float * top_p  = xmalloc(sizeof(float) * (size_t)(o->soft_k > 0 ? o->soft_k : 1));
    float * row    = xmalloc(sizeof(float) * (size_t) e->n_embd_in);
    double cos_sum = 0, norm_sum = 0, ent_sum = 0; float scale_sum = 0;
    for (int s = 0; s < o->latent_steps; s++) {
        float * x = m->data + (size_t) s * e->n_embd_in;
        float hn = l2(h, e->n_embd_out), sc = 1.0f;
        if (o->align == ALIGN_SOFT) {
            const float * logits = llama_get_logits_ith(A->ctx, -1);
            if (!logits) die("no logits for soft alignment");
            ent_sum += soft_embed(o->emb, logits, n_vocab, o->soft_k, o->soft_temp, x, top_id, top_p, row);
        } else {
            if (o->align == ALIGN_NORM && hn > 0) sc = o->target_norm / hn;
            for (int i = 0; i < e->n_embd_in; i++) x[i] = h[i] * sc;
        }
        norm_sum += hn; scale_sum += sc;
        if (s > 0) cos_sum += cosine(x, x - e->n_embd_in, e->n_embd_in);
        decode_embd(A, e, x);                         /* feed the thought back in */
        h = llama_get_embeddings_ith(A->ctx, -1);
        if (!h) die("no embeddings after latent step");
    }
    llama_set_embeddings(A->ctx, false);
    free(top_id); free(top_p); free(row);
    r->a_prompt = nt; r->a_span0 = span0; r->a_span1 = span1;
    r->soft_ent = o->latent_steps > 0 ? (float)(ent_sum / o->latent_steps) : 0.0f;
    r->t_a = now_ms() - t0;
    r->a_units = o->latent_steps;
    r->lat_cos = o->latent_steps > 1 ? (float)(cos_sum / (o->latent_steps - 1)) : 0.0f;
    r->h_norm  = o->latent_steps > 0 ? (float)(norm_sum / o->latent_steps) : 0.0f;
    m->scale   = o->latent_steps > 0 ? scale_sum / (float) o->latent_steps : 0.0f;
    free(toks);
    return m;
}

/* distinct numbers in a text */
static int collect_numbers(const char * text, double * out, int cap) {
    int n = 0;
    for (const char * p = text; *p; ) {
        double v; const char * e = NULL;
        if (isdigit((unsigned char) *p) && (p == text || !isalnum((unsigned char) p[-1]))) e = parse_number(p, &v);
        if (!e) { p++; continue; }
        bool dup = false;
        for (int i = 0; i < n; i++) if (fabs(out[i] - v) < 1e-9) { dup = true; break; }
        if (!dup && n < cap) out[n++] = v;
        p = e;
    }
    return n;
}

/* the final question sentence of a GSM8K problem (B's only view in --split mode) */
static char * final_question(const char * text) {
    size_t n = strlen(text);
    while (n > 0 && isspace((unsigned char) text[n - 1])) n--;
    if (n == 0) return strdup("");
    /* start of the last sentence: after the previous . ! ? or newline that is followed by space */
    size_t i = n - 1, start = 0;
    while (i > 0) {
        char c = text[i - 1];
        if ((c == '.' || c == '!' || c == '?' || c == '\n') && (i < n) && isspace((unsigned char) text[i])) {
            if (i < n - 1) { start = i; break; }
        }
        i--;
    }
    while (start < n && isspace((unsigned char) text[start])) start++;
    char * q = xmalloc(n - start + 1);
    memcpy(q, text + start, n - start); q[n - start] = 0;
    return q;
}

/* text that closes the assistant turn left open by chat_format (template-specific) */
static const char * turn_close(const engine_t * e) {
    if (strstr(e->tmpl, "<|im_start|>") || !strcmp(e->tmpl, "chatml")) return "<|im_end|>\n";
    return "\n\n";
}

static void run_problem(agent_t * A, agent_t * B, const engine_t * e, const opts_t * o,
                        const problem_t * p, mode_t_ mode, uint64_t seq, result_t * r, str_t * b_out) {
    memset(r, 0, sizeof *r);
    double t_start = now_ms();
    str_t user = {0}, prompt = {0}, a_text = {0};
    nl_msg_t * msg = NULL;
    uint8_t * kv = NULL; size_t kv_size = 0;

    /* ---- Agent A */
    if (mode == MODE_TEXT) {
        llama_token * toks; int s0, s1;
        int nt = tokenize_a_prompt(e, p->question, &toks, &s0, &s1);
        double t0 = now_ms();
        agent_reset(A);
        decode_tokens(A, e, toks, nt);
        r->a_units = generate(A, e, o->a_max, &a_text);
        r->t_a = now_ms() - t0;
        r->msg_bytes = a_text.len;
        free(toks);
    } else if (is_latent_mode(mode)) {
        msg = agent_a_latent(A, e, o, p->question, seq, r);
        r->msg_bytes = nl_msg_size(msg->n_embd, msg->n_steps);
        if (mode == MODE_KV || mode == MODE_KVLAT) {
            /* kv   : LatentMAS-style working memory: A's prompt + latent steps.
             * kvlat: pure neuralese: only the latent steps' KV. A's prompt cells are
             *        deleted first, so whatever B learns about the problem had to be
             *        encoded in the latent thoughts (they attended to the prompt). */
            double t0 = now_ms();
            if (mode == MODE_KVLAT && !llama_memory_seq_rm(llama_get_memory(A->ctx), 0, r->a_span0, r->a_span1))
                die("could not strip the problem text from A's KV cache");
            kv_size = llama_state_seq_get_size(A->ctx, 0);
            kv = xmalloc(kv_size);
            if (llama_state_seq_get_data(A->ctx, kv, kv_size, 0) != kv_size) die("kv export failed");
            r->t_a += now_ms() - t0;
            r->msg_bytes = kv_size;
        }
    }

    /* ---- Agent B */
    str_clear(&user);
    char * view = NULL;   /* what B is shown of the problem */
    if (o->split) {
        char * q = final_question(p->question);
        str_t v = {0};
        str_appendf(&v, "Your teammate has read a math word problem that you cannot see. "
                        "Only your teammate knows the numbers. The question is: %s", q);
        view = v.s; free(q);
    } else {
        str_t v = {0}; str_appendf(&v, "Problem: %s", p->question); view = v.s;
    }
    switch (mode) {
        case MODE_SINGLE:
            str_appendf(&user, "%s\n\n%s", view, BOXED); break;
        case MODE_TEXT:
            str_appendf(&user, "%s\n\nTeammate's reasoning:\n%s\n\n%s", view, a_text.s, BOXED); break;
        case MODE_LATENT:
            str_appendf(&user, "%s\n\nTeammate's reasoning:\n%s\n\n%s", view, LATENT_MARK, BOXED); break;
        case MODE_KV: case MODE_KVLAT:
            str_appendf(&user, "%s\n\nYour teammate's reasoning is in the context above. %s", view, BOXED); break;
        default: break;
    }
    /* facts B can only know via the message: numbers in the problem absent from B's view */
    double hidden[64]; int n_hidden = 0;
    {
        double pn[64], vn[64];
        int np_ = collect_numbers(p->question, pn, 64), nv = collect_numbers(view, vn, 64);
        for (int i = 0; i < np_; i++) {
            bool seen = false;
            for (int j = 0; j < nv; j++) if (fabs(pn[i] - vn[j]) < 1e-9) { seen = true; break; }
            if (!seen) hidden[n_hidden++] = pn[i];
        }
    }
    free(view);
    chat_format(e, SYS_B, user.s, &prompt);

    double t0 = now_ms();
    agent_reset(B);
    if (mode == MODE_LATENT) {
        /* receiver-side checks, as a separate process would do in v2 */
        if (msg->magic != NL_MSG_MAGIC || msg->model_hash != e->hash || msg->n_embd != (uint32_t) e->n_embd_in)
            die("latent message rejected: model mismatch");
        char * mark = strstr(prompt.s, LATENT_MARK);
        if (!mark) die("latent marker lost in chat template");
        *mark = 0;
        const char * post = mark + strlen(LATENT_MARK);
        llama_token * pre_t;  int npre  = tokenize(e, prompt.s, true,  &pre_t);
        llama_token * post_t; int npost = tokenize(e, post,     false, &post_t);
        decode_tokens(B, e, pre_t, npre);
        for (uint32_t s = 0; s < msg->n_steps; s++) decode_embd(B, e, msg->data + (size_t) s * msg->n_embd);
        decode_tokens(B, e, post_t, npost);   /* last token outputs logits for generation */
        r->b_prompt = npre + (int) msg->n_steps + npost;
        free(pre_t); free(post_t);
    } else if (mode == MODE_KV || mode == MODE_KVLAT) {
        if (msg->model_hash != e->hash) die("kv message rejected: model mismatch");
        if (llama_state_seq_set_data(B->ctx, kv, kv_size, 0) == 0) die("kv import failed");
        B->n_past = A->n_past;                 /* continue right after A's last latent step */
        str_t cont = {0};
        str_append(&cont, turn_close(e), strlen(turn_close(e)));
        str_append(&cont, prompt.s, prompt.len);
        llama_token * toks; int nt = tokenize(e, cont.s, false, &toks);
        decode_tokens(B, e, toks, nt);
        r->b_prompt = nt;
        free(toks); free(cont.s);
    } else {
        llama_token * toks; int nt = tokenize(e, prompt.s, true, &toks);
        decode_tokens(B, e, toks, nt);
        r->b_prompt = nt;
        free(toks);
    }
    r->t_b_pre = now_ms() - t0;

    t0 = now_ms();
    r->b_gen = generate(B, e, o->b_max, b_out);
    r->t_b_gen = now_ms() - t0;

    {
        double bn[256]; int nb = collect_numbers(b_out->s, bn, 256);
        r->facts_total = n_hidden;
        for (int i = 0; i < n_hidden; i++)
            for (int j = 0; j < nb; j++) if (fabs(hidden[i] - bn[j]) < 1e-9) { r->facts_found++; break; }
    }
    r->parsed  = extract_answer(b_out->s, &r->pred);
    r->correct = r->parsed && fabs(r->pred - p->gold) < 1e-6;
    r->t_total = now_ms() - t_start;

    if (g_verbose && mode == MODE_TEXT) fprintf(stderr, "---- A (text):\n%s\n", a_text.s);
    free(msg); free(kv); free(user.s); free(prompt.s); free(a_text.s);
}

#ifndef NL_NO_MAIN
/* ------------------------------------------------------------------ main */

static void usage(const char * argv0) {
    fprintf(stderr,
        "usage: %s -m model.gguf -d gsm8k_test.jsonl [options]\n"
        "  -n N              number of problems (default 20)\n"
        "  --offset K        skip the first K problems (default 0)\n"
        "  --modes LIST      comma list of single,text,latent,kv,kvlat (default single,text,kv,kvlat)\n"
        "  --split           split-information task: A sees the problem, B only the final question\n"
        "  --a-style S       plan (default) | facts: A restates every given number before planning\n"
        "  --latent-steps N  latent steps for Agent A (default 40; 0 = kv hands over prompt memory only)\n"
        "  --a-max N         max text tokens for Agent A (default 256)\n"
        "  --b-max N         max text tokens for Agent B (default 512)\n"
        "  --align MODE      soft (default) | norm | none\n"
        "  --soft-k N        soft: top-k next-token candidates mixed per latent step (default 50)\n"
        "  --soft-temp T     soft: softmax temperature (default 1.0)\n"
        "  --ngl N           layers on GPU (default 99)\n"
        "  -t N              CPU threads (default 8)\n"
        "  -c N              context size per agent (default 4096)\n"
        "  --csv FILE        write per-problem results (default results.csv)\n"
        "  -v                verbose: llama logs + agent outputs\n"
        "GPU choice: GGML_VK_VISIBLE_DEVICES=1 %s ...\n", argv0, argv0);
    exit(1);
}

int main(int argc, char ** argv) {
    const char * model_path = NULL, * data_path = NULL, * csv_path = "results.csv", * align = "soft", * a_style = "plan";
    int n_prob = 20, offset = 0, ngl = 99, threads = 8, n_ctx = 4096;
    bool modes[MODE_COUNT] = { true, true, false, true, true };
    opts_t o = { .latent_steps = 40, .a_max = 256, .b_max = 512, .align = ALIGN_SOFT,
                 .target_norm = 0, .soft_k = 50, .soft_temp = 1.0f, .emb = NULL };

    for (int i = 1; i < argc; i++) {
        const char * a = argv[i];
        #define NEXT() ((i + 1 < argc) ? argv[++i] : (usage(argv[0]), ""))
        if      (!strcmp(a, "-m")) model_path = NEXT();
        else if (!strcmp(a, "-d")) data_path = NEXT();
        else if (!strcmp(a, "-n")) n_prob = atoi(NEXT());
        else if (!strcmp(a, "--offset")) offset = atoi(NEXT());
        else if (!strcmp(a, "--latent-steps")) o.latent_steps = atoi(NEXT());
        else if (!strcmp(a, "--a-max")) o.a_max = atoi(NEXT());
        else if (!strcmp(a, "--b-max")) o.b_max = atoi(NEXT());
        else if (!strcmp(a, "--align")) align = NEXT();
        else if (!strcmp(a, "--soft-k")) o.soft_k = atoi(NEXT());
        else if (!strcmp(a, "--soft-temp")) o.soft_temp = (float) atof(NEXT());
        else if (!strcmp(a, "--ngl")) ngl = atoi(NEXT());
        else if (!strcmp(a, "-t")) threads = atoi(NEXT());
        else if (!strcmp(a, "-c")) n_ctx = atoi(NEXT());
        else if (!strcmp(a, "--csv")) csv_path = NEXT();
        else if (!strcmp(a, "-v")) g_verbose = true;
        else if (!strcmp(a, "--split")) o.split = true;
        else if (!strcmp(a, "--a-style")) a_style = NEXT();
        else if (!strcmp(a, "--modes")) {
            char * s = strdup(NEXT()); for (int k = 0; k < MODE_COUNT; k++) modes[k] = false;
            for (char * tok = strtok(s, ","); tok; tok = strtok(NULL, ",")) {
                if      (!strcmp(tok, "single")) modes[MODE_SINGLE] = true;
                else if (!strcmp(tok, "text"))   modes[MODE_TEXT]   = true;
                else if (!strcmp(tok, "latent")) modes[MODE_LATENT] = true;
                else if (!strcmp(tok, "kv"))     modes[MODE_KV]     = true;
                else if (!strcmp(tok, "kvlat"))  modes[MODE_KVLAT]  = true;
                else usage(argv[0]);
            }
            free(s);
        }
        else usage(argv[0]);
        #undef NEXT
    }
    if (!model_path || !data_path || n_prob <= 0 || o.latent_steps < 0) usage(argv[0]);
    if      (!strcmp(a_style, "plan"))  SYS_A = SYS_A_PLAN;
    else if (!strcmp(a_style, "facts")) SYS_A = SYS_A_FACTS;
    else usage(argv[0]);

    llama_log_set(log_cb, NULL);
    ggml_log_set(log_cb, NULL);
    ggml_backend_load_all();
    llama_backend_init();

    problem_t * probs; int np = load_gsm8k(data_path, offset, n_prob, &probs);
    if (np == 0) die("no problems loaded from %s", data_path);

    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    if (!g_verbose) mp.progress_callback = quiet_progress;   /* no loading dots */
    engine_t e = {0};
    e.model = llama_model_load_from_file(model_path, mp);
    if (!e.model) die("failed to load model %s", model_path);
    e.vocab      = llama_model_get_vocab(e.model);
    e.n_embd_in  = llama_model_n_embd_inp(e.model);
    e.n_embd_out = llama_model_n_embd_out(e.model);
    e.n_batch    = 512;
    e.tmpl       = llama_model_chat_template(e.model, NULL);
    if (!e.tmpl) e.tmpl = "chatml";
    if (e.n_embd_in != e.n_embd_out)
        die("n_embd_inp (%d) != n_embd_out (%d): latent feedback needs a projection (not in v1)", e.n_embd_in, e.n_embd_out);
    e.hash = model_hash(&e);

    embtab_t emb;
    if      (!strcmp(align, "soft")) o.align = ALIGN_SOFT;
    else if (!strcmp(align, "norm")) o.align = ALIGN_NORM;
    else if (!strcmp(align, "none")) o.align = ALIGN_NONE;
    else usage(argv[0]);
    if (o.align == ALIGN_SOFT && (o.soft_k <= 0 || o.soft_temp <= 0)) usage(argv[0]);
    {
        double t0 = now_ms();
        embtab_load(model_path, o.align == ALIGN_SOFT, &emb);
        if (emb.n_embd != e.n_embd_in) die("token_embd width %lld != n_embd %d", (long long) emb.n_embd, e.n_embd_in);
        o.target_norm = emb.mean_norm;
        o.emb = &emb;
        if (o.align == ALIGN_SOFT)
            fprintf(stderr, "alignment: soft tokens, top-%d at T=%.2f (%s embeddings, table %.0f MB, %.0f ms)\n",
                    o.soft_k, o.soft_temp, emb.tied ? "tied" : "untied",
                    emb.row_bytes * (double) emb.n_rows / 1e6, now_ms() - t0);
        else if (o.align == ALIGN_NORM)
            fprintf(stderr, "alignment: norm matching, mean input-embedding norm = %.4f (%s embeddings, %.0f ms)\n",
                    o.target_norm, emb.tied ? "tied" : "untied", now_ms() - t0);
        else
            fprintf(stderr, "alignment: none (raw hidden states fed back)\n");
    }

    char desc[256]; llama_model_desc(e.model, desc, sizeof desc);
    fprintf(stderr, "model: %s | n_embd %d | layers %d | hash %016llx | %d problems | latent steps %d | task: %s\n",
            desc, e.n_embd_in, llama_model_n_layer(e.model), (unsigned long long) e.hash, np, o.latent_steps,
            o.split ? "SPLIT (B sees only the question)" : "shared (B sees the full problem)");
    fprintf(stderr, "agent A style: %s\n", a_style);

    agent_t A, B;
    agent_init(&A, &e, n_ctx, threads);
    agent_init(&B, &e, n_ctx, threads);

    FILE * csv = fopen(csv_path, "w");
    if (!csv) die("cannot write %s", csv_path);
    fprintf(csv, "idx,mode,latent_steps,correct,parsed,gold,pred,a_units,b_prompt,b_gen,"
                 "t_a_ms,t_b_prefill_ms,t_b_gen_ms,t_total_ms,latent_cos,h_norm,msg_bytes,soft_ent,facts_total,facts_found\n");

    struct { int n, correct; double t_total, t_a, a_units, b_prompt, b_gen, cos, ent; long f_tot, f_found; } sum[MODE_COUNT] = {0};
    str_t b_out = {0};
    uint64_t seq = 0;

    for (int i = 0; i < np; i++) {
        for (int m = 0; m < MODE_COUNT; m++) {
            if (!modes[m]) continue;
            result_t r;
            run_problem(&A, &B, &e, &o, &probs[i], (mode_t_) m, seq++, &r, &b_out);
            fprintf(csv, "%d,%s,%d,%d,%d,%g,%g,%d,%d,%d,%.1f,%.1f,%.1f,%.1f,%.4f,%.3f,%zu,%.3f,%d,%d\n",
                    offset + i, mode_name[m], is_latent_mode(m) ? o.latent_steps : 0, r.correct, r.parsed,
                    probs[i].gold, r.parsed ? r.pred : NAN, r.a_units, r.b_prompt, r.b_gen,
                    r.t_a, r.t_b_pre, r.t_b_gen, r.t_total, r.lat_cos, r.h_norm, r.msg_bytes, r.soft_ent, r.facts_total, r.facts_found);
            fflush(csv);
            sum[m].n++; sum[m].correct += r.correct; sum[m].t_total += r.t_total; sum[m].t_a += r.t_a;
            sum[m].a_units += r.a_units; sum[m].b_prompt += r.b_prompt; sum[m].b_gen += r.b_gen; sum[m].cos += r.lat_cos; sum[m].ent += r.soft_ent;
            sum[m].f_tot += r.facts_total; sum[m].f_found += r.facts_found;
            char fbuf[24] = "";
            if (r.facts_total > 0) snprintf(fbuf, sizeof fbuf, "  facts %d/%d", r.facts_found, r.facts_total);
            fprintf(stderr, "[%3d/%d] %-6s %s gold=%g pred=%s%g  A=%d  B=%d+%d  %.0f ms%s\n",
                    i + 1, np, mode_name[m], r.correct ? "OK  " : "MISS", probs[i].gold,
                    r.parsed ? "" : "?", r.parsed ? r.pred : 0.0, r.a_units, r.b_prompt, r.b_gen, r.t_total, fbuf);
            if (g_verbose) fprintf(stderr, "---- B (%s):\n%s\n\n", mode_name[m], b_out.s);
        }
    }
    fclose(csv);

    printf("\n%-7s %5s %8s %10s %10s %10s %10s %9s %9s %9s\n", "mode", "n", "acc%", "A units", "B prompt", "B gen", "ms/prob", "lat_cos", "soft_ent", "facts");
    for (int m = 0; m < MODE_COUNT; m++) {
        if (!sum[m].n) continue;
        double n = sum[m].n;
        char cosbuf[16] = "-", entbuf[16] = "-", factbuf[16] = "-";
        if (sum[m].f_tot > 0) snprintf(factbuf, sizeof factbuf, "%.0f%%", 100.0 * sum[m].f_found / sum[m].f_tot);
        if (is_latent_mode(m)) {
            snprintf(cosbuf, sizeof cosbuf, "%.3f", sum[m].cos / n);
            if (o.align == ALIGN_SOFT) snprintf(entbuf, sizeof entbuf, "%.3f", sum[m].ent / n);
        }
        printf("%-7s %5d %7.1f%% %10.1f %10.1f %10.1f %10.0f %9s %9s %9s\n", mode_name[m], sum[m].n,
               100.0 * sum[m].correct / n, sum[m].a_units / n, sum[m].b_prompt / n, sum[m].b_gen / n,
               sum[m].t_total / n, cosbuf, entbuf, factbuf);
    }
    printf("\nper-problem results: %s\n", csv_path);

    agent_free(&A); agent_free(&B);
    llama_model_free(e.model);
    free(emb.data);
    llama_backend_free();
    for (int i = 0; i < np; i++) { free(probs[i].question); free(probs[i].answer); }
    free(probs); free(b_out.s);
    return 0;
}
#endif /* NL_NO_MAIN */
