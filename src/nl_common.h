/* nl_common.h: shared setup for the M2 tools (sender and auditor).
 * Reuses the harness from neuralese.c, compiled in with NL_NO_MAIN. */
#ifndef NL_COMMON_H
#define NL_COMMON_H
#define NL_NO_MAIN
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-variable"
#include "neuralese.c"
#pragma GCC diagnostic pop
#include "nl_tx.h"

static inline void nl_engine_open(engine_t * e, const char * model_path, int ngl) {
    llama_log_set(log_cb, NULL);
    ggml_log_set(log_cb, NULL);
    ggml_backend_load_all();
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    if (!g_verbose) mp.progress_callback = quiet_progress;
    memset(e, 0, sizeof *e);
    e->model = llama_model_load_from_file(model_path, mp);
    if (!e->model) die("failed to load model %s", model_path);
    e->vocab = llama_model_get_vocab(e->model);
    e->n_embd_in = llama_model_n_embd_inp(e->model);
    e->n_embd_out = llama_model_n_embd_out(e->model);
    e->n_batch = 512;
    e->tmpl = llama_model_chat_template(e->model, NULL);
    if (!e->tmpl) e->tmpl = "chatml";
    if (e->n_embd_in != e->n_embd_out) die("n_embd_inp != n_embd_out");
    e->hash = model_hash(e);
}

static inline const char * nl_set_style(const char * s) {
    if (!strcmp(s, "plan"))  { SYS_A = SYS_A_PLAN;  return s; }
    if (!strcmp(s, "facts")) { SYS_A = SYS_A_FACTS; return s; }
    return NULL;
}

static inline double rel_err(const float * a, const float * b, int n) {
    double dd = 0, aa = 0;
    for (int i = 0; i < n; i++) { double d = (double) a[i] - b[i]; dd += d * d; aa += (double) a[i] * a[i]; }
    return aa > 0 ? sqrt(dd / aa) : sqrt(dd);
}

/* ===================================================== M4: canonical KV (NLKV) glue */
#include "nl_kv.h"
#include "blake3.h"
#include <link.h>

/* Probe a context's KV layout (v_trans, rotation, layer count) by decoding one token and
 * reading the state header llama.cpp writes. Leaves the context empty. */
static inline void nl_kv_probe(agent_t * a, const engine_t * e, nl_kv_llama_info_t * info) {
    llama_token t = 0;
    agent_reset(a);
    decode_tokens(a, e, &t, 1);
    size_t n = llama_state_seq_get_size(a->ctx, 0);
    uint8_t * b = xmalloc(n);
    if (llama_state_seq_get_data(a->ctx, b, n, 0) != n) die("kv probe: export failed");
    const char * err = NULL;
    if (!nl_kv_from_llama(b, n, NULL, 0, info, &err)) die("kv probe: %s (%s)", err, NL_KV_LLAMA_LAYOUT);
    free(b);
    agent_reset(a);
}

/* Export sequence 0 of a context as a canonical NLKV buffer (malloc'd). */
static inline uint8_t * nl_kv_export(agent_t * a, size_t * out_len) {
    size_t n = llama_state_seq_get_size(a->ctx, 0);
    uint8_t * b = xmalloc(n);
    if (llama_state_seq_get_data(a->ctx, b, n, 0) != n) die("kv export failed");
    const char * err = NULL;
    size_t need = nl_kv_from_llama(b, n, NULL, 0, NULL, &err);
    if (!need) die("kv export: %s", err);
    uint8_t * kv = xmalloc(need);
    if (nl_kv_from_llama(b, n, kv, need, NULL, &err) != need) die("kv export: %s", err);
    free(b);
    *out_len = need;
    return kv;
}

/* Import a canonical NLKV buffer (possibly in shared memory: it is only read) into sequence 0
 * of a receiving context whose layout was probed. Continues after the last position. */
static inline void nl_kv_import(agent_t * a, const nl_kv_llama_info_t * target, const uint8_t * kv, size_t len) {
    const char * err = NULL;
    size_t n = nl_kv_to_llama(kv, len, target, NULL, 0, &err);
    if (!n) die("kv import: %s", err);
    uint8_t * b = xmalloc(n);
    if (nl_kv_to_llama(kv, len, target, b, n, &err) != n) die("kv import: %s", err);
    agent_reset(a);
    if (llama_state_seq_set_data(a->ctx, b, n, 0) != n) die("kv import: llama.cpp rejected the state");
    free(b);
    nl_kv_view_t v;
    if (nl_kv_parse(kv, len, &v, &err)) die("kv import: %s", err);
    a->n_past = nl_kv_pos_max(&v) + 1;
    nl_kv_view_free(&v);
}

/* ===================================================== M4: backend identity
 * A descriptor of everything that decides the floating-point bits of a replay: the exact
 * llama/ggml build (BLAKE3 of every loaded libllama and libggml file), the devices that run the
 * model, the CPU feature set, and the context settings that change kernel shapes. Equal
 * descriptors are expected to reproduce bit for bit (exact tier); being conservative here only
 * ever moves a pair of runs to the tolerant tier, never the other way. */
typedef struct { char path[32][512]; int n; } nl_libs_t;
static int nl_libs_cb(struct dl_phdr_info * info, size_t size, void * ud) {
    (void) size;
    nl_libs_t * L = ud;
    const char * p = info->dlpi_name, * base = p ? strrchr(p, '/') : NULL;
    base = base ? base + 1 : p;
    if (!base || !*base || L->n >= 32) return 0;
    if (strncmp(base, "libllama", 8) && strncmp(base, "libggml", 7)) return 0;
    snprintf(L->path[L->n++], sizeof L->path[0], "%s", p);
    return 0;
}
static int nl_cmp_base(const void * a, const void * b) {
    const char * x = strrchr((const char *) a, '/'), * y = strrchr((const char *) b, '/');
    return strcmp(x ? x : (const char *) a, y ? y : (const char *) b);
}

typedef struct {
    char    full[2048];                 /* hashed */
    char    brief[NL_BACKEND_DESC];     /* goes into the header */
    uint8_t id[NL_HASH];
} nl_backend_t;

static inline void nl_backend_describe(int ngl, int threads, int n_ctx, int n_batch, int n_seqs,
                                       const nl_kv_llama_info_t * kvl, nl_backend_t * b) {
    memset(b, 0, sizeof *b);
    nl_libs_t L; memset(&L, 0, sizeof L);
    dl_iterate_phdr(nl_libs_cb, &L);
    qsort(L.path, (size_t) L.n, sizeof L.path[0], nl_cmp_base);
    blake3_hasher h; blake3_hasher_init(&h);
    for (int i = 0; i < L.n; i++) {
        uint8_t fid[NL_HASH];
        if (nl_file_id(L.path[i], fid)) die("backend id: cannot hash %s", L.path[i]);
        const char * base = strrchr(L.path[i], '/'); base = base ? base + 1 : L.path[i];
        blake3_hasher_update(&h, base, strlen(base) + 1);
        blake3_hasher_update(&h, fid, NL_HASH);
    }
    uint8_t libs[NL_HASH]; blake3_hasher_finalize(&h, libs, NL_HASH);
    char lhex[65]; nl_hex(libs, NL_HASH, lhex);

    str_t s = {0}, gpus = {0}; const char * cpu = "cpu";
    str_appendf(&s, "llama/ggml libs %.32s (%d files)", lhex, L.n);
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        enum ggml_backend_dev_type t = ggml_backend_dev_type(d);
        const char * reg = ggml_backend_reg_name(ggml_backend_dev_backend_reg(d));
        const char * desc = ggml_backend_dev_description(d);
        if (t == GGML_BACKEND_DEVICE_TYPE_CPU) { cpu = desc; str_appendf(&s, " | cpu %s:%s", reg, desc); }
        else if (ngl > 0 && (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU)) {
            str_appendf(&s, " | gpu %s:%s", reg, desc);
            str_appendf(&gpus, "%s%s", gpus.len ? " + " : "", desc);
        }
    }
    str_appendf(&s, " | %s", llama_print_system_info());
    str_appendf(&s, " | ngl %d t %d ctx %d nb %d | kv f16 vt %u", ngl, threads, n_ctx, n_batch, kvl ? kvl->v_trans : 9u);
    if (n_seqs > 1) str_appendf(&s, " | batched nseq %d unified", n_seqs);   /* only when batched: v0.2 ids unchanged */
    snprintf(b->full, sizeof b->full, "%s", s.s);
    nl_blake3(b->full, strlen(b->full), b->id);
    if (n_seqs > 1) snprintf(b->brief, sizeof b->brief, "%s | ngl %d t %d x%d | %.8s", gpus.len ? gpus.s : cpu, ngl, threads, n_seqs, lhex);
    else snprintf(b->brief, sizeof b->brief, "%s | ngl %d t %d | %.8s", gpus.len ? gpus.s : cpu, ngl, threads, lhex);
    free(s.s); free(gpus.s);
}
#endif
