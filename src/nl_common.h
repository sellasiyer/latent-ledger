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
#endif
