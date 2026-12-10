/* nl_batch.h: batched agents (M6). Include after nl_common.h.
 *
 * One llama.cpp context holds up to B sequences in a unified KV cache (one stream, so each
 * sequence still exports as a canonical NLKV payload). Prompts are prefilled one sequence at
 * a time, exactly as an unbatched agent would. Each latent step then runs ONE forward pass
 * carrying one embedding row per active sequence, in slot order, instead of B passes.
 *
 * Sender and auditor share this code, so an auditor can reproduce the exact shape of every
 * pass: same context size, same number of rows, same slot order. Whether the bits of one
 * sequence also stay the same when the OTHER rows of a pass change (batch invariance) is an
 * empirical question per backend; nl_audit --regroup measures it.
 */
#ifndef NL_BATCH_H
#define NL_BATCH_H

static inline void nl_bagent_init(agent_t * a, engine_t * e, int n_seqs, int seq_ctx, int n_threads) {
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = (uint32_t) seq_ctx * (uint32_t) n_seqs;
    cp.n_batch         = (uint32_t) e->n_batch;
    cp.n_ubatch        = (uint32_t) e->n_batch;
    cp.n_seq_max       = (uint32_t) n_seqs;
    cp.kv_unified      = true;                      /* one stream: per-sequence export stays NLKV */
    cp.n_threads       = n_threads;
    cp.n_threads_batch = n_threads;
    cp.pooling_type    = LLAMA_POOLING_TYPE_NONE;
    cp.embeddings      = false;
    cp.no_perf         = true;
    a->ctx = llama_init_from_model(e->model, cp);
    if (!a->ctx) die("failed to create a batched context (%d sequences x %d)", n_seqs, seq_ctx);
    a->batch = llama_batch_ext_init(a->ctx);
    a->smpl  = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(a->smpl, llama_sampler_init_greedy());
    a->n_past = 0;
}

/* prefill one sequence from position 0; copies the last token's logits into logits_out */
static inline void nl_bprefill(agent_t * a, const engine_t * e, int seq, const llama_token * t, int n,
                               llama_pos * n_past, float * logits_out, int n_vocab) {
    *n_past = 0;
    for (int i0 = 0; i0 < n; i0 += e->n_batch) {
        int nb = (n - i0 < e->n_batch) ? n - i0 : e->n_batch;
        llama_batch_ext_clear(a->batch);
        int32_t last = -1;
        for (int i = 0; i < nb; i++) {
            int32_t idx = llama_batch_ext_add_token(a->batch, seq, t[i0 + i]);
            if (idx < 0) die("batch add_token failed (%d)", idx);
            llama_pos pos = (*n_past)++;
            llama_batch_ext_set_pos(a->batch, idx, &pos);
            last = idx;
        }
        if (i0 + nb == n) llama_batch_ext_set_output_logits(a->batch, last, true);
        int rc = llama_process(a->ctx, LLAMA_PROCESS_TYPE_DECODE, a->batch);
        if (rc != 0) die("llama_process (prefill seq %d) failed: %d", seq, rc);
    }
    const float * lg = llama_get_logits_ith(a->ctx, -1);
    if (!lg) die("no logits after prefill");
    memcpy(logits_out, lg, sizeof(float) * (size_t) n_vocab);
}

/* one latent step for k sequences in one forward pass, rows in the order given;
 * logits_out[i] receives row i's next logits */
static inline void nl_bstep(agent_t * a, const engine_t * e, int k, const int * seqs, llama_pos * n_past,
                            const float * const * x, float ** logits_out, int n_vocab) {
    llama_batch_ext_clear(a->batch);
    int32_t idx[4096];
    for (int i = 0; i < k; i++) {
        struct llama_embd em = { .data = x[i], .n_rows = 1, .n_embd = (size_t) e->n_embd_in };
        idx[i] = llama_batch_ext_add_embd(a->batch, seqs[i], em);
        if (idx[i] < 0) die("batch add_embd failed (%d)", idx[i]);
        llama_pos pos = n_past[i]++;
        llama_batch_ext_set_pos(a->batch, idx[i], &pos);
        llama_batch_ext_set_output_embd(a->batch, idx[i], true);
    }
    int rc = llama_process(a->ctx, LLAMA_PROCESS_TYPE_DECODE, a->batch);
    if (rc != 0) die("llama_process (batched latent step) failed: %d", rc);
    for (int i = 0; i < k; i++) {
        const float * lg = llama_get_logits_ith(a->ctx, idx[i]);
        if (!lg) die("no logits for row %d", i);
        memcpy(logits_out[i], lg, sizeof(float) * (size_t) n_vocab);
    }
}

/* canonical NLKV export of one sequence (malloc'd) */
static inline uint8_t * nl_kv_export_seq(agent_t * a, int seq, size_t * out_len) {
    size_t n = llama_state_seq_get_size(a->ctx, seq);
    uint8_t * b = xmalloc(n);
    if (llama_state_seq_get_data(a->ctx, b, n, seq) != n) die("kv export failed (seq %d)", seq);
    const char * err = NULL;
    size_t need = nl_kv_from_llama(b, n, NULL, 0, NULL, &err);
    if (!need) die("kv export (seq %d): %s", seq, err);
    uint8_t * kv = xmalloc(need);
    if (nl_kv_from_llama(b, n, kv, need, NULL, &err) != need) die("kv export: %s", err);
    free(b);
    *out_len = need;
    return kv;
}
#endif
