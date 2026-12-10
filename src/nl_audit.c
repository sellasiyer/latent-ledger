/* nl_audit.c: computation-tier verification. Re-executes every message in a ledger.
 *
 * For each message:
 *   1. transport check (parse, hashes, signature)
 *   2. model check   : BLAKE3 of the local model file == model_id in the message
 *   3. input check   : the inputs file's tokens hash to the signed input_commit
 *   4. replay        : run the model on the committed inputs, teacher-forced with the
 *                      message's transcript; at every step recompute the emitted vector
 *                      from the model's own logits and compare with the transcript
 *                        EXACT    bit-identical (same backend as the sender)
 *                        TOLERANT within the cross-backend rule below
 *                      cross-backend emission rule (defaults from the M3 sweep, D700 -> CPU, 50 honest msgs):
 *                        FAIL if any step error  > --tol         (5e-3; honest max 2.95e-3)  localized tampering >= 0.5%
 *                        FAIL if the MEDIAN error > --med-tol    (2e-4; honest max 8.8e-5)   distributed tampering >= 0.05%
 *                        FAIL if more than --cnt-max steps have error > --cnt-thr
 *                                                                (15 steps > 3e-4; honest max 10)
 *   5. payload (kvlat): rebuild the KV entries the receiver would consume and compare:
 *                      v3: in the canonical NLKV layout, bit-identical (hash) or numerically,
 *                          globally (relative L2 <= --kv-tol) and per layer for K and V:
 *                          --kv-layer-tol T (one threshold) or --calib file (one per layer, from
 *                          nl_calib over honest audit reports, M8)
 *                      v2: llama.cpp's internal blob read as f16 words (legacy)
 *
 * Tier selection (v3, --tier auto): each message commits to its sender's backend identity
 * (nl_common.h). If it equals this auditor's, the replay must be bit-identical everywhere:
 * any differing step or payload byte fails the message (strict exact tier). Otherwise the
 * tolerant rule applies. --tier exact forces strict mode; --tier tolerant never requires it.
 *
 * Batched messages (M6): messages that shared forward passes (same batch_group) are replayed
 * together, in a context of the same shape, rows in the committed slot order. Missing members
 * are padded with copies so every pass has the committed number of rows. --regroup changes
 * the composition on purpose, to measure batch invariance:
 *   reverse  same members, rows in reverse order
 *   alone    each message replayed in a pass filled with copies of itself
 */
#include "nl_common.h"
#include "nl_batch.h"

static void usage_audit(const char * a0) {
    fprintf(stderr, "usage: %s -m model.gguf --ledger L --inputs I [--ngl N] [-t N] [--tier auto|exact|tolerant] [--report out.csv]\n"
                    "  cross-backend thresholds: [--tol 5e-3] [--med-tol 2e-4] [--cnt-thr 3e-4 --cnt-max 15] [--kv-tol 1e-4]\n"
                    "  per-layer KV: [--kv-layer-tol T] or [--calib file] (from nl_calib)\n"
                    "  batched messages: [--regroup none|reverse|alone]\n"
                    "  --report: per-step emission errors, per-message and per-layer payload errors (threshold/detection curves)\n", a0);
    exit(1);
}

/* relative L2 error between two equal-length blobs read as f16 words (non-finite words skipped) */
static double f16_blob_err(const uint8_t * a, const uint8_t * b, size_t len) {
    double dd = 0, aa = 0;
    for (size_t i = 0; i + 1 < len; i += 2) {
        ggml_fp16_t ha, hb; memcpy(&ha, a + i, 2); memcpy(&hb, b + i, 2);
        float fa = ggml_fp16_to_fp32(ha), fb = ggml_fp16_to_fp32(hb);
        if (!isfinite(fa) || !isfinite(fb)) { if (memcmp(a + i, b + i, 2)) dd += 1e30; continue; }
        double d = (double) fa - fb; dd += d * d; aa += (double) fa * fa;
    }
    return aa > 0 ? sqrt(dd / aa) : (dd > 0 ? INFINITY : 0.0);
}

/* ---------------------------------------------------------------- calibration file (M8) */
typedef struct { int n_layer; double * k, * v; char src[160]; } calib_t;
static void calib_load(const char * path, calib_t * c) {
    FILE * f = fopen(path, "r");
    if (!f) die("cannot open calibration %s", path);
    memset(c, 0, sizeof *c);
    char line[512];
    while (fgets(line, sizeof line, f)) {
        int l; double hm, th; char kind;
        if (sscanf(line, "n_layer %d", &l) == 1) {
            if (l <= 0 || l > 1024) die("calibration: bad n_layer");
            c->n_layer = l; c->k = calloc((size_t) l, sizeof(double)); c->v = calloc((size_t) l, sizeof(double));
            for (int i = 0; i < l; i++) c->k[i] = c->v[i] = -1;
        } else if (sscanf(line, "%c %d %lf %lf", &kind, &l, &hm, &th) == 4 && (kind == 'k' || kind == 'v')) {
            if (!c->n_layer || l < 0 || l >= c->n_layer || th <= 0) die("calibration: bad layer line: %s", line);
            (kind == 'k' ? c->k : c->v)[l] = th;
        }
    }
    fclose(f);
    if (!c->n_layer) die("calibration: no n_layer line");
    for (int i = 0; i < c->n_layer; i++) if (c->k[i] < 0 || c->v[i] < 0) die("calibration: layer %d missing", i);
    snprintf(c->src, sizeof c->src, "%s", path);
}

/* ---------------------------------------------------------------- one message under audit */
typedef struct {
    uint8_t * buf, * ibuf; size_t len, ilen;
    nl_tx_view_t v; uint8_t id[32];
    char verdict[256]; bool pre_failed;
    const int32_t * toks; int nt;
    /* replay results */
    double * errs; uint8_t * ex; int exact, flagged, first_flag; double max_err;
    uint8_t * mypl; size_t mypl_len; bool replayed;
} am_t;

typedef struct {
    engine_t * e; embtab_t * emb; int D, n_vocab, ngl, threads;
    double tol, kv_tol, med_tol, cnt_thr, kv_layer_tol; int cnt_max;
    const char * tier, * regroup; calib_t * cal;
    FILE * rep;
    agent_t A; nl_backend_t be;                    /* unbatched auditor */
    agent_t B; nl_backend_t beB; int b_seqs, b_ctx; nl_kv_llama_info_t kvlB;   /* batched, created on demand */
    int n, n_exact, n_tol, n_fail, n_same, n_inv, n_inv_exact;
    float * x, * row; int * top_id; float * top_p; int cap_k;
} audit_t;

static void need_topk(audit_t * au, int k) {
    if (k > au->cap_k) { au->cap_k = k; free(au->top_id); free(au->top_p); au->top_id = xmalloc(sizeof(int) * (size_t) k); au->top_p = xmalloc(sizeof(float) * (size_t) k); }
}
static void alloc_res(am_t * m) {
    uint32_t n = m->v.hdr->n_steps;
    m->errs = calloc(n ? n : 1, sizeof(double)); m->ex = calloc(n ? n : 1, 1);
    m->exact = m->flagged = 0; m->first_flag = -1; m->max_err = 0;
}
static void record_step(audit_t * au, am_t * m, uint32_t s, const float * mine) {
    const float * xs = m->v.transcript + (size_t) s * au->D;
    if (!memcmp(mine, xs, sizeof(float) * (size_t) au->D)) { m->ex[s] = 1; m->exact++; return; }
    double r = rel_err(xs, mine, au->D);
    m->errs[s] = r;
    if (r > m->max_err) m->max_err = r;
    if (r > au->tol) { m->flagged++; if (m->first_flag < 0) m->first_flag = (int) s; }
}

/* unbatched replay (unchanged since v0.2) */
static void replay_single(audit_t * au, am_t * m) {
    const nl_tx_hdr_t * h = m->v.hdr;
    need_topk(au, (int) h->soft_k); alloc_res(m);
    agent_reset(&au->A);
    llama_set_embeddings(au->A.ctx, true);
    decode_tokens(&au->A, au->e, (const llama_token *) m->toks, m->nt);
    for (uint32_t s = 0; s < h->n_steps; s++) {
        const float * logits = llama_get_logits_ith(au->A.ctx, -1);
        if (!logits) die("no logits");
        soft_embed(au->emb, logits, au->n_vocab, (int) h->soft_k, h->soft_temp, au->x, au->top_id, au->top_p, au->row);
        record_step(au, m, s, au->x);
        decode_embd(&au->A, au->e, m->v.transcript + (size_t) s * au->D);
    }
    llama_set_embeddings(au->A.ctx, false);
    if (h->msg_type == NL_MSG_KVLAT) {
        if (!llama_memory_seq_rm(llama_get_memory(au->A.ctx), 0, (llama_pos) h->strip0, (llama_pos) h->strip1)) die("strip failed");
        if (h->payload_fmt == NL_PAYLOAD_NLKV1) m->mypl = nl_kv_export(&au->A, &m->mypl_len);
        else {
            m->mypl_len = llama_state_seq_get_size(au->A.ctx, 0); m->mypl = xmalloc(m->mypl_len);
            if (llama_state_seq_get_data(au->A.ctx, m->mypl, m->mypl_len, 0) != m->mypl_len) die("kv export failed");
        }
    }
    m->replayed = true;
}

static void ensure_batched(audit_t * au, int seqs, int ctx) {
    if (au->b_seqs == seqs && au->b_ctx == ctx) return;
    if (au->b_seqs) agent_free(&au->B);
    nl_bagent_init(&au->B, au->e, seqs, ctx, au->threads);
    nl_kv_probe(&au->B, au->e, &au->kvlB);
    nl_backend_describe(au->ngl, au->threads, ctx, au->e->n_batch, seqs, &au->kvlB, &au->beB);
    au->b_seqs = seqs; au->b_ctx = ctx;
    fprintf(stderr, "batched replay context: %d sequences x %d; backend %s\n", seqs, ctx, au->beB.brief);
}

/* one batched pass set: rows[r] is the message replayed in row r; record[r] says whether its
 * results count (padding rows and duplicates do not) */
static void replay_rows(audit_t * au, am_t ** rows, const bool * record, int k) {
    const nl_tx_hdr_t * h0 = rows[0]->v.hdr;
    float ** lg = xmalloc(sizeof(float *) * (size_t) k);
    const float ** xr = xmalloc(sizeof(float *) * (size_t) k);
    int * seqs = xmalloc(sizeof(int) * (size_t) k); llama_pos * np = xmalloc(sizeof(llama_pos) * (size_t) k);
    for (int r = 0; r < k; r++) {
        lg[r] = xmalloc(sizeof(float) * (size_t) au->n_vocab); seqs[r] = r;
        need_topk(au, (int) rows[r]->v.hdr->soft_k);
        if (record[r]) alloc_res(rows[r]);
    }
    agent_reset(&au->B);
    llama_set_embeddings(au->B.ctx, true);
    for (int r = 0; r < k; r++) nl_bprefill(&au->B, au->e, r, (const llama_token *) rows[r]->toks, rows[r]->nt, &np[r], lg[r], au->n_vocab);
    for (uint32_t s = 0; s < h0->n_steps; s++) {
        for (int r = 0; r < k; r++) {
            const nl_tx_hdr_t * h = rows[r]->v.hdr;
            if (record[r]) {
                soft_embed(au->emb, lg[r], au->n_vocab, (int) h->soft_k, h->soft_temp, au->x, au->top_id, au->top_p, au->row);
                record_step(au, rows[r], s, au->x);
            }
            xr[r] = rows[r]->v.transcript + (size_t) s * au->D;
        }
        nl_bstep(&au->B, au->e, k, seqs, np, xr, lg, au->n_vocab);
    }
    llama_set_embeddings(au->B.ctx, false);
    for (int r = 0; r < k; r++) {
        if (!record[r]) continue;
        am_t * m = rows[r];
        if (m->v.hdr->msg_type == NL_MSG_KVLAT) {
            if (!llama_memory_seq_rm(llama_get_memory(au->B.ctx), r, (llama_pos) m->v.hdr->strip0, (llama_pos) m->v.hdr->strip1)) die("strip failed");
            m->mypl = nl_kv_export_seq(&au->B, r, &m->mypl_len);
        }
        m->replayed = true;
    }
    for (int r = 0; r < k; r++) free(lg[r]);
    free(lg); free(xr); free(seqs); free(np);
}

static void replay_group(audit_t * au, am_t ** g, int n) {
    /* valid members; the committed shape comes from the first one */
    am_t * first = NULL;
    for (int i = 0; i < n; i++) if (!g[i]->pre_failed) { first = g[i]; break; }
    if (!first) return;
    const nl_tx_hdr_t * h0 = first->v.hdr;
    const int k = (int) h0->batch_n;
    for (int i = 0; i < n; i++) {
        if (g[i]->pre_failed) continue;
        const nl_tx_hdr_t * h = g[i]->v.hdr;
        if (h->batch_seqs != h0->batch_seqs || h->batch_n != h0->batch_n || h->seq_ctx != h0->seq_ctx || h->n_steps != h0->n_steps) {
            snprintf(g[i]->verdict, sizeof g[i]->verdict, "FAIL batch: inconsistent batch composition within group %u", h->batch_group);
            g[i]->pre_failed = true;
        }
    }
    ensure_batched(au, (int) h0->batch_seqs, (int) h0->seq_ctx);
    am_t ** rows = xmalloc(sizeof(am_t *) * (size_t) k); bool * rec = xmalloc((size_t) k);
    if (!strcmp(au->regroup, "alone")) {
        for (int i = 0; i < n; i++) {
            if (g[i]->pre_failed) continue;
            for (int r = 0; r < k; r++) { rows[r] = g[i]; rec[r] = false; }
            rec[g[i]->v.hdr->batch_slot] = true;               /* its own slot; the other rows are copies of it */
            rows[g[i]->v.hdr->batch_slot] = g[i];
            replay_rows(au, rows, rec, k);
        }
    } else {
        for (int r = 0; r < k; r++) { rows[r] = NULL; rec[r] = false; }
        for (int i = 0; i < n; i++) {
            if (g[i]->pre_failed) continue;
            int slot = (int) g[i]->v.hdr->batch_slot;
            if (!strcmp(au->regroup, "reverse")) slot = k - 1 - slot;
            if (rows[slot]) { snprintf(g[i]->verdict, sizeof g[i]->verdict, "FAIL batch: two messages claim slot %u", g[i]->v.hdr->batch_slot); g[i]->pre_failed = true; continue; }
            rows[slot] = g[i]; rec[slot] = true;
        }
        for (int r = 0; r < k; r++) if (!rows[r]) rows[r] = first;  /* pad: committed shape, values of a member */
        replay_rows(au, rows, rec, k);
    }
    free(rows); free(rec);
}

/* ---------------------------------------------------------------- verdict for one message */
static void judge(audit_t * au, am_t * m) {
    if (m->pre_failed) goto done;
    {
    const nl_tx_hdr_t * h = m->v.hdr;
    const bool batched = h->version >= 3 && h->batch_seqs > 1;
    const nl_backend_t * mine = batched ? &au->beB : &au->be;
    bool same_backend = h->version >= 3 && !memcmp(h->backend_id, mine->id, NL_HASH);
    bool strict = !strcmp(au->tier, "exact") || (!strcmp(au->tier, "auto") && same_backend);
    if (same_backend) au->n_same++;
    FILE * rep = au->rep; const int n = au->n;
    if (rep) for (uint32_t s = 0; s < h->n_steps; s++) {
        if (m->ex[s]) fprintf(rep, "e,%d,%u,1,0\n", n, s); else fprintf(rep, "e,%d,%u,0,%.6e\n", n, s, m->errs[s]);
    }

    int payload_state = 0;   /* 0 none, 1 bit-identical, 2 within tolerance, -1 mismatch */
    double kv_err = 0, kv_worst = 0; int worst_l = -1; char worst_kind = '-';
    if (h->msg_type == NL_MSG_KVLAT) {
        if (h->payload_fmt == NL_PAYLOAD_NLKV1) {
            uint8_t ph[32]; nl_blake3(m->mypl, m->mypl_len, ph);
            if (m->mypl_len == h->payload_len && !memcmp(ph, h->payload_hash, 32)) payload_state = 1;
            else {
                nl_kv_view_t me, theirs; const char * kerr;
                if (nl_kv_parse(m->mypl, m->mypl_len, &me, &kerr)) die("own payload: %s", kerr);
                if (nl_kv_parse(m->v.payload, h->payload_len, &theirs, &kerr)) { payload_state = -1; kv_err = INFINITY; }
                else {
                    uint32_t L = theirs.hdr->n_layer;
                    double * lk = xmalloc(sizeof(double) * L), * lv = xmalloc(sizeof(double) * L);
                    if (nl_kv_compare(&theirs, &me, &kv_err, lk, lv, &kv_worst)) { payload_state = -1; kv_err = INFINITY; }
                    else {
                        if (au->cal && (int) L != au->cal->n_layer) die("calibration is for %d layers, payload has %u", au->cal->n_layer, L);
                        double worst_ratio = 0;                 /* largest error / threshold over layers */
                        for (uint32_t l = 0; l < L; l++) {
                            double tk = au->cal ? au->cal->k[l] : au->kv_layer_tol, tv = au->cal ? au->cal->v[l] : au->kv_layer_tol;
                            if (tk > 0 && lk[l] / tk > worst_ratio) { worst_ratio = lk[l] / tk; worst_l = (int) l; worst_kind = 'K'; }
                            if (tv > 0 && lv[l] / tv > worst_ratio) { worst_ratio = lv[l] / tv; worst_l = (int) l; worst_kind = 'V'; }
                        }
                        bool layer_bad = worst_ratio > 1.0;
                        if (worst_l < 0) for (uint32_t l = 0; l < L; l++) {            /* no thresholds: name the worst layer */
                            if (lk[l] == kv_worst) { worst_l = (int) l; worst_kind = 'K'; }
                            if (lv[l] == kv_worst) { worst_l = (int) l; worst_kind = 'V'; }
                        }
                        payload_state = (kv_err <= au->kv_tol && !layer_bad) ? 2 : -1;
                        if (rep) for (uint32_t l = 0; l < L; l++) fprintf(rep, "lk,%d,%u,0,%.6e\nlv,%d,%u,0,%.6e\n", n, l, lk[l], n, l, lv[l]);
                    }
                    free(lk); free(lv);
                    nl_kv_view_free(&theirs);
                }
                nl_kv_view_free(&me);
            }
        } else {                                       /* v2 message: llama.cpp internal blob */
            uint8_t ph[32]; nl_blake3(m->mypl, m->mypl_len, ph);
            if (m->mypl_len == h->payload_len && !memcmp(ph, h->payload_hash, 32)) payload_state = 1;
            else if (m->mypl_len != h->payload_len) { payload_state = -1; kv_err = INFINITY; }
            else { kv_err = f16_blob_err(m->v.payload, m->mypl, m->mypl_len); payload_state = kv_err <= au->kv_tol ? 2 : -1; }
        }
        if (rep) fprintf(rep, "p,%d,-1,%d,%.6e\n", n, payload_state == 1, payload_state == 1 ? 0.0 : kv_err);
    }

    bool all_exact = m->exact == (int) h->n_steps;
    int above = 0; double med = 0;
    if (h->n_steps) {
        for (uint32_t s = 0; s < h->n_steps; s++) if (m->errs[s] > au->cnt_thr) above++;
        double * tmp = xmalloc(sizeof(double) * h->n_steps);
        memcpy(tmp, m->errs, sizeof(double) * h->n_steps);
        for (uint32_t i = 1; i < h->n_steps; i++) { double t = tmp[i]; int j = (int) i - 1; while (j >= 0 && tmp[j] > t) { tmp[j + 1] = tmp[j]; j--; } tmp[j + 1] = t; }
        med = (h->n_steps % 2) ? tmp[h->n_steps / 2] : 0.5 * (tmp[h->n_steps / 2 - 1] + tmp[h->n_steps / 2]);
        free(tmp);
    }
    if (batched && strcmp(au->regroup, "none")) {                     /* batch-invariance experiment */
        au->n_inv++;
        if (all_exact && (h->msg_type != NL_MSG_KVLAT || payload_state == 1)) au->n_inv_exact++;
    }
    char lay[48] = "";
    if (worst_l >= 0) snprintf(lay, sizeof lay, " in %c%d", worst_kind, worst_l);
    char * verdict = m->verdict; const size_t vs = sizeof m->verdict;
    const char * how = same_backend ? (batched ? "same backend, batched" : "same backend") : "forced";
    if (strict && (!all_exact || (h->msg_type == NL_MSG_KVLAT && payload_state != 1))) {
        if (!all_exact)
            snprintf(verdict, vs, "FAIL exact tier (%s): %d/%u steps differ from the replay (max err %.1e)%s",
                     how, (int) h->n_steps - m->exact, h->n_steps, m->max_err,
                     (h->msg_type == NL_MSG_KVLAT && payload_state != 1) ? ", payload differs" : "");
        else
            snprintf(verdict, vs, "FAIL exact tier (%s): payload differs from the replay (err %.1e, worst layer %.1e%s)",
                     how, kv_err, kv_worst, lay);
    }
    else if (m->flagged)
        snprintf(verdict, vs, "FAIL emission (step test): %d/%u steps above %.1e (first step %d, max err %.1e)",
                 m->flagged, h->n_steps, au->tol, m->first_flag, m->max_err);
    else if (med > au->med_tol)
        snprintf(verdict, vs, "FAIL emission (median test): median step error %.1e > %.1e", med, au->med_tol);
    else if (above > au->cnt_max)
        snprintf(verdict, vs, "FAIL emission (count test): %d/%u steps above %.1e (allowed %d)", above, h->n_steps, au->cnt_thr, au->cnt_max);
    else if (payload_state == -1)
        snprintf(verdict, vs, "FAIL payload: KV payload is not what the committed computation produces (err %.1e, worst layer %.1e%s)", kv_err, kv_worst, lay);
    else if (all_exact && payload_state != 2)
        snprintf(verdict, vs, "PASS exact tier%s: all %u steps bit-identical%s", same_backend ? (batched ? " (same backend, batched)" : " (same backend)") : "",
                 h->n_steps, payload_state == 1 ? ", payload bit-identical" : "");
    else {
        char pbuf[80] = "";
        if (payload_state == 1) snprintf(pbuf, sizeof pbuf, ", payload bit-identical");
        else if (payload_state == 2) snprintf(pbuf, sizeof pbuf, ", payload err %.1e (worst layer %.1e)", kv_err, kv_worst);
        snprintf(verdict, vs, "PASS tolerant tier: %d/%u steps exact, max err %.1e, median %.1e, %d steps > %.0e%s",
                 m->exact, h->n_steps, m->max_err, med, above, au->cnt_thr, pbuf);
    }
    }
done:
    if (au->rep && strncmp(m->verdict, "PASS", 4) && strncmp(m->verdict, "FAIL emission", 13) && strncmp(m->verdict, "FAIL payload", 12) && strncmp(m->verdict, "FAIL exact", 10))
        fprintf(au->rep, "x,%d,-1,0,inf\n", au->n);
    if (!strncmp(m->verdict, "PASS exact", 10)) au->n_exact++;
    else if (!strncmp(m->verdict, "PASS tol", 8)) au->n_tol++;
    else au->n_fail++;
    printf("#%-3d %s\n", au->n, m->verdict);
    au->n++;
}

static void free_msg(am_t * m) { free(m->buf); free(m->ibuf); free(m->errs); free(m->ex); free(m->mypl); free(m); }

static void flush_group(audit_t * au, am_t ** g, int n) {
    if (n == 0) return;
    bool batched = g[0]->v.hdr && g[0]->v.hdr->version >= 3 && g[0]->v.hdr->batch_seqs > 1;
    if (batched) replay_group(au, g, n);
    else for (int i = 0; i < n; i++) if (!g[i]->pre_failed) replay_single(au, g[i]);
    for (int i = 0; i < n; i++) {
        if (!g[i]->pre_failed && !g[i]->replayed) { snprintf(g[i]->verdict, sizeof g[i]->verdict, "FAIL batch: not replayed"); g[i]->pre_failed = true; }
        judge(au, g[i]);
        free_msg(g[i]);
    }
}

int main(int argc, char ** argv) {
    const char * model_path = NULL, * ledger_path = NULL, * inputs_path = NULL, * report_path = NULL, * calib_path = NULL;
    audit_t au; memset(&au, 0, sizeof au);
    au.ngl = 99; au.threads = 8; au.tol = 5e-3; au.kv_tol = 1e-4; au.med_tol = 2e-4; au.cnt_thr = 3e-4; au.cnt_max = 15;
    au.tier = "auto"; au.regroup = "none";
    for (int i = 1; i < argc; i++) {
        const char * a = argv[i];
        #define NEXT() ((i + 1 < argc) ? argv[++i] : (usage_audit(argv[0]), ""))
        if      (!strcmp(a, "-m")) model_path = NEXT();
        else if (!strcmp(a, "--ledger")) ledger_path = NEXT();
        else if (!strcmp(a, "--inputs")) inputs_path = NEXT();
        else if (!strcmp(a, "--ngl")) au.ngl = atoi(NEXT());
        else if (!strcmp(a, "-t")) au.threads = atoi(NEXT());
        else if (!strcmp(a, "--tol")) au.tol = atof(NEXT());
        else if (!strcmp(a, "--kv-tol")) au.kv_tol = atof(NEXT());
        else if (!strcmp(a, "--med-tol")) au.med_tol = atof(NEXT());
        else if (!strcmp(a, "--cnt-thr")) au.cnt_thr = atof(NEXT());
        else if (!strcmp(a, "--cnt-max")) au.cnt_max = atoi(NEXT());
        else if (!strcmp(a, "--report")) report_path = NEXT();
        else if (!strcmp(a, "--tier")) au.tier = NEXT();
        else if (!strcmp(a, "--kv-layer-tol")) au.kv_layer_tol = atof(NEXT());
        else if (!strcmp(a, "--calib")) calib_path = NEXT();
        else if (!strcmp(a, "--regroup")) au.regroup = NEXT();
        else if (!strcmp(a, "-v")) g_verbose = true;
        else usage_audit(argv[0]);
        #undef NEXT
    }
    if (!model_path || !ledger_path || !inputs_path || au.tol <= 0) usage_audit(argv[0]);
    if (strcmp(au.tier, "auto") && strcmp(au.tier, "exact") && strcmp(au.tier, "tolerant")) usage_audit(argv[0]);
    if (strcmp(au.regroup, "none") && strcmp(au.regroup, "reverse") && strcmp(au.regroup, "alone")) usage_audit(argv[0]);
    calib_t cal;
    if (calib_path) { calib_load(calib_path, &cal); au.cal = &cal; }

    double t0 = now_ms();
    uint8_t local_id[NL_HASH];
    if (nl_file_id(model_path, local_id)) die("cannot hash model file");
    fprintf(stderr, "local model hashed in %.1f s\n", (now_ms() - t0) / 1e3);
    engine_t e; nl_engine_open(&e, model_path, au.ngl);
    embtab_t emb; embtab_load(model_path, true, &emb);
    au.e = &e; au.emb = &emb; au.D = e.n_embd_in; au.n_vocab = llama_vocab_n_tokens(e.vocab);
    const int N_CTX = 4096;
    agent_init(&au.A, &e, N_CTX, au.threads);
    nl_kv_llama_info_t kvl; nl_kv_probe(&au.A, &e, &kvl);
    nl_backend_describe(au.ngl, au.threads, N_CTX, e.n_batch, 1, &kvl, &au.be);
    char bhex[65]; nl_hex(au.be.id, 32, bhex);
    fprintf(stderr, "auditor backend %.16s...  %s\n", bhex, au.be.brief);
    if (g_verbose) fprintf(stderr, "backend descriptor: %s\n", au.be.full);
    fprintf(stderr, "tier %s | tolerant rule: step %.1e, median %.1e, >%d steps above %.1e | payload %.1e%s%s%s\n",
            au.tier, au.tol, au.med_tol, au.cnt_max, au.cnt_thr, au.kv_tol,
            au.cal ? " | per-layer calibration " : (au.kv_layer_tol > 0 ? " (and per layer)" : ""), au.cal ? au.cal->src : "",
            strcmp(au.regroup, "none") ? " | REGROUPED replay (batch-invariance test)" : "");
    au.x = xmalloc(sizeof(float) * (size_t) au.D); au.row = xmalloc(sizeof(float) * (size_t) au.D);

    FILE * lf = fopen(ledger_path, "rb"), * inf = fopen(inputs_path, "rb");
    if (!lf || !inf) die("cannot open ledger/inputs");
    if (report_path) {
        au.rep = fopen(report_path, "w");
        if (!au.rep) die("cannot write %s", report_path);
        fprintf(au.rep, "kind,msg,step,exact,err\n");     /* e = emission step, p = payload, lk/lv = per layer, x = failed before replay */
    }

    am_t ** grp = NULL; int gn = 0, gcap = 0; int64_t gkey = -2;
    size_t len; const char * err = NULL, * ierr = NULL; uint8_t * buf;
    while ((buf = nl_ledger_next(lf, &len, &err))) {
        am_t * m = calloc(1, sizeof *m);
        m->buf = buf; m->len = len;
        m->ibuf = nl_ledger_next(inf, &m->ilen, &ierr);
        const char * why = NULL;
        int64_t key = -1;                               /* -1: replay on its own */
        if (nl_tx_parse(buf, len, &m->v, &why) || nl_tx_verify(&m->v, &why)) {
            m->v.hdr = NULL;
            snprintf(m->verdict, sizeof m->verdict, "FAIL transport: %s", why); m->pre_failed = true;
        } else {
            const nl_tx_hdr_t * h = m->v.hdr;
            nl_tx_id(h, m->id);
            int32_t nt = -1;
            if (memcmp(h->model_id, local_id, 32)) { snprintf(m->verdict, sizeof m->verdict, "FAIL model: message was made with a different model file"); m->pre_failed = true; }
            else if ((int) h->n_embd != au.D) { snprintf(m->verdict, sizeof m->verdict, "FAIL model: width mismatch"); m->pre_failed = true; }
            else if (!m->ibuf || m->ilen < NL_HASH + 4 || memcmp(m->ibuf, m->id, 32)) { snprintf(m->verdict, sizeof m->verdict, "FAIL inputs: no inputs record for this message"); m->pre_failed = true; }
            else {
                memcpy(&nt, m->ibuf + NL_HASH, 4);
                if (nt < 0 || m->ilen != NL_HASH + 4 + sizeof(int32_t) * (size_t) nt || (uint32_t) nt != h->n_input_tokens) { snprintf(m->verdict, sizeof m->verdict, "FAIL inputs: malformed record"); m->pre_failed = true; }
                else {
                    m->toks = (const int32_t *)(m->ibuf + NL_HASH + 4); m->nt = nt;
                    uint8_t ic[32]; nl_input_commit(m->toks, (uint32_t) nt, m->v.parents, h->n_parents, ic);
                    if (memcmp(ic, h->input_commit, 32)) { snprintf(m->verdict, sizeof m->verdict, "FAIL inputs: tokens do not match the signed commitment"); m->pre_failed = true; }
                }
            }
            if (h->version >= 3 && h->batch_seqs > 1) key = (int64_t) h->batch_group;   /* even if it failed: keeps its group whole */
        }
        if (key < 0 || key != gkey) { flush_group(&au, grp, gn); gn = 0; }
        if (gn == gcap) { gcap = gcap ? 2 * gcap : 16; grp = realloc(grp, sizeof *grp * (size_t) gcap); }
        grp[gn++] = m; gkey = key;
        if (key < 0) { flush_group(&au, grp, gn); gn = 0; gkey = -2; }
    }
    flush_group(&au, grp, gn);
    free(grp);
    if (err) { printf("ledger error after record %d: %s\n", au.n, err); au.n_fail++; }
    fclose(lf); fclose(inf);
    if (au.rep) fclose(au.rep);
    printf("\n%d messages (%d from this auditor's backend): %d PASS exact, %d PASS tolerant, %d FAIL  ->  %s\n",
           au.n, au.n_same, au.n_exact, au.n_tol, au.n_fail, au.n_fail ? "AUDIT FAIL" : "AUDIT OK");
    if (au.n_inv) printf("batch invariance (--regroup %s): %d/%d batched messages bit-identical to the sender's passes\n",
                         au.regroup, au.n_inv_exact, au.n_inv);

    free(au.x); free(au.row); free(au.top_id); free(au.top_p);
    if (au.cal) { free(cal.k); free(cal.v); }
    agent_free(&au.A); if (au.b_seqs) agent_free(&au.B);
    llama_model_free(e.model); free(emb.data); llama_backend_free();
    return au.n_fail ? 2 : 0;
}
