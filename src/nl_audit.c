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
 *                          globally (relative L2 <= --kv-tol) and per layer for K and V
 *                          (reported; enforced with --kv-layer-tol once calibrated)
 *                      v2: llama.cpp's internal blob read as f16 words (legacy)
 *
 * Tier selection (v3, --tier auto): each message commits to its sender's backend identity
 * (nl_common.h). If it equals this auditor's, the replay must be bit-identical everywhere:
 * any differing step or payload byte fails the message (strict exact tier), which closes the
 * cross-backend gap for small, localized tampering. Otherwise the tolerant rule applies.
 * --tier exact forces strict mode; --tier tolerant never requires exactness.
 */
#include "nl_common.h"

static void usage_audit(const char * a0) {
    fprintf(stderr, "usage: %s -m model.gguf --ledger L --inputs I [--ngl N] [-t N] [--tier auto|exact|tolerant] [--report out.csv]\n"
                    "  cross-backend thresholds: [--tol 5e-3] [--med-tol 2e-4] [--cnt-thr 3e-4 --cnt-max 15] [--kv-tol 1e-4] [--kv-layer-tol off]\n"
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

int main(int argc, char ** argv) {
    const char * model_path = NULL, * ledger_path = NULL, * inputs_path = NULL, * report_path = NULL;
    int ngl = 99, threads = 8; double tol = 5e-3, kv_tol = 1e-4, med_tol = 2e-4, cnt_thr = 3e-4, kv_layer_tol = 0; int cnt_max = 15;
    const char * tier = "auto";
    for (int i = 1; i < argc; i++) {
        const char * a = argv[i];
        #define NEXT() ((i + 1 < argc) ? argv[++i] : (usage_audit(argv[0]), ""))
        if      (!strcmp(a, "-m")) model_path = NEXT();
        else if (!strcmp(a, "--ledger")) ledger_path = NEXT();
        else if (!strcmp(a, "--inputs")) inputs_path = NEXT();
        else if (!strcmp(a, "--ngl")) ngl = atoi(NEXT());
        else if (!strcmp(a, "-t")) threads = atoi(NEXT());
        else if (!strcmp(a, "--tol")) tol = atof(NEXT());
        else if (!strcmp(a, "--kv-tol")) kv_tol = atof(NEXT());
        else if (!strcmp(a, "--med-tol")) med_tol = atof(NEXT());
        else if (!strcmp(a, "--cnt-thr")) cnt_thr = atof(NEXT());
        else if (!strcmp(a, "--cnt-max")) cnt_max = atoi(NEXT());
        else if (!strcmp(a, "--report")) report_path = NEXT();
        else if (!strcmp(a, "--tier")) tier = NEXT();
        else if (!strcmp(a, "--kv-layer-tol")) kv_layer_tol = atof(NEXT());
        else if (!strcmp(a, "-v")) g_verbose = true;
        else usage_audit(argv[0]);
        #undef NEXT
    }
    if (!model_path || !ledger_path || !inputs_path || tol <= 0) usage_audit(argv[0]);
    if (strcmp(tier, "auto") && strcmp(tier, "exact") && strcmp(tier, "tolerant")) usage_audit(argv[0]);

    double t0 = now_ms();
    uint8_t local_id[NL_HASH];
    if (nl_file_id(model_path, local_id)) die("cannot hash model file");
    fprintf(stderr, "local model hashed in %.1f s\n", (now_ms() - t0) / 1e3);
    engine_t e; nl_engine_open(&e, model_path, ngl);
    embtab_t emb; embtab_load(model_path, true, &emb);
    const int D = e.n_embd_in, n_vocab = llama_vocab_n_tokens(e.vocab);
    const int N_CTX = 4096;
    agent_t A; agent_init(&A, &e, N_CTX, threads);
    nl_kv_llama_info_t kvl; nl_kv_probe(&A, &e, &kvl);
    nl_backend_t be; nl_backend_describe(ngl, threads, N_CTX, e.n_batch, &kvl, &be);
    char bhex[65]; nl_hex(be.id, 32, bhex);
    fprintf(stderr, "auditor backend %.16s...  %s\n", bhex, be.brief);
    if (g_verbose) fprintf(stderr, "backend descriptor: %s\n", be.full);
    fprintf(stderr, "tier %s | tolerant rule: step %.1e, median %.1e, >%d steps above %.1e | payload %.1e%s\n",
            tier, tol, med_tol, cnt_max, cnt_thr, kv_tol, kv_layer_tol > 0 ? " (and per layer)" : "");

    FILE * lf = fopen(ledger_path, "rb"), * inf = fopen(inputs_path, "rb");
    if (!lf || !inf) die("cannot open ledger/inputs");
    FILE * rep = NULL;
    if (report_path) {
        rep = fopen(report_path, "w");
        if (!rep) die("cannot write %s", report_path);
        fprintf(rep, "kind,msg,step,exact,err\n");     /* kind: e = emission step, p = payload, x = message failed before replay */
    }

    int n = 0, n_exact = 0, n_tol = 0, n_fail = 0, n_same = 0;
    double * lk = NULL, * lv = NULL; uint32_t cap_l = 0;
    size_t len, ilen; const char * err = NULL, * ierr = NULL;
    uint8_t * buf, * ibuf;
    float * x = xmalloc(sizeof(float) * (size_t) D), * row = xmalloc(sizeof(float) * (size_t) D);
    int cap_k = 0; int * top_id = NULL; float * top_p = NULL;
    int cap_s = 0; double * errs = NULL;

    while ((buf = nl_ledger_next(lf, &len, &err))) {
        ibuf = nl_ledger_next(inf, &ilen, &ierr);
        nl_tx_view_t v; const char * why = NULL;
        char verdict[224] = "";
        uint8_t id[32];
        if (nl_tx_parse(buf, len, &v, &why) || nl_tx_verify(&v, &why)) {
            snprintf(verdict, sizeof verdict, "FAIL transport: %s", why);
            goto done;
        }
        const nl_tx_hdr_t * h = v.hdr;
        nl_tx_id(h, id);
        if (memcmp(h->model_id, local_id, 32)) { snprintf(verdict, sizeof verdict, "FAIL model: message was made with a different model file"); goto done; }
        if ((int) h->n_embd != D) { snprintf(verdict, sizeof verdict, "FAIL model: width mismatch"); goto done; }
        if (!ibuf || ilen < NL_HASH + 4 || memcmp(ibuf, id, 32)) { snprintf(verdict, sizeof verdict, "FAIL inputs: no inputs record for this message"); goto done; }
        int32_t nt; memcpy(&nt, ibuf + NL_HASH, 4);
        if (nt < 0 || ilen != NL_HASH + 4 + sizeof(int32_t) * (size_t) nt || (uint32_t) nt != h->n_input_tokens) { snprintf(verdict, sizeof verdict, "FAIL inputs: malformed record"); goto done; }
        const int32_t * toks = (const int32_t *)(ibuf + NL_HASH + 4);
        uint8_t ic[32]; nl_input_commit(toks, (uint32_t) nt, v.parents, h->n_parents, ic);
        if (memcmp(ic, h->input_commit, 32)) { snprintf(verdict, sizeof verdict, "FAIL inputs: tokens do not match the signed commitment"); goto done; }

        if ((int) h->soft_k > cap_k) { cap_k = (int) h->soft_k; free(top_id); free(top_p); top_id = xmalloc(sizeof(int) * (size_t) cap_k); top_p = xmalloc(sizeof(float) * (size_t) cap_k); }

        if ((int) h->n_steps > cap_s) { cap_s = (int) h->n_steps; free(errs); errs = xmalloc(sizeof(double) * (size_t) cap_s); }
        bool same_backend = h->version >= 3 && !memcmp(h->backend_id, be.id, NL_HASH);
        bool strict = !strcmp(tier, "exact") || (!strcmp(tier, "auto") && same_backend);
        if (same_backend) n_same++;
        /* replay, teacher-forced with the transcript */
        agent_reset(&A);
        llama_set_embeddings(A.ctx, true);
        decode_tokens(&A, &e, (const llama_token *) toks, nt);
        int exact = 0, flagged = 0, first_flag = -1; double max_err = 0;
        for (uint32_t s = 0; s < h->n_steps; s++) {
            const float * logits = llama_get_logits_ith(A.ctx, -1);
            if (!logits) die("no logits");
            soft_embed(&emb, logits, n_vocab, (int) h->soft_k, h->soft_temp, x, top_id, top_p, row);
            const float * xs = v.transcript + (size_t) s * D;
            errs[s] = 0.0;
            if (!memcmp(x, xs, sizeof(float) * (size_t) D)) {
                exact++;
                if (rep) fprintf(rep, "e,%d,%u,1,0\n", n, s);
            } else {
                double r = rel_err(xs, x, D);
                errs[s] = r;
                if (r > max_err) max_err = r;
                if (r > tol) { flagged++; if (first_flag < 0) first_flag = (int) s; }
                if (rep) fprintf(rep, "e,%d,%u,0,%.6e\n", n, s, r);
            }
            decode_embd(&A, &e, xs);               /* feed what the sender committed */
        }
        llama_set_embeddings(A.ctx, false);

        int payload_state = 0;   /* 0 none, 1 bit-identical, 2 within tolerance, -1 mismatch */
        double kv_err = 0, kv_worst = 0;
        if (h->msg_type == NL_MSG_KVLAT) {
            if (!llama_memory_seq_rm(llama_get_memory(A.ctx), 0, (llama_pos) h->strip0, (llama_pos) h->strip1)) die("strip failed");
            if (h->payload_fmt == NL_PAYLOAD_NLKV1) {
                size_t pl; uint8_t * pb = nl_kv_export(&A, &pl);
                uint8_t ph[32]; nl_blake3(pb, pl, ph);
                if (pl == h->payload_len && !memcmp(ph, h->payload_hash, 32)) payload_state = 1;
                else {
                    nl_kv_view_t mine, theirs; const char * kerr;
                    if (nl_kv_parse(pb, pl, &mine, &kerr)) die("own payload: %s", kerr);
                    if (nl_kv_parse(v.payload, h->payload_len, &theirs, &kerr)) { payload_state = -1; kv_err = INFINITY; }
                    else {
                        if (theirs.hdr->n_layer > cap_l) { cap_l = theirs.hdr->n_layer; free(lk); free(lv); lk = xmalloc(sizeof(double) * cap_l); lv = xmalloc(sizeof(double) * cap_l); }
                        if (nl_kv_compare(&theirs, &mine, &kv_err, lk, lv, &kv_worst)) { payload_state = -1; kv_err = INFINITY; }
                        else {
                            payload_state = (kv_err <= kv_tol && (kv_layer_tol <= 0 || kv_worst <= kv_layer_tol)) ? 2 : -1;
                            if (rep) for (uint32_t l = 0; l < theirs.hdr->n_layer; l++) fprintf(rep, "lk,%d,%u,0,%.6e\nlv,%d,%u,0,%.6e\n", n, l, lk[l], n, l, lv[l]);
                        }
                        nl_kv_view_free(&theirs);
                    }
                    nl_kv_view_free(&mine);
                }
                free(pb);
            } else {                                   /* v2 message: llama.cpp internal blob */
                size_t pl = llama_state_seq_get_size(A.ctx, 0);
                uint8_t * pb = xmalloc(pl);
                if (llama_state_seq_get_data(A.ctx, pb, pl, 0) != pl) die("kv export failed");
                uint8_t ph[32]; nl_blake3(pb, pl, ph);
                if (pl == h->payload_len && !memcmp(ph, h->payload_hash, 32)) payload_state = 1;
                else if (pl != h->payload_len) { payload_state = -1; kv_err = INFINITY; }
                else { kv_err = f16_blob_err(v.payload, pb, pl); payload_state = kv_err <= kv_tol ? 2 : -1; }
                free(pb);
            }
            if (rep) fprintf(rep, "p,%d,-1,%d,%.6e\n", n, payload_state == 1, payload_state == 1 ? 0.0 : kv_err);
        }

        bool all_exact = exact == (int) h->n_steps;
        /* whole-message tests: honest cross-backend drift is spiky, a liar's error is steady */
        int above = 0; double med = 0;
        if (h->n_steps) {
            for (uint32_t s = 0; s < h->n_steps; s++) if (errs[s] > cnt_thr) above++;
            double * tmp = xmalloc(sizeof(double) * h->n_steps);
            memcpy(tmp, errs, sizeof(double) * h->n_steps);
            for (uint32_t i = 1; i < h->n_steps; i++) { double t = tmp[i]; int j = (int) i - 1; while (j >= 0 && tmp[j] > t) { tmp[j + 1] = tmp[j]; j--; } tmp[j + 1] = t; }
            med = (h->n_steps % 2) ? tmp[h->n_steps / 2] : 0.5 * (tmp[h->n_steps / 2 - 1] + tmp[h->n_steps / 2]);
            free(tmp);
        }
        if (strict && (!all_exact || (h->msg_type == NL_MSG_KVLAT && payload_state != 1))) {
            if (!all_exact)
                snprintf(verdict, sizeof verdict, "FAIL exact tier (%s): %d/%u steps differ from the replay (max err %.1e)%s",
                         same_backend ? "same backend" : "forced", (int) h->n_steps - exact, h->n_steps, max_err,
                         (h->msg_type == NL_MSG_KVLAT && payload_state != 1) ? ", payload differs" : "");
            else
                snprintf(verdict, sizeof verdict, "FAIL exact tier (%s): payload differs from the replay (err %.1e, worst layer %.1e)",
                         same_backend ? "same backend" : "forced", kv_err, kv_worst);
        }
        else if (flagged)
            snprintf(verdict, sizeof verdict, "FAIL emission (step test): %d/%u steps above %.1e (first step %d, max err %.1e)",
                     flagged, h->n_steps, tol, first_flag, max_err);
        else if (med > med_tol)
            snprintf(verdict, sizeof verdict, "FAIL emission (median test): median step error %.1e > %.1e", med, med_tol);
        else if (above > cnt_max)
            snprintf(verdict, sizeof verdict, "FAIL emission (count test): %d/%u steps above %.1e (allowed %d)", above, h->n_steps, cnt_thr, cnt_max);
        else if (payload_state == -1)
            snprintf(verdict, sizeof verdict, "FAIL payload: KV payload is not what the committed computation produces (err %.1e, worst layer %.1e)", kv_err, kv_worst);
        else if (all_exact && payload_state != 2)
            snprintf(verdict, sizeof verdict, "PASS exact tier%s: all %u steps bit-identical%s", same_backend ? " (same backend)" : "",
                     h->n_steps, payload_state == 1 ? ", payload bit-identical" : "");
        else {
            char pbuf[64] = "";
            if (payload_state == 1) snprintf(pbuf, sizeof pbuf, ", payload bit-identical");
            else if (payload_state == 2) snprintf(pbuf, sizeof pbuf, ", payload err %.1e (worst layer %.1e)", kv_err, kv_worst);
            snprintf(verdict, sizeof verdict, "PASS tolerant tier: %d/%u steps exact, max err %.1e, median %.1e, %d steps > %.0e%s",
                     exact, h->n_steps, max_err, med, above, cnt_thr, pbuf);
        }
    done:
        if (rep && strncmp(verdict, "PASS", 4) && strncmp(verdict, "FAIL emission", 13) && strncmp(verdict, "FAIL payload", 12) && strncmp(verdict, "FAIL exact", 10))
            fprintf(rep, "x,%d,-1,0,inf\n", n);
        if (!strncmp(verdict, "PASS exact", 10)) n_exact++;
        else if (!strncmp(verdict, "PASS tol", 8)) n_tol++;
        else n_fail++;
        printf("#%-3d %s\n", n, verdict);
        n++; free(buf); free(ibuf);
    }
    if (err) { printf("ledger error after record %d: %s\n", n, err); n_fail++; }
    fclose(lf); fclose(inf);
    if (rep) fclose(rep);
    printf("\n%d messages (%d from this auditor's backend): %d PASS exact, %d PASS tolerant, %d FAIL  ->  %s\n",
           n, n_same, n_exact, n_tol, n_fail, n_fail ? "AUDIT FAIL" : "AUDIT OK");

    free(x); free(row); free(top_id); free(top_p); free(errs); free(lk); free(lv);
    agent_free(&A); llama_model_free(e.model); free(emb.data); llama_backend_free();
    return n_fail ? 2 : 0;
}
