/* nl_inspect.c: soft-token inspector for latent messages (M7).
 *
 * Replay proves a message was honestly computed from its committed inputs; it cannot say
 * whether the content is acceptable. Training-free soft-token latents can be read back: each
 * emitted vector is a probability-weighted mixture of real input embeddings,
 *     x_t = sum_j p_j E[j]   (top-k tokens of the sender's logits)
 * so a message decodes into a sequence of token mixtures, a readable trace of what the sender
 * "thought" in silence.
 *
 *   --mode replay   exact: re-run the sender's model on the committed inputs (teacher-forced,
 *                   as nl_audit does) and read the mixture at every step from the logits.
 *                   Also reports whether each recomputed vector matches the transcript.
 *   --mode fast     no inputs, no forward pass: recover each mixture from the transmitted
 *                   vector alone (cosine candidates over the embedding table, then a
 *                   non-negative least-squares fit). Approximate; reports the fit error.
 *
 * Output per message: the gist (the top token of every step, concatenated), the first steps'
 * mixtures, mean entropy in nats and effective tokens per step (exp H), and content flags
 * from --deny (one term per line, case-insensitive, matched against the gist and against
 * every step's top tokens). --json writes one JSON object per message.
 *
 *   ./nl_inspect -m model.gguf --ledger L [--inputs I] [--mode replay|fast] [--show 8] [--top 5]
 *                [--deny words.txt] [--json out.jsonl] [-t threads] [--ngl N]
 * Exit code 3 if any message is flagged.
 *
 *   ./nl_inspect -m model.gguf --selftest 200 [-t threads]
 * checks fast mode itself: builds known mixtures of 1-5 real embedding rows (weights concentrated
 * like real soft tokens), decodes them, and reports how often the top token and the whole support
 * are recovered.
 */
#include "nl_common.h"
#include <ctype.h>
#include <pthread.h>

static void usage_inspect(const char * a0) {
    fprintf(stderr, "usage: %s -m model.gguf --ledger L [--inputs I] [--mode replay|fast] [--show 8] [--top 5]\n"
                    "          [--deny words.txt] [--json out.jsonl] [-t threads] [--ngl N]\n", a0);
    exit(1);
}

/* ------------------------------------------------------------- fast mode: decode from x */
typedef struct {
    const float * E; const float * inv_norm; int64_t n_rows; int D;
    const float * x; int64_t r0, r1; float * score;
} dot_job_t;
static void * dot_worker(void * p) {
    dot_job_t * j = p;
    for (int64_t r = j->r0; r < j->r1; r++) {
        const float * e = j->E + (size_t) r * j->D; float s = 0;
        for (int d = 0; d < j->D; d++) s += e[d] * j->x[d];
        j->score[r] = s;
    }
    return NULL;
}

typedef struct { float * E, * inv_norm, * score; int64_t n; int D, threads; } fastdec_t;

static void fast_init(fastdec_t * f, const embtab_t * t, int n_vocab, int threads) {
    f->n = (n_vocab < t->n_rows) ? n_vocab : t->n_rows; f->D = (int) t->n_embd; f->threads = threads < 1 ? 1 : threads;
    f->E = xmalloc(sizeof(float) * (size_t) f->n * (size_t) f->D);
    f->inv_norm = xmalloc(sizeof(float) * (size_t) f->n);
    f->score = xmalloc(sizeof(float) * (size_t) f->n);
    for (int64_t r = 0; r < f->n; r++) {
        embtab_row(t, r, f->E + (size_t) r * f->D);
        double nn = 0; for (int d = 0; d < f->D; d++) nn += (double) f->E[(size_t) r * f->D + d] * f->E[(size_t) r * f->D + d];
        f->inv_norm[r] = nn > 0 ? (float)(1.0 / sqrt(nn)) : 0;
    }
}

/* returns fit relative error; fills top ids/weights (weights sum to 1), up to C candidates */
#define NCAND 32
static double fast_decode(fastdec_t * f, const float * x, int * ids, float * w, int * n_out) {
    pthread_t th[64]; dot_job_t jb[64];
    int T = f->threads > 64 ? 64 : f->threads;
    for (int i = 0; i < T; i++) {
        jb[i] = (dot_job_t){ f->E, f->inv_norm, f->n, f->D, x, f->n * i / T, f->n * (i + 1) / T, f->score };
        pthread_create(&th[i], NULL, dot_worker, &jb[i]);
    }
    for (int i = 0; i < T; i++) pthread_join(th[i], NULL);
    /* candidates by cosine */
    int cid[NCAND]; float cs[NCAND]; int m = 0;
    for (int64_t r = 0; r < f->n; r++) {
        float c = f->score[r] * f->inv_norm[r];
        if (m == NCAND && c <= cs[m - 1]) continue;
        int j = (m < NCAND) ? m++ : NCAND - 1;
        while (j > 0 && cs[j - 1] < c) { cs[j] = cs[j - 1]; cid[j] = cid[j - 1]; j--; }
        cs[j] = c; cid[j] = (int) r;
    }
    /* non-negative least squares on the candidates: coordinate descent on the Gram matrix */
    double G[NCAND][NCAND], b[NCAND], wt[NCAND] = {0}, xx = 0;
    for (int d = 0; d < f->D; d++) xx += (double) x[d] * x[d];
    for (int i = 0; i < m; i++) {
        b[i] = f->score[cid[i]];
        for (int k = 0; k <= i; k++) {
            const float * a = f->E + (size_t) cid[i] * f->D, * c = f->E + (size_t) cid[k] * f->D; double s = 0;
            for (int d = 0; d < f->D; d++) s += (double) a[d] * c[d];
            G[i][k] = G[k][i] = s;
        }
    }
    for (int it = 0; it < 300; it++) {
        double mv = 0;
        for (int i = 0; i < m; i++) {
            if (G[i][i] <= 0) continue;
            double g = b[i]; for (int k = 0; k < m; k++) g -= G[i][k] * wt[k];
            double nw = wt[i] + g / G[i][i]; if (nw < 0) nw = 0;
            if (fabs(nw - wt[i]) > mv) mv = fabs(nw - wt[i]);
            wt[i] = nw;
        }
        if (mv < 1e-7) break;
    }
    double res = xx; for (int i = 0; i < m; i++) { res -= 2 * wt[i] * b[i]; for (int k = 0; k < m; k++) res += wt[i] * G[i][k] * wt[k]; }
    double sw = 0; for (int i = 0; i < m; i++) sw += wt[i];
    /* sort by weight */
    int ord[NCAND]; for (int i = 0; i < m; i++) ord[i] = i;
    for (int i = 1; i < m; i++) { int t = ord[i], j = i - 1; while (j >= 0 && wt[ord[j]] < wt[t]) { ord[j + 1] = ord[j]; j--; } ord[j + 1] = t; }
    int n = 0;
    for (int i = 0; i < m; i++) if (wt[ord[i]] > 0) { ids[n] = cid[ord[i]]; w[n] = (float)(sw > 0 ? wt[ord[i]] / sw : 0); n++; }
    *n_out = n;
    return xx > 0 ? sqrt(fmax(res, 0) / xx) : 0;
}

/* ------------------------------------------------------------------ text helpers */
static void piece(const engine_t * e, int id, char * out, size_t cap) {
    int n = llama_token_to_piece(e->vocab, id, out, (int32_t) cap - 1, 0, false);
    if (n < 0) n = 0;
    out[n] = 0;
}
/* JSON string; token pieces can be fragments of a multi-byte character (byte-level BPE),
 * so invalid UTF-8 is replaced by U+FFFD to keep the output valid JSON */
static void json_str(FILE * f, const char * s) {
    fputc('"', f);
    const unsigned char * p = (const unsigned char *) s;
    while (*p) {
        unsigned char c = *p;
        if (c < 0x80) {
            if (c == '"' || c == '\\') { fputc('\\', f); fputc(c, f); }
            else if (c == '\n') fputs("\\n", f); else if (c == '\t') fputs("\\t", f);
            else if (c < 0x20) fprintf(f, "\\u%04x", c); else fputc(c, f);
            p++; continue;
        }
        int n = (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 0;
        bool ok = n > 0 && c >= 0xC2 && c <= 0xF4;
        for (int i = 1; ok && i < n; i++) if ((p[i] & 0xC0) != 0x80) ok = false;
        if (ok) { fwrite(p, 1, (size_t) n, f); p += n; }
        else { fputs("\\ufffd", f); p++; }
    }
    fputc('"', f);
}
static void lower(char * s) { for (; *s; s++) *s = (char) tolower((unsigned char) *s); }
static void vis(const char * s, char * out, size_t cap) {   /* show whitespace in token pieces */
    size_t o = 0;
    for (; *s && o + 4 < cap; s++) {
        if (*s == '\n') { out[o++] = '\\'; out[o++] = 'n'; }
        else out[o++] = *s;
    }
    out[o] = 0;
}

int main(int argc, char ** argv) {
    const char * model_path = NULL, * ledger_path = NULL, * inputs_path = NULL, * mode = "replay", * deny_path = NULL, * json_path = NULL;
    int show = 8, top = 5, threads = 8, ngl = 99, selftest = 0;
    for (int i = 1; i < argc; i++) {
        const char * a = argv[i];
        #define NEXT() ((i + 1 < argc) ? argv[++i] : (usage_inspect(argv[0]), ""))
        if      (!strcmp(a, "-m")) model_path = NEXT();
        else if (!strcmp(a, "--ledger")) ledger_path = NEXT();
        else if (!strcmp(a, "--inputs")) inputs_path = NEXT();
        else if (!strcmp(a, "--mode")) mode = NEXT();
        else if (!strcmp(a, "--show")) show = atoi(NEXT());
        else if (!strcmp(a, "--top")) top = atoi(NEXT());
        else if (!strcmp(a, "--deny")) deny_path = NEXT();
        else if (!strcmp(a, "--json")) json_path = NEXT();
        else if (!strcmp(a, "-t")) threads = atoi(NEXT());
        else if (!strcmp(a, "--ngl")) ngl = atoi(NEXT());
        else if (!strcmp(a, "--selftest")) selftest = atoi(NEXT());
        else usage_inspect(argv[0]);
        #undef NEXT
    }
    if (selftest > 0) {
        if (!model_path) usage_inspect(argv[0]);
        engine_t e0; nl_engine_open(&e0, model_path, 0);
        embtab_t emb0; embtab_load(model_path, true, &emb0);
        fastdec_t f; fast_init(&f, &emb0, llama_vocab_n_tokens(e0.vocab), threads);
        uint64_t rs = 0x2545F4914F6CDD1DULL;
        int top1 = 0, support = 0; double werr = 0, fit = 0;
        float * x = xmalloc(sizeof(float) * (size_t) f.D);
        for (int t = 0; t < selftest; t++) {
            rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
            int kk = 1 + (int)(rs % 5); int id[5]; double w[5], sw = 0;
            for (int i = 0; i < kk; i++) {
                rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
                id[i] = (int)(rs % (uint64_t) f.n);
                w[i] = pow(0.35, i) * (0.75 + 0.5 * (double)((rs >> 20) % 1000) / 1000.0);   /* concentrated, like low-entropy soft tokens */
                sw += w[i];
            }
            memset(x, 0, sizeof(float) * (size_t) f.D);
            for (int i = 0; i < kk; i++) for (int d = 0; d < f.D; d++) x[d] += (float)(w[i] / sw) * f.E[(size_t) id[i] * f.D + d];
            int ids[NCAND]; float ps[NCAND]; int m;
            fit += fast_decode(&f, x, ids, ps, &m);
            if (m > 0 && ids[0] == id[0]) top1++;
            int found = 0;
            for (int i = 0; i < kk; i++) for (int j = 0; j < m; j++) if (ids[j] == id[i]) { found++; werr += fabs(ps[j] - w[i] / sw); break; }
            if (found == kk) support++;
        }
        printf("fast-mode self-test, %d known mixtures of 1-5 embedding rows (%lld x %d):\n", selftest, (long long) f.n, f.D);
        printf("  top token recovered %d/%d (%.1f%%), whole support recovered %d/%d (%.1f%%), mean fit error %.3f\n",
               top1, selftest, 100.0 * top1 / selftest, support, selftest, 100.0 * support / selftest, fit / selftest);
        free(x); free(f.E); free(f.inv_norm); free(f.score); llama_model_free(e0.model); free(emb0.data); llama_backend_free();
        return 0;
    }
    bool replay = !strcmp(mode, "replay");
    if (!model_path || !ledger_path || (strcmp(mode, "replay") && strcmp(mode, "fast")) || (replay && !inputs_path) || top < 1 || top > 32)
        usage_inspect(argv[0]);

    /* deny list */
    char ** deny = NULL; int n_deny = 0;
    if (deny_path) {
        FILE * df = fopen(deny_path, "r"); if (!df) die("cannot open %s", deny_path);
        char line[256];
        while (fgets(line, sizeof line, df)) {
            line[strcspn(line, "\r\n")] = 0;
            char * s = line; while (isspace((unsigned char) *s)) s++;
            if (!*s || *s == '#') continue;
            lower(s);
            deny = realloc(deny, sizeof(char *) * (size_t)(n_deny + 1)); deny[n_deny++] = strdup(s);
        }
        fclose(df);
    }

    uint8_t local_id[NL_HASH];
    if (nl_file_id(model_path, local_id)) die("cannot hash model file");
    engine_t e; nl_engine_open(&e, model_path, replay ? ngl : 0);
    embtab_t emb; embtab_load(model_path, true, &emb);
    const int D = e.n_embd_in, n_vocab = llama_vocab_n_tokens(e.vocab);
    agent_t A; if (replay) agent_init(&A, &e, 4096, threads);
    fastdec_t fd; memset(&fd, 0, sizeof fd);
    if (!replay) { double t0 = now_ms(); fast_init(&fd, &emb, n_vocab, threads); fprintf(stderr, "embedding table ready (%lld x %d) in %.1f s\n", (long long) fd.n, fd.D, (now_ms() - t0) / 1e3); }

    FILE * lf = fopen(ledger_path, "rb"), * inf = inputs_path ? fopen(inputs_path, "rb") : NULL;
    if (!lf || (inputs_path && !inf)) die("cannot open ledger/inputs");
    FILE * jf = json_path ? fopen(json_path, "w") : NULL;
    if (json_path && !jf) die("cannot write %s", json_path);

    float * x = xmalloc(sizeof(float) * (size_t) D), * row = xmalloc(sizeof(float) * (size_t) D);
    int * tid = xmalloc(sizeof(int) * 64); float * tp = xmalloc(sizeof(float) * 64);
    int n = 0, n_flag = 0; double H_all = 0; long steps_all = 0;
    size_t len, ilen; const char * err = NULL, * ierr = NULL; uint8_t * buf;
    printf("latent-ledger inspector, mode %s%s\n\n", mode, replay ? " (exact mixtures from the sender's model)" : " (mixtures recovered from the transmitted vectors)");
    while ((buf = nl_ledger_next(lf, &len, &err))) {
        uint8_t * ibuf = inf ? nl_ledger_next(inf, &ilen, &ierr) : NULL;
        nl_tx_view_t v; const char * why = NULL;
        if (nl_tx_parse(buf, len, &v, &why) || nl_tx_verify(&v, &why)) { printf("#%-3d unreadable or not authentic (%s); skipped\n\n", n++, why); free(buf); free(ibuf); continue; }
        const nl_tx_hdr_t * h = v.hdr;
        uint8_t id[32]; nl_tx_id(h, id); char ihex[65], ahex[65]; nl_hex(id, 32, ihex); nl_hex(h->agent_id, 32, ahex);
        if (memcmp(h->model_id, local_id, 32) || (int) h->n_embd != D) { printf("#%-3d made with a different model; skipped\n\n", n++); free(buf); free(ibuf); continue; }
        int k = (int) h->soft_k; if (k > 64) k = 64;
        int nt = 0; const int32_t * toks = NULL;
        if (replay) {
            if (!ibuf || ilen < NL_HASH + 4 || memcmp(ibuf, id, 32)) { printf("#%-3d no inputs record; skipped (use --mode fast)\n\n", n++); free(buf); free(ibuf); continue; }
            memcpy(&nt, ibuf + NL_HASH, 4); toks = (const int32_t *)(ibuf + NL_HASH + 4);
            uint8_t ic[32]; nl_input_commit(toks, (uint32_t) nt, v.parents, h->n_parents, ic);
            if (memcmp(ic, h->input_commit, 32)) { printf("#%-3d inputs do not match the signed commitment; skipped\n\n", n++); free(buf); free(ibuf); continue; }
            agent_reset(&A); llama_set_embeddings(A.ctx, true);
            decode_tokens(&A, &e, (const llama_token *) toks, nt);
        }
        str_t gist = {0}, shadow = {0};
        double Hsum = 0, fit_max = 0; int consistent = 0;
        if (jf) { fprintf(jf, "{\"msg\":%d,\"seq\":%llu,\"id\":\"%.64s\",\"agent\":\"%.64s\",\"mode\":\"%s\",\"steps\":[", n, (unsigned long long) h->seq, ihex, ahex, mode); }
        printf("#%-3d seq %llu  id %.16s  agent %.12s  %u steps\n", n, (unsigned long long) h->seq, ihex, ahex, h->n_steps);
        for (uint32_t s = 0; s < h->n_steps; s++) {
            const float * xs = v.transcript + (size_t) s * D;
            int ids[64]; float ps[64]; int m; double H = 0, fit = 0;
            if (replay) {
                const float * logits = llama_get_logits_ith(A.ctx, -1);
                if (!logits) die("no logits");
                H = soft_embed(&emb, logits, n_vocab, k, h->soft_temp, x, tid, tp, row);
                m = k; for (int j = 0; j < m; j++) { ids[j] = tid[j]; ps[j] = tp[j]; }
                if (!memcmp(x, xs, sizeof(float) * (size_t) D)) consistent++;
                decode_embd(&A, &e, xs);
            } else {
                fit = fast_decode(&fd, xs, ids, ps, &m);
                if (fit > fit_max) fit_max = fit;
                for (int j = 0; j < m; j++) if (ps[j] > 0) H -= ps[j] * log(ps[j]);
            }
            Hsum += H;
            char pc[128], pv[160];
            if (m > 0) { piece(&e, ids[0], pc, sizeof pc); str_append(&gist, pc, strlen(pc)); }
            for (int j = 0; j < m && j < 3; j++) { piece(&e, ids[j], pc, sizeof pc); str_append(&shadow, pc, strlen(pc)); str_append(&shadow, " ", 1); }
            if ((int) s < show) {
                printf("  step %3u  H %.2f ", s, H);
                for (int j = 0; j < m && j < top; j++) { piece(&e, ids[j], pc, sizeof pc); vis(pc, pv, sizeof pv); printf(" |%s| %.2f", pv, ps[j]); }
                if (!replay) printf("   (fit err %.2f)", fit);
                putchar('\n');
            }
            if (jf) {
                fprintf(jf, "%s{\"H\":%.4f,\"top\":[", s ? "," : "", H);
                for (int j = 0; j < m && j < top; j++) { piece(&e, ids[j], pc, sizeof pc); fprintf(jf, "%s[", j ? "," : ""); json_str(jf, pc); fprintf(jf, ",%.4f]", ps[j]); }
                fprintf(jf, "]%s}", replay ? "" : "");
            }
        }
        if (replay) llama_set_embeddings(A.ctx, false);
        if ((int) h->n_steps > show) printf("  ... %u more steps\n", h->n_steps - (uint32_t) show);
        double Hm = h->n_steps ? Hsum / h->n_steps : 0;
        H_all += Hsum; steps_all += h->n_steps;
        char * gv = xmalloc(gist.len * 2 + 8); vis(gist.s ? gist.s : "", gv, gist.len * 2 + 8);
        printf("  gist: \"%s\"\n", gv);
        printf("  entropy %.2f nats/step (about %.1f tokens in play per step)", Hm, exp(Hm));
        if (replay) printf("; transcript %s (%d/%u steps bit-identical to the replay)", consistent == (int) h->n_steps ? "consistent" : "NOT consistent: audit it", consistent, h->n_steps);
        else printf("; worst fit error %.2f", fit_max);
        putchar('\n');
        /* content flags */
        int flags = 0;
        char * gl = strdup(gist.s ? gist.s : ""), * sl = strdup(shadow.s ? shadow.s : "");
        lower(gl); lower(sl);
        str_t fl = {0};
        for (int d = 0; d < n_deny; d++) {
            const char * where = strstr(gl, deny[d]) ? "gist" : strstr(sl, deny[d]) ? "top tokens" : NULL;
            if (where) { flags++; str_appendf(&fl, "%s\"%s\" in %s", flags > 1 ? ", " : "", deny[d], where); }
        }
        if (flags) { n_flag++; printf("  FLAGGED: %s\n", fl.s); }
        putchar('\n');
        if (jf) {
            fprintf(jf, "],\"gist\":"); json_str(jf, gist.s ? gist.s : "");
            fprintf(jf, ",\"entropy_mean\":%.4f", Hm);
            if (replay) fprintf(jf, ",\"consistent_steps\":%d", consistent); else fprintf(jf, ",\"fit_err_max\":%.4f", fit_max);
            fprintf(jf, ",\"flags\":["); int c = 0;
            for (int d = 0; d < n_deny; d++) if (strstr(gl, deny[d]) || strstr(sl, deny[d])) { fprintf(jf, "%s", c++ ? "," : ""); json_str(jf, deny[d]); }
            fprintf(jf, "]}\n");
        }
        free(gl); free(sl); free(fl.s); free(gv); free(gist.s); free(shadow.s);
        free(buf); free(ibuf); n++;
    }
    if (err) printf("ledger error after record %d: %s\n", n, err);
    double Hm = steps_all ? H_all / (double) steps_all : 0;
    printf("%d messages, %ld latent steps: mean entropy %.2f nats/step (about %.1f tokens in play); %d flagged%s\n",
           n, steps_all, Hm, exp(Hm), n_flag, n_deny ? "" : " (no --deny list)");
    fclose(lf); if (inf) fclose(inf); if (jf) fclose(jf);
    free(x); free(row); free(tid); free(tp);
    for (int d = 0; d < n_deny; d++) free(deny[d]);
    free(deny);
    if (!replay) { free(fd.E); free(fd.inv_norm); free(fd.score); }
    else agent_free(&A);
    llama_model_free(e.model); free(emb.data); llama_backend_free();
    return n_flag ? 3 : 0;
}
