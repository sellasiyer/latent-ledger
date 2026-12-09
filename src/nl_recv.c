/* nl_recv.c: a reader on a shared-memory ring (M5).
 *
 * Every message is verified where it lies in shared memory: structure, section hashes,
 * Ed25519 signature, and the sender's chain (nl_tx). Optional roles, combinable:
 *   --ledger out.ledger   archiver: append each message to a durable ledger, exactly as published
 *   --agent               receiver: act as Agent B. The NLKV payload is imported from the ring
 *                         into B's context, B reads its own (split) view of the problem and
 *                         answers. Needs -m and -d (the problem file, to build B's view and grade).
 *
 * Zero-copy: the reader maps the ring read-only and hashes, verifies and imports straight from
 * it. It trusts the producer not to rewrite a message after publishing it (the ring guarantees
 * the producer will not reuse the bytes while a reliable reader holds them). For an untrusted
 * producer, --copy copies the message into private memory first and works on the copy.
 * --best-effort readers never slow the producer down and may be lapped; losses are reported.
 */
#include "nl_common.h"
#include "nl_shm.h"
#include <sys/stat.h>

static uint64_t mono_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t) t.tv_sec * 1000000000ull + (uint64_t) t.tv_nsec; }

static void usage_recv(const char * a0) {
    fprintf(stderr,
        "usage: %s --shm /dev/shm/ring [--ledger out.ledger] [--expect-key agent.key] [--copy] [--best-effort]\n"
        "          [--agent -m model.gguf -d gsm8k.jsonl [--offset K] [--split] [--ngl N] [-t N] [--b-max N]]\n"
        "          [--slow-ms N]   (testing: pretend each message takes N ms to process)\n", a0);
    exit(1);
}

static double pct(double * v, int n, double q) {
    if (n == 0) return 0;
    for (int i = 1; i < n; i++) { double t = v[i]; int j = i - 1; while (j >= 0 && v[j] > t) { v[j + 1] = v[j]; j--; } v[j + 1] = t; }
    int k = (int)(q * (n - 1) + 0.5); return v[k];
}

int main(int argc, char ** argv) {
    const char * shm_path = NULL, * ledger_path = NULL, * expect = NULL, * model_path = NULL, * data_path = NULL;
    bool copy = false, reliable = true, agent = false, split = false;
    int slow_ms = 0, offset = 0, ngl = 99, threads = 8, b_max = 512;   /* b_max as in neuralese.c */
    for (int i = 1; i < argc; i++) {
        const char * a = argv[i];
        #define NEXT() ((i + 1 < argc) ? argv[++i] : (usage_recv(argv[0]), ""))
        if      (!strcmp(a, "--shm")) shm_path = NEXT();
        else if (!strcmp(a, "--ledger")) ledger_path = NEXT();
        else if (!strcmp(a, "--expect-key")) expect = NEXT();
        else if (!strcmp(a, "--copy")) copy = true;
        else if (!strcmp(a, "--best-effort")) reliable = false;
        else if (!strcmp(a, "--agent")) agent = true;
        else if (!strcmp(a, "-m")) model_path = NEXT();
        else if (!strcmp(a, "-d")) data_path = NEXT();
        else if (!strcmp(a, "--offset")) offset = atoi(NEXT());
        else if (!strcmp(a, "--split")) split = true;
        else if (!strcmp(a, "--ngl")) ngl = atoi(NEXT());
        else if (!strcmp(a, "-t")) threads = atoi(NEXT());
        else if (!strcmp(a, "--b-max")) b_max = atoi(NEXT());
        else if (!strcmp(a, "--slow-ms")) slow_ms = atoi(NEXT());
        else if (!strcmp(a, "-v")) g_verbose = true;
        else usage_recv(argv[0]);
        #undef NEXT
    }
    if (!shm_path || (agent && (!model_path || !data_path))) usage_recv(argv[0]);

    nl_chain_t chain; memset(&chain, 0, sizeof chain);
    uint8_t want[32];
    if (expect) { nl_key_t k; if (nl_key_load(expect, &k)) die("cannot load %s", expect); memcpy(want, k.pk, 32); chain.expect_pk = want; }

    /* Agent B setup (before joining, so model loading does not hold the producer back) */
    engine_t e; agent_t B; nl_kv_llama_info_t kvl; uint8_t model_id[NL_HASH];
    problem_t * probs = NULL; int np = 0;
    if (agent) {
        if (nl_file_id(model_path, model_id)) die("cannot hash model file");
        np = load_gsm8k(data_path, offset, 100000, &probs);
        if (np == 0) die("no problems loaded");
        nl_engine_open(&e, model_path, ngl);
        agent_init(&B, &e, 4096, threads);
        nl_kv_probe(&B, &e, &kvl);
    }

    nl_ring_t * r = NULL; const char * err = NULL;
    double tj = now_ms();
    while (nl_ring_join(shm_path, &r, &err)) {
        if (now_ms() - tj > 120000) die("%s", err);
        struct timespec ts = { 0, 20000000 }; nanosleep(&ts, NULL);
    }
    if (reliable && nl_ring_attach_reliable(r, &err)) die("%s", err);
    fprintf(stderr, "joined %s as a %s reader%s%s%s\n", shm_path, reliable ? "reliable" : "best-effort",
            copy ? " (copying)" : " (zero-copy)", ledger_path ? ", archiving" : "", agent ? ", acting as Agent B" : "");

    FILE * lf = NULL;
    if (ledger_path) { struct stat st; if (!stat(ledger_path, &st)) die("%s exists; ledgers are append-only", ledger_path); lf = fopen(ledger_path, "wb"); if (!lf) die("cannot create %s", ledger_path); }

    int n = 0, n_ok = 0, n_bad = 0, lost = 0, invalidated = 0, n_correct = 0, facts_tot = 0, facts_got = 0;
    double * lat = xmalloc(sizeof(double) * 100000); int n_lat = 0;
    uint8_t * priv = NULL; size_t priv_cap = 0;
    str_t prompt = {0}, user = {0}, out = {0};
    nl_frag_t f;
    for (;;) {
        int rc = nl_ring_wait(r, &f, 60000);
        if (rc == NL_RING_EOS) break;
        if (rc == NL_RING_EMPTY) { fprintf(stderr, "no message for 60 s, giving up\n"); break; }
        if (rc == NL_RING_OVERRUN) { lost += (int) f.seq; nl_chain_resync(&chain); printf("ring: lapped, %llu message(s) lost\n", (unsigned long long) f.seq); continue; }

        const uint8_t * m = f.data; size_t len = f.sz;
        if (copy) {
            if (len > priv_cap) { free(priv); priv_cap = len; priv = xmalloc(priv_cap); }
            memcpy(priv, f.data, len);
            if (!nl_ring_still_valid(r, &f)) { invalidated++; nl_chain_resync(&chain); nl_ring_release(r, &f); continue; }
            m = priv;
        }
        nl_tx_view_t v; const char * why = NULL; uint8_t id[32] = {0};
        if (nl_tx_parse(m, len, &v, &why) == 0 && nl_tx_verify(&v, &why) == 0) {
            nl_tx_id(v.hdr, id);
            if (memcmp(id, f.id, 32)) why = "message id differs from the one announced on the ring";
            else why = nl_chain_check(&chain, v.hdr, id);
        }
        double t_ver = (double)(mono_ns() - f.ts_pub_ns) / 1e3;

        char res[160] = "";
        if (!why && agent && v.hdr->msg_type == NL_MSG_KVLAT) {
            if (memcmp(v.hdr->model_id, model_id, 32)) why = "made with a different model file";
            else if (v.hdr->payload_fmt != NL_PAYLOAD_NLKV1) why = "payload is not NLKV";
            else {
                int pi = (int) v.hdr->seq;
                if (pi >= np) why = "no problem for this sequence number";
                else {
                    double tb = now_ms();
                    nl_kv_import(&B, &kvl, v.payload, v.hdr->payload_len);       /* straight from the ring */
                    const problem_t * p = &probs[pi];
                    str_clear(&user);
                    char * view;
                    if (split) {
                        char * q = final_question(p->question); str_t vv = {0};
                        str_appendf(&vv, "Your teammate has read a math word problem that you cannot see. "
                                         "Only your teammate knows the numbers. The question is: %s", q);
                        view = vv.s; free(q);
                    } else { str_t vv = {0}; str_appendf(&vv, "Problem: %s", p->question); view = vv.s; }
                    str_appendf(&user, "%s\n\nYour teammate's reasoning is in the context above. %s", view, BOXED);
                    chat_format(&e, SYS_B, user.s, &prompt);
                    str_t cont = {0};
                    str_append(&cont, turn_close(&e), strlen(turn_close(&e)));
                    str_append(&cont, prompt.s, prompt.len);
                    llama_token * toks; int nt = tokenize(&e, cont.s, false, &toks);
                    decode_tokens(&B, &e, toks, nt);
                    generate(&B, &e, b_max, &out);
                    double pred; bool ok = extract_answer(out.s, &pred) && fabs(pred - p->gold) < 1e-6;
                    double pn[64], vn[64], bn[256]; int nh = 0, ng = 0;
                    int npn = collect_numbers(p->question, pn, 64), nvn = collect_numbers(view, vn, 64), nbn = collect_numbers(out.s, bn, 256);
                    for (int i = 0; i < npn; i++) {
                        bool seen = false; for (int j = 0; j < nvn; j++) if (fabs(pn[i] - vn[j]) < 1e-9) seen = true;
                        if (seen) continue;
                        nh++; for (int j = 0; j < nbn; j++) if (fabs(pn[i] - bn[j]) < 1e-9) { ng++; break; }
                    }
                    n_correct += ok; facts_tot += nh; facts_got += ng;
                    snprintf(res, sizeof res, "  B: %s (gold %g), hidden facts %d/%d, %.0f ms", ok ? "correct" : "wrong", p->gold, ng, nh, now_ms() - tb);
                    free(toks); free(cont.s); free(view);
                }
            }
        }
        if (slow_ms) { struct timespec ts = { slow_ms / 1000, (long)(slow_ms % 1000) * 1000000L }; nanosleep(&ts, NULL); }
        if (!copy && !nl_ring_still_valid(r, &f)) {        /* lapped while we were using it: discard */
            invalidated++; nl_chain_resync(&chain); nl_ring_release(r, &f);
            printf("#%-3d ring seq %llu  DISCARDED: overwritten while in use (best-effort reader too slow)\n", n, (unsigned long long) f.seq);
            n++; continue;
        }
        if (lf && nl_ledger_append(lf, m, len)) die("ledger write failed");
        nl_ring_release(r, &f);

        char ahex[65] = "-", ihex[65] = "-";
        if (v.hdr) { nl_hex(v.hdr->agent_id, 32, ahex); nl_hex(id, 32, ihex); }
        printf("#%-3d ring seq %-4llu %s  agent %.12s  seq %-4llu id %.16s  %.2f MB  verified %.0f us after publish%s%s\n",
               n, (unsigned long long) f.seq, why ? "FAIL" : "ok  ", ahex, v.hdr ? (unsigned long long) v.hdr->seq : 0ull, ihex,
               len / 1e6, t_ver, why ? "  " : "", why ? why : res);
        fflush(stdout);
        if (why) n_bad++; else { n_ok++; lat[n_lat++] = t_ver; }
        n++;
    }
    if (lf) fclose(lf);
    double p50 = pct(lat, n_lat, 0.5), p99 = pct(lat, n_lat, 0.99);
    printf("\n%d messages: %d verified, %d failed, %d lost (lapped), %d discarded (overwritten in use)  ->  %s\n",
           n, n_ok, n_bad, lost, invalidated, (n_bad || lost || invalidated) ? "RECV ISSUES" : "RECV OK");
    printf("publish -> verified: p50 %.0f us, p99 %.0f us (%s)\n", p50, p99, copy ? "copy, then verify" : "verified in place");
    if (agent && n_ok) printf("Agent B: %d/%d correct, hidden facts %d/%d\n", n_correct, n_ok, facts_got, facts_tot);
    nl_ring_leave(r);
    free(lat); free(priv); free(prompt.s); free(user.s); free(out.s);
    if (agent) {
        agent_free(&B); llama_model_free(e.model); llama_backend_free();
        for (int i = 0; i < np; i++) { free(probs[i].question); free(probs[i].answer); }
        free(probs);
    }
    return (n_bad || lost || invalidated) ? 2 : 0;
}
