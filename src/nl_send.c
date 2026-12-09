/* nl_send.c: Agent A as a signing sender.
 *
 * For each problem, A thinks --steps latent steps and emits one signed latent message:
 *   transcript = the latent vectors A emitted (what an auditor re-checks)
 *   payload    = the KV entries of the latent steps with the problem text stripped (kvlat),
 *                in the canonical NLKV layout (nl_kv.h): exactly what Agent B consumes
 *   header     = wire format v3, including the sender's backend identity (nl_common.h)
 * Messages go to an append-only ledger file (--ledger), to a shared-memory ring (--shm), or
 * both. On the ring the message is built in place: the payload is converted straight into
 * the shared slot, hashed and signed there, and published; no further copy is made.
 * The input tokens go to a separate inputs file (the auditor's trusted copy); the message
 * only carries their commitment.
 *
 * Negative controls (an "honest-key liar": valid key, valid signature, dishonest content):
 *   --tamper S:A          from step S, add a fixed direction of relative size A to each emitted vector
 *   --tamper-payload      corrupt the KV payload after computing it (transcript stays honest)
 *   --tamper-payload-eps  subtle variant: scale each f16 KV value by (1 + E*u), u uniform in [-1,1]
 *   --tamper-layer L      restrict the subtle variant to one layer (per-layer audit test)
 */
#include "nl_common.h"
#include "nl_shm.h"
#include <sys/stat.h>
#include <unistd.h>

static void usage_send(const char * a0) {
    fprintf(stderr,
        "usage: %s -m model.gguf -d gsm8k.jsonl --key agent.key --inputs out.inputs [--ledger out.ledger] [--shm /dev/shm/ring] [options]\n"
        "  -n N --offset K --steps N --a-style plan|facts --soft-k N --soft-temp T --ngl N -t N\n"
        "  --payload kvlat|none   (default kvlat)\n"
        "  ring:  --ring-depth 16 --ring-mb 128 --ring-dead-ms 30000 --wait-readers N (reliable readers to wait for)\n"
        "  --tamper S:A           negative control: perturb emitted vectors from step S by relative size A\n"
        "  --tamper-payload       negative control: corrupt the KV payload, keep the transcript honest\n"
        "  --tamper-payload-eps E subtle variant: multiply each f16 KV value by (1 + E*u), u uniform in [-1,1]\n"
        "  --tamper-layer L       apply the subtle variant to layer L only\n", a0);
    exit(1);
}

static void tamper_nlkv(uint8_t * kv, size_t len, float eps, int only_layer, uint64_t seed) {
    nl_kv_view_t v; const char * err;
    if (nl_kv_parse(kv, len, &v, &err)) die("tamper: %s", err);
    uint64_t r = 0xD1B54A32D192ED03ULL ^ seed;
    for (uint32_t l = 0; l < v.hdr->n_layer; l++) {
        if (only_layer >= 0 && (int) l != only_layer) continue;
        for (int kvsel = 0; kvsel < 2; kvsel++) {
            uint16_t * p = (uint16_t *)(kvsel ? v.v[l] : v.k[l]);
            size_t n = (size_t) v.hdr->n_cells * v.dims[2 * l + kvsel];
            for (size_t i = 0; i < n; i++) {
                ggml_fp16_t hv; memcpy(&hv, &p[i], 2);
                float f = ggml_fp16_to_fp32(hv);
                if (!isfinite(f) || f == 0.0f) continue;
                r ^= r << 13; r ^= r >> 7; r ^= r << 17;
                double u = (double)(r >> 11) / 4503599627370496.0 - 1.0;    /* [-1, 1) */
                hv = ggml_fp32_to_fp16((float)(f * (1.0 + eps * u)));
                memcpy(&p[i], &hv, 2);
            }
        }
    }
    nl_kv_view_free(&v);
}

int main(int argc, char ** argv) {
    const char * model_path = NULL, * data_path = NULL, * key_path = NULL, * ledger_path = NULL, * inputs_path = NULL, * shm_path = NULL;
    const char * a_style = "facts", * payload_mode = "kvlat";
    int n_prob = 10, offset = 0, steps = 40, ngl = 99, threads = 8, soft_k = 50;
    int ring_depth = 16, ring_mb = 128, ring_dead_ms = 30000, wait_readers = 0;
    float soft_temp = 1.0f, tamper_amp = 0.0f; int tamper_step = -1; bool tamper_payload = false; float tamper_eps = 0.0f; int tamper_layer = -1;

    for (int i = 1; i < argc; i++) {
        const char * a = argv[i];
        #define NEXT() ((i + 1 < argc) ? argv[++i] : (usage_send(argv[0]), ""))
        if      (!strcmp(a, "-m")) model_path = NEXT();
        else if (!strcmp(a, "-d")) data_path = NEXT();
        else if (!strcmp(a, "--key")) key_path = NEXT();
        else if (!strcmp(a, "--ledger")) ledger_path = NEXT();
        else if (!strcmp(a, "--inputs")) inputs_path = NEXT();
        else if (!strcmp(a, "--shm")) shm_path = NEXT();
        else if (!strcmp(a, "--ring-depth")) ring_depth = atoi(NEXT());
        else if (!strcmp(a, "--ring-mb")) ring_mb = atoi(NEXT());
        else if (!strcmp(a, "--ring-dead-ms")) ring_dead_ms = atoi(NEXT());
        else if (!strcmp(a, "--wait-readers")) wait_readers = atoi(NEXT());
        else if (!strcmp(a, "-n")) n_prob = atoi(NEXT());
        else if (!strcmp(a, "--offset")) offset = atoi(NEXT());
        else if (!strcmp(a, "--steps")) steps = atoi(NEXT());
        else if (!strcmp(a, "--a-style")) a_style = NEXT();
        else if (!strcmp(a, "--soft-k")) soft_k = atoi(NEXT());
        else if (!strcmp(a, "--soft-temp")) soft_temp = (float) atof(NEXT());
        else if (!strcmp(a, "--ngl")) ngl = atoi(NEXT());
        else if (!strcmp(a, "-t")) threads = atoi(NEXT());
        else if (!strcmp(a, "--payload")) payload_mode = NEXT();
        else if (!strcmp(a, "--tamper")) { if (sscanf(NEXT(), "%d:%f", &tamper_step, &tamper_amp) != 2) usage_send(argv[0]); }
        else if (!strcmp(a, "--tamper-payload")) tamper_payload = true;
        else if (!strcmp(a, "--tamper-payload-eps")) tamper_eps = (float) atof(NEXT());
        else if (!strcmp(a, "--tamper-layer")) tamper_layer = atoi(NEXT());
        else if (!strcmp(a, "-v")) g_verbose = true;
        else usage_send(argv[0]);
        #undef NEXT
    }
    if (!model_path || !data_path || !key_path || !inputs_path || (!ledger_path && !shm_path) || n_prob <= 0 || steps <= 0) usage_send(argv[0]);
    if (!nl_set_style(a_style)) usage_send(argv[0]);
    bool kvlat = !strcmp(payload_mode, "kvlat");
    if (!kvlat && strcmp(payload_mode, "none")) usage_send(argv[0]);
    if ((tamper_payload || tamper_eps > 0) && !kvlat) die("payload tampering needs --payload kvlat");

    nl_key_t key;
    if (nl_key_load(key_path, &key)) die("cannot load key %s (create one with nl_keygen)", key_path);

    struct stat st;
    if ((ledger_path && !stat(ledger_path, &st)) || !stat(inputs_path, &st)) die("ledger or inputs file already exists; ledgers are append-only, use new names");

    double t0 = now_ms();
    uint8_t model_id[NL_HASH];
    if (nl_file_id(model_path, model_id)) die("cannot hash model file");
    char mhex[65]; nl_hex(model_id, 32, mhex);
    fprintf(stderr, "model id (BLAKE3 of file): %.16s... (%.1f s)\n", mhex, (now_ms() - t0) / 1e3);

    problem_t * probs; int np = load_gsm8k(data_path, offset, n_prob, &probs);
    if (np == 0) die("no problems loaded");
    engine_t e; nl_engine_open(&e, model_path, ngl);
    embtab_t emb; embtab_load(model_path, true, &emb);
    const int D = e.n_embd_in, n_vocab = llama_vocab_n_tokens(e.vocab);
    const int N_CTX = 4096;
    agent_t A; agent_init(&A, &e, N_CTX, threads);
    nl_kv_llama_info_t kvl; nl_kv_probe(&A, &e, &kvl);
    nl_backend_t be; nl_backend_describe(ngl, threads, N_CTX, e.n_batch, &kvl, &be);
    char bhex[65]; nl_hex(be.id, 32, bhex);
    fprintf(stderr, "backend %.16s...  %s\n", bhex, be.brief);
    if (g_verbose) fprintf(stderr, "backend descriptor: %s\n", be.full);

    float * tdir = NULL;
    if (tamper_step >= 0) {
        tdir = xmalloc(sizeof(float) * (size_t) D);
        uint64_t s = 0x9E3779B97F4A7C15ULL; double nn = 0;
        for (int i = 0; i < D; i++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; tdir[i] = (float)((double)(s >> 11) / 9007199254740992.0 - 0.5); nn += (double) tdir[i] * tdir[i]; }
        for (int i = 0; i < D; i++) tdir[i] = (float)(tdir[i] / sqrt(nn));
        fprintf(stderr, "NEGATIVE CONTROL: tampering emitted vectors from step %d (relative size %.4f), then signing\n", tamper_step, tamper_amp);
    }
    if (tamper_payload) fprintf(stderr, "NEGATIVE CONTROL: corrupting the KV payload after computing it, then signing\n");
    if (tamper_eps > 0) fprintf(stderr, "NEGATIVE CONTROL: subtle KV attack, each f16 value scaled by (1 + %.4f*u)%s, then signing\n",
                                tamper_eps, tamper_layer >= 0 ? " in one layer" : "");

    FILE * lf = ledger_path ? fopen(ledger_path, "wb") : NULL, * inf = fopen(inputs_path, "wb");
    if ((ledger_path && !lf) || !inf) die("cannot create ledger/inputs files");
    nl_ring_t * ring = NULL;
    if (shm_path) {
        const char * err;
        if (nl_ring_create(shm_path, (uint32_t) ring_depth, (uint64_t) ring_mb << 20, (uint32_t) ring_dead_ms, &ring, &err)) die("%s", err);
        fprintf(stderr, "ring %s: depth %d, %llu MB%s\n", shm_path, ring_depth, (unsigned long long)(nl_ring_data_sz(ring) >> 20),
                nl_ring_is_hugetlb(ring) ? ", hugepages" : "");
        if (wait_readers > 0) {
            double tw = now_ms();
            while (nl_ring_n_reliable(ring) < wait_readers) {
                if (now_ms() - tw > 120000) die("timed out waiting for %d reliable readers", wait_readers);
                struct timespec ts = { 0, 10000000 }; nanosleep(&ts, NULL);
            }
            fprintf(stderr, "%d reliable reader(s) attached\n", nl_ring_n_reliable(ring));
        }
    }

    float * transcript = xmalloc(sizeof(float) * (size_t) D * (size_t) steps);
    float * row = xmalloc(sizeof(float) * (size_t) D);
    int * top_id = xmalloc(sizeof(int) * (size_t) soft_k); float * top_p = xmalloc(sizeof(float) * (size_t) soft_k);
    uint8_t prev[NL_HASH] = {0};
    char ahex[65]; nl_hex(key.pk, 32, ahex);
    fprintf(stderr, "agent %.16s... | %d problems x %d steps | payload %s (NLKV v1)\n", ahex, np, steps, payload_mode);

    for (int pi = 0; pi < np; pi++) {
        llama_token * toks; int s0, s1;
        int nt = tokenize_a_prompt(&e, probs[pi].question, &toks, &s0, &s1);
        double tc = now_ms();
        agent_reset(&A);
        llama_set_embeddings(A.ctx, true);
        decode_tokens(&A, &e, toks, nt);
        for (int s = 0; s < steps; s++) {
            const float * logits = llama_get_logits_ith(A.ctx, -1);
            if (!logits) die("no logits");
            float * x = transcript + (size_t) s * D;
            soft_embed(&emb, logits, n_vocab, soft_k, soft_temp, x, top_id, top_p, row);
            if (tdir && s >= tamper_step) { float xn = l2(x, D); for (int i = 0; i < D; i++) x[i] += tamper_amp * xn * tdir[i]; }
            decode_embd(&A, &e, x);
        }
        llama_set_embeddings(A.ctx, false);

        /* llama.cpp's own export (its format), converted once, straight into the message */
        uint8_t * blob = NULL; size_t blob_n = 0, kv_n = 0; const char * kerr = NULL;
        if (kvlat) {
            if (!llama_memory_seq_rm(llama_get_memory(A.ctx), 0, s0, s1)) die("cannot strip problem span");
            blob_n = llama_state_seq_get_size(A.ctx, 0);
            blob = xmalloc(blob_n);
            if (llama_state_seq_get_data(A.ctx, blob, blob_n, 0) != blob_n) die("kv export failed");
            kv_n = nl_kv_from_llama(blob, blob_n, NULL, 0, NULL, &kerr);
            if (!kv_n) die("kv export: %s", kerr);
        }
        double t_comp = now_ms() - tc;

        nl_tx_hdr_t h; memset(&h, 0, sizeof h);
        h.msg_type = kvlat ? NL_MSG_KVLAT : NL_MSG_TRANSCRIPT; h.dtype = NL_DT_F32; h.align = NL_ALIGN_SOFT;
        h.n_embd = (uint32_t) D; h.n_steps = (uint32_t) steps; h.soft_k = (uint32_t) soft_k; h.soft_temp = soft_temp;
        h.a_style = !strcmp(a_style, "facts"); h.n_input_tokens = (uint32_t) nt;
        h.strip0 = (uint32_t) s0; h.strip1 = (uint32_t) s1; h.payload_len = kv_n;
        h.payload_fmt = kvlat ? NL_PAYLOAD_NLKV1 : NL_PAYLOAD_NONE;
        memcpy(h.model_id, model_id, NL_HASH);
        memcpy(h.backend_id, be.id, NL_HASH);
        memcpy(h.backend_desc, be.brief, sizeof h.backend_desc);
        size_t mlen = nl_tx_layout(&h);

        double tr0 = now_ms();
        uint8_t * msg = ring ? nl_ring_reserve(ring, mlen, -1) : xmalloc(mlen);
        if (!msg) die("ring: message of %zu bytes does not fit (raise --ring-mb)", mlen);
        double t_wait = now_ms() - tr0;
        double ts = now_ms();
        memcpy(msg, &h, sizeof h);
        memcpy(msg + sizeof h, transcript, (size_t) D * steps * sizeof(float));
        uint8_t * payload = msg + sizeof h + (size_t) D * steps * sizeof(float);
        if (kvlat) {
            if (nl_kv_from_llama(blob, blob_n, payload, kv_n, NULL, &kerr) != kv_n) die("kv convert: %s", kerr);
            if (tamper_payload) for (size_t b = kv_n - kv_n / 100; b < kv_n; b += 97) payload[b] ^= 0x5A;
            if (tamper_eps > 0) tamper_nlkv(payload, kv_n, tamper_eps, tamper_layer, (uint64_t) pi);
        }
        if (nl_tx_finalize(msg, mlen, (const int32_t *) toks, pi ? prev : NULL, (uint64_t) pi, &key)) die("finalize failed");
        double t_sign = now_ms() - ts;
        uint8_t id[NL_HASH]; nl_tx_id((const nl_tx_hdr_t *) msg, id);
        if (lf && nl_ledger_append(lf, msg, mlen)) die("ledger write failed");
        if (ring) nl_ring_publish(ring, mlen, id);
        else free(msg);

        /* inputs record: [id][n_tokens][tokens] */
        size_t ilen = NL_HASH + 4 + sizeof(int32_t) * (size_t) nt;
        uint8_t * irec = xmalloc(ilen);
        memcpy(irec, id, NL_HASH); int32_t n32 = nt; memcpy(irec + NL_HASH, &n32, 4);
        memcpy(irec + NL_HASH + 4, toks, sizeof(int32_t) * (size_t) nt);
        if (nl_ledger_append(inf, irec, ilen)) die("inputs write failed");

        char ihex[65]; nl_hex(id, 32, ihex);
        fprintf(stderr, "[%2d/%d] seq %d  id %.16s...  %.2f MB  compute %.0f ms  build+hash+sign %.1f ms%s",
                pi + 1, np, pi, ihex, mlen / 1e6, t_comp, t_sign, ring ? "  -> ring" : "");
        if (ring && t_wait > 1) fprintf(stderr, " (waited %.0f ms for credits)", t_wait);
        fputc('\n', stderr);
        memcpy(prev, id, NL_HASH);
        free(blob); free(irec); free(toks);
    }
    if (lf) fclose(lf);
    fclose(inf);
    if (ring) {
        nl_ring_close(ring);
        fprintf(stderr, "ring closed after %d messages (producer stalled %.0f ms waiting for readers)\n", np, nl_ring_stall_ns(ring) / 1e6);
        /* keep the mapping until reliable readers are done with the last messages */
        double tw = now_ms();
        while (nl_ring_n_reliable(ring) > 0 && now_ms() - tw < 600000) { struct timespec t = { 0, 20000000 }; nanosleep(&t, NULL); }
        nl_ring_leave(ring);
        unlink(shm_path);
    }
    fprintf(stderr, "wrote %s%s%s\n", ledger_path ? ledger_path : "", ledger_path ? " and " : "", inputs_path);

    free(transcript); free(row); free(top_id); free(top_p); free(tdir);
    agent_free(&A); llama_model_free(e.model); free(emb.data); llama_backend_free();
    for (int i = 0; i < np; i++) { free(probs[i].question); free(probs[i].answer); }
    free(probs);
    return 0;
}
