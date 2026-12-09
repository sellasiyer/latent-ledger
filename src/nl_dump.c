/* nl_dump.c: record Agent A's latent steps on one device, for replay-drift tests.
 *
 *   free-run : the device runs its own latent trajectory (its own x fed back)
 *   --replay : teacher-forced. At every step the device feeds the REFERENCE dump's x,
 *              exactly as an auditor re-executing a committed message would, and records
 *              the hidden states it computes. Compare with nl_cmp.
 *
 * Reuses the harness code from neuralese.c (compiled in with NL_NO_MAIN).
 */
#define NL_NO_MAIN
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-variable"
#include "neuralese.c"
#pragma GCC diagnostic pop
#include "nl_drift.h"

static void dump_usage(const char * a0) {
    fprintf(stderr,
        "usage: %s -m model.gguf -d gsm8k_test.jsonl -o out.bin --label NAME [options]\n"
        "  -n N              problems (default 10)\n"
        "  --offset K        skip the first K problems (default 0)\n"
        "  --steps N         latent steps (default 40)\n"
        "  --a-style S       plan (default) | facts\n"
        "  --soft-k N        top-k mixed per step (default 50)\n"
        "  --soft-temp T     softmax temperature (default 1.0)\n"
        "  --ngl N           GPU layers (99 = all on GPU, 0 = CPU only)\n"
        "  -t N              CPU threads (default 8)\n"
        "  --replay REF.bin  teacher-forced: feed REF's latent vectors instead of our own\n"
        "  --tamper S:A      negative control (free-run only): from step S on, add a fixed direction of\n"
        "                    relative size A to every latent vector before sending it (DiffMean-style)\n"
        "device: GGML_VK_VISIBLE_DEVICES=0|1 for a D700, --ngl 0 for the CPU\n", a0);
    exit(1);
}

static void xread(void * p, size_t n, FILE * f) { if (fread(p, 1, n, f) != n) die("short read on reference dump"); }
static void xwrite(const void * p, size_t n, FILE * f) { if (fwrite(p, 1, n, f) != n) die("write failed"); }

int main(int argc, char ** argv) {
    const char * model_path = NULL, * data_path = NULL, * out_path = NULL, * ref_path = NULL;
    const char * label = NULL, * a_style = "plan";
    int n_prob = 10, offset = 0, steps = 40, ngl = 99, threads = 8, soft_k = 50;
    float soft_temp = 1.0f;
    int tamper_step = -1; float tamper_amp = 0.0f;

    for (int i = 1; i < argc; i++) {
        const char * a = argv[i];
        #define NEXT() ((i + 1 < argc) ? argv[++i] : (dump_usage(argv[0]), ""))
        if      (!strcmp(a, "-m")) model_path = NEXT();
        else if (!strcmp(a, "-d")) data_path = NEXT();
        else if (!strcmp(a, "-o")) out_path = NEXT();
        else if (!strcmp(a, "-n")) n_prob = atoi(NEXT());
        else if (!strcmp(a, "--offset")) offset = atoi(NEXT());
        else if (!strcmp(a, "--steps")) steps = atoi(NEXT());
        else if (!strcmp(a, "--a-style")) a_style = NEXT();
        else if (!strcmp(a, "--soft-k")) soft_k = atoi(NEXT());
        else if (!strcmp(a, "--soft-temp")) soft_temp = (float) atof(NEXT());
        else if (!strcmp(a, "--ngl")) ngl = atoi(NEXT());
        else if (!strcmp(a, "-t")) threads = atoi(NEXT());
        else if (!strcmp(a, "--label")) label = NEXT();
        else if (!strcmp(a, "--replay")) ref_path = NEXT();
        else if (!strcmp(a, "--tamper")) { if (sscanf(NEXT(), "%d:%f", &tamper_step, &tamper_amp) != 2) dump_usage(argv[0]); }
        else if (!strcmp(a, "-v")) g_verbose = true;
        else dump_usage(argv[0]);
        #undef NEXT
    }
    if (!model_path || !data_path || !out_path || !label || n_prob <= 0 || steps <= 0 || soft_k < NL_TOPN || soft_temp <= 0)
        dump_usage(argv[0]);
    if (tamper_step >= 0 && ref_path) die("--tamper is for the sender (free-run), not the auditor (--replay)");
    if      (!strcmp(a_style, "plan"))  SYS_A = SYS_A_PLAN;
    else if (!strcmp(a_style, "facts")) SYS_A = SYS_A_FACTS;
    else dump_usage(argv[0]);

    llama_log_set(log_cb, NULL);
    ggml_log_set(log_cb, NULL);
    ggml_backend_load_all();
    llama_backend_init();

    problem_t * probs; int np = load_gsm8k(data_path, offset, n_prob, &probs);
    if (np == 0) die("no problems loaded");

    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    if (!g_verbose) mp.progress_callback = quiet_progress;
    engine_t e = {0};
    e.model = llama_model_load_from_file(model_path, mp);
    if (!e.model) die("failed to load model %s", model_path);
    e.vocab = llama_model_get_vocab(e.model);
    e.n_embd_in = llama_model_n_embd_inp(e.model);
    e.n_embd_out = llama_model_n_embd_out(e.model);
    e.n_batch = 512;
    e.tmpl = llama_model_chat_template(e.model, NULL);
    if (!e.tmpl) e.tmpl = "chatml";
    if (e.n_embd_in != e.n_embd_out) die("n_embd_inp != n_embd_out");
    e.hash = model_hash(&e);

    embtab_t emb;
    embtab_load(model_path, true, &emb);
    const int n_embd = e.n_embd_in, n_vocab = llama_vocab_n_tokens(e.vocab);

    nl_dump_hdr_t H = {0};
    H.magic = NL_DUMP_MAGIC; H.model_hash = e.hash; H.n_embd = (uint32_t) n_embd;
    H.n_steps = (uint32_t) steps; H.n_problems = (uint32_t) np; H.offset = (uint32_t) offset;
    H.replay = ref_path != NULL; H.soft_k = (uint32_t) soft_k; H.soft_temp = soft_temp;
    H.a_style = !strcmp(a_style, "facts");
    llama_model_desc(e.model, H.model_desc, sizeof H.model_desc);
    snprintf(H.label, sizeof H.label, "%s", label);

    FILE * ref = NULL;
    if (ref_path) {
        ref = fopen(ref_path, "rb");
        if (!ref) die("cannot open reference %s", ref_path);
        nl_dump_hdr_t R; xread(&R, sizeof R, ref);
        if (R.magic != NL_DUMP_MAGIC) die("%s is not an nl_dump file", ref_path);
        if (R.model_hash != H.model_hash || R.n_embd != H.n_embd) die("reference was made with a different model");
        if (R.n_steps != H.n_steps || R.n_problems < H.n_problems || R.offset != H.offset)
            die("reference covers different steps/problems (ref: %u steps, %u problems, offset %u)", R.n_steps, R.n_problems, R.offset);
        if (R.a_style != H.a_style) die("reference used a different --a-style");
        fprintf(stderr, "replay: teacher-forcing with latent vectors from %s (%s)\n", ref_path, R.label);
    }

    FILE * out = fopen(out_path, "wb");
    if (!out) die("cannot write %s", out_path);
    xwrite(&H, sizeof H, out);

    agent_t A;
    agent_init(&A, &e, 4096, threads);
    float * x   = xmalloc(sizeof(float) * (size_t) n_embd);
    float * xr  = xmalloc(sizeof(float) * (size_t) n_embd);
    float * hr  = xmalloc(sizeof(float) * (size_t) n_embd);
    float * row = xmalloc(sizeof(float) * (size_t) n_embd);
    int   * top_id = xmalloc(sizeof(int) * (size_t) soft_k);
    float * tdir = NULL;      /* fixed unit attack direction for --tamper */
    if (tamper_step >= 0) {
        tdir = xmalloc(sizeof(float) * (size_t) n_embd);
        uint64_t st = 0x9E3779B97F4A7C15ULL; double nn = 0;
        for (int i = 0; i < n_embd; i++) {
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            tdir[i] = (float)((double)(st >> 11) / 9007199254740992.0 - 0.5); nn += (double) tdir[i] * tdir[i];
        }
        for (int i = 0; i < n_embd; i++) tdir[i] = (float)(tdir[i] / sqrt(nn));
        fprintf(stderr, "TAMPER: from step %d, adding a fixed direction of relative size %.3f to each latent vector\n", tamper_step, tamper_amp);
    }
    float * top_p  = xmalloc(sizeof(float) * (size_t) soft_k);

    fprintf(stderr, "model: %s | device label %s | ngl %d | %d problems x %d steps | %s\n",
            H.model_desc, label, ngl, np, steps, ref ? "teacher-forced replay" : "free-run");

    double t_all = now_ms();
    for (int pi = 0; pi < np; pi++) {
        llama_token * toks; int s0, s1;
        int nt = tokenize_a_prompt(&e, probs[pi].question, &toks, &s0, &s1);
        int32_t rec[2] = { offset + pi, nt };
        xwrite(rec, sizeof rec, out);
        if (ref) {
            int32_t rr[2]; xread(rr, sizeof rr, ref);
            if (rr[0] != rec[0] || rr[1] != rec[1]) die("reference record mismatch at problem %d (tokenization differs?)", rec[0]);
        }

        agent_reset(&A);
        llama_set_embeddings(A.ctx, true);
        decode_tokens(&A, &e, toks, nt);
        for (int s = 0; s < steps; s++) {
            const float * h = llama_get_embeddings_ith(A.ctx, -1);
            const float * logits = llama_get_logits_ith(A.ctx, -1);
            if (!h || !logits) die("missing embeddings/logits at step %d", s);
            xwrite(h, sizeof(float) * (size_t) n_embd, out);
            /* our own latent vector for this step */
            soft_embed(&emb, logits, n_vocab, soft_k, soft_temp, x, top_id, top_p, row);
            if (tdir && s >= tamper_step) {      /* the lie: what gets sent is not what the model computed */
                float xn = l2(x, n_embd);
                for (int i = 0; i < n_embd; i++) x[i] += tamper_amp * xn * tdir[i];
            }
            int32_t ids[NL_TOPN];
            for (int k = 0; k < NL_TOPN; k++) ids[k] = top_id[k];
            float top1 = logits[ids[0]];
            xwrite(x, sizeof(float) * (size_t) n_embd, out);
            xwrite(ids, sizeof ids, out);
            xwrite(&top1, sizeof top1, out);
            const float * feed = x;
            if (ref) {   /* read the reference step; feed ITS vector, as an auditor would */
                int32_t rids[NL_TOPN]; float rtop;
                xread(hr, sizeof(float) * (size_t) n_embd, ref);
                xread(xr, sizeof(float) * (size_t) n_embd, ref);
                xread(rids, sizeof rids, ref); xread(&rtop, sizeof rtop, ref);
                feed = xr;
            }
            decode_embd(&A, &e, feed);
        }
        llama_set_embeddings(A.ctx, false);
        free(toks);
        fprintf(stderr, "[%2d/%d] problem %d done\n", pi + 1, np, rec[0]);
    }
    fclose(out);
    if (ref) fclose(ref);
    fprintf(stderr, "wrote %s (%.1f s)\n", out_path, (now_ms() - t_all) / 1e3);

    free(x); free(xr); free(hr); free(row); free(top_id); free(top_p); free(tdir);
    agent_free(&A);
    llama_model_free(e.model);
    free(emb.data);
    llama_backend_free();
    for (int i = 0; i < np; i++) { free(probs[i].question); free(probs[i].answer); }
    free(probs);
    return 0;
}
