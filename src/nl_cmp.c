/* nl_cmp.c: compare two nl_dump files (reference vs candidate) for replay drift.
 *
 * Per latent step it compares the hidden states h both devices computed:
 *   cos      cosine similarity
 *   relerr   ||a - b|| / ||a||
 *   TOPLOC-style check (Ong et al. 2025): take the top-K entries of |h_ref| by magnitude,
 *            count how many of those indices are also in the candidate's top-K, and for
 *            the shared indices compare the bf16 encodings: exponent must match, mantissa
 *            difference measured in bf16 ulps (7-bit mantissa).
 *   top1     do both devices pick the same most-likely next token?
 *
 * Plain C, no dependencies:  cc -O2 -o nl_cmp nl_cmp.c -lm
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nl_drift.h"

static void die(const char * m) { fprintf(stderr, "error: %s\n", m); exit(1); }
static void xread(void * p, size_t n, FILE * f) { if (fread(p, 1, n, f) != n) die("short read"); }

static uint16_t to_bf16(float f) {               /* round-to-nearest-even, like hardware bf16 */
    uint32_t u; memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) return (uint16_t)(u >> 16);   /* inf/nan */
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static int g_k;
static const float * g_v;
static int cmp_mag(const void * a, const void * b) {
    float x = fabsf(g_v[*(const int *) a]), y = fabsf(g_v[*(const int *) b]);
    return (x < y) - (x > y);
}
static void topk_idx(const float * v, int n, int k, int * idx, int * scratch) {
    for (int i = 0; i < n; i++) scratch[i] = i;
    g_v = v; qsort(scratch, (size_t) n, sizeof(int), cmp_mag);
    memcpy(idx, scratch, sizeof(int) * (size_t) k);
}

typedef struct { double sum, min, max; long n; } acc_t;
static void acc_add(acc_t * a, double v) {
    if (a->n == 0) { a->min = a->max = v; }
    if (v < a->min) a->min = v;
    if (v > a->max) a->max = v;
    a->sum += v; a->n++;
}
static double acc_mean(const acc_t * a) { return a->n ? a->sum / a->n : NAN; }

static int cmp_dbl(const void * a, const void * b) { double x = *(const double *) a, y = *(const double *) b; return (x > y) - (x < y); }

int main(int argc, char ** argv) {
    int K = 128; double X_TOL = 1e-3;
    if (argc < 3) { fprintf(stderr, "usage: %s ref.bin cand.bin [topk=128] [x_tol=1e-3]\n", argv[0]); return 1; }
    if (argc > 3) K = atoi(argv[3]);
    if (argc > 4) X_TOL = atof(argv[4]);
    g_k = K;
    FILE * fa = fopen(argv[1], "rb"), * fb = fopen(argv[2], "rb");
    if (!fa || !fb) die("cannot open dumps");
    nl_dump_hdr_t A, B; xread(&A, sizeof A, fa); xread(&B, sizeof B, fb);
    if (A.magic != NL_DUMP_MAGIC || B.magic != NL_DUMP_MAGIC) die("not nl_dump files");
    if (A.model_hash != B.model_hash || A.n_embd != B.n_embd) die("dumps come from different models");
    if (A.n_steps != B.n_steps || A.offset != B.offset) die("dumps cover different steps/problems");
    const int D = (int) A.n_embd, S = (int) A.n_steps;
    if (D <= 0 || S <= 0 || D > (1 << 16)) die("implausible dump shape");
    const int P = (int)(A.n_problems < B.n_problems ? A.n_problems : B.n_problems);
    if (K > D) K = D;

    printf("reference : %-8s %s (%s)\n", A.label, A.replay ? "teacher-forced" : "free-run", A.model_desc);
    printf("candidate : %-8s %s\n", B.label, B.replay ? "teacher-forced (fed reference latents)" : "free-run");
    printf("problems %d, steps %d, n_embd %d, TOPLOC top-k %d\n\n", P, S, D, K);

    float * ha = malloc(sizeof(float) * D), * hb = malloc(sizeof(float) * D);
    float * xa = malloc(sizeof(float) * D), * xb = malloc(sizeof(float) * D);
    int * ia = malloc(sizeof(int) * K), * ib = malloc(sizeof(int) * K), * scratch = malloc(sizeof(int) * D);
    char * inb = calloc((size_t) D, 1);
    double * mant_all = malloc(sizeof(double) * (size_t) P * S * K);
    long n_mant = 0;
    if (!ha || !hb || !xa || !xb || !ia || !ib || !scratch || !inb || !mant_all) die("out of memory");

    acc_t cos_h = {0}, rel_h = {0}, cos_x = {0}, overlap = {0}, expm = {0}, mant = {0}, top1 = {0}, top16 = {0};
    acc_t cos_step0 = {0};
    acc_t first_div = {0}; int never_div = 0;
    acc_t rel_x = {0};                /* ||x_ref - x_recomputed|| / ||x_ref|| */
    long x_flagged = 0; int first_flag_p = -1, first_flag_s = -1;
    long bitexact_h = 0, steps_total = 0;
    /* drift by step position */
    const int NB = 5; const int bstart[5] = {0, 1, 5, 20, 80};
    acc_t bcos[5] = {{0}}, bovl[5] = {{0}};

    for (int p = 0; p < P; p++) {
        int32_t ra[2], rb[2]; xread(ra, 8, fa); xread(rb, 8, fb);
        if (ra[0] != rb[0]) die("problem index mismatch");
        int div = -1;
        for (int s = 0; s < S; s++) {
            int32_t ida[NL_TOPN], idb[NL_TOPN]; float ta, tb;
            xread(ha, sizeof(float) * D, fa); xread(xa, sizeof(float) * D, fa); xread(ida, sizeof ida, fa); xread(&ta, 4, fa);
            xread(hb, sizeof(float) * D, fb); xread(xb, sizeof(float) * D, fb); xread(idb, sizeof idb, fb); xread(&tb, 4, fb);
            steps_total++;
            if (!memcmp(ha, hb, sizeof(float) * D)) bitexact_h++;

            double ab = 0, aa = 0, bb = 0, dd = 0, xab = 0, xaa = 0, xbb = 0, xdd = 0;
            for (int i = 0; i < D; i++) {
                ab += (double) ha[i] * hb[i]; aa += (double) ha[i] * ha[i]; bb += (double) hb[i] * hb[i];
                double d = (double) ha[i] - hb[i]; dd += d * d;
                xab += (double) xa[i] * xb[i]; xaa += (double) xa[i] * xa[i]; xbb += (double) xb[i] * xb[i];
                double dx = (double) xa[i] - xb[i]; xdd += dx * dx;
            }
            double c = ab / sqrt(aa * bb), r = sqrt(dd / aa), cx = (xaa > 0 && xbb > 0) ? xab / sqrt(xaa * xbb) : 1.0;
            acc_add(&cos_h, c); acc_add(&rel_h, r); acc_add(&cos_x, cx);
            double rx = xaa > 0 ? sqrt(xdd / xaa) : 0.0;
            acc_add(&rel_x, rx);
            if (rx > X_TOL) { x_flagged++; if (first_flag_p < 0) { first_flag_p = ra[0]; first_flag_s = s; } }
            if (s == 0) acc_add(&cos_step0, c);

            /* TOPLOC-style */
            topk_idx(ha, D, K, ia, scratch); topk_idx(hb, D, K, ib, scratch);
            memset(inb, 0, (size_t) D);
            for (int j = 0; j < K; j++) inb[ib[j]] = 1;
            int inter = 0, em = 0;
            for (int j = 0; j < K; j++) {
                int i = ia[j];
                if (!inb[i]) continue;
                inter++;
                uint16_t ba = to_bf16(ha[i]), bbv = to_bf16(hb[i]);
                int ea = (ba >> 7) & 0xFF, eb = (bbv >> 7) & 0xFF;
                if (ea == eb && ((ba ^ bbv) & 0x8000) == 0) {
                    em++;
                    double m = abs((int)(ba & 0x7F) - (int)(bbv & 0x7F));
                    acc_add(&mant, m); mant_all[n_mant++] = m;
                }
            }
            acc_add(&overlap, (double) inter / K);
            acc_add(&expm, inter ? (double) em / inter : 0.0);

            acc_add(&top1, ida[0] == idb[0]);
            int o = 0;
            for (int u = 0; u < NL_TOPN; u++) for (int v = 0; v < NL_TOPN; v++) if (ida[u] == idb[v]) { o++; break; }
            acc_add(&top16, (double) o / NL_TOPN);
            if (div < 0 && ida[0] != idb[0]) div = s;

            for (int bk = NB - 1; bk >= 0; bk--) if (s >= bstart[bk]) { acc_add(&bcos[bk], c); acc_add(&bovl[bk], (double) inter / K); break; }
        }
        if (div < 0) never_div++; else acc_add(&first_div, div);
    }

    qsort(mant_all, (size_t) n_mant, sizeof(double), cmp_dbl);
    double mant_med = n_mant ? mant_all[n_mant / 2] : NAN;

    printf("hidden states h (what a TOPLOC-style commitment would cover)\n");
    printf("  bit-identical steps        %ld / %ld (%.1f%%)\n", bitexact_h, steps_total, 100.0 * bitexact_h / steps_total);
    printf("  cosine            mean %.6f   min %.6f   (step 0 only: mean %.6f)\n", acc_mean(&cos_h), cos_h.min, acc_mean(&cos_step0));
    printf("  relative L2 err   mean %.2e   max %.2e\n", acc_mean(&rel_h), rel_h.max);
    printf("  top-%d overlap    mean %.1f%%   min %.1f%%\n", K, 100 * acc_mean(&overlap), 100 * overlap.min);
    printf("  bf16 exponent match on shared indices   mean %.1f%%   min %.1f%%\n", 100 * acc_mean(&expm), 100 * expm.min);
    printf("  bf16 mantissa error (ulps, 7-bit)       mean %.2f   median %.1f   max %.0f\n", acc_mean(&mant), mant_med, mant.max);
    printf("\nby step position (drift accumulation)\n");
    for (int bk = 0; bk < NB; bk++) {
        if (!bcos[bk].n) continue;
        char lab[32];
        if (bk + 1 < NB && bstart[bk + 1] - 1 > bstart[bk]) snprintf(lab, sizeof lab, "steps %d-%d", bstart[bk], bstart[bk + 1] - 1);
        else if (bk + 1 < NB) snprintf(lab, sizeof lab, "step %d", bstart[bk]);
        else snprintf(lab, sizeof lab, "steps %d+", bstart[bk]);
        printf("  %-12s cos mean %.6f min %.6f   top-%d overlap mean %.1f%%\n", lab, acc_mean(&bcos[bk]), bcos[bk].min, K, 100 * acc_mean(&bovl[bk]));
    }
    printf("\nlatent vectors x and next-token choices\n");
    printf("  cosine of x       mean %.6f   min %.6f\n", acc_mean(&cos_x), cos_x.min);
    printf("  relative error x  mean %.2e   max %.2e\n", acc_mean(&rel_x), rel_x.max);
    printf("  same top-1 token  %.1f%% of steps;  top-16 overlap %.1f%%\n", 100 * acc_mean(&top1), 100 * acc_mean(&top16));
    if (first_div.n) printf("  first top-1 divergence: mean step %.1f, earliest step %.0f (%d/%d problems never diverged)\n",
                            acc_mean(&first_div), first_div.min, never_div, P);
    else printf("  top-1 token never diverged in any problem\n");

    if (B.replay) {
        printf("\nverdict (auditor recomputes each latent vector from its own logits; relative error > %.1e = flagged)\n", X_TOL);
        if (x_flagged == 0) printf("  PASS: every latent vector matches honest recomputation (%ld steps)\n", steps_total);
        else printf("  FAIL: %ld / %ld latent vectors do not match honest recomputation (first: problem %d, step %d)\n",
                    x_flagged, steps_total, first_flag_p, first_flag_s);
    }

    printf("\nreading it:\n");
    printf("  teacher-forced runs are what an auditor does; overlap and exponent match near 100%% with\n");
    printf("  small mantissa error mean replay verification is viable on this hardware pair.\n");
    printf("  free-run runs show how fast independent trajectories split once one token choice differs.\n");

    free(ha); free(hb); free(xa); free(xb); free(ia); free(ib); free(scratch); free(inb); free(mant_all);
    fclose(fa); fclose(fb);
    return 0;
}
