/* nl_calib.c: per-layer KV thresholds from honest audits (M8). No model needed.
 *
 * Input: one or more nl_audit --report CSVs from HONEST messages audited on a different
 * backend than the sender's (the tolerant tier; same-backend audits are exact and carry no
 * drift). Each payload comparison contributes one error per layer for K ("lk") and V ("lv").
 *
 * Honest cross-backend KV drift is uneven across layers (on the Mac Pro, 1.5B, the noisiest
 * layer drifts about 10x more than the whole payload). One threshold for every layer is set by
 * the noisiest layer and misses poisoning in a quiet one; a whole-payload threshold dilutes a
 * single layer by about sqrt(layers). So each layer gets its own threshold.
 *
 * How high? Each message is checked against 2 x layers thresholds at once (56 for a 28-layer
 * model), so the family-wise false-alarm rate is what matters. A threshold at (a multiple of)
 * the honest maximum of n samples is exceeded by a fresh honest message with probability about
 * 1/(n+1) per test, i.e. most of the time across 56 tests. Honest per-layer drift is close to
 * log-normal, so the default method fits one per layer and sets
 *     threshold = max(exp(mean_log + z * sd_log), margin x honest max, floor)
 * with z chosen so that a fresh honest message trips ANY of the 2L thresholds with probability
 * --fa (default 1e-3; per test fa / 2L). --method max uses margin x honest max only (v0.3 first run).
 *
 *   ./nl_calib [--fa 1e-3] [--margin 1.5] [--method lognormal|max] [--floor 1e-6] -o honest.cal report1.csv [...]
 *
 * Evaluate without re-auditing: nl_audit --report records every step error and every per-layer
 * KV error, so a report can be re-judged against any calibration in milliseconds:
 *   ./nl_calib --eval honest.cal report.csv [--tol 5e-3 --med-tol 2e-4 --cnt-thr 3e-4 --cnt-max 15 --kv-tol 1e-4]
 * prints how many messages pass and why the others fail (same rules as nl_audit's tolerant tier).
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>

#define MAXL 1024

static void usage(const char * a0) {
    fprintf(stderr, "usage: %s [--fa 1e-3] [--margin 1.5] [--method lognormal|max] [--floor 1e-6] -o out.cal honest_report.csv [more.csv ...]\n"
                    "       %s --eval file.cal report.csv [--tol 5e-3 --med-tol 2e-4 --cnt-thr 3e-4 --cnt-max 15 --kv-tol 1e-4]\n", a0, a0);
    exit(1);
}

/* inverse standard normal CDF (Acklam's rational approximation, |rel err| < 1.2e-9) */
static double inv_norm(double p) {
    static const double a[] = {-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00};
    static const double b[] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01};
    static const double c[] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00};
    static const double d[] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00};
    double q, r;
    if (p < 0.02425) { q = sqrt(-2 * log(p)); return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1); }
    if (p > 1 - 0.02425) { q = sqrt(-2 * log(1 - p)); return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1); }
    q = p - 0.5; r = q * q;
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1);
}

typedef struct { double * v; int n, cap; } samp_t;

/* ------------------------------------------------------------------ --eval */
static int eval_report(const char * cal_path, const char * rep_path, double tol, double med_tol, double cnt_thr, int cnt_max, double kv_tol) {
    FILE * cf = fopen(cal_path, "r");
    if (!cf) { fprintf(stderr, "cannot open %s\n", cal_path); return 1; }
    static double kth[MAXL], vth[MAXL]; int nl = 0; char line[512];
    while (fgets(line, sizeof line, cf)) {
        int l; double hm, th; char kind;
        if (sscanf(line, "n_layer %d", &l) == 1) nl = l;
        else if (sscanf(line, "%c %d %lf %lf", &kind, &l, &hm, &th) == 4 && (kind == 'k' || kind == 'v') && l >= 0 && l < MAXL) (kind == 'k' ? kth : vth)[l] = th;
    }
    fclose(cf);
    FILE * f = fopen(rep_path, "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", rep_path); return 1; }
    int cur = -1, n = 0, n_pass = 0, ns = 0, above = 0, flagged = 0, bad_layer = -1, pre = 0; char bad_kind = 0;
    double steps[4096], ratio = 0, pg = 0; int have_p = 0;
    int f_step = 0, f_med = 0, f_cnt = 0, f_kvg = 0, f_layer = 0, f_pre = 0;
    #define JUDGE() do { if (cur >= 0) { \
        double med = 0; \
        if (ns) { for (int i = 1; i < ns; i++) { double t = steps[i]; int j = i - 1; while (j >= 0 && steps[j] > t) { steps[j + 1] = steps[j]; j--; } steps[j + 1] = t; } \
                  med = (ns % 2) ? steps[ns / 2] : 0.5 * (steps[ns / 2 - 1] + steps[ns / 2]); } \
        const char * why = NULL; char wb[96]; \
        if (pre) { why = "failed before replay"; f_pre++; } \
        else if (flagged) { why = "emission step test"; f_step++; } \
        else if (med > med_tol) { why = "emission median test"; f_med++; } \
        else if (above > cnt_max) { why = "emission count test"; f_cnt++; } \
        else if (have_p && pg > kv_tol) { why = "KV whole-payload rule"; f_kvg++; } \
        else if (ratio > 1.0) { snprintf(wb, sizeof wb, "KV layer %c%d at %.2fx its threshold", bad_kind, bad_layer, ratio); why = wb; f_layer++; } \
        if (why) printf("  msg %-4d FAIL  %s\n", cur, why); else n_pass++; \
        n++; } ns = 0; above = 0; flagged = 0; ratio = 0; bad_layer = -1; pg = 0; have_p = 0; pre = 0; } while (0)
    while (fgets(line, sizeof line, f)) {
        char kind[8]; int msg, layer, exact; double err;
        if (sscanf(line, "%7[^,],%d,%d,%d,%lf", kind, &msg, &layer, &exact, &err) != 5) {
            if (sscanf(line, "x,%d", &msg) == 1) { if (msg != cur) { JUDGE(); cur = msg; } pre = 1; }
            continue;
        }
        if (msg != cur) { JUDGE(); cur = msg; }
        if (!strcmp(kind, "e")) { if (ns < 4096) steps[ns++] = err; if (err > cnt_thr) above++; if (err > tol) flagged++; }
        else if (!strcmp(kind, "p")) { have_p = 1; pg = exact ? 0 : err; }
        else if ((!strcmp(kind, "lk") || !strcmp(kind, "lv")) && layer >= 0 && layer < nl) {
            double th = kind[1] == 'k' ? kth[layer] : vth[layer];
            if (th > 0 && err / th > ratio) { ratio = err / th; bad_layer = layer; bad_kind = kind[1] == 'k' ? 'K' : 'V'; }
        }
    }
    JUDGE();
    fclose(f);
    printf("%s against %s: %d/%d pass", rep_path, cal_path, n_pass, n);
    if (n - n_pass) printf(" (fails: %d step, %d median, %d count, %d KV whole-payload, %d KV per-layer, %d before replay)", f_step, f_med, f_cnt, f_kvg, f_layer, f_pre);
    printf("\n");
    return 0;
}
static void push(samp_t * s, double x) { if (s->n == s->cap) { s->cap = s->cap ? 2 * s->cap : 64; s->v = realloc(s->v, sizeof(double) * (size_t) s->cap); } s->v[s->n++] = x; }

int main(int argc, char ** argv) {
    double margin = 1.5, floor_ = 1e-6, fa = 1e-3; const char * out = NULL, * method = "lognormal", * eval_cal = NULL;
    double tol = 5e-3, med_tol = 2e-4, cnt_thr = 3e-4, kv_tol = 1e-4; int cnt_max = 15;
    const char * files[256]; int nf = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--margin") && i + 1 < argc) margin = atof(argv[++i]);
        else if (!strcmp(argv[i], "--fa") && i + 1 < argc) fa = atof(argv[++i]);
        else if (!strcmp(argv[i], "--method") && i + 1 < argc) method = argv[++i];
        else if (!strcmp(argv[i], "--eval") && i + 1 < argc) eval_cal = argv[++i];
        else if (!strcmp(argv[i], "--tol") && i + 1 < argc) tol = atof(argv[++i]);
        else if (!strcmp(argv[i], "--med-tol") && i + 1 < argc) med_tol = atof(argv[++i]);
        else if (!strcmp(argv[i], "--cnt-thr") && i + 1 < argc) cnt_thr = atof(argv[++i]);
        else if (!strcmp(argv[i], "--cnt-max") && i + 1 < argc) cnt_max = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--kv-tol") && i + 1 < argc) kv_tol = atof(argv[++i]);
        else if (!strcmp(argv[i], "--floor") && i + 1 < argc) floor_ = atof(argv[++i]);
        else if (!strcmp(argv[i], "-o") && i + 1 < argc) out = argv[++i];
        else if (argv[i][0] == '-') usage(argv[0]);
        else if (nf < 256) files[nf++] = argv[i];
    }
    bool lognormal = !strcmp(method, "lognormal");
    if (eval_cal && nf == 1) return eval_report(eval_cal, files[0], tol, med_tol, cnt_thr, cnt_max, kv_tol);
    if (!out || !nf || margin < 1.0 || floor_ <= 0 || fa <= 0 || fa >= 1 || (!lognormal && strcmp(method, "max"))) usage(argv[0]);

    static double kmax[MAXL], vmax[MAXL];
    static samp_t ks[MAXL], vs[MAXL];
    int n_layer = 0, n_msgs = 0, n_pay = 0, n_exact_pay = 0;
    double pmax = 0, emax = 0, med_max = 0; int above_max = 0;
    for (int fi = 0; fi < nf; fi++) {
        FILE * f = fopen(files[fi], "r");
        if (!f) { fprintf(stderr, "cannot open %s\n", files[fi]); return 1; }
        char line[256]; int last_msg = -1, cur_above = 0;
        double * steps = NULL; int ns = 0, cap = 0;
        #define FLUSH_MSG() do { if (ns) { \
                for (int i = 1; i < ns; i++) { double t = steps[i]; int j = i - 1; while (j >= 0 && steps[j] > t) { steps[j + 1] = steps[j]; j--; } steps[j + 1] = t; } \
                double md = (ns % 2) ? steps[ns / 2] : 0.5 * (steps[ns / 2 - 1] + steps[ns / 2]); if (md > med_max) med_max = md; \
                if (cur_above > above_max) above_max = cur_above; } ns = 0; cur_above = 0; } while (0)
        while (fgets(line, sizeof line, f)) {
            char kind[8]; int msg, layer, exact; double err;
            if (sscanf(line, "%7[^,],%d,%d,%d,%lf", kind, &msg, &layer, &exact, &err) != 5) continue;
            if (msg != last_msg) { FLUSH_MSG(); if (!strcmp(kind, "e") || !strcmp(kind, "x")) n_msgs++; last_msg = msg; }
            if (!isfinite(err)) continue;
            if (!strcmp(kind, "lk") || !strcmp(kind, "lv")) {
                if (layer < 0 || layer >= MAXL) continue;
                if (layer + 1 > n_layer) n_layer = layer + 1;
                double * a = kind[1] == 'k' ? kmax : vmax;
                if (err > a[layer]) a[layer] = err;
                if (err > 0) push(kind[1] == 'k' ? &ks[layer] : &vs[layer], log(err));
            } else if (!strcmp(kind, "p")) {
                n_pay++; if (exact) n_exact_pay++;
                if (err > pmax) pmax = err;
            } else if (!strcmp(kind, "e")) {
                if (err > emax) emax = err;
                if (err > 3e-4) cur_above++;
                if (ns == cap) { cap = cap ? 2 * cap : 64; steps = realloc(steps, sizeof(double) * (size_t) cap); }
                steps[ns++] = err;
            }
        }
        FLUSH_MSG();
        free(steps);
        fclose(f);
    }
    if (!n_layer) {
        fprintf(stderr, "no per-layer rows (lk/lv) found: were these reports from a cross-backend auditor on v3 messages?\n");
        if (n_pay && n_pay == n_exact_pay) fprintf(stderr, "every payload was bit-identical: same-backend audits carry no drift to calibrate\n");
        return 1;
    }

    /* thresholds */
    const int T = 2 * n_layer;
    const double z = inv_norm(1.0 - fa / T);
    static double kth[MAXL], vth[MAXL];
    int n_fit_bound = 0;
    for (int l = 0; l < n_layer; l++) for (int kv = 0; kv < 2; kv++) {
        samp_t * sm = kv ? &vs[l] : &ks[l]; double mx = kv ? vmax[l] : kmax[l];
        double th = fmax(mx * margin, floor_);
        if (lognormal && sm->n >= 10) {
            double mu = 0, sd = 0;
            for (int i = 0; i < sm->n; i++) mu += sm->v[i];
            mu /= sm->n;
            for (int i = 0; i < sm->n; i++) sd += (sm->v[i] - mu) * (sm->v[i] - mu);
            sd = sqrt(sd / (sm->n - 1));
            double q = exp(mu + z * sd);
            if (q > th) { th = q; n_fit_bound++; }
        }
        (kv ? vth : kth)[l] = th;
    }

    FILE * o = fopen(out, "w");
    if (!o) { fprintf(stderr, "cannot write %s\n", out); return 1; }
    fprintf(o, "# latent-ledger per-layer KV calibration v1\n");
    fprintf(o, "# from %d honest messages (%d payload comparisons, %d bit-identical) in %d report(s)\n", n_msgs, n_pay, n_exact_pay, nf);
    if (lognormal)
        fprintf(o, "# threshold = max(log-normal quantile for family-wise false alarms %g over %d tests (z %.2f), %g x honest max, floor)\n", fa, T, z, margin);
    else
        fprintf(o, "# threshold = max(%g x honest max of that layer, floor)\n", margin);
    fprintf(o, "# columns: kind layer honest_max threshold\n");
    fprintf(o, "n_layer %d\nmethod %s\nfa %g\nmargin %g\nfloor %g\nsamples %d\n", n_layer, method, fa, margin, floor_, n_msgs);
    for (int l = 0; l < n_layer; l++) fprintf(o, "k %d %.6e %.6e\n", l, kmax[l], kth[l]);
    for (int l = 0; l < n_layer; l++) fprintf(o, "v %d %.6e %.6e\n", l, vmax[l], vth[l]);
    fprintf(o, "# informational: honest emission step max %.3e, per-message median max %.3e, max steps above 3e-4: %d; whole payload max %.3e\n",
            emax, med_max, above_max, pmax);
    fclose(o);

    /* summary: how uneven is the drift? */
    double lo = INFINITY, hi = 0; int lo_l = 0, hi_l = 0; char lo_k = 'K', hi_k = 'K';
    for (int l = 0; l < n_layer; l++) {
        if (kmax[l] < lo) { lo = kmax[l]; lo_l = l; lo_k = 'K'; }
        if (vmax[l] < lo) { lo = vmax[l]; lo_l = l; lo_k = 'V'; }
        if (kmax[l] > hi) { hi = kmax[l]; hi_l = l; hi_k = 'K'; }
        if (vmax[l] > hi) { hi = vmax[l]; hi_l = l; hi_k = 'V'; }
    }
    printf("calibrated %d layers from %d honest messages (%d report(s)) -> %s\n", n_layer, n_msgs, nf, out);
    if (lognormal) printf("  method: log-normal per layer, family-wise false-alarm target %g over %d tests (z %.2f); %d/%d thresholds set by the fit, the rest by %gx max\n",
                          fa, T, z, n_fit_bound, T, margin);
    else printf("  method: %gx honest max per layer\n", margin);
    printf("  honest per-layer drift: quietest %c%d %.2e, noisiest %c%d %.2e (%.0fx spread); whole payload max %.2e\n",
           lo_k, lo_l, lo, hi_k, hi_l, hi, lo > 0 ? hi / lo : INFINITY, pmax);
    double tlo = INFINITY, thi = 0;
    for (int l = 0; l < n_layer; l++) { tlo = fmin(tlo, fmin(kth[l], vth[l])); thi = fmax(thi, fmax(kth[l], vth[l])); }
    printf("  per-layer thresholds range %.2e .. %.2e (one threshold for all layers would have to sit at the top)\n", tlo, thi);
    printf("  emission (for reference): step max %.2e, per-message median max %.2e, at most %d steps above 3e-4\n", emax, med_max, above_max);
    if (n_msgs < 30) printf("  note: fewer than 30 honest messages; thresholds from a small sample may raise false alarms\n");
    for (int l = 0; l < n_layer; l++) { free(ks[l].v); free(vs[l].v); }
    return 0;
}
