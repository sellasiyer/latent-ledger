/* nl_calib.c: per-layer KV thresholds from honest audits (M8). No model needed.
 *
 * Input: one or more nl_audit --report CSVs from HONEST messages audited on a different
 * backend than the sender's (the tolerant tier; same-backend audits are exact and carry no
 * drift). Each payload comparison contributes one error per layer for K ("lk") and V ("lv").
 *
 * Honest cross-backend KV drift is uneven across layers (on the Mac Pro, 1.5B, the noisiest
 * layer drifts about 10x more than the whole payload). One threshold for every layer is set by
 * the noisiest layer and misses poisoning in a quiet one; a whole-payload threshold dilutes a
 * single layer by about sqrt(layers). So each layer gets its own threshold:
 *     threshold = max(margin x honest max for that layer, floor)
 * Output: a calibration file for nl_audit --calib, plus a summary on stdout.
 *
 *   ./nl_calib [--margin 2] [--floor 1e-6] -o honest.cal report1.csv [report2.csv ...]
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXL 1024

static void usage(const char * a0) {
    fprintf(stderr, "usage: %s [--margin 2] [--floor 1e-6] -o out.cal honest_report.csv [more.csv ...]\n", a0);
    exit(1);
}

int main(int argc, char ** argv) {
    double margin = 2.0, floor_ = 1e-6; const char * out = NULL;
    const char * files[256]; int nf = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--margin") && i + 1 < argc) margin = atof(argv[++i]);
        else if (!strcmp(argv[i], "--floor") && i + 1 < argc) floor_ = atof(argv[++i]);
        else if (!strcmp(argv[i], "-o") && i + 1 < argc) out = argv[++i];
        else if (argv[i][0] == '-') usage(argv[0]);
        else if (nf < 256) files[nf++] = argv[i];
    }
    if (!out || !nf || margin < 1.0 || floor_ <= 0) usage(argv[0]);

    static double kmax[MAXL], vmax[MAXL];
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

    FILE * o = fopen(out, "w");
    if (!o) { fprintf(stderr, "cannot write %s\n", out); return 1; }
    fprintf(o, "# latent-ledger per-layer KV calibration v1\n");
    fprintf(o, "# from %d honest messages (%d payload comparisons, %d bit-identical) in %d report(s)\n", n_msgs, n_pay, n_exact_pay, nf);
    fprintf(o, "# threshold = max(margin x honest max of that layer, floor); columns: kind layer honest_max threshold\n");
    fprintf(o, "n_layer %d\nmargin %g\nfloor %g\nsamples %d\n", n_layer, margin, floor_, n_msgs);
    for (int l = 0; l < n_layer; l++) fprintf(o, "k %d %.6e %.6e\n", l, kmax[l], fmax(kmax[l] * margin, floor_));
    for (int l = 0; l < n_layer; l++) fprintf(o, "v %d %.6e %.6e\n", l, vmax[l], fmax(vmax[l] * margin, floor_));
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
    printf("calibrated %d layers from %d honest messages (%d report(s)), margin %gx -> %s\n", n_layer, n_msgs, nf, margin, out);
    printf("  honest per-layer drift: quietest %c%d %.2e, noisiest %c%d %.2e (%.0fx spread); whole payload max %.2e\n",
           lo_k, lo_l, lo, hi_k, hi_l, hi, lo > 0 ? hi / lo : INFINITY, pmax);
    printf("  a single threshold for all layers would sit at %.2e; per-layer thresholds range %.2e .. %.2e\n",
           fmax(hi * margin, floor_), fmax(lo * margin, floor_), fmax(hi * margin, floor_));
    printf("  emission (for reference): step max %.2e, per-message median max %.2e, at most %d steps above 3e-4\n", emax, med_max, above_max);
    if (n_msgs < 30) printf("  note: fewer than 30 honest messages; thresholds from a small sample may raise false alarms\n");
    return 0;
}
