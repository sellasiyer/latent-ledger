/* nl_ringbench.c: transport benchmark for signed latent messages (no model needed).
 *
 * A producer process emits N messages shaped like the real ones (header, 40 x 1536 f32
 * transcript, ~3 MB payload; 3.26 MB in all), building and signing each; a consumer process
 * receives and (optionally) verifies each. Transports:
 *   shm   the M5 ring: built in place in shared memory, verified in place (zero-copy)
 *   file  ledger file on a path you choose (e.g. tmpfs or disk), tail-read by the consumer
 *   pipe  [length][message] over a pipe into a private buffer
 * Reported: end-to-end latency from "ready to sign" to "verified" (or "received"), and throughput.
 *
 *   ./nl_ringbench [-n 100] [--no-verify] [--file-dir /dev/shm] [--ring /dev/shm/nlbench]
 */
#define _GNU_SOURCE
#include "nl_shm.h"
#include "nl_tx.h"
#include <fcntl.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define D 1536
#define S 40
#define PAYLOAD 3013000

static uint64_t rt_ns(void) { struct timespec t; clock_gettime(CLOCK_REALTIME, &t); return (uint64_t) t.tv_sec * 1000000000ull + (uint64_t) t.tv_nsec; }
static int cmpd(const void * a, const void * b) { double x = *(const double *) a, y = *(const double *) b; return (x > y) - (x < y); }

static float * g_tr; static uint8_t * g_pay; static int32_t g_toks[200];
static nl_key_t g_key;

static void prep_hdr(nl_tx_hdr_t * h) {
    memset(h, 0, sizeof *h);
    h->msg_type = NL_MSG_TRANSCRIPT; h->dtype = NL_DT_F32; h->n_embd = D; h->n_steps = S;
    h->n_input_tokens = 200; h->payload_len = PAYLOAD; h->payload_fmt = NL_PAYLOAD_NONE;
    snprintf(h->backend_desc, sizeof h->backend_desc, "ringbench");
}
/* write the sections into dst (as the sender does after computing them) and sign in place */
static size_t build_into(uint8_t * dst, uint64_t seq, uint8_t prev[32]) {
    nl_tx_hdr_t h; prep_hdr(&h);
    size_t len = nl_tx_layout(&h);
    memcpy(dst, &h, sizeof h);
    memcpy(dst + sizeof h, g_tr, sizeof(float) * D * S);
    memcpy(dst + sizeof h + sizeof(float) * D * S, g_pay, PAYLOAD);
    nl_tx_finalize(dst, len, g_toks, seq ? prev : NULL, seq, &g_key);
    nl_tx_id((nl_tx_hdr_t *) dst, prev);
    return len;
}
static int check(const uint8_t * m, size_t len, int verify) {
    nl_tx_view_t v; const char * err;
    if (nl_tx_parse(m, len, &v, &err)) return -1;
    if (verify && nl_tx_verify(&v, &err)) return -1;
    return 0;
}
static ssize_t full_write(int fd, const void * p, size_t n) { const uint8_t * q = p; size_t d = 0; while (d < n) { ssize_t w = write(fd, q + d, n - d); if (w <= 0) return -1; d += (size_t) w; } return (ssize_t) d; }
static ssize_t full_read(int fd, void * p, size_t n) { uint8_t * q = p; size_t d = 0; while (d < n) { ssize_t r = read(fd, q + d, n - d); if (r <= 0) return -1; d += (size_t) r; } return (ssize_t) d; }

static void report(const char * name, double * lat, int n, double secs, size_t msg_len, int bad) {
    qsort(lat, (size_t) n, sizeof *lat, cmpd);
    printf("%-34s  p50 %7.2f ms  p99 %7.2f ms  %6.1f msg/s  %5.2f GB/s%s\n", name, lat[n / 2], lat[(int)(0.99 * (n - 1))],
           n / secs, n * (double) msg_len / secs / 1e9, bad ? "  (VERIFY FAILURES)" : "");
}

/* consumer side for file and pipe: returns latencies via a pipe back to the parent */
static void run(const char * mode, int n, int verify, const char * file_dir, const char * ring_path) {
    int res[2]; if (pipe(res)) exit(1);
    char fpath[512]; snprintf(fpath, sizeof fpath, "%s/nlbench-%d.ledger", file_dir, (int) getpid());
    int data[2] = {-1, -1};
    if (!strcmp(mode, "pipe") && pipe(data)) exit(1);
    if (!strcmp(mode, "shm")) unlink(ring_path);
    if (!strcmp(mode, "file")) unlink(fpath);

    pid_t c = fork();
    if (c == 0) {                                    /* consumer */
        close(res[0]);
        double * lat = malloc(sizeof(double) * (size_t) n); int bad = 0; uint64_t t_first = 0, t_last = 0;
        if (!strcmp(mode, "shm")) {
            nl_ring_t * r = NULL; const char * err;
            while (nl_ring_join(ring_path, &r, &err)) usleep(1000);
            if (nl_ring_attach_reliable(r, &err)) _exit(2);
            for (int i = 0; i < n; i++) {
                nl_frag_t f;
                if (nl_ring_wait(r, &f, 30000) != NL_RING_OK) _exit(3);
                if (check(f.data, f.sz, verify)) bad++;
                uint64_t now = rt_ns();
                lat[i] = (double)(now - ((const nl_tx_hdr_t *) f.data)->ts_ns) / 1e6;
                if (!i) t_first = now;
                t_last = now;
                nl_ring_release(r, &f);
            }
            nl_ring_leave(r);
        } else {
            int fd = -1; uint8_t * buf = NULL; size_t cap = 0;
            if (!strcmp(mode, "pipe")) { close(data[1]); fd = data[0]; }
            else { while ((fd = open(fpath, O_RDONLY)) < 0) usleep(1000); }
            for (int i = 0; i < n; i++) {
                uint64_t L;
                if (!strcmp(mode, "file")) {             /* tail the growing ledger */
                    for (;;) { ssize_t r = pread(fd, &L, 8, lseek(fd, 0, SEEK_CUR)); if (r == 8) break; usleep(50); }
                    off_t at = lseek(fd, 0, SEEK_CUR);
                    struct stat st; do { fstat(fd, &st); if ((uint64_t) st.st_size >= (uint64_t) at + 8 + L) break; usleep(50); } while (1);
                    lseek(fd, 8, SEEK_CUR);
                } else if (full_read(fd, &L, 8) != 8) _exit(4);
                if (L > cap) { cap = L; buf = realloc(buf, cap); }
                if (full_read(fd, buf, L) != (ssize_t) L) _exit(5);
                if (check(buf, L, verify)) bad++;
                uint64_t now = rt_ns();
                lat[i] = (double)(now - ((const nl_tx_hdr_t *) buf)->ts_ns) / 1e6;
                if (!i) t_first = now;
                t_last = now;
            }
            free(buf); close(fd);
        }
        if (full_write(res[1], &bad, sizeof bad) < 0 || full_write(res[1], &t_first, 8) < 0 || full_write(res[1], &t_last, 8) < 0 ||
            full_write(res[1], lat, sizeof(double) * (size_t) n) < 0) _exit(6);
        _exit(0);
    }
    /* producer */
    close(res[1]);
    uint8_t prev[32] = {0};
    nl_tx_hdr_t h; prep_hdr(&h); size_t len = nl_tx_layout(&h);
    uint64_t t0 = rt_ns();
    if (!strcmp(mode, "shm")) {
        nl_ring_t * r; const char * err;
        if (nl_ring_create(ring_path, 16, 128u << 20, 0, &r, &err)) { fprintf(stderr, "%s\n", err); exit(1); }
        while (nl_ring_n_reliable(r) < 1) usleep(1000);
        t0 = rt_ns();
        for (int i = 0; i < n; i++) {
            uint8_t * p = nl_ring_reserve(r, len, -1);
            build_into(p, (uint64_t) i, prev);
            nl_ring_publish(r, len, prev);
        }
        nl_ring_close(r);
        while (nl_ring_n_reliable(r) > 0) usleep(1000);
        nl_ring_leave(r); unlink(ring_path);
    } else {
        uint8_t * m = malloc(len);
        int fd;
        if (!strcmp(mode, "pipe")) { close(data[0]); fd = data[1]; }
        else fd = open(fpath, O_WRONLY | O_CREAT | O_EXCL | O_APPEND, 0600);
        t0 = rt_ns();
        for (int i = 0; i < n; i++) {
            build_into(m, (uint64_t) i, prev);
            uint64_t L = len;
            if (full_write(fd, &L, 8) < 0 || full_write(fd, m, len) < 0) exit(1);
        }
        close(fd); free(m);
    }
    int bad; uint64_t tf, tl; double * lat = malloc(sizeof(double) * (size_t) n);
    if (full_read(res[0], &bad, sizeof bad) < 0 || full_read(res[0], &tf, 8) < 0 || full_read(res[0], &tl, 8) < 0 ||
        full_read(res[0], lat, sizeof(double) * (size_t) n) < 0) { fprintf(stderr, "%s: consumer failed\n", mode); exit(1); }
    int st; waitpid(c, &st, 0); close(res[0]);
    char name[96]; snprintf(name, sizeof name, "%s%s", mode, !strcmp(mode, "shm") ? " (zero-copy ring)" : !strcmp(mode, "file") ? " (ledger file, tail-read)" : " (pipe)");
    report(name, lat, n, (double)(tl - t0) / 1e9, len, bad);
    free(lat);
    if (!strcmp(mode, "file")) unlink(fpath);
}

int main(int argc, char ** argv) {
    int n = 100, verify = 1; const char * dir = "/dev/shm", * ring = "/dev/shm/nlbench-ring";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-n") && i + 1 < argc) n = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--no-verify")) verify = 0;
        else if (!strcmp(argv[i], "--file-dir") && i + 1 < argc) dir = argv[++i];
        else if (!strcmp(argv[i], "--ring") && i + 1 < argc) ring = argv[++i];
        else { fprintf(stderr, "usage: %s [-n 100] [--no-verify] [--file-dir DIR] [--ring PATH]\n", argv[0]); return 1; }
    }
    char kp[] = "/tmp/nlbench.keyXXXXXX"; int kfd = mkstemp(kp); close(kfd); unlink(kp);
    if (nl_key_generate(kp, &g_key)) return 1;
    unlink(kp);
    g_tr = malloc(sizeof(float) * D * S); g_pay = malloc(PAYLOAD);
    for (int i = 0; i < D * S; i++) g_tr[i] = (float) i * 1e-3f;
    for (int i = 0; i < PAYLOAD; i++) g_pay[i] = (uint8_t)(i * 31);
    for (int i = 0; i < 200; i++) g_toks[i] = i;
    nl_tx_hdr_t h; prep_hdr(&h);
    printf("%d messages of %.2f MB, %s; latency = ready-to-sign -> %s in the consumer\n", n, nl_tx_layout(&h) / 1e6,
           verify ? "hash + sign + verify" : "hash + sign, no verify", verify ? "verified" : "received");
    run("shm", n, verify, dir, ring);
    run("file", n, verify, dir, ring);
    run("pipe", n, verify, dir, ring);
    free(g_tr); free(g_pay);
    return 0;
}
