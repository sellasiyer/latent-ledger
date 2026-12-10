/* test_nl.c: unit tests for the pure-C parts (no model needed): NLKV conversion, wire format v3
 * built in place, the per-sender chain, and the shared-memory ring across processes.
 *   make test   (also built with -fsanitize=address,undefined by `make test-asan`) */
#define _GNU_SOURCE
#include "nl_kv.h"
#include "nl_shm.h"
#include "nl_tx.h"
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static int n_ok = 0, n_bad = 0;
#define CHECK(c, ...) do { if (c) n_ok++; else { n_bad++; fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } } while (0)

static uint64_t rng = 0x243F6A8885A308D3ULL;
static uint64_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

/* ------------------------------------------------------------ NLKV */

typedef struct { uint8_t * p; size_t n, cap; } buf_t;
static void put(buf_t * b, const void * s, size_t n) {
    if (b->n + n > b->cap) { b->cap = (b->n + n) * 2; b->p = realloc(b->p, b->cap); }
    memcpy(b->p + b->n, s, n); b->n += n;
}

/* a synthetic llama.cpp seq-state blob in the pinned commit's format */
static buf_t fake_llama(uint32_t nc, uint32_t nl, uint32_t nk, uint32_t nv, uint32_t v_trans,
                        const int32_t * pos, uint16_t *** kv_out /* [nl][2] row-major per cell */) {
    buf_t b = {0};
    uint32_t magic = 0xaf143cd8u, one = 1, zero = 0; int32_t seq = 0;
    put(&b, &magic, 4); put(&b, &seq, 4); put(&b, &one, 4); put(&b, &nc, 4);
    for (uint32_t i = 0; i < nc; i++) { put(&b, &pos[i], 4); put(&b, &one, 4); put(&b, &seq, 4); }
    put(&b, &v_trans, 4); put(&b, &nl, 4); put(&b, &zero, 4); put(&b, &zero, 4);
    uint16_t ** kv = calloc(nl * 2, sizeof *kv);
    for (uint32_t l = 0; l < nl; l++) {
        kv[2 * l] = malloc((size_t) nc * nk * 2); kv[2 * l + 1] = malloc((size_t) nc * nv * 2);
        for (size_t i = 0; i < (size_t) nc * nk; i++) kv[2 * l][i] = (uint16_t)(0x3000 + rnd() % 0x1000);
        for (size_t i = 0; i < (size_t) nc * nv; i++) kv[2 * l + 1][i] = (uint16_t)(0xB000 + rnd() % 0x1000);
    }
    int32_t f16 = 1;
    for (uint32_t l = 0; l < nl; l++) { uint64_t row = nk * 2; put(&b, &f16, 4); put(&b, &row, 8); put(&b, kv[2 * l], (size_t) nc * nk * 2); }
    for (uint32_t l = 0; l < nl; l++) {
        put(&b, &f16, 4);
        if (!v_trans) { uint64_t row = nv * 2; put(&b, &row, 8); put(&b, kv[2 * l + 1], (size_t) nc * nv * 2); }
        else {
            uint32_t el = 2; put(&b, &el, 4); put(&b, &nv, 4);
            for (uint32_t j = 0; j < nv; j++) for (uint32_t i = 0; i < nc; i++) put(&b, &kv[2 * l + 1][(size_t) i * nv + j], 2);
        }
    }
    *kv_out = kv;
    return b;
}

static void test_nlkv(void) {
    const uint32_t nc = 37, nl = 3, nk = 64, nv = 48;
    int32_t pos[37];
    for (uint32_t i = 0; i < nc; i++) pos[i] = (int32_t)(i < 10 ? i : i + 25);     /* gap: a stripped span */
    for (int i = 0; i < 50; i++) { uint32_t a = rnd() % nc, b = rnd() % nc; int32_t t = pos[a]; pos[a] = pos[b]; pos[b] = t; }  /* cell order != position order */

    uint8_t * canon[2] = {0}; size_t canon_n[2] = {0};
    for (uint32_t vt = 0; vt < 2; vt++) {
        rng = 0x9E3779B97F4A7C15ULL;                       /* same KV values, two llama layouts */
        uint16_t ** kv; buf_t b = fake_llama(nc, nl, nk, nv, vt, pos, &kv);
        const char * err = NULL; nl_kv_llama_info_t info;
        size_t need = nl_kv_from_llama(b.p, b.n, NULL, 0, &info, &err);
        CHECK(need == nl_kv_size(nl, nc, (uint32_t[]){nk, nv, nk, nv, nk, nv}), "size (vt=%u): %s", vt, err ? err : "");
        CHECK(info.v_trans == vt && info.n_layer == nl && info.n_cells == nc, "info");
        uint8_t * c = malloc(need);
        CHECK(nl_kv_from_llama(b.p, b.n, c, need, NULL, &err) == need, "convert: %s", err);
        nl_kv_view_t v; CHECK(nl_kv_parse(c, need, &v, &err) == 0, "parse: %s", err);
        int sorted = 1, vals = 1;
        for (uint32_t i = 1; i < nc; i++) if (v.pos[i] <= v.pos[i - 1]) sorted = 0;
        for (uint32_t i = 0; i < nc; i++) {            /* canonical row i holds the cell with the i-th position */
            uint32_t src = 0; while (pos[src] != v.pos[i]) src++;
            for (uint32_t l = 0; l < nl; l++) {
                if (memcmp(v.k[l] + (size_t) i * nk, kv[2 * l] + (size_t) src * nk, nk * 2)) vals = 0;
                if (memcmp(v.v[l] + (size_t) i * nv, kv[2 * l + 1] + (size_t) src * nv, nv * 2)) vals = 0;
            }
        }
        CHECK(sorted, "cells sorted by position (vt=%u)", vt);
        CHECK(vals, "K/V rows follow their cells, V un-transposed (vt=%u)", vt);
        CHECK(nl_kv_pos_max(&v) == 61, "pos max");
        nl_kv_view_free(&v);
        canon[vt] = c; canon_n[vt] = need;
        for (uint32_t l = 0; l < 2 * nl; l++) free(kv[l]);
        free(kv); free(b.p);
    }
    CHECK(canon_n[0] == canon_n[1] && !memcmp(canon[0], canon[1], canon_n[0]), "canonical bytes do not depend on llama's V layout");

    /* round trips through both receiver layouts are bit-exact */
    for (uint32_t vt = 0; vt < 2; vt++) {
        nl_kv_llama_info_t t = { vt, nl, 0, 0, 0 }; const char * err = NULL;
        size_t n = nl_kv_to_llama(canon[0], canon_n[0], &t, NULL, 0, &err);
        uint8_t * b = malloc(n);
        CHECK(n && nl_kv_to_llama(canon[0], canon_n[0], &t, b, n, &err) == n, "to_llama vt=%u: %s", vt, err ? err : "");
        size_t m = nl_kv_from_llama(b, n, NULL, 0, NULL, &err);
        uint8_t * c2 = malloc(m);
        CHECK(m == canon_n[0] && nl_kv_from_llama(b, n, c2, m, NULL, &err) == m && !memcmp(c2, canon[0], m), "round trip vt=%u", vt);
        free(b); free(c2);
    }

    /* comparison: identical -> 0; one value nudged -> small, located in its layer */
    {
        nl_kv_view_t a, b; const char * err; uint8_t * c2 = malloc(canon_n[0]); memcpy(c2, canon[0], canon_n[0]);
        nl_kv_parse(canon[0], canon_n[0], &a, &err); nl_kv_parse(c2, canon_n[0], &b, &err);
        double g, lk[3], lv[3], w;
        CHECK(nl_kv_compare(&a, &b, &g, lk, lv, &w) == 0 && g == 0 && w == 0, "identical compare");
        ((uint16_t *) b.v[1])[5] ^= 1;     /* one ulp in layer 1, V */
        nl_kv_compare(&a, &b, &g, lk, lv, &w);
        CHECK(g > 0 && lv[1] > 0 && lk[0] == 0 && lk[1] == 0 && lv[0] == 0 && lv[2] == 0 && w == lv[1], "difference localized to layer 1 V");
        CHECK(g < lv[1], "global error dilutes a single-layer change (%.2e vs %.2e)", g, lv[1]);
        nl_kv_view_free(&a); nl_kv_view_free(&b); free(c2);
    }

    /* rejections */
    {
        uint16_t ** kv; int32_t p2[4] = {0, 1, 2, 3};
        buf_t b = fake_llama(4, 1, 8, 8, 0, p2, &kv); const char * err = NULL;
        uint8_t * x = malloc(b.n + 1);
        memcpy(x, b.p, b.n); x[b.n] = 0;
        CHECK(nl_kv_from_llama(x, b.n + 1, NULL, 0, NULL, &err) == 0, "trailing byte rejected");
        CHECK(nl_kv_from_llama(b.p, b.n - 1, NULL, 0, NULL, &err) == 0, "truncation rejected");
        memcpy(x, b.p, b.n); uint32_t rot = 64; memcpy(x + 16 + 4 * 12 + 8, &rot, 4);
        CHECK(nl_kv_from_llama(x, b.n, NULL, 0, NULL, &err) == 0 && strstr(err, "rotated"), "rotated cache rejected");
        memcpy(x, b.p, b.n); uint32_t two = 2; memcpy(x + 16 + 4, &two, 4);
        CHECK(nl_kv_from_llama(x, b.n, NULL, 0, NULL, &err) == 0, "multi-sequence cell rejected");
        memcpy(x, b.p, b.n); int32_t bf16 = 30; memcpy(x + 16 + 4 * 12 + 16, &bf16, 4);
        CHECK(nl_kv_from_llama(x, b.n, NULL, 0, NULL, &err) == 0, "non-f16 cache rejected");
        memcpy(x, b.p, b.n); int32_t dup = 0; memcpy(x + 16 + 12, &dup, 4);
        CHECK(nl_kv_from_llama(x, b.n, NULL, 0, NULL, &err) == 0 && strstr(err, "duplicate"), "duplicate positions rejected");
        free(x); for (int l = 0; l < 2; l++) free(kv[l]); free(kv); free(b.p);
        uint8_t junk[200] = {0};
        CHECK(nl_kv_parse(junk, sizeof junk, &(nl_kv_view_t){0}, &err) != 0, "junk is not NLKV");
    }
    free(canon[0]); free(canon[1]);
}

/* ------------------------------------------------------- wire format v3 */

static void test_tx(void) {
    nl_key_t k; char path[] = "/tmp/nltest.keyXXXXXX"; int fd = mkstemp(path); close(fd); unlink(path);
    CHECK(nl_key_generate(path, &k) == 0, "keygen");
    const uint32_t D = 16, S = 5; float tr[16 * 5]; for (uint32_t i = 0; i < D * S; i++) tr[i] = (float) i * 0.25f;
    uint8_t pay[300]; for (int i = 0; i < 300; i++) pay[i] = (uint8_t) i;
    int32_t toks[7] = {1, 2, 3, 4, 5, 6, 7};
    nl_tx_hdr_t h; memset(&h, 0, sizeof h);
    h.msg_type = NL_MSG_TRANSCRIPT; h.dtype = NL_DT_F32; h.n_embd = D; h.n_steps = S; h.n_input_tokens = 7;
    h.payload_len = sizeof pay; h.payload_fmt = NL_PAYLOAD_NONE;
    snprintf(h.backend_desc, sizeof h.backend_desc, "test backend");
    memset(h.backend_id, 0xAB, 32);

    /* in place, in a caller buffer */
    size_t len = nl_tx_layout(&h);
    uint8_t * buf = calloc(1, len);
    memcpy(buf, &h, sizeof h); memcpy(buf + sizeof h, tr, sizeof tr); memcpy(buf + sizeof h + sizeof tr, pay, sizeof pay);
    CHECK(nl_tx_finalize(buf, len, toks, NULL, 0, &k) == 0, "finalize in place");
    nl_tx_view_t v; const char * err = NULL;
    CHECK(nl_tx_parse(buf, len, &v, &err) == 0 && nl_tx_verify(&v, &err) == 0, "v3 in-place verifies: %s", err ? err : "");
    CHECK(v.hdr->version == 3 && !strcmp(v.hdr->backend_desc, "test backend"), "v3 fields");
    ((nl_tx_hdr_t *) buf)->backend_id[0] ^= 1;
    CHECK(nl_tx_verify(&v, &err) != 0, "backend id is signed");
    ((nl_tx_hdr_t *) buf)->backend_id[0] ^= 1;
    ((nl_tx_hdr_t *) buf)->backend_desc[0] ^= 1;
    CHECK(nl_tx_verify(&v, &err) != 0, "backend descriptor is signed");
    ((nl_tx_hdr_t *) buf)->backend_desc[0] ^= 1;
    memset(((nl_tx_hdr_t *) buf)->backend_desc, 'x', NL_BACKEND_DESC);
    CHECK(nl_tx_parse(buf, len, &v, &err) != 0, "unterminated descriptor rejected");

    /* the allocating builder produces the same structure; chain */
    uint8_t id0[32], id1[32]; size_t l0, l1;
    nl_tx_hdr_t h0 = h, h1 = h;
    uint8_t * m0 = nl_tx_build(&h0, NULL, tr, pay, toks, NULL, 0, &k, &l0); nl_tx_id(&h0, id0);
    uint8_t * m1 = nl_tx_build(&h1, NULL, tr, pay, toks, id0, 1, &k, &l1); nl_tx_id(&h1, id1);
    nl_chain_t c; memset(&c, 0, sizeof c);
    CHECK(nl_chain_check(&c, (nl_tx_hdr_t *) m0, id0) == NULL && nl_chain_check(&c, (nl_tx_hdr_t *) m1, id1) == NULL, "chain ok");
    CHECK(nl_chain_check(&c, (nl_tx_hdr_t *) m1, id1) != NULL, "replay detected");
    nl_chain_t c2; memset(&c2, 0, sizeof c2);
    CHECK(nl_chain_check(&c2, (nl_tx_hdr_t *) m1, id1) != NULL, "missing first message detected");
    {   /* best-effort resync: a reported loss lets the chain jump forward once, never back */
        nl_tx_hdr_t h2 = h; uint8_t id2[32]; size_t l2;
        uint8_t * m2 = nl_tx_build(&h2, NULL, tr, pay, toks, id1, 2, &k, &l2); nl_tx_id(&h2, id2);
        nl_chain_t cr; memset(&cr, 0, sizeof cr);
        CHECK(nl_chain_check(&cr, (nl_tx_hdr_t *) m0, id0) == NULL, "resync: first");
        CHECK(nl_chain_check(&cr, (nl_tx_hdr_t *) m2, id2) != NULL, "gap without a reported loss is an error");
        nl_chain_resync(&cr);
        CHECK(nl_chain_check(&cr, (nl_tx_hdr_t *) m0, id0) != NULL, "resync never accepts going back");
        CHECK(nl_chain_check(&cr, (nl_tx_hdr_t *) m2, id2) == NULL, "after a reported loss the chain jumps forward");
        CHECK(nl_chain_check(&cr, (nl_tx_hdr_t *) m2, id2) != NULL, "and is strict again afterwards");
        nl_chain_t cn; memset(&cn, 0, sizeof cn); nl_chain_resync(&cn);
        CHECK(nl_chain_check(&cn, (nl_tx_hdr_t *) m1, id1) == NULL, "a reader that joined mid-stream after a loss can anchor");
        free(m2);
    }
    uint8_t other[32] = {1}; nl_chain_t c3; memset(&c3, 0, sizeof c3); c3.expect_pk = other;
    CHECK(nl_chain_check(&c3, (nl_tx_hdr_t *) m0, id0) != NULL, "identity pinning");
    /* kvlat in v3 must declare NLKV */
    nl_tx_hdr_t hk = h; hk.msg_type = NL_MSG_KVLAT; hk.payload_fmt = NL_PAYLOAD_LLAMA; size_t lk;
    uint8_t * mk = nl_tx_build(&hk, NULL, tr, pay, toks, NULL, 0, &k, &lk);
    CHECK(nl_tx_parse(mk, lk, &v, &err) != 0, "v3 kvlat with a llama-internal payload rejected");
    {   /* M6: batch composition fields are signed and validated */
        nl_tx_hdr_t hb = h; size_t lb;
        hb.batch_seqs = 8; hb.batch_n = 5; hb.batch_group = 3; hb.batch_slot = 4; hb.seq_ctx = 1024;
        uint8_t * mb = nl_tx_build(&hb, NULL, tr, pay, toks, NULL, 0, &k, &lb);
        CHECK(nl_tx_parse(mb, lb, &v, &err) == 0 && nl_tx_verify(&v, &err) == 0, "batched message verifies");
        ((nl_tx_hdr_t *) mb)->batch_slot = 2;
        CHECK(nl_tx_verify(&v, &err) != 0, "batch slot is signed");
        free(mb);
        struct { uint32_t seqs, n, slot, ctx, group; const char * what; } bad[] = {
            { 8, 0, 0, 1024, 0, "batch_n 0" }, { 8, 9, 0, 1024, 0, "batch_n > batch_seqs" },
            { 8, 4, 4, 1024, 0, "slot outside the group" }, { 8, 4, 1, 0, 0, "no seq_ctx" },
            { 0, 1, 0, 0, 0, "batch fields without batch_seqs" }, { 0, 0, 0, 0, 7, "group without batch_seqs" },
        };
        for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
            nl_tx_hdr_t hx = h; size_t lx;
            hx.batch_seqs = bad[i].seqs; hx.batch_n = bad[i].n; hx.batch_slot = bad[i].slot; hx.seq_ctx = bad[i].ctx; hx.batch_group = bad[i].group;
            uint8_t * mx = nl_tx_build(&hx, NULL, tr, pay, toks, NULL, 0, &k, &lx);
            CHECK(nl_tx_parse(mx, lx, &v, &err) != 0, "rejected: %s", bad[i].what);
            free(mx);
        }
    }
    free(buf); free(m0); free(m1); free(mk); unlink(path);
}

/* ---------------------------------------------------------------- ring */

static void fill_msg(uint8_t * p, size_t n, uint64_t seed) {
    uint64_t s = seed * 0x9E3779B97F4A7C15ULL + 1;
    for (size_t i = 0; i < n; i += 8) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; size_t c = n - i < 8 ? n - i : 8; memcpy(p + i, &s, c); }
}
static size_t msg_size(uint64_t i) { return 1000 + (size_t)((i * 7919u) % 180000u); }

/* consumer process: checks order, content and validity; exits with a status code */
static int consumer(const char * path, int reliable, int slow_us, int crash_after, int expect_n) {
    nl_ring_t * r; const char * err;
    for (int t = 0; t < 2000 && nl_ring_join(path, &r, &err); t++) usleep(1000);
    if (!r) return 10;
    if (reliable && nl_ring_attach_reliable(r, &err)) return 11;
    uint64_t want = 0; int got = 0, lost = 0, bad = 0;
    nl_frag_t f;
    for (;;) {
        int rc = nl_ring_wait(r, &f, 20000);
        if (rc == NL_RING_EOS) break;
        if (rc == NL_RING_EMPTY) return 12;
        if (rc == NL_RING_OVERRUN) { if (reliable) return 13; lost += (int) f.seq; want += f.seq; continue; }
        if (f.seq != want) return 14;
        uint8_t id[32]; nl_blake3(f.data, f.sz, id);
        int intact = !memcmp(id, f.id, 32) && f.sz == msg_size(f.seq);
        if (slow_us) usleep((useconds_t) slow_us);
        if (nl_ring_still_valid(r, &f)) { if (!intact) bad++; got++; }
        else { if (reliable) return 15; lost++; }
        nl_ring_release(r, &f);
        want = f.seq + 1;
        if (crash_after && got == crash_after) _exit(0);      /* dies holding its credit slot */
    }
    nl_ring_leave(r);
    if (bad) return 16;
    if (got + lost != expect_n) return 17;
    if (reliable && lost) return 18;
    if (!reliable && slow_us && lost == 0) return 19;          /* a slow best-effort reader must have been lapped */
    return 0;
}

static int produce(const char * path, uint32_t depth, uint64_t dsz, uint32_t dead_ms, int n, uint64_t * stall) {
    nl_ring_t * r; const char * err;
    if (nl_ring_create(path, depth, dsz, dead_ms, &r, &err)) { fprintf(stderr, "%s\n", err); return -1; }
    usleep(50000);                                             /* let consumers attach */
    for (int i = 0; i < n; i++) {
        size_t sz = msg_size((uint64_t) i);
        uint8_t * p = nl_ring_reserve(r, sz, 20000);
        if (!p) { nl_ring_leave(r); return -2; }
        fill_msg(p, sz, (uint64_t) i);
        uint8_t id[32]; nl_blake3(p, sz, id);
        nl_ring_publish(r, sz, id);
    }
    nl_ring_close(r);
    *stall = nl_ring_stall_ns(r);
    usleep(100000);
    nl_ring_leave(r);
    return 0;
}

static void test_ring(void) {
    char path[64]; snprintf(path, sizeof path, "/dev/shm/nltest-ring-%d", (int) getpid());
    const int N = 300;
    struct { const char * name; int reliable, slow_us, crash_after; uint32_t dead_ms; } sc[] = {
        { "reliable consumer, fast", 1, 0, 0, 0 },
        { "reliable consumer, slow: backpressure, no loss", 1, 300, 0, 0 },
        { "best-effort consumer, slow: lapped, loss reported, delivered bytes intact", 0, 300, 0, 0 },
        { "reliable consumer crashes: producer continues after the dead timeout", 1, 0, 40, 300 },
    };
    for (size_t t = 0; t < sizeof sc / sizeof sc[0]; t++) {
        unlink(path);
        pid_t c1 = fork();
        if (c1 == 0) _exit(consumer(path, sc[t].reliable, sc[t].slow_us, sc[t].crash_after, N));
        pid_t c2 = fork();                                      /* a second, fast, reliable reader alongside */
        if (c2 == 0) _exit(consumer(path, 1, 0, 0, N));
        uint64_t stall = 0;
        int pr = produce(path, 8, 1u << 20, sc[t].dead_ms, N, &stall);
        int s1, s2; waitpid(c1, &s1, 0); waitpid(c2, &s2, 0);
        int e1 = WIFEXITED(s1) ? WEXITSTATUS(s1) : 100 + WTERMSIG(s1), e2 = WIFEXITED(s2) ? WEXITSTATUS(s2) : 100 + WTERMSIG(s2);
        CHECK(pr == 0 && e1 == 0 && e2 == 0, "%s: producer %d, consumer %d, second consumer %d", sc[t].name, pr, e1, e2);
        if (t == 1) CHECK(stall > 50000000ull, "slow reliable reader stalled the producer (%.0f ms)", stall / 1e6);
        if (t == 2) CHECK(stall < 2000000000ull, "best-effort reader did not stall the producer");
        fprintf(stderr, "  ring: %-72s stall %6.0f ms\n", sc[t].name, stall / 1e6);
    }
    /* consumers map the data read-only */
    unlink(path);
    nl_ring_t * r; const char * err;
    CHECK(nl_ring_create(path, 4, 1u << 16, 0, &r, &err) == 0, "create");
    uint8_t * p = nl_ring_reserve(r, 100, 0); memset(p, 7, 100); uint8_t id[32] = {0}; nl_ring_publish(r, 100, id);
    pid_t c = fork();
    if (c == 0) {
        nl_ring_t * q; nl_frag_t f;
        if (nl_ring_join(path, &q, &err) || nl_ring_poll(q, &f) != NL_RING_OK) _exit(1);
        ((volatile uint8_t *) f.data)[0] = 1;                   /* must fault */
        _exit(0);
    }
    int st; waitpid(c, &st, 0);
    CHECK(WIFSIGNALED(st) && WTERMSIG(st) == SIGSEGV, "a consumer cannot write into the shared messages");
    /* producer exit without close is seen as end of stream */
    nl_ring_leave(r);
    CHECK(nl_ring_create(path, 4, 1u << 16, 0, &r, &err) != 0, "create refuses an existing ring");
    unlink(path);
    pid_t pp = fork();
    if (pp == 0) { nl_ring_t * w; if (nl_ring_create(path, 4, 1u << 16, 0, &w, &err)) _exit(1); usleep(200000); _exit(0); }
    usleep(50000);
    nl_ring_t * q; nl_frag_t f;
    CHECK(nl_ring_join(path, &q, &err) == 0, "join");
    waitpid(pp, &st, 0);
    CHECK(nl_ring_wait(q, &f, 2000) == NL_RING_EOS, "producer death reads as end of stream");
    nl_ring_leave(q);
    unlink(path);
}

int main(void) {
    test_nlkv();
    test_tx();
    test_ring();
    printf("%d checks passed, %d failed\n", n_ok, n_bad);
    return n_bad ? 1 : 0;
}
