/* nl_shm.c: see nl_shm.h */
#define _GNU_SOURCE
#include "nl_shm.h"
#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <time.h>
#include <unistd.h>

#define HUGETLBFS_MAGIC 0x958458f6
#define FREE_SLOT  UINT64_MAX
#define IN_PROGRESS UINT64_MAX

typedef struct {
    uint64_t magic;
    uint32_t version, depth;
    uint64_t data_sz, frag_off, cons_off, data_off, total_sz;
    uint32_t dead_ms, hugetlb;
    int32_t  producer_pid; uint32_t pad0;
    _Alignas(64) _Atomic uint64_t seq_next;          /* messages published so far (own cache line) */
    _Alignas(64) _Atomic uint64_t seq_reclaim;       /* oldest seq whose bytes are intact */
    _Alignas(64) _Atomic uint64_t eos;               /* 1 = producer closed */
} ctl_t;

typedef struct {
    _Atomic uint64_t seq;
    uint64_t off, sz, ts;
    uint8_t  id[32];
} frag_slot_t;
_Static_assert(sizeof(frag_slot_t) == 64, "frag slot must be one cache line");

typedef struct {
    _Atomic uint64_t fseq;         /* next seq this consumer needs; FREE_SLOT if unused */
    _Atomic uint64_t heartbeat_ns;
    _Atomic int32_t  pid;
    uint8_t pad[64 - 20];
} cons_slot_t;
_Static_assert(sizeof(cons_slot_t) == 64, "consumer slot must be one cache line");

struct nl_ring {
    int fd;
    uint8_t * ctl_map; size_t ctl_len;      /* control + mcache + cons: read-write */
    uint8_t * data_map; size_t data_len;    /* dcache: read-write for the producer, read-only for consumers */
    ctl_t * ctl; frag_slot_t * frag; cons_slot_t * cons; uint8_t * data;
    uint32_t mask;
    int producer;
    /* producer state */
    uint64_t wpos, res_off, res_sz, stall_ns;
    uint64_t * pend_off, * pend_sz;          /* per mcache slot: where that message's bytes live */
    /* consumer state */
    uint64_t next; int cons_idx;
};

static uint64_t mono_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t) t.tv_sec * 1000000000ull + (uint64_t) t.tv_nsec; }
static void backoff(unsigned * n) {
    if (*n < 64) { (*n)++; sched_yield(); return; }
    struct timespec ts = { 0, *n < 1000 ? 20000 : 200000 };   /* 20 us, then 200 us */
    (*n)++; nanosleep(&ts, NULL);
}
static uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

static int map_ring(nl_ring_t * r, int producer, const char ** err) {
    ctl_t hdr;
    if (pread(r->fd, &hdr, sizeof hdr, 0) != (ssize_t) sizeof hdr) { *err = "ring: cannot read header"; return -1; }
    if (hdr.magic != NL_RING_MAGIC || hdr.version != NL_RING_VERSION) { *err = "ring: bad magic or version"; return -1; }
    if (!hdr.depth || (hdr.depth & (hdr.depth - 1)) || hdr.data_off % 4096 || hdr.total_sz != hdr.data_off + hdr.data_sz) { *err = "ring: corrupt geometry"; return -1; }
    struct stat st;
    if (fstat(r->fd, &st) || (uint64_t) st.st_size < hdr.total_sz) { *err = "ring: file shorter than its geometry"; return -1; }
    r->ctl_len = hdr.data_off; r->data_len = hdr.data_sz;
    r->ctl_map = mmap(NULL, r->ctl_len, PROT_READ | PROT_WRITE, MAP_SHARED, r->fd, 0);
    if (r->ctl_map == MAP_FAILED) { r->ctl_map = NULL; *err = "ring: mmap control failed"; return -1; }
    r->data_map = mmap(NULL, r->data_len, producer ? (PROT_READ | PROT_WRITE) : PROT_READ, MAP_SHARED | MAP_POPULATE, r->fd, (off_t) hdr.data_off);
    if (r->data_map == MAP_FAILED) { r->data_map = NULL; *err = "ring: mmap data failed"; return -1; }
    r->ctl = (ctl_t *) r->ctl_map;
    r->frag = (frag_slot_t *)(r->ctl_map + hdr.frag_off);
    r->cons = (cons_slot_t *)(r->ctl_map + hdr.cons_off);
    r->data = r->data_map;
    r->mask = hdr.depth - 1;
    r->producer = producer;
    r->cons_idx = -1;
    return 0;
}

int nl_ring_create(const char * path, uint32_t depth, uint64_t data_sz, uint32_t dead_ms,
                   nl_ring_t ** out, const char ** err) {
    *out = NULL;
    if (!depth || (depth & (depth - 1)) || depth > (1u << 20)) { *err = "ring: depth must be a power of 2"; return -1; }
    if (data_sz < 4096) { *err = "ring: data region too small"; return -1; }
    int fd = open(path, O_RDWR | O_CREAT | O_EXCL, 0600);
    if (fd < 0) { *err = errno == EEXIST ? "ring: file exists (remove it first)" : "ring: cannot create file"; return -1; }
    struct statfs sf; int huge = fstatfs(fd, &sf) == 0 && (unsigned long) sf.f_type == HUGETLBFS_MAGIC;
    uint64_t page = huge ? (2u << 20) : 4096;
    ctl_t h; memset(&h, 0, sizeof h);
    h.magic = NL_RING_MAGIC; h.version = NL_RING_VERSION; h.depth = depth;
    h.frag_off = align_up(sizeof(ctl_t), 64);
    h.cons_off = h.frag_off + (uint64_t) depth * sizeof(frag_slot_t);
    h.data_off = align_up(h.cons_off + NL_RING_MAX_CONS * sizeof(cons_slot_t), page);
    h.data_sz = align_up(data_sz, page);
    h.total_sz = h.data_off + h.data_sz;
    h.dead_ms = dead_ms ? dead_ms : 30000; h.hugetlb = (uint32_t) huge;
    h.producer_pid = (int32_t) getpid();
    if (ftruncate(fd, (off_t) h.total_sz)) { close(fd); unlink(path); *err = "ring: cannot size file (hugepages available?)"; return -1; }
    nl_ring_t * r = calloc(1, sizeof *r);
    if (!r) { close(fd); unlink(path); *err = "out of memory"; return -1; }
    r->fd = fd;
    /* write the header through the mapping so hugetlbfs (no write(2)) works too */
    uint8_t * m = mmap(NULL, h.data_off, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) { close(fd); unlink(path); free(r); *err = "ring: mmap failed"; return -1; }
    memset(m, 0, h.data_off);
    memcpy(m, &h, sizeof h);
    frag_slot_t * fs = (frag_slot_t *)(m + h.frag_off);
    for (uint32_t i = 0; i < depth; i++) atomic_store(&fs[i].seq, IN_PROGRESS);   /* nothing published */
    cons_slot_t * cs = (cons_slot_t *)(m + h.cons_off);
    for (int i = 0; i < NL_RING_MAX_CONS; i++) atomic_store(&cs[i].fseq, FREE_SLOT);
    ctl_t * c = (ctl_t *) m;
    atomic_store(&c->seq_next, 0); atomic_store(&c->seq_reclaim, 0); atomic_store(&c->eos, 0);
    munmap(m, h.data_off);
    if (map_ring(r, 1, err)) { nl_ring_leave(r); unlink(path); return -1; }
    r->pend_off = calloc(depth, sizeof(uint64_t)); r->pend_sz = calloc(depth, sizeof(uint64_t));
    if (!r->pend_off || !r->pend_sz) { nl_ring_leave(r); unlink(path); *err = "out of memory"; return -1; }
    *out = r;
    return 0;
}

int nl_ring_join(const char * path, nl_ring_t ** out, const char ** err) {
    *out = NULL;
    int fd = open(path, O_RDWR);
    if (fd < 0) { *err = "ring: cannot open (is the producer running?)"; return -1; }
    nl_ring_t * r = calloc(1, sizeof *r);
    if (!r) { close(fd); *err = "out of memory"; return -1; }
    r->fd = fd;
    if (map_ring(r, 0, err)) { nl_ring_leave(r); return -1; }
    r->next = atomic_load(&r->ctl->seq_reclaim);       /* oldest message still intact */
    *out = r;
    return 0;
}

int nl_ring_attach_reliable(nl_ring_t * r, const char ** err) {
    for (int i = 0; i < NL_RING_MAX_CONS; i++) {
        uint64_t f = FREE_SLOT;
        atomic_store(&r->cons[i].heartbeat_ns, mono_ns());
        uint64_t start = atomic_load(&r->ctl->seq_reclaim);
        if (atomic_compare_exchange_strong(&r->cons[i].fseq, &f, start)) {
            atomic_store(&r->cons[i].pid, (int32_t) getpid());
            r->cons_idx = i; r->next = start;
            /* the producer may have reclaimed past start before seeing our slot */
            uint64_t rc = atomic_load(&r->ctl->seq_reclaim);
            if (rc > start) { r->next = rc; atomic_store(&r->cons[i].fseq, rc); }
            return 0;
        }
    }
    *err = "ring: no free consumer slot";
    return -1;
}

void nl_ring_heartbeat(nl_ring_t * r) {
    if (r->cons_idx >= 0) atomic_store_explicit(&r->cons[r->cons_idx].heartbeat_ns, mono_ns(), memory_order_relaxed);
}

void nl_ring_leave(nl_ring_t * r) {
    if (!r) return;
    if (r->cons_idx >= 0 && r->cons) atomic_store(&r->cons[r->cons_idx].fseq, FREE_SLOT);
    if (r->data_map) munmap(r->data_map, r->data_len);
    if (r->ctl_map) munmap(r->ctl_map, r->ctl_len);
    if (r->fd >= 0) close(r->fd);
    free(r->pend_off); free(r->pend_sz); free(r);
}

uint32_t nl_ring_depth(const nl_ring_t * r) { return r->mask + 1; }
uint64_t nl_ring_data_sz(const nl_ring_t * r) { return r->data_len; }
int nl_ring_is_hugetlb(const nl_ring_t * r) { return (int) r->ctl->hugetlb; }
uint64_t nl_ring_stall_ns(const nl_ring_t * r) { return r->stall_ns; }
int nl_ring_n_reliable(const nl_ring_t * r) {
    int n = 0;
    for (int i = 0; i < NL_RING_MAX_CONS; i++) if (atomic_load(&r->cons[i].fseq) != FREE_SLOT) n++;
    return n;
}

/* ------------------------------------------------------------- producer */

/* lowest fseq among live reliable consumers (UINT64_MAX if none) */
static uint64_t min_credit(nl_ring_t * r, uint64_t now) {
    uint64_t m = UINT64_MAX, dead = (uint64_t) r->ctl->dead_ms * 1000000ull;
    for (int i = 0; i < NL_RING_MAX_CONS; i++) {
        uint64_t f = atomic_load_explicit(&r->cons[i].fseq, memory_order_acquire);
        if (f == FREE_SLOT) continue;
        uint64_t hb = atomic_load_explicit(&r->cons[i].heartbeat_ns, memory_order_relaxed);
        if (now > hb && now - hb > dead) continue;          /* stale: no longer holds the producer back */
        if (f < m) m = f;
    }
    return m;
}

uint8_t * nl_ring_reserve(nl_ring_t * r, size_t sz, int timeout_ms) {
    if (!r->producer || sz == 0 || sz > r->data_len) return NULL;
    uint64_t off = align_up(r->wpos, 64);
    if (off + sz > r->data_len) off = 0;                  /* wrap: messages are contiguous */
    uint64_t s = atomic_load_explicit(&r->ctl->seq_next, memory_order_relaxed);
    /* everything older than `need` must be reclaimed: the mcache slot we will overwrite, and
     * any earlier message whose bytes overlap [off, off + sz) */
    uint64_t need = s >= (uint64_t)(r->mask + 1) ? s - r->mask : 0;
    uint64_t lo = atomic_load_explicit(&r->ctl->seq_reclaim, memory_order_relaxed);
    for (uint64_t q = lo; q < s; q++) {
        uint64_t po = r->pend_off[q & r->mask], ps = r->pend_sz[q & r->mask];
        if (po < off + sz && off < po + ps && q + 1 > need) need = q + 1;
    }
    if (need < lo) need = lo;
    /* backpressure: wait until every live reliable consumer has released everything below need */
    uint64_t t0 = mono_ns(); unsigned bo = 0;
    for (;;) {
        uint64_t now = mono_ns(), mc = min_credit(r, now);
        if (mc == UINT64_MAX || mc >= need) break;
        if (timeout_ms >= 0 && now - t0 > (uint64_t) timeout_ms * 1000000ull) { r->stall_ns += now - t0; return NULL; }
        backoff(&bo);
    }
    r->stall_ns += mono_ns() - t0;
    /* seqlock: announce the reclaim before touching the bytes */
    atomic_store_explicit(&r->ctl->seq_reclaim, need, memory_order_seq_cst);
    atomic_thread_fence(memory_order_seq_cst);
    r->res_off = off; r->res_sz = sz;
    return r->data + off;
}

uint64_t nl_ring_publish(nl_ring_t * r, size_t sz, const uint8_t id[32]) {
    if (sz > r->res_sz) sz = r->res_sz;
    uint64_t s = atomic_load_explicit(&r->ctl->seq_next, memory_order_relaxed);
    frag_slot_t * f = &r->frag[s & r->mask];
    atomic_store_explicit(&f->seq, IN_PROGRESS, memory_order_relaxed);
    atomic_thread_fence(memory_order_release);
    f->off = r->res_off; f->sz = sz; f->ts = mono_ns();
    memcpy(f->id, id, 32);
    r->pend_off[s & r->mask] = r->res_off; r->pend_sz[s & r->mask] = sz;
    atomic_store_explicit(&f->seq, s, memory_order_release);        /* message bytes and fields visible */
    atomic_store_explicit(&r->ctl->seq_next, s + 1, memory_order_release);
    r->wpos = r->res_off + sz; r->res_sz = 0;
    return s;
}

void nl_ring_close(nl_ring_t * r) { atomic_store_explicit(&r->ctl->eos, 1, memory_order_release); }

/* ------------------------------------------------------------- consumer */

int nl_ring_poll(nl_ring_t * r, nl_frag_t * out) {
    uint64_t e = r->next;
    frag_slot_t * f = &r->frag[e & r->mask];
    uint64_t s1 = atomic_load_explicit(&f->seq, memory_order_acquire);
    if (s1 == e) {
        out->seq = e; out->sz = f->sz; out->ts_pub_ns = f->ts; memcpy(out->id, f->id, 32);
        uint64_t off = f->off;
        atomic_thread_fence(memory_order_acquire);
        uint64_t s2 = atomic_load_explicit(&f->seq, memory_order_relaxed);
        uint64_t rc = atomic_load_explicit(&r->ctl->seq_reclaim, memory_order_acquire);
        if (s2 == e && rc <= e && off + out->sz <= r->data_len) {
            out->data = r->data + off;
            r->next = e + 1;
            return NL_RING_OK;
        }
    }
    /* not (or no longer) the message we expect */
    uint64_t pub = atomic_load_explicit(&r->ctl->seq_next, memory_order_acquire);
    uint64_t rc = atomic_load_explicit(&r->ctl->seq_reclaim, memory_order_acquire);
    if (rc > e) {                                           /* lapped: skip to the oldest intact */
        out->seq = rc - e; out->data = NULL; out->sz = 0;
        r->next = rc;
        if (r->cons_idx >= 0) atomic_store_explicit(&r->cons[r->cons_idx].fseq, rc, memory_order_release);
        return NL_RING_OVERRUN;
    }
    if (e >= pub) {
        if (atomic_load_explicit(&r->ctl->eos, memory_order_acquire)) return NL_RING_EOS;
        if (r->ctl->producer_pid > 0 && kill(r->ctl->producer_pid, 0) != 0 && errno == ESRCH) return NL_RING_EOS;
    }
    return NL_RING_EMPTY;
}

int nl_ring_wait(nl_ring_t * r, nl_frag_t * f, int timeout_ms) {
    uint64_t t0 = mono_ns(); unsigned bo = 0;
    for (;;) {
        int rc = nl_ring_poll(r, f);
        if (rc != NL_RING_EMPTY) return rc;
        nl_ring_heartbeat(r);
        if (timeout_ms >= 0 && mono_ns() - t0 > (uint64_t) timeout_ms * 1000000ull) return NL_RING_EMPTY;
        backoff(&bo);
    }
}

int nl_ring_still_valid(const nl_ring_t * r, const nl_frag_t * f) {
    atomic_thread_fence(memory_order_acquire);
    return atomic_load_explicit(&r->ctl->seq_reclaim, memory_order_acquire) <= f->seq;
}

void nl_ring_release(nl_ring_t * r, const nl_frag_t * f) {
    if (r->cons_idx < 0) return;
    atomic_store_explicit(&r->cons[r->cons_idx].heartbeat_ns, mono_ns(), memory_order_relaxed);
    atomic_store_explicit(&r->cons[r->cons_idx].fseq, f->seq + 1, memory_order_release);
}
