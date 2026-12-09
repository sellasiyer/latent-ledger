/* nl_shm.h: zero-copy shared-memory transport for latent messages (M5).
 *
 * One producer (a sending agent) and any number of consumers (receivers, verifiers, an archiver
 * that appends to the ledger) share one memory-mapped file, in /dev/shm or on hugetlbfs. The
 * design follows Firedancer's tango layer:
 *
 *   control  : magic, geometry, seq_next (count published), seq_reclaim (oldest message whose
 *              bytes are still intact), end-of-stream flag, producer pid
 *   mcache   : depth fragment slots of 64 bytes {seq, offset, size, publish time, message id}
 *   cons     : one slot per reliable consumer {fseq = next seq it needs, heartbeat}
 *   dcache   : data region. A message is written once, contiguously, by the producer, and read
 *              in place by every consumer. Consumers map it read-only.
 *
 * Publication is lock-free: the producer writes the message, then the slot fields, then the
 * slot's seq with release ordering. A consumer reads the slot (acquire), checks seq, and reads
 * the message in place. Before reusing data or a slot, the producer advances seq_reclaim; a
 * consumer that finished with a message checks seq_reclaim to know the bytes it used were
 * still intact (seqlock-style). Reliable consumers return credits through fseq, so the
 * producer never reclaims what they have not released (backpressure); best-effort consumers
 * can be lapped and are told how many messages they lost. A reliable consumer whose heartbeat
 * is older than the ring's dead timeout no longer holds the producer back.
 *
 * Plain C11 with <stdatomic.h>, Linux (mmap, fstatfs). No llama.cpp dependency.
 */
#ifndef NL_SHM_H
#define NL_SHM_H
#include <stddef.h>
#include <stdint.h>

#define NL_RING_MAGIC   0x31474E4952584C4EULL   /* "NLXRING1" little-endian */
#define NL_RING_VERSION 1
#define NL_RING_MAX_CONS 16

typedef struct nl_ring nl_ring_t;

typedef struct {
    uint64_t seq;           /* message sequence number in this ring (0, 1, ...) */
    const uint8_t * data;   /* points into the shared mapping (read-only for consumers) */
    size_t sz;
    uint64_t ts_pub_ns;     /* CLOCK_MONOTONIC at publish */
    uint8_t id[32];         /* message id as published (BLAKE3 of the header) */
} nl_frag_t;

enum { NL_RING_OK = 1, NL_RING_EMPTY = 0, NL_RING_OVERRUN = -1, NL_RING_EOS = -2 };

/* producer side */
int  nl_ring_create(const char * path, uint32_t depth, uint64_t data_sz, uint32_t dead_ms,
                    nl_ring_t ** out, const char ** err);         /* depth: power of 2 */
/* reserve sz contiguous bytes for the next message; waits for reliable consumers' credits
 * (up to timeout_ms, -1 = forever). Returns NULL on timeout or if sz cannot fit. */
uint8_t * nl_ring_reserve(nl_ring_t * r, size_t sz, int timeout_ms);
/* publish the region returned by the last reserve (sz may be smaller than reserved) */
uint64_t nl_ring_publish(nl_ring_t * r, size_t sz, const uint8_t id[32]);
void nl_ring_close(nl_ring_t * r);                               /* end of stream */
uint64_t nl_ring_stall_ns(const nl_ring_t * r);                  /* time spent waiting for credits */
int  nl_ring_n_reliable(const nl_ring_t * r);                    /* live reliable consumers attached */

/* consumer side */
int  nl_ring_join(const char * path, nl_ring_t ** out, const char ** err);
int  nl_ring_attach_reliable(nl_ring_t * r, const char ** err);  /* claim a credit slot */
/* poll for the next message. OK: *f filled. EMPTY: nothing yet. OVERRUN: f->seq = messages
 * lost, the consumer skipped ahead. EOS: producer closed (or died) and everything was read. */
int  nl_ring_poll(nl_ring_t * r, nl_frag_t * f);
int  nl_ring_wait(nl_ring_t * r, nl_frag_t * f, int timeout_ms); /* poll with backoff */
int  nl_ring_still_valid(const nl_ring_t * r, const nl_frag_t * f);   /* bytes were intact throughout */
void nl_ring_release(nl_ring_t * r, const nl_frag_t * f);        /* done with f (credit back) */
void nl_ring_heartbeat(nl_ring_t * r);

/* both */
void nl_ring_leave(nl_ring_t * r);                               /* unmap; a reliable slot is freed */
uint32_t nl_ring_depth(const nl_ring_t * r);
uint64_t nl_ring_data_sz(const nl_ring_t * r);
int  nl_ring_is_hugetlb(const nl_ring_t * r);

#endif
