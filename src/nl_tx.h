/* nl_tx.h: signed, hash-chained latent messages ("latent transactions"), wire format v2.
 *
 *   message = header (512 bytes, fixed) | parents[n_parents][32] | transcript | payload
 *
 *   transcript : the latent vectors the sender emitted, n_steps x n_embd f32. An auditor
 *                replays the sender's model on the committed inputs, feeds these vectors,
 *                and checks that each one is what the model really emits at that step.
 *   payload    : what the receiver consumes (e.g. the KV entries of the latent steps).
 *
 * Integrity layers:
 *   transport : section hashes (BLAKE3) + Ed25519 signature over the header digest
 *   ordering  : per-sender chain: prev_id = id of the sender's previous message, seq + 1
 *   provenance: input_commit binds the exact input tokens and parent messages
 *   computation: replay audit (nl_audit), exact tier (bit-identical) or tolerant tier
 *
 * Plain C11, little-endian hosts. Crypto: vendored Monocypher (Ed25519) and BLAKE3.
 */
#ifndef NL_TX_H
#define NL_TX_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define NL_TX_MAGIC    0x3230305854584C4EULL   /* "NLTX0002" little-endian */
#define NL_TX_VERSION  2
#define NL_HASH        32

enum { NL_MSG_TRANSCRIPT = 1, NL_MSG_KVLAT = 2 };
enum { NL_DT_F32 = 1 };
enum { NL_ALIGN_SOFT = 1 };

typedef struct {
    /* 8-byte fields */
    uint64_t magic;
    uint64_t seq;               /* per-sender sequence number, starts at 0 */
    uint64_t ts_ns;             /* sender wall clock, informational */
    uint64_t transcript_len;    /* bytes */
    uint64_t payload_len;       /* bytes */
    /* 4/2-byte fields */
    uint16_t version, msg_type, dtype, align;
    uint32_t flags;
    uint32_t n_parents;
    uint32_t n_embd, n_steps;
    uint32_t soft_k;
    float    soft_temp;
    uint32_t a_style;           /* agent prompt style (0 plan, 1 facts) */
    uint32_t n_input_tokens;
    uint32_t strip0, strip1;    /* token span removed from the KV before sending (kvlat) */
    uint32_t reserved0[10];
    /* 32-byte commitments */
    uint8_t  agent_id[NL_HASH];        /* Ed25519 public key of the sender */
    uint8_t  model_id[NL_HASH];        /* BLAKE3 of the model file */
    uint8_t  prev_id[NL_HASH];         /* id of the sender's previous message (zero for seq 0) */
    uint8_t  input_commit[NL_HASH];    /* BLAKE3(domain | tokens | parents) */
    uint8_t  transcript_hash[NL_HASH];
    uint8_t  payload_hash[NL_HASH];
    uint8_t  reserved1[NL_HASH * 4];
    uint8_t  sig[64];                  /* Ed25519 over nl_tx_sig_digest() */
} nl_tx_hdr_t;

_Static_assert(sizeof(nl_tx_hdr_t) == 512, "nl_tx_hdr_t must be 512 bytes");

typedef struct { uint8_t sk[64]; uint8_t pk[32]; } nl_key_t;

/* a parsed message: pointers into a caller-owned buffer */
typedef struct {
    const nl_tx_hdr_t * hdr;
    const uint8_t     * parents;      /* n_parents * 32 */
    const float       * transcript;   /* n_steps * n_embd */
    const uint8_t     * payload;
    size_t              total_len;
} nl_tx_view_t;

/* hashing */
void nl_blake3(const void * data, size_t len, uint8_t out[NL_HASH]);
int  nl_file_id(const char * path, uint8_t out[NL_HASH]);              /* BLAKE3 of a whole file; 0 on success */
void nl_input_commit(const int32_t * tokens, uint32_t n_tokens,
                     const uint8_t * parents, uint32_t n_parents, uint8_t out[NL_HASH]);
void nl_hex(const uint8_t * b, size_t n, char * out);                  /* out: 2n+1 chars */

/* keys: a key file is the 32-byte Ed25519 seed (keep it private, mode 0600) */
int  nl_key_generate(const char * path, nl_key_t * k);                  /* from /dev/urandom */
int  nl_key_load(const char * path, nl_key_t * k);

/* build: fills hashes, chain fields and signature, returns a malloc'd serialized message */
uint8_t * nl_tx_build(nl_tx_hdr_t * hdr,                /* caller sets the shape/params fields */
                      const uint8_t * parents,
                      const float * transcript, const uint8_t * payload,
                      const int32_t * input_tokens,
                      const uint8_t prev_id[NL_HASH], uint64_t seq,
                      const nl_key_t * key, size_t * out_len);

/* parse: structural checks only (magic, version, sizes). 0 on success, else sets *err */
int  nl_tx_parse(const uint8_t * buf, size_t len, nl_tx_view_t * v, const char ** err);
/* verify: section hashes and Ed25519 signature. 0 on success, else sets *err */
int  nl_tx_verify(const nl_tx_view_t * v, const char ** err);
void nl_tx_id(const nl_tx_hdr_t * hdr, uint8_t out[NL_HASH]);

/* ledger: append-only file of [u64 length][message] records */
int  nl_ledger_append(FILE * f, const uint8_t * msg, size_t len);
uint8_t * nl_ledger_next(FILE * f, size_t * len, const char ** err);  /* NULL at EOF or error */

#endif
