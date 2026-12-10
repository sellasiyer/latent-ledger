/* nl_tx.h: signed, hash-chained latent messages ("latent transactions"), wire format v3.
 *
 *   message = header (512 bytes, fixed) | parents[n_parents][32] | transcript | payload
 *
 *   transcript : the latent vectors the sender emitted, n_steps x n_embd f32. An auditor
 *                replays the sender's model on the committed inputs, feeds these vectors,
 *                and checks that each one is what the model really emits at that step.
 *   payload    : what the receiver consumes (e.g. the KV entries of the latent steps).
 *                v3: in the canonical NLKV layout (nl_kv.h), independent of llama.cpp's version.
 *
 * v3 also commits to the sender's backend (backend_id: BLAKE3 of a descriptor of the
 * llama/ggml build, devices and settings that decide the floating-point bits). An auditor
 * whose descriptor matches must reproduce every bit (strict exact tier); otherwise it
 * falls back to the tolerant tier. v2 messages still parse and verify.
 *
 * Integrity layers:
 *   transport : section hashes (BLAKE3) + Ed25519 signature over the header digest
 *   ordering  : per-sender chain: prev_id = id of the sender's previous message, seq + 1
 *   provenance: input_commit binds the exact input tokens and parent messages
 *   computation: replay audit (nl_audit), exact tier (bit-identical) or tolerant tier
 *
 * Building in place: nl_tx_layout() sizes a message, the caller writes the sections into a
 * buffer it owns (for example a shared-memory ring slot), and nl_tx_finalize() hashes and signs
 * them where they are. No copy of the payload is made.
 *
 * Plain C11, little-endian hosts. Crypto: vendored Monocypher (Ed25519) and BLAKE3.
 */
#ifndef NL_TX_H
#define NL_TX_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define NL_TX_MAGIC_V2 0x3230305854584C4EULL   /* v2 (as shipped in v0.1) */
#define NL_TX_MAGIC    0x3330303058544C4EULL   /* "NLTX0003" little-endian */
#define NL_TX_VERSION  3
#define NL_HASH        32

enum { NL_MSG_TRANSCRIPT = 1, NL_MSG_KVLAT = 2 };
enum { NL_DT_F32 = 1 };
enum { NL_ALIGN_SOFT = 1 };
enum { NL_PAYLOAD_NONE = 0, NL_PAYLOAD_LLAMA = 1 /* v2: llama.cpp internal blob */, NL_PAYLOAD_NLKV1 = 2 };
#define NL_BACKEND_DESC 96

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
    uint32_t payload_fmt;       /* v3: NL_PAYLOAD_* */
    /* v3, batched senders (M6): the latent steps of up to batch_seqs messages ran in one
     * forward pass per step. batch_n messages formed group batch_group; this one was slot
     * batch_slot. seq_ctx is the context size per sequence. All zero for unbatched senders.
     * Signed, so an auditor knows exactly which messages shared a pass. */
    uint32_t batch_seqs, batch_n, batch_group, batch_slot, seq_ctx;
    uint32_t reserved0[4];
    /* 32-byte commitments */
    uint8_t  agent_id[NL_HASH];        /* Ed25519 public key of the sender */
    uint8_t  model_id[NL_HASH];        /* BLAKE3 of the model file */
    uint8_t  prev_id[NL_HASH];         /* id of the sender's previous message (zero for seq 0) */
    uint8_t  input_commit[NL_HASH];    /* BLAKE3(domain | tokens | parents) */
    uint8_t  transcript_hash[NL_HASH];
    uint8_t  payload_hash[NL_HASH];
    uint8_t  backend_id[NL_HASH];      /* v3: BLAKE3 of the sender's backend descriptor (zero if unknown) */
    char     backend_desc[NL_BACKEND_DESC]; /* v3: short readable form, NUL-padded */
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

/* in place: total message length for a header whose shape fields and payload_len are set */
size_t nl_tx_layout(const nl_tx_hdr_t * hdr);
/* in place: buf (length nl_tx_layout) holds [header][parents][transcript][payload]; the header's
 * shape fields are already set. Fills chain fields, hashes, and signs, all in buf. */
int  nl_tx_finalize(uint8_t * buf, size_t len, const int32_t * input_tokens,
                     const uint8_t prev_id[NL_HASH], uint64_t seq, const nl_key_t * key);

/* parse: structural checks only (magic, version, sizes). 0 on success, else sets *err */
int  nl_tx_parse(const uint8_t * buf, size_t len, nl_tx_view_t * v, const char ** err);
/* verify: section hashes and Ed25519 signature. 0 on success, else sets *err */
int  nl_tx_verify(const nl_tx_view_t * v, const char ** err);
void nl_tx_id(const nl_tx_hdr_t * hdr, uint8_t out[NL_HASH]);

/* per-sender chain tracking (transport tier): seq increments by one and prev_id names the
 * sender's previous message. nl_chain_check returns NULL if the message extends its sender's
 * chain (and records it), else a reason. expect_pk (optional) pins the sender identity. */
#define NL_CHAIN_MAX_AGENTS 64
typedef struct {
    struct { uint8_t agent[NL_HASH], last_id[NL_HASH]; uint64_t next_seq; int resync; } ag[NL_CHAIN_MAX_AGENTS];
    int n_ag;
    int resync_new;              /* after a reported loss: an unseen agent may start mid-chain */
    const uint8_t * expect_pk;
} nl_chain_t;
const char * nl_chain_check(nl_chain_t * c, const nl_tx_hdr_t * h, const uint8_t id[NL_HASH]);
/* a best-effort reader lost messages (reported by the transport, not inferred): let each
 * sender's chain jump forward once, at its next validly signed message. Never used for
 * reliable readers or ledgers, where a gap is an error. */
void nl_chain_resync(nl_chain_t * c);

/* ledger: append-only file of [u64 length][message] records */
int  nl_ledger_append(FILE * f, const uint8_t * msg, size_t len);
uint8_t * nl_ledger_next(FILE * f, size_t * len, const char ** err);  /* NULL at EOF or error */

#endif
