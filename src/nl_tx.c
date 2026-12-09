/* nl_tx.c: see nl_tx.h */
#define _GNU_SOURCE
#include "nl_tx.h"
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "monocypher.h"
#include "monocypher-ed25519.h"
#include "blake3.h"

#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "nl_tx wire format v2 assumes a little-endian host"
#endif

static const char DOM_SIG[]   = "NLTX-v2-signature";
static const char DOM_INPUT[] = "NLTX-v2-input";

void nl_blake3(const void * data, size_t len, uint8_t out[NL_HASH]) {
    blake3_hasher h; blake3_hasher_init(&h);
    blake3_hasher_update(&h, data, len);
    blake3_hasher_finalize(&h, out, NL_HASH);
}

int nl_file_id(const char * path, uint8_t out[NL_HASH]) {
    FILE * f = fopen(path, "rb");
    if (!f) return -1;
    const size_t CH = 16u << 20;
    uint8_t * buf = malloc(CH);
    if (!buf) { fclose(f); return -1; }
    blake3_hasher h; blake3_hasher_init(&h);
    size_t n;
    while ((n = fread(buf, 1, CH, f)) > 0) blake3_hasher_update(&h, buf, n);
    int bad = ferror(f);
    free(buf); fclose(f);
    if (bad) return -1;
    blake3_hasher_finalize(&h, out, NL_HASH);
    return 0;
}

void nl_input_commit(const int32_t * tokens, uint32_t n_tokens,
                     const uint8_t * parents, uint32_t n_parents, uint8_t out[NL_HASH]) {
    blake3_hasher h; blake3_hasher_init(&h);
    blake3_hasher_update(&h, DOM_INPUT, sizeof DOM_INPUT);
    blake3_hasher_update(&h, &n_tokens, sizeof n_tokens);
    if (n_tokens) blake3_hasher_update(&h, tokens, sizeof(int32_t) * n_tokens);
    blake3_hasher_update(&h, &n_parents, sizeof n_parents);
    if (n_parents) blake3_hasher_update(&h, parents, (size_t) NL_HASH * n_parents);
    blake3_hasher_finalize(&h, out, NL_HASH);
}

void nl_hex(const uint8_t * b, size_t n, char * out) {
    static const char * d = "0123456789abcdef";
    for (size_t i = 0; i < n; i++) { out[2 * i] = d[b[i] >> 4]; out[2 * i + 1] = d[b[i] & 15]; }
    out[2 * n] = 0;
}

/* ---------------------------------------------------------------- keys */

static void key_from_seed(const uint8_t seed[32], nl_key_t * k) {
    uint8_t s[32]; memcpy(s, seed, 32);            /* Monocypher wipes the seed it is given */
    crypto_ed25519_key_pair(k->sk, k->pk, s);
}

int nl_key_generate(const char * path, nl_key_t * k) {
    uint8_t seed[32];
    int r = open("/dev/urandom", O_RDONLY);
    if (r < 0 || read(r, seed, 32) != 32) { if (r >= 0) close(r); return -1; }
    close(r);
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd < 0) { crypto_wipe(seed, 32); return -2; }       /* refuses to overwrite a key */
    ssize_t w = write(fd, seed, 32); close(fd);
    if (w != 32) { crypto_wipe(seed, 32); return -1; }
    key_from_seed(seed, k);
    crypto_wipe(seed, 32);
    return 0;
}

int nl_key_load(const char * path, nl_key_t * k) {
    uint8_t seed[32];
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    ssize_t n = read(fd, seed, 32); close(fd);
    if (n != 32) { crypto_wipe(seed, 32); return -1; }
    key_from_seed(seed, k);
    crypto_wipe(seed, 32);
    return 0;
}

/* --------------------------------------------------------------- build */

static void sig_digest(const nl_tx_hdr_t * hdr, const uint8_t * parents, uint8_t out[NL_HASH]) {
    nl_tx_hdr_t tmp = *hdr;
    memset(tmp.sig, 0, sizeof tmp.sig);
    blake3_hasher h; blake3_hasher_init(&h);
    blake3_hasher_update(&h, DOM_SIG, sizeof DOM_SIG);
    blake3_hasher_update(&h, &tmp, sizeof tmp);
    if (hdr->n_parents) blake3_hasher_update(&h, parents, (size_t) NL_HASH * hdr->n_parents);
    blake3_hasher_finalize(&h, out, NL_HASH);
}

void nl_tx_id(const nl_tx_hdr_t * hdr, uint8_t out[NL_HASH]) {
    nl_blake3(hdr, sizeof *hdr, out);          /* commits to every section via the hashes */
}

uint8_t * nl_tx_build(nl_tx_hdr_t * hdr, const uint8_t * parents,
                      const float * transcript, const uint8_t * payload,
                      const int32_t * input_tokens,
                      const uint8_t prev_id[NL_HASH], uint64_t seq,
                      const nl_key_t * key, size_t * out_len) {
    struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts);
    hdr->magic = NL_TX_MAGIC; hdr->version = NL_TX_VERSION;
    hdr->seq = seq; hdr->ts_ns = (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
    hdr->transcript_len = (uint64_t) hdr->n_steps * hdr->n_embd * sizeof(float);
    memcpy(hdr->agent_id, key->pk, 32);
    if (prev_id) memcpy(hdr->prev_id, prev_id, NL_HASH); else memset(hdr->prev_id, 0, NL_HASH);
    nl_input_commit(input_tokens, hdr->n_input_tokens, parents, hdr->n_parents, hdr->input_commit);
    nl_blake3(transcript, hdr->transcript_len, hdr->transcript_hash);
    nl_blake3(payload, hdr->payload_len, hdr->payload_hash);

    uint8_t dg[NL_HASH]; sig_digest(hdr, parents, dg);
    crypto_ed25519_sign(hdr->sig, key->sk, dg, NL_HASH);

    size_t np = (size_t) NL_HASH * hdr->n_parents;
    size_t len = sizeof *hdr + np + hdr->transcript_len + hdr->payload_len;
    uint8_t * buf = malloc(len);
    if (!buf) return NULL;
    uint8_t * p = buf;
    memcpy(p, hdr, sizeof *hdr); p += sizeof *hdr;
    if (np) { memcpy(p, parents, np); p += np; }
    memcpy(p, transcript, hdr->transcript_len); p += hdr->transcript_len;
    if (hdr->payload_len) memcpy(p, payload, hdr->payload_len);
    *out_len = len;
    return buf;
}

/* --------------------------------------------------------- parse/verify */

int nl_tx_parse(const uint8_t * buf, size_t len, nl_tx_view_t * v, const char ** err) {
    memset(v, 0, sizeof *v);
    if (len < sizeof(nl_tx_hdr_t)) { *err = "shorter than a header"; return -1; }
    const nl_tx_hdr_t * h = (const nl_tx_hdr_t *) buf;
    if (h->magic != NL_TX_MAGIC)     { *err = "bad magic"; return -1; }
    if (h->version != NL_TX_VERSION) { *err = "unsupported version"; return -1; }
    if (h->dtype != NL_DT_F32)       { *err = "unsupported dtype"; return -1; }
    if (h->n_embd == 0 || h->n_embd > (1u << 16) || h->n_steps > (1u << 20)) { *err = "implausible shape"; return -1; }
    if (h->n_parents > 4096)         { *err = "too many parents"; return -1; }
    uint64_t tl = (uint64_t) h->n_steps * h->n_embd * sizeof(float);
    if (h->transcript_len != tl)     { *err = "transcript length does not match shape"; return -1; }
    uint64_t need = sizeof *h + (uint64_t) NL_HASH * h->n_parents + h->transcript_len + h->payload_len;
    if (need != len)                 { *err = "section lengths do not add up to message length"; return -1; }
    if (h->strip0 > h->strip1 || h->strip1 > h->n_input_tokens) { *err = "bad strip span"; return -1; }
    const uint8_t * p = buf + sizeof *h;
    v->hdr = h;
    v->parents = p;                                   p += (size_t) NL_HASH * h->n_parents;
    v->transcript = (const float *) p;                p += h->transcript_len;
    v->payload = p;
    v->total_len = len;
    return 0;
}

int nl_tx_verify(const nl_tx_view_t * v, const char ** err) {
    if (!v || !v->hdr) { *err = "message was not parsed"; return -1; }
    const nl_tx_hdr_t * h = v->hdr;
    uint8_t d[NL_HASH];
    nl_blake3(v->transcript, h->transcript_len, d);
    if (memcmp(d, h->transcript_hash, NL_HASH)) { *err = "transcript hash mismatch"; return -1; }
    nl_blake3(v->payload, h->payload_len, d);
    if (memcmp(d, h->payload_hash, NL_HASH))    { *err = "payload hash mismatch"; return -1; }
    sig_digest(h, v->parents, d);
    if (crypto_ed25519_check(h->sig, h->agent_id, d, NL_HASH) != 0) { *err = "bad signature"; return -1; }
    return 0;
}

/* --------------------------------------------------------------- ledger */

int nl_ledger_append(FILE * f, const uint8_t * msg, size_t len) {
    uint64_t L = len;
    if (fwrite(&L, 8, 1, f) != 1 || fwrite(msg, 1, len, f) != len) return -1;
    return fflush(f) == 0 ? 0 : -1;
}

uint8_t * nl_ledger_next(FILE * f, size_t * len, const char ** err) {
    uint64_t L;
    *err = NULL;
    size_t r = fread(&L, 1, 8, f);
    if (r == 0) return NULL;                                  /* clean EOF */
    if (r != 8) { *err = "truncated record length"; return NULL; }
    /* generic record reader (messages and inputs records): message size checks belong to nl_tx_parse */
    if (L == 0 || L > (1ull << 34)) { *err = "implausible record length"; return NULL; }
    uint8_t * buf = malloc((size_t) L);
    if (!buf) { *err = "out of memory"; return NULL; }
    if (fread(buf, 1, (size_t) L, f) != L) { free(buf); *err = "truncated record"; return NULL; }
    *len = (size_t) L;
    return buf;
}
