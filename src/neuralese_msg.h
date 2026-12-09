/* neuralese_msg.h — wire format for one latent ("neuralese") message.
 *
 * v1 builds messages in process memory; v2 drops the same struct into an
 * mmap'd shared-memory ring between GPU workers, so keep it POD and fixed-layout.
 *
 * A message is only meaningful to the model that produced it: the receiver
 * must check model_hash and n_embd before feeding data[] into its forward pass.
 */
#ifndef NEURALESE_MSG_H
#define NEURALESE_MSG_H

#include <stdint.h>
#include <stddef.h>

#define NL_MSG_MAGIC 0x4E4555524C455345ULL /* "NEURLESE" */

typedef struct {
    uint64_t magic;       /* NL_MSG_MAGIC */
    uint64_t model_hash;  /* nl_model_hash() of the sender's model */
    uint64_t seq;         /* message sequence number */
    uint32_t n_embd;      /* floats per latent step */
    uint32_t n_steps;     /* number of latent steps in data[] */
    float    scale;       /* alignment scale used by the sender (diagnostic) */
    uint32_t reserved;
    float    data[];      /* n_steps * n_embd floats, row-major, already aligned to input-embedding space */
} nl_msg_t;

static inline size_t nl_msg_size(uint32_t n_embd, uint32_t n_steps) {
    return sizeof(nl_msg_t) + (size_t) n_embd * n_steps * sizeof(float);
}

/* FNV-1a, 64-bit */
static inline uint64_t nl_fnv1a(uint64_t h, const void * p, size_t n) {
    const uint8_t * b = (const uint8_t *) p;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 0x100000001b3ULL; }
    return h;
}

#endif
