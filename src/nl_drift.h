/* nl_drift.h: file format shared by nl_dump (writer) and nl_cmp (reader).
 *
 *   header
 *   per problem: int32 idx, int32 n_prompt,
 *                n_steps x { float h[n_embd];   raw final-norm hidden state before step s
 *                            float x[n_embd];   latent vector this device computed at step s
 *                            int32 ids[NL_TOPN]; top next-token ids from the logits (desc)
 *                            float top1_logit; }
 */
#ifndef NL_DRIFT_H
#define NL_DRIFT_H
#include <stdint.h>

#define NL_DUMP_MAGIC 0x31504D55444C4E00ULL   /* "\0NLDUMP1" */
#define NL_TOPN 16

typedef struct {
    uint64_t magic;
    uint64_t model_hash;
    uint32_t n_embd, n_steps, n_problems, offset;
    uint32_t replay;          /* 1 = x fed back came from a reference dump (teacher-forced) */
    uint32_t soft_k;
    float    soft_temp;
    uint32_t a_style;         /* 0 plan, 1 facts */
    char     model_desc[128];
    char     label[64];       /* e.g. "vk1", "vk0", "cpu" */
} nl_dump_hdr_t;

static inline size_t nl_dump_step_bytes(uint32_t n_embd) {
    return sizeof(float) * 2 * (size_t) n_embd + sizeof(int32_t) * NL_TOPN + sizeof(float);
}
#endif
