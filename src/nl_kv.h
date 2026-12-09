/* nl_kv.h: the canonical KV layout (NLKV v1), independent of llama.cpp's internal state format.
 *
 * A latent message's payload is the receiver's working memory: the KV entries of the sender's
 * latent steps. llama.cpp serializes KV in an internal format that changes between versions
 * (cell metadata, rotation fields, transposed V when flash attention is off). Committing to
 * those bytes would tie a signed message to one llama.cpp build. NLKV fixes the format:
 *
 *   header   64 bytes   magic "NLKV0001", version, dtype, n_layer, n_cells
 *   dims     n_layer x { u32 n_embd_k, u32 n_embd_v }
 *   pos      n_cells x i32, strictly increasing (cells are sorted by position)
 *   layers   for each layer: K [n_cells][n_embd_k] then V [n_cells][n_embd_v], IEEE binary16,
 *            row-major, one row per cell (never transposed)
 *
 * Only this file knows llama.cpp's layout, and only for the commit named in NL_KV_LLAMA_LAYOUT.
 * Conversions are pure byte shuffles: values are never re-rounded, so a round trip is
 * bit-exact. Plain C11, little-endian hosts, no llama.cpp or ggml dependency.
 */
#ifndef NL_KV_H
#define NL_KV_H
#include <stddef.h>
#include <stdint.h>

#define NL_KV_MAGIC       0x31303030564B4C4EULL   /* "NLKV0001" little-endian */
#define NL_KV_VERSION     1
#define NL_KV_DT_F16      1
#define NL_KV_LLAMA_LAYOUT "llama.cpp 279ba5e94 seq state: magic, seq, n_stream, cells, v_trans, n_layer, n_rot_k, n_rot_v"

typedef struct {
    uint64_t magic;
    uint32_t version, dtype;
    uint32_t n_layer, n_cells;
    uint32_t flags;
    uint32_t reserved[9];
} nl_kv_hdr_t;
_Static_assert(sizeof(nl_kv_hdr_t) == 64, "nl_kv_hdr_t must be 64 bytes");

typedef struct {
    const nl_kv_hdr_t * hdr;
    const uint32_t    * dims;    /* n_layer x 2 */
    const int32_t     * pos;     /* n_cells */
    const uint16_t   ** k;       /* n_layer pointers into the buffer (owned array, see nl_kv_view_free) */
    const uint16_t   ** v;
    size_t              len;
} nl_kv_view_t;

/* what the llama.cpp side looks like (read from a blob, or probed from a live context) */
typedef struct {
    uint32_t v_trans, n_layer, n_rot_k, n_rot_v;
    uint32_t n_cells;
} nl_kv_llama_info_t;

/* llama.cpp seq-state blob -> NLKV. out == NULL: only computes the size. Returns bytes written
 * (or needed), 0 on error with *err set. Rejects anything it does not fully understand:
 * more than one stream, multi-sequence cells, rotated or non-f16 caches, trailing bytes. */
size_t nl_kv_from_llama(const uint8_t * blob, size_t len, uint8_t * out, size_t cap,
                        nl_kv_llama_info_t * info, const char ** err);

/* NLKV -> llama.cpp seq-state blob for a receiving context with the given layout
 * (v_trans and rotation as probed from that context). out == NULL: size only. */
size_t nl_kv_to_llama(const uint8_t * kv, size_t len, const nl_kv_llama_info_t * target,
                      uint8_t * out, size_t cap, const char ** err);

/* structural parse of an NLKV buffer; 0 on success */
int  nl_kv_parse(const uint8_t * kv, size_t len, nl_kv_view_t * v, const char ** err);
void nl_kv_view_free(nl_kv_view_t * v);
size_t nl_kv_size(uint32_t n_layer, uint32_t n_cells, const uint32_t * dims);
int32_t nl_kv_pos_max(const nl_kv_view_t * v);

/* numeric comparison of two NLKV payloads with the same shape and positions.
 * rel errors are relative L2 over all f16 values: global, and per layer for K and V
 * (layer_k/layer_v: caller arrays of n_layer, may be NULL). Returns 0, or -1 if the shapes
 * or positions differ. */
int nl_kv_compare(const nl_kv_view_t * a, const nl_kv_view_t * b,
                  double * global, double * layer_k, double * layer_v, double * worst_layer);

float nl_f16_to_f32(uint16_t h);

#endif
