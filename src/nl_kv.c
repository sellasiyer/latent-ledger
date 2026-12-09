/* nl_kv.c: see nl_kv.h */
#include "nl_kv.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "NLKV assumes a little-endian host"
#endif

/* llama.cpp constants at the pinned commit (src/llama-context.cpp, ggml.h) */
#define LLAMA_SEQ_MAGIC   0xaf143cd8u
#define GGML_TYPE_F16_ID  1

float nl_f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ffu, f;
    if (e == 0) {
        if (m == 0) f = s;
        else { e = 127 - 15 + 1; while (!(m & 0x400u)) { m <<= 1; e--; } m &= 0x3ffu; f = s | (e << 23) | (m << 13); }
    } else if (e == 31) f = s | 0x7f800000u | (m << 13);
    else f = s | ((e + 127 - 15) << 23) | (m << 13);
    float r; memcpy(&r, &f, 4); return r;
}

/* ------------------------------------------------------------ helpers */

typedef struct { const uint8_t * p; size_t n, off; int bad; } rd_t;
static void rd(rd_t * r, void * dst, size_t n) {
    if (r->bad || n > r->n - r->off) { r->bad = 1; if (dst) memset(dst, 0, n); return; }
    if (dst) memcpy(dst, r->p + r->off, n);
    r->off += n;
}
static const uint8_t * rd_ptr(rd_t * r, size_t n) {
    if (r->bad || n > r->n - r->off) { r->bad = 1; return NULL; }
    const uint8_t * p = r->p + r->off; r->off += n; return p;
}
typedef struct { uint8_t * p; size_t cap, off; } wr_t;
static void wr(wr_t * w, const void * src, size_t n) {
    if (w->p && w->off + n <= w->cap) memcpy(w->p + w->off, src, n);
    w->off += n;
}

size_t nl_kv_size(uint32_t n_layer, uint32_t n_cells, const uint32_t * dims) {
    size_t s = sizeof(nl_kv_hdr_t) + (size_t) n_layer * 8 + (size_t) n_cells * 4;
    for (uint32_t l = 0; l < n_layer; l++) s += (size_t) n_cells * 2 * ((size_t) dims[2 * l] + dims[2 * l + 1]);
    return s;
}

/* ------------------------------------------------------ llama -> NLKV */

#define MAX_LAYERS 1024

size_t nl_kv_from_llama(const uint8_t * blob, size_t len, uint8_t * out, size_t cap,
                        nl_kv_llama_info_t * info, const char ** err) {
    rd_t r = { blob, len, 0, 0 };
    uint32_t magic, n_stream, cell_count = 0; int32_t seq;
    rd(&r, &magic, 4); rd(&r, &seq, 4); rd(&r, &n_stream, 4);
    if (r.bad || magic != LLAMA_SEQ_MAGIC) { *err = "not a llama.cpp sequence state (magic)"; return 0; }
    if (n_stream != 1) { *err = "multi-stream KV caches are not supported"; return 0; }
    rd(&r, &cell_count, 4);
    if (r.bad) { *err = "truncated"; return 0; }
    if (cell_count == 0) { *err = "empty KV state"; return 0; }
    if (cell_count > (1u << 24)) { *err = "implausible cell count"; return 0; }

    int32_t * pos = malloc(sizeof(int32_t) * cell_count);
    uint32_t * order = malloc(sizeof(uint32_t) * cell_count);
    if (!pos || !order) { free(pos); free(order); *err = "out of memory"; return 0; }
    for (uint32_t i = 0; i < cell_count; i++) {
        uint32_t n_seq; int32_t sid;
        rd(&r, &pos[i], 4); rd(&r, &n_seq, 4);
        if (n_seq != 1) { r.bad = 1; break; }            /* also catches cell-ext layouts (misaligned) */
        rd(&r, &sid, 4);
        order[i] = i;
    }
    uint32_t v_trans, n_layer, n_rot_k, n_rot_v;
    rd(&r, &v_trans, 4); rd(&r, &n_layer, 4); rd(&r, &n_rot_k, 4); rd(&r, &n_rot_v, 4);
    if (r.bad) { free(pos); free(order); *err = "truncated or unsupported cell metadata"; return 0; }
    if (v_trans > 1 || n_layer == 0 || n_layer > MAX_LAYERS) { free(pos); free(order); *err = "unsupported KV layout header"; return 0; }
    if (n_rot_k || n_rot_v) { free(pos); free(order); *err = "rotated (quantized) KV caches are not supported; use an f16 cache"; return 0; }

    /* sort cells by position; positions must be unique */
    for (uint32_t i = 1; i < cell_count; i++) {
        uint32_t t = order[i]; int j = (int) i - 1;
        while (j >= 0 && pos[order[j]] > pos[t]) { order[j + 1] = order[j]; j--; }
        order[j + 1] = t;
    }
    for (uint32_t i = 1; i < cell_count; i++)
        if (pos[order[i]] == pos[order[i - 1]]) { free(pos); free(order); *err = "duplicate positions"; return 0; }

    uint32_t * dims = calloc((size_t) n_layer * 2, sizeof(uint32_t));
    const uint8_t ** kp = calloc(n_layer, sizeof *kp), ** vp = calloc(n_layer, sizeof *vp);
    if (!dims || !kp || !vp) { *err = "out of memory"; goto fail; }
    for (uint32_t l = 0; l < n_layer; l++) {
        int32_t t; uint64_t row;
        rd(&r, &t, 4); rd(&r, &row, 8);
        if (r.bad || t != GGML_TYPE_F16_ID || row == 0 || row % 2 || row > (1u << 20)) { *err = "K: unsupported type or row size (need f16)"; goto fail; }
        dims[2 * l] = (uint32_t)(row / 2);
        kp[l] = rd_ptr(&r, (size_t) cell_count * row);
        if (!kp[l]) { *err = "truncated K data"; goto fail; }
    }
    for (uint32_t l = 0; l < n_layer; l++) {
        int32_t t; rd(&r, &t, 4);
        if (t != GGML_TYPE_F16_ID) { *err = "V: unsupported type (need f16)"; goto fail; }
        if (!v_trans) {
            uint64_t row; rd(&r, &row, 8);
            if (r.bad || row == 0 || row % 2 || row > (1u << 20)) { *err = "V: bad row size"; goto fail; }
            dims[2 * l + 1] = (uint32_t)(row / 2);
            vp[l] = rd_ptr(&r, (size_t) cell_count * row);
        } else {
            uint32_t el, ne; rd(&r, &el, 4); rd(&r, &ne, 4);
            if (r.bad || el != 2 || ne == 0 || ne > (1u << 19)) { *err = "V: bad element size"; goto fail; }
            dims[2 * l + 1] = ne;
            vp[l] = rd_ptr(&r, (size_t) cell_count * ne * 2);
        }
        if (!vp[l]) { *err = "truncated V data"; goto fail; }
    }
    if (r.off != len) { *err = "trailing bytes after KV data (unknown layout)"; goto fail; }

    size_t need = nl_kv_size(n_layer, cell_count, dims);
    if (info) { info->v_trans = v_trans; info->n_layer = n_layer; info->n_rot_k = n_rot_k; info->n_rot_v = n_rot_v; info->n_cells = cell_count; }
    if (out) {
        if (cap < need) { *err = "output buffer too small"; goto fail; }
        nl_kv_hdr_t h; memset(&h, 0, sizeof h);
        h.magic = NL_KV_MAGIC; h.version = NL_KV_VERSION; h.dtype = NL_KV_DT_F16;
        h.n_layer = n_layer; h.n_cells = cell_count;
        wr_t w = { out, cap, 0 };
        wr(&w, &h, sizeof h);
        wr(&w, dims, (size_t) n_layer * 8);
        for (uint32_t i = 0; i < cell_count; i++) wr(&w, &pos[order[i]], 4);
        for (uint32_t l = 0; l < n_layer; l++) {
            size_t rk = (size_t) dims[2 * l] * 2, rv = (size_t) dims[2 * l + 1] * 2;
            for (uint32_t i = 0; i < cell_count; i++) wr(&w, kp[l] + (size_t) order[i] * rk, rk);
            if (!v_trans) {
                for (uint32_t i = 0; i < cell_count; i++) wr(&w, vp[l] + (size_t) order[i] * rv, rv);
            } else {   /* source is [n_embd_v][cell_count]; emit one row per cell */
                uint32_t ne = dims[2 * l + 1];
                uint16_t * rowbuf = malloc(rv);
                if (!rowbuf) { *err = "out of memory"; goto fail; }
                for (uint32_t i = 0; i < cell_count; i++) {
                    for (uint32_t j = 0; j < ne; j++) memcpy(&rowbuf[j], vp[l] + ((size_t) j * cell_count + order[i]) * 2, 2);
                    wr(&w, rowbuf, rv);
                }
                free(rowbuf);
            }
        }
        if (w.off != need) { *err = "internal size mismatch"; goto fail; }
    }
    free(pos); free(order); free(dims); free(kp); free(vp);
    return need;
fail:
    free(pos); free(order); free(dims); free(kp); free(vp);
    return 0;
}

/* --------------------------------------------------------- NLKV parse */

int nl_kv_parse(const uint8_t * kv, size_t len, nl_kv_view_t * v, const char ** err) {
    memset(v, 0, sizeof *v);
    if (len < sizeof(nl_kv_hdr_t)) { *err = "NLKV: shorter than its header"; return -1; }
    const nl_kv_hdr_t * h = (const nl_kv_hdr_t *) kv;
    if (h->magic != NL_KV_MAGIC || h->version != NL_KV_VERSION) { *err = "NLKV: bad magic or version"; return -1; }
    if (h->dtype != NL_KV_DT_F16) { *err = "NLKV: unsupported dtype"; return -1; }
    if (h->n_layer == 0 || h->n_layer > MAX_LAYERS || h->n_cells == 0 || h->n_cells > (1u << 24)) { *err = "NLKV: implausible shape"; return -1; }
    size_t off = sizeof *h + (size_t) h->n_layer * 8 + (size_t) h->n_cells * 4;
    if (len < off) { *err = "NLKV: truncated"; return -1; }
    const uint32_t * dims = (const uint32_t *)(kv + sizeof *h);
    for (uint32_t l = 0; l < h->n_layer; l++)
        if (dims[2 * l] == 0 || dims[2 * l] > (1u << 19) || dims[2 * l + 1] == 0 || dims[2 * l + 1] > (1u << 19)) { *err = "NLKV: bad layer width"; return -1; }
    if (nl_kv_size(h->n_layer, h->n_cells, dims) != len) { *err = "NLKV: length does not match shape"; return -1; }
    const int32_t * pos = (const int32_t *)(kv + sizeof *h + (size_t) h->n_layer * 8);
    for (uint32_t i = 1; i < h->n_cells; i++) if (pos[i] <= pos[i - 1]) { *err = "NLKV: positions not strictly increasing"; return -1; }
    if (pos[0] < 0) { *err = "NLKV: negative position"; return -1; }
    v->k = calloc(h->n_layer, sizeof *v->k); v->v = calloc(h->n_layer, sizeof *v->v);
    if (!v->k || !v->v) { nl_kv_view_free(v); *err = "out of memory"; return -1; }
    for (uint32_t l = 0; l < h->n_layer; l++) {
        v->k[l] = (const uint16_t *)(kv + off); off += (size_t) h->n_cells * dims[2 * l] * 2;
        v->v[l] = (const uint16_t *)(kv + off); off += (size_t) h->n_cells * dims[2 * l + 1] * 2;
    }
    v->hdr = h; v->dims = dims; v->pos = pos; v->len = len;
    return 0;
}

void nl_kv_view_free(nl_kv_view_t * v) { free((void *) v->k); free((void *) v->v); v->k = v->v = NULL; }

int32_t nl_kv_pos_max(const nl_kv_view_t * v) { return v->pos[v->hdr->n_cells - 1]; }

/* ------------------------------------------------------ NLKV -> llama */

size_t nl_kv_to_llama(const uint8_t * kv, size_t len, const nl_kv_llama_info_t * t,
                      uint8_t * out, size_t cap, const char ** err) {
    nl_kv_view_t v;
    if (nl_kv_parse(kv, len, &v, err)) return 0;
    if (t->n_layer && t->n_layer != v.hdr->n_layer) { nl_kv_view_free(&v); *err = "receiver has a different layer count"; return 0; }
    if (t->n_rot_k || t->n_rot_v) { nl_kv_view_free(&v); *err = "receiver uses a rotated (quantized) cache; use f16"; return 0; }
    const uint32_t nc = v.hdr->n_cells, nl = v.hdr->n_layer;
    wr_t w = { out, cap, 0 };
    uint32_t magic = LLAMA_SEQ_MAGIC, one = 1; int32_t seq0 = 0;
    wr(&w, &magic, 4); wr(&w, &seq0, 4); wr(&w, &one, 4); wr(&w, &nc, 4);
    for (uint32_t i = 0; i < nc; i++) { wr(&w, &v.pos[i], 4); wr(&w, &one, 4); wr(&w, &seq0, 4); }
    uint32_t vt = t->v_trans ? 1 : 0, zero = 0;
    wr(&w, &vt, 4); wr(&w, &nl, 4); wr(&w, &zero, 4); wr(&w, &zero, 4);
    int32_t f16 = GGML_TYPE_F16_ID;
    for (uint32_t l = 0; l < nl; l++) {
        uint64_t row = (uint64_t) v.dims[2 * l] * 2;
        wr(&w, &f16, 4); wr(&w, &row, 8); wr(&w, v.k[l], (size_t) nc * row);
    }
    for (uint32_t l = 0; l < nl; l++) {
        uint32_t ne = v.dims[2 * l + 1];
        wr(&w, &f16, 4);
        if (!vt) { uint64_t row = (uint64_t) ne * 2; wr(&w, &row, 8); wr(&w, v.v[l], (size_t) nc * row); }
        else {
            uint32_t el = 2; wr(&w, &el, 4); wr(&w, &ne, 4);
            for (uint32_t j = 0; j < ne; j++) for (uint32_t i = 0; i < nc; i++) wr(&w, &v.v[l][(size_t) i * ne + j], 2);
        }
    }
    nl_kv_view_free(&v);
    if (out && w.off > cap) { *err = "output buffer too small"; return 0; }
    return w.off;
}

/* --------------------------------------------------------- comparison */

static void acc(const uint16_t * a, const uint16_t * b, size_t n, double * dd, double * aa) {
    for (size_t i = 0; i < n; i++) {
        if (a[i] == b[i]) { float x = nl_f16_to_f32(a[i]); if (isfinite(x)) *aa += (double) x * x; continue; }
        float x = nl_f16_to_f32(a[i]), y = nl_f16_to_f32(b[i]);
        if (!isfinite(x) || !isfinite(y)) { *dd += 1e30; continue; }
        double d = (double) x - y; *dd += d * d; *aa += (double) x * x;
    }
}
static double rel(double dd, double aa) { return aa > 0 ? sqrt(dd / aa) : (dd > 0 ? INFINITY : 0.0); }

int nl_kv_compare(const nl_kv_view_t * a, const nl_kv_view_t * b,
                  double * global, double * layer_k, double * layer_v, double * worst_layer) {
    if (a->hdr->n_layer != b->hdr->n_layer || a->hdr->n_cells != b->hdr->n_cells) return -1;
    if (memcmp(a->dims, b->dims, (size_t) a->hdr->n_layer * 8)) return -1;
    if (memcmp(a->pos, b->pos, (size_t) a->hdr->n_cells * 4)) return -1;
    double gdd = 0, gaa = 0, worst = 0;
    const size_t nc = a->hdr->n_cells;
    for (uint32_t l = 0; l < a->hdr->n_layer; l++) {
        double kd = 0, ka = 0, vd = 0, va = 0;
        acc(a->k[l], b->k[l], nc * a->dims[2 * l], &kd, &ka);
        acc(a->v[l], b->v[l], nc * a->dims[2 * l + 1], &vd, &va);
        double rk = rel(kd, ka), rv = rel(vd, va);
        if (layer_k) layer_k[l] = rk;
        if (layer_v) layer_v[l] = rv;
        if (rk > worst) worst = rk;
        if (rv > worst) worst = rv;
        gdd += kd + vd; gaa += ka + va;
    }
    if (global) *global = rel(gdd, gaa);
    if (worst_layer) *worst_layer = worst;
    return 0;
}
