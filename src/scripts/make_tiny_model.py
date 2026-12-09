"""Build a tiny, deterministic, random-weight Qwen2 GGUF for testing latent-ledger end to end
without downloading a real model. Tokenizer and chat template come from llama.cpp's
models/ggml-vocab-qwen2.gguf, so tokenization matches real Qwen2.5 models; the weights are
random (seeded), so outputs are meaningless but bit-reproducible.

usage: python3 make_tiny_model.py ~/src/llama.cpp/models/ggml-vocab-qwen2.gguf out.gguf [n_layer=4]
"""
import sys
import numpy as np
import gguf

src, dst = sys.argv[1], sys.argv[2]
N_EMBD, N_LAYER, N_HEAD, N_HEAD_KV, N_FF = 128, int(sys.argv[3]) if len(sys.argv) > 3 else 4, 4, 2, 256
HEAD = N_EMBD // N_HEAD

r = gguf.GGUFReader(src)
w = gguf.GGUFWriter(dst, "qwen2")
w.add_name("tiny-random-qwen2 (latent-ledger test model)")
w.add_context_length(4096)
w.add_embedding_length(N_EMBD)
w.add_block_count(N_LAYER)
w.add_feed_forward_length(N_FF)
w.add_head_count(N_HEAD)
w.add_head_count_kv(N_HEAD_KV)
w.add_rope_freq_base(1000000.0)
w.add_layer_norm_rms_eps(1e-6)
w.add_file_type(gguf.LlamaFileType.MOSTLY_F16)

# copy the tokenizer (and chat template) verbatim from the vocab-only file
n_vocab = None
for f in r.fields.values():
    if not f.name.startswith("tokenizer."):
        continue
    t = f.types[0]
    if t == gguf.GGUFValueType.ARRAY:
        sub = f.types[1]
        if sub == gguf.GGUFValueType.STRING:
            vals = [bytes(f.parts[i]).decode("utf-8", errors="surrogateescape") for i in f.data]
        else:
            vals = [f.parts[i].tolist()[0] for i in f.data]
        w.add_array(f.name, vals) if sub != gguf.GGUFValueType.STRING else w.add_array(f.name, vals)
        if f.name == "tokenizer.ggml.tokens":
            n_vocab = len(vals)
    elif t == gguf.GGUFValueType.STRING:
        w.add_string(f.name, bytes(f.parts[f.data[0]]).decode("utf-8"))
    elif t == gguf.GGUFValueType.BOOL:
        w.add_bool(f.name, bool(f.parts[f.data[0]][0]))
    elif t == gguf.GGUFValueType.UINT32:
        w.add_uint32(f.name, int(f.parts[f.data[0]][0]))
    elif t == gguf.GGUFValueType.INT32:
        w.add_int32(f.name, int(f.parts[f.data[0]][0]))
    else:
        raise SystemExit(f"unhandled tokenizer field type {t} for {f.name}")
assert n_vocab, "no tokens in vocab file"
if not any(k == "tokenizer.chat_template" for k in r.fields):
    w.add_string("tokenizer.chat_template",
        "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}")

rng = np.random.default_rng(20261209)
def mat(out, inp, s=None):
    s = s if s is not None else 1.0 / np.sqrt(inp)
    return (rng.standard_normal((out, inp)) * s).astype(np.float16)
def vec(n, mean=0.0, s=0.02, dt=np.float32):
    return (mean + rng.standard_normal(n) * s).astype(dt)

w.add_tensor("token_embd.weight", mat(n_vocab, N_EMBD, 0.5))
w.add_tensor("output_norm.weight", vec(N_EMBD, 1.0))
w.add_tensor("output.weight", mat(n_vocab, N_EMBD))
for i in range(N_LAYER):
    p = f"blk.{i}."
    w.add_tensor(p + "attn_norm.weight", vec(N_EMBD, 1.0))
    w.add_tensor(p + "attn_q.weight", mat(N_EMBD, N_EMBD))
    w.add_tensor(p + "attn_q.bias", vec(N_EMBD))
    w.add_tensor(p + "attn_k.weight", mat(N_HEAD_KV * HEAD, N_EMBD))
    w.add_tensor(p + "attn_k.bias", vec(N_HEAD_KV * HEAD))
    w.add_tensor(p + "attn_v.weight", mat(N_HEAD_KV * HEAD, N_EMBD))
    w.add_tensor(p + "attn_v.bias", vec(N_HEAD_KV * HEAD))
    w.add_tensor(p + "attn_output.weight", mat(N_EMBD, N_EMBD))
    w.add_tensor(p + "ffn_norm.weight", vec(N_EMBD, 1.0))
    w.add_tensor(p + "ffn_gate.weight", mat(N_FF, N_EMBD))
    w.add_tensor(p + "ffn_up.weight", mat(N_FF, N_EMBD))
    w.add_tensor(p + "ffn_down.weight", mat(N_EMBD, N_FF))

w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print(f"wrote {dst}: qwen2, n_vocab {n_vocab}, n_embd {N_EMBD}, {N_LAYER} layers, {N_HEAD}/{N_HEAD_KV} heads")
