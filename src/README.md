# latent-ledger source: neuralese harness, signed latent messages, canonical KV, shared-memory transport

Sections, newest first: M6–M8 batching, inspector and calibration, M5 shared-memory transport, M4 wire format v3 and canonical KV, M3 measurement sweep, M2 signed messages, the drift test, and the original v1 harness below.

## neuralese v1: text vs latent agent handoff, in C

Two agents built on one model through the llama.cpp C API:

- **Agent A (planner)** reads a GSM8K problem and reasons.
- **Agent B (solver)** reads the problem plus A's message and answers.

| mode | what A sends B |
|---|---|
| `single` | nothing (baseline) |
| `text` | A's generated text, tokenized normally |
| `latent` | N hidden-state vectors, injected into B as input embeddings. No text is ever decoded. |
| `kvlat` | **Pure neuralese.** Only the KV entries of A's latent steps. A's prompt cells are deleted before sending, so anything B learns about the problem had to be encoded in the latent thoughts. |
| `kv` | A's whole KV cache (its prompt + N latent steps), LatentMAS-style "latent working memory". B continues right after it with its own turn. |

Built and tested against **llama.cpp `279ba5e94`**, which uses the newer `llama_batch_ext` / `llama_process` batch API. Don't upgrade llama.cpp without re-checking `llama.h`.

## Build

```bash
conda deactivate
cd ~/src/neuralese          # wherever you put these files
make data                   # downloads GSM8K test set (1,319 problems) from GitHub
make                        # links against ~/src/llama.cpp/build/bin
```

## Run

```bash
# quick correctness run: 20 problems, all three modes, on the idle card
GGML_VK_VISIBLE_DEVICES=1 ./neuralese -m ~/src/llama.cpp/models/q05-f16.gguf \
    -d data/gsm8k_test.jsonl -n 20

# latent-step sweep
for s in 10 20 40 80; do
  GGML_VK_VISIBLE_DEVICES=1 ./neuralese -m ~/src/llama.cpp/models/q05-f16.gguf \
      -d data/gsm8k_test.jsonl -n 100 --modes latent --latent-steps $s --csv latent_$s.csv
done

# see what the agents actually say
GGML_VK_VISIBLE_DEVICES=1 ./neuralese -m ... -d ... -n 3 -v
```

Options: `-n`, `--offset`, `--modes single,text,latent,kv`, `--latent-steps`, `--a-max`, `--b-max`, `--align soft|norm|none`, `--soft-k`, `--soft-temp`, `--ngl`, `-t`, `-c`, `--csv`, `-v`.

## How the latent path works

1. A gets its planner prompt and decodes it with embeddings output on. Its final hidden state `h` (after the last RMSNorm, before the output projection) is read with `llama_get_embeddings_ith`.
2. For each of N steps, `h` is **aligned** (rescaled to the mean L2 norm of the input-embedding rows, which is computed once from `token_embd.weight` in the GGUF), stored in the message, and fed back into A as the next input embedding. A thinks N steps without ever producing a token.
3. The N aligned vectors go into an `nl_msg_t` (`neuralese_msg.h`): a fixed-layout header with magic, model hash, `n_embd` and step count, followed by the float data. That's the same struct v2 will put in the shared-memory ring.
4. B checks the model hash, then decodes `[prompt before marker] → N vectors → [prompt after marker]` and generates its answer normally.

## Output

- One stderr line per problem per mode: OK/MISS, gold/pred, A units, B prompt+gen tokens, ms.
- A summary table on stdout: accuracy, average A units / B prompt / B gen, ms per problem, `lat_cos`.
- A CSV with per-problem timings (A, B prefill, B generation, total), `latent_cos` and `h_norm`.

**Health checks for the latent path:**

- `h_norm`: the raw hidden-state norm before alignment. It should be stable across problems.
- `latent_cos`: the average cosine between consecutive latent steps.
  - **≈ 1.0**: the steps have collapsed into a fixed point, and A is repeating the same thought. Try fewer steps or different alignment.
  - **Very low or erratic**: the vectors are noise, and alignment is probably off. Compare with `--align none`.
- In `latent` mode, **B's prompt token count should be close to single + N**. That confirms the vectors arrived.

## v1.1 changes (after the first D700 run)

- **Prompt fix.** B now gets Qwen's standard math instruction (*reason step by step, put the final answer in \\boxed{}*), and answers are read from the last `\boxed{}`. The old prompt said "The answer is N.", and the 0.5B model copied the letter N, which dragged `single` down to 10%.
- **`kv` mode.** Uses `llama_state_seq_get_data` / `llama_state_seq_set_data` to move A's KV cache into B. This is the training-free method that actually works in the LatentMAS paper. The vectors-only `latent` mode stays in as the comparison: 0% on the first run is a real result, since without A's context B doesn't know what the vectors mean.
- `--b-max` now defaults to 512, because step-by-step answers are longer. The CSV has a new `msg_bytes` column with the size of the handoff (text bytes, vector message, or KV blob).

## Milestones 6–8: batching, the inspector, per-layer calibration

**Run order on the Mac Pro** (each script writes its own `mN_<timestamp>/` folder; run one at a time, since they share the GPUs):

```bash
git pull && make && make test        # 66 unit checks
./m6_test.sh                         # ~20 min: batching throughput, exact replay, invariance, Agent B over the ring
./m7_test.sh                         # ~15 min: inspector by replay and fast mode, self-test, flags, density
./m8_sweep.sh                        # ~45 min: per-layer KV calibration and the single-layer liar table
./m8_sweep.sh ~/src/llama.cpp/models/q15-f16.gguf ~/src/llama.cpp/models/<3B>.gguf   # optional: + the larger model (~30 min more)
./m8_recal.sh m8_<timestamp>         # ~12 min, CPU: re-judge an M8 run under several calibration methods, no re-sending
```

### M6: batched agents (`--batch`, `nl_batch.h`)

`nl_send --batch B --seq-ctx 1024` runs the latent steps of B problems in **one forward pass per step**: one context holds B sequences in a unified KV cache (one stream, so each sequence still exports as canonical NLKV); prompts are prefilled one sequence at a time; then each step carries one embedding row per problem, in slot order. Every message still has its own transcript, payload, signature and chain position, and **commits to its batch composition** (`batch_seqs`, `batch_n`, `batch_group`, `batch_slot`, `seq_ctx`, all signed). `nl_audit` replays messages that shared passes together, in a context of the same shape, rows in the committed order, padding missing members with copies so every pass keeps its committed number of rows. The batch configuration is part of the backend identity, so the strict exact tier applies to batched messages too.

**Batch invariance** is the open question: does one sequence's result depend on what else is in the pass? `nl_audit --regroup reverse` (same members, rows reversed) and `--regroup alone` (each message in a pass of copies of itself) measure it; `m6_test.sh` also compares batched messages with unbatched ones for the same problems.

**Mac Pro results (Dec 10, 2026; Qwen2.5-1.5B F16, sender on Vulkan1; `m6_test.sh`).**

| sender, 32 problems × 40 latent steps | messages/s | speed-up |
|---|---|---|
| unbatched | 0.61 | 1.0× |
| batch 4 | 1.17 | 1.9× |
| **batch 8** | **1.29** | **2.1×** |
| batch 16 | 1.17 | 1.9× |

The gain flattens at 8 because only the latent steps are batched: prompts are still prefilled one sequence at a time, and each message is exported, converted and signed in turn.

- **Exact replay:** the batch-8 ledger passes 32/32 strict exact on Vulkan0 in the committed composition; the CPU auditor passes it 32/32 under the tolerant rules; a batched liar (10/40 steps at 0.2%) fails 32/32.
- **Batch invariance, finding:** on Vulkan, a message's bits do **not** depend on what else is in the pass or on row order (`--regroup reverse` 32/32 and `--regroup alone` 32/32 bit-identical), but they **do** depend on the shape of the pass: batched messages are bit-identical to unbatched ones for 0/32 problems. That is why each message commits to its batch size and an auditor pads missing members with copies: the number of rows matters, their content does not.
- **Accuracy:** Agent B over the ring with a batch-8 sender, 30 split-task problems × 200 steps: 14/30 correct and 64/78 hidden facts, against 16/30 and 68/78 unbatched. The bits differ (shape), so greedy answers can flip; a 2-problem difference on 30 is within noise.

Test bed (CPU, tiny random model): the same checks pass, and there batched and unbatched messages are byte-identical too.

### M7: soft-token inspector (`nl_inspect`)

Replay proves a message was honestly computed; it cannot say whether its content is acceptable. Soft-token latents can be read back, since each emitted vector is a mixture of real token embeddings.

- `--mode replay` (exact): re-runs the sender's model on the committed inputs and reads the mixture at every step from the logits; also reports whether each recomputed vector matches the transcript (a tampered transcript shows as "NOT consistent").
- `--mode fast` (no inputs, no forward pass): recovers each mixture from the transmitted vector alone: cosine candidates over the embedding table, then a non-negative least-squares fit. Reports the fit error.
- Output: the **gist** (the top token of every step, concatenated: the "silent text"), the first steps' mixtures, entropy per step and tokens in play (exp H), `--deny words.txt` content flags (matched against the gist and every step's top tokens; exit code 3 if flagged), and `--json` per message.
- `--selftest N` checks the fast decoder on known mixtures of real embedding rows.

**Mac Pro results (Dec 10, 2026; Qwen2.5-1.5B F16; `m7_test.sh`).** A 40-step latent message, read back by replay:

```
gist: "To solve this problem we need step the steps:\n\n1. Calculate the total number of eggs laid per day:
       16 eggs/dayday\n2. Subtract the eggs eaten for breakfast: 1"
```

- The silent channel **reads as the sender's reasoning, token by token**; each latent step carries about one token (0.63 nats per step at 40 steps, about 1.9 tokens in play; 0.46 at 120 steps, 0.51 at 200).
- **Fast mode**, from the transmitted vectors alone (no inputs, no forward pass), agrees with exact replay on the top token for **399/400 steps (99.8%)**, and on 100% within its top 3. Self-test on known mixtures of 1,536-dimensional embeddings: top token 200/200.
- **Content flags:** a deny-list term from the gists ("calculate") flags 9/10 messages; an unrelated term flags 0.
- **Tampering:** an emission liar shows as "NOT consistent" (10/40 steps bit-identical to the replay, the ones before tampering started).

Test bed: on the random test model fast mode agrees poorly (6%), as expected for near-uniform 50-token mixtures in 128 dimensions.

### M8: per-layer KV calibration (`nl_calib`, `nl_audit --calib`) and the larger model

Honest cross-backend KV drift is uneven across layers (M4: noisiest layer 3.07e-4, whole payload 2.42e-5), so one threshold for every layer is set by the noisiest layer, and a whole-payload threshold dilutes a single layer by about √layers. `nl_calib` reads honest audit reports from a cross-backend auditor and writes **one threshold per layer for K and V** (`margin × honest max`, default 2×); `nl_audit --calib file` enforces them and names the offending layer.

```bash
./nl_audit -m MODEL --ledger honest.ledger --inputs honest.inputs --ngl 0 -t 12 --report honest.csv   # cross-backend
./nl_calib -o honest.cal honest.csv
./nl_audit -m MODEL --ledger L --inputs I --ngl 0 -t 12 --calib honest.cal
```

**Mac Pro results, first sweep (Dec 10, 2026; Qwen2.5-1.5B F16; `m8_sweep.sh`; thresholds = 2× honest max per layer).** Honest drift over 50 messages spans **54×** across layers (quietest K0 1.11e-5, noisiest V10 5.94e-4; whole payload 3.43e-5).

| liar layer | ε 0.05% | 0.08% | 0.15% | 0.3% |
|---|---|---|---|---|
| 0, whole-payload rule / per-layer | 10 / 10 | 10 / 10 | 10 / 10 | 10 / 10 |
| 5 | 0 / **10** | 0 / **10** | 0 / **10** | 0 / **10** |
| 15 | 0 / **10** | 0 / **10** | 0 / **10** | 10 / 10 |
| 27 | 0 / 4 | 0 / **10** | 0 / **10** | 0 / **10** |

(caught out of 10: whole-payload rule only / with per-layer thresholds at 2× honest max). Per-layer thresholds catch single-layer poisoning the whole-payload rule misses entirely, **but 2× max raised 1 false alarm on 20 held-out honest messages** (K of layer 0 at 1.03× its threshold). The cause is statistical: each message faces 56 per-layer tests, and a fresh honest message exceeds at least one of 56 sample maxima (from 50 samples) about two times in three.

**The fix, measured (`m8_recal.sh`, same audits judged under each rule):** `nl_calib` now fits a log-normal to each layer's honest errors and sets the threshold for a family-wise false-alarm target of 10⁻³ over all 56 tests (z = 4.13), never below 1.5× the honest max. The fit raised 2 of 56 thresholds (including K0); the other 54 sit at 1.5× max.

| KV rule | false alarms (of 20 held-out) | liars caught (of 160) | layer 27 at 0.05% |
|---|---|---|---|
| whole payload only | 0 | 50 | 0/10 |
| per layer, 2× max | 1 | 154 | 4/10 |
| per layer, 3× max | 0 | 130 | 0/10 |
| per layer, log-normal 10⁻² | 1 | 160 | 10/10 |
| **per layer, log-normal 10⁻³ (default)** | **0** | **160** | **10/10** |

A flat 3× margin removes the false alarm but loses 30 detections; the fit spends margin only where a layer's honest tail needs it. Caveat: 20 held-out messages bound the false-alarm rate only to about 14% at 95% confidence; the 10⁻³ target relies on the log-normal tail holding.

Test bed (28-layer test model, synthetic honest drift): the layer-5 liar passes the whole-payload rule and a single all-layer threshold, and fails with the per-layer calibration; `--eval` reproduces `nl_audit --calib` verdicts exactly.

## Milestone 5: zero-copy shared-memory transport (`nl_shm`, `nl_recv`, `nl_ringbench`, `m5_test.sh`)

Agents in separate processes exchange signed latent messages through one memory-mapped file, in `/dev/shm` or on hugetlbfs, in the style of Firedancer's tango layer:

- **mcache:** a ring of 64-byte fragment slots `{seq, offset, size, publish time, message id}`, published lock-free (the producer writes the message and the slot fields, then the slot's `seq` with release ordering).
- **dcache:** the data region. `nl_send --shm` builds each message *in place* in the ring: the KV payload is converted straight into the slot, then hashed and signed there (`nl_tx_finalize`), then published. Readers hash, verify and import it where it lies. Readers map the data **read-only**.
- **Flow control:** reliable readers return credits (`fseq`), so the producer never reuses bytes they still hold (backpressure). A reliable reader whose heartbeat is older than `--ring-dead-ms` stops holding the producer back. Best-effort readers never slow the producer; if they are lapped they detect it (seqlock-style `seq_reclaim` check before and after use), discard what was overwritten, count the loss, and resync each sender's chain once.
- **End of stream:** the producer closes the ring; readers also notice if the producer process died.

| tool | role |
|---|---|
| `nl_send ... --shm /dev/shm/ring [--wait-readers N] [--ring-depth 16 --ring-mb 128]` | sender, publishing into the ring (`--ledger` is now optional) |
| `nl_recv --shm R [--ledger out]` | reader: verifies every message in place (structure, hashes, signature, chain, announced id); `--ledger` archives exactly what was published |
| `nl_recv --shm R --agent -m model -d data [--split]` | Agent B: verifies, imports the NLKV payload from the ring into its context, answers, grades |
| `nl_recv ... --best-effort` / `--copy` | never slow the producer / copy each message into private memory before verifying (for an untrusted producer: zero-copy trusts it not to rewrite a published slot) |
| `nl_ringbench [-n 200] [--no-verify] [--file-dir DIR]` | transport benchmark, no model: ring vs ledger file (tail-read) vs pipe, 3.26 MB signed messages |

```bash
./m5_test.sh    # benchmark, then sender + archiver + Agent B + slow observer on one ring (30 problems, 200 steps), then a liar
```

**Mac Pro results (Dec 9, 2026; Qwen2.5-1.5B F16; `m5_test.sh`).**

| 200 × 3.26 MB messages | p50 verified | p99 verified | throughput | p50 received, no verify |
|---|---|---|---|---|
| shared-memory ring (zero-copy) | **5.50 ms** | 5.92 ms | **1.04 GB/s** (320 msg/s) | **2.69 ms** |
| ledger file on tmpfs, tail-read | 7.00 ms | 7.70 ms | 0.81 GB/s | 4.16 ms |
| pipe | 6.96 ms | 7.95 ms | 0.73 GB/s | 4.08 ms |
| ledger file on disk | 7.39 ms | 7.90 ms | 0.72 GB/s | |

The ring's throughput is the same with and without verification: it runs at the sender's hash-and-sign speed, so transport is off the critical path.

Live run, 30 split-task problems × 200 latent steps (plan), four processes on one ring (sender on Vulkan1, Agent B on Vulkan0):
- **Agent B: 30/30 verified in place, 16/30 correct, 68/78 hidden facts**, identical to the in-process `kvlat` 200-step result.
- Archiver: 30/30 verified, publish → verified p50 7.4 ms, p99 8.6 ms. The archived ledger passes transport and 30/30 exact-tier audits.
- Sender: 0 ms waiting for readers. Observer (best-effort, 30 s per message): 19 verified, 7 lost to lapping, 4 discarded, 0 failures.
- Liar through the ring: 5/5 accepted by the reader (valid signatures), 5/5 FAIL exact in the audit of the archived ledger.

**Earlier test bed (2-vCPU cloud VM; tiny random-weight Qwen2 from `scripts/make_tiny_model.py`).**

| 200 × 3.26 MB messages, hash + sign + verify | p50 latency | throughput |
|---|---|---|
| shared-memory ring (zero-copy) | 6.6 ms | **0.84 GB/s** (257 msg/s) |
| pipe | 9.1 ms | 0.49 GB/s |
| ledger file on tmpfs, tail-read | 10.9 ms | 0.31 GB/s |

Without verification the ring delivers a message 2.8 ms after it is ready to sign (signing itself is most of that), against 5.7 ms for a pipe and 10.5 ms for a file. Live run, four processes: 12/12 messages verified in place by the archiver about 0.4 ms after publish; Agent B imported every payload from the ring; a reliable reader slowed to 700 ms per message stalled the sender 3.8 s in total and lost nothing; a best-effort reader slowed to 2.5 s was lapped, discarded what was overwritten, and verified everything it kept; a liar sent through the ring passed every reader (valid signature) and failed the audit of the archived ledger; the archived ledger was byte-identical to a ledger written directly by the sender.

## Milestone 4: wire format v3, backend identity and the canonical KV layout (`nl_kv`, `m4_test.sh`)

**Canonical KV (NLKV v1, `nl_kv.h`).** The payload no longer depends on llama.cpp's internal state format. NLKV is a 64-byte header, per-layer widths, cell positions sorted ascending, and for each layer `K[n_cells][n_embd_k]` then `V[n_cells][n_embd_v]` as f16, never transposed. `nl_kv.c` is the only code that knows llama.cpp's layout (pinned commit, checked field by field; anything unexpected is rejected: multiple streams, rotated or quantized caches, cell extensions, trailing bytes). Conversions are byte shuffles, so round trips are bit-exact, and the same KV produces the same canonical bytes whether llama.cpp stored V transposed (flash attention off) or not. Receivers probe their own context's layout and convert NLKV back.

**Per-layer comparison.** `nl_audit` compares NLKV payloads globally and per layer for K and V, writes per-layer errors to `--report` (`lk`/`lv` rows), and can enforce `--kv-layer-tol`. Global errors dilute a single-layer attack by about √(layers): on a 28-layer test model, one layer poisoned by 0.06–0.08% shows 5×10⁻⁴ in that layer and 8–10×10⁻⁵ globally, so it passes the global 10⁻⁴ rule and fails a per-layer 10⁻⁴ rule. The per-layer threshold is off by default until it is calibrated on real cross-backend drift (`m4_test.sh` step 4 does that).

**Backend identity.** Each v3 header commits to `backend_id`, the BLAKE3 of a descriptor of everything that decides the floating-point bits: the exact llama/ggml build (BLAKE3 of every loaded `libllama`/`libggml` file), the devices running the model, the CPU feature set, and the context settings (layers offloaded, threads, context and batch size, V layout). A short readable form goes in `backend_desc`. With `--tier auto` (default), an auditor whose descriptor matches **requires bit-identical replay** (strict exact tier); otherwise the tolerant rules apply. This closes the known gap where it can: a liar who touches a few steps by under 0.5% passes the tolerant rules but fails strict mode on the sender's own backend.

**Wire format v3.** New fields use the reserved space: `payload_fmt`, `backend_id`, `backend_desc`; the signature domain is now version-specific. v2 ledgers from v0.1 still parse, verify and audit. `nl_tx_layout`/`nl_tx_finalize` build and sign a message in a caller's buffer (used by the ring).

```bash
make test          # unit checks, no model: NLKV conversion, v3 messages, chain, ring across processes
make test-asan     # the same under AddressSanitizer + UBSan
./m4_test.sh       # on the Mac Pro: same-backend recognition, calibration, small/one-step/layer liars
```

**Mac Pro results (Dec 9, 2026; Qwen2.5-1.5B F16; 10 messages per row; `m4_test.sh`).**

| sender | auditor on Vulkan0 (same backend) | auditor on CPU (different backend) |
|---|---|---|
| honest | 10/10 PASS exact; recognized as the sender's backend across the two D700s | 10/10 PASS tolerant |
| small liar: steps 30–39 at 0.2% | **10/10 FAIL** (10/40 steps differ) | 10/10 PASS: max 2.0e-3, median 6.3e-5, 13 steps > 3e-4, all under threshold (the gap) |
| one-step liar: step 39 at 0.3% | **10/10 FAIL** (1/40 steps differ) | |
| single-layer KV liar: layer 5, ε 0.08% | **10/10 FAIL** (layer 5 error 5.3e-4, whole payload 1.2e-5) | 10/10 PASS |

Honest cross-backend KV drift is uneven across layers: worst layer 3.07e-4 (V, layer 15) against a worst whole-payload error of 2.42e-5. The single-layer liar's whole-payload error on the CPU (2.5e-5) is indistinguishable from honest drift, and one per-layer threshold at 3× the noisiest honest layer (9.2e-4) misses it. Cross-backend detection of single-layer poisoning needs thresholds calibrated layer by layer; on matching hardware the strict tier catches it.

**Earlier test bed (CPU; tiny random-weight Qwen2, 4 and 28 layers).** Honest messages pass strict exact tier when sender and auditor share a backend, and the auditor correctly reports a different backend when settings differ. A liar tampering 1 of 16 steps by 0.1% **passes** the tolerant rules (`PASS tolerant tier ... 1 steps > 3e-04`) and **fails** strict mode (`FAIL exact tier (same backend): 1/16 steps differ`). KV poisoning restricted to one layer is localized to that layer in the per-layer report. Sub-ulp poisoning (ε below half an f16 step, about 0.05%) does not change the payload at all: the values round back to themselves. The v0.1 ledger verifies and audits unchanged.

**Test model.** `python3 scripts/make_tiny_model.py ~/src/llama.cpp/models/ggml-vocab-qwen2.gguf tiny.gguf [n_layer]` writes a small, deterministic, random-weight Qwen2 GGUF with the real Qwen2 tokenizer, so every tool can be exercised without downloading a model. Its outputs are meaningless; its bits are reproducible.

## Milestone 3: measurement sweep (`m3_sweep.sh`, `m3_curves.sh`)

This produces the evidence for the technical note:
- **The false-positive rate** of the audit at each tolerance, from honest messages.
- **The detection curve** for emission tampering: relative sizes 0.05%, 0.1%, 0.2%, 0.5% and 1%, from step 10.
- **The detection curve** for *subtle* KV poisoning: every f16 value scaled by `1 + ε·u` with `u ∈ [-1, 1]`, for ε of 0.1%, 0.3%, 1% and 3%. This is far harder to catch than the gross corruption in M2.

Each case is audited twice, on **Vulkan0** (same backend, the exact tier) and on the **CPU** (cross-backend, the tolerant tier).

```bash
./m3_sweep.sh                       # 50 honest + 9 × 20 liar messages, 40 steps (~35–45 minutes)
./m3_curves.sh m3_<timestamp>       # re-print the tables from the saved reports
```

New options:
- `nl_audit --report out.csv` writes one line per step (emission error) and one per message (payload error).
- `nl_send --tamper-payload-eps E` runs the subtle KV attack.

### Results (Dec 9, 2026; Qwen2.5-1.5B F16; sender on Vulkan1; 50 honest messages + 20 per liar setting; 40 latent steps)

| Auditor | Honest messages | Smallest tampering caught 20/20 with 0/50 false alarms |
|---|---|---|
| Vulkan0 (same backend) | 2000/2000 steps and 50/50 payloads **bit-identical** | any change (exact test) |
| CPU, emission, step test > 5e-3 | max 2.95e-3 | **0.5%**, even on a single step |
| CPU, emission, median test > 2e-4 | max per-message median 8.8e-5 | **0.05%** (smallest tested), when more than half the steps are tampered |
| CPU, emission, count test (> 15 steps above 3e-4) | at most 10 steps | ≥ 16 tampered steps at more than 0.03% |
| CPU, KV payload > 1e-4 | max 3.4e-5 | **0.1%** (smallest tested); estimated floor ~0.02% |

`nl_audit` now uses these as its defaults. A message fails if **any** test fires.

The known gap: an auditor on a different backend can miss a liar who tampers with only 1–15 of 40 steps, each by 0.03%–0.5%. An auditor on the sender's backend catches any change. **Recommendation: audit on matching hardware when you can.**

## Milestone 2: signed, hash-chained, replay-verifiable latent messages

The idea in one line: **other work authenticates the *transport* of latent messages; this verifies the *computation* that produced them.**

### Wire format v2 (`nl_tx.h`)

A 512-byte fixed header, followed by `parents[n][32]`, the **transcript**, then the **payload**.

- **transcript:** the latent vectors the sender emitted (`n_steps × n_embd` f32). An auditor replays against them.
- **payload:** what the receiver consumes. For `kvlat`, that's the KV entries of the latent steps, with the problem text removed.

The header commits to:
- `agent_id`: the sender's Ed25519 public key
- `model_id`: BLAKE3 of the model file
- `prev_id` and `seq`: a per-sender hash chain
- `input_commit`: BLAKE3 of the exact input tokens plus parent message ids
- `transcript_hash` and `payload_hash`
- `sig`: an Ed25519 signature over a domain-separated digest of the header and parents

A message's id is the BLAKE3 hash of its header. Because the header holds every section's hash, the id commits to the whole message.

### Tools

| tool | role |
|---|---|
| `nl_keygen agent.key` | creates an agent identity: a 32-byte Ed25519 seed, mode 0600, never overwritten |
| `nl_send` | agent A thinks and emits one signed message per problem into an append-only **ledger**, plus an **inputs** file (the auditor's copy of the inputs). `--tamper S:A` and `--tamper-payload` produce *honest-key liars* for negative controls |
| `nl_verify ledger [--expect-key k]` | **transport tier**, no model needed: structure, section hashes, signature, per-sender chain (gaps and replays) |
| `nl_audit -m model --ledger L --inputs I` | **computation tier**: checks the model id and the input commitment, then replays each message teacher-forced. At every step it recomputes the emitted vector from the model's own logits, then rebuilds the KV payload and compares |

Audit verdicts:
- **PASS exact tier:** every step and the payload are bit-identical. You get this when the auditor runs on the sender's backend.
- **PASS tolerant tier:** passes the cross-backend rule. That means no step above `--tol` (5e-3), a median below `--med-tol` (2e-4), at most `--cnt-max` (15) steps above `--cnt-thr` (3e-4), and a payload error at or below `--kv-tol` (1e-4).
- **FAIL emission:** the sender's vectors aren't what its model emits. The lie is in the emission.
- **FAIL payload:** the KV payload isn't what the committed computation produces.
- **FAIL inputs** or **FAIL model:** the inputs or the model file don't match the commitments.

```bash
make                 # builds everything, including the vendored crypto
./m2_test.sh         # 1.5B F16, 5 problems, 40 steps: 14 checks, honest and attack cases
```

### What each layer catches

| attack | transport (`nl_verify`) | computation (`nl_audit`) |
|---|---|---|
| byte changed in transit | ✅ hash or signature | ✅ |
| message dropped, reordered or replayed | ✅ chain | n/a |
| impersonating another agent | ✅ signature / `--expect-key` | ✅ |
| lying about the inputs | ✗ | ✅ input commitment |
| different model than claimed | ✗ | ✅ model id |
| **sender with a valid key that tampers with its emission** | ✗ (valid signature) | ✅ replay |
| **sender with a valid key that poisons the KV payload** | ✗ (valid signature) | ✅ payload rebuild |
| honest computation on a malicious prompt | ✗ | ✗ (needs content checks: the inspector, a separate layer) |

### Crypto

The crypto is vendored and unmodified (`vendor/VERSIONS.txt`):
- **Monocypher 4.0.2** for Ed25519
- **BLAKE3 1.8.2** (portable, SSE2 and SSE4.1 paths)

Both were checked against the RFC 8032 and official BLAKE3 test vectors. There is no system crypto dependency and no hand-written crypto.

### Known limits (as of M2; see M4 and M5 above for what changed)

- ~~**Payload comparison is layout-agnostic.**~~ Done in M4: v3 payloads use the canonical NLKV layout, compared globally and per layer.
- **The auditor needs the inputs.** The ledger carries only the commitment, so the inputs file has to reach the auditor over a trusted path.
- **No hidden-state commitments (TOPLOC-style) in the message yet.** The drift test showed they don't catch emission lies, which replay does. They'd still allow cheaper spot checks without full replay.

## Replay-drift test (`nl_dump`, `nl_cmp`, `drift_test.sh`)

This is the first milestone for signed, replay-verifiable latent messages. It answers one question: **can an auditor on different hardware re-execute a latent message and confirm it was honestly computed?**

- `nl_dump` runs agent A's latent loop on one device and records every step: the hidden state `h`, the latent vector `x` it sends, and the top next-token ids.
  - `--replay REF.bin`: **teacher-forced**. The device feeds REF's vectors, as an auditor would, and records what it computes.
  - `--tamper S:A`: **negative control**. From step S, the sender adds a fixed direction of relative size A to each vector before sending (DiffMean-style).
- `nl_cmp REF CAND [topk] [x_tol]` compares two dumps:
  - **Hidden states:** cosine, relative error, and TOPLOC-style checks (top-k index overlap, plus bf16 exponent and mantissa agreement on the shared indices).
  - **Latent vectors:** relative error of each sent vector against the auditor's honest recomputation. Above `x_tol` (default 1e-3), the step is **flagged**.
  - **Free runs:** where independent trajectories first pick different tokens.
- `drift_test.sh` runs everything on your machine: same GPU twice, GPU→GPU replay, GPU→CPU replay, independent free runs, and the lying sender. Reports go to `drift_<timestamp>/`.

```bash
make
./drift_test.sh                 # 1.5B F16, 10 problems, 40 steps (~10 minutes)
```

How to read the results:
- **A (same GPU twice)** should be 100% bit-identical. If it isn't, a single device isn't deterministic, and that needs fixing first.
- **B and C must PASS.** The largest honest relative error in C (GPU vs CPU) is your noise floor, and `x_tol` must sit above it.
- **E must FAIL** at the tampered steps. The ratio of the tamper size to C's noise floor is your detection margin.
- **D** is expected to diverge. That's why auditors must replay teacher-forced rather than regenerate on their own.

Tested here on a tiny random model, with CPU runs at different thread counts standing in for the GPUs:
- Honest replays pass (relative error ~1e-7).
- Tampering of 1% and 0.2% is caught at exactly the tampered steps.
- 0.05% slips under the default `x_tol` of 1e-3.

## v1.3: making neuralese carry information (`--split`)

On the shared task, B sees the full problem and scores ~70% alone, so a message can be nearly empty and nothing changes. That can't show whether neuralese works.

`--split` turns it into a communication task. **A reads the full problem; B sees only its final question** ("How much does she make every day?"). Now:

| mode | role in the experiment |
|---|---|
| `single` | **floor.** B has no numbers, so it should be near 0% |
| `text` | **reference.** How much a written message delivers |
| `kv` | **leaky upper bound.** Includes A's cache of the problem text, so B can re-read it; that's shared memory, not neuralese |
| `kvlat` | **the real test.** Latent steps only. Above the floor means the latent channel carries the problem |
| `latent` | soft-token vectors as input embeddings |

**Neuralese works** when `kvlat` rises clearly above `single`. The goal is then to push it toward `text`: latent steps, soft temperature, A's prompt.

Caveat: a few GSM8K questions repeat a number in the final sentence (for example "...if the flock is 20 chickens?"), so the floor won't be exactly 0.

## v1.2: soft-token alignment (default)

The 1.5B diagnostic: `kv` with **0** latent steps gave clean, correct answers, while **1** latent step gave garbage. The transfer works, and norm-matched hidden states break the model. Qwen2.5-1.5B's hidden states have a few huge outlier dimensions, so a rescaled vector still points somewhere no real token embedding does.

`--align soft` feeds, at each latent step, `x = Σ softmax(logit/T)·E[token]` over A's top-k next-token candidates. That keeps x inside the hull of real token embeddings while carrying a whole distribution rather than one sampled token. `T → 0` turns it into silent greedy generation.

New column `soft_ent` is the mean entropy of the mix in nats:
- **~0:** A is basically picking one token per step, so it's text in disguise.
- **1–3:** real blends, the interesting regime.

To sweep it, try `--soft-temp 0.5 / 1.0 / 2.0` and `--soft-k 10 / 50 / 200`.

`--align norm` stays as the v1.1 behaviour for comparison. `--latent-steps 0` with `--modes kv` hands over A's prompt memory only, which is a useful control.

## What to expect at 0.5B

Expect `latent` to be **faster** than `text`, since 40 latent steps replace ~250 generated tokens. Its **accuracy may well be lower** than `single`. Small models have little capacity to make use of injected vectors, and norm matching is the crude form of alignment. That's a real result, not a bug. Rerun on 1.5B F16 before drawing conclusions.

## Tested here

Compiled warning-free (`-Wall -Wextra`) against the pinned commit, then run end to end on a tiny random-weight Qwen2 GGUF (CPU) under AddressSanitizer + UBSan: no memory errors, and all three modes complete. It was **not** run on real Qwen weights or Vulkan here. Your first `-n 20` run on the D700 is the real test.

## v2 plan

- B = 64 batching (64 problems per `llama_process`, latent rows in one batch, text rows in another), per the measured kernel sweet spot.
- One worker process per GPU, with `nl_msg_t` passed through an mmap'd SPSC ring.
- Ridge alignment (LatentMAS-style) for untied-embedding models; KV blobs through the shm ring for cross-GPU handoff.
