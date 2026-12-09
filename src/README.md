# neuralese v1: text vs latent agent handoff, in C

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

### Known limits (v0.2)

- **Payload comparison is layout-agnostic.** llama.cpp's KV state blob is internal, so the tolerant tier compares it as f16 words. This works for the default F16 KV cache. latent-ledger v0.3 will define its own KV layout so payloads survive llama.cpp upgrades and can be compared per layer.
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
