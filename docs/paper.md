---
title: "Latent Ledger: Signed, Replay-Verifiable Latent Messages Between LLM Agents"
---

# Latent Ledger: Signed, Replay-Verifiable Latent Messages Between LLM Agents

**Sella Iyer** · independent · December 2026 · Technical report v0.1
Code and data: [github.com/sellasiyer/latent-ledger](https://github.com/sellasiyer/latent-ledger) · [Animated architecture diagram](./)

---

## Abstract

LLM agents can now communicate by passing hidden states or KV caches instead of text. The receiver sees vectors that no human or text filter can read. Recent work protects these latent messages *in transit* with MACs or watermarks. A sender that holds a valid key can still sign or watermark content it never honestly computed, and both of those defenses declare that case out of scope.

We present **Latent Ledger**, a wire format and toolchain, written in C on llama.cpp, that verifies the *computation* behind a latent message, not just its transport. Each message carries:
- an Ed25519 signature;
- a per-sender hash chain;
- commitments to the exact model file and input tokens;
- the **emission transcript**: the latent vectors the sender produced, step by step.

An auditor re-executes the sender's model on the committed inputs, teacher-forced with the transcript. At every step it checks that each vector is what the model actually emits, and it rebuilds the KV payload the receiver consumes.

On a 2013 Mac Pro (two AMD FirePro D700s and a Xeon CPU) running Qwen2.5-1.5B-Instruct, we find:
1. **Same-backend replay is bit-exact.** All 2,000 honest steps and all 50 KV payloads were identical, so on matching hardware any modification is detectable with zero false alarms.
2. **Checking hidden states alone does not catch a lying sender.** An emission-tampering sender passes a TOPLOC-style hidden-state check with error indistinguishable from honest runs, and only re-executing the emission step exposes it.
3. **Cross-backend audits work in a tolerant tier.** GPU-to-CPU, a combined per-step, median and count rule catches distributed emission tampering down to 0.05% and KV poisoning down to 0.1%, with 0/50 false alarms. Tampering localized to a few steps is caught from 0.5% up.

Signing costs about 3 ms per 3.26 MB message, against about 1.6 s of compute. We also confirm that the channel being secured carries real information: in a split-information task where only the sender sees the problem's numbers, a latent-only channel transfers 87% of the hidden facts and lifts the receiver from 7% to 53% accuracy (p ≈ 1e-4).

---

## 1. Introduction

Multi-agent LLM systems usually talk in text. A growing body of work instead lets agents exchange continuous representations: embeddings, hidden states, or KV caches. A 2026 survey organizes eighteen such methods published between 2024 and 2026, and lists **security of latent channels** among the open challenges [1]. Training-free methods such as LatentMAS have agents generate "latent thoughts" from last-layer hidden states and pass a shared latent working memory [2]. Trained methods such as Interlat transmit last-layer hidden states with a learned compression step [3].

Latent messages are hard to inspect by design. A KV cache handed from one agent to another can carry anything the sender's model can represent, and no text filter sees it. Two recent lines of work address integrity, and both stop at the same boundary:

- **Transport integrity.** Brito and Baquero protect KV handoffs with an HMAC-SHA256 manifest gate, which accepts 774/774 honest replayed payloads and rejects 295/295 recorded tampered ones [4]. They state explicitly that compromised endpoints signing malicious in-band KV remain outside the mechanism's protection boundary.
- **Watermarking.** KVMARK embeds a keyed, fragile watermark into the K and V caches at each handoff and flags the handoff if the watermark score falls below a threshold [5]. A watermark shows that the cache was not modified *after* the watermark was embedded. It does not show that the cache was honestly computed in the first place.

The same gap appears in text-agent protocols. As the authors of PCM put it, a lying agent that signs with its own key signs its own lie [6].

**This report addresses that gap for latent messages.** Our idea, borrowed from how blockchain validators treat transactions, is simple: **do not trust the signature; replay the computation.** The sender commits to its model, its exact inputs, and every latent vector it emitted. An auditor reruns the model and checks each one. That turns "who sent this" into "was this honestly computed from these inputs," which is the property a downstream agent actually needs.

### Contributions

1. **A latent-message wire format** with identity, ordering, provenance and computation commitments: Ed25519 signatures, a per-sender hash chain, input and model commitments, and an emission transcript alongside the KV payload (§4).
2. **A two-tier replay audit.** The exact tier uses bit equality on matching hardware. The tolerant tier uses a combined per-step, median and count rule across backends (§4.4).
3. **Empirical findings on commodity hardware** (§6):
   - Same-backend replay of latent messages is bit-exact.
   - Hidden-state commitments alone miss emission lies.
   - Cross-backend drift is heavy-tailed, which makes whole-message tests about 10× more sensitive than per-step ones.
4. **A working, dependency-light C implementation** on llama.cpp, with vendored, test-vector-verified crypto and scripts that reproduce every number in this report (§5, §8).

We do not claim novelty for hash-chaining or Ed25519-signing agent records. Both are well established, including in IETF drafts for agent audit logs [7, 8]. The contribution is applying signed, replay-verifiable records to **latent** payloads, and measuring what replay verification can and cannot detect there.

---

## 2. Background and related work

**Latent communication.** Methods differ in what is sent: input embeddings, last-layer hidden states, or KV caches. They also differ in whether alignment is trained [1].
- LatentMAS is training-free and shares a latent working memory between agents [2].
- Interlat trains a compression of last-layer hidden states [3].
- SelectKV, a recent example, selects newly generated KV states for handoff while preserving inherited context [9]. Our `kvlat` payload (§5.2) is close in spirit.
- KVComm reuses KV caches across agents by aligning cache offsets for overlapping contexts [10].

**Integrity and confidentiality of latent channels.** Brito and Baquero [4] and KVMARK [5] address tamper detection after an honest KV is produced (§1). LCGuard studies limiting how much information can be recovered from KV caches shared across agents [11], which is a confidentiality concern complementary to ours.

**Signed, replayable records for text agents.**
- Zhou proposes a verifiable interaction ledger with hash-linked, signed records, plus reproducibility commitments that support post-hoc replay verification of LLM outputs [12]. This is the closest design to ours, but for text-level interactions.
- PCM attaches evidence from an append-only Merkle log, with inclusion proofs, to each claim [6].
- "Signed but Not Safe" studies per-agent Ed25519-signed requirement manifests in handoffs [13].
- IETF drafts specify hash-chained, optionally signed agent audit trails [7] and Ed25519-signed action receipts [8]. The latter states plainly that neither hash-chaining nor Ed25519 signing such records is novel.

**Verifiable inference.** TOPLOC uses a locality-sensitive hash of intermediate activations to detect unauthorized changes to models, prompts or precision, and stays robust across GPU types and algebraic reorderings [14]. TOPLOC verifies that an *inference* was performed as claimed. We find (§6.2) that for latent messages this is not enough: the lie can live in the *emission step*, which hidden-state checks do not cover.

**KV transport infrastructure.** Production systems already move KV caches efficiently:
- Mooncake's transfer engine does zero-copy (GPUDirect) RDMA transfers and is used in vLLM, SGLang and TensorRT-LLM [15].
- NVIDIA's NIXL provides non-blocking, zero-copy transfers [16].
- LMCache treats the KV cache as a storage and communication medium between engines [17].

These solve *moving* KV. Latent Ledger is complementary: it is about *trusting* what is moved.

---

## 3. Threat model

**Parties.** There are three: a **sender** agent A, a **receiver** agent B, and an **auditor**. A and B run the same model; cross-model translation is out of scope. Each sender has an Ed25519 key pair. The auditor knows the senders' public keys, holds its own copy of the model file, and obtains the sender's inputs over a trusted path.

**Adversaries.** We consider four:
1. **In transit:** modifies, drops, reorders or replays messages.
2. **Impersonation:** sends messages claiming another agent's identity.
3. **Lying about provenance:** a sender claims different inputs or a different model than it used.
4. **The honest-key liar:** the central case. A sender with a valid key signs a message whose content it did not honestly compute. We study two forms:
   - **Emission tampering:** the sender adds a fixed direction of relative size *a* to its emitted latent vectors from step *s* onward.
   - **KV poisoning:** the sender perturbs the KV payload it ships, while the transcript stays honest. We test this in a gross variant (byte corruption) and a subtle one (each f16 value scaled by 1 + ε·u, with u uniform in [-1, 1]).

**Out of scope.** An agent that *honestly* computes a harmful message from a malicious prompt passes every check here: the computation is honest, the inputs are bad. Detecting that requires content-level inspection (§7). Confidentiality of latent payloads is also out of scope [11].

---

## 4. Design

### 4.1 Message format

A message is a fixed 512-byte header followed by three sections:

```
header (512 B) | parents[n][32] | transcript (n_steps × n_embd f32) | payload
```

The header commits to:

| Field | Meaning |
|---|---|
| `agent_id` | sender's Ed25519 public key |
| `model_id` | BLAKE3 hash of the sender's model file |
| `prev_id`, `seq` | per-sender hash chain: the id of the sender's previous message, and a sequence number |
| `input_commit` | BLAKE3 over a domain tag, the exact input token ids, and the parent message ids |
| `transcript_hash`, `payload_hash` | BLAKE3 hashes of the two variable sections |
| shape and parameters | `n_embd`, `n_steps`, soft-token parameters, the KV span that was removed before sending |
| `sig` | Ed25519 signature over a domain-separated BLAKE3 digest of the header (signature field zeroed) and the parents |

A message's **id** is the BLAKE3 hash of its header. Because the header contains every section's hash, the id commits to the whole message.

### 4.2 Transcript and payload

The **payload** is what the receiver consumes. In our experiments it is the KV entries of the sender's latent steps (§5.2).

The **transcript** is the sequence of latent vectors the sender fed back into its own model while thinking. It exists so that the auditor can re-check each one. It is much smaller than the payload: 40 steps × 1,536 floats ≈ 0.25 MB, against ≈ 3.0 MB of KV for Qwen2.5-1.5B.

### 4.3 Transport tier (no model needed)

`nl_verify` checks, for every record in a ledger:
- the structure;
- the section hashes;
- the signature;
- the per-sender chain: `seq` increments by one, and `prev_id` matches the sender's previous message.

This catches in-transit modification, dropped, reordered or replayed messages, and impersonation. Optionally, the sender's identity can be pinned to a known key.

### 4.4 Computation tier: replay audit

`nl_audit` takes each message through four checks:
1. It verifies the transport tier.
2. It checks that the local model file hashes to `model_id`.
3. It checks that the auditor's copy of the inputs hashes to `input_commit`.
4. It **replays** the message. The auditor decodes the committed input tokens, then for each step *t*:
   - recomputes the latent vector *x′ₜ* from its own logits at that step;
   - compares *x′ₜ* with the transcript's *xₜ*;
   - feeds the **transcript's** *xₜ* back in, teacher-forced, as the receiver's context would contain it.

   After the last step, it rebuilds the KV payload and compares it with the shipped one.

Teacher forcing matters. If the auditor regenerated freely, a single near-tie between candidate tokens could send its trajectory away from the sender's, and every later step would mismatch. Feeding back the committed vectors keeps the comparison local to each step.

**Two verification tiers.**
- **Exact tier (same backend).** Every recomputed vector, and the rebuilt payload, must be bit-identical.
- **Tolerant tier (different backend).** Floating-point differences between backends produce small honest drift. We use a combined rule, with thresholds set from measured honest drift (§6.3). A message fails if **any** of these hold:
  - **step test:** any step's relative error exceeds 5×10⁻³;
  - **median test:** the median step error exceeds 2×10⁻⁴;
  - **count test:** more than 15 of 40 steps exceed 3×10⁻⁴;
  - **payload test:** the KV payload's relative L2 error exceeds 10⁻⁴.

The tests target different attacks. Honest cross-backend drift is *spiky*: most steps are near 10⁻⁵, with occasional near-ties reaching 3×10⁻³. A liar's error is *steady* across every step it tampers with. The step test bounds localized tampering. The median and count tests catch distributed tampering far below the per-step threshold.

---

## 5. Implementation

### 5.1 Code

Everything is plain C11 on llama.cpp (pinned at commit `279ba5e94`, using its extended batch API).

| Component | Role |
|---|---|
| `nl_tx.{h,c}` | wire format, hashing, signing, ledger I/O |
| `nl_keygen` | creates agent identities; key files are mode 0600 and never overwritten |
| `nl_send` | the sender: runs agent A, writes signed messages to a ledger. Includes the negative-control liars |
| `nl_verify` | transport tier |
| `nl_audit` | computation tier |
| `nl_dump`, `nl_cmp` | drift measurement |

Crypto is vendored and unmodified: Monocypher 4.0.2 (Ed25519) and BLAKE3 1.8.2 (portable, SSE2 and SSE4.1 paths). Both were checked against the RFC 8032 and official BLAKE3 test vectors. There is no system crypto dependency and no hand-written cryptography. All tools build with `-Wall -Wextra` and no warnings, and were run under AddressSanitizer and UBSan during development.

### 5.2 Latent communication used in the experiments

Agent A reads a prompt and then "thinks" for *N* latent steps without producing text.

**Soft-token alignment.** At each step, A feeds back the probability-weighted mixture of the input embeddings of its top-50 next-token candidates (softmax temperature 1), instead of feeding back its raw hidden state.

We arrived at this after a negative result. Rescaling the raw last-layer hidden state to the mean input-embedding norm worked on Qwen2.5-0.5B but **broke Qwen2.5-1.5B**: a *single* injected vector produced garbage output. Hidden states at that scale have a few very large outlier dimensions, so their direction is unlike any real token embedding. The soft-token mixture lies inside the hull of real embeddings by construction.

**The `kvlat` payload.** After its latent steps, A's KV cache contains the prompt and the latent steps. Before export, the KV entries covering **only the problem text** are removed, using `llama_memory_seq_rm` on the exact token span. The prompt scaffolding (system prompt, role markers) is kept.

We learned this the hard way too. Deleting the whole prompt, including position 0, destroyed the receiver's outputs, consistent with the known role of initial tokens as attention sinks. Keeping the scaffold fixed it. Because the problem text is gone, anything the receiver learns about the problem must have been encoded in the latent steps' KV, which was computed while attending to the problem.

### 5.3 Hardware and software

| | |
|---|---|
| Machine | Mac Pro (Late 2013), Xeon E5-2697 v2 (12 cores, AVX but no AVX2), 64 GB RAM |
| GPUs | 2 × AMD FirePro D700 (Tahiti, 6 GB each) via Mesa 25.3.5 RADV Vulkan |
| OS | Fedora 43, kernel 6.18 |
| Model | Qwen2.5-1.5B-Instruct, F16 GGUF |
| Data | GSM8K test set |
| Sender cost | ~1.6–1.7 s per 40-step latent message on one D700 (prompt prefill + 40 latent steps); one latent step costs about one generated token |

---

## 6. Results

### 6.1 The latent channel carries information

Before securing a channel, we checked that it carries something.

**Shared task.** When both agents see the full GSM8K problem, latent handoff matches text handoff on accuracy (100 problems):
- `single` (B alone): 70%
- text handoff: 74%
- KV handoff with 40 latent steps: 75%

None of these differences is significant (exact McNemar test: KV vs single p = 0.33, KV vs text p = 1.0). KV handoff took **8.9 s per problem against 15.2 s for text**, faster on 99 of 100 problems. That test can't show whether the channel carries information, though, because B can solve the problem alone.

**Split-information task.** A reads the full problem. B sees **only the final question sentence**, for example *"How much in dollars does she make every day at the farmers' market?"* B must rely on A's message for the numbers. We count a *hidden fact* as transferred when a number from the problem that B was not shown appears in B's answer. (Numbers written as words are not counted, so this undercounts.)

30 problems, 78 hidden facts:

| Configuration | Accuracy | Hidden facts transferred | Time per problem |
|---|---|---|---|
| B alone (no message) | 2/30 (7%) | 12/78 (15%, chance matches) | 6.1 s |
| `kvlat`, 40 steps | 2/30 | 20/78 (26%) | 7.4 s |
| `kvlat`, 40 steps, A restates facts first | 6/30 | 39/78 (50%) | 7.8 s |
| `kvlat`, 120 steps | 11/30 (37%) | 54/78 (69%) | 9.7 s |
| `kvlat`, 120 steps, A restates facts first | 13/30 (43%) | 68/78 (87%) | 10.5 s |
| **`kvlat`, 200 steps** | **16/30 (53%)** | **68/78 (87%)** | 13.2 s |
| Text handoff (reference) | 21/30 (70%) | 71/78 (91%) | 15.3 s |

Problem by problem, `kvlat` at 200 steps solved 14 problems that B alone failed and failed none that B alone solved (exact sign test, p ≈ 1.2×10⁻⁴). Against text handoff the difference is 1 vs 6 (p = 0.13, not significant at n = 30). The text reference was run with the facts-first A prompt; the B-alone baseline does not depend on A's prompt.

**An honest qualification.** The soft-token mixtures have low entropy (0.2–0.9 nats per step). Each latent step therefore carries roughly one token's worth of content, and costs one forward pass. Training-free soft-token latents behave like **silent text**. They save time only when they use fewer steps than text uses words. More information per step likely requires a trained adapter (§7).

### 6.2 Replay drift, and why checking hidden states is not enough

Setup: 10 problems × 40 latent steps. The sender runs on GPU 1. The auditors replay teacher-forced on GPU 0 and on the CPU.

| Comparison | Hidden states *h* | Latent vectors *x* |
|---|---|---|
| Same GPU, run twice | 400/400 steps bit-identical | identical |
| GPU 1 → GPU 0 replay | 400/400 bit-identical | identical |
| GPU 1 → CPU replay | 10/400 bit-identical; relative error mean 1.2×10⁻⁴, max 3.9×10⁻⁴; top-128 index overlap ≥ 99.2%; bf16 mantissa error ≤ 1 ulp | relative error mean 1.0×10⁻⁴, max 1.7×10⁻³ |
| **Liar** (1% tampering from step 10), CPU auditor | relative error mean 1.2×10⁻⁴, **indistinguishable from honest** | ~10⁻² on exactly the 300 tampered steps |

Two findings stand out.

**First, same-backend replay is bit-exact.** Llama.cpp's Vulkan backend on two identical GPUs, and repeated runs on one GPU, produced identical bits. An auditor on matching hardware can therefore compare hashes, not tolerances.

**Second, hidden-state verification misses the lie.** The liar's hidden states pass every TOPLOC-style check: top-k overlap, exponent match, and mantissa error, all at honest levels. That is expected once you see it. The auditor feeds the tampered vectors forward, so every hidden state it computes is *consistent* with them. The dishonesty is in the step that turns the model's output into the next transmitted vector: the **emission**. Only recomputing that step exposes it.

This is the central argument for including an emission transcript in latent messages. Verifying the inference alone [14] does not verify the message.

### 6.3 Attack matrix (14 checks)

The sender ran on GPU 1, emitting 5 messages of 40 steps each. Auditors ran on GPU 0 and on the CPU.

| Scenario | Transport (`nl_verify`) | Computation (`nl_audit`) |
|---|---|---|
| Honest ledger | OK | GPU 0: 5/5 PASS exact (payload bit-identical); CPU: 5/5 PASS tolerant (emission ≤ 1.7×10⁻³, payload ≤ 2.4×10⁻⁵) |
| Byte flipped in transit | FAIL (hash) | n/a |
| Message dropped / replayed | FAIL (chain) | n/a |
| Wrong identity expected | FAIL | n/a |
| Auditor given doctored inputs | n/a | FAIL (input commitment) |
| Emission liar, 1%, valid signature | **OK** | **FAIL** on 30/40 steps from step 10 (GPU and CPU) |
| KV liar (gross corruption), valid signature | **OK** | **FAIL**, payload error 0.99 (GPU and CPU) |

All 14 checks behaved as expected. The honest-key liars pass the transport tier with valid signatures, and only the computation tier catches them.

### 6.4 Detection curves and false-alarm rates

Setup: 50 honest messages and 20 messages per liar setting, 40 steps each. Emission tampering starts at step 10, so 30 of 40 steps are tampered.

**Same backend (GPU 0).** All 2,000 honest steps and 50 payloads were bit-identical. With an exact test, every liar at every size was detected, with zero false alarms.

**Cross backend (CPU), emission.** Honest per-step error: median 9.3×10⁻⁶, p99 9.3×10⁻⁴, p99.9 2.5×10⁻³, max 2.95×10⁻³.

| Test | Honest worst case | False alarms | Smallest tampering caught 20/20 |
|---|---|---|---|
| Step > 3×10⁻³ | 2.95×10⁻³ | 0/50, but **no safety margin** | 1% |
| **Step > 5×10⁻³** | 2.95×10⁻³ | 0/50 | **0.5%** (any number of steps) |
| **Median > 2×10⁻⁴** | per-message median ≤ 8.8×10⁻⁵ | 0/50 | **0.05%** (smallest tested; liar median = tamper size) |
| **Count: > 15 steps above 3×10⁻⁴** | at most 10 steps | 0/50 | any size above 0.03% on ≥ 16 steps |

The median test is about 10× more sensitive than the per-step test, because honest drift is concentrated in a few near-tie steps while a liar's error is steady.

**Cross backend (CPU), KV payload.** Honest error: max 3.4×10⁻⁵. For the subtle KV liar, the payload error is about 0.58·ε, as expected for uniform noise.

| Payload tolerance | False alarms | ε = 0.1% | 0.3% | 1% | 3% |
|---|---|---|---|---|---|
| **10⁻⁴** | **0/50** | **20/20** | 20/20 | 20/20 | 20/20 |
| 10⁻³ | 0/50 | 0/20 | 20/20 | 20/20 | 20/20 |
| 10⁻² | 0/50 | 0/20 | 0/20 | 0/20 | 20/20 |

At a tolerance of 10⁻⁴, the estimated detection floor is ε ≈ 0.02%.

### 6.5 Cost

Measured on a 3.26 MB message (40 latent steps, about 1.6 s of sender compute):

| Operation | Cost |
|---|---|
| Hash + sign | 2.7–4.7 ms |
| Model-file identity (BLAKE3 of a 3.4 GB GGUF) | 3.1 s, once per process |
| Transport verification | about the cost of hashing the message |
| Replay audit | about one re-execution: ~1.7 s per message on the GPU, ~4 s on the CPU (from sweep timings) |

The audit's cost equals one re-execution, so the design is meant for **sampled, asynchronous, or post-hoc** auditing, not inline verification of every message.

---

## 7. Discussion and limitations

- **Where the lie lives.** For latent messages, the emission step (logits → transmitted vector) is part of what must be verified. Any verification scheme that commits only to hidden states, as in TOPLOC-style inference checks, leaves that step open. Our results show that an emission tamperer passes those checks.
- **Exact vs tolerant tier.** On matching hardware, the audit is exact and catches any change. Across backends, a gap remains: a liar who tampers with only **1–15 of 40 steps, each by 0.03–0.5%**, would pass the tolerant tier. *Recommendation: audit on the sender's backend when possible.* Recording the backend in the message header would let auditors choose the right tier automatically.
- **Honest computation on bad inputs.** Replay proves a message was honestly computed from its committed inputs. It does not prove those inputs were benign. Content-level inspection is a separate layer. Soft-token latents can be decoded back into their top-k token mixtures, which makes a readable "inspector" trace possible; that is future work.
- **The auditor needs the inputs.** The ledger carries only the input commitment. The inputs must reach the auditor over a trusted path, and they may be sensitive.
- **KV format.** We compare KV payloads as f16 words of llama.cpp's internal state blob. That is layout-agnostic but tied to the default F16 cache and to llama.cpp's serialization. A version-independent per-layer KV layout is planned.
- **Scale and generality.** These results come from one model family at 1.5B (plus development runs at 0.5B), one machine, one task family, and modest sample sizes (30 split-task problems; 50 honest and 20 per liar setting in the sweeps). Thresholds should be recalibrated for other models and backends, and with larger samples.
- **Latent efficiency.** Our training-free soft-token channel works but behaves like silent text (§6.1). The verification design does not depend on this: it applies to any latent payload that the sender's model deterministically produces from committed inputs.

---

## 8. Reproducibility

Everything needed is in `src/`.

```bash
cd src
make data                    # GSM8K test set
make                         # all tools; vendored crypto; needs llama.cpp at ~/src/llama.cpp (commit 279ba5e94, Vulkan build)
./drift_test.sh              # §6.2  replay drift
./m2_test.sh                 # §6.3  14-check attack matrix
./m3_sweep.sh                # §6.4  false alarms and detection curves (~35 minutes)
./neuralese -m MODEL -d data/gsm8k_test.jsonl -n 30 --split --modes single,text,kvlat --latent-steps 200   # §6.1
```

`src/README.md` documents every tool and option.

---

## 9. Future work

- A version-independent KV layout, enabling per-layer tolerant comparison and cross-version messages.
- Recording the backend in the header, so auditors select the exact tier automatically.
- Zero-copy shared-memory transport between agent processes, in a ring buffer over hugepages.
- Batched agents (64 sequences per pass, measured at about 6× throughput on this hardware for Qwen2.5-0.5B).
- A soft-token **inspector** for content-level review of latent messages.
- Larger models and other backends; trained adapters for denser latent steps.

---

## Acknowledgments

The code and this report were developed with AI assistance (Claude). All experiments were run on the author's hardware, and all reported numbers come from those runs.

## References

1. Y. Liu. *Beyond Tokens: A Unified Framework for Latent Communication in LLM-based Multi-Agent Systems.* arXiv:2606.05711, 2026.
2. J. Zou et al. *Latent Collaboration in Multi-Agent Systems* (LatentMAS). arXiv:2511.20639, 2025.
3. Z. Du et al. *Enabling Agents to Communicate Entirely in Latent Space* (Interlat). arXiv:2511.09149; ACL 2026.
4. L. Brito, C. Baquero. *When Latent Agents Lie: KV-Cache Integrity in Multi-Agent LLM Collaboration.* arXiv:2606.28958, 2026.
5. *KVMARK: Fragile Watermarking for KV-Cache Integrity in Latent Multi-Agent Systems.* arXiv:2611.20454, 2026.
6. *PCM: A Proof-Carrying Message Protocol for Verifiable Multi-Agent Communication.* arXiv:2610.39109, 2026.
7. R. Sharif. *Agent Audit Trail: A Standard Logging Format for Autonomous AI Systems.* IETF Internet-Draft draft-sharif-agent-audit-trail, 2026.
8. N. Sahu. *Signed, Hash-Chained Action Receipts for AI Agents.* IETF Internet-Draft draft-sahu-agent-action-receipts-00, 2026.
9. *Selective and Hybrid-State Communication for Latent Multi-Agent Systems* (SelectKV, HyLaMAS). arXiv:2610.37779, 2026.
10. H. Ye et al. *KVComm: Online Cross-context KV-cache Communication for Efficient LLM-based Multi-agent Systems.* arXiv:2510.12872, 2025.
11. *LCGuard: Latent Communication Guard for Safe KV Sharing in Multi-Agent Systems.* arXiv:2605.22786, 2026.
12. Z. Zhou. *Governing Dynamic Capabilities: Cryptographic Binding and Reproducibility Verification for AI Agent Tool Use.* arXiv:2603.14332, 2026.
13. *Signed but Not Safe: Requirement Integrity in Multi-Agent LLM Handoffs.* arXiv:2611.07483, 2026.
14. J. M. Ong et al. *TOPLOC: A Locality Sensitive Hashing Scheme for Trustless Verifiable Inference.* ICML 2025; arXiv:2501.16007.
15. Mooncake: KVCache-centric disaggregated architecture and Transfer Engine. github.com/kvcache-ai/Mooncake.
16. NVIDIA Inference Transfer Library (NIXL). developer.nvidia.com.
17. LMCache. arXiv:2510.09665, 2025.
18. S. Josefsson, I. Liusvaara. *Edwards-Curve Digital Signature Algorithm (EdDSA).* RFC 8032, 2017.
19. BLAKE3 team. *BLAKE3 specification and reference implementation.* github.com/BLAKE3-team/BLAKE3.
20. L. Vaillant. *Monocypher.* github.com/LoupVaillant/Monocypher.
