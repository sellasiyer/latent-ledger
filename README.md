# Latent Ledger

**Signed, replay-verifiable latent messages between LLM agents.**

Other work authenticates the *transport* of latent messages (hidden states, KV caches) between agents. Latent Ledger verifies the *computation* that produced them, in plain C on llama.cpp.

**[Animated architecture diagram →](https://sellasiyer.github.io/latent-ledger/)** (source: [`docs/index.html`](docs/index.html))

📄 **Technical report:** [Latent Ledger: Signed, Replay-Verifiable Latent Messages Between LLM Agents](https://sellasiyer.github.io/latent-ledger/paper) · [PDF v0.3](docs/latent-ledger-v0.3.pdf) · [v0.2](docs/latent-ledger-v0.2.pdf) · [v0.1](docs/latent-ledger-v0.1.pdf) (source: [`docs/paper.html`](docs/paper.html))

## What it does

Each latent message carries:
- an Ed25519 signature;
- a per-sender hash chain;
- commitments to the exact model file and input tokens;
- the **emission transcript**: every latent vector the sender produced.

Verification happens at two levels:
- **`nl_verify`**, transport: hashes, signatures, chain gaps and replays, impersonation. No model needed.
- **`nl_audit`**, computation: re-executes the sender's model on the committed inputs, checks each emitted vector, and rebuilds the KV payload.
  - **Exact tier:** bit equality. Since v0.2 each message commits to its sender's backend identity, and an auditor on the same backend *requires* bit equality.
  - **Tolerant tier:** a calibrated tolerance, across backends, with per-layer KV comparison.

Since v0.2:
- **Canonical KV layout (NLKV).** Payloads no longer depend on llama.cpp's internal state format, so signed messages survive llama.cpp upgrades and compare layer by layer.
- **Zero-copy shared-memory transport.** Agents in separate processes exchange messages through a Firedancer-style ring: the sender builds and signs each message in place, readers verify it and import its KV where it lies, with backpressure for reliable readers and loss detection for best-effort ones.

## Headline results

Qwen2.5-1.5B on a 2013 Mac Pro with 2× FirePro D700 and a Xeon:

- **Same-backend replay is bit-exact:** 2,000/2,000 steps and 50/50 KV payloads. Any modification is detectable, with zero false alarms.
- **Hidden-state checks miss emission lies.** A sender that tampers with its emitted vectors passes TOPLOC-style hidden-state checks at honest error levels. Only re-executing the emission step catches it.
- **Cross-backend (GPU→CPU), with 0/50 false alarms:**
  - distributed emission tampering is caught from **0.05%**;
  - KV poisoning from **0.1%**;
  - localized emission tampering from **0.5%**.
- **Signing costs about 3 ms** per 3.26 MB message.
- **The channel carries real information:** with only the sender seeing the numbers, a latent-only channel transfers 87% of the hidden facts and lifts the receiver from 7% to 53% accuracy.

v0.2, same machine:

- **Same-backend auditors are recognized automatically** across the two D700s (10/10) and require bit equality. A liar changing 10 of 40 steps by 0.2% passes every cross-backend test but fails 10/10 there; so does a single step changed by 0.3%.
- **Zero-copy shared memory between agent processes:** 1.04 GB/s for signed, verified 3.26 MB messages, against 0.72–0.81 GB/s for files and pipes; the ring runs at the sender's signing speed.
- **Agent B over the ring gets exactly the in-process result:** 16/30 correct and 68/78 hidden facts, with every message verified in place.
- **Finding:** poisoning a single KV layer hides in the whole-payload error of a 28-layer model; cross-backend detection needs per-layer thresholds calibrated layer by layer.

## Repository layout

```
docs/   GitHub Pages site: architecture page (index.html), technical report (paper.html + PDF), self-hosted IBM Plex fonts (OFL)
src/    C sources, Makefile, test and sweep scripts, vendored crypto (Monocypher, BLAKE3)
```

## Quick start

Requires llama.cpp built with Vulkan at `~/src/llama.cpp`, pinned at commit `279ba5e94`.

```bash
cd src
make data && make
make test         # 66 unit checks, no model or GPU needed
./m2_test.sh      # 14-check attack matrix: honest, in-transit tampering, chain breaks, honest-key liars
./m3_sweep.sh     # false-alarm rates and detection curves
./m4_test.sh      # backend identity, strict same-backend tier, per-layer KV calibration
./m5_test.sh      # shared-memory ring: benchmark, then sender + archiver + Agent B + observer
./m6_test.sh      # batched agents: throughput, exact replay, batch invariance
./m7_test.sh      # soft-token inspector: readable traces, content flags, density
./m8_sweep.sh     # per-layer KV calibration; optional larger model
./m8_recal.sh     # re-judge an M8 run under several calibration methods
```

See [`src/README.md`](src/README.md) for every tool and option.

No GPU or model at hand? `src/scripts/make_tiny_model.py` writes a tiny random-weight Qwen2 GGUF with the real tokenizer, and every tool runs on it on the CPU.

## Status

- **v0.1** (report): signed messages, replay audit, measured on the Mac Pro.
- **v0.2** (report §7): wire format v3 with backend identity and strict same-backend audits (M4), canonical per-layer KV layout (M4), zero-copy shared-memory transport (M5). Measured on the Mac Pro with `m4_test.sh` and `m5_test.sh`.

Research prototype. Single model family, single machine, modest sample sizes. See the report's limitations section.

- **v0.3** (measured on the Mac Pro, Dec 10): batched agents, 2.1× throughput at batch 8, exact replay with committed batch shape (M6); a soft-token inspector that reads latent messages back as the sender's reasoning, with fast mode matching exact replay on 99.8% of steps (M7); per-layer KV calibration with a log-normal tail model that catches all 160 single-layer poisoning attacks down to 0.05% (whole-payload rule: 50) with no false alarms on 20 held-out honest messages (M8). Report §8.

## Third-party code

`src/vendor/` contains unmodified Monocypher 4.0.2 (CC0-1.0 or BSD-2-Clause) and BLAKE3 1.8.2 (CC0-1.0 or Apache-2.0). See `src/vendor/VERSIONS.txt` and the license files there.
