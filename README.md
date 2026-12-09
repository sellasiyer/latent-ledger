# Latent Ledger

**Signed, replay-verifiable latent messages between LLM agents.**

Other work authenticates the *transport* of latent messages (hidden states, KV caches) between agents. Latent Ledger verifies the *computation* that produced them, in plain C on llama.cpp.

**[Animated architecture diagram →](https://sellasiyer.github.io/latent-ledger/)** (source: [`docs/index.html`](docs/index.html))

📄 **Technical report:** [Latent Ledger: Signed, Replay-Verifiable Latent Messages Between LLM Agents](https://sellasiyer.github.io/latent-ledger/paper) · [PDF](docs/latent-ledger-v0.1.pdf) (source: [`docs/paper.html`](docs/paper.html))

## What it does

Each latent message carries:
- an Ed25519 signature;
- a per-sender hash chain;
- commitments to the exact model file and input tokens;
- the **emission transcript**: every latent vector the sender produced.

Verification happens at two levels:
- **`nl_verify`**, transport: hashes, signatures, chain gaps and replays, impersonation. No model needed.
- **`nl_audit`**, computation: re-executes the sender's model on the committed inputs, checks each emitted vector, and rebuilds the KV payload.
  - **Exact tier:** bit equality, when the auditor runs on the sender's backend.
  - **Tolerant tier:** a calibrated tolerance, across backends.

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
./m2_test.sh      # 14-check attack matrix: honest, in-transit tampering, chain breaks, honest-key liars
./m3_sweep.sh     # false-alarm rates and detection curves
```

See [`src/README.md`](src/README.md) for every tool and option.

## Status

v0.1 research prototype. Single model family, single machine, modest sample sizes. See the report's limitations section.

## Third-party code

`src/vendor/` contains unmodified Monocypher 4.0.2 (CC0-1.0 or BSD-2-Clause) and BLAKE3 1.8.2 (CC0-1.0 or Apache-2.0). See `src/vendor/VERSIONS.txt` and the license files there.
