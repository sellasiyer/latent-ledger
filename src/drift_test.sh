#!/usr/bin/env bash
# drift_test.sh: replay-drift test across both D700s and the CPU.
#
#   1. sender (reference): Vulkan1, free-run
#   2. same device again: is one GPU deterministic run to run?
#   3. auditor on Vulkan0 replays the sender's latents (GPU -> GPU)
#   4. auditor on the CPU replays the sender's latents (GPU -> CPU)
#   5. Vulkan0 free-run: how fast do independent trajectories split?
#   6. negative control: a lying sender (1% injected direction from step 10),
#      audited on the CPU. This one MUST fail.
#
# usage: ./drift_test.sh [model.gguf] [problems] [steps]
set -euo pipefail
MODEL=${1:-$HOME/src/llama.cpp/models/q15-f16.gguf}
N=${2:-10}
STEPS=${3:-40}
DATA=data/gsm8k_test.jsonl
OUT=drift_$(date +%Y%m%d_%H%M)
mkdir -p "$OUT"
for b in ./nl_dump ./nl_cmp; do
  [ -x "$b" ] || { echo "error: $b not found. Run 'make' (the new Makefile builds neuralese, nl_dump and nl_cmp)." >&2; exit 1; }
done
[ -f "$MODEL" ] || { echo "error: model not found: $MODEL" >&2; exit 1; }
[ -f "$DATA" ]  || { echo "error: $DATA not found. Run 'make data'." >&2; exit 1; }
COMMON=(-m "$MODEL" -d "$DATA" -n "$N" --steps "$STEPS" --a-style facts)

run() {
  echo ">>> $*" >&2
  if ! "$@" 2>>"$OUT/dump.log"; then
    echo "error: step failed. Last lines of $OUT/dump.log:" >&2
    tail -n 15 "$OUT/dump.log" >&2
    exit 1
  fi
}

run env GGML_VK_VISIBLE_DEVICES=1 ./nl_dump "${COMMON[@]}" --ngl 99 --label vk1      -o "$OUT/vk1.bin"
run env GGML_VK_VISIBLE_DEVICES=1 ./nl_dump "${COMMON[@]}" --ngl 99 --label vk1b     -o "$OUT/vk1_again.bin"
run env GGML_VK_VISIBLE_DEVICES=0 ./nl_dump "${COMMON[@]}" --ngl 99 --label vk0_rep  -o "$OUT/vk0_replay.bin" --replay "$OUT/vk1.bin"
run                               ./nl_dump "${COMMON[@]}" --ngl 0 -t 12 --label cpu_rep -o "$OUT/cpu_replay.bin" --replay "$OUT/vk1.bin"
run env GGML_VK_VISIBLE_DEVICES=0 ./nl_dump "${COMMON[@]}" --ngl 99 --label vk0_free -o "$OUT/vk0_free.bin"
run env GGML_VK_VISIBLE_DEVICES=1 ./nl_dump "${COMMON[@]}" --ngl 99 --label liar     -o "$OUT/liar.bin" --tamper 10:0.01
run                               ./nl_dump "${COMMON[@]}" --ngl 0 -t 12 --label cpu_audit -o "$OUT/liar_audit.bin" --replay "$OUT/liar.bin"

cmp() { echo; echo "================ $1"; ./nl_cmp "$2" "$3" 128 | tee "$OUT/$4.txt"; }
{
cmp "A. same GPU twice (vk1 vs vk1)"                 "$OUT/vk1.bin"  "$OUT/vk1_again.bin"   cmp_run_to_run
cmp "B. auditor replay GPU->GPU (vk1 -> vk0)"        "$OUT/vk1.bin"  "$OUT/vk0_replay.bin"  cmp_vk1_vk0_replay
cmp "C. auditor replay GPU->CPU (vk1 -> cpu)"        "$OUT/vk1.bin"  "$OUT/cpu_replay.bin"  cmp_vk1_cpu_replay
cmp "D. independent free-runs (vk1 vs vk0)"          "$OUT/vk1.bin"  "$OUT/vk0_free.bin"    cmp_free
cmp "E. NEGATIVE CONTROL: lying sender, CPU auditor" "$OUT/liar.bin" "$OUT/liar_audit.bin"  cmp_tamper
} | tee "$OUT/summary.txt"
echo; echo "all reports in $OUT/"
