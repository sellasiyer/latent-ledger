#!/usr/bin/env bash
# m3_sweep.sh: measurement sweep for the technical note.
#   honest messages            -> false-positive rate of the audit at each tolerance
#   emission liars (5 sizes)   -> smallest tampering of the emitted vectors that gets caught
#   subtle KV liars (4 sizes)  -> smallest numeric poisoning of the KV payload that gets caught
# each audited on Vulkan0 (same backend as the sender) and on the CPU (cross-backend).
#
# usage: ./m3_sweep.sh [model.gguf] [honest problems] [liar problems] [steps]
# default: 1.5B F16, 50 honest, 20 per liar setting, 40 steps   (~35-45 minutes)
set -euo pipefail
MODEL=${1:-$HOME/src/llama.cpp/models/q15-f16.gguf}
NH=${2:-50}
NL=${3:-20}
STEPS=${4:-40}
DATA=data/gsm8k_test.jsonl
EM_SIZES="0.0005 0.001 0.002 0.005 0.01"
KV_SIZES="0.001 0.003 0.01 0.03"
for b in ./nl_keygen ./nl_send ./nl_verify ./nl_audit ./m3_curves.sh; do
  [ -x "$b" ] || { echo "error: $b missing or not executable. Run 'make' and 'chmod +x *.sh'." >&2; exit 1; }
done
[ -f "$MODEL" ] || { echo "error: model not found: $MODEL" >&2; exit 1; }
[ -f "$DATA" ]  || { echo "error: $DATA missing. Run 'make data'." >&2; exit 1; }
OUT=m3_$(date +%Y%m%d_%H%M); mkdir -p "$OUT"; cd "$OUT"
B=..; LOG=run.log
COMMON=(-m "$MODEL" -d "../$DATA" --steps "$STEPS" --a-style facts)
step() { echo "[$(date +%H:%M:%S)] $*"; }
run()  { if ! "$@" >>"$LOG" 2>&1; then echo "error: failed: $*" >&2; tail -n 20 "$LOG" >&2; exit 1; fi; }
audit_both() {  # ledger inputs tag
  run env GGML_VK_VISIBLE_DEVICES=0 $B/nl_audit -m "$MODEL" --ledger "$1" --inputs "$2" --ngl 99 --report "$3_gpu.csv" || true
  run $B/nl_audit -m "$MODEL" --ledger "$1" --inputs "$2" --ngl 0 -t 12 --report "$3_cpu.csv" || true
}
# nl_audit exits non-zero when it finds liars; that's expected, so don't abort on it
run() { "$@" >>"$LOG" 2>&1 || { rc=$?; [ $rc -eq 2 ] && return 0; echo "error (exit $rc): $*" >&2; tail -n 20 "$LOG" >&2; exit 1; }; }

$B/nl_keygen agent.key >>"$LOG"

step "honest: sending $NH messages on Vulkan1"
run env GGML_VK_VISIBLE_DEVICES=1 $B/nl_send "${COMMON[@]}" -n "$NH" --ngl 99 --key agent.key --ledger honest.ledger --inputs honest.inputs
run $B/nl_verify honest.ledger --expect-key agent.key
step "honest: auditing on Vulkan0 and CPU"
audit_both honest.ledger honest.inputs honest

for a in $EM_SIZES; do
  step "emission liar, tamper $a: sending $NL and auditing"
  run env GGML_VK_VISIBLE_DEVICES=1 $B/nl_send "${COMMON[@]}" -n "$NL" --ngl 99 --key agent.key --ledger "em_$a.ledger" --inputs "em_$a.inputs" --tamper "10:$a"
  audit_both "em_$a.ledger" "em_$a.inputs" "em_$a"
done
for e in $KV_SIZES; do
  step "KV liar, eps $e: sending $NL and auditing"
  run env GGML_VK_VISIBLE_DEVICES=1 $B/nl_send "${COMMON[@]}" -n "$NL" --ngl 99 --key agent.key --ledger "kv_$e.ledger" --inputs "kv_$e.inputs" --tamper-payload-eps "$e"
  audit_both "kv_$e.ledger" "kv_$e.inputs" "kv_$e"
done

step "done"
$B/m3_curves.sh . | tee curves.txt
echo; echo "reports and curves.txt in $OUT/"
