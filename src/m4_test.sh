#!/usr/bin/env bash
# m4_test.sh: Milestone 4 on your machine. Wire format v3: backend identity + canonical KV (NLKV).
#
#  sender on Vulkan1, auditors on Vulkan0 (same backend as the sender) and on the CPU:
#   1  honest ledger: transport                               -> OK, v3, backend shown
#   2  honest, Vulkan0, --tier auto                           -> recognised as the same backend, PASS exact
#   3  honest, CPU, --tier auto                               -> different backend, PASS (tolerant rules)
#   4  calibration: honest per-layer KV drift on the CPU       -> suggested --kv-layer-tol
#   5  small liar, last 10 of 40 steps, 0.2%                    -> CPU tolerant tier PASSES it (the known gap)
#                                                                 Vulkan0 auto FAILS it (strict exact tier)
#   6  one-step liar, last step at 0.3%                        -> Vulkan0 auto FAILS it
#   7  single-layer KV liar (layer 5, eps 0.08%)               -> Vulkan0 auto FAILS it; CPU: per-layer report,
#                                                                 caught with the calibrated --kv-layer-tol?
#
# usage: ./m4_test.sh [model.gguf] [problems] [steps]
set -uo pipefail
MODEL=${1:-$HOME/src/llama.cpp/models/q15-f16.gguf}
N=${2:-10}
STEPS=${3:-40}
DATA=data/gsm8k_test.jsonl
OUT=m4_$(date +%Y%m%d_%H%M)
for b in ./nl_keygen ./nl_send ./nl_verify ./nl_audit; do
  [ -x "$b" ] || { echo "error: $b not built. Run 'make'." >&2; exit 1; }
done
[ -f "$MODEL" ] || { echo "error: model not found: $MODEL" >&2; exit 1; }
[ -f "$DATA" ]  || { echo "error: $DATA missing. Run 'make data'." >&2; exit 1; }
mkdir -p "$OUT"; cd "$OUT"
B=..; LOG=run.log
SEND=(-m "$MODEL" -d "../$DATA" -n "$N" --steps "$STEPS" --a-style facts --ngl 99 -t 8)
GPU0=(env GGML_VK_VISIBLE_DEVICES=0 $B/nl_audit -m "$MODEL" --ngl 99 -t 8)
CPU=($B/nl_audit -m "$MODEL" --ngl 0 -t 12)
say() { printf '\n==== %s\n' "$*"; }
UNEXP=0
expect() {  # expect <OK|FAIL> <exit code> <label>
  if { [ "$1" = OK ] && [ "$2" -eq 0 ]; } || { [ "$1" = FAIL ] && [ "$2" -ne 0 ]; }; then echo "  -> as expected ($3)"; else echo "  -> UNEXPECTED ($3)"; UNEXP=$((UNEXP+1)); fi
}
send() { GGML_VK_VISIBLE_DEVICES=1 $B/nl_send "${SEND[@]}" --key agent.key "$@" 2>>$LOG || { echo "send failed"; tail $LOG; exit 1; }; }

$B/nl_keygen agent.key >/dev/null
echo "sending $N honest messages (Vulkan1)..."
send --ledger honest.ledger --inputs honest.inputs
grep -m1 "^backend" $LOG

say "1. transport (wire format v3)"
$B/nl_verify honest.ledger --expect-key agent.key | sed -n '1p;$p'; expect OK ${PIPESTATUS[0]} "honest ledger"

say "2. honest, audit on Vulkan0, tier auto"
"${GPU0[@]}" --ledger honest.ledger --inputs honest.inputs 2>>$LOG | tee a2.txt | sed -n '1p;$p'; rc=${PIPESTATUS[0]}
expect OK $rc "honest, same-backend auditor"
grep -q "($N from this auditor's backend)" a2.txt && echo "  -> backend identity matched across the two D700s" || { echo "  -> UNEXPECTED: Vulkan0 not recognised as the sender's backend"; UNEXP=$((UNEXP+1)); }

say "3. honest, audit on CPU, tier auto"
"${CPU[@]}" --ledger honest.ledger --inputs honest.inputs --report honest_cpu.csv 2>>$LOG | sed -n '1p;$p'; expect OK ${PIPESTATUS[0]} "honest, cross-backend auditor"

say "4. calibration: honest per-layer KV drift, CPU auditor"
LTOL=$(awk -F, '$1=="lk"||$1=="lv"{ if($5>m) m=$5 } END { t=(m>0? m*3 : 1e-4); printf "%.1e", t }' honest_cpu.csv)
awk -F, '$1=="lk"||$1=="lv"{ if($5>m){m=$5; w=$1" layer "$3} } $1=="p"{ if($5>g) g=$5 } END { printf "  honest worst layer error %.2e (%s), worst global %.2e  ->  --kv-layer-tol %s (3x margin)\n", m, w, g, "'"$LTOL"'" }' honest_cpu.csv

say "5. small liar: last quarter of the steps at 0.2% (under every tolerant threshold)"
send --ledger small.ledger --inputs small.inputs --tamper $((STEPS*3/4)):0.002
$B/nl_verify small.ledger | tail -1
"${CPU[@]}" --ledger small.ledger --inputs small.inputs 2>>$LOG | sed -n '1p;$p'; rc=${PIPESTATUS[0]}
[ $rc -eq 0 ] && echo "  -> passes the tolerant tier, as the report predicts (the gap)" || echo "  -> caught even cross-backend (better than predicted)"
"${GPU0[@]}" --ledger small.ledger --inputs small.inputs 2>>$LOG | sed -n '1p;$p'; expect FAIL ${PIPESTATUS[0]} "small liar, same-backend strict tier"

say "6. one-step liar: last step at 0.3%"
send --ledger one.ledger --inputs one.inputs --tamper $((STEPS-1)):0.003
"${GPU0[@]}" --ledger one.ledger --inputs one.inputs 2>>$LOG | sed -n '1p;$p'; expect FAIL ${PIPESTATUS[0]} "one-step liar, same-backend strict tier"

say "7. single-layer KV liar: layer 5, eps 0.08%"
send --ledger layer.ledger --inputs layer.inputs --tamper-payload-eps 0.0008 --tamper-layer 5
"${GPU0[@]}" --ledger layer.ledger --inputs layer.inputs 2>>$LOG | sed -n '1p;$p'; expect FAIL ${PIPESTATUS[0]} "layer liar, same-backend strict tier"
"${CPU[@]}" --ledger layer.ledger --inputs layer.inputs 2>>$LOG | sed -n '1p;$p'; rc=${PIPESTATUS[0]}
[ $rc -eq 0 ] && echo "  -> global KV rule alone misses it" || echo "  -> global KV rule catches it"
"${CPU[@]}" --ledger layer.ledger --inputs layer.inputs --kv-layer-tol "$LTOL" 2>>$LOG | sed -n '1p;$p'; rc=${PIPESTATUS[0]}
[ $rc -ne 0 ] && echo "  -> caught with the calibrated per-layer threshold" || echo "  -> not caught at --kv-layer-tol $LTOL (honest drift too close)"

printf '\n==== %s\n' "$([ $UNEXP -eq 0 ] && echo "M4: ALL CHECKS AS EXPECTED" || echo "M4: $UNEXP UNEXPECTED RESULT(S), see above")"
echo "artifacts and run.log in $OUT/"
