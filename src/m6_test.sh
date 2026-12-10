#!/usr/bin/env bash
# m6_test.sh: Milestone 6 on your machine. Batched agents: B problems' latent steps per forward pass.
#
#   1  throughput: unbatched vs --batch 4, 8, 16 (same problems, Vulkan1)
#   2  the batch-8 ledger audited on Vulkan0 in its committed composition  -> PASS exact (same backend, batched)
#   3  batch invariance (informational): the same ledger replayed with rows reversed, and each message
#      alone in a pass of copies of itself; plus: are batched messages identical to unbatched ones?
#   4  the batch-8 ledger audited on the CPU                                -> PASS (tolerant rules)
#   5  a batched liar (10 of 40 steps at 0.2%)                              -> Vulkan0 FAIL exact
#   6  split task over the ring with a batched sender (30 problems, 200 steps): Agent B accuracy
#
# usage: ./m6_test.sh [model.gguf] [problems] [steps]
set -uo pipefail
MODEL=${1:-$HOME/src/llama.cpp/models/q15-f16.gguf}
N=${2:-32}
STEPS=${3:-40}
DATA=data/gsm8k_test.jsonl
OUT=m6_$(date +%Y%m%d_%H%M)
for b in ./nl_keygen ./nl_send ./nl_verify ./nl_audit ./nl_recv; do
  [ -x "$b" ] || { echo "error: $b not built. Run 'make'." >&2; exit 1; }
done
[ -f "$MODEL" ] || { echo "error: model not found: $MODEL" >&2; exit 1; }
[ -f "$DATA" ]  || { echo "error: $DATA missing. Run 'make data'." >&2; exit 1; }
mkdir -p "$OUT"; cd "$OUT"
B=..; LOG=run.log
say() { printf '\n==== %s\n' "$*"; }
UNEXP=0
expect() { if { [ "$1" = OK ] && [ "$2" -eq 0 ]; } || { [ "$1" = FAIL ] && [ "$2" -ne 0 ]; }; then echo "  -> as expected ($3)"; else echo "  -> UNEXPECTED ($3)"; UNEXP=$((UNEXP+1)); fi; }
SEND=(-m "$MODEL" -d "../$DATA" -n "$N" --steps "$STEPS" --a-style facts --ngl 99 -t 8)
send() { GGML_VK_VISIBLE_DEVICES=1 $B/nl_send "${SEND[@]}" --key agent.key "$@" 2>>$LOG || { echo "send failed"; tail $LOG; exit 1; }; }
GPU0=(env GGML_VK_VISIBLE_DEVICES=0 $B/nl_audit -m "$MODEL" --ngl 99 -t 8)
$B/nl_keygen agent.key >/dev/null

say "1. throughput, $N problems x $STEPS latent steps (Vulkan1)"
send --ledger b1.ledger --inputs b1.inputs;                         grep throughput $LOG | tail -1
for BS in 4 8 16; do
  send --ledger b$BS.ledger --inputs b$BS.inputs --batch $BS --seq-ctx 512; grep throughput $LOG | tail -1 | sed "s/(batched)/(batch $BS)/"
done

say "2. batch-8 ledger, audit on Vulkan0 in the committed composition"
$B/nl_verify b8.ledger | tail -1
"${GPU0[@]}" --ledger b8.ledger --inputs b8.inputs 2>>$LOG | sed -n '1p;$p'; expect OK ${PIPESTATUS[0]} "batched messages replay exactly on the same backend"

say "3. batch invariance (informational)"
for g in reverse alone; do
  "${GPU0[@]}" --ledger b8.ledger --inputs b8.inputs --regroup $g 2>>$LOG | grep -E "invariance"
done
python3 - <<'PY'
import struct
def recs(p):
    d=open(p,'rb').read(); r=[]; i=0
    while i<len(d):
        L=struct.unpack('<Q',d[i:i+8])[0]; r.append(d[i+8:i+8+L]); i+=8+L
    return r
def sections(m):
    n_embd, n_steps = struct.unpack_from('<II', m, 24) if False else (None, None)
    return m[512:]          # parents (none), transcript, payload
a, b = recs('b8.ledger'), recs('b1.ledger')
same = sum(sections(x) == sections(y) for x, y in zip(a, b))
print(f"  batched (x8) vs unbatched, same problems: transcript+payload identical for {same}/{len(a)} messages")
PY

say "4. batch-8 ledger, audit on the CPU"
$B/nl_audit -m "$MODEL" --ledger b8.ledger --inputs b8.inputs --ngl 0 -t 12 2>>$LOG | sed -n '1p;$p'; expect OK ${PIPESTATUS[0]} "batched messages, cross-backend"

say "5. batched liar: last quarter of the steps at 0.2%"
send --ledger liar.ledger --inputs liar.inputs --batch 8 --seq-ctx 512 --tamper $((STEPS*3/4)):0.002
"${GPU0[@]}" --ledger liar.ledger --inputs liar.inputs 2>>$LOG | sed -n '1p;$p'; expect FAIL ${PIPESTATUS[0]} "batched liar, same-backend strict tier"

say "6. split task over the ring, batched sender (30 problems, 200 steps, plan, batch 8)"
RING=/dev/shm/nl-m6-$$; rm -f "$RING"; trap 'rm -f "$RING"' EXIT
GGML_VK_VISIBLE_DEVICES=0 $B/nl_recv --shm "$RING" --agent -m "$MODEL" -d "../$DATA" --split --ngl 99 > agentB.log 2>&1 & P=$!
GGML_VK_VISIBLE_DEVICES=1 $B/nl_send -m "$MODEL" -d "../$DATA" -n 30 --steps 200 --a-style plan --ngl 99 -t 8 --batch 8 --seq-ctx 1024 \
    --key agent.key --inputs ring.inputs --shm "$RING" --ring-mb 256 --wait-readers 1 2>>$LOG || { echo "sender failed"; tail $LOG; }
wait $P; r=$?
grep throughput $LOG | tail -1; tail -3 agentB.log | grep -E "messages|Agent B"
expect OK $r "Agent B verified and consumed every batched message (compare accuracy with 16/30 unbatched)"

printf '\n==== %s\n' "$([ $UNEXP -eq 0 ] && echo "M6: ALL CHECKS AS EXPECTED" || echo "M6: $UNEXP UNEXPECTED RESULT(S), see above")"
echo "artifacts and run.log in $OUT/"
