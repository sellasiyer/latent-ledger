#!/usr/bin/env bash
# m2_test.sh: Milestone 2 on your machine. Signed latent messages, transport checks, replay audits.
#
#  honest sender on Vulkan1, then:
#   1  transport verify                         -> OK
#   2  audit on Vulkan0 (same backend)          -> PASS exact tier
#   3  audit on CPU (different backend)         -> PASS tolerant tier
#   4  one byte flipped in transit              -> transport FAIL
#   5  one message dropped / one replayed       -> chain FAIL
#   6  wrong identity expected                  -> transport FAIL
#   7  auditor handed doctored inputs           -> audit FAIL inputs
#   8  liar: tampered emission, VALID signature -> transport OK, audit FAIL emission
#   9  liar: poisoned KV, VALID signature       -> transport OK, audit FAIL payload (on GPU and on CPU)
#
# usage: ./m2_test.sh [model.gguf] [problems] [steps]
set -uo pipefail
MODEL=${1:-$HOME/src/llama.cpp/models/q15-f16.gguf}
N=${2:-5}
STEPS=${3:-40}
DATA=data/gsm8k_test.jsonl
OUT=m2_$(date +%Y%m%d_%H%M)
for b in ./nl_keygen ./nl_send ./nl_verify ./nl_audit; do
  [ -x "$b" ] || { echo "error: $b not built. Run 'make'." >&2; exit 1; }
done
[ -f "$MODEL" ] || { echo "error: model not found: $MODEL" >&2; exit 1; }
[ -f "$DATA" ]  || { echo "error: $DATA missing. Run 'make data'." >&2; exit 1; }
mkdir -p "$OUT"; cd "$OUT"
B=..; LOG=run.log
SEND=(-m "$MODEL" -d "../$DATA" -n "$N" --steps "$STEPS" --a-style facts --ngl 99)
say() { printf '\n==== %s\n' "$*"; }
expect() {  # expect <OK|FAIL> <exit code> <label>
  if { [ "$1" = OK ] && [ "$2" -eq 0 ]; } || { [ "$1" = FAIL ] && [ "$2" -ne 0 ]; }; then echo "  -> as expected ($3)"; else echo "  -> UNEXPECTED ($3)"; UNEXP=$((UNEXP+1)); fi
}
UNEXP=0

$B/nl_keygen agentA.key; $B/nl_keygen agentB.key >/dev/null
echo "sending (Vulkan1)..."
GGML_VK_VISIBLE_DEVICES=1 $B/nl_send "${SEND[@]}" --key agentA.key --ledger honest.ledger --inputs honest.inputs 2>>$LOG || { tail $LOG; exit 1; }
grep -E "seq|model id" $LOG | head -3

say "1. transport verify";            $B/nl_verify honest.ledger --expect-key agentA.key | tail -1; expect OK $? "honest ledger"
say "2. audit on Vulkan0 (same backend)"; GGML_VK_VISIBLE_DEVICES=0 $B/nl_audit -m "$MODEL" --ledger honest.ledger --inputs honest.inputs --ngl 99 2>>$LOG | tail -1; expect OK $? "honest, GPU auditor"
say "3. audit on CPU (cross-backend)"; $B/nl_audit -m "$MODEL" --ledger honest.ledger --inputs honest.inputs --ngl 0 -t 12 2>>$LOG; expect OK $? "honest, CPU auditor"

say "4. one byte flipped in transit"
cp honest.ledger flip.ledger; SZ=$(stat -c %s flip.ledger)
printf '\xff' | dd of=flip.ledger bs=1 seek=$((SZ/3)) conv=notrunc 2>/dev/null
$B/nl_verify flip.ledger | grep -m1 FAIL; $B/nl_verify flip.ledger >/dev/null; expect FAIL $? "tampered in transit"

say "5. dropped and replayed messages"
python3 - <<'PY'
import struct
d=open('honest.ledger','rb').read(); r=[]; i=0
while i<len(d):
    L=struct.unpack('<Q',d[i:i+8])[0]; r.append(d[i:i+8+L]); i+=8+L
open('drop.ledger','wb').write(b''.join([r[0]]+r[2:]))
open('replay.ledger','wb').write(b''.join([r[0],r[1],r[1]]+r[2:]))
PY
$B/nl_verify drop.ledger | grep -m1 FAIL;   $B/nl_verify drop.ledger >/dev/null;   expect FAIL $? "dropped message"
$B/nl_verify replay.ledger | grep -m1 FAIL; $B/nl_verify replay.ledger >/dev/null; expect FAIL $? "replayed message"

say "6. wrong identity expected";      $B/nl_verify honest.ledger --expect-key agentB.key | tail -1; $B/nl_verify honest.ledger --expect-key agentB.key >/dev/null; expect FAIL $? "impersonation check"

say "7. auditor handed doctored inputs"
cp honest.inputs bad.inputs; printf '\x01' | dd of=bad.inputs bs=1 seek=60 conv=notrunc 2>/dev/null
GGML_VK_VISIBLE_DEVICES=0 $B/nl_audit -m "$MODEL" --ledger honest.ledger --inputs bad.inputs --ngl 99 2>>$LOG | head -1; expect FAIL $? "inputs commitment"

say "8. LIAR: tampered emission (1% from step 10), valid key and signature"
GGML_VK_VISIBLE_DEVICES=1 $B/nl_send "${SEND[@]}" --key agentA.key --ledger liar.ledger --inputs liar.inputs --tamper 10:0.01 2>>$LOG
$B/nl_verify liar.ledger | tail -1
GGML_VK_VISIBLE_DEVICES=0 $B/nl_audit -m "$MODEL" --ledger liar.ledger --inputs liar.inputs --ngl 99 2>>$LOG | sed -n '1p;$p'; expect FAIL $? "emission liar, GPU auditor"
$B/nl_audit -m "$MODEL" --ledger liar.ledger --inputs liar.inputs --ngl 0 -t 12 2>>$LOG | sed -n '1p;$p'; expect FAIL $? "emission liar, CPU auditor"

say "9. LIAR: poisoned KV payload, honest transcript, valid key and signature"
GGML_VK_VISIBLE_DEVICES=1 $B/nl_send "${SEND[@]}" --key agentA.key --ledger kvliar.ledger --inputs kvliar.inputs --tamper-payload 2>>$LOG
$B/nl_verify kvliar.ledger | tail -1
GGML_VK_VISIBLE_DEVICES=0 $B/nl_audit -m "$MODEL" --ledger kvliar.ledger --inputs kvliar.inputs --ngl 99 2>>$LOG | sed -n '1p;$p'; expect FAIL $? "payload liar, GPU auditor"
$B/nl_audit -m "$MODEL" --ledger kvliar.ledger --inputs kvliar.inputs --ngl 0 -t 12 2>>$LOG | sed -n '1p;$p'; expect FAIL $? "payload liar, CPU auditor"

printf '\n==== %s\n' "$([ $UNEXP -eq 0 ] && echo "ALL 14 CHECKS AS EXPECTED" || echo "$UNEXP UNEXPECTED RESULT(S), see above")"
echo "artifacts and run.log in $OUT/"
