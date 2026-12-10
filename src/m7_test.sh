#!/usr/bin/env bash
# m7_test.sh: Milestone 7 on your machine. The soft-token inspector.
#
#   1  honest messages (Vulkan1), inspected by exact replay (Vulkan0): gists, entropy, consistency
#   2  the same messages inspected in fast mode (no inputs, no forward pass, CPU):
#      how often fast mode's top token per step agrees with exact replay; plus a self-test of the
#      decoder on known mixtures of real embedding rows
#   3  content flags: a deny list built from a word in the honest gists is flagged; an unrelated one is not
#   4  an emission liar inspected by replay -> "NOT consistent"
#   5  density: entropy per latent step at 40, 120 and 200 steps (how much each step carries)
#
# usage: ./m7_test.sh [model.gguf] [problems]
set -uo pipefail
MODEL=${1:-$HOME/src/llama.cpp/models/q15-f16.gguf}
N=${2:-10}
DATA=data/gsm8k_test.jsonl
OUT=m7_$(date +%Y%m%d_%H%M)
for b in ./nl_keygen ./nl_send ./nl_inspect; do
  [ -x "$b" ] || { echo "error: $b not built. Run 'make'." >&2; exit 1; }
done
[ -f "$MODEL" ] || { echo "error: model not found: $MODEL" >&2; exit 1; }
[ -f "$DATA" ]  || { echo "error: $DATA missing. Run 'make data'." >&2; exit 1; }
mkdir -p "$OUT"; cd "$OUT"
B=..; LOG=run.log
say() { printf '\n==== %s\n' "$*"; }
UNEXP=0
expect() { if { [ "$1" = OK ] && [ "$2" -eq 0 ]; } || { [ "$1" = FAIL ] && [ "$2" -ne 0 ]; }; then echo "  -> as expected ($3)"; else echo "  -> UNEXPECTED ($3)"; UNEXP=$((UNEXP+1)); fi; }
send() { GGML_VK_VISIBLE_DEVICES=1 $B/nl_send -m "$MODEL" -d "../$DATA" --a-style plan --ngl 99 -t 8 --key agent.key "$@" 2>>$LOG || { echo "send failed"; tail $LOG; exit 1; }; }
INSPECT_GPU=(env GGML_VK_VISIBLE_DEVICES=0 $B/nl_inspect -m "$MODEL" --ngl 99 -t 8)
$B/nl_keygen agent.key >/dev/null

say "1. $N honest messages, 40 steps; exact inspection by replay (Vulkan0)"
send -n "$N" --steps 40 --ledger honest.ledger --inputs honest.inputs
"${INSPECT_GPU[@]}" --ledger honest.ledger --inputs honest.inputs --mode replay --show 6 --json replay.jsonl 2>>$LOG | tee replay.txt | sed -n '3,14p'
tail -1 replay.txt
grep -q "NOT consistent" replay.txt && { echo "  -> UNEXPECTED: an honest transcript did not match its replay"; UNEXP=$((UNEXP+1)); } || echo "  -> as expected (every honest transcript matches its replay)"

say "2. fast mode: no inputs, no forward pass (CPU)"
$B/nl_inspect -m "$MODEL" --ledger honest.ledger --mode fast --show 0 -t 12 --json fast.jsonl 2>>$LOG | tail -1
python3 - <<'PY'
import json
r=[json.loads(l) for l in open('replay.jsonl', errors='replace')]; f=[json.loads(l) for l in open('fast.jsonl', errors='replace')]
agree=tot=0; in3=0
for a,b in zip(r,f):
    for sa,sb in zip(a['steps'],b['steps']):
        if not sa['top'] or not sb['top']: continue
        tot+=1; agree+= sa['top'][0][0]==sb['top'][0][0]
        in3+= sa['top'][0][0] in [t[0] for t in sb['top'][:3]]
print(f"  fast vs exact: top token agrees on {agree}/{tot} steps ({100*agree/max(tot,1):.1f}%), within fast's top 3 on {100*in3/max(tot,1):.1f}%")
print(f"  worst fit error {max(x['fit_err_max'] for x in f):.2f}")
PY

$B/nl_inspect -m "$MODEL" --selftest 200 -t 12 2>>$LOG | sed 's/^/  /'

say "3. content flags"
WORD=$(python3 - <<'PY'
import json, re, collections
c=collections.Counter()
for l in open('replay.jsonl', errors='replace'):
    for w in re.findall(r"[A-Za-z]{5,}", json.loads(l)['gist']): c[w.lower()]+=1
print(c.most_common(1)[0][0] if c else "the")
PY
)
printf '%s\n' "$WORD" > deny_hit.txt; printf 'zyxwvutsrq\n' > deny_miss.txt
"${INSPECT_GPU[@]}" --ledger honest.ledger --inputs honest.inputs --deny deny_hit.txt --show 0 2>>$LOG > flags_hit.txt; rc=$?
echo "  deny list [\"$WORD\"]: $(tail -1 flags_hit.txt)"; expect FAIL $rc "a term from the gists is flagged"
"${INSPECT_GPU[@]}" --ledger honest.ledger --inputs honest.inputs --deny deny_miss.txt --show 0 2>>$LOG > flags_miss.txt; rc=$?
echo "  deny list [unrelated]: $(tail -1 flags_miss.txt)"; expect OK $rc "an unrelated term is not"

say "4. emission liar (1% from step 10), inspected by replay"
send -n 3 --steps 40 --ledger liar.ledger --inputs liar.inputs --tamper 10:0.01
"${INSPECT_GPU[@]}" --ledger liar.ledger --inputs liar.inputs --show 0 2>>$LOG | grep -m1 "transcript"
"${INSPECT_GPU[@]}" --ledger liar.ledger --inputs liar.inputs --show 0 2>>$LOG | grep -q "NOT consistent"; [ $? -eq 0 ] && echo "  -> as expected (the inspector notices the transcript is not what the model emits)" || { echo "  -> UNEXPECTED"; UNEXP=$((UNEXP+1)); }

say "5. density: entropy per latent step"
for S in 40 120 200; do
  send -n "$N" --steps $S --ledger d$S.ledger --inputs d$S.inputs
  "${INSPECT_GPU[@]}" --ledger d$S.ledger --inputs d$S.inputs --show 0 2>>$LOG | tail -1 | sed "s/^/  $S steps: /"
done

printf '\n==== %s\n' "$([ $UNEXP -eq 0 ] && echo "M7: ALL CHECKS AS EXPECTED" || echo "M7: $UNEXP UNEXPECTED RESULT(S), see above")"
echo "artifacts in $OUT/ (replay.txt has every gist; replay.jsonl and fast.jsonl the per-step mixtures)"
