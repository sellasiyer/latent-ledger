#!/usr/bin/env bash
# m5_test.sh: Milestone 5 on your machine. Zero-copy shared-memory transport between agent processes.
#
#   1  transport benchmark (no model): ring vs ledger file (tmpfs and disk) vs pipe, 3.26 MB messages
#   2  live run, four processes on one ring:
#        sender  (Agent A, Vulkan1)  builds each message in the ring and signs it there
#        archiver (reliable)         verifies in place, appends to a ledger
#        Agent B (reliable, Vulkan0) verifies in place, imports the KV from the ring, answers (split task)
#        observer (best-effort, slow) verifies what it can; may be lapped, never slows the sender
#      expected: every message verified by the reliable readers, B's accuracy in line with the
#      in-process kvlat result for the same settings, archived ledger passes transport + audit
#   3  a liar through the ring: readers accept the valid signatures, the audit catches it
#
# usage: ./m5_test.sh [model.gguf] [problems] [steps] [a-style]
# default: 30 problems, 200 steps, plan (compare with the report's kvlat-200 row: 16/30)
set -uo pipefail
MODEL=${1:-$HOME/src/llama.cpp/models/q15-f16.gguf}
N=${2:-30}
STEPS=${3:-200}
STYLE=${4:-plan}
DATA=data/gsm8k_test.jsonl
OUT=m5_$(date +%Y%m%d_%H%M)
for b in ./nl_keygen ./nl_send ./nl_recv ./nl_verify ./nl_audit ./nl_ringbench; do
  [ -x "$b" ] || { echo "error: $b not built. Run 'make'." >&2; exit 1; }
done
[ -f "$MODEL" ] || { echo "error: model not found: $MODEL" >&2; exit 1; }
[ -f "$DATA" ]  || { echo "error: $DATA missing. Run 'make data'." >&2; exit 1; }
mkdir -p "$OUT"; cd "$OUT"
B=..; LOG=run.log
say() { printf '\n==== %s\n' "$*"; }
UNEXP=0
expect() { if { [ "$1" = OK ] && [ "$2" -eq 0 ]; } || { [ "$1" = FAIL ] && [ "$2" -ne 0 ]; }; then echo "  -> as expected ($3)"; else echo "  -> UNEXPECTED ($3)"; UNEXP=$((UNEXP+1)); fi; }

# ring location: hugepages if mounted with free pages, else /dev/shm
RDIR=/dev/shm
if mountpoint -q /dev/hugepages 2>/dev/null && [ "$(awk '/HugePages_Free/{print $2}' /proc/meminfo)" -ge 140 ] 2>/dev/null && [ -w /dev/hugepages ]; then RDIR=/dev/hugepages; fi
RING=$RDIR/nl-m5-$$
trap 'rm -f "$RING"' EXIT
echo "ring at $RING"

say "1. transport benchmark (no model)"
$B/nl_ringbench -n 200 --file-dir /dev/shm --ring "$RDIR/nlbench-$$" | tee bench_tmpfs.txt
$B/nl_ringbench -n 200 --file-dir "$PWD" --ring "$RDIR/nlbench-$$" | grep file | sed 's/(ledger file, tail-read)/(ledger file on disk)    /' | tee bench_disk.txt
$B/nl_ringbench -n 200 --no-verify --ring "$RDIR/nlbench-$$" | tee bench_noverify.txt

say "2. live: sender + archiver + Agent B + slow observer on one ring ($N problems, $STEPS steps, $STYLE)"
$B/nl_keygen agent.key >/dev/null
$B/nl_recv --shm "$RING" --ledger archive.ledger --expect-key agent.key > archiver.log 2>&1 & P1=$!
GGML_VK_VISIBLE_DEVICES=0 $B/nl_recv --shm "$RING" --agent -m "$MODEL" -d "../$DATA" --split --ngl 99 > agentB.log 2>&1 & P2=$!
$B/nl_recv --shm "$RING" --best-effort --slow-ms 30000 > observer.log 2>&1 & P3=$!
GGML_VK_VISIBLE_DEVICES=1 $B/nl_send -m "$MODEL" -d "../$DATA" -n "$N" --steps "$STEPS" --a-style "$STYLE" --ngl 99 \
    --key agent.key --inputs ring.inputs --shm "$RING" --ring-depth 16 --ring-mb 256 --wait-readers 2 2>>$LOG \
    || { echo "sender failed"; tail $LOG; exit 1; }
wait $P1; r1=$?; wait $P2; r2=$?; wait $P3
grep -E "ring |reader|stalled" $LOG | tail -3
echo "-- archiver:";  tail -2 archiver.log;  expect OK $r1 "archiver verified every message"
echo "-- Agent B:";   tail -3 agentB.log;    expect OK $r2 "Agent B verified and consumed every message"
echo "-- observer:";  tail -2 observer.log | head -1
grep -qE "^ring: lapped|DISCARDED:" observer.log && echo "  (the slow observer was lapped; the sender did not wait for it)"

say "2b. the archived ledger"
$B/nl_verify archive.ledger --expect-key agent.key | tail -1; expect OK ${PIPESTATUS[0]} "archived ledger, transport"
GGML_VK_VISIBLE_DEVICES=0 $B/nl_audit -m "$MODEL" --ledger archive.ledger --inputs ring.inputs --ngl 99 2>>$LOG | tail -1; expect OK ${PIPESTATUS[0]} "archived ledger, audit (Vulkan0)"

say "3. a liar through the ring (10 of 40 steps at 0.2%, valid signature)"
rm -f "$RING"
$B/nl_recv --shm "$RING" --ledger liar.ledger > liar_recv.log 2>&1 & P1=$!
GGML_VK_VISIBLE_DEVICES=1 $B/nl_send -m "$MODEL" -d "../$DATA" -n 5 --steps 40 --a-style "$STYLE" --ngl 99 \
    --key agent.key --inputs liar.inputs --shm "$RING" --wait-readers 1 --tamper 30:0.002 2>>$LOG
wait $P1; echo "-- reader:"; tail -2 liar_recv.log | head -1
GGML_VK_VISIBLE_DEVICES=0 $B/nl_audit -m "$MODEL" --ledger liar.ledger --inputs liar.inputs --ngl 99 2>>$LOG | sed -n '1p;$p'; expect FAIL ${PIPESTATUS[0]} "liar caught by the audit of the archived ledger"

printf '\n==== %s\n' "$([ $UNEXP -eq 0 ] && echo "M5: ALL CHECKS AS EXPECTED" || echo "M5: $UNEXP UNEXPECTED RESULT(S), see above")"
echo "artifacts and logs in $OUT/"
