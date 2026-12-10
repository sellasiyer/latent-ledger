#!/usr/bin/env bash
# m8_sweep.sh: Milestone 8 on your machine. Per-layer KV calibration, and a larger model.
#
#   A  calibration: 50 honest messages (Vulkan1) audited on the CPU -> nl_calib -> honest.cal
#   B  held-out honest set (20 messages) audited with --calib -> false alarms
#   C  single-layer KV liars: layers 0, 5, 15, 27 x eps 0.05%, 0.08%, 0.15%, 0.3%, 10 messages each,
#      audited on the CPU with the whole-payload rule only vs with --calib -> detection table
#   D  (optional, if a second model is given) the larger model: same-backend exact, cross-backend
#      tolerant, a small liar, and the split task (single / text / kvlat 200)
#
# usage: ./m8_sweep.sh [model.gguf] [larger-model.gguf]
#   e.g. ./m8_sweep.sh ~/src/llama.cpp/models/q15-f16.gguf ~/src/llama.cpp/models/q3-q8_0.gguf
#   (Qwen2.5-3B in F16 is ~6.2 GB and does not fit one 6 GB D700; use Q8_0.)
# time: A-C about 40-50 minutes; D about 30 more.
set -uo pipefail
MODEL=${1:-$HOME/src/llama.cpp/models/q15-f16.gguf}
MODEL2=${2:-}
DATA=data/gsm8k_test.jsonl
OUT=m8_$(date +%Y%m%d_%H%M)
NCAL=50; NHOLD=20; NL=10; STEPS=40
LAYERS="0 5 15 27"; EPS="0.0005 0.0008 0.0015 0.003"
for b in ./nl_keygen ./nl_send ./nl_audit ./nl_calib ./neuralese; do
  [ -x "$b" ] || { echo "error: $b not built. Run 'make'." >&2; exit 1; }
done
[ -f "$MODEL" ] || { echo "error: model not found: $MODEL" >&2; exit 1; }
[ -f "$DATA" ]  || { echo "error: $DATA missing. Run 'make data'." >&2; exit 1; }
mkdir -p "$OUT"; cd "$OUT"
B=..; LOG=run.log
say()  { printf '\n==== %s\n' "$*"; }
step() { echo "[$(date +%H:%M:%S)] $*"; }
send() { local m=$1; shift; GGML_VK_VISIBLE_DEVICES=1 $B/nl_send -m "$m" -d "../$DATA" --steps $STEPS --a-style facts --ngl 99 -t 8 --key agent.key "$@" 2>>$LOG || { echo "send failed"; tail $LOG; exit 1; }; }
cpu_audit() { local m=$1; shift; $B/nl_audit -m "$m" --ngl 0 -t 12 "$@" 2>>$LOG; }
$B/nl_keygen agent.key >/dev/null

say "A. calibration from $NCAL honest messages (sender Vulkan1, auditor CPU)"
step "sending"; send "$MODEL" -n $NCAL --ledger cal.ledger --inputs cal.inputs
step "auditing on the CPU"; cpu_audit "$MODEL" --ledger cal.ledger --inputs cal.inputs --report cal.csv | tail -1
$B/nl_calib -o honest.cal cal.csv

say "B. held-out honest set ($NHOLD messages, problems $NCAL..), with --calib"
send "$MODEL" -n $NHOLD --offset $NCAL --ledger hold.ledger --inputs hold.inputs
cpu_audit "$MODEL" --ledger hold.ledger --inputs hold.inputs --calib honest.cal | tail -1

say "C. single-layer KV liars ($NL messages each), CPU auditor"
printf '%-7s %-7s  %-28s  %-28s\n' layer eps "whole-payload rule only" "per-layer calibration" | tee table.txt
for L in $LAYERS; do for E in $EPS; do
  send "$MODEL" -n $NL --offset 100 --ledger l${L}_$E.ledger --inputs l${L}_$E.inputs --tamper-payload-eps $E --tamper-layer $L
  g=$(cpu_audit "$MODEL" --ledger l${L}_$E.ledger --inputs l${L}_$E.inputs | awk '/messages/{for(i=1;i<=NF;i++) if($i=="FAIL" && $(i+1)=="->") print $(i-1)}')
  c=$(cpu_audit "$MODEL" --ledger l${L}_$E.ledger --inputs l${L}_$E.inputs --calib honest.cal | awk '/messages/{for(i=1;i<=NF;i++) if($i=="FAIL" && $(i+1)=="->") print $(i-1)}')
  printf '%-7s %-7s  %-28s  %-28s\n' "$L" "$E" "${g:-0}/$NL caught" "${c:-0}/$NL caught" | tee -a table.txt
done; done

if [ -n "$MODEL2" ] && [ -f "$MODEL2" ]; then
  say "D. larger model: $(basename "$MODEL2")"
  send "$MODEL2" -n 10 --ledger big.ledger --inputs big.inputs
  grep "^backend" $LOG | tail -1
  GGML_VK_VISIBLE_DEVICES=0 $B/nl_audit -m "$MODEL2" --ngl 99 -t 8 --ledger big.ledger --inputs big.inputs 2>>$LOG | tail -1
  cpu_audit "$MODEL2" --ledger big.ledger --inputs big.inputs --report big_cpu.csv | tail -1
  $B/nl_calib -o big.cal big_cpu.csv | sed -n '2p'
  send "$MODEL2" -n 10 --ledger bigliar.ledger --inputs bigliar.inputs --tamper 30:0.002
  echo "  small liar, CPU:     $(cpu_audit "$MODEL2" --ledger bigliar.ledger --inputs bigliar.inputs | tail -1)"
  echo "  small liar, Vulkan0: $(GGML_VK_VISIBLE_DEVICES=0 $B/nl_audit -m "$MODEL2" --ngl 99 -t 8 --ledger bigliar.ledger --inputs bigliar.inputs 2>>$LOG | tail -1)"
  step "split task, 30 problems (single, text, kvlat 200)"
  GGML_VK_VISIBLE_DEVICES=1 $B/neuralese -m "$MODEL2" -d "../$DATA" -n 30 --split --modes single,text,kvlat --latent-steps 200 --csv big_split.csv 2>>$LOG | tail -8
else
  say "D. skipped (no larger model given)"
fi

echo; echo "M8 done. table.txt has the detection table; honest.cal the calibration; artifacts in $OUT/"
