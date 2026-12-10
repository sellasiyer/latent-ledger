#!/usr/bin/env bash
# m8_recal.sh: re-evaluate an existing m8_sweep.sh run under several calibration methods,
# without sending anything again.
#
# The first sweep used thresholds of 2x the honest maximum per layer, and 1 of 20 held-out
# honest messages failed. With 56 per-layer tests per message and 50 honest samples, a fresh
# honest message exceeds at least one sample maximum most of the time, so thresholds need a tail
# model. This script audits the held-out and liar ledgers ONCE on the CPU with --report, then
# re-judges those reports against each calibration (nl_calib --eval, milliseconds each):
#   max2   2x honest max per layer (the first sweep)
#   max3   3x honest max per layer
#   ln3    log-normal per layer, family-wise false-alarm target 1e-3 (new default)
#   ln2    log-normal per layer, family-wise false-alarm target 1e-2
#
# usage: ./m8_recal.sh m8_<timestamp> [model.gguf]        (~12 minutes, CPU only)
set -uo pipefail
DIR=${1:?usage: ./m8_recal.sh m8_<timestamp> [model.gguf]}
MODEL=${2:-$HOME/src/llama.cpp/models/q15-f16.gguf}
[ -f "$DIR/cal.csv" ] || { echo "error: $DIR/cal.csv not found (run m8_sweep.sh first)" >&2; exit 1; }
for b in ./nl_audit ./nl_calib; do [ -x "$b" ] || { echo "error: $b not built. Run 'make'." >&2; exit 1; }; done
cd "$DIR"; B=..; LOG=recal.log

echo "==== 1. one CPU audit per ledger, with --report (skipped if already done)"
for L in hold.ledger l*_*.ledger; do
  r=${L%.ledger}.csv
  [ -s "$r" ] && continue
  echo "[$(date +%H:%M:%S)] $L"
  $B/nl_audit -m "$MODEL" --ngl 0 -t 12 --ledger "$L" --inputs "${L%.ledger}.inputs" --report "$r" >>$LOG 2>&1
done

echo; echo "==== 2. calibrations from the same 50 honest messages (cal.csv)"
$B/nl_calib --method max --margin 2 -o max2.cal cal.csv | sed -n '2p' | sed 's/^/  max2: /'
$B/nl_calib --method max --margin 3 -o max3.cal cal.csv | sed -n '2p' | sed 's/^/  max3: /'
$B/nl_calib --fa 1e-3 -o ln3.cal cal.csv | sed -n '2p;4p' | sed 's/^/  ln3:  /'
$B/nl_calib --fa 1e-2 -o ln2.cal cal.csv | sed -n '2p' | sed 's/^/  ln2:  /'

echo; echo "==== 3. held-out honest messages (20): false alarms per calibration"
for C in max2 max3 ln3 ln2; do
  printf '  %-5s ' "$C"; $B/nl_calib --eval $C.cal hold.csv | tail -1 | sed 's/^.*: //'
  $B/nl_calib --eval $C.cal hold.csv | grep "FAIL" | sed 's/^/          /'
done

echo; echo "==== 4. single-layer liars: caught out of 10, per calibration"
printf '%-7s %-7s %-8s %-8s %-8s %-8s %-8s\n' layer eps whole max2 max3 ln3 ln2 | tee recal_table.txt
for L in l*_*.csv; do
  [ "$L" = "hold.csv" ] && continue
  n=${L%.csv}; layer=${n#l}; layer=${layer%%_*}; eps=${n#*_}
  row=$(printf '%-7s %-7s' "$layer" "$eps")
  w=$(awk -F, '$1=="p" && $4==0 && $5>1e-4 {c++} END{print c+0}' "$L")
  row="$row $(printf '%-8s' "$w/10")"
  for C in max2 max3 ln3 ln2; do
    p=$($B/nl_calib --eval $C.cal "$L" | tail -1 | sed -n 's/.*: \([0-9]*\)\/\([0-9]*\) pass.*/\1 \2/p')
    set -- $p; row="$row $(printf '%-8s' "$(( ${2:-10} - ${1:-0} ))/${2:-10}")"
  done
  echo "$row" | tee -a recal_table.txt
done | sort -n -k1,1 -k2,2
echo; echo "recal_table.txt and the *.cal files are in $DIR/"
