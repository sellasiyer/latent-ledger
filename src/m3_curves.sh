#!/usr/bin/env bash
# m3_curves.sh DIR: turn the audit reports from m3_sweep.sh into threshold/detection tables.
#   honest_<be>.csv            audit of honest messages on backend <be> (gpu|cpu)
#   em_<A>_<be>.csv            audit of emission liars (relative tamper size A, from step 10)
#   kv_<E>_<be>.csv            audit of subtle payload liars (each KV value scaled by 1 + E*u)
set -euo pipefail
D=${1:?usage: m3_curves.sh DIR}
cd "$D"
ET="5e-4 1e-3 2e-3 3e-3 5e-3 1e-2"     # emission tolerances
PT="1e-4 3e-4 1e-3 3e-3 1e-2"          # payload tolerances

for be in gpu cpu; do
  [ -f "honest_$be.csv" ] || continue
  echo "=================== auditor backend: $be"

  echo; echo "honest emission error distribution (per step)"
  awk -F, '$1=="e"{print $5}' "honest_$be.csv" | sort -g | awk '
     function q(p,   i) { i = int(NR * p) + 1; if (i > NR) i = NR; return a[i] }
     {a[NR]=$1}
     END{ if(!NR){print "  (none)"; exit}
          printf "  steps %d   median %.2e   p99 %.2e   p99.9 %.2e   max %.2e\n", NR, q(0.5), q(0.99), q(0.999), a[NR] }'
  awk -F, '$1=="p"{print $5}' "honest_$be.csv" | sort -g | awk '{a[NR]=$1} END{ if(NR) printf "  payload: messages %d   median %.2e   max %.2e\n", NR, a[int(NR*0.5)+1], a[NR] }'

  echo; echo "EMISSION: false-positive rate on honest messages vs detection rate on liars (message flagged if any step > tol)"
  printf "  %-9s %-11s" "tol" "honest FP"
  liars=$(ls em_*_"$be".csv 2>/dev/null | sed "s/em_\(.*\)_$be.csv/\1/" | sort -g)
  for a in $liars; do printf " %-11s" "liar $a"; done; echo
  for t in $ET; do
    fp=$(awk -F, -v t="$t" '$1=="e"{m[$2]=1; if($5+0>t+0) f[$2]=1} END{n=0;k=0;for(i in m){n++; if(i in f)k++} printf "%d/%d", k, n}' "honest_$be.csv")
    printf "  %-9s %-11s" "$t" "$fp"
    for a in $liars; do
      det=$(awk -F, -v t="$t" '$1=="e"{m[$2]=1; if($5+0>t+0) f[$2]=1} END{n=0;k=0;for(i in m){n++; if(i in f)k++} printf "%d/%d", k, n}' "em_${a}_$be.csv")
      printf " %-11s" "$det"
    done; echo
  done

  echo; echo "EMISSION, median test: message flagged if the MEDIAN step error > tol"
  echo "  (honest cross-backend drift is spiky; a liar's error is steady across the tampered steps)"
  MT="2e-5 5e-5 1e-4 2e-4 3e-4 4e-4"
  med='
    function median(m,   n, i, j, t, v) {
      n = cnt[m]; for (i = 1; i <= n; i++) v[i] = e[m, i]
      for (i = 2; i <= n; i++) { t = v[i]; j = i - 1; while (j >= 1 && v[j] > t) { v[j+1] = v[j]; j-- } v[j+1] = t }
      return (n % 2) ? v[(n+1)/2] : (v[n/2] + v[n/2+1]) / 2
    }
    $1=="e" { cnt[$2]++; e[$2, cnt[$2]] = $5 + 0 }'
  printf "  %-9s %-11s" "tol" "honest FP"
  for a in $liars; do printf " %-11s" "liar $a"; done; echo
  for t in $MT; do
    fp=$(awk -F, -v t="$t" "$med"' END{ n=0; k=0; for (m in cnt) { n++; if (median(m) > t + 0) k++ } printf "%d/%d", k, n }' "honest_$be.csv")
    printf "  %-9s %-11s" "$t" "$fp"
    for a in $liars; do
      det=$(awk -F, -v t="$t" "$med"' END{ n=0; k=0; for (m in cnt) { n++; if (median(m) > t + 0) k++ } printf "%d/%d", k, n }' "em_${a}_$be.csv")
      printf " %-11s" "$det"
    done; echo
  done
  hm=$(awk -F, "$med"' END{ mx=0; for (m in cnt) { x = median(m); if (x > mx) mx = x } printf "%.2e", mx }' "honest_$be.csv")
  echo "  largest honest per-message median: $hm"
  for a in $liars; do
    awk -F, -v a="$a" "$med"' END{ mn=1e9; for (m in cnt) { x = median(m); if (x < mn) mn = x } printf "  liar %-7s smallest per-message median: %.2e\n", a, mn }' "em_${a}_$be.csv"
  done

  echo; echo "EMISSION, count test: per message, how many steps exceed a LOW threshold"
  echo "  (catches a liar who tampers with at least that many steps, whatever their position)"
  for lt in 1e-4 2e-4 3e-4; do
    hmax=$(awk -F, -v t="$lt" '$1=="e"{m[$2]+=0; if($5+0>t+0) m[$2]++} END{mx=0; for(i in m) if(m[i]>mx) mx=m[i]; print mx}' "honest_$be.csv")
    printf "  steps > %-6s honest max %-3s" "$lt" "$hmax"
    for a in $liars; do
      lmin=$(awk -F, -v t="$lt" '$1=="e"{m[$2]+=0; if($5+0>t+0) m[$2]++} END{mn=1e9; for(i in m) if(m[i]<mn) mn=m[i]; print mn}' "em_${a}_$be.csv")
      printf "  liar %s min %-3s" "$a" "$lmin"
    done; echo
  done
  echo "  a liar is separable when its min count exceeds the honest max"

  echo; echo "PAYLOAD (KV): false-positive rate on honest messages vs detection rate on subtle KV liars"
  printf "  %-9s %-11s" "kv-tol" "honest FP"
  kvl=$(ls kv_*_"$be".csv 2>/dev/null | sed "s/kv_\(.*\)_$be.csv/\1/" | sort -g)
  for e in $kvl; do printf " %-11s" "liar $e"; done; echo
  for t in $PT; do
    fp=$(awk -F, -v t="$t" '$1=="p"{n++; if($5+0>t+0) k++} END{printf "%d/%d", k+0, n+0}' "honest_$be.csv")
    printf "  %-9s %-11s" "$t" "$fp"
    for e in $kvl; do
      det=$(awk -F, -v t="$t" '$1=="p"{n++; if($5+0>t+0) k++} END{printf "%d/%d", k+0, n+0}' "kv_${e}_$be.csv")
      printf " %-11s" "$det"
    done; echo
  done
  for e in $kvl; do
    awk -F, -v e="$e" '$1=="p"{print $5}' "kv_${e}_$be.csv" | sort -g | awk -v e="$e" '{a[NR]=$1} END{ if(NR) printf "  liar %-7s payload error  min %.2e  median %.2e\n", e, a[1], a[int(NR*0.5)+1] }'
  done
  echo
done
