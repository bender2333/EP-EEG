#!/bin/bash
set -euo pipefail
mkdir -p ep-ablation
export PYTHONPATH="$PWD/EP-EEG/benchmarks/iv2a:$PWD/ep-v4"
run(){
 local s="$1" m="$2"
 test -s "ep-ablation/t-screen-$m-A0$s-s0-e150.json" && return 0
 .venv/bin/python -B ep-v4/offline_ablation.py --upstream TCFormer --data data --output ep-ablation --protocol ep-ablation/protocol.json --subject "$s" --method "$m" >>"ep-ablation/$m-$s.log" 2>&1
}
(
 flock -n 9
 for s in {1..9}; do
  for head in native dense; do
  ps=(); for m in "$head-ep" "$head-bp"; do run "$s" "$m" & ps+=("$!"); done
  result=0; for p in "${ps[@]}";do wait "$p" || result=1;done; test "$result" = 0
  done
  echo "ablation subject $s complete"
 done
) 9>>ep-ablation/queue.lock
