#!/bin/bash
set -euo pipefail
export PYTHONPATH="$PWD/EP-EEG/benchmarks/iv2a:$PWD/ep-v4"
run() {
 local sub=$1 method=$2
 if [ -s "ep-final/frozen-$method-A0$sub-s0.frozen.json" ]; then
   echo "verify already frozen $method $sub"
 else
   echo "start $method $sub"
 fi
 .venv/bin/python -B ep-v4/final_ep.py fit --upstream TCFormer --data data --output ep-final --protocol ep-final/protocol.json --subject "$sub" --seed 0 --method "$method" --threads 2 >>ep-final/$method-$sub.log 2>&1
 echo "frozen $method $sub"
}
for sub in {1..9}; do
 run "$sub" ep & p=$!; run "$sub" bp & q=$!; flag=0; wait "$p" || flag=1; wait "$q" || flag=1; test "$flag" -eq 0
done
