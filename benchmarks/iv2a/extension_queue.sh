#!/bin/bash
set -euo pipefail
export PYTHONPATH="$PWD/EP-EEG/benchmarks/iv2a:$PWD/ep-v4"
run() {
 local sub=$1 method=$2 seed=$3
 if [ -s "ep-extension/frozen-$method-A0$sub-s$seed.frozen.json" ]; then return 0; fi
 echo "start $method $sub $seed"
 .venv/bin/python -B ep-v4/final_ep.py fit --upstream TCFormer --data data --output ep-extension --protocol ep-extension/protocol.json --subject "$sub" --seed "$seed" --method "$method" --threads 2 >>ep-extension/$method-$sub-$seed.log 2>&1
 echo "frozen $method $sub $seed"
}
for seed in {1..4}; do
 for sub in {1..9}; do
  run "$sub" ep "$seed" & p=$!
  run "$sub" bp "$seed" & q=$!
  stop=0;wait "$p" || stop=1;wait "$q" || stop=1;test "$stop" -eq 0
 done
done
test "$(find ep-extension -name '*.frozen.json'|wc -l)" -eq 72
