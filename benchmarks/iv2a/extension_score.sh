#!/bin/bash
set -euo pipefail
export PYTHONPATH="$PWD/EP-EEG/benchmarks/iv2a:$PWD/ep-v4"
root=ep-extension
tool=(.venv/bin/python -B ep-v4/final_ep.py)
args=(--upstream TCFormer --data data --output "$root" --protocol "$root/protocol.json" --threads 2)
(
flock -n 9
test "$(find "$root" -name '*.frozen.json' | wc -l)" -eq 72
if [ ! -s "$root/grid-frozen.json" ];then
 test "$(find "$root" -name 'frozen-*.json' ! -name '*.frozen.json' | wc -l)" -eq 0
 "${tool[@]}" lock "${args[@]}" --subject 1 --method ep --seed 1
fi
python -c 'import json;d=json.load(open("ep-extension/grid-frozen.json"));assert len(d["checkpoints"])==72;print("Grid lock verified",d["protocol_sha256"],flush=True)'
run() {
 local sub=$1 seed=$2 m=$3
 if [ -s "$root/frozen-$m-A0$sub-s$seed.json" ]; then return 0; fi
 "${tool[@]}" score "${args[@]}" --subject "$sub" --seed "$seed" --method "$m" >"$root/score-$m-$sub-$seed.log" 2>&1
}
for seed in {1..4}; do
 for sub in {1..9}; do
  run "$sub" "$seed" ep & p=$!; run "$sub" "$seed" bp & q=$!
  status=0; wait "$p" || status=1; wait "$q" || status=1; test "$status" -eq 0
 done
done
test "$(find "$root" -name 'frozen-*.json' ! -name '*.frozen.json' | wc -l)" -eq 72
echo scored-all-72
) 9>"$root/queue.lock"
