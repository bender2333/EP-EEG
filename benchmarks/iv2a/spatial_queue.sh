#!/bin/bash
set -euo pipefail
stage="${1:?tune or eval}"
test "$stage" = tune || test "$stage" = eval
export PYTHONPATH="$PWD/EP-EEG/benchmarks/iv2a:$PWD/ep-v4"
(
 flock -n 9
 for s in {1..9}; do
   f="ep-spatial/$stage-A0$s.json"; if test -s "$f"; then continue; fi
   .venv/bin/python -B ep-v4/spatial_replay.py "$stage" --upstream TCFormer --data data --offline ep-ablation --final ep-final --output ep-spatial --protocol ep-spatial/protocol.json --lock ep-spatial/lock.json --subject "$s" >"ep-spatial/$stage-$s.log" 2>&1
   echo "$stage A0$s complete"
 done
 if test "$stage" = tune && ! test -s ep-spatial/lock.json; then
   .venv/bin/python -B ep-v4/online_lock.py ep-spatial
 fi
) 9>>ep-spatial/queue.lock
