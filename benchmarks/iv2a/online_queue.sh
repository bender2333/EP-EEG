#!/bin/bash
set -euo pipefail
stage="${1:?tune or eval}"
test "$stage" = tune || test "$stage" = eval
export PYTHONPATH="$PWD/EP-EEG/benchmarks/iv2a:$PWD/ep-v4"
(
 flock -n 9
 for s in {1..9}; do
   f="ep-online/$stage-A0$s.json"; if test -s "$f"; then continue; fi
   .venv/bin/python -B ep-v4/online_replay.py "$stage" --upstream TCFormer --data data --offline ep-ablation --final ep-final --output ep-online --protocol ep-online/protocol.json --lock ep-online/lock.json --subject "$s" >"ep-online/$stage-$s.log" 2>&1
   echo "$stage A0$s complete"
 done
 if test "$stage" = tune && ! test -s ep-online/lock.json; then
   .venv/bin/python -B ep-v4/online_lock.py ep-online
 fi
) 9>>ep-online/queue.lock
