#!/bin/bash
set -euo pipefail
stage="${1:?train or score}"
export PYTHONPATH="$PWD/EP-EEG/benchmarks/iv2a:$PWD/ep-v4"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
args=(--data ufop-data --output ep-ufop --protocol ep-ufop/protocol.json)
mkdir -p ep-ufop
run(){
 local s=$1 role=score target
 test "$stage" != train || role=frozen
 printf -v target 'ep-ufop/S%03d-%s.json' "$s" "$role"
 test ! -s "$target" || return 0
 .venv/bin/python -B ep-v4/ufop_dry.py "$stage" "${args[@]}" --subject "$s" >"ep-ufop/$stage-$s.log" 2>&1
 echo "$stage S$s done"
}
(
 flock -n 9
 case "$stage" in
   train) test ! -e ep-ufop/grid.json;;
   score) test -s ep-ufop/grid.json;;
   *) exit 2;;
 esac
 for ((i=1;i<=51;i+=3)); do
  p=(); for ((s=i;s<i+3 && s<=51;s++));do run "$s" & p+=("$!");done
  err=0;for x in "${p[@]}";do wait "$x" || err=1;done;test "$err" = 0
 done
 if test "$stage" = train; then .venv/bin/python -B ep-v4/ufop_dry.py lock "${args[@]}"; fi
) 9>>ep-ufop/queue.lock
