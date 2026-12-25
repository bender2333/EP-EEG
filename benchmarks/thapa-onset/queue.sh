#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p pilot
(
 flock -n 9
 for pair in "1 3" "4 5" "6 7"; do
  p=()
  for s in $pair;do
   .venv/bin/python -B onset.py fit --root . --output pilot --protocol protocol.json --subject "$s" >"pilot/fit-$s.log" 2>&1 & p+=("$!")
  done
  err=0;for x in "${p[@]}";do wait "$x" || err=1;done;test "$err" = 0
 done
 .venv/bin/python -B onset.py lock --root . --output pilot --protocol protocol.json
) 9>>pilot/queue.lock
