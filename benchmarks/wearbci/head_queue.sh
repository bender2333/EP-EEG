#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
(
 flock -n 9
 for ((i=1;i<=8;i+=2)); do
 p=()
 for ((s=i;s<=i+1;s++));do
  .venv/bin/python -B poc_head.py fit --root data --output pilot-head --protocol protocol-head.json --subject "$s" >"pilot-head/fit-$s.log" 2>&1 & p+=("$!")
 done
 err=0;for pid in "${p[@]}";do wait "$pid" || err=1;done; test "$err" = 0
 done
 .venv/bin/python -B poc_head.py lock --root data --output pilot-head --protocol protocol-head.json
) 9>>pilot-head/queue.lock
