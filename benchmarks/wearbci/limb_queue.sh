#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
(
flock -n 9
for m in wrist ankle;do
 for ((i=1;i<=8;i+=2)); do
  p=()
  for ((s=i;s<=i+1;s++));do
   .venv/bin/python -B "poc_$m.py" fit --root data --output "pilot-$m" --protocol "protocol-$m.json" --subject "$s" >"pilot-$m/fit-$s.log" 2>&1 & p+=("$!")
  done
  err=0;for pid in "${p[@]}";do wait "$pid" || err=1;done; test "$err" = 0
 done
 .venv/bin/python -B "poc_$m.py" lock --root data --output "pilot-$m" --protocol "protocol-$m.json"
done
) 9>>limb-queue.lock
