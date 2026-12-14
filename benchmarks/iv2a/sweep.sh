#!/usr/bin/env bash
# Run the official-config baseline grid, with bounded parallel processes.
set -euo pipefail
bench="$(cd "$(dirname "$0")" && pwd)"
: "${UPSTREAM:?path to the pinned official TCFormer checkout}"
: "${DATA:?path containing the official Axx{T,E}.mat files}"
: "${OUTPUT:?per-invocation receipts/logs directory}"
PYTHON=${PYTHON:-python}
MODE=${MODE:-archived}
SUBJECTS=${SUBJECTS_FILTER:-"1 2 3 4 5 6 7 8 9"}
SEEDS=${SEEDS_FILTER:-"0 1 2 3 4"}
THREADS=${THREADS:-2}
WORKERS=${WORKERS:-3}
MODELS=${MODELS_FILTER:-"ATCNet TCFormer"}
export PYTHON UPSTREAM DATA OUTPUT MODE THREADS bench
mkdir -p "$OUTPUT"
printf '%s\n' "$SUBJECTS" "$SEEDS" > "$OUTPUT/grid-${MODE}.txt"
while read -r subj seed model; do
  printf '%s\t%s\t%s\n' "$subj" "$seed" "$model"
done < <(
  for s in $SEEDS; do
    for n in $SUBJECTS; do
      for m in $MODELS; do
        printf '%s %s %s\n' "$n" "$s" "$m"
      done
    done
  done
) | xargs -r -n3 -P "$WORKERS" bash -c '
  set -euo pipefail
  n=$1 s=$2 m=$3
  label=$(printf "%s-%s-A%02d-s%d" "$MODE" "$m" "$n" "$s")
  if [[ -f "$OUTPUT/$label.json" ]]; then
    printf "%s skip %s\n" "$(date -Iseconds)" "$label"
    exit 0
  fi
  printf "%s start %s\n" "$(date -Iseconds)" "$label"
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS"
  if "$PYTHON" -B "$bench/baseline.py" --mode "$MODE" --upstream "$UPSTREAM" \
      --data "$DATA" --output "$OUTPUT" --threads "$THREADS" --model "$m" \
      --subject "$n" --seed "$s" --resume >> "$OUTPUT/$label.log" 2>&1; then
    printf "%s done %s\n" "$(date -Iseconds)" "$label"
  else
    printf "%s failed %s\n" "$(date -Iseconds)" "$label" >&2
    exit 1
  fi
' _
