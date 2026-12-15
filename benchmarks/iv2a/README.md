# Reproduce the IV-2a baselines

See [the preregistered protocol](PROTOCOL.md). Only original BCI Competition
IV-2a EEG recordings, from TU Graz's BNCI mirror, are used. Validate all files
against `evidence/Bnci-001-2014.sha256` from inside the dataset directory.

Use Python 3.10, the pinned official TCFormer checkout listed in the protocol,
PyTorch 2.7.1 / torchvision 0.22.1 for the actual hardware, and the requirements
in the pinned upstream checkout. The upstream results tree is required for the
original per-seed configurations. Its published numbers are reference values,
not our own benchmark records.

```bash
export UPSTREAM=/path/to/TCFormer DATA=/path/to/bnci-001-2014 OUTPUT=/path/to/receipts
export PYTHON=/path/to/venv/bin/python
(cd "$DATA" && sha256sum -c /path/to/EP-EEG/benchmarks/iv2a/evidence/Bnci-001-2014.sha256)
MODE=smoke SUBJECTS_FILTER=1 SEEDS_FILTER=0 bash benchmarks/iv2a/sweep.sh
MODE=archived WORKERS=3 THREADS=2 bash benchmarks/iv2a/sweep.sh
# Separate fair comparison, after official-config benchmark:
MODE=matched WORKERS=3 THREADS=2 bash benchmarks/iv2a/sweep.sh
```

`smoke` never opens the E session; its receipts are operational evidence, not
baseline accuracy. `archived` uses each model's original published window;
`matched` fixes both windows to the TCFormer case. After each subject/seed job
the receipt includes both data hashes and the final checkpoint hash. The queue
skips existing receipts and may resume intermediate checkpoints for an incomplete
fit; interruption is recorded because resumed stochastic trajectory replay is
not guaranteed. A process must remain attached to run the sweep locally.

## Exploratory EP candidate, prepared but not benchmarked

`ep_candidate.py` provides a strictly T-only matched-architecture EP vs
unrolled-backprop screen. The learnable front end uses multiscale temporal
convolutions, trainable spatial combinations, log-power pooling, attention
and a temporal convolution block. An energy-based symmetric recurrent head
receives the learned features. The EP run updates weights with free/nudged
centered energy contrast; autograd differentiates the drive encoder's energy
term, but does not differentiate through equilibrium relaxation. It is not an
all-local biological implementation. The BP run keeps the same architecture
and projection but backpropagates through the unrolled dynamics.

This is intentionally **not** the Cadence solver API and requires new
validation before claims about the original Cadence implementation. It
isolates an EP learning contrast with an explicit contraction guard. If it
is viable, reproduce the finding against the repo's Cadence graph as a
separate arm. Fix implementation details on T before freezing any E run.

```bash
"$PYTHON" -B benchmarks/iv2a/ep_candidate.py --data "$DATA" --output "$OUTPUT" \
  --subject 1 --seed 0 --method ep --epochs 100
"$PYTHON" -B benchmarks/iv2a/ep_candidate.py --data "$DATA" --output "$OUTPUT" \
  --subject 1 --seed 0 --method bp --epochs 100
```

No data, model binaries, training logs or credentials are committed by these
commands. Keep generated artifacts outside the repository.

Summarize only fully completed subject/seed grids:

```bash
"$PYTHON" -B benchmarks/iv2a/summarize.py "$OUTPUT" --mode archived
# Match both windows without rerunning TCFormer: its archived window and
# matched window are exactly the same. Run only ATCNet in this second sweep.
MODE=matched MODELS_FILTER=ATCNet bash benchmarks/iv2a/sweep.sh
"$PYTHON" -B benchmarks/iv2a/summarize.py "$OUTPUT" --mode matched \
  --reuse-archived-tcformer --require-complete
```

## Checkpoint recovery

`benchmarks/iv2a/snapshot_training.py` builds a checksummed archive of unfinished model and optimizer states, not EEG samples. Run it from the study workspace containing `full-receipts/` and `TCFormer/`, with the experiment commit as its argument. Keep archives private. After restoring published completed receipts, and only while the queue is stopped and the archive-run lock is held, run `restore_training.py ARCHIVE OUTPUT`. It validates all checkpoints, skips completed jobs and skips newer local checkpoints. Then launch the guarded resume queue. Do not commit archives or weights.
