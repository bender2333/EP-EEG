# Archived-config replay: intermediate receipts

This directory receives completed real-data IV-2a T→E jobs. The baseline is not complete until all 45 subject/seed receipts per model have run. Do not average these partial subjects as a benchmark.

A01 and A02 seed 0 (ATCNet) used 1000 epochs, no augmentation, the archived original-model window and batch size, and a fresh CPU fit, with E scored only after final checkpointing. Accuracy was 87.50% / 72.22%, respectively; Cohen’s κ was 0.8333 / 0.6296. No raw EEG or model weights are included. See each receipt for dataset checksums, configuration provenance, and timing.

Both per-fit processes were launched with baseline runner source SHA-256 `a157579b29fea7209154e67ae051acbc2fab5339bf530c6611036ec62c4e0ce7` (cloud worktree commit `f8afd9b`); the receipt’s research commit records the worktree revision at completion, which added only separate documentation/utility files while these jobs ran.
