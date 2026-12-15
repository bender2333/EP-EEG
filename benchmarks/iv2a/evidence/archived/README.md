# Archived-config replay: intermediate receipts

Measured on original BCI Competition IV-2a EEG. Each completed fit used 1,000 epochs, no augmentation, the corresponding archived model configuration and CPU training. Some interrupted runs resumed from checkpoints; per-job receipts record this and exact RNG replay is not guaranteed. Only the final checkpoint was scored on E. No raw EEG or model weights are included.

| Subject | Seed | ATCNet accuracy / κ | TCFormer accuracy / κ |
| --- | --- | --- | --- |
| A01 | 0 | 87.50% / 0.8333 | 89.24% / 0.8565 |
| A02 | 0 | 72.22% / 0.6296 | 68.75% / 0.5833 |
| A03 | 0 | 90.63% / 0.8750 | 94.44% / 0.9259 |
| A04 | 0 | 83.33% / 0.7778 | 85.07% / 0.8009 |
| A05 | 0 | 80.90% / 0.7454 | 73.26% / 0.6435 |
| A06 | 0 | 72.92% / 0.6389 | 70.83% / 0.6111 |
| A07 | 0 | 94.10% / 0.9213 | 92.36% / 0.8981 |
| A08 | 0 | 85.07% / 0.8009 | 88.19% / 0.8426 |
| A09 | 0 | 86.46% / 0.8194 | 89.24% / 0.8565 |

**Twenty-seven of 90 archived-configuration runs are complete (ATCNet 15/45; TCFormer 12/45).** The completed paired subjects do not establish a model ranking, and archived input windows are model-specific (ATCNet −0.5 s; TCFormer 0.0 s). Do not average this incomplete matrix as an overall benchmark. This is not the harmonized three-way comparison.

Verified fit durations on this CPU: ATCNet ~45–48 min per fit; TCFormer ~3 h 19–23 min per fit. The initial runner source SHA-256 is `a157579b29fea7209154e67ae051acbc2fab5339bf530c6611036ec62c4e0ce7` (cloud worktree commit `f8afd9b`); receipt research revisions record cloud worktree HEAD at completion.

**Seed 0, all nine participants:** ATCNet 83.68% / 0.7824; TCFormer 83.49% / 0.7798. These are nine-participant macro averages for one seed, not five-seed final values. Each model uses its own archived input window.
