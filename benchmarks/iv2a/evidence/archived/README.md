# Archived-config replay: intermediate receipts

This directory contains measured T→E runs on original BCI Competition IV-2a EEG. Each completed fit used 1,000 epochs, no augmentation, the corresponding archived model configuration and a fresh CPU fit. Only the final checkpoint was scored on E. No raw EEG or model weights are included.

| Subject | Seed | ATCNet accuracy / κ | TCFormer accuracy / κ |
| --- | --- | --- | --- |
| A01 | 0 | 87.50% / 0.8333 | 89.24% / 0.8565 |
| A02 | 0 | 72.22% / 0.6296 | pending |
| A03 | 0 | 90.63% / 0.8750 | pending |

**Four of 90 archived-configuration runs are complete (ATCNet 3/45; TCFormer 1/45).** A01 is the first subject/seed with both models, but input windows are each model's published settings (ATCNet −0.5 s; TCFormer 0.0 s), not the harmonized three-way benchmark. Do not average this incomplete matrix or infer the better model overall.

Verified fit durations on this CPU: ATCNet A01 ~45 min and TCFormer A01 ~3 h 19 min. The runner source SHA-256 for the initial jobs was `a157579b29fea7209154e67ae051acbc2fab5339bf530c6611036ec62c4e0ce7` (cloud worktree commit `f8afd9b`); receipt research revisions record the cloud worktree at completion. Model code did not change while those jobs ran.
