# Frozen EP vs backpropagation: BCI IV-2a cross-day results

**The native-classifier-preserving EP candidate scored 82.25%. Matched BP scored 82.87%.** The 0.62 percentage-point gap is for this nine-subject, single-seed experiment. The candidate entered the prespecified descriptive 2-point band around both same-seed external benchmarks (83.49% original TCFormer and 83.68% original ATCNet), but was numerically below both and statistical equivalence is not established.

| Arm | Mean accuracy | Mean Cohen's κ |
|---|---:|---:|
| Hybrid EP, native TCFormer grouped classifier plus linear equilibrium | 82.25% | 0.7634 |
| Unrolled BP, same architecture | 82.87% | 0.7716 |

EP is 1.23 points below same-seed original TCFormer (same crop), and 1.43 points below same-seed original ATCNet (different original crop). The separately reproduced five-seed means of 82.96% and 83.33% are reference values, not a matched seed comparison. A fully synaptically local architecture, a hardware advantage, and online adaptation were not tested. Front-end weights learned via autograd on the EP energy term, not through unrolled equilibrium.

## Per-subject results

| Subject | EP | EP κ | Matched BP | BP κ | EP − BP (pp) |
|---|---:|---:|---:|---:|---:|
| A01 | 86.81% | 0.8241 | 87.50% | 0.8333 | -0.69 |
| A02 | 70.49% | 0.6065 | 68.75% | 0.5833 | +1.74 |
| A03 | 93.06% | 0.9074 | 93.75% | 0.9167 | -0.69 |
| A04 | 81.94% | 0.7593 | 82.99% | 0.7731 | -1.04 |
| A05 | 72.57% | 0.6343 | 74.31% | 0.6574 | -1.74 |
| A06 | 69.44% | 0.5926 | 70.49% | 0.6065 | -1.04 |
| A07 | 92.01% | 0.8935 | 93.06% | 0.9074 | -1.04 |
| A08 | 87.15% | 0.8287 | 87.15% | 0.8287 | +0.00 |
| A09 | 86.81% | 0.8241 | 87.85% | 0.8380 | -1.04 |

## Provenance

Real Day-1 EEG for train/scaling and Day-2 only for scoring (288 E trials per subject per method), four classes, no augmentation, seed 0, 1,000 epochs per fit. All 18 checkpoint SHA-256 digests were locked before first EP scoring. All fits met the convergence tolerance; all receipts were validated against the frozen source and the official recording SHA-256 checksums. No second-day tuning, raw EEG, or model binaries are in GitHub.

- [Frozen protocol](../EP-HELDOUT-PROTOCOL.md)
- [Full score receipts and digest lock](ep-heldout/)
- [Completed external baselines](BASELINE-FINAL.md)
