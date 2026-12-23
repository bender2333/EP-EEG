# BCI IV-2a: frozen five-seed EP vs backpropagation

Same-person cross-day, four classes, real BCI Competition IV-2a, 9 participants × 5 seeds per method, no augmentation, 1,000 epochs. Seed 0 is retained unchanged. All 72 new Day-1 fits were frozen and the checkpoint grid locked before any new Day-2 scoring. See [frozen protocol](../EP-FIVE-SEED-PROTOCOL.md) and [seed 0](EP-HELDOUT-FINAL.md).

| Method | Accuracy | Cohen’s κ |
|---|---:|---:|
| Hybrid EP | 82.6929% | 0.76924 |
| Same architecture, backpropagation | 82.6852% | 0.76914 |
| TCFormer | 82.9552% | 0.77274 |
| ATCNet | 83.3333% | 0.77778 |

Hybrid EP minus matched backpropagation: **+0.0077 percentage points** (participant-paired bootstrap 95% interval **−0.324 to +0.363**). Hybrid EP minus original TCFormer, same input crop: **−0.2623 pp** (95% interval **−0.525 to +0.108**). Hybrid EP was **0.6404 pp** below ATCNet, which uses a different archived crop; that is a contextual comparison, not an isolated method comparison. This meets the descriptive two-point target; it does not demonstrate superiority, formal equivalence, full locality, or online/device benefit.

Each paired interval resamples the nine participants after averaging five seeds within each participant (100,000 resamples; RNG seed 611). The model preserves the native classifier and still uses autograd to propagate the EP energy-input term through the encoder.

| Participant | EP (−BP, pp) | EP (−TCFormer, pp) |
|---|---:|---:|
| A01 | 0.069 | -0.417 |
| A02 | 1.042 | -0.694 |
| A03 | -0.417 | -0.208 |
| A04 | 0.278 | -0.694 |
| A05 | -0.556 | -0.208 |
| A06 | 0.417 | 1.042 |
| A07 | -0.694 | -0.208 |
| A08 | 0.278 | -0.417 |
| A09 | -0.347 | -0.556 |

[Machine-readable analysis](EP-FIVE-SEED-FINAL.json) · [72 new receipts and freeze lock](ep-five-seed/)
