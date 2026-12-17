# T-only screen 1: matched waveform EP versus BP

Authentic BCI IV-2a Day 1 only. Runs 0–3 train and 4–5 validate. Nine separate subject models, seed 0, 100 epochs. No E-session data used.

| Method | Final mean T-validation accuracy | Mean best logged accuracy (diagnostic only) | Qualified updates |
|---|---:|---:|---:|
| Centered EP (head); energy-term autograd (front end) | 44.21% | 48.03% | 100% |
| Same architecture with unrolled backpropagation | 43.98% | 47.92% | 100% |

Both arms perform similarly poorly with this initial architecture. This does not show that EP alone caused the weak result, that EP matches the official baselines, or that either arm has this accuracy on Day 2. Receipts contain metrics only. Metrics cover all nine subjects and are final-epoch unless explicitly labeled.
