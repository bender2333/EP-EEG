# T-only screen 3: head-replacement versus upstream native classifier

Real Day-1 EEG only (runs 0–3 train, 4–5 validation), seed 0, 250 epochs, same archived Adam settings and warm-up/cosine schedule in all three arms.

| Subject | Replacement head EP | Same replacement head BP | Native classifier BP |
|---|---:|---:|---:|
| A02 | 35.42% | 32.29% | 42.71% |
| A07 | 76.04% | 75.00% | 88.54% |

Native classifier outperforms both replacement-head arms here. This suggests head/interface choice and training setup account for some of the first designs' deficit, independent of the learning rule. The comparison changes the head architecture and is not proof of a general EP penalty. Next candidate retains the native grouped classifier and adds a linear symmetric equilibrium readout initialized with zero coupling. No test data or binary checkpoints included.
