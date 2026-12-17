# T-only screen 2: exact TCFormer feature extractor with equilibrium head

Real BCI IV-2a. For each subject independently, T runs 0–3 train, 4–5 validate. Seed 0; final epoch 100; original upstream temporal/spatial front end, attention and TCN, replacing the classifier with the same equilibrium head for both methods. EP uses energy-term differentiation through the front end, not fully local learning. No E access.

| Subject | EP | Same head with unrolled BP |
|---|---:|---:|
| A02 | 35.42% | 34.38% |
| A07 | 64.58% | 70.83% |

All relaxation samples qualified. Both arms are weak on A02. Two subjects under a new diagnostic protocol are insufficient to infer a general advantage. The next diagnostic uses longer training with the original optimizer/schedule and includes the original TCFormer classifier as a control under the same T split.
