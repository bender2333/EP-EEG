# First two complete seeds (0 and 1): BCI IV-2a T→E

All nine subjects per model and seed. Real EEG, no augmentation. T only for training, E only for final scoring. These use the original archived model-specific windows (ATCNet starts at −0.5 s, TCFormer at 0 s), not a harmonized window.

| Seeds | ATCNet accuracy | ATCNet κ | TCFormer accuracy | TCFormer κ |
|---|---:|---:|---:|---:|
| 0 | 83.68% | 0.7824 | 83.49% | 0.7798 |
| 1 | 82.37% | 0.7649 | 82.68% | 0.7690 |
| 0–1 | 83.02% | 0.7737 | 83.08% | 0.7744 |

The ordering flips between seeds and the combined gap is only 0.058 percentage points. This is not the five-seed aggregate or a claim of superiority. At publication 38/90 individual fits were complete; two additional ATCNet seed-2 fits are excluded here. No EP result yet.
