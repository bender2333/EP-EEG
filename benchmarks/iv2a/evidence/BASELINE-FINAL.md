# Completed ATCNet and TCFormer cross-session reproduction

90/90 complete: 9 subjects × 5 training seeds × 2 models. Real BCI Competition IV-2a EEG; four classes; no augmentation. For each subject, training/preprocessing used T and final scoring used E. Each fit ran 1,000 epochs. This is the official authors' archived model-specific window comparison (ATCNet starts at −0.5 s, TCFormer at 0 s), not harmonized. Both averages round to about 83%. This does not establish any practical accuracy advantage, and no EP score is included.

## By seed

| Group | ATCNet accuracy | ATCNet κ | TCFormer accuracy | TCFormer κ |
|---|---:|---:|---:|---:|
|0|83.681%|0.78241|83.488%|0.77984|
|1|82.369%|0.76492|82.677%|0.76903|
|2|83.256%|0.77675|83.063%|0.77418|
|3|83.410%|0.77881|83.025%|0.77366|
|4|83.951%|0.78601|82.523%|0.76698|
|All 45 fits/model|83.333%|0.77778|82.955%|0.77274|

## By subject (five seeds per row)

| Group | ATCNet accuracy | ATCNet κ | TCFormer accuracy | TCFormer κ |
|---|---:|---:|---:|---:|
|A01|86.528%|0.82037|88.958%|0.85278|
|A02|69.583%|0.59444|70.139%|0.60185|
|A03|91.944%|0.89259|92.431%|0.89907|
|A04|84.306%|0.79074|84.028%|0.78704|
|A05|78.819%|0.71759|75.764%|0.67685|
|A06|72.986%|0.63981|68.611%|0.58148|
|A07|92.917%|0.90556|92.778%|0.90370|
|A08|84.792%|0.79722|87.222%|0.82963|
|A09|88.125%|0.84167|86.667%|0.82222|

Full [individual receipts](archived/) retain the upstream commit, config/data checksums and held-out metrics. Some CPU fits resumed from saved intermediate state; exact stochastic replay after interruption is not claimed. No raw EEG or weights are published.
