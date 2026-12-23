# Dry eight-channel, same-person cross-visit validation

[UFOP-EEG author dataset](https://github.com/EdersonJr/Database-UFOP-EEG/tree/daa38865985da2c0b0645f04c4c8f83e004019c4) · [Paper](https://arxiv.org/abs/2612.23006) · [Frozen protocol](../UFOP-DRY-PROTOCOL.md). 51 participants, real eight-channel dry recordings, visits at least 15 days apart. Three instructed imagery blocks: left hand, right hand, both hands. Each subject's Visit 1 trains the models; Visit 2 is held out. One seed, 36 non-overlapping held-out five-second windows per participant, and no data augmentation. All 102 neural checkpoints locked before Visit 2 was read.

| Method | Accuracy | Cohen’s κ | Increment over 33.33% chance (paired participant-bootstrap 95% interval, pp) |
|---|---:|---:|---:|
| Hybrid EP | 32.79% | -0.0082 | -0.54 [-2.83, 1.58] |
| Matched BP | 32.79% | -0.0082 | -0.54 [-2.83, 1.58] |
| Bandpower shrinkage LDA | 34.10% | 0.0114 | 0.76 [-1.63, 3.10] |

**No method demonstrated above-chance classification of the dry cross-visit blocks.** EP and BP had separately trained checkpoints (different weights for all 51 pairs), but identical subject-level confusion matrices; 13 of 51 users had single-class-only predictions from both neural decoders. LDA was 1.31 percentage points higher than EP, with a participant-paired interval compatible with either direction (EP–LDA −4.14 to +1.47 pp). Accuracy is macro over participants; 100,000 bootstrap resamples treat participants, not windows, as independent.

Do not compare these numbers directly to the 82.69% IV-2a result. This dry task has fewer channels, an entirely different participant cohort and command set, one continuous labeled block per class/visit, and longer separation. The labels identify the requested block condition, not trial-level imagery onsets; some windows include scheduled rest. The result does not isolate the effect of dry electrodes and does not test online adaptation on this corpus. It gives no basis for wearable/engineering claims. A valid follow-up would require independent repeated blocks or event-marked wearable data, with a simple above-chance decoder before further EP or device work.

[Machine-readable analysis](UFOP-DRY-FINAL.json) · [51 metric receipts](ufop-dry/) · [Grid lock](../UFOP-DRY-GRID-LOCK.json).
