# True trial-marked dry MI reference: above chance on held control settings

Ten people, [Shin2022 actual dry LIVE recordings](https://doi.org/10.3389/fnhum.2022.951591), 16 dry g.SAHARA channels at 250 Hz, binary left/right imagery while controlling a feedback cursor. Actual BCI2000 TargetCode and Feedback states; no simulated files. Source version [NEMAR v1.1.0](https://nemar.org/dataset/nm000315?v=v1.1.0) was verified byte-for-byte against its SHA256 manifest. Original Figshare delivery failed but the mirrored source files were accessible.

| Method | Macro balanced accuracy | Macro raw accuracy | κ | 95% increment above 50% chance, pp |
|---|---:|---:|---:|---:|
| Hybrid EP classifier | 59.42% | 59.59% | 0.1878 | 3.36 to 16.30 |
| Matched BP | 59.42% | 59.59% | 0.1878 | 3.36 to 16.30 |
| FBCSP/shrinkage LDA | 60.98% | 61.16% | 0.2195 | 5.85 to 17.06 |

**Conventional reference is above chance in the specified eligible dry trials.** EP and matched BP likewise above chance, but with identical per-person confusion matrices. EP−LDA −1.55 pp (paired 95% interval −3.85 to +0.40), no demonstrated EP advantage. Intervals use 100,000 participant bootstrap draws on ten independent people, not treating 659 trials as independent participants. The architecture uses trained CSP features; it is not a demonstration of end-to-end EP spatial filters.

## Actual evidence and limits

- 71 unique training acquisition files, 30 distinct held-setting acquisition files (no SHA overlap); nine duplicate BW30/NT0 sources deduplicated. One genuinely interrupted training acquisition retained with its actual 13 labels. All dry fits locked before held-setting downloads.
- 1,693 actual training feedback periods, 1,587 qualifying first-second windows (106 exclusions for feedback shorter than 1 s); 720 held feedback periods, 659 qualifying windows (61 exclusions: 25 from TargetCode 1 and 36 from TargetCode 2). This predeclared exclusion avoids post-hit data but may select on performance; the result is about eligible active periods, not every commanded trial. Balanced accuracy is primary.
- Fixed held-settings BW120, CV350, NT48; remaining settings train only. Same day, separate acquisition files; do not label as cross-day or chronological. Different cursor control parameters and visual feedback can influence the signal. This cannot establish truly free-standing or cross-day dry MI decoding.
- No exact public corpus simultaneously satisfying dry electrodes, event labels and repeated independent days was verified. Compare previously completed independent-day dry block UFOP (near chance) and the two separate actual low-channel conventional EEG cross-day outcomes below. These findings cannot simply be combined into a claim of dry cross-day reliability.
- The actual three-channel conventional lab cross-day controls were negative: [screening day1→2](TRIAL-MARKED-WET.md) 50.44% EP/BP, 50.19% LDA; [fresh feedback day3→4](TRIAL-MARKED-FEEDBACK.md) 51.64% EP/BP, 51.46% LDA, all intervals include chance. They remain visible; no further split chasing.

[Protocol](../TRIAL-MARKED-PROTOCOL.md) · [Source-count amendment](../trial_marked/DRY-SOURCE-COUNT-AMENDMENT.md) · [Grid lock](../trial_marked/DRY-GRID-LOCK.json) · [Detailed metrics](TRIAL-MARKED-DRY.json) · [Receipts](trial-marked-dry/). No raw EEG or weights published.
