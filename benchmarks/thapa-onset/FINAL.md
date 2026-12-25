# Self-paced movement onset prediction: frozen cross-day pilot

**No reliable neural movement anticipation advantage was established.** More appropriate motor-area electrodes, actual shared-clock sensor onset labels, causal MRCP/ERD and a compact TCFormer-inspired model improve the design, but the cue-timing baseline still outperforms EEG alone at 250 and 500 ms, peripheral/EOG/older EEG explain similar scores, and the operating point produces almost no useful anticipatory alerts. This is a negative result for this preregistered protocol, not proof that pre-movement EEG is impossible. Do not proceed to scaling, transfer or device engineering on the strength of these numbers.

[Protocol and literature](PROTOCOL.md) · [Frozen Day1 checkpoint lock](LOCK.json) · [Thapa source paper](https://doi.org/10.1038/s41597-025-06039-9) · [Pinned public source mirror](https://nemar.org/dataset/nm000324?v=v1.0.1).

## Dataset and evaluation

Actual 250Hz shared-amplifier EEG, EOG and wrist accelerometer. First day earlier entire runs fit, final whole run validation; distinct second day all runs held for six separately trained participants (01,03,04,05,06,07). No synthetic input or cross-subject pooling. Held day downloaded only after lock. Cue-delimited waiting interval evaluated at each 100ms step, not selected positive/negative trial windows. Use each 2s input strictly before timestamp t; positive label if measured acceleration-defined onset in [t+lead,t+lead+250ms). No sample at or beyond t is used in the EEG window, and filtering is causal within recording. Acceleration onset is wrist motion threshold, not EMG or neural onset.

| Split | Real runs | Actual trials | Detected onsets | Eligible waiting windows |
|---|---:|---:|---:|---:|
| train | 22 | 642 | 642 | 18082 |
| validation | 6 | 180 | 179 | 5860 |
| test | 34 | 1011 | 1006 | 33313 |

Ten held trials had no usable history/candidate; five lacked detected onset and retain negative waiting intervals wherever history is available. Sensitivity denominator is all 1,006 detected test onsets (including unavailable early predictions), and false alarms/min is eligible waiting time only, not free-life continuous monitoring. The independent causal 10Hz acceleration threshold method agrees with source annotations within ±250ms in 93.9% of 947 held comparisons; median offset across runs ranges +28 to +146ms. This quantifies algorithmic onset timestamp discrepancy, not actual physiological lead or proof of synchronization beyond the common amplifier. Short nominal leads must be interpreted cautiously.

## Results (250 / 500 / 1000 ms)

AP is average precision (PR-AUC step estimate). Test macro positive prevalence is 0.072 / 0.072 / 0.071, the constant-score AP reference; "chance" is NOT 50% here. All AP, sensitivity and FA/min columns are arithmetic means of six independent participant metrics, not pooled windows. Sensitivity and FA/min use thresholds frozen on last Day1 run, chosen for ≤1 FA/min on validation, not retuned on Day2.

| Method | AP | Event sensitivity (%) | False alerts / waiting minute |
|---|---:|---:|---:|
| cue | 0.158 / 0.122 / 0.091 | 0.08 / 0.00 / 0.00 | 0.03 / 0.00 / 0.00 |
| acc | 0.099 / 0.089 / 0.082 | 0.08 / 0.00 / 0.19 | 0.16 / 0.00 / 0.44 |
| cue_acc | 0.145 / 0.119 / 0.089 | 0.45 / 0.00 / 0.00 | 0.28 / 0.00 / 0.25 |
| motor01 | 0.105 / 0.098 / 0.085 | 0.17 / 0.41 / 0.00 | 0.23 / 0.60 / 0.00 |
| motor04 | 0.095 / 0.092 / 0.083 | 0.08 / 0.08 / 0.41 | 0.29 / 0.27 / 1.00 |
| motorERD | 0.112 / 0.091 / 0.076 | 0.09 / 0.25 / 0.00 | 0.29 / 0.28 / 0.00 |
| peripheral04 | 0.097 / 0.091 / 0.078 | 0.00 / 0.16 / 0.08 | 0.08 / 0.50 / 0.30 |
| peripheralERD | 0.103 / 0.091 / 0.080 | 0.51 / 0.00 / 0.00 | 0.31 / 0.00 / 0.00 |
| eog04 | 0.100 / 0.090 / 0.079 | 0.41 / 0.45 / 0.00 | 0.24 / 0.46 / 0.12 |
| older_motor04 | 0.105 / 0.095 / 0.079 | 0.88 / 0.74 / 0.00 | 0.86 / 0.72 / 0.12 |
| motor04_cue_acc | 0.128 / 0.113 / 0.089 | 0.45 / 0.00 / 0.00 | 0.34 / 0.05 / 0.30 |
| tc_motor04 | 0.116 / 0.103 / 0.087 | 0.82 / 1.32 / 0.00 | 0.53 / 1.48 / 0.17 |
| tc_peripheral04 | 0.121 / 0.106 / 0.083 | 2.06 / 0.09 / 0.19 | 1.24 / 0.05 / 0.65 |

At 250/500ms, cue-only AP beats TC motor by 0.042/0.020 (paired 95% intervals for TC−cue −0.064 to −0.019 / −0.032 to −0.007). At 1000ms interval includes zero. Adding motor MRCP to cue+accelerometer worsens AP by 0.017/0.005/~0.000; paired intervals exclude a gain at 250/500ms. TC motor improves on linear motor04 AP by 0.021/0.011/0.004, but fails to beat peripheral TC with a clear interval at any lead. Motor04−older, motor04−EOG and motor04−peripheral intervals include zero. The physiological specificity test fails.

At the frozen alert threshold, TC motor found 9/10/0 qualifying events out of 1006 at the three respective leads, with 32/73/11 false alerts. Only two participants produced TC motor hits; observed per-participant median leads for those hits were 0.362/0.476 s (250ms target window) and 0.700/0.700 s (500ms target window). Those rare successes are not population-level average lead or reliable timing. No 1000ms true alert. Validation threshold target does not guarantee held FA/min; e.g. TC motor 500ms exceeded it. Results do not demonstrate useful anticipation.

## Interpretation and reproducibility

Prior studies use EMG-confirmed onsets and methods suited to pre-motion physiology. This self-paced grasp corpus provides a better synchronization/montage test than WearBCI but still has instructed cue schedule and no EMG, and acceleration threshold may lag fine initial movement. Low-frequency filters also introduce causal delay. A future experiment would need independently measured onset ground truth (EMG or verified onset kinematics), stronger artifact controls and adequate negative free-wait exposure, not merely a larger model on the same result. No further benchmark fishing or retuning here.

Six individualized × thirteen declared model fits (three lead outputs). Pinned source checksums, 28 Day1 runs and 34 Day2 runs, validated raw BrainVision channel resolution and exact SHA from public source manifest. Source code, methods, fit receipts, per-participant metrics, 100K participant bootstrap intervals, validation threshold and onset audits preserved. No raw EEG, accelerometer samples, model weights or video published; no PR/merge or paid resources.

[Machine-readable results](results.json) · [Fit and test receipts](receipts/) · [Reproduction script](onset.py).
