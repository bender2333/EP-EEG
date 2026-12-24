# Individualized causal WearBCI EEG → future IMU POC

**Real EEG contains some information about later average motion signals in this dataset, particularly head and wrist, but this experiment does not establish prediction of a new movement from neural intent.** A five-second-older EEG input is almost as predictive as current EEG. Direct IMU history is materially stronger at every tested lead for all three sensors. The small scaling curve is weak and not consistently monotone.

[HKUST WearBCI data/code](https://github.com/HKUST-MINSys-Lab/WearBCI-Dataset) · [paper](https://arxiv.org/abs/2604.09649) · [original plan](PROTOCOL.md) · [coverage amendment](HEAD-COVERAGE-AMENDMENT.md) · [limb plan](LIMB-DIAGNOSTICS.md). Eight predefined individuals trained separately, 64 completed neural fits. Actual recordings only. Within each recording, guarded chronological 60/20/20 blocks. No cross-person or cross-day claim. No activity labels used, no raw data/video/weights in repository. Twenty public subject folders acquired; 009–020 were not included in this pilot. File headers used exactly as released (EEG CSV Fp1,Fp2,F7,F8,T3,T4,O1,O2; readme reports P7/P8 instead of F7/F8, so electrode anatomy not inferred from these two labels).

## Held chronological results

Each cell has lead 100 / 250 / 500ms, target = 100 ms mean starting at the specified timestamp lead; lower NRMSE is better. NRMSE computed per individual from per-axis squared errors divided by that individual's full-training target-axis SD squared, averaged over test windows/axes, square-rooted, then arithmetic mean across 8 participants. R² computed per individual as one minus normalized MSE divided by normalized MSE of their train-mean predictor across the six axes, then arithmetic mean across 8 participants; not pooled R². Same test windows for arms within placement; different placement masks can yield different windows.

| Placement | Predictor | NRMSE 100/250/500ms | R² 100/250/500ms |
|---|---|---:|---:|
| head | mean | 0.743 / 0.732 / 0.767 | 0.000 / 0.000 / 0.000 |
| head | persistence | 0.680 / 0.749 / 0.818 | 0.014 / -0.166 / -0.144 |
| head | imu_history_ridge | 0.457 / 0.505 / 0.527 | 0.623 / 0.530 / 0.538 |
| head | eeg8-100 | 0.613 / 0.596 / 0.633 | 0.319 / 0.329 / 0.328 |
| head | eeg8-100-shift5s | 0.615 / 0.613 / 0.637 | 0.313 / 0.300 / 0.318 |
| wrist | mean | 0.932 / 0.877 / 0.872 | 0.000 / 0.000 / 0.000 |
| wrist | persistence | 0.691 / 0.860 / 0.939 | 0.433 / -0.021 / -0.196 |
| wrist | imu_history_ridge | 0.424 / 0.439 / 0.419 | 0.789 / 0.748 / 0.772 |
| wrist | eeg8-100 | 0.794 / 0.751 / 0.750 | 0.277 / 0.259 / 0.250 |
| wrist | eeg8-100-shift5s | 0.793 / 0.745 / 0.743 | 0.277 / 0.269 / 0.263 |
| ankle | mean | 0.914 / 0.901 / 0.985 | 0.000 / 0.000 / 0.000 |
| ankle | persistence | 1.251 / 1.279 / 1.304 | -0.796 / -0.966 / -0.684 |
| ankle | imu_history_ridge | 0.750 / 0.710 / 0.821 | 0.333 / 0.347 / 0.289 |
| ankle | eeg8-100 | 0.897 / 0.891 / 0.971 | 0.035 / 0.025 / 0.007 |
| ankle | eeg8-100-shift5s | 0.905 / 0.897 / 0.980 | -0.021 / -0.064 / -0.006 |

Head current full width8 vs mean NRMSE paired change −0.130/−0.136/−0.133; all participant bootstrap 95% intervals exclude 0 (see JSON). Wrist also improves vs mean, ankle very small. Head against direct IMU history is worse (+0.156/+0.091/+0.106), all three interval lower bounds >0. The 5s shift test uses *earlier* EEG from the same held block, preserving causal order; its head error differs from current by only 0.002/0.016/0.003, so these data largely support slow context/artifact prediction rather than meaningful temporal precision. Wrist shift is marginally better. This is particularly important because EEG/head IMU co-location makes a motion shortcut plausible. The deliberately stringent near-static-history/large-future-change onset proxy had zero qualifying probes for all subjects/placements; no onset or anticipation claim.

## Small scaling curve (head)

| Configuration | Parameters | NRMSE 100/250/500ms | R² 100/250/500ms |
|---|---:|---:|---:|
| eeg8-50 | 3418 | 0.623 / 0.606 / 0.647 | 0.298 / 0.304 / 0.299 |
| eeg8-100 | 3418 | 0.613 / 0.596 / 0.633 | 0.319 / 0.329 / 0.328 |
| eeg16-50 | 9762 | 0.600 / 0.582 / 0.626 | 0.341 / 0.348 / 0.337 |
| eeg16-100 | 9762 | 0.606 / 0.588 / 0.612 | 0.317 / 0.309 / 0.359 |
| eeg8-band | 3418 | 0.576 / 0.556 / 0.602 | 0.381 / 0.392 / 0.377 |
| eeg8-low | 3418 | 0.619 / 0.604 / 0.643 | 0.296 / 0.301 / 0.297 |

Width8 full vs half reduces mean NRMSE by 0.010/0.010/0.013. Width16 full vs half changes +0.006/+0.006/−0.014. Width16 vs width8 full improves 0.007/0.008/0.021, but paired 95% intervals all include 0. The 8–30Hz arm is descriptively better; raw-vs-band intervals overlap zero and artifacts can occur in this band. Lowpass <4Hz performs similarly to raw. These exploratory intervals use 100K participant bootstrap draws, seed 611; no broad scaling law or evidence for EP/engineering from this POC.

## Actual usable sensor data and time limitations

| Placement | Train/validation/test windows | Source records | Max IMU timestamp reversal | Median record p99 IMU sample interval | Max record p99 |
|---|---:|---:|---:|---:|---:|
| head | 1895/350/371 | 79 | 108.0 ms | 61.0 ms | 212.0 ms |
| wrist | 1802/335/368 | 80 | 79.0 ms | 61.0 ms | 154.2 ms |
| ankle | 1599/321/324 | 75 | 79.0 ms | 61.0 ms | 153.0 ms |

Head source had 4935 negative timestamp steps and 377394 duplicated adjacent timestamps; EEG reversal max 82.545 ms. These are observed file timestamp behavior (not independently measured absolute device/transport delay), so 100ms is not physiologically interpretable; even at longer horizons true sensor synchronization uncertainty is unknown. Causal grid uses only samples at or before each history point, stable-sort/dedup, rejects gaps and insufficient target-bin observations, no synthetic/interpolated future targets. Target membership uses actual recorded timestamps, not any fabricated trial labels. Head fit example 188–308 per-person windows except S03 158; held test 21–64. Additional twelve people reserved, no claims of generalization.

## Reproduction

Python CPU torch 2.8.0+cpu; scripts and protocol hashes are pinned. Acquire the authors' public subject folders from shared OneDrive, extract only each participant's EEG and IMU folders to data/sub-XXX, then run each placement script with prepare, fit, lock, score, using its pinned protocol and separate output directory. The data source and source-file SHA-256s are recorded in the per-person evidence. Freeze lock verified before any held scoring. Data preprocessing is deterministic (actual timestamps, fixed split), fit seed 0 and validation chosen checkpoint. Fit/score receipts plus source coverage audits are included, no raw signals. [Machine-readable results](results.json) (includes per-person/horizon, six-axis physical RMSE, confidence intervals, scaling counts and onset counts).
