# Current-motion WearBCI sensor-supervision pilot: held chronological result

**The model learned associations with simultaneous limb motion, but it did not establish time-specific EEG representation beyond recording context.** All five placement-specific TC models were worse than a simple no-EEG recording-context mean on descriptive R²; all paired intervals for TC versus within-record shuffled EEG include zero. This is not a neural-intent result, nor a reason to scale or engineer yet.

[Protocol and research rationale](PROTOCOL.md) · [Frozen training lock](LOCK.json) · [WearBCI data/code](https://github.com/HKUST-MINSys-Lab/WearBCI-Dataset) · [paper](https://arxiv.org/abs/2604.09649). Separate reserved subjects 009–016, not the previously evaluated eight. Same person only, guarded chronological 60/20/20 within each matched recording. No cross-day assertion. Six measured IMU axes from the actual preceding 250ms ending at the EEG cutoff reconstruct *currently occurring movement*, based on the 2s EEG window ending at that same time. No future targets or forecast comparisons were performed; no manual action label used as a regression target. Separate models per body placement, independent validity masks. All 40 individual/placement comparisons eligible, 240 neural fits plus linear ridge and context controls, 20,652 train / 4,657 validation / 5,602 held placement-windows (not independent across placements). Training/validation lock published 5d8a81877558f9a5ed781afcba41caefd6ffc45e before scoring.

## Held score

Columns in placement order head / left wrist / right wrist / left ankle / right ankle. Values are equal-weight participant averages, not pooled: R² = 1 − axis-standardized MSE / train-mean reference MSE; NRMSE is square root of axis-standardized MSE; Pearson r averages only defined axes then participants. Each target-axis SD is training-only, not test. The head and limb placement masks differ.

| Method | R² | NRMSE | Pearson r |
|---|---|---|---|
| Train mean | 0/0/0/0/0 | .710/.797/.920/.916/.874 | undefined (constant) |
| Recording-context mean (no EEG) | .248/.589/.511/.437/.428 | .611/.475/.634/.680/.650 | .280/.461/.408/.376/.361 |
| Ridge (same EEG support) | −.289/−.075/−.039/−.042/−.084 | .776/.815/.933/.935/.898 | .152/.165/.187/.236/.150 |
| TC raw | .011/.389/.347/.323/.299 | .701/.595/.740/.755/.732 | .361/.396/.425/.427/.328 |
| TC 0.5–4Hz | −.118/.074/−.013/.052/.119 | .731/.763/.922/.883/.818 | .231/.213/.223/.310/.192 |
| TC 8–30Hz | .048/.227/.333/.078/.304 | .686/.680/.749/.856/.731 | .337/.361/.419/.364/.312 |
| TC first four EEG columns | −.029/.222/.312/.147/.151 | .704/.682/.768/.845/.807 | .319/.310/.394/.312/.216 |
| TC last four EEG columns | −.021/.393/.342/.301/.379 | .703/.579/.738/.769/.689 | .316/.400/.398/.426/.395 |
| TC EEG shuffled within training recording | .037/.326/.339/.322/.339 | .695/.633/.747/.757/.709 | .157/.324/.307/.325/.298 |

TC raw−train mean 95% participant-paired bootstrap R² intervals: head [−.078,.091], left wrist [.152,.637], right wrist [.151,.560], left ankle [.132,.482], right ankle [.101,.503]. The four limbs improve on a global constant, but *not on known recording context*: TC−context −.237/−.200/−.164/−.114/−.130, paired intervals [−.383,−.096]/[−.428,−.023]/[−.344,−.017]/[−.227,.017]/[−.242,−.035]. TC−shuffled −.026/.062/.008/.001/−.041; intervals [−.154,.100]/[−.002,.129]/[−.073,.085]/[−.109,.108]/[−.114,.025]. Context mean intentionally uses identity of each recording and its training block, so it is a strong diagnostic, not an unknown-record deployment benchmark. Shuffling training EEG within each record preserves context and marginal signal distributions while breaking window pairing; similar held performance argues against demonstrated precise contemporaneous decoding.

## Coverage and artifact diagnostic

| Placement | Train / validation / test |
|---|---|
| Head | 4539 / 1023 / 1233 |
| Left wrist | 4149 / 945 / 1117 |
| Right wrist | 4542 / 1020 / 1233 |
| Left ankle | 4501 / 1017 / 1227 |
| Right ankle | 2921 / 652 / 792 |

Actual simultaneous head-IMU-only ridge on common limb intersections yields R² .043/.170/.176/.166 (left/right wrist and left/right ankle); EEG raw .388/.346/.322/.298 on the same intersections. This does not eliminate artifact: head acceleration does not capture all electrode motion, muscle activity, or context. Neither band result nor two header-channel-group contrast supports neural localization, especially with F7/F8 vs P7/P8 source documentation inconsistency and absent central motor electrodes. No independent EMG/EOG recording or clock calibration in this dataset. Head EEG/IMU co-location remains particularly confounded. Raw chronological files contain unusually large timestamp reversals (EEG max 2108ms, IMU max109ms) and jitter (median record p99 intervals EEG6ms, IMU61ms; max EEG58ms, IMU927ms); sort/dedup and fixed window validity masks mitigate gaps but do not certify physical synchronization. These results support associations only.

## Reproduction and limitations

Acquire authors' public original EEG and IMU folders, no video; use Python torch 2.8.0+cpu, NumPy/scipy/pandas/sklearn. From working directory with data/sub-009...016: `python current.py fit`, `python current.py lock`, then `python score_only.py` and `python summarize.py`. The first post-lock score call hit a reporting-only bug: float32 near-constant predictions produced undefined Pearson NaN and JSON rejected it; `score_only.py` preserves the frozen training source and lock, uses float64 and excludes mathematically undefined correlations, no model or hyperparameter changes. All forty then scored successfully. [Results](results.json), [receipts](receipts/). Raw EEG, raw IMU, video and model weights not published, no PR/merge or paid resources. This does not prove dry EEG lacks useful representation; this protocol does not show the learned features add consistent timing-specific information beyond known movement context. No subsequent experimentation undertaken.
