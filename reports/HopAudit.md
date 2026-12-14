# Why 41%? G1 readout audit

Run OPENBLAS_NUM_THREADS=1 python -m ep_eeg.hop_audit and OPENBLAS_NUM_THREADS=1 python -m ep_eeg.hop_update. [Audit](../receipts/G1/hop_audit.jsonl) · [Controls](../receipts/G1/hop_update.jsonl).

Nine IV-2a subjects, T runs 0–3 vs 4–5 per G1 provenance, 3 paired seeds for EP, deterministic LDA. 48/24 trials per class per subject. All 288 feature tensors per subject were distinct and finite. All 54 original scores reproduced. No E. Raw host returned HTTP 503, so event alignment remains unchecked.

Retrieval training accuracy was only 49.50%. Projection fired on average 11.85/20 and 91.81/100 updates. More epochs failed to rescue fit. Directional gradient checks at initialization passed within 1% on all update controls. Window reversal leaves initial predictions unchanged as expected from the order-invariant equations.

Unit normalizes each window. Global uses one training scale. White applies regularized whitening fitted to training trial means before normalization. It mixes channels outside ADR-0005 and is diagnostic only. Pre keeps inputs unchanged and preconditions the update with a regularized inverse second moment (nonlocal). True marks shuffled labels. Gains 0 and 0.6 mean uniform and adaptive. Checkpoints 20/100 share training trajectories. Ledger seconds sum per-job durations through each checkpoint.

|Arm|Train|Validation|κ|
|---|---:|---:|---:|
|global_0.0_100|49.19%|41.59%|0.2212|
|global_0.0_20|49.65%|41.24%|0.2166|
|global_lda|77.43%|51.39%|0.3519|
|pre_0.0_False|—|49.77%|0.3302|
|pre_0.0_True|—|24.77%|-0.0031|
|pre_0.6_False|—|48.96%|0.3194|
|pre_0.6_True|—|24.11%|-0.0118|
|unit_0.0_100|49.48%|40.82%|0.2109|
|unit_0.0_20|49.44%|41.01%|0.2135|
|unit_0.6_100|49.71%|40.82%|0.2109|
|unit_0.6_20|49.50%|41.20%|0.2160|
|unit_lda|77.89%|51.74%|0.3565|
|white_global_0.0_100|70.31%|48.07%|0.3076|
|white_global_0.0_20|73.90%|49.54%|0.3272|
|white_global_lda|80.79%|51.50%|0.3534|
|white_unit_0.0_100|69.95%|48.92%|0.3189|
|white_unit_0.0_20|72.55%|49.69%|0.3292|
|white_unit_0.6_100|69.89%|48.42%|0.3122|
|white_unit_0.6_20|72.32%|49.54%|0.3272|
|white_unit_lda|81.54%|51.85%|0.3580|

Gains track conditioning. No consistent retrieval benefit or promotion on reused validation data. [M37E](M37E.md) recorded 71.03% on the same split using filter-bank spatial projections, phasic features and a different network. Historical only. G1 Hjorth summaries lack the original waveforms needed to reconstruct M37E. The remaining gap cannot be attributed to one component.
