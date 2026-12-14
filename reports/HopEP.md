# Hopfield retrieval + centered EP pilot

Run `OPENBLAS_NUM_THREADS=1 python -m ep_eeg.hop_ep` from repo root. See [metrics](../receipts/G1/hop_ep.jsonl).

G1 cached real IV-2a T Track-2, runs 0–3 vs 4–5, 192/96 trials per person, seeds 0–2. No E access. Both arms use identical initial weights, unit-normalized windows and 20 full-batch epochs. All 54 runs reached the numerical tolerance.

|Arm|Mean κ|Accuracy|Total seconds|
|---|---:|---:|---:|
|Mean|0.21348|41.011%|4.09|
|Hopfield|0.21605|41.204%|7.82|

|Subject|Mean κ|Hopfield κ|
|---|---:|---:|
|1|0.26389|0.27778|
|2|0.03704|0.06944|
|3|0.34722|0.33333|
|4|0.33333|0.30093|
|5|-0.03704|-0.03241|
|6|0.12500|0.12500|
|7|0.26852|0.28704|
|8|0.27778|0.27778|
|9|0.30556|0.30556|

Small descriptive difference only. Seeds reuse the same trials. This isolates adaptive window weighting, with gain 0.6 vs uniform aggregation. Both arms are permutation invariant. No temporal order claim, no learned key projections, no cadence integration or TCFormer comparison. Inspired by [IJCAI 2023](https://ijcai.org/proceedings/2023/329). A follow-up should isolate position coding against shuffled positions.
