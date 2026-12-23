# Spatial-input replay: matched low-label adaptation

Nine participants, real chronological BCI IV-2a, 22 channel gain controls (21 effective), frozen encoder and recurrence. The same Day-1-only shared LR 0.005, first 2/5/10 real trial labels, predict first, matched 100 ms CPU proposal cap, common 278 probes per subject.

| Labels | None | BP | Hybrid EP |
|---:|---:|---:|---:|
| 2 | 82.53% | 82.13% | 82.13% |
| 5 | 82.53% | 82.37% | 82.41% |
| 10 | 82.53% | 81.81% | 81.85% |

Neither spatial adaptation improved the mean accuracy over freezing at any preset budget. EP's difference vs matched BP was 0.00, +0.04, +0.04 pp at 2, 5, 10 labels (at most one net correct probe across 2,502). The tiny positive gap at 5 and 10 is practically negligible and not an isolated learning-rule effect: some timed proposals differed in acceptance. At ten labels BP accepted 87/90 and EP 89/90, with median proposal time 23.23 ms and 23.50 ms; no equilibrium refusal. The paired 95% bootstrap intervals for EP vs no update at 2/5/10 labels were −0.96 to +0.12, −1.20 to +0.72, and −1.84 to +0.20 pp. No meaningful online advantage established for this small spatial module. Timing is experimental CPU update latency, not a wearable/energy result.

[Protocol](../EP-SPATIAL-REPLAY-PROTOCOL.md) · [Day-1 lock](../EP-SPATIAL-REPLAY-LOCK.json) · [Analysis JSON](EP-SPATIAL-REPLAY-FINAL.json).
