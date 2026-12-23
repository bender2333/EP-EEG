# Chronological cross-day lightweight online replay

Nine participants, real BCI IV-2a, frozen seed-0 encoder, the same 10 trainable head scalars for EP and BP. Predict before revealing a true label; match first 2, 5 or 10 feedback trials. The common probe pool is trials 11–288. The Day-1-only shared LR lock selected 0.005.

| Feedback labels | No update | BP | EP |
|---:|---:|---:|---:|
| 2 | 82.53% | 82.65% | 82.65% |
| 5 | 82.53% | 82.65% | 82.65% |
| 10 | 82.53% | 82.65% | 82.65% |

Both update methods gained **0.12 pp** over frozen at each budget (net 3 correct predictions across 2,502 probes), and matched each other's subject-level accuracy at each budget. No practical recovery or EP advantage was established for head-only adaptation. Paired participant-bootstrap 95% intervals vs frozen (2/5/10 labels): +0.04 to +0.24, 0.00 to +0.28, and −0.08 to +0.36 pp. This is exploratory since Day 2 was used before; overlapping budgets aren't independent replications.

Both methods accepted all updates, with no convergence refusal or 25 ms cap miss. At 10 feedback trials median CPU update was 1.02 ms BP vs 1.27 ms EP; this excludes acquisition and encoder and is not an energy test. [Protocol](../EP-ONLINE-REPLAY-PROTOCOL.md) · [Locked calibration](../EP-ONLINE-REPLAY-LOCK.json) · [Detailed results](EP-ONLINE-REPLAY-FINAL.json).
