# Offline factorial ablation: preserving the readout matters

Day-1-only validation (runs 0–3 train, 4–5 validate), real BCI IV-2a, 9 paired participants, single seed, fixed terminal epoch 150. No Day-2 reads in this experiment. [Frozen protocol](../EP-OFFLINE-ABLATION-PROTOCOL.md).

| Classifier + Drive training | Accuracy | κ |
|---|---:|---:|
| native-ep | 72.22% | 0.6296 |
| native-bp | 71.99% | 0.6265 |
| dense-ep | 61.69% | 0.4892 |
| dense-bp | 61.46% | 0.4861 |

The native grouped-constrained classifier recovered **10.53 percentage points** over the dense replacement for both EP and backprop drive updates (paired bootstrap 95% intervals **6.94–14.12** and **7.64–13.31**, respectively). Changing just the drive-learning rule from BP to EP gained **0.23 pp** in each readout; both intervals include zero. The estimated interaction is **0.00 pp** (−1.39 to +1.62). All conditions completed with 100% qualified equilibria.

This separates a large architectural package effect from a small and inconclusive change in the drive update. Both methods use the same EP recurrence update; the matched BP arm applies backpropagation only to the drive here. The EP drive remains hybrid with autograd; it is not a claim about fully local EP or online learning. The readout contrast includes architecture, grouped connectivity, constraints and resulting parameterization, so this does not separate those subfactors. Prior Day-2 exposures cannot be reused as fresh confirmation of this exploratory attribution.

Intervals use percentile bootstrap over nine paired participants (100,000 draws, seed 611). [Detailed results](EP-OFFLINE-ABLATION-FINAL.json) · [36 receipts](ep-offline-ablation/).
