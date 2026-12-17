# Locked cross-day protocol: native TCFormer classifier with output equilibrium

This protocol and implementation are pinned before EP opens E. Selection used authentic first-day EEG only: runs 0–3 train, runs 4–5 validate; 9 subjects, seed 0, 250 epochs. Final T-screen averages: EP 75.12% (κ 0.6682), same-head BP 74.54% (κ 0.6605). These are not cross-day results. [All Day-1 receipts](evidence/t-screen/linear-equilibrium/).

Candidate retains the exact native grouped classifier and adds a linear symmetric four-state equilibrium with feedback initialized to zero and row norm capped at .25. EP uses centered nudging and differentiates the input energy term through the front end; it is not fully local. BP differentiates the same model through unrolled relaxation. The two arms share initialization policy, optimizer, preprocessing and compute budget.

## Final measurement

- Confirmatory first grid: fixed seed 0, nine subjects, two arms, 1,000 epochs per fit, no augmentation. Fit from scratch on all six T runs per subject. Fit scaler only on T. No model selection or stopping criteria use E. E is scored exactly once per frozen fit, after all eighteen checkpoints pass the grid lock. Receipt counts and checksums are auditable.
- Batch 48, TCFormer archived 0-second offset, Adam lr 0.0009 with betas (.5,.999), L2 .001, original 20-epoch warm-up/cosine schedule. EP perturbation .02, residual tolerance 1e-5, and convergence failures abort that job rather than silently dropping trials. Pinned data and source hashes in the adjacent JSON. Individual and nine-subject mean accuracy, κ, confusion counts, and EP-minus-BP paired per-person deltas.
- Compare descriptively against original TCFormer seed 0 (83.49% using same crop) and ATCNet seed 0 (83.68%, original different crop); five-seed means 82.96% and 83.33% are context, not method-matched estimates. A 2-point proximity threshold is only a practical descriptive target, not statistical equivalence with nine people and one seed. Do not retune on these test outcomes.
- This experiment requires no logging of EEG waveforms or publication of model binaries.

Run `final_ep.py fit` per pair, then `lock` once and `score` per pair. All stages use `--protocol EP-HELDOUT-PROTOCOL.json`; the scorer rechecks source, protocol, dataset and checkpoint signatures. Before lock, no EP E scoring permitted. Fit entry point was smoke-tested on real T only.
