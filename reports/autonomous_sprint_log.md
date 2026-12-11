# EP-EEG autonomous sprint log (大湖小湖 multi-track)

Integrity: T session only (runs 0–3 train, runs 4–5 validation); E session never loaded; `eval/` and prior preregistered numbers untouched; no stage branch merged; every stage preregistered before training; no synthetic data. All metrics below are copied unrounded from PR descriptions/receipts on the stage branches.

---

## 2026-12-11 18:40 UTC+8 — run 1 (log created)

**Agents:** 8 EP-EEG cloud agents, all `running` at 18:40 UTC+8 (A, B, C, D, E, F, G, H). None idle, failed or waiting on input, so none were redirected this run. Agents are chaining their own preregistered milestones (M21–M35) on new branches, each with its own PR.

**Crowned default (preregistered crown rule met):** M32E `m32e_dual_car_laplacian_7band_u500` (CAR + Hjorth Laplacian, 7 bands, 308 sources, U=500). 9-subject × 3-seed mean **0.6358024691358025**. Versus M28E four-band subject means, difference 0.05324074074074074, 9/0/0, two-sided Wilcoxon p=0.00390625 (https://github.com/bender2333/EP-EEG/pull/63).

**Highest 3-seed mean so far, not crowned (no crown line was preregistered):** M21C extremal CSP pairs (64 sources) + causal trial baseline λ=0.05: **0.6782407407407408** (seeds 0.6805555555555555 / 0.6666666666666666 / 0.6875000000000001). Versus M20C CSP 0.6369598765432098, only seed 2 is significant (p=0.0234375; seeds 0 and 1 p=0.05078125 and 0.234375). Versus arm C, every seed is 9/0/0, p=0.00390625 (https://github.com/bender2333/EP-EEG/pull/71).

### Per track

- **A — M19 readout bottleneck → Big/Small Lake readout** (bc-f2233f3c, https://github.com/bender2333/EP-EEG/pull/13, last PR update 18:22). Status: running. Finding so far: the pool signal is present but lost at the odd-outlet argmax (title result of M19). No new 9-subject receipt this window.
- **B — M19B topology & skip coupling** (bc-4324bb35, https://github.com/bender2333/EP-EEG/pull/18, PR updated 18:35). Status: running; candidate receipts pending. The same-U arm C control reproduces M14 exactly: 0.4479166666666667, 0.3229166666666667, 0.59375. Pool probes: 0.6041666666666666, 0.6875, 0.6666666666666666. FBCSP reference 0.7604166666666666 (3 subjects) and 0.6122685185185186 (9 subjects), not gates.
- **C — Band-specific Small Lakes / CSP** (bc-2daad103; https://github.com/bender2333/EP-EEG/pull/14, https://github.com/bender2333/EP-EEG/pull/65, https://github.com/bender2333/EP-EEG/pull/71). M20C, 9×3 means: 8-band CAR 0.5871913580246914; 8×4 train-only CSP 0.6369598765432098, which is 0.07600308641975306 above M27E's 0.5609567901234568. M21C as above: extremal pairs alone 0.6658950617283951, plus causal baseline 0.6782407407407408. A05 loses all three seeds without the baseline and wins all three with it; A09 loses all three seeds on both arms.
- **D — Big/Small Lake architecture** (bc-8adafc6b; https://github.com/bender2333/EP-EEG/pull/17 → https://github.com/bender2333/EP-EEG/pull/55). M30D/M31D critical-period and consolidation arms on the M28E four-band front were not promoted. Example: M28D critical period with freeze at 250, mean 0.6493055555555557 (https://github.com/bender2333/EP-EEG/pull/54). Status: running.
- **E — Multi-timescale & spatial scale** (bc-a01553dc; https://github.com/bender2333/EP-EEG/pull/15 → https://github.com/bender2333/EP-EEG/pull/68). Crowned M32E (above). M31E pure Laplacian 9-subject 3-seed mean 0.6126543209876544. M32E arm 2, Laplacian + causal EMA at U=1500: 0.6207561728395062, difference vs M28E 0.038194444444444434, p=0.07421875, not crowned. M33E dual + causal EMA screen mean 0.7708333333333334, below the line 0.7917. **Running now:** M34E balanced tri-scale bridge (CAR / Laplacian / CSP pools, CSP source weight 5.5×) at U=500 and U=1500 (https://github.com/bender2333/EP-EEG/pull/68).
- **F — E-I balance & divisive normalization** (bc-9bc4a36a; https://github.com/bender2333/EP-EEG/pull/16 → https://github.com/bender2333/EP-EEG/pull/69).
  - M33F 7-band causal tonic EMA: 3-seed mean 0.6057098765432098, difference vs M28E 0.023148148148148123, p=0.07421875, not crowned (https://github.com/bender2333/EP-EEG/pull/67).
  - M32F band-lake divisive normalization: screen 0.6770833333333334, below M28E (https://github.com/bender2333/EP-EEG/pull/57).
  - M34F (https://github.com/bender2333/EP-EEG/pull/69) slow big-lake persistence (α from exp(−1/2) to exp(−1/8)): screen 0.7638888888888888, 0.01736111111111116 below the dual. Big-lake lag-1 autocorrelation rises on all three subjects, but accuracy does not improve.
  - M34F single-trial pre-cue ERD: screen 0.59375. Source LDA falls from 0.7569444444444445 to 0.5590277777777778. Neither M34F arm was promoted.
- **G — First-principles resolvent theory** (bc-8a515bf6; https://github.com/bender2333/EP-EEG/pull/28, https://github.com/bender2333/EP-EEG/pull/62, https://github.com/bender2333/EP-EEG/pull/70).
  - M21G Hadamard differential-mode outlets: the weight-space common mode is exactly 0. Activity differential/common ratios are 4.75, 13.60 and 6.50. Screen 0.5486111111111112, margin 0.0007314395711680934.
  - M22G outlet lateral inhibition on the M31E Laplacian 7-band graph: 9×3 mean **0.625**, +0.012345679012345642 vs M31E (p=0.12890625), +0.04243827160493824 vs M28E (p=0.0234375). This does not replace M31E under M31E's crown rule (https://github.com/bender2333/EP-EEG/pull/70).
- **H — Unified log-power / Riemannian filter geometry** (bc-d1941229; https://github.com/bender2333/EP-EEG/pull/46 → https://github.com/bender2333/EP-EEG/pull/64).
  - M29H diagnosis: Weber-Fechner log-power turns row scale into a 2·log(a) DC shift. Sphere projection removes it.
  - M32H slow tangent steps (θ=1e-3): screen 0.71875; freeze-at-500 arm 0.7222222222222222. Both are below the line 0.7391666666666666 and were not promoted. The 7-band default remains M29E at 0.6107253086419753.
  - Running now: M33H, which freezes W at step 1000. This step was chosen from logged checkpoints, so it is labeled exploratory in-PR.

### Mechanistic synthesis (Big Lake / Small Lake)

1. **The front end is the bottleneck, not EP credit.** Every crowned or near-crowned gain this window came from the sensory source basis feeding the Small Lakes:
   - spatial scale: CAR+Laplacian dual, +0.0532 vs M28E;
   - discriminative spatial filters: CSP 0.6370, extremal CSP 0.6659;
   - a causal tonic baseline, which acts like sensory adaptation: +0.0123 on top of extremal CSP.

   Changes inside the lakes did not reach any crown line: divisive normalization, slower Big-Lake persistence, critical periods and private readouts. EP settles fully everywhere (settle rate 1, symmetry gap 0). This suggests the lakes integrate faithfully but cannot create separability that the inputs lack.
2. **Divisive normalization and slow carry do not help yet.** In this graph, adaptation helps only as a causal subtractive baseline (M21C, M32E arm 2, M33F). Per-trial pre-cue ERD subtraction is destructive (M34F, 0.59375), probably because a 500-sample fixation is a noisy estimate. Biology analogy: slow population-level adaptation helps; fast per-trial gain control adds noise.
3. **Readout geometry matters at small margins.** Lateral inhibition and zero-sum outlets help on a strong source basis (M22G, 0.625) but not on a weak one (M21G, 0.5486). Class margins stay near 1e-3, so the high-SNR attractor readout is still unsolved.
4. **Cross-pollination target (being tested in M34E):** merge the three winners into one graph: Laplacian/CAR spatial Small Lakes, CSP band Small Lakes, causal tonic baseline, and outlet inhibition, under one Big Lake. Next candidate after M34E lands: extremal CSP + causal baseline (M21C front) feeding the M32E dual graph with M22G outlet inhibition, under a preregistered crown rule against both M32E and M21C.

### Running / just launched
M34E (E), M33H (H), M19 readout (A), M19B topology receipts (B), and the next F/G/C/D milestones, each owned by its agent. No new agents were launched: all 8 tracks are active.
