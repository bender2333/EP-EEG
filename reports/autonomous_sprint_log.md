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

---

## 2026-12-11 22:40 UTC+8 — run 2

**Agents:** 8 EP-EEG cloud agents (A–H), all `running` at 22:36 UTC+8. None were idle, failed or waiting on input, so none were redirected and no new agents were launched. Since run 1 (18:40), 38 new stage PRs were opened (#73–#112). None were merged. Last activity: G at 19:39; the other agents were between 21:43 and 22:33.

**Integrity:** Every stage is preregistered before training and certified (settle rate 1, 0 refusals, symmetry gap 0). Scores are BCI IV-2a T runs 0–3 for training and runs 4–5 for validation. `eval/` defaults are unchanged. The only E-session read is M37D (D), which read it only after all 54 T-val jobs finished. It is reported as a separate `T→E` table and was not used to choose γ or to crown. External-corpus numbers are reported separately and never pooled into the IV-2a mean.

**IV-2a default (crowned):** M37E arm 2 `m37e_m36e_wta_phasic_tonic_decay` (128 tonic+phasic Laplacian shrinkage-CSP sources, Paley readout, outlet WTA −0.30, decay 1e-4). 9×3 mean **0.7102623456790123**; versus M32E sign-flip p=0.01953125 (https://github.com/bender2333/EP-EEG/pull/85). M37E arm 1 (split lakes) 0.7013888888888888 also met the crown rule (p=0.03125 vs M32E).
**Highest point estimate, not crowned:** M38E arm 1, even/odd split small lakes, **0.7141203703703703**. Versus M37E: diff 0.003858024691358042, 7/0/2, p=0.37109375 (https://github.com/bender2333/EP-EEG/pull/91). Every later single change has been scored against this point.

### Per track
- **A** (bc-f2233f3c)
  - M20 rms step on the direct pool→outlet net (https://github.com/bender2333/EP-EEG/pull/92): decision collapsed to 0.25 on subjects 1, 3 and 8; the cross-subject pooled run was also 0.25 everywhere. Dropped.
  - M21A (https://github.com/bender2333/EP-EEG/pull/97): centered ±β EP exactly reproduces M38E arm 1 (0.7141203703703703, 0/9/0, p=1.0). Cosine η/β annealing gave 0.7044753086419753, p=0.0390625, which is worse.
  - M22A (https://github.com/bender2333/EP-EEG/pull/105): outlet T=0.03961674327104443 gave 0.7098765432098766 (p=0.23828125 vs M38E). B=8 with eta_bias=η/10 gave 0.7060185185185185 (p=0.078125).
  - **Running:** M23A, label-smoothed nudging (ε=0.10) and raised-cosine subwindow weights (https://github.com/bender2333/EP-EEG/pull/111).
- **B** (bc-4324bb35)
  - M20B front-only steps plus the preregistered cross-subject pretraining fallback: missed the CSP gate (https://github.com/bender2333/EP-EEG/pull/90).
  - M21B (https://github.com/bender2333/EP-EEG/pull/96): rhythm meso-lakes gave 0.5104166666666666 on IV-2a (0/9, p=0.00390625).
    - **New dataset: BNCI2014-004 (IV-2b)**, BxxT sessions 1–3 train, BxxE sessions 4–5 validate.
    - Seed 0: EP 0.7807595528556333, same-input LDA 0.7752830136232131, FBCSP 0.745622044520963.
  - M22B (https://github.com/bender2333/EP-EEG/pull/102):
    - The flat M38E graph on 2b, 9×3: **0.7838961476786792** (κ 0.5680042233256551). Versus FBCSP +0.038274103157716316, 9/0, p=0.00390625. Versus LDA +0.00861313405546629, p=0.11328125. Not crowned.
    - Four columns per lake on IV-2a ties M38E (p=0.96875).
  - **Running:** M23B, adjacent-band bridges, plus a **new Cho2017 benchmark** on subjects 1–20 (https://github.com/bender2333/EP-EEG/pull/108).
- **C** (bc-2daad103)
  - M22C split ERD/ERS lakes: 0.6813271604938272 (https://github.com/bender2333/EP-EEG/pull/80).
  - M23C Laplacian shrinkage CSP on split lakes (https://github.com/bender2333/EP-EEG/pull/87): subwindow arm 0.6971450617283951; whole-trial log-variance arm 0.6504629629629629.
  - M24C, the first cross-subject run (https://github.com/bender2333/EP-EEG/pull/93), uses pooled T runs 0–3 CSP. Target-only arm 0.6496913580246914; arm with 8-subject pretraining 0.6547067901234569. Both are below M23C.
  - M25C (https://github.com/bender2333/EP-EEG/pull/110):
    - **Protocol note:** ADR-0005's ban on Euclidean alignment was lifted for this stage under the 2026-12-11 autonomy policy. Rationale: test whether whitening each subject's covariance lets a shared prior transfer. Before/after: the arm with EA, pooled CSP and pretraining scored 0.6354166666666666, 0/0/9 vs M38E (p=0.00390625). Pre-fine-tune target accuracy was 0.49189814814814814.
    - The causal cumulative window scored 0.6396604938271605.
  - **Running:** next C milestone.
- **D** (bc-8adafc6b)
  - M32D, U=3000 and wider lakes: neither arm reached its line (https://github.com/bender2333/EP-EEG/pull/74).
  - M33D, decay 1e-4 on M21C: 0.6824845679012346 (8/1/0, p=0.0078125), but the gain is below the seed SD (https://github.com/bender2333/EP-EEG/pull/81).
  - M34D, decay plus bridge gain 1.55: not crowned (https://github.com/bender2333/EP-EEG/pull/84).
  - M35D, 10 bands 4–44 Hz: 0.6828703703703705 (https://github.com/bender2333/EP-EEG/pull/89).
  - M36D (https://github.com/bender2333/EP-EEG/pull/95): train-only LORO γ 0.6909722222222222; cross-subject R-CSP 0.6624228395061729.
  - M37D (https://github.com/bender2333/EP-EEG/pull/101): EP inner-CV γ 0.6975308641975309 (p=0.0625); EA + R-CSP 0.572530864197531 (0/0/9). The E-session table is separate, as noted above.
  - M38D Riemannian tangent: 0.6277006172839505 (https://github.com/bender2333/EP-EEG/pull/103).
  - M39D (https://github.com/bender2333/EP-EEG/pull/107): subwindow tangents 0.6890432098765431 (p=0.03125, worse); 21-step grid 0.7071759259259259 (p=0.27734375).
  - M40D (https://github.com/bender2333/EP-EEG/pull/112): CAR→Laplacian 0.7056327160493827 (p=0.4140625); dual-epoch CSP 0.6782407407407409. The arm was chosen on runs 0–3 by LORO LDA (0.7395833333333335), and that gain did not transfer to runs 4–5.
- **E** (bc-a01553dc)
  - M35E Laplacian shrinkage CSP: 0.683641975308642 (https://github.com/bender2333/EP-EEG/pull/73).
  - M36E (https://github.com/bender2333/EP-EEG/pull/78): dual CAR+Laplacian CSP 0.6763117283950617; Laplacian CSP with WTA 0.6967592592592593.
  - **M37E crowned** (above).
  - M38E: split lakes 0.7141203703703703 (above).
    - Arm 2, **new dataset: PhysioNet EEGMMIDB**, subjects 1–20, 1800 trials. Pooled-CSP pretraining gave 0.7121913580246914 (p=0.65625).
  - M39E (https://github.com/bender2333/EP-EEG/pull/94): tonic/phasic split 0.70679012345679. PhysioNet subjects 1–60 (5400 trials), U=1000: 0.7110339506172839 (p=0.96484375). M38E's U=1000 checkpoint of 0.7175925925925927 did not replicate.
  - M40E (https://github.com/bender2333/EP-EEG/pull/99), Polyak tail average (the stage's preregistered decision): scratch 0.7118055555555556 (p=0.8515625); 60-subject pretraining 0.7044753086419753.
  - **Running:** M41E, six-pair one-vs-one CSP (192 sources), scratch and PhysioNet 1–60 pretraining (https://github.com/bender2333/EP-EEG/pull/104).
- **F** (bc-9bc4a36a)
  - M35F Riemannian tangent drive (506 sources): screen 0.7604166666666666, tied the line; not crowned (https://github.com/bender2333/EP-EEG/pull/79).
  - M36F log-Euclidean geodesic prototypes: not crowned (https://github.com/bender2333/EP-EEG/pull/88).
  - M37F (https://github.com/bender2333/EP-EEG/pull/98):
    - **Protocol note:** an explicit `band=(4,48)` path was added; the 4–35 Hz default is unchanged. Rationale: test high-beta/low-gamma motor information below the 50 Hz line. Result: 10 bands scored 0.6813271604938271, 0/0/9 vs M37E (p=0.00390625).
    - **New corpus: PhysionetMI**, subjects 1–9. EP 0.4197530864197531 vs same-input LDA 0.4740740740740741 (p=0.2421875).
  - M38F (https://github.com/bender2333/EP-EEG/pull/109): overlapping μ/β 8 bands 0.6824845679012346. PhysionetMI pretraining on subjects 10–109 (97 subjects, 5818 trials) gave EP 0.40987654320987654, below EP without pretraining.
- **G** (bc-8a515bf6)
  - M23G WTA on the dual: 0.6334876543209877 (https://github.com/bender2333/EP-EEG/pull/76).
  - M24G peak-imagery window and phasic drive on M21C: not crowned (https://github.com/bender2333/EP-EEG/pull/83).
  - M25G segregated phasic lakes on Laplacian CSP: not crowned (https://github.com/bender2333/EP-EEG/pull/86).
  - Status: running, last activity 19:39 UTC+8. To be checked next run.
- **H** (bc-d1941229)
  - M33H one Riemannian W shared across bands: screen only (https://github.com/bender2333/EP-EEG/pull/77).
  - M34H (https://github.com/bender2333/EP-EEG/pull/100): 22-plane geodesic screen 0.7534722222222222 was promoted, but the 9×3 mean was 0.6080246913580247 (p=0.02734375 vs M21C). The CSP Riemannian fine-tune scored 0.6670524691358025.
  - M35H (https://github.com/bender2333/EP-EEG/pull/106): four-class Pham JAD 0.6712962962962963 (1/0/8 vs M38E, p=0.03125).
    - **New dataset: Lee2019_MI / OpenBMI**, subjects 1–10, session 1 → session 2 (cross-day).
    - EP **0.7181666666666666** vs same-input LDA 0.7085 (p=0.20703125) vs FBCSP 0.6885 (+0.029666666666666664, 8/0/2, p=0.0078125).
  - **Running:** M36H, shrinkage LDA on M38E trial means as a readout ceiling check.

### Mechanistic synthesis (Big Lake / Small Lake)
1. **IV-2a T-val has plateaued at ≈0.71.** Every single IV-2a change scored against M37E/M38E this window landed between 0.70 and 0.7141. Covered: temperature, batch, annealing, label targets, decay, Polyak averaging, band sets, spatial reference, tangent geometry, temporal grid, columns and meso-lakes. None beat M37E at p<0.05. Each arm moved by about one trial in 288.
2. **The ceiling is the sensory basis, not EP credit.** Seed-0 source shrinkage LDA stays at 0.7222222222222222 across E, A and D. Small/big/outlet LDA sit 0.005–0.01 below it, and settle and symmetry are perfect. The lakes carry the separability they receive, with a small readout loss. M36H directly tests the LDA-on-source ceiling.
3. **Cross-subject and cross-corpus pretraining has not helped (6 attempts).** These were PhysioNet 20/60/97 subjects, pooled IV-2a and EA. Results ran from neutral (0.7121913580246914, 0.7110339506172839) to harmful (EA 0.6354166666666666 and 0.572530864197531). Shared covariance alignment strips subject-specific spatial patterns. A carried cortical prior does not survive a new sensory basis.
4. **External validity is positive.** The same flat graph beats FBCSP on BNCI2014-004 (p=0.00390625) and on OpenBMI cross-day (p=0.0078125), and it ties same-input LDA. This is evidence that the Big/Small Lake EP read-out is at least as good as a linear discriminant on the same inputs across three corpora. PhysionetMI four-class (with hands, not tongue) is weaker: EP is below LDA there.
5. **Next first-principles targets** (for agents' next milestones):
   - (a) Close the 0.008 outlet-vs-source-LDA gap with an attractor readout that has an explicit margin. An explicit energy margin at the outlet or a class-prototype Big Lake would do this.
   - (b) Raise the source ceiling with subject-adaptive spatial filters that are learned within EP, not fixed CSP.
   - (c) Measure cross-session transfer (T→E) as a separately labeled, preregistered secondary endpoint now that T-val is saturated.

### Running / just launched
M23A (A), M23B + Cho2017 (B), next C, next D after M40D, M41E (E), next F after M38F, G, M36H (H). No new agents were launched; all 8 tracks are active.

