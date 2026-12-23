# Paper #2 Master Roadmap — Clipped Tangent-Space Riemannian DP (`P04+`)

This roadmap tracks all theoretical derivations, tables, figures, and reviewer-critical controls required for Paper #2.

---

## Priority Top-5 Deliverables (Must-Have First)
- [ ] **P1:** Privacy–Utility curve ($\varepsilon$ log-scale vs. MI & adaptive attackers + chance lines: `50%` MI, `0.94%` ID).
- [ ] **P2:** Privacy accounting table ($\varepsilon$, $\sigma$, $\sigma\sqrt{d}/R$, and exact $\mu$-GDP $\varepsilon_{\text{composed}}$ for $K \in \{1, 3, 10\}$).
- [ ] **P3:** `TangentDP` vs. `MatchedIsoTime` comparison at equal relative tangent distortion (with `distortion_match_reached` flag; exclude unmatched rows).
- [ ] **P4:** No-noise baseline table (`Raw`, `EA`, `EA + Clip` at $\varepsilon = \infty$) to isolate clipping cost.
- [ ] **P5:** Explicit theoretical caveats section (replace-one-trial unit ≠ subject identity protection; non-DP `EA` and `R`).

---

## Phase 1 — Core `P04` Execution & Subject-Level Logging
- [x] Run `P04` smoke test (`--seeds 42 --eps 8,inf`) and verify `eps=inf` matches `EA` (`id_cov_lda = 97.0%`, `MI = 66.6%`).
- [ ] Run full 3-seed sweep (`--seeds 42,123,456 --eps 1,2,4,8,16,32,inf`) with atomic checkpointing.
- [ ] Save per-subject test accuracies (for **subject-level bootstrap CIs**, avoiding conflating seed SD with CI).
- [ ] Log `P04` JSON results and summary into `results/pilot_04_riemannian_dp.json` and `README.md`.

## Phase 2 — Ablations, Sensitivity & DP Sanity Checks (`P05`)
- [ ] **Sensitivity table:** Clipping percentile `q ∈ {25, 50, 75, 90}` and `delta ∈ {1e-4, 1e-5, 1e-6}`.
- [ ] **Ablation study:**
  - `Raw` vs `EA` vs `EA + Clip (eps=inf)` (clipping without noise).
  - `TangentDP` with `EA` vs without `EA`.
  - Tangent-space noise vs time-domain isotropic noise.
- [ ] **Empirical DP sanity check:** Simple distinguishing / membership test on actual noisy outputs vs theoretical $(\varepsilon, \delta)$ bound.

## Phase 3 — Stronger Utility & Cross-Session Generalization (`P06`, Conditional)
- [ ] Evaluate MI with `EEGNet` (if time-domain reconstruction or Paper #1 comparison is needed) alongside `Log-Cov LDA`.
- [ ] Cross-session evaluation on Lee dataset (separate cross-session table if executed).
- [ ] Link comparison table to Paper #1 (BSPC) worst-case `Cov-LDA` / `FB-Cov-LDA` baselines.

## Phase 4 — Automated Tables & Figures (`scripts/build_paper2_artifacts.py`)
### Tables
- [ ] **T1 (Main):** For each $\varepsilon \in \{1..32, \infty\}$ and method: `MI`, `Cov-LDA`, `MLP`, `1-NN`, `Fusion-10` (mean ± SD across 3 seeds + subject bootstrap CI).
- [ ] **T2 (Accounting):** $\varepsilon$, $\sigma$, $\sigma\sqrt{d}/R$, $\varepsilon_{\text{composed}}$ for $K \in \{1, 3, 10\}$.
- [ ] **T3 (Isotropic Match):** `TangentDP` vs `MatchedIsoTime` at equal relative distortion + `distortion_match_reached`.
- [ ] **T4 (Baselines):** `Raw`, `EA`, `EA + Clip` ($\varepsilon = \infty$).
- [ ] **T5 (Paper #1 Link):** Connection to BSPC audit results.
- [ ] **T6 (Sensitivity):** Clipping percentiles & $\delta$.
- [ ] **T7 (Setup & Assumptions):** Split, seeds, $d=2080$, $R$, $\delta$, trial counts, dataset.
- [ ] **T8 (Optional):** Cross-session Lee table.

### Figures
- [ ] **F1 (Hero):** Privacy–Utility curve ($\varepsilon$ log-axis vs MI & attackers + chance lines).
- [ ] **F2:** `TangentDP` vs `MatchedIsoTime` on the same distortion axis.
- [ ] **F3:** Composition effect: $\varepsilon_{\text{composed}}$ vs $K$ and `Fusion-K` accuracy vs $K$.
- [ ] **F4:** Pareto-style trade-off scatter: `(MI, worst-case ID)` across all methods.
- [ ] **F5:** Tangent norm histogram (before/after clipping) with threshold $R$ and clipped fraction.
- [ ] **F6:** $\sigma\sqrt{d}/R$ vs $\varepsilon$ explaining utility collapse in high dimension ($d=2080$).
- [ ] **F7:** PCA variance / eigenspectrum of tangent vectors.
- [ ] **F8:** Conceptual pipeline diagram (`EA -> log-map -> clip -> Gaussian noise -> adaptive attackers`).

## Phase 5 — Theory & Manuscript Writing
- [ ] **Th1:** Exact privacy unit & neighboring definition (replace-one-trial; explicitly ≠ subject identity protection).
- [ ] **Th2:** Short proof of L2 sensitivity $\Delta = 2R$ after clipping.
- [ ] **Th3:** Analytic Gaussian Mechanism (Balle & Wang) equation for $\sigma(\varepsilon, \delta, \Delta)$ and numerical solver.
- [ ] **Th4:** Exact $K$-trial composition via $\mu$-GDP ($\mu = \sqrt{K}\Delta/\sigma$) + numerical verification.
- [ ] **Th5:** Short post-processing immunity theorem (covers adaptive attackers trained on defended data).
- [ ] **Th6 (Optional):** Operational bound on attacker posterior advantage from $(\varepsilon, \delta)$-DP (without claiming immunity).
- [ ] **Th7:** Noise-norm scaling analysis ($\|\text{noise}\| \approx \sigma\sqrt{d}$ vs $R$).
- [ ] **Th8:** Explicit Limitations (non-DP `EA` fit on subject data, non-DP `R` from train, fixed split, honest reporting if both MI & ID collapse to chance at meaningful $\varepsilon$).
