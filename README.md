# EEG Riemannian Privacy (Paper #2)

Geometry-aware, mathematically grounded defenses on Symmetric Positive Definite (SPD) covariance manifolds for EEG brainprint privacy.

## Relationship to Prior Work (Paper #1 — BSPC)
This repository is strictly distinct from our prior empirical audit (`eg-brainprint-privacy-audit`, tag `v1.0-bspc-submission`):
- **Paper #1 (Audit):** Demonstrated that neural-only privacy evaluations overestimate protection and that second-order covariance leakage (`Cov-LDA`, `FB-Cov-LDA`) persists.
- **Paper #2 (This Repo):** Develops and analyzes SPD-manifold defenses with explicit separation between analytical claims and empirical audits.

## Repository Structure
- `src/spd_privacy/` — Modular manifold ops, defenses, attackers, metrics, and configs.
- `scripts/` — Atomic, checkpointed experiment runners.
- `results/` — Aggregated JSON/CSV summaries, tables, and figures.
- `paper/` — LaTeX manuscript sources (`main.tex`, `sections/`, `figures/`, `bibliography.bib`).
- `docs/` — Threat model, proof notes, and reproducibility checklist.

## Experiment Log

### Pilot 01 — Low-Rank Identity Subspace Removal on Raw Tangent Space (`No-Go`)
- **Script:** `scripts/pilot_01_tangent_subspace_removal.py`
- **Results:** `results/pilot_01_tangent_subspace_removal.json`
- **Setup:** `runlevel_cache.npz`, `split_seed=42`, `pca_dim=256`, CPU-only.

| Method | MI (Log-Cov LDA) | Cov-LDA (ID) | FB-Cov-LDA (ID) |
| :--- | :---: | :---: | :---: |
| **Raw** | 61.34% | 100.00% | 100.00% |
| **EA** | 66.52% | 96.59% | 100.00% |
| TanProj-Plain-r16 | 56.79% | 100.00% | 100.00% |
| TanProj-Plain-r32 | 56.85% | 100.00% | 100.00% |
| TanProj-Plain-r64 | 56.41% | 100.00% | 100.00% |
| TanProj-Plain-r96 | 57.11% | 100.00% | 100.00% |
| TanProj-MIprot-r16 | 54.39% | 100.00% | 100.00% |
| TanProj-MIprot-r32 | 54.58% | 100.00% | 100.00% |
| TanProj-MIprot-r64 | 55.09% | 100.00% | 100.00% |

**Takeaway:** Removing `r <= 96` identity directions from a `d = 2080` tangent space on `Raw` leaves >1980 dimensions intact (`Cov-LDA` and `FB-Cov-LDA` stay at `100%`) while hurting MI (`61.34% -> ~54–57%`).

### Pilot 02 — Task-Preserving Geodesic Shrinkage on EA (`Partial Go`)
- **Script:** `scripts/pilot_02_geodesic_shrinkage.py`
- **Results:** `results/pilot_02_geodesic_shrinkage.json`
- **Setup:** `runlevel_cache.npz` (`tr=2769`, `te=1583`, `106` subjects, `split_seed=42`, `FB-Cov-LDA` with `PCA-256`).

| Method | MI (Log-Cov LDA) | Cov-LDA (ID) | FB-Cov256 (ID) |
| :--- | :---: | :---: | :---: |
| **EA (Baseline)** | 66.84% | 96.65% | 99.87% |
| `EA+GeoShrink-k0-a0.5..0.95` | 66.84% -> 66.71% | 96.65% -> 96.53% | 100.00% -> 99.75% |
| `EA+GeoShrink-k0-a1.0` *(eps residual)* | 57.17% | 92.55% | 99.62% |
| `EA+GeoShrink-k4-a0.5..0.95` | 67.02% -> 61.72% | 96.84% -> 97.85% | 100.00% -> 99.81% |
| **`EA+GeoShrink-k4-a1.0`** | **60.20%** | **27.92%** | **99.81%** |
| `EA+GeoShrink-k16-a0.5..0.95` | 67.40% -> 63.61% | 96.78% -> 96.78% | 100.00% |
| **`EA+GeoShrink-k16-a1.0`** | **64.43%** | **49.65%** | **100.00%** |

**Key Findings & Analysis:**
1. **Broadband Leakage Broken:** At `k=4, alpha=1.0`, `Cov-LDA` drops by **~69 percentage points** (`96.65% -> 27.92%`) while `MI` stays at `60.20%`. At `k=16, alpha=1.0`, `MI` remains near baseline (`64.43%`) with `Cov-LDA` cut roughly in half (`49.65%`).
2. **Why `FB-Cov-LDA` Stays Saturated (~100%):** A single broadband spatial mixing matrix $M_i \in \mathbb{R}^{C \times C}$ aligns only the *sum* of sub-band covariances ($\sum_b C_i^{(b)}$), leaving per-band spatial covariances ($C_i^{(b)}$) distinct across subjects.
3. **Numerical Residual at `k=0, alpha=1.0`:** Because `eps=1e-4` regularization is added before whitening, a tiny $O(10^{-4})$ residual proportional to the original covariance survives. With zero task variance (`k=0`), LDA amplifies that residual (`92.55%`); once $O(1)$ task variance is retained (`k=4`), the true broadband suppression (`27.92%`) emerges.

### Pilot 03 — Multi-Band FFT Geodesic Shrinkage (`No-Go`)
- **Script:** `scripts/pilot_03_multiband_geodesic_shrinkage.py` (streamed BLAS execution, `PeakRAM 7.27GB`)
- **Results:** `results/pilot_03_multiband_geodesic_shrinkage.json`

| Method | MI (Log-Cov LDA) | Cov-LDA (ID) | FB-Cov256 (ID) |
| :--- | :---: | :---: | :---: |
| `EA+MBGeoShrink-k4-a1.0` | 49.91% | 64.31% | 97.73% |
| `EA+MBGeoShrink-k16-a1.0` | 55.02% | 94.63% | 98.48% |

**Diagnosis:** Narrow-band 64-channel covariances on 4s epochs are rank-deficient (`rank < 64`), so per-band whitening amplifies nullspace artifacts and collapses MI to chance (`49.91%`), while `7 x k` retained directions plus FFT/Butterworth mismatch keep `FB-Cov256` at `97.73%`.

### External Review & Diagnostic Check (`D01` — Before `P04`)
Following a critical review of `P01`–`P03`, three methodological caveats are explicitly tracked before launching `P04`:
1. **`P02` Cliff at `alpha=1.0`:** The sudden drop of `Cov-LDA` from `97.85%` (`alpha=0.95`) to `27.92%` (`alpha=1.0`) for `k=4` likely reflects a numerical regime change dominated by the regularization floor (`eps=1e-4`), not smooth privacy suppression. `FB-Cov256` also remains at `99.81%`, confirming identity survives in the signal.
2. **`P03` Rank Deficiency:** Needs direct empirical verification via the eigenvalue spectrum and effective rank of `64×64` covariances on 4s narrow-band (`8–12 Hz`) epochs (theoretical `2·B·T ≈ 32 < 64`).
3. **Evaluation Gaps to Close in `P04`:** Current pilots use a single split (`seed=42`), linear LDA attackers only, and a weak MI baseline (`Log-Cov LDA ~66%`).

**Planned Next Step (`P04` — Path A):**
After running `D01` (P02 `alpha/eps` sweep + P03 eigenspectrum), pivot to **Feature-Space Riemannian Differential Privacy (Path A)** with explicit **user-level** privacy accounting, norm clipping before the log-map, `K`-trial group privacy, stronger utility (`EEGNet` + `Log-Cov LDA`), and non-linear attackers (`MLP` / `kNN`).

#### `D01` Diagnostic Results (`Completed`)
- **Results:** `results/diag_01_p02_p03_checks.json`
- **Check 1 (`P03` 8–12 Hz Rank):** Eigenvalues > `1e-2 * lambda_max` = `32.5/64` (matches theory `2*B*T = 32`); Spectral Effective Rank = `20.1/64`. Empirically confirms narrow-band rank deficiency.
- **Check 2 (`P02` Cliff, `k=4`):**
  - `eps=1e-4`: `alpha=0.99 -> Cov=96.15%`, `alpha=0.999 -> Cov=54.52%`, `alpha=1.0 -> Cov=27.92%`.
  - `alpha=1.0`: `eps=1e-6 -> Cov=15.79%`, `eps=1e-4 -> Cov=27.92%`, `eps=1e-2 -> Cov=94.76%`.
- **Conclusion:** Deterministic shrinkage is intrinsically brittle—even `1%` residual variance (`1-alpha=0.01` or `eps=1e-2`) restores `~95%` re-identification. This directly motivates **P04 (Path A: Clipped Tangent-Space Differential Privacy)**.

### Pilot 04 — Clipped Tangent-Space Analytic Gaussian DP (`In Progress`)
- **Script:** `scripts/pilot_04_riemannian_dp.py` (BLAS-accelerated, atomic & resumable JSON; `delta_gdp` stabilized via `norm.logcdf`)
- **Results (pending):** `results/pilot_04_riemannian_dp.json`
- **Mechanism & Accounting:**
  - **Privacy Unit:** Replace-one-trial with L2 norm clipping to radius $R$ (50th percentile of train EA tangent norms), sensitivity $\Delta = 2R$.
  - **Calibration:** Exact **Analytic Gaussian Mechanism** (Balle & Wang) for $\varepsilon \in \{1, 2, 4, 8, 16, 32, \infty\}$ at $\delta = 10^{-5}$, plus exact $K$-trial group privacy via $\mu$-GDP ($K \in \{1, 3, 10\}$).
  - **Adaptive Attackers:** `Cov-LDA`, `MLP (256)`, `1-NN` (on PCA-256), and oracle-linked `Cov-LDA Fusion-10`.
  - **Baseline:** `MatchedIsoTime` (time-domain isotropic Gaussian noise matched to equal relative tangent distortion).
- **Explicit Caveats:** EA matrices and clipping radius $R$ are fit on data (conditional guarantee); fixed trial split (`seed=42`), with multi-seed runs (`42, 123, 456`) varying noise and classifier initialization.

- **Paper #2 Execution Roadmap (Theory, Tables, Figures, Controls):** `docs/PAPER2_ROADMAP.md`

#### `P04` Smoke Test (`Passed` — `seed=42`, `d=2080`, `R=8.933`)
- **Results:** `results/pilot_04_smoke_test.json`

| Method | $\varepsilon$ | $\sigma\sqrt{d}/R$ | MI (Log-Cov LDA) | Cov-LDA | MLP | 1-NN | Fusion-10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `TangentDP` | $\infty$ *(clip only)* | 0.00 | 66.6% | 97.0% | 90.5% | 49.1% | 100.0% |
| `TangentDP` | 8 | 54.75 | 49.1% | 1.5% | 0.8% | 0.9% | 0.0% |
| `MatchedIsoTime` *(match=False)* | 8 | — | 51.7% | 1.5% | 0.8% | 1.0% | 0.9% |

- **Takeaways:** Clipping alone (`eps=inf`) matches `EA` (`MI=66.6%`, `Cov-LDA=97.0%`). At `eps=8`, high dimensionality (`d=2080`) drives `noise/R = 54.75`, collapsing both MI and all attackers to chance; `MatchedIsoTime` saturates (`ok=False`). Full 3-seed sweep expanded to `eps in {1..512, inf}` to capture the full transition curve.

#### `P04` Accounting & Manuscript Revision (`Completed`)
- **Accounting Fix (`tables/table2_privacy_accounting.tex`, `paper/main.tex`):** Clarified that under *replace-one-trial* DP, releasing $K$ distinct trials obeys parallel composition (not $K$-fold composition); re-labeled $\varepsilon_K$ as exact **$K$-trial group privacy** ($\varepsilon^{\text{grp}}_K$, $\Delta_K=\sqrt{K}\Delta$) for simultaneous replacement of $K$ trials from one subject.
- **Calibrated Claims:** Reframed Fusion-10 recovery ($69.8\%$) vs. single-trial MI ($53.7\%$) at $\varepsilon=512$ as a $\sqrt{K}$ averaging effect under a per-trial privacy unit, and scoped the negative result strictly to full-dimensional ($d=2080$) per-trial local DP.
- **Explicit Caveats:** Highlighted identity-conditioned non-DP `EA`, non-DP `R`, weak `Log-Cov LDA` MI baseline ($66.6\%$), and fixed-split seed SD (subject-level bootstrap planned in `P05`).
- **Next Step (`P05`):** Pivot to low-dimensional subspace DP ($d_{\text{sub}} \in \{8,16,32,64\}$), subject-level aggregation, per-subject bootstrap CIs, and empirical DP distinguishing sanity check.

## Pilot 06 (P06): Subject-Level Aggregation (Local Block-Avg DP vs. Central Subject-Level DP)

Evaluated on PhysioNet EEGMMIDB (`N=106`, `4748` trials, 5-fold subject-disjoint CV, 3 seeds, `delta=1e-5`, Analytic Gaussian `mu`-GDP). Raw results are stored in `results/pilot_06_subject_dp.json`.

### Part A: Local Block-Average DP (`n in {5, 10}`, sensitivity `2R_n`)
Even after averaging `n=5` or `n=10` trials per block, local sensitivity remains `2R_n`, collapsing block-level MI to chance (`48.4%–52.5%`) for all `eps <= 32` (vs. `57.8%` unperturbed at `d=64`).

| `d_sub` | Block `n` | `eps = 4` | `eps = 16` | `eps = 32` | `eps = inf` (No Noise) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 16 | 5 | 51.7 ± 1.0% | 52.0 ± 1.3% | 51.5 ± 1.9% | 53.0 ± 0.8% |
| 16 | 10 | 49.4 ± 1.8% | 50.5 ± 1.7% | 50.0 ± 2.0% | 52.8 ± 0.6% |
| 32 | 5 | 49.1 ± 2.0% | 49.5 ± 2.6% | 50.2 ± 2.4% | 53.4 ± 0.6% |
| 32 | 10 | 52.5 ± 0.6% | 52.2 ± 1.6% | 52.2 ± 2.1% | 53.9 ± 0.4% |
| 64 | 5 | 50.6 ± 1.8% | 49.7 ± 1.5% | 49.9 ± 2.0% | 57.8 ± 0.6% |
| 64 | 10 | 49.4 ± 3.7% | 49.3 ± 3.9% | 48.4 ± 4.1% | 57.8 ± 0.4% |

### Part B: Central Subject-Level DP (Population Prototype, sensitivity `2R_g / N_train`)
Shifting to central subject-level aggregation eliminates the noise collapse: at `d=64`, single-trial MI retains ~99% of its unperturbed prototype baseline (`54.2%`) at strong subject-level budgets (`53.5%` at `eps=4`, `53.8%` at `eps=8`).

| `d_sub` | `eps = 0.5` | `eps = 1` | `eps = 2` | `eps = 4` | `eps = 8` | `eps = 16` | `eps = inf` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 16 | 50.6 ± 0.4% | 50.7 ± 0.4% | 51.4 ± 0.9% | 52.0 ± 0.6% | 52.2 ± 0.1% | 52.5 ± 0.3% | 52.3 ± 0.5% |
| 32 | 50.5 ± 0.7% | 51.0 ± 0.7% | 51.5 ± 0.7% | 52.0 ± 0.9% | 52.1 ± 0.7% | 52.2 ± 0.8% | 52.4 ± 0.3% |
| 64 | 50.8 ± 0.9% | 51.7 ± 1.0% | 52.5 ± 0.8% | 53.5 ± 1.1% | 53.8 ± 0.9% | 54.1 ± 0.4% | 54.2 ± 0.9% |

### Part B2: Central Subject-Level DP-GD Logistic Regression (25 steps, `mu`-GDP composition)
| `d_sub` | `eps = 1` | `eps = 2` | `eps = 4` | `eps = 8` | `eps = 16` | `eps = inf` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 32 | 50.4 ± 0.4% | 50.7 ± 0.6% | 51.3 ± 0.8% | 51.6 ± 0.5% | 51.9 ± 0.2% | 53.0 ± 0.3% |
| 64 | 50.2 ± 1.0% | 50.7 ± 0.9% | 51.7 ± 1.1% | 53.4 ± 1.1% | 55.0 ± 1.3% | 56.6 ± 1.1% |
| 128 | 50.9 ± 0.2% | 52.0 ± 0.4% | 53.6 ± 0.4% | 55.6 ± 0.5% | 57.1 ± 1.2% | 57.9 ± 0.9% |

## Pilot 07 (P07): Task-Aware Orthonormal PLS vs. PCA + Full Attackers + Multi-K Resampled Fusion

Evaluated with 3 seeds, `delta=1e-5`, three single-trial attackers (`LDA`, `MLP`, `1-NN`), and resampled multi-K fusion (`K in {3, 5, 10}`, 20 blocks/subject = 2,120 blocks). Raw results: `results/pilot_07_task_aware_and_attackers.json`.

| Subspace | `d` | `eps` | MI (%) | LDA-1 (%) | MLP-1 (%) | 1-NN (%) | Fus-3 (%) | Fus-5 (%) | Fus-10 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PCA | 8 | 32 | 49.8 | 10.9 | 7.8 | 3.5 | 25.7 | 36.5 | 51.3 |
| PCA | 8 | inf | 49.0 | 94.4 | 97.7 | 97.9 | 99.1 | 99.7 | 99.9 |
| PLS (Task-Aware) | 8 | 16 | 49.6 | 4.2 | 2.8 | 1.9 | 7.6 | 11.0 | 16.5 |
| PLS (Task-Aware) | 8 | 32 | 50.1 | 8.7 | 6.4 | 3.8 | 18.6 | 27.6 | 41.0 |
| PLS (Task-Aware) | 8 | inf | **67.3** | 89.4 | 93.8 | 95.4 | 97.9 | 98.9 | 99.8 |
| PLS (Task-Aware) | 16 | 32 | 50.5 | 11.1 | 7.9 | 3.5 | 26.8 | 37.9 | 54.6 |
| PLS (Task-Aware) | 16 | inf | **64.1** | 98.2 | 99.2 | 99.2 | 99.8 | 100.0 | 100.0 |

### Roadmap Status
- [x] P01–P05: Deterministic baselines, full-dim & PCA-subspace per-trial DP
- [x] P06: Local Block-Avg DP vs. Central Subject-Level DP-GD
- [x] P07: Task-Aware Orthonormal PLS vs. PCA + Full Attackers + Resampled Multi-K Fusion
- [x] P08: Filter-Bank Tangent-Space DP (4 bands: 4–8, 8–13, 13–20, 20–30 Hz)
- [x] P09: Global-Reference Alignment (zero subject EA leakage) + SVM-RBF

## Pilot 08 (P08): Filter-Bank Tangent-Space DP (4 Bands)

Evaluated across 4 sub-bands (`4–8`, `8–13`, `13–20`, `20–30 Hz`), 3 seeds, `delta=1e-5`, and resampled fusion (20 blocks/subject). Raw results: `results/pilot_08_filterbank_dp.json`.

| `d_total` | `eps` | MI (%) | FB-ID1 (%) | FB-Fus5 (%) | FB-Fus10 (%) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 32 (8/band) | 32 | 48.2 ± 2.2 | 9.4 | 32.6 | 48.6 |
| 32 (8/band) | 64 | 48.4 ± 2.1 | 25.8 | 65.6 | 76.9 |
| 32 (8/band) | inf | 56.2 ± 0.0 | 99.1 | 100.0 | 100.0 |
| 64 (16/band) | 32 | 49.9 ± 0.6 | 9.3 | 32.0 | 46.9 |
| 64 (16/band) | 64 | 50.0 ± 0.3 | 27.5 | 67.7 | 78.5 |
| 64 (16/band) | inf | 59.6 ± 0.0 | 98.9 | 100.0 | 100.0 |

## Pilot 10 (P10): Cross-Session Evaluation on BCI Competition IV-2a (`BNCI2014_001`)

Evaluated across separate recording sessions (`0train -> 1test`, 9 subjects, 22 channels, `d=253`, ID chance `11.1%`, 3 seeds, `delta=1e-5`), reporting both closed-set ID and verification EER. Raw results: `results/pilot_10_bci2a_cross_session.json`.

| `d_sub` | `eps` | MI (%) | ID-1 (%) | EER (%) | Fus-5 (%) | Fus-10 (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 16 | 4 | 52.4 ± 0.2 | 11.7 | 49.8 | 13.3 | 11.7 |
| 16 | 16 | 59.1 ± 1.3 | 13.8 | 47.5 | 15.4 | 18.3 |
| 16 | 32 | 64.4 ± 1.4 | 16.0 | 45.1 | 19.5 | 24.6 |
| 16 | inf | 78.1 ± 0.0 | 25.9 | 37.3 | 37.8 | 50.7 |
| 253 | 32 | 54.4 ± 0.5 | 11.7 | 49.5 | 11.4 | 13.6 |
| 253 | inf | 76.5 ± 0.0 | 34.4 | 34.3 | 52.1 | 63.5 |

## Pilot 11 (P11): End-to-End Subject-Level DP-SGD with GroupNorm EEGNet

Strictly **End-to-End Subject-Level DP** (per-trial standardization only; no EA, no PCA, GroupNorm instead of BatchNorm; 5-fold subject-disjoint CV, `delta=1e-5`, 35 full-batch subject-level steps). Raw results: `results/pilot_11_eegnet_subject_dpsgd.json`.

| Subject-Level `eps` | Cross-Subject MI Accuracy (%) |
| :---: | :---: |
| 2.0 | **68.2 ± 4.1** |
| 4.0 | **75.3 ± 3.1** |
| 8.0 | **77.4 ± 1.9** |
| 16.0 | **79.2 ± 0.9** |
| inf (No DP) | 82.1 ± 1.1 |

## Pilot 12 (P12): Task-Preserving Anisotropic Identity-Subspace Noise (`TP-ANP`)

Injecting anisotropic noise strictly orthogonal to the training MI direction (`d=128`) still fails to preserve MI (`50.2–51.5%`) once noise is strong enough to suppress 10-trial fusion (`Fus10 = 1.6–7.0%`). Raw results: `results/pilot_12_anisotropic_solution.json`.

## Research Line & Companion Audit Paper (BSPC)

This repository is the theoretical and methodological follow-up to our empirical privacy audit:

- **Companion Paper (Part I — Audit):** *Auditing EEG Brainprint Privacy Defenses: Multi-Seed Evaluation, Covariance Geometry, and Adaptive Attackers* (submitted to *Biomedical Signal Processing and Control (BSPC)*, Dec 23, 2026; preliminary conference version at ICB14).
- **Repository (Submission Tag):** [eg-brainprint-privacy-audit (`v1.0-bspc-submission`)](https://github.com/mohammadfekri100-svg/eg-brainprint-privacy-audit/tree/v1.0-bspc-submission)
- **Mendeley Data DOI (Reserved):** `10.17632/dyn76zgvmh.1`

### Relationship Between the Two Works
- **Part I (`eg-brainprint-privacy-audit`)** intentionally focuses strictly on *auditing* existing EEG brainprint privacy defenses across PhysioNet EEGMMIDB ($N=106$) and cross-session Lee2019_MI ($N=54$), demonstrating via Log-Euclidean covariance diagnostics, matched-nMSE/scalar noise controls, adaptive filter-bank attackers (`FB-Cov-LDA`, $K=10$ fusion), and 27 $(\lambda, \mu)$ ablations that neural-only evaluations overestimate privacy and second-order covariance leakage persists.
- **Part II (`eeg-riemannian-privacy`, this repo)** builds directly on those baselines and the `v1.0-bspc-submission` audit to establish formal information-theoretic local-DP ceilings ($\mathrm{Acc}_{\mathrm{MI}} \le \Phi(\mu/2)$), evaluate Riemannian/SPD tangent-space DP mechanisms (including cross-session BCI-IV 2a and filter-bank/anisotropic attacks), and demonstrate an end-to-end subject-level DP-SGD solution with GroupNorm EEGNet.
