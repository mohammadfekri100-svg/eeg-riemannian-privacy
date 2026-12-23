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

### Next Step: Pilot 02 — Task-Preserving Geodesic Shrinkage
Invert the mechanism: start from aligned covariances (`EA`), retain a compact task-informative subspace (`k`), and shrink the complementary subspace (`d - k`) toward the Fréchet mean across frequency bands to trace the true Privacy–Utility curve.

- `docs/EXPERIMENT_REGISTRY.md` — Master log of scripts, notebooks, data contracts, and output schemas.
