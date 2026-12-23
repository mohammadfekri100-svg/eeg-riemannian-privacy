# Experiment, Code & Output Registry (Paper #2)

## 1. Data & Processing Contract
- Primary Cache (Drive): /content/drive/MyDrive/runlevel_cache.npz
- Split Seed: 42 | Sampling Rate: 160.0 Hz (EEGMMIDB)
- FB-Cov-LDA Bands: 8-12, 12-16, 16-22, 22-30 Hz (4th-order Butterworth)
- Tangent Space: Log-Euclidean (eigh floor 1e-10, sqrt(2) off-diagonal scaling)
- Atomic Output: Every script writes JSON via tempfile + fsync + os.replace after each row.

## 2. Script & Notebook Registry
| ID | Script | Env | Output | Key Specs | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| P01 | scripts/pilot_01_tangent_subspace_removal.py | Colab CPU | results/pilot_01_tangent_subspace_removal.json | Raw vs EA vs TanProj (pca_dim=256, r=16..96, Plain & MIprot) | Done (No-Go) |
| P02 | scripts/pilot_02_geodesic_shrinkage.py | Colab CPU | results/pilot_02_geodesic_shrinkage.json | EA + retain task subspace k in {0,4,16} + shrink d-k (alpha=0.5..1.0); FB-Cov PCA-256 | Done (Partial Go: Cov=27.92%, FB-Cov=99.81%) |
| P03 | scripts/pilot_03_multiband_geodesic_shrinkage.py | Colab CPU | results/pilot_03_multiband_geodesic_shrinkage.json | 7-band FFT per-band geodesic shrinkage (k=4,16, a=1.0) | Done (No-Go: MI=49.9%, FB-Cov=97.7%) |

## 3. Standard JSON Schema
Top-level keys: meta, status (running | completed | partial_runtime_disconnect), verdict (optional), rows.
