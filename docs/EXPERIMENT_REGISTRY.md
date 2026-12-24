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
| D01 | Colab inline diagnostic (P02 eps/alpha + P03 eigenspectrum) | Colab CPU | stdout | Check P02 cliff at alpha in {0.99,0.999,1.0}, eps in {1e-6,1e-4,1e-2}; P03 8-12 Hz effective rank | Done (Verified P03 rank=20.1 & P02 1% residual sensitivity) |
| P04 | scripts/pilot_04_riemannian_dp.py | Colab CPU | results/pilot_04_riemannian_dp.json | Path A: Analytic Gaussian TangentDP (replace-one-trial, clip R=p50, mu-GDP K=1/3/10) vs MatchedIsoTime; adaptive LDA/MLP/1-NN/Fusion10 | Smoke Test Passed (eps=inf: 66.6/97.0; eps=8: chance, noise/R=54.75); Full 3-Seed Next |
| P05 | scripts/pilot_05_subspace_dp.py | Colab CPU | results/pilot_05_subspace_dp.json | PCA-subspace DP (d_sub in {8,16,32,64}, eps in {0.5..32,inf}, 3 seeds), subject-level bootstrap 95% CI, 28/28 DP distinguishing sanity checks | Done (No safe window: MI<=52% for eps<=32 while Fusion-10 reaches 28.9% at d=64, eps=32) |
| P06 | scripts/pilot_06_cross_session_neural.py *(optional)* | Colab GPU | results/pilot_06_cross_session_neural.json | Cross-session Lee evaluation & EEGNet utility comparison with Paper #1 | Optional |
| ART | scripts/build_paper2_artifacts.py *(planned)* | Local Mac | figures/ + tables/ | Generate Paper #2 tables (T1-T8) and figures (F1-F8) per docs/PAPER2_ROADMAP.md | Planned |
