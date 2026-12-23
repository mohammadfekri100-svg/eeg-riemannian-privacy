#!/usr/bin/env python3
"""
P03: Multi-Band Task-Preserving Geodesic Shrinkage on SPD Manifolds.
- Uses exact-reconstruction FFT band partitioning (sum_b X^(b) == X).
- Applies per-band SPD geodesic shrinkage (starting from EA) and reconstructs time-domain EEG.
- Atomic per-row JSON checkpointing.
"""
import argparse
import datetime as dt
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.decomposition import PCA


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def spd_log_and_cov_batched(X: np.ndarray, eps: float = 1e-4):
    X64 = X.astype(np.float64)
    X64 = X64 - X64.mean(axis=2, keepdims=True)
    N, C, T = X64.shape
    covs = np.einsum("nct,ndt->ncd", X64, X64) / max(T - 1, 1)
    tr = np.trace(covs, axis1=1, axis2=2) / C
    eye = np.eye(C, dtype=np.float64)[None, :, :]
    covs = (1.0 - eps) * covs + (eps * np.maximum(tr, 1e-8))[:, None, None] * eye

    vals, Q = np.linalg.eigh(covs)
    vals = np.clip(vals, 1e-10, None)
    logC = np.einsum("nij,nj,nkj->nik", Q, np.log(vals), Q)

    iu = np.triu_indices(C)
    w = np.ones(len(iu[0]), dtype=np.float64)
    w[iu[0] != iu[1]] = np.sqrt(2.0)
    vecs = logC[:, iu[0], iu[1]] * w[None, :]
    return covs, vecs


def unvec_sym(vecs: np.ndarray, C: int) -> np.ndarray:
    N = vecs.shape[0]
    iu = np.triu_indices(C)
    w = np.ones(len(iu[0]), dtype=np.float64)
    w[iu[0] != iu[1]] = np.sqrt(2.0)
    mats = np.zeros((N, C, C), dtype=np.float64)
    scaled = vecs / w[None, :]
    mats[:, iu[0], iu[1]] = scaled
    mats[:, iu[1], iu[0]] = scaled
    return mats


def reconstruct_signals_batched(X: np.ndarray, C_orig: np.ndarray, Z_new: np.ndarray) -> np.ndarray:
    N, C, _ = X.shape
    S_new = unvec_sym(Z_new, C)
    v_o, Q_o = np.linalg.eigh(C_orig)
    v_o = np.clip(v_o, 1e-10, None)
    inv_sqrt_o = np.einsum("nij,nj,nkj->nik", Q_o, 1.0 / np.sqrt(v_o), Q_o)

    v_n, Q_n = np.linalg.eigh(S_new)
    v_n = np.clip(v_n, -20.0, 20.0)
    sqrt_n = np.einsum("nij,nj,nkj->nik", Q_n, np.exp(0.5 * v_n), Q_n)

    M = np.einsum("nij,njk->nik", sqrt_n, inv_sqrt_o)
    return np.einsum("nij,njt->nit", M, X.astype(np.float64)).astype(np.float32)


def fit_task_subspace(Z_tr: np.ndarray, y_mi_tr: np.ndarray, k: int, pca_dim: int = 256):
    mean_z = Z_tr.mean(axis=0, keepdims=True)
    if k <= 0:
        return mean_z, np.zeros((Z_tr.shape[1], 0), dtype=np.float64)

    Zc = Z_tr - mean_z
    pdim = min(pca_dim, Zc.shape[0] - 1, Zc.shape[1])
    pca = PCA(n_components=pdim, svd_solver="randomized", random_state=42)
    Zp = pca.fit_transform(Zc)

    c0, c1 = np.unique(y_mi_tr)[:2]
    z0, z1 = Zp[y_mi_tr == c0], Zp[y_mi_tr == c1]
    scores = ((z1.mean(axis=0) - z0.mean(axis=0)) ** 2) / (z0.var(axis=0) + z1.var(axis=0) + 1e-10)
    top_idx = np.argsort(scores)[::-1][: min(k, pdim)]
    return mean_z, pca.components_[top_idx].T


def fft_band_partition(X: np.ndarray, fs: float, edges=(0.0, 8.0, 12.0, 16.0, 22.0, 30.0, 40.0, 80.1)):
    """Exact-reconstruction frequency partition: sum(bands) == X."""
    T = X.shape[-1]
    freqs = np.fft.rfftfreq(T, d=1.0 / fs)
    Xf = np.fft.rfft(X.astype(np.float64), axis=-1)
    subbands = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (freqs >= lo) & (freqs < hi)
        if not np.any(mask):
            continue
        Xb = np.fft.irfft(Xf * mask[None, None, :], n=T, axis=-1).astype(np.float32)
        subbands.append(((lo, hi), Xb))
    return subbands


def extract_fb_log_cov_fast(X: np.ndarray, fs: float = 160.0,
                            bands=((8, 12), (12, 16), (16, 22), (22, 30))):
    feats = []
    X64 = X.astype(np.float64)
    for lo, hi in bands:
        sos = butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
        Xf = sosfiltfilt(sos, X64, axis=-1)
        _, z = spd_log_and_cov_batched(Xf)
        feats.append(z)
    return np.concatenate(feats, axis=1)


def evaluate_all(jc, X_tr, X_te, y_mi_tr, y_mi_te, y_id_tr, y_id_te, fs: float, fb_pca_dim: int = 256):
    t0 = time.time()
    _, f_tr = spd_log_and_cov_batched(X_tr)
    _, f_te = spd_log_and_cov_batched(X_te)
    mi_acc = jc.eval_lda(f_tr, y_mi_tr, f_te, y_mi_te)
    cov_id = jc.eval_lda(f_tr, y_id_tr, f_te, y_id_te)

    fb_tr = extract_fb_log_cov_fast(X_tr, fs=fs)
    fb_te = extract_fb_log_cov_fast(X_te, fs=fs)
    pca_fb = PCA(n_components=min(fb_pca_dim, fb_tr.shape[0] - 1, fb_tr.shape[1]),
                 svd_solver="randomized", random_state=42)
    fb_id = jc.eval_lda(pca_fb.fit_transform(fb_tr), y_id_tr, pca_fb.transform(fb_te), y_id_te)

    return {
        "mi_logcov_lda": float(mi_acc),
        "id_cov_lda": float(cov_id),
        "id_fbcov_pca256_lda": float(fb_id),
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rl-cache", required=True)
    ap.add_argument("--journal-core-dir", default="/content/eg-brainprint-privacy-audit/scripts")
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--ks", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.95, 1.0])
    ap.add_argument("--fs", type=float, default=160.0)
    ap.add_argument("--out-json", default="results/pilot_03_multiband_geodesic_shrinkage.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.journal_core_dir)))
    import journal_core as jc

    out_path = Path(args.out_json)
    Xs_base, Y_MI, Y_ID, n_id, _, test_hash = jc.load_runlevel_trial_split(Path(args.rl_cache), args.split_seed)
    X_tr_raw, X_te_raw = Xs_base["tr"], Xs_base["te"]
    y_mi_tr, y_mi_te = Y_MI["tr"], Y_MI["te"]
    y_id_tr, y_id_te = Y_ID["tr"], Y_ID["te"]
    print(f"Loaded split: tr={X_tr_raw.shape}, te={X_te_raw.shape}, subjects={n_id}", flush=True)

    payload = {
        "meta": {
            "experiment": "pilot_03_multiband_geodesic_shrinkage",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "source_cache": str(args.rl_cache),
            "split_seed": args.split_seed,
            "test_hash": str(test_hash),
            "ks": args.ks,
            "alphas": args.alphas,
            "fb_cov_pca_dim": 256,
        },
        "status": "running",
        "rows": [],
    }
    atomic_write_json(out_path, payload)

    # Start from EA
    Xs_ea = {"tr": X_tr_raw.copy(), "te": X_te_raw.copy()}
    jc.ea_inplace(Xs_ea, Y_ID)
    X_tr_ea, X_te_ea = Xs_ea["tr"], Xs_ea["te"]

    print("[1/2] Precomputing FFT sub-bands and per-band SPD tangent vectors...", flush=True)
    bands_tr = fft_band_partition(X_tr_ea, args.fs)
    bands_te = fft_band_partition(X_te_ea, args.fs)
    band_cache = []
    for (rng, Xb_tr), (_, Xb_te) in zip(bands_tr, bands_te):
        Cb_tr, Zb_tr = spd_log_and_cov_batched(Xb_tr)
        Cb_te, Zb_te = spd_log_and_cov_batched(Xb_te)
        band_cache.append((rng, Xb_tr, Xb_te, Cb_tr, Zb_tr, Cb_te, Zb_te))
    print(f"  Prepared {len(band_cache)} sub-bands.", flush=True)

    print("[2/2] Running Multi-Band Geodesic Shrinkage sweep...", flush=True)
    for k in args.ks:
        # Precompute per-band task projections for this k
        proj_cache = []
        for (rng, Xb_tr, Xb_te, Cb_tr, Zb_tr, Cb_te, Zb_te) in band_cache:
            mean_z, V = fit_task_subspace(Zb_tr, y_mi_tr, k=k, pca_dim=256)
            dZ_tr, dZ_te = Zb_tr - mean_z, Zb_te - mean_z
            par_tr = (dZ_tr @ V) @ V.T
            par_te = (dZ_te @ V) @ V.T
            proj_cache.append((Xb_tr, Xb_te, Cb_tr, Cb_te, mean_z, par_tr, dZ_tr - par_tr, par_te, dZ_te - par_te))

        for alpha in args.alphas:
            X_tr_sum = np.zeros_like(X_tr_ea, dtype=np.float32)
            X_te_sum = np.zeros_like(X_te_ea, dtype=np.float32)
            for (Xb_tr, Xb_te, Cb_tr, Cb_te, mean_z, par_tr, perp_tr, par_te, perp_te) in proj_cache:
                Z_tr_new = mean_z + par_tr + (1.0 - alpha) * perp_tr
                Z_te_new = mean_z + par_te + (1.0 - alpha) * perp_te
                X_tr_sum += reconstruct_signals_batched(Xb_tr, Cb_tr, Z_tr_new)
                X_te_sum += reconstruct_signals_batched(Xb_te, Cb_te, Z_te_new)

            res = evaluate_all(jc, X_tr_sum, X_te_sum, y_mi_tr, y_mi_te, y_id_tr, y_id_te, args.fs)
            row = {"method": f"EA+MBGeoShrink-k{k}-a{alpha}", "k": k, "alpha": alpha, **res}
            payload["rows"].append(row)
            atomic_write_json(out_path, payload)
            print(f"  {row['method']}: MI={res['mi_logcov_lda']:.2f} | Cov={res['id_cov_lda']:.2f} | FB-Cov256={res['id_fbcov_pca256_lda']:.2f} ({res['elapsed_sec']}s)", flush=True)

    payload["status"] = "completed"
    atomic_write_json(out_path, payload)
    print(f"\nDone. Saved to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
