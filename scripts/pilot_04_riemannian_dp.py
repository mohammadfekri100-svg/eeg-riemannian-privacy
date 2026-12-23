#!/usr/bin/env python3
"""
P04: Clipped Tangent-Space Analytic Gaussian DP vs Matched Isotropic Time-Domain Noise.
CPU-only, BLAS-accelerated, atomic & resumable JSON.
"""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


def logcov_vec_blas(X: np.ndarray, eps_reg: float = 1e-5, chunk: int = 256) -> np.ndarray:
    C = X.shape[1]
    iu = np.triu_indices(C)
    sc = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    eye = np.eye(C, dtype=np.float64)[None, :, :]
    out = []
    for i in range(0, len(X), chunk):
        A = X[i : i + chunk].astype(np.float64)
        A -= A.mean(axis=2, keepdims=True)
        S = (A @ A.swapaxes(1, 2)) / max(A.shape[2] - 1, 1)
        tr = np.trace(S, axis1=1, axis2=2)[:, None, None]
        S = S + (eps_reg * np.maximum(tr, 1e-8) / C) * eye
        w, V = np.linalg.eigh(S)
        L = (V * np.log(np.maximum(w, 1e-12))[:, None, :]) @ V.swapaxes(1, 2)
        out.append((L[:, iu[0], iu[1]] * sc).astype(np.float32))
    return np.concatenate(out, axis=0)


# ---------- Exact DP accounting (Analytic Gaussian & mu-GDP) ----------
def delta_gdp(eps: float, mu: float) -> float:
    return float(norm.cdf(-eps / mu + mu / 2.0) - np.exp(eps + norm.logcdf(-eps / mu - mu / 2.0)))


def sigma_for(eps: float, delta: float, sens: float) -> float:
    if np.isinf(eps):
        return 0.0
    return float(brentq(lambda s: delta_gdp(eps, sens / s) - delta, 1e-6 * sens, 1e6 * sens))


def eps_composed(sigma: float, sens: float, K: int, delta: float) -> float:
    if sigma == 0.0:
        return float("inf")
    mu = np.sqrt(K) * sens / sigma
    return float(brentq(lambda e: delta_gdp(e, mu) - delta, 1e-9, 1e4))


# ---------- Adaptive attackers (trained on defended features) ----------
def attack_all(Ztr, Zte, str_, ste, mtr, mte, K: int, seed: int) -> dict:
    sc = StandardScaler().fit(Ztr)
    A, B = sc.transform(Ztr), sc.transform(Zte)
    r = {}

    lda = LDA(solver="lsqr", shrinkage="auto").fit(A, str_)
    r["id_cov_lda"] = float(100.0 * lda.score(B, ste))

    pca = PCA(256, svd_solver="randomized", random_state=seed).fit(A)
    Ap, Bp = pca.transform(A), pca.transform(B)
    mlp = MLPClassifier((256,), max_iter=200, early_stopping=True, random_state=seed).fit(Ap, str_)
    r["id_mlp"] = float(100.0 * mlp.score(Bp, ste))
    r["id_knn1"] = float(100.0 * KNeighborsClassifier(1).fit(Ap, str_).score(Bp, ste))

    # Oracle-linked K-trial fusion
    rng = np.random.default_rng(seed)
    hits = n = 0
    for s in np.unique(ste):
        idx = rng.permutation(np.where(ste == s)[0])
        for j in range(0, len(idx) - K + 1, K):
            hits += int(lda.predict(B[idx[j : j + K]].mean(0, keepdims=True))[0] == s)
            n += 1
    r[f"id_cov_lda_fusion{K}"] = float(100.0 * hits / max(n, 1))

    mi = LDA(solver="lsqr", shrinkage="auto").fit(A, mtr)
    r["mi_logcov_lda"] = float(100.0 * mi.score(B, mte))
    return r


# ---------- Matched isotropic time-domain noise ----------
def rel_distortion(Xsub, Zsub, s: float, rng) -> float:
    sd = Xsub.std(axis=(1, 2), keepdims=True)
    Zn = logcov_vec_blas(Xsub + s * sd * rng.standard_normal(Xsub.shape).astype(np.float32))
    return float(((Zn - Zsub) ** 2).sum(1).mean() / (Zsub ** 2).sum(1).mean())


def match_scale(Xsub, Zsub, target: float, seed: int):
    lo, hi = -3.0, 3.0
    g = lambda ls: rel_distortion(Xsub, Zsub, 10 ** ls, np.random.default_rng(seed)) - target
    if g(hi) < 0:
        return 10 ** hi, False
    if g(lo) > 0:
        return 10 ** lo, False
    return float(10 ** brentq(g, lo, hi, xtol=1e-2)), True


def write_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rl-cache", required=True)
    ap.add_argument("--journal-core-dir", default="/content/eg-brainprint-privacy-audit/scripts")
    ap.add_argument("--out", default="results/pilot_04_riemannian_dp.json")
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--seeds", default="42,123,456")
    ap.add_argument("--eps", default="1,2,4,8,16,32,inf")
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--clip-q", type=float, default=50.0)
    ap.add_argument("--fusion-K", type=int, default=10)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.journal_core_dir)))
    import journal_core as jc

    out = Path(args.out)
    res = json.loads(out.read_text()) if out.exists() else {
        "meta": {
            "experiment": "pilot_04_riemannian_dp",
            "cache": str(args.rl_cache),
            "split_seed": args.split_seed,
            "delta": args.delta,
            "clip_percentile": args.clip_q,
            "K_fusion": args.fusion_K,
            "unit": "replace-one-trial, L2 sensitivity 2R, per-trial independent Gaussian noise (Analytic Gaussian / mu-GDP)",
            "caveats": [
                "EA matrices fit on subject data (not DP)",
                "R chosen from train data (not DP)",
                "split fixed; seeds vary noise and classifier init only",
            ],
        },
        "status": "running",
        "rows": [],
    }
    done = {(r["method"], r["eps"], r["seed"]) for r in res["rows"]}

    t0 = time.time()
    Xs, Y_MI, Y_ID, n_id, _, _ = jc.load_runlevel_trial_split(Path(args.rl_cache), args.split_seed)
    jc.ea_inplace(Xs, Y_ID)
    Etr, Ete = Xs["tr"], Xs["te"]
    str_, ste = Y_ID["tr"], Y_ID["te"]
    mtr, mte = Y_MI["tr"], Y_MI["te"]

    Ztr, Zte = logcov_vec_blas(Etr), logcov_vec_blas(Ete)
    R = float(np.percentile(np.linalg.norm(Ztr, axis=1), args.clip_q))
    clip = lambda Z: Z * np.minimum(1.0, R / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12))
    Ctr, Cte = clip(Ztr), clip(Zte)
    sens, d = 2.0 * R, Ztr.shape[1]
    ms = float((Ctr ** 2).sum(1).mean())
    print(f"[setup] n_id={n_id} d={d} R={R:.3f} sens={sens:.3f} mean||z_clip||^2={ms:.2f} ({time.time()-t0:.1f}s)", flush=True)

    sub = np.random.default_rng(0).choice(len(Etr), min(400, len(Etr)), replace=False)

    for seed in [int(s) for s in args.seeds.split(",")]:
        for e in args.eps.split(","):
            eps = float(e)
            sig = sigma_for(eps, args.delta, sens)
            info = {
                "sigma": sig,
                "R": R,
                "eps_per_trial": eps,
                "eps_composed": {str(K): eps_composed(sig, sens, K, args.delta) for K in (1, 3, 10)},
                "noise_norm_over_R": float(sig * np.sqrt(d) / R),
                "target_rel_distortion": float((sig ** 2) * d / ms),
            }
            if ("TangentDP", eps, seed) not in done:
                t1 = time.time()
                rng = np.random.default_rng(seed * 1000 + int(min(eps, 999)))
                Ztr_d = Ctr + sig * rng.standard_normal(Ctr.shape).astype(np.float32)
                Zte_d = Cte + sig * rng.standard_normal(Cte.shape).astype(np.float32)
                row = {"method": "TangentDP", "eps": eps, "seed": seed, **info,
                       **attack_all(Ztr_d, Zte_d, str_, ste, mtr, mte, args.fusion_K, seed)}
                res["rows"].append(row)
                write_atomic(out, res)
                summary = {k: round(v, 1) for k, v in row.items() if k.startswith(("id_", "mi_"))}
                print(f"[TangentDP eps={e} seed={seed} | noise/R={info['noise_norm_over_R']:.2f} | {time.time()-t1:.1f}s] {summary}", flush=True)

            if ("MatchedIsoTime", eps, seed) not in done and not np.isinf(eps):
                t1 = time.time()
                s_, ok = match_scale(Etr[sub], Ztr[sub], info["target_rel_distortion"], seed)
                rng = np.random.default_rng(seed * 1000 + 7)
                nz = lambda X: X + s_ * X.std(axis=(1, 2), keepdims=True) * rng.standard_normal(X.shape).astype(np.float32)
                Ztr_n, Zte_n = logcov_vec_blas(nz(Etr)), logcov_vec_blas(nz(Ete))
                row = {"method": "MatchedIsoTime", "eps": eps, "seed": seed, "noise_scale": s_,
                       "distortion_match_reached": ok, "target_rel_distortion": info["target_rel_distortion"],
                       **attack_all(Ztr_n, Zte_n, str_, ste, mtr, mte, args.fusion_K, seed)}
                res["rows"].append(row)
                write_atomic(out, res)
                summary = {k: round(v, 1) for k, v in row.items() if k.startswith(("id_", "mi_"))}
                print(f"[MatchedIsoTime eps={e} seed={seed} | ok={ok} s={s_:.2f} | {time.time()-t1:.1f}s] {summary}", flush=True)

    res["status"] = "completed"
    write_atomic(out, res)

    print("\n=== Summary: mean +- SD over seeds ===")
    for m in ("TangentDP", "MatchedIsoTime"):
        for e in args.eps.split(","):
            rs = [r for r in res["rows"] if r["method"] == m and r["eps"] == float(e)]
            if len(rs) >= 1:
                ks = [k for k in rs[0] if k.startswith(("id_", "mi_"))]
                if len(rs) > 1:
                    txt = ", ".join(f"{k}={np.mean([r[k] for r in rs]):.1f}+-{np.std([r[k] for r in rs], ddof=1):.1f}" for k in ks)
                else:
                    txt = ", ".join(f"{k}={rs[0][k]:.1f}" for k in ks)
                print(f"{m:15s} eps={e:<4s} | {txt}")


if __name__ == "__main__":
    main()
