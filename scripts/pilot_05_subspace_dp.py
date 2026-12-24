#!/usr/bin/env python3
"""P05: PCA-subspace tangent DP, per-subject accuracies (bootstrap CI), empirical distinguishing test.
CPU only. Atomic, resumable. Verify with --smoke first:
  python3 scripts/pilot_05_subspace_dp.py --cache runlevel_cache.npz --smoke
  python3 scripts/pilot_05_subspace_dp.py --cache runlevel_cache.npz
"""
import argparse, json, os, tempfile, time
import numpy as np
from pathlib import Path
from scipy.stats import norm, beta
from scipy.optimize import brentq
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier

ap = argparse.ArgumentParser()
ap.add_argument("--cache", required=True)
ap.add_argument("--keys", default="Xtr,Xte,sub_tr,sub_te,mi_tr,mi_te")
ap.add_argument("--out", default="results/pilot_05_subspace_dp.json")
ap.add_argument("--persubj", default="results/pilot_05_per_subject.npz")
ap.add_argument("--dsub", default="8,16,32,64")
ap.add_argument("--eps", default="0.5,1,2,4,8,16,32,inf")
ap.add_argument("--seeds", default="42,123,456")
ap.add_argument("--delta", type=float, default=1e-5)
ap.add_argument("--clip_q", type=float, default=50.0)
ap.add_argument("--fusion_K", type=int, default=10)
ap.add_argument("--n_boot", type=int, default=2000)
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
if args.smoke:
    args.seeds, args.dsub, args.eps = "42", "16", "4,inf"

D = np.load(args.cache, allow_pickle=True)
req_keys = args.keys.split(",")
if all(k in D.files for k in req_keys):
    Xtr, Xte, str_, ste, mtr, mte = [D[k] for k in req_keys]
elif all(k in D.files for k in ("X", "y_id", "y_mi")):
    X_all, y_id, y_mi = D["X"], np.asarray(D["y_id"]).astype(int), np.asarray(D["y_mi"]).astype(int)
    rng_sp = np.random.default_rng(42)
    tr_mask = np.zeros(len(y_id), dtype=bool)
    for sid in np.unique(y_id):
        idx = np.where(y_id == sid)[0]
        rng_sp.shuffle(idx)
        tr_mask[idx[: int(0.7 * len(idx))]] = True
    Xtr, Xte = X_all[tr_mask], X_all[~tr_mask]
    str_, ste = y_id[tr_mask], y_id[~tr_mask]
    mtr, mte = y_mi[tr_mask], y_mi[~tr_mask]
else:
    raise KeyError(f"Unexpected npz keys: {D.files}. Pass --keys explicitly.")

str_, ste, mtr, mte = [np.asarray(a).astype(int) for a in (str_, ste, mtr, mte)]
C = Xtr.shape[1]; EPS_REG = 1e-5
SUBJ = np.unique(ste)


def ea_fit(X, y):
    Ws = {}
    for s in np.unique(y):
        A = X[y == s].astype(np.float64)
        R = np.einsum("nct,ndt->cd", A, A) / (len(A) * A.shape[2])
        R += EPS_REG * np.trace(R) / C * np.eye(C)
        w, V = np.linalg.eigh(R); Ws[s] = (V * w ** -0.5) @ V.T
    return Ws


def ea_apply(X, y, Ws):
    out = np.empty(X.shape, np.float32)
    for s in np.unique(y):
        m = y == s; out[m] = np.einsum("cd,ndt->nct", Ws[s], X[m].astype(np.float64)).astype(np.float32)
    return out


IU = np.triu_indices(C); SC = np.where(IU[0] == IU[1], 1.0, np.sqrt(2.0))


def logcov_vec(X, chunk=256):
    out = []
    for i in range(0, len(X), chunk):
        A = X[i:i + chunk].astype(np.float64)
        S = np.einsum("nct,ndt->ncd", A, A) / A.shape[2]
        S = S + EPS_REG * np.trace(S, axis1=1, axis2=2)[:, None, None] / C * np.eye(C)
        w, V = np.linalg.eigh(S)
        L = (V * np.log(np.maximum(w, 1e-12))[:, None, :]) @ V.transpose(0, 2, 1)
        out.append((L[:, IU[0], IU[1]] * SC).astype(np.float32))
    return np.concatenate(out)


def delta_gdp(eps, mu):
    return float(norm.cdf(-eps / mu + mu / 2.0) - np.exp(eps + norm.logcdf(-eps / mu - mu / 2.0)))


def sigma_for(eps, delta, sens):
    if np.isinf(eps): return 0.0
    return float(brentq(lambda s: delta_gdp(eps, sens / s) - delta, 1e-6 * sens, 1e6 * sens))


def per_subject(pred, y):
    return np.array([(pred[y == s] == s).mean() * 100 for s in SUBJ])


def attack(Ztr, Zte, seed):
    sc = StandardScaler().fit(Ztr); A, B = sc.transform(Ztr), sc.transform(Zte)
    ps, sc_ = {}, {}
    lda = LDA(solver="lsqr", shrinkage="auto").fit(A, str_)
    ps["id_lda"] = per_subject(lda.predict(B), ste)
    mlp = MLPClassifier((256,), max_iter=200, early_stopping=True, random_state=seed).fit(A, str_)
    ps["id_mlp"] = per_subject(mlp.predict(B), ste)
    ps["id_knn1"] = per_subject(KNeighborsClassifier(1).fit(A, str_).predict(B), ste)
    rng = np.random.default_rng(seed); K = args.fusion_K; pred, true = [], []
    for s in SUBJ:
        idx = rng.permutation(np.where(ste == s)[0])
        for j in range(0, len(idx) - K + 1, K):
            pred.append(lda.predict(B[idx[j:j + K]].mean(0, keepdims=True))[0]); true.append(s)
    pred, true = np.array(pred), np.array(true)
    ps["id_lda_fusion"] = np.array([(pred[true == s] == s).mean() * 100 if (true == s).any() else np.nan for s in SUBJ])
    sc_["mi_lda"] = 100.0 * LDA(solver="lsqr", shrinkage="auto").fit(A, mtr).score(B, mte)
    return ps, sc_


def boot_ci(v, rng):
    v = v[~np.isnan(v)]
    b = v[rng.integers(0, len(v), (args.n_boot, len(v)))].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def distinguishing(sigma, sens, d, eps, delta, seed, n=20000):
    if sigma == 0: return None
    rng = np.random.default_rng(seed)
    t0 = rng.standard_normal(n) * sigma
    t1 = sens + rng.standard_normal(n) * sigma
    best = 0.0
    for th in np.quantile(np.concatenate([t0, t1]), np.linspace(0.02, 0.98, 49)):
        fpr_k, fnr_k = int((t0 > th).sum()), int((t1 <= th).sum())
        fpr_hi = beta.ppf(0.975, fpr_k + 1, n - fpr_k)
        tpr_lo = 1.0 - beta.ppf(0.975, fnr_k + 1, n - fnr_k)
        if fpr_hi > 0 and tpr_lo > delta:
            best = max(best, float(np.log(max((tpr_lo - delta) / fpr_hi, 1e-12))))
    return {"nominal_eps": eps, "empirical_eps_lower_bound": float(best), "n": n,
            "consistent": bool(best <= eps + 1e-9),
            "note": "tests Gaussian mechanism only (not clipping/PCA); pass = no violation found"}


def write_atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent); os.close(fd)
    with open(tmp, "w") as f: json.dump(obj, f, indent=2); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def main():
    out, pp = Path(args.out), Path(args.persubj)
    res = json.loads(out.read_text()) if out.exists() else {
        "meta": {"experiment": "pilot_05_subspace_dp", "delta": args.delta, "clip_percentile": args.clip_q,
                 "unit": "replace-one-trial; each trial released once => per-trial (eps,delta); NO composition across different trials",
                 "subject_level": "group privacy upper bound only: eps_group = n*eps (conservative)",
                 "non_dp_components": ["EA fit on subject data", "PCA fit on train data", "R chosen from train data"],
                 "ci": "subject bootstrap of per-subject accuracy (n_boot=%d); SD over seeds is NOT a CI" % args.n_boot},
        "status": "running", "rows": [], "dp_sanity": []}
    done = {(r["dsub"], r["eps"], r["seed"]) for r in res["rows"]}
    store = dict(np.load(pp)) if pp.exists() else {}

    Ws = ea_fit(Xtr, str_); Ztr = logcov_vec(ea_apply(Xtr, str_, Ws)); Zte = logcov_vec(ea_apply(Xte, ste, Ws))
    n_per = np.array([(ste == s).sum() for s in SUBJ])
    print(f"[setup] d={Ztr.shape[1]} subjects={len(SUBJ)} test trials/subj: min={n_per.min()} max={n_per.max()}", flush=True)

    for dsub in [int(x) for x in args.dsub.split(",")]:
        pca = PCA(dsub, random_state=0).fit(Ztr)
        Ptr, Pte = pca.transform(Ztr), pca.transform(Zte)
        R = float(np.percentile(np.linalg.norm(Ptr, axis=1), args.clip_q))
        clip = lambda Z: Z * np.minimum(1.0, R / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12))
        Ctr, Cte = clip(Ptr), clip(Pte); sens = 2.0 * R
        print(f"[dsub={dsub}] R={R:.3f} explained_var={pca.explained_variance_ratio_.sum():.3f}", flush=True)
        for seed in [int(s) for s in args.seeds.split(",")]:
            for e in args.eps.split(","):
                eps = float(e)
                if (dsub, eps, seed) in done: continue
                sig = sigma_for(eps, args.delta, sens)
                rng = np.random.default_rng(seed * 1000 + dsub + int(min(eps, 999)))
                Atr = Ctr + sig * rng.standard_normal(Ctr.shape).astype(np.float32)
                Ate = Cte + sig * rng.standard_normal(Cte.shape).astype(np.float32)
                ps, sc_ = attack(Atr, Ate, seed)
                row = {"dsub": dsub, "eps": eps, "seed": seed, "R": R, "sigma": sig, "sens": sens,
                       "noise_norm_over_R": sig * np.sqrt(dsub) / R, "explained_var": float(pca.explained_variance_ratio_.sum()),
                       "eps_group_upper_bound_median_n": float(np.median(n_per) * eps) if not np.isinf(eps) else None,
                       **sc_, **{k: float(np.nanmean(v)) for k, v in ps.items()}}
                for k, v in ps.items(): store[f"d{dsub}_e{eps}_s{seed}_{k}"] = v
                res["rows"].append(row); write_atomic(out, res); np.savez(pp, **store)
                print(dsub, eps, seed, {k: round(v, 1) for k, v in row.items() if k.startswith(("id_", "mi_"))}, flush=True)
                if seed == int(args.seeds.split(",")[0]) and not np.isinf(eps):
                    s_ = distinguishing(sig, sens, dsub, eps, args.delta, seed)
                    res["dp_sanity"].append({"dsub": dsub, **s_}); write_atomic(out, res)

    rng = np.random.default_rng(0); cis = []
    for dsub in [int(x) for x in args.dsub.split(",")]:
        for e in args.eps.split(","):
            for k in ("id_lda", "id_mlp", "id_knn1", "id_lda_fusion"):
                vs = [store[f"d{dsub}_e{float(e)}_s{s}_{k}"] for s in [int(x) for x in args.seeds.split(",")]
                      if f"d{dsub}_e{float(e)}_s{s}_{k}" in store]
                if vs:
                    v = np.nanmean(np.stack(vs), 0)
                    cis.append({"dsub": dsub, "eps": float(e), "metric": k, "mean": float(np.nanmean(v)), "ci95_subject_bootstrap": boot_ci(v, rng)})
    res["bootstrap_ci"] = cis; res["status"] = "completed"; write_atomic(out, res)
    print(f"done; per-subject arrays -> {pp}")


if __name__ == "__main__":
    main()
