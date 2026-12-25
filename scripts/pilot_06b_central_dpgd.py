import json, math
from pathlib import Path
import numpy as np
from scipy.special import erf, expit
from scipy.optimize import brentq
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold

def _phi(x):
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)))

def delta_gdp(eps, mu):
    if mu <= 0:
        return 0.0
    return _phi(-eps / mu + mu / 2.0) - math.exp(eps) * _phi(-eps / mu - mu / 2.0)

def calibrate_mu_total(eps, delta):
    if math.isinf(eps):
        return float("inf")
    lo, hi = 1e-9, 1e3
    while delta_gdp(eps, hi) < delta:
        hi *= 2.0
    return brentq(lambda m: delta_gdp(eps, m) - delta, lo, hi, xtol=1e-12)

def train_subject_dp_logreg(Z_tr, y_tr, s_tr, tr_s, eps_total, delta=1e-5,
                            steps=25, lr=0.4, l2=0.05, C_clip=1.0, rng=None):
    d = Z_tr.shape[1]
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    N_tr = len(tr_s)
    subj_idx = [np.where(s_tr == s)[0] for s in tr_s]

    if math.isinf(eps_total):
        sigma = 0.0
    else:
        mu_total = calibrate_mu_total(eps_total, delta)
        sigma = (2.0 * C_clip / N_tr) * math.sqrt(steps) / mu_total

    for _ in range(steps):
        g_sum = np.zeros(d + 1, dtype=np.float64)
        for idx in subj_idx:
            Xs, ys = Z_tr[idx], y_tr[idx]
            err = expit(Xs @ w + b) - ys
            g = np.append((Xs.T @ err) / len(idx), float(err.mean()))
            norm = np.linalg.norm(g)
            if norm > C_clip:
                g *= (C_clip / norm)
            g_sum += g
        g_avg = g_sum / N_tr
        if sigma > 0:
            g_avg += rng.normal(0.0, sigma, size=d + 1)
        w -= lr * (g_avg[:-1] + l2 * w)
        b -= lr * g_avg[-1]
    return w, b

def main():
    cache_dir = Path("/content/drive/MyDrive/eegmmidb_cache")
    cached = np.load(cache_dir / "eegmmidb_ea_tangent_cache.npz")
    Z, y_mi, y_subj = cached["Z"], cached["y_mi"], cached["y_subj"]
    subjects = np.unique(y_subj)

    rows = []
    for dsub in [32, 64, 128]:
        for eps in [1.0, 2.0, 4.0, 8.0, 16.0, float("inf")]:
            accs = []
            for seed in [42, 123, 456]:
                rng = np.random.default_rng(seed)
                kf = KFold(n_splits=5, shuffle=True, random_state=seed)
                fold_accs = []
                for tr_i, te_i in kf.split(subjects):
                    tr_s, te_s = subjects[tr_i], subjects[te_i]
                    tr_m, te_m = np.isin(y_subj, tr_s), np.isin(y_subj, te_s)
                    pca = PCA(n_components=dsub, whiten=True, random_state=seed).fit(Z[tr_m])
                    w, b = train_subject_dp_logreg(
                        pca.transform(Z[tr_m]), y_mi[tr_m], y_subj[tr_m], tr_s,
                        eps_total=eps, delta=1e-5, steps=25, lr=0.4, l2=0.05, C_clip=1.0, rng=rng
                    )
                    preds = ((pca.transform(Z[te_m]) @ w + b) >= 0.0).astype(int)
                    fold_accs.append(float((preds == y_mi[te_m]).mean() * 100.0))
                accs.append(float(np.mean(fold_accs)))
            rows.append({
                "dsub": dsub,
                "eps_subject": None if math.isinf(eps) else eps,
                "mi_mean": float(np.mean(accs)),
                "mi_sd": float(np.std(accs, ddof=1)),
            })
    out = Path("results/pilot_06b_central_dpgd.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"status": "completed", "rows": rows}, indent=2), encoding="utf-8")
    print("Saved:", out)

if __name__ == "__main__":
    main()
