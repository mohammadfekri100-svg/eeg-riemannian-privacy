#!/usr/bin/env python3
"""Generate publication-ready figures (PDF/PNG, 300 DPI) and LaTeX tables for Paper #2."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.stats import norm

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
FIG = REPO / "figures"
TAB = REPO / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 300,
})


def parse_ms(s: str):
    m, sd = s.split("+-")
    return float(m), float(sd)


def delta_gdp(eps: float, mu: float) -> float:
    return float(norm.cdf(-eps / mu + mu / 2.0) - np.exp(eps + norm.logcdf(-eps / mu - mu / 2.0)))


def sigma_for(eps: float, delta: float, sens: float) -> float:
    return float(brentq(lambda s: delta_gdp(eps, sens / s) - delta, 1e-6 * sens, 1e6 * sens))


def eps_composed(sigma: float, sens: float, K: int, delta: float) -> float:
    mu = np.sqrt(K) * sens / sigma
    return float(brentq(lambda e: delta_gdp(e, mu) - delta, 1e-9, 1e4))


def main():
    p04 = json.loads((RES / "pilot_04_riemannian_dp_summary.json").read_text(encoding="utf-8"))
    meta = p04["meta"]
    R, sens, d, delta = meta["R"], meta["sens"], meta["d"], meta["delta"]

    tdp = [r for r in p04["summary_rows"] if r["method"] == "TangentDP" and r["eps"] != "inf"]
    tdp_inf = [r for r in p04["summary_rows"] if r["method"] == "TangentDP" and r["eps"] == "inf"][0]
    iso = [r for r in p04["summary_rows"] if r["method"] == "MatchedIsoTime"]

    eps_vals = np.array([float(r["eps"]) for r in tdp])

    # ---------- FIGURE 1: Hero Privacy-Utility Curve ----------
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    series = [
        ("mi", "MI (Log-Cov LDA)", "#1f77b4", "o", "-"),
        ("fusion10", "ID: Cov-LDA Fusion-10", "#d62728", "s", "-"),
        ("cov_lda", "ID: Cov-LDA (1-trial)", "#ff7f0e", "^", "--"),
        ("mlp", "ID: MLP (PCA-256)", "#9467bd", "D", ":"),
        ("knn1", "ID: 1-NN (PCA-256)", "#2ca02c", "v", ":"),
    ]
    for key, label, color, marker, ls in series:
        means = np.array([parse_ms(r[key])[0] for r in tdp])
        sds = np.array([parse_ms(r[key])[1] for r in tdp])
        ax.plot(eps_vals, means, label=label, color=color, marker=marker, linestyle=ls, lw=1.8, ms=5)
        ax.fill_between(eps_vals, means - sds, means + sds, color=color, alpha=0.14)
        # Plot eps=inf reference at x=1200
        m_inf, _ = parse_ms(tdp_inf[key])
        ax.scatter([1200], [m_inf], color=color, marker=marker, s=45, zorder=5)

    ax.axhline(50.0, color="#1f77b4", ls="-.", lw=1.0, alpha=0.6, label="MI Chance (50%)")
    ax.axhline(100.0 / 106.0, color="#555555", ls=":", lw=1.0, alpha=0.7, label="ID Chance (0.94%)")
    ax.axvline(800, color="gray", ls="--", lw=0.8, alpha=0.5)

    ax.set_xscale("log", base=2)
    xticks = list(eps_vals) + [1200]
    xlabels = [str(int(e)) for e in eps_vals] + [r"$\infty$"]
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels)
    ax.set_ylim(-3, 105)
    ax.set_xlabel(r"Per-trial privacy budget $\varepsilon$ ($\delta = 10^{-5}$, replace-one-trial)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(r"P04: Asymmetric Privacy–Utility Collapse in Full Tangent Space ($d=2080$)")
    ax.legend(loc="upper left", fontsize=8, frameon=True, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_privacy_utility_p04.png")
    fig.savefig(FIG / "fig1_privacy_utility_p04.pdf")
    plt.close(fig)

    # ---------- FIGURE 2: Noise Norm Scaling & K-Trial Composition ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))

    sigmas = np.array([sigma_for(e, delta, sens) for e in eps_vals])
    noise_ratio = sigmas * np.sqrt(d) / R
    ax1.plot(eps_vals, noise_ratio, "o-", color="#d62728", lw=2)
    ax1.axhline(1.0, color="black", ls="--", lw=1.0, label=r"$\|\text{noise}\| = R$")
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xlabel(r"Per-trial $\varepsilon$")
    ax1.set_ylabel(r"Expected noise norm / radius ($\sigma\sqrt{d}/R$)")
    ax1.set_title(r"(a) Curse of Dimensionality ($d=2080$)")
    ax1.legend(fontsize=8)

    Ks = np.array([1, 2, 3, 5, 10, 20])
    for e1, col in [(1.0, "#1f77b4"), (4.0, "#2ca02c"), (8.0, "#ff7f0e"), (16.0, "#d62728")]:
        s1 = sigma_for(e1, delta, sens)
        ek = [eps_composed(s1, sens, int(K), delta) for K in Ks]
        ax2.plot(Ks, ek, "o-", label=rf"$\varepsilon_1 = {int(e1)}$", color=col, lw=1.8)
    ax2.set_xlabel(r"Number of fused trials $K$")
    ax2.set_ylabel(r"Exact composed $\varepsilon_K$ ($\mu$-GDP, $\delta=10^{-5}$)")
    ax2.set_title(r"(b) Privacy Degradation Under $K$-Trial Fusion")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG / "fig2_noise_and_composition.png")
    fig.savefig(FIG / "fig2_noise_and_composition.pdf")
    plt.close(fig)

    # ---------- FIGURE 3: Pareto Trade-off Across Pilots ----------
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    pts = [
        ("EA Baseline", 66.84, 99.87, "#333333", "*"),
        ("P02 GeoShrink (k=4, a=1.0)", 60.20, 99.81, "#ff7f0e", "s"),
        ("P03 MB-GeoShrink (k=4)", 49.91, 97.73, "#8c564b", "X"),
        ("P04 TangentDP (eps=512)", 53.7, 69.8, "#d62728", "o"),
        ("P04 TangentDP (eps=256)", 51.8, 32.1, "#e377c2", "o"),
        ("P04 TangentDP (eps=128)", 51.1, 9.1, "#9467bd", "o"),
        ("P04 TangentDP (eps=8)", 49.1, 1.3, "#1f77b4", "o"),
        ("MatchedIsoTime (eps=512)", 51.4, 1.4, "#2ca02c", "D"),
    ]
    for name, mi_v, id_v, col, mk in pts:
        ax.scatter(id_v, mi_v, color=col, marker=mk, s=90, label=name, zorder=5)
    ax.axhline(50.0, color="gray", ls="--", lw=0.9, alpha=0.6)
    ax.set_xlabel("Worst-Case Re-Identification Accuracy (%)  [Lower is Better]")
    ax.set_ylabel("MI Accuracy (%)  [Higher is Better]")
    ax.set_title("Privacy–Utility Trade-off Across P02–P04 (No Safe Operating Window)")
    ax.set_xlim(-5, 106)
    ax.set_ylim(45, 72)
    ax.legend(loc="lower right", fontsize=7.5, frameon=True)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_pareto_p02_p03_p04.png")
    fig.savefig(FIG / "fig3_pareto_p02_p03_p04.pdf")
    plt.close(fig)

    # ---------- TABLE 1: Main P04 LaTeX Table ----------
    t1_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{P04 Main Results: Clipped Tangent-Space Analytic Gaussian DP ($d=2080, R=8.933, \delta=10^{-5}$, mean $\pm$ SD over 3 seeds).}",
        r"\label{tab:p04_main}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Method & $\varepsilon$ & MI (LDA) & Cov-LDA & MLP & 1-NN & Fusion-10 \\",
        r"\midrule",
    ]
    for r in tdp + [tdp_inf]:
        e_str = r"$\infty$" if r["eps"] == "inf" else str(r["eps"])
        cols = [r[k].replace("+-", r" $\pm$ ") for k in ("mi", "cov_lda", "mlp", "knn1", "fusion10")]
        t1_lines.append(f"TangentDP & {e_str} & " + " & ".join(cols) + r" \\")
    t1_lines.append(r"\midrule")
    for r in iso:
        cols = [r[k].replace("+-", r" $\pm$ ") for k in ("mi", "cov_lda", "mlp", "knn1", "fusion10")]
        t1_lines.append(f"MatchedIsoTime & {r['eps']} & " + " & ".join(cols) + r" \\")
    t1_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / "table1_p04_main.tex").write_text("\n".join(t1_lines) + "\n", encoding="utf-8")

    # ---------- TABLE 2: Privacy Accounting LaTeX Table ----------
    t2_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Exact Privacy Accounting ($\mu$-GDP, $\Delta=2R=17.866$, $\delta=10^{-5}$, $d=2080$).}",
        r"\label{tab:p04_accounting}",
        r"\begin{tabular}{cccccc}",
        r"\toprule",
        r"$\varepsilon_1$ & $\sigma$ & $\sigma\sqrt{d}/R$ & $\varepsilon_{K=1}$ & $\varepsilon_{K=3}$ & $\varepsilon_{K=10}$ \\",
        r"\midrule",
    ]
    for e in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]:
        s = sigma_for(float(e), delta, sens)
        nr = s * np.sqrt(d) / R
        e1 = eps_composed(s, sens, 1, delta)
        e3 = eps_composed(s, sens, 3, delta)
        e10 = eps_composed(s, sens, 10, delta)
        t2_lines.append(f"{e} & {s:.3f} & {nr:.2f} & {e1:.2f} & {e3:.2f} & {e10:.2f} " + r"\\")
    t2_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / "table2_privacy_accounting.tex").write_text("\n".join(t2_lines) + "\n", encoding="utf-8")

    print("Generated figures:", sorted(p.name for p in FIG.glob("*")))
    print("Generated tables: ", sorted(p.name for p in TAB.glob("*")))


if __name__ == "__main__":
    main()
