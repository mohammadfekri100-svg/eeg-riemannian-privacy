#!/usr/bin/env python3
"""Build Paper #2 P05 artifacts: Table 3 (LaTeX) and Figure 4 (PDF/PNG)."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P05_PATH = ROOT / "results" / "pilot_05_subspace_dp.json"
TAB_PATH = ROOT / "tables" / "table3_p05_subspace.tex"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_PATH.parent.mkdir(parents=True, exist_ok=True)


def mean_sd(vals):
    m = sum(vals) / len(vals)
    if len(vals) < 2:
        return m, 0.0
    v = sum((x - m) ** 2 for x in vals) / (len(vals) - 1)
    return m, math.sqrt(v)


def main():
    d = json.loads(P05_PATH.read_text(encoding="utf-8"))
    rows = d["rows"]
    ci_map = {
        (c["dsub"], float(c["eps"]), c["metric"]): (c["mean"], c["ci95_subject_bootstrap"])
        for c in d.get("bootstrap_ci", [])
    }

    dsubs = sorted({r["dsub"] for r in rows})
    eps_show = [8.0, 16.0, 32.0, float("inf")]

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{P05 PCA-Subspace Tangent-Space DP ($d_{\text{sub}} \in \{8,16,32,64\}$, $\delta=10^{-5}$, 3 seeds). "
        r"MI is Log-Cov LDA mean $\pm$ SD across seeds; ID metrics report mean and 95\% subject-level bootstrap CI ($B=2000$).}",
        r"\label{tab:p05_subspace}",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{ccccccc}",
        r"\toprule",
        r"$d_{\text{sub}}$ & Var. & $\varepsilon_1$ & MI-LDA (\%) & Cov-LDA (\%) [95\% CI] & Fusion-10 (\%) [95\% CI] \\",
        r"\midrule",
    ]

    for ds in dsubs:
        ev = next(r["explained_var"] for r in rows if r["dsub"] == ds) * 100.0
        for idx, eps in enumerate(eps_show):
            rs = [r for r in rows if r["dsub"] == ds and float(r["eps"]) == eps]
            if not rs:
                continue
            mi_m, mi_s = mean_sd([r["mi_lda"] for r in rs])
            lda_m, (lda_lo, lda_hi) = ci_map[(ds, eps, "id_lda")]
            f10_m, (f10_lo, f10_hi) = ci_map[(ds, eps, "id_lda_fusion")]
            eps_str = r"$\infty$" if math.isinf(eps) else f"{int(eps)}"
            ds_str = f"{ds}" if idx == 0 else ""
            ev_str = f"{ev:.1f}\\%" if idx == 0 else ""
            lines.append(
                f"{ds_str} & {ev_str} & {eps_str} & "
                f"${mi_m:.1f} \\pm {mi_s:.1f}$ & "
                f"${lda_m:.1f}$ [{lda_lo:.1f}, {lda_hi:.1f}] & "
                f"${f10_m:.1f}$ [{f10_lo:.1f}, {f10_hi:.1f}] \\\\"
            )
        if ds != dsubs[-1]:
            lines.append(r"\midrule")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    TAB_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote:", TAB_PATH)

    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not installed locally; run this script in Colab to render fig4_p05_subspace_dp.pdf")
        return

    eps_plot = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=False)

    for ds in dsubs:
        mi_y, f10_y, f10_lo, f10_hi = [], [], [], []
        for eps in eps_plot:
            rs = [r for r in rows if r["dsub"] == ds and float(r["eps"]) == eps]
            mi_y.append(np.mean([r["mi_lda"] for r in rs]))
            m, (lo, hi) = ci_map[(ds, eps, "id_lda_fusion")]
            f10_y.append(m); f10_lo.append(lo); f10_hi.append(hi)
        axes[0].plot(eps_plot, mi_y, marker="o", label=f"$d_{{sub}}={ds}$")
        axes[1].plot(eps_plot, f10_y, marker="s", label=f"$d_{{sub}}={ds}$")
        axes[1].fill_between(eps_plot, f10_lo, f10_hi, alpha=0.15)

    axes[0].axhline(50.0, color="gray", ls="--", lw=1, label="Chance (50%)")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xlabel(r"Per-trial privacy budget $\varepsilon_1$ ($\delta=10^{-5}$)")
    axes[0].set_ylabel("MI-LDA Accuracy (%)")
    axes[0].set_title("(a) Motor-Imagery Utility in PCA Subspace")
    axes[0].set_ylim(45, 70)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].axhline(100.0 / 106.0, color="gray", ls="--", lw=1, label="Chance (0.94%)")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xlabel(r"Per-trial privacy budget $\varepsilon_1$ ($\delta=10^{-5}$)")
    axes[1].set_ylabel("Fusion-10 Re-ID Accuracy (%)")
    axes[1].set_title("(b) 10-Trial Fusion Re-ID (95% Subject Bootstrap CI)")
    axes[1].set_ylim(0, 42)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        out_f = FIG_DIR / f"fig4_p05_subspace_dp.{ext}"
        fig.savefig(out_f, dpi=300, bbox_inches="tight")
        print("Wrote:", out_f)
    plt.close(fig)


if __name__ == "__main__":
    main()
