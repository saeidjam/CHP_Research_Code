from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

ROW_LABELS = [("stable", "Stable (correct)"), ("corrected", "Corrected"), ("weakened", "Weakened"),
              ("preserved", "Preserved"), ("amplified", "Amplified"), ("overcorrected", "Overcorrected"),
              ("merged", "Merged"), ("deleted_correct", "Deleted (correct)"), ("deleted_halluc", "Deleted (halluc.)"),
              ("unverifiable", "Unverifiable")]


def f(x: Any, d: int = 3) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    if isinstance(x, (int, np.integer)):
        return f"{x:,}"
    return f"{x:.{d}f}"


def pval(p: float) -> str:
    if p is None or not np.isfinite(p):
        return "--"
    if p >= 1e-3:
        return f"{p:.3f}"
    m, e = f"{p:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def tabular(cols: Sequence[str], rows: Sequence[Sequence[str]], align: str, caption: str, label: str,
            star: bool = False, midrules: Sequence[int] = ()) -> str:
    env = "table*" if star else "table"
    body = []
    for i, r in enumerate(rows):
        if i in midrules:
            body.append("\\midrule")
        body.append(" & ".join(r) + " \\\\")
    return "\n".join([f"\\begin{{{env}}}[!t]", "\\centering", "\\footnotesize", f"\\caption{{{caption}}}",
                      f"\\label{{{label}}}", f"\\begin{{tabular}}{{{align}}}", "\\toprule",
                      " & ".join(f"\\textbf{{{c}}}" for c in cols) + " \\\\", "\\midrule", *body, "\\bottomrule",
                      "\\end{tabular}", f"\\end{{{env}}}", ""])


def stage_table(st: pd.DataFrame, names: dict[int, str]) -> str:
    rows = [[f"{int(r.stage)} ({names.get(int(r.stage), '')})", f(int(r.responses)), f(r.H), f(r.accuracy), f(r.coverage),
             f(r.a), f(r.quality), f(r.output_tokens, 0), f(r.claims, 1), f(r.latency, 2)] for r in st.itertuples()]
    return tabular(["Stage (model)", "Responses", "$\\mathcal{H}$", "Factual acc.", "Coverage", "$a$", "Quality",
                    "Output tokens", "Claims", "Latency (s)"], rows, "l" + "r" * 9,
                   "Stage-wise averages in the core cascades.", "tab:stage_summary", star=True)


def chain_table(ch: pd.DataFrame) -> str:
    rows = [[str(int(r.depth)), f(r.H1), f(r.HL), f(r.alpha), f"${r.Gamma_rel:+.3f}$", f(r.acc1), f(r.accL), f(r.decay),
             f(r.quality), f(r.risk), f(r.drift)] for r in ch.itertuples()]
    return tabular(["Depth", "$\\mathcal{H}_1$", "$\\mathcal{H}_L$", "$\\alpha_L$", "$\\Gamma_{\\mathrm{rel}}$", "Acc.$_1$",
                    "Acc.$_L$", "Decay", "Quality", "Risk", "Drift"], rows, "c" + "r" * 10,
                   "Chain-level dynamics in the core cascades.", "tab:chain_dynamics", star=True)


def acc_decomp_table(d: pd.DataFrame) -> str:
    rows = [[str(int(r.depth)), f(r.cov1), f(r.covL), f(r.a1), f(r.aL), f"${r.dAcc:+.3f}$", f"${r.cov_term:+.3f}$",
             f"${r.acc_term:+.3f}$", pval(r.p_da)] for r in d.itertuples()]
    return tabular(["$L$", "cov$_1$", "cov$_L$", "$a_1$", "$a_L$", "$\\Delta$Acc", "Cov.", "Ver.\\ acc.", "$p$ ($\\Delta a$)"],
                   rows, "ccccc rrr c", "Decomposition of the change in factual accuracy.", "tab:acc_decomp")


def h_decomp_table(h: dict[str, Any]) -> str:
    s0, s1 = h["stage1"], h["stage3"]
    rows = [["$\\pi$", f(s0["pi"]), f(s1["pi"]), f"${h['prevalence']:+.3f}$", f"{100 * h['share_prevalence']:.0f}\\%"],
            ["$\\bar{h}_{\\mathcal{H}}$", f(s0["h_H"]), f(s1["h_H"]), f"${h['halluc_severity']:+.3f}$", f"{100 * h['share_halluc_severity']:.0f}\\%"],
            ["$\\bar{h}_{\\mathcal{C}}$", f(s0["h_C"]), f(s1["h_C"]), f"${h['correct_severity']:+.3f}$", f"{100 * h['share_correct_severity']:.0f}\\%"],
            ["$\\mathcal{H}$", f(s0["H"]), f(s1["H"]), f"${h['delta']:+.3f}$", "100\\%"]]
    return tabular(["Quantity", "Stage 1", "Stage 3", "Contribution", "Share"], rows, "l c c r r",
                   "Decomposition of the change in $\\mathcal{H}$.", "tab:h_decomp", midrules=(3,))


def transition_table(t: pd.DataFrame) -> str:
    cols = list(t.columns)
    rows = [[lab] + [f(t.loc[k, c], 1) for c in cols] for k, lab in ROW_LABELS]
    rows += [["Introduced (correct)"] + [f(t.loc["introduced_correct", c], 1) for c in cols],
             ["Introduced (halluc.)"] + [f(t.loc["introduced_halluc", c], 1) for c in cols]]
    return tabular(["Label", *[c.replace("->", "$\\rightarrow$") for c in cols]], rows, "l" + "r" * len(cols),
                   "Claim-level transitions in the core cascades.", "tab:claim_transition_findings", midrules=(10,))


def scorer_table(df: pd.DataFrame) -> str:
    rows = []
    for r in df.itertuples():
        d = "--" if not hasattr(r, "delta_vs_fused") or not np.isfinite(getattr(r, "delta_vs_fused", np.nan)) else \
            f"${r.delta_vs_fused:+.3f}$ ({pval(r.delong_p)})"
        rows.append([r.scorer, f"{r.auroc:.2f} [{r.auroc_lo:.2f}, {r.auroc_hi:.2f}]", d, f(r.auprc, 2), f(r.f1, 2),
                     f"{r.brier_raw:.3f}/{r.brier_cal:.3f}", f"{r.ece_raw:.3f}/{r.ece_cal:.3f}"])
    return tabular(["Claim score", "AUROC", "$\\Delta$ (p)", "AUPRC", "F1", "Brier", "ECE"], rows, "l c c c c c c",
                   "Claim scorers on the human-labeled development claims.", "tab:estimator_baselines")


def tests_table(df: pd.DataFrame) -> str:
    rows = [[r.comparison, r.metric, f"${r.mean_diff:+.3f}$", pval(r.p_holm), f"{r.r_rb:+.2f}", "Wilcoxon"] for r in df.itertuples()]
    return tabular(["Comparison", "Metric", "Difference", "Holm $p$", "Effect", "Test"], rows, "l l r r r l",
                   "Statistical tests with Holm-adjusted $p$-values.", "tab:statistical_findings", star=True)


def generic(df: pd.DataFrame, caption: str, label: str, digits: int = 3, star: bool = False) -> str:
    rows = [[f(v, digits) if isinstance(v, (float, np.floating)) else str(v) for v in r] for r in df.itertuples(index=False)]
    return tabular([str(c).replace("_", "\\_") for c in df.columns], rows, "l" + "r" * (df.shape[1] - 1), caption, label, star)


def write_all(R: dict[str, Any], out: Path, stage_names: dict[int, str]) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    jobs = {
        "stage_summary": lambda: stage_table(R["stage_summary"], stage_names),
        "chain_dynamics": lambda: chain_table(R["chain"]),
        "acc_decomp": lambda: acc_decomp_table(R["acc_decomp"]),
        "h_decomp": lambda: h_decomp_table(R["h_decomp"]),
        "transitions": lambda: transition_table(R["transition_table"]),
        "tests": lambda: tests_table(R["tests"]),
        "ablation": lambda: generic(R["ablation"], "Estimator ablation.", "tab:ablation_study"),
        "domains": lambda: generic(R["domains"], "Domain-level results.", "tab:topics"),
        "homogeneous": lambda: generic(R["homogeneous"], "Homogeneous cascades.", "tab:homogeneous_depth"),
        "model_order": lambda: generic(R["model_order"], "Model-order runs.", "tab:model_order_analysis"),
        "baselines": lambda: generic(R["baselines"], "Generation baselines.", "tab:baseline_findings"),
        "tau_a": lambda: generic(R["tau_a_sensitivity"], "Sensitivity to $\\tau_a$.", "tab:tau_a_sensitivity", 1),
        "scorers": lambda: scorer_table(R["validation"]["scorers"]),
    }
    written = []
    for name, fn in jobs.items():
        try:
            tex = fn()
        except KeyError:
            continue
        p = out / f"{name}.tex"
        p.write_text(tex)
        written.append(p)
    return written
