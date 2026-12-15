from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch


BLUE, ORANGE, GREEN, RED, TEAL, GREY = "#2A7DE1", "#F07B3F", "#2E9E52", "#D7333F", "#1BA88A", "#666666"
STYLE = {
    "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GREY, "axes.linewidth": 0.9, "xtick.color": GREY, "ytick.color": GREY,
    "xtick.labelcolor": "#444444", "ytick.labelcolor": "#555555", "axes.grid": True, "grid.color": "#E3E3E3",
    "grid.linewidth": 0.9, "axes.axisbelow": True, "legend.frameon": False,
}


def _save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _box(ax, data, pos, col, width=0.34, pts=True, size=5, rng=None, mean=True):
    data = [x for x in data if np.isfinite(x)]
    if not data:
        return
    rng = rng or np.random.default_rng(0)
    b = ax.boxplot([data], positions=[pos], widths=width, patch_artist=True, showfliers=False, whis=1.5,
                   medianprops=dict(color="black", lw=1.8), whiskerprops=dict(color=GREY, lw=1.2),
                   capprops=dict(color=GREY, lw=1.2), boxprops=dict(edgecolor=GREY, lw=1.0))
    b["boxes"][0].set_facecolor(col)
    b["boxes"][0].set_alpha(0.6)
    if pts:
        x = pos + rng.uniform(-width * 0.33, width * 0.33, len(data))
        ax.scatter(x, data, s=size, color=col, alpha=0.6 if size > 5 else 0.45, lw=0.4 if size > 5 else 0,
                   edgecolor="white", zorder=3)
    if mean:
        ax.plot(pos, np.mean(data), marker="D", ms=4.2, color="white", mec="black", mew=0.8, zorder=4)


def fig_stability(cf: pd.DataFrame, out: Path) -> None:
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(1, 3, figsize=(10.8, 3.3), gridspec_kw=dict(wspace=0.35))
        for ax, col, lab, tag in zip(axs, ("HL", "accL", "drift"),
                                     ("final hallucination score", "final factual accuracy", "final semantic drift"), "abc"):
            for i, (L, c) in enumerate(((2, BLUE), (3, ORANGE))):
                _box(ax, cf[cf.depth == L][col].values, i, c, width=0.45, mean=False)
            ax.set_xticks([0, 1]); ax.set_xticklabels(["two agents", "three agents"])
            ax.set_ylabel(lab); ax.set_title(f"({tag})", loc="left"); ax.grid(axis="x", visible=False)
        _save(fig, out, "fig_stability")


def fig_amplification(cf: pd.DataFrame, out: Path) -> None:
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        bins = np.arange(0.2, 1.62, 0.04)
        for L, c, ls in ((2, BLUE, "-"), (3, ORANGE, "--")):
            a = cf[cf.depth == L].alpha.dropna()
            ax.hist(a, bins=bins, histtype="step", lw=2.2, color=c, ls=ls,
                    label=f"{'two' if L == 2 else 'three'} agents (median {a.median():.2f}; {100 * (a < 1).mean():.0f}% below 1)")
        ax.axvline(1, color=GREY, ls=":", lw=1.2)
        ax.set_xlabel(r"amplification factor $\alpha_L=\mathcal{H}_L/\mathcal{H}_1$ (per cascade)")
        ax.set_ylabel("cascades"); ax.legend(loc="upper left", fontsize=9.5)
        _save(fig, out, "fig_amplification")


def fig_deltas(resp: pd.DataFrame, out: Path) -> None:
    rows = []
    for _, g in resp.sort_values("stage").groupby("cascade_id"):
        rows += list(zip(np.diff(g.H.values), np.diff(g.accuracy.values)))
    d = np.asarray(rows)
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(1, 2, figsize=(8.4, 2.9), gridspec_kw=dict(wspace=0.25))
        for ax, v, c, lab, tag in ((axs[0], d[:, 0], BLUE, r"$\Delta\mathcal{H}$ (stage $i\rightarrow i{+}1$)", "a"),
                                   (axs[1], d[:, 1], TEAL, r"$\Delta$ factual accuracy", "b")):
            ax.hist(v, bins=np.linspace(-0.45, 0.3, 40), color=c, alpha=0.85, edgecolor="white", lw=0.4)
            ax.axvline(np.nanmean(v), color="black", lw=1.4); ax.axvline(0, color=GREY, ls=":", lw=1.2)
            ax.text(np.nanmean(v) + 0.01, ax.get_ylim()[1] * 0.75, f"mean {np.nanmean(v):.3f}", fontsize=9)
            ax.set_xlabel(lab); ax.set_title(f"({tag})", loc="left")
        axs[0].set_ylabel("transitions")
        _save(fig, out, "fig_deltas")


def fig_trajectories(resp: pd.DataFrame, out: Path) -> None:
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        for L, c, mk, ls, off in ((2, BLUE, "o", "-", -0.04), (3, ORANGE, "s", "--", 0.04)):
            g = resp[resp.depth == L].groupby("stage")["H"]
            m, s, n = g.mean(), g.std(), g.count()
            q1, q3 = g.quantile(0.25), g.quantile(0.75)
            x = m.index.values + off
            ax.fill_between(x, q1.values, q3.values, color=c, alpha=0.15, lw=0)
            ax.errorbar(x, m.values, yerr=1.96 * s.values / np.sqrt(n.values), fmt=mk + ls, color=c, lw=2.2, ms=7,
                        capsize=3, label=f"{'two' if L == 2 else 'three'} agents: mean (95% CI), IQR band")
            for xi, mi in zip(x, m.values):
                ax.text(xi + 0.06, mi + (0.012 if L == 3 else -0.012), f"{mi:.3f}", color="#555555", fontsize=9,
                        va="bottom" if L == 3 else "top")
        ax.set_xticks([1, 2, 3]); ax.set_xticklabels([r"$A_1$", r"$A_2$", r"$A_3$"])
        ax.set_xlabel("agent (stage)"); ax.set_ylabel(r"hallucination score $\mathcal{H}_i$"); ax.legend(fontsize=9.5, loc="upper right")
        _save(fig, out, "fig_trajectories")


def _binned(ax, x, y, nb=8):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < nb:
        return
    qs = np.quantile(x, np.linspace(0, 1, nb + 1))
    idx = np.clip(np.digitize(x, qs[1:-1]), 0, nb - 1)
    mx = [x[idx == b].mean() for b in range(nb) if (idx == b).any()]
    my = [y[idx == b].mean() for b in range(nb) if (idx == b).any()]
    ax.plot(mx, my, "-o", color="#111111", lw=2, ms=6, label="binned mean")
    r = np.corrcoef(x, y)[0, 1]
    ax.text(0.03, 0.93, f"Pearson r = {r:+.2f}", transform=ax.transAxes, color=GREY, fontsize=10)


def fig_drift(resp: pd.DataFrame, trans_rows: list[dict], out: Path) -> None:
    later = resp[resp.stage > 1]
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(1, 3, figsize=(10.8, 3.2), gridspec_kw=dict(wspace=0.32))
        axs[0].scatter(later.drift, later.H, s=6, color=BLUE, alpha=0.35, lw=0); _binned(axs[0], later.drift, later.H)
        axs[0].set_xlabel("semantic drift"); axs[0].set_ylabel(r"$\mathcal{H}_i$"); axs[0].legend(loc="lower right")
        axs[1].scatter(later.drift, later.quality, s=6, color=TEAL, alpha=0.35, lw=0); _binned(axs[1], later.drift, later.quality)
        axs[1].set_xlabel("semantic drift"); axs[1].set_ylabel("response quality")
        H = resp.set_index(["cascade_id", "stage"])["H"]
        ret, dh = [], []
        for r in trans_rows:
            if r["kind"] != "adjacent" or not r["n_source_verifiable"]:
                continue
            kept = sum(f["label"] not in ("deleted_correct", "deleted_halluc") for f in r["fates"])
            ret.append(kept / r["n_source_verifiable"])
            dh.append(abs(H.get((r["cascade_id"], r["step"] + 1), np.nan) - H.get((r["cascade_id"], r["step"]), np.nan)))
        axs[2].scatter(ret, dh, s=6, color=ORANGE, alpha=0.35, lw=0); _binned(axs[2], ret, dh)
        axs[2].set_xlabel("information retention"); axs[2].set_ylabel(r"$|\Delta\mathcal{H}|$ of the transition")
        for ax, t in zip(axs, "abc"):
            ax.set_title(f"({t})", loc="left")
        _save(fig, out, "fig_drift")


def fig_claim_fates(pq: pd.DataFrame, out: Path) -> None:
    rng = np.random.default_rng(7)
    rate = lambda r, ks: 100.0 * sum(r[k] for k in ks) / r["n_source"]
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(1, 3, figsize=(10.8, 3.4), gridspec_kw=dict(width_ratios=[1.45, 1.0, 0.75], wspace=0.32))
        panels = [(axs[0], [("corrected", ["corrected"]), ("deleted", ["del_halluc"]), ("persisting", ["kept"])],
                   "(a) fate of hallucinated claims"),
                  (axs[1], [("corrupted", ["overcorrected"]), ("deleted", ["del_correct"])], "(b) loss of correct claims")]
        for ax, cats, title in panels:
            for i, (_, ks) in enumerate(cats):
                for t, col, off in ((1, BLUE, -0.2), (2, ORANGE, 0.2)):
                    g = pq[pq.transition == t].groupby("domain")[["n_source", *ks]].sum()
                    v = [rate(r, ks) for _, r in g.iterrows()]
                    _box(ax, v, i + off, col, size=16, rng=rng)
            ax.set_xticks(range(len(cats))); ax.set_xticklabels([c[0] for c in cats])
            ax.set_ylabel("% of verifiable source claims\n(per domain)"); ax.set_title(title, loc="left", fontsize=11.5)
            ax.set_xlim(-0.6, len(cats) - 0.4); ax.set_ylim(bottom=0); ax.grid(axis="x", visible=False)
        ax = axs[2]
        for t, col, pos in ((1, BLUE, 0), (2, ORANGE, 1)):
            g = pq[pq.transition == t]
            v = 100 * (g.corrected + g.del_halluc - g.overcorrected - g.del_correct) / g.n_source.replace(0, np.nan)
            _box(ax, v.dropna().values, pos, col, width=0.5, rng=rng)
        ax.axhline(0, color="#222222", lw=0.9, ls=":"); ax.set_xticks([0, 1])
        ax.set_xticklabels([r"$A_1\!\rightarrow\!A_2$", r"$A_2\!\rightarrow\!A_3$"]); ax.set_xlim(-0.55, 1.55)
        ax.set_ylabel("net factual balance (pp, per question)"); ax.set_title("(c) net balance", loc="left", fontsize=11.5)
        ax.grid(axis="x", visible=False)
        h = [Patch(fc=BLUE, alpha=0.6, ec=GREY, label=r"$A_1\rightarrow A_2$"),
             Patch(fc=ORANGE, alpha=0.6, ec=GREY, label=r"$A_2\rightarrow A_3$")]
        fig.legend(handles=h, loc="lower center", ncol=2, fontsize=10.5, bbox_to_anchor=(0.5, -0.1))
        _save(fig, out, "fig_claim_fates")


def fig_injection(inj: dict[str, Any], out: Path) -> None:
    rng = np.random.default_rng(11)
    sev = inj["severity"]
    with plt.rc_context(STYLE):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.8, 3.4), gridspec_kw=dict(width_ratios=[1.15, 1.0], wspace=0.38))
        _box(ax, sev["o1"], 0, RED, width=0.42, rng=rng)
        ax.text(0, 1.03, f"n={len(sev['o1'])}", ha="center", fontsize=8.5, color="#555555")
        for j, st in enumerate(sorted(k for k in sev if k != "o1"), start=1):
            for status, off, col in (("corrected", -0.2, GREEN), ("kept", 0.2, ORANGE)):
                _box(ax, sev[st][status], j + off, col, rng=rng)
                ax.text(j + off, 1.03, f"n={len(sev[st][status])}", ha="center", fontsize=8.5, color="#555555")
        n_st = len(sev) - 1
        ax.set_xticks(range(n_st + 1))
        ax.set_xticklabels([r"$o_1$ (planted)"] + [rf"after $A_{k + 2}$" for k in range(n_st)])
        ax.set_xlim(-0.6, n_st + 0.6); ax.set_ylim(0, 1.1); ax.grid(axis="x", visible=False)
        ax.set_ylabel(r"judge severity $q_j$ of the planted claim")
        ax.set_title("(a) severity of the planted claim", loc="left", fontsize=11.5)
        ax.legend(handles=[Patch(fc=c, alpha=0.6, ec=GREY, label=l) for c, l in
                           ((RED, "planted"), (GREEN, "corrected"), (ORANGE, "surviving"))],
                  loc="upper center", fontsize=9.5, ncol=3, bbox_to_anchor=(0.5, -0.13))
        forms = sorted(inj["forms"].items(), key=lambda kv: -kv[1]["k"] / max(kv[1]["n"], 1))
        s = inj["survival"]
        lo, hi = s["wilson"]
        bx.axhspan(100 * lo, 100 * hi, color="#D9D9D9", alpha=0.45, lw=0)
        bx.axhline(100 * s["rate"], color=GREY, lw=1.0, ls=":")
        for i, (name, d) in enumerate(forms):
            l, h = d["wilson"]
            v = 100 * d["k"] / d["n"]
            bx.errorbar(i, v, yerr=[[max(0.0, v - 100 * l)], [max(0.0, 100 * h - v)]], fmt="o", color=ORANGE, ms=8, capsize=4,
                        elinewidth=1.6, mec="white", mew=0.7, zorder=3)
            bx.text(i + 0.12, v, f"{v:.0f}%", va="center", fontsize=9, color="#444444")
        bx.text(len(forms) - 1.45, 100 * hi + 0.8, f"all forms: {100 * s['rate']:.0f}%", fontsize=9, color="#555555", ha="center")
        bx.set_xticks(range(len(forms)))
        bx.set_xticklabels([n.replace("_", "\n") for n, _ in forms], fontsize=9.5)
        bx.set_xlim(-0.5, len(forms) - 0.5); bx.set_ylim(0, max(55, 100 * max(d["wilson"][1] for _, d in forms) + 5))
        bx.set_ylabel(r"% surviving $A_3$ (Wilson 95% CI)")
        bx.set_title(f"(b) survival by error form ($n={forms[0][1]['n']}$ each)", loc="left", fontsize=11.5)
        _save(fig, out, "fig_injection")


def fig_quality(resp: pd.DataFrame, configs: pd.DataFrame, out: Path) -> None:
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(1, 3, figsize=(10.8, 3.3), gridspec_kw=dict(wspace=0.35))
        axs[0].scatter(resp.H, resp.quality, s=6, color=BLUE, alpha=0.3, lw=0); _binned(axs[0], resp.H, resp.quality)
        axs[0].set_xlabel(r"$\mathcal{H}$ (response)"); axs[0].set_ylabel("response quality")
        axs[0].set_title("(a) responses", loc="left")
        mk = {"core": ("s", ORANGE), "homogeneous": ("o", BLUE), "model order": ("^", TEAL), "baselines": ("D", GREY)}
        for kind, (m, c) in mk.items():
            g = configs[configs.kind == kind]
            axs[1].scatter(g.H, g.quality, marker=m, color=c, s=40, label=kind, zorder=3)
            axs[2].scatter(g.H, g.risk, marker=m, color=c, s=40, zorder=3)
        pts = configs.sort_values("H")
        front, best = [], -np.inf
        for r in pts.itertuples():
            if r.quality > best:
                front.append((r.H, r.quality)); best = r.quality
        if front:
            axs[1].plot(*zip(*front), "--", color="#111111", lw=1.6, label="non-dominated")
        axs[1].set_xlabel(r"final $\mathcal{H}$"); axs[1].set_ylabel("response quality"); axs[1].set_title("(b) configurations", loc="left")
        axs[2].set_xlabel(r"final $\mathcal{H}$"); axs[2].set_ylabel("cascade risk"); axs[2].set_title("(c) configurations", loc="left")
        h, l = axs[1].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.12))
        _save(fig, out, "fig_quality")
