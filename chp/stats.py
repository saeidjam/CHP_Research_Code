from __future__ import annotations

from itertools import combinations
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy import stats as ss


def holm(p: Sequence[float]) -> np.ndarray:
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def wilcoxon_rrb(x: Sequence[float], y: Sequence[float] | None = None) -> dict[str, float]:
    d = np.asarray(x, float) - (0.0 if y is None else np.asarray(y, float))
    d = d[np.isfinite(d)]
    nz = d[d != 0]
    r = ss.rankdata(np.abs(nz))
    wp, wm = r[nz > 0].sum(), r[nz < 0].sum()
    res = ss.wilcoxon(nz, zero_method="wilcox", alternative="two-sided", method="auto") if len(nz) else None
    return {"n": int(len(d)), "mean_diff": float(d.mean()) if len(d) else np.nan,
            "median_diff": float(np.median(d)) if len(d) else np.nan,
            "W": float(res.statistic) if res else np.nan, "p": float(res.pvalue) if res else 1.0,
            "r_rb": float((wp - wm) / (wp + wm)) if (wp + wm) else 0.0}


def friedman_w(blocks: np.ndarray) -> dict[str, float]:
    B = np.asarray(blocks, float)
    B = B[np.isfinite(B).all(axis=1)]
    n, k = B.shape
    chi2, p = ss.friedmanchisquare(*B.T)
    return {"chi2": float(chi2), "df": k - 1, "p": float(p), "W": float(chi2 / (n * (k - 1))), "n": n}


def pairwise_wilcoxon_holm(blocks: np.ndarray, names: Sequence[str]) -> pd.DataFrame:
    rows = []
    for i, j in combinations(range(len(names)), 2):
        r = wilcoxon_rrb(blocks[:, j], blocks[:, i])
        rows.append({"a": names[i], "b": names[j], **r})
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df["p"].values)
    return df


def kruskal_eta(groups: Sequence[Sequence[float]]) -> dict[str, float]:
    g = [np.asarray(x, float)[np.isfinite(x)] for x in groups]
    H, p = ss.kruskal(*g)
    n, k = sum(len(x) for x in g), len(g)
    return {"H": float(H), "p": float(p), "eta2_H": float((H - k + 1) / (n - k)), "df": k - 1, "n": n}


def dunn(groups: Sequence[Sequence[float]], names: Sequence[str]) -> pd.DataFrame:
    g = [np.asarray(x, float) for x in groups]
    allv = np.concatenate(g)
    ranks = ss.rankdata(allv)
    n = len(allv)
    _, tc = np.unique(allv, return_counts=True)
    tie = (tc ** 3 - tc).sum() / (12.0 * (n - 1))
    idx = np.cumsum([0] + [len(x) for x in g])
    mr = [ranks[idx[i]:idx[i + 1]].mean() for i in range(len(g))]
    rows = []
    for i, j in combinations(range(len(g)), 2):
        se = np.sqrt((n * (n + 1) / 12.0 - tie) * (1 / len(g[i]) + 1 / len(g[j])))
        z = (mr[i] - mr[j]) / se
        rows.append({"a": names[i], "b": names[j], "z": z, "p": 2 * ss.norm.sf(abs(z))})
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df["p"].values)
    return df


def wilson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    z = ss.norm.ppf(0.5 + conf / 2)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def cluster_robust_proportion(y: Sequence[float], clusters: Sequence[object], conf: float = 0.95) -> dict[str, float]:
    y = np.asarray(y, float)
    cl = pd.Series(list(clusters))
    n, p = len(y), y.mean()
    G = cl.nunique()
    s = pd.Series(y - p).groupby(cl.values).sum().values
    v = (G / (G - 1)) * (s ** 2).sum() / n ** 2
    t = ss.t.ppf(0.5 + conf / 2, df=G - 1)
    se = np.sqrt(v)
    return {"p": float(p), "se": float(se), "lo": float(max(0.0, p - t * se)), "hi": float(min(1.0, p + t * se)), "G": int(G)}


def cluster_bootstrap(df: pd.DataFrame, group: str, fn: Callable[[pd.DataFrame], float | dict],
                      B: int = 2000, seed: int = 0, conf: float = 0.95) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    groups = df[group].unique()
    parts = {g: d for g, d in df.groupby(group, sort=False)}
    est = fn(df)
    draws = []
    for _ in range(B):
        pick = rng.choice(groups, size=len(groups), replace=True)
        draws.append(fn(pd.concat([parts[g] for g in pick], ignore_index=True)))
    a = (1 - conf) / 2
    if isinstance(est, dict):
        out = {}
        for k in est:
            v = np.asarray([d[k] for d in draws], float)
            out[k] = {"est": est[k], "lo": float(np.nanquantile(v, a)), "hi": float(np.nanquantile(v, 1 - a))}
        return out
    v = np.asarray(draws, float)
    return {"est": est, "lo": float(np.nanquantile(v, a)), "hi": float(np.nanquantile(v, 1 - a))}


def mixed_model(df: pd.DataFrame, formula: str, group: str = "question", vc: str | None = "cascade") -> dict[str, object]:
    import statsmodels.formula.api as smf
    kw = {"vc_formula": {vc: f"0 + C({vc})"}} if vc else {}
    m = smf.mixedlm(formula, df, groups=df[group], re_formula="1", **kw).fit(reml=True, method=["lbfgs", "powell"])
    ci = m.conf_int()
    return {"params": m.fe_params.to_dict(), "ci_lo": ci[0].to_dict(), "ci_hi": ci[1].to_dict(),
            "pvalues": m.pvalues.to_dict(), "var_group": float(m.cov_re.iloc[0, 0]),
            "var_vc": [float(x) for x in np.atleast_1d(m.vcomp)], "converged": bool(m.converged)}


def cohen_kappa(a: Sequence[object], b: Sequence[object], weights: Sequence[float] | None = None) -> float:
    a, b = list(a), list(b)
    w = np.ones(len(a)) if weights is None else np.asarray(weights, float)
    cats = sorted(set(a) | set(b), key=str)
    ix = {c: i for i, c in enumerate(cats)}
    M = np.zeros((len(cats), len(cats)))
    for x, y, wi in zip(a, b, w):
        M[ix[x], ix[y]] += wi
    M /= M.sum()
    po = np.trace(M)
    pe = (M.sum(1) * M.sum(0)).sum()
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0
