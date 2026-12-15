from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats as ss
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from .config import EstimatorParams, SearchGrid
from .estimator import fuse, label_from_theta
from .schema import Category


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(tot)


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def f1_at(p: np.ndarray, y: np.ndarray, thr: float) -> float:
    pred = np.asarray(p) >= thr
    y = np.asarray(y).astype(bool)
    tp, fp, fn = (pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum()
    return float(2 * tp / (2 * tp + fp + fn)) if tp else 0.0


def best_threshold(p: np.ndarray, y: np.ndarray) -> float:
    cand = np.unique(np.round(p, 4))
    return float(max(cand, key=lambda t: f1_at(p, y, t)))


def binary_report(pred: np.ndarray, y: np.ndarray) -> dict[str, float]:
    pred, y = np.asarray(pred).astype(bool), np.asarray(y).astype(bool)
    tp, fp, fn, tn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum()), int((~pred & ~y).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0, "accuracy": (tp + tn) / len(y),
            "fpr": fp / (fp + tn) if fp + tn else np.nan}


def precision_at_prevalence(tpr: float, fpr: float, prevalence: float) -> float:
    return prevalence * tpr / (prevalence * tpr + (1 - prevalence) * fpr)


def _midrank(x: np.ndarray) -> np.ndarray:
    J = np.argsort(x, kind="mergesort")
    Z = x[J]
    N = len(x)
    T = np.zeros(N)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(N)
    out[J] = T
    return out


def delong(y: np.ndarray, *scores: np.ndarray) -> dict[str, object]:
    y = np.asarray(y).astype(bool)
    X = np.vstack([np.asarray(s, float) for s in scores])
    pos, neg = X[:, y], X[:, ~y]
    m, n = pos.shape[1], neg.shape[1]
    k = X.shape[0]
    tx = np.vstack([_midrank(r) for r in pos])
    ty = np.vstack([_midrank(r) for r in neg])
    tz = np.vstack([_midrank(r) for r in X[:, np.r_[np.where(y)[0], np.where(~y)[0]]]])
    auc = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    S = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    out: dict[str, object] = {"auc": auc.tolist(), "cov": S.tolist()}
    if k >= 2:
        L = np.array([1.0, -1.0] + [0.0] * (k - 2))
        var = float(L @ S @ L)
        z = (auc[0] - auc[1]) / np.sqrt(var) if var > 0 else 0.0
        out.update({"diff": float(auc[0] - auc[1]), "z": float(z), "p": float(2 * ss.norm.sf(abs(z)))})
    return out


@dataclass
class ValidationData:
    y: np.ndarray
    group: np.ndarray
    s: np.ndarray
    max_sim_x: np.ndarray
    theta: np.ndarray
    human5: np.ndarray
    source_model: np.ndarray

    @classmethod
    def from_frame(cls, df: pd.DataFrame) -> "ValidationData":
        theta = np.asarray(df[[f"theta{i}" for i in range(5)]].values, float)
        return cls(y=(df["human_category"].values != 0).astype(int), group=df["question"].values,
                   s=df["s"].values.astype(float), max_sim_x=df["max_sim_x"].values.astype(float), theta=theta,
                   human5=df["human_category"].values.astype(int), source_model=df["source_model"].values)


def _grid(g: SearchGrid, base: EstimatorParams) -> list[EstimatorParams]:
    return [base.with_(tau_x=a, lambda_x=b, gamma=c, w_max=d)
            for a, b, c, d in product(g.tau_x, g.lambda_x, g.gamma, g.w_max)]


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan


def nested_cv(vd: ValidationData, base: EstimatorParams, grid: SearchGrid, seed: int = 0) -> dict[str, object]:
    cands = _grid(grid, base)
    n = len(vd.y)
    oof = {k: np.full(n, np.nan) for k in ("h", "q", "b", "h_cal", "q_cal", "b_cal")}
    chosen = []
    rng = np.random.default_rng(seed)
    groups = vd.group
    uniq = np.unique(groups)
    perm = {g: i for i, g in enumerate(rng.permutation(uniq))}
    gid = np.array([perm[g] for g in groups])
    outer = GroupKFold(n_splits=grid.outer_folds)
    q_all = vd.theta @ np.asarray(base.omega)
    for tr, te in outer.split(np.zeros(n), vd.y, gid):
        inner = GroupKFold(n_splits=grid.inner_folds)
        scores = np.zeros(len(cands))
        for itr, ite in inner.split(np.zeros(len(tr)), vd.y[tr], gid[tr]):
            _a, b = tr[itr], tr[ite]
            for ci, p in enumerate(cands):
                h = fuse(vd.s[b], vd.max_sim_x[b], vd.theta[b], p)["h"]
                scores[ci] += _auc(vd.y[b], h) / grid.inner_folds
        best = cands[int(np.nanargmax(scores))]
        chosen.append(best)
        ftr = fuse(vd.s[tr], vd.max_sim_x[tr], vd.theta[tr], best)
        fte = fuse(vd.s[te], vd.max_sim_x[te], vd.theta[te], best)
        b_tr = ftr["b"]
        for key, xtr, xte in (("h", ftr["h"], fte["h"]), ("q", q_all[tr], q_all[te]), ("b", b_tr, fte["b"])):
            oof[key][te] = xte
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(xtr, vd.y[tr])
            oof[key + "_cal"][te] = iso.predict(xte)
    return {"oof": oof, "chosen": chosen,
            "params_mode": _mode_params(chosen)}


def _mode_params(ps: Sequence[EstimatorParams]) -> dict[str, float]:
    keys = ("tau_x", "lambda_x", "gamma", "w_max")
    vals = [tuple(getattr(p, k) for k in keys) for p in ps]
    best = max(set(vals), key=vals.count)
    return dict(zip(keys, best))


def scorer_table(vd: ValidationData, oof: dict[str, np.ndarray], B: int = 2000, seed: int = 0) -> pd.DataFrame:
    y = vd.y
    rows = []
    d = delong(y, oof["h"], oof["q"], oof["b"])
    S = np.asarray(d["cov"])
    auc = np.asarray(d["auc"])
    rng = np.random.default_rng(seed)
    uniq = np.unique(vd.group)
    gidx = {g: np.where(vd.group == g)[0] for g in uniq}
    boots = {k: [] for k in ("h", "q", "b", "dq", "db", "ece_dq")}
    for _ in range(B):
        idx = np.concatenate([gidx[g] for g in rng.choice(uniq, len(uniq), replace=True)])
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        a = {k: roc_auc_score(yb, oof[k][idx]) for k in ("h", "q", "b")}
        boots["h"].append(a["h"]); boots["q"].append(a["q"]); boots["b"].append(a["b"])
        boots["dq"].append(a["h"] - a["q"]); boots["db"].append(a["h"] - a["b"])
        boots["ece_dq"].append(ece(oof["h"][idx], yb) - ece(oof["q"][idx], yb))
    qi = lambda v: (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975)))
    for name, k, j in (("Grounding b", "b", 2), ("Judge q", "q", 1), ("Fused h (CHP)", "h", 0)):
        p = oof[k]
        thr = best_threshold(p, y)
        row = {"scorer": name, "auroc": float(auc[j]), "auroc_lo": qi(boots[k])[0], "auroc_hi": qi(boots[k])[1],
               "auprc": float(average_precision_score(y, p)), "f1": f1_at(p, y, thr), "threshold": thr,
               "brier_raw": brier(p, y), "brier_cal": brier(oof[k + "_cal"], y),
               "ece_raw": ece(p, y), "ece_cal": ece(oof[k + "_cal"], y), "mean_score": float(p.mean())}
        if j:
            L = np.zeros(3); L[0], L[j] = 1, -1
            var = float(L @ S @ L)
            diff = auc[0] - auc[j]
            z = diff / np.sqrt(var) if var > 1e-15 else (0.0 if abs(diff) < 1e-12 else np.sign(diff) * np.inf)
            dk = "dq" if j == 1 else "db"
            row.update({"delta_vs_fused": float(auc[j] - auc[0]), "delong_p": float(2 * ss.norm.sf(abs(z))),
                        "delta_lo": -qi(boots[dk])[1], "delta_hi": -qi(boots[dk])[0]})
        rows.append(row)
    df = pd.DataFrame(rows)
    df.attrs["ece_delta_ci"] = qi(boots["ece_dq"])
    return df


def judge_label_report(vd: ValidationData, prevalence: float | None = None) -> dict[str, object]:
    pred5 = np.array([int(label_from_theta(t)) for t in vd.theta])
    rep = binary_report(pred5 != Category.CORRECT, vd.y.astype(bool))
    rep["accuracy5"] = float((pred5 == vd.human5).mean())
    if prevalence is not None:
        rep["precision_at_prevalence"] = precision_at_prevalence(rep["recall"], rep["fpr"], prevalence)
    by = {}
    for m in np.unique(vd.source_model):
        k = vd.source_model == m
        r = binary_report(pred5[k] != Category.CORRECT, vd.y[k].astype(bool))
        by[str(m)] = {"n": int(k.sum()), "accuracy": r["accuracy"], "f1": r["f1"]}
    rep["by_source_model"] = by
    return rep


def project_simplex(v: np.ndarray) -> np.ndarray:
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, len(v) + 1) > (css - 1))[0][-1]
    theta = (css[rho] - 1) / (rho + 1.0)
    return np.maximum(v - theta, 0.0)


def ipw_confusion(auto: Sequence[str], manual: Sequence[str], pop_freq: dict[str, float],
                  cats: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    auto, manual = np.asarray(auto), np.asarray(manual)
    samp = {c: (auto == c).mean() for c in cats}
    w = np.array([pop_freq.get(a, 0.0) / samp[a] if samp.get(a, 0) > 0 else 0.0 for a in auto])
    ix = {c: i for i, c in enumerate(cats)}
    J = np.zeros((len(cats), len(cats)))
    for a, m, wi in zip(auto, manual, w):
        J[ix[m], ix[a]] += wi
    J /= J.sum()
    rs = J.sum(axis=1, keepdims=True)
    M = np.where(rs > 0, J / np.clip(rs, 1e-12, None), np.eye(len(cats)))
    return M, w


def misclassification_adjust(p_obs: np.ndarray, M: np.ndarray) -> np.ndarray:
    est, *_ = np.linalg.lstsq(M.T, np.asarray(p_obs, float), rcond=None)
    return project_simplex(est)


def transition_reliability(sample: pd.DataFrame, pop_freq: dict[str, float], cats: Sequence[str],
                           B: int = 2000, seed: int = 0) -> dict[str, object]:
    from .stats import cohen_kappa
    auto, manual = sample["auto"].values, sample["manual"].values
    M, w = ipw_confusion(auto, manual, pop_freq, cats)
    p_obs = np.array([pop_freq[c] for c in cats])
    p_adj = misclassification_adjust(p_obs, M)
    rng = np.random.default_rng(seed)
    draws = []
    strata = {c: np.where(auto == c)[0] for c in cats if (auto == c).any()}
    for _ in range(B):
        idx = np.concatenate([rng.choice(v, len(v), replace=True) for v in strata.values() if len(v)])
        Mb, _ = ipw_confusion(auto[idx], manual[idx], pop_freq, cats)
        noise = rng.dirichlet(np.asarray(p_obs) * sample.attrs.get("n_population", 10000) + 1e-9)
        draws.append(misclassification_adjust(noise, Mb))
    D = np.asarray(draws)
    per = []
    for i, c in enumerate(cats):
        k = auto == c
        conf = pd.Series(manual[k][manual[k] != c]).value_counts()
        per.append({"category": c, "n": int(k.sum()), "agreement": float((manual[k] == c).mean()) if k.any() else np.nan,
                    "main_confusion": conf.index[0] if len(conf) else "", "observed": 100 * p_obs[i],
                    "adjusted": 100 * p_adj[i], "adj_lo": 100 * np.quantile(D[:, i], 0.025),
                    "adj_hi": 100 * np.quantile(D[:, i], 0.975)})
    return {"kappa": cohen_kappa(auto, manual), "kappa_ipw": cohen_kappa(auto, manual, w),
            "agreement": float((auto == manual).mean()), "agreement_ipw": float(np.average(auto == manual, weights=w)),
            "per_category": pd.DataFrame(per), "M": M, "p_adj": p_adj, "draws": D}


def cross_fit_tau_m(sample: pd.DataFrame, relabel, taus: Sequence[float], seed: int = 0) -> dict[str, object]:
    from .stats import cohen_kappa
    rng = np.random.default_rng(seed)
    halves = np.zeros(len(sample), dtype=int)
    for c, g in sample.groupby("auto").groups.items():
        g = rng.permutation(np.asarray(list(g)))
        halves[sample.index.get_indexer(g[: len(g) // 2])] = 1
    out = []
    for h in (0, 1):
        fit, ev = sample[halves == h], sample[halves != h]
        best = max(taus, key=lambda t: cohen_kappa(relabel(fit, t), fit["manual"].values))
        out.append({"tau_m": best, "kappa": cohen_kappa(relabel(ev, best), ev["manual"].values)})
    return {"folds": out, "kappa": float(np.mean([o["kappa"] for o in out])),
            "tau_m": float(np.median([o["tau_m"] for o in out]))}
