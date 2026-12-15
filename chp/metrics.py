from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from .alignment import TransitionResult
from .schema import CORRECT_RESOLVED, HALLUC_RESOLVED, KEPT, ResponseScore, Transition


def trajectory(H: Sequence[float | None]) -> dict[str, object]:
    H = [np.nan if h is None else float(h) for h in H]
    rho = [((H[i] - H[i - 1]) / H[i - 1]) if H[i - 1] and np.isfinite(H[i - 1]) and H[i - 1] > 0 else np.nan
           for i in range(1, len(H))]
    G = H[-1] - H[0]
    return {"H": H, "rho": rho, "Gamma": G, "Gamma_rel": G / H[0] if H[0] > 0 else np.nan,
            "alpha": H[-1] / H[0] if H[0] > 0 else np.nan}


def pooled_alpha(H1: Iterable[float], HL: Iterable[float]) -> float:
    a, b = np.asarray(list(H1), float), np.asarray(list(HL), float)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(b[ok].mean() / a[ok].mean())


@dataclass
class Ledger:
    n_halluc: int
    n_correct: int
    n_verifiable: int
    counts: Counter

    @classmethod
    def of(cls, results: Iterable[TransitionResult]) -> "Ledger":
        c: Counter = Counter()
        nv = 0
        for r in results:
            c.update(r.counts())
            nv += r.n_source_verifiable
        return cls(sum(c[t] for t in HALLUC_RESOLVED), sum(c[t] for t in CORRECT_RESOLVED), nv, c)

    @property
    def FRR(self) -> float:
        return self.counts[Transition.CORRECTED] / self.n_halluc if self.n_halluc else np.nan

    @property
    def EPR(self) -> float:
        return sum(self.counts[t] for t in KEPT) / self.n_halluc if self.n_halluc else np.nan

    @property
    def DRR(self) -> float:
        return self.counts[Transition.DELETED_HALLUC] / self.n_halluc if self.n_halluc else np.nan

    @property
    def CLR(self) -> float:
        c = self.counts
        return (c[Transition.DELETED_CORRECT] + c[Transition.OVERCORRECTED]) / self.n_correct if self.n_correct else np.nan

    @property
    def NFB(self) -> float:
        c = self.counts
        if not self.n_verifiable:
            return np.nan
        return 100.0 * (c[Transition.CORRECTED] + c[Transition.DELETED_HALLUC] - c[Transition.OVERCORRECTED]
                        - c[Transition.DELETED_CORRECT]) / self.n_verifiable

    def as_dict(self) -> dict[str, float]:
        return {"FRR": self.FRR, "EPR": self.EPR, "DRR": self.DRR, "CLR": self.CLR, "NFB": self.NFB,
                "n_halluc": self.n_halluc, "n_correct": self.n_correct, "n_verifiable": self.n_verifiable}


def kitagawa(c0: float, a0: float, c1: float, a1: float) -> dict[str, float]:
    dc, da = c1 - c0, a1 - a0
    cov = dc * (a0 + a1) / 2.0
    acc = da * (c0 + c1) / 2.0
    return {"delta": c1 * a1 - c0 * a0, "coverage_term": cov, "accuracy_term": acc, "residual": c1 * a1 - c0 * a0 - cov - acc}


def severity_parts(rs: ResponseScore | Sequence[ResponseScore]) -> dict[str, float]:
    items = [rs] if isinstance(rs, ResponseScore) else list(rs)
    hh = [c.h for r in items for c in r.verifiable if c.hallucinated]
    hc = [c.h for r in items for c in r.verifiable if not c.hallucinated]
    n = len(hh) + len(hc)
    return {"pi": len(hh) / n if n else np.nan, "h_H": float(np.mean(hh)) if hh else np.nan,
            "h_C": float(np.mean(hc)) if hc else np.nan, "H": float(np.mean(hh + hc)) if n else np.nan}


def severity_decomposition(p0: dict[str, float], p1: dict[str, float]) -> dict[str, float]:
    g0, g1 = p0["h_H"] - p0["h_C"], p1["h_H"] - p1["h_C"]
    pb = (p0["pi"] + p1["pi"]) / 2.0
    parts = {
        "prevalence": (p1["pi"] - p0["pi"]) * (g0 + g1) / 2.0,
        "halluc_severity": pb * (p1["h_H"] - p0["h_H"]),
        "correct_severity": (1.0 - pb) * (p1["h_C"] - p0["h_C"]),
    }
    d = (p1["pi"] * p1["h_H"] + (1 - p1["pi"]) * p1["h_C"]) - (p0["pi"] * p0["h_H"] + (1 - p0["pi"]) * p0["h_C"])
    tot = sum(parts.values())
    return {**parts, "delta": d, "residual": d - tot,
            **{f"share_{k}": v / tot if tot else np.nan for k, v in parts.items()}}


def semantic_drift(e_resp: np.ndarray, e_anchor: np.ndarray) -> float:
    return float(1.0 - np.clip(np.dot(e_resp, e_anchor), -1.0, 1.0))


def response_row(rs: ResponseScore) -> dict[str, float | int | None]:
    return {"H": rs.H, "accuracy": rs.accuracy, "coverage": rs.coverage, "a": rs.a,
            "verifiable_accuracy": rs.verifiable_accuracy, "pi": rs.pi, "risk": rs.risk, "quality": rs.quality,
            "drift": rs.drift, "n_claims": len(rs.claims), "n_verifiable": len(rs.verifiable)}
