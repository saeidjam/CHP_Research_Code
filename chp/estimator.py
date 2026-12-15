from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from . import prompts
from .config import EstimatorParams
from .encoder import Encoder, cosine
from .llm import LLM
from .schema import Category, ClaimScore, Exemplar, ReferenceFact, TIE_ORDER, ResponseScore


def sigmoid(z: np.ndarray | float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


def error_activation(max_sim_x: np.ndarray, tau_x: float) -> np.ndarray:
    return np.clip((np.asarray(max_sim_x) - tau_x) / (1.0 - tau_x), 0.0, 1.0)


def rule_score(s: np.ndarray, psi: np.ndarray, lambda_x: float) -> np.ndarray:
    return ((1.0 - np.asarray(s)) + lambda_x * np.asarray(psi)) / (1.0 + lambda_x)


def judge_severity(theta: np.ndarray, omega: Sequence[float]) -> np.ndarray:
    return np.asarray(theta, dtype=np.float64) @ np.asarray(omega, dtype=np.float64)


def fusion_weight(s: np.ndarray, p: EstimatorParams) -> np.ndarray:
    if p.w_max > 0.5:
        raise ValueError("w_max must not exceed 0.5")
    return p.w_max * sigmoid(p.gamma * (np.asarray(s) - p.tau))


def fuse(s: np.ndarray, max_sim_x: np.ndarray, theta: np.ndarray, p: EstimatorParams) -> dict[str, np.ndarray]:
    psi = error_activation(max_sim_x, p.tau_x)
    b = rule_score(s, psi, p.lambda_x)
    q = judge_severity(theta, p.omega)
    w = fusion_weight(s, p)
    return {"psi": psi, "b": b, "q": q, "w": w, "h": w * b + (1.0 - w) * q}


def label_from_theta(theta: Sequence[float], tol: float = 1e-9) -> Category:
    t = np.asarray(theta, dtype=np.float64)
    mx = t.max()
    for c in TIE_ORDER:
        if t[c] >= mx - tol:
            return c
    return Category.CORRECT


def normalize_theta(scores: Any, category: Any = None) -> tuple[float, ...]:
    try:
        v = np.asarray([float(x) for x in scores], dtype=np.float64)
    except Exception:
        v = np.zeros(5)
    if v.shape != (5,) or not np.isfinite(v).all() or v.sum() <= 0:
        v = np.zeros(5)
        try:
            v[int(category) - 1] = 1.0
        except Exception:
            v[Category.UNSUPPORTED] = 1.0
    v = np.clip(v, 0.0, None)
    return tuple((v / v.sum()).tolist())


@dataclass
class DomainIndex:
    facts: list[ReferenceFact]
    exemplars: list[Exemplar]
    E_g: np.ndarray
    E_x: np.ndarray

    @classmethod
    def build(cls, facts: list[ReferenceFact], exemplars: list[Exemplar], enc: Encoder) -> "DomainIndex":
        return cls(facts, exemplars, enc.encode([f.text for f in facts]), enc.encode([x.text for x in exemplars]))


@dataclass
class Grounding:
    s: np.ndarray
    pi: np.ndarray
    max_sim_x: np.ndarray
    evidence: np.ndarray
    E_c: np.ndarray


def ground(claims: list[str], idx: DomainIndex, enc: Encoder, m: int) -> Grounding:
    E_c = enc.encode(claims)
    Sg = cosine(E_c, idx.E_g)
    Sx = cosine(E_c, idx.E_x)
    n = len(claims)
    if n == 0:
        z = np.zeros(0)
        return Grounding(z, z.astype(int), z, np.zeros((0, m), dtype=int), E_c)
    pi = Sg.argmax(axis=1)
    s = np.maximum(0.0, Sg[np.arange(n), pi])
    k = min(m, Sg.shape[1])
    ev = np.argsort(-Sg, axis=1, kind="stable")[:, :k]
    mx = Sx.max(axis=1) if Sx.shape[1] else np.zeros(n)
    return Grounding(s, pi, mx, ev, E_c)


class Judge:
    def __init__(self, llm: LLM, model_key: str):
        self.llm, self.model_key = llm, model_key

    async def __call__(self, task: str, claim: str, context: str, evidence: list[str]) -> tuple[tuple[float, ...], dict]:
        data, g = await self.llm.json(self.model_key, [
            {"role": "system", "content": prompts.judge_system()},
            {"role": "user", "content": prompts.judge_user(task, claim, context, evidence)},
        ], max_tokens=512)
        data = data if isinstance(data, dict) else {}
        return normalize_theta(data.get("scores"), data.get("category")), {
            "category": data.get("category"), "justification": data.get("justification"),
            "evidence_ids": data.get("evidence_ids"), "returned_model": g.returned_model}

    async def quality(self, question: str, answer: str) -> float:
        data, _ = await self.llm.json(self.model_key, [
            {"role": "system", "content": prompts.QUALITY},
            {"role": "user", "content": prompts.quality_user(question, answer)},
        ], max_tokens=128)
        vals = [float(np.clip(float(data.get(k, 0.0)), 0.0, 1.0)) for k in ("coherence", "completeness", "relevance")]
        return float(np.mean(vals))


class Estimator:
    def __init__(self, params: EstimatorParams, enc: Encoder, judge: Judge):
        self.p, self.enc, self.judge = params, enc, judge

    async def score(self, cascade_id: str, stage: int, task: str, response: str, claims: list[str],
                    idx: DomainIndex, with_quality: bool = True) -> tuple[ResponseScore, list[dict]]:
        g = ground(claims, idx, self.enc, self.p.m)
        evid = [[idx.facts[j].text for j in row] for row in g.evidence]
        results = await asyncio.gather(*(self.judge(task, c, response, e) for c, e in zip(claims, evid)))
        theta = np.asarray([r[0] for r in results]) if results else np.zeros((0, 5))
        f = fuse(g.s, g.max_sim_x, theta, self.p)
        out = []
        for j, c in enumerate(claims):
            lab = label_from_theta(theta[j])
            grounded = bool(g.s[j] >= self.p.tau)
            verifiable = not (lab == Category.UNSUPPORTED and not grounded)
            out.append(ClaimScore(text=c, s=float(g.s[j]), psi=float(f["psi"][j]), b=float(f["b"][j]),
                                  theta=tuple(float(x) for x in theta[j]), q=float(f["q"][j]), w=float(f["w"][j]),
                                  h=float(f["h"][j]), label=lab, grounded=grounded, verifiable=verifiable,
                                  pi=int(g.pi[j]), evidence=tuple(int(x) for x in g.evidence[j]),
                                  sx=float(g.max_sim_x[j])))
        quality = await self.judge.quality(task, response) if with_quality else None
        rs = ResponseScore(cascade_id=cascade_id, stage=stage, claims=out, quality=quality)
        return rs, [r[1] for r in results]


def rescore(rs: ResponseScore, p: EstimatorParams, w_override: float | None = None) -> ResponseScore:
    s = np.asarray([c.s for c in rs.claims])
    max_sim_x = np.asarray([c.sx for c in rs.claims])
    th = np.asarray([c.theta for c in rs.claims]) if rs.claims else np.zeros((0, 5))
    f = fuse(s, max_sim_x, th, p) if rs.claims else None
    if f is not None and w_override is not None:
        f["w"] = np.full_like(f["w"], w_override)
        f["h"] = f["w"] * f["b"] + (1.0 - f["w"]) * f["q"]
    claims = []
    for j, c in enumerate(rs.claims):
        grounded = bool(c.s >= p.tau)
        claims.append(ClaimScore(text=c.text, s=c.s, psi=float(f["psi"][j]), b=float(f["b"][j]), theta=c.theta,
                                 q=float(f["q"][j]), w=float(f["w"][j]), h=float(f["h"][j]), label=c.label,
                                 grounded=grounded, verifiable=not (c.label == Category.UNSUPPORTED and not grounded),
                                 pi=c.pi, evidence=c.evidence, sx=c.sx))
    return ResponseScore(rs.cascade_id, rs.stage, claims, rs.quality, rs.drift, rs.judge_meta)
