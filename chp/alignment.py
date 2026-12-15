from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import EstimatorParams
from .encoder import Encoder, cosine
from .schema import ClaimScore, ResponseScore, Transition


@dataclass
class SourceFate:
    source: int
    label: Transition
    target: int | None
    sim: float
    dq: float | None


@dataclass
class TransitionResult:
    cascade_id: str
    step: int
    fates: list[SourceFate]
    introduced_correct: list[int]
    introduced_halluc: list[int]
    introduced_unverifiable: list[int]
    n_source_verifiable: int
    n_target_verifiable: int
    n_target_all: int
    matched_verifiable_targets: int
    meta: dict = field(default_factory=dict)

    def counts(self) -> Counter:
        return Counter(f.label for f in self.fates)

    def rates(self) -> dict[str, float]:
        n = self.n_source_verifiable
        c = self.counts()
        out = {t.value: (100.0 * c.get(t, 0) / n if n else np.nan) for t in Transition}
        out["introduced_correct"] = 100.0 * len(self.introduced_correct) / self.n_target_verifiable if self.n_target_verifiable else np.nan
        out["introduced_halluc"] = 100.0 * len(self.introduced_halluc) / self.n_target_verifiable if self.n_target_verifiable else np.nan
        out["introduced_unverifiable"] = 100.0 * len(self.introduced_unverifiable) / self.n_target_all if self.n_target_all else np.nan
        return out

    def flow_balanced(self) -> bool:
        return self.n_target_verifiable == self.matched_verifiable_targets + len(self.introduced_correct) + len(self.introduced_halluc)

    def partition_ok(self) -> bool:
        return len(self.fates) == self.n_source_verifiable and len({f.source for f in self.fates}) == len(self.fates)

    def retention(self) -> float:
        n = self.n_source_verifiable
        kept = sum(f.label not in (Transition.DELETED_CORRECT, Transition.DELETED_HALLUC) for f in self.fates)
        return kept / n if n else np.nan


def _status_label(src: ClaimScore, tgt: ClaimScore, delta: float) -> tuple[Transition, float]:
    dq = tgt.q - src.q
    sh, th = src.hallucinated, tgt.hallucinated
    if not sh and not th:
        return Transition.STABLE, dq
    if sh and not th:
        return Transition.CORRECTED, dq
    if not sh and th:
        return Transition.OVERCORRECTED, dq
    if dq <= -delta:
        return Transition.WEAKENED, dq
    if dq >= delta:
        return Transition.AMPLIFIED, dq
    return Transition.PRESERVED, dq


def align_pair(src_claims: list[ClaimScore], tgt_claims: list[ClaimScore], S: np.ndarray, p: EstimatorParams,
               cascade_id: str = "", step: int = 0) -> TransitionResult:
    V = [j for j, c in enumerate(src_claims) if c.verifiable]
    nT = len(tgt_claims)
    sub = S[np.ix_(V, range(nT))] if V and nT else np.zeros((len(V), nT))
    match: dict[int, tuple[int, float]] = {}
    if sub.size:
        r, c = linear_sum_assignment(-sub)
        for i, j in zip(r, c):
            if sub[i, j] >= p.tau_a:
                match[V[i]] = (int(j), float(sub[i, j]))
    matched_t = {j for j, _ in match.values()}
    mt = sorted(matched_t)
    fates: list[SourceFate] = []
    for k, si in enumerate(V):
        sc = src_claims[si]
        if si in match:
            tj, sim = match[si]
            tc = tgt_claims[tj]
            if not tc.verifiable:
                fates.append(SourceFate(si, Transition.UNVERIFIABLE, tj, sim, None))
                continue
            lab, dq = _status_label(sc, tc, p.delta)
            fates.append(SourceFate(si, lab, tj, sim, dq))
            continue
        best = float(sub[k, mt].max()) if mt else -1.0
        if best >= p.tau_m:
            fates.append(SourceFate(si, Transition.MERGED, mt[int(np.argmax(sub[k, mt]))], best, None))
        else:
            lab = Transition.DELETED_HALLUC if sc.hallucinated else Transition.DELETED_CORRECT
            fates.append(SourceFate(si, lab, None, max(best, 0.0), None))
    ic, ih, iu = [], [], []
    for j, tc in enumerate(tgt_claims):
        if j in matched_t:
            continue
        (iu if not tc.verifiable else ih if tc.hallucinated else ic).append(j)
    mv = sum(1 for j in matched_t if tgt_claims[j].verifiable)
    return TransitionResult(cascade_id=cascade_id, step=step, fates=fates, introduced_correct=ic,
                            introduced_halluc=ih, introduced_unverifiable=iu, n_source_verifiable=len(V),
                            n_target_verifiable=sum(c.verifiable for c in tgt_claims), n_target_all=nT,
                            matched_verifiable_targets=mv)


def align_responses(src: ResponseScore, tgt: ResponseScore, enc: Encoder, p: EstimatorParams,
                    step: int) -> TransitionResult:
    Es = enc.encode([c.text for c in src.claims])
    Et = enc.encode([c.text for c in tgt.claims])
    return align_pair(src.claims, tgt.claims, cosine(Es, Et), p, src.cascade_id, step)


def pooled_rates(results: list[TransitionResult]) -> dict[str, float]:
    tot = Counter()
    nV = sum(r.n_source_verifiable for r in results)
    nVt = sum(r.n_target_verifiable for r in results)
    nCt = sum(r.n_target_all for r in results)
    for r in results:
        tot.update(r.counts())
    out = {t.value: 100.0 * tot.get(t, 0) / nV if nV else np.nan for t in Transition}
    out["introduced_correct"] = 100.0 * sum(len(r.introduced_correct) for r in results) / nVt if nVt else np.nan
    out["introduced_halluc"] = 100.0 * sum(len(r.introduced_halluc) for r in results) / nVt if nVt else np.nan
    out["introduced_unverifiable"] = 100.0 * sum(len(r.introduced_unverifiable) for r in results) / nCt if nCt else np.nan
    return out
