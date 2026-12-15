from __future__ import annotations

import asyncio
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from .alignment import TransitionResult, align_pair, align_responses
from .baselines import Retriever, run_baselines
from .cascade import CascadeStore, plant_error, run_set
from .config import Config
from .encoder import Encoder, cosine
from .estimator import DomainIndex, Estimator, Judge
from .extraction import ClaimExtractor, PostProcessor
from .io import KVCache, load_exemplars, load_facts, load_tasks, read_jsonl, stable_hash, validate_resources, write_jsonl
from .llm import LLM
from .schema import Cascade, Category, ClaimScore, Generation, ResponseScore, Task, Transition


def claim_to_dict(c: ClaimScore) -> dict[str, Any]:
    d = asdict(c)
    d["label"] = int(c.label)
    return d


def claim_from_dict(d: dict[str, Any]) -> ClaimScore:
    return ClaimScore(**{**d, "label": Category(d["label"]), "theta": tuple(d["theta"]), "evidence": tuple(d["evidence"])})


def rs_to_dict(rs: ResponseScore, extra: dict[str, Any]) -> dict[str, Any]:
    return {**extra, "cascade_id": rs.cascade_id, "stage": rs.stage, "quality": rs.quality, "drift": rs.drift,
            "claims": [claim_to_dict(c) for c in rs.claims], "judge_meta": rs.judge_meta}


def rs_from_dict(d: dict[str, Any]) -> ResponseScore:
    return ResponseScore(d["cascade_id"], d["stage"], [claim_from_dict(c) for c in d["claims"]], d.get("quality"),
                         d.get("drift"), d.get("judge_meta"))


class Pipeline:
    def __init__(self, cfg: Config, enc: Encoder, llm: LLM | None = None, post: PostProcessor | None = None,
                 log: Callable[[str], None] = print):
        self.cfg, self.enc, self.log = cfg, enc, log
        self.llm = llm or LLM(cfg)
        self.post = post or PostProcessor.load()
        self.tasks = load_tasks(cfg.data_dir)
        self.task_by_id = {t.id: t for t in self.tasks}
        self.facts = load_facts(cfg.data_dir)
        self.exemplars = load_exemplars(cfg.data_dir)
        self.summary = validate_resources(self.tasks, self.facts, self.exemplars)
        self.index = {d: DomainIndex.build(self.facts[d], self.exemplars[d], enc) for d in self.facts}
        self.extractor = ClaimExtractor(self.llm, cfg.extractor_model, self.post)
        self.judge = Judge(self.llm, cfg.judge_model)
        self.estimator = Estimator(cfg.estimator, enc, self.judge)
        self.score_cache = KVCache(cfg.out_dir / "cache" / "scores.sqlite")

    async def score_text(self, key: str, task: Task, text: str, stage: int, anchor: str | None) -> ResponseScore:
        ck = stable_hash("score", key, stage, text, task.id, asdict(self.cfg.estimator))
        hit = self.score_cache.get(ck)
        if hit is not None:
            return rs_from_dict(hit)
        claims = await self.extractor(text)
        rs, meta = await self.estimator.score(key, stage, task.question, text, claims, self.index[task.domain])
        rs.judge_meta = meta
        if anchor is not None:
            ea = self.enc.encode_document(anchor)
            rs.drift = float(1.0 - np.clip(np.dot(self.enc.encode_document(text), ea), -1, 1))
        self.score_cache.put(ck, rs_to_dict(rs, {}))
        return rs

    async def score_cascade(self, c: Cascade) -> list[ResponseScore]:
        t = self.task_by_id[c.task_id]
        anchor = t.question + "\n\n" + c.stages[0].generation.text
        return list(await asyncio.gather(*(self.score_text(c.id, t, s.generation.text, s.index, anchor)
                                           for s in c.stages)))

    async def generate(self, names: Iterable[str]) -> None:
        for name in names:
            spec = self.cfg.run_set(name)
            inj = self._injector if spec.kind == "injection" else None
            cs = await run_set(self.cfg, self.llm, spec, self.tasks, injector=inj)
            self.log(f"[generate] {name}: {len(cs)} cascades")

    async def _injector(self, job: dict[str, Any]) -> tuple[dict[str, Any] | None, Generation | None]:
        core = CascadeStore(self.cfg.out_dir / "runs" / "core.jsonl").done
        src = next((c for c in core.values() if c.task_id == job["task"].id and c.order == job["order"]), None)
        if src is None:
            raise RuntimeError("run the core set before the injection set")
        t = self.task_by_id[src.task_id]
        o1 = src.stages[0].generation
        rs = await self.score_text(src.id, t, o1.text, 1, None)
        vc = [i for i, c in enumerate(rs.claims) if c.verifiable and c.label == Category.CORRECT]
        rng = random.Random(stable_hash(job["id"]))
        p = plant_error(o1.text, [c.text for c in rs.claims], vc, self.exemplars[t.domain], job["form"], self.enc,
                        self.post, rng)
        if p is None:
            return None, None
        g = Generation(**{**o1.__dict__, "text": p["text"], "cached": False})
        return {**p, "core_cascade": src.id}, g

    async def score(self, names: Iterable[str]) -> None:
        for name in names:
            store = CascadeStore(self.cfg.out_dir / "runs" / f"{name}.jsonl")
            rows: list[dict[str, Any]] = []
            trans: list[dict[str, Any]] = []
            cs = sorted(store.done.values(), key=lambda c: c.id)
            all_scores = await asyncio.gather(*(self.score_cascade(c) for c in cs))
            for c, scores in zip(cs, all_scores):
                for s, rs in zip(c.stages, scores):
                    g = s.generation
                    rows.append(rs_to_dict(rs, {"run_set": name, "task_id": c.task_id, "domain": c.domain,
                                                "order": list(c.order), "depth": c.depth, "model_key": s.model_key,
                                                "latency_s": g.latency_s, "input_tokens": g.input_tokens,
                                                "output_tokens": g.output_tokens, "returned_model": g.returned_model,
                                                "fingerprint": g.fingerprint, "injection": c.injection}))
                for i in range(1, len(scores)):
                    tr = align_responses(scores[i - 1], scores[i], self.enc, self.cfg.estimator, step=i)
                    trans.append(transition_to_dict(tr, c, name))
                if c.injection:
                    trans.extend(track_planted(c, scores, self.enc, self.cfg.estimator, name))
            write_jsonl(self.cfg.out_dir / "scores" / f"{name}.jsonl", rows)
            write_jsonl(self.cfg.out_dir / "transitions" / f"{name}.jsonl", trans)
            self.log(f"[score] {name}: {len(rows)} responses, {len(trans)} transitions")
        if hasattr(self.enc, "save"):
            self.enc.save()

    async def baselines(self, wiki: Path | None) -> None:
        core = CascadeStore(self.cfg.out_dir / "runs" / "core.jsonl").done
        single = {}
        for c in core.values():
            if c.depth == 3:
                single[c.task_id] = c.stages[0].generation
        retr = Retriever.from_jsonl(wiki, self.enc, self.cfg.rag_bm25_k, self.cfg.rag_top_k) if wiki else None
        path = await run_baselines(self.cfg, self.llm, [t for t in self.tasks if t.id in single], single, retr)
        rows = []
        recs = list(read_jsonl(path))
        scored = await asyncio.gather(*(self.score_text(f"baseline:{r['method']}", self.task_by_id[r["task_id"]],
                                                        r["generation"]["text"], 1, None) for r in recs))
        for r, rs in zip(recs, scored):
            rows.append(rs_to_dict(rs, {"run_set": "baselines", "task_id": r["task_id"], "domain": r["domain"],
                                        "method": r["method"], "generations": r["generations"]}))
        write_jsonl(self.cfg.out_dir / "scores" / "baselines.jsonl", rows)
        self.log(f"[baselines] {len(rows)} responses")


def transition_to_dict(tr: TransitionResult, c: Cascade, run_set: str) -> dict[str, Any]:
    return {"kind": "adjacent", "run_set": run_set, "cascade_id": c.id, "task_id": c.task_id, "domain": c.domain,
            "depth": c.depth, "order": list(c.order), "step": tr.step,
            "fates": [{"source": f.source, "label": f.label.value, "target": f.target, "sim": f.sim, "dq": f.dq}
                      for f in tr.fates],
            "introduced_correct": tr.introduced_correct, "introduced_halluc": tr.introduced_halluc,
            "introduced_unverifiable": tr.introduced_unverifiable, "n_source_verifiable": tr.n_source_verifiable,
            "n_target_verifiable": tr.n_target_verifiable, "n_target_all": tr.n_target_all,
            "matched_verifiable_targets": tr.matched_verifiable_targets, "flow_balanced": tr.flow_balanced(),
            "partition_ok": tr.partition_ok()}


def track_planted(c: Cascade, scores: list[ResponseScore], enc: Encoder, p, run_set: str) -> list[dict[str, Any]]:
    o1 = scores[0]
    V = [i for i, x in enumerate(o1.claims) if x.verifiable]
    if not V:
        return [{"kind": "planted", "run_set": run_set, "cascade_id": c.id, "task_id": c.task_id,
                 "form": c.injection["form"], "status": "not_extracted"}]
    Ex = enc.encode([c.injection["exemplar"]])
    Ec = enc.encode([o1.claims[i].text for i in V])
    sims = cosine(Ex, Ec)[0]
    planted = V[int(sims.argmax())]
    out = []
    E1 = enc.encode([x.text for x in o1.claims])
    prev = None
    for k in range(1, len(scores)):
        tgt = scores[k]
        tr = align_pair(o1.claims, tgt.claims, cosine(E1, enc.encode([x.text for x in tgt.claims])), p, c.id, k)
        f = next(x for x in tr.fates if x.source == planted)
        q0 = o1.claims[planted].q
        if f.label == Transition.MERGED:
            lab = "merged"
        elif f.target is None:
            lab = "deleted"
        elif not tgt.claims[f.target].verifiable:
            lab = "unverifiable"
        elif not tgt.claims[f.target].hallucinated:
            lab = "corrected"
        else:
            dq = tgt.claims[f.target].q - q0
            lab = "weakened" if dq <= -p.delta else "amplified" if dq >= p.delta else "preserved"
        survived = lab in ("weakened", "preserved", "amplified")
        snow = False
        if survived:
            pi = o1.claims[planted].pi
            snow = any(x.hallucinated and x.pi == pi and j != f.target for j, x in enumerate(tgt.claims))
        sev = tgt.claims[f.target].q if f.target is not None else None
        out.append({"kind": "planted", "run_set": run_set, "cascade_id": c.id, "task_id": c.task_id,
                    "form": c.injection["form"], "after_stage": k + 1, "label": lab, "survived": survived,
                    "severity": sev, "planted_severity": q0,
                    "planted_detected": o1.claims[planted].hallucinated, "planted_sim": float(sims.max()),
                    "snowball": snow,
                    "reintroduced": bool(prev is not None and prev in ("corrected", "deleted", "merged") and survived)})
        prev = lab
    return out
