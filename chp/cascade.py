from __future__ import annotations

import asyncio
import random
import threading
from pathlib import Path
from typing import Any, Sequence


from . import prompts
from .config import Config, RunSetSpec
from .encoder import Encoder, cosine
from .extraction import PostProcessor
from .io import append_jsonl, read_jsonl, stable_hash
from .llm import LLM
from .schema import Cascade, ERROR_FORMS, Exemplar, Generation, Stage, Task


def select_prompts(tasks: Sequence[Task], per_domain: int | None, seed: int) -> list[Task]:
    if per_domain is None:
        return list(tasks)
    rng = random.Random(seed)
    by: dict[str, list[Task]] = {}
    for t in tasks:
        by.setdefault(t.domain, []).append(t)
    out = []
    for d in sorted(by):
        ts = sorted(by[d], key=lambda t: t.id)
        out.extend(sorted(rng.sample(ts, min(per_domain, len(ts))), key=lambda t: t.id))
    return out


def plan(cfg: Config, spec: RunSetSpec, tasks: Sequence[Task]) -> list[dict[str, Any]]:
    chosen = select_prompts(tasks, spec.prompts_per_domain, cfg.seed)
    jobs = []
    if spec.kind == "core":
        for t in chosen:
            for order in spec.orders:
                for L in spec.depths:
                    jobs.append({"task": t, "order": tuple(order[:L]), "rep": 0})
    elif spec.kind == "homogeneous":
        for m in cfg.models:
            for L in spec.depths:
                for t in chosen:
                    jobs.append({"task": t, "order": (m,) * L, "rep": 0})
    elif spec.kind == "order":
        from itertools import permutations
        keys = list(spec.orders[0]) if spec.orders else list(cfg.models)
        for order in permutations(keys):
            for t in chosen:
                jobs.append({"task": t, "order": tuple(order), "rep": 0})
    elif spec.kind == "injection":
        rng = random.Random(cfg.seed + 17)
        k = spec.injections_per_prompt
        forms = [ERROR_FORMS[i % len(ERROR_FORMS)] for i in range(len(chosen) * k)]
        rng.shuffle(forms)
        it = iter(forms)
        for t in chosen:
            for r in range(k):
                jobs.append({"task": t, "order": tuple(spec.orders[0]), "rep": r, "form": next(it)})
    else:
        raise ValueError(spec.kind)
    for j in jobs:
        j["id"] = stable_hash(spec.name, j["task"].id, j["order"], j["rep"], j.get("form"), n=16)
    return jobs


def stage_messages(question: str, previous: list[str]) -> list[dict[str, str]]:
    if not previous:
        return [{"role": "system", "content": prompts.GENERATOR}, {"role": "user", "content": question}]
    return [{"role": "system", "content": prompts.REVIEWER},
            {"role": "user", "content": prompts.reviewer_user(question, previous)}]


async def generate(llm: LLM, model_key: str, question: str, previous: list[str], sample_id: str) -> Generation:
    return await llm.chat(model_key, stage_messages(question, previous), sample_id=sample_id)


async def run_cascade(llm: LLM, run_set: str, job: dict[str, Any], o1_override: Generation | None = None) -> Cascade:
    t: Task = job["task"]
    c = Cascade(id=job["id"], run_set=run_set, task_id=t.id, domain=t.domain, order=job["order"])
    texts: list[str] = []
    for i, m in enumerate(job["order"]):
        if i == 0 and o1_override is not None:
            g = o1_override
        else:
            g = await generate(llm, m, t.question, texts, sample_id=f"{job['id']}:{i}")
        c.stages.append(Stage(index=i + 1, model_key=m, role="generator" if i == 0 else "reviewer", generation=g))
        texts.append(g.text)
    return c


def plant_error(o1: str, claims: list[str], verifiable_correct: list[int], exemplars: list[Exemplar], form: str,
                enc: Encoder, post: PostProcessor, rng: random.Random) -> dict[str, Any] | None:
    pool = [x for x in exemplars if x.form == form] or exemplars
    if not verifiable_correct or not pool:
        return None
    ci = rng.choice(verifiable_correct)
    claim = claims[ci]
    sents = post.sentences(o1)
    Es, Ec, Ex = enc.encode(sents), enc.encode([claim]), enc.encode([x.text for x in pool])
    si = int(cosine(Ec, Es)[0].argmax())
    xi = int(cosine(Ec, Ex)[0].argmax())
    new_sents = list(sents)
    new_sents[si] = pool[xi].text
    return {"text": " ".join(new_sents), "replaced_sentence": sents[si], "source_claim": claim,
            "exemplar_id": pool[xi].id, "exemplar": pool[xi].text, "form": pool[xi].form}


class CascadeStore:
    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.done: dict[str, Cascade] = {}
        if path.exists():
            for r in read_jsonl(path):
                c = Cascade.from_dict(r)
                self.done[c.id] = c

    def add(self, c: Cascade) -> None:
        append_jsonl(self.path, c.to_dict(), self.lock)
        self.done[c.id] = c


async def run_set(cfg: Config, llm: LLM, spec: RunSetSpec, tasks: Sequence[Task], *, injector=None,
                  progress=None) -> list[Cascade]:
    store = CascadeStore(cfg.out_dir / "runs" / f"{spec.name}.jsonl")
    jobs = [j for j in plan(cfg, spec, tasks) if j["id"] not in store.done]

    async def one(j: dict[str, Any]) -> None:
        override = None
        inj = None
        if spec.kind == "injection":
            inj, override = await injector(j)
            if override is None:
                return
        c = await run_cascade(llm, spec.name, j, override)
        c.injection = inj
        store.add(c)
        if progress:
            progress(spec.name, len(store.done))

    await asyncio.gather(*(one(j) for j in jobs))
    return list(store.done.values())
