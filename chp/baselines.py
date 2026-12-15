from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Sequence

import numpy as np

from . import prompts
from .config import Config
from .encoder import Encoder, cosine
from .io import append_jsonl, read_jsonl
from .llm import LLM
from .schema import Generation, Task

_TOK = re.compile(r"[a-z0-9]+")


def tokenize(t: str) -> list[str]:
    return _TOK.findall(t.lower())


class Retriever:
    def __init__(self, passages: list[str], enc: Encoder, bm25_k: int, top_k: int):
        from rank_bm25 import BM25Okapi
        self.passages = passages
        self.bm25 = BM25Okapi([tokenize(p) for p in passages])
        self.enc, self.bm25_k, self.top_k = enc, bm25_k, top_k

    @classmethod
    def from_jsonl(cls, path: Path, enc: Encoder, bm25_k: int, top_k: int, words: int = 100) -> "Retriever":
        chunks: list[str] = []
        for r in read_jsonl(path):
            toks = r["text"].split()
            title = r.get("title", "")
            for i in range(0, len(toks), words):
                body = " ".join(toks[i:i + words])
                chunks.append(f"{title}: {body}" if title else body)
        return cls(chunks, enc, bm25_k, top_k)

    def __call__(self, query: str) -> list[str]:
        sc = self.bm25.get_scores(tokenize(query))
        cand = np.argsort(-sc)[: self.bm25_k]
        E = self.enc.encode([self.passages[i] for i in cand])
        q = self.enc.encode([query])
        order = np.argsort(-cosine(q, E)[0])[: self.top_k]
        return [self.passages[cand[i]] for i in order]


async def cot(llm: LLM, m: str, t: Task) -> Generation:
    g = await llm.chat(m, [{"role": "system", "content": prompts.COT}, {"role": "user", "content": t.question}],
                       sample_id=f"cot:{t.id}")
    txt = g.text.split("Answer:", 1)[1].strip() if "Answer:" in g.text else g.text
    return Generation(**{**g.__dict__, "text": txt})


async def self_refine(llm: LLM, m: str, t: Task, initial: Generation, rounds: int) -> list[Generation]:
    cur, out = initial, []
    for r in range(rounds):
        fb = await llm.chat(m, [{"role": "system", "content": prompts.SELF_REFINE_FEEDBACK},
                                {"role": "user", "content": f"Question:\n{t.question}\n\nAnswer:\n{cur.text}"}],
                            sample_id=f"sr_fb:{t.id}:{r}")
        cur = await llm.chat(m, [{"role": "system", "content": prompts.SELF_REFINE_REVISE},
                                 {"role": "user", "content": f"Question:\n{t.question}\n\nAnswer:\n{cur.text}\n\nCritique:\n{fb.text}"}],
                             sample_id=f"sr_rv:{t.id}:{r}")
        out.append(cur)
    return out


async def rag(llm: LLM, m: str, t: Task, retriever: Retriever) -> Generation:
    ps = retriever(t.question)
    return await llm.chat(m, [{"role": "system", "content": prompts.RAG},
                              {"role": "user", "content": prompts.rag_user(t.question, ps)}], sample_id=f"rag:{t.id}")


async def run_baselines(cfg: Config, llm: LLM, tasks: Sequence[Task], single: dict[str, Generation],
                        retriever: Retriever | None) -> Path:
    path = cfg.out_dir / "runs" / "baselines.jsonl"
    done = {(r["task_id"], r["method"]) for r in read_jsonl(path)} if path.exists() else set()
    m = cfg.baseline_model

    async def one(t: Task) -> None:
        rows = []
        if (t.id, "single") not in done and t.id in single:
            rows.append(("single", 1, single[t.id]))
        if (t.id, "cot") not in done:
            rows.append(("cot", 1, await cot(llm, m, t)))
        if (t.id, "self_refine_1") not in done or (t.id, "self_refine_2") not in done:
            sr = await self_refine(llm, m, t, single[t.id], 2)
            rows += [("self_refine_1", 2, sr[0]), ("self_refine_2", 3, sr[1])]
        if retriever is not None and (t.id, "rag") not in done:
            rows.append(("rag", 1, await rag(llm, m, t, retriever)))
        for method, gens, g in rows:
            append_jsonl(path, {"task_id": t.id, "domain": t.domain, "method": method, "generations": gens,
                                "generation": g.__dict__})

    await asyncio.gather(*(one(t) for t in tasks))
    return path
