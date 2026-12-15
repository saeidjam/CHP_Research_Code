from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import Config
from .encoder import Encoder
from .estimator import DomainIndex, Judge, ground
from .io import load_exemplars, load_facts, read_jsonl, write_jsonl
from .llm import LLM
from .pipeline import rs_from_dict
from .schema import Transition
from .validation import (ValidationData, cross_fit_tau_m, judge_label_report, nested_cv, scorer_table,
                         transition_reliability)
from .stats import cohen_kappa


async def score_dev_claims(cfg: Config, enc: Encoder, llm: LLM, path: Path) -> pd.DataFrame:
    facts, ex = load_facts(cfg.data_dir), load_exemplars(cfg.data_dir)
    idx = {d: DomainIndex.build(facts[d], ex[d], enc) for d in facts}
    judge = Judge(llm, cfg.judge_model)
    rows = list(read_jsonl(path))

    async def one(r: dict[str, Any]) -> dict[str, Any]:
        g = ground([r["claim"]], idx[r["domain"]], enc, cfg.estimator.m)
        ev = [idx[r["domain"]].facts[j].text for j in g.evidence[0]]
        theta, meta = await judge(r["question"], r["claim"], r.get("response", ""), ev)
        return {**r, "s": float(g.s[0]), "max_sim_x": float(g.max_sim_x[0]),
                **{f"theta{i}": theta[i] for i in range(5)}, "judge_category": meta["category"]}

    out = await asyncio.gather(*(one(r) for r in rows))
    df = pd.DataFrame(out)
    df["human_category"] = df["human_category"].astype(int) - (1 if df["human_category"].min() >= 1 else 0)
    return df


def annotator_agreement(path: Path) -> dict[str, float]:
    rows = list(read_jsonl(path))
    if not rows or "annotator_1" not in rows[0]:
        return {}
    return {"kappa": cohen_kappa([r["annotator_1"] for r in rows], [r["annotator_2"] for r in rows])}


def estimator_validation(cfg: Config, df: pd.DataFrame, prevalence: float | None) -> dict[str, Any]:
    vd = ValidationData.from_frame(df)
    cv = nested_cv(vd, cfg.estimator, cfg.grid, seed=cfg.seed)
    tab = scorer_table(vd, cv["oof"], B=cfg.bootstrap, seed=cfg.seed)
    lab = judge_label_report(vd, prevalence)
    w = cv["chosen"]
    return {"scorers": tab, "ece_delta_ci": tab.attrs.get("ece_delta_ci"), "judge": lab,
            "chosen_params": cv["params_mode"], "outer_params": [vars(p) for p in w],
            "dev_prevalence": float(vd.y.mean()), "mean_h_dev": float(np.nanmean(cv["oof"]["h"]))}


def sample_transitions(cfg: Config, n: int = 200, min_per_category: int = 15) -> pd.DataFrame:
    rs = {}
    for r in read_jsonl(cfg.out_dir / "scores" / "core.jsonl"):
        rs[(r["cascade_id"], r["stage"])] = rs_from_dict(r)
    pool = []
    for r in read_jsonl(cfg.out_dir / "transitions" / "core.jsonl"):
        if r["kind"] != "adjacent":
            continue
        src, tgt = rs[(r["cascade_id"], r["step"])], rs[(r["cascade_id"], r["step"] + 1)]
        for f in r["fates"]:
            sc = src.claims[f["source"]]
            pool.append({"cascade_id": r["cascade_id"], "step": r["step"], "source": f["source"], "auto": f["label"],
                         "source_claim": sc.text, "source_hallucinated": sc.hallucinated,
                         "target_claim": tgt.claims[f["target"]].text if f["target"] is not None else None,
                         "merge_sim": f["sim"] if f["label"] in ("merged", "deleted_correct", "deleted_halluc") else None})
    df = pd.DataFrame(pool)
    freq = df["auto"].value_counts(normalize=True)
    cats = list(freq.index)
    base = {c: min(min_per_category, int((df.auto == c).sum())) for c in cats}
    rest = n - sum(base.values())
    extra = {c: int(round(rest * freq[c])) for c in cats}
    rng = np.random.default_rng(cfg.seed)
    parts = []
    for c in cats:
        k = base[c] + extra[c]
        g = df[df.auto == c]
        parts.append(g.iloc[rng.permutation(len(g))[: min(k, len(g))]])
    out = pd.concat(parts).sample(frac=1.0, random_state=cfg.seed).reset_index(drop=True)
    out["manual"] = ""
    write_jsonl(cfg.out_dir / "annotation" / "transition_sample.jsonl", out.to_dict("records"))
    write_jsonl(cfg.out_dir / "annotation" / "population_frequencies.jsonl",
                [{"label": k, "freq": float(v), "n": int((df.auto == k).sum())} for k, v in freq.items()])
    return out


def relabel(df: pd.DataFrame, tau_m: float) -> np.ndarray:
    out = df["auto"].values.copy()
    for i, r in enumerate(df.itertuples()):
        if r.auto in ("merged", "deleted_correct", "deleted_halluc") and r.merge_sim is not None and np.isfinite(r.merge_sim):
            out[i] = "merged" if r.merge_sim >= tau_m else ("deleted_halluc" if r.source_hallucinated else "deleted_correct")
    return out


def transition_validation(cfg: Config, path: Path) -> dict[str, Any]:
    df = pd.DataFrame(list(read_jsonl(path)))
    pf = {r["label"]: r["freq"] for r in read_jsonl(cfg.out_dir / "annotation" / "population_frequencies.jsonl")}
    npop = sum(r["n"] for r in read_jsonl(cfg.out_dir / "annotation" / "population_frequencies.jsonl"))
    seen = set(df["auto"]) | set(df["manual"])
    cats = [t.value for t in Transition if t.value in pf or t.value in seen]
    pf = {c: pf.get(c, 0.0) for c in cats}
    df.attrs["n_population"] = npop
    rel = transition_reliability(df, pf, cats, B=cfg.bootstrap, seed=cfg.seed)
    cf = cross_fit_tau_m(df, relabel, cfg.grid.tau_m, seed=cfg.seed)
    return {**rel, "cross_fit": cf}


async def nli_check(cfg: Config, enc: Encoder) -> dict[str, float]:
    from sentence_transformers import CrossEncoder
    model = CrossEncoder(cfg.nli.name)
    rs = {(r["cascade_id"], r["stage"]): rs_from_dict(r) for r in read_jsonl(cfg.out_dir / "scores" / "core.jsonl")}
    pairs = []
    for r in read_jsonl(cfg.out_dir / "transitions" / "core.jsonl"):
        if r["kind"] != "adjacent":
            continue
        for f in r["fates"]:
            if f["label"] == "corrected":
                pairs.append((rs[(r["cascade_id"], r["step"])].claims[f["source"]].text,
                              rs[(r["cascade_id"], r["step"] + 1)].claims[f["target"]].text))
    if not pairs:
        return {}
    logits = model.predict(pairs, batch_size=cfg.nli.batch_size)
    lab = np.asarray(logits).argmax(axis=1)
    names = [model.config.id2label[i].lower() for i in range(len(model.config.id2label))]
    rel = np.array([names[i] for i in lab])
    n = len(rel)
    return {"n": n, "contradiction": float((rel == "contradiction").mean()),
            "entailment": float((rel == "entailment").mean()), "neutral": float((rel == "neutral").mean())}
