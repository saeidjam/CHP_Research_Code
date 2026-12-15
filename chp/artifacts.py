from __future__ import annotations

import datetime as dt
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from . import __version__, prompts
from .cascade import stage_messages
from .config import Config
from .io import read_jsonl, write_jsonl

PROMPT_SPECS = {
    "generator_system": lambda: prompts.GENERATOR,
    "generator_user": lambda: "{question}",
    "reviewer_system": lambda: prompts.REVIEWER,
    "reviewer_user": lambda: prompts.reviewer_user("{question}", ["{answer_1}", "{answer_2}"]),
    "extractor_system": lambda: prompts.EXTRACTOR,
    "extractor_user": lambda: "{response}",
    "judge_system": prompts.judge_system,
    "judge_user": lambda: prompts.judge_user("{task}", "{claim}", "{response_context}", ["{evidence_1}", "{evidence_m}"]),
    "quality_system": lambda: prompts.QUALITY,
    "quality_user": lambda: prompts.quality_user("{question}", "{answer}"),
    "cot_system": lambda: prompts.COT,
    "self_refine_feedback_system": lambda: prompts.SELF_REFINE_FEEDBACK,
    "self_refine_feedback_user": lambda: "Question:\n{question}\n\nAnswer:\n{answer}",
    "self_refine_revise_system": lambda: prompts.SELF_REFINE_REVISE,
    "self_refine_revise_user": lambda: "Question:\n{question}\n\nAnswer:\n{answer}\n\nCritique:\n{critique}",
    "rag_system": lambda: prompts.RAG,
    "rag_user": lambda: prompts.rag_user("{question}", ["{passage_1}", "{passage_k}"]),
}

RUN_SETS = ("core", "homogeneous", "order", "injection", "baselines")
RESOURCE_FILES = ("tasks.jsonl", "reference_facts.jsonl", "error_exemplars.jsonl")
ANNOTATION_FILES = ("validation_claims.jsonl", "transition_annotations.jsonl")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rendered_prompts() -> dict[str, str]:
    return {k: fn() for k, fn in PROMPT_SPECS.items()}


def export_prompts(dest: Path) -> dict[str, Any]:
    dest.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, text in rendered_prompts().items():
        p = dest / f"{name}.txt"
        p.write_text(text + "\n", encoding="utf-8")
        files[name] = {"file": p.name, "sha256": sha256(p)}
    man = {"package_version": __version__, "prompts": files,
           "decoding": {"generation": {"temperature": 0.7, "top_p": 0.95, "max_tokens": 1024},
                        "judge_extractor_quality": {"temperature": 0.0, "response_format": "json_object"}}}
    (dest / "manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    return man


def _raw_rows(cfg: Config, name: str) -> list[dict[str, Any]]:
    p = cfg.out_dir / "runs" / f"{name}.jsonl"
    if not p.exists():
        return []
    tasks = {r["id"]: r for r in read_jsonl(cfg.data_dir / "tasks.jsonl")}
    rows = []
    if name == "baselines":
        for r in read_jsonl(p):
            g = r["generation"]
            rows.append({"run_set": name, "task_id": r["task_id"], "domain": r["domain"], "method": r["method"],
                         "generations": r["generations"], "output": g["text"], **_gen_meta(g)})
        return rows
    for c in read_jsonl(p):
        q = tasks[c["task_id"]]["question"]
        prev: list[str] = []
        for s in c["stages"]:
            g = s["generation"]
            injected = bool(c.get("injection")) and s["index"] == 1
            rows.append({"run_set": name, "cascade_id": c["id"], "task_id": c["task_id"], "domain": c["domain"],
                         "order": c["order"], "depth": len(c["order"]), "stage": s["index"], "model_key": s["model_key"],
                         "role": s["role"], "messages": None if injected else stage_messages(q, prev),
                         "output": g["text"], "injected": injected,
                         "injection": c.get("injection") if injected else None, **_gen_meta(g)})
            prev.append(g["text"])
    return rows


def _gen_meta(g: dict[str, Any]) -> dict[str, Any]:
    return {k: g.get(k) for k in ("requested_model", "returned_model", "fingerprint", "latency_s", "input_tokens", "output_tokens")}


def _claim_rows(score_rows: list[dict[str, Any]], facts: dict[str, list[str]]) -> list[dict[str, Any]]:
    out = []
    for r in score_rows:
        meta = r.get("judge_meta") or [None] * len(r["claims"])
        ids = facts.get(r.get("domain"), [])
        for j, (c, m) in enumerate(zip(r["claims"], meta)):
            out.append({"run_set": r.get("run_set"), "cascade_id": r["cascade_id"], "stage": r["stage"],
                        "method": r.get("method"), "domain": r.get("domain"), "claim_index": j, "claim": c["text"],
                        "s": c["s"], "max_sim_exemplar": c.get("sx"), "psi": c["psi"], "b": c["b"], "theta": c["theta"],
                        "q": c["q"], "w": c["w"], "h": c["h"], "label": c["label"], "grounded": c["grounded"],
                        "verifiable": c["verifiable"],
                        "reference_fact": ids[c["pi"]] if ids and c["pi"] < len(ids) else c["pi"],
                        "evidence": [ids[e] if ids and e < len(ids) else e for e in c["evidence"]],
                        "judge_justification": (m or {}).get("justification"),
                        "judge_evidence_ids": (m or {}).get("evidence_ids"),
                        "judge_returned_model": (m or {}).get("returned_model")})
    return out


def export_release(cfg: Config, dest: Path) -> dict[str, Any]:
    from .provenance import reject_simulated_inputs
    reject_simulated_inputs(cfg)
    for name in RESOURCE_FILES + ANNOTATION_FILES:
        if not (cfg.data_dir / name).is_file():
            raise FileNotFoundError(f"Required research input missing: {cfg.data_dir / name}")
    if not (cfg.out_dir / "runs" / "core.jsonl").is_file():
        raise FileNotFoundError("Core run outputs are required before export.")
    if not (cfg.out_dir / "scores" / "core.jsonl").is_file():
        raise FileNotFoundError("Core scored outputs are required before export.")
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(f"Export destination already exists: {dest}. Choose a new destination.")
    dest.mkdir(parents=True)
    export_prompts(dest / "prompts")
    for f in RESOURCE_FILES:
        if (cfg.data_dir / f).exists():
            write_jsonl(dest / "resources" / f, read_jsonl(cfg.data_dir / f))
    facts: dict[str, list[str]] = defaultdict(list)
    for r in read_jsonl(cfg.data_dir / "reference_facts.jsonl"):
        facts[r["domain"]].append(r["id"])
    observed: dict[str, Counter] = defaultdict(Counter)
    counts: dict[str, dict[str, int]] = {}
    for name in RUN_SETS:
        raw = _raw_rows(cfg, name)
        if raw:
            write_jsonl(dest / "raw_outputs" / f"{name}.jsonl.gz", raw)
            for r in raw:
                observed[r.get("model_key") or cfg.baseline_model][r.get("returned_model") or "unreported"] += 1
        sp = cfg.out_dir / "scores" / f"{name}.jsonl"
        tp = cfg.out_dir / "transitions" / f"{name}.jsonl"
        sc = list(read_jsonl(sp)) if sp.exists() else []
        if sc:
            write_jsonl(dest / "scores" / f"{name}.jsonl.gz", sc)
            write_jsonl(dest / "claim_logs" / f"{name}.jsonl.gz", _claim_rows(sc, facts))
        if tp.exists():
            write_jsonl(dest / "transitions" / f"{name}.jsonl.gz", read_jsonl(tp))
        counts[name] = {"responses": len(raw), "scored_responses": len(sc),
                        "claims": sum(len(r["claims"]) for r in sc)}
    for f in ANNOTATION_FILES:
        if (cfg.data_dir / f).exists():
            write_jsonl(dest / "annotations" / f, read_jsonl(cfg.data_dir / f))
    for extra in ("validation_scored.jsonl",):
        if (cfg.out_dir / extra).exists():
            write_jsonl(dest / "annotations" / extra, read_jsonl(cfg.out_dir / extra))
    for p in sorted((cfg.out_dir / "annotation").glob("*.jsonl")) if (cfg.out_dir / "annotation").exists() else []:
        write_jsonl(dest / "annotations" / p.name, read_jsonl(p))
    for p in sorted((cfg.out_dir / "results").glob("*.json")) if (cfg.out_dir / "results").exists() else []:
        (dest / "results").mkdir(exist_ok=True)
        shutil.copy2(p, dest / "results" / p.name)
    (dest / "config.yaml").write_text(yaml.safe_dump(json.loads(json.dumps(cfg.raw, default=str)), sort_keys=False))
    files = []
    for p in sorted(dest.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.json":
            rows = None
            if p.name.endswith((".jsonl", ".jsonl.gz")):
                rows = sum(1 for _ in read_jsonl(p))
            files.append({"path": str(p.relative_to(dest)), "sha256": sha256(p), "bytes": p.stat().st_size, "rows": rows})
    manifest = {"name": "CHP research artifact package",
                "provenance_status": "user-supplied inputs; empirical provenance not independently verified", "package_version": __version__,
                "created_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
                "config_fingerprint": cfg.fingerprint(),
                "models": {k: {"provider": m.provider, "requested": m.model, "display": m.display,
                               "returned": dict(observed.get(k, {}))} for k, m in cfg.models.items()},
                "counts": counts, "files": files}
    (dest / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


REQUIRED = {"raw_outputs": {"cascade_id", "stage", "model_key", "output", "returned_model"},
            "claim_logs": {"cascade_id", "stage", "claim", "s", "theta", "q", "h", "label", "verifiable"},
            "transitions": {"kind", "cascade_id"}}


def verify_release(dest: Path, recompute: bool = True, tol: float = 1e-9) -> dict[str, Any]:
    dest = Path(dest)
    man = json.loads((dest / "MANIFEST.json").read_text())
    problems: list[str] = []
    for f in man["files"]:
        p = dest / f["path"]
        if not p.exists():
            problems.append(f"missing {f['path']}")
        elif sha256(p) != f["sha256"]:
            problems.append(f"checksum mismatch {f['path']}")
    def rows(p: Path):
        try:
            yield from read_jsonl(p)
        except Exception as e:
            problems.append(f"unreadable {p.relative_to(dest)}: {type(e).__name__}")

    for folder, keys in REQUIRED.items():
        for p in sorted((dest / folder).glob("*.jsonl.gz")) if (dest / folder).exists() else []:
            for i, r in enumerate(rows(p)):
                miss = keys - set(r)
                if folder == "raw_outputs" and "method" in r:
                    miss -= {"cascade_id", "stage", "model_key"}
                if miss:
                    problems.append(f"{p.name}:{i} missing {sorted(miss)}")
                    break
    for p in sorted((dest / "transitions").glob("*.jsonl.gz")) if (dest / "transitions").exists() else []:
        bad = sum(1 for r in rows(p) if r["kind"] == "adjacent" and not (r["flow_balanced"] and r["partition_ok"]))
        if bad:
            problems.append(f"{p.name}: {bad} transitions violate partition or flow balance")
    from .prompts import judge_system
    if (dest / "prompts" / "judge_system.txt").exists() and (dest / "prompts" / "judge_system.txt").read_text().rstrip("\n") != judge_system():
        problems.append("prompts differ from the installed package")
    report: dict[str, Any] = {"files": len(man["files"]), "synthetic": bool(man.get("synthetic")), "problems": problems}
    if man.get("synthetic"):
        report["warning"] = "SYNTHETIC DEMONSTRATION DATA: not the data of the paper."
    if recompute and not problems and (dest / "results" / "analysis.json").exists() and (dest / "scores" / "core.jsonl.gz").exists():
        from .analysis import Analysis
        from .config import load_config
        cfg = load_config(dest / "config.yaml", overrides={"out_dir": str(dest), "data_dir": str(dest / "resources")})
        an = Analysis(cfg)
        for step in (an.overall, an.chain, an.decompositions, an.transitions):
            step()
        ref = json.loads((dest / "results" / "analysis.json").read_text())
        checks = {
            "chain.HL": ([r["HL"] for r in ref["chain"]], an.R["chain"]["HL"].tolist()),
            "chain.alpha": ([r["alpha"] for r in ref["chain"]], an.R["chain"]["alpha"].tolist()),
            "h_decomp.delta": ([ref["h_decomp"]["delta"]], [an.R["h_decomp"]["delta"]]),
            "ledger.NFB": ([ref["ledger"]["pooled"]["NFB"]], [an.R["ledger"]["pooled"]["NFB"]]),
        }
        diffs = {}
        for k, (a, b) in checks.items():
            d = float(np.nanmax(np.abs(np.asarray(a, float) - np.asarray(b, float))))
            diffs[k] = d
            if not d <= tol:
                problems.append(f"recomputed {k} differs by {d:.3g}")
        report["recomputed_max_abs_diff"] = diffs
    report["ok"] = not problems
    return report

