from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import Config, load_config


def _encoder(cfg: Config, kind: str):
    if kind == "hashing":
        from .encoder import HashingEncoder
        return HashingEncoder(window=cfg.encoder.window, stride=cfg.encoder.stride)
    from .encoder import SentenceEncoder
    return SentenceEncoder(cfg.encoder, cfg.out_dir / "cache" / "embeddings")


def _jsonable(o: Any) -> Any:
    if isinstance(o, pd.DataFrame):
        return o.replace({np.nan: None}).to_dict("records")
    if isinstance(o, pd.Series):
        return o.to_dict()
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if hasattr(o, "__dict__") and not isinstance(o, type):
        return _jsonable(vars(o))
    return o


def cmd_check(cfg: Config, a) -> None:
    from .io import load_exemplars, load_facts, load_tasks, validate_resources
    print(json.dumps(validate_resources(load_tasks(cfg.data_dir), load_facts(cfg.data_dir), load_exemplars(cfg.data_dir)), indent=2))


def _pipeline(cfg: Config, a):
    from .pipeline import Pipeline
    return Pipeline(cfg, _encoder(cfg, a.encoder))


def cmd_generate(cfg: Config, a) -> None:
    p = _pipeline(cfg, a)
    asyncio.run(p.generate(a.sets))


def cmd_score(cfg: Config, a) -> None:
    p = _pipeline(cfg, a)
    asyncio.run(p.score(a.sets))


def cmd_baselines(cfg: Config, a) -> None:
    p = _pipeline(cfg, a)
    asyncio.run(p.baselines(Path(a.wiki) if a.wiki else None))


def cmd_validate_estimator(cfg: Config, a) -> None:
    from .llm import LLM
    from .validate import annotator_agreement, estimator_validation, score_dev_claims
    enc = _encoder(cfg, a.encoder)
    path = cfg.data_dir / "validation_claims.jsonl"
    df = asyncio.run(score_dev_claims(cfg, enc, LLM(cfg), path))
    df.to_json(cfg.out_dir / "validation_scored.jsonl", orient="records", lines=True)
    res = estimator_validation(cfg, df, a.prevalence)
    res["annotators"] = annotator_agreement(path)
    _dump(cfg, "validation", res)


def cmd_sample(cfg: Config, a) -> None:
    from .validate import sample_transitions
    df = sample_transitions(cfg, a.n, a.min_per_category)
    print(df["auto"].value_counts().to_string())


def cmd_validate_transitions(cfg: Config, a) -> None:
    from .validate import transition_validation
    _dump(cfg, "transition_validation", transition_validation(cfg, Path(a.annotations)))


def cmd_nli(cfg: Config, a) -> None:
    from .validate import nli_check
    _dump(cfg, "nli", asyncio.run(nli_check(cfg, _encoder(cfg, a.encoder))))


def _results(cfg: Config) -> Path:
    return Path(cfg.raw.get("results_dir") or cfg.out_dir / "results")


def _dump(cfg: Config, name: str, obj: Any) -> None:
    p = _results(cfg) / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(_jsonable(obj), indent=2))
    print(f"wrote {p}")


def _load(cfg: Config, name: str) -> Any:
    p = _results(cfg) / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def cmd_analyze(cfg: Config, a) -> None:
    from .analysis import Analysis
    an = Analysis(cfg, _encoder(cfg, a.encoder) if a.tau_sensitivity else None)
    R = an.run()
    _dump(cfg, "analysis", R)
    import pickle
    (_results(cfg) / "analysis.pkl").write_bytes(pickle.dumps(R))


def cmd_report(cfg: Config, a) -> None:
    import pickle
    from .analysis import Store, cascade_frame
    from .report import figures as F
    from .report.tables import write_all
    R = pickle.loads((_results(cfg) / "analysis.pkl").read_bytes())
    v = _load(cfg, "validation") or (json.loads((cfg.out_dir / "results" / "validation.json").read_text())
                                       if (cfg.out_dir / "results" / "validation.json").exists() else None)
    if v:
        R["validation"] = {**v, "scorers": pd.DataFrame(v["scorers"])}
    out = Path(a.out)
    names = {i + 1: cfg.models[m].display for i, m in enumerate(cfg.run_set("core").orders[0])}
    for p in write_all(R, out / "tables", names):
        print(f"wrote {p}")
    st = Store(cfg.out_dir)
    core = st.frame("core")
    cf = R["cascades"]
    figs = out / "figures"
    F.fig_stability(cf, figs)
    F.fig_amplification(cf, figs)
    F.fig_deltas(core, figs)
    F.fig_trajectories(core, figs)
    F.fig_drift(core, [r for r in st.trans("core")], figs)
    F.fig_claim_fates(R["per_question_transitions"], figs)
    if "injection" in R:
        F.fig_injection(R["injection"], figs)
    cfgs = []
    for _, r in R["chain"].iterrows():
        last = core[(core.depth == r.depth) & (core.stage == r.depth)]
        cfgs.append({"kind": "core", "H": r.HL, "quality": r.quality, "risk": last.risk.mean()})
    for kind, name in (("homogeneous", "homogeneous"), ("model order", "order")):
        df = st.frame(name)
        if not df.empty:
            c2 = cascade_frame(df)
            for _, g in c2.groupby(["order"]):
                cfgs.append({"kind": kind, "H": g.HL.mean(), "quality": g.quality.mean(), "risk": g.risk.mean()})
    b = st.frame("baselines")
    if not b.empty:
        for _, g in b.groupby("method"):
            cfgs.append({"kind": "baselines", "H": g.H.mean(), "quality": g.quality.mean(), "risk": g.risk.mean()})
    F.fig_quality(core, pd.DataFrame(cfgs), figs)
    print(f"figures in {figs}")


def cmd_export_prompts(cfg: Config, a) -> None:
    from .artifacts import export_prompts
    man = export_prompts(Path(a.dest))
    print(f"wrote {len(man['prompts'])} prompts to {a.dest}")


def cmd_export_release(cfg: Config, a) -> None:
    from .artifacts import export_release
    man = export_release(cfg, Path(a.dest))
    print(json.dumps({"files": len(man["files"]), "counts": man["counts"]}, indent=2))


def cmd_verify_release(cfg: Config, a) -> None:
    from .artifacts import verify_release
    rep = verify_release(Path(a.dest), recompute=not a.no_recompute)
    print(json.dumps(rep, indent=2))
    if not rep["ok"]:
        sys.exit(1)


def cmd_all(cfg: Config, a) -> None:
    sets = [r.name for r in cfg.run_sets]
    for fn in (cmd_check, cmd_generate, cmd_score):
        a.sets = sets
        fn(cfg, a)
    cmd_baselines(cfg, a)
    cmd_analyze(cfg, a)
    cmd_report(cfg, a)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="chp")
    ap.add_argument("-c", "--config", action="append", default=None)
    ap.add_argument("--encoder", choices=["sentence", "hashing"], default="sentence")
    ap.add_argument("--out", default="paper_artifacts")
    ap.add_argument("--release", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check-data")
    for name in ("generate", "score"):
        s = sub.add_parser(name)
        s.add_argument("sets", nargs="*", default=["core", "homogeneous", "order", "injection"])
    s = sub.add_parser("baselines"); s.add_argument("--wiki", default=None)
    s = sub.add_parser("validate-estimator"); s.add_argument("--prevalence", type=float, default=None)
    s = sub.add_parser("sample-transitions"); s.add_argument("--n", type=int, default=200); s.add_argument("--min-per-category", type=int, default=15)
    s = sub.add_parser("validate-transitions"); s.add_argument("annotations")
    sub.add_parser("nli")
    s = sub.add_parser("analyze"); s.add_argument("--tau-sensitivity", action="store_true")
    sub.add_parser("report")
    s = sub.add_parser("export-prompts"); s.add_argument("--dest", default="prompts")
    s = sub.add_parser("export-release"); s.add_argument("--dest", default="release")
    s = sub.add_parser("verify-release"); s.add_argument("--dest", default="release"); s.add_argument("--no-recompute", action="store_true")
    s = sub.add_parser("all"); s.add_argument("--wiki", default=None); s.add_argument("--tau-sensitivity", action="store_true", default=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.cmd == "verify-release":
        return cmd_verify_release(None, a)
    if a.release:
        rel = Path(a.release)
        cfg = load_config(rel / "config.yaml", overrides={"out_dir": str(rel), "data_dir": str(rel / "resources"),
                                                          "results_dir": str(Path(a.out) / "results")})
    else:
        cfg = load_config(*(a.config or ["configs/default.yaml"]))
    if a.cmd != "export-prompts":
        from .provenance import reject_simulated_inputs
        reject_simulated_inputs(cfg)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    _results(cfg).mkdir(parents=True, exist_ok=True)
    {"check-data": cmd_check, "generate": cmd_generate, "score": cmd_score, "baselines": cmd_baselines,
     "validate-estimator": cmd_validate_estimator, "sample-transitions": cmd_sample,
     "validate-transitions": cmd_validate_transitions, "nli": cmd_nli, "analyze": cmd_analyze,
     "report": cmd_report, "export-prompts": cmd_export_prompts, "export-release": cmd_export_release,
     "verify-release": cmd_verify_release, "all": cmd_all}[a.cmd](cfg, a)


if __name__ == "__main__":
    main(sys.argv[1:])
