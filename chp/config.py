from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ModelSpec:
    key: str
    provider: str
    model: str
    display: str
    base_url: str | None = None
    api_key_env: str | None = None


@dataclass(frozen=True)
class DecodingSpec:
    temperature: float = 0.7
    top_p: float = 0.95
    max_tokens: int = 1024


@dataclass(frozen=True)
class EstimatorParams:
    tau: float = 0.55
    tau_x: float = 0.70
    lambda_x: float = 0.50
    omega: tuple[float, ...] = (0.0, 0.5, 1.0, 0.9, 0.7)
    gamma: float = 10.0
    w_max: float = 0.40
    m: int = 5
    tau_a: float = 0.75
    tau_m: float = 0.62
    delta: float = 0.05

    def with_(self, **kw: Any) -> "EstimatorParams":
        d = asdict(self)
        d.update(kw)
        d["omega"] = tuple(d["omega"])
        return EstimatorParams(**d)


@dataclass(frozen=True)
class EncoderSpec:
    name: str = "sentence-transformers/all-mpnet-base-v2"
    window: int = 256
    stride: int = 128
    batch_size: int = 64
    device: str | None = None


@dataclass(frozen=True)
class NLISpec:
    name: str = "cross-encoder/nli-deberta-v3-large"
    batch_size: int = 32


@dataclass(frozen=True)
class SearchGrid:
    tau_x: tuple[float, ...] = (0.60, 0.65, 0.70, 0.75, 0.80)
    lambda_x: tuple[float, ...] = (0.0, 0.25, 0.50, 1.0)
    gamma: tuple[float, ...] = (5.0, 10.0, 20.0)
    w_max: tuple[float, ...] = (0.2, 0.3, 0.4, 0.5)
    tau_m: tuple[float, ...] = (0.52, 0.57, 0.62, 0.67, 0.72)
    outer_folds: int = 5
    inner_folds: int = 4


@dataclass(frozen=True)
class RunSetSpec:
    name: str
    kind: str
    depths: tuple[int, ...]
    orders: tuple[tuple[str, ...], ...]
    prompts_per_domain: int | None
    injections_per_prompt: int = 0


@dataclass(frozen=True)
class Config:
    seed: int
    data_dir: Path
    out_dir: Path
    models: dict[str, ModelSpec]
    decoding: DecodingSpec
    judge_model: str
    extractor_model: str
    baseline_model: str
    estimator: EstimatorParams
    encoder: EncoderSpec
    nli: NLISpec
    grid: SearchGrid
    run_sets: tuple[RunSetSpec, ...]
    concurrency: int = 8
    bootstrap: int = 2000
    rag_top_k: int = 5
    rag_bm25_k: int = 100
    raw: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.raw, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def run_set(self, name: str) -> RunSetSpec:
        for r in self.run_sets:
            if r.name == name:
                return r
        raise KeyError(name)


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(*paths: str | Path, overrides: dict[str, Any] | None = None) -> Config:
    raw: dict[str, Any] = {}
    for p in paths:
        raw = _merge(raw, yaml.safe_load(Path(p).read_text()) or {})
    if overrides:
        raw = _merge(raw, overrides)
    models = {k: ModelSpec(key=k, **v) for k, v in raw["models"].items()}
    est = raw.get("estimator", {})
    if "omega" in est:
        est = {**est, "omega": tuple(est["omega"])}
    grid = {k: tuple(v) if isinstance(v, list) else v for k, v in raw.get("grid", {}).items()}
    run_sets = tuple(
        RunSetSpec(
            name=r["name"],
            kind=r["kind"],
            depths=tuple(r["depths"]),
            orders=tuple(tuple(o) for o in r.get("orders", [])),
            prompts_per_domain=r.get("prompts_per_domain"),
            injections_per_prompt=r.get("injections_per_prompt", 0),
        )
        for r in raw["run_sets"]
    )
    return Config(
        seed=int(raw.get("seed", 2026)),
        data_dir=Path(raw.get("data_dir", "data")),
        out_dir=Path(raw.get("out_dir", "outputs")),
        models=models,
        decoding=DecodingSpec(**raw.get("decoding", {})),
        judge_model=raw["judge_model"],
        extractor_model=raw["extractor_model"],
        baseline_model=raw.get("baseline_model", raw["judge_model"]),
        estimator=EstimatorParams(**est),
        encoder=EncoderSpec(**raw.get("encoder", {})),
        nli=NLISpec(**raw.get("nli", {})),
        grid=SearchGrid(**grid),
        run_sets=run_sets,
        concurrency=int(raw.get("concurrency", 8)),
        bootstrap=int(raw.get("bootstrap", 2000)),
        rag_top_k=int(raw.get("rag_top_k", 5)),
        rag_bm25_k=int(raw.get("rag_bm25_k", 100)),
        raw=raw,
    )
