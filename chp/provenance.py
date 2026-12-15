"""Reject explicitly marked legacy demonstration inputs in research workflows.

A missing marker does not establish empirical authenticity.
"""
from pathlib import Path
import json

from .config import Config
from .io import read_jsonl


def reject_simulated_inputs(cfg: Config) -> None:
    """Reject known simulation metadata without attempting to certify provenance."""
    if cfg.raw.get("synthetic"):
        raise ValueError("Configuration identifies simulated inputs.")
    roots = {cfg.data_dir.resolve(), cfg.out_dir.resolve()}
    # Also inspect the parent of an exported resources directory.
    if cfg.data_dir.name == "resources":
        roots.add(cfg.data_dir.resolve().parent)
    for root in roots:
        if (root / "SYNTHETIC_DATA_NOTICE.md").exists():
            raise ValueError(f"Marked simulation inputs are not accepted: {root}")
        manifest = root / "MANIFEST.json"
        if manifest.is_file() and json.loads(manifest.read_text()).get("synthetic"):
            raise ValueError(f"Marked simulation release is not accepted: {root}")
        for path in root.rglob("*.jsonl*"):
            if not path.is_file() or not path.name.endswith((".jsonl", ".jsonl.gz")):
                continue
            if any(row.get("synthetic") for row in read_jsonl(path)):
                raise ValueError(f"Marked simulation records are not accepted: {path}")
