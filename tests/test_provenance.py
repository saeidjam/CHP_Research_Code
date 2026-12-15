"""Unit tests for explicit legacy simulation markers and safe artifact export."""
import json
from pathlib import Path
import pytest
from chp.artifacts import export_release
from chp.config import load_config
from chp.provenance import reject_simulated_inputs

ROOT = Path(__file__).resolve().parents[1]

@pytest.fixture
def cfg(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    return load_config(ROOT / "configs/default.yaml", overrides={"data_dir": str(data), "out_dir": str(tmp_path / "out")})

def test_notice_rejected(cfg):
    (cfg.data_dir / "SYNTHETIC_DATA_NOTICE.md").write_text("test marker")
    with pytest.raises(ValueError, match="Marked simulation"):
        reject_simulated_inputs(cfg)

def test_tagged_records_rejected(cfg):
    (cfg.data_dir / "tasks.jsonl").write_text(json.dumps({"synthetic": True}) + "\n")
    with pytest.raises(ValueError, match="Marked simulation records"):
        reject_simulated_inputs(cfg)

def test_manifest_rejected(cfg):
    (cfg.data_dir / "MANIFEST.json").write_text(json.dumps({"synthetic": True}))
    with pytest.raises(ValueError, match="Marked simulation release"):
        reject_simulated_inputs(cfg)

def test_missing_data_prevents_export(cfg, tmp_path):
    dest = tmp_path / "release"
    with pytest.raises(FileNotFoundError, match="Required research input missing"):
        export_release(cfg, dest)
    assert not dest.exists()
