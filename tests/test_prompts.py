import json
from pathlib import Path

from chp.artifacts import rendered_prompts

ROOT = Path(__file__).resolve().parents[1]


def test_prompt_files_match_package():
    man = json.loads((ROOT / "prompts" / "manifest.json").read_text())
    rendered = rendered_prompts()
    assert set(man["prompts"]) == set(rendered)
    for name, text in rendered.items():
        assert (ROOT / "prompts" / f"{name}.txt").read_text(encoding="utf-8") == text + "\n", name
