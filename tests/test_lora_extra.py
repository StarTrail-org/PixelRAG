"""The optional adapter dependency must be installable with the documented extra."""

import tomllib
from pathlib import Path

from packaging.requirements import Requirement


def test_lora_extra_declares_peft_without_adding_it_to_core():
    project = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    )["project"]
    lora = {
        Requirement(dep).name.lower()
        for dep in project["optional-dependencies"]["lora"]
    }
    core = {Requirement(dep).name.lower() for dep in project["dependencies"]}
    assert "peft" in lora
    assert "peft" not in core
