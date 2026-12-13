"""Regression checks for public CLI configuration precedence."""

from types import SimpleNamespace

import pytest

from lung_wsi_agent_v2.config import AppConfig, load_config
from lung_wsi_agent_v2 import main as cli


@pytest.mark.parametrize("override", [False, True])
def test_ask_inherits_config_and_explicit_flags_override(monkeypatch, override):
    config = AppConfig(
        case_id="TEST", wsi_path="unused.svs",
        stage2={"planner_mode": "llm_guided", "max_agent_steps": 9,
                "max_diagnostic_passes": 3, "optional_vlm_on_inspect": True},
    )
    captured = {}

    class Runner:
        @classmethod
        def from_config(cls, supplied):
            captured["config"] = supplied
            return cls()

        def run(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(evidence_bank_path="evidence.json", answer_path="answer.json")

    monkeypatch.setattr(cli, "load_config", lambda _: config)
    monkeypatch.setattr(cli.WSIStaticDatabase, "load_json", lambda _: object())
    monkeypatch.setattr(cli, "AgenticSearchRunner", Runner)
    argv = ["ask", "--config", "real.local.yaml", "--database", "database.json", "--query", "test"]
    if override:
        argv += ["--max-agent-steps", "4", "--no-optional-vlm-on-inspect", "--planner-mode", "rule_only"]
    assert cli.main(argv) == 0
    assert captured["max_agent_steps"] == (4 if override else 9)
    assert captured["max_diagnostic_passes"] == 3
    assert captured["optional_vlm_on_inspect"] is (not override)
    assert captured["config"].stage2.planner_mode == ("rule_only" if override else "llm_guided")


def test_real_build_rejects_missing_wsi_before_model_loading(tmp_path):
    config = AppConfig(case_id="REAL", wsi_path=str(tmp_path / "missing.svs"),
                       mock_mode=False, runtime={"wsi_backend": "openslide_tiler"})
    with pytest.raises(FileNotFoundError, match="WSI is missing"):
        cli.validate_slide_input(config)


def test_endpoint_default_uses_environment_at_config_load(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.test/v1")
    config = load_config("configs/real.yaml")
    assert config.stage2.planner_base_url == "https://example.test/v1"
    assert config.runtime.vlm.base_url == "https://example.test/v1"
