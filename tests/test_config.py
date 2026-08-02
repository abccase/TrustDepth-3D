from pathlib import Path

import pytest

from trustdepth3d.config import ProjectConfig


def test_base_config_has_frozen_protocol() -> None:
    cfg = ProjectConfig.load(Path("configs/base.yaml"))
    assert cfg.seed == 20260727
    assert cfg.model.repo_id.endswith("unidepth-v2-vits14")
    assert cfg.label.log_error_threshold == 0.22314355131420976
    assert cfg.data.frame_interval_s == 0.5


def test_load_reports_missing_top_level_key(tmp_path: Path) -> None:
    config_path = tmp_path / "missing-seed.yaml"
    config_path.write_text("device: cuda\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing config key: seed"):
        ProjectConfig.load(config_path)


def test_load_reports_missing_nested_key(tmp_path: Path) -> None:
    config_path = tmp_path / "missing-repo-id.yaml"
    config_path.write_text(
        "seed: 1\ndevice: cuda\nmodel: {}\ndata: {}\nlabel: {}\nevaluation: {}\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="missing config key: repo_id"):
        ProjectConfig.load(config_path)


def test_load_reports_empty_yaml_as_missing_seed(tmp_path: Path) -> None:
    config_path = tmp_path / "empty.yaml"
    config_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="missing config key: seed"):
        ProjectConfig.load(config_path)


@pytest.mark.parametrize("model_value", ["null", "1"], ids=["null", "scalar"])
def test_load_reports_non_mapping_model_section(tmp_path: Path, model_value: str) -> None:
    config_path = tmp_path / "non-mapping-model.yaml"
    config_path.write_text(
        f"seed: 1\ndevice: cuda\nmodel: {model_value}\ndata: {{}}\nlabel: {{}}\nevaluation: {{}}\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="missing config key: model"):
        ProjectConfig.load(config_path)
