from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ModelConfig:
    repo_id: str
    batch_size: int
    dtype: str
    base_resolution_level: int
    tta_resolution_levels: list[int]


@dataclass(frozen=True)
class DataConfig:
    root: str
    frame_interval_s: float
    max_pixels_per_frame: int
    min_depth_m: float
    max_depth_m: float
    max_rgb_depth_delta_s: float
    max_rgb_pose_delta_s: float


@dataclass(frozen=True)
class LabelConfig:
    log_error_threshold: float


@dataclass(frozen=True)
class EvaluationConfig:
    ece_bins: int
    coverages: list[float]
    voxel_size_m: float
    point_threshold_m: float


@dataclass(frozen=True)
class ProjectConfig:
    seed: int
    device: str
    model: ModelConfig
    data: DataConfig
    label: LabelConfig
    evaluation: EvaluationConfig

    @classmethod
    def load(cls, path: Path) -> ProjectConfig:
        with path.open(encoding="utf-8") as config_file:
            raw = yaml.safe_load(config_file)

        if not isinstance(raw, Mapping):
            raise ValueError("missing config key: seed")  # noqa: TRY004 - required API contract

        def required(values: Mapping[str, object], name: str) -> object:
            try:
                return values[name]
            except KeyError as exc:
                raise ValueError(f"missing config key: {name}") from exc

        def section(config_type: type[object], name: str) -> object:
            values = required(raw, name)
            if not isinstance(values, Mapping):
                raise ValueError(f"missing config key: {name}")  # noqa: TRY004 - required API contract
            return config_type(
                **{field.name: required(values, field.name) for field in fields(config_type)}
            )

        return cls(
            seed=required(raw, "seed"),
            device=required(raw, "device"),
            model=section(ModelConfig, "model"),
            data=section(DataConfig, "data"),
            label=section(LabelConfig, "label"),
            evaluation=section(EvaluationConfig, "evaluation"),
        )
