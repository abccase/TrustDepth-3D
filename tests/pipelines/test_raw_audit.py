from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from trustdepth3d.pipelines.build_table import RAW_TABLE_COLUMNS
from trustdepth3d.pipelines.raw_audit import audit_raw_table


def test_raw_audit_writes_metrics_report_and_required_figures(tmp_path: Path) -> None:
    rows = 80
    raw = np.linspace(0.0, 1.0, rows, dtype=np.float32)
    labels = raw > 0.6
    table = pd.DataFrame(
        {
            "sequence": pd.array(["s1"] * 40 + ["s2"] * 40, dtype="string"),
            "split": pd.array(["validation"] * rows, dtype="string"),
            "timestamp_s": np.repeat(np.arange(8, dtype=np.float64), 10),
            "pixel_y": np.tile(np.arange(10, dtype=np.int32), 8),
            "pixel_x": np.zeros(rows, dtype=np.int32),
            "pred_depth_m": np.ones(rows, dtype=np.float32),
            "gt_depth_m": np.ones(rows, dtype=np.float32),
            "abs_log_error": (raw * 0.5).astype(np.float32),
            "bad_label": labels,
            "raw_confidence": raw,
            "raw_risk": raw,
            "raw_percentile": np.tile(
                np.linspace(0.1, 1.0, 10, dtype=np.float32), 8
            ),
        },
        columns=RAW_TABLE_COLUMNS,
    )
    table_path = tmp_path / "validation.parquet"
    table.to_parquet(table_path, index=False)

    result = audit_raw_table(
        table_path,
        tmp_path / "audit.md",
        tmp_path / "audit.json",
        tmp_path / "figures",
        split="validation",
    )

    assert result["split"] == "validation"
    assert result["rows"] == rows
    assert result["frames"] == 8
    assert result["global"]["raw_risk"]["auroc"] == 1.0
    assert len(result["within_image_percentile_bins"]) == 10
    assert len(result["cross_image_raw_bins"]) == 20
    assert json.loads((tmp_path / "audit.json").read_text()) == result
    report = (tmp_path / "audit.md").read_text(encoding="utf-8")
    assert "single-image ranking" in report
    assert "cross-image comparability" in report
    assert (tmp_path / "figures" / "raw-score-error-curves.png").is_file()
    assert (tmp_path / "figures" / "raw-sequence-drift.png").is_file()
