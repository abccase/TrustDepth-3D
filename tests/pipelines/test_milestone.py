from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from trustdepth3d.pipelines.milestone import generate_m2_report


def test_m2_report_continues_when_ranking_is_informative_but_pseudo_probability_is_bad(
    tmp_path: Path,
) -> None:
    train = pd.DataFrame({"raw_risk": np.linspace(0.0, 1.0, 100)})
    validation = pd.DataFrame(
        {
            "sequence": ["s1"] * 50 + ["s2"] * 50,
            "raw_risk": np.linspace(0.0, 1.0, 100),
            "bad_label": np.array([False] * 80 + [True] * 20),
        }
    )
    train_path = tmp_path / "train.parquet"
    validation_path = tmp_path / "validation.parquet"
    train.to_parquet(train_path, index=False)
    validation.to_parquet(validation_path, index=False)
    audit = {
        "global": {
            "raw_risk": {"auroc": 0.71, "auprc": 0.3, "aurc": 0.08, "ause": 0.04},
            "raw_percentile": {"auroc": 0.75, "auprc": 0.31, "aurc": 0.07, "ause": 0.03},
        },
        "sequences": [
            {"sequence": "s1", "raw_p50": 0.4, "raw_iqr": 0.1, "bad_rate": 0.1},
            {"sequence": "s2", "raw_p50": 0.6, "raw_iqr": 0.1, "bad_rate": 0.3},
        ],
    }
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps(audit), encoding="utf-8")

    result = generate_m2_report(
        train_path,
        validation_path,
        audit_path,
        tmp_path / "m2.md",
        tmp_path / "m2.json",
        tmp_path / "reliability.png",
    )

    assert result["decision"] == "CONTINUE_CALIBRATION"
    assert result["diagnostic_pseudo_probability"]["ece"] > 0.03
    report = (tmp_path / "m2.md").read_text(encoding="utf-8")
    assert "CONTINUE_CALIBRATION" in report
    assert "diagnostic pseudo-probability" in report
    assert json.loads((tmp_path / "m2.json").read_text()) == result
    assert (tmp_path / "reliability.png").is_file()
