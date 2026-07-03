"""Tests for scoring metrics."""

from __future__ import annotations

import pandas as pd

from src.metrics import compute_metrics, compute_subgroup_metrics, score_variance_across_prompts


def test_compute_metrics_basic() -> None:
    df = pd.DataFrame(
        {
            "human_score": [1, 2, 3],
            "ai_score": [1, 2, 4],
            "confidence": [0.5, 0.7, 0.9],
            "parse_failed": [False, False, False],
        }
    )

    metrics = compute_metrics(df)

    assert round(metrics["mae"], 4) == 0.3333
    assert round(metrics["rmse"], 4) == 0.5774
    assert round(metrics["exact_agreement"], 4) == 0.6667
    assert metrics["parse_failure_rate"] == 0.0


def test_score_variance_across_prompts() -> None:
    df = pd.DataFrame({"id": [1, 1, 2, 2], "ai_score": [8, 10, 5, 5]})

    variance = score_variance_across_prompts(df)

    assert variance.loc[variance["id"] == 1, "score_variance"].iloc[0] == 2.0
    assert variance.loc[variance["id"] == 2, "score_variance"].iloc[0] == 0.0


def test_compute_subgroup_metrics() -> None:
    df = pd.DataFrame(
        {
            "human_score": [4, 6, 5],
            "ai_score": [5, 4, 5],
            "parse_failed": [False, False, False],
            "gender": ["F", "M", "F"],
        }
    )

    subgroup = compute_subgroup_metrics(df, ["gender"])

    assert set(subgroup["subgroup_value"]) == {"F", "M"}
    assert subgroup.loc[subgroup["subgroup_value"] == "M", "mae"].iloc[0] == 2.0
