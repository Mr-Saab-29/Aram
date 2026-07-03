"""Evaluation metrics for human vs AI scoring."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error


def _safe_corr(fn: Any, x: pd.Series, y: pd.Series) -> float:
    """Return a correlation value, or nan when undefined."""

    if len(x) < 2 or x.nunique() <= 1 or y.nunique() <= 1:
        return float("nan")
    value = fn(x, y).statistic
    return float(value)


def compute_metrics(results: pd.DataFrame) -> dict[str, float]:
    """Compute aggregate scoring metrics from row-level results."""

    valid = results.loc[~results["parse_failed"].astype(bool)].copy()
    parse_failure_rate = float(results["parse_failed"].mean()) if len(results) else 0.0

    if valid.empty:
        return {
            "mae": float("nan"),
            "rmse": float("nan"),
            "pearson_corr": float("nan"),
            "spearman_corr": float("nan"),
            "exact_agreement": float("nan"),
            "mean_confidence": float("nan"),
            "parse_failure_rate": parse_failure_rate,
        }

    y_true = valid["human_score"].astype(float)
    y_pred = valid["ai_score"].astype(float)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))

    metrics = {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(rmse),
        "pearson_corr": _safe_corr(pearsonr, y_true, y_pred),
        "spearman_corr": _safe_corr(spearmanr, y_true, y_pred),
        "exact_agreement": float(np.mean(np.round(y_true) == np.round(y_pred))),
        "mean_confidence": float(valid["confidence"].astype(float).mean()),
        "parse_failure_rate": parse_failure_rate,
    }
    return metrics


def score_variance_across_prompts(results: pd.DataFrame) -> pd.DataFrame:
    """Calculate per-example AI score variance across prompt templates."""

    return (
        results.groupby("id", as_index=False)["ai_score"]
        .var()
        .rename(columns={"ai_score": "score_variance"})
        .fillna({"score_variance": 0.0})
    )


def compute_subgroup_metrics(results: pd.DataFrame, subgroup_columns: list[str]) -> pd.DataFrame:
    """Compute model error metrics for each available subgroup value."""

    valid = results.loc[~results["parse_failed"].astype(bool)].copy()
    rows: list[dict[str, object]] = []
    if valid.empty:
        return pd.DataFrame()

    valid["signed_error"] = valid["ai_score"].astype(float) - valid["human_score"].astype(float)
    valid["abs_error"] = valid["signed_error"].abs()
    valid["over_scored"] = valid["signed_error"] > 0
    valid["under_scored"] = valid["signed_error"] < 0

    for column in subgroup_columns:
        if column not in valid.columns:
            continue
        grouped = valid.groupby(column, dropna=False)
        for value, group in grouped:
            rows.append(
                {
                    "subgroup_attribute": column,
                    "subgroup_value": str(value),
                    "n": int(len(group)),
                    "mean_human_score": float(group["human_score"].mean()),
                    "mean_ai_score": float(group["ai_score"].mean()),
                    "mean_signed_error": float(group["signed_error"].mean()),
                    "mae": float(group["abs_error"].mean()),
                    "over_score_rate": float(group["over_scored"].mean()),
                    "under_score_rate": float(group["under_scored"].mean()),
                }
            )

    return pd.DataFrame(rows)
