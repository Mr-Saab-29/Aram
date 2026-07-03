"""Tests for CSV loading."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_loader import REQUIRED_COLUMNS, load_asap2_assessments, load_assessments


def test_load_sample_assessments() -> None:
    df = load_assessments()

    assert len(df) == 20
    assert list(df.columns) == REQUIRED_COLUMNS
    assert df["human_score"].between(0, df["max_score"]).all()


def test_load_assessments_missing_column(tmp_path) -> None:
    path = tmp_path / "bad.csv"
    pd.DataFrame({"id": [1]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="Missing required columns"):
        load_assessments(path)


def test_load_asap2_assessments_normalizes_schema(tmp_path) -> None:
    path = tmp_path / "asap2.csv"
    pd.DataFrame(
        {
            "essay_id": ["a1", "a2"],
            "score": [4, 6],
            "full_text": ["Essay one", "Essay two"],
            "assignment": ["Write an essay.", "Write an essay."],
            "prompt_name": ["Prompt A", "Prompt A"],
            "economically_disadvantaged": ["Yes", "No"],
            "student_disability_status": ["No", "No"],
            "ell_status": ["No", "Yes"],
            "race_ethnicity": ["Group A", "Group B"],
            "gender": ["F", "M"],
        }
    ).to_csv(path, index=False)

    df = load_asap2_assessments(path)

    assert len(df) == 2
    assert set(REQUIRED_COLUMNS).issubset(df.columns)
    assert df["max_score"].tolist() == [6.0, 6.0]
    assert "race_ethnicity" in df.columns
