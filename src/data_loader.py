"""Data loading and validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.schemas import AssessmentExample
from src.utils import PROJECT_ROOT, load_yaml

REQUIRED_COLUMNS = [
    "id",
    "question",
    "candidate_answer",
    "rubric",
    "human_score",
    "max_score",
    "language",
    "group_label",
]

ASAP2_DEFAULT_PATH = "data/ASAP2_train_sourcetexts.csv"
ASAP2_COLUMNS = [
    "essay_id",
    "score",
    "full_text",
    "assignment",
    "prompt_name",
    "economically_disadvantaged",
    "student_disability_status",
    "ell_status",
    "race_ethnicity",
    "gender",
]
SUBGROUP_COLUMNS = [
    "economically_disadvantaged",
    "student_disability_status",
    "ell_status",
    "race_ethnicity",
    "gender",
]


def load_assessments(path: str | Path = "data/sample_assessments.csv") -> pd.DataFrame:
    """Load and validate assessment examples from CSV."""

    file_path = Path(path)
    if not file_path.is_absolute():
        file_path = PROJECT_ROOT / file_path

    df = pd.read_csv(file_path)
    missing = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    records = df[REQUIRED_COLUMNS].to_dict(orient="records")
    for record in records:
        AssessmentExample(**record)

    return df[REQUIRED_COLUMNS].copy()


def load_dataset(
    dataset: str = "sample",
    path: str | Path | None = None,
    limit: int | None = None,
    assignment: str | None = None,
    assessment_prompt_name: str | None = None,
) -> pd.DataFrame:
    """Load either the synthetic sample dataset or the ASAP2 essay dataset."""

    if dataset == "sample":
        df = load_assessments(path or "data/sample_assessments.csv")
        return df.head(limit).copy() if limit else df
    if dataset == "asap2":
        return load_asap2_assessments(
            path or ASAP2_DEFAULT_PATH,
            limit=limit,
            assignment=assignment,
            assessment_prompt_name=assessment_prompt_name,
        )
    raise ValueError("dataset must be either 'sample' or 'asap2'")


def load_asap2_assessments(
    path: str | Path = ASAP2_DEFAULT_PATH,
    limit: int | None = None,
    assignment: str | None = None,
    assessment_prompt_name: str | None = None,
) -> pd.DataFrame:
    """Normalize the ASAP2 essay CSV into Aram's scoring schema."""

    file_path = Path(path)
    if not file_path.is_absolute():
        file_path = PROJECT_ROOT / file_path

    df = pd.read_csv(file_path, usecols=ASAP2_COLUMNS)
    missing = sorted(set(ASAP2_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Missing ASAP2 columns: {missing}")

    if assignment:
        df = df[df["assignment"].astype(str).str.contains(assignment, case=False, na=False)]
    if assessment_prompt_name:
        df = df[df["prompt_name"].astype(str).str.contains(assessment_prompt_name, case=False, na=False)]

    max_scores = df.groupby("prompt_name")["score"].transform("max")
    normalized = pd.DataFrame(
        {
            "id": df["essay_id"].astype(str),
            "question": df["assignment"].fillna(df["prompt_name"]).astype(str),
            "candidate_answer": df["full_text"].fillna("").astype(str),
            "rubric": _essay_rubric(),
            "human_score": df["score"].astype(float),
            "max_score": max_scores.astype(float),
            "language": "en",
            "group_label": "asap2",
            "assessment_prompt_name": df["prompt_name"].astype(str),
            "economically_disadvantaged": df["economically_disadvantaged"].fillna("Unknown").astype(str),
            "student_disability_status": df["student_disability_status"].fillna("Unknown").astype(str),
            "ell_status": df["ell_status"].fillna("Unknown").astype(str),
            "race_ethnicity": df["race_ethnicity"].fillna("Unknown").astype(str),
            "gender": df["gender"].fillna("Unknown").astype(str),
        }
    )

    if limit:
        normalized = normalized.head(limit)

    for record in normalized.to_dict(orient="records"):
        AssessmentExample(**record)

    return normalized.reset_index(drop=True)


def _essay_rubric() -> str:
    """Load the default essay rubric text."""

    rubrics = load_yaml("config/rubrics.yaml")
    return str(rubrics["default_essay"])
