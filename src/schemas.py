"""Pydantic schemas used across Aram."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class AssessmentExample(BaseModel):
    """A single human-scored assessment example."""

    id: int | str
    question: str
    candidate_answer: str
    rubric: str
    human_score: float
    max_score: float
    language: str
    group_label: str
    assessment_prompt_name: str | None = None
    economically_disadvantaged: str | None = None
    student_disability_status: str | None = None
    ell_status: str | None = None
    race_ethnicity: str | None = None
    gender: str | None = None


class ScoreResult(BaseModel):
    """Normalized provider scoring response."""

    score: float = Field(ge=0)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    explanation: str = ""
    parse_failed: bool = False
    error: str | None = None

    @field_validator("explanation", mode="before")
    @classmethod
    def stringify_explanation(cls, value: object) -> str:
        return "" if value is None else str(value)
