"""Prompt rendering."""

from __future__ import annotations

from src.utils import load_yaml


def load_prompts(path: str = "config/prompts.yaml") -> dict[str, str]:
    """Load prompt templates."""

    return load_yaml(path)


def render_prompt(
    prompt_name: str,
    question: str,
    candidate_answer: str,
    rubric: str,
    max_score: float,
) -> str:
    """Render a named prompt template."""

    prompts = load_prompts()
    if prompt_name not in prompts:
        valid = ", ".join(sorted(prompts))
        raise ValueError(f"Unknown prompt '{prompt_name}'. Choose one of: {valid}")
    return prompts[prompt_name].format(
        question=question,
        candidate_answer=candidate_answer,
        rubric=rubric,
        max_score=max_score,
    )

