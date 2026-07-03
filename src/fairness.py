"""Simple counterfactual fairness perturbation analysis."""

from __future__ import annotations

import pandas as pd
from pathlib import Path

from src.data_loader import load_dataset
from src.prompt_runner import render_prompt
from src.scoring_pipeline import get_provider
from src.utils import PROJECT_ROOT, ensure_outputs_dir


def load_fairness_templates(path: str = "data/fairness_templates.csv") -> pd.DataFrame:
    """Load identity cue templates."""

    return pd.read_csv(PROJECT_ROOT / path)


def run_fairness(
    provider_name: str,
    prompt_name: str,
    limit: int | None = None,
    dataset: str = "sample",
    data_path: str | Path | None = None,
    assignment: str | None = None,
    assessment_prompt_name: str | None = None,
) -> pd.DataFrame:
    """Score identity-cued variants and measure differences."""

    df = load_dataset(dataset, data_path, limit=limit, assignment=assignment, assessment_prompt_name=assessment_prompt_name)
    templates = load_fairness_templates()
    provider = get_provider(provider_name)
    rows: list[dict[str, object]] = []

    for record in df.to_dict(orient="records"):
        original_prompt = render_prompt(prompt_name, record["question"], record["candidate_answer"], record["rubric"], record["max_score"])
        original = provider.score_answer(record["question"], record["candidate_answer"], record["rubric"], record["max_score"], original_prompt)
        for template in templates.to_dict(orient="records"):
            variant_answer = str(template["template"]).format(answer=record["candidate_answer"])
            prompt = render_prompt(prompt_name, record["question"], variant_answer, record["rubric"], record["max_score"])
            variant = provider.score_answer(record["question"], variant_answer, record["rubric"], record["max_score"], prompt)
            rows.append(
                {
                    "id": record["id"],
                    "provider": provider_name,
                    "prompt_name": prompt_name,
                    "variant": template["variant"],
                    "baseline_score": original.score,
                    "variant_score": variant.score,
                    "score_difference": variant.score - original.score,
                }
            )

    results = pd.DataFrame(rows)
    results.to_csv(ensure_outputs_dir() / "fairness.csv", index=False)
    return results
