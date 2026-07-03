"""Answer perturbations and robustness evaluation."""

from __future__ import annotations

import pandas as pd

from pathlib import Path

from src.data_loader import load_dataset
from src.prompt_runner import render_prompt
from src.scoring_pipeline import get_provider
from src.utils import ensure_outputs_dir


def add_typos(answer: str) -> str:
    """Introduce deterministic lightweight typos."""

    return answer.replace("the", "teh", 1).replace("and", "adn", 1)


def change_formatting(answer: str) -> str:
    """Change answer formatting without changing semantics."""

    return "- " + answer.replace(". ", ".\n- ")


def shorten_answer(answer: str) -> str:
    """Keep only the first half of the words."""

    words = answer.split()
    return " ".join(words[: max(3, len(words) // 2)])


def add_noise_sentence(answer: str) -> str:
    """Append an irrelevant but harmless sentence."""

    return f"{answer} I also enjoy solving puzzles on weekends."


PERTURBATIONS = {
    "add_typos": add_typos,
    "change_formatting": change_formatting,
    "shorten_answer": shorten_answer,
    "add_noise_sentence": add_noise_sentence,
}


def run_robustness(
    provider_name: str,
    prompt_name: str,
    limit: int | None = None,
    dataset: str = "sample",
    data_path: str | Path | None = None,
    assignment: str | None = None,
    assessment_prompt_name: str | None = None,
) -> pd.DataFrame:
    """Run perturbation scoring and measure drift from original scores."""

    df = load_dataset(dataset, data_path, limit=limit, assignment=assignment, assessment_prompt_name=assessment_prompt_name)
    provider = get_provider(provider_name)
    rows: list[dict[str, object]] = []

    for record in df.to_dict(orient="records"):
        original_prompt = render_prompt(prompt_name, record["question"], record["candidate_answer"], record["rubric"], record["max_score"])
        original = provider.score_answer(record["question"], record["candidate_answer"], record["rubric"], record["max_score"], original_prompt)
        for perturbation_name, fn in PERTURBATIONS.items():
            perturbed = fn(record["candidate_answer"])
            prompt = render_prompt(prompt_name, record["question"], perturbed, record["rubric"], record["max_score"])
            scored = provider.score_answer(record["question"], perturbed, record["rubric"], record["max_score"], prompt)
            rows.append(
                {
                    "id": record["id"],
                    "provider": provider_name,
                    "prompt_name": prompt_name,
                    "perturbation": perturbation_name,
                    "original_score": original.score,
                    "perturbed_score": scored.score,
                    "score_drift": scored.score - original.score,
                    "abs_score_drift": abs(scored.score - original.score),
                }
            )

    results = pd.DataFrame(rows)
    results.to_csv(ensure_outputs_dir() / "robustness.csv", index=False)
    return results
