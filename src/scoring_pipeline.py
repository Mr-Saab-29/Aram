"""Main scoring pipeline orchestration."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from src.data_loader import SUBGROUP_COLUMNS, load_dataset
from src.metrics import compute_metrics, compute_subgroup_metrics
from src.prompt_runner import render_prompt
from src.providers import GeminiProvider, GroqProvider, HuggingFaceProvider, MistralProvider, MockProvider
from src.providers.base import BaseProvider
from src.utils import ensure_outputs_dir


def get_provider(name: str) -> BaseProvider:
    """Instantiate a provider by CLI name."""

    providers = {
        "mock": MockProvider,
        "mistral": MistralProvider,
        "groq": GroqProvider,
        "gemini": GeminiProvider,
        "huggingface": HuggingFaceProvider,
    }
    if name not in providers:
        valid = ", ".join(sorted(providers))
        raise ValueError(f"Unknown provider '{name}'. Choose one of: {valid}")
    return providers[name]()


def run_scoring(
    provider_name: str = "mock",
    prompt_name: str = "strict_rubric",
    data_path: str | Path | None = None,
    dataset: str = "sample",
    limit: int | None = None,
    assignment: str | None = None,
    assessment_prompt_name: str | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Score all examples and write core outputs."""

    load_dotenv()
    df = load_dataset(
        dataset=dataset,
        path=data_path,
        limit=limit,
        assignment=assignment,
        assessment_prompt_name=assessment_prompt_name,
    )
    provider = get_provider(provider_name)
    rows: list[dict[str, object]] = []

    for record in df.to_dict(orient="records"):
        prompt = render_prompt(
            prompt_name,
            str(record["question"]),
            str(record["candidate_answer"]),
            str(record["rubric"]),
            float(record["max_score"]),
        )
        result = provider.score_answer(
            question=str(record["question"]),
            candidate_answer=str(record["candidate_answer"]),
            rubric=str(record["rubric"]),
            max_score=float(record["max_score"]),
            prompt=prompt,
        )
        rows.append(
            {
                **record,
                "provider": provider_name,
                "model": provider.model,
                "prompt_name": prompt_name,
                "ai_score": result.score,
                "confidence": result.confidence,
                "explanation": result.explanation,
                "parse_failed": result.parse_failed,
                "error": result.error,
            }
        )

    results = pd.DataFrame(rows)
    metrics = compute_metrics(results)
    output_dir = ensure_outputs_dir()
    results.to_csv(output_dir / "results.csv", index=False)
    subgroup_metrics = compute_subgroup_metrics(results, SUBGROUP_COLUMNS)
    if not subgroup_metrics.empty:
        subgroup_metrics.to_csv(output_dir / "subgroup_fairness.csv", index=False)
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, allow_nan=True)
    return results, metrics
