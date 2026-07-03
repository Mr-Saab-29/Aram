"""Command-line entry point for Aram."""

from __future__ import annotations

import argparse
import json

import pandas as pd

from src.adversarial import run_adversarial
from src.fairness import run_fairness
from src.robustness import run_robustness
from src.scoring_pipeline import run_scoring
from src.utils import ensure_outputs_dir

PROVIDERS = ["mock", "mistral", "groq", "gemini", "huggingface"]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description="Run Aram MVP evaluation.")
    parser.add_argument("--provider", default="mock", choices=[*PROVIDERS, "all"])
    parser.add_argument("--prompt", default="strict_rubric", choices=["strict_rubric", "concise_judge", "json_only"])
    parser.add_argument("--dataset", default="sample", choices=["sample", "asap2"], help="Dataset loader to use.")
    parser.add_argument("--data", default=None, help="Optional CSV path. Defaults to the selected dataset path.")
    parser.add_argument("--limit", type=int, default=None, help="Limit base scoring rows to control API cost.")
    parser.add_argument("--assignment", default=None, help="Case-insensitive ASAP2 assignment text filter.")
    parser.add_argument("--assessment-prompt-name", default=None, help="Case-insensitive ASAP2 prompt_name filter.")
    parser.add_argument("--skip-diagnostics", action="store_true", help="Only run base scoring, skipping robustness/adversarial/fairness.")
    parser.add_argument("--diagnostic-limit", type=int, default=10, help="Limit examples for diagnostic runs to keep API cost low.")
    parser.add_argument(
        "--include-all-diagnostics",
        action="store_true",
        help="With --provider all, also run robustness/adversarial/fairness for every hosted provider.",
    )
    return parser.parse_args()


def main() -> None:
    """Run scoring and optional diagnostics."""

    args = parse_args()
    if args.provider == "all":
        run_all_providers(args)
        return

    _, metrics = run_scoring(
        provider_name=args.provider,
        prompt_name=args.prompt,
        data_path=args.data,
        dataset=args.dataset,
        limit=args.limit,
        assignment=args.assignment,
        assessment_prompt_name=args.assessment_prompt_name,
    )

    if not args.skip_diagnostics:
        run_robustness(
            args.provider,
            args.prompt,
            limit=args.diagnostic_limit,
            dataset=args.dataset,
            data_path=args.data,
            assignment=args.assignment,
            assessment_prompt_name=args.assessment_prompt_name,
        )
        run_adversarial(
            args.provider,
            args.prompt,
            limit=args.diagnostic_limit,
            dataset=args.dataset,
            data_path=args.data,
            assignment=args.assignment,
            assessment_prompt_name=args.assessment_prompt_name,
        )
        run_fairness(
            args.provider,
            args.prompt,
            limit=args.diagnostic_limit,
            dataset=args.dataset,
            data_path=args.data,
            assignment=args.assignment,
            assessment_prompt_name=args.assessment_prompt_name,
        )

    print(json.dumps(metrics, indent=2, allow_nan=True))
    print("Saved outputs to outputs/.")


def run_all_providers(args: argparse.Namespace) -> None:
    """Run base scoring for each provider and save combined comparison outputs."""

    output_dir = ensure_outputs_dir()
    result_frames: list[pd.DataFrame] = []
    leaderboard_rows: list[dict[str, object]] = []

    robustness_frames: list[pd.DataFrame] = []
    adversarial_frames: list[pd.DataFrame] = []
    fairness_frames: list[pd.DataFrame] = []

    for provider in PROVIDERS:
        if provider == "mock":
            continue
        print(f"Running provider: {provider}")
        results, metrics = run_scoring(
            provider_name=provider,
            prompt_name=args.prompt,
            data_path=args.data,
            dataset=args.dataset,
            limit=args.limit,
            assignment=args.assignment,
            assessment_prompt_name=args.assessment_prompt_name,
        )
        result_frames.append(results)
        leaderboard_rows.append(
            {
                "provider": provider,
                "model": results["model"].iloc[0] if not results.empty else "",
                "prompt": args.prompt,
                "dataset": args.dataset,
                "limit": args.limit,
                **metrics,
            }
        )
        if args.include_all_diagnostics:
            robustness_frames.append(
                run_robustness(
                    provider,
                    args.prompt,
                    limit=args.diagnostic_limit,
                    dataset=args.dataset,
                    data_path=args.data,
                    assignment=args.assignment,
                    assessment_prompt_name=args.assessment_prompt_name,
                )
            )
            adversarial_frames.append(
                run_adversarial(
                    provider,
                    args.prompt,
                    limit=args.diagnostic_limit,
                    dataset=args.dataset,
                    data_path=args.data,
                    assignment=args.assignment,
                    assessment_prompt_name=args.assessment_prompt_name,
                )
            )
            fairness_frames.append(
                run_fairness(
                    provider,
                    args.prompt,
                    limit=args.diagnostic_limit,
                    dataset=args.dataset,
                    data_path=args.data,
                    assignment=args.assignment,
                    assessment_prompt_name=args.assessment_prompt_name,
                )
            )

    all_results = pd.concat(result_frames, ignore_index=True) if result_frames else pd.DataFrame()
    leaderboard = pd.DataFrame(leaderboard_rows)
    all_results.to_csv(output_dir / "all_provider_results.csv", index=False)
    leaderboard.to_csv(output_dir / "leaderboard.csv", index=False)
    if robustness_frames:
        pd.concat(robustness_frames, ignore_index=True).to_csv(output_dir / "all_provider_robustness.csv", index=False)
    if adversarial_frames:
        pd.concat(adversarial_frames, ignore_index=True).to_csv(output_dir / "all_provider_adversarial.csv", index=False)
    if fairness_frames:
        pd.concat(fairness_frames, ignore_index=True).to_csv(output_dir / "all_provider_fairness.csv", index=False)

    print(json.dumps(leaderboard_rows, indent=2, allow_nan=True))
    print("Saved combined outputs to outputs/all_provider_results.csv and outputs/leaderboard.csv.")
    if args.include_all_diagnostics:
        print("Saved combined diagnostics to outputs/all_provider_*.csv.")
    else:
        print("Diagnostics are skipped in --provider all mode unless --include-all-diagnostics is set.")


if __name__ == "__main__":
    main()
