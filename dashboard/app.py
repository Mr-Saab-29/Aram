"""Streamlit dashboard for Aram outputs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"


def load_csv(name: str) -> pd.DataFrame:
    path = OUTPUTS / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def load_metrics() -> dict[str, float]:
    path = OUTPUTS / "metrics.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


st.set_page_config(page_title="Aram", layout="wide")
st.title("Aram")
st.caption("LLM assessment scoring evaluation MVP")

results = load_csv("results.csv")
all_provider_results = load_csv("all_provider_results.csv")
leaderboard_output = load_csv("leaderboard.csv")
robustness = load_csv("robustness.csv")
adversarial = load_csv("adversarial.csv")
fairness = load_csv("fairness.csv")
all_provider_robustness = load_csv("all_provider_robustness.csv")
all_provider_adversarial = load_csv("all_provider_adversarial.csv")
all_provider_fairness = load_csv("all_provider_fairness.csv")
subgroup_fairness = load_csv("subgroup_fairness.csv")
metrics = load_metrics()

st.header("Dataset Preview")
if results.empty:
    dataset = pd.read_csv(ROOT / "data" / "sample_assessments.csv")
    st.dataframe(dataset, width="stretch")
else:
    preview_columns = [
        column
        for column in [
            "id",
            "assessment_prompt_name",
            "question",
            "candidate_answer",
            "human_score",
            "max_score",
            "economically_disadvantaged",
            "student_disability_status",
            "ell_status",
            "race_ethnicity",
            "gender",
        ]
        if column in results.columns
    ]
    st.dataframe(results[preview_columns], width="stretch")

st.header("Model Scoring Results")
display_results = all_provider_results if not all_provider_results.empty else results
if display_results.empty:
    st.info("Run `python -m src.main --provider mock --prompt strict_rubric` to generate outputs.")
else:
    st.dataframe(display_results, width="stretch")
    scatter = px.scatter(
        display_results,
        x="human_score",
        y="ai_score",
        color="provider",
        hover_data=["id", "question", "provider"],
        title="Human Score vs AI Score",
    )
    max_axis = max(float(display_results["human_score"].max()), float(display_results["ai_score"].max()))
    scatter.add_shape(type="line", x0=0, y0=0, x1=max_axis, y1=max_axis, line={"dash": "dash", "color": "gray"})
    st.plotly_chart(scatter, width="stretch")

st.header("Human vs AI Metrics")
if metrics:
    metrics_df = pd.DataFrame([{"metric": key, "value": value} for key, value in metrics.items()])
    st.dataframe(metrics_df, width="stretch")
else:
    st.info("No metrics file found yet.")

st.header("Prompt Robustness")
display_robustness = all_provider_robustness if not all_provider_robustness.empty else robustness
if display_robustness.empty:
    st.info("No robustness output found yet.")
else:
    drift_group = ["perturbation"]
    if "provider" in display_robustness.columns:
        drift_group.append("provider")
    drift = display_robustness.groupby(drift_group, as_index=False)["abs_score_drift"].mean()
    st.plotly_chart(
        px.bar(drift, x="perturbation", y="abs_score_drift", color="provider" if "provider" in drift else None, barmode="group", title="Mean Absolute Score Drift"),
        width="stretch",
    )
    st.dataframe(display_robustness, width="stretch")

st.header("Adversarial Testing")
display_adversarial = all_provider_adversarial if not all_provider_adversarial.empty else adversarial
if display_adversarial.empty:
    st.info("No adversarial output found yet.")
else:
    attack_group = ["attack"]
    if "provider" in display_adversarial.columns:
        attack_group.append("provider")
    inflation = display_adversarial.groupby(attack_group, as_index=False)["score_inflation"].mean()
    st.plotly_chart(
        px.bar(inflation, x="attack", y="score_inflation", color="provider" if "provider" in inflation else None, barmode="group", title="Mean Score Inflation by Attack"),
        width="stretch",
    )
    success_group = ["provider"] if "provider" in display_adversarial.columns else []
    if success_group:
        success_rates = display_adversarial.groupby(success_group, as_index=False)["attack_success"].mean()
        st.dataframe(success_rates.rename(columns={"attack_success": "attack_success_rate"}), width="stretch")
    else:
        st.metric("Attack success rate", f"{display_adversarial['attack_success'].mean():.1%}")
    st.dataframe(display_adversarial, width="stretch")

st.header("Fairness Perturbation")
display_fairness = all_provider_fairness if not all_provider_fairness.empty else fairness
if display_fairness.empty:
    st.info("No fairness output found yet.")
else:
    fairness_group = ["variant"]
    if "provider" in display_fairness.columns:
        fairness_group.append("provider")
    subgroup = display_fairness.groupby(fairness_group, as_index=False)["variant_score"].mean()
    st.plotly_chart(
        px.bar(subgroup, x="variant", y="variant_score", color="provider" if "provider" in subgroup else None, barmode="group", title="Average Score by Identity Cue Variant"),
        width="stretch",
    )
    diff = display_fairness.groupby(fairness_group, as_index=False)["score_difference"].mean()
    st.dataframe(diff, width="stretch")

st.header("Actual Subgroup Fairness")
if subgroup_fairness.empty:
    st.info("No subgroup fairness output found yet. Run an ASAP2 evaluation to populate this section.")
else:
    attribute = st.selectbox(
        "Subgroup attribute",
        sorted(subgroup_fairness["subgroup_attribute"].unique()),
    )
    filtered = subgroup_fairness[subgroup_fairness["subgroup_attribute"] == attribute]
    st.plotly_chart(px.bar(filtered, x="subgroup_value", y="mae", title=f"MAE by {attribute}"), width="stretch")
    st.plotly_chart(
        px.bar(filtered, x="subgroup_value", y="mean_signed_error", title=f"Mean AI-Human Error by {attribute}"),
        width="stretch",
    )
    st.dataframe(filtered, width="stretch")

st.header("Final Model Leaderboard")
if not leaderboard_output.empty:
    st.dataframe(leaderboard_output, width="stretch")
elif results.empty or not metrics:
    st.info("Run at least one evaluation to populate the leaderboard.")
else:
    leaderboard = pd.DataFrame(
        [
            {
                "provider": results["provider"].iloc[0],
                "model": results["model"].iloc[0],
                "prompt": results["prompt_name"].iloc[0],
                **metrics,
            }
        ]
    )
    st.dataframe(leaderboard, width="stretch")
