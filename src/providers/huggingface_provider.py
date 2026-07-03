"""Hugging Face Inference Providers API provider."""

from __future__ import annotations

from src.providers.base import BaseProvider, env
from src.schemas import ScoreResult


class HuggingFaceProvider(BaseProvider):
    """Adapter for Hugging Face's OpenAI-compatible chat completions router."""

    name = "huggingface"

    def __init__(self) -> None:
        super().__init__(
            api_key=env("HUGGINGFACE_API_KEY"),
            model=env("HUGGINGFACE_MODEL") or "mistralai/Mistral-7B-Instruct-v0.3",
        )

    def score_answer(self, question: str, candidate_answer: str, rubric: str, max_score: float, prompt: str) -> ScoreResult:
        if self.dry_run:
            return self._mock_score(candidate_answer, max_score, salt=f"{self.name}:{prompt[:80]}")
        try:
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": "Return valid JSON only. No markdown. No reasoning."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.0,
                "max_tokens": 800,
                "reasoning_effort": "none",
                "response_format": {"type": "json_object"},
            }
            data = self._post_json(
                "https://router.huggingface.co/v1/chat/completions",
                {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                payload,
            )
            text = data["choices"][0]["message"]["content"]
            return self._parse_score_result(text, max_score)
        except Exception as exc:
            fallback = self._mock_score(candidate_answer, max_score, salt=f"{self.name}:error")
            fallback.error = self._sanitize_error(exc)
            return fallback
