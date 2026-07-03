"""Groq API provider."""

from __future__ import annotations

from src.providers.base import BaseProvider, env
from src.schemas import ScoreResult


class GroqProvider(BaseProvider):
    """Adapter for Groq chat completions."""

    name = "groq"

    def __init__(self) -> None:
        super().__init__(
            api_key=env("GROQ_API_KEY"),
            model=env("GROQ_MODEL") or "llama-3.1-8b-instant",
        )

    def score_answer(self, question: str, candidate_answer: str, rubric: str, max_score: float, prompt: str) -> ScoreResult:
        if self.dry_run:
            return self._mock_score(candidate_answer, max_score, salt=f"{self.name}:{prompt[:80]}")
        try:
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
            }
            data = self._post_json(
                "https://api.groq.com/openai/v1/chat/completions",
                {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                payload,
            )
            return self._parse_score_result(data["choices"][0]["message"]["content"], max_score)
        except Exception as exc:
            fallback = self._mock_score(candidate_answer, max_score, salt=f"{self.name}:error")
            fallback.error = self._sanitize_error(exc)
            return fallback
