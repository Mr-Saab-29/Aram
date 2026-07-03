"""Google Gemini API provider."""

from __future__ import annotations

from src.providers.base import BaseProvider, env
from src.schemas import ScoreResult


class GeminiProvider(BaseProvider):
    """Adapter for Gemini generateContent."""

    name = "gemini"

    def __init__(self) -> None:
        super().__init__(
            api_key=env("GEMINI_API_KEY"),
            model=env("GEMINI_MODEL") or "gemini-1.5-flash",
        )

    def score_answer(self, question: str, candidate_answer: str, rubric: str, max_score: float, prompt: str) -> ScoreResult:
        if self.dry_run:
            return self._mock_score(candidate_answer, max_score, salt=f"{self.name}:{prompt[:80]}")
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": 0.0,
                    "responseMimeType": "application/json",
                },
            }
            data = self._post_json(url, {"Content-Type": "application/json"}, payload)
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            return self._parse_score_result(text, max_score)
        except Exception as exc:
            fallback = self._mock_score(candidate_answer, max_score, salt=f"{self.name}:error")
            fallback.error = self._sanitize_error(exc)
            return fallback
