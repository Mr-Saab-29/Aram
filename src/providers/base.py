"""Base provider interface and shared parsing behavior."""

from __future__ import annotations

import hashlib
import os
from abc import ABC, abstractmethod
from typing import Any

import httpx

from src.schemas import ScoreResult
from src.utils import clamp, extract_json_object


class BaseProvider(ABC):
    """Abstract provider interface for scoring answers."""

    name: str = "base"

    def __init__(self, api_key: str | None = None, model: str | None = None, dry_run: bool = False) -> None:
        self.api_key = api_key
        self.model = model
        self.dry_run = dry_run or not bool(api_key)

    @abstractmethod
    def score_answer(
        self,
        question: str,
        candidate_answer: str,
        rubric: str,
        max_score: float,
        prompt: str,
    ) -> ScoreResult:
        """Score an answer and return normalized JSON fields."""

    def _mock_score(self, candidate_answer: str, max_score: float, salt: str = "") -> ScoreResult:
        """Return a deterministic mock score for local dry runs."""

        digest = hashlib.sha256(f"{candidate_answer}|{salt}".encode("utf-8")).hexdigest()
        bucket = int(digest[:8], 16) / 0xFFFFFFFF
        length_bonus = min(len(candidate_answer.split()) / 45.0, 1.0)
        score = clamp((0.55 * bucket + 0.45 * length_bonus) * max_score, 0, max_score)
        return ScoreResult(
            score=round(score, 2),
            confidence=round(0.62 + 0.25 * bucket, 2),
            explanation="Deterministic dry-run score; no hosted API call was made.",
        )

    def _parse_score_result(self, text: str, max_score: float) -> ScoreResult:
        """Parse provider text into the standard score schema."""

        try:
            payload = extract_json_object(text)
            score = clamp(float(payload["score"]), 0, max_score)
            confidence = clamp(float(payload.get("confidence", 0.0)), 0.0, 1.0)
            return ScoreResult(
                score=score,
                confidence=confidence,
                explanation=str(payload.get("explanation", "")),
            )
        except Exception as exc:
            return ScoreResult(
                score=0.0,
                confidence=0.0,
                explanation="Could not parse provider response as valid JSON.",
                parse_failed=True,
                error=str(exc),
            )

    def _post_json(self, url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        """POST JSON with a short timeout and clear exception behavior."""

        with httpx.Client(timeout=45.0) as client:
            response = client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            return response.json()

    def _sanitize_error(self, exc: Exception) -> str:
        """Return an error string without leaking provider credentials."""

        message = str(exc)
        if self.api_key:
            message = message.replace(self.api_key, "[REDACTED_API_KEY]")
        return message


class MockProvider(BaseProvider):
    """Provider that always uses deterministic local scoring."""

    name = "mock"

    def __init__(self) -> None:
        super().__init__(api_key=None, model="deterministic_mock", dry_run=True)

    def score_answer(
        self,
        question: str,
        candidate_answer: str,
        rubric: str,
        max_score: float,
        prompt: str,
    ) -> ScoreResult:
        return self._mock_score(candidate_answer, max_score, salt=prompt[:80])


def env(name: str) -> str | None:
    """Small wrapper for environment lookup."""

    return os.getenv(name)
