"""Shared test fixtures. The unit tests need no GPU, Ollama or Qdrant: a FakeAgent replaces the RAG agent."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # import "app" from the backend folder

from app.agent import AgentError, TurnResult  # noqa: E402
from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402


class FakeAgent:
    """Answers instantly. Follow-up rule: a question of <= 2 words is a follow-up (like the module's short-question rule)."""

    def __init__(self, status="ready", error=None, fail=False, refuse=False):
        self.status, self.error = status, error
        self.fail, self.refuse = fail, refuse
        self.calls: list[tuple[str, str | None]] = []       # (question, subject) received

    def info(self):
        return {"answer_model": "fake-model", "embed_model": "fake-embed", "articles": 3, "chunks": 7, "load_seconds": 0.1}

    def answer(self, question, subject, on_event=None):
        self.calls.append((question, subject))
        if self.fail:
            raise AgentError("Ollama is down")
        follow_up = bool(subject) and len(question.split()) <= 2
        searched_as = f"{question} ({subject})" if follow_up else question
        text = "هاد المعلومة ما كايناش فالداتا." if self.refuse else f"جواب على: {searched_as}"
        if on_event:
            on_event("attempt", {"n": 1})
            for word in text.split(" "):
                on_event("token", {"text": word + " "})
        return TurnResult(
            answer=text, sources=[] if self.refuse else ["مقال تجريبي"], refused=self.refuse,
            follow_up=follow_up, searched_as=searched_as,
            subject=subject if follow_up else question.rstrip("؟").split(" ", 2)[-1],
            question_type="who", retried=False, seconds=0.01,
        )


@pytest.fixture
def settings():
    return Settings(load_agent=False, max_pending=4)


@pytest.fixture
def fake_agent():
    return FakeAgent()


@pytest.fixture
def client(settings, fake_agent):
    with TestClient(create_app(settings, fake_agent)) as test_client:
        yield test_client


def parse_sse(text: str) -> list[tuple[str, dict]]:
    """'event: x\\ndata: {...}\\n\\n' blocks -> [(event, data)]."""
    import json
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.split("\n") if ": " in line)
        events.append((lines["event"], json.loads(lines["data"])))
    return events
