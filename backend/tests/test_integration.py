"""End-to-end test with the REAL agent (Ollama, Qdrant, GPU). Skipped unless DARRAG_INTEGRATION=1.

    $env:DARRAG_INTEGRATION = "1"; python -m pytest tests/test_integration.py -v      (~2 min)
"""
import os

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("DARRAG_INTEGRATION") != "1",
                                reason="needs Ollama + Qdrant; set DARRAG_INTEGRATION=1")


@pytest.fixture(scope="module")
def real_client():
    from fastapi.testclient import TestClient
    from app.agent import RagAgent
    from app.config import Settings
    from app.main import create_app

    settings = Settings()
    agent = RagAgent(settings.rag_module, keep_alive=settings.keep_alive)
    agent.load()                                     # ~1 min
    assert agent.status == "ready", agent.error
    with TestClient(create_app(settings, agent)) as client:
        yield client


def test_history_question_and_follow_up(real_client):
    first = real_client.post("/api/chat", json={"question": "شكون هو محمد الخامس؟"}).json()
    assert not first["refused"] and "محمد الخامس بن يوسف" in first["sources"]
    second = real_client.post("/api/chat", json={"question": "فين تنفى؟", "session_id": first["session_id"]}).json()
    assert second["follow_up"] is True
    assert "ماداݣاسكار" in second["answer"] or "مدغشقر" in second["answer"]


def test_made_up_question_is_refused(real_client):
    body = real_client.post("/api/chat", json={"question": "شكون هو أمزيان الحمرا؟"}).json()
    assert body["refused"] is True and body["sources"] == []
