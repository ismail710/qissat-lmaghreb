"""HTTP endpoints, with the FakeAgent (no GPU or services needed)."""
from fastapi.testclient import TestClient

from app.main import create_app
from conftest import FakeAgent, parse_sse


# ---------------------------------------------------------------- system
def test_root_redirects_to_docs(client):
    response = client.get("/", follow_redirects=False)
    assert response.status_code in (302, 307)
    assert response.headers["location"] == "/docs"


def test_health_ready(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ready" and body["ready"] is True
    assert body["answer_model"] == "fake-model" and body["chunks"] == 7
    assert body["pending"] == 0


def test_health_while_loading(settings):
    with TestClient(create_app(settings, FakeAgent(status="loading"))) as c:
        body = c.get("/api/health").json()
    assert body["status"] == "loading" and body["ready"] is False and body["chunks"] is None


def test_examples(client):
    examples = client.get("/api/examples").json()["examples"]
    assert len(examples) >= 5 and all(q.endswith("؟") for q in examples)


# ---------------------------------------------------------------- chat
def test_chat_answers_and_creates_a_session(client):
    response = client.post("/api/chat", json={"question": "شكون هو يوسف بن تاشفين؟"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"].startswith("جواب على")
    assert body["sources"] == ["مقال تجريبي"]
    assert body["refused"] is False and body["follow_up"] is False
    assert len(body["session_id"]) == 32                      # a new random id


def test_follow_up_gets_the_previous_subject(client, fake_agent):
    first = client.post("/api/chat", json={"question": "شكون هو يوسف بن تاشفين؟"}).json()
    second = client.post("/api/chat", json={"question": "فين مات؟", "session_id": first["session_id"]}).json()
    assert fake_agent.calls[1] == ("فين مات؟", "يوسف بن تاشفين")   # the session's subject was passed
    assert second["follow_up"] is True
    assert second["searched_as"] == "فين مات؟ (يوسف بن تاشفين)"
    assert second["session_id"] == first["session_id"]


def test_sessions_are_separate(client, fake_agent):
    client.post("/api/chat", json={"question": "شكون هو يوسف بن تاشفين؟", "session_id": "a"})
    client.post("/api/chat", json={"question": "فين مات؟", "session_id": "b"})
    assert fake_agent.calls[1] == ("فين مات؟", None)              # session b knows nothing of a


def test_refusal_has_no_sources(settings):
    with TestClient(create_app(settings, FakeAgent(refuse=True))) as c:
        body = c.post("/api/chat", json={"question": "شكون هو أمزيان الحمرا؟"}).json()
    assert body["refused"] is True and body["sources"] == []


def test_question_is_stripped(client, fake_agent):
    client.post("/api/chat", json={"question": "   شكون هو محمد الخامس؟  "})
    assert fake_agent.calls[0][0] == "شكون هو محمد الخامس؟"


# ---------------------------------------------------------------- validation (422) and errors
def test_empty_question_is_rejected(client):
    assert client.post("/api/chat", json={"question": ""}).status_code == 422


def test_too_long_question_is_rejected(client):
    assert client.post("/api/chat", json={"question": "ا" * 501}).status_code == 422


def test_missing_question_is_rejected(client):
    assert client.post("/api/chat", json={}).status_code == 422


def test_bad_session_id_is_rejected(client):
    assert client.post("/api/chat", json={"question": "سؤال", "session_id": "../etc"}).status_code == 422


def test_503_while_loading(settings):
    with TestClient(create_app(settings, FakeAgent(status="loading"))) as c:
        response = c.post("/api/chat", json={"question": "سؤال؟"})
    assert response.status_code == 503 and response.headers["retry-after"] == "30"


def test_503_when_loading_failed(settings):
    with TestClient(create_app(settings, FakeAgent(status="error", error="Qdrant unreachable"))) as c:
        response = c.post("/api/chat", json={"question": "سؤال؟"})
    assert response.status_code == 503 and "Qdrant unreachable" in response.json()["detail"]


def test_502_when_the_agent_fails(settings):
    with TestClient(create_app(settings, FakeAgent(fail=True))) as c:
        response = c.post("/api/chat", json={"question": "سؤال؟"})
    assert response.status_code == 502 and "Ollama is down" in response.json()["detail"]
    assert c.get("/api/health").json()["pending"] == 0           # the queue slot was given back


def test_429_when_too_many_questions_wait(client):
    client.app.state.queue.pending = client.app.state.settings.max_pending   # simulate a full queue
    response = client.post("/api/chat", json={"question": "سؤال؟"})
    assert response.status_code == 429 and response.headers["retry-after"] == "10"


# ---------------------------------------------------------------- sessions
def test_get_session_history(client):
    sid = client.post("/api/chat", json={"question": "شكون هو يوسف بن تاشفين؟"}).json()["session_id"]
    client.post("/api/chat", json={"question": "فين مات؟", "session_id": sid})
    body = client.get(f"/api/sessions/{sid}").json()
    assert body["subject"] == "يوسف بن تاشفين"
    assert [t["question"] for t in body["turns"]] == ["شكون هو يوسف بن تاشفين؟", "فين مات؟"]


def test_delete_session(client):
    sid = client.post("/api/chat", json={"question": "شكون هو يوسف بن تاشفين؟"}).json()["session_id"]
    assert client.delete(f"/api/sessions/{sid}").status_code == 204
    assert client.get(f"/api/sessions/{sid}").status_code == 404
    assert client.delete(f"/api/sessions/{sid}").status_code == 404


# ---------------------------------------------------------------- streaming (Server-Sent Events)
def test_stream_events_in_order(client):
    response = client.post("/api/chat/stream", json={"question": "شكون هو محمد الخامس؟"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    names = [name for name, _ in events]
    assert names[:3] == ["session", "started", "attempt"]
    assert names[-1] == "done" and "token" in names
    streamed = "".join(data["text"] for name, data in events if name == "token").strip()
    done = events[-1][1]
    assert streamed == done["answer"]                              # the tokens add up to the final answer
    assert done["session_id"] == events[0][1]["session_id"]


def test_stream_follow_up_uses_session(client):
    sid = client.post("/api/chat", json={"question": "شكون هو يوسف بن تاشفين؟"}).json()["session_id"]
    events = parse_sse(client.post("/api/chat/stream", json={"question": "فين مات؟", "session_id": sid}).text)
    assert events[-1][1]["follow_up"] is True


def test_stream_reports_agent_errors_as_event(settings):
    with TestClient(create_app(settings, FakeAgent(fail=True))) as c:
        events = parse_sse(c.post("/api/chat/stream", json={"question": "سؤال؟"}).text)
        assert events[-1] == ("error", {"status": 502, "detail": "Ollama is down"})
        assert c.get("/api/health").json()["pending"] == 0


def test_stream_503_while_loading(settings):
    with TestClient(create_app(settings, FakeAgent(status="loading"))) as c:
        assert c.post("/api/chat/stream", json={"question": "سؤال؟"}).status_code == 503
