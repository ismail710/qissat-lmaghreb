"""RagAgent: loading rag/darija_rag.py, the chat turn logic and token streaming.

A small fake module defines the same names as darija_rag.py with trivial code, so the loader is tested
without Ollama or Qdrant. Ollama's HTTP stream is replaced by a fake response object.
"""
import json

import pytest

from app import agent as agent_module
from app.agent import AgentError, RagAgent

# Same names as darija_rag.py. ask() calls post_chat() like the real one, and returns (answer, docs).
FAKE_MODULE = """
import json, os, re
from pathlib import Path
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://ollama.test")
QDRANT_URL = os.environ.get("QDRANT_URL", "http://qdrant.test")
EMBED_MODEL = "bge-m3"
CHAT_MODEL_Answer = os.environ.get("ANSWER_MODEL", "atlas")
DATASET_PATH = Path(__file__).parent / "data.jsonl"
records = [json.loads(line) for line in open(DATASET_PATH, encoding="utf-8")]
print("Loaded", len(records))
chunks = [r["text"] for r in records]
def retr(q):
    return [c for c in chunks if any(w in c for w in q.split())]
REFUSAL_RE = re.compile("ما كايناش فالداتا")
def classify_question(q):
    return {"type": "who", "types": ["who"]}
def post_chat(payload):
    raise AssertionError("the server must replace post_chat")
def ask(question, return_context=False):
    docs = retr(question)
    answer = post_chat({"model": CHAT_MODEL_Answer, "messages": [{"role": "user", "content": question}]})
    if "RETRY" in answer:
        answer = post_chat({"model": CHAT_MODEL_Answer, "messages": []})
    return answer, docs
def is_follow_up(q):
    return len(q.split()) <= 2
def chat_subject(q):
    return q.rstrip("؟").split(" ", 2)[-1]
def answer_sources(answer, docs):
    return [d.split(chr(10))[0] for d in docs][:3]
"""


class FakeStream:
    """Mimics requests' streamed response from Ollama /api/chat (one JSON object per line)."""

    def __init__(self, pieces, status_code=200, error=None):
        self.status_code = status_code
        self.text = "server error"
        lines = [{"message": {"content": p}, "done": False} for p in pieces]
        if error:
            lines.append({"error": error})
        lines.append({"message": {"content": ""}, "done": True})
        self._lines = [json.dumps(line, ensure_ascii=False).encode() for line in lines]

    def iter_lines(self):
        return iter(self._lines)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def project(tmp_path):
    (tmp_path / "data.jsonl").write_text(
        "\n".join(json.dumps({"text": t}, ensure_ascii=False) for t in
                  ["يوسف بن تاشفين\nمات عام 1106 فمراكش", "محمد الخامس\nتنفى ل ماداݣاسكار"]), encoding="utf-8")
    (tmp_path / "darija_rag.py").write_text(FAKE_MODULE, encoding="utf-8")
    return tmp_path


@pytest.fixture
def ollama(monkeypatch):
    """Queue of fake Ollama responses; records every request payload."""
    state = {"responses": [], "payloads": []}

    def fake_post(url, json=None, stream=False, timeout=None):
        state["payloads"].append({"url": url, **json})
        return state["responses"].pop(0)

    monkeypatch.setattr(agent_module.requests, "post", fake_post)
    monkeypatch.setattr(agent_module.time, "sleep", lambda s: None)
    return state


def load(project, **kw):
    a = RagAgent(project / "darija_rag.py", **kw)
    a.load()
    assert a.status == "ready", a.error
    return a


# ---------------------------------------------------------------- loading
def test_load_runs_module_and_reports_info(project):
    a = load(project)
    assert a.info()["articles"] == 2 and a.info()["chunks"] == 2 and a.info()["answer_model"] == "atlas"


def test_overrides_reach_the_module_and_are_restored(project, monkeypatch):
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    a = load(project, overrides={"OLLAMA_URL": "http://other:1", "CHAT_MODEL_Answer": None})
    assert a.ns["OLLAMA_URL"] == "http://other:1" and a.ns["CHAT_MODEL_Answer"] == "atlas"   # None = keep
    import os
    assert "OLLAMA_URL" not in os.environ                          # only set while the module loads


def test_load_failure_sets_error_status(project):
    (project / "data.jsonl").unlink()
    a = RagAgent(project / "darija_rag.py")
    a.load()
    assert a.status == "error" and "FileNotFoundError" in a.error


def test_missing_required_name_fails(project):
    (project / "darija_rag.py").write_text(FAKE_MODULE.split("def is_follow_up")[0], encoding="utf-8")
    a = RagAgent(project / "darija_rag.py")
    a.load()
    assert a.status == "error" and "is_follow_up" in a.error


# ---------------------------------------------------------------- answering
def test_answer_streams_tokens_and_returns_turn(project, ollama):
    a = load(project)
    ollama["responses"].append(FakeStream(["مات ", "عام 1106"]))
    events = []
    turn = a.answer("شكون هو يوسف بن تاشفين؟", None, lambda n, d: events.append((n, d)))
    assert turn.answer == "مات عام 1106"
    assert events == [("attempt", {"n": 1}), ("token", {"text": "مات "}), ("token", {"text": "عام 1106"})]
    assert turn.subject == "يوسف بن تاشفين" and turn.follow_up is False and turn.retried is False
    assert turn.sources == ["يوسف بن تاشفين"]
    payload = ollama["payloads"][0]
    assert payload["stream"] is True and payload["keep_alive"] == "30m"
    assert payload["url"] == "http://ollama.test/api/chat"


def test_follow_up_is_searched_with_subject(project, ollama):
    a = load(project)
    ollama["responses"].append(FakeStream(["فمراكش"]))
    turn = a.answer("فين مات؟", "يوسف بن تاشفين")
    assert turn.follow_up is True and turn.searched_as == "فين مات؟ (يوسف بن تاشفين)"
    assert turn.subject == "يوسف بن تاشفين"                            # unchanged by a follow-up


def test_refusal_has_no_sources(project, ollama):
    a = load(project)
    ollama["responses"].append(FakeStream(["هاد المعلومة ما كايناش فالداتا."]))
    turn = a.answer("شكون هو أمزيان الحمرا؟", None)
    assert turn.refused is True and turn.sources == []


def test_second_model_call_is_reported_as_retry(project, ollama):
    a = load(project)
    ollama["responses"] += [FakeStream(["RETRY"]), FakeStream(["جواب"])]
    events = []
    turn = a.answer("سؤال طويل شوية هنا؟", None, lambda n, d: events.append(n))
    assert turn.retried is True and turn.answer == "جواب"
    assert events.count("attempt") == 2                                # the client clears the first text


def test_ollama_500_is_retried(project, ollama):
    a = load(project)
    ollama["responses"] += [FakeStream([], status_code=500), FakeStream(["ok"])]
    assert a.answer("سؤال طويل شوية هنا؟", None).answer == "ok"


def test_ollama_error_becomes_agent_error(project, ollama):
    a = load(project)
    ollama["responses"].append(FakeStream(["x"], error="model not found"))
    with pytest.raises(AgentError, match="model not found"):
        a.answer("سؤال طويل شوية هنا؟", None)


def test_ollama_404_becomes_agent_error(project, ollama):
    a = load(project)
    ollama["responses"].append(FakeStream([], status_code=404))
    with pytest.raises(AgentError, match="HTTP 404"):
        a.answer("سؤال طويل شوية هنا؟", None)


def test_answer_before_load_is_refused(project):
    with pytest.raises(AgentError, match="not ready"):
        RagAgent(project / "darija_rag.py").answer("سؤال؟", None)


def test_broken_event_callback_does_not_break_answer(project, ollama):
    a = load(project)
    ollama["responses"].append(FakeStream(["ok"]))

    def broken(name, data):
        raise RuntimeError("client gone")

    assert a.answer("سؤال طويل شوية هنا؟", None, broken).answer == "ok"


def test_real_module_defines_what_the_server_needs():
    """rag/darija_rag.py defines every name the server uses (read as text: no Ollama or Qdrant needed)."""
    from app.config import Settings
    path = Settings().rag_module
    if not path.exists():                  # e.g. the Docker "test" stage, where rag/ isn't copied
        pytest.skip(f"{path} not available")
    source = path.read_text(encoding="utf-8")
    for name in ("def post_chat(", "def ask(", "def is_follow_up(", "def chat_subject(", "def answer_sources(",
                 "REFUSAL_RE =", "os.environ.get(\"OLLAMA_URL\"", "os.environ.get(\"ANSWER_MODEL\""):
        assert name in source, name
