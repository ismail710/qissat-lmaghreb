"""The Moroccan history agent (rag/darija_rag.py), wrapped for the API.

The module runs once at startup in its own namespace (~40 s: 23,540 articles -> 55,535 chunks).
Two additions on top of it:
    * streaming: ask() sends its request through post_chat(); the server replaces that one function with
      a version that asks Ollama for a token stream and passes every token on (-> Server-Sent Events).
    * keep_alive: the answer model stays on the GPU between visitors (Ollama unloads it after 5 min).
"""
from __future__ import annotations

import contextlib
import io
import json
import logging
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

import requests

log = logging.getLogger("darrag.agent")

# callback(event_name, data) used to stream progress: ("attempt", {"n": 1}), ("token", {"text": "..."})
EventCallback = Callable[[str, dict], None]

# settings the server may override -> the environment variable the module reads
ENV_NAMES = {"OLLAMA_URL": "OLLAMA_URL", "QDRANT_URL": "QDRANT_URL", "CHAT_MODEL_Answer": "ANSWER_MODEL"}

# Names the backend needs from the module; loading fails early with a clear message if one is missing.
REQUIRED_NAMES = ("ask", "is_follow_up", "chat_subject", "answer_sources", "REFUSAL_RE", "classify_question")


class AgentError(RuntimeError):
    """The agent could not answer (Ollama or Qdrant down, model error...)."""


@dataclass
class TurnResult:
    """One answered question of a conversation."""
    answer: str
    sources: list[str]
    refused: bool                 # the model said the information is not in the data
    follow_up: bool               # the question was completed with the previous subject
    searched_as: str              # the text actually sent to ask() (question + subject for follow-ups)
    subject: str | None           # conversation subject after this turn (kept in the session)
    question_type: str | None     # what classify_question() detected: who, when, where, definition, ...
    retried: bool                 # the focused retry ran (first answer was a refusal)
    seconds: float

    def to_dict(self) -> dict:
        return asdict(self)


class Agent(Protocol):
    """What the API needs from an agent. RagAgent is the real one; tests use a fake."""
    status: str                   # "loading" | "ready" | "error"
    error: str | None

    def info(self) -> dict: ...
    def answer(self, question: str, subject: str | None, on_event: EventCallback | None = None) -> TurnResult: ...


@contextlib.contextmanager
def environment(values: dict[str, str]):
    """Set environment variables for the module while it loads, then restore them."""
    old = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class RagAgent:
    """Runs rag/darija_rag.py in its own namespace and answers chat turns with it."""

    def __init__(self, module_path: Path, overrides: dict[str, Any] | None = None, keep_alive: str | None = "30m"):
        self.module_path = Path(module_path)
        self.overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
        self.keep_alive = keep_alive
        self.status = "loading"
        self.error: str | None = None
        self.load_seconds: float | None = None
        self.ns: dict[str, Any] = {}
        self._lock = threading.Lock()              # one answer at a time (one GPU)
        self._emit: EventCallback | None = None    # callback of the turn being answered
        self._attempts = 0                         # model calls in the current turn (2 = focused retry ran)

    # ---------------------------------------------------------------- loading
    def load(self) -> None:
        """Execute the module. Sets status to "ready" or "error" (the error is shown by /api/health)."""
        start = time.time()
        try:
            folder = str(self.module_path.parent)
            if folder not in sys.path:
                sys.path.insert(0, folder)                         # the module imports darija_text.py
            env = {ENV_NAMES.get(k, k): str(v) for k, v in self.overrides.items()}
            ns: dict[str, Any] = {"__name__": "darija_rag", "__file__": str(self.module_path)}
            with environment(env), contextlib.redirect_stdout(io.StringIO()):
                exec(compile(self.module_path.read_text(encoding="utf-8"), str(self.module_path), "exec"), ns)
            missing = [n for n in REQUIRED_NAMES if n not in ns]
            if missing:
                raise AgentError(f"{self.module_path.name} does not define: {', '.join(missing)}")
            ns["post_chat"] = self._streaming_post_chat           # token streaming (see module docstring)
            self.ns = ns
            self.status = "ready"
        except Exception as exc:                                   # keep the server up and report it in /health
            log.exception("Loading the agent failed")
            self.status, self.error = "error", f"{type(exc).__name__}: {exc}"
        finally:
            self.load_seconds = round(time.time() - start, 1)

    def info(self) -> dict:
        ns = self.ns
        return {
            "answer_model": ns.get("CHAT_MODEL_Answer", self.overrides.get("CHAT_MODEL_Answer")),
            "embed_model": ns.get("EMBED_MODEL"),
            "articles": len(ns["records"]) if "records" in ns else None,
            "chunks": len(ns["chunks"]) if "chunks" in ns else None,
            "load_seconds": self.load_seconds,
        }

    # ---------------------------------------------------------------- answering
    def answer(self, question: str, subject: str | None, on_event: EventCallback | None = None) -> TurnResult:
        """One chat turn, the same steps as history_assistant() in darija_rag.py."""
        if self.status != "ready":
            raise AgentError(f"Agent not ready ({self.status})")
        ns = self.ns
        with self._lock:
            self._emit, self._attempts = on_event, 0
            start = time.time()
            try:
                follow_up = bool(subject) and bool(ns["is_follow_up"](question))
                if follow_up:      # follow-up: search together with the previous subject ("فين مات؟ (يوسف بن تاشفين)")
                    searched_as, new_subject = f"{question} ({subject})", subject
                else:
                    searched_as, new_subject = question, ns["chat_subject"](question) or subject
                answer, docs = ns["ask"](searched_as, return_context=True)
                refused = bool(ns["REFUSAL_RE"].search(answer))
                sources = [] if refused or not docs else list(ns["answer_sources"](answer, docs))
                info = ns["classify_question"](question)
                return TurnResult(
                    answer=answer.strip(), sources=sources, refused=refused, follow_up=follow_up,
                    searched_as=searched_as, subject=new_subject,
                    question_type=", ".join(info.get("types") or []) or info.get("type"),
                    retried=self._attempts > 1, seconds=round(time.time() - start, 2),
                )
            except AgentError:
                raise
            except requests.RequestException as exc:
                raise AgentError(f"Local service error: {exc}") from exc
            finally:
                self._emit = None

    def _send(self, event: str, data: dict) -> None:
        if self._emit:
            try:
                self._emit(event, data)
            except Exception:                      # a broken client connection must not break the answer
                log.debug("event callback failed", exc_info=True)

    def _streaming_post_chat(self, payload: dict) -> str:
        """Drop-in replacement for the module's post_chat(): same retries, but streams the tokens."""
        self._attempts += 1
        self._send("attempt", {"n": self._attempts})   # n=2: the focused retry; the client clears the text
        payload = {**payload, "stream": True}
        if self.keep_alive:
            payload["keep_alive"] = self.keep_alive
        url = f"{self.ns['OLLAMA_URL'].rstrip('/')}/api/chat"
        retries = int(self.ns.get("CHAT_RETRIES", 3))
        for attempt in range(1, retries + 1):
            response = requests.post(url, json=payload, stream=True, timeout=300)
            if response.status_code < 500 or attempt == retries:
                break
            response.close()
            time.sleep(10 * attempt)           # Ollama's runner sometimes fails to start once (CUDA init)
        with response:
            if response.status_code >= 400:
                raise AgentError(f"Ollama returned HTTP {response.status_code}: {response.text[:200]}")
            parts = []
            for line in response.iter_lines():
                if not line:
                    continue
                message = json.loads(line)
                if message.get("error"):
                    raise AgentError(f"Ollama: {message['error']}")
                piece = message.get("message", {}).get("content", "")
                if piece:
                    parts.append(piece)
                    self._send("token", {"text": piece})
                if message.get("done"):
                    break
        return "".join(parts)
