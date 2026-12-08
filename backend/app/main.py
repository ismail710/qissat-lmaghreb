"""FastAPI application: HTTP endpoints around the agent.

Run:   python run.py            (or: uvicorn app.main:app --port 8000, from the backend folder)
Docs:  http://127.0.0.1:8000/docs   (Swagger UI, generated from this file and app/schemas.py)
"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse, StreamingResponse

from . import __version__
from .agent import Agent, AgentError, RagAgent
from .config import EXAMPLE_QUESTIONS, Settings
from .schemas import (ChatRequest, ChatResponse, ErrorResponse, ExamplesResponse, HealthResponse,
                      SessionResponse)
from .sessions import SessionStore

log = logging.getLogger("darrag.api")

API_DESCRIPTION = """
Ask questions on **Moroccan history in Darija** and get answers taken from the Darija Wikipedia
(23,540 articles), with the source articles.

* The answers come from the RAG agent `rag/darija_rag.py` (fine-tuned `atlas-chat-2b-darija:v9`, Qdrant, bge-m3).
* **Conversations:** send back the `session_id` you receive, and short follow-ups such as «فين مات؟» are
  understood with the previous subject.
* **One GPU:** questions are answered one at a time; when too many are waiting the API answers `429`.
* Everything runs locally (Ollama + Qdrant); no question leaves the machine.
"""

TAGS = [
    {"name": "chat", "description": "Ask questions (JSON or streamed)."},
    {"name": "sessions", "description": "Conversations kept in memory for follow-up questions."},
    {"name": "system", "description": "Health and helper endpoints."},
]

ERRORS = {   # documented error responses, shared by the question endpoints
    429: {"model": ErrorResponse, "description": "Too many questions waiting (one GPU). Retry after a few seconds."},
    502: {"model": ErrorResponse, "description": "A local service (Ollama or Qdrant) failed while answering."},
    503: {"model": ErrorResponse, "description": "The agent is still loading (~1 min after start) or failed to load."},
}

SSE_DOC = """Server-Sent Events, one per line pair `event: <name>` / `data: <json>`:

| event | data | meaning |
|---|---|---|
| `session` | `{"session_id"}` | first event: the conversation id |
| `queued` | `{"pending"}` | another question is being answered; this one waits |
| `started` | `{}` | the agent started on this question |
| `attempt` | `{"n"}` | the model starts writing; `n = 2` = focused retry after a refusal: **clear the text shown so far** |
| `token` | `{"text"}` | a piece of the answer, append it |
| `done` | ChatResponse | the final answer, sources and flags (same body as `POST /api/chat`) |
| `error` | `{"status", "detail"}` | answering failed (status 502); the stream ends |
"""


class AnswerQueue:
    """One GPU = one answer at a time. Counts running + waiting questions and refuses beyond max_pending."""

    def __init__(self, max_pending: int):
        self.max_pending = max_pending
        self.pending = 0
        self.lock = asyncio.Lock()

    def reserve(self) -> None:
        if self.pending >= self.max_pending:
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Too many questions waiting, retry in a few seconds.",
                                headers={"Retry-After": "10"})
        self.pending += 1

    def release(self) -> None:
        self.pending = max(0, self.pending - 1)


def sse(event: str, data: dict) -> str:
    """One Server-Sent Event (UTF-8 JSON, Arabic kept readable)."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(settings: Settings | None = None, agent: Agent | None = None) -> FastAPI:
    """Build the app. Tests pass a fake `agent`; otherwise the RAG agent loads in the background."""
    settings = settings or Settings()
    sessions = SessionStore(settings.session_ttl_seconds, settings.max_sessions)
    queue = AnswerQueue(settings.max_pending)
    state: dict[str, Agent | None] = {"agent": agent}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if state["agent"] is None and settings.load_agent:
            rag_agent = RagAgent(
                settings.rag_module, keep_alive=settings.keep_alive,
                overrides={"OLLAMA_URL": settings.ollama_url, "QDRANT_URL": settings.qdrant_url,
                           "CHAT_MODEL_Answer": settings.answer_model},
            )
            state["agent"] = rag_agent
            # loading takes ~1 min: do it in the background so /api/health answers ("loading") meanwhile
            threading.Thread(target=rag_agent.load, name="agent-loader", daemon=True).start()
        yield

    app = FastAPI(title="Qissat lmaghreb — Moroccan history assistant API", version=__version__,
                  description=API_DESCRIPTION, openapi_tags=TAGS, lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"])
    app.state.settings, app.state.sessions, app.state.queue, app.state.agent_ref = settings, sessions, queue, state

    def ready_agent() -> Agent:
        """The agent, or HTTP 503 while it loads / if it failed."""
        current = state["agent"]
        if current is None or current.status == "loading":
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                                "The agent is still loading, try again in a minute.", headers={"Retry-After": "30"})
        if current.status != "ready":
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, f"The agent failed to load: {current.error}")
        return current

    def to_response(session_id: str, result: dict) -> ChatResponse:
        return ChatResponse(session_id=session_id, **{k: v for k, v in result.items() if k != "subject"})

    # ------------------------------------------------------------------ system
    @app.get("/", include_in_schema=False)
    async def root():
        return RedirectResponse("/docs")

    @app.get("/api/health", response_model=HealthResponse, tags=["system"], summary="Agent and server state")
    async def health() -> HealthResponse:
        current = state["agent"]
        agent_status = current.status if current else "loading"
        info = current.info() if current and agent_status == "ready" else {}
        return HealthResponse(status=agent_status, ready=agent_status == "ready",
                              error=current.error if current else None,
                              pending=queue.pending, sessions=len(sessions), **info)

    @app.get("/api/examples", response_model=ExamplesResponse, tags=["system"], summary="Suggested questions")
    async def examples() -> ExamplesResponse:
        return ExamplesResponse(examples=EXAMPLE_QUESTIONS)

    # ------------------------------------------------------------------ chat
    @app.post("/api/chat", response_model=ChatResponse, responses=ERRORS, tags=["chat"],
              summary="Ask a question (whole answer as JSON)")
    async def chat(body: ChatRequest) -> ChatResponse:
        current = ready_agent()
        queue.reserve()
        try:
            session = sessions.get_or_create(body.session_id)
            async with queue.lock:                     # wait for the GPU
                turn = await run_in_threadpool(current.answer, body.question.strip(), session.subject, None)
        except AgentError as exc:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc
        finally:
            queue.release()
        result = turn.to_dict()
        sessions.record_turn(session, body.question.strip(), result)
        return to_response(session.id, result)

    @app.post("/api/chat/stream", response_class=StreamingResponse, tags=["chat"],
              summary="Ask a question (answer streamed token by token)",
              responses={200: {"description": SSE_DOC, "content": {"text/event-stream": {
                  "schema": {"type": "string"},
                  "example": 'event: session\ndata: {"session_id": "3f2a..."}\n\nevent: attempt\ndata: {"n": 1}\n\n'
                             'event: token\ndata: {"text": "مات"}\n\nevent: done\ndata: {"answer": "مات عام 1106 فمراكش", ...}\n\n'}}},
                         **ERRORS})
    async def chat_stream(body: ChatRequest, request: Request) -> StreamingResponse:
        current = ready_agent()
        queue.reserve()                                # 429 is still a normal HTTP error here
        session = sessions.get_or_create(body.session_id)
        question = body.question.strip()
        loop = asyncio.get_running_loop()
        events: asyncio.Queue = asyncio.Queue()

        def on_event(name: str, data: dict) -> None:   # called from the agent's worker thread
            loop.call_soon_threadsafe(events.put_nowait, (name, data))

        async def stream():
            try:
                yield sse("session", {"session_id": session.id})
                if queue.lock.locked():
                    yield sse("queued", {"pending": queue.pending})
                async with queue.lock:
                    yield sse("started", {})
                    work = loop.run_in_executor(None, current.answer, question, session.subject, on_event)
                    while True:                        # forward events until the answer is finished
                        next_event = asyncio.ensure_future(events.get())
                        done, _ = await asyncio.wait({next_event, work}, return_when=asyncio.FIRST_COMPLETED)
                        if next_event in done:
                            yield sse(*next_event.result())
                            continue
                        next_event.cancel()
                        break
                    while not events.empty():          # events sent just before the end
                        yield sse(*events.get_nowait())
                    try:
                        turn = work.result()
                    except AgentError as exc:
                        yield sse("error", {"status": 502, "detail": str(exc)})
                        return
                result = turn.to_dict()
                sessions.record_turn(session, question, result)
                yield sse("done", to_response(session.id, result).model_dump())
            finally:
                queue.release()

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # ------------------------------------------------------------------ sessions
    @app.get("/api/sessions/{session_id}", response_model=SessionResponse, tags=["sessions"],
             responses={404: {"model": ErrorResponse, "description": "Unknown or expired session."}},
             summary="A conversation's subject and last turns")
    async def get_session(session_id: str) -> SessionResponse:
        session = sessions.get(session_id)
        if session is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown or expired session.")
        return SessionResponse(session_id=session.id, subject=session.subject, turns=session.turns)

    @app.delete("/api/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["sessions"],
                responses={404: {"model": ErrorResponse, "description": "Unknown or expired session."}},
                summary="Forget a conversation (\"new chat\")")
    async def delete_session(session_id: str) -> Response:
        if not sessions.delete(session_id):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown or expired session.")
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    return app


app = create_app()
