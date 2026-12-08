"""Settings, read from environment variables (all optional).

Example (PowerShell):  $env:DARRAG_PORT = "8080"; python run.py
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# backend/app/config.py -> the repository root is two levels up; the agent is rag/darija_rag.py
DEFAULT_RAG_MODULE = Path(__file__).resolve().parents[2] / "rag" / "darija_rag.py"


def _env_list(name: str, default: str) -> list[str]:
    return [item.strip() for item in os.environ.get(name, default).split(",") if item.strip()]


@dataclass
class Settings:
    # where the agent comes from
    rag_module: Path = field(default_factory=lambda: Path(os.environ.get("DARRAG_RAG_MODULE", DEFAULT_RAG_MODULE)))
    # local services (None = keep the module's defaults)
    ollama_url: str | None = field(default_factory=lambda: os.environ.get("DARRAG_OLLAMA_URL"))
    qdrant_url: str | None = field(default_factory=lambda: os.environ.get("DARRAG_QDRANT_URL"))
    answer_model: str | None = field(default_factory=lambda: os.environ.get("DARRAG_ANSWER_MODEL"))
    # how long Ollama keeps the answer model on the GPU after an answer. Ollama's default is 5 min,
    # then the next visitor waits ~40 s for the model to load again.
    keep_alive: str = field(default_factory=lambda: os.environ.get("DARRAG_KEEP_ALIVE", "30m"))
    # load the agent at startup. Tests set it to "0" and inject a fake agent.
    load_agent: bool = field(default_factory=lambda: os.environ.get("DARRAG_LOAD_AGENT", "1") != "0")
    # one GPU answers one question at a time: requests beyond this many (running + waiting) get HTTP 429
    max_pending: int = field(default_factory=lambda: int(os.environ.get("DARRAG_MAX_PENDING", "4")))
    # conversations (for follow-up questions) kept in memory
    session_ttl_seconds: int = field(default_factory=lambda: int(os.environ.get("DARRAG_SESSION_TTL", "7200")))
    max_sessions: int = field(default_factory=lambda: int(os.environ.get("DARRAG_MAX_SESSIONS", "1000")))
    # browsers allowed to call the API from another origin (the frontend's dev server)
    cors_origins: list[str] = field(default_factory=lambda: _env_list(
        "DARRAG_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"))
    host: str = field(default_factory=lambda: os.environ.get("DARRAG_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.environ.get("DARRAG_PORT", "8000")))



# Suggested questions for the home page (all answered correctly in the chat test)
EXAMPLE_QUESTIONS = [
    "شكون هو يوسف بن تاشفين؟",
    "شنو هي معركة وادي المخازن؟",
    "إمتى تأسسات الدولة الموحدية؟",
    "شكون هو محمد الخامس؟",
    "فاش تسجل آيت بن حدو فالتراث العالمي؟",
    "شنو هي القبيلة اللي بايعات إدريس اللول ف وليلي؟",
    "فوقاش دخلو السعديين لمراكش؟",
    "شكون هو أول مقيم عام فرانساوي ف لمغريب؟",
]
