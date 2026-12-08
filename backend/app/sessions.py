"""Conversations kept in memory, so follow-up questions know the previous subject.

A session only stores the conversation subject ("يوسف بن تاشفين") and a short history: no database is needed
for a single local server. Old sessions expire (TTL) and the oldest are dropped beyond max_sessions (LRU).
Restarting the server forgets all sessions: the chat then simply starts again.
"""
from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable

HISTORY_LIMIT = 20        # turns kept per session (for GET /api/sessions/{id})


@dataclass
class Session:
    id: str
    subject: str | None = None
    turns: list[dict] = field(default_factory=list)     # [{"question", "answer", "sources", "refused"}]
    last_used: float = 0.0


class SessionStore:
    def __init__(self, ttl_seconds: int = 7200, max_sessions: int = 1000, clock: Callable[[], float] = time.time):
        self.ttl = ttl_seconds
        self.max_sessions = max_sessions
        self.clock = clock                                # injectable, so tests can move time forward
        self._sessions: OrderedDict[str, Session] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex

    def _expire(self, now: float) -> None:
        for sid in [sid for sid, s in self._sessions.items() if now - s.last_used > self.ttl]:
            del self._sessions[sid]

    def get(self, session_id: str | None) -> Session | None:
        """The session if it exists and hasn't expired."""
        if not session_id:
            return None
        with self._lock:
            self._expire(self.clock())
            return self._sessions.get(session_id)

    def get_or_create(self, session_id: str | None) -> Session:
        """Existing session, or a new one (with the given id if the client chose one, else a random id)."""
        with self._lock:
            now = self.clock()
            self._expire(now)
            session = self._sessions.get(session_id) if session_id else None
            if session is None:
                session = Session(id=session_id or self.new_id(), last_used=now)
                self._sessions[session.id] = session
                while len(self._sessions) > self.max_sessions:
                    self._sessions.popitem(last=False)    # drop the least recently used
            return session

    def record_turn(self, session: Session, question: str, result: dict) -> None:
        """Save the new subject and the turn; marks the session as recently used."""
        with self._lock:
            session.subject = result.get("subject")
            session.turns.append({k: result.get(k) for k in ("answer", "sources", "refused")} | {"question": question})
            del session.turns[:-HISTORY_LIMIT]
            session.last_used = self.clock()
            if session.id in self._sessions:
                self._sessions.move_to_end(session.id)

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)
