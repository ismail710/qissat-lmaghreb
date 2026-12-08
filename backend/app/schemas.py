"""Request and response models. FastAPI turns them into the OpenAPI schema (/docs, /openapi.json)
and validates every request against them (invalid input -> HTTP 422 before any code runs)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SESSION_ID = Field(None, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$",
                   description="Conversation id from a previous response. Omit it to start a new conversation.",
                   examples=["3f2a9c1e4b7d4e0f9a8b6c5d4e3f2a1b"])


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500,
                          description="The question, in Darija (Arabic or Latin script).",
                          examples=["شكون هو يوسف بن تاشفين؟"])
    session_id: str | None = SESSION_ID

    model_config = ConfigDict(json_schema_extra={"examples": [
        {"question": "شكون هو يوسف بن تاشفين؟"},
        {"question": "فين مات؟", "session_id": "3f2a9c1e4b7d4e0f9a8b6c5d4e3f2a1b"},
    ]})


class ChatResponse(BaseModel):
    session_id: str = Field(..., description="Send it back with the next question so follow-ups work.")
    answer: str = Field(..., description="The answer in Darija, taken from the indexed Darija Wikipedia.")
    sources: list[str] = Field(..., description="Titles of the articles the answer was taken from (empty when refused).")
    refused: bool = Field(..., description="True when the model said the information is not in the data.")
    follow_up: bool = Field(..., description="True when the question was completed with the previous subject.")
    searched_as: str = Field(..., description="The text actually searched: the question, plus the subject for follow-ups.")
    question_type: str | None = Field(None, description="Detected type(s): who, when, where, how_many, definition, ...")
    retried: bool = Field(..., description="True when the first answer was a refusal and the focused retry ran.")
    seconds: float = Field(..., description="Time to answer, in seconds (waiting in the queue not included).")

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "session_id": "3f2a9c1e4b7d4e0f9a8b6c5d4e3f2a1b",
        "answer": "مات عام 1106 فمراكش و تدفن فيها.",
        "sources": ["يوسف بن تاشفين", "تاريخ د لمغريب"],
        "refused": False, "follow_up": True, "searched_as": "فين مات؟ (يوسف بن تاشفين)",
        "question_type": "where", "retried": False, "seconds": 2.4,
    }]})


class HealthResponse(BaseModel):
    status: Literal["loading", "ready", "error"] = Field(..., description="Agent state. Questions are accepted only when ready.")
    ready: bool
    error: str | None = Field(None, description="Why loading failed (status = error).")
    answer_model: str | None = None
    embed_model: str | None = None
    articles: int | None = Field(None, description="Articles loaded from the corpus.")
    chunks: int | None = Field(None, description="Searchable passages.")
    load_seconds: float | None = Field(None, description="Time the agent took to load.")
    pending: int = Field(..., description="Questions being answered or waiting right now.")
    sessions: int = Field(..., description="Conversations in memory.")


class ExamplesResponse(BaseModel):
    examples: list[str]


class Turn(BaseModel):
    question: str
    answer: str
    sources: list[str]
    refused: bool


class SessionResponse(BaseModel):
    session_id: str
    subject: str | None = Field(None, description="Current subject used for follow-up questions.")
    turns: list[Turn] = Field(..., description="The last 20 questions and answers.")


class ErrorResponse(BaseModel):
    detail: str = Field(..., examples=["The agent is still loading, try again in a minute."])
