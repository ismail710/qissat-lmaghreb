"""The OpenAPI schema: endpoints, documented errors, and the exported docs/openapi.json kept up to date."""
import json
from pathlib import Path

from app.main import create_app
from app.config import Settings

DOC = Path(__file__).resolve().parents[1] / "docs" / "openapi.json"


def schema():
    return create_app(Settings(load_agent=False)).openapi()


def test_paths_and_methods():
    paths = schema()["paths"]
    assert set(paths) == {"/api/health", "/api/examples", "/api/chat", "/api/chat/stream", "/api/sessions/{session_id}"}
    assert set(paths["/api/sessions/{session_id}"]) == {"get", "delete"}


def test_question_endpoints_document_errors():
    paths = schema()["paths"]
    for path in ("/api/chat", "/api/chat/stream"):
        assert {"422", "429", "502", "503"} <= set(paths[path]["post"]["responses"])


def test_stream_is_documented_as_event_stream():
    content = schema()["paths"]["/api/chat/stream"]["post"]["responses"]["200"]["content"]
    assert "text/event-stream" in content


def test_request_limits_are_in_the_schema():
    question = schema()["components"]["schemas"]["ChatRequest"]["properties"]["question"]
    assert question["minLength"] == 1 and question["maxLength"] == 500


def test_exported_openapi_json_is_current():
    """docs/openapi.json must match the code. If this fails, run:  python scripts/export_openapi.py"""
    assert DOC.exists(), "run python scripts/export_openapi.py"
    assert json.loads(DOC.read_text(encoding="utf-8")) == schema()
