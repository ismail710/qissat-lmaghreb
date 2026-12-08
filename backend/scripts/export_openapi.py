"""Write the OpenAPI schema to docs/openapi.json (for the frontend, client generators, or Postman).

Run from the backend folder:  python scripts/export_openapi.py
"""
import json
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402

out = BACKEND / "docs" / "openapi.json"
out.parent.mkdir(exist_ok=True)
schema = create_app(Settings(load_agent=False)).openapi()
out.write_text(json.dumps(schema, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"wrote {out} ({len(schema['paths'])} paths)")
