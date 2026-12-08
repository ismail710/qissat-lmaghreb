# Qissat lmaghreb backend image.
#   docker compose up -d --build              build + start (see docker-compose.yml)
#   docker build --target test -t darrag-backend-test .    build AND run the unit tests in a container
#
# The image holds the backend code and its Python packages. The agent (../rag: darija_rag.py, darija_text.py,
# the dataset) is mounted read-only at /rag by docker-compose.yml.

# ---------------------------------------------------------------- runtime
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    DARRAG_HOST=0.0.0.0 \
    DARRAG_PORT=8000 \
    DARRAG_RAG_MODULE=/rag/darija_rag.py

WORKDIR /app

# packages first: this layer is reused as long as requirements.txt doesn't change (fast rebuilds)
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
COPY run.py .

# don't run as root inside the container
RUN useradd --create-home --uid 1000 darrag
USER darrag

EXPOSE 8000

# healthy = the agent is loaded and accepts questions (loading takes ~40 s, hence start-period)
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import json,sys,urllib.request; sys.exit(0 if json.load(urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4))['ready'] else 1)"

CMD ["python", "run.py"]

# ---------------------------------------------------------------- test (optional target)
# Unit tests only: they use a fake agent, so no Ollama, Qdrant or rag/ files are needed.
FROM runtime AS test
USER root
COPY requirements-dev.txt .
RUN pip install -r requirements-dev.txt
COPY tests ./tests
COPY scripts ./scripts
COPY docs ./docs
COPY pytest.ini .
USER darrag
RUN python -m pytest -q -p no:cacheprovider     # no cache: /app is read-only for the non-root user
