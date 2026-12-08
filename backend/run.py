"""Start the API server:  python run.py   (from the backend folder)."""
import logging

import uvicorn

from app.config import Settings

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings()
    # one worker process: each worker would load its own copy of the agent's indexes (~1 min), and the GPU
    # serves one answer at a time anyway

    uvicorn.run("app.main:app", host=settings.host, port=settings.port, workers=1)
