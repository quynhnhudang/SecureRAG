"""FastAPI application. Phase 1 exposes only /health; /ask and auth arrive in Phase 2.

Retrieval is deliberately NOT exposed over HTTP yet: an endpoint without authentication
would have no trustworthy way to decide which access levels a caller may see.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.config import get_settings
from app.db import make_engine
from app.logging_config import configure_logging


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level)
    app.state.engine = make_engine(settings.database_url)
    yield
    app.state.engine.dispose()


app = FastAPI(
    title="SecureRAG Campus Assistant",
    version="0.1.0",
    description="Role-aware RAG over college policy documents with retrieval-layer access control.",
    lifespan=lifespan,
)


@app.get("/health", summary="Liveness and database connectivity check", tags=["ops"])
def health(request: Request) -> JSONResponse:
    """Returns 200 when the API is up and the database answers, 503 otherwise.

    The response never includes error details: connection strings and driver messages can
    leak hostnames or usernames to unauthenticated callers.
    """
    try:
        with request.app.state.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception:
        return JSONResponse({"status": "degraded", "database": "unreachable"}, status_code=503)
    return JSONResponse({"status": "ok", "database": "ok"})
