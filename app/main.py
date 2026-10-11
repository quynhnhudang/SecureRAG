"""FastAPI application: authentication, the /ask endpoint, audit summary and health check.

`create_app()` takes optional overrides so tests can inject a test database, a mock LLM
and the deterministic embedder without touching environment variables.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session

from app.ask import AnswerUnavailable, ask
from app.auth import (
    CurrentUser,
    Role,
    authenticate,
    create_access_token,
    get_current_user,
    require_role,
)
from app.config import Settings, get_settings
from app.db import make_engine, make_session_factory
from app.deps import get_embedder, get_llm, get_session, get_settings_dep
from app.ingestion.embed import Embedder, make_embedder
from app.llm.base import LLMClient
from app.llm.factory import make_llm
from app.logging_config import configure_logging
from app.schemas import AskRequest, AskResponse, AuditDaySummary, TokenResponse

logger = logging.getLogger(__name__)

DESCRIPTION = """
Role-aware question answering over (fictional) college policy documents.

**How access control works:** your role is read from the server-side user record on every
request. Retrieval only searches documents your role may read, inside the database query,
so text you can't access is never sent to the model. Nothing in a request body, header or
token can change your role.

Use **POST /auth/token** (or the *Authorize* button) with a demo account created by
`python -m scripts.seed_users`.
"""

TAGS = [
    {"name": "auth", "description": "Exchange a username and password for a short-lived token."},
    {"name": "ask", "description": "Ask a question; answers cite the documents they rely on."},
    {"name": "audit", "description": "Usage and refusal statistics (admin only)."},
    {"name": "ops", "description": "Health checks."},
]


def create_app(
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    embedder: Embedder | None = None,
    engine: Engine | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg = settings or get_settings()
        configure_logging(cfg.log_level)
        if cfg.jwt_secret is None:
            raise RuntimeError(
                "JWT_SECRET is not set. Generate one with: "
                'python -c "import secrets; print(secrets.token_urlsafe(48))"'
            )
        db_engine = engine or make_engine(cfg.database_url)
        app.state.settings = cfg
        app.state.engine = db_engine
        app.state.session_factory = make_session_factory(db_engine)
        app.state.embedder = embedder or make_embedder(cfg)
        app.state.llm = llm or make_llm(cfg)
        logger.info(
            "api started",
            extra={"event": "startup", "llm": app.state.llm.name,
                   "embedder": app.state.embedder.name},
        )  # fmt: skip
        yield
        if engine is None:
            db_engine.dispose()

    app = FastAPI(
        title="SecureRAG Campus Assistant",
        version="0.2.0",
        description=DESCRIPTION,
        openapi_tags=TAGS,
        lifespan=lifespan,
    )
    _add_routes(app)
    return app


def _add_routes(app: FastAPI) -> None:
    @app.post(
        "/auth/token",
        response_model=TokenResponse,
        tags=["auth"],
        summary="Log in and receive a bearer token",
        responses={401: {"description": "Invalid username or password"}},
    )
    def login(
        form: Annotated[OAuth2PasswordRequestForm, Depends()],
        session: Annotated[Session, Depends(get_session)],
        settings: Annotated[Settings, Depends(get_settings_dep)],
    ) -> TokenResponse:
        """Standard OAuth2 password form (`username`, `password`).

        The token contains only your user id and an expiry. The same error is returned for
        an unknown user, a wrong password and a deactivated account, so the endpoint
        doesn't reveal which usernames exist.
        """
        user = authenticate(session, form.username, form.password)
        if user is None:
            logger.warning("login failed", extra={"event": "login_failed"})
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid username or password",
                headers={"WWW-Authenticate": "Bearer"},
            )
        logger.info("login ok", extra={"event": "login_ok", "user_id": user.id})
        return TokenResponse(
            access_token=create_access_token(user.id, settings),
            expires_in=settings.jwt_ttl_minutes * 60,
        )

    @app.post(
        "/ask",
        response_model=AskResponse,
        tags=["ask"],
        summary="Ask a question about college policy",
        responses={
            401: {"description": "Missing, invalid or expired token"},
            422: {"description": "Question empty, too long, or extra fields sent"},
            503: {"description": "Embedding model or LLM unavailable (request still audited)"},
        },
    )
    def ask_endpoint(
        body: AskRequest,
        request: Request,
        user: Annotated[CurrentUser, Depends(get_current_user)],
        settings: Annotated[Settings, Depends(get_settings_dep)],
        embedder: Annotated[Embedder, Depends(get_embedder)],
        llm: Annotated[LLMClient, Depends(get_llm)],
    ) -> AskResponse | JSONResponse:
        """Searches only the documents your role may read, then asks the model to answer
        from them with exact-quote citations.

        `status` is one of:
        * `answered`: validated answer with citations.
        * `insufficient_evidence`: no relevant document you can access answers it.
        * `refused`: the model's output failed validation twice, so it was not shown.
        """
        question = body.question.strip()
        if not question or len(question) > settings.max_question_chars:
            raise HTTPException(
                status_code=422,
                detail=f"question must be 1-{settings.max_question_chars} characters",
            )
        try:
            return ask(
                question,
                user,
                factory=request.app.state.session_factory,
                embedder=embedder,
                llm=llm,
                settings=settings,
            )
        except AnswerUnavailable as exc:
            return JSONResponse(
                status_code=503,
                content={
                    "detail": "The answer service is temporarily unavailable.",
                    "request_id": str(exc.request_id),
                },
            )

    @app.get(
        "/audit/summary",
        response_model=list[AuditDaySummary],
        tags=["audit"],
        summary="Questions per day, refusal rate and validation failures",
        responses={401: {"description": "Not authenticated"}, 403: {"description": "Not admin"}},
    )
    def audit_summary(
        session: Annotated[Session, Depends(get_session)],
        _admin: Annotated[CurrentUser, require_role(Role.ADMIN)],
    ) -> list[AuditDaySummary]:
        """Last 30 days from the `audit_daily_summary` view. Admin role only."""
        rows = session.execute(
            text("SELECT * FROM audit_daily_summary ORDER BY day DESC LIMIT 30")
        ).mappings()
        return [AuditDaySummary.model_validate(dict(r)) for r in rows]

    @app.get("/health", summary="Liveness and database connectivity check", tags=["ops"])
    def health(request: Request) -> JSONResponse:
        """200 when the API is up and the database answers, 503 otherwise. Never includes
        error details: driver messages can leak hostnames to unauthenticated callers."""
        try:
            with request.app.state.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
        except Exception:
            body: dict[str, Any] = {"status": "degraded", "database": "unreachable"}
            return JSONResponse(body, status_code=503)
        return JSONResponse({"status": "ok", "database": "ok"})


app = create_app()
