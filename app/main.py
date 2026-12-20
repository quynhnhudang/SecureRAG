"""FastAPI application: authentication, /ask, approval-gated email drafts, audit summary and
health check.

`create_app()` takes optional overrides so tests can inject a test database, a mock LLM,
the deterministic embedder and a fake clock (for rate limits) without touching environment
variables.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Path, Request, status
from fastapi.responses import JSONResponse
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session

from app.ask import AnswerUnavailable, ask
from app.audit import AuditDraft, write_audit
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
from app.models import EmailDraft
from app.ratelimit import SlidingWindowRateLimiter
from app.schemas import (
    AskRequest,
    AskResponse,
    AuditDaySummary,
    DraftOut,
    DraftRequest,
    TokenResponse,
)
from app.tools.drafts import APPROVER_ROLES, DraftError, approve_draft, propose_draft, view_draft
from app.tools.email_draft import OFFICE_ADDRESSES, Office

logger = logging.getLogger(__name__)

DESCRIPTION = """
Role-aware question answering over (fictional) college policy documents.

**How access control works:** your role is read from the server-side user record on every
request. Retrieval only searches documents your role may read, inside the database query,
so text you can't access is never sent to the model. Nothing in a request body, header or
token can change your role.

**Email drafts:** the model can propose a draft to one of five campus offices. Nothing is
sent until a staff, registrar or admin user other than the requester approves it.

Use **POST /auth/token** (or the *Authorize* button) with a demo account created by
`python -m scripts.seed_users`.
"""

TAGS = [
    {"name": "auth", "description": "Exchange a username and password for a short-lived token."},
    {"name": "ask", "description": "Ask a question; answers cite the documents they rely on."},
    {"name": "drafts", "description": "Model-proposed emails that a human must approve."},
    {"name": "audit", "description": "Usage and refusal statistics (admin only)."},
    {"name": "ops", "description": "Health checks."},
]


def create_app(
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    embedder: Embedder | None = None,
    engine: Engine | None = None,
    clock: Callable[[], float] = time.monotonic,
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
        # One bucket per user for everything that can call a model; one per username for
        # login attempts. In-process state: see app/ratelimit.py for the residual risks.
        app.state.rate_limiter = SlidingWindowRateLimiter(
            cfg.rate_limit_requests, cfg.rate_limit_window_s, clock
        )
        app.state.login_limiter = SlidingWindowRateLimiter(
            cfg.login_rate_limit_attempts, cfg.login_rate_limit_window_s, clock
        )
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
        version="0.3.0",
        description=DESCRIPTION,
        openapi_tags=TAGS,
        lifespan=lifespan,
    )
    _add_routes(app)
    return app


def _too_many(retry_after: int, detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail=detail,
        headers={"Retry-After": str(retry_after)},
    )


def _enforce_rate_limit(
    request: Request, user: CurrentUser, endpoint: str, text_in: str, settings: Settings
) -> None:
    """429 if `user` is over the shared model-call limit. Rejections are audited too, so a
    flood is visible in the audit log; they are checked before any embedding or model call,
    so a rejected request costs one small INSERT and nothing else."""
    retry_after = request.app.state.rate_limiter.hit(f"user:{user.id}")
    if retry_after is None:
        return
    draft = AuditDraft(
        request_id=uuid.uuid4(),
        endpoint=endpoint,
        user_id=user.id,
        username=user.username,
        role=user.role.value,
        refusal_reason="rate_limited",
        http_status=429,
    )
    draft.set_query(text_in, settings.audit_query_max_chars)
    write_audit(request.app.state.session_factory, draft)
    logger.warning(
        "rate limit exceeded",
        extra={"event": "rate_limited", "user_id": user.id, "endpoint": endpoint,
               "retry_after_s": retry_after},
    )  # fmt: skip
    raise _too_many(retry_after, "Too many requests. Please wait and try again.")


def _draft_out(row: EmailDraft, request_id: Any) -> DraftOut:
    return DraftOut(
        draft_id=row.id,
        request_id=request_id,
        status=row.status,  # CHECK constraint limits the values
        recipient_office=row.recipient_office,
        recipient_address=OFFICE_ADDRESSES[Office(row.recipient_office)],
        subject=row.subject,
        body=row.body,
        created_by=row.created_by,
        approved_by=row.approved_by,
    )


def _draft_error(exc: DraftError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail, "request_id": str(exc.request_id)},
    )


def _add_routes(app: FastAPI) -> None:
    @app.post(
        "/auth/token",
        response_model=TokenResponse,
        tags=["auth"],
        summary="Log in and receive a bearer token",
        responses={
            401: {"description": "Invalid username or password"},
            429: {"description": "Too many login attempts for this username"},
        },
    )
    def login(
        form: Annotated[OAuth2PasswordRequestForm, Depends()],
        request: Request,
        session: Annotated[Session, Depends(get_session)],
        settings: Annotated[Settings, Depends(get_settings_dep)],
    ) -> TokenResponse:
        """Standard OAuth2 password form (`username`, `password`).

        The token contains only your user id and an expiry. The same error is returned for
        an unknown user, a wrong password and a deactivated account, so the endpoint
        doesn't reveal which usernames exist. Attempts per username are rate-limited
        (counted before the password check, whether or not the username exists).
        """
        retry_after = request.app.state.login_limiter.hit(
            f"login:{form.username.strip().casefold()}"
        )
        if retry_after is not None:
            logger.warning(
                "login rate limit exceeded",
                extra={"event": "login_rate_limited", "retry_after_s": retry_after},
            )
            raise _too_many(retry_after, "Too many login attempts. Please try again later.")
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
            429: {"description": "Per-user rate limit exceeded (see Retry-After)"},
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
        _enforce_rate_limit(request, user, "/ask", body.question, settings)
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

    @app.post(
        "/drafts",
        response_model=DraftOut,
        status_code=status.HTTP_201_CREATED,
        tags=["drafts"],
        summary="Have the model draft an email to a campus office (not sent)",
        responses={
            401: {"description": "Missing, invalid or expired token"},
            422: {"description": "Instruction invalid, or the model's draft failed validation"},
            429: {"description": "Per-user rate limit exceeded (shared with /ask)"},
            503: {"description": "LLM unavailable (request still audited)"},
        },
    )
    def create_draft(
        body: DraftRequest,
        request: Request,
        user: Annotated[CurrentUser, Depends(get_current_user)],
        settings: Annotated[Settings, Depends(get_settings_dep)],
        llm: Annotated[LLMClient, Depends(get_llm)],
    ) -> DraftOut | JSONResponse:
        """The model proposes recipient office, subject and body. The draft is stored as
        `pending_approval`; nothing is sent until a different, authorized person approves.
        """
        _enforce_rate_limit(request, user, "/drafts", body.instruction, settings)
        instruction = body.instruction.strip()
        if not instruction or len(instruction) > settings.max_question_chars:
            raise HTTPException(
                status_code=422,
                detail=f"instruction must be 1-{settings.max_question_chars} characters",
            )
        try:
            row = propose_draft(
                instruction,
                user,
                factory=request.app.state.session_factory,
                llm=llm,
                settings=settings,
            )
        except DraftError as exc:
            return _draft_error(exc)
        return _draft_out(row, row.request_id)

    @app.get(
        "/drafts/{draft_id}",
        response_model=DraftOut,
        tags=["drafts"],
        summary="Read a draft (its requester, or staff, registrar or admin)",
        responses={
            401: {"description": "Not authenticated"},
            404: {"description": "No such draft, or not one you may see"},
        },
    )
    def get_draft(
        draft_id: Annotated[int, Path(gt=0, le=2**63 - 1)],
        request: Request,
        viewer: Annotated[CurrentUser, Depends(get_current_user)],
    ) -> DraftOut | JSONResponse:
        """Lets an approver read a draft before approving it, and a requester check theirs.
        Other users get 404, the same as for an id that doesn't exist. Every view is
        audited."""
        try:
            row = view_draft(draft_id, viewer, factory=request.app.state.session_factory)
        except DraftError as exc:
            return _draft_error(exc)
        return _draft_out(row, row.request_id)

    @app.post(
        "/drafts/{draft_id}/approve",
        response_model=DraftOut,
        tags=["drafts"],
        summary="Approve a pending draft and send it (simulated)",
        responses={
            401: {"description": "Not authenticated"},
            403: {"description": "Role not allowed, or you requested this draft yourself"},
            404: {"description": "No such draft"},
            409: {"description": "Draft is already approved"},
        },
    )
    def approve(
        draft_id: Annotated[int, Path(gt=0, le=2**63 - 1)],  # BIGINT range: no DB overflow
        request: Request,
        approver: Annotated[CurrentUser, require_role(*APPROVER_ROLES)],
        settings: Annotated[Settings, Depends(get_settings_dep)],
    ) -> DraftOut | JSONResponse:
        """Staff, registrar or admin only, and never the person who requested the draft
        (separation of duties). Sending is simulated by appending to a log file."""
        try:
            row = approve_draft(
                draft_id, approver, factory=request.app.state.session_factory, settings=settings
            )
        except DraftError as exc:
            return _draft_error(exc)
        return _draft_out(row, row.approval_request_id)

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
