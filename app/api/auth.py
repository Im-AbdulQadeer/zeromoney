"""Authentication and hidden Owner gate API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

from app.core.auth import (
    AuthenticatedUser,
    SESSION_COOKIE_NAME,
    clear_session_cookie,
    create_session,
    get_client_ip,
    hash_token,
    is_user_expired,
    is_valid_admin_slug,
    log_audit,
    login_limiter,
    normalize_email,
    require_auth,
    set_session_cookie,
    verify_dummy_password,
    verify_password,
    write_audit,
)
from app.core.config import get_settings
from app.core.database import get_connection, transaction

router = APIRouter(tags=["auth"])


class LoginPayload(BaseModel):
    """Strict validated login payload (prevents oversized passwords hitting scrypt)."""

    email: str = Field(min_length=1, max_length=254)
    password: str = Field(min_length=1, max_length=1024)


def _perform_role_login(
    payload: LoginPayload,
    request: Request,
    response: Response,
    *,
    required_role: str,
) -> dict[str, str]:
    """Authenticate a user strictly restricted to required_role."""
    settings = get_settings()
    client_ip = get_client_ip(request)
    locked, retry_after = login_limiter.is_locked(f"{required_role}:{client_ip}")
    if locked:
        raise HTTPException(
            status_code=429,
            detail="Too many failed login attempts. Try again later.",
            headers={"Retry-After": str(retry_after)},
        )

    email = normalize_email(payload.email)
    user_agent = request.headers.get("user-agent", "")

    with get_connection(settings.db_file, ensure_wal=False) as conn:
        row = conn.execute(
            """
            SELECT id, email, password_hash, role, is_active, expires_at
            FROM users
            WHERE email = ?
            LIMIT 1
            """,
            (email,),
        ).fetchone()

    password_ok = (
        verify_password(payload.password, str(row["password_hash"]))
        if row is not None
        else (verify_dummy_password(payload.password) or False)
    )

    expired_now = bool(row is not None and is_user_expired(row["expires_at"]))
    is_allowed = bool(
        row is not None
        and password_ok
        and row["is_active"] == 1
        and (not expired_now)
        and str(row["role"]) == required_role
    )

    if not is_allowed:
        now_locked, retry_after = login_limiter.record_failure(f"{required_role}:{client_ip}")
        reason = "invalid_credentials"
        if row is not None and password_ok:
            if row["is_active"] != 1:
                reason = "user_disabled"
            elif expired_now:
                reason = "account_expired"
            elif str(row["role"]) != required_role:
                reason = "role_mismatch"

        write_audit(
            settings.db_file,
            int(row["id"]) if row is not None else None,
            "LOGIN_LOCKED" if now_locked else "LOGIN_FAILED",
            email,
            client_ip,
            {"gate": required_role, "reason": reason},
        )
        if now_locked:
            raise HTTPException(
                status_code=429,
                detail="Too many failed login attempts. Try again later.",
                headers={"Retry-After": str(retry_after)},
            )
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    assert row is not None
    user_id = int(row["id"])
    user_email = str(row["email"])
    login_limiter.clear(f"{required_role}:{client_ip}")

    with transaction(settings.db_file) as conn:
        raw_token, _session_id, device_label, deactivated = create_session(
            conn,
            user_id=user_id,
            role=required_role,
            ip_address=client_ip,
            user_agent=user_agent,
        )
        action = "OWNER_LOGIN_SUCCESS" if required_role == "OWNER" else "VIEWER_LOGIN_SUCCESS"
        log_audit(
            conn,
            user_id,
            action,
            user_email,
            client_ip,
            {
                "role": required_role,
                "device_label": device_label,
                "previous_sessions_revoked": deactivated,
            },
        )

    set_session_cookie(response, raw_token, request, settings=settings)
    return {
        "email": user_email,
        "role": required_role,
        "device_label": device_label,
    }


@router.post("/api/auth/login")
def viewer_login(
    payload: LoginPayload,
    request: Request,
    response: Response,
) -> dict[str, str]:
    """Viewer-only login endpoint (enforces strict 1-device session lock)."""
    return _perform_role_login(payload, request, response, required_role="VIEWER")


@router.post("/ctrl-{admin_slug}/api/login")
def owner_login(
    admin_slug: str,
    payload: LoginPayload,
    request: Request,
    response: Response,
) -> dict[str, str]:
    """Hidden Owner-only login endpoint protected by constant-time slug verification."""
    settings = get_settings()
    if not is_valid_admin_slug(admin_slug, settings=settings):
        raise HTTPException(status_code=404, detail="Not found.")
    return _perform_role_login(payload, request, response, required_role="OWNER")


@router.api_route(
    "/ctrl-{admin_slug}/api/login",
    methods=["GET", "PUT", "PATCH", "DELETE"],
    include_in_schema=False,
)
async def concealed_owner_login_methods(admin_slug: str) -> None:
    """Return 404 (not 405) on non-POST probes to the hidden admin login path."""
    del admin_slug
    raise HTTPException(status_code=404, detail="Not found.")


@router.post("/api/auth/logout")
def logout(request: Request, response: Response) -> dict[str, str]:
    """Deactivate the caller's session (if any), log audit, and clear the cookie."""
    settings = get_settings()
    client_ip = get_client_ip(request)
    raw_token = request.cookies.get(SESSION_COOKIE_NAME)

    if raw_token and len(raw_token) <= 256 and settings.db_file.is_file():
        token_digest = hash_token(raw_token)
        with transaction(settings.db_file) as conn:
            row = conn.execute(
                """
                SELECT s.id AS session_id, s.user_id, u.email, u.role
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token_hash = ?
                LIMIT 1
                """,
                (token_digest,),
            ).fetchone()
            if row is not None:
                conn.execute(
                    "UPDATE sessions SET is_active = 0 WHERE id = ? AND is_active = 1;",
                    (row["session_id"],),
                )
                log_audit(
                    conn,
                    int(row["user_id"]),
                    "LOGOUT",
                    str(row["email"]),
                    client_ip,
                    {"role": str(row["role"])},
                )

    clear_session_cookie(response, request, settings=settings)
    return {"status": "ok"}


@router.get("/api/auth/me")
def me(user: AuthenticatedUser = Depends(require_auth)) -> dict[str, str]:
    """Return minimal safe identity info for the authenticated user."""
    return {
        "email": user.email,
        "role": user.role,
        "device_label": user.device_label,
    }


@router.api_route("/admin", methods=["GET", "POST", "PUT", "PATCH", "DELETE"], include_in_schema=False)
@router.api_route("/admin/login", methods=["GET", "POST", "PUT", "PATCH", "DELETE"], include_in_schema=False)
@router.api_route("/api/admin", methods=["GET", "POST", "PUT", "PATCH", "DELETE"], include_in_schema=False)
async def concealed_admin_paths() -> None:
    """Explicitly return 404 on common admin probe paths."""
    raise HTTPException(status_code=404, detail="Not found.")
