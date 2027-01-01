"""Browser Web Push subscription and audience-isolated notifications API."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from app.core.auth import AuthenticatedUser, require_auth
from app.core.config import get_settings
from app.core.database import get_connection, transaction, utc_now_iso
import json
from app.core.push import DEFAULT_NOTIFY_PREFS, get_vapid_pem_path, get_vapid_public_key_b64url, parse_notify_prefs

router = APIRouter(tags=["notifications"])


class PushKeys(BaseModel):
    p256dh: str = Field(min_length=16, max_length=256)
    auth: str = Field(min_length=8, max_length=128)


class NotifyPrefsPayload(BaseModel):
    enabled: bool | None = None
    trade_opened: bool | None = None
    trade_closed: bool | None = None
    signal_created: bool | None = None
    signal_dismissed: bool | None = None
    profit_locked: bool | None = None
    midnight_report: bool | None = None
    daily_limit: bool | None = None


class PushSubscribePayload(BaseModel):
    endpoint: str = Field(min_length=10, max_length=1024)
    keys: PushKeys


@router.get("/api/push/public-key")
def push_public_key(_user: AuthenticatedUser = Depends(require_auth)) -> dict[str, str]:
    """Return VAPID public key (safe to expose to authenticated browsers)."""
    pem = get_vapid_pem_path(get_settings().db_file)
    return {"public_key": get_vapid_public_key_b64url(pem)}


@router.post("/api/push/subscribe")
def push_subscribe(
    payload: PushSubscribePayload,
    user: AuthenticatedUser = Depends(require_auth),
) -> dict[str, str]:
    """Register or update the caller's browser push subscription."""
    endpoint = payload.endpoint.strip()
    from urllib.parse import urlparse as _up_p
    _pu = _up_p(endpoint)
    _ph = (_pu.hostname or "").lower()
    _ok_hosts = ("fcm.googleapis.com", "push.services.mozilla.com", "notify.windows.com", "push.apple.com")
    _host_ok = any(_ph == d or _ph.endswith("." + d) for d in _ok_hosts)
    if _pu.scheme != "https" or not _host_ok:
        raise HTTPException(status_code=400, detail="Unsupported push endpoint host.")
    now_iso = utc_now_iso()
    with transaction(get_settings().db_file) as conn:
        conn.execute(
            """
            INSERT INTO push_subscriptions (user_id, endpoint, p256dh, auth, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(endpoint) DO UPDATE SET
                user_id = excluded.user_id,
                p256dh = excluded.p256dh,
                auth = excluded.auth;
            """,
            (user.id, endpoint, payload.keys.p256dh.strip(), payload.keys.auth.strip(), now_iso),
        )
    return {"status": "subscribed"}


@router.get("/api/notifications/preferences")
def get_notification_preferences(user: AuthenticatedUser = Depends(require_auth)) -> dict[str, Any]:
    with get_connection(get_settings().db_file, ensure_wal=False) as conn:
        row = conn.execute("SELECT notify_prefs_json FROM users WHERE id = ? LIMIT 1;", (user.id,)).fetchone()
    raw = str(row["notify_prefs_json"]) if row is not None else "{}"
    return {"preferences": parse_notify_prefs(raw, role=user.role)}


@router.put("/api/notifications/preferences")
def update_notification_preferences(
    payload: NotifyPrefsPayload,
    user: AuthenticatedUser = Depends(require_auth),
) -> dict[str, Any]:
    with transaction(get_settings().db_file) as conn:
        row = conn.execute("SELECT notify_prefs_json FROM users WHERE id = ? LIMIT 1;", (user.id,)).fetchone()
        cur = parse_notify_prefs(str(row["notify_prefs_json"]) if row is not None else "{}", role="OWNER")
        updates = payload.model_dump(exclude_none=True)
        for k, v in updates.items():
            if k in DEFAULT_NOTIFY_PREFS and (k != "signal_dismissed" or user.role == "OWNER"):
                cur[k] = bool(v)
        conn.execute("UPDATE users SET notify_prefs_json = ? WHERE id = ?;", (json.dumps(cur, sort_keys=True), user.id))
    return {"preferences": parse_notify_prefs(json.dumps(cur), role=user.role)}


@router.get("/api/notifications")
def list_notifications(
    account_id: Literal["A", "B"] | None = Query(default=None),
    unread_only: bool = Query(default=False),
    ntypes: str | None = Query(default=None, max_length=200),
    limit: int = Query(default=50, ge=1, le=500),
    user: AuthenticatedUser = Depends(require_auth),
) -> dict[str, Any]:
    """List notifications strictly isolated by role (Viewers never see OWNER alerts)."""
    settings = get_settings()
    where: list[str] = []
    params: list[Any] = []

    if user.role != "OWNER":
        where.append("audience = 'ALL'")
        where.append("COALESCE(ntype, '') != 'profit_locked'")

    if account_id is not None:
        where.append("account_id = ?")
        params.append(account_id)
    if ntypes:
        _tlist = [t.strip() for t in ntypes.split(",") if t.strip()]
        if _tlist:
            where.append(f"ntype IN ({','.join('?' for _ in _tlist)})")
            params.extend(_tlist)

    unread_where = list(where) + ["is_read = 0"]
    unread_params = list(params)

    if unread_only:
        where.append("is_read = 0")

    where_sql = f"WHERE {' AND '.join(where)}" if where else ""
    unread_sql = f"WHERE {' AND '.join(unread_where)}"

    items: list[dict[str, Any]] = []
    unread_count = 0
    if settings.db_file.is_file():
        with get_connection(settings.db_file, ensure_wal=False) as conn:
            unread_count = int(
                conn.execute(f"SELECT COUNT(*) FROM notifications {unread_sql};", unread_params).fetchone()[0]
            )
            rows = conn.execute(
                f"""
                SELECT id, account_id, audience, ntype, title, body, sentiment, is_read, created_at
                FROM notifications
                {where_sql}
                ORDER BY id DESC
                LIMIT ?;
                """,
                params + [limit],
            ).fetchall()
            for r in rows:
                items.append(
                    {
                        "id": int(r["id"]),
                        "account_id": r["account_id"],
                        "audience": str(r["audience"]),
                        "ntype": str(r["ntype"]),
                        "title": str(r["title"]),
                        "body": str(r["body"]),
                        "sentiment": str(r["sentiment"] or "INFO"),
                        "is_read": bool(r["is_read"]),
                        "created_at": str(r["created_at"]),
                    }
                )

    badge = "99+" if unread_count > 99 else str(unread_count)
    return {
        "notifications": items,
        "unread_count": unread_count,
        "badge": badge,
    }


@router.post("/api/notifications/read-all")
def mark_all_read(
    account_id: Literal["A", "B"] | None = Query(default=None),
    user: AuthenticatedUser = Depends(require_auth),
) -> dict[str, int]:
    """Mark visible notifications read (Viewers can never mark OWNER alerts)."""
    where: list[str] = ["is_read = 0"]
    params: list[Any] = []
    if user.role != "OWNER":
        where.append("audience = 'ALL'")
        where.append("COALESCE(ntype, '') != 'profit_locked'")
    if account_id is not None:
        where.append("account_id = ?")
        params.append(account_id)

    with transaction(get_settings().db_file) as conn:
        cur = conn.execute(
            f"UPDATE notifications SET is_read = 1 WHERE {' AND '.join(where)};",
            params,
        )
    return {"marked_read": max(0, int(cur.rowcount or 0))}
