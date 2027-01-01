"""Free Browser Web Push (VAPID) key management and audience-isolated dispatcher.

Generates a fresh EC P-256 keypair inside data/vapid.pem (chmod 600) on first use.
Never commits or packages private keys. Enforces strict OWNER vs ALL audience
separation so Viewer devices NEVER receive Owner-only alerts.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import sqlite3
import threading
from pathlib import Path
from typing import Any, Callable

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from app.core.config import BASE_DIR, get_settings

logger = logging.getLogger(__name__)

DEFAULT_VAPID_PEM_PATH = BASE_DIR / "data" / "vapid.pem"
DEFAULT_VAPID_SUBJECT = "mailto:work.abdul.qadeer@gmail.com"
PUSH_HTTP_TIMEOUT_SECONDS = 8.0

DEFAULT_NOTIFY_PREFS: dict[str, bool] = {
    "enabled": True,
    "trade_opened": True,
    "trade_closed": True,
    "signal_created": True,
    "signal_dismissed": True,
    "profit_locked": True,
    "midnight_report": True,
    "daily_limit": True,
}


def parse_notify_prefs(raw_json: str | None, *, role: str = "VIEWER") -> dict[str, bool]:
    prefs = dict(DEFAULT_NOTIFY_PREFS)
    if raw_json:
        try:
            loaded = json.loads(raw_json)
            if isinstance(loaded, dict):
                for k in prefs:
                    if k in loaded and isinstance(loaded[k], bool):
                        prefs[k] = loaded[k]
        except ValueError:
            pass
    if role != "OWNER":
        prefs.pop("signal_dismissed", None)
    return prefs


def get_vapid_pem_path(db_path: Path | None = None) -> Path:
    if db_path is not None:
        return db_path.parent / "vapid.pem"
    return get_settings().db_file.parent / "vapid.pem"


def ensure_vapid_keypair(pem_path: Path | None = None) -> Path:
    """Create data/vapid.pem (EC P-256, mode 0600) if missing; return its path."""
    target = pem_path if pem_path is not None else get_vapid_pem_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_file():
        private_key = ec.generate_private_key(ec.SECP256R1())
        pem_bytes = private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
        target.write_bytes(pem_bytes)
        try:
            os.chmod(target, 0o600)
        except OSError:
            pass
        logger.info("Generated fresh VAPID keypair at %s", target.name)
    return target


def get_vapid_public_key_b64url(pem_path: Path | None = None) -> str:
    """Return uncompressed EC P-256 public key in URL-safe base64 (no padding)."""
    target = ensure_vapid_keypair(pem_path)
    private_key = serialization.load_pem_private_key(target.read_bytes(), password=None)
    pub_bytes = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.X962,
        format=serialization.PublicFormat.UncompressedPoint,
    )
    return base64.urlsafe_b64encode(pub_bytes).rstrip(b"=").decode("ascii")


def _default_sender(
    subscription_info: dict[str, Any],
    payload_str: str,
    pem_path: Path,
    subject: str,
) -> int:
    """Send one encrypted Web Push message via pywebpush; return HTTP status code."""
    from pywebpush import WebPushException, webpush

    try:
        resp = webpush(
            subscription_info=subscription_info,
            data=payload_str,
            vapid_private_key=str(pem_path),
            vapid_claims={"sub": subject},
            ttl=3600,
            timeout=PUSH_HTTP_TIMEOUT_SECONDS,
        )
        return int(getattr(resp, "status_code", 201))
    except WebPushException as exc:
        code = getattr(getattr(exc, "response", None), "status_code", 500)
        return int(code or 500)
    except Exception as exc:
        logger.debug("Web Push send failed: %s", exc)
        return 500


def send_push_to_audience(
    conn: sqlite3.Connection,
    *,
    audience: str,
    ntype: str = "general",
    title: str,
    body: str,
    sentiment: str = "INFO",
    account_id: str | None = None,
    url: str = "/notifications",
    pem_path: Path | None = None,
    subject: str | None = None,
    sender_fn: Callable[[dict[str, Any], str, Path, str], int] | None = None,
    prune_ids: list[int] | None = None,
) -> dict[str, int]:
    """Push one alert strictly to allowed role subscribers; prune 404/410 dead endpoints."""
    aud = audience.upper().strip()
    if aud == "OWNER":
        rows = conn.execute(
            """
            SELECT ps.id, ps.endpoint, ps.p256dh, ps.auth, u.role, u.notify_prefs_json
            FROM push_subscriptions ps
            JOIN users u ON u.id = ps.user_id
            WHERE u.is_active = 1 AND u.role = 'OWNER';
            """
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT ps.id, ps.endpoint, ps.p256dh, ps.auth, u.role, u.notify_prefs_json, u.expires_at
            FROM push_subscriptions ps
            JOIN users u ON u.id = ps.user_id
            WHERE u.is_active = 1;
            """
        ).fetchall()

    from app.core.auth import is_user_expired
    rows = [r for r in rows if str(r['role']).upper() == 'OWNER' or ('expires_at' not in r.keys()) or not is_user_expired(r['expires_at'])]
    if not rows:
        return {"sent": 0, "pruned": 0, "failed": 0}

    key_path = ensure_vapid_keypair(pem_path)
    sub_claim = (subject or os.getenv("VAPID_SUBJECT", "")).strip() or DEFAULT_VAPID_SUBJECT
    send = sender_fn if sender_fn is not None else _default_sender

    payload_str = json.dumps(
        {
            "title": title[:120],
            "body": body[:300],
            "sentiment": sentiment,
            "account_id": account_id,
            "url": url,
        },
        separators=(",", ":"),
    )

    sent = 0
    pruned = 0
    failed = 0
    pref_key = "signal_created" if ntype == "signal" else ntype
    for r in rows:
        prefs = parse_notify_prefs(r["notify_prefs_json"] if "notify_prefs_json" in r.keys() else None, role=str(r["role"]))
        if pref_key == "signal_dismissed" and str(r["role"]).upper() != "OWNER":
            continue
        if not prefs.get("enabled", True):
            continue
        if pref_key in prefs and not prefs[pref_key]:
            continue
        sub_info = {
            "endpoint": str(r["endpoint"]),
            "keys": {"p256dh": str(r["p256dh"]), "auth": str(r["auth"])},
        }
        status = send(sub_info, payload_str, key_path, sub_claim)
        if 200 <= status < 300:
            sent += 1
        elif status in {404, 410}:
            if prune_ids is not None:
                prune_ids.append(int(r["id"]))
            else:
                conn.execute("DELETE FROM push_subscriptions WHERE id = ?;", (int(r["id"]),))
            pruned += 1
        else:
            failed += 1

    return {"sent": sent, "pruned": pruned, "failed": failed}


def dispatch_pending_notifications(
    conn: sqlite3.Connection,
    *,
    pem_path: Path | None = None,
    sender_fn: Callable[[dict[str, Any], str, Path, str], int] | None = None,
) -> int:
    """Dispatch any newly created notifications rows since last_pushed_notification_id."""
    cursor_row = conn.execute(
        "SELECT value FROM settings WHERE key = 'last_pushed_notification_id' LIMIT 1;"
    ).fetchone()
    last_id = int(cursor_row["value"]) if cursor_row is not None else 0

    pending = conn.execute(
        """
        SELECT id, account_id, audience, ntype, title, body, sentiment
        FROM notifications
        WHERE id > ?
        ORDER BY id ASC
        LIMIT 20;
        """,
        (last_id,),
    ).fetchall()
    if not pending:
        return 0

    from app.core.database import utc_now_iso

    dispatched = 0
    max_id = last_id
    for r in pending:
        max_id = max(max_id, int(r["id"]))
        res = send_push_to_audience(
            conn,
            audience=str(r["audience"]),
            ntype=str(r["ntype"]),
            title=str(r["title"]),
            body=str(r["body"]),
            sentiment=str(r["sentiment"] or "INFO"),
            account_id=r["account_id"],
            pem_path=pem_path,
            sender_fn=sender_fn,
        )
        dispatched += res["sent"]

    conn.execute(
        """
        INSERT INTO settings (key, value, updated_at)
        VALUES ('last_pushed_notification_id', ?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at;
        """,
        (str(max_id), utc_now_iso()),
    )
    return dispatched


_DETACHED_DISPATCH_LOCK = threading.Lock()


def dispatch_pending_notifications_detached(
    db_path: Path,
    *,
    pem_path: Path | None = None,
    sender_fn: Callable[[dict[str, Any], str, Path, str], int] | None = None,
) -> int:
    """Dispatch pending pushes WITHOUT holding the SQLite write lock during network I/O."""
    from app.core.database import get_connection, transaction, utc_now_iso

    if not _DETACHED_DISPATCH_LOCK.acquire(blocking=False):
        return 0
    try:
        prune: list[int] = []
        dispatched = 0
        with get_connection(db_path, ensure_wal=False) as rconn:
            cur = rconn.execute("SELECT value FROM settings WHERE key = 'last_pushed_notification_id' LIMIT 1;").fetchone()
            if cur is None:
                _mx = int(rconn.execute("SELECT COALESCE(MAX(id), 0) FROM notifications;").fetchone()[0])
                with transaction(db_path) as _w:
                    _w.execute("INSERT OR IGNORE INTO settings (key, value, updated_at) VALUES ('last_pushed_notification_id', ?, ?);", (str(_mx), utc_now_iso()))
                return 0
            last_id = int(cur["value"])
            pending = rconn.execute(
                "SELECT id, account_id, audience, ntype, title, body, sentiment FROM notifications WHERE id > ? ORDER BY id ASC LIMIT 20;",
                (last_id,),
            ).fetchall()
            if not pending:
                return 0
            max_id = last_id
            for r in pending:
                max_id = max(max_id, int(r["id"]))
                res = send_push_to_audience(
                    rconn, audience=str(r["audience"]), ntype=str(r["ntype"]),
                    title=str(r["title"]), body=str(r["body"]),
                    sentiment=str(r["sentiment"] or "INFO"), account_id=r["account_id"],
                    pem_path=pem_path, sender_fn=sender_fn, prune_ids=prune,
                )
                dispatched += res["sent"]
        with transaction(db_path) as wconn:
            for sid in prune:
                wconn.execute("DELETE FROM push_subscriptions WHERE id = ?;", (sid,))
            wconn.execute(
                "INSERT INTO settings (key, value, updated_at) VALUES ('last_pushed_notification_id', ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at;",
                (str(max_id), utc_now_iso()),
            )
        return dispatched
    finally:
        _DETACHED_DISPATCH_LOCK.release()
