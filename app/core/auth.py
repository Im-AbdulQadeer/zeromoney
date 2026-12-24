"""Lightweight authentication, session locking, rate limiting, and audit helpers.

Stdlib only — zero extra pip packages, capped memory for 1 GB RAM deployments.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import secrets
import sqlite3
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import Depends, HTTPException, Request, Response

from app.core.config import Settings, get_settings
from app.core.database import get_connection, transaction, utc_now_iso

SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_SALT_LEN = 16
SCRYPT_DKLEN = 32
SCRYPT_MAXMEM = 32 * 1024 * 1024

# Serialize scrypt calls so concurrent logins never spike RAM on a 1 GB VM.
_SCRYPT_SEMAPHORE = threading.BoundedSemaphore(1)

SESSION_COOKIE_NAME = "zm_session"
SESSION_MAX_AGE_SECONDS = 7 * 24 * 3600  # 7 days
SESSION_TOUCH_INTERVAL_SECONDS = 60

RATE_LIMIT_MAX_IPS = 1000
RATE_LIMIT_MAX_FAILURES = 5
RATE_LIMIT_LOCKOUT_SECONDS = 15 * 60  # 15 minutes

ADMIN_SLUG_MIN_LEN = 8

_SENSITIVE_KEY_MARKERS = (
    "password",
    "passwd",
    "secret",
    "token",
    "authorization",
    "cookie",
    "hash",
    "api_key",
    "apikey",
    "admin_slug",
    "vapid_private",
)


@dataclass(frozen=True, slots=True)
class AuthenticatedUser:
    """Public-safe authenticated principal attached to requests."""

    id: int
    email: str
    role: str
    session_id: int
    device_label: str


def normalize_email(email: str) -> str:
    """Normalize an email address for consistent unique storage and lookup."""
    return email.strip().lower()


def hash_password(password: str) -> str:
    """Hash a password with scrypt and a random 16-byte salt."""
    if not isinstance(password, str) or not password:
        raise ValueError("Password must be a non-empty string.")
    salt = secrets.token_bytes(SCRYPT_SALT_LEN)
    with _SCRYPT_SEMAPHORE:
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=SCRYPT_N,
            r=SCRYPT_R,
            p=SCRYPT_P,
            maxmem=SCRYPT_MAXMEM,
            dklen=SCRYPT_DKLEN,
        )
    return f"scrypt${salt.hex()}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored scrypt$<salt>$<hash> digest in constant time."""
    if not isinstance(password, str) or not password:
        return False
    if not isinstance(stored_hash, str):
        return False
    parts = stored_hash.split("$")
    if len(parts) != 3 or parts[0] != "scrypt":
        return False
    try:
        salt = bytes.fromhex(parts[1])
        expected = bytes.fromhex(parts[2])
    except ValueError:
        return False
    if len(salt) != SCRYPT_SALT_LEN or len(expected) != SCRYPT_DKLEN:
        return False
    with _SCRYPT_SEMAPHORE:
        computed = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=SCRYPT_N,
            r=SCRYPT_R,
            p=SCRYPT_P,
            maxmem=SCRYPT_MAXMEM,
            dklen=SCRYPT_DKLEN,
        )
    return hmac.compare_digest(computed, expected)


@lru_cache(maxsize=1)
def _dummy_password_hash() -> str:
    """Lazily compute a random dummy hash to equalize missing-user login timing."""
    return hash_password(secrets.token_urlsafe(24))


def verify_dummy_password(password: str) -> None:
    """Burn equivalent scrypt CPU when an email is not found."""
    verify_password(password, _dummy_password_hash())


def generate_session_token() -> str:
    """Generate a high-entropy opaque session token."""
    return secrets.token_urlsafe(32)


def hash_token(raw_token: str) -> str:
    """Return the SHA-256 hex digest stored in sessions.token_hash."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def parse_device_label(user_agent: str | None) -> str:
    """Convert a raw User-Agent header into a short readable device label."""
    if not user_agent or not user_agent.strip():
        return "Unknown Device"
    ua = user_agent
    ua_lower = ua.lower()

    if "Edg/" in ua or "EdgA/" in ua or "EdgiOS/" in ua:
        browser = "Edge"
    elif "OPR/" in ua or "Opera" in ua:
        browser = "Opera"
    elif "SamsungBrowser/" in ua:
        browser = "Samsung Internet"
    elif "Firefox/" in ua or "FxiOS/" in ua:
        browser = "Firefox"
    elif "CriOS/" in ua or "Chrome/" in ua:
        browser = "Chrome"
    elif "Safari/" in ua:
        browser = "Safari"
    elif "curl/" in ua_lower:
        browser = "curl"
    elif "python-httpx" in ua_lower or "python-requests" in ua_lower or "testclient" in ua_lower:
        browser = "HTTP Client"
    else:
        browser = "Browser"

    if "iPhone" in ua:
        os_name = "iPhone"
    elif "iPad" in ua:
        os_name = "iPad"
    elif "Android" in ua:
        os_name = "Android"
    elif "Windows" in ua:
        os_name = "Windows"
    elif "CrOS" in ua:
        os_name = "ChromeOS"
    elif "Macintosh" in ua or "Mac OS X" in ua:
        os_name = "macOS"
    elif "Linux" in ua:
        os_name = "Linux"
    else:
        os_name = "CLI" if browser == "curl" else "Unknown"

    return f"{browser} \u00b7 {os_name}"


def _valid_ip(candidate: str) -> str | None:
    """Validate and normalize an IPv4/IPv6 string."""
    try:
        return str(ipaddress.ip_address(candidate.strip()))
    except ValueError:
        return None


def _is_trusted_proxy_peer(peer: str) -> bool:
    """Only trust forwarding headers when coming from local Caddy or TestClient."""
    if peer in {"127.0.0.1", "::1", "testclient"}:
        return True
    try:
        return ipaddress.ip_address(peer).is_loopback
    except ValueError:
        return False


def get_client_ip(request: Request) -> str:
    """Safely extract client IP from Caddy headers with loopback trust verification."""
    peer = request.client.host if request.client and request.client.host else ""
    if _is_trusted_proxy_peer(peer):
        xff = request.headers.get("x-forwarded-for", "")
        if xff:
            parts = [part.strip() for part in xff.split(",") if part.strip()]
            # Rightmost valid IP is the one appended by the local Caddy proxy.
            for part in reversed(parts):
                parsed = _valid_ip(part)
                if parsed is not None:
                    return parsed
        x_real = request.headers.get("x-real-ip", "")
        if x_real:
            parsed = _valid_ip(x_real)
            if parsed is not None:
                return parsed
    return peer[:64] if peer else "unknown"


@dataclass(slots=True)
class _RateEntry:
    failures: int
    first_failure_at: float
    locked_until: float


class LoginRateLimiter:
    """Bounded LRU in-memory brute-force limiter (safe for 1 GB RAM)."""

    def __init__(
        self,
        *,
        max_ips: int = RATE_LIMIT_MAX_IPS,
        max_failures: int = RATE_LIMIT_MAX_FAILURES,
        lockout_seconds: int = RATE_LIMIT_LOCKOUT_SECONDS,
    ) -> None:
        self._max_ips = max_ips
        self._max_failures = max_failures
        self._lockout_seconds = lockout_seconds
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, _RateEntry] = OrderedDict()

    def _prune_expired(self, now: float) -> None:
        expired_keys = [
            ip
            for ip, entry in self._entries.items()
            if (entry.locked_until > 0.0 and now >= entry.locked_until)
            or (entry.locked_until == 0.0 and now - entry.first_failure_at >= self._lockout_seconds)
        ]
        for key in expired_keys:
            self._entries.pop(key, None)

    def _evict_if_full(self, now: float) -> None:
        if len(self._entries) < self._max_ips:
            return
        self._prune_expired(now)
        if len(self._entries) < self._max_ips:
            return
        # Prefer evicting oldest unlocked entry so active lockouts stay enforced.
        for ip, entry in self._entries.items():
            if entry.locked_until <= now:
                self._entries.pop(ip, None)
                return
        self._entries.popitem(last=False)

    def is_locked(self, ip: str) -> tuple[bool, int]:
        """Return (is_locked, retry_after_seconds) for an IP address."""
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(ip)
            if entry is None:
                return False, 0
            if entry.locked_until > now:
                self._entries.move_to_end(ip)
                remaining = max(1, int(entry.locked_until - now + 0.999))
                return True, remaining
            if entry.locked_until > 0.0 or (now - entry.first_failure_at >= self._lockout_seconds):
                self._entries.pop(ip, None)
            return False, 0

    def record_failure(self, ip: str) -> tuple[bool, int]:
        """Record a failed login; return (is_locked, retry_after_seconds)."""
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(ip)
            if entry is not None:
                if entry.locked_until > now:
                    self._entries.move_to_end(ip)
                    return True, max(1, int(entry.locked_until - now + 0.999))
                if entry.locked_until > 0.0 or (now - entry.first_failure_at >= self._lockout_seconds):
                    entry = None

            if entry is None:
                self._evict_if_full(now)
                entry = _RateEntry(failures=1, first_failure_at=now, locked_until=0.0)
                self._entries[ip] = entry
            else:
                entry.failures += 1
                self._entries.move_to_end(ip)

            if entry.failures >= self._max_failures:
                entry.locked_until = now + self._lockout_seconds
                return True, self._lockout_seconds
            return False, 0

    def clear(self, ip: str) -> None:
        """Clear failure tracking for an IP after successful authentication."""
        with self._lock:
            self._entries.pop(ip, None)

    def reset(self) -> None:
        """Remove all rate-limit entries (used in tests)."""
        with self._lock:
            self._entries.clear()

    def tracked_count(self) -> int:
        """Return number of currently tracked IPs."""
        with self._lock:
            return len(self._entries)


login_limiter = LoginRateLimiter()


def _sanitize_audit_value(value: Any) -> Any:
    """Recursively redact sensitive keys from audit log metadata."""
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            lower = key_str.lower()
            if any(marker in lower for marker in _SENSITIVE_KEY_MARKERS):
                cleaned[key_str] = "[REDACTED]"
            else:
                cleaned[key_str] = _sanitize_audit_value(v)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [_sanitize_audit_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)[:200]


def log_audit(
    conn: sqlite3.Connection,
    user_id: int | None,
    action: str,
    target: str | None,
    ip_address: str | None,
    details: dict[str, Any] | None = None,
) -> None:
    """Write a redacted audit log entry inside an existing SQLite transaction."""
    safe_details = _sanitize_audit_value(details) if isinstance(details, dict) else {}
    details_json = json.dumps(safe_details, separators=(",", ":"), sort_keys=True)[:2000]
    conn.execute(
        """
        INSERT INTO audit_logs (user_id, action, target, ip_address, details_json, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            user_id,
            action[:80],
            target[:120] if target else None,
            ip_address[:64] if ip_address else None,
            details_json,
            utc_now_iso(),
        ),
    )


def write_audit(
    db_path: str | Path | None,
    user_id: int | None,
    action: str,
    target: str | None,
    ip_address: str | None,
    details: dict[str, Any] | None = None,
) -> None:
    """Write a single redacted audit log entry in its own atomic transaction."""
    with transaction(db_path) as conn:
        log_audit(conn, user_id, action, target, ip_address, details)


def is_valid_admin_slug(provided_slug: str, settings: Settings | None = None) -> bool:
    """Constant-time check for the hidden admin slug (minimum 8 chars)."""
    cfg = settings if settings is not None else get_settings()
    configured = cfg.admin_slug
    if not configured or len(configured) < ADMIN_SLUG_MIN_LEN:
        return False
    return hmac.compare_digest(
        provided_slug.encode("utf-8"),
        configured.encode("utf-8"),
    )


def is_secure_request(request: Request, settings: Settings | None = None) -> bool:
    """Return True when cookies should set the Secure attribute."""
    cfg = settings if settings is not None else get_settings()
    forwarded_proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    if forwarded_proto == "https" or request.url.scheme == "https":
        return True
    return cfg.is_production


def set_session_cookie(
    response: Response,
    raw_token: str,
    request: Request,
    *,
    settings: Settings | None = None,
) -> None:
    """Attach the HttpOnly SameSite=Lax session cookie to a response."""
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=raw_token,
        max_age=SESSION_MAX_AGE_SECONDS,
        path="/",
        httponly=True,
        samesite="lax",
        secure=is_secure_request(request, settings=settings),
    )


def clear_session_cookie(
    response: Response,
    request: Request,
    *,
    settings: Settings | None = None,
) -> None:
    """Clear the session cookie from the client."""
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/",
        httponly=True,
        samesite="lax",
        secure=is_secure_request(request, settings=settings),
    )


def create_session(
    conn: sqlite3.Connection,
    *,
    user_id: int,
    role: str,
    ip_address: str,
    user_agent: str | None,
) -> tuple[str, int, str, int]:
    """Create a session row inside an open transaction.

    Enforces strict 1-device lock for VIEWER accounts by deactivating all prior
    active sessions for that user_id before inserting the new session.

    Returns (raw_token, session_id, device_label, deactivated_count).
    """
    deactivated = 0
    if role == "VIEWER":
        cur = conn.execute(
            "UPDATE sessions SET is_active = 0 WHERE user_id = ? AND is_active = 1;",
            (user_id,),
        )
        deactivated = max(cur.rowcount, 0)

    raw_token = generate_session_token()
    token_digest = hash_token(raw_token)
    device_label = parse_device_label(user_agent)
    now = utc_now_iso()
    ua_stored = (user_agent or "")[:256]

    cur = conn.execute(
        """
        INSERT INTO sessions (
            user_id, token_hash, ip_address, user_agent, device_label,
            is_active, created_at, last_seen
        ) VALUES (?, ?, ?, ?, ?, 1, ?, ?)
        """,
        (user_id, token_digest, ip_address[:64], ua_stored, device_label, now, now),
    )
    session_id = int(cur.lastrowid or 0)
    return raw_token, session_id, device_label, deactivated


def is_user_expired(expires_at: str | None) -> bool:
    if not expires_at:
        return False
    try:
        dt = datetime.fromisoformat(str(expires_at))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return datetime.now(timezone.utc) >= dt
    except ValueError:
        return True


def _is_expired(iso_timestamp: str, max_age_seconds: int) -> bool:
    """Return True if an ISO timestamp is older than max_age_seconds."""
    try:
        ts = datetime.fromisoformat(iso_timestamp)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        age = (datetime.now(timezone.utc) - ts).total_seconds()
        return age > max_age_seconds
    except ValueError:
        return True


def _seconds_since(iso_timestamp: str) -> float:
    """Return elapsed seconds since an ISO timestamp (inf on parse failure)."""
    try:
        ts = datetime.fromisoformat(iso_timestamp)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return max(0.0, (datetime.now(timezone.utc) - ts).total_seconds())
    except ValueError:
        return float("inf")


def get_optional_user(request: Request) -> AuthenticatedUser | None:
    """Resolve the current authenticated user from the session cookie, or None."""
    raw_token = request.cookies.get(SESSION_COOKIE_NAME)
    if not raw_token or len(raw_token) > 256:
        return None

    token_digest = hash_token(raw_token)
    db_file = get_settings().db_file
    if not db_file.is_file():
        return None

    with get_connection(db_file, ensure_wal=False) as conn:
        row = conn.execute(
            """
            SELECT s.id AS session_id,
                   s.device_label,
                   s.is_active AS session_active,
                   s.created_at AS session_created_at,
                   s.last_seen AS session_last_seen,
                   u.id AS user_id,
                   u.email,
                   u.role,
                   u.is_active AS user_active,
                   u.expires_at AS user_expires_at
            FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = ?
            LIMIT 1
            """,
            (token_digest,),
        ).fetchone()

    if row is None:
        return None
    if row["session_active"] != 1 or row["user_active"] != 1:
        return None
    if is_user_expired(row["user_expires_at"]):
        with transaction(db_file) as conn:
            conn.execute("UPDATE sessions SET is_active = 0 WHERE user_id = ? AND is_active = 1;", (row["user_id"],))
        return None
    if _is_expired(str(row["session_created_at"]), SESSION_MAX_AGE_SECONDS):
        with transaction(db_file) as conn:
            conn.execute(
                "UPDATE sessions SET is_active = 0 WHERE id = ? AND is_active = 1;",
                (row["session_id"],),
            )
        return None

    if _seconds_since(str(row["session_last_seen"])) >= SESSION_TOUCH_INTERVAL_SECONDS:
        with transaction(db_file) as conn:
            conn.execute(
                "UPDATE sessions SET last_seen = ? WHERE id = ? AND is_active = 1;",
                (utc_now_iso(), row["session_id"]),
            )

    return AuthenticatedUser(
        id=int(row["user_id"]),
        email=str(row["email"]),
        role=str(row["role"]),
        session_id=int(row["session_id"]),
        device_label=str(row["device_label"] or "Unknown Device"),
    )


def require_auth(user: AuthenticatedUser | None = Depends(get_optional_user)) -> AuthenticatedUser:
    """Require any active authenticated session (401 if unauthenticated/inactive)."""
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required.")
    return user


def require_owner(user: AuthenticatedUser | None = Depends(get_optional_user)) -> AuthenticatedUser:
    """Require OWNER role (401 if unauthenticated, 404 for Viewers to conceal routes)."""
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required.")
    if user.role != "OWNER":
        raise HTTPException(status_code=404, detail="Not found.")
    return user
