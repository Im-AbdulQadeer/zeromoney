"""Comprehensive tests for auth, scrypt hashing, 1-device Viewer lock, hidden Owner gate, and audit logs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

import app.main as main_mod
from app.api.auth import router as auth_router
from app.core.auth import (
    SESSION_COOKIE_NAME,
    AuthenticatedUser,
    hash_password,
    login_limiter,
    parse_device_label,
    require_owner,
    verify_password,
)
from app.core.config import Settings, reset_settings_cache
from app.core.database import get_connection, init_db, transaction, utc_now_iso
from app.core.seed import seed_defaults

ADMIN_SLUG = "hidden-owner-gate-9921"
OWNER_EMAIL = "owner@zeromoney.test"
OWNER_PASS = "OwnerStrong!2026"
VIEWER_EMAIL = "viewer@zeromoney.test"
VIEWER_PASS = "ViewerStrong!2026"


@pytest.fixture(autouse=True)
def _reset_auth_state() -> None:
    """Ensure brute-force limiter and cached settings never leak across tests."""
    login_limiter.reset()
    reset_settings_cache()
    yield
    login_limiter.reset()
    reset_settings_cache()


def _setup_env_and_db(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    db_file = tmp_path / "auth.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("ENABLE_LIVE_FEEDS", "0")
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("ADMIN_SLUG", ADMIN_SLUG)
    monkeypatch.setenv("OWNER_EMAIL", OWNER_EMAIL)
    monkeypatch.setenv("OWNER_PASSWORD", OWNER_PASS)
    reset_settings_cache()

    init_db(db_file)
    seed_defaults(db_file)
    with transaction(db_file) as conn:
        conn.execute(
            """
            INSERT INTO users (email, password_hash, role, is_active, created_at)
            VALUES (?, ?, 'VIEWER', 1, ?)
            """,
            (VIEWER_EMAIL, hash_password(VIEWER_PASS), utc_now_iso()),
        )
    return db_file


def test_scrypt_hash_verify_and_device_labels() -> None:
    """scrypt roundtrip succeeds, wrong/malformed hashes fail, and device labels parse cleanly."""
    digest1 = hash_password("CorrectHorseBattery!1")
    digest2 = hash_password("CorrectHorseBattery!1")

    assert digest1.startswith("scrypt$")
    assert len(digest1.split("$")) == 3
    assert digest1 != digest2
    assert verify_password("CorrectHorseBattery!1", digest1) is True
    assert verify_password("WrongPassword", digest1) is False
    assert verify_password("", digest1) is False
    assert verify_password("CorrectHorseBattery!1", "scrypt$nothex$nothex") is False
    assert verify_password("CorrectHorseBattery!1", "sha256$aa$bb") is False

    assert (
        parse_device_label(
            "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 Chrome/131.0 Mobile Safari/537.36"
        )
        == "Chrome · Android"
    )
    assert (
        parse_device_label(
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36 Edg/131.0"
        )
        == "Edge · Windows"
    )
    assert (
        parse_device_label(
            "Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 Version/18.1 Mobile Safari/604.1"
        )
        == "Safari · iPhone"
    )
    assert parse_device_label("") == "Unknown Device"


def test_owner_seed_blank_env_creates_no_default_password(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """When OWNER_EMAIL/OWNER_PASSWORD are blank, seed_defaults warns and creates no Owner."""
    db_file = tmp_path / "no_owner.db"
    init_db(db_file)

    with caplog.at_level("WARNING"):
        counts = seed_defaults(db_file, settings=Settings(db_path=str(db_file)))

    assert counts == {"accounts": 2, "settings": 1, "strategies": 3, "owners": 0}
    with get_connection(db_file) as conn:
        assert conn.execute("SELECT COUNT(*) FROM users;").fetchone()[0] == 0
    assert any("OWNER_EMAIL/OWNER_PASSWORD" in rec.message for rec in caplog.records)


def test_viewer_one_device_lock_and_cookie_flags(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Second Viewer login immediately invalidates session #1; cookie sets HttpOnly/SameSite/Secure."""
    db_file = _setup_env_and_db(monkeypatch, tmp_path)

    client_1 = TestClient(main_mod.app)
    client_2 = TestClient(main_mod.app)

    r1 = client_1.post(
        "/api/auth/login",
        json={"email": VIEWER_EMAIL.upper(), "password": VIEWER_PASS},
        headers={
            "X-Forwarded-For": "198.51.100.10",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0) Chrome/131.0 Safari/537.36",
        },
    )
    assert r1.status_code == 200
    assert r1.json() == {
        "email": VIEWER_EMAIL,
        "role": "VIEWER",
        "device_label": "Chrome · Windows",
    }
    set_cookie_1 = r1.headers.get("set-cookie", "").lower()
    assert "httponly" in set_cookie_1
    assert "samesite=lax" in set_cookie_1
    assert "secure" not in set_cookie_1
    tok1 = r1.cookies.get(SESSION_COOKIE_NAME)
    assert tok1

    me1_before = client_1.get("/api/auth/me")
    assert me1_before.status_code == 200
    assert set(me1_before.json().keys()) == {"email", "role", "device_label"}

    # Second login on another device over HTTPS proxy header -> must kick session #1!
    r2 = client_2.post(
        "/api/auth/login",
        json={"email": VIEWER_EMAIL, "password": VIEWER_PASS},
        headers={
            "X-Forwarded-For": "198.51.100.11",
            "X-Forwarded-Proto": "https",
            "User-Agent": "Mozilla/5.0 (Linux; Android 14) Chrome/131.0 Mobile Safari/537.36",
        },
    )
    assert r2.status_code == 200
    assert r2.json()["device_label"] == "Chrome · Android"
    assert "secure" in r2.headers.get("set-cookie", "").lower()

    # Session #1 must now be rejected with 401 immediately
    assert client_1.get("/api/auth/me").status_code == 401

    tok2 = r2.cookies.get(SESSION_COOKIE_NAME)
    assert tok2 and tok2 != tok1
    cookie_hdr = {"Cookie": f"{SESSION_COOKIE_NAME}={tok2}"}
    assert client_2.get("/api/auth/me", headers=cookie_hdr).status_code == 200

    # Logout revokes session #2
    assert client_2.post("/api/auth/logout", headers=cookie_hdr).status_code == 200
    assert client_2.get("/api/auth/me", headers=cookie_hdr).status_code == 401

    with get_connection(db_file) as conn:
        active_cnt = conn.execute("SELECT COUNT(*) FROM sessions WHERE is_active = 1;").fetchone()[0]
        hashes = [row["token_hash"] for row in conn.execute("SELECT token_hash FROM sessions;").fetchall()]
    assert active_cnt == 0
    assert tok1 not in hashes and tok2 not in hashes


def test_disabled_viewer_rejected_immediately(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Disabling a Viewer revokes access immediately even while session row is active."""
    db_file = _setup_env_and_db(monkeypatch, tmp_path)
    client = TestClient(main_mod.app)

    assert client.post("/api/auth/login", json={"email": VIEWER_EMAIL, "password": VIEWER_PASS}).status_code == 200
    assert client.get("/api/auth/me").status_code == 200

    with transaction(db_file) as conn:
        conn.execute("UPDATE users SET is_active = 0 WHERE email = ?;", (VIEWER_EMAIL,))

    assert client.get("/api/auth/me").status_code == 401


def test_bruteforce_lockout_after_five_failures(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Five failed login attempts from an IP lock out that IP for 15 minutes (HTTP 429)."""
    _setup_env_and_db(monkeypatch, tmp_path)
    client = TestClient(main_mod.app)
    attacker_headers = {"X-Forwarded-For": "203.0.113.77"}

    for attempt in range(4):
        resp = client.post(
            "/api/auth/login",
            json={"email": VIEWER_EMAIL, "password": f"wrong-{attempt}"},
            headers=attacker_headers,
        )
        assert resp.status_code == 401

    fifth = client.post(
        "/api/auth/login",
        json={"email": VIEWER_EMAIL, "password": "wrong-final"},
        headers=attacker_headers,
    )
    assert fifth.status_code == 429
    assert int(fifth.headers["Retry-After"]) > 0

    blocked = client.post(
        "/api/auth/login",
        json={"email": VIEWER_EMAIL, "password": VIEWER_PASS},
        headers=attacker_headers,
    )
    assert blocked.status_code == 429

    # Different IP is unaffected
    other = client.post(
        "/api/auth/login",
        json={"email": VIEWER_EMAIL, "password": VIEWER_PASS},
        headers={"X-Forwarded-For": "203.0.113.88"},
    )
    assert other.status_code == 200


def test_role_isolation_hidden_routes_and_audit_redaction(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Role gates isolate Viewer/Owner, conceal admin routes (404), and never leak secrets in audit logs."""
    db_file = _setup_env_and_db(monkeypatch, tmp_path)

    probe_app = FastAPI()
    probe_app.include_router(auth_router)

    @probe_app.get("/_test/owner-only")
    def _owner_only(user: AuthenticatedUser = Depends(require_owner)) -> dict[str, str]:
        return {"ok": user.role}

    viewer_client = TestClient(probe_app)
    owner_client = TestClient(probe_app)

    assert viewer_client.get("/_test/owner-only").status_code == 401

    for probe in ("/admin", "/admin/login", "/api/admin"):
        assert viewer_client.get(probe).status_code == 404
        assert viewer_client.post(probe).status_code == 404

    assert viewer_client.post(
        "/ctrl-wrong-slug-0000/api/login",
        json={"email": OWNER_EMAIL, "password": OWNER_PASS},
    ).status_code == 404
    assert viewer_client.get(f"/ctrl-{ADMIN_SLUG}/api/login").status_code == 404

    assert viewer_client.post(
        "/api/auth/login",
        json={"email": OWNER_EMAIL, "password": OWNER_PASS},
        headers={"X-Forwarded-For": "198.51.100.20"},
    ).status_code == 401

    assert viewer_client.post(
        f"/ctrl-{ADMIN_SLUG}/api/login",
        json={"email": VIEWER_EMAIL, "password": VIEWER_PASS},
        headers={"X-Forwarded-For": "198.51.100.21"},
    ).status_code == 401

    viewer_login = viewer_client.post(
        "/api/auth/login",
        json={"email": VIEWER_EMAIL, "password": VIEWER_PASS},
        headers={"X-Forwarded-For": "198.51.100.22"},
    )
    assert viewer_login.status_code == 200
    assert viewer_client.get("/_test/owner-only").status_code == 404
    viewer_tok = viewer_login.cookies.get(SESSION_COOKIE_NAME)

    owner_login = owner_client.post(
        f"/ctrl-{ADMIN_SLUG}/api/login",
        json={"email": OWNER_EMAIL, "password": OWNER_PASS},
        headers={"X-Forwarded-For": "198.51.100.23"},
    )
    assert owner_login.status_code == 200
    owner_resp = owner_client.get("/_test/owner-only")
    assert owner_resp.status_code == 200
    assert owner_resp.json() == {"ok": "OWNER"}
    owner_tok = owner_login.cookies.get(SESSION_COOKIE_NAME)

    for bad_slug in ("", "short12"):
        monkeypatch.setenv("ADMIN_SLUG", bad_slug)
        reset_settings_cache()
        assert owner_client.post(
            f"/ctrl-{bad_slug or 'anything123'}/api/login",
            json={"email": OWNER_EMAIL, "password": OWNER_PASS},
        ).status_code == 404

    with get_connection(db_file) as conn:
        audit_blob = json.dumps([dict(r) for r in conn.execute("SELECT * FROM audit_logs;").fetchall()])
        pw_hashes = [r["password_hash"] for r in conn.execute("SELECT password_hash FROM users;").fetchall()]
        tok_hashes = [r["token_hash"] for r in conn.execute("SELECT token_hash FROM sessions;").fetchall()]

    for secret in (OWNER_PASS, VIEWER_PASS, viewer_tok or "", owner_tok or "", *pw_hashes, *tok_hashes):
        if secret:
            assert secret not in audit_blob
