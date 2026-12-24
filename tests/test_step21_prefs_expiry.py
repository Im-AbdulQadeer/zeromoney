"""Tests for Step 21 Viewer expiry enforcement & per-event notification preferences."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

import app.main as main_mod
from app.core.auth import login_limiter
from app.core.config import reset_settings_cache
from app.core.database import get_connection, init_db, transaction, utc_now_iso
from app.core.push import send_push_to_audience
from app.core.seed import seed_defaults

OWNER_EMAIL = "s21-owner@test.local"
OWNER_PASS = "OwnerStep21!"
SLUG = "step21-admin-slug"


def _setup(monkeypatch, tmp_path: Path) -> Path:
    login_limiter.reset()
    db_file = tmp_path / "s21.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("ENABLE_LIVE_FEEDS", "0")
    monkeypatch.setenv("ADMIN_SLUG", SLUG)
    monkeypatch.setenv("OWNER_EMAIL", OWNER_EMAIL)
    monkeypatch.setenv("OWNER_PASSWORD", OWNER_PASS)
    reset_settings_cache()
    init_db(db_file)
    seed_defaults(db_file)
    return db_file


def test_viewer_expiry_blocks_login_and_existing_session(monkeypatch, tmp_path: Path) -> None:
    db_file = _setup(monkeypatch, tmp_path)
    owner = TestClient(main_mod.app)
    viewer = TestClient(main_mod.app)

    assert owner.post(f"/ctrl-{SLUG}/api/login", json={"email": OWNER_EMAIL, "password": OWNER_PASS}).status_code == 200

    past_iso = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(timespec="seconds")
    r_exp = owner.post(
        f"/ctrl-{SLUG}/api/viewers",
        json={"email": "expired@test.local", "password": "Viewer21!", "expires_at": past_iso},
    )
    assert r_exp.status_code == 200
    assert viewer.post("/api/auth/login", json={"email": "expired@test.local", "password": "Viewer21!"}).status_code == 401

    r_ok = owner.post(
        f"/ctrl-{SLUG}/api/viewers",
        json={"email": "active7d@test.local", "password": "Viewer21!", "preset_hours": 168},
    )
    assert r_ok.status_code == 200
    vid = r_ok.json()["id"]
    assert r_ok.json()["expires_at"] is not None

    assert viewer.post("/api/auth/login", json={"email": "active7d@test.local", "password": "Viewer21!"}).status_code == 200
    assert viewer.get("/api/auth/me").status_code == 200

    assert owner.patch(f"/ctrl-{SLUG}/api/viewers/{vid}", json={"expires_at": past_iso}).status_code == 200
    assert viewer.get("/api/auth/me").status_code == 401

    assert owner.patch(f"/ctrl-{SLUG}/api/viewers/{vid}", json={"expires_at": ""}).status_code == 200
    assert viewer.post("/api/auth/login", json={"email": "active7d@test.local", "password": "Viewer21!"}).status_code == 200
    reset_settings_cache()


def test_notification_preferences_filter_push_events(monkeypatch, tmp_path: Path) -> None:
    db_file = _setup(monkeypatch, tmp_path)
    owner = TestClient(main_mod.app)
    viewer = TestClient(main_mod.app)

    assert owner.post(f"/ctrl-{SLUG}/api/login", json={"email": OWNER_EMAIL, "password": OWNER_PASS}).status_code == 200
    owner.post(f"/ctrl-{SLUG}/api/viewers", json={"email": "pv@test.local", "password": "Viewer21!"})
    assert viewer.post("/api/auth/login", json={"email": "pv@test.local", "password": "Viewer21!"}).status_code == 200

    prefs = viewer.get("/api/notifications/preferences").json()["preferences"]
    assert "trade_opened" in prefs and "signal_dismissed" not in prefs

    put_r = viewer.put(
        "/api/notifications/preferences",
        json={"enabled": True, "trade_opened": True, "trade_closed": False},
    )
    assert put_r.status_code == 200
    assert put_r.json()["preferences"]["trade_closed"] is False

    sent: list[str] = []

    def fake_send(sub_info, payload_str, _pem, _sub):
        sent.append(payload_str)
        return 201

    with transaction(db_file) as conn:
        vid = conn.execute("SELECT id FROM users WHERE email='pv@test.local';").fetchone()[0]
        conn.execute(
            "INSERT INTO push_subscriptions (user_id, endpoint, p256dh, auth, created_at) VALUES (?, 'https://push.example/pv', 'p256dh_123456789012345', 'auth_123456', ?);",
            (vid, utc_now_iso()),
        )
        r1 = send_push_to_audience(conn, audience="ALL", ntype="trade_closed", title="Closed", body="B", sender_fn=fake_send)
        assert r1["sent"] == 0
        r2 = send_push_to_audience(conn, audience="ALL", ntype="trade_opened", title="Opened", body="A", sender_fn=fake_send)
        assert r2["sent"] == 1

    assert viewer.put("/api/notifications/preferences", json={"enabled": False}).status_code == 200
    with transaction(db_file) as conn:
        r3 = send_push_to_audience(conn, audience="ALL", ntype="trade_opened", title="Opened", body="A", sender_fn=fake_send)
        assert r3["sent"] == 0

    with get_connection(db_file) as conn:
        assert conn.execute("PRAGMA table_info(users);").fetchall()
    reset_settings_cache()
