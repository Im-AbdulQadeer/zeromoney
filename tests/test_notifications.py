"""Offline tests for Step 12 Web Push (VAPID), audience isolation, and PWA assets."""

from __future__ import annotations

import base64
import stat
from pathlib import Path

from fastapi.testclient import TestClient

import app.main as main_mod
from app.core.auth import hash_password, login_limiter
from app.core.config import reset_settings_cache
from app.core.database import get_connection, init_db, transaction, utc_now_iso
from app.core.push import (
    dispatch_pending_notifications,
    ensure_vapid_keypair,
    get_vapid_public_key_b64url,
    send_push_to_audience,
)
from app.core.seed import seed_defaults

OWNER_EMAIL = "push-owner@test.local"
OWNER_PASS = "OwnerPush!2026"
VIEWER_EMAIL = "push-viewer@test.local"
VIEWER_PASS = "ViewerPush!2026"
SLUG = "push-hidden-slug-123"


def _setup(monkeypatch, tmp_path: Path) -> Path:
    login_limiter.reset()
    db_file = tmp_path / "notif.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("ENABLE_LIVE_FEEDS", "0")
    monkeypatch.setenv("ADMIN_SLUG", SLUG)
    monkeypatch.setenv("OWNER_EMAIL", OWNER_EMAIL)
    monkeypatch.setenv("OWNER_PASSWORD", OWNER_PASS)
    reset_settings_cache()
    init_db(db_file)
    seed_defaults(db_file)
    with transaction(db_file) as conn:
        conn.execute(
            "INSERT INTO users (email, password_hash, role, is_active, created_at) VALUES (?, ?, 'VIEWER', 1, ?);",
            (VIEWER_EMAIL, hash_password(VIEWER_PASS), utc_now_iso()),
        )
    return db_file


def test_vapid_key_generation_and_format(tmp_path: Path) -> None:
    pem = tmp_path / "vapid.pem"
    ensure_vapid_keypair(pem)
    assert pem.is_file()
    pub = get_vapid_public_key_b64url(pem)
    padded = pub + "=" * (-len(pub) % 4)
    raw = base64.urlsafe_b64decode(padded)
    assert len(raw) == 65 and raw[0] == 0x04
    # Re-calling preserves existing key
    assert get_vapid_public_key_b64url(pem) == pub


def test_audience_isolation_and_gone_cleanup(monkeypatch, tmp_path: Path) -> None:
    db_file = _setup(monkeypatch, tmp_path)
    pem = tmp_path / "vapid.pem"
    sent_to: list[tuple[str, str]] = []

    def fake_send(sub_info, payload_str, _pem, _sub):
        ep = sub_info["endpoint"]
        if "dead" in ep:
            return 410
        sent_to.append((ep, payload_str))
        return 201

    with transaction(db_file) as conn:
        oid = conn.execute("SELECT id FROM users WHERE role='OWNER';").fetchone()[0]
        vid = conn.execute("SELECT id FROM users WHERE role='VIEWER';").fetchone()[0]
        now = utc_now_iso()
        conn.executemany(
            "INSERT INTO push_subscriptions (user_id, endpoint, p256dh, auth, created_at) VALUES (?, ?, 'p256dh_key_1234567890', 'auth_123456', ?);",
            [
                (oid, "https://push.example/owner", now),
                (vid, "https://push.example/viewer", now),
                (vid, "https://push.example/dead", now),
            ],
        )
        # Owner-only alert MUST go to owner ONLY!
        res_owner = send_push_to_audience(
            conn, audience="OWNER", title="Shadow Promo", body="Internal", pem_path=pem, sender_fn=fake_send
        )
        assert res_owner == {"sent": 1, "pruned": 0, "failed": 0}
        assert [s[0] for s in sent_to] == ["https://push.example/owner"]

        sent_to.clear()
        # ALL alert reaches owner + viewer, and prunes dead 410 endpoint
        conn.execute(
            "INSERT INTO notifications (account_id, audience, ntype, title, body, sentiment, is_read, created_at) VALUES ('A', 'ALL', 'trade_closed', 'Closed SOL', '+12 USDT', 'PROFIT', 0, ?);",
            (now,),
        )
        cnt = dispatch_pending_notifications(conn, pem_path=pem, sender_fn=fake_send)
        assert cnt == 2
        assert sorted(s[0] for s in sent_to) == ["https://push.example/owner", "https://push.example/viewer"]

        # Calling again does NOT double-send
        assert dispatch_pending_notifications(conn, pem_path=pem, sender_fn=fake_send) == 0

    with get_connection(db_file) as conn:
        eps = {r["endpoint"] for r in conn.execute("SELECT endpoint FROM push_subscriptions;").fetchall()}
        assert "https://push.example/dead" not in eps


def test_notifications_api_isolation_and_pwa_assets(monkeypatch, tmp_path: Path) -> None:
    db_file = _setup(monkeypatch, tmp_path)
    with transaction(db_file) as conn:
        now = utc_now_iso()
        conn.executemany(
            "INSERT INTO notifications (account_id, audience, ntype, title, body, sentiment, is_read, created_at) VALUES (?, ?, ?, ?, ?, ?, 0, ?);",
            [
                ("A", "ALL", "trade_closed", "A Win", "+10", "PROFIT", now),
                ("B", "ALL", "signal", "B Strong", "SOLUSDT", "INFO", now),
                (None, "OWNER", "issue_alert", "Secret Issue", "Owner only", "LOSS", now),
            ],
        )

    viewer = TestClient(main_mod.app)
    owner = TestClient(main_mod.app)

    assert viewer.get("/manifest.json").status_code == 200
    sw = viewer.get("/sw.js")
    assert sw.status_code == 200 and sw.headers.get("service-worker-allowed") == "/"
    assert viewer.get("/api/notifications").status_code == 401

    assert viewer.post("/api/auth/login", json={"email": VIEWER_EMAIL, "password": VIEWER_PASS}).status_code == 200
    v_pub = viewer.get("/api/push/public-key")
    assert v_pub.status_code == 200 and len(v_pub.json()["public_key"]) > 40

    v_list = viewer.get("/api/notifications").json()
    assert v_list["unread_count"] == 2
    assert all(n["audience"] == "ALL" for n in v_list["notifications"])
    assert "Secret Issue" not in str(v_list)

    # Filter B only
    vb = viewer.get("/api/notifications?account_id=B").json()
    assert vb["unread_count"] == 1 and vb["notifications"][0]["account_id"] == "B"

    # Viewer mark-read-all does NOT mark OWNER alert read
    assert viewer.post("/api/notifications/read-all").json()["marked_read"] == 2

    assert owner.post(f"/ctrl-{SLUG}/api/login", json={"email": OWNER_EMAIL, "password": OWNER_PASS}).status_code == 200
    o_list = owner.get("/api/notifications?unread_only=true").json()
    assert o_list["unread_count"] == 1
    assert o_list["notifications"][0]["title"] == "Secret Issue"
    reset_settings_cache()
