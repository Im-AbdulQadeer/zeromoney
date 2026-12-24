"""Security tests for Step 15 Owner-only secret HTML pages and Viewer concealment."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

import app.main as main_mod
from app.core.auth import hash_password, login_limiter
from app.core.config import reset_settings_cache
from app.core.database import init_db, transaction, utc_now_iso
from app.core.seed import seed_defaults

OWNER_EMAIL = "op-owner@test.local"
OWNER_PASS = "OwnerPages!2026"
VIEWER_EMAIL = "op-viewer@test.local"
VIEWER_PASS = "ViewerPages!2026"
SLUG = "owner-pages-slug-441"


def _setup(monkeypatch, tmp_path: Path) -> None:
    login_limiter.reset()
    db_file = tmp_path / "op.db"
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


def test_owner_pages_concealed_from_visitors_and_viewers(monkeypatch, tmp_path: Path) -> None:
    _setup(monkeypatch, tmp_path)
    anon = TestClient(main_mod.app)
    viewer = TestClient(main_mod.app)
    owner = TestClient(main_mod.app)

    secret_pages = ("/owner/knowledge", "/owner/research", "/owner/shadow", "/owner/company")
    for p in secret_pages:
        assert anon.get(p).status_code == 404

    assert viewer.post("/api/auth/login", json={"email": VIEWER_EMAIL, "password": VIEWER_PASS}).status_code == 200
    for p in secret_pages:
        assert viewer.get(p).status_code == 404

    # Viewer HTML on shared pages must NOT contain Owner inspector markup
    assert "Owner Trade Inspector" not in viewer.get("/trades").text
    assert "Time Machine Breakdown" not in viewer.get("/coin/BTCUSDT").text

    # Owner gets 200 on every secret page + Owner inspector blocks
    assert owner.post(f"/ctrl-{SLUG}/api/login", json={"email": OWNER_EMAIL, "password": OWNER_PASS}).status_code == 200
    for p in secret_pages:
        assert owner.get(p).status_code == 200, f"{p} failed for Owner"
    assert "Owner Trade Inspector" in owner.get("/trades").text
    assert "Time Machine Breakdown" in owner.get("/coin/BTCUSDT").text
    reset_settings_cache()
