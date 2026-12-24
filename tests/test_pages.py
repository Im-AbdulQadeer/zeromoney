"""Tests for Step 14 UI pages, About credit, logos, and Viewer HTML secret isolation."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

import app.main as main_mod
from app.core.auth import hash_password, login_limiter
from app.core.config import reset_settings_cache
from app.core.database import init_db, transaction, utc_now_iso
from app.core.seed import seed_defaults

OWNER_EMAIL = "ui-owner@test.local"
OWNER_PASS = "OwnerUi!2026"
VIEWER_EMAIL = "ui-viewer@test.local"
VIEWER_PASS = "ViewerUi!2026"
SLUG = "ui-hidden-slug-881"


def _setup(monkeypatch, tmp_path: Path) -> None:
    login_limiter.reset()
    db_file = tmp_path / "ui.db"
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


def test_public_about_credit_and_redirects(monkeypatch, tmp_path: Path) -> None:
    _setup(monkeypatch, tmp_path)
    client = TestClient(main_mod.app)

    # Unauthenticated protected pages redirect to /login
    assert client.get("/", follow_redirects=False).status_code == 302
    assert client.get("/login").status_code == 200
    assert client.get("/upcoming").status_code == 200

    about = client.get("/about")
    assert about.status_code == 200
    html = about.text
    assert "Abdul Qadeer" in html
    assert "Founder &amp; Developer" in html or "Founder & Developer" in html
    assert "work.abdul.qadeer@gmail.com" in html
    assert "abdulqadeer.me" in html
    assert "our team" not in html.lower()
    assert "/ctrl-" not in html

    # Static assets load cleanly
    assert client.get("/static/css/app.css").status_code == 200
    assert client.get("/static/js/app.js").status_code == 200
    reset_settings_cache()


def test_viewer_html_contains_zero_owner_links_or_secrets(monkeypatch, tmp_path: Path) -> None:
    _setup(monkeypatch, tmp_path)
    viewer = TestClient(main_mod.app)
    owner = TestClient(main_mod.app)

    assert viewer.post("/api/auth/login", json={"email": VIEWER_EMAIL, "password": VIEWER_PASS}).status_code == 200
    for path in ("/", "/trades", "/signals", "/reports", "/notifications", "/coin/BTCUSDT"):
        r = viewer.get(path)
        assert r.status_code == 200, f"{path} failed"
        text = r.text
        for forbidden in ("/owner/", "ctrl-", "Shadow Lab", "AI Company", "Knowledge Vault", "strategy_name"):
            assert forbidden not in text, f"Forbidden text {forbidden!r} leaked in {path}"

    assert owner.post(f"/ctrl-{SLUG}/api/login", json={"email": OWNER_EMAIL, "password": OWNER_PASS}).status_code == 200
    oh = owner.get("/")
    assert oh.status_code == 200
    assert "/owner/knowledge" in oh.text
    assert "/owner/company" in oh.text
    assert "/owner/shadow" in oh.text
    reset_settings_cache()
