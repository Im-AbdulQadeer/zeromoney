"""Security & functional tests for Step 16 Hidden Admin Panel, backups, and A/B reset."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

import app.main as main_mod
from app.core.auth import login_limiter
from app.core.backup import create_backup, list_backups, prune_old_backups
from app.core.config import reset_settings_cache
from app.core.database import get_connection, init_db, transaction, utc_now_iso
from app.core.seed import seed_defaults

OWNER_EMAIL = "adm-owner@test.local"
OWNER_PASS = "OwnerAdmin!2026"
SLUG = "super-hidden-9988"


def _setup(monkeypatch, tmp_path: Path) -> tuple[Path, Path]:
    login_limiter.reset()
    db_file = tmp_path / "data" / "zeromoney.db"
    bak_dir = tmp_path / "backups"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("BACKUP_DIR", str(bak_dir))
    monkeypatch.setenv("ENABLE_LIVE_FEEDS", "0")
    monkeypatch.setenv("ADMIN_SLUG", SLUG)
    monkeypatch.setenv("OWNER_EMAIL", OWNER_EMAIL)
    monkeypatch.setenv("OWNER_PASSWORD", OWNER_PASS)
    reset_settings_cache()
    init_db(db_file)
    seed_defaults(db_file)
    return db_file, bak_dir


def test_hidden_admin_viewer_crud_reset_and_backups(monkeypatch, tmp_path: Path) -> None:
    db_file, bak_dir = _setup(monkeypatch, tmp_path)
    anon = TestClient(main_mod.app)
    viewer = TestClient(main_mod.app)
    owner = TestClient(main_mod.app)

    # Probe paths return 404
    assert anon.get("/admin").status_code == 404
    assert anon.get("/ctrl-wrong-slug-000/").status_code == 404
    assert anon.get(f"/ctrl-{SLUG}/", follow_redirects=False).status_code == 302
    assert anon.get(f"/ctrl-{SLUG}/login").status_code == 200

    # Owner login
    assert owner.post(f"/ctrl-{SLUG}/api/login", json={"email": OWNER_EMAIL, "password": OWNER_PASS}).status_code == 200
    assert owner.get(f"/ctrl-{SLUG}/").status_code == 200
    assert owner.get(f"/ctrl-{SLUG}/api/system").status_code == 200

    # Create Viewer -> Viewer logs in -> Viewer blocked from Admin with 404!
    cv = owner.post(f"/ctrl-{SLUG}/api/viewers", json={"email": "v1@test.local", "password": "ViewerPass!1"})
    assert cv.status_code == 200
    vid = cv.json()["id"]
    assert viewer.post("/api/auth/login", json={"email": "v1@test.local", "password": "ViewerPass!1"}).status_code == 200
    assert viewer.get(f"/ctrl-{SLUG}/").status_code == 404
    assert viewer.get(f"/ctrl-{SLUG}/api/backups").status_code == 404

    # Disable Viewer immediately kills Viewer session
    assert owner.patch(f"/ctrl-{SLUG}/api/viewers/{vid}", json={"is_active": False}).status_code == 200
    assert viewer.get("/api/auth/me").status_code == 401
    assert owner.delete(f"/ctrl-{SLUG}/api/viewers/{vid}").status_code == 200

    # Insert trade into BOTH A and B; Reset A MUST leave B 100% untouched!
    now = utc_now_iso()
    with transaction(db_file) as conn:
        conn.execute(
            "INSERT INTO trades (account_id, symbol, side, status, qty, remaining_qty, entry_price, stop_loss, initial_stop_loss, realized_pnl, fees_paid, opened_at) VALUES ('A', 'BTCUSDT', 'LONG', 'OPEN', 1, 1, 100, 98, 98, 5, 0.1, ?);",
            (now,),
        )
        conn.execute(
            "INSERT INTO trades (account_id, symbol, side, status, qty, remaining_qty, entry_price, stop_loss, initial_stop_loss, realized_pnl, fees_paid, opened_at) VALUES ('B', 'SOLUSDT', 'LONG', 'OPEN', 1, 1, 100, 98, 98, 0.5, 0.05, ?);",
            (now,),
        )
        conn.execute("UPDATE accounts SET cash=1005.0, equity=1005.0 WHERE id='A';")
        conn.execute("UPDATE accounts SET cash=10.5, equity=10.5 WHERE id='B';")

    assert owner.post(f"/ctrl-{SLUG}/api/reset", json={"target": "A", "confirm": "wrong"}).status_code == 400
    r_reset = owner.post(f"/ctrl-{SLUG}/api/reset", json={"target": "A", "confirm": "RESET A"})
    assert r_reset.status_code == 200
    safety_name = r_reset.json()["safety_backup"]

    with get_connection(db_file) as conn:
        acc_a = conn.execute("SELECT cash FROM accounts WHERE id='A';").fetchone()[0]
        acc_b = conn.execute("SELECT cash FROM accounts WHERE id='B';").fetchone()[0]
        assert acc_a == 1000.0
        assert acc_b == 10.5  # UNTOUCHED!
        assert conn.execute("SELECT COUNT(*) FROM trades WHERE account_id='A';").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM trades WHERE account_id='B';").fetchone()[0] == 1

    # Path traversal blocked on download
    assert owner.get(f"/ctrl-{SLUG}/api/backups/..%2Fzeromoney.db/download").status_code in {400, 404}

    # Download pre-reset safety backup -> restore -> Account A trade returns!
    dl = owner.get(f"/ctrl-{SLUG}/api/backups/{safety_name}/download")
    assert dl.status_code == 200
    rest = owner.post(f"/ctrl-{SLUG}/api/backups/restore", content=dl.content, headers={"Content-Type": "application/octet-stream"})
    assert rest.status_code == 200 and rest.json()["restored"] is True
    with get_connection(db_file) as conn:
        assert conn.execute("SELECT COUNT(*) FROM trades WHERE account_id='A';").fetchone()[0] == 1

    # Reject malicious zip-slip backup
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../evil.txt", "boom")
    assert owner.post(f"/ctrl-{SLUG}/api/backups/restore", content=buf.getvalue()).status_code == 400

    # Retention keeps latest 14 backups
    for i in range(16):
        create_backup(db_file, bak_dir, note=f"rot_{i}", keep=14)
    assert len(list_backups(bak_dir)) == 14
    assert prune_old_backups(bak_dir, keep=14) == 0
    reset_settings_cache()
