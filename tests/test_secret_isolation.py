"""Strict security tests verifying zero secret leakage to Viewer role."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

import app.main as main_mod
from app.core.auth import hash_password, login_limiter
from app.core.config import reset_settings_cache
from app.core.database import init_db, transaction, utc_now_iso
from app.core.seed import seed_defaults

OWNER_EMAIL = "sec-owner@test.local"
OWNER_PASS = "OwnerSec!2026"
VIEWER_EMAIL = "sec-viewer@test.local"
VIEWER_PASS = "ViewerSec!2026"
SLUG = "sec-hidden-slug-771"

FORBIDDEN_KEYS = (
    "strategy_name",
    "technique_name",
    "rules_matched",
    "score_breakdown",
    "time_machine",
    "owner_details",
    "auditor_grade",
    "knowledge_vault",
    "research_notes",
)
FORBIDDEN_VALUES = (
    "SECRET_EMA_RULE_99",
    "MY_HIDDEN_TECH",
    "TM_PASS_KEY_XYZ",
    "SECRET_LESSON_88",
)


def _seed(monkeypatch, tmp_path: Path) -> tuple[int, int, int]:
    login_limiter.reset()
    db_file = tmp_path / "sec.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("ENABLE_LIVE_FEEDS", "0")
    monkeypatch.setenv("ADMIN_SLUG", SLUG)
    monkeypatch.setenv("OWNER_EMAIL", OWNER_EMAIL)
    monkeypatch.setenv("OWNER_PASSWORD", OWNER_PASS)
    reset_settings_cache()
    init_db(db_file)
    seed_defaults(db_file)
    now = utc_now_iso()

    with transaction(db_file) as conn:
        conn.execute(
            "INSERT INTO users (email, password_hash, role, is_active, created_at) VALUES (?, ?, 'VIEWER', 1, ?);",
            (VIEWER_EMAIL, hash_password(VIEWER_PASS), now),
        )
        conn.execute(
            "INSERT INTO coins (symbol, status, is_eligible, last_price, change_24h_pct, volume_24h, updated_at) VALUES ('SOLUSDT', 'TRADING', 1, 180.0, 4.2, 80000000, ?);",
            (now,),
        )
        sig_id = int(
            conn.execute(
                """
                INSERT INTO signals (
                    account_id, symbol, side, timeframe, tier, score,
                    entry_low, entry_high, stop_loss, tp1, tp2, rr, status,
                    strategy_name, technique_name, regime,
                    rules_matched_json, score_breakdown_json, time_machine_json, created_at
                ) VALUES ('A', 'SOLUSDT', 'LONG', '15m', 'STRONG', 84, 179.5, 180.5, 175.0, 188.0, 195.0, 3.0, 'EXECUTED',
                          'SECRET_EMA_RULE_99', 'MY_HIDDEN_TECH', 'STRONG_TREND',
                          '["secret_rule"]', '{"secret": 99}', '{"token": "TM_PASS_KEY_XYZ"}', ?);
                """,
                (now,),
            ).lastrowid
        )
        trade_id = int(
            conn.execute(
                """
                INSERT INTO trades (
                    account_id, signal_id, symbol, side, status, qty, remaining_qty,
                    entry_price, stop_loss, initial_stop_loss, tp1, tp2, realized_pnl, fees_paid,
                    profit_locked, strategy_name, technique_name, regime, auditor_grade, opened_at
                ) VALUES ('A', ?, 'SOLUSDT', 'LONG', 'OPEN', 2.0, 2.0, 180.0, 175.0, 175.0, 188.0, 195.0, -0.18, 0.18,
                          0, 'SECRET_EMA_RULE_99', 'MY_HIDDEN_TECH', 'STRONG_TREND', 'A', ?);
                """,
                (sig_id, now),
            ).lastrowid
        )
        conn.execute(
            "INSERT INTO reports (report_date, account_id, payload_json, created_at) VALUES ('2026-12-23', 'A', ?, ?);",
            (
                json.dumps(
                    {
                        "public_summary": {"total_trades": 1, "net_pnl_usdt": 12.0},
                        "owner_details": {"strategy_breakdown": {"SECRET_EMA_RULE_99": {}}, "key_lesson": "SECRET_LESSON_88"},
                    }
                ),
                now,
            ),
        )
        prop_id = int(
            conn.execute(
                "INSERT INTO fix_proposals (title, proposal_json, status, created_at) VALUES ('Tune check', '{}', 'PENDING', ?);",
                (now,),
            ).lastrowid
        )
    return sig_id, trade_id, prop_id


def test_viewer_sees_zero_secrets_and_owner_gets_full_view(monkeypatch, tmp_path: Path) -> None:
    sig_id, trade_id, prop_id = _seed(monkeypatch, tmp_path)

    viewer = TestClient(main_mod.app)
    owner = TestClient(main_mod.app)

    assert viewer.post("/api/auth/login", json={"email": VIEWER_EMAIL, "password": VIEWER_PASS}).status_code == 200

    # Every Viewer endpoint must return 200 with ZERO forbidden keys or secret values
    for path in (
        "/api/accounts",
        "/api/accounts/A/equity",
        "/api/trades",
        "/api/signals",
        "/api/coin/SOLUSDT",
        "/api/reports",
    ):
        resp = viewer.get(path)
        assert resp.status_code == 200, f"{path} failed: {resp.text}"
        raw = resp.text
        for key in FORBIDDEN_KEYS:
            assert f'"{key}"' not in raw, f"Key {key} leaked in {path}"
        for val in FORBIDDEN_VALUES:
            assert val not in raw, f"Secret value {val} leaked in {path}"

    # Viewer pin toggle works
    assert viewer.post("/api/pins/SOLUSDT").json() == {"symbol": "SOLUSDT", "pinned": True}
    assert viewer.get("/api/signals").json()["signals"][0]["pinned"] is True
    assert viewer.get("/api/signals").json()["signals"][0]["score"] == 84
    assert viewer.delete("/api/pins/SOLUSDT").json() == {"symbol": "SOLUSDT", "pinned": False}

    # Every Owner endpoint returns 404 to Viewer
    for owner_path in (
        f"/api/owner/trade/{trade_id}",
        f"/api/owner/signal/{sig_id}",
        "/api/owner/knowledge",
        "/api/owner/research",
        "/api/owner/shadow",
        "/api/owner/company",
        "/api/owner/reports",
    ):
        assert viewer.get(owner_path).status_code == 404

    # Owner gets full secrets cleanly
    assert owner.post(f"/ctrl-{SLUG}/api/login", json={"email": OWNER_EMAIL, "password": OWNER_PASS}).status_code == 200
    td = owner.get(f"/api/owner/trade/{trade_id}")
    assert td.status_code == 200
    assert "SECRET_EMA_RULE_99" in td.text
    assert "TM_PASS_KEY_XYZ" in td.text
    assert owner.get("/api/owner/company").json()["total_roles"] == 26
    assert "SECRET_LESSON_88" in owner.get("/api/owner/reports").text

    # Protected safety agent cannot be paused
    assert owner.post("/api/owner/agents/CRO/pause").status_code == 400
    assert owner.post("/api/owner/agents/Research Agent/pause").status_code == 200

    # Fix proposal approve works
    assert owner.post(f"/api/owner/fixes/{prop_id}/resolve", json={"decision": "APPROVED"}).json()["status"] == "APPROVED"
    reset_settings_cache()
