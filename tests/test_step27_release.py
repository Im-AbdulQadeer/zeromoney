"""Offline unit tests for Step 27: Redaction, Symbol Scope, CEO Tokens, Quant Nav & MAKER Badges."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient

import app.main as main_mod
import app.engine.signal_engine as sig_mod
from app.agents.company import run_daily_strategy_board
from app.core.auth import hash_password, login_limiter
from app.core.config import Settings, reset_settings_cache
from app.core.database import init_db, transaction
from app.core.seed import seed_defaults
from app.llm.router import redact_secrets

NOW = datetime(2026, 12, 25, 11, 30, 0, tzinfo=timezone.utc)
NOW_MS = int(NOW.timestamp() * 1000)


def _bars(n: int = 210, *, start: float = 100.0, step: float = 0.005, iv: int = 3_600_000) -> list[dict]:
    out, p, t0 = [], start, NOW_MS - n * iv
    for i in range(n):
        cl = p * (1.0 + step)
        out.append({
            "open_time": t0 + i * iv, "open": p,
            "high": cl * 1.004, "low": p * 0.996,
            "close": cl, "volume": 1500.0, "close_time": t0 + (i + 1) * iv - 1,
        })
        p = cl
    return out


def test_redact_secrets_strips_aq_gemini_keys() -> None:
    fake_aq = "AQ." + "Ab8RN6K" + "z" * 43
    red = redact_secrets(f"failed key {fake_aq} in header")
    assert fake_aq not in red
    assert "[KEY]" in red


def test_signal_engine_respects_symbol_scope(monkeypatch) -> None:
    h4 = _bars(210, step=0.008, iv=14_400_000)
    h1 = _bars(210, step=0.005, iv=3_600_000)
    m15 = _bars(140, step=0.003, iv=900_000)

    def _always_hit(side, opens, highs, lows, closes, volumes, regime_info, params):
        return {"vol_ratio": 2.0, "timing_pts": 18.0, "rules": ["scope_test"], "cm": {"body_pct": 0.6, "upper_wick_pct": 0.1, "lower_wick_pct": 0.1, "is_bull": True}}

    monkeypatch.setitem(sig_mod._STRATEGY_EVALUATORS, "scope_dummy_v1", _always_hit)
    strat = [{"name": "wf_scope_dummy_4h_solusdt_maker", "technique_name": "Scope", "exec_mode": "MAKER", "params": {"base_strategy": "scope_dummy_v1", "symbol": "SOLUSDT", "interval": "4h"}}]

    sig_other, _ = sig_mod.evaluate_symbol_with_reason("BTCUSDT", m15, h1, h4, strategies=strat, now_ms=NOW_MS)
    assert sig_other is None

    sig_match, _ = sig_mod.evaluate_symbol_with_reason("SOLUSDT", m15, h1, h4, strategies=strat, now_ms=NOW_MS)
    assert sig_match is not None and sig_match["symbol"] == "SOLUSDT" and sig_match["exec_mode"] == "MAKER" and sig_match["timeframe"] == "4h"


def test_ceo_daily_board_uses_high_token_budget(tmp_path: Path) -> None:
    db = tmp_path / "s27_ceo.db"
    init_db(db)
    seed_defaults(db, settings=Settings(db_path=str(db)))
    captured: dict = {}

    class _DummyRouter:
        async def complete_json(self, **kw):
            captured.update(kw)
            return {"data": {"posture": "BALANCED", "focus": "4h maker", "note": "ok"}, "provider": "groq"}

    with transaction(db) as conn:
        res = asyncio.run(run_daily_strategy_board(conn, _DummyRouter(), now_dt=NOW))
    assert captured.get("max_tokens", 0) >= 500
    assert res["llm_provider"] == "groq"


def test_base_html_quant_lab_owner_only_sidebar(monkeypatch, tmp_path: Path) -> None:
    login_limiter.reset()
    db = tmp_path / "s27_nav.db"
    monkeypatch.setenv("DB_PATH", str(db))
    monkeypatch.setenv("ENABLE_LIVE_FEEDS", "0")
    monkeypatch.setenv("ADMIN_SLUG", "s27-hidden-777")
    monkeypatch.setenv("OWNER_EMAIL", "o27@test.local")
    monkeypatch.setenv("OWNER_PASSWORD", "OwnerPass27!")
    reset_settings_cache()
    try:
        init_db(db)
        seed_defaults(db)
        with transaction(db) as conn:
            conn.execute(
                "INSERT INTO users (email, password_hash, role, is_active, created_at) VALUES ('v27@test.local', ?, 'VIEWER', 1, ?);",
                (hash_password("Viewer27!"), NOW.isoformat()),
            )
        viewer, owner = TestClient(main_mod.app), TestClient(main_mod.app)
        assert viewer.post("/api/auth/login", json={"email": "v27@test.local", "password": "Viewer27!"}).status_code == 200
        v_html = viewer.get("/").text
        assert "/owner/quant" not in v_html and "Quant Lab" not in v_html

        assert owner.post("/ctrl-s27-hidden-777/api/login", json={"email": "o27@test.local", "password": "OwnerPass27!"}).status_code == 200
        o_html = owner.get("/").text
        assert o_html.count('href="/owner/quant"') >= 2
        assert "Quant Lab" in o_html
        assert '<a href="/owner/quant" class="sheet-tile">' in o_html
    finally:
        reset_settings_cache()


def test_shadow_html_shows_exec_mode_badge() -> None:
    html = Path("app/templates/owner/shadow.html").read_text(encoding="utf-8")
    assert "exec_mode" in html and "MAKER" in html
