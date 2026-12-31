"""Offline unit tests for Step 28: Time Machine 4h/Step25, Risk 6/3/60%/Fear, 18h+Decay, SL Cluster, Blocklist, 6 AI Agents, UI."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

import app.main as main_mod
from app.agents.company import run_ai_agent_briefs
from app.agents.researcher import get_blocklist, run_deep_diagnostics, set_block_item
from app.core.auth import hash_password, login_limiter
from app.core.config import Settings, reset_settings_cache
from app.core.database import init_db, transaction
from app.core.seed import seed_defaults
from app.engine.risk_engine import evaluate_order_risk, get_risk_profile
from app.engine.time_machine import _resolve_strategy_family, run_time_machine
from app.engine.trade_manager import DEFAULT_MAX_HOLD_HOURS, MAX_LOCKED_RUNNER_HOURS, manage_open_trades, open_paper_trade

NOW = datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)
NOW_MS = int(NOW.timestamp() * 1000)


def _bars(n: int = 230, *, start: float = 100.0, step: float = 0.004, iv: int = 14_400_000) -> list[dict]:
    out, p, t0 = [], start, NOW_MS - n * iv
    for i in range(n):
        cl = p * (1.0 + step)
        out.append({
            "open_time": t0 + i * iv, "open": p,
            "high": cl * 1.005, "low": p * 0.995,
            "close": cl, "volume": 1500.0, "close_time": t0 + (i + 1) * iv - 1,
        })
        p = cl
    return out


def _db(tmp_path: Path, name: str = "s28.db") -> Path:
    db = tmp_path / name
    init_db(db)
    seed_defaults(db, settings=Settings(db_path=str(db)))
    with transaction(db) as conn:
        conn.executemany(
            "INSERT INTO coins (symbol, status, is_eligible, tick_size, step_size, min_qty, min_notional, updated_at) "
            "VALUES (?, 'TRADING', 1, 0.01, 0.01, 0.01, 5.0, ?);",
            [(s, NOW.isoformat()) for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT")],
        )
    return db


def test_time_machine_supports_step25_families_and_4h() -> None:
    assert _resolve_strategy_family("wf_ema200_trend_pullback_4h_btcusdt_maker", None) == "ema200_trend_pullback_v1"
    assert _resolve_strategy_family("wf_macd_trend_continuation_4h_dogeusdt_maker", None) == "macd_trend_continuation_v1"
    assert _resolve_strategy_family("wf_donchian_4h_turtle_4h_xrpusdt_maker", None) == "donchian_4h_turtle_v1"
    assert _resolve_strategy_family("liquidity_sweep_reclaim_v1", None) == "liquidity_sweep_reclaim_v1"
    res = run_time_machine(_bars(230), side="LONG", strategy_name="wf_ema200_trend_pullback_4h_btcusdt_maker", max_hold_bars=18, now_ms=NOW_MS)
    assert res["strategy_family"] == "ema200_trend_pullback_v1"


def test_risk_engine_6_open_3_same_side_60_margin_and_fear_scaling(tmp_path: Path) -> None:
    pa = get_risk_profile("A")
    assert pa.max_open_trades == 12 and pa.max_same_side_open == 6 and abs(pa.max_portfolio_margin_pct - 0.60) < 1e-9
    db = _db(tmp_path)
    sig = {"symbol": "SOLUSDT", "side": "LONG", "tier": "STRONG", "stop_loss": 98.0, "tp1": 103.0, "tp2": 106.0}
    with transaction(db) as conn:
        norm = evaluate_order_risk(conn, "A", sig, entry_price=100.0, fear_greed=50, now_dt=NOW)
        fear = evaluate_order_risk(conn, "A", sig, entry_price=100.0, fear_greed=15, now_dt=NOW)
    assert norm["approved"] and fear["approved"]
    assert fear["risk_usd"] < norm["risk_usd"]


def test_trade_manager_18h_cap_and_momentum_decay_exit(tmp_path: Path) -> None:
    assert DEFAULT_MAX_HOLD_HOURS == 18 and MAX_LOCKED_RUNNER_HOURS == 30
    db = _db(tmp_path)
    sig_1h = {"symbol": "ETHUSDT", "side": "LONG", "tier": "STRONG", "stop_loss": 98.0, "tp1": 103.0, "tp2": 106.0, "strategy_name": "mtf_ema_pullback_v1"}
    sig_4h = {"symbol": "SOLUSDT", "side": "LONG", "tier": "STRONG", "stop_loss": 98.0, "tp1": 103.0, "tp2": 106.0, "strategy_name": "wf_mtf_ema_pullback_4h_solusdt_maker"}
    with transaction(db) as conn:
        assert open_paper_trade(conn, "A", sig_1h, market_price=100.0, now_dt=NOW, tz_name="UTC")["opened"]
        assert open_paper_trade(conn, "A", sig_4h, market_price=100.0, exec_mode="MAKER", now_dt=NOW, tz_name="UTC")["opened"]
        evs = manage_open_trades(conn, "A", {"ETHUSDT": 100.05, "SOLUSDT": 100.05}, now_dt=NOW + timedelta(hours=11))
    eth_ev = [e for e in evs if e.get("symbol") == "ETHUSDT" and e.get("event") == "CLOSED"]
    sol_ev = [e for e in evs if e.get("symbol") == "SOLUSDT" and e.get("event") == "CLOSED"]
    assert len(eth_ev) == 1 and eth_ev[0]["exit_reason"] == "MOMENTUM_DECAY"
    assert len(sol_ev) == 0


def test_researcher_sl_clusters_and_blocklist_enforced(tmp_path: Path) -> None:
    db = _db(tmp_path)
    with transaction(db) as conn:
        for mins in (0, 20):
            ts = (NOW + timedelta(minutes=mins)).isoformat(timespec="seconds")
            conn.execute(
                "INSERT INTO trades (account_id, symbol, side, status, qty, remaining_qty, entry_price, stop_loss, initial_stop_loss, realized_pnl, fees_paid, profit_locked, strategy_name, regime, exit_reason, opened_at, closed_at) "
                "VALUES ('A', 'BADUSDT', 'LONG', 'CLOSED', 1.0, 0.0, 100.0, 98.0, 98.0, -2.0, 0.1, 0, 's', 'STRONG_TREND', 'STOP_LOSS', ?, ?);",
                (ts, ts),
            )
        diag = run_deep_diagnostics(conn, account_id="A", create_proposals=True)
        assert len(diag["alerts"]["sl_clusters"]) >= 1
        bl = set_block_item(conn, "symbol", "BADUSDT", block=True)
        assert "BADUSDT" in bl["blocked_symbols"]
        assert get_blocklist(conn)["auto_block_enabled"] is False


def test_ai_agent_briefs_calls_all_hybrid_roles(tmp_path: Path) -> None:
    db = _db(tmp_path)
    called: list[str] = []

    class _Dummy:
        async def complete_json(self, **kw):
            called.append(kw["task"])
            assert kw["max_tokens"] >= 500
            return {"data": {"grade": "A", "hypothesis": "h", "focus_family": "f", "priority_fix": "p", "headline": "H"}, "provider": "groq"}

    with transaction(db) as conn:
        res = asyncio.run(run_ai_agent_briefs(conn, _Dummy(), diag={"overall": {}, "alerts": {}}, audited_count=1, proposals_created=1, include_daily=True))
    assert set(res.keys()) == {"Internal Auditor", "Research Agent", "Strategies Maker", "Solution Maker", "Report Maker"}
    assert len(called) == 5


def test_owner_blocklist_api_and_shadow_sort(monkeypatch, tmp_path: Path) -> None:
    login_limiter.reset()
    db = _db(tmp_path, "s28_api.db")
    monkeypatch.setenv("DB_PATH", str(db))
    monkeypatch.setenv("ENABLE_LIVE_FEEDS", "0")
    monkeypatch.setenv("ADMIN_SLUG", "s28-hidden-888")
    monkeypatch.setenv("OWNER_EMAIL", "o28@test.local")
    monkeypatch.setenv("OWNER_PASSWORD", "OwnerPass28!")
    reset_settings_cache()
    try:
        init_db(db); seed_defaults(db)
        with transaction(db) as conn:
            conn.execute("INSERT INTO users (email, password_hash, role, is_active, created_at) VALUES ('v28@test.local', ?, 'VIEWER', 1, ?);", (hash_password("Viewer28!"), NOW.isoformat()))
            conn.execute("INSERT INTO shadow_strategies (name, technique_name, params_json, status, created_at, exec_mode) VALUES ('z_test', 'T', '{}', 'TESTING', ?, 'TAKER');", (NOW.isoformat(),))
            conn.execute("INSERT INTO shadow_strategies (name, technique_name, params_json, status, created_at, exec_mode) VALUES ('a_prom', 'P', '{}', 'PROMOTED', ?, 'MAKER');", (NOW.isoformat(),))
        anon, viewer, owner = TestClient(main_mod.app), TestClient(main_mod.app), TestClient(main_mod.app)
        assert anon.get("/api/owner/research/blocklist").status_code == 401
        assert viewer.post("/api/auth/login", json={"email": "v28@test.local", "password": "Viewer28!"}).status_code == 200
        assert viewer.get("/api/owner/research/blocklist").status_code == 404
        assert owner.post("/ctrl-s28-hidden-888/api/login", json={"email": "o28@test.local", "password": "OwnerPass28!"}).status_code == 200
        sh = owner.get("/api/owner/shadow").json()["strategies"]
        assert sh[0]["status"] == "PROMOTED"
        r = owner.post("/api/owner/research/blocklist?kind=symbol&value=ADAUSDT&block=true")
        assert r.status_code == 200 and "ADAUSDT" in r.json()["blocked_symbols"]
    finally:
        reset_settings_cache()


def test_quant_html_has_intel_table_heatmap_and_blocklist() -> None:
    q = Path("app/templates/owner/quant.html").read_text(encoding="utf-8")
    assert "Live Derivatives Microstructure" in q
    assert "PKT Hour Performance" in q
    assert "Auto-Block" in q
    assert "ai_daily_report" in q


def test_trades_html_keeps_execution_owner_only() -> None:
    th = Path("app/templates/trades.html").read_text(encoding="utf-8")
    assert th.find("Execution:") > th.find("user.role == 'OWNER'")
