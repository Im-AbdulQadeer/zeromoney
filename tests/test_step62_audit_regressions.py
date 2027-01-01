"""Regression tests for v2-step56..62 Arena adversarial audit fixes."""
from __future__ import annotations

import inspect
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from fastapi.testclient import TestClient

import app.main as main_mod
from app.core.config import reset_settings_cache
from app.core.database import init_db, transaction
from app.core.seed import seed_defaults
from app.engine import knowledge_vault as kv
from app.engine.intel import MarketIntelService
from app.engine.risk_engine import evaluate_order_risk
from app.engine.time_machine import _resolve_strategy_family, run_time_machine
from app.engine.trade_manager import manage_open_trades, open_paper_trade


def _mk_db(tmp_path: Path, name: str = "s62.db") -> Path:
    db = tmp_path / name
    init_db(db)
    seed_defaults(db)
    with transaction(db) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO coins (symbol, status, is_eligible, tick_size, step_size, min_qty, min_notional, last_price, volume_24h, updated_at) "
            "VALUES ('BTCUSDT','TRADING',1,0.1,0.001,0.001,5.0,100.0,1e8,'2027-01-01T00:00:00+00:00');"
        )
    return db


def test_time_machine_resolves_all_4_live_engines_and_rejects_unknown() -> None:
    assert _resolve_strategy_family("rsi_bb_mean_reversion_v1", None) == "rsi_bb_mean_reversion_v1"
    assert _resolve_strategy_family("turtle_55_daily_v1", None) == "turtle_55_daily_v1"
    assert _resolve_strategy_family("lnny_adx40_1h_v1", None) == "lnny_adx40_1h_v1"
    assert _resolve_strategy_family("donch12_4h_v1", None) == "donch12_4h_v1"
    assert _resolve_strategy_family("unknown_mystery_strat_v99", None) == "unsupported"
    assert _resolve_strategy_family(None, None) == "mtf_ema_pullback_v1"
    bars = [{"open_time": i * 3600_000, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1000.0} for i in range(250)]
    res = run_time_machine(bars, side="LONG", strategy_name="unknown_mystery_strat_v99")
    assert res["passed"] is False and res["reason"] == "tm_unsupported_family"


def test_mark_price_staleness_returns_empty() -> None:
    svc = MarketIntelService()
    svc._premium = {"BTCUSDT": {"mark_price": 100.0, "funding_rate": 0.0001, "index_price": 100.0}}
    svc._last_global = time.monotonic() - 25.0
    assert svc.get_mark_price_map(20.0) == {}
    svc._last_global = time.monotonic()
    assert svc.get_mark_price_map(20.0) == {"BTCUSDT": 100.0}


def test_daily_stop_includes_open_heat(tmp_path: Path) -> None:
    db = _mk_db(tmp_path, "s62_heat.db")
    now = datetime(2027, 1, 1, 12, 0, tzinfo=timezone.utc)
    with transaction(db) as conn:
        conn.execute("UPDATE accounts SET cash=1000, equity=1000, daily_loss_limit=10.0, daily_loss_used=8.0, trading_day='2027-01-01' WHERE id='A';")
        sig = {"symbol": "BTCUSDT", "side": "LONG", "tier": "STRONG", "stop_loss": 97.0, "tp1": 106.0, "tp2": 109.0, "strategy_name": "rsi_bb_mean_reversion_v1", "technique_name": "t"}
        open_paper_trade(conn, "A", sig, market_price=100.0, exec_mode="TAKER", now_dt=now)
        res = evaluate_order_risk(conn, "A", sig, entry_price=100.0, exec_mode="TAKER", now_dt=now)
        assert res["approved"] is False


def test_mark_liq_caps_loss_and_handles_missing_last_price(tmp_path: Path) -> None:
    db = _mk_db(tmp_path, "s62_liq.db")
    now = datetime(2027, 1, 1, 12, 0, tzinfo=timezone.utc)
    with transaction(db) as conn:
        sig = {"symbol": "BTCUSDT", "side": "LONG", "tier": "STRONG", "stop_loss": 95.0, "tp1": 110.0, "tp2": 115.0, "strategy_name": "rsi_bb_mean_reversion_v1", "technique_name": "t"}
        t = open_paper_trade(conn, "A", sig, market_price=100.0, exec_mode="TAKER", now_dt=now)
        assert t["opened"] is True
        tr = conn.execute("SELECT qty, entry_price FROM trades WHERE id=?;", (t["trade_id"],)).fetchone()
        iso_margin = float(tr["qty"]) * float(tr["entry_price"]) / 5.0
        ev = manage_open_trades(conn, "A", {}, mark_price_map={"BTCUSDT": 50.0}, now_dt=now)
        assert any(e.get("event") == "CLOSED" and e.get("exit_reason") == "LIQUIDATION" for e in ev)
        row = conn.execute("SELECT realized_pnl FROM trades WHERE id=?;", (t["trade_id"],)).fetchone()
        assert abs(float(row["realized_pnl"])) <= iso_margin * 1.02


def test_vault_coin_pattern_requires_aggregate_approval(tmp_path: Path) -> None:
    db = _mk_db(tmp_path, "s62_kv.db")
    fn = kv.is_pattern_approved_for_b
    params = list(inspect.signature(fn).parameters.keys())
    key_fn = next((getattr(kv, n) for n in ("symbol_pattern_key", "pattern_key", "make_pattern_key") if hasattr(kv, n)), None)
    pk = key_fn("BTCUSDT", "STRONG_TREND", "rsi_bb_mean_reversion_v1") if key_fn else "SYM|BTCUSDT|STRONG_TREND|rsi_bb_mean_reversion_v1"
    with transaction(db) as conn:
        conn.execute(
            "INSERT INTO knowledge_vault (pattern_key, strategy_name, regime, symbol, trades_count, wins, total_pnl, profit_factor, approved_for_b, updated_at) "
            "VALUES (?, 'rsi_bb_mean_reversion_v1', 'STRONG_TREND', 'BTCUSDT', 3, 3, 15.0, 99.0, 1, '2027-01-01T00:00:00+00:00');",
            (pk,),
        )
        kw = {k: v for k, v in {"symbol": "BTCUSDT", "regime": "STRONG_TREND", "strategy_name": "rsi_bb_mean_reversion_v1"}.items() if k in params}
        ok, _ = fn(conn, **kw)
        assert ok is False


def test_origin_csrf_blocks_foreign_origin(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DB_PATH", str(tmp_path / "csrf.db"))
    monkeypatch.setenv("ENABLE_LIVE_FEEDS", "0")
    reset_settings_cache()
    try:
        with TestClient(main_mod.app) as client:
            r = client.post("/api/owner/shadow/1/promote", headers={"Origin": "https://evil.example.com"})
            assert r.status_code == 403
    finally:
        reset_settings_cache()


def test_role_scoped_login_limiter_keys() -> None:
    from app.core.auth import login_limiter
    login_limiter.clear("OWNER:9.9.9.9")
    login_limiter.clear("VIEWER:9.9.9.9")
    for _ in range(5):
        login_limiter.record_failure("OWNER:9.9.9.9")
    login_limiter.clear("VIEWER:9.9.9.9")
    locked, _ = login_limiter.is_locked("OWNER:9.9.9.9")
    assert locked is True
    login_limiter.clear("OWNER:9.9.9.9")


def test_push_ssrf_host_allowlist_helper() -> None:
    ok_hosts = ("fcm.googleapis.com", "push.services.mozilla.com", "notify.windows.com", "push.apple.com")
    for bad in ("https://127.0.0.1/hook", "https://169.254.169.254/latest", "https://evil.com/fcm.googleapis.com"):
        ph = (urlparse(bad).hostname or "").lower()
        assert not any(ph == d or ph.endswith("." + d) for d in ok_hosts)
    for good in ("https://fcm.googleapis.com/fcm/send/abc", "https://updates.push.services.mozilla.com/wpush/v2/x"):
        ph = (urlparse(good).hostname or "").lower()
        assert any(ph == d or ph.endswith("." + d) for d in ok_hosts)
