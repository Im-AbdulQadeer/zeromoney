"""Offline unit tests for Step 10 26-role AI Company Orchestrator."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from app.agents.company import (
    ORG_CHART,
    create_daily_shadow_candidate,
    get_company_overview,
    pause_agent,
    process_signal_pipeline,
    run_daily_strategy_board,
    run_hourly_oversight,
    run_trade_management_step,
)
from app.core.config import Settings
from app.core.database import init_db, transaction
from app.core.seed import seed_defaults
from app.engine.indicators import ema
from app.engine.shadow_engine import get_promoted_strategies
from app.engine.signal_engine import evaluate_symbol
from app.llm.router import FreeLLMRouter

NOW = datetime(2026, 12, 24, 15, 0, 0, tzinfo=timezone.utc)
NOW_MS = int(NOW.timestamp() * 1000)


def _setup_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "company.db"
    init_db(db_file)
    seed_defaults(db_file, settings=Settings(db_path=str(db_file)))
    with transaction(db_file) as conn:
        conn.execute(
            """
            INSERT INTO coins (
                symbol, status, is_eligible, tick_size, step_size, min_qty, min_notional, updated_at
            ) VALUES ('SOLUSDT', 'TRADING', 1, 0.01, 0.01, 0.01, 5.0, ?);
            """,
            (NOW.isoformat(),),
        )
    return db_file


def _trend_bars(n: int, *, start: float = 100.0, pct_step: float = 0.005, spread: float = 0.006, interval_ms: int = 3_600_000) -> list[dict]:
    out = []
    price = start
    t0 = NOW_MS - n * interval_ms
    for i in range(n):
        op = price
        cl = price * (1.0 + pct_step)
        hi = max(op, cl) * (1.0 + spread * 0.4)
        lo = min(op, cl) * (1.0 - spread * 0.4)
        ot = t0 + i * interval_ms
        out.append({"open_time": ot, "open": op, "high": hi, "low": lo, "close": cl, "volume": 1000.0, "close_time": ot + interval_ms - 1})
        price = cl
    return out


def _pullback_mtf() -> tuple[list[dict], list[dict], list[dict]]:
    h4 = _trend_bars(210, pct_step=0.008, interval_ms=14_400_000)
    h1 = _trend_bars(210, pct_step=0.005, interval_ms=3_600_000)
    m15 = _trend_bars(140, pct_step=0.003, spread=0.008, interval_ms=900_000)
    closes_15 = np.array([float(c["close"]) for c in m15], dtype=np.float64)
    ema20_prev = float(ema(closes_15[:-2], 20)[-1])
    t_prev, t_last = int(m15[-2]["open_time"]), int(m15[-1]["open_time"])
    dip_open, dip_close = float(closes_15[-3]), ema20_prev * 0.999
    m15[-2] = {"open_time": t_prev, "open": dip_open, "high": dip_open * 1.002, "low": ema20_prev * 0.998, "close": dip_close, "volume": 1000.0, "close_time": t_prev + 899_999}
    bo_open, bo_close = dip_close, ema20_prev * 1.003
    m15[-1] = {"open_time": t_last, "open": bo_open, "high": bo_close * 1.0005, "low": bo_open * 0.9995, "close": bo_close, "volume": 2000.0, "close_time": t_last + 899_999}
    return m15, h1, h4


def test_org_chart_contains_all_26_roles() -> None:
    assert len(ORG_CHART) == 26
    names = {r["name"] for r in ORG_CHART}
    for required in ("Boss", "Meta-Supervisor", "Internal Auditor", "CRO", "CEO", "COO", "Profit Maker", "Loss Stopper", "Issues Fixer"):
        assert required in names


def test_protected_agents_cannot_be_paused(tmp_path: Path) -> None:
    db_file = _setup_db(tmp_path)
    with transaction(db_file) as conn:
        assert pause_agent(conn, "CRO") is False
        assert pause_agent(conn, "Loss Stopper") is False
        assert pause_agent(conn, "Meta-Supervisor") is False
        assert pause_agent(conn, "Research Agent") is True
        ov = get_company_overview(conn)
        res_agent = next(a for a in ov["agents"] if a["name"] == "Research Agent")
        assert res_agent["status"] == "PAUSED"


def test_base_strategy_lookup_works_for_promoted_shadow_variants() -> None:
    m15, h1, h4 = _pullback_mtf()
    variant = {
        "name": "mtf_ema_pullback_s_20261224_123",
        "technique_name": "EMA Pullback Variant",
        "params": {
            "base_strategy": "mtf_ema_pullback_v1",
            "ema_fast": 20,
            "ema_slow": 50,
            "adx_min": 20.0,
            "rsi_long_min": 42.0,
            "rsi_long_max": 62.0,
            "atr_sl_mult": 1.5,
            "tp1_rr": 1.5,
            "tp2_rr": 2.5,
        },
    }
    sig = evaluate_symbol("SOLUSDT", m15, h1, h4, strategies=[variant], now_ms=NOW_MS)
    assert sig is not None
    assert sig["strategy_name"] == "mtf_ema_pullback_s_20261224_123"


def test_pipeline_opens_a_and_gates_b_via_vault(tmp_path: Path) -> None:
    db_file = _setup_db(tmp_path)
    m15, h1, h4 = _pullback_mtf()
    px = float(m15[-1]["close"])

    with transaction(db_file) as conn:
        out = process_signal_pipeline(
            conn, symbol="SOLUSDT", candles_15m=m15, candles_1h=h1, candles_4h=h4, market_price=px, now_dt=NOW, tz_name="UTC"
        )
        assert out["signal"] is not None
        assert out["A"]["opened"] is True
        # Account B blocked until Account A proves pattern in Knowledge Vault
        assert out["B"]["opened"] is False

        # Simulate TP2 win closing Account A trade -> auto-updates Knowledge Vault & Auditor grade
        tp2 = float(out["signal"]["tp2"])
        evs = run_trade_management_step(conn, "A", {"SOLUSDT": tp2 + 1.0}, now_dt=NOW)
        assert any(e["event"] == "CLOSED" for e in evs)
        grade = conn.execute("SELECT auditor_grade FROM trades WHERE id = ?;", (out["A"]["trade_id"],)).fetchone()["auditor_grade"]
        assert grade == "A"


def test_hourly_oversight_and_daily_board_fallback(tmp_path: Path) -> None:
    db_file = _setup_db(tmp_path)
    router = FreeLLMRouter(settings=Settings(db_path=str(db_file)))

    with transaction(db_file) as conn:
        ov = run_hourly_oversight(conn, ws_connected=False)
        assert len(ov["new_tickets"]) == 1
        assert len(ov["new_proposals"]) == 1

        daily = asyncio.run(run_daily_strategy_board(conn, router, now_dt=NOW))
        assert daily["llm_provider"] == "deterministic_fallback"
        assert daily["shadow_candidate"]["strategy_id"] > 0

        # Ensure strategy candidate is TESTING (not auto-promoted!)
        promoted = {s["name"] for s in get_promoted_strategies(conn)}
        assert daily["shadow_candidate"]["name"] not in promoted

        # Daily board works even if called directly
        cand2 = create_daily_shadow_candidate(conn, now_dt=NOW)
        assert cand2["strategy_id"] == daily["shadow_candidate"]["strategy_id"]
