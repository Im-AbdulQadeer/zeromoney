"""Sequential, low-RAM 26-role AI Company Orchestrator (1 GB RAM Azure VM safe).

Runs strictly sequentially (no thread storms) and wraps deterministic Python engines:
- CRO wraps risk_engine.py with non-bypassable hard veto power.
- Profit Maker, Loss Stopper, and Trade Closer wrap trade_manager.py.
- Internal Auditor grades closed trades A..F.
- Strategies Maker + Techniques Maker generate safe parameterized Shadow candidates daily.
- Issues Fixer applies ONLY safe runtime hygiene (log pruning); config/risk changes
  always become PENDING fix_proposals awaiting Boss approval.
"""

from __future__ import annotations

import json
import random
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from typing import Any

from app.core.database import utc_now_iso
from app.agents.researcher import get_blocklist, run_deep_diagnostics
from app.engine.intel import prune_old_intel_history
from app.engine.knowledge_vault import is_pattern_approved_for_b, record_account_a_closed_trade
from app.engine.risk_engine import evaluate_order_risk
from app.engine.shadow_engine import register_shadow_strategy
from app.engine.signal_engine import evaluate_symbol, evaluate_symbol_with_reason, persist_signal
from app.engine.time_machine import run_time_machine
from app.engine.trade_manager import manage_open_trades, open_paper_trade, trade_timeframe
from app.llm.router import FreeLLMRouter

ORG_CHART: tuple[dict[str, str], ...] = (
    # Layer 0 — Supreme Oversight
    {"name": "Boss", "layer": "L0_OVERSIGHT", "title": "Human Owner & Final Authority", "mode": "human"},
    {"name": "Meta-Supervisor", "layer": "L0_OVERSIGHT", "title": "Agent Uptime, Error & Discipline Watcher", "mode": "python"},
    {"name": "Internal Auditor", "layer": "L0_OVERSIGHT", "title": "Closed Trade SOP Auditor (Grades A-F)", "mode": "hybrid"},
    {"name": "CRO", "layer": "L0_OVERSIGHT", "title": "Chief Risk Officer (Hard Veto)", "mode": "python"},
    # Layer 1 — Executive C-Suite
    {"name": "CEO", "layer": "L1_CSUITE", "title": "Company Posture & Promotion Approver", "mode": "hybrid"},
    {"name": "COO", "layer": "L1_CSUITE", "title": "Sequential Workflow & Quota Coordinator", "mode": "python"},
    # Layer 2 — Market Intelligence
    {"name": "Market Analyst", "layer": "L2_INTEL", "title": "Macro Regime Classifier", "mode": "hybrid"},
    {"name": "Research Agent", "layer": "L2_INTEL", "title": "Eligible Coin Anomaly Scanner", "mode": "hybrid"},
    {"name": "Algorithm Reader", "layer": "L2_INTEL", "title": "Wick/Spike & Volume Surge Reader", "mode": "python"},
    {"name": "Analyst Agent", "layer": "L2_INTEL", "title": "Multi-Timeframe Confluence Scorer", "mode": "python"},
    # Layer 3 — Strategy & R&D
    {"name": "Strategies Maker", "layer": "L3_STRATEGY", "title": "Daily Shadow Candidate Creator", "mode": "hybrid"},
    {"name": "Techniques Maker", "layer": "L3_STRATEGY", "title": "SL/TP/Trailing Parameter Tuner", "mode": "python"},
    {"name": "Plan Agent", "layer": "L3_STRATEGY", "title": "Daily A/B Execution Plan Writer", "mode": "hybrid"},
    # Layer 4 — Signals, Finance & Execution
    {"name": "Signal Maker", "layer": "L4_EXECUTION", "title": "Structured Signal Generator", "mode": "python"},
    {"name": "Finance Agent", "layer": "L4_EXECUTION", "title": "Position Sizing, Margin & Fee Guard", "mode": "python"},
    {"name": "Trade Opener", "layer": "L4_EXECUTION", "title": "Paper Trade Execution Adapter", "mode": "python"},
    {"name": "Profit Maker", "layer": "L4_EXECUTION", "title": "TP1 Profit Lock & ATR Trail Manager", "mode": "python"},
    {"name": "Loss Stopper", "layer": "L4_EXECUTION", "title": "Hard SL, Daily Stop & Cooldown Guard", "mode": "python"},
    {"name": "Trade Closer", "layer": "L4_EXECUTION", "title": "Clean Exit & Vault Recorder", "mode": "python"},
    # Layer 5 — Visualization, Growth & Reporting
    {"name": "Trade Visualizer", "layer": "L5_REPORTING", "title": "Chart Marker & Zone Overlay Builder", "mode": "python"},
    {"name": "Performance Analyzer", "layer": "L5_REPORTING", "title": "Win Rate, PF & Expectancy Analyst", "mode": "python"},
    {"name": "Growth Agent", "layer": "L5_REPORTING", "title": "Safe Scaling Readiness Advisor", "mode": "hybrid"},
    {"name": "Report Maker", "layer": "L5_REPORTING", "title": "Midnight Dual-Account Report Writer", "mode": "hybrid"},
    # Layer 6 — Self-Healing & Diagnostics
    {"name": "Issues Researcher", "layer": "L6_HEALING", "title": "Error, WS Drop & Loss-Streak Detector", "mode": "python"},
    {"name": "Solution Maker", "layer": "L6_HEALING", "title": "Root-Cause Fix Proposal Architect", "mode": "hybrid"},
    {"name": "Issues Fixer", "layer": "L6_HEALING", "title": "Safe Runtime Hygiene Executor", "mode": "python"},
)

PROTECTED_AGENTS = frozenset({"Boss", "Meta-Supervisor", "CRO", "Loss Stopper"})
LOG_RETENTION_DAYS = 14
_LAYER_MAP = {role["name"]: role["layer"] for role in ORG_CHART}


def _record_run(
    conn: sqlite3.Connection,
    agent_name: str,
    status: str,
    summary: str,
    *,
    latency_ms: int = 0,
    error: str | None = None,
) -> None:
    conn.execute(
        """
        INSERT INTO agent_runs (agent_name, layer, status, latency_ms, summary, error, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?);
        """,
        (
            agent_name,
            _LAYER_MAP.get(agent_name, "UNKNOWN"),
            status,
            max(0, int(latency_ms)),
            summary[:400],
            error[:400] if error else None,
            utc_now_iso(),
        ),
    )


def _record_message(
    conn: sqlite3.Connection,
    from_agent: str,
    to_agent: str,
    kind: str,
    message: str,
) -> None:
    conn.execute(
        """
        INSERT INTO agent_messages (from_agent, to_agent, kind, message, created_at)
        VALUES (?, ?, ?, ?, ?);
        """,
        (from_agent, to_agent, kind[:40], message[:500], utc_now_iso()),
    )


def _get_paused_agents(conn: sqlite3.Connection) -> set[str]:
    row = conn.execute("SELECT value FROM settings WHERE key = 'paused_agents' LIMIT 1;").fetchone()
    if row is None:
        return set()
    try:
        data = json.loads(row["value"])
        if isinstance(data, list):
            return {str(x) for x in data if str(x) not in PROTECTED_AGENTS}
    except ValueError:
        pass
    return set()


def _set_paused_agents(conn: sqlite3.Connection, paused: set[str]) -> None:
    clean = sorted(a for a in paused if a not in PROTECTED_AGENTS)
    conn.execute(
        """
        INSERT INTO settings (key, value, updated_at)
        VALUES ('paused_agents', ?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at;
        """,
        (json.dumps(clean), utc_now_iso()),
    )


def pause_agent(conn: sqlite3.Connection, agent_name: str) -> bool:
    """Pause a non-critical agent cleanly; protected safety agents can NEVER be paused."""
    if agent_name in PROTECTED_AGENTS:
        return False
    paused = _get_paused_agents(conn)
    paused.add(agent_name)
    _set_paused_agents(conn, paused)
    _record_message(conn, "Meta-Supervisor", agent_name, "PAUSE", f"Paused agent {agent_name}.")
    return True


def unpause_agent(conn: sqlite3.Connection, agent_name: str) -> None:
    paused = _get_paused_agents(conn)
    paused.discard(agent_name)
    _set_paused_agents(conn, paused)


def _grade_closed_trade(row: sqlite3.Row) -> str:
    pnl = float(row["realized_pnl"])
    reason = str(row["exit_reason"] or "")
    locked = int(row["profit_locked"]) == 1
    if pnl > 0.0 and reason in {"TP2", "TRAILING_STOP"}:
        return "A"
    if pnl > 0.0 and locked:
        return "B"
    if pnl > 0.0:
        return "B"
    if reason == "PROFIT_LOCK_BE":
        return "B" if pnl >= 0.0 else "C"
    if abs(pnl) <= 0.15 or reason in {"BREAKEVEN_LOCK", "TIME_STOP"}:
        return "C"
    if reason == "STOP_LOSS":
        return "D"
    return "F"


def audit_ungraded_closed_trades(conn: sqlite3.Connection) -> int:
    """Internal Auditor assigns A-F SOP grades to closed trades not yet graded."""
    t0 = time.monotonic()
    rows = conn.execute(
        "SELECT * FROM trades WHERE status = 'CLOSED' AND auditor_grade IS NULL ORDER BY id ASC LIMIT 100;"
    ).fetchall()
    for r in rows:
        grade = _grade_closed_trade(r)
        conn.execute(
            "UPDATE trades SET auditor_grade = ? WHERE id = ?;",
            (grade, int(r["id"])),
        )
    _record_run(
        conn,
        "Internal Auditor",
        "OK",
        f"Audited {len(rows)} closed trade(s).",
        latency_ms=int((time.monotonic() - t0) * 1000),
    )
    return len(rows)


def build_trade_overlay(trade_row: sqlite3.Row) -> dict[str, Any]:
    """Trade Visualizer structured chart annotation payload (Owner-only)."""
    return {
        "trade_id": int(trade_row["id"]),
        "account_id": str(trade_row["account_id"]),
        "symbol": str(trade_row["symbol"]),
        "side": str(trade_row["side"]),
        "entry": float(trade_row["entry_price"]),
        "initial_sl": float(trade_row["initial_stop_loss"]),
        "current_sl": float(trade_row["stop_loss"]),
        "trailing_stop": float(trade_row["trailing_stop"]) if trade_row["trailing_stop"] is not None else None,
        "tp1": float(trade_row["tp1"]) if trade_row["tp1"] is not None else None,
        "tp2": float(trade_row["tp2"]) if trade_row["tp2"] is not None else None,
        "profit_locked": bool(int(trade_row["profit_locked"])),
        "opened_at": str(trade_row["opened_at"]),
        "closed_at": trade_row["closed_at"],
        "exit_price": float(trade_row["exit_price"]) if trade_row["exit_price"] is not None else None,
        "exit_reason": trade_row["exit_reason"],
        "auditor_grade": trade_row["auditor_grade"],
    }


def compute_account_performance(conn: sqlite3.Connection, account_id: str) -> dict[str, Any]:
    """Performance Analyzer snapshot for one isolated account."""
    acct = account_id.upper().strip()
    acc = conn.execute("SELECT * FROM accounts WHERE id = ? LIMIT 1;", (acct,)).fetchone()
    if acc is None:
        return {}
    closed = conn.execute(
        "SELECT realized_pnl FROM trades WHERE account_id = ? AND status = 'CLOSED';",
        (acct,),
    ).fetchall()
    open_cnt = int(
        conn.execute(
            "SELECT COUNT(*) FROM trades WHERE account_id = ? AND status IN ('OPEN', 'PARTIAL');",
            (acct,),
        ).fetchone()[0]
    )
    pnls = [float(r["realized_pnl"]) for r in closed]
    total = len(pnls)
    wins = sum(1 for p in pnls if p > 0.0)
    losses = sum(1 for p in pnls if p < 0.0)
    gp = sum(p for p in pnls if p > 0.0)
    gl = sum(abs(p) for p in pnls if p < 0.0)
    pf = min(99.0, gp / gl) if gl > 0.0 else (99.0 if gp > 0.0 else 0.0)
    net_pnl = sum(pnls)
    expectancy = (net_pnl / total) if total > 0 else 0.0
    roi_pct = ((float(acc["equity"]) - float(acc["start_balance"])) / float(acc["start_balance"])) * 100.0
    return {
        "account_id": acct,
        "equity": round(float(acc["equity"]), 4),
        "cash": round(float(acc["cash"]), 4),
        "start_balance": float(acc["start_balance"]),
        "roi_pct": round(roi_pct, 2),
        "closed_trades": total,
        "open_trades": open_cnt,
        "wins": wins,
        "losses": losses,
        "win_rate": round((wins / total) if total > 0 else 0.0, 4),
        "profit_factor": round(pf, 2),
        "net_realized_pnl": round(net_pnl, 4),
        "expectancy": round(expectancy, 4),
        "daily_loss_used": round(float(acc["daily_loss_used"]), 4),
        "daily_loss_limit": float(acc["daily_loss_limit"]),
    }


def _safe_candidate_variant(day_tag: str, seed_int: int) -> tuple[str, str, dict[str, Any]]:
    """Build a bounded, safe parameterized strategy candidate for Shadow Arena."""
    rng = random.Random(seed_int)
    family = rng.choice(
        [
            ("mtf_ema_pullback_v1", "EMA Pullback Variant"),
            ("donchian_breakout_v1", "Donchian Breakout Variant"),
            ("bb_squeeze_momentum_v1", "BB Squeeze Variant"),
            ("liquidity_sweep_reclaim_v1", "Liquidity Sweep Variant"),
            ("funding_mean_reversion_v1", "Funding Fade Variant"),
            ("oi_divergence_continuation_v1", "OI Expansion Variant"),
            ("btc_relative_strength_v1", "BTC Relative Strength Variant"),
            ("ema200_trend_pullback_v1", "EMA200 Strict Pullback"),
            ("rsi_bb_mean_reversion_v1", "RSI+BB Mean Reversion"),
            ("donchian_4h_turtle_v1", "4H Turtle Breakout"),
            ("macd_trend_continuation_v1", "MACD Flip + EMA200"),
        ]
    )
    base, label = family
    name = f"{base.replace('_v1', '')}_s_{day_tag}_{seed_int % 1000}"
    if base == "mtf_ema_pullback_v1":
        params: dict[str, Any] = {
            "base_strategy": base,
            "ema_fast": rng.choice([18, 20, 22]),
            "ema_slow": rng.choice([48, 50, 55]),
            "adx_min": rng.choice([20.0, 22.0, 24.0]),
            "rsi_long_min": rng.choice([42.0, 44.0]),
            "rsi_long_max": rng.choice([60.0, 62.0]),
            "rsi_short_min": rng.choice([38.0, 40.0]),
            "rsi_short_max": rng.choice([56.0, 58.0]),
            "atr_sl_mult": rng.choice([1.5, 1.6, 1.8]),
            "tp1_rr": rng.choice([1.5, 1.6]),
            "tp2_rr": rng.choice([2.4, 2.6, 2.8]),
        }
    elif base == "donchian_breakout_v1":
        params = {
            "base_strategy": base,
            "channel_len": rng.choice([18, 20, 24]),
            "adx_min": rng.choice([22.0, 24.0]),
            "volume_mult_min": rng.choice([1.4, 1.5, 1.7]),
            "atr_sl_mult": rng.choice([1.6, 1.8, 2.0]),
            "tp1_rr": rng.choice([1.5, 1.6]),
            "tp2_rr": rng.choice([2.6, 2.8, 3.0]),
        }
    else:
        params = {
            "base_strategy": base,
            "bb_len": 20,
            "bb_std": rng.choice([1.9, 2.0, 2.1]),
            "kc_len": 20,
            "kc_mult": rng.choice([1.4, 1.5, 1.6]),
            "adx_min": rng.choice([18.0, 20.0, 22.0]),
            "rsi_mid": 50.0,
            "atr_sl_mult": rng.choice([1.5, 1.6, 1.8]),
            "tp1_rr": rng.choice([1.5, 1.6]),
            "tp2_rr": rng.choice([2.5, 2.8]),
        }
    return name, f"{label} ({day_tag})", params


def create_daily_shadow_candidate(conn: sqlite3.Connection, *, now_dt: datetime | None = None) -> dict[str, Any]:
    """Strategies Maker + Techniques Maker submit 1 safe candidate to Shadow Arena."""
    now = datetime.now(timezone.utc) if now_dt is None else now_dt
    day_tag = now.strftime("%Y%m%d")
    seed_int = int(now.strftime("%Y%m%d%H"))
    name, tech, params = _safe_candidate_variant(day_tag, seed_int)
    from app.core.config import STRICT_TAKER_PAPER_FILLS
    mode = "TAKER" if STRICT_TAKER_PAPER_FILLS else ("MAKER" if (seed_int % 2 == 0) else "TAKER")
    sid = register_shadow_strategy(conn, name=name, technique_name=tech, params=params, exec_mode=mode)
    _record_run(conn, "Strategies Maker", "OK", f"Submitted Shadow candidate {name} (id={sid}).")
    _record_run(conn, "Techniques Maker", "OK", f"Configured SL/TP/BE params for {name}.")
    _record_message(conn, "Strategies Maker", "CEO", "CANDIDATE", f"New Shadow candidate {name} queued for live testing.")
    return {"strategy_id": sid, "name": name, "technique_name": tech, "params": params}


def run_trade_management_step(
    conn: sqlite3.Connection,
    account_id: str,
    live_prices: dict[str, float],
    *,
    atr_map: dict[str, float] | None = None,
    funding_map: dict[str, float] | None = None,
    funding_interval_map: dict[str, int] | None = None,
    mark_price_map: dict[str, float] | None = None,
    exit_signals: dict[str, str] | None = None,
    record_snapshot: bool = False,
    now_dt: datetime | None = None,
) -> list[dict[str, Any]]:
    """Run Profit Maker + Loss Stopper + Trade Closer sequentially for one account."""
    events = manage_open_trades(
        conn,
        account_id,
        live_prices,
        atr_map=atr_map,
        funding_map=funding_map,
        funding_interval_map=funding_interval_map,
        mark_price_map=mark_price_map,
        exit_signals=exit_signals,
        record_snapshot=record_snapshot,
        now_dt=now_dt,
    )
    for ev in events:
        etype = ev.get("event")
        if etype == "PROFIT_LOCKED":
            _record_run(conn, "Profit Maker", "OK", f"{account_id} {ev['symbol']} {etype}")
        elif etype == "CLOSED":
            pnl = float(ev.get("realized_pnl", 0.0))
            agent = "Loss Stopper" if ev.get("exit_reason") in {"STOP_LOSS", "TIME_STOP"} else "Trade Closer"
            _record_run(conn, agent, "OK", f"{account_id} {ev['symbol']} CLOSED ({ev['exit_reason']}) pnl={pnl:.4f}")
            if account_id.upper() == "A":
                t_row = conn.execute("SELECT * FROM trades WHERE id = ? LIMIT 1;", (ev["trade_id"],)).fetchone()
                if t_row is not None:
                    record_account_a_closed_trade(conn, t_row)
                    grade = _grade_closed_trade(t_row)
                    conn.execute("UPDATE trades SET auditor_grade = ? WHERE id = ?;", (grade, int(t_row["id"])))
    return events


def process_signal_pipeline(
    conn: sqlite3.Connection,
    *,
    symbol: str,
    candles_15m: list[dict[str, Any]],
    candles_1h: list[dict[str, Any]],
    candles_4h: list[dict[str, Any]],
    market_price: float,
    candles_1d: list[dict[str, Any]] | None = None,
    strategies: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
    btc_gate: dict[str, Any] | None = None,
    intel: dict[str, Any] | None = None,
    btc_candles_15m: list[dict[str, Any]] | None = None,
    fear_greed: int | None = None,
    now_dt: datetime | None = None,
    tz_name: str = "Asia/Karachi",
) -> dict[str, Any]:
    """Signal -> BTC Gate -> Intel -> Strategy-Matched Time Machine -> Vault -> Finance -> CRO -> Open."""
    now = datetime.now(timezone.utc) if now_dt is None else now_dt
    now_ms = int(now.timestamp() * 1000)
    _bl = get_blocklist(conn)
    _pkt_h = f"{(now + timedelta(hours=5)).hour:02d}:00"
    if symbol.upper().strip() in _bl["blocked_symbols"]:
        _record_message(conn, "CRO", "Signal Maker", "VETO", f"{symbol} blocked by Owner blocklist.")
        return {"symbol": symbol, "signal": None, "veto_reason": "blocked_symbol", "A": "blocked_symbol", "B": "blocked_symbol"}
    if _pkt_h in _bl["blocked_pkt_hours"]:
        _record_message(conn, "CRO", "Signal Maker", "VETO", f"{symbol} skipped during blocked PKT hour {_pkt_h}.")
        return {"symbol": symbol, "signal": None, "veto_reason": f"blocked_pkt_hour:{_pkt_h}", "A": "blocked_pkt_hour", "B": "blocked_pkt_hour"}

    sig, veto = evaluate_symbol_with_reason(
        symbol, candles_15m, candles_1h, candles_4h,
        strategies=strategies, now_ms=now_ms, btc_gate=btc_gate, intel=intel, btc_candles_15m=btc_candles_15m, candles_1d=candles_1d,
    )
    if sig is None:
        if veto:
            src = "Market Analyst" if veto.startswith("btc_gate:") else "Algorithm Reader"
            _record_message(conn, src, "Signal Maker", "VETO", f"{symbol} blocked: {veto}")
            _record_run(conn, src, "VETO", f"{symbol} blocked ({veto}).")
        return {"symbol": symbol, "signal": None, "veto_reason": veto, "A": "no_signal", "B": "no_signal"}

    itags = sig["score_breakdown"].get("intel_tags") or []
    idelta = sig["score_breakdown"].get("intel_delta", 0)
    _record_run(conn, "Analyst Agent", "OK", f"{symbol} aligned ({sig['regime']}).")
    _record_run(conn, "Algorithm Reader", "OK", f"{symbol} vol={sig['score_breakdown'].get('volume_ratio')} intel={idelta:+d} {','.join(itags) or 'none'}")
    _record_run(conn, "Signal Maker", "OK", f"{symbol} {sig['side']} ({sig['tier']}) score={sig['score']}.")

    _fg_lim = 10 if "lnny_adx40_1h_v1" in str(sig.get("strategy_name", "")).lower() else 20
    if fear_greed is not None and int(fear_greed) <= _fg_lim and str(sig.get("side", "")).upper() == "LONG" and symbol.upper().strip() != "BTCUSDT":
        _record_message(conn, "CRO", "Signal Maker", "VETO", f"{symbol} LONG blocked: extreme_fear_fg_{fear_greed}")
        return {"symbol": symbol, "signal": None, "veto_reason": f"extreme_fear_fg_{fear_greed}", "A": "extreme_fear_long_blocked", "B": "extreme_fear_long_blocked"}

    sname = str(sig.get("strategy_name", ""))
    sparams = sig.get("params") if isinstance(sig.get("params"), dict) else None
    _spiv = str((sparams or {}).get("interval", "")).lower()
    _is4h = (_spiv == "4h" or (_spiv != "1h" and "@1h" not in sname.lower() and "_1h_" not in sname.lower() and ("_4h_" in sname.lower() or "@4h" in sname.lower())))
    _is1d = ("@1d" in sname.lower() or "_1d_" in sname.lower() or "_daily_" in sname.lower() or _spiv == "1d")
    _tm_bars = (list(candles_1d or []) if _is1d else (candles_4h if _is4h else candles_1h))
    _tm_hold = 45 if _is1d else (9 if _is4h else 18)
    from app.core.config import STRICT_TAKER_PAPER_FILLS
    tm_a = run_time_machine(_tm_bars, side=str(sig["side"]), strategy_name=sname, params=sparams, strict_min_samples=False, max_hold_bars=_tm_hold, maker_entry=(False if STRICT_TAKER_PAPER_FILLS else (str(sig.get("exec_mode") or "TAKER").upper() == "MAKER")), now_ms=now_ms)
    if not tm_a["passed"]:
        _record_message(conn, "CRO", "Signal Maker", "VETO", f"{symbol} rejected by Time Machine: {tm_a['reason']}")
        return {"symbol": symbol, "signal": sig, "time_machine": tm_a, "A": f"tm_veto:{tm_a['reason']}", "B": f"tm_veto:{tm_a['reason']}"}

    outcomes: dict[str, Any] = {"symbol": symbol, "signal": sig, "time_machine": tm_a}
    em = "TAKER" if STRICT_TAKER_PAPER_FILLS else str(sig.get("exec_mode") or "TAKER").upper()
    _a_open_dup = conn.execute(
        "SELECT 1 FROM trades WHERE account_id = 'A' AND symbol = ? AND status IN ('OPEN', 'PARTIAL') LIMIT 1;",
        (symbol,),
    ).fetchone() is not None
    _recent_cut = (now - timedelta(minutes=60)).isoformat(timespec="seconds")
    _a_sig_dup = conn.execute(
        "SELECT 1 FROM signals WHERE account_id = 'A' AND symbol = ? AND side = ? AND timeframe = ? AND created_at >= ? LIMIT 1;",
        (symbol, str(sig["side"]), str(sig.get("timeframe", "15m")), _recent_cut),
    ).fetchone() is not None
    _sig_tf = trade_timeframe(sname, str((sparams or {}).get("interval") or ""))
    _a_reentry = (not _a_open_dup) and recently_closed_same_setup(conn, "A", symbol, str(sig["side"]), sname, _sig_tf, now)
    if _a_open_dup:
        outcomes["A"] = {"opened": False, "reason": "duplicate_open_symbol"}
        outcomes["skip_notify"] = True
    elif _a_reentry:
        outcomes["A"] = {"opened": False, "reason": "same_bar_reentry_blocked"}
        outcomes["skip_notify"] = True
    else:
        fin_a = evaluate_order_risk(conn, "A", sig, entry_price=market_price, vault_approved=False, exec_mode=em, fear_greed=fear_greed, now_dt=now)
        if fin_a["approved"]:
            sig_id_a = persist_signal(conn, "A", sig, time_machine=tm_a)
            _record_run(conn, "Finance Agent", "OK", f"[A] {symbol} qty={fin_a['qty']} risk=${fin_a['risk_usd']}")
            res_a = open_paper_trade(conn, "A", sig, market_price=market_price, signal_id=sig_id_a, exec_mode=em, fear_greed=fear_greed, now_dt=now, tz_name=tz_name)
            outcomes["A"] = res_a
            if res_a["opened"]:
                _record_run(conn, "Trade Opener", "OK", f"[A] opened {symbol} {sig['side']} id={res_a['trade_id']}.")
        else:
            if not _a_sig_dup:
                sig_id_a = persist_signal(conn, "A", sig, time_machine=tm_a)
                conn.execute("UPDATE signals SET status = 'REJECTED' WHERE id = ?;", (sig_id_a,))
                _record_message(conn, "CRO", "Trade Opener", "VETO", f"[A] {symbol} vetoed: {fin_a['reason']}")
            else:
                outcomes["skip_notify"] = True
            outcomes["A"] = {"opened": False, "reason": fin_a["reason"]}

    _coin_row = conn.execute("SELECT min_notional FROM coins WHERE symbol = ? LIMIT 1;", (symbol,)).fetchone()
    _mn = float(_coin_row["min_notional"]) if (_coin_row is not None and _coin_row["min_notional"] is not None) else 999.0
    _b_1h_ultra = ("@1h" in sname.lower() and bool((sparams or {}).get("b_fast")))
    _b_365_fast = False  # v2-step44: require real Account A Vault proof + strict TM on Account B
    if sig["tier"] != "STRONG" and not _b_365_fast:
        outcomes["B"] = {"opened": False, "reason": "b_min_notional_too_high" if (_is4h and em == "MAKER" and _mn > 6.0) else "tier_practice_skipped"}
    else:
        v_ok, v_reason = is_pattern_approved_for_b(conn, symbol=symbol, regime=str(sig["regime"]), strategy_name=sname)
        _b_vault_ok = v_ok or (_b_365_fast and v_reason == "awaiting_account_a_proof")
        if not _b_vault_ok:
            _record_message(conn, "CRO", "Trade Opener", "VETO", f"[B] {symbol} blocked by Vault: {v_reason}")
            outcomes["B"] = {"opened": False, "reason": v_reason}
        else:
            tm_b = run_time_machine(_tm_bars, side=str(sig["side"]), strategy_name=sname, params=sparams, strict_min_samples=(not _b_365_fast), max_hold_bars=_tm_hold, maker_entry=(False if STRICT_TAKER_PAPER_FILLS else (str(sig.get("exec_mode") or "TAKER").upper() == "MAKER")), now_ms=now_ms)
            if not tm_b["passed"]:
                _record_message(conn, "CRO", "Trade Opener", "VETO", f"[B] {symbol} TM strict veto: {tm_b['reason']}")
                outcomes["B"] = {"opened": False, "reason": f"tm_veto:{tm_b['reason']}"}
            else:
                _b_open_dup = conn.execute(
                    "SELECT 1 FROM trades WHERE account_id = 'B' AND symbol = ? AND status IN ('OPEN', 'PARTIAL') LIMIT 1;",
                    (symbol,),
                ).fetchone() is not None
                if _b_open_dup:
                    outcomes["B"] = {"opened": False, "reason": "duplicate_open_symbol"}
                elif recently_closed_same_setup(conn, "B", symbol, str(sig["side"]), sname, _sig_tf, now):
                    outcomes["B"] = {"opened": False, "reason": "same_bar_reentry_blocked"}
                else:
                    fin_b = evaluate_order_risk(conn, "B", sig, entry_price=market_price, vault_approved=True, exec_mode=em, allow_fast_track=_b_365_fast, now_dt=now)
                    if fin_b["approved"]:
                        sig_id_b = persist_signal(conn, "B", sig, time_machine=tm_b, allow_fast_track=_b_365_fast)
                        res_b = open_paper_trade(conn, "B", sig, market_price=market_price, signal_id=sig_id_b, vault_approved=True, exec_mode=em, allow_fast_track=_b_365_fast, now_dt=now, tz_name=tz_name)
                        outcomes["B"] = res_b
                        if res_b["opened"]:
                            _record_run(conn, "Trade Opener", "OK", f"[B] opened {symbol} {sig['side']} id={res_b['trade_id']}.")
                    else:
                        if not _a_sig_dup:
                            sig_id_b = persist_signal(conn, "B", sig, time_machine=tm_b, allow_fast_track=_b_365_fast)
                            conn.execute("UPDATE signals SET status = 'REJECTED' WHERE id = ?;", (sig_id_b,))
                            _record_message(conn, "CRO", "Trade Opener", "VETO", f"[B] {symbol} vetoed: {fin_b['reason']}")
                        outcomes["B"] = {"opened": False, "reason": fin_b["reason"]}
    return outcomes


REENTRY_BLOCK_HOURS: dict[str, int] = {"1d": 24, "4h": 4, "1h": 1}
_REENTRY_BAR_SECONDS: dict[str, int] = {h: v * 3600 for h, v in (("1d", 24), ("4h", 4), ("1h", 1))}


def recently_closed_same_setup(
    conn: sqlite3.Connection, account_id: str, symbol: str, side: str,
    strategy_name: str, timeframe: str, now: datetime,
) -> bool:
    """Bar-aligned UTC re-entry guard (blocks re-entry inside same signal bar only)."""
    bar_s = _REENTRY_BAR_SECONDS.get(str(timeframe or "").lower())
    if bar_s is None:
        return False
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    epoch = int(now.timestamp())
    cut = datetime.fromtimestamp(epoch - (epoch % bar_s), timezone.utc).isoformat(timespec="seconds")
    return conn.execute(
        "SELECT 1 FROM trades WHERE account_id = ? AND symbol = ? AND side = ? AND strategy_name = ? "
        "AND status = 'CLOSED' AND closed_at >= ? LIMIT 1;",
        (account_id, symbol, side, strategy_name, cut),
    ).fetchone() is not None


def prune_old_agent_logs(conn: sqlite3.Connection, *, keep_days: int = LOG_RETENTION_DAYS) -> int:
    """Keep SQLite small on 1 GB RAM by pruning old agent logs."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=max(1, keep_days))).isoformat(timespec="seconds")
    c1 = conn.execute("DELETE FROM agent_runs WHERE created_at < ?;", (cutoff,)).rowcount
    c2 = conn.execute("DELETE FROM agent_messages WHERE created_at < ?;", (cutoff,)).rowcount
    return max(0, int(c1 or 0)) + max(0, int(c2 or 0))


def run_hourly_oversight(
    conn: sqlite3.Connection,
    *,
    ws_connected: bool = True,
) -> dict[str, Any]:
    """Meta-Supervisor -> Internal Auditor -> Issues Researcher -> Solution Maker -> Issues Fixer."""
    t0 = time.monotonic()
    # 1) Meta-Supervisor checks recent agent errors
    err_rows = conn.execute(
        """
        SELECT agent_name, COUNT(*) AS cnt FROM agent_runs
        WHERE status = 'ERROR' AND created_at >= ?
        GROUP BY agent_name;
        """,
        ((datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(timespec="seconds"),),
    ).fetchall()
    paused_now: list[str] = []
    for r in err_rows:
        name = str(r["agent_name"])
        if int(r["cnt"]) >= 3 and name not in PROTECTED_AGENTS:
            if pause_agent(conn, name):
                paused_now.append(name)
    _record_run(conn, "Meta-Supervisor", "OK", f"Checked agents; newly paused={paused_now}.")

    # 2) Internal Auditor grades ungraded closed trades
    audited = audit_ungraded_closed_trades(conn)

    # 3) Issues Researcher detects WS drops or drawdown spikes
    new_tickets: list[int] = []
    new_proposals: list[int] = []
    now_iso = utc_now_iso()
    if not ws_connected:
        cur = conn.execute(
            """
            INSERT INTO issues_tickets (severity, component, title, evidence, status, created_at)
            VALUES ('WARNING', 'market_data', 'Binance WS disconnected', 'ws_connected=false during hourly sweep', 'OPEN', ?);
            """,
            (now_iso,),
        )
        tid = int(cur.lastrowid or 0)
        new_tickets.append(tid)
        pcur = conn.execute(
            """
            INSERT INTO fix_proposals (issue_id, title, proposal_json, status, created_at)
            VALUES (?, 'Verify WS reconnect & network health', ?, 'PENDING', ?);
            """,
            (tid, json.dumps({"action": "check_ws_network", "auto_apply": False}), now_iso),
        )
        new_proposals.append(int(pcur.lastrowid or 0))
        _record_run(conn, "Issues Researcher", "WARN", "Opened WS disconnect ticket.")
        _record_run(conn, "Solution Maker", "OK", "Drafted pending reconnect check proposal.")
    else:
        diag = run_deep_diagnostics(conn, account_id="A", create_proposals=True)
        _record_run(conn, "Research Agent", "OK", f"Analyzed {diag['overall']['trades']} closed trade(s); fee_drag={diag['overall']['fee_drag_pct']}%.")
        _record_run(conn, "Issues Researcher", "OK" if diag["proposals_created"] == 0 else "WARN", f"System checked; {diag['proposals_created']} new quant proposal(s).")

    # 4) Issues Fixer applies ONLY safe hygiene (NEVER modifies risk limits!)
    pruned = prune_old_agent_logs(conn, keep_days=LOG_RETENTION_DAYS)
    intel_pruned = prune_old_intel_history(conn)
    _record_run(
        conn,
        "Issues Fixer",
        "OK",
        f"Safe hygiene pruned {pruned} old log row(s).",
        latency_ms=int((time.monotonic() - t0) * 1000),
    )

    return {
        "paused_agents": paused_now,
        "trades_audited": audited,
        "new_tickets": new_tickets,
        "new_proposals": new_proposals,
        "logs_pruned": pruned,
        "intel_pruned": intel_pruned,
    }


async def run_daily_strategy_board(
    conn: sqlite3.Connection,
    llm_router: FreeLLMRouter,
    *,
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """Performance Analyzer -> Growth -> Strategies Maker -> CEO/COO daily posture brief."""
    perf_a = compute_account_performance(conn, "A")
    perf_b = compute_account_performance(conn, "B")
    _record_run(conn, "Performance Analyzer", "OK", f"A ROI={perf_a.get('roi_pct')}% B ROI={perf_b.get('roi_pct')}%.")

    scale_ready = (
        int(perf_a.get("closed_trades", 0)) >= 20
        and float(perf_a.get("profit_factor", 0.0)) >= 1.30
        and float(perf_a.get("roi_pct", 0.0)) > 0.0
    )
    _record_run(conn, "Growth Agent", "OK", f"scale_ready={scale_ready}.")

    cand = create_daily_shadow_candidate(conn, now_dt=now_dt)

    def _fallback() -> dict[str, Any]:
        posture = "BALANCED" if float(perf_a.get("roi_pct", 0.0)) >= -1.0 else "DEFENSIVE"
        return {
            "posture": posture,
            "focus": "Stick strictly to aligned trends and skip choppy coins.",
            "note": f"Account A PF={perf_a.get('profit_factor', 0.0)}, Account B open={perf_b.get('open_trades', 0)}.",
        }

    if conn.in_transaction: conn.commit()
    ceo_res = await llm_router.complete_json(
        task="ceo_daily_posture",
        system_prompt="You are CEO of a disciplined paper-trading AI company. Reply ONLY valid JSON with keys: posture (DEFENSIVE|BALANCED|OPPORTUNISTIC), focus, note.",
        user_prompt=f"Live paper Account A (recent trades only, NOT 365d backtest): ROI={perf_a.get('roi_pct')}% PF={perf_a.get('profit_factor')} W/L={perf_a.get('wins')}/{perf_a.get('losses')} closed={perf_a.get('closed_trades')}.",
        fallback_fn=_fallback,
        max_tokens=600,
    )
    posture = ceo_res["data"]
    conn.execute(
        """
        INSERT INTO settings (key, value, updated_at)
        VALUES ('daily_plan', ?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at;
        """,
        (json.dumps({"posture": posture, "provider": ceo_res["provider"], "updated_at": utc_now_iso()}), utc_now_iso()),
    )
    _record_run(conn, "CEO", "OK", f"Posture={posture.get('posture')} via {ceo_res['provider']}.")
    _record_run(conn, "COO", "OK", "Daily board cycle completed sequentially.")
    _record_run(conn, "Plan Agent", "OK", f"Published daily plan ({posture.get('posture')}).")

    ai_briefs = await run_ai_agent_briefs(conn, llm_router, diag=run_deep_diagnostics(conn, account_id="A", create_proposals=False), shadow_cand=cand, include_daily=True)
    return {
        "perf_a": perf_a,
        "perf_b": perf_b,
        "scale_ready": scale_ready,
        "shadow_candidate": cand,
        "ceo_plan": posture,
        "llm_provider": ceo_res["provider"],
        "ai_briefs": ai_briefs,
    }


def get_company_overview(conn: sqlite3.Connection) -> dict[str, Any]:
    """Owner-only live Org Chart status + recent agent runs & messages."""
    paused = _get_paused_agents(conn)
    latest_runs = {
        str(r["agent_name"]): dict(r)
        for r in conn.execute(
            """
            SELECT a.* FROM agent_runs a
            INNER JOIN (SELECT agent_name, MAX(id) AS max_id FROM agent_runs GROUP BY agent_name) b
            ON a.id = b.max_id;
            """
        ).fetchall()
    }
    agents = []
    for role in ORG_CHART:
        name = role["name"]
        lr = latest_runs.get(name)
        status = "PAUSED" if name in paused else (str(lr["status"]) if lr else "IDLE")
        agents.append(
            {
                **role,
                "status": status,
                "protected": name in PROTECTED_AGENTS,
                "last_summary": str(lr["summary"]) if lr and lr["summary"] else "Ready",
                "last_run_at": lr["created_at"] if lr else None,
            }
        )
    recent_messages = [
        dict(r)
        for r in conn.execute("SELECT * FROM agent_messages ORDER BY id DESC LIMIT 30;").fetchall()
    ]
    open_issues = [
        dict(r)
        for r in conn.execute("SELECT * FROM issues_tickets WHERE status = 'OPEN' ORDER BY id DESC LIMIT 20;").fetchall()
    ]
    pending_fixes = [
        dict(r)
        for r in conn.execute("SELECT * FROM fix_proposals WHERE status = 'PENDING' ORDER BY id DESC LIMIT 20;").fetchall()
    ]
    return {
        "total_roles": len(ORG_CHART),
        "agents": agents,
        "recent_messages": recent_messages,
        "open_issues": open_issues,
        "pending_fixes": pending_fixes,
    }


async def run_ai_agent_briefs(
    conn: sqlite3.Connection,
    llm_router: FreeLLMRouter,
    *,
    diag: dict[str, Any] | None = None,
    audited_count: int = 0,
    proposals_created: int = 0,
    new_tickets: int = 0,
    shadow_cand: dict[str, Any] | None = None,
    include_daily: bool = False,
) -> dict[str, Any]:
    """Run real free-LLM reasoning across 5 hybrid agents (strictly paced inside 80/day cap)."""
    results: dict[str, Any] = {}
    ov = (diag or {}).get("overall") or {}
    alerts = (diag or {}).get("alerts") or {}
    now_iso = utc_now_iso()

    def _save_kv(k: str, v: dict[str, Any]) -> None:
        conn.execute(
            "INSERT INTO settings (key, value, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at;",
            (k, json.dumps(v), now_iso),
        )

    # 1) Internal Auditor (only when trades were audited or daily)
    if audited_count > 0 or include_daily:
        if conn.in_transaction: conn.commit()
        ar = await llm_router.complete_json(
            task="internal_auditor",
            system_prompt="You are Internal Auditor for a paper-trading desk. Reply ONLY valid JSON with keys: grade (A|B|C|D), finding, action.",
            user_prompt=f"Audited={audited_count} recent trades. Overall closed={ov.get('trades',0)} WR={ov.get('win_rate',0)} PF={ov.get('profit_factor',0)} fee_drag={ov.get('fee_drag_pct',0)}%.",
            fallback_fn=lambda: {"grade": "B", "finding": f"Closed={ov.get('trades',0)} fee_drag={ov.get('fee_drag_pct',0)}%.", "action": "Enforce SL, MAKER fees, and journal review."},
            max_tokens=600,
        )
        _record_run(conn, "Internal Auditor", "OK", f"Grade={ar['data'].get('grade')} via {ar['provider']}: {str(ar['data'].get('finding',''))[:180]}")
        results["Internal Auditor"] = ar["provider"]

    # 2) Research Agent (daily or when alerts trigger)
    if include_daily or proposals_created > 0:
        if conn.in_transaction: conn.commit()
        rr = await llm_router.complete_json(
            task="research_agent",
            system_prompt="You are Lead Quant Research Agent. Reply ONLY valid JSON with keys: hypothesis, risk_flag, next_test.",
            user_prompt=f"Closed={ov.get('trades',0)} net={ov.get('net_pnl',0)} PF={ov.get('profit_factor',0)} toxic_coins={alerts.get('toxic_coins',[])} toxic_hours={alerts.get('toxic_hours',[])} sl_clusters={alerts.get('sl_clusters',[])}.",
            fallback_fn=lambda: {"hypothesis": "Favor 4h MAKER setups with EMA200 alignment.", "risk_flag": str(alerts.get("toxic_coins") or "none"), "next_test": "Compare 48h vs 72h hold cap on 4h."},
            max_tokens=600,
        )
        _record_run(conn, "Research Agent", "OK", f"via {rr['provider']}: {str(rr['data'].get('hypothesis',''))[:180]}")
        _record_message(conn, "Research Agent", "CEO", "INSIGHT", str(rr["data"].get("hypothesis", ""))[:300])
        results["Research Agent"] = rr["provider"]

    # 3) Strategies Maker (daily)
    if include_daily:
        cname = (shadow_cand or {}).get("name", "shadow_batch")
        if conn.in_transaction: conn.commit()
        sr = await llm_router.complete_json(
            task="strategies_maker",
            system_prompt="You are Strategies Maker. Reply ONLY valid JSON with keys: focus_family, rationale, exec_mode.",
            user_prompt=f"Latest candidate={cname}. Top backtests={str((diag or {}).get('top_backtests',[])[:3])[:400]}.",
            fallback_fn=lambda: {"focus_family": "mtf_ema_pullback_v1@4h", "rationale": "Consistent 365d OOS edge with low DD.", "exec_mode": "MAKER"},
            max_tokens=600,
        )
        _record_run(conn, "Strategies Maker", "OK", f"via {sr['provider']}: {sr['data'].get('focus_family')} ({sr['data'].get('exec_mode','MAKER')})")
        results["Strategies Maker"] = sr["provider"]

    # 4) Solution Maker (when tickets/proposals open or daily)
    if include_daily or new_tickets > 0 or proposals_created > 0:
        if conn.in_transaction: conn.commit()
        sol = await llm_router.complete_json(
            task="solution_maker",
            system_prompt="You are Solution Maker for a risk-first trading system. Reply ONLY valid JSON with keys: priority_fix, safety_check.",
            user_prompt=f"new_tickets={new_tickets} new_proposals={proposals_created} fee_drag={ov.get('fee_drag_pct',0)}% sl_clusters={alerts.get('sl_clusters',[])}.",
            fallback_fn=lambda: {"priority_fix": "Review pending Owner proposals before enabling auto-block.", "safety_check": "Risk caps remain enforced deterministically."},
            max_tokens=600,
        )
        _record_run(conn, "Solution Maker", "OK", f"via {sol['provider']}: {str(sol['data'].get('priority_fix',''))[:180]}")
        results["Solution Maker"] = sol["provider"]

    # 5) Report Maker (daily executive summary shown in Quant Lab)
    if include_daily:
        if conn.in_transaction: conn.commit()
        rep = await llm_router.complete_json(
            task="report_maker",
            system_prompt="You are Report Maker writing a short Owner daily brief. Reply ONLY valid JSON with keys: headline, summary, tomorrow_watch.",
            user_prompt=f"Account A closed={ov.get('trades',0)} WR={ov.get('win_rate',0)} PF={ov.get('profit_factor',0)} net={ov.get('net_pnl',0)} fee_drag={ov.get('fee_drag_pct',0)}% alerts={alerts}.",
            fallback_fn=lambda: {"headline": "Daily Quant Brief", "summary": f"Closed={ov.get('trades',0)}, Net={ov.get('net_pnl',0)} USDT, Fee drag={ov.get('fee_drag_pct',0)}%.", "tomorrow_watch": "Monitor 4h MAKER fills and BTC Leader Gate."},
            max_tokens=600,
        )
        _save_kv("ai_daily_report", {**rep["data"], "provider": rep["provider"], "updated_at": now_iso})
        _record_run(conn, "Report Maker", "OK", f"Brief via {rep['provider']}: {str(rep['data'].get('headline',''))[:160]}")
        results["Report Maker"] = rep["provider"]

    return results
