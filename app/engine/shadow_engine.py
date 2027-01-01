"""Continuous Shadow Trading Arena (R&D gatekeeper for daily AI strategies).

Runs candidate strategies in parallel against LIVE Binance prices with realistic
taker fees, slippage, mandatory Stop-Loss, TP1 Profit Lock (50% partial close +
Break-Even fee-covered stop), and Time-Stop.

STRICT ISOLATION: NEVER touches Account A or Account B balances, trades, or signals.
"""

from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any

from app.core.database import utc_now_iso

TAKER_FEE_PCT = 0.0005
MAKER_FEE_PCT = 0.0002
SLIPPAGE_PCT = 0.0002
SHADOW_NOTIONAL = 100.0
SHADOW_CAPITAL_BASE = 1000.0
MAX_OPEN_PER_STRATEGY = 5
MAX_HOLD_HOURS = 36
PROFIT_FACTOR_CAP = 99.0

DEFAULT_MIN_TRADES = 25
DEFAULT_MIN_PROFIT_FACTOR = 1.30
DEFAULT_MAX_DRAWDOWN_PCT = 10.0


def _fill_entry(raw_price: float, side: str) -> float:
    return raw_price * (1.0 + SLIPPAGE_PCT) if side == "LONG" else raw_price * (1.0 - SLIPPAGE_PCT)


def _fill_exit(raw_price: float, side: str) -> float:
    return raw_price * (1.0 - SLIPPAGE_PCT) if side == "LONG" else raw_price * (1.0 + SLIPPAGE_PCT)


def _breakeven_stop(entry_fill: float, side: str) -> float:
    buf = (2.0 * TAKER_FEE_PCT) + SLIPPAGE_PCT
    return entry_fill * (1.0 + buf) if side == "LONG" else entry_fill * (1.0 - buf)


def _leg_gross(side: str, entry_fill: float, exit_fill: float, qty: float) -> float:
    return (exit_fill - entry_fill) * qty if side == "LONG" else (entry_fill - exit_fill) * qty


def _parse_iso(ts_str: str | None) -> datetime | None:
    if not ts_str:
        return None
    try:
        dt = datetime.fromisoformat(ts_str)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def register_shadow_strategy(
    conn: sqlite3.Connection,
    *,
    name: str,
    technique_name: str,
    params: dict[str, Any],
    exec_mode: str = "TAKER",
) -> int:
    """Register a candidate strategy safely in TESTING status (idempotent by name)."""
    clean_name = name.strip()
    clean_tech = technique_name.strip()
    if not clean_name or not clean_tech:
        raise ValueError("Strategy name and technique_name are required.")
    if not isinstance(params, dict):
        raise ValueError("params must be a dictionary.")

    # Guard minimum risk sanity on candidate strategy parameters
    safe_params = dict(params)
    safe_params["atr_sl_mult"] = max(1.5, float(safe_params.get("atr_sl_mult", 1.5)))
    safe_params["tp1_rr"] = max(1.5, float(safe_params.get("tp1_rr", 1.5)))
    safe_params["tp2_rr"] = max(2.2, min(float(safe_params.get("tp2_rr", 2.5)), 4.0))

    now_iso = utc_now_iso()
    conn.execute(
        """
        INSERT OR IGNORE INTO shadow_strategies (
            name, technique_name, params_json, status, exec_mode, created_at
        ) VALUES (?, ?, ?, 'TESTING', ?, ?);
        """,
        (clean_name[:80], clean_tech[:120], json.dumps(safe_params, sort_keys=True), "MAKER" if str(exec_mode).upper() == "MAKER" else "TAKER", now_iso),
    )
    row = conn.execute(
        "SELECT id FROM shadow_strategies WHERE name = ? LIMIT 1;",
        (clean_name[:80],),
    ).fetchone()
    return int(row["id"]) if row is not None else 0


def open_shadow_trade(
    conn: sqlite3.Connection,
    strategy_id: int,
    signal: dict[str, Any],
    *,
    market_price: float,
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """Open an isolated virtual trade for a TESTING strategy (never touches A or B)."""
    now = datetime.now(timezone.utc) if now_dt is None else now_dt
    now_iso = now.isoformat(timespec="seconds")

    strat = conn.execute(
        "SELECT id, status, exec_mode FROM shadow_strategies WHERE id = ? LIMIT 1;",
        (int(strategy_id),),
    ).fetchone()
    if strat is None:
        return {"opened": False, "reason": "strategy_not_found"}
    if str(strat["status"]) != "TESTING":
        return {"opened": False, "reason": "strategy_not_testing"}

    symbol = str(signal.get("symbol", "")).upper().strip()
    side = str(signal.get("side", "")).upper().strip()
    if not symbol or side not in {"LONG", "SHORT"}:
        return {"opened": False, "reason": "invalid_signal"}

    if not (math.isfinite(market_price) and market_price > 0.0):
        return {"opened": False, "reason": "invalid_price"}

    try:
        sl = float(signal["stop_loss"])
        tp1 = float(signal["tp1"]) if signal.get("tp1") is not None else None
        tp2 = float(signal["tp2"]) if signal.get("tp2") is not None else None
    except (KeyError, TypeError, ValueError):
        return {"opened": False, "reason": "invalid_levels"}

    if side == "LONG" and not (0.0 < sl < market_price):
        return {"opened": False, "reason": "invalid_long_stop"}
    if side == "SHORT" and not (sl > market_price > 0.0):
        return {"opened": False, "reason": "invalid_short_stop"}

    open_count = int(
        conn.execute(
            "SELECT COUNT(*) FROM shadow_trades WHERE strategy_id = ? AND status IN ('OPEN', 'PARTIAL');",
            (strategy_id,),
        ).fetchone()[0]
    )
    if open_count >= MAX_OPEN_PER_STRATEGY:
        return {"opened": False, "reason": "max_shadow_open_reached"}

    dup_count = int(
        conn.execute(
            """
            SELECT COUNT(*) FROM shadow_trades
            WHERE strategy_id = ? AND symbol = ? AND status IN ('OPEN', 'PARTIAL');
            """,
            (strategy_id, symbol),
        ).fetchone()[0]
    )
    if dup_count > 0:
        return {"opened": False, "reason": "duplicate_shadow_symbol"}

    is_maker = ("exec_mode" in strat.keys() and str(strat["exec_mode"]).upper() == "MAKER")
    entry_fill = float(market_price) if is_maker else _fill_entry(float(market_price), side)
    qty = SHADOW_NOTIONAL / entry_fill
    entry_fee = qty * entry_fill * (MAKER_FEE_PCT if is_maker else TAKER_FEE_PCT)

    cur = conn.execute(
        """
        INSERT INTO shadow_trades (
            strategy_id, symbol, side, entry_price, stop_loss, tp1, tp2,
            qty, pnl, fees, status, opened_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?);
        """,
        (
            int(strategy_id),
            symbol,
            side,
            round(entry_fill, 8),
            sl,
            tp1,
            tp2,
            round(qty, 8),
            round(-entry_fee, 8),
            round(entry_fee, 8),
            now_iso,
        ),
    )
    return {
        "opened": True,
        "shadow_trade_id": int(cur.lastrowid or 0),
        "strategy_id": int(strategy_id),
        "symbol": symbol,
        "side": side,
        "entry_price": round(entry_fill, 8),
        "qty": round(qty, 8),
    }


def recompute_strategy_metrics(conn: sqlite3.Connection, strategy_id: int) -> dict[str, Any]:
    """Recompute win rate, net ROI %, profit factor, and max drawdown from closed shadow trades."""
    rows = conn.execute(
        """
        SELECT pnl FROM shadow_trades
        WHERE strategy_id = ? AND status = 'CLOSED'
        ORDER BY closed_at ASC, id ASC;
        """,
        (int(strategy_id),),
    ).fetchall()

    count = len(rows)
    if count == 0:
        conn.execute(
            """
            UPDATE shadow_strategies
            SET closed_trades = 0, win_rate = 0.0, net_roi_pct = 0.0,
                profit_factor = 0.0, max_drawdown_pct = 0.0
            WHERE id = ?;
            """,
            (int(strategy_id),),
        )
        return {
            "closed_trades": 0,
            "win_rate": 0.0,
            "net_roi_pct": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_pct": 0.0,
        }

    wins = 0
    gross_profit = 0.0
    gross_loss = 0.0
    total_pnl = 0.0
    equity = SHADOW_CAPITAL_BASE
    peak = SHADOW_CAPITAL_BASE
    max_dd = 0.0

    for r in rows:
        pnl = float(r["pnl"])
        total_pnl += pnl
        if pnl > 0.0:
            wins += 1
            gross_profit += pnl
        elif pnl < 0.0:
            gross_loss += abs(pnl)
        equity += pnl
        if equity > peak:
            peak = equity
        if peak > 0.0:
            dd = ((peak - equity) / peak) * 100.0
            if dd > max_dd:
                max_dd = dd

    win_rate = wins / count
    net_roi_pct = (total_pnl / SHADOW_CAPITAL_BASE) * 100.0
    if gross_loss > 0.0:
        pf = min(PROFIT_FACTOR_CAP, gross_profit / gross_loss)
    elif gross_profit > 0.0:
        pf = PROFIT_FACTOR_CAP
    else:
        pf = 0.0

    conn.execute(
        """
        UPDATE shadow_strategies
        SET closed_trades = ?, win_rate = ?, net_roi_pct = ?,
            profit_factor = ?, max_drawdown_pct = ?
        WHERE id = ?;
        """,
        (count, round(win_rate, 4), round(net_roi_pct, 4), round(pf, 4), round(max_dd, 4), int(strategy_id)),
    )
    return {
        "closed_trades": count,
        "win_rate": round(win_rate, 4),
        "net_roi_pct": round(net_roi_pct, 4),
        "profit_factor": round(pf, 4),
        "max_drawdown_pct": round(max_dd, 4),
    }


def manage_shadow_trades(
    conn: sqlite3.Connection,
    live_prices: dict[str, float],
    *,
    max_hold_hours: int = MAX_HOLD_HOURS,
    now_dt: datetime | None = None,
) -> list[dict[str, Any]]:
    """Manage open/partial shadow trades (SL first -> TP1 Profit Lock -> TP2 -> Time-Stop)."""
    now = datetime.now(timezone.utc) if now_dt is None else now_dt
    now_iso = now.isoformat(timespec="seconds")

    rows = conn.execute(
        """
        SELECT * FROM shadow_trades
        WHERE status IN ('OPEN', 'PARTIAL')
        ORDER BY id ASC;
        """
    ).fetchall()

    events: list[dict[str, Any]] = []
    touched_strategies: set[int] = set()

    for trade in rows:
        sym = str(trade["symbol"])
        price = live_prices.get(sym)
        if price is None or not (math.isfinite(price) and price > 0.0):
            continue

        tid = int(trade["id"])
        sid = int(trade["strategy_id"])
        side = str(trade["side"])
        entry_fill = float(trade["entry_price"])
        stop_loss = float(trade["stop_loss"])
        tp1 = float(trade["tp1"]) if trade["tp1"] is not None else None
        tp2 = float(trade["tp2"]) if trade["tp2"] is not None else None
        full_qty = float(trade["qty"])
        is_partial = str(trade["status"]) == "PARTIAL"
        rem_qty = (full_qty * 0.5) if is_partial else full_qty
        cur_pnl = float(trade["pnl"])
        cur_fees = float(trade["fees"])

        # 1) Stop-loss / Break-Even lock check first
        sl_hit = (price <= stop_loss) if side == "LONG" else (price >= stop_loss)
        if sl_hit:
            _sl_raw = (min(stop_loss, price) if side == "LONG" else max(stop_loss, price)) if not is_partial else stop_loss
            fill = _fill_exit(_sl_raw, side)
            exit_fee = rem_qty * fill * TAKER_FEE_PCT
            leg_net = _leg_gross(side, entry_fill, fill, rem_qty) - exit_fee
            total_pnl = cur_pnl + leg_net
            total_fees = cur_fees + exit_fee
            conn.execute(
                """
                UPDATE shadow_trades
                SET status = 'CLOSED', exit_price = ?, pnl = ?, fees = ?, closed_at = ?
                WHERE id = ?;
                """,
                (round(fill, 8), round(total_pnl, 8), round(total_fees, 8), now_iso, tid),
            )
            touched_strategies.add(sid)
            events.append(
                {
                    "shadow_trade_id": tid,
                    "strategy_id": sid,
                    "symbol": sym,
                    "event": "CLOSED",
                    "exit_reason": "BREAKEVEN_LOCK" if is_partial else "STOP_LOSS",
                    "pnl": round(total_pnl, 6),
                }
            )
            continue

        # 2) TP1 Profit Lock (closes 50%, moves SL to fee-covered Break-Even)
        if (not is_partial) and tp1 is not None:
            tp1_hit = (price >= tp1) if side == "LONG" else (price <= tp1)
            if tp1_hit:
                half_qty = full_qty * 0.5
                fill_tp1 = _fill_exit(tp1, side)
                exit_fee = half_qty * fill_tp1 * TAKER_FEE_PCT
                leg_net = _leg_gross(side, entry_fill, fill_tp1, half_qty) - exit_fee
                cur_pnl += leg_net
                cur_fees += exit_fee
                be_sl = _breakeven_stop(entry_fill, side)
                stop_loss = max(stop_loss, be_sl) if side == "LONG" else min(stop_loss, be_sl)
                rem_qty = half_qty
                is_partial = True
                conn.execute(
                    """
                    UPDATE shadow_trades
                    SET status = 'PARTIAL', stop_loss = ?, pnl = ?, fees = ?
                    WHERE id = ?;
                    """,
                    (round(stop_loss, 8), round(cur_pnl, 8), round(cur_fees, 8), tid),
                )
                events.append(
                    {
                        "shadow_trade_id": tid,
                        "strategy_id": sid,
                        "symbol": sym,
                        "event": "PROFIT_LOCKED",
                        "new_stop_loss": round(stop_loss, 8),
                    }
                )

        # 3) TP2 runner target
        if tp2 is not None:
            tp2_hit = (price >= tp2) if side == "LONG" else (price <= tp2)
            if tp2_hit:
                fill_tp2 = _fill_exit(tp2, side)
                exit_fee = rem_qty * fill_tp2 * TAKER_FEE_PCT
                leg_net = _leg_gross(side, entry_fill, fill_tp2, rem_qty) - exit_fee
                total_pnl = cur_pnl + leg_net
                total_fees = cur_fees + exit_fee
                conn.execute(
                    """
                    UPDATE shadow_trades
                    SET status = 'CLOSED', exit_price = ?, pnl = ?, fees = ?, closed_at = ?
                    WHERE id = ?;
                    """,
                    (round(fill_tp2, 8), round(total_pnl, 8), round(total_fees, 8), now_iso, tid),
                )
                touched_strategies.add(sid)
                events.append(
                    {
                        "shadow_trade_id": tid,
                        "strategy_id": sid,
                        "symbol": sym,
                        "event": "CLOSED",
                        "exit_reason": "TP2",
                        "pnl": round(total_pnl, 6),
                    }
                )
                continue

        # 4) Time-Stop on stale unlocked trade
        if not is_partial:
            opened_dt = _parse_iso(trade["opened_at"])
            if opened_dt is not None and (now - opened_dt) >= timedelta(hours=max(1, int(max_hold_hours))):
                fill = _fill_exit(price, side)
                exit_fee = rem_qty * fill * TAKER_FEE_PCT
                leg_net = _leg_gross(side, entry_fill, fill, rem_qty) - exit_fee
                total_pnl = cur_pnl + leg_net
                total_fees = cur_fees + exit_fee
                conn.execute(
                    """
                    UPDATE shadow_trades
                    SET status = 'CLOSED', exit_price = ?, pnl = ?, fees = ?, closed_at = ?
                    WHERE id = ?;
                    """,
                    (round(fill, 8), round(total_pnl, 8), round(total_fees, 8), now_iso, tid),
                )
                touched_strategies.add(sid)
                events.append(
                    {
                        "shadow_trade_id": tid,
                        "strategy_id": sid,
                        "symbol": sym,
                        "event": "CLOSED",
                        "exit_reason": "TIME_STOP",
                        "pnl": round(total_pnl, 6),
                    }
                )

    for sid in touched_strategies:
        recompute_strategy_metrics(conn, sid)
    return events


def evaluate_shadow_promotions(
    conn: sqlite3.Connection,
    *,
    min_trades: int = DEFAULT_MIN_TRADES,
    min_profit_factor: float = DEFAULT_MIN_PROFIT_FACTOR,
    max_drawdown_pct: float = DEFAULT_MAX_DRAWDOWN_PCT,
    now_dt: datetime | None = None,
    auto_promote: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """Promote winning TESTING strategies to Account A; archive failing ones with lessons."""
    now_iso = (datetime.now(timezone.utc) if now_dt is None else now_dt).isoformat(timespec="seconds")
    testing = conn.execute(
        "SELECT id, name, technique_name FROM shadow_strategies WHERE status = 'TESTING' ORDER BY id ASC;"
    ).fetchall()

    promoted: list[dict[str, Any]] = []
    archived: list[dict[str, Any]] = []
    still_testing: list[dict[str, Any]] = []

    for row in testing:
        sid = int(row["id"])
        name = str(row["name"])
        metrics = recompute_strategy_metrics(conn, sid)
        closed_cnt = int(metrics["closed_trades"])

        if closed_cnt < min_trades:
            still_testing.append({"id": sid, "name": name, **metrics})
            continue

        net_roi = float(metrics["net_roi_pct"])
        pf = float(metrics["profit_factor"])
        dd = float(metrics["max_drawdown_pct"])

        if net_roi > 0.0 and pf >= min_profit_factor and dd <= max_drawdown_pct:
            if not auto_promote:
                _rt = f"Ready for Owner review: {name}"
                _seen = conn.execute(
                    "SELECT 1 FROM research_notes WHERE source = 'shadow_ready' AND title = ? LIMIT 1;",
                    (_rt,),
                ).fetchone()
                if _seen is None:
                    conn.execute(
                        """
                        INSERT INTO research_notes (source, title, summary, lesson, created_at)
                        VALUES ('shadow_ready', ?, ?, ?, ?);
                        """,
                        (
                            _rt,
                            f"trades={closed_cnt}, roi={net_roi:.2f}%, pf={pf:.2f}, max_dd={dd:.2f}%",
                            "Passed Shadow Arena gate; waiting for manual Owner approval (auto-promote disabled).",
                            now_iso,
                        ),
                    )
                still_testing.append({"id": sid, "name": name, "ready_for_owner": True, **metrics})
                continue
            conn.execute(
                "UPDATE shadow_strategies SET status = 'PROMOTED', evaluated_at = ? WHERE id = ?;",
                (now_iso, sid),
            )
            conn.execute(
                """
                INSERT INTO research_notes (source, title, summary, lesson, created_at)
                VALUES ('shadow_promotion', ?, ?, ?, ?);
                """,
                (
                    f"Promoted {name} to Account A",
                    f"trades={closed_cnt}, roi={net_roi:.2f}%, pf={pf:.2f}, max_dd={dd:.2f}%",
                    "Passed strict Shadow Arena fee-adjusted gate; active for Account A training.",
                    now_iso,
                ),
            )
            promoted.append({"id": sid, "name": name, **metrics})
        else:
            reasons: list[str] = []
            if net_roi <= 0.0:
                reasons.append(f"non_positive_roi({net_roi:.2f}%)")
            if pf < min_profit_factor:
                reasons.append(f"low_pf({pf:.2f}<{min_profit_factor:.2f})")
            if dd > max_drawdown_pct:
                reasons.append(f"high_dd({dd:.2f}%>{max_drawdown_pct:.2f}%)")
            reason_str = ", ".join(reasons)
            conn.execute(
                "UPDATE shadow_strategies SET status = 'ARCHIVED', evaluated_at = ? WHERE id = ?;",
                (now_iso, sid),
            )
            conn.execute(
                """
                INSERT INTO research_notes (source, title, summary, lesson, created_at)
                VALUES ('shadow_archived', ?, ?, ?, ?);
                """,
                (
                    f"Archived {name} (failed Shadow gate)",
                    f"trades={closed_cnt}, roi={net_roi:.2f}%, pf={pf:.2f}, max_dd={dd:.2f}%",
                    f"Rejected due to {reason_str}. Do not deploy to Account A.",
                    now_iso,
                ),
            )
            archived.append({"id": sid, "name": name, "reason": reason_str, **metrics})

    return {"promoted": promoted, "archived": archived, "still_testing": still_testing}


def get_promoted_strategies(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Return all PROMOTED strategies ready for Account A signal scanning."""
    rows = conn.execute(
        """
        SELECT id, name, technique_name, params_json, exec_mode
        FROM shadow_strategies
        WHERE status = 'PROMOTED'
        ORDER BY id ASC;
        """
    ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        try:
            params = json.loads(r["params_json"]) if r["params_json"] else {}
        except ValueError:
            params = {}
        out.append(
            {
                "id": int(r["id"]),
                "name": str(r["name"]),
                "technique_name": str(r["technique_name"]),
                "params": params if isinstance(params, dict) else {},
                "exec_mode": str(r["exec_mode"] or "TAKER") if "exec_mode" in r.keys() else "TAKER",
            }
        )
    return out
