"""Paper trade lifecycle manager: open, Profit Lock, ATR Trail, Time-Stop, exact PnL.

Accounting invariant (exact penny reconciliation):
- On open:   cash -= entry_fee, realized_pnl = -entry_fee, fees_paid = entry_fee
- On close:  leg_net = leg_gross - exit_fee; cash += leg_net; realized_pnl += leg_net
- Always:    accounts.cash == start_balance + SUM(trades.realized_pnl)
"""

from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any

from app.core.database import today_in_timezone, utc_now_iso
from app.engine.intel import count_crossed_funding_windows
from app.engine.risk_engine import (
    MAKER_FEE_PCT,
    SLIPPAGE_PCT,
    TAKER_FEE_PCT,
    evaluate_order_risk,
    get_risk_profile,
)

DEFAULT_PARTIAL_CLOSE_PCT = 0.5
DEFAULT_TRAIL_ATR_MULT = 1.3
DEFAULT_MAX_HOLD_HOURS = 18
MAX_LOCKED_RUNNER_HOURS = 30


def trade_timeframe(strategy_name: str | None, timeframe: str | None = None) -> str:
    """Single source of truth for a trade timeframe: '1d' | '4h' | '1h' | '15m'."""
    tf = str(timeframe or "").lower().strip()
    if tf in ("1d", "4h", "1h", "15m"):
        return tf
    sn = str(strategy_name or "").lower()
    if "@1d" in sn or "_1d_" in sn or "_daily_" in sn or sn.endswith("_daily"):
        return "1d"
    if "@1h" in sn or "_1h_" in sn:
        return "1h"
    if "@4h" in sn or "_4h_" in sn:
        return "4h"
    return "15m"


def load_partial_pct_map(conn: sqlite3.Connection, strategy_names: list[str]) -> dict[str, float]:
    names = sorted({str(n) for n in strategy_names if n})
    if not names:
        return {}
    try:
        rows = conn.execute(
            f"SELECT name, params_json FROM shadow_strategies WHERE name IN ({','.join('?' for _ in names)});", names
        ).fetchall()
    except sqlite3.Error:
        return {}
    out: dict[str, float] = {}
    for r in rows:
        try:
            p = json.loads(r["params_json"] or "{}")
            if isinstance(p, dict) and p.get("partial_close_pct") is not None:
                out[str(r["name"])] = max(0.0, min(0.9, float(p["partial_close_pct"])))
        except (TypeError, ValueError):
            continue
    return out


def _fill_entry(raw_price: float, side: str) -> float:
    return raw_price * (1.0 + SLIPPAGE_PCT) if side == "LONG" else raw_price * (1.0 - SLIPPAGE_PCT)


def _fill_exit(raw_price: float, side: str) -> float:
    return raw_price * (1.0 - SLIPPAGE_PCT) if side == "LONG" else raw_price * (1.0 + SLIPPAGE_PCT)


def _breakeven_stop(entry_fill: float, side: str) -> float:
    buffer_pct = (2.0 * TAKER_FEE_PCT) + SLIPPAGE_PCT
    return entry_fill * (1.0 + buffer_pct) if side == "LONG" else entry_fill * (1.0 - buffer_pct)


def _leg_gross_pnl(side: str, entry_fill: float, exit_fill: float, qty: float) -> float:
    return (exit_fill - entry_fill) * qty if side == "LONG" else (entry_fill - exit_fill) * qty


def _parse_iso(ts_str: str | None) -> datetime | None:
    if not ts_str:
        return None
    try:
        dt = datetime.fromisoformat(ts_str)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def maybe_reset_daily_counters(
    conn: sqlite3.Connection,
    account_id: str,
    *,
    tz_name: str = "Asia/Karachi",
    current_day: str | None = None,
    now_dt: datetime | None = None,
) -> bool:
    """Reset daily_loss_used when the trading day rolls over (active cooldown survives)."""
    acct = account_id.upper().strip()
    day = current_day if current_day is not None else today_in_timezone(tz_name)
    row = conn.execute(
        "SELECT trading_day, paused_until FROM accounts WHERE id = ? LIMIT 1;",
        (acct,),
    ).fetchone()
    if row is None or str(row["trading_day"]) == day:
        return False
    now = datetime.now(timezone.utc) if now_dt is None else now_dt
    pu = _parse_iso(row["paused_until"])
    if pu is not None and pu > now:
        conn.execute(
            "UPDATE accounts SET daily_loss_used = 0.0, trading_day = ?, updated_at = ? WHERE id = ?;",
            (day, utc_now_iso(), acct),
        )
        return True
    conn.execute(
        """
        UPDATE accounts
        SET daily_loss_used = 0.0, consecutive_losses = 0, paused_until = NULL, trading_day = ?, updated_at = ?
        WHERE id = ?;
        """,
        (day, utc_now_iso(), acct),
    )
    return True


def _load_coin_filters(conn: sqlite3.Connection, symbol: str) -> dict[str, float | None]:
    row = conn.execute(
        "SELECT tick_size, step_size, min_qty, min_notional FROM coins WHERE symbol = ? LIMIT 1;",
        (symbol.upper().strip(),),
    ).fetchone()
    if row is None:
        return {}
    return {
        "tick_size": row["tick_size"],
        "step_size": row["step_size"],
        "min_qty": row["min_qty"],
        "min_notional": row["min_notional"],
    }


def open_paper_trade(
    conn: sqlite3.Connection,
    account_id: str,
    signal: dict[str, Any],
    *,
    market_price: float,
    signal_id: int | None = None,
    vault_approved: bool = False,
    exec_mode: str = "TAKER",
    fear_greed: int | None = None,
    allow_fast_track: bool = False,
    now_dt: datetime | None = None,
    tz_name: str = "Asia/Karachi",
) -> dict[str, Any]:
    """Validate via Risk Engine and open an isolated paper trade inside an open transaction."""
    now = datetime.now(timezone.utc) if now_dt is None else now_dt
    now_iso = now.isoformat(timespec="seconds")
    acct = account_id.upper().strip()
    maybe_reset_daily_counters(conn, acct, tz_name=tz_name, current_day=now.date().isoformat() if tz_name == "UTC" else None, now_dt=now)

    symbol = str(signal.get("symbol", "")).upper().strip()
    filters = _load_coin_filters(conn, symbol)
    check = evaluate_order_risk(
        conn,
        acct,
        signal,
        entry_price=market_price,
        coin_filters=filters,
        vault_approved=vault_approved,
        exec_mode=exec_mode,
        fear_greed=fear_greed,
        allow_fast_track=allow_fast_track,
        now_dt=now,
    )
    if not check["approved"]:
        return {"opened": False, "reason": check["reason"]}

    side = str(check["side"])
    qty = float(check["qty"])
    _is_maker = str(exec_mode).upper() == "MAKER"
    entry_fill = float(market_price) if _is_maker else _fill_entry(float(market_price), side)
    entry_fee = qty * entry_fill * (MAKER_FEE_PCT if _is_maker else TAKER_FEE_PCT)

    sl = float(signal["stop_loss"])
    _sdist = abs(entry_fill - sl)
    _sp = signal.get("params") if isinstance(signal.get("params"), dict) else {}
    _tp1_rr = max(1.5, float(_sp.get("tp1_rr", 1.5)))
    _tp2_rr = max(2.2, min(float(_sp.get("tp2_rr", signal.get("rr") or 2.6)), 6.5))
    _tp1_rr = min(_tp1_rr, _tp2_rr - 0.5)
    if _sdist > 0.0:
        tp1 = round((entry_fill + _tp1_rr * _sdist) if side == "LONG" else (entry_fill - _tp1_rr * _sdist), 8)
        tp2 = round((entry_fill + _tp2_rr * _sdist) if side == "LONG" else (entry_fill - _tp2_rr * _sdist), 8)
    else:
        tp1 = float(signal["tp1"]) if signal.get("tp1") is not None else None
        tp2 = float(signal["tp2"]) if signal.get("tp2") is not None else None
    _tick_raw = filters.get("tick_size")
    if _tick_raw is not None:
        import math as _m_tk
        _tick_f = float(_tick_raw)
        if _m_tk.isfinite(_tick_f) and _tick_f > 0.0:
            from decimal import Decimal as _Dec, ROUND_HALF_UP as _RHU
            _td = _Dec(str(_tick_f))
            def _snap_tk(_px):
                if _px is None or not _m_tk.isfinite(float(_px)) or float(_px) <= 0.0:
                    return _px
                _v = float((_Dec(str(float(_px))) / _td).quantize(_Dec("1"), rounding=_RHU) * _td)
                return _v if _v > 0.0 else float(_px)
            _sl_s = _snap_tk(sl)
            if _sl_s is not None and ((side == "LONG" and _sl_s < entry_fill) or (side == "SHORT" and _sl_s > entry_fill)):
                sl = _sl_s
            tp1 = _snap_tk(tp1)
            tp2 = _snap_tk(tp2)

    cur = conn.execute(
        """
        INSERT INTO trades (
            account_id, signal_id, symbol, side, status,
            qty, remaining_qty, entry_price, stop_loss, initial_stop_loss,
            tp1, tp2, realized_pnl, fees_paid, profit_locked,
            trailing_stop, strategy_name, technique_name, regime, opened_at, timeframe
        ) VALUES (?, ?, ?, ?, 'OPEN', ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, ?, ?, ?, ?, ?)
        """,
        (
            acct,
            signal_id,
            symbol,
            side,
            qty,
            qty,
            round(entry_fill, 8),
            sl,
            sl,
            tp1,
            tp2,
            round(-entry_fee, 8),
            round(entry_fee, 8),
            str(signal.get("strategy_name", "")),
            str(signal.get("technique_name", "")),
            str(signal.get("regime", "")),
            now_iso,
            trade_timeframe(str(signal.get("strategy_name", "")), str(signal.get("timeframe") or (_sp or {}).get("interval") or "")),
        ),
    )
    trade_id = int(cur.lastrowid or 0)

    conn.execute(
        "UPDATE accounts SET cash = cash - ?, updated_at = ? WHERE id = ?;",
        (entry_fee, now_iso, acct),
    )
    if signal_id is not None:
        conn.execute(
            "UPDATE signals SET status = 'EXECUTED' WHERE id = ? AND account_id = ?;",
            (signal_id, acct),
        )

    return {
        "opened": True,
        "trade_id": trade_id,
        "account_id": acct,
        "symbol": symbol,
        "side": side,
        "qty": qty,
        "entry_price": round(entry_fill, 8),
        "stop_loss": sl,
        "tp1": tp1,
        "tp2": tp2,
        "entry_fee": round(entry_fee, 6),
        "risk_usd": check["risk_usd"],
        "fee_drag_pct": check["fee_drag_pct"],
    }


def _apply_close_stats(
    conn: sqlite3.Connection,
    account_id: str,
    total_trade_pnl: float,
    now: datetime,
) -> bool:
    """Update daily_loss_used, consecutive_losses, and cooldown pause on trade close."""
    profile = get_risk_profile(account_id)
    now_iso = now.isoformat(timespec="seconds")
    row = conn.execute(
        "SELECT daily_loss_used, consecutive_losses, paused_until FROM accounts WHERE id = ? LIMIT 1;",
        (profile.account_id,),
    ).fetchone()
    if row is None:
        return False

    daily_used = float(row["daily_loss_used"])
    consec = int(row["consecutive_losses"])
    paused_until = row["paused_until"]
    triggered_pause = False

    if total_trade_pnl < 0.0:
        daily_used += abs(total_trade_pnl)
        consec += 1
        if consec >= profile.cooldown_losses:
            paused_until = (now + timedelta(hours=profile.cooldown_hours)).isoformat(timespec="seconds")
            triggered_pause = True
    elif total_trade_pnl > 0.0:
        consec = 0

    conn.execute(
        """
        UPDATE accounts
        SET daily_loss_used = ?, consecutive_losses = ?, paused_until = ?, updated_at = ?
        WHERE id = ?;
        """,
        (round(daily_used, 8), consec, paused_until, now_iso, profile.account_id),
    )
    return triggered_pause


def _finalize_trade_close(
    conn: sqlite3.Connection,
    trade: sqlite3.Row,
    *,
    raw_exit_price: float,
    exit_reason: str,
    now: datetime,
) -> dict[str, Any]:
    now_iso = now.isoformat(timespec="seconds")
    acct = str(trade["account_id"])
    side = str(trade["side"])
    entry_fill = float(trade["entry_price"])
    rem_qty = float(trade["remaining_qty"])
    exit_fill = _fill_exit(raw_exit_price, side)
    exit_fee = rem_qty * exit_fill * TAKER_FEE_PCT
    leg_net = _leg_gross_pnl(side, entry_fill, exit_fill, rem_qty) - exit_fee

    total_pnl = float(trade["realized_pnl"]) + leg_net
    total_fees = float(trade["fees_paid"]) + exit_fee

    conn.execute(
        """
        UPDATE trades
        SET status = 'CLOSED', remaining_qty = 0.0, exit_price = ?,
            realized_pnl = ?, fees_paid = ?, exit_reason = ?, closed_at = ?
        WHERE id = ? AND account_id = ?;
        """,
        (round(exit_fill, 8), round(total_pnl, 8), round(total_fees, 8), exit_reason, now_iso, trade["id"], acct),
    )
    conn.execute(
        "UPDATE accounts SET cash = cash + ?, updated_at = ? WHERE id = ?;",
        (leg_net, now_iso, acct),
    )
    paused = _apply_close_stats(conn, acct, total_pnl, now)

    return {
        "trade_id": int(trade["id"]),
        "account_id": acct,
        "symbol": str(trade["symbol"]),
        "side": side,
        "event": "CLOSED",
        "exit_reason": exit_reason,
        "exit_price": round(exit_fill, 8),
        "realized_pnl": round(total_pnl, 6),
        "fees_paid": round(total_fees, 6),
        "cooldown_triggered": paused,
    }


def _settle_funding_for_trade(
    conn: sqlite3.Connection,
    trade: sqlite3.Row,
    *,
    mark_price: float,
    funding_rate: float,
    interval_hours: int = 8,
    now: datetime,
    now_iso: str,
) -> tuple[sqlite3.Row, dict[str, Any] | None]:
    """Idempotently settle crossed 8h UTC Binance funding windows (00:00, 08:00, 16:00)."""
    if not (math.isfinite(funding_rate) and funding_rate != 0.0 and mark_price > 0.0):
        return trade, None
    keys = set(trade.keys())
    ref_dt = _parse_iso(trade["last_funding_at"] if "last_funding_at" in keys else None) or _parse_iso(trade["opened_at"])
    if ref_dt is None:
        return trade, None
    periods, last_slot = count_crossed_funding_windows(ref_dt, now, interval_hours=interval_hours)
    rem_qty = float(trade["remaining_qty"])
    if periods <= 0 or last_slot is None or rem_qty <= 0.0:
        return trade, None
    side = str(trade["side"]).upper()
    notional = rem_qty * mark_price
    delta = (-notional * funding_rate * periods) if side == "LONG" else (notional * funding_rate * periods)
    prev_fp = float(trade["funding_paid"] or 0.0) if "funding_paid" in keys else 0.0
    acct = str(trade["account_id"])
    conn.execute(
        "UPDATE trades SET realized_pnl = ?, funding_paid = ?, last_funding_at = ? WHERE id = ? AND account_id = ?;",
        (round(float(trade["realized_pnl"]) + delta, 8), round(prev_fp - delta, 8), last_slot.isoformat(timespec="seconds"), trade["id"], acct),
    )
    conn.execute("UPDATE accounts SET cash = cash + ?, updated_at = ? WHERE id = ?;", (delta, now_iso, acct))
    updated = conn.execute("SELECT * FROM trades WHERE id = ? LIMIT 1;", (trade["id"],)).fetchone()
    return (updated if updated is not None else trade), {
        "trade_id": int(trade["id"]), "account_id": acct, "symbol": str(trade["symbol"]),
        "side": side, "event": "FUNDING_SETTLED", "periods": periods, "funding_delta": round(delta, 6),
    }


def refresh_account_equity(
    conn: sqlite3.Connection,
    account_id: str,
    live_prices: dict[str, float],
    *,
    record_snapshot: bool = False,
    now_iso: str | None = None,
) -> dict[str, float]:
    """Recompute equity = cash + unrealized PnL across open trades for one account."""
    acct = account_id.upper().strip()
    ts = utc_now_iso() if now_iso is None else now_iso
    acc_row = conn.execute(
        "SELECT cash FROM accounts WHERE id = ? LIMIT 1;",
        (acct,),
    ).fetchone()
    if acc_row is None:
        raise ValueError(f"Account {acct!r} not found")

    cash = float(acc_row["cash"])
    open_rows = conn.execute(
        """
        SELECT symbol, side, entry_price, remaining_qty
        FROM trades WHERE account_id = ? AND status IN ('OPEN', 'PARTIAL');
        """,
        (acct,),
    ).fetchall()

    unrealized = 0.0
    for r in open_rows:
        px = live_prices.get(str(r["symbol"]))
        if px is None or not (math.isfinite(px) and px > 0.0):
            _cp = conn.execute("SELECT last_price FROM coins WHERE symbol = ? LIMIT 1;", (str(r["symbol"]),)).fetchone()
            px = float(_cp["last_price"]) if (_cp is not None and _cp["last_price"]) else None
            if px is None or not (math.isfinite(px) and px > 0.0):
                continue
        unrealized += _leg_gross_pnl(str(r["side"]), float(r["entry_price"]), float(px), float(r["remaining_qty"]))

    equity = cash + unrealized
    conn.execute(
        "UPDATE accounts SET equity = ?, updated_at = ? WHERE id = ?;",
        (round(equity, 8), ts, acct),
    )
    if record_snapshot:
        conn.execute(
            """
            INSERT INTO equity_snapshots (account_id, equity, cash, unrealized_pnl, recorded_at)
            VALUES (?, ?, ?, ?, ?);
            """,
            (acct, round(equity, 8), round(cash, 8), round(unrealized, 8), ts),
        )
    return {
        "cash": round(cash, 6),
        "unrealized_pnl": round(unrealized, 6),
        "equity": round(equity, 6),
    }


def manage_open_trades(
    conn: sqlite3.Connection,
    account_id: str,
    live_prices: dict[str, float],
    *,
    atr_map: dict[str, float] | None = None,
    funding_map: dict[str, float] | None = None,
    funding_interval_map: dict[str, int] | None = None,
    mark_price_map: dict[str, float] | None = None,
    exit_signals: dict[str, str] | None = None,
    partial_close_pct: float = DEFAULT_PARTIAL_CLOSE_PCT,
    trail_atr_mult: float = DEFAULT_TRAIL_ATR_MULT,
    max_hold_hours: int = DEFAULT_MAX_HOLD_HOURS,
    record_snapshot: bool = False,
    now_dt: datetime | None = None,
) -> list[dict[str, Any]]:
    """Run hard SL, Profit Lock (50% + Break-Even), ATR Trailing Stop, and Time-Stop."""
    acct = account_id.upper().strip()
    now = datetime.now(timezone.utc) if now_dt is None else now_dt
    now_iso = now.isoformat(timespec="seconds")
    partial_pct = max(0.1, min(0.9, float(partial_close_pct)))
    atrs = atr_map or {}
    fundings = funding_map or {}
    f_intervals = funding_interval_map or {}
    active_exits = exit_signals or {}

    rows = conn.execute(
        """
        SELECT * FROM trades
        WHERE account_id = ? AND status IN ('OPEN', 'PARTIAL')
        ORDER BY id ASC;
        """,
        (acct,),
    ).fetchall()

    events: list[dict[str, Any]] = []
    _pmap = load_partial_pct_map(conn, [str(r["strategy_name"] or "") for r in rows])

    for trade in rows:
        sym = str(trade["symbol"])
        price = live_prices.get(sym)
        _price_ok = price is not None and math.isfinite(price) and price > 0.0
        _mp = float(mark_price_map.get(sym) or 0.0) if mark_price_map else 0.0
        if _mp > 0.0:
            _l_side = str(trade["side"])
            _l_ent = float(trade["entry_price"])
            _liq_dist = (1.0 / 5.0) - 0.02
            _liq_px = _l_ent * (1.0 - _liq_dist) if _l_side == "LONG" else _l_ent * (1.0 + _liq_dist)
            _mp_ok = (not _price_ok) or (abs(_mp - float(price)) / float(price) <= 0.35)
            if _mp_ok and ((_l_side == "LONG" and _mp <= _liq_px) or (_l_side == "SHORT" and _mp >= _liq_px)):
                _cap_px = max(_mp, _l_ent * (1.0 - 0.198)) if _l_side == "LONG" else min(_mp, _l_ent * (1.0 + 0.198))
                events.append(_finalize_trade_close(conn, trade, raw_exit_price=_cap_px, exit_reason="LIQUIDATION", now=now))
                continue
        if not _price_ok:
            continue
        if sym in fundings:
            _f_mp = _mp if (_mp > 0.0 and abs(_mp - float(price)) / float(price) <= 0.35) else float(price)
            trade, f_ev = _settle_funding_for_trade(conn, trade, mark_price=_f_mp, funding_rate=float(fundings[sym]), interval_hours=int(f_intervals.get(sym, 8)), now=now, now_iso=now_iso)
            if f_ev is not None:
                events.append(f_ev)

        side = str(trade["side"])
        entry_fill = float(trade["entry_price"])
        stop_loss = float(trade["stop_loss"])
        tp1 = float(trade["tp1"]) if trade["tp1"] is not None else None
        tp2 = float(trade["tp2"]) if trade["tp2"] is not None else None
        profit_locked = int(trade["profit_locked"]) == 1
        trailing_stop = float(trade["trailing_stop"]) if trade["trailing_stop"] is not None else None
        rem_qty = float(trade["remaining_qty"])

        # 1) HARD STOP-LOSS CHECK FIRST (never loosens, never skipped)
        sl_hit = (price <= stop_loss) if side == "LONG" else (price >= stop_loss)
        if sl_hit:
            if trailing_stop is not None:
                reason = "TRAILING_STOP"
            elif profit_locked:
                reason = "BREAKEVEN_LOCK"
            elif (side == "LONG" and stop_loss > entry_fill) or (side == "SHORT" and stop_loss < entry_fill):
                reason = "PROFIT_LOCK_BE"
            else:
                reason = "STOP_LOSS"
            _sl_raw = min(stop_loss, price) if side == "LONG" else max(stop_loss, price)
            events.append(_finalize_trade_close(conn, trade, raw_exit_price=_sl_raw, exit_reason=reason, now=now))
            continue

        # 2) TP1 PROFIT LOCK (partial close + move SL to fee-covered Break-Even)
        _tf_row = trade["timeframe"] if "timeframe" in trade.keys() else None
        _tf_t = trade_timeframe(trade["strategy_name"], _tf_row)
        _pp = _pmap.get(str(trade["strategy_name"] or ""), partial_pct)
        _skip_partial = (_tf_t == "1d") or _pp <= 0.0
        if not profit_locked and not _skip_partial and tp1 is not None:
            tp1_hit = (price >= tp1) if side == "LONG" else (price <= tp1)
            _cq_try = rem_qty * max(0.1, min(0.9, _pp))
            _p_row = conn.execute("SELECT step_size, min_qty FROM coins WHERE symbol = ? LIMIT 1;", (sym,)).fetchone()
            _p_step = float(_p_row["step_size"] or 0.0) if _p_row else 0.0
            _p_minq = float(_p_row["min_qty"] or 0.0) if _p_row else 0.0
            if _p_step > 0.0:
                from app.engine.risk_engine import round_step_down as _rsd
                _cq_try = _rsd(_cq_try, _p_step)
            _nr_try = max(0.0, min(float(trade["qty"]), rem_qty - _cq_try))
            _part_ok = _cq_try > 0.0 and (_p_minq <= 0.0 or (_cq_try >= _p_minq and _nr_try >= _p_minq))
            if tp1_hit and _part_ok:
                close_qty = _cq_try
                new_rem = _nr_try
                exit_fill = _fill_exit(tp1, side)
                exit_fee = close_qty * exit_fill * TAKER_FEE_PCT
                leg_net = _leg_gross_pnl(side, entry_fill, exit_fill, close_qty) - exit_fee

                new_realized = float(trade["realized_pnl"]) + leg_net
                new_fees = float(trade["fees_paid"]) + exit_fee
                be_sl = _breakeven_stop(entry_fill, side)
                new_sl = max(stop_loss, be_sl) if side == "LONG" else min(stop_loss, be_sl)

                conn.execute(
                    """
                    UPDATE trades
                    SET status = 'PARTIAL', remaining_qty = ?, stop_loss = ?,
                        realized_pnl = ?, fees_paid = ?, profit_locked = 1
                    WHERE id = ? AND account_id = ?;
                    """,
                    (round(new_rem, 8), round(new_sl, 8), round(new_realized, 8), round(new_fees, 8), trade["id"], acct),
                )
                conn.execute(
                    "UPDATE accounts SET cash = cash + ?, updated_at = ? WHERE id = ?;",
                    (leg_net, now_iso, acct),
                )
                profit_locked = True
                stop_loss = new_sl
                rem_qty = new_rem
                # Reload updated row slice for any immediate TP2 check below
                trade = conn.execute(
                    "SELECT * FROM trades WHERE id = ? LIMIT 1;",
                    (trade["id"],),
                ).fetchone()
                events.append(
                    {
                        "trade_id": int(trade["id"]),
                        "account_id": acct,
                        "symbol": sym,
                        "side": side,
                        "event": "PROFIT_LOCKED",
                        "partial_exit_price": round(exit_fill, 8),
                        "new_stop_loss": round(new_sl, 8),
                        "realized_pnl": round(new_realized, 6),
                    }
                )

        # 3) TP2 RUNNER CLOSE
        if tp2 is not None and rem_qty > 0.0:
            tp2_hit = (price >= tp2) if side == "LONG" else (price <= tp2)
            if tp2_hit:
                events.append(_finalize_trade_close(conn, trade, raw_exit_price=tp2, exit_reason="TP2", now=now))
                continue

        # 4) ATR TRAILING STOP (ratchets forward ONLY once profit is locked)
        _atr_raw = atrs.get(f"{sym}:{_tf_t}") if _tf_t != "15m" else (atrs.get(f"{sym}:15m") or atrs.get(sym))
        if profit_locked and _atr_raw is not None:
            atr_val = float(_atr_raw)
            if math.isfinite(atr_val) and atr_val > 0.0:
                candidate = (price - trail_atr_mult * atr_val) if side == "LONG" else (price + trail_atr_mult * atr_val)
                improved = (candidate > stop_loss) if side == "LONG" else (candidate < stop_loss)
                if improved:
                    conn.execute(
                        """
                        UPDATE trades SET stop_loss = ?, trailing_stop = ?
                        WHERE id = ? AND account_id = ?;
                        """,
                        (round(candidate, 8), round(candidate, 8), trade["id"], acct),
                    )
                    events.append(
                        {
                            "trade_id": int(trade["id"]),
                            "account_id": acct,
                            "symbol": sym,
                            "side": side,
                            "event": "TRAIL_UPDATED",
                            "new_stop_loss": round(candidate, 8),
                        }
                    )
                    stop_loss = round(candidate, 8)
                    trailing_stop = stop_loss

        # 4b) ACTIVE EXIT GUARDIAN (SMART_EXIT + BTC_PROTECT_EXIT + LOCK_1.0R)
        _isl_g = float(trade["initial_stop_loss"] or stop_loss) if "initial_stop_loss" in trade.keys() else stop_loss
        _idist_g = abs(entry_fill - _isl_g)
        _ext_reason = active_exits.get(f"{acct}:{trade['id']}") or active_exits.get(sym)
        if _ext_reason in ("SMART_REVERSAL", "TREND_FLIP_EXIT", "BTC_PROTECT_EXIT") and rem_qty > 0.0:
            events.append(_finalize_trade_close(conn, trade, raw_exit_price=price, exit_reason=_ext_reason, now=now))
            continue
        if _idist_g > 0.0 and _tf_t != "1d":
            _rnow_g = ((price - entry_fill) if side == "LONG" else (entry_fill - price)) / _idist_g
            _fpaid = float(trade["funding_paid"] or 0.0) if "funding_paid" in trade.keys() else 0.0
            _cost_per_u = entry_fill * (MAKER_FEE_PCT + TAKER_FEE_PCT + SLIPPAGE_PCT) + (abs(_fpaid) / max(float(trade["qty"] or 1.0), 1e-9))
            _lock_off = None
            if _rnow_g >= 3.0:
                _lock_off = max(2.0 * _idist_g, _cost_per_u * 1.4)
            elif _rnow_g >= 2.0:
                _lock_off = max(1.0 * _idist_g, _cost_per_u * 1.4)
            elif not profit_locked and _rnow_g >= 1.0:
                _lock_off = max(0.50 * _idist_g, _cost_per_u * 1.4)
            if _lock_off is not None:
                _soft_sl = round((entry_fill + _lock_off) if side == "LONG" else (entry_fill - _lock_off), 8)
                _cur_sl = round(float(stop_loss), 8)
                _eps = max(entry_fill * 1e-5, 1e-8)
                _better = ((_soft_sl - _cur_sl) > _eps) if side == "LONG" else ((_cur_sl - _soft_sl) > _eps)
                if _better:
                    conn.execute(
                        "UPDATE trades SET stop_loss = ? WHERE id = ? AND account_id = ?;",
                        (_soft_sl, trade["id"], acct),
                    )
                    stop_loss = _soft_sl
                    events.append({
                        "trade_id": int(trade["id"]), "account_id": acct, "symbol": sym, "side": side,
                        "event": "SOFT_LOCKED", "new_stop_loss": stop_loss,
                    })

        # 5) TIME-STOP (20h unlocked / 48h stalled runner)
        opened_dt = _parse_iso(trade["opened_at"])
        if opened_dt is not None:
            age = now - opened_dt
            _eff_h = 1080 if _tf_t == "1d" else (36 if _tf_t == "4h" else max(1, int(max_hold_hours)))
            _eff_r = 1080 if _eff_h == 1080 else (48 if _eff_h == 36 else MAX_LOCKED_RUNNER_HOURS)
            if not profit_locked and _eff_h < 36 and age >= timedelta(hours=10):
                _isl = float(trade["initial_stop_loss"] or stop_loss) if "initial_stop_loss" in trade.keys() else stop_loss
                _idist = abs(entry_fill - _isl)
                if _idist > 0.0:
                    _rnow = ((price - entry_fill) if side == "LONG" else (entry_fill - price)) / _idist
                    if _rnow <= 0.10:
                        events.append(_finalize_trade_close(conn, trade, raw_exit_price=price, exit_reason="MOMENTUM_DECAY", now=now))
                        continue
            if (not profit_locked and age >= timedelta(hours=_eff_h)) or (profit_locked and age >= timedelta(hours=_eff_r)):
                events.append(_finalize_trade_close(conn, trade, raw_exit_price=price, exit_reason="TIME_STOP", now=now))

    refresh_account_equity(conn, acct, live_prices, record_snapshot=record_snapshot, now_iso=now_iso)
    return events
