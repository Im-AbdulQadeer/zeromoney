"""Midnight 12:00 AM PKT dual-account report generator (Viewer-safe + Owner details)."""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.core.database import utc_now_iso

PKT_FALLBACK_TZ = timezone(timedelta(hours=5), name="PKT")

EXIT_REASON_TEXT: dict[str, str] = {
    "TP2": "Reached full runner target (TP2) after locking partial profits.",
    "TRAILING_STOP": "Locked profit captured by dynamic ATR trailing stop.",
    "BREAKEVEN_LOCK": "Closed at fee-covered break-even after TP1 Profit Lock.",
    "STOP_LOSS": "Cut cleanly by mandatory Stop-Loss to protect capital.",
    "TIME_STOP": "Closed stale trade after max holding window with no follow-through.",
    "MOMENTUM_DECAY": "Closed stalled intraday trade early after 10h with no follow-through.",
    "SMART_REVERSAL": "Active Exit Guardian banked profit on closed-candle EMA20 reversal.",
    "TREND_FLIP_EXIT": "Active Exit Guardian cut trade early after EMA20/EMA50 trend flipped.",
    "BTC_PROTECT_EXIT": "Active Exit Guardian banked profit when BTC Leader Gate flipped adverse.",
    "PROFIT_LOCK_BE": "Closed at +0.10R Profit Protection lock after reaching +1.0R peak.",
}


def get_tz(tz_name: str = "Asia/Karachi"):
    try:
        return ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        return PKT_FALLBACK_TZ if tz_name == "Asia/Karachi" else timezone.utc


def public_exit_label(exit_reason: str | None, realized_pnl: float | None = None) -> tuple[str, str]:
    """Neutral, technique-free (code, explanation) for Viewer APIs."""
    if not exit_reason:
        return ("", "")
    if realized_pnl is not None:
        val = float(realized_pnl)
        if val > 0.05:
            return ("CLOSED_PROFIT", "Closed in profit.")
        if val < -0.05:
            return ("CLOSED_LOSS", "Closed with controlled loss.")
        return ("CLOSED_FLAT", "Closed near entry price.")
    return ("CLOSED", "Position closed.")


def explain_exit_reason(exit_reason: str | None) -> str:
    key = str(exit_reason or "").upper().strip()
    return EXIT_REASON_TEXT.get(key, "Closed per automated risk management rules.")


def pkt_day_bounds_utc_iso(report_date_str: str, tz_name: str = "Asia/Karachi") -> tuple[str, str]:
    """Return inclusive/exclusive UTC ISO bounds for a PKT calendar day."""
    tz = get_tz(tz_name)
    d = date.fromisoformat(report_date_str)
    start_local = datetime(d.year, d.month, d.day, 0, 0, 0, tzinfo=tz)
    end_local = start_local + timedelta(days=1)
    return (
        start_local.astimezone(timezone.utc).isoformat(timespec="seconds"),
        end_local.astimezone(timezone.utc).isoformat(timespec="seconds"),
    )


def _format_trade_highlight(row: sqlite3.Row | None, usd_pkr_rate: float) -> dict[str, Any] | None:
    if row is None:
        return None
    pnl = round(float(row["realized_pnl"]), 4)
    reason_code = str(row["exit_reason"] or "UNKNOWN")
    return {
        "trade_id": int(row["id"]),
        "symbol": str(row["symbol"]),
        "side": str(row["side"]),
        "realized_pnl": pnl,
        "realized_pnl_pkr": round(pnl * usd_pkr_rate, 2),
        "exit_reason": reason_code,
        "reason": explain_exit_reason(reason_code),
        "closed_at": row["closed_at"],
    }


def build_account_daily_report(
    conn: sqlite3.Connection,
    account_id: str,
    report_date_str: str,
    *,
    usd_pkr_rate: float = 278.0,
    tz_name: str = "Asia/Karachi",
) -> dict[str, Any]:
    """Build daily executive report separating public_summary from owner_details."""
    acct = account_id.upper().strip()
    start_iso, end_iso = pkt_day_bounds_utc_iso(report_date_str, tz_name=tz_name)

    acc = conn.execute("SELECT * FROM accounts WHERE id = ? LIMIT 1;", (acct,)).fetchone()
    if acc is None:
        raise ValueError(f"Account {acct!r} not found.")

    closed_rows = conn.execute(
        """
        SELECT * FROM trades
        WHERE account_id = ? AND status = 'CLOSED'
          AND closed_at >= ? AND closed_at < ?
        ORDER BY realized_pnl DESC, id ASC;
        """,
        (acct, start_iso, end_iso),
    ).fetchall()

    total = len(closed_rows)
    wins = sum(1 for r in closed_rows if float(r["realized_pnl"]) > 0.0)
    losses = sum(1 for r in closed_rows if float(r["realized_pnl"]) < 0.0)
    gross_profit = sum(float(r["realized_pnl"]) for r in closed_rows if float(r["realized_pnl"]) > 0.0)
    gross_loss = sum(abs(float(r["realized_pnl"])) for r in closed_rows if float(r["realized_pnl"]) < 0.0)
    net_pnl = sum(float(r["realized_pnl"]) for r in closed_rows)
    total_fees = sum(float(r["fees_paid"]) for r in closed_rows)
    win_rate = (wins / total) if total > 0 else 0.0
    pf = min(99.0, gross_profit / gross_loss) if gross_loss > 0.0 else (99.0 if gross_profit > 0.0 else 0.0)

    best_row = closed_rows[0] if total > 0 else None
    worst_row = closed_rows[-1] if total > 0 else None
    if total == 1 and float(closed_rows[0]["realized_pnl"]) < 0.0:
        best_row = None
    if total == 1 and float(closed_rows[0]["realized_pnl"]) >= 0.0:
        worst_row = None

    equity = float(acc["equity"])
    start_bal = float(acc["start_balance"])
    total_roi_pct = ((equity - start_bal) / start_bal * 100.0) if start_bal > 0.0 else 0.0

    # Owner-ONLY strategy breakdown (stripped strictly on Viewer endpoints in Step 13)
    strat_stats: dict[str, dict[str, Any]] = {}
    for r in closed_rows:
        sname = str(r["strategy_name"] or "unknown")
        bucket = strat_stats.setdefault(sname, {"trades": 0, "wins": 0, "pnl": 0.0})
        bucket["trades"] += 1
        p = float(r["realized_pnl"])
        if p > 0.0:
            bucket["wins"] += 1
        bucket["pnl"] = round(bucket["pnl"] + p, 4)

    if total == 0:
        lesson = "No closed trades today; patience beats forcing low-quality setups in chop."
    elif net_pnl > 0.0:
        lesson = "Positive day driven by trend alignment and disciplined Profit Lock exits."
    else:
        lesson = "Drawdown capped by hard Stop-Loss limits; review losing coins in Knowledge Vault."

    return {
        "report_date": report_date_str,
        "account_id": acct,
        "public_summary": {
            "total_trades": total,
            "wins": wins,
            "losses": losses,
            "win_rate": round(win_rate, 4),
            "profit_factor": round(pf, 2),
            "net_pnl_usdt": round(net_pnl, 4),
            "net_pnl_pkr": round(net_pnl * usd_pkr_rate, 2),
            "fees_paid": round(total_fees, 4),
            "equity_usdt": round(equity, 4),
            "equity_pkr": round(equity * usd_pkr_rate, 2),
            "total_roi_pct": round(total_roi_pct, 2),
            "best_trade": _format_trade_highlight(best_row, usd_pkr_rate),
            "worst_trade": _format_trade_highlight(worst_row, usd_pkr_rate),
        },
        "owner_details": {
            "strategy_breakdown": strat_stats,
            "key_lesson": lesson,
        },
    }


def generate_midnight_reports(
    conn: sqlite3.Connection,
    *,
    report_date_str: str | None = None,
    usd_pkr_rate: float = 278.0,
    tz_name: str = "Asia/Karachi",
) -> dict[str, Any]:
    """Persist daily reports for BOTH Account A and Account B + queue summary notifications."""
    tz = get_tz(tz_name)
    if report_date_str is None:
        target_date = (datetime.now(tz).date() - timedelta(days=1)).isoformat()
    else:
        target_date = date.fromisoformat(report_date_str).isoformat()

    now_iso = utc_now_iso()
    results: dict[str, Any] = {"report_date": target_date}

    for acct in ("A", "B"):
        payload = build_account_daily_report(
            conn, acct, target_date, usd_pkr_rate=usd_pkr_rate, tz_name=tz_name
        )
        conn.execute(
            """
            INSERT INTO reports (report_date, account_id, payload_json, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(report_date, account_id) DO UPDATE SET
                payload_json = excluded.payload_json,
                created_at = excluded.created_at;
            """,
            (target_date, acct, json.dumps(payload, sort_keys=True), now_iso),
        )
        ps = payload["public_summary"]
        sentiment = "PROFIT" if ps["net_pnl_usdt"] > 0 else ("LOSS" if ps["net_pnl_usdt"] < 0 else "INFO")
        sign = "+" if ps["net_pnl_usdt"] > 0 else ""
        conn.execute(
            """
            INSERT INTO notifications (account_id, audience, ntype, title, body, sentiment, is_read, created_at)
            VALUES (?, 'ALL', 'midnight_report', ?, ?, ?, 0, ?);
            """,
            (
                acct,
                f"Account {acct} Daily Report ({target_date})",
                f"PnL: {sign}{ps['net_pnl_usdt']:.2f} USDT ({sign}{ps['net_pnl_pkr']:.0f} PKR) | "
                f"W/L: {ps['wins']}/{ps['losses']} | Trades: {ps['total_trades']}",
                sentiment,
                now_iso,
            ),
        )
        results[acct] = payload

    return results


def _duration_minutes(opened_at: str | None, closed_at: str | None, now_utc: datetime) -> float | None:
    if not opened_at:
        return None
    try:
        s = datetime.fromisoformat(str(opened_at))
        s = s if s.tzinfo else s.replace(tzinfo=timezone.utc)
        if closed_at:
            e = datetime.fromisoformat(str(closed_at))
            e = e if e.tzinfo else e.replace(tzinfo=timezone.utc)
        else:
            e = now_utc
        return round(max(0.0, (e - s).total_seconds()) / 60.0, 1)
    except ValueError:
        return None


def _fmt_report_trade(row: sqlite3.Row, *, usd_pkr_rate: float, include_owner: bool, now_utc: datetime) -> dict[str, Any]:
    keys = set(row.keys())
    pnl = round(float(row["realized_pnl"] or 0.0), 4)
    fees = round(float(row["fees_paid"] or 0.0), 4)
    funding = round(float(row["funding_paid"] or 0.0), 4) if "funding_paid" in keys else 0.0
    reason_code = str(row["exit_reason"] or "") if row["exit_reason"] else None
    item: dict[str, Any] = {
        "id": int(row["id"]),
        "account_id": str(row["account_id"]),
        "symbol": str(row["symbol"]),
        "side": str(row["side"]),
        "status": ("OPEN" if (not include_owner and str(row["status"]) == "PARTIAL") else str(row["status"])),
        "qty": float(row["qty"] or 0.0),
        "remaining_qty": float(row["remaining_qty"] or 0.0),
        "entry_price": float(row["entry_price"] or 0.0),
        "exit_price": float(row["exit_price"]) if row["exit_price"] is not None else None,
        "stop_loss": float(row["stop_loss"]) if row["stop_loss"] is not None else None,
        "tp1": float(row["tp1"]) if row["tp1"] is not None else None,
        "tp2": float(row["tp2"]) if row["tp2"] is not None else None,
        "profit_locked": bool(int(row["profit_locked"] or 0)) if include_owner else False,
        "realized_pnl": pnl,
        "realized_pnl_pkr": round(pnl * usd_pkr_rate, 2),
        "fees_paid": fees,
        "fees_paid_pkr": round(fees * usd_pkr_rate, 2),
        "funding_paid": funding,
        "funding_paid_pkr": round(funding * usd_pkr_rate, 2),
        "exit_reason": (reason_code if include_owner else public_exit_label(reason_code, pnl)[0]) if reason_code else None,
        "exit_explanation": (explain_exit_reason(reason_code) if include_owner else public_exit_label(reason_code, pnl)[1]) if reason_code else None,
        "opened_at": row["opened_at"],
        "closed_at": row["closed_at"],
        "duration_minutes": _duration_minutes(row["opened_at"], row["closed_at"], now_utc),
    }
    if include_owner:
        sname = str(row["strategy_name"] or "") if "strategy_name" in keys else ""
        item["owner_details"] = {
            "strategy_name": sname,
            "technique_name": str(row["technique_name"] or "") if "technique_name" in keys else "",
            "regime": str(row["regime"] or "") if "regime" in keys else "",
            "auditor_grade": row["auditor_grade"] if "auditor_grade" in keys else None,
            "exec_mode": "MAKER" if "maker" in sname.lower() else "TAKER",
        }
    return item


def build_live_day_snapshot(
    conn: sqlite3.Connection,
    report_date_str: str,
    *,
    account_id: str | None = None,
    include_owner: bool = False,
    usd_pkr_rate: float = 278.0,
    tz_name: str = "Asia/Karachi",
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Live PKT calendar-day report with complete trades & strict Viewer concealment."""
    tz = get_tz(tz_name)
    now_dt = now_utc if now_utc is not None else datetime.now(timezone.utc)
    today_pkt = now_dt.astimezone(tz).date().isoformat()
    start_iso, end_iso = pkt_day_bounds_utc_iso(report_date_str, tz_name=tz_name)
    accts = [account_id.upper().strip()] if account_id else ["A", "B"]

    accounts_out: dict[str, Any] = {}
    for acct in accts:
        acc_row = conn.execute("SELECT id, cash, equity, max_open_trades, paused_until FROM accounts WHERE id = ? LIMIT 1;", (acct,)).fetchone()
        if acc_row is None:
            continue
        closed_rows = conn.execute(
            """
            SELECT * FROM trades
            WHERE account_id = ? AND status = 'CLOSED'
              AND closed_at >= ? AND closed_at < ?
            ORDER BY closed_at DESC, id DESC;
            """,
            (acct, start_iso, end_iso),
        ).fetchall()
        if report_date_str == today_pkt:
            open_rows = conn.execute(
                "SELECT * FROM trades WHERE account_id = ? AND status IN ('OPEN', 'PARTIAL') ORDER BY opened_at DESC, id DESC;",
                (acct,),
            ).fetchall()
        else:
            open_rows = conn.execute(
                "SELECT * FROM trades WHERE account_id = ? AND status IN ('OPEN', 'PARTIAL') AND opened_at >= ? AND opened_at < ? ORDER BY opened_at DESC, id DESC;",
                (acct, start_iso, end_iso),
            ).fetchall()

        closed_trades = [_fmt_report_trade(r, usd_pkr_rate=usd_pkr_rate, include_owner=include_owner, now_utc=now_dt) for r in closed_rows]
        open_trades = [_fmt_report_trade(r, usd_pkr_rate=usd_pkr_rate, include_owner=include_owner, now_utc=now_dt) for r in open_rows]

        pnls = [t["realized_pnl"] for t in closed_trades]
        wins = sum(1 for x in pnls if x > 0.0)
        losses = sum(1 for x in pnls if x < 0.0)
        breakeven = sum(1 for x in pnls if x == 0.0)
        gp = sum(x for x in pnls if x > 0.0)
        gl = sum(abs(x) for x in pnls if x < 0.0)
        pf = round(min(99.0, gp / gl) if gl > 0.0 else (99.0 if gp > 0.0 else 0.0), 2)
        net_pnl = round(sum(pnls), 4)
        tot_fees = round(sum(t["fees_paid"] for t in closed_trades + open_trades), 4)
        tot_fund = round(sum(t["funding_paid"] for t in closed_trades + open_trades), 4)

        best = max((t for t in closed_trades if t["realized_pnl"] > 0.0), key=lambda t: t["realized_pnl"], default=None)
        worst = min((t for t in closed_trades if t["realized_pnl"] < 0.0), key=lambda t: t["realized_pnl"], default=None)

        accounts_out[acct] = {
            "account_id": acct,
            "equity": round(float(acc_row["equity"] or 0.0), 4),
            "equity_pkr": round(float(acc_row["equity"] or 0.0) * usd_pkr_rate, 2),
            "cash": round(float(acc_row["cash"] or 0.0), 4),
            "max_open_trades": int(acc_row["max_open_trades"] or 0),
            "paused_until": acc_row["paused_until"],
            "summary": {
                "closed_count": len(closed_trades),
                "open_count": len(open_trades),
                "wins": wins,
                "losses": losses,
                "breakeven": breakeven,
                "win_rate": round(wins / len(closed_trades), 4) if closed_trades else 0.0,
                "profit_factor": pf,
                "realized_pnl": net_pnl,
                "realized_pnl_pkr": round(net_pnl * usd_pkr_rate, 2),
                "total_fees": tot_fees,
                "total_fees_pkr": round(tot_fees * usd_pkr_rate, 2),
                "total_funding": tot_fund,
                "total_funding_pkr": round(tot_fund * usd_pkr_rate, 2),
                "best_trade": best,
                "worst_trade": worst,
            },
            "closed_trades": closed_trades,
            "open_trades": open_trades,
        }

    # Build last 14 available PKT dates (today, yesterday, plus dates with closed/opened trades)
    dates_set = {today_pkt, (now_dt.astimezone(tz).date() - timedelta(days=1)).isoformat()}
    for r in conn.execute("SELECT closed_at, opened_at FROM trades ORDER BY id DESC LIMIT 400;").fetchall():
        for col in ("closed_at", "opened_at"):
            val = r[col]
            if val:
                try:
                    dt = datetime.fromisoformat(str(val))
                    dt = dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
                    dates_set.add(dt.astimezone(tz).date().isoformat())
                except ValueError:
                    pass
    avail = sorted(dates_set, reverse=True)[:14]

    return {
        "date": report_date_str,
        "today_pkt": today_pkt,
        "tz": tz_name,
        "usd_pkr_rate": usd_pkr_rate,
        "available_dates": avail,
        "accounts": accounts_out,
    }
