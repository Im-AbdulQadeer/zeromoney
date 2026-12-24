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
}


def get_tz(tz_name: str = "Asia/Karachi"):
    try:
        return ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        return PKT_FALLBACK_TZ if tz_name == "Asia/Karachi" else timezone.utc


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
