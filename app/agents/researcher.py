"""Multi-Agent quantitative diagnostics for Research Agent & Issues Researcher.

Analyzes real closed trades by Coin, Strategy, Side, Regime, PKT Hour, and Exit Reason.
Generates deduplicated research_notes and Boss-approval fix_proposals (never alters live risk limits).
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any

from app.core.database import utc_now_iso

PKT_TZ = timezone(timedelta(hours=5), name="PKT")


def _summarize_bucket(items: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(items)
    if n == 0:
        return {"trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "net_pnl": 0.0, "fees": 0.0, "profit_factor": 0.0, "expectancy": 0.0}
    wins = sum(1 for x in items if x["pnl"] > 0.0)
    losses = sum(1 for x in items if x["pnl"] < 0.0)
    gp = sum(x["pnl"] for x in items if x["pnl"] > 0.0)
    gl = sum(abs(x["pnl"]) for x in items if x["pnl"] < 0.0)
    net = sum(x["pnl"] for x in items)
    fees = sum(x["fees"] for x in items)
    pf = min(99.0, gp / gl) if gl > 0.0 else (99.0 if gp > 0.0 else 0.0)
    return {
        "trades": n, "wins": wins, "losses": losses,
        "win_rate": round(wins / n, 4), "net_pnl": round(net, 4),
        "fees": round(fees, 4), "profit_factor": round(pf, 2),
        "expectancy": round(net / n, 4),
    }


def _group_stats(items: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        k = str(it.get(key) or "UNKNOWN")
        buckets.setdefault(k, []).append(it)
    return {k: _summarize_bucket(v) for k, v in sorted(buckets.items(), key=lambda kv: sum(x["pnl"] for x in kv[1]))}


def _pkt_hour(ts_str: str | None) -> str:
    if not ts_str:
        return "UNK"
    try:
        dt = datetime.fromisoformat(ts_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return f"{dt.astimezone(PKT_TZ).hour:02d}:00"
    except ValueError:
        return "UNK"


def _create_dedup_proposal(conn: sqlite3.Connection, title: str, payload: dict[str, Any]) -> bool:
    existing = conn.execute(
        "SELECT id FROM fix_proposals WHERE title = ? AND status = 'PENDING' LIMIT 1;",
        (title,),
    ).fetchone()
    if existing is not None:
        return False
    now_iso = utc_now_iso()
    cur = conn.execute(
        "INSERT INTO issues_tickets (severity, component, title, evidence, status, created_at) VALUES ('WARNING', 'quant_research', ?, ?, 'OPEN', ?);",
        (title, json.dumps(payload, separators=(",", ":")), now_iso),
    )
    tid = int(cur.lastrowid or 0)
    conn.execute(
        "INSERT INTO fix_proposals (issue_id, title, proposal_json, status, created_at) VALUES (?, ?, ?, 'PENDING', ?);",
        (tid, title, json.dumps({**payload, "auto_apply": False}, separators=(",", ":")), now_iso),
    )
    conn.execute(
        "INSERT INTO research_notes (source, title, summary, lesson, created_at) VALUES ('deep_diagnostics', ?, ?, ?, ?);",
        (title, str(payload.get("evidence", ""))[:240], str(payload.get("recommendation", "Review before live deployment."))[:240], now_iso),
    )
    return True


def run_deep_diagnostics(
    conn: sqlite3.Connection,
    *,
    account_id: str = "A",
    create_proposals: bool = True,
) -> dict[str, Any]:
    """Compute multi-dimensional trade diagnostics and file deduplicated proposals."""
    acct = account_id.upper().strip()
    rows = conn.execute(
        """SELECT symbol, side, regime, strategy_name, exit_reason, realized_pnl, fees_paid, opened_at, closed_at
           FROM trades WHERE account_id = ? AND status = 'CLOSED' ORDER BY id ASC;""",
        (acct,),
    ).fetchall()

    items: list[dict[str, Any]] = []
    for r in rows:
        items.append({
            "symbol": str(r["symbol"] or "UNKNOWN"),
            "side": str(r["side"] or "UNKNOWN"),
            "regime": str(r["regime"] or "UNKNOWN"),
            "strategy_name": str(r["strategy_name"] or "UNKNOWN"),
            "exit_reason": str(r["exit_reason"] or "UNKNOWN"),
            "pkt_hour": _pkt_hour(r["opened_at"]),
            "closed_at": r["closed_at"],
            "pnl": float(r["realized_pnl"] or 0.0),
            "fees": float(r["fees_paid"] or 0.0),
        })

    overall = _summarize_bucket(items)
    gross_abs = sum(abs(x["pnl"]) for x in items)
    fee_drag_pct = round((overall["fees"] / gross_abs) * 100.0, 2) if gross_abs > 0.0 else 0.0

    by_coin = _group_stats(items, "symbol")
    by_strategy = _group_stats(items, "strategy_name")
    by_side = _group_stats(items, "side")
    by_regime = _group_stats(items, "regime")
    by_hour = _group_stats(items, "pkt_hour")
    by_exit = _group_stats(items, "exit_reason")

    toxic_coins = [c for c, s in by_coin.items() if s["trades"] >= 3 and s["net_pnl"] < 0.0 and s["profit_factor"] < 0.85]
    toxic_hours = [h for h, s in by_hour.items() if h != "UNK" and s["trades"] >= 4 and s["net_pnl"] < 0.0 and s["profit_factor"] < 0.80]
    weak_strats = [st for st, s in by_strategy.items() if s["trades"] >= 5 and s["net_pnl"] < 0.0 and s["profit_factor"] < 0.90]

    proposals_created = 0
    if create_proposals:
        for coin in toxic_coins:
            st = by_coin[coin]
            if _create_dedup_proposal(conn, f"Toxic coin detected: {coin}", {
                "action": "review_coin_blacklist", "symbol": coin,
                "evidence": f"{st['trades']} trades, PF={st['profit_factor']}, net={st['net_pnl']:+.2f}",
                "recommendation": f"Blacklist {coin} until regime improves or switch to 4h.",
            }):
                proposals_created += 1
        for hr in toxic_hours:
            st = by_hour[hr]
            if _create_dedup_proposal(conn, f"Weak PKT trading hour: {hr}", {
                "action": "review_session_filter", "pkt_hour": hr,
                "evidence": f"{st['trades']} trades, PF={st['profit_factor']}, net={st['net_pnl']:+.2f}",
                "recommendation": f"Consider skipping entries around {hr} PKT.",
            }):
                proposals_created += 1
        for strat in weak_strats:
            st = by_strategy[strat]
            if _create_dedup_proposal(conn, f"Weak live strategy: {strat}", {
                "action": "pause_or_retest_strategy", "strategy_name": strat,
                "evidence": f"{st['trades']} trades, PF={st['profit_factor']}, net={st['net_pnl']:+.2f}",
                "recommendation": f"Re-run walk-forward backtest on 1h/4h for {strat}.",
            }):
                proposals_created += 1
        if overall["trades"] >= 5 and fee_drag_pct > 20.0:
            if _create_dedup_proposal(conn, f"High fee drag alert: {fee_drag_pct:.1f}%", {
                "action": "prefer_maker_entries", "fee_drag_pct": fee_drag_pct,
                "evidence": f"fees={overall['fees']:.2f} vs gross_abs={gross_abs:.2f}",
                "recommendation": "Favor Maker limit entries (0.02%) and higher timeframe stops.",
            }):
                proposals_created += 1

    # Also include top 10 historical backtest leaderboard if available
    top_bt: list[dict[str, Any]] = []
    try:
        brows = conn.execute(
            """SELECT symbol, strategy_name, exec_mode, oos_trades, oos_win_rate, oos_profit_factor, oos_net_pnl, oos_max_dd_pct, passed
               FROM backtest_runs ORDER BY passed DESC, oos_profit_factor DESC, oos_net_pnl DESC LIMIT 10;"""
        ).fetchall()
        top_bt = [dict(b) for b in brows]
    except sqlite3.OperationalError:
        top_bt = []

    # Detect stop-loss clustering (>=2 STOP_LOSS exits within 60 minutes)
    sl_dts = []
    for it in items:
        if it["exit_reason"] == "STOP_LOSS" and it.get("closed_at"):
            try:
                _d = datetime.fromisoformat(str(it["closed_at"]))
                sl_dts.append((_d if _d.tzinfo else _d.replace(tzinfo=timezone.utc), it["symbol"]))
            except ValueError:
                pass
    sl_dts.sort(key=lambda x: x[0])
    sl_clusters: list[str] = []
    for _k in range(len(sl_dts) - 1):
        if (sl_dts[_k + 1][0] - sl_dts[_k][0]) <= timedelta(minutes=60):
            tag = f"{sl_dts[_k][0].astimezone(PKT_TZ).strftime('%Y-%m-%d %H:%M')} PKT ({sl_dts[_k][1]}+{sl_dts[_k+1][1]})"
            if tag not in sl_clusters:
                sl_clusters.append(tag)
    if create_proposals and sl_clusters:
        if _create_dedup_proposal(conn, f"SL cluster detected: {len(sl_clusters)}x", {
            "action": "review_correlation",
            "evidence": ", ".join(sl_clusters[:3]),
            "recommendation": "Tighten BTC Gate or lower same-side cap during high-correlation flushes.",
        }):
            proposals_created += 1

    # Optional auto-block (strictly OFF unless Owner toggles it ON in Quant Lab)
    bl = get_blocklist(conn)
    if create_proposals and bl["auto_block_enabled"]:
        for coin, st in by_coin.items():
            if st["trades"] >= 5 and st["net_pnl"] < 0 and st["profit_factor"] < 0.70:
                set_block_item(conn, "symbol", coin, block=True)
        for hr, st in by_hour.items():
            if hr != "UNK" and st["trades"] >= 6 and st["net_pnl"] < 0 and st["profit_factor"] < 0.65:
                set_block_item(conn, "pkt_hour", hr, block=True)


    return {
        "account_id": acct,
        "overall": {**overall, "fee_drag_pct": fee_drag_pct},
        "by_coin": by_coin,
        "by_strategy": by_strategy,
        "by_side": by_side,
        "by_regime": by_regime,
        "by_pkt_hour": by_hour,
        "by_exit_reason": by_exit,
        "alerts": {
            "toxic_coins": toxic_coins,
            "toxic_hours": toxic_hours,
            "weak_strategies": weak_strats,
            "high_fee_drag": bool(overall["trades"] >= 5 and fee_drag_pct > 20.0),
            "sl_clusters": sl_clusters,
        },
        "proposals_created": proposals_created,
        "top_backtests": top_bt,
    }


def _load_json_list(conn: sqlite3.Connection, key: str) -> list[str]:
    row = conn.execute("SELECT value FROM settings WHERE key = ? LIMIT 1;", (key,)).fetchone()
    if row is None or not row["value"]:
        return []
    try:
        vals = json.loads(row["value"])
        return [str(v) for v in vals] if isinstance(vals, list) else []
    except ValueError:
        return []


def _save_setting(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO settings (key, value, updated_at) VALUES (?, ?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at;",
        (key, value, utc_now_iso()),
    )


def get_blocklist(conn: sqlite3.Connection) -> dict[str, Any]:
    ab_row = conn.execute("SELECT value FROM settings WHERE key = 'auto_block_enabled' LIMIT 1;").fetchone()
    auto_on = bool(ab_row and str(ab_row["value"]).lower() in ("1", "true", "yes"))
    return {
        "blocked_symbols": sorted(set(s.upper().strip() for s in _load_json_list(conn, "blocked_symbols") if s.strip())),
        "blocked_pkt_hours": sorted(set(h.strip() for h in _load_json_list(conn, "blocked_pkt_hours") if h.strip())),
        "auto_block_enabled": auto_on,
    }


def set_block_item(conn: sqlite3.Connection, kind: str, value: str, *, block: bool = True) -> dict[str, Any]:
    if kind == "symbol":
        key, val = "blocked_symbols", value.upper().strip()
    elif kind == "pkt_hour":
        key, val = "blocked_pkt_hours", value.strip()
        if len(val) == 2 and val.isdigit():
            val = f"{val}:00"
    else:
        raise ValueError(f"Unsupported block kind: {kind!r}")
    cur = set(_load_json_list(conn, key))
    if block and val:
        cur.add(val)
    else:
        cur.discard(val)
    _save_setting(conn, key, json.dumps(sorted(cur)))
    return get_blocklist(conn)


def set_auto_block(conn: sqlite3.Connection, enabled: bool) -> dict[str, Any]:
    _save_setting(conn, "auto_block_enabled", "1" if enabled else "0")
    return get_blocklist(conn)
