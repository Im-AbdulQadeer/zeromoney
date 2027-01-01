"""Owner-ONLY secret API endpoints (returns 404 to Viewers, 401 unauthenticated)."""

from __future__ import annotations

import csv
import json
import math
import os
import re
from collections import deque
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel

from app.agents.company import (
    PROTECTED_AGENTS,
    build_trade_overlay,
    get_company_overview,
    pause_agent,
    unpause_agent,
)
from app.core.auth import AuthenticatedUser, get_client_ip, log_audit, require_owner
from app.core.config import get_settings
from app.core.database import PKT_FALLBACK_TZ, get_connection, transaction, utc_now_iso
from app.core.seed import BASELINE_STRATEGIES
from app.engine.knowledge_vault import get_vault_summary
from app.engine.shadow_engine import (
    DEFAULT_MAX_DRAWDOWN_PCT,
    DEFAULT_MIN_PROFIT_FACTOR,
    DEFAULT_MIN_TRADES,
    PROFIT_FACTOR_CAP,
    SHADOW_CAPITAL_BASE,
)
from app.engine.signal_engine import DEFAULT_STRATEGIES
from app.engine.trade_manager import trade_timeframe
from app.llm.router import FreeLLMRouter

router = APIRouter(prefix="/api/owner", tags=["owner-only"])


class FixDecisionPayload(BaseModel):
    decision: Literal["APPROVED", "DISMISSED"]


@router.get("/trade/{trade_id}")
def owner_trade_detail(
    trade_id: int,
    _owner: AuthenticatedUser = Depends(require_owner),
) -> dict[str, Any]:
    """Full trade details including secret strategy, regime, auditor grade, and visualizer overlay."""
    with get_connection(get_settings().db_file, ensure_wal=False) as conn:
        row = conn.execute("SELECT * FROM trades WHERE id = ? LIMIT 1;", (trade_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Trade not found.")
        sig_data: dict[str, Any] | None = None
        if row["signal_id"] is not None:
            srow = conn.execute("SELECT * FROM signals WHERE id = ? LIMIT 1;", (row["signal_id"],)).fetchone()
            if srow is not None:
                sig_data = {
                    **dict(srow),
                    "rules_matched": json.loads(srow["rules_matched_json"] or "[]"),
                    "score_breakdown": json.loads(srow["score_breakdown_json"] or "{}"),
                    "time_machine": json.loads(srow["time_machine_json"] or "{}"),
                }
        return {
            "trade": dict(row),
            "overlay": build_trade_overlay(row),
            "signal": sig_data,
        }


@router.get("/signal/{signal_id}")
def owner_signal_detail(
    signal_id: int,
    _owner: AuthenticatedUser = Depends(require_owner),
) -> dict[str, Any]:
    with get_connection(get_settings().db_file, ensure_wal=False) as conn:
        srow = conn.execute("SELECT * FROM signals WHERE id = ? LIMIT 1;", (signal_id,)).fetchone()
        if srow is None:
            raise HTTPException(status_code=404, detail="Signal not found.")
        return {
            **dict(srow),
            "rules_matched": json.loads(srow["rules_matched_json"] or "[]"),
            "score_breakdown": json.loads(srow["score_breakdown_json"] or "{}"),
            "time_machine": json.loads(srow["time_machine_json"] or "{}"),
        }


@router.get("/knowledge")
def owner_knowledge(_owner: AuthenticatedUser = Depends(require_owner)) -> dict[str, Any]:
    with get_connection(get_settings().db_file, ensure_wal=False) as conn:
        return get_vault_summary(conn)


@router.get("/research")
def owner_research(
    limit: int = Query(default=100, ge=1, le=300),
    _owner: AuthenticatedUser = Depends(require_owner),
) -> dict[str, Any]:
    with get_connection(get_settings().db_file, ensure_wal=False) as conn:
        rows = conn.execute(
            "SELECT * FROM research_notes ORDER BY id DESC LIMIT ?;",
            (limit,),
        ).fetchall()
    return {"notes": [dict(r) for r in rows]}


# ---------------------------------------------------------------- Shadow Arena
# Read-only aggregation for /owner/shadow. Every number is computed in SQL per
# strategy_id over the FULL history (no global row cap). Days are PKT (+05:00).

SHADOW_NEW_DAYS = 7
SHADOW_SERIES_DAYS = 14
_LAB_ROW_CAP = 5000
_LAB_STATE_MAX_BYTES = 2_000_000
_PKT_SQL_SHIFT = "+5 hours"
_BUILTIN_STRATEGY_NAMES = frozenset(
    [s[0] for s in BASELINE_STRATEGIES] + [str(s["name"]) for s in DEFAULT_STRATEGIES]
)


def _ledger_cte(strategy_id: int | None) -> tuple[str, dict[str, Any]]:
    """Unified trade ledger: shadow trades + Account A trades of PROMOTED engines."""
    one_shadow = "WHERE strategy_id = :sid" if strategy_id is not None else ""
    one_live = "AND s.id = :sid" if strategy_id is not None else ""
    sql = f"""
        ledger AS (
            SELECT strategy_id AS sid, id AS tid, 'SHADOW' AS book, status, pnl, fees,
                   0.0 AS funding, opened_at, closed_at
            FROM shadow_trades {one_shadow}
            UNION ALL
            SELECT s.id, t.id, 'A', t.status, t.realized_pnl, t.fees_paid,
                   t.funding_paid, t.opened_at, t.closed_at
            FROM trades t
            JOIN shadow_strategies s ON s.name = t.strategy_name
            WHERE t.account_id = 'A' AND s.status = 'PROMOTED' {one_live}
        )
    """
    return sql, ({"sid": strategy_id} if strategy_id is not None else {})


def _pkt_days(now: datetime) -> list[str]:
    """PKT calendar dates, oldest first, ending today."""
    today = now.astimezone(PKT_FALLBACK_TZ).date()
    return [(today - timedelta(days=i)).isoformat() for i in range(SHADOW_SERIES_DAYS - 1, -1, -1)]


def _parse_ts(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _load_params(raw: Any) -> dict[str, Any]:
    try:
        data = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _display_name(name: str) -> str:
    text = re.sub(r"\[[^\]]*\]", " ", name)
    text = re.sub(r"@(15m|1h|4h|1d)\b", " ", text, flags=re.I)
    text = re.sub(r"\b(365d|WF|MAKER|TAKER)\b", " ", text.replace("_", " "), flags=re.I)
    text = re.sub(r"\bv\d+\b", " ", text, flags=re.I)
    words = text.split()
    acronyms = {"ema", "adx", "mtf", "oi", "btc", "bb", "rsi", "atr", "vwap", "macd", "lnny", "xsmom"}
    return " ".join(w.upper() if w.lower() in acronyms else w[:1].upper() + w[1:] for w in words) or name


def _coin_label(params: dict[str, Any]) -> str:
    symbol = str(params.get("symbol") or "").upper().strip()
    if symbol:
        return symbol
    symbols = params.get("symbols")
    if isinstance(symbols, list) and symbols:
        first = str(symbols[0]).upper()
        return first if len(symbols) == 1 else f"{first} +{len(symbols) - 1}"
    return "UNIVERSAL"


def _source_of(name: str, params: dict[str, Any]) -> str:
    """MAIN = built-in engine shipped in code, DB = generated row, CRON = external lab."""
    explicit = str(params.get("source") or "").upper()
    if explicit in {"MAIN", "DB", "CRON"}:
        return explicit
    return "MAIN" if name in _BUILTIN_STRATEGY_NAMES else "DB"


def _shadow_rows(conn: Any, now: datetime, strategy_id: int | None = None) -> list[dict[str, Any]]:
    """Strategies with aggregated stats. Constant number of queries (no N+1)."""
    where = "WHERE id = :sid" if strategy_id is not None else ""
    cte, args = _ledger_cte(strategy_id)
    strategies = conn.execute(
        f"""
        SELECT * FROM shadow_strategies {where}
        ORDER BY CASE status WHEN 'PROMOTED' THEN 0 WHEN 'TESTING' THEN 1 ELSE 2 END, id DESC;
        """,
        args,
    ).fetchall()

    totals = {
        r["sid"]: r
        for r in conn.execute(
            f"""
            WITH {cte}
            SELECT sid,
                   SUM(status = 'CLOSED') AS closed,
                   SUM(status IN ('OPEN', 'PARTIAL')) AS open_count,
                   SUM(status = 'CLOSED' AND pnl > 0) AS wins,
                   SUM(status = 'CLOSED' AND pnl < 0) AS losses,
                   TOTAL(CASE WHEN status = 'CLOSED' THEN pnl END) AS net_pnl,
                   TOTAL(CASE WHEN status = 'CLOSED' AND pnl > 0 THEN pnl END) AS gross_profit,
                   TOTAL(CASE WHEN status = 'CLOSED' AND pnl < 0 THEN -pnl END) AS gross_loss,
                   TOTAL(fees) AS fees,
                   TOTAL(funding) AS funding,
                   SUM(book = 'A' AND status = 'CLOSED') AS account_a_closed,
                   MAX(COALESCE(closed_at, opened_at)) AS last_activity
            FROM ledger GROUP BY sid;
            """,
            args,
        ).fetchall()
    }
    drawdowns = {
        r["sid"]: float(r["dd"] or 0.0)
        for r in conn.execute(
            f"""
            WITH {cte},
            curve AS (
                SELECT sid, closed_at, book, tid,
                       SUM(pnl) OVER (PARTITION BY sid ORDER BY closed_at, book, tid) AS cum
                FROM ledger WHERE status = 'CLOSED'
            ),
            peaks AS (
                SELECT sid, cum,
                       MAX(MAX(cum) OVER (PARTITION BY sid ORDER BY closed_at, book, tid), 0.0) AS peak
                FROM curve
            )
            SELECT sid, MAX((peak - cum) * 100.0 / (:base + peak)) AS dd FROM peaks GROUP BY sid;
            """,
            {**args, "base": SHADOW_CAPITAL_BASE},
        ).fetchall()
    }
    days = _pkt_days(now)
    daily: dict[int, dict[str, float]] = {}
    for r in conn.execute(
        f"""
        WITH {cte}
        SELECT sid, date(closed_at, '{_PKT_SQL_SHIFT}') AS day, TOTAL(pnl) AS pnl
        FROM ledger
        WHERE status = 'CLOSED' AND date(closed_at, '{_PKT_SQL_SHIFT}') >= :since
        GROUP BY sid, day;
        """,
        {**args, "since": days[0]},
    ).fetchall():
        daily.setdefault(r["sid"], {})[str(r["day"])] = round(float(r["pnl"]), 6)

    notes = {
        (str(r["source"]), str(r["title"]))
        for r in conn.execute(
            "SELECT source, title FROM research_notes WHERE source IN ('shadow_ready', 'shadow_archived');"
        ).fetchall()
    }

    out: list[dict[str, Any]] = []
    for row in strategies:
        item = dict(row)
        sid, name, status = int(item["id"]), str(item["name"]), str(item["status"])
        params = _load_params(item.get("params_json"))
        t = totals.get(sid)
        closed = int(t["closed"] or 0) if t else 0
        wins = int(t["wins"] or 0) if t else 0
        net = float(t["net_pnl"]) if t else 0.0
        gross_profit = float(t["gross_profit"]) if t else 0.0
        gross_loss = float(t["gross_loss"]) if t else 0.0
        if gross_loss > 0.0:
            pf = min(PROFIT_FACTOR_CAP, gross_profit / gross_loss)
        else:
            pf = PROFIT_FACTOR_CAP if gross_profit > 0.0 else 0.0
        roi = net / SHADOW_CAPITAL_BASE * 100.0
        dd = drawdowns.get(sid, 0.0)
        by_day = daily.get(sid, {})
        week = [by_day[d] for d in days[-7:] if d in by_day]

        ready = status == "TESTING" and ("shadow_ready", f"Ready for Owner review: {name}") in notes
        sampled = closed >= DEFAULT_MIN_TRADES
        passes = (
            sampled and roi > 0.0 and pf >= DEFAULT_MIN_PROFIT_FACTOR and dd <= DEFAULT_MAX_DRAWDOWN_PCT
        )
        gate_failed = (sampled and not passes and status == "TESTING") or (
            status == "ARCHIVED" and ("shadow_archived", f"Archived {name} (failed Shadow gate)") in notes
        )
        if status == "ARCHIVED":
            badge = "REMOVED"
        elif status == "PROMOTED":
            badge = "LIVE"
        elif ready:
            badge = "READY"
        elif passes:
            badge = "PASS"
        else:
            badge = "FAIL" if gate_failed else "TESTING"

        created = _parse_ts(item.get("created_at"))
        age = max(0, (now - created).days) if created else None
        interval = str(params.get("interval") or params.get("timeframe") or "")
        item.update(
            {
                "params": params,
                "display_name": _display_name(name),
                "tf": trade_timeframe(name, interval),
                "coin": _coin_label(params),
                "source": _source_of(name, params),
                "age_days": age,
                "is_new": age is not None and age < SHADOW_NEW_DAYS,
                "badge": badge,
                "gate_failed": gate_failed,
                "winner": status != "ARCHIVED" and closed >= 5 and net > 0.0,
                "stats": {
                    "closed": closed,
                    "open": int(t["open_count"] or 0) if t else 0,
                    "wins": wins,
                    "losses": int(t["losses"] or 0) if t else 0,
                    "win_rate": wins / closed if closed else None,
                    "profit_factor": round(pf, 4) if closed else None,
                    "max_drawdown_pct": round(dd, 4) if closed else None,
                    "net_pnl": round(net, 6),
                    "roi_pct": round(roi, 4),
                    "fees": round(float(t["fees"]), 6) if t else 0.0,
                    "funding": round(float(t["funding"]), 6) if t else 0.0,
                    "account_a_closed": int(t["account_a_closed"] or 0) if t else 0,
                    "today": by_day.get(days[-1]),
                    "yesterday": by_day.get(days[-2]),
                    "two_days_ago": by_day.get(days[-3]),
                    "d7": round(sum(week), 6) if week else None,
                    "series": [{"date": d, "pnl": by_day.get(d, 0.0)} for d in days],
                    "last_activity": t["last_activity"] if t else None,
                },
            }
        )
        out.append(item)
    return out


def _shadow_kpis(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def day_total(key: str) -> float | None:
        values = [r["stats"][key] for r in rows if r["stats"][key] is not None]
        return round(sum(values), 6) if values else None

    live = [r for r in rows if r["status"] == "PROMOTED"]
    testing = [r for r in rows if r["status"] == "TESTING"]
    closed = sum(r["stats"]["closed"] for r in testing)
    wins = sum(r["stats"]["wins"] for r in testing)
    return {
        "today": day_total("today"),
        "yesterday": day_total("yesterday"),
        "two_days_ago": day_total("two_days_ago"),
        "live": len(live),
        "live_open": sum(r["stats"]["open"] for r in live),
        "ready": sum(1 for r in testing if r["badge"] == "READY"),
        "testing": len(testing),
        "testing_closed": closed,
        "testing_win_rate": wins / closed if closed else None,
        "testing_pass": sum(1 for r in testing if r["badge"] in ("PASS", "READY")),
        "testing_fail": sum(1 for r in testing if r["badge"] == "FAIL"),
    }


# ---- External cron labs (~/zm_audit). Strictly read-only; absence is normal. ----

_LABS: dict[str, dict[str, str]] = {
    "xsmom": {
        "title": "XSMOM 50/50 · 14D+28D",
        "cadence": "Portfolio · Daily 05:05 PKT",
        "state": "xsmom_shadow_state.json",
        "log": "xsmom_shadow_ledger.csv",
        "stale_hours": "26",
    },
    "lnny": {
        "title": "LN+NY 1H",
        "cadence": "Breakout · Hourly :02",
        "state": "lnny_1h_state.json",
        "log": "lnny_1h_trades.csv",
        "stale_hours": "3",
    },
    "m15_r5": {
        "title": "R5 Calm · 15M",
        "cadence": "Breakout · 15m :03/:18/:33/:48",
        "state": "m15_r5_state.json",
        "log": "m15_r5_trades.csv",
        "stale_hours": "2",
    },
    "flush_oi": {
        "title": "OI Flush · 24H",
        "cadence": "Liquidation · 15m :06/:21/:36/:51",
        "state": "flush_oi_state.json",
        "log": "flush_oi_trades.csv",
        "stale_hours": "2",
    },
}


def _audit_dir() -> str:
    return os.environ.get("ZM_AUDIT_DIR") or os.path.join(os.path.expanduser("~"), "zm_audit")


def _lab_health(paths: list[str], now: datetime, stale_hours: float) -> str:
    """'live' | 'stale' | 'offline', judged by the newest file modification time."""
    stamps: list[float] = []
    for path in paths:
        try:
            if os.path.isfile(path):
                stamps.append(os.path.getmtime(path))
        except OSError:
            continue
    if not stamps:
        return "offline"
    return "live" if now.timestamp() - max(stamps) <= stale_hours * 3600 else "stale"


def _finite(value: Any) -> float | None:
    """Float or None. NaN/inf would otherwise break JSON serialisation."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _read_lab_state(path: str) -> dict[str, Any] | None:
    if not os.path.isfile(path):
        return None
    try:
        if os.path.getsize(path) > _LAB_STATE_MAX_BYTES:
            return None
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def _read_lab_csv(path: str) -> list[dict[str, str]] | None:
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8", errors="replace", newline="") as handle:
            tail = deque(csv.DictReader(handle), maxlen=_LAB_ROW_CAP)
    except (OSError, csv.Error):
        return None
    return [{k: v for k, v in row.items() if k is not None} for row in tail]


def _state_equity(state: dict[str, Any], kind: str) -> float | None:
    for key in (f"eq_{kind}", f"equity_{kind}", f"{kind}_equity"):
        if _finite(state.get(key)) is not None:
            return _finite(state.get(key))
    nested = state.get(kind)
    if isinstance(nested, dict):
        return _finite(nested.get("equity", nested.get("eq")))
    return None


def _state_positions(state: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Open legs/positions from a state file, tolerant of dict or list layouts."""

    def scalars(obj: dict[str, Any]) -> dict[str, Any]:
        clean: dict[str, Any] = {}
        for key, val in obj.items():
            if isinstance(val, float) and not math.isfinite(val):
                val = None
            if val is None or isinstance(val, (str, int, float, bool)):
                clean[str(key)] = val
        return clean

    for key in ("positions", "open_positions", "open_legs", "legs", "open", "holdings", "weights", "position"):
        value = state.get(key)
        if isinstance(value, dict):
            if key == "position":
                return [scalars(value)] if value else []
            return [
                {"symbol": str(sym), **(scalars(v) if isinstance(v, dict) else scalars({"value": v}))}
                for sym, v in list(value.items())[:500]
            ]
        if isinstance(value, list):
            return [scalars(v) if isinstance(v, dict) else {"symbol": str(v)} for v in value[:500]]
    return None


def _read_lab(lab_id: str, now: datetime) -> dict[str, Any]:
    meta = _LABS[lab_id]
    base = _audit_dir()
    state = _read_lab_state(os.path.join(base, meta["state"]))
    rows = _read_lab_csv(os.path.join(base, meta["log"]))
    available = state is not None or rows is not None
    state, rows = state or {}, rows or []
    days = _pkt_days(now)
    series: list[float] = []
    by_day: dict[str, float] = {}
    daily: list[dict[str, Any]] = []
    trades: list[dict[str, str]] = []
    dd: float | None = None
    last_update: str | None = None

    if lab_id == "xsmom":
        per_date = {str(r.get("date_utc") or "")[:10]: r for r in rows if r.get("date_utc")}
        previous: float | None = None
        for date in sorted(per_date):
            row = per_date[date]
            equity = _finite(row.get("eq_taker"))
            pnl = equity - previous if equity is not None and previous is not None else None
            if equity is not None:
                series.append(equity)
                previous = equity
            if pnl is not None:
                by_day[date] = round(pnl, 6)
            daily.append({**row, "pnl": None if pnl is None else round(pnl, 6)})
            last_update, dd = date, _finite(row.get("dd_pct"))
        daily.reverse()
        dd = abs(dd) if dd is not None else None
        eq_taker = series[-1] if series else _state_equity(state, "taker")
        eq_maker = _finite(per_date[max(per_date)].get("eq_maker")) if per_date else None
        eq_maker = eq_maker if eq_maker is not None else _state_equity(state, "maker")
    else:
        stamped = sorted(
            ((_parse_ts(r.get("closed_utc")), r) for r in rows if _parse_ts(r.get("closed_utc"))),
            key=lambda pair: pair[0],
        )
        grouped: dict[str, dict[str, Any]] = {}
        for ts, row in stamped:
            date = ts.astimezone(PKT_FALLBACK_TZ).date().isoformat()
            pnl = _finite(row.get("pnl_taker")) or 0.0
            bucket = grouped.setdefault(date, {"date": date, "trades": 0, "wins": 0, "losses": 0, "pnl": 0.0})
            bucket["trades"] += 1
            bucket["wins"] += pnl > 0
            bucket["losses"] += pnl < 0
            bucket["pnl"] = round(bucket["pnl"] + pnl, 6)
            if _finite(row.get("eq_taker")) is not None:
                series.append(_finite(row.get("eq_taker")))
            last_update = str(row.get("closed_utc"))
        by_day = {d: b["pnl"] for d, b in grouped.items()}
        daily = [grouped[d] for d in sorted(grouped, reverse=True)]
        trades = [row for _ts, row in reversed(stamped)]
        eq_taker = _state_equity(state, "taker")
        eq_taker = eq_taker if eq_taker is not None else (series[-1] if series else None)
        eq_maker = _state_equity(state, "maker")
        if eq_maker is None and stamped:
            eq_maker = _finite(stamped[-1][1].get("eq_maker"))
        if series and eq_taker is not None:
            peak = max(series + [eq_taker])
            dd = (peak - eq_taker) / peak * 100.0 if peak > 0 else None

    positions = _state_positions(state)
    open_count = len(positions) if positions is not None else None
    if open_count is None and lab_id == "xsmom" and daily:
        legs = _finite(daily[0].get("legs"))
        open_count = int(legs) if legs is not None else None

    return {
        "id": lab_id,
        "title": meta["title"],
        "cadence": meta["cadence"],
        "source": "CRON",
        "available": available,
        "health": _lab_health(
            [os.path.join(base, meta["state"]), os.path.join(base, meta["log"])], now, float(meta["stale_hours"])
        )
        if available
        else "offline",
        "equity_taker": eq_taker,
        "equity_maker": eq_maker,
        "dd_pct": None if dd is None else round(dd, 4),
        "today": by_day.get(days[-1]),
        "yesterday": by_day.get(days[-2]),
        "two_days_ago": by_day.get(days[-3]),
        "open_count": open_count,
        "closed_count": len(trades) if lab_id in ("lnny", "m15_r5", "flush_oi") else None,
        "spark": series[-90:],
        "last_update": last_update,
        "positions": positions or [],
        "daily": daily,
        "trades": trades,
    }


@router.get("/shadow")
def owner_shadow(_owner: AuthenticatedUser = Depends(require_owner)) -> dict[str, Any]:
    """Light summary: aggregated rows, KPIs and lab cards. Deep data is lazy-loaded."""
    now = datetime.now(timezone.utc)
    with get_connection(get_settings().db_file, ensure_wal=False) as conn:
        rows = _shadow_rows(conn, now)
        kpis = _shadow_kpis(rows)
        # Legacy key kept for API compatibility. No statistic is derived from it.
        trades = [
            dict(r)
            for r in conn.execute("SELECT * FROM shadow_trades ORDER BY id DESC LIMIT 100;").fetchall()
        ]
    for row in rows:
        row["stats"].pop("series")  # only the drawer draws it; served by /detail
    labs = []
    for lab_id in _LABS:
        lab = _read_lab(lab_id, now)
        for heavy in ("positions", "daily", "trades"):
            lab.pop(heavy)
        labs.append(lab)
    return {
        "generated_at": now.isoformat(timespec="seconds"),
        "strategies": rows,
        "recent_trades": trades,
        "kpis": kpis,
        "labs": labs,
    }


@router.get("/shadow/labs/{lab_id}")
def owner_shadow_lab(
    lab_id: Literal["xsmom", "lnny", "m15_r5", "flush_oi"],
    _owner: AuthenticatedUser = Depends(require_owner),
) -> dict[str, Any]:
    return _read_lab(lab_id, datetime.now(timezone.utc))


@router.get("/shadow/{strategy_id}/detail")
def owner_shadow_detail(
    strategy_id: int,
    _owner: AuthenticatedUser = Depends(require_owner),
) -> dict[str, Any]:
    """Everything about ONE strategy: all trades, all PKT days, notes."""
    now = datetime.now(timezone.utc)
    with get_connection(get_settings().db_file, ensure_wal=False) as conn:
        rows = _shadow_rows(conn, now, strategy_id)
        if not rows:
            raise HTTPException(status_code=404, detail="Strategy not found.")
        strategy = rows[0]
        name = str(strategy["name"])
        trades = [
            {**dict(r), "book": "SHADOW", "funding": 0.0, "exit_reason": None}
            for r in conn.execute("SELECT * FROM shadow_trades WHERE strategy_id = ?;", (strategy_id,)).fetchall()
        ]
        if strategy["status"] == "PROMOTED":
            trades += [
                {**dict(r), "book": "A"}
                for r in conn.execute(
                    """
                    SELECT id, symbol, side, entry_price, stop_loss, tp1, tp2, exit_price, qty,
                           realized_pnl AS pnl, fees_paid AS fees, funding_paid AS funding,
                           exit_reason, status, opened_at, closed_at
                    FROM trades WHERE account_id = 'A' AND strategy_name = ?;
                    """,
                    (name,),
                ).fetchall()
            ]
        cte, args = _ledger_cte(strategy_id)
        daily = [
            dict(r)
            for r in conn.execute(
                f"""
                WITH {cte}
                SELECT date(closed_at, '{_PKT_SQL_SHIFT}') AS date, COUNT(*) AS trades,
                       SUM(pnl > 0) AS wins, SUM(pnl < 0) AS losses,
                       TOTAL(pnl) AS pnl, TOTAL(fees) AS fees, TOTAL(funding) AS funding
                FROM ledger WHERE status = 'CLOSED' AND closed_at IS NOT NULL
                GROUP BY 1 ORDER BY 1 DESC;
                """,
                args,
            ).fetchall()
        ]
        notes = [
            dict(r)
            for r in conn.execute(
                """
                SELECT source, title, summary, lesson, created_at FROM research_notes
                WHERE title IN (?, ?, ?) ORDER BY id DESC;
                """,
                (
                    f"Ready for Owner review: {name}",
                    f"Promoted {name} to Account A",
                    f"Archived {name} (failed Shadow gate)",
                ),
            ).fetchall()
        ]
    trades.sort(
        key=lambda t: (t["status"] != "CLOSED", str(t["closed_at"] or t["opened_at"] or ""), t["id"]),
        reverse=True,
    )
    return {"strategy": strategy, "trades": trades, "daily": daily, "notes": notes}


@router.post("/shadow/{strategy_id}/archive")
def owner_archive_strategy(
    strategy_id: int,
    request: Request,
    owner: AuthenticatedUser = Depends(require_owner),
) -> dict[str, Any]:
    ip = get_client_ip(request)
    with transaction(get_settings().db_file) as conn:
        row = conn.execute("SELECT name FROM shadow_strategies WHERE id = ? LIMIT 1;", (strategy_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Strategy not found.")
        conn.execute(
            "UPDATE shadow_strategies SET status = 'ARCHIVED', evaluated_at = ? WHERE id = ?;",
            (utc_now_iso(), strategy_id),
        )
        log_audit(conn, owner.id, "SHADOW_ARCHIVED", str(row["name"]), ip)
    return {"id": strategy_id, "status": "ARCHIVED"}


@router.post("/shadow/{strategy_id}/promote")
def owner_promote_strategy(
    strategy_id: int,
    request: Request,
    owner: AuthenticatedUser = Depends(require_owner),
) -> dict[str, Any]:
    ip = get_client_ip(request)
    with transaction(get_settings().db_file) as conn:
        row = conn.execute("SELECT name FROM shadow_strategies WHERE id = ? LIMIT 1;", (strategy_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Strategy not found.")
        conn.execute(
            "UPDATE shadow_strategies SET status = 'PROMOTED', evaluated_at = ? WHERE id = ?;",
            (utc_now_iso(), strategy_id),
        )
        log_audit(conn, owner.id, "SHADOW_PROMOTED", str(row["name"]), ip)
    return {"id": strategy_id, "status": "PROMOTED"}


@router.get("/company")
def owner_company(
    request: Request,
    _owner: AuthenticatedUser = Depends(require_owner),
) -> dict[str, Any]:
    llm: FreeLLMRouter | None = getattr(request.app.state, "llm_router", None)
    with get_connection(get_settings().db_file, ensure_wal=False) as conn:
        overview = get_company_overview(conn)
        llm_health = llm.get_health(conn) if isinstance(llm, FreeLLMRouter) else FreeLLMRouter().get_health(conn)
        plan_row = conn.execute("SELECT value FROM settings WHERE key = 'daily_plan' LIMIT 1;").fetchone()
        daily_plan = json.loads(plan_row["value"]) if plan_row is not None else None
    return {**overview, "llm_health": llm_health, "daily_plan": daily_plan}


@router.post("/agents/{agent_name}/pause")
def owner_pause_agent(
    agent_name: str,
    request: Request,
    owner: AuthenticatedUser = Depends(require_owner),
) -> dict[str, Any]:
    if agent_name in PROTECTED_AGENTS:
        raise HTTPException(status_code=400, detail=f"{agent_name} is a protected safety agent and cannot be paused.")
    with transaction(get_settings().db_file) as conn:
        pause_agent(conn, agent_name)
        log_audit(conn, owner.id, "AGENT_PAUSED", agent_name, get_client_ip(request))
    return {"agent": agent_name, "status": "PAUSED"}


@router.post("/agents/{agent_name}/unpause")
def owner_unpause_agent(
    agent_name: str,
    request: Request,
    owner: AuthenticatedUser = Depends(require_owner),
) -> dict[str, Any]:
    with transaction(get_settings().db_file) as conn:
        unpause_agent(conn, agent_name)
        log_audit(conn, owner.id, "AGENT_UNPAUSED", agent_name, get_client_ip(request))
    return {"agent": agent_name, "status": "ACTIVE"}


@router.post("/fixes/{proposal_id}/resolve")
def owner_resolve_fix(
    proposal_id: int,
    payload: FixDecisionPayload,
    request: Request,
    owner: AuthenticatedUser = Depends(require_owner),
) -> dict[str, Any]:
    now_iso = utc_now_iso()
    with transaction(get_settings().db_file) as conn:
        row = conn.execute("SELECT title FROM fix_proposals WHERE id = ? LIMIT 1;", (proposal_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Fix proposal not found.")
        conn.execute(
            "UPDATE fix_proposals SET status = ?, resolved_at = ? WHERE id = ?;",
            (payload.decision, now_iso, proposal_id),
        )
        log_audit(conn, owner.id, f"FIX_{payload.decision}", str(row["title"]), get_client_ip(request))
    return {"id": proposal_id, "status": payload.decision}


@router.get("/reports")
def owner_reports(
    account_id: Literal["A", "B"] | None = Query(default=None),
    limit: int = Query(default=30, ge=1, le=90),
    _owner: AuthenticatedUser = Depends(require_owner),
) -> dict[str, Any]:
    """Return full daily reports INCLUDING owner_details."""
    where = "WHERE account_id = ?" if account_id is not None else ""
    params: list[Any] = [account_id] if account_id is not None else []
    items: list[dict[str, Any]] = []
    with get_connection(get_settings().db_file, ensure_wal=False) as conn:
        rows = conn.execute(
            f"""
            SELECT report_date, account_id, payload_json, created_at
            FROM reports
            {where}
            ORDER BY report_date DESC, account_id ASC
            LIMIT ?;
            """,
            params + [limit],
        ).fetchall()
        for r in rows:
            try:
                raw = json.loads(r["payload_json"])
            except ValueError:
                continue
            items.append(
                {
                    "report_date": str(r["report_date"]),
                    "account_id": str(r["account_id"]),
                    "summary": raw.get("public_summary", {}),
                    "owner_details": raw.get("owner_details", {}),
                    "created_at": str(r["created_at"]),
                }
            )
    return {"reports": items, "count": len(items)}


@router.get("/intel")
def owner_intel_snapshot(
    request: Request,
    limit: int = Query(default=30, ge=1, le=200),
    _owner: AuthenticatedUser = Depends(require_owner),
) -> dict[str, Any]:
    """Owner-only live BTC Leader Gate, Fear & Greed, and archived microstructure history."""
    sched = getattr(request.app.state, "scheduler", None)
    intel_svc = getattr(sched, "_intel", None)
    status = intel_svc.get_status() if intel_svc is not None else {
        "funding_symbols": 0, "fear_greed": None, "btc_gate": {"status": "unavailable"}, "last_refresh_at": None,
    }
    history: list[dict[str, Any]] = []
    with get_connection(get_settings().db_file, ensure_wal=False) as conn:
        try:
            rows = conn.execute(
                "SELECT * FROM market_intel_history ORDER BY id DESC LIMIT ?;", (limit,)
            ).fetchall()
            history = [dict(r) for r in rows]
        except Exception:
            history = []
    coins: list[dict[str, Any]] = []
    with get_connection(get_settings().db_file, ensure_wal=False) as _ic:
        try:
            _crows = _ic.execute(
                "SELECT m.* FROM market_intel_history m "
                "INNER JOIN (SELECT symbol, MAX(id) AS mid FROM market_intel_history GROUP BY symbol) x "
                "ON m.id = x.mid ORDER BY m.symbol ASC LIMIT 40;"
            ).fetchall()
            coins = [dict(r) for r in _crows]
        except Exception:
            coins = []
    import json as _ovj
    from datetime import datetime as _odt, timezone as _otz
    _mood, _funnel, _next_ad = None, None, None
    with get_connection(get_settings().db_file, ensure_wal=False) as _sc:
        try:
            for _sr in _sc.execute("SELECT key, value FROM settings WHERE key IN ('market_mood','scan_funnel','last_5day_discover_ts');").fetchall():
                if _sr["key"] == "market_mood" and _sr["value"]:
                    _mood = _ovj.loads(_sr["value"])
                elif _sr["key"] == "scan_funnel" and _sr["value"]:
                    _funnel = _ovj.loads(_sr["value"])
                elif _sr["key"] == "last_5day_discover_ts" and _sr["value"]:
                    _next_ad = _odt.fromtimestamp(float(_sr["value"]) + 5 * 86400, tz=_otz.utc).strftime("%Y-%m-%d %H:%M UTC")
        except Exception:
            pass
    status = {**status, "market_mood": _mood, "scan_funnel": _funnel, "next_auto_discover": _next_ad}
    return {"status": status, "history": history, "coins": coins, "count": len(history)}


_BACKTEST_RUNNING = False


@router.get("/backtests")
def owner_list_backtests(
    limit: int = Query(default=40, ge=1, le=200),
    _owner: AuthenticatedUser = Depends(require_owner),
) -> dict[str, Any]:
    """Owner-only walk-forward backtest leaderboard."""
    with get_connection(get_settings().db_file, ensure_wal=False) as conn:
        try:
            rows = conn.execute(
                "SELECT id, symbol, strategy_name, exec_mode, bars_tested, oos_trades, oos_win_rate, oos_profit_factor, oos_net_pnl, oos_max_dd_pct, passed, created_at FROM backtest_runs ORDER BY passed DESC, oos_profit_factor DESC, id DESC LIMIT ?;",
                (limit,),
            ).fetchall()
            items = [dict(r) for r in rows]
        except Exception:
            items = []
    return {"runs": items, "count": len(items), "running": _BACKTEST_RUNNING}


@router.post("/backtests/run")
async def owner_trigger_backtest(
    symbols: str = Query(default="BTCUSDT,ETHUSDT,SOLUSDT"),
    interval: Literal["1h", "4h"] = Query(default="4h"),
    days: int = Query(default=180, ge=30, le=365),
    discover: bool = Query(default=True),
    promote: bool = Query(default=False),
    _owner: AuthenticatedUser = Depends(require_owner),
) -> dict[str, Any]:
    """Launch a single RAM-safe background walk-forward backtest (max 5 coins)."""
    global _BACKTEST_RUNNING
    import asyncio
    from app.engine.backtester import run_batch_backtest

    if _BACKTEST_RUNNING:
        raise HTTPException(status_code=409, detail="Backtest already running.")
    sym_list = [s.strip().upper() for s in symbols.split(",") if s.strip() and s.strip().isalnum()][:5]
    if not sym_list:
        raise HTTPException(status_code=400, detail="Provide valid symbols.")

    _BACKTEST_RUNNING = True
    async def _job() -> None:
        global _BACKTEST_RUNNING
        try:
            await run_batch_backtest(sym_list, interval=interval, days=days, discover=discover, promote_shadow=promote)
        finally:
            _BACKTEST_RUNNING = False

    asyncio.create_task(_job())
    return {"status": "started", "symbols": sym_list, "days": days, "promote": promote}


@router.get("/research/diagnostics")
def owner_research_diagnostics(
    account_id: Literal["A", "B"] = Query(default="A"),
    _owner: AuthenticatedUser = Depends(require_owner),
) -> dict[str, Any]:
    """Owner-only multi-dimensional trade & backtest diagnostics (404 to Viewers)."""
    from app.agents.researcher import run_deep_diagnostics
    with get_connection(get_settings().db_file, ensure_wal=False) as conn:
        return run_deep_diagnostics(conn, account_id=account_id, create_proposals=False)

@router.get("/research/blocklist")
def owner_get_blocklist(_owner: AuthenticatedUser = Depends(require_owner)) -> dict[str, Any]:
    """Owner-only blocklist, auto-block toggle & latest AI daily report."""
    import json as _j
    from app.agents.researcher import get_blocklist
    with get_connection(get_settings().db_file, ensure_wal=False) as conn:
        bl = get_blocklist(conn)
        row = conn.execute("SELECT value FROM settings WHERE key = 'ai_daily_report' LIMIT 1;").fetchone()
        rep = None
        if row and row["value"]:
            try:
                rep = _j.loads(row["value"])
            except ValueError:
                rep = None
    return {**bl, "ai_daily_report": rep}


@router.post("/research/blocklist")
def owner_update_blocklist(
    kind: Literal["symbol", "pkt_hour", "auto_block"] = Query(...),
    value: str = Query(default=""),
    block: bool = Query(default=True),
    _owner: AuthenticatedUser = Depends(require_owner),
) -> dict[str, Any]:
    """Owner-only 1-click Block / Unblock coin, PKT hour, or toggle auto-block."""
    from app.agents.researcher import set_auto_block, set_block_item
    with transaction(get_settings().db_file) as conn:
        if kind == "auto_block":
            return set_auto_block(conn, block)
        if not value.strip():
            raise HTTPException(status_code=400, detail="Value is required.")
        return set_block_item(conn, kind, value, block=block)
