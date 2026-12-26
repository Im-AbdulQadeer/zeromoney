"""Owner-ONLY secret API endpoints (returns 404 to Viewers, 401 unauthenticated)."""

from __future__ import annotations

import json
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
from app.core.database import get_connection, transaction, utc_now_iso
from app.engine.knowledge_vault import get_vault_summary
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


@router.get("/shadow")
def owner_shadow(_owner: AuthenticatedUser = Depends(require_owner)) -> dict[str, Any]:
    with get_connection(get_settings().db_file, ensure_wal=False) as conn:
        strats = [
            {
                **dict(r),
                "params": json.loads(r["params_json"] or "{}"),
            }
            for r in conn.execute(
                """
                SELECT * FROM shadow_strategies
                ORDER BY CASE status WHEN 'PROMOTED' THEN 0 WHEN 'TESTING' THEN 1 ELSE 2 END, id DESC;
                """
            ).fetchall()
        ]
        trades = [
            dict(r)
            for r in conn.execute("SELECT * FROM shadow_trades ORDER BY id DESC LIMIT 100;").fetchall()
        ]
    return {"strategies": strats, "recent_trades": trades}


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

    async def _job() -> None:
        global _BACKTEST_RUNNING
        _BACKTEST_RUNNING = True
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
