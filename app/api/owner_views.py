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
                ORDER BY CASE status WHEN 'TESTING' THEN 0 WHEN 'PROMOTED' THEN 1 ELSE 2 END, id DESC;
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
