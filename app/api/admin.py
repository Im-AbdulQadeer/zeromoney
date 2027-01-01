"""Hidden Admin Panel routes (/ctrl-<ADMIN_SLUG>/) — strictly Owner-only."""

from __future__ import annotations

import asyncio
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from app.core.auth import (
    AuthenticatedUser,
    get_optional_user,
    get_client_ip,
    hash_password,
    is_valid_admin_slug,
    log_audit,
    normalize_email,
)
from app.core.backup import create_backup, list_backups, resolve_backup_file, restore_backup_bytes
from app.core.config import get_settings
from app.core.database import get_connection, today_in_timezone, transaction, utc_now_iso
from app.engine.market_data import MarketDataService
from app.engine.scheduler import AutonomousScheduler

TEMPLATES_DIR = Path(__file__).resolve().parents[1] / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

router = APIRouter(tags=["admin-hidden"])


def _check_slug(admin_slug: str) -> str:
    cfg = get_settings()
    if not is_valid_admin_slug(admin_slug, settings=cfg):
        raise HTTPException(status_code=404, detail="Not found.")
    return admin_slug


def _require_admin_owner(
    admin_slug: str,
    user: AuthenticatedUser | None = Depends(get_optional_user),
) -> AuthenticatedUser:
    _check_slug(admin_slug)
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required.")
    if user.role != "OWNER":
        raise HTTPException(status_code=404, detail="Not found.")
    return user


def _read_linux_ram() -> tuple[int | None, int | None]:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None, None
    try:
        vals: dict[str, int] = {}
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] in {"MemTotal:", "MemAvailable:"}:
                vals[parts[0]] = int(parts[1]) // 1024
        total = vals.get("MemTotal:")
        avail = vals.get("MemAvailable:")
        if total is not None and avail is not None:
            return total - avail, total
    except Exception:
        pass
    return None, None


def _normalize_expires_at(raw_iso: str | None, preset_hours: int | None) -> str | None:
    if preset_hours is not None:
        return (datetime.now(timezone.utc) + timedelta(hours=int(preset_hours))).isoformat(timespec="seconds")
    if raw_iso is None:
        return None
    clean = raw_iso.strip()
    if not clean:
        return ""
    try:
        dt = datetime.fromisoformat(clean.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat(timespec="seconds")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid expiry date format.") from exc


class ViewerCreatePayload(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=6, max_length=256)
    expires_at: str | None = Field(default=None, max_length=64)
    preset_hours: int | None = Field(default=None, ge=1, le=87600)


class ViewerUpdatePayload(BaseModel):
    is_active: bool | None = None
    password: str | None = Field(default=None, min_length=6, max_length=256)
    expires_at: str | None = Field(default=None, max_length=64)
    preset_hours: int | None = Field(default=None, ge=1, le=87600)


class ResetPayload(BaseModel):
    target: Literal["A", "B", "BOTH"]
    confirm: str


@router.get("/ctrl-{admin_slug}/login", response_class=HTMLResponse, include_in_schema=False)
def admin_login_page(
    admin_slug: str,
    request: Request,
    user: AuthenticatedUser | None = Depends(get_optional_user),
):
    slug = _check_slug(admin_slug)
    if user is not None and user.role == "OWNER":
        return RedirectResponse(url=f"/ctrl-{slug}/", status_code=302)
    return templates.TemplateResponse(request, "admin/login.html", {"request": request, "slug": slug})


@router.get("/ctrl-{admin_slug}/", response_class=HTMLResponse, include_in_schema=False)
def admin_dashboard_page(
    admin_slug: str,
    request: Request,
    user: AuthenticatedUser | None = Depends(get_optional_user),
):
    slug = _check_slug(admin_slug)
    if user is None:
        return RedirectResponse(url=f"/ctrl-{slug}/login", status_code=302)
    if user.role != "OWNER":
        raise HTTPException(status_code=404, detail="Not found.")
    cfg = get_settings()
    return templates.TemplateResponse(
        request,
        "admin/dashboard.html",
        {
            "request": request,
            "user": user,
            "active_nav": "admin",
            "slug": slug,
            "contact_email": cfg.contact_email,
            "portfolio_url": cfg.portfolio_url,
        },
    )


@router.get("/ctrl-{admin_slug}/api/system")
def admin_system_health(
    admin_slug: str,
    request: Request,
    _owner: AuthenticatedUser = Depends(_require_admin_owner),
) -> dict[str, Any]:
    ram_used, ram_total = _read_linux_ram()
    disk = shutil.disk_usage(get_settings().db_file.parent if get_settings().db_file.parent.exists() else Path.cwd())
    md: MarketDataService | None = getattr(request.app.state, "market_data", None)
    sc: AutonomousScheduler | None = getattr(request.app.state, "scheduler", None)
    ms = md.get_status() if isinstance(md, MarketDataService) else {"ws_connected": False, "total_coins": 0}
    return {
        "ram_used_mb": ram_used,
        "ram_total_mb": ram_total,
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "ws_connected": bool(ms.get("ws_connected", False)),
        "coins_count": int(ms.get("total_coins", 0)),
        "scheduler_running": bool(sc.is_running) if isinstance(sc, AutonomousScheduler) else False,
    }


@router.get("/ctrl-{admin_slug}/api/viewers")
def admin_list_viewers(
    admin_slug: str,
    _owner: AuthenticatedUser = Depends(_require_admin_owner),
) -> dict[str, Any]:
    with get_connection(get_settings().db_file, ensure_wal=False) as conn:
        rows = conn.execute(
            "SELECT id, email, is_active, expires_at, created_at FROM users WHERE role = 'VIEWER' ORDER BY id DESC;"
        ).fetchall()
    return {"viewers": [dict(r) for r in rows]}


@router.post("/ctrl-{admin_slug}/api/viewers")
def admin_create_viewer(
    admin_slug: str,
    payload: ViewerCreatePayload,
    request: Request,
    owner: AuthenticatedUser = Depends(_require_admin_owner),
) -> dict[str, Any]:
    email = normalize_email(payload.email)
    now_iso = utc_now_iso()
    exp = _normalize_expires_at(payload.expires_at, payload.preset_hours)
    exp_val = None if (exp is None or exp == "") else exp
    with transaction(get_settings().db_file) as conn:
        dup = conn.execute("SELECT id FROM users WHERE email = ? LIMIT 1;", (email,)).fetchone()
        if dup is not None:
            raise HTTPException(status_code=409, detail="Email already exists.")
        cur = conn.execute(
            "INSERT INTO users (email, password_hash, role, is_active, expires_at, created_at) VALUES (?, ?, 'VIEWER', 1, ?, ?);",
            (email, hash_password(payload.password), exp_val, now_iso),
        )
        vid = int(cur.lastrowid or 0)
        log_audit(conn, owner.id, "VIEWER_CREATED", email, get_client_ip(request), {"expires_at": exp_val})
    return {"id": vid, "email": email, "is_active": True, "expires_at": exp_val}


@router.patch("/ctrl-{admin_slug}/api/viewers/{viewer_id}")
def admin_update_viewer(
    admin_slug: str,
    viewer_id: int,
    payload: ViewerUpdatePayload,
    request: Request,
    owner: AuthenticatedUser = Depends(_require_admin_owner),
) -> dict[str, Any]:
    ip = get_client_ip(request)
    with transaction(get_settings().db_file) as conn:
        row = conn.execute(
            "SELECT id, email FROM users WHERE id = ? AND role = 'VIEWER' LIMIT 1;",
            (viewer_id,),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Viewer not found.")
        if payload.is_active is not None:
            conn.execute("UPDATE users SET is_active = ? WHERE id = ?;", (1 if payload.is_active else 0, viewer_id))
            if not payload.is_active:
                conn.execute("UPDATE sessions SET is_active = 0 WHERE user_id = ?;", (viewer_id,))
                conn.execute("DELETE FROM push_subscriptions WHERE user_id = ?;", (viewer_id,))
            log_audit(conn, owner.id, "VIEWER_STATUS_CHANGED", str(row["email"]), ip, {"is_active": payload.is_active})
        if payload.password is not None:
            conn.execute("UPDATE users SET password_hash = ? WHERE id = ?;", (hash_password(payload.password), viewer_id))
            conn.execute("UPDATE sessions SET is_active = 0 WHERE user_id = ?;", (viewer_id,))
            conn.execute("DELETE FROM push_subscriptions WHERE user_id = ?;", (viewer_id,))
            log_audit(conn, owner.id, "VIEWER_PASSWORD_RESET", str(row["email"]), ip)
        if payload.expires_at is not None or payload.preset_hours is not None:
            exp = _normalize_expires_at(payload.expires_at, payload.preset_hours)
            exp_val = None if (exp is None or exp == "") else exp
            conn.execute("UPDATE users SET expires_at = ? WHERE id = ?;", (exp_val, viewer_id))
            log_audit(conn, owner.id, "VIEWER_EXPIRY_UPDATED", str(row["email"]), ip, {"expires_at": exp_val})
    return {"id": viewer_id, "updated": True}


@router.delete("/ctrl-{admin_slug}/api/viewers/{viewer_id}")
def admin_delete_viewer(
    admin_slug: str,
    viewer_id: int,
    request: Request,
    owner: AuthenticatedUser = Depends(_require_admin_owner),
) -> dict[str, Any]:
    with transaction(get_settings().db_file) as conn:
        row = conn.execute(
            "SELECT email FROM users WHERE id = ? AND role = 'VIEWER' LIMIT 1;",
            (viewer_id,),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Viewer not found.")
        conn.execute("DELETE FROM push_subscriptions WHERE user_id = ?;", (viewer_id,))
        conn.execute("DELETE FROM users WHERE id = ? AND role = 'VIEWER';", (viewer_id,))
        log_audit(conn, owner.id, "VIEWER_DELETED", str(row["email"]), get_client_ip(request))
    return {"deleted": True}


@router.get("/ctrl-{admin_slug}/api/sessions")
def admin_sessions(
    admin_slug: str,
    _owner: AuthenticatedUser = Depends(_require_admin_owner),
) -> dict[str, Any]:
    with get_connection(get_settings().db_file, ensure_wal=False) as conn:
        rows = conn.execute(
            """
            SELECT s.id, u.email, u.role, s.ip_address, s.device_label,
                   s.is_active, s.created_at, s.last_seen
            FROM sessions s
            JOIN users u ON u.id = s.user_id
            ORDER BY s.id DESC
            LIMIT 100;
            """
        ).fetchall()
    return {"sessions": [dict(r) for r in rows]}


@router.post("/ctrl-{admin_slug}/api/viewers/revoke-all")
def admin_revoke_all_viewers(
    admin_slug: str,
    request: Request,
    owner: AuthenticatedUser = Depends(_require_admin_owner),
) -> dict[str, int]:
    with transaction(get_settings().db_file) as conn:
        cur = conn.execute(
            "UPDATE sessions SET is_active = 0 WHERE is_active = 1 AND user_id IN (SELECT id FROM users WHERE role = 'VIEWER');"
        )
        conn.execute("DELETE FROM push_subscriptions WHERE user_id IN (SELECT id FROM users WHERE role = 'VIEWER');")
        log_audit(conn, owner.id, "ALL_VIEWER_SESSIONS_REVOKED", "viewers", get_client_ip(request))
    return {"revoked": max(0, int(cur.rowcount or 0))}


@router.post("/ctrl-{admin_slug}/api/sessions/{session_id}/revoke")
def admin_revoke_session(
    admin_slug: str,
    session_id: int,
    request: Request,
    owner: AuthenticatedUser = Depends(_require_admin_owner),
) -> dict[str, Any]:
    with transaction(get_settings().db_file) as conn:
        srow = conn.execute("SELECT user_id FROM sessions WHERE id = ? LIMIT 1;", (session_id,)).fetchone()
        conn.execute("UPDATE sessions SET is_active = 0 WHERE id = ?;", (session_id,))
        if srow is not None:
            _uid = int(srow["user_id"])
            _left = int(conn.execute("SELECT COUNT(*) FROM sessions WHERE user_id = ? AND is_active = 1;", (_uid,)).fetchone()[0])
            if _left == 0:
                conn.execute("DELETE FROM push_subscriptions WHERE user_id = ?;", (_uid,))
        log_audit(conn, owner.id, "SESSION_REVOKED", str(session_id), get_client_ip(request))
    return {"revoked": True}


@router.get("/ctrl-{admin_slug}/api/audit")
def admin_audit(
    admin_slug: str,
    limit: int = Query(default=100, ge=1, le=500),
    _owner: AuthenticatedUser = Depends(_require_admin_owner),
) -> dict[str, Any]:
    with get_connection(get_settings().db_file, ensure_wal=False) as conn:
        rows = conn.execute(
            "SELECT id, user_id, action, target, ip_address, details_json, created_at FROM audit_logs ORDER BY id DESC LIMIT ?;",
            (limit,),
        ).fetchall()
    return {"logs": [dict(r) for r in rows]}


@router.post("/ctrl-{admin_slug}/api/reset")
def admin_reset_accounts(
    admin_slug: str,
    payload: ResetPayload,
    request: Request,
    owner: AuthenticatedUser = Depends(_require_admin_owner),
) -> dict[str, Any]:
    expected = f"RESET {payload.target}"
    if payload.confirm.strip() != expected:
        raise HTTPException(status_code=400, detail=f"Confirmation must match '{expected}'.")

    cfg = get_settings()
    safety = create_backup(cfg.db_file, cfg.backup_path, note=f"pre_reset_{payload.target.lower()}", keep=cfg.backup_retention_days)
    targets = ("A", "B") if payload.target == "BOTH" else (payload.target,)
    now_iso = utc_now_iso()
    today_pkt = today_in_timezone(cfg.timezone)

    with transaction(cfg.db_file) as conn:
        for acct in targets:
            conn.execute("DELETE FROM trades WHERE account_id = ?;", (acct,))
            conn.execute("DELETE FROM signals WHERE account_id = ?;", (acct,))
            conn.execute("DELETE FROM equity_snapshots WHERE account_id = ?;", (acct,))
            conn.execute("DELETE FROM reports WHERE account_id = ?;", (acct,))
            conn.execute("DELETE FROM notifications WHERE account_id = ?;", (acct,))
            conn.execute(
                """
                UPDATE accounts
                SET cash = start_balance, equity = start_balance,
                    daily_loss_used = 0.0, consecutive_losses = 0,
                    paused_until = NULL, trading_day = ?,
                    reset_count = reset_count + 1, updated_at = ?
                WHERE id = ?;
                """,
                (today_pkt, now_iso, acct),
            )
        if payload.target in ("A", "BOTH"):
            conn.execute("DELETE FROM knowledge_vault;")
        log_audit(conn, owner.id, f"ACCOUNT_RESET_{payload.target}", payload.target, get_client_ip(request), {"safety_backup": safety["filename"]})

    return {"reset": payload.target, "safety_backup": safety["filename"]}


@router.get("/ctrl-{admin_slug}/api/backups")
def admin_list_backups(
    admin_slug: str,
    _owner: AuthenticatedUser = Depends(_require_admin_owner),
) -> dict[str, Any]:
    return {"backups": list_backups(get_settings().backup_path)}


@router.post("/ctrl-{admin_slug}/api/backups")
def admin_create_backup(
    admin_slug: str,
    request: Request,
    owner: AuthenticatedUser = Depends(_require_admin_owner),
) -> dict[str, Any]:
    cfg = get_settings()
    res = create_backup(cfg.db_file, cfg.backup_path, note="manual", keep=cfg.backup_retention_days)
    with transaction(cfg.db_file) as conn:
        log_audit(conn, owner.id, "BACKUP_CREATED", res["filename"], get_client_ip(request))
    return res


@router.get("/ctrl-{admin_slug}/api/backups/{filename}/download")
def admin_download_backup(
    admin_slug: str,
    filename: str,
    request: Request,
    owner: AuthenticatedUser = Depends(_require_admin_owner),
):
    target = resolve_backup_file(get_settings().backup_path, filename)
    if target is None:
        raise HTTPException(status_code=400, detail="Invalid or missing backup filename.")
    with transaction(get_settings().db_file) as conn:
        log_audit(conn, owner.id, "BACKUP_DOWNLOADED", target.name, get_client_ip(request))
    return FileResponse(path=str(target), filename=target.name, media_type="application/zip")


@router.post("/ctrl-{admin_slug}/api/backups/restore")
async def admin_restore_backup(
    admin_slug: str,
    request: Request,
    owner: AuthenticatedUser = Depends(_require_admin_owner),
) -> dict[str, Any]:
    raw = await request.body()
    cfg = get_settings()
    try:
        import asyncio as _aio_r
        from pathlib import Path as _Path_r
        from app.core.database import _get_write_lock as _get_wl_r, init_db as _init_db_r
        def _do_restore():
            with _get_wl_r(_Path_r(cfg.db_file).resolve()):
                _r = restore_backup_bytes(raw, cfg.db_file, cfg.backup_path, keep=cfg.backup_retention_days)
                _init_db_r(cfg.db_file)
                return _r
        res = await _aio_r.to_thread(_do_restore)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    with transaction(cfg.db_file) as conn:
        log_audit(conn, owner.id, "BACKUP_RESTORED", "zeromoney.db", get_client_ip(request), res)
    return res


@router.post("/ctrl-{admin_slug}/api/scan-now")
async def admin_scan_now(
    admin_slug: str,
    request: Request,
    owner: AuthenticatedUser = Depends(_require_admin_owner),
) -> dict[str, Any]:
    sc: AutonomousScheduler | None = getattr(request.app.state, "scheduler", None)
    if not isinstance(sc, AutonomousScheduler):
        raise HTTPException(status_code=503, detail="Scheduler unavailable.")
    asyncio.create_task(sc.run_scan_cycle())
    with transaction(get_settings().db_file) as conn:
        log_audit(conn, owner.id, "MANUAL_SCAN_TRIGGERED", "scheduler", get_client_ip(request))
    return {"status": "triggered"}


@router.post("/ctrl-{admin_slug}/api/test-notification")
def admin_test_notification(
    admin_slug: str,
    request: Request,
    account_id: Literal["A", "B"] = Query(default="A"),
    owner: AuthenticatedUser = Depends(_require_admin_owner),
) -> dict[str, Any]:
    with transaction(get_settings().db_file) as conn:
        conn.execute(
            """
            INSERT INTO notifications (account_id, audience, ntype, title, body, sentiment, is_read, created_at)
            VALUES (?, 'OWNER', 'test', ?, ?, 'PROFIT', 0, ?);
            """,
            (account_id, f"[{account_id}] Test Alert", "Zero Money Terminal notification channel working!", utc_now_iso()),
        )
        log_audit(conn, owner.id, "TEST_NOTIFICATION", account_id, get_client_ip(request))
    return {"queued": True, "account_id": account_id}
