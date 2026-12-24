"""Safe online SQLite backup, 14-day retention pruning, download validation & restore.

Uses sqlite3.Connection.backup() so WAL-mode live databases are never corrupted.
Rejects zip-slip paths, oversized uploads (>25 MB), and corrupted SQLite files.
"""

from __future__ import annotations

import io
import json
import os
import re
import sqlite3
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core.config import APP_VERSION
from app.core.database import utc_now_iso

BACKUP_FILENAME_RE = re.compile(r"^zm-backup-\d{8}-\d{6}(?:-[a-z0-9_]{1,20})?\.zip$")
MAX_RESTORE_BYTES = 25 * 1024 * 1024  # 25 MB safety cap
MAX_DB_UNCOMPRESSED_BYTES = 100 * 1024 * 1024


def is_safe_backup_filename(name: str) -> bool:
    return bool(BACKUP_FILENAME_RE.match(name.strip()))


def resolve_backup_file(backup_dir: Path, filename: str) -> Path | None:
    """Strictly validate filename and block any path traversal."""
    clean = filename.strip()
    if not is_safe_backup_filename(clean):
        return None
    base = backup_dir.resolve()
    target = (base / clean).resolve()
    if target.parent != base or not target.is_file():
        return None
    return target


def create_backup(
    db_path: Path,
    backup_dir: Path,
    *,
    note: str = "manual",
    keep: int = 14,
) -> dict[str, Any]:
    """Create a compressed online SQLite backup + meta.json (+ vapid.pem if present)."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    if not db_path.is_file():
        raise FileNotFoundError(f"Database file not found: {db_path}")

    safe_note = re.sub(r"[^a-z0-9_]+", "_", note.lower()).strip("_")[:18] or "manual"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_name = f"zm-backup-{stamp}-{safe_note}.zip"
    out_path = backup_dir / out_name
    counter = 1
    while out_path.exists():
        suffix = f"{safe_note}_{counter}"[:20]
        out_name = f"zm-backup-{stamp}-{suffix}.zip"
        out_path = backup_dir / out_name
        counter += 1

    with tempfile.TemporaryDirectory() as td:
        snap_db = Path(td) / "zeromoney.db"
        src = sqlite3.connect(str(db_path), timeout=10.0)
        dst = sqlite3.connect(str(snap_db))
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()

        meta = {
            "app_version": APP_VERSION,
            "created_at": utc_now_iso(),
            "note": safe_note,
            "includes_vapid": False,
        }
        vapid_pem = db_path.parent / "vapid.pem"
        has_vapid = vapid_pem.is_file()
        meta["includes_vapid"] = has_vapid

        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(snap_db, arcname="zeromoney.db")
            zf.writestr("meta.json", json.dumps(meta, indent=2))
            if has_vapid:
                zf.write(vapid_pem, arcname="vapid.pem")

    try:
        os.chmod(out_path, 0o600)
    except OSError:
        pass

    pruned = prune_old_backups(backup_dir, keep=keep)
    return {
        "filename": out_name,
        "size_bytes": out_path.stat().st_size,
        "created_at": meta["created_at"],
        "note": safe_note,
        "pruned_count": pruned,
    }


def list_backups(backup_dir: Path) -> list[dict[str, Any]]:
    if not backup_dir.is_dir():
        return []
    files = sorted(
        (p for p in backup_dir.iterdir() if p.is_file() and is_safe_backup_filename(p.name)),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    out: list[dict[str, Any]] = []
    for p in files:
        st = p.stat()
        out.append(
            {
                "filename": p.name,
                "size_bytes": st.st_size,
                "created_at": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(timespec="seconds"),
            }
        )
    return out


def prune_old_backups(backup_dir: Path, *, keep: int = 14) -> int:
    """Keep the latest `keep` backup archives and delete older ones."""
    if not backup_dir.is_dir() or keep < 1:
        return 0
    files = sorted(
        (p for p in backup_dir.iterdir() if p.is_file() and is_safe_backup_filename(p.name)),
        key=lambda p: (p.stat().st_mtime, p.name),
        reverse=True,
    )
    removed = 0
    for old in files[keep:]:
        try:
            old.unlink()
            removed += 1
        except OSError:
            pass
    return removed


def restore_backup_bytes(
    raw_zip_bytes: bytes,
    db_path: Path,
    backup_dir: Path,
    *,
    keep: int = 14,
) -> dict[str, Any]:
    """Validate uploaded backup archive, save pre-restore backup, and restore online."""
    if not raw_zip_bytes:
        raise ValueError("Backup file is empty.")
    if len(raw_zip_bytes) > MAX_RESTORE_BYTES:
        raise ValueError("Backup exceeds maximum allowed size (25 MB).")

    try:
        zf = zipfile.ZipFile(io.BytesIO(raw_zip_bytes), "r")
    except zipfile.BadZipFile as exc:
        raise ValueError("Invalid ZIP archive.") from exc

    with zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise ValueError(f"Corrupted archive member: {bad_member}")

        names = zf.namelist()
        for nm in names:
            if nm.startswith("/") or ".." in Path(nm).parts:
                raise ValueError("Unsafe archive path detected.")

        if "zeromoney.db" not in names:
            raise ValueError("Archive missing required zeromoney.db file.")

        db_info = zf.getinfo("zeromoney.db")
        if db_info.file_size <= 0 or db_info.file_size > MAX_DB_UNCOMPRESSED_BYTES:
            raise ValueError("Invalid database size inside backup.")

        with tempfile.TemporaryDirectory() as td:
            cand_db = Path(td) / "zeromoney.db"
            cand_db.write_bytes(zf.read("zeromoney.db"))

            # Verify SQLite integrity before touching live database!
            check_conn = sqlite3.connect(str(cand_db))
            try:
                res = check_conn.execute("PRAGMA integrity_check;").fetchone()
                if res is None or str(res[0]).lower() != "ok":
                    raise ValueError("Backup SQLite integrity check failed.")
                tables = {
                    str(r[0])
                    for r in check_conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
                }
                if not {"accounts", "users", "trades"}.issubset(tables):
                    raise ValueError("Backup archive is missing core terminal tables.")
            finally:
                check_conn.close()

            safety = None
            if db_path.is_file():
                safety = create_backup(db_path, backup_dir, note="pre_restore", keep=keep)

            db_path.parent.mkdir(parents=True, exist_ok=True)
            src = sqlite3.connect(str(cand_db))
            dst = sqlite3.connect(str(db_path), timeout=10.0)
            try:
                src.backup(dst)
                dst.execute("PRAGMA journal_mode=WAL;")
            finally:
                dst.close()
                src.close()

            restored_vapid = False
            if "vapid.pem" in names:
                v_info = zf.getinfo("vapid.pem")
                if 0 < v_info.file_size < 16_384:
                    vapid_path = db_path.parent / "vapid.pem"
                    vapid_path.write_bytes(zf.read("vapid.pem"))
                    try:
                        os.chmod(vapid_path, 0o600)
                    except OSError:
                        pass
                    restored_vapid = True

    return {
        "restored": True,
        "safety_backup": safety["filename"] if safety else None,
        "restored_vapid": restored_vapid,
    }
