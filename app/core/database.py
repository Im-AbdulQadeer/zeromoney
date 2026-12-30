"""Lightweight SQLite (WAL) database helper and schema initialization."""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.core.config import get_settings

PKT_FALLBACK_TZ = timezone(timedelta(hours=5), name="PKT")

_locks_guard = threading.Lock()
_write_locks: dict[Path, threading.RLock] = {}

SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS accounts (
        id TEXT PRIMARY KEY CHECK (id IN ('A', 'B')),
        name TEXT NOT NULL,
        start_balance REAL NOT NULL CHECK (start_balance > 0),
        cash REAL NOT NULL,
        equity REAL NOT NULL,
        daily_loss_limit REAL NOT NULL CHECK (daily_loss_limit >= 0),
        daily_loss_used REAL NOT NULL DEFAULT 0.0 CHECK (daily_loss_used >= 0),
        max_open_trades INTEGER NOT NULL CHECK (max_open_trades > 0),
        consecutive_losses INTEGER NOT NULL DEFAULT 0 CHECK (consecutive_losses >= 0),
        paused_until TEXT,
        trading_day TEXT NOT NULL,
        reset_count INTEGER NOT NULL DEFAULT 0 CHECK (reset_count >= 0),
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        email TEXT NOT NULL UNIQUE,
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL CHECK (role IN ('OWNER', 'VIEWER')),
        is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS sessions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        token_hash TEXT NOT NULL UNIQUE,
        ip_address TEXT,
        user_agent TEXT,
        device_label TEXT,
        is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
        created_at TEXT NOT NULL,
        last_seen TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS audit_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
        action TEXT NOT NULL,
        target TEXT,
        ip_address TEXT,
        details_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS coins (
        symbol TEXT PRIMARY KEY,
        status TEXT NOT NULL,
        is_eligible INTEGER NOT NULL DEFAULT 0 CHECK (is_eligible IN (0, 1)),
        block_reason TEXT,
        tick_size REAL,
        step_size REAL,
        min_qty REAL,
        min_notional REAL,
        last_price REAL,
        change_24h_pct REAL,
        volume_24h REAL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS signals (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        account_id TEXT NOT NULL CHECK (account_id IN ('A', 'B')) REFERENCES accounts(id),
        symbol TEXT NOT NULL,
        side TEXT NOT NULL,
        timeframe TEXT NOT NULL,
        tier TEXT NOT NULL CHECK (tier IN ('STRONG', 'PRACTICE')),
        score INTEGER NOT NULL,
        entry_low REAL NOT NULL,
        entry_high REAL NOT NULL,
        stop_loss REAL NOT NULL,
        tp1 REAL,
        tp2 REAL,
        rr REAL,
        status TEXT NOT NULL DEFAULT 'PENDING',
        strategy_name TEXT,
        technique_name TEXT,
        regime TEXT,
        rules_matched_json TEXT NOT NULL DEFAULT '[]',
        score_breakdown_json TEXT NOT NULL DEFAULT '{}',
        time_machine_json TEXT NOT NULL DEFAULT '{}',
        expires_at TEXT,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS trades (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        account_id TEXT NOT NULL CHECK (account_id IN ('A', 'B')) REFERENCES accounts(id),
        signal_id INTEGER REFERENCES signals(id) ON DELETE SET NULL,
        symbol TEXT NOT NULL,
        side TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('OPEN', 'PARTIAL', 'CLOSED')),
        qty REAL NOT NULL CHECK (qty > 0),
        remaining_qty REAL NOT NULL CHECK (remaining_qty >= 0 AND remaining_qty <= qty),
        entry_price REAL NOT NULL CHECK (entry_price > 0),
        stop_loss REAL NOT NULL,
        initial_stop_loss REAL NOT NULL,
        tp1 REAL,
        tp2 REAL,
        exit_price REAL,
        realized_pnl REAL NOT NULL DEFAULT 0.0,
        fees_paid REAL NOT NULL DEFAULT 0.0 CHECK (fees_paid >= 0),
        profit_locked INTEGER NOT NULL DEFAULT 0 CHECK (profit_locked IN (0, 1)),
        trailing_stop REAL,
        exit_reason TEXT,
        strategy_name TEXT,
        technique_name TEXT,
        regime TEXT,
        auditor_grade TEXT,
        opened_at TEXT NOT NULL,
        closed_at TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS equity_snapshots (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        account_id TEXT NOT NULL CHECK (account_id IN ('A', 'B')) REFERENCES accounts(id),
        equity REAL NOT NULL,
        cash REAL NOT NULL,
        unrealized_pnl REAL NOT NULL DEFAULT 0.0,
        recorded_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS follow_pins (
        user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        symbol TEXT NOT NULL,
        created_at TEXT NOT NULL,
        PRIMARY KEY (user_id, symbol)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS shadow_strategies (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL UNIQUE,
        technique_name TEXT NOT NULL,
        params_json TEXT NOT NULL DEFAULT '{}',
        status TEXT NOT NULL CHECK (status IN ('TESTING', 'PROMOTED', 'ARCHIVED')),
        closed_trades INTEGER NOT NULL DEFAULT 0,
        win_rate REAL NOT NULL DEFAULT 0.0,
        net_roi_pct REAL NOT NULL DEFAULT 0.0,
        profit_factor REAL NOT NULL DEFAULT 0.0,
        max_drawdown_pct REAL NOT NULL DEFAULT 0.0,
        created_at TEXT NOT NULL,
        evaluated_at TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS shadow_trades (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        strategy_id INTEGER NOT NULL REFERENCES shadow_strategies(id) ON DELETE CASCADE,
        symbol TEXT NOT NULL,
        side TEXT NOT NULL,
        entry_price REAL NOT NULL,
        stop_loss REAL NOT NULL,
        tp1 REAL,
        tp2 REAL,
        exit_price REAL,
        qty REAL NOT NULL,
        pnl REAL NOT NULL DEFAULT 0.0,
        fees REAL NOT NULL DEFAULT 0.0,
        status TEXT NOT NULL,
        opened_at TEXT NOT NULL,
        closed_at TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS knowledge_vault (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        pattern_key TEXT NOT NULL UNIQUE,
        symbol TEXT,
        regime TEXT,
        strategy_name TEXT,
        technique_name TEXT,
        session_hour INTEGER,
        trades_count INTEGER NOT NULL DEFAULT 0,
        wins INTEGER NOT NULL DEFAULT 0,
        total_pnl REAL NOT NULL DEFAULT 0.0,
        profit_factor REAL NOT NULL DEFAULT 0.0,
        approved_for_b INTEGER NOT NULL DEFAULT 0 CHECK (approved_for_b IN (0, 1)),
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS research_notes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        source TEXT,
        title TEXT NOT NULL,
        summary TEXT,
        lesson TEXT,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS agent_runs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        agent_name TEXT NOT NULL,
        layer TEXT,
        status TEXT NOT NULL,
        latency_ms INTEGER,
        summary TEXT,
        error TEXT,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS agent_messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        from_agent TEXT NOT NULL,
        to_agent TEXT NOT NULL,
        kind TEXT,
        message TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS issues_tickets (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        severity TEXT NOT NULL,
        component TEXT,
        title TEXT NOT NULL,
        evidence TEXT,
        status TEXT NOT NULL DEFAULT 'OPEN',
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS fix_proposals (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        issue_id INTEGER REFERENCES issues_tickets(id) ON DELETE SET NULL,
        title TEXT NOT NULL,
        proposal_json TEXT NOT NULL DEFAULT '{}',
        status TEXT NOT NULL DEFAULT 'PENDING' CHECK (status IN ('PENDING', 'APPROVED', 'DISMISSED')),
        created_at TEXT NOT NULL,
        resolved_at TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS reports (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        report_date TEXT NOT NULL,
        account_id TEXT NOT NULL CHECK (account_id IN ('A', 'B')) REFERENCES accounts(id),
        payload_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        UNIQUE (report_date, account_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS notifications (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        account_id TEXT CHECK (account_id IN ('A', 'B')),
        audience TEXT NOT NULL DEFAULT 'ALL' CHECK (audience IN ('ALL', 'OWNER')),
        ntype TEXT NOT NULL,
        title TEXT NOT NULL,
        body TEXT NOT NULL,
        sentiment TEXT,
        is_read INTEGER NOT NULL DEFAULT 0 CHECK (is_read IN (0, 1)),
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS push_subscriptions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
        endpoint TEXT NOT NULL UNIQUE,
        p256dh TEXT NOT NULL,
        auth TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS llm_usage (
        usage_date TEXT NOT NULL,
        provider TEXT NOT NULL,
        requests INTEGER NOT NULL DEFAULT 0,
        failures INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (usage_date, provider)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS settings (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
)

INDEX_STATEMENTS: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_trades_account_status ON trades (account_id, status)",
    "CREATE INDEX IF NOT EXISTS idx_signals_account_status ON signals (account_id, status)",
    "CREATE INDEX IF NOT EXISTS idx_signals_symbol_created ON signals (symbol, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_trades_symbol_opened ON trades (symbol, opened_at)",
    "CREATE INDEX IF NOT EXISTS idx_shadow_trades_strategy_status ON shadow_trades (strategy_id, status)",
    "CREATE INDEX IF NOT EXISTS idx_reports_date_account ON reports (report_date, account_id)",
    "CREATE INDEX IF NOT EXISTS idx_equity_account_recorded ON equity_snapshots (account_id, recorded_at)",
    "CREATE INDEX IF NOT EXISTS idx_sessions_user_active ON sessions (user_id, is_active)",
    "CREATE INDEX IF NOT EXISTS idx_notifications_audience_read ON notifications (audience, is_read)",
    "CREATE INDEX IF NOT EXISTS idx_coins_eligible ON coins (is_eligible, symbol)",
)


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted as ISO-8601 (second precision)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def today_in_timezone(tz_name: str = "Asia/Karachi") -> str:
    """Return YYYY-MM-DD date string for the given timezone (safe PKT fallback)."""
    try:
        tz = ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        tz = PKT_FALLBACK_TZ if tz_name == "Asia/Karachi" else timezone.utc
    return datetime.now(tz).date().isoformat()


def _resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve explicit or configured database path."""
    raw = db_path if db_path is not None else get_settings().db_file
    return Path(raw).expanduser().resolve()


def _get_write_lock(resolved_path: Path) -> threading.RLock:
    """Return the process-local reentrant write lock for a database path."""
    with _locks_guard:
        lock = _write_locks.get(resolved_path)
        if lock is None:
            lock = threading.RLock()
            _write_locks[resolved_path] = lock
        return lock


def _open_configured_connection(resolved_path: Path, *, ensure_wal: bool) -> sqlite3.Connection:
    """Open a short-lived SQLite connection with low-RAM safety PRAGMAs."""
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved_path), timeout=5.0, isolation_level=None)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA cache_size=-4000;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        if ensure_wal:
            mode_row = conn.execute("PRAGMA journal_mode;").fetchone()
            current_mode = str(mode_row[0]).lower() if mode_row is not None else ""
            if current_mode != "wal":
                lock = _get_write_lock(resolved_path)
                with lock:
                    conn.execute("PRAGMA journal_mode=WAL;")
    except Exception:
        conn.close()
        raise
    return conn


@contextmanager
def get_connection(
    db_path: str | Path | None = None,
    *,
    ensure_wal: bool = False,
) -> Iterator[sqlite3.Connection]:
    """Context manager yielding a configured SQLite connection (closed on exit)."""
    resolved = _resolve_db_path(db_path)
    conn = _open_configured_connection(resolved, ensure_wal=ensure_wal)
    try:
        yield conn
    finally:
        conn.close()


@contextmanager
def transaction(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Context manager for a thread-safe atomic SQLite write transaction (BEGIN IMMEDIATE)."""
    resolved = _resolve_db_path(db_path)
    lock = _get_write_lock(resolved)
    with lock:
        conn = _open_configured_connection(resolved, ensure_wal=True)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                yield conn
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
            else:
                if conn.in_transaction:
                    conn.execute("COMMIT;")
        finally:
            conn.close()


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, ddl: str) -> None:
    cols = {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table});").fetchall()}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {ddl};")


def init_db(db_path: str | Path | None = None) -> Path:
    """Create database directory, enable WAL mode, and initialize all tables & indexes."""
    resolved = _resolve_db_path(db_path)
    with transaction(resolved) as conn:
        for statement in SCHEMA_STATEMENTS:
            conn.execute(statement)
        _ensure_column(conn, "users", "expires_at", "expires_at TEXT")
        _ensure_column(conn, "users", "notify_prefs_json", "notify_prefs_json TEXT NOT NULL DEFAULT '{}'")
        _ensure_column(conn, "trades", "funding_paid", "funding_paid REAL NOT NULL DEFAULT 0.0")
        _ensure_column(conn, "trades", "last_funding_at", "last_funding_at TEXT")
        _ensure_column(conn, "trades", "timeframe", "timeframe TEXT")
        for _col in ("funding_rate", "open_interest", "oi_change_pct", "whale_ls_ratio", "retail_ls_ratio", "taker_buy_sell_ratio", "orderbook_imbalance"):
            _ensure_column(conn, "coins", _col, f"{_col} REAL")
        _ensure_column(conn, "coins", "intel_updated_at", "intel_updated_at TEXT")
        conn.execute("""CREATE TABLE IF NOT EXISTS market_intel_history (id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT NOT NULL, mark_price REAL, index_price REAL, funding_rate REAL, open_interest REAL, oi_change_pct REAL, whale_ls_ratio REAL, retail_ls_ratio REAL, taker_buy_sell_ratio REAL, orderbook_imbalance REAL, spread_pct REAL, fear_greed INTEGER, recorded_at TEXT NOT NULL);""")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_intel_hist_sym_time ON market_intel_history(symbol, recorded_at DESC);")
        _ensure_column(conn, "shadow_strategies", "exec_mode", "exec_mode TEXT NOT NULL DEFAULT 'TAKER'")
        conn.execute("""CREATE TABLE IF NOT EXISTS backtest_runs (id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT NOT NULL, strategy_name TEXT NOT NULL, exec_mode TEXT NOT NULL, bars_tested INTEGER NOT NULL, oos_trades INTEGER NOT NULL, oos_win_rate REAL NOT NULL, oos_profit_factor REAL NOT NULL, oos_net_pnl REAL NOT NULL, oos_max_dd_pct REAL NOT NULL, passed INTEGER NOT NULL DEFAULT 0, summary_json TEXT NOT NULL, created_at TEXT NOT NULL);""")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_backtest_runs_rank ON backtest_runs(passed DESC, oos_profit_factor DESC);")
        for index_sql in INDEX_STATEMENTS:
            conn.execute(index_sql)
    return resolved


def check_db_health(db_path: str | Path | None = None) -> bool:
    """Return True if the existing SQLite database responds cleanly to SELECT 1."""
    resolved = _resolve_db_path(db_path)
    if not resolved.is_file():
        return False
    try:
        with get_connection(resolved, ensure_wal=False) as conn:
            row = conn.execute("SELECT 1;").fetchone()
            return bool(row is not None and row[0] == 1)
    except Exception:
        return False
