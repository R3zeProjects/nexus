"""Shared safe SQLite connection teardown helpers (flushes WAL sidecars cleanly on Windows)."""
from __future__ import annotations

import gc
import os
import sqlite3
import tempfile
import time


def _run_pragma(conn: sqlite3.Connection, pragma: str) -> list[tuple]:
    cur = conn.execute(pragma)
    try:
        return cur.fetchall()
    finally:
        cur.close()


def _is_temp_db(db_path: str) -> bool:
    if not db_path or str(db_path) == ":memory:":
        return False
    try:
        abs_p = os.path.abspath(str(db_path))
        abs_tmp = os.path.abspath(tempfile.gettempdir())
        return abs_p == abs_tmp or abs_p.startswith(abs_tmp + os.sep)
    except Exception:
        return False


def configure_sqlite_conn(
    conn: sqlite3.Connection,
    *,
    db_path: str = ":memory:",
    synchronous: str = "NORMAL",
    cache_size: int | None = None,
) -> None:
    """Configure fast, leak-free SQLite journaling (sidecar-free MEMORY in Windows %TEMP%, TRUNCATE on persistent disk)."""
    mode = os.environ.get("NEXUS_SQLITE_JOURNAL", "").strip().upper()
    if not mode:
        if os.name == "nt":
            mode = "MEMORY" if _is_temp_db(str(db_path)) else "TRUNCATE"
        else:
            mode = "WAL"
    if str(db_path) != ":memory:":
        try:
            _run_pragma(conn, f"PRAGMA journal_mode={mode}")
        except Exception:
            pass
    try:
        _run_pragma(conn, f"PRAGMA synchronous={synchronous}")
    except Exception:
        pass
    if str(db_path) != ":memory:":
        try:
            _run_pragma(conn, "PRAGMA temp_store=MEMORY")
        except Exception:
            pass
        if cache_size is not None:
            try:
                _run_pragma(conn, f"PRAGMA cache_size={int(cache_size)}")
            except Exception:
                pass


def close_sqlite_conn(conn: sqlite3.Connection | None) -> None:
    """Flush WAL checkpoint, reset journal_mode to DELETE, release mmap, and close connection cleanly."""
    if conn is None:
        return
    db_file = ""
    try:
        rows = _run_pragma(conn, "PRAGMA database_list")
        for _, name, filename in rows:
            if name == "main" and filename:
                db_file = str(filename)
                break
    except Exception:
        pass
    try:
        if getattr(conn, "in_transaction", False):
            conn.commit()
    except Exception:
        try:
            conn.rollback()
        except Exception:
            pass
    for pragma in ("PRAGMA mmap_size=0", "PRAGMA wal_checkpoint(TRUNCATE)"):
        try:
            _run_pragma(conn, pragma)
        except Exception:
            pass
    switched = False
    for attempt in range(2):
        try:
            rows = _run_pragma(conn, "PRAGMA journal_mode=DELETE")
            switched = bool(rows and str(rows[0][0]).lower() == "delete")
            if switched:
                break
        except Exception:
            pass
        if attempt == 0:
            gc.collect()
            try:
                if getattr(conn, "in_transaction", False):
                    conn.commit()
                _run_pragma(conn, "PRAGMA wal_checkpoint(TRUNCATE)")
            except Exception:
                pass
    try:
        conn.close()
    except Exception:
        pass
    if db_file and db_file != ":memory:":
        for suffix in ("-wal", "-shm"):
            sidecar = f"{db_file}{suffix}"
            for _ in range(3):
                if not os.path.exists(sidecar):
                    break
                try:
                    os.remove(sidecar)
                    break
                except OSError:
                    gc.collect()
                    time.sleep(0.005)
