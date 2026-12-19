import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app import settings

_INITIALIZED_PATHS: set[str] = set()
_INIT_LOCK = threading.Lock()


def get_run_store_path() -> Path:
    return settings.run_store_file()


def _connect(db_path: Optional[Path] = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path else get_run_store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    existed = path.exists()
    conn = sqlite3.connect(path, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 5000")
    key = str(path.resolve())
    with _INIT_LOCK:
        if key not in _INITIALIZED_PATHS or not existed:
            conn.execute("PRAGMA journal_mode = WAL")
            init_db(conn)
            _INITIALIZED_PATHS.add(key)
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS pricing_runs (
            run_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            product_key TEXT NOT NULL,
            request_payload TEXT NOT NULL,
            result_payload TEXT NOT NULL,
            model TEXT,
            latency_ms INTEGER,
            run_type TEXT NOT NULL DEFAULT 'price',
            parent_run_id TEXT
        )
        """
    )
    columns = {
        row[1] for row in conn.execute("PRAGMA table_info(pricing_runs)").fetchall()
    }
    if "run_type" not in columns:
        conn.execute(
            "ALTER TABLE pricing_runs ADD COLUMN run_type TEXT NOT NULL DEFAULT 'price'"
        )
    if "parent_run_id" not in columns:
        conn.execute("ALTER TABLE pricing_runs ADD COLUMN parent_run_id TEXT")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS pricing_runs_created_at "
        "ON pricing_runs (created_at DESC)"
    )
    conn.commit()


def prune_runs(conn: sqlite3.Connection, max_rows: int) -> int:
    """Keep the newest ``max_rows`` runs and delete the rest."""
    cursor = conn.execute(
        """
        DELETE FROM pricing_runs
        WHERE run_id IN (
            SELECT run_id FROM pricing_runs
            ORDER BY created_at DESC, rowid DESC
            LIMIT -1 OFFSET ?
        )
        """,
        (int(max_rows),),
    )
    return cursor.rowcount


def _new_run_id(now: Optional[datetime] = None) -> str:
    current = now or datetime.now(timezone.utc)
    stamp = current.strftime("%Y%m%d-%H%M%S")
    suffix = uuid.uuid4().hex[:6]
    return f"run_{stamp}_{suffix}"


def save_run(
    product_key: str,
    request_payload: Dict[str, Any],
    result_payload: Dict[str, Any],
    db_path: Optional[Path] = None,
    run_type: str = "price",
    parent_run_id: Optional[str] = None,
) -> str:
    created_at = datetime.now(timezone.utc).isoformat()
    run_id = _new_run_id()
    model = result_payload.get("model")
    latency_ms = result_payload.get("latency_ms")

    conn = _connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO pricing_runs (
                run_id,
                created_at,
                product_key,
                request_payload,
                result_payload,
                model,
                latency_ms,
                run_type,
                parent_run_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                created_at,
                product_key,
                json.dumps(request_payload, sort_keys=True),
                json.dumps(result_payload, sort_keys=True),
                model,
                latency_ms,
                run_type,
                parent_run_id,
            ),
        )
        prune_runs(conn, settings.run_store_max_rows())
        conn.commit()
    finally:
        conn.close()
    return run_id


def _row_to_run(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "run_id": row["run_id"],
        "created_at": row["created_at"],
        "product_key": row["product_key"],
        "request_payload": json.loads(row["request_payload"]),
        "result_payload": json.loads(row["result_payload"]),
        "model": row["model"],
        "latency_ms": row["latency_ms"],
        "run_type": row["run_type"],
        "parent_run_id": row["parent_run_id"],
    }


def get_run(run_id: str, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM pricing_runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
    finally:
        conn.close()
    return _row_to_run(row) if row else None


def list_recent_runs(
    limit: int = 10, db_path: Optional[Path] = None
) -> List[Dict[str, Any]]:
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT * FROM pricing_runs
            ORDER BY created_at DESC, rowid DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
    finally:
        conn.close()
    return [_row_to_run(row) for row in rows]
