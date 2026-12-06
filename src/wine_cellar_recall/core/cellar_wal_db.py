"""SQLite WAL storage, canonical policy hashing, and crash-safe atomic JSON I/O."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS freeze_manifests (
    manifest_key TEXT PRIMARY KEY,
    version INTEGER NOT NULL,
    policy_hash TEXT NOT NULL,
    rules_json TEXT NOT NULL,
    updated_by TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS freeze_change_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    manifest_key TEXT NOT NULL,
    prev_version INTEGER NOT NULL,
    new_version INTEGER NOT NULL,
    policy_hash TEXT NOT NULL,
    change_reason TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sommelier_audit_runs (
    run_id TEXT PRIMARY KEY,
    query_id TEXT NOT NULL,
    destination_route TEXT NOT NULL,
    freeze_version INTEGER NOT NULL,
    policy_hash TEXT NOT NULL,
    recalled_count INTEGER NOT NULL,
    eligible_count INTEGER NOT NULL,
    embargoed_count INTEGER NOT NULL,
    overflow_count INTEGER NOT NULL,
    conservation_ok INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_audit_runs_route_ver
    ON sommelier_audit_runs (destination_route, freeze_version);
"""


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp with second precision."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_policy_hash(payload: Any) -> str:
    """Compute a deterministic SHA-256 digest over canonical JSON serialization."""
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_atomic_json(target_path: Path | str, payload: Any) -> Path:
    """Write JSON atomically using same-directory temp file, fsync, and os.replace."""
    dest = Path(target_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest.name}.",
        suffix=".tmp",
        dir=str(dest.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(tmp_path), str(dest))
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return dest


def load_cellar_policy(policy_path: Path | str | None = None) -> dict[str, Any]:
    """Load the cellar recall and thermal embargo JSON policy file."""
    if policy_path is None:
        env_path = os.environ.get("CELLAR_POLICY_PATH")
        if env_path:
            candidate = Path(env_path)
        else:
            candidate = Path(__file__).resolve().parents[3] / "configs" / "cellar_recall_policy.json"
    else:
        candidate = Path(policy_path)
    with candidate.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Policy file must contain a JSON object: {candidate}")
    return data


class CellarWalStore:
    """Thread-safe SQLite WAL store for thermal freeze manifests and audit ledgers."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._bootstrap()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=10.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _bootstrap(self) -> None:
        conn = self.connect()
        try:
            conn.executescript(SCHEMA_SQL)
        finally:
            conn.close()

    @contextmanager
    def immediate_transaction(self) -> Iterator[sqlite3.Connection]:
        """Acquire a SQLite BEGIN IMMEDIATE write transaction for optimistic CAS."""
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            yield conn
            conn.execute("COMMIT;")
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    @contextmanager
    def read_session(self) -> Iterator[sqlite3.Connection]:
        """Open a read-only snapshot connection against the WAL database."""
        conn = self.connect()
        try:
            yield conn
        finally:
            conn.close()

    def journal_mode(self) -> str:
        """Inspect active SQLite journal mode (expected: wal for file-backed DB)."""
        with self.read_session() as conn:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else "unknown"
