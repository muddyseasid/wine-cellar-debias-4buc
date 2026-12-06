"""SQLite WAL optimistic-lock freeze manifest registry and canonical policy hash (TRAP-26, TRAP-54)."""

from __future__ import annotations

import json
from typing import Sequence

from wine_cellar_recall.core.cellar_wal_db import (
    CellarWalStore,
    canonical_policy_hash,
    utc_now_iso,
)
from wine_cellar_recall.stock_freeze_sync.contracts import (
    FreezeChangeEntry,
    FreezeCommitRequest,
    FreezeManifestSnapshot,
    StaleVersionConflictError,
    ThermalEmbargoRule,
)


def compute_rules_policy_hash(rules: Sequence[ThermalEmbargoRule]) -> str:
    """Compute canonical SHA-256 hash independent of input rule ordering (TRAP-54)."""
    normalized = sorted(
        (rule.to_dict() for rule in rules),
        key=lambda item: (
            item["rule_id"],
            item["scope_route"],
            item["scope_zone"],
            item["action"],
            item["priority"],
        ),
    )
    return canonical_policy_hash({"rules": normalized})


class WalFreezeRegistry:
    """Transactional SQLite WAL registry enforcing CAS versioning and hash propagation."""

    def __init__(self, store: CellarWalStore) -> None:
        self.store = store

    def ensure_manifest(
        self,
        manifest_key: str,
        initial_rules: Sequence[ThermalEmbargoRule],
        updated_by: str = "system-bootstrap",
    ) -> FreezeManifestSnapshot:
        """Create version-1 manifest if absent, or return the currently committed snapshot."""
        now = utc_now_iso()
        sorted_rules = tuple(sorted(initial_rules, key=lambda r: (r.rule_id, r.priority)))
        policy_hash = compute_rules_policy_hash(sorted_rules)
        rules_json = json.dumps([r.to_dict() for r in sorted_rules], ensure_ascii=False, sort_keys=True)

        with self.store.immediate_transaction() as conn:
            row = conn.execute(
                """
                SELECT manifest_key, version, policy_hash, rules_json, updated_by, updated_at
                FROM freeze_manifests
                WHERE manifest_key = ?
                """,
                (manifest_key,),
            ).fetchone()
            if row is not None:
                return self._row_to_snapshot(row)

            conn.execute(
                """
                INSERT INTO freeze_manifests
                    (manifest_key, version, policy_hash, rules_json, updated_by, updated_at)
                VALUES (?, 1, ?, ?, ?, ?)
                """,
                (manifest_key, policy_hash, rules_json, updated_by, now),
            )
            conn.execute(
                """
                INSERT INTO freeze_change_history
                    (manifest_key, prev_version, new_version, policy_hash, change_reason, created_at)
                VALUES (?, 0, 1, ?, ?, ?)
                """,
                (manifest_key, policy_hash, "initial_bootstrap", now),
            )
            return FreezeManifestSnapshot(
                manifest_key=manifest_key,
                version=1,
                policy_hash=policy_hash,
                rules=sorted_rules,
                updated_by=updated_by,
                updated_at=now,
            )

    def load_snapshot(self, manifest_key: str) -> FreezeManifestSnapshot:
        """Read the latest committed thermal embargo snapshot from SQLite WAL."""
        with self.store.read_session() as conn:
            row = conn.execute(
                """
                SELECT manifest_key, version, policy_hash, rules_json, updated_by, updated_at
                FROM freeze_manifests
                WHERE manifest_key = ?
                """,
                (manifest_key,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Freeze manifest not found: {manifest_key}")
        return self._row_to_snapshot(row)

    def commit_manifest(self, request: FreezeCommitRequest) -> FreezeManifestSnapshot:
        """Atomically advance manifest version using SQLite BEGIN IMMEDIATE CAS (TRAP-26)."""
        now = utc_now_iso()
        sorted_rules = tuple(sorted(request.rules, key=lambda r: (r.rule_id, r.priority)))
        new_hash = compute_rules_policy_hash(sorted_rules)
        rules_json = json.dumps([r.to_dict() for r in sorted_rules], ensure_ascii=False, sort_keys=True)

        with self.store.immediate_transaction() as conn:
            row = conn.execute(
                "SELECT version FROM freeze_manifests WHERE manifest_key = ?",
                (request.manifest_key,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Freeze manifest not found: {request.manifest_key}")

            actual_version = int(row["version"])
            if actual_version != request.expected_version:
                raise StaleVersionConflictError(
                    manifest_key=request.manifest_key,
                    expected_version=request.expected_version,
                    actual_version=actual_version,
                )

            next_version = actual_version + 1
            cursor = conn.execute(
                """
                UPDATE freeze_manifests
                SET version = ?, policy_hash = ?, rules_json = ?, updated_by = ?, updated_at = ?
                WHERE manifest_key = ? AND version = ?
                """,
                (
                    next_version,
                    new_hash,
                    rules_json,
                    request.updated_by,
                    now,
                    request.manifest_key,
                    request.expected_version,
                ),
            )
            if cursor.rowcount != 1:
                latest_row = conn.execute(
                    "SELECT version FROM freeze_manifests WHERE manifest_key = ?",
                    (request.manifest_key,),
                ).fetchone()
                latest_ver = int(latest_row["version"]) if latest_row else -1
                raise StaleVersionConflictError(
                    manifest_key=request.manifest_key,
                    expected_version=request.expected_version,
                    actual_version=latest_ver,
                )

            conn.execute(
                """
                INSERT INTO freeze_change_history
                    (manifest_key, prev_version, new_version, policy_hash, change_reason, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    request.manifest_key,
                    actual_version,
                    next_version,
                    new_hash,
                    request.change_reason,
                    now,
                ),
            )
            return FreezeManifestSnapshot(
                manifest_key=request.manifest_key,
                version=next_version,
                policy_hash=new_hash,
                rules=sorted_rules,
                updated_by=request.updated_by,
                updated_at=now,
            )

    def list_history(self, manifest_key: str, limit: int = 20) -> list[FreezeChangeEntry]:
        """Return recent manifest version transitions in descending order."""
        with self.store.read_session() as conn:
            rows = conn.execute(
                """
                SELECT manifest_key, prev_version, new_version, policy_hash, change_reason, created_at
                FROM freeze_change_history
                WHERE manifest_key = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (manifest_key, max(1, int(limit))),
            ).fetchall()
        return [
            FreezeChangeEntry(
                manifest_key=str(r["manifest_key"]),
                prev_version=int(r["prev_version"]),
                new_version=int(r["new_version"]),
                policy_hash=str(r["policy_hash"]),
                change_reason=str(r["change_reason"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    @staticmethod
    def _row_to_snapshot(row: object) -> FreezeManifestSnapshot:
        raw_rules = json.loads(row["rules_json"])
        rules = tuple(ThermalEmbargoRule.from_dict(item) for item in raw_rules)
        return FreezeManifestSnapshot(
            manifest_key=str(row["manifest_key"]),
            version=int(row["version"]),
            policy_hash=str(row["policy_hash"]),
            rules=rules,
            updated_by=str(row["updated_by"]),
            updated_at=str(row["updated_at"]),
        )
