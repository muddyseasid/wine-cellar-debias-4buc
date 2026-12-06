"""Public service facade for M6 thermal freeze version & policy hash synchronization."""

from __future__ import annotations

from typing import Any, Sequence

from wine_cellar_recall.core.cellar_wal_db import CellarWalStore
from wine_cellar_recall.stock_freeze_sync.contracts import (
    FreezeChangeEntry,
    FreezeCommitRequest,
    FreezeManifestSnapshot,
    FreezeStateToken,
    ThermalEmbargoRule,
)
from wine_cellar_recall.stock_freeze_sync.wal_registry import (
    WalFreezeRegistry,
    compute_rules_policy_hash,
)

DEFAULT_MANIFEST_KEY = "cellar-thermal-embargo-primary"


class StockFreezeSyncService:
    """Coordinates SQLite WAL thermal embargo versions and policy hashes."""

    def __init__(
        self,
        store: CellarWalStore,
        manifest_key: str = DEFAULT_MANIFEST_KEY,
        initial_rules: Sequence[ThermalEmbargoRule] | None = None,
    ) -> None:
        self.store = store
        self.manifest_key = manifest_key
        self._registry = WalFreezeRegistry(store)
        if initial_rules is not None:
            self._registry.ensure_manifest(manifest_key, initial_rules)

    @classmethod
    def from_policy(
        cls,
        store: CellarWalStore,
        policy: dict[str, Any],
        manifest_key: str = DEFAULT_MANIFEST_KEY,
    ) -> "StockFreezeSyncService":
        raw_rules = policy.get("initial_freeze_rules") or []
        rules = tuple(ThermalEmbargoRule.from_dict(r) for r in raw_rules)
        return cls(store=store, manifest_key=manifest_key, initial_rules=rules)

    def current_snapshot(self) -> FreezeManifestSnapshot:
        """Fetch latest committed embargo manifest snapshot from WAL."""
        return self._registry.load_snapshot(self.manifest_key)

    def current_state_token(self) -> FreezeStateToken:
        """Issue version + canonical policy hash token for downstream modules."""
        return self.current_snapshot().state_token()

    def commit_rules(
        self,
        expected_version: int,
        rules: Sequence[ThermalEmbargoRule],
        updated_by: str,
        change_reason: str,
    ) -> FreezeManifestSnapshot:
        """Replace manifest rule set atomically with optimistic CAS version check."""
        req = FreezeCommitRequest(
            manifest_key=self.manifest_key,
            expected_version=expected_version,
            rules=tuple(rules),
            updated_by=updated_by,
            change_reason=change_reason,
        )
        return self._registry.commit_manifest(req)

    def upsert_rule(
        self,
        expected_version: int,
        new_rule: ThermalEmbargoRule,
        updated_by: str,
        change_reason: str,
    ) -> FreezeManifestSnapshot:
        """Add or replace one embargo rule by rule_id under optimistic CAS."""
        snap = self.current_snapshot()
        retained = [r for r in snap.rules if r.rule_id != new_rule.rule_id]
        retained.append(new_rule)
        return self.commit_rules(
            expected_version=expected_version,
            rules=retained,
            updated_by=updated_by,
            change_reason=change_reason,
        )

    def change_history(self, limit: int = 20) -> list[FreezeChangeEntry]:
        """List recent version and policy hash transitions."""
        return self._registry.list_history(self.manifest_key, limit=limit)

    def preview_policy_hash(self, rules: Sequence[ThermalEmbargoRule]) -> str:
        """Preview canonical SHA-256 policy hash without mutating WAL state."""
        return compute_rules_policy_hash(rules)

    def wal_journal_mode(self) -> str:
        """Report underlying SQLite WAL journal mode."""
        return self.store.journal_mode()
