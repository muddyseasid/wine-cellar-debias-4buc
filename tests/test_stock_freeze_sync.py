"""Unit tests for M6 stock_freeze_sync (TRAP-26 SQLite WAL CAS & TRAP-54 policy hash)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from wine_cellar_recall.cellar_score_fuser import CellarScoreFuserService
from wine_cellar_recall.core import CellarWalStore
from wine_cellar_recall.stock_freeze_sync import (
    StaleVersionConflictError,
    StockFreezeSyncService,
    ThermalEmbargoRule,
)
from wine_cellar_recall.terroir_vec_recall.contracts import TerroirScoredHit
from wine_cellar_recall.vintage_lex_recall.contracts import LexScoredHit


def _initial_rules() -> list[ThermalEmbargoRule]:
    return [
        ThermalEmbargoRule("R-1", "SH-GZ-SOUTH", "*", "HARD_EMBARGO", 100, 28.0, "South summer block"),
        ThermalEmbargoRule("R-2", "*", "CHAMPAGNE_CHILL_C", "CONDITIONAL_REEFER", 70, 20.0, "Champagne chill"),
    ]


class TestStockFreezeSync(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="test_freeze_sync_")
        self.db_path = Path(self._tmpdir.name) / "freeze_state.db"
        self.store = CellarWalStore(self.db_path)
        self.sync = StockFreezeSyncService(self.store, initial_rules=_initial_rules())

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_trap_26_optimistic_lock_conflict(self) -> None:
        """TRAP-26: Concurrent stale expected_version write must raise StaleVersionConflictError."""
        snap_v1 = self.sync.current_snapshot()
        self.assertEqual(snap_v1.version, 1)

        snap_v2 = self.sync.upsert_rule(
            expected_version=1,
            new_rule=ThermalEmbargoRule("R-3", "SH-BJ-NORTH", "*", "TEMP_LOCK", 90, 25.0, "North heat alert"),
            updated_by="ops-alpha",
            change_reason="add_north_rule",
        )
        self.assertEqual(snap_v2.version, 2)

        with self.assertRaises(StaleVersionConflictError) as ctx:
            self.sync.upsert_rule(
                expected_version=1,
                new_rule=ThermalEmbargoRule("R-4", "SH-CD-WEST", "*", "HARD_EMBARGO", 110, 24.0, "Stale write"),
                updated_by="ops-beta",
                change_reason="stale_concurrent_write",
            )
        self.assertEqual(ctx.exception.expected_version, 1)
        self.assertEqual(ctx.exception.actual_version, 2)
        # Manifest remains intact at version 2 with R-3, never clobbered by R-4.
        current = self.sync.current_snapshot()
        self.assertEqual(current.version, 2)
        self.assertNotIn("R-4", [r.rule_id for r in current.rules])

    def test_trap_54_policy_hash_cache_invalidation(self) -> None:
        """TRAP-54: Updating a freeze rule rotates canonical policy_hash and invalidates M3 fusion cache."""
        fuser = CellarScoreFuserService()
        lex = [LexScoredHit("L1", "Wine 1", 2016, "Pauillac", "BORDEAUX_VAULT_B", 8.0, 1.0, 0.7, ("pauillac",), 0.9)]
        vec = [TerroirScoredHit("L1", "Wine 1", "Pauillac", "BORDEAUX_VAULT_B", 0.9, 0.9, ("tannin",), 0.9)]

        tok1 = self.sync.current_state_token()
        r1 = fuser.fuse("Q-PROP", lex, vec, tok1, use_cache=True)
        r2 = fuser.fuse("Q-PROP", lex, vec, tok1, use_cache=True)
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)

        # Mutate rule threshold in M6 WAL -> policy_hash changes deterministically.
        self.sync.upsert_rule(
            expected_version=tok1.version,
            new_rule=ThermalEmbargoRule("R-1", "SH-GZ-SOUTH", "*", "HARD_EMBARGO", 100, 26.5, "Lowered cutoff"),
            updated_by="ops-gamma",
            change_reason="tighten_south_cutoff",
        )
        tok2 = self.sync.current_state_token()
        self.assertEqual(tok2.version, tok1.version + 1)
        self.assertNotEqual(tok2.policy_hash, tok1.policy_hash)

        r3 = fuser.fuse("Q-PROP", lex, vec, tok2, use_cache=True)
        self.assertFalse(r3.cache_hit)
        self.assertEqual(r3.freeze_version, tok2.version)
        self.assertEqual(r3.policy_hash, tok2.policy_hash)
        self.assertEqual(fuser.cache_stats().invalidations, 1)

    def test_sqlite_wal_journal_mode_is_active(self) -> None:
        self.assertEqual(self.sync.wal_journal_mode(), "wal")

    def test_canonical_policy_hash_is_order_independent(self) -> None:
        rules_a = _initial_rules()
        rules_b = list(reversed(rules_a))
        self.assertEqual(
            self.sync.preview_policy_hash(rules_a),
            self.sync.preview_policy_hash(rules_b),
        )

    def test_idempotent_bootstrap_preserves_existing_version(self) -> None:
        self.sync.upsert_rule(
            expected_version=1,
            new_rule=ThermalEmbargoRule("R-9", "*", "*", "TEMP_LOCK", 60, 29.0, "Temp lock"),
            updated_by="ops",
            change_reason="bump_before_reinit",
        )
        reopened = StockFreezeSyncService(self.store, initial_rules=_initial_rules())
        self.assertEqual(reopened.current_snapshot().version, 2)

    def test_change_history_records_every_commit(self) -> None:
        self.sync.upsert_rule(
            expected_version=1,
            new_rule=ThermalEmbargoRule("R-5", "SH-HZ-EAST", "*", "CONDITIONAL_REEFER", 80, 21.0, "East reefer"),
            updated_by="ops",
            change_reason="add_east_reefer",
        )
        history = self.sync.change_history(limit=10)
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0].prev_version, 1)
        self.assertEqual(history[0].new_version, 2)
        self.assertEqual(history[0].change_reason, "add_east_reefer")

    def test_invalid_embargo_action_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ThermalEmbargoRule("R-BAD", "*", "*", "DROP_SHIP", 50, 25.0, "Invalid action")


if __name__ == "__main__":
    unittest.main()
