"""Unit tests for M7 sommelier_eval_log (conservation audit, WAL ledger, atomic JSON)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from wine_cellar_recall.cellar_score_fuser.contracts import FusedWineCandidate, FusionResult
from wine_cellar_recall.core import CellarWalStore
from wine_cellar_recall.ips_vintage_debias.contracts import DebiasedWineOffer, IpsDebiasReport
from wine_cellar_recall.sommelier_eval_log import SommelierEvalLogService
from wine_cellar_recall.stock_freeze_sync.contracts import FreezeStateToken
from wine_cellar_recall.thermal_ship_guard.contracts import (
    EmbargoInterceptSlip,
    GuardedWineCandidate,
    RuleConflictTrace,
    ThermalGuardReport,
)


def _make_pipeline_outputs() -> tuple[FusionResult, ThermalGuardReport, IpsDebiasReport]:
    cands = tuple(
        FusedWineCandidate(f"L{i}", f"Wine {i}", "App", "Z1", 0.9 - i * 0.1, i, i, 1.0, 1.0, 1.0, ("lexical", "terroir"))
        for i in range(1, 5)
    )
    fusion = FusionResult("Q-AUD", 2, "hash-v2", cands, ("lexical", "terroir"), {"lexical": 0.5, "terroir": 0.5}, "FULL_MULTICHANNEL", False)

    trace_ok = RuleConflictTrace("L1", "SYS-DEFAULT-PASS", "ALLOW", 0, ("SYS-DEFAULT-PASS",), (), False, "ok")
    trace_stop = RuleConflictTrace("L4", "R-HEAT", "HARD_EMBARGO", 100, ("R-HEAT",), (), False, "heat")

    eligible = tuple(
        GuardedWineCandidate(f"L{i}", f"Wine {i}", "App", "Z1", 0.9 - i * 0.1, "REEFER_COLD_CHAIN", 24.0, 13.0, trace_ok)
        for i in range(1, 4)
    )
    slip = EmbargoInterceptSlip("SLIP-2-001-L4", "L4", "Wine 4", "Z1", "SH-GZ-SOUTH", 2, "hash-v2", "HARD_EMBARGO", "R-HEAT", "Hot", 29.0, trace_stop)
    guard = ThermalGuardReport("Q-AUD", "SH-GZ-SOUTH", 2, "hash-v2", 4, eligible, (slip,), 0, False)

    offers = tuple(
        DebiasedWineOffer(f"L{i}", f"Wine {i}", "App", "Z1", "REEFER_COLD_CHAIN", 0.9 - i * 0.1, 0.2, 0.8, 1.25, False, 0.2, 0.7)
        for i in range(1, 3)
    )
    debias = IpsDebiasReport("Q-AUD", 2, "hash-v2", offers, ("L3",), 0, 2.0, 1.25, "SNIPS_CLIPPED")
    return fusion, guard, debias


class TestSommelierEvalLog(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="test_eval_log_")
        self.db_path = Path(self._tmpdir.name) / "audit.db"
        self.store = CellarWalStore(self.db_path)
        self.svc = SommelierEvalLogService(self.store)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_exact_lot_conservation_passes(self) -> None:
        fusion, guard, debias = _make_pipeline_outputs()
        check = self.svc.check_conservation_only(fusion, guard, debias)
        self.assertTrue(check.conservation_ok)
        self.assertEqual(check.unique_recalled_count, 4)
        self.assertEqual(check.eligible_recommended_count, 2)
        self.assertEqual(check.embargo_intercepted_count, 1)
        self.assertEqual(check.overflow_truncated_count, 1)
        self.assertEqual(check.accounted_total, 4)

    def test_embargo_leak_fails_conservation(self) -> None:
        fusion, guard, debias = _make_pipeline_outputs()
        leaked_offer = DebiasedWineOffer("L4", "Wine 4", "App", "Z1", "REEFER_COLD_CHAIN", 0.5, 0.2, 0.8, 1.25, False, 0.2, 0.5)
        bad_debias = IpsDebiasReport(
            debias.query_id,
            debias.freeze_version,
            debias.policy_hash,
            debias.ranked_offers + (leaked_offer,),
            debias.overflow_lot_ids,
            0,
            2.0,
            1.25,
            "SNIPS_CLIPPED",
        )
        check = self.svc.check_conservation_only(fusion, guard, bad_debias)
        self.assertFalse(check.conservation_ok)
        self.assertEqual(check.embargo_leak_lots, ("L4",))

    def test_missing_lot_fails_conservation(self) -> None:
        fusion, guard, debias = _make_pipeline_outputs()
        dropped_overflow = IpsDebiasReport(
            debias.query_id,
            debias.freeze_version,
            debias.policy_hash,
            debias.ranked_offers,
            (),
            0,
            2.0,
            1.25,
            "SNIPS_CLIPPED",
        )
        check = self.svc.check_conservation_only(fusion, guard, dropped_overflow)
        self.assertFalse(check.conservation_ok)
        self.assertEqual(check.missing_lots, ("L3",))

    def test_phantom_lot_fails_conservation(self) -> None:
        fusion, guard, debias = _make_pipeline_outputs()
        phantom_debias = IpsDebiasReport(
            debias.query_id,
            debias.freeze_version,
            debias.policy_hash,
            debias.ranked_offers,
            ("L3", "LOT-PHANTOM"),
            0,
            2.0,
            1.25,
            "SNIPS_CLIPPED",
        )
        check = self.svc.check_conservation_only(fusion, guard, phantom_debias)
        self.assertFalse(check.conservation_ok)
        self.assertEqual(check.phantom_lots, ("LOT-PHANTOM",))

    def test_record_run_persists_wal_and_summarizes(self) -> None:
        fusion, guard, debias = _make_pipeline_outputs()
        token = FreezeStateToken("primary", 2, "hash-v2")
        rec = self.svc.record_run(fusion, guard, debias, expected_token=token, run_id="RUN-FIXED-01")
        self.assertEqual(rec.run_id, "RUN-FIXED-01")

        summary = self.svc.ledger_summary()
        self.assertEqual(summary.total_runs, 1)
        self.assertEqual(summary.conservation_pass_count, 1)
        self.assertAlmostEqual(summary.conservation_pass_rate, 1.0, places=6)
        self.assertEqual(summary.total_recalled, 4)
        self.assertEqual(summary.total_recommended, 2)
        self.assertEqual(summary.total_embargoed, 1)
        self.assertEqual(summary.total_overflow, 1)
        self.assertEqual(summary.route_counts.get("SH-GZ-SOUTH"), 1)

        recent = self.svc.recent_runs(limit=5)
        self.assertEqual(len(recent), 1)
        self.assertEqual(recent[0]["run_id"], "RUN-FIXED-01")

    def test_atomic_json_report_export_produces_valid_file(self) -> None:
        fusion, guard, debias = _make_pipeline_outputs()
        out_file = Path(self._tmpdir.name) / "reports" / "audit_out.json"
        self.svc.record_run(fusion, guard, debias, export_json_path=out_file)
        self.assertTrue(out_file.is_file())
        parsed = json.loads(out_file.read_text(encoding="utf-8"))
        self.assertTrue(parsed["conservation"]["conservation_ok"])
        self.assertEqual(len(parsed["embargo_slips"]), 1)

    def test_token_mismatch_between_manifest_and_guard_raises(self) -> None:
        fusion, guard, debias = _make_pipeline_outputs()
        stale_token = FreezeStateToken("primary", 9, "hash-v9")
        with self.assertRaises(ValueError):
            self.svc.record_run(fusion, guard, debias, expected_token=stale_token)

    def test_batch_rank_ledger_records_every_rank_with_cellar_zone(self) -> None:
        from wine_cellar_recall.ips_vintage_debias.contracts import IpsDebiasReport as FullReport
        from wine_cellar_recall.ips_vintage_debias.contracts import DebiasedWineOffer as Offer

        fusion, guard, _ = _make_pipeline_outputs()
        # Build a full M5 report carrying the complete (pre Top-K) ranked sequence.
        all_offers = tuple(
            Offer(
                lot_id=f"L{i}", wine_name=f"Wine {i}", appellation="App",
                cellar_zone="ZA" if i % 2 else "ZB", dispatch_mode="REEFER_COLD_CHAIN",
                fused_score=0.9 - i * 0.1, observed_feedback_rate=0.2,
                propensity_score=0.8, ips_weight=1.25, weight_clipped=False,
                debiased_feedback=0.2, final_rank_score=0.7 - i * 0.05,
                final_rank=i, sample_shrinkage=1.0, effective_blend_alpha=0.35,
            )
            for i in range(1, 5)
        )
        debias = FullReport(
            "Q-AUD", 2, "hash-v2",
            ranked_offers=all_offers[:2],
            overflow_lot_ids=("L3", "L4"),
            clipped_weight_count=0, effective_sample_size=2.0, mean_ips_weight=1.25,
            estimator_mode="SNIPS_CLIPPED",
            cellar_zone_counts={"ZA": 2, "ZB": 2}, distinct_cellar_zone_count=2,
            diversified=True, all_ranked_offers=all_offers,
        )
        record = self.svc.record_run(fusion, guard, debias, run_id="RUN-LEDGER-01")
        ledger = record.batch_rank_ledger
        self.assertEqual([row["final_rank"] for row in ledger], [1, 2, 3, 4])
        self.assertEqual([row["lot_id"] for row in ledger], ["L1", "L2", "L3", "L4"])
        self.assertTrue(all(row["cellar_zone"] in {"ZA", "ZB"} for row in ledger))
        self.assertEqual(
            [row["bucket"] for row in ledger],
            ["RECOMMENDED", "RECOMMENDED", "OVERFLOW", "OVERFLOW"],
        )
        diversity = record.cellar_diversity
        self.assertTrue(diversity["multi_cellar_batch"])
        self.assertEqual(diversity["distinct_cellar_zone_count"], 2)
        self.assertTrue(diversity["diversified"])
        # Kept-batch zone counts only cover the Top-K recommendations.
        self.assertEqual(diversity["cellar_zone_counts"], {"ZA": 1, "ZB": 1})
        # The full eligible-pool distribution is retained separately.
        self.assertEqual(diversity["eligible_pool_zone_counts"], {"ZA": 2, "ZB": 2})

        # The same ledger must be persisted into the SQLite WAL payload.
        persisted = self.svc.recent_runs(limit=1)[0]
        self.assertEqual(len(persisted["batch_rank_ledger"]), 4)
        self.assertEqual(persisted["cellar_diversity"]["cellar_zone_counts"], {"ZA": 1, "ZB": 1})


if __name__ == "__main__":
    unittest.main()
