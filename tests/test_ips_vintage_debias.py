"""Unit tests for M5 ips_vintage_debias (IPS/SNIPS position debiasing and clipping)."""

from __future__ import annotations

import unittest

from wine_cellar_recall.ips_vintage_debias import (
    ExposureLogRecord,
    IpsDebiasConfig,
    IpsVintageDebiasService,
)
from wine_cellar_recall.ips_vintage_debias.propensity_adjuster import (
    compute_clipped_weight,
    examination_propensity,
)
from wine_cellar_recall.thermal_ship_guard.contracts import (
    EmbargoInterceptSlip,
    GuardedWineCandidate,
    RuleConflictTrace,
    ThermalGuardReport,
)


def _trace(lot_id: str, action: str = "ALLOW") -> RuleConflictTrace:
    return RuleConflictTrace(lot_id, "SYS-DEFAULT-PASS", action, 0, ("SYS-DEFAULT-PASS",), (), False, "ok")


def _guarded(lot_id: str, fused: float) -> GuardedWineCandidate:
    return GuardedWineCandidate(
        lot_id=lot_id,
        wine_name=f"Wine {lot_id}",
        appellation="Burgundy",
        cellar_zone="BURGUNDY_VAULT_A",
        fused_score=fused,
        dispatch_mode="REEFER_COLD_CHAIN",
        ambient_temp_c=23.0,
        cellar_temp_c=13.5,
        conflict_trace=_trace(lot_id),
    )


class TestIpsVintageDebias(unittest.TestCase):
    def test_examination_propensity_decays_and_respects_floor(self) -> None:
        p1 = examination_propensity(1.0, decay_eta=0.85, min_propensity=0.12)
        p5 = examination_propensity(5.0, decay_eta=0.85, min_propensity=0.12)
        p100 = examination_propensity(100.0, decay_eta=0.85, min_propensity=0.12)
        self.assertAlmostEqual(p1, 1.0, places=6)
        self.assertGreater(p1, p5)
        self.assertAlmostEqual(p100, 0.12, places=6)

    def test_invalid_or_zero_rank_falls_back_to_min_propensity(self) -> None:
        self.assertAlmostEqual(examination_propensity(0.0, 0.85, 0.15), 0.15, places=6)
        self.assertAlmostEqual(examination_propensity(-3.0, 0.85, 0.15), 0.15, places=6)
        self.assertAlmostEqual(examination_propensity(float("nan"), 0.85, 0.15), 0.15, places=6)

    def test_deep_rank_ips_weight_is_clipped_at_max_cap(self) -> None:
        weight, clipped = compute_clipped_weight(propensity=0.05, max_weight_cap=6.5)
        self.assertTrue(clipped)
        self.assertAlmostEqual(weight, 6.5, places=6)

        w_ok, clipped_ok = compute_clipped_weight(propensity=0.5, max_weight_cap=6.5)
        self.assertFalse(clipped_ok)
        self.assertAlmostEqual(w_ok, 2.0, places=6)

    def test_ips_promotes_underexposed_high_conversion_vintage(self) -> None:
        guard_rep = ThermalGuardReport(
            query_id="Q-IPS",
            route_code="SH-BJ-NORTH",
            freeze_version=1,
            policy_hash="hash-1",
            input_candidate_count=2,
            eligible_candidates=(
                _guarded("LOT-TOP-EXPOSED", fused=0.72),
                _guarded("LOT-DEEP-GEM", fused=0.70),
            ),
            intercepted_slips=(),
            conflict_count=0,
            telemetry_quarantined=False,
        )
        exposure = {
            "LOT-TOP-EXPOSED": ExposureLogRecord("LOT-TOP-EXPOSED", avg_display_rank=1.0, impressions=400, clicks=28, orders=4),
            "LOT-DEEP-GEM": ExposureLogRecord("LOT-DEEP-GEM", avg_display_rank=9.0, impressions=120, clicks=24, orders=8),
        }
        svc = IpsVintageDebiasService(IpsDebiasConfig(decay_eta=0.9, min_propensity=0.1, max_weight_cap=6.5, blend_alpha=0.45, use_snips=True))
        rep = svc.rerank(guard_rep, exposure, top_k=2)
        self.assertEqual(rep.ranked_offers[0].lot_id, "LOT-DEEP-GEM")
        self.assertGreater(rep.ranked_offers[0].ips_weight, rep.ranked_offers[1].ips_weight)
        self.assertGreater(rep.effective_sample_size, 1.0)

    def test_embargoed_lots_are_never_resurrected_by_debiasing(self) -> None:
        slip = EmbargoInterceptSlip(
            slip_id="SLIP-1",
            lot_id="LOT-EMBARGOED",
            wine_name="Blocked Wine",
            cellar_zone="BURGUNDY_VAULT_A",
            route_code="SH-GZ-SOUTH",
            freeze_version=2,
            policy_hash="hash-2",
            action="HARD_EMBARGO",
            trigger_rule_id="R-HEAT",
            reason="Overheated",
            ambient_temp_c=31.0,
            conflict_trace=_trace("LOT-EMBARGOED", "HARD_EMBARGO"),
        )
        guard_rep = ThermalGuardReport(
            query_id="Q-NO-LEAK",
            route_code="SH-GZ-SOUTH",
            freeze_version=2,
            policy_hash="hash-2",
            input_candidate_count=2,
            eligible_candidates=(_guarded("LOT-SAFE", fused=0.60),),
            intercepted_slips=(slip,),
            conflict_count=0,
            telemetry_quarantined=False,
        )
        exposure = {
            "LOT-EMBARGOED": ExposureLogRecord("LOT-EMBARGOED", 10.0, 100, 90, 50),
            "LOT-SAFE": ExposureLogRecord("LOT-SAFE", 1.0, 100, 10, 1),
        }
        svc = IpsVintageDebiasService()
        rep = svc.rerank(guard_rep, exposure, top_k=5)
        self.assertEqual([o.lot_id for o in rep.ranked_offers], ["LOT-SAFE"])

    def test_overflow_lots_are_tracked_for_conservation(self) -> None:
        guard_rep = ThermalGuardReport(
            query_id="Q-OVF",
            route_code="SH-HZ-EAST",
            freeze_version=1,
            policy_hash="h",
            input_candidate_count=4,
            eligible_candidates=(
                _guarded("L1", 0.9),
                _guarded("L2", 0.8),
                _guarded("L3", 0.7),
                _guarded("L4", 0.6),
            ),
            intercepted_slips=(),
            conflict_count=0,
            telemetry_quarantined=False,
        )
        svc = IpsVintageDebiasService()
        rep = svc.rerank(guard_rep, {}, top_k=2)
        self.assertEqual(len(rep.ranked_offers), 2)
        self.assertEqual(len(rep.overflow_lot_ids), 2)
        self.assertEqual(
            {o.lot_id for o in rep.ranked_offers} | set(rep.overflow_lot_ids),
            {"L1", "L2", "L3", "L4"},
        )

    def test_empty_eligible_pool_returns_zeroed_report_and_schedule_works(self) -> None:
        empty_guard = ThermalGuardReport("Q-E", "R", 1, "h", 0, (), (), 0, False)
        svc = IpsVintageDebiasService(IpsDebiasConfig(use_snips=False))
        rep = svc.rerank(empty_guard, {}, top_k=5)
        self.assertEqual(rep.ranked_offers, ())
        self.assertEqual(rep.effective_sample_size, 0.0)
        self.assertEqual(rep.estimator_mode, "IPS_CLIPPED")
        schedule = svc.propensity_schedule(max_rank=5)
        self.assertEqual(len(schedule), 5)
        self.assertGreater(schedule[4]["ips_weight"], schedule[0]["ips_weight"])


if __name__ == "__main__":
    unittest.main()
