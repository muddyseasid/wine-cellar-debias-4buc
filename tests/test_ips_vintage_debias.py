"""Unit tests for M5 ips_vintage_debias (IPS/SNIPS position debiasing and clipping)."""

from __future__ import annotations

import unittest

from wine_cellar_recall.ips_vintage_debias import (
    ExposureLogRecord,
    IpsDebiasConfig,
    IpsVintageDebiasService,
)
from wine_cellar_recall.ips_vintage_debias.propensity_adjuster import (
    apply_cold_start_floor,
    compute_clipped_weight,
    diversify_by_cellar,
    examination_propensity,
    sample_size_shrinkage,
)
from wine_cellar_recall.thermal_ship_guard.contracts import (
    EmbargoInterceptSlip,
    GuardedWineCandidate,
    RuleConflictTrace,
    ThermalGuardReport,
)


def _trace(lot_id: str, action: str = "ALLOW") -> RuleConflictTrace:
    return RuleConflictTrace(lot_id, "SYS-DEFAULT-PASS", action, 0, ("SYS-DEFAULT-PASS",), (), False, "ok")


def _guarded(lot_id: str, fused: float, cellar_zone: str = "BURGUNDY_VAULT_A") -> GuardedWineCandidate:
    return GuardedWineCandidate(
        lot_id=lot_id,
        wine_name=f"Wine {lot_id}",
        appellation="Burgundy",
        cellar_zone=cellar_zone,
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


class TestTrap58SampleSizeShrinkage(unittest.TestCase):
    """TRAP-58: low impression counts must shrink the debias weight, not keep a fixed one."""

    def test_shrinkage_factor_scales_with_own_impressions(self) -> None:
        cfg = IpsDebiasConfig(shrinkage_floor_impressions=50)
        self.assertEqual(sample_size_shrinkage(None, cfg), 0.0)
        self.assertEqual(sample_size_shrinkage(ExposureLogRecord("z", 9.0, 0, 0, 0), cfg), 0.0)
        self.assertAlmostEqual(sample_size_shrinkage(ExposureLogRecord("a", 9.0, 2, 1, 0), cfg), 0.04)
        self.assertAlmostEqual(sample_size_shrinkage(ExposureLogRecord("b", 9.0, 25, 4, 0), cfg), 0.5)
        self.assertEqual(sample_size_shrinkage(ExposureLogRecord("c", 2.0, 50, 8, 1), cfg), 1.0)
        self.assertEqual(sample_size_shrinkage(ExposureLogRecord("d", 2.0, 999, 60, 9), cfg), 1.0)

    def test_effective_blend_alpha_is_shrunk_for_tiny_sample(self) -> None:
        guard_rep = ThermalGuardReport(
            "Q-SHRINK", "R", 1, "h", 1,
            (_guarded("TINY", 0.70),), (), 0, False,
        )
        exposure = {"TINY": ExposureLogRecord("TINY", 9.0, 3, 2, 0)}
        rep = IpsVintageDebiasService(
            IpsDebiasConfig(use_snips=False, blend_alpha=0.35)
        ).rerank(guard_rep, exposure, top_k=1)
        offer = rep.ranked_offers[0]
        self.assertAlmostEqual(offer.sample_shrinkage, 0.06)
        self.assertAlmostEqual(offer.effective_blend_alpha, 0.35 * 0.06)
        self.assertIn("TINY", rep.shrunken_lot_ids)
        # Score drift from the click collapses to ~6% of the unguarded drift.
        fixed = IpsVintageDebiasService(
            IpsDebiasConfig(use_snips=False, blend_alpha=0.35, shrinkage_floor_impressions=1)
        ).rerank(guard_rep, exposure, top_k=1).ranked_offers[0]
        drift_shrunk = abs(offer.final_rank_score - offer.fused_score)
        drift_fixed = abs(fixed.final_rank_score - fixed.fused_score)
        self.assertLess(abs(drift_shrunk / drift_fixed - 0.06), 0.02)

    def test_zero_impression_lots_keep_exact_fused_order(self) -> None:
        guard_rep = ThermalGuardReport(
            "Q-COLD-ORDER", "R", 1, "h", 2,
            (_guarded("X", 0.80), _guarded("Y", 0.60)), (), 0, False,
        )
        rep = IpsVintageDebiasService().rerank(guard_rep, {}, top_k=2)
        self.assertEqual([o.lot_id for o in rep.ranked_offers], ["X", "Y"])
        for offer in rep.ranked_offers:
            self.assertEqual(offer.effective_blend_alpha, 0.0)
            self.assertAlmostEqual(offer.final_rank_score, offer.fused_score)

    def test_ample_sample_retains_configured_blend_alpha(self) -> None:
        guard_rep = ThermalGuardReport(
            "Q-AMPLE", "R", 1, "h", 1,
            (_guarded("BIG", 0.9),), (), 0, False,
        )
        exposure = {"BIG": ExposureLogRecord("BIG", 1.0, 400, 60, 12)}
        rep = IpsVintageDebiasService(IpsDebiasConfig(blend_alpha=0.35)).rerank(guard_rep, exposure, top_k=1)
        offer = rep.ranked_offers[0]
        self.assertEqual(offer.sample_shrinkage, 1.0)
        self.assertAlmostEqual(offer.effective_blend_alpha, 0.35)
        self.assertNotIn("BIG", rep.shrunken_lot_ids)

    def test_invalid_shrinkage_config_rejected(self) -> None:
        with self.assertRaises(ValueError):
            IpsDebiasConfig.from_dict({"shrinkage_floor_impressions": 0})


class TestTrap59ColdStartFloor(unittest.TestCase):
    """TRAP-59: unseen new wines must never rank behind poorly-reviewed old lots."""

    def test_cold_start_lot_uses_neutral_prior_not_extreme_low_value(self) -> None:
        guard_rep = ThermalGuardReport(
            "Q-COLD", "R", 1, "h", 1,
            (_guarded("NEW", 0.60),), (), 0, False,
        )
        rep = IpsVintageDebiasService().rerank(guard_rep, {}, top_k=1)
        offer = rep.ranked_offers[0]
        self.assertTrue(offer.is_cold_start)
        self.assertEqual(offer.observed_feedback_rate, 0.5)
        self.assertEqual(offer.effective_blend_alpha, 0.0)
        self.assertIn("NEW", rep.cold_start_lot_ids)

    def test_new_wine_lifted_ahead_of_poor_feedback_old_wine(self) -> None:
        guard_rep = ThermalGuardReport(
            "Q-FLOOR", "R", 1, "h", 2,
            (_guarded("OLD-POOR", 0.75), _guarded("NEW-COLD", 0.60)), (), 0, False,
        )
        # 200 impressions, 2 clicks -> smoothed rate ~0.0119, below the 0.1 poor threshold.
        exposure = {"OLD-POOR": ExposureLogRecord("OLD-POOR", 3.0, 200, 2, 0)}
        rep = IpsVintageDebiasService().rerank(guard_rep, exposure, top_k=2)
        # Hard requirement regardless of which mechanism produced the order.
        self.assertEqual(rep.ranked_offers[0].lot_id, "NEW-COLD")
        self.assertLess(
            rep.ranked_offers[1].observed_feedback_rate,
            IpsDebiasConfig().poor_feedback_rate,
        )

    def test_floor_actively_rescues_new_wine_when_score_order_would_violate_it(self) -> None:
        # Construct the genuinely dangerous case: debias math would push the cold
        # start below the poor old lot, and only the hard floor can restore order.
        from wine_cellar_recall.ips_vintage_debias.contracts import DebiasedWineOffer

        def offer(lot_id, rank_score, fused, obs, cold):
            return DebiasedWineOffer(
                lot_id=lot_id, wine_name=lot_id, appellation="A", cellar_zone="Z",
                dispatch_mode="R", fused_score=fused, observed_feedback_rate=obs,
                propensity_score=0.5, ips_weight=2.0, weight_clipped=False,
                debiased_feedback=0.3, final_rank_score=rank_score, is_cold_start=cold,
            )

        # Poor old lot outranks the cold-start lot on raw debiased score.
        ordered = [
            offer("POOR", rank_score=0.70, fused=0.75, obs=0.02, cold=False),
            offer("NEW", rank_score=0.60, fused=0.60, obs=0.5, cold=True),
        ]
        rebuilt, floor_ids = apply_cold_start_floor(ordered, poor_feedback_rate=0.1)
        self.assertEqual([o.lot_id for o in rebuilt], ["NEW", "POOR"])
        self.assertEqual(floor_ids, ("NEW",))
        self.assertTrue(rebuilt[0].cold_start_floor_applied)
        self.assertFalse(rebuilt[1].cold_start_floor_applied)

    def test_floor_never_promotes_new_wine_over_well_reviewed_old_wine(self) -> None:
        guard_rep = ThermalGuardReport(
            "Q-NOFLOOR", "R", 1, "h", 2,
            (_guarded("OLD-GOOD", 0.75), _guarded("NEW-COLD", 0.60)), (), 0, False,
        )
        exposure = {"OLD-GOOD": ExposureLogRecord("OLD-GOOD", 2.0, 300, 90, 20)}
        rep = IpsVintageDebiasService().rerank(guard_rep, exposure, top_k=2)
        self.assertEqual(rep.ranked_offers[0].lot_id, "OLD-GOOD")
        self.assertEqual(rep.floor_protected_lot_ids, ())
        self.assertFalse(any(o.cold_start_floor_applied for o in rep.ranked_offers))

    def test_floor_helper_is_deterministic_and_preserves_other_orders(self) -> None:
        from wine_cellar_recall.ips_vintage_debias.contracts import DebiasedWineOffer

        def offer(lot_id, rank_score, fused, obs, cold):
            return DebiasedWineOffer(
                lot_id=lot_id, wine_name=lot_id, appellation="A", cellar_zone="Z",
                dispatch_mode="R", fused_score=fused, observed_feedback_rate=obs,
                propensity_score=0.5, ips_weight=2.0, weight_clipped=False,
                debiased_feedback=0.3, final_rank_score=rank_score, is_cold_start=cold,
            )

        # Input follows the final-rank-score descending order produced upstream:
        # the poorly-reviewed old lot (high debiased rank score) sits ahead of the
        # cold-start lot, which the hard floor must nevertheless lift in front of it.
        offers = [
            offer("POOR", rank_score=0.70, fused=0.75, obs=0.02, cold=False),
            offer("NEW", rank_score=0.60, fused=0.60, obs=0.5, cold=True),
        ]
        rebuilt, floor_ids = apply_cold_start_floor(offers, poor_feedback_rate=0.1)
        self.assertEqual([o.lot_id for o in rebuilt], ["NEW", "POOR"])
        self.assertEqual(floor_ids, ("NEW",))
        self.assertTrue(rebuilt[0].cold_start_floor_applied)
        # No poor old lot -> no-op.
        ok_offers = [
            offer("GOOD", rank_score=0.75, fused=0.75, obs=0.5, cold=False),
            offer("NEW", rank_score=0.60, fused=0.60, obs=0.5, cold=True),
        ]
        rebuilt2, floor_ids2 = apply_cold_start_floor(ok_offers, 0.1)
        self.assertEqual([o.lot_id for o in rebuilt2], ["GOOD", "NEW"])
        self.assertEqual(floor_ids2, ())


class TestTrap60CellarDiversification(unittest.TestCase):
    """TRAP-60: shippable batches must not collapse into a single cellar zone."""

    def test_diversification_interleaves_zones_with_run_cap(self) -> None:
        guard_rep = ThermalGuardReport(
            "Q-DIV", "R", 1, "h", 4,
            (
                _guarded("A1", 0.90, "CELLAR-A"),
                _guarded("A2", 0.88, "CELLAR-A"),
                _guarded("A3", 0.86, "CELLAR-A"),
                _guarded("B1", 0.80, "CELLAR-B"),
            ),
            (), 0, False,
        )
        rep = IpsVintageDebiasService().rerank(guard_rep, {}, top_k=4)
        zones = [o.cellar_zone for o in rep.ranked_offers]
        self.assertEqual(len(set(zones)), 2)
        max_run = cur = 1
        for i in range(1, len(zones)):
            cur = cur + 1 if zones[i] == zones[i - 1] else 1
            max_run = max(max_run, cur)
        self.assertLessEqual(max_run, 2)
        self.assertTrue(rep.diversified)
        self.assertEqual(rep.distinct_cellar_zone_count, 2)
        # Highest fused score still leads the batch.
        self.assertEqual(rep.ranked_offers[0].lot_id, "A1")

    def test_single_cellar_pool_is_not_force_diversified(self) -> None:
        guard_rep = ThermalGuardReport(
            "Q-SINGLE", "R", 1, "h", 3,
            (
                _guarded("S1", 0.9, "ONLY-ZONE"),
                _guarded("S2", 0.8, "ONLY-ZONE"),
                _guarded("S3", 0.7, "ONLY-ZONE"),
            ),
            (), 0, False,
        )
        rep = IpsVintageDebiasService().rerank(guard_rep, {}, top_k=3)
        self.assertFalse(rep.diversified)
        self.assertEqual(rep.distinct_cellar_zone_count, 1)
        self.assertEqual([o.lot_id for o in rep.ranked_offers], ["S1", "S2", "S3"])

    def test_every_offer_carries_one_based_final_rank(self) -> None:
        guard_rep = ThermalGuardReport(
            "Q-RANKS", "R", 1, "h", 4,
            (
                _guarded("A1", 0.9, "ZA"),
                _guarded("B1", 0.8, "ZB"),
                _guarded("A2", 0.7, "ZA"),
                _guarded("B2", 0.6, "ZB"),
            ),
            (), 0, False,
        )
        rep = IpsVintageDebiasService().rerank(guard_rep, {}, top_k=2)
        self.assertEqual([o.final_rank for o in rep.ranked_offers], [1, 2])
        all_ranks = [o.final_rank for o in rep.all_ranked_offers]
        self.assertEqual(all_ranks, [1, 2, 3, 4])
        self.assertEqual(len(rep.overflow_lot_ids), 2)

    def test_diversify_helper_keeps_relative_order_when_unconstrained(self) -> None:
        from wine_cellar_recall.ips_vintage_debias.contracts import DebiasedWineOffer

        def offer(lot_id, zone):
            return DebiasedWineOffer(
                lot_id=lot_id, wine_name=lot_id, appellation="A", cellar_zone=zone,
                dispatch_mode="R", fused_score=0.5, observed_feedback_rate=0.3,
                propensity_score=0.5, ips_weight=2.0, weight_clipped=False,
                debiased_feedback=0.3, final_rank_score=0.5,
            )

        # Alternating zones already satisfy the cap -> order untouched.
        ordered = [offer("1", "A"), offer("2", "B"), offer("3", "A"), offer("4", "B")]
        out, moved = diversify_by_cellar(ordered, max_consecutive=2)
        self.assertFalse(moved)
        self.assertEqual([o.lot_id for o in out], ["1", "2", "3", "4"])
        # Three in a row from A get broken once B becomes available.
        stacked = [offer("1", "A"), offer("2", "A"), offer("3", "A"), offer("4", "B")]
        out2, moved2 = diversify_by_cellar(stacked, max_consecutive=2)
        self.assertTrue(moved2)
        self.assertEqual([o.cellar_zone for o in out2], ["A", "A", "B", "A"])


if __name__ == "__main__":
    unittest.main()
