"""Unit tests for M4 thermal_ship_guard (TRAP-19 conflict arbitration & TRAP-25 thermal cutoffs)."""

from __future__ import annotations

import unittest

from wine_cellar_recall.cellar_score_fuser.contracts import FusedWineCandidate
from wine_cellar_recall.stock_freeze_sync.contracts import (
    FreezeManifestSnapshot,
    ThermalEmbargoRule,
)
from wine_cellar_recall.thermal_ship_guard.contracts import (
    RouteThermalTelemetry,
    ThermalGuardPolicy,
)
from wine_cellar_recall.thermal_ship_guard.embargo_arbiter import (
    evaluate_thermal_guard,
    normalize_temperature_c,
)


def _policy() -> ThermalGuardPolicy:
    return ThermalGuardPolicy(
        default_max_ambient_c=26.0,
        reefer_threshold_c=22.0,
        hard_embargo_ambient_c=30.0,
        min_valid_temp_c=-30.0,
        max_valid_temp_c=65.0,
        cellar_zone_limits_c={
            "BURGUNDY_VAULT_A": 15.0,
            "BORDEAUX_VAULT_B": 16.5,
            "CHAMPAGNE_CHILL_C": 12.0,
        },
        sensitive_categories=("grand_cru_burgundy", "vintage_champagne"),
    )


def _candidate(lot_id: str, zone: str) -> FusedWineCandidate:
    return FusedWineCandidate(
        lot_id=lot_id,
        wine_name=f"Wine {lot_id}",
        appellation="Test Appellation",
        cellar_zone=zone,
        fused_score=0.85,
        lexical_rank=1,
        terroir_rank=1,
        lexical_quantile=1.0,
        terroir_quantile=1.0,
        provenance_quantile=1.0,
        source_channels=("lexical", "terroir"),
    )


class TestThermalShipGuard(unittest.TestCase):
    def test_trap_19_priority_conflict_arbitration(self) -> None:
        """TRAP-19: Conflicting ALLOW vs HARD_EMBARGO rules arbitrate deterministically regardless of rule order."""
        rule_allow = ThermalEmbargoRule(
            rule_id="R-VIP-ALLOW",
            scope_route="SH-GZ-SOUTH",
            scope_zone="BURGUNDY_VAULT_A",
            action="ALLOW",
            priority=95,
            max_ambient_c=29.0,
            reason="VIP fast-track",
        )
        rule_embargo = ThermalEmbargoRule(
            rule_id="R-HEAT-STOP",
            scope_route="SH-GZ-SOUTH",
            scope_zone="*",
            action="HARD_EMBARGO",
            priority=80,
            max_ambient_c=28.0,
            reason="South heat embargo",
        )
        rule_lock = ThermalEmbargoRule(
            rule_id="R-TEMP-HOLD",
            scope_route="SH-GZ-SOUTH",
            scope_zone="BURGUNDY_VAULT_A",
            action="TEMP_LOCK",
            priority=90,
            max_ambient_c=27.0,
            reason="Inspection lock",
        )
        telemetry = RouteThermalTelemetry(
            route_code="SH-GZ-SOUTH",
            destination_city="Guangzhou",
            ambient_temp=28.5,
            temp_unit="C",
            reefer_available=True,
            cellar_zone_temps_c={"BURGUNDY_VAULT_A": 13.5},
        )
        cand = _candidate("LOT-BUR-1", "BURGUNDY_VAULT_A")

        snap_forward = FreezeManifestSnapshot("m", 3, "h1", (rule_allow, rule_lock, rule_embargo), "ops", "2026-07-01T00:00:00Z")
        snap_reverse = FreezeManifestSnapshot("m", 3, "h1", (rule_embargo, rule_lock, rule_allow), "ops", "2026-07-01T00:00:00Z")

        rep_fwd = evaluate_thermal_guard("Q1", [cand], telemetry, snap_forward, _policy())
        rep_rev = evaluate_thermal_guard("Q1", [cand], telemetry, snap_reverse, _policy())

        self.assertEqual(len(rep_fwd.intercepted_slips), 1)
        self.assertEqual(len(rep_rev.intercepted_slips), 1)
        self.assertEqual(rep_fwd.intercepted_slips[0].trigger_rule_id, "R-HEAT-STOP")
        self.assertEqual(rep_rev.intercepted_slips[0].trigger_rule_id, "R-HEAT-STOP")
        self.assertTrue(rep_fwd.intercepted_slips[0].conflict_trace.conflict_detected)
        self.assertIn("R-VIP-ALLOW", rep_fwd.intercepted_slips[0].conflict_trace.overridden_rule_ids)

    def test_trap_25_exact_closed_interval_ambient_boundary(self) -> None:
        """TRAP-25: Exact boundary ambient_c == max_ambient_c must trigger embargo, while below stays clear."""
        rule = ThermalEmbargoRule("R-CUT-28", "SH-GZ-SOUTH", "*", "HARD_EMBARGO", 100, 28.0, "28C cutoff")
        snap = FreezeManifestSnapshot("m", 1, "h1", (rule,), "ops", "2026-07-01T00:00:00Z")
        cand = _candidate("LOT-BDX-1", "BORDEAUX_VAULT_B")

        at_boundary = RouteThermalTelemetry("SH-GZ-SOUTH", "Guangzhou", 28.0, "C", True, {"BORDEAUX_VAULT_B": 14.5})
        just_below = RouteThermalTelemetry("SH-GZ-SOUTH", "Guangzhou", 27.99, "C", True, {"BORDEAUX_VAULT_B": 14.5})

        rep_hit = evaluate_thermal_guard("Q-AT", [cand], at_boundary, snap, _policy())
        rep_ok = evaluate_thermal_guard("Q-BELOW", [cand], just_below, snap, _policy())

        self.assertEqual(len(rep_hit.intercepted_slips), 1)
        self.assertEqual(len(rep_ok.eligible_candidates), 1)

    def test_trap_25_missing_and_impossible_telemetry_fail_closed(self) -> None:
        """TRAP-25: Missing, NaN, or physically impossible temperatures fail closed with HARD_EMBARGO."""
        snap = FreezeManifestSnapshot("m", 1, "h1", (), "ops", "2026-07-01T00:00:00Z")
        cand = _candidate("LOT-SAFE", "BORDEAUX_VAULT_B")

        for bad_temp in (None, float("nan"), 120.0, -80.0):
            tel = RouteThermalTelemetry("SH-BJ-NORTH", "Beijing", bad_temp, "C", True)
            rep = evaluate_thermal_guard("Q-BAD", [cand], tel, snap, _policy())
            self.assertTrue(rep.telemetry_quarantined)
            self.assertEqual(len(rep.eligible_candidates), 0)
            self.assertEqual(len(rep.intercepted_slips), 1)
            self.assertEqual(rep.intercepted_slips[0].trigger_rule_id, "SYS-FAIL-CLOSED-TELEMETRY")

    def test_fahrenheit_unit_conversion_at_cutoff(self) -> None:
        # 86.0 F == 30.0 C (global hard embargo ceiling)
        temp_c, err = normalize_temperature_c(86.0, "F", _policy())
        self.assertIsNone(err)
        self.assertAlmostEqual(temp_c or 0.0, 30.0, places=6)

        bad_c, bad_err = normalize_temperature_c(20.0, "K", _policy())
        self.assertIsNone(bad_c)
        self.assertIn("unsupported_temperature_unit", bad_err or "")

    def test_cellar_vault_overheat_locks_only_affected_zone(self) -> None:
        snap = FreezeManifestSnapshot("m", 1, "h1", (), "ops", "2026-07-01T00:00:00Z")
        c_hot = _candidate("LOT-CHP", "CHAMPAGNE_CHILL_C")
        c_cool = _candidate("LOT-BDX", "BORDEAUX_VAULT_B")
        tel = RouteThermalTelemetry(
            "SH-HZ-EAST",
            "Hangzhou",
            19.0,
            "C",
            True,
            {"CHAMPAGNE_CHILL_C": 12.0, "BORDEAUX_VAULT_B": 14.5},
        )
        rep = evaluate_thermal_guard("Q-VAULT", [c_hot, c_cool], tel, snap, _policy())
        self.assertEqual([s.lot_id for s in rep.intercepted_slips], ["LOT-CHP"])
        self.assertEqual(rep.intercepted_slips[0].trigger_rule_id, "SYS-CELLAR-OVERHEAT")
        self.assertEqual([c.lot_id for c in rep.eligible_candidates], ["LOT-BDX"])

    def test_sensitive_wine_without_reefer_escalates_to_embargo(self) -> None:
        snap = FreezeManifestSnapshot("m", 1, "h1", (), "ops", "2026-07-01T00:00:00Z")
        cand = _candidate("LOT-GC", "BURGUNDY_VAULT_A")
        tel = RouteThermalTelemetry("SH-BJ-NORTH", "Beijing", 23.0, "C", reefer_available=False)
        rep = evaluate_thermal_guard(
            "Q-NOREEFER",
            [cand],
            tel,
            snap,
            _policy(),
            lot_categories={"LOT-GC": "grand_cru_burgundy"},
        )
        self.assertEqual(len(rep.intercepted_slips), 1)
        self.assertEqual(rep.intercepted_slips[0].trigger_rule_id, "SYS-SENSITIVE-NO-REEFER")

    def test_reefer_dispatch_mode_assigned_above_reefer_threshold(self) -> None:
        snap = FreezeManifestSnapshot("m", 1, "h1", (), "ops", "2026-07-01T00:00:00Z")
        cand = _candidate("LOT-OK", "BORDEAUX_VAULT_B")
        tel = RouteThermalTelemetry("SH-BJ-NORTH", "Beijing", 24.0, "C", reefer_available=True)
        rep = evaluate_thermal_guard("Q-REEFER", [cand], tel, snap, _policy())
        self.assertEqual(len(rep.eligible_candidates), 1)
        self.assertEqual(rep.eligible_candidates[0].dispatch_mode, "REEFER_COLD_CHAIN")


if __name__ == "__main__":
    unittest.main()
