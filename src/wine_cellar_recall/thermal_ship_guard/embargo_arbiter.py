"""Multi-rule priority arbitration and closed-interval thermal cutoffs (TRAP-19, TRAP-25)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from wine_cellar_recall.cellar_score_fuser.contracts import FusedWineCandidate
from wine_cellar_recall.stock_freeze_sync.contracts import (
    FreezeManifestSnapshot,
    ThermalEmbargoRule,
)
from wine_cellar_recall.thermal_ship_guard.contracts import (
    EmbargoInterceptSlip,
    GuardedWineCandidate,
    RouteThermalTelemetry,
    RuleConflictTrace,
    ThermalGuardPolicy,
    ThermalGuardReport,
)

ACTION_SEVERITY: dict[str, int] = {
    "HARD_EMBARGO": 4,
    "TEMP_LOCK": 3,
    "CONDITIONAL_REEFER": 2,
    "ALLOW": 1,
}


@dataclass(frozen=True)
class _CandidateDecisionRule:
    rule_id: str
    action: str
    priority: int
    specificity: int
    reason: str


def normalize_temperature_c(
    raw_temp: float | None,
    unit: str,
    policy: ThermalGuardPolicy,
) -> tuple[float | None, str | None]:
    """Validate and convert ambient temperature to Celsius with fail-closed bounds (TRAP-25)."""
    if raw_temp is None or not math.isfinite(raw_temp):
        return None, "missing_or_nonfinite_temperature_telemetry"
    upper_unit = unit.strip().upper()
    if upper_unit == "F":
        celsius = (raw_temp - 32.0) * 5.0 / 9.0
    elif upper_unit == "C":
        celsius = float(raw_temp)
    else:
        return None, f"unsupported_temperature_unit:{upper_unit}"

    if celsius < policy.min_valid_temp_c or celsius > policy.max_valid_temp_c:
        return None, f"out_of_physical_range:{celsius:.2f}C"
    return celsius, None


def _rule_specificity(rule: ThermalEmbargoRule) -> int:
    score = 0
    if rule.scope_route != "*":
        score += 2
    if rule.scope_zone != "*":
        score += 1
    return score


def _collect_triggered_rules(
    candidate: FusedWineCandidate,
    lot_category: str,
    ambient_c: float,
    cellar_temp_c: float | None,
    telemetry: RouteThermalTelemetry,
    manifest: FreezeManifestSnapshot,
    policy: ThermalGuardPolicy,
) -> list[_CandidateDecisionRule]:
    """Evaluate all manifest and safety-floor rules using closed-interval cutoffs (TRAP-25)."""
    triggered: list[_CandidateDecisionRule] = []

    # 1. Manifest rules from SQLite WAL (exact closed interval: ambient_c >= max_ambient_c).
    for rule in manifest.rules:
        route_match = rule.scope_route in ("*", telemetry.route_code)
        zone_match = rule.scope_zone in ("*", candidate.cellar_zone)
        if not (route_match and zone_match):
            continue

        if rule.action == "ALLOW":
            if ambient_c <= rule.max_ambient_c:
                triggered.append(
                    _CandidateDecisionRule(
                        rule_id=rule.rule_id,
                        action=rule.action,
                        priority=rule.priority,
                        specificity=_rule_specificity(rule),
                        reason=rule.reason or "policy_allow_rule",
                    )
                )
        elif ambient_c >= rule.max_ambient_c:
            effective_action = rule.action
            effective_reason = rule.reason
            if rule.action == "CONDITIONAL_REEFER" and not telemetry.reefer_available:
                effective_action = "HARD_EMBARGO"
                effective_reason = f"{rule.reason}（线路无可用冷藏车，自动升级停发）"
            triggered.append(
                _CandidateDecisionRule(
                    rule_id=rule.rule_id,
                    action=effective_action,
                    priority=rule.priority,
                    specificity=_rule_specificity(rule),
                    reason=effective_reason,
                )
            )

    # 2. Global hard ambient heatwave ceiling (closed bound: >=).
    if ambient_c >= policy.hard_embargo_ambient_c:
        triggered.append(
            _CandidateDecisionRule(
                rule_id="SYS-AMBIENT-CEILING",
                action="HARD_EMBARGO",
                priority=200,
                specificity=0,
                reason=(
                    f"沿途预报气温 {ambient_c:.1f}°C 达到或超过全局停发上限 "
                    f"{policy.hard_embargo_ambient_c:.1f}°C"
                ),
            )
        )

    # 3. Cellar vault overheat threshold check (closed bound: >=).
    zone_limit = policy.cellar_zone_limits_c.get(candidate.cellar_zone)
    if zone_limit is not None and cellar_temp_c is not None:
        if not math.isfinite(cellar_temp_c) or cellar_temp_c < policy.min_valid_temp_c:
            triggered.append(
                _CandidateDecisionRule(
                    rule_id="SYS-CELLAR-SENSOR-FAULT",
                    action="TEMP_LOCK",
                    priority=180,
                    specificity=3,
                    reason=f"酒窖温区 {candidate.cellar_zone} 传感器读数异常，触发安全暂扣",
                )
            )
        elif cellar_temp_c >= zone_limit:
            triggered.append(
                _CandidateDecisionRule(
                    rule_id="SYS-CELLAR-OVERHEAT",
                    action="TEMP_LOCK",
                    priority=160,
                    specificity=3,
                    reason=(
                        f"酒窖温区 {candidate.cellar_zone} 实测 {cellar_temp_c:.1f}°C "
                        f"达到或超过温区红线 {zone_limit:.1f}°C"
                    ),
                )
            )

    # 4. Sensitive vintage reefer dispatch threshold (closed bound: >=).
    if ambient_c >= policy.reefer_threshold_c:
        is_sensitive = lot_category in policy.sensitive_categories
        if is_sensitive and not telemetry.reefer_available:
            triggered.append(
                _CandidateDecisionRule(
                    rule_id="SYS-SENSITIVE-NO-REEFER",
                    action="HARD_EMBARGO",
                    priority=150,
                    specificity=2,
                    reason=(
                        f"敏感等级酒款({lot_category})在 {ambient_c:.1f}°C 气温下"
                        "无冷藏车保障，禁止常温发运"
                    ),
                )
            )
        elif telemetry.reefer_available:
            triggered.append(
                _CandidateDecisionRule(
                    rule_id="SYS-REEFER-REQUIRED",
                    action="CONDITIONAL_REEFER",
                    priority=60,
                    specificity=1,
                    reason=f"气温 {ambient_c:.1f}°C 达到冷链切入线 {policy.reefer_threshold_c:.1f}°C，转冷藏车发运",
                )
            )

    if not triggered:
        triggered.append(
            _CandidateDecisionRule(
                rule_id="SYS-DEFAULT-PASS",
                action="ALLOW",
                priority=0,
                specificity=0,
                reason="温区与干线温度均在安全区间内",
            )
        )
    return triggered


def arbitrate_rule_conflicts(
    lot_id: str,
    rules: Sequence[_CandidateDecisionRule],
) -> tuple[_CandidateDecisionRule, RuleConflictTrace]:
    """Resolve multi-rule conflicts via deterministic safety-severity & priority order (TRAP-19)."""
    ordered = sorted(
        rules,
        key=lambda r: (
            -ACTION_SEVERITY.get(r.action, 0),
            -r.priority,
            -r.specificity,
            r.rule_id,
        ),
    )
    winner = ordered[0]
    distinct_actions = {r.action for r in ordered}
    conflict_detected = len(distinct_actions) > 1
    overridden = tuple(r.rule_id for r in ordered[1:])
    note = (
        f"severity_lattice({winner.action}, prio={winner.priority}) overrode {len(overridden)} rule(s)"
        if conflict_detected
        else "no_action_conflict"
    )
    trace = RuleConflictTrace(
        lot_id=lot_id,
        winning_rule_id=winner.rule_id,
        winning_action=winner.action,
        winning_priority=winner.priority,
        matched_rule_ids=tuple(r.rule_id for r in ordered),
        overridden_rule_ids=overridden,
        conflict_detected=conflict_detected,
        resolution_note=note,
    )
    return winner, trace


def evaluate_thermal_guard(
    query_id: str,
    candidates: Sequence[FusedWineCandidate],
    telemetry: RouteThermalTelemetry,
    manifest: FreezeManifestSnapshot,
    policy: ThermalGuardPolicy,
    lot_categories: dict[str, str] | None = None,
) -> ThermalGuardReport:
    """Filter fused wine candidates into cleared lots and formal embargo intercept slips."""
    categories = lot_categories or {}
    ambient_c, telemetry_err = normalize_temperature_c(
        telemetry.ambient_temp,
        telemetry.temp_unit,
        policy,
    )

    eligible: list[GuardedWineCandidate] = []
    slips: list[EmbargoInterceptSlip] = []
    conflict_count = 0

    if telemetry_err is not None or ambient_c is None:
        # TRAP-25 fail-closed: invalid or missing thermal telemetry quarantines all lots.
        for idx, cand in enumerate(candidates, 1):
            trace = RuleConflictTrace(
                lot_id=cand.lot_id,
                winning_rule_id="SYS-FAIL-CLOSED-TELEMETRY",
                winning_action="HARD_EMBARGO",
                winning_priority=999,
                matched_rule_ids=("SYS-FAIL-CLOSED-TELEMETRY",),
                overridden_rule_ids=(),
                conflict_detected=False,
                resolution_note=f"fail_closed:{telemetry_err}",
            )
            slips.append(
                EmbargoInterceptSlip(
                    slip_id=f"SLIP-{manifest.version}-{idx:03d}-{cand.lot_id}",
                    lot_id=cand.lot_id,
                    wine_name=cand.wine_name,
                    cellar_zone=cand.cellar_zone,
                    route_code=telemetry.route_code,
                    freeze_version=manifest.version,
                    policy_hash=manifest.policy_hash,
                    action="HARD_EMBARGO",
                    trigger_rule_id="SYS-FAIL-CLOSED-TELEMETRY",
                    reason=f"温控遥测缺失或异常({telemetry_err})，执行故障安全拦截",
                    ambient_temp_c=None,
                    conflict_trace=trace,
                )
            )
        return ThermalGuardReport(
            query_id=query_id,
            route_code=telemetry.route_code,
            freeze_version=manifest.version,
            policy_hash=manifest.policy_hash,
            input_candidate_count=len(candidates),
            eligible_candidates=(),
            intercepted_slips=tuple(slips),
            conflict_count=0,
            telemetry_quarantined=True,
        )

    slip_seq = 0
    for cand in candidates:
        cellar_temp = telemetry.cellar_zone_temps_c.get(cand.cellar_zone)
        lot_cat = categories.get(cand.lot_id, "standard_fine_wine")
        matched_rules = _collect_triggered_rules(
            candidate=cand,
            lot_category=lot_cat,
            ambient_c=ambient_c,
            cellar_temp_c=cellar_temp,
            telemetry=telemetry,
            manifest=manifest,
            policy=policy,
        )
        winner, trace = arbitrate_rule_conflicts(cand.lot_id, matched_rules)
        if trace.conflict_detected:
            conflict_count += 1

        if winner.action in ("HARD_EMBARGO", "TEMP_LOCK"):
            slip_seq += 1
            slips.append(
                EmbargoInterceptSlip(
                    slip_id=f"SLIP-{manifest.version}-{slip_seq:03d}-{cand.lot_id}",
                    lot_id=cand.lot_id,
                    wine_name=cand.wine_name,
                    cellar_zone=cand.cellar_zone,
                    route_code=telemetry.route_code,
                    freeze_version=manifest.version,
                    policy_hash=manifest.policy_hash,
                    action=winner.action,
                    trigger_rule_id=winner.rule_id,
                    reason=winner.reason,
                    ambient_temp_c=ambient_c,
                    conflict_trace=trace,
                )
            )
        else:
            mode = "REEFER_COLD_CHAIN" if winner.action == "CONDITIONAL_REEFER" else "STANDARD_INSULATED"
            eligible.append(
                GuardedWineCandidate(
                    lot_id=cand.lot_id,
                    wine_name=cand.wine_name,
                    appellation=cand.appellation,
                    cellar_zone=cand.cellar_zone,
                    fused_score=cand.fused_score,
                    dispatch_mode=mode,
                    ambient_temp_c=ambient_c,
                    cellar_temp_c=cellar_temp,
                    conflict_trace=trace,
                )
            )

    return ThermalGuardReport(
        query_id=query_id,
        route_code=telemetry.route_code,
        freeze_version=manifest.version,
        policy_hash=manifest.policy_hash,
        input_candidate_count=len(candidates),
        eligible_candidates=tuple(eligible),
        intercepted_slips=tuple(slips),
        conflict_count=conflict_count,
        telemetry_quarantined=False,
    )
