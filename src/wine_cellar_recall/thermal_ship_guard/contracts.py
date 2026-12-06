"""Data contracts for M4 thermal route guard and multi-rule embargo arbitration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ThermalGuardPolicy:
    """Thermal cutoff limits and sensitive-wine cold-chain rules."""

    default_max_ambient_c: float = 26.0
    reefer_threshold_c: float = 22.0
    hard_embargo_ambient_c: float = 30.0
    min_valid_temp_c: float = -30.0
    max_valid_temp_c: float = 65.0
    cellar_zone_limits_c: dict[str, float] = field(default_factory=dict)
    sensitive_categories: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "ThermalGuardPolicy":
        raw = data or {}
        zone_limits = {
            str(k): float(v)
            for k, v in (raw.get("cellar_zone_limits_c") or {}).items()
        }
        return cls(
            default_max_ambient_c=float(raw.get("default_max_ambient_c", 26.0)),
            reefer_threshold_c=float(raw.get("reefer_threshold_c", 22.0)),
            hard_embargo_ambient_c=float(raw.get("hard_embargo_ambient_c", 30.0)),
            min_valid_temp_c=float(raw.get("min_valid_temp_c", -30.0)),
            max_valid_temp_c=float(raw.get("max_valid_temp_c", 65.0)),
            cellar_zone_limits_c=zone_limits,
            sensitive_categories=tuple(str(x) for x in (raw.get("sensitive_categories") or ())),
        )


@dataclass(frozen=True)
class RouteThermalTelemetry:
    """Live ambient forecast and cold-chain capability for a destination shipping route."""

    route_code: str
    destination_city: str
    ambient_temp: float | None
    temp_unit: str = "C"
    reefer_available: bool = True
    cellar_zone_temps_c: dict[str, float | None] = field(default_factory=dict)
    transit_hours: int = 24

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RouteThermalTelemetry":
        zone_temps: dict[str, float | None] = {}
        for k, v in (data.get("cellar_zone_temps_c") or {}).items():
            if v is None:
                zone_temps[str(k)] = None
            else:
                try:
                    zone_temps[str(k)] = float(v)
                except (TypeError, ValueError):
                    zone_temps[str(k)] = float("nan")
        raw_amb = data.get("ambient_temp", data.get("ambient_temp_c"))
        amb_val: float | None
        if raw_amb is None:
            amb_val = None
        else:
            try:
                amb_val = float(raw_amb)
            except (TypeError, ValueError):
                amb_val = float("nan")
        return cls(
            route_code=str(data.get("route_code") or data.get("destination_route") or "UNKNOWN-ROUTE"),
            destination_city=str(data.get("destination_city", "Unknown")),
            ambient_temp=amb_val,
            temp_unit=str(data.get("temp_unit", "C")).upper(),
            reefer_available=bool(data.get("reefer_available", True)),
            cellar_zone_temps_c=zone_temps,
            transit_hours=int(data.get("transit_hours", 24)),
        )


@dataclass(frozen=True)
class RuleConflictTrace:
    """Deterministic conflict resolution record across competing embargo rules (TRAP-19)."""

    lot_id: str
    winning_rule_id: str
    winning_action: str
    winning_priority: int
    matched_rule_ids: tuple[str, ...]
    overridden_rule_ids: tuple[str, ...]
    conflict_detected: bool
    resolution_note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "lot_id": self.lot_id,
            "winning_rule_id": self.winning_rule_id,
            "winning_action": self.winning_action,
            "winning_priority": self.winning_priority,
            "matched_rule_ids": list(self.matched_rule_ids),
            "overridden_rule_ids": list(self.overridden_rule_ids),
            "conflict_detected": self.conflict_detected,
            "resolution_note": self.resolution_note,
        }


@dataclass(frozen=True)
class GuardedWineCandidate:
    """Wine lot cleared for dispatch (either standard or reefer cold-chain)."""

    lot_id: str
    wine_name: str
    appellation: str
    cellar_zone: str
    fused_score: float
    dispatch_mode: str
    ambient_temp_c: float
    cellar_temp_c: float | None
    conflict_trace: RuleConflictTrace

    def to_dict(self) -> dict[str, Any]:
        return {
            "lot_id": self.lot_id,
            "wine_name": self.wine_name,
            "appellation": self.appellation,
            "cellar_zone": self.cellar_zone,
            "fused_score": round(self.fused_score, 6),
            "dispatch_mode": self.dispatch_mode,
            "ambient_temp_c": round(self.ambient_temp_c, 2),
            "cellar_temp_c": round(self.cellar_temp_c, 2) if self.cellar_temp_c is not None else None,
            "conflict_trace": self.conflict_trace.to_dict(),
        }


@dataclass(frozen=True)
class EmbargoInterceptSlip:
    """Formal interception slip emitted for an embargoed or quarantined wine lot."""

    slip_id: str
    lot_id: str
    wine_name: str
    cellar_zone: str
    route_code: str
    freeze_version: int
    policy_hash: str
    action: str
    trigger_rule_id: str
    reason: str
    ambient_temp_c: float | None
    conflict_trace: RuleConflictTrace

    def to_dict(self) -> dict[str, Any]:
        return {
            "slip_id": self.slip_id,
            "lot_id": self.lot_id,
            "wine_name": self.wine_name,
            "cellar_zone": self.cellar_zone,
            "route_code": self.route_code,
            "freeze_version": self.freeze_version,
            "policy_hash": self.policy_hash,
            "action": self.action,
            "trigger_rule_id": self.trigger_rule_id,
            "reason": self.reason,
            "ambient_temp_c": round(self.ambient_temp_c, 2) if self.ambient_temp_c is not None else None,
            "conflict_trace": self.conflict_trace.to_dict(),
        }


@dataclass(frozen=True)
class ThermalGuardReport:
    """Complete output of M4 cold-chain embargo guard preserving lot conservation."""

    query_id: str
    route_code: str
    freeze_version: int
    policy_hash: str
    input_candidate_count: int
    eligible_candidates: tuple[GuardedWineCandidate, ...]
    intercepted_slips: tuple[EmbargoInterceptSlip, ...]
    conflict_count: int
    telemetry_quarantined: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "route_code": self.route_code,
            "freeze_version": self.freeze_version,
            "policy_hash": self.policy_hash,
            "input_candidate_count": self.input_candidate_count,
            "eligible_count": len(self.eligible_candidates),
            "intercepted_count": len(self.intercepted_slips),
            "conflict_count": self.conflict_count,
            "telemetry_quarantined": self.telemetry_quarantined,
            "eligible_candidates": [c.to_dict() for c in self.eligible_candidates],
            "intercepted_slips": [s.to_dict() for s in self.intercepted_slips],
        }
