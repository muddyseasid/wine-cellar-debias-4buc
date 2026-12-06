"""Data contracts for M7 sommelier recall & thermal embargo audit ledger."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ConservationAuditCheck:
    """Lot-level conservation invariant check across recall, guard, and debias stages."""

    unique_recalled_count: int
    eligible_recommended_count: int
    embargo_intercepted_count: int
    overflow_truncated_count: int
    accounted_total: int
    conservation_ok: bool
    embargo_leak_lots: tuple[str, ...] = field(default_factory=tuple)
    missing_lots: tuple[str, ...] = field(default_factory=tuple)
    phantom_lots: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "unique_recalled_count": self.unique_recalled_count,
            "eligible_recommended_count": self.eligible_recommended_count,
            "embargo_intercepted_count": self.embargo_intercepted_count,
            "overflow_truncated_count": self.overflow_truncated_count,
            "accounted_total": self.accounted_total,
            "conservation_ok": self.conservation_ok,
            "embargo_leak_lots": list(self.embargo_leak_lots),
            "missing_lots": list(self.missing_lots),
            "phantom_lots": list(self.phantom_lots),
        }


@dataclass(frozen=True)
class SommelierAuditRecord:
    """Complete auditable snapshot of one sommelier selection and embargo run."""

    run_id: str
    query_id: str
    destination_route: str
    freeze_version: int
    policy_hash: str
    fallback_mode: str
    cache_hit: bool
    telemetry_quarantined: bool
    conflict_count: int
    conservation: ConservationAuditCheck
    recommendations: tuple[dict[str, Any], ...]
    embargo_slips: tuple[dict[str, Any], ...]
    created_at: str
    batch_rank_ledger: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    cellar_diversity: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "query_id": self.query_id,
            "destination_route": self.destination_route,
            "freeze_version": self.freeze_version,
            "policy_hash": self.policy_hash,
            "fallback_mode": self.fallback_mode,
            "cache_hit": self.cache_hit,
            "telemetry_quarantined": self.telemetry_quarantined,
            "conflict_count": self.conflict_count,
            "conservation": self.conservation.to_dict(),
            "recommendations": list(self.recommendations),
            "embargo_slips": list(self.embargo_slips),
            "batch_rank_ledger": list(self.batch_rank_ledger),
            "cellar_diversity": dict(self.cellar_diversity),
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class AuditLedgerSummary:
    """Aggregate audit statistics queried from SQLite WAL ledger."""

    total_runs: int
    conservation_pass_count: int
    conservation_pass_rate: float
    total_recalled: int
    total_recommended: int
    total_embargoed: int
    total_overflow: int
    latest_freeze_version: int
    route_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_runs": self.total_runs,
            "conservation_pass_count": self.conservation_pass_count,
            "conservation_pass_rate": round(self.conservation_pass_rate, 4),
            "total_recalled": self.total_recalled,
            "total_recommended": self.total_recommended,
            "total_embargoed": self.total_embargoed,
            "total_overflow": self.total_overflow,
            "latest_freeze_version": self.latest_freeze_version,
            "route_counts": dict(self.route_counts),
        }
