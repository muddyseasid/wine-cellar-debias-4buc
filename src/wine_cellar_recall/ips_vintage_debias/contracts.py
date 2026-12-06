"""Data contracts for M5 IPS/SNIPS exposure position debiasing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class IpsDebiasConfig:
    """Hyperparameters controlling examination propensity decay and weight clipping.

    Sample-size shrinkage (TRAP-58): when a lot's own impression count is below
    ``shrinkage_floor_impressions`` its debias blend weight is linearly shrunk so
    that a handful of clicks cannot dominate the final ranking.

    Cold-start floor (TRAP-59): lots with zero historical impressions are treated
    as unseen new wines. Their debias signal is replaced by a neutral prior and the
    fused-score ranking is protected by a hard floor against poorly-reviewed old lots.

    Cellar diversification (TRAP-60): the final ranking interleaves cellar zones so
    that one cellar cannot monopolize the batch when multiple cellars are shippable.
    """

    decay_eta: float = 0.85
    min_propensity: float = 0.12
    max_weight_cap: float = 6.5
    blend_alpha: float = 0.35
    use_snips: bool = True
    # TRAP-58: per-lot impression count at/below which full debias weight is granted.
    shrinkage_floor_impressions: int = 50
    # TRAP-59: neutral engagement prior assigned to zero-exposure cold-start lots.
    cold_start_prior_rate: float = 0.5
    # TRAP-59: old lot below this observed feedback rate counts as "poor feedback".
    poor_feedback_rate: float = 0.1
    # TRAP-60: maximum consecutive offers allowed from the same cellar zone.
    max_consecutive_same_cellar: int = 2

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "IpsDebiasConfig":
        raw = data or {}
        min_p = float(raw.get("min_propensity", 0.12))
        max_w = float(raw.get("max_weight_cap", 6.5))
        alpha = float(raw.get("blend_alpha", 0.35))
        if not (0.0 < min_p <= 1.0):
            raise ValueError("min_propensity must lie in (0, 1]")
        if max_w < 1.0:
            raise ValueError("max_weight_cap must be >= 1.0")
        if not (0.0 <= alpha <= 1.0):
            raise ValueError("blend_alpha must lie in [0, 1]")
        cold_prior = float(raw.get("cold_start_prior_rate", 0.5))
        poor_rate = float(raw.get("poor_feedback_rate", 0.1))
        if not (0.0 <= cold_prior <= 1.0):
            raise ValueError("cold_start_prior_rate must lie in [0, 1]")
        if not (0.0 <= poor_rate <= 1.0):
            raise ValueError("poor_feedback_rate must lie in [0, 1]")
        floor_n = int(raw.get("shrinkage_floor_impressions", 50))
        if floor_n < 1:
            raise ValueError("shrinkage_floor_impressions must be >= 1")
        max_run = int(raw.get("max_consecutive_same_cellar", 2))
        if max_run < 1:
            raise ValueError("max_consecutive_same_cellar must be >= 1")
        return cls(
            decay_eta=max(0.0, float(raw.get("decay_eta", 0.85))),
            min_propensity=min_p,
            max_weight_cap=max_w,
            blend_alpha=alpha,
            use_snips=bool(raw.get("use_snips", True)),
            shrinkage_floor_impressions=floor_n,
            cold_start_prior_rate=cold_prior,
            poor_feedback_rate=poor_rate,
            max_consecutive_same_cellar=max_run,
        )


@dataclass(frozen=True)
class ExposureLogRecord:
    """Historical sommelier list exposure and interaction stats for a wine lot."""

    lot_id: str
    avg_display_rank: float
    impressions: int
    clicks: int
    orders: int = 0

    @classmethod
    def from_catalog_item(cls, item: dict[str, Any]) -> "ExposureLogRecord":
        hist = item.get("exposure_history") or {}
        return cls(
            lot_id=str(item["lot_id"]),
            avg_display_rank=float(hist.get("avg_display_rank", 1.0)),
            impressions=max(0, int(hist.get("impressions", 0))),
            clicks=max(0, int(hist.get("clicks", 0))),
            orders=max(0, int(hist.get("orders", 0))),
        )


@dataclass(frozen=True)
class DebiasedWineOffer:
    """Post-guard wine recommendation re-ranked with clipped IPS/SNIPS weight."""

    lot_id: str
    wine_name: str
    appellation: str
    cellar_zone: str
    dispatch_mode: str
    fused_score: float
    observed_feedback_rate: float
    propensity_score: float
    ips_weight: float
    weight_clipped: bool
    debiased_feedback: float
    final_rank_score: float
    final_rank: int = 0
    sample_shrinkage: float = 1.0
    effective_blend_alpha: float = 0.0
    is_cold_start: bool = False
    cold_start_floor_applied: bool = False
    cellar_diversified: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "lot_id": self.lot_id,
            "wine_name": self.wine_name,
            "appellation": self.appellation,
            "cellar_zone": self.cellar_zone,
            "dispatch_mode": self.dispatch_mode,
            "final_rank": self.final_rank,
            "fused_score": round(self.fused_score, 6),
            "observed_feedback_rate": round(self.observed_feedback_rate, 6),
            "propensity_score": round(self.propensity_score, 6),
            "ips_weight": round(self.ips_weight, 6),
            "weight_clipped": self.weight_clipped,
            "debiased_feedback": round(self.debiased_feedback, 6),
            "final_rank_score": round(self.final_rank_score, 6),
            "sample_shrinkage": round(self.sample_shrinkage, 6),
            "effective_blend_alpha": round(self.effective_blend_alpha, 6),
            "is_cold_start": self.is_cold_start,
            "cold_start_floor_applied": self.cold_start_floor_applied,
            "cellar_diversified": self.cellar_diversified,
        }


@dataclass(frozen=True)
class IpsDebiasReport:
    """Output envelope emitted by M5 IPS debiasing for cleared wine candidates."""

    query_id: str
    freeze_version: int
    policy_hash: str
    ranked_offers: tuple[DebiasedWineOffer, ...]
    overflow_lot_ids: tuple[str, ...]
    clipped_weight_count: int
    effective_sample_size: float
    mean_ips_weight: float
    estimator_mode: str
    cold_start_lot_ids: tuple[str, ...] = field(default_factory=tuple)
    floor_protected_lot_ids: tuple[str, ...] = field(default_factory=tuple)
    shrunken_lot_ids: tuple[str, ...] = field(default_factory=tuple)
    cellar_zone_counts: dict[str, int] = field(default_factory=dict)
    distinct_cellar_zone_count: int = 0
    diversified: bool = False
    all_ranked_offers: tuple[DebiasedWineOffer, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "freeze_version": self.freeze_version,
            "policy_hash": self.policy_hash,
            "recommended_count": len(self.ranked_offers),
            "overflow_count": len(self.overflow_lot_ids),
            "overflow_lot_ids": list(self.overflow_lot_ids),
            "clipped_weight_count": self.clipped_weight_count,
            "effective_sample_size": round(self.effective_sample_size, 4),
            "mean_ips_weight": round(self.mean_ips_weight, 6),
            "estimator_mode": self.estimator_mode,
            "cold_start_lot_ids": list(self.cold_start_lot_ids),
            "floor_protected_lot_ids": list(self.floor_protected_lot_ids),
            "shrunken_lot_ids": list(self.shrunken_lot_ids),
            "cellar_zone_counts": dict(self.cellar_zone_counts),
            "distinct_cellar_zone_count": self.distinct_cellar_zone_count,
            "diversified": self.diversified,
            "ranked_offers": [o.to_dict() for o in self.ranked_offers],
        }
