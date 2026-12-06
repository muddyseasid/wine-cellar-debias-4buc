"""Data contracts for M3 multi-channel RRF and empirical quantile fusion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class FusionConfig:
    """Configuration for heterogeneous score fusion and version-bound caching."""

    rrf_k: int = 40
    rrf_blend: float = 0.55
    quantile_blend: float = 0.45
    lexical_weight: float = 0.48
    terroir_weight: float = 0.37
    provenance_weight: float = 0.15
    cache_capacity: int = 128

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "FusionConfig":
        raw = data or {}
        weights = raw.get("channel_weights") or {}
        rrf_b = float(raw.get("rrf_blend", 0.55))
        q_b = float(raw.get("quantile_blend", 0.45))
        total_b = rrf_b + q_b
        if total_b <= 0.0:
            raise ValueError("rrf_blend + quantile_blend must be positive")
        return cls(
            rrf_k=max(1, int(raw.get("rrf_k", 40))),
            rrf_blend=rrf_b / total_b,
            quantile_blend=q_b / total_b,
            lexical_weight=max(0.0, float(weights.get("lexical", 0.48))),
            terroir_weight=max(0.0, float(weights.get("terroir", 0.37))),
            provenance_weight=max(0.0, float(weights.get("provenance", 0.15))),
            cache_capacity=max(1, int(raw.get("cache_capacity", 128))),
        )


@dataclass(frozen=True)
class FusedWineCandidate:
    """Calibrated multi-channel wine candidate emitted by M3."""

    lot_id: str
    wine_name: str
    appellation: str
    cellar_zone: str
    fused_score: float
    lexical_rank: int | None
    terroir_rank: int | None
    lexical_quantile: float
    terroir_quantile: float
    provenance_quantile: float
    source_channels: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "lot_id": self.lot_id,
            "wine_name": self.wine_name,
            "appellation": self.appellation,
            "cellar_zone": self.cellar_zone,
            "fused_score": round(self.fused_score, 6),
            "lexical_rank": self.lexical_rank,
            "terroir_rank": self.terroir_rank,
            "lexical_quantile": round(self.lexical_quantile, 6),
            "terroir_quantile": round(self.terroir_quantile, 6),
            "provenance_quantile": round(self.provenance_quantile, 6),
            "source_channels": list(self.source_channels),
        }


@dataclass(frozen=True)
class FusionCacheStats:
    """Observability metrics for freeze-version-bound fusion cache."""

    hits: int
    misses: int
    invalidations: int
    entries: int
    last_version: int
    last_policy_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "invalidations": self.invalidations,
            "entries": self.entries,
            "last_version": self.last_version,
            "last_policy_hash": self.last_policy_hash,
        }


@dataclass(frozen=True)
class FusionResult:
    """Fused candidate pool bound to a specific freeze version and policy hash."""

    query_id: str
    freeze_version: int
    policy_hash: str
    candidates: tuple[FusedWineCandidate, ...]
    active_channels: tuple[str, ...]
    effective_weights: dict[str, float]
    fallback_mode: str
    cache_hit: bool
    dropped_nonfinite_hits: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "freeze_version": self.freeze_version,
            "policy_hash": self.policy_hash,
            "candidate_count": len(self.candidates),
            "active_channels": list(self.active_channels),
            "effective_weights": {k: round(v, 4) for k, v in self.effective_weights.items()},
            "fallback_mode": self.fallback_mode,
            "cache_hit": self.cache_hit,
            "dropped_nonfinite_hits": self.dropped_nonfinite_hits,
            "candidates": [c.to_dict() for c in self.candidates],
        }
