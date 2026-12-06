"""Data contracts for M2 terroir and aroma vector retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

DEFAULT_AROMA_DIMENSIONS: tuple[str, ...] = (
    "acidity",
    "tannin",
    "oak",
    "minerality",
    "red_fruit",
    "dark_fruit",
    "citrus",
    "floral",
    "spice",
    "salinity",
    "aging_potential",
    "body",
)


@dataclass(frozen=True)
class WelfordAxisStats:
    """Single-pass Welford mean/variance statistics for one aroma axis."""

    axis_name: str
    sample_count: int
    mean: float
    variance: float
    std: float
    zero_variance_guarded: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "axis_name": self.axis_name,
            "sample_count": self.sample_count,
            "mean": round(self.mean, 6),
            "variance": round(self.variance, 8),
            "std": round(self.std, 6),
            "zero_variance_guarded": self.zero_variance_guarded,
        }


@dataclass(frozen=True)
class AromaVectorProfile:
    """Raw aroma and structural vector for a wine cellar lot."""

    lot_id: str
    wine_name: str
    appellation: str
    cellar_zone: str
    features: dict[str, float]
    provenance_score: float = 0.5

    @classmethod
    def from_catalog_item(cls, item: dict[str, Any]) -> "AromaVectorProfile":
        raw_vec = item.get("aroma_vector") or {}
        features: dict[str, float] = {}
        if isinstance(raw_vec, dict):
            for key, value in raw_vec.items():
                try:
                    features[str(key)] = float(value)
                except (TypeError, ValueError):
                    features[str(key)] = float("nan")
        return cls(
            lot_id=str(item["lot_id"]),
            wine_name=str(item.get("wine_name", "")),
            appellation=str(item.get("appellation", "")),
            cellar_zone=str(item.get("cellar_zone", "NEW_WORLD_E")),
            features=features,
            provenance_score=float(item.get("provenance_score", 0.5)),
        )


@dataclass(frozen=True)
class TerroirQuery:
    """Target aroma preference vector and retrieval parameters."""

    query_id: str
    target_vector: dict[str, float]
    query_text: str = ""
    top_k: int = 12
    min_cosine: float = -1.0
    score_multiplier: float = 1.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TerroirQuery":
        raw_vec = data.get("target_vector") or data.get("aroma_vector") or {}
        parsed: dict[str, float] = {}
        if isinstance(raw_vec, dict):
            for key, val in raw_vec.items():
                try:
                    parsed[str(key)] = float(val)
                except (TypeError, ValueError):
                    parsed[str(key)] = float("nan")
        return cls(
            query_id=str(data.get("query_id", "Q-VEC-ADHOC")),
            target_vector=parsed,
            query_text=str(data.get("query_text", "")),
            top_k=max(1, int(data.get("top_k", 12))),
            min_cosine=float(data.get("min_cosine", -1.0)),
            score_multiplier=float(data.get("score_multiplier", 1.0)),
        )


@dataclass(frozen=True)
class TerroirScoredHit:
    """Single terroir vector retrieval hit."""

    lot_id: str
    wine_name: str
    appellation: str
    cellar_zone: str
    cosine_similarity: float
    scaled_similarity: float
    dominant_axes: tuple[str, ...] = field(default_factory=tuple)
    provenance_score: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "lot_id": self.lot_id,
            "wine_name": self.wine_name,
            "appellation": self.appellation,
            "cellar_zone": self.cellar_zone,
            "cosine_similarity": round(self.cosine_similarity, 6),
            "scaled_similarity": round(self.scaled_similarity, 6),
            "dominant_axes": list(self.dominant_axes),
            "provenance_score": round(self.provenance_score, 4),
        }


@dataclass(frozen=True)
class TerroirRecallSummary:
    """Output envelope returned by M2 terroir vector retrieval."""

    query_id: str
    dimensions: tuple[str, ...]
    hits: tuple[TerroirScoredHit, ...]
    axis_stats: tuple[WelfordAxisStats, ...]
    zero_variance_axes: tuple[str, ...]
    sanitized_nonfinite_count: int
    query_zero_norm: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "dimensions": list(self.dimensions),
            "hit_count": len(self.hits),
            "zero_variance_axes": list(self.zero_variance_axes),
            "sanitized_nonfinite_count": self.sanitized_nonfinite_count,
            "query_zero_norm": self.query_zero_norm,
            "axis_stats": [st.to_dict() for st in self.axis_stats],
            "hits": [h.to_dict() for h in self.hits],
        }
