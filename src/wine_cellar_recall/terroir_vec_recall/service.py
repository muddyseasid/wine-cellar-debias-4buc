"""Public service facade for M2 terroir and aroma vector retrieval."""

from __future__ import annotations

from typing import Any, Sequence

from wine_cellar_recall.terroir_vec_recall.aroma_index import TerroirAromaIndex
from wine_cellar_recall.terroir_vec_recall.contracts import (
    AromaVectorProfile,
    DEFAULT_AROMA_DIMENSIONS,
    TerroirQuery,
    TerroirRecallSummary,
    TerroirScoredHit,
)

AROMA_HINT_WEIGHTS: dict[str, dict[str, float]] = {
    "矿物": {"minerality": 0.92, "acidity": 0.85, "salinity": 0.78},
    "高酸": {"acidity": 0.95, "citrus": 0.72, "body": 0.45},
    "单宁": {"tannin": 0.92, "dark_fruit": 0.80, "aging_potential": 0.88, "body": 0.85},
    "黑果": {"dark_fruit": 0.95, "spice": 0.70, "tannin": 0.82},
    "红果": {"red_fruit": 0.94, "floral": 0.76, "acidity": 0.78},
    "花香": {"floral": 0.92, "red_fruit": 0.78, "acidity": 0.74},
    "橡木": {"oak": 0.90, "spice": 0.76, "body": 0.82},
    "柑橘": {"citrus": 0.94, "acidity": 0.88, "minerality": 0.80},
    "咸鲜": {"salinity": 0.90, "minerality": 0.86, "acidity": 0.82},
    "陈年": {"aging_potential": 0.95, "tannin": 0.82, "oak": 0.75},
    "mineral": {"minerality": 0.92, "salinity": 0.75, "acidity": 0.82},
    "tannin": {"tannin": 0.90, "dark_fruit": 0.80, "body": 0.85},
    "citrus": {"citrus": 0.92, "acidity": 0.88},
    "floral": {"floral": 0.90, "red_fruit": 0.75},
}


def infer_aroma_vector_from_text(
    query_text: str,
    dimensions: Sequence[str],
) -> dict[str, float]:
    """Derive a deterministic aroma query vector from Chinese/English flavor hints."""
    lowered = query_text.lower()
    accum: dict[str, list[float]] = {dim: [] for dim in dimensions}
    for keyword, mapping in AROMA_HINT_WEIGHTS.items():
        if keyword in query_text or keyword in lowered:
            for dim, score in mapping.items():
                if dim in accum:
                    accum[dim].append(score)

    inferred: dict[str, float] = {}
    for dim in dimensions:
        vals = accum[dim]
        inferred[dim] = (sum(vals) / len(vals)) if vals else 0.5
    return inferred


class TerroirVecRecallService:
    """Service orchestrating Welford standardization and cosine recall over wine aromas."""

    def __init__(
        self,
        profiles: Sequence[AromaVectorProfile],
        dimensions: Sequence[str] = DEFAULT_AROMA_DIMENSIONS,
        variance_floor: float = 1e-12,
    ) -> None:
        self._index = TerroirAromaIndex(
            profiles=profiles,
            dimensions=dimensions,
            variance_floor=variance_floor,
        )

    @classmethod
    def from_catalog(
        cls,
        catalog_items: Sequence[dict[str, Any]],
        policy_section: dict[str, Any] | None = None,
    ) -> "TerroirVecRecallService":
        section = policy_section or {}
        dims = tuple(section.get("dimensions") or DEFAULT_AROMA_DIMENSIONS)
        v_floor = float(section.get("variance_floor", 1e-12))
        profiles = [AromaVectorProfile.from_catalog_item(item) for item in catalog_items]
        return cls(profiles=profiles, dimensions=dims, variance_floor=v_floor)

    def recall(self, query: TerroirQuery) -> TerroirRecallSummary:
        """Run standardized cosine similarity search with zero-variance protection."""
        effective_vec = (
            dict(query.target_vector)
            if query.target_vector
            else infer_aroma_vector_from_text(query.query_text, self._index.dimensions)
        )
        ranked, query_zero_norm = self._index.search(
            query_features=effective_vec,
            top_k=query.top_k,
            min_cosine=query.min_cosine,
            score_multiplier=query.score_multiplier,
        )
        hits = tuple(
            TerroirScoredHit(
                lot_id=profile.lot_id,
                wine_name=profile.wine_name,
                appellation=profile.appellation,
                cellar_zone=profile.cellar_zone,
                cosine_similarity=cos_sim,
                scaled_similarity=scaled_sim,
                dominant_axes=dominant,
                provenance_score=profile.provenance_score,
            )
            for profile, cos_sim, scaled_sim, dominant in ranked
        )
        return TerroirRecallSummary(
            query_id=query.query_id,
            dimensions=self._index.dimensions,
            hits=hits,
            axis_stats=self._index.axis_stats,
            zero_variance_axes=self._index.zero_variance_axes,
            sanitized_nonfinite_count=self._index.sanitized_nonfinite_count,
            query_zero_norm=query_zero_norm,
        )

    def axis_diagnostics(self) -> list[dict[str, Any]]:
        """Expose fitted Welford mean/variance diagnostics per aroma dimension."""
        return [st.to_dict() for st in self._index.axis_stats]
