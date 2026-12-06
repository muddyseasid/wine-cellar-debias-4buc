"""Welford online standardization and zero-variance guarded cosine index (TRAP-32)."""

from __future__ import annotations

import math
from typing import Sequence

from wine_cellar_recall.terroir_vec_recall.contracts import (
    AromaVectorProfile,
    DEFAULT_AROMA_DIMENSIONS,
    WelfordAxisStats,
)


class WelfordAxisAccumulator:
    """Numerically stable single-pass Welford mean and variance tracker (TRAP-32)."""

    def __init__(self, axis_name: str, variance_floor: float = 1e-12) -> None:
        self.axis_name = axis_name
        self.variance_floor = max(float(variance_floor), 1e-15)
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.nonfinite_skipped = 0

    def update(self, value: float) -> None:
        """Incorporate one observation using Welford's recurrence."""
        if not math.isfinite(value):
            self.nonfinite_skipped += 1
            return
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2

    def finalize(self) -> WelfordAxisStats:
        """Produce population variance and std with zero-variance guard."""
        if self.count <= 1:
            return WelfordAxisStats(
                axis_name=self.axis_name,
                sample_count=self.count,
                mean=self.mean,
                variance=0.0,
                std=0.0,
                zero_variance_guarded=True,
            )
        variance = max(0.0, self.m2 / self.count)
        if variance <= self.variance_floor:
            return WelfordAxisStats(
                axis_name=self.axis_name,
                sample_count=self.count,
                mean=self.mean,
                variance=variance,
                std=0.0,
                zero_variance_guarded=True,
            )
        return WelfordAxisStats(
            axis_name=self.axis_name,
            sample_count=self.count,
            mean=self.mean,
            variance=variance,
            std=math.sqrt(variance),
            zero_variance_guarded=False,
        )


def safe_cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity in [-1, 1], returning 0.0 for zero-norm vectors."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = 0.0
    norm_a_sq = 0.0
    norm_b_sq = 0.0
    for a, b in zip(vec_a, vec_b):
        fa = a if math.isfinite(a) else 0.0
        fb = b if math.isfinite(b) else 0.0
        dot += fa * fb
        norm_a_sq += fa * fa
        norm_b_sq += fb * fb
    if norm_a_sq <= 1e-18 or norm_b_sq <= 1e-18:
        return 0.0
    denom = math.sqrt(norm_a_sq) * math.sqrt(norm_b_sq)
    if denom <= 1e-18 or not math.isfinite(denom):
        return 0.0
    cosine = dot / denom
    return max(-1.0, min(1.0, cosine))


class TerroirAromaIndex:
    """Standardized wine aroma vector index with Welford z-score normalization."""

    def __init__(
        self,
        profiles: Sequence[AromaVectorProfile],
        dimensions: Sequence[str] = DEFAULT_AROMA_DIMENSIONS,
        variance_floor: float = 1e-12,
    ) -> None:
        self.dimensions: tuple[str, ...] = tuple(dimensions)
        self.variance_floor = float(variance_floor)
        self._profiles: list[AromaVectorProfile] = list(profiles)
        self._stats: list[WelfordAxisStats] = []
        self._standardized_rows: list[tuple[float, ...]] = []
        self._sanitized_nonfinite_count: int = 0
        self._fit_and_transform()

    @property
    def axis_stats(self) -> tuple[WelfordAxisStats, ...]:
        return tuple(self._stats)

    @property
    def zero_variance_axes(self) -> tuple[str, ...]:
        return tuple(st.axis_name for st in self._stats if st.zero_variance_guarded)

    @property
    def sanitized_nonfinite_count(self) -> int:
        return self._sanitized_nonfinite_count

    def _fit_and_transform(self) -> None:
        accumulators = [
            WelfordAxisAccumulator(axis_name=dim, variance_floor=self.variance_floor)
            for dim in self.dimensions
        ]
        for profile in self._profiles:
            for idx, dim in enumerate(self.dimensions):
                raw_val = profile.features.get(dim, 0.0)
                accumulators[idx].update(raw_val)

        self._stats = [acc.finalize() for acc in accumulators]
        self._sanitized_nonfinite_count = sum(acc.nonfinite_skipped for acc in accumulators)

        self._standardized_rows = [
            self.standardize_feature_map(profile.features) for profile in self._profiles
        ]

    def standardize_feature_map(self, features: dict[str, float]) -> tuple[float, ...]:
        """Apply fitted Welford z-score transform with zero-variance guard (TRAP-32)."""
        output: list[float] = []
        for dim, stat in zip(self.dimensions, self._stats):
            raw = features.get(dim, stat.mean)
            if not math.isfinite(raw):
                output.append(0.0)
                continue
            if stat.zero_variance_guarded or stat.std <= 0.0:
                output.append(0.0)
            else:
                output.append((raw - stat.mean) / stat.std)
        return tuple(output)

    def search(
        self,
        query_features: dict[str, float],
        top_k: int = 12,
        min_cosine: float = -1.0,
        score_multiplier: float = 1.0,
    ) -> tuple[list[tuple[AromaVectorProfile, float, float, tuple[str, ...]]], bool]:
        """Rank cellar lots by standardized cosine similarity to query aroma vector."""
        if not self._profiles:
            return [], True

        q_vec = self.standardize_feature_map(query_features)
        q_norm_sq = sum(v * v for v in q_vec)
        query_zero_norm = q_norm_sq <= 1e-18

        mult = score_multiplier if math.isfinite(score_multiplier) else 1.0
        results: list[tuple[AromaVectorProfile, float, float, tuple[str, ...]]] = []

        for profile, doc_vec in zip(self._profiles, self._standardized_rows):
            cos_sim = safe_cosine_similarity(q_vec, doc_vec)
            if cos_sim < min_cosine:
                continue
            axis_contribs = [
                (abs(q_val * d_val), dim)
                for dim, q_val, d_val in zip(self.dimensions, q_vec, doc_vec)
                if q_val * d_val > 0.0
            ]
            axis_contribs.sort(key=lambda item: (-item[0], item[1]))
            dominant = tuple(dim for _, dim in axis_contribs[:3])
            scaled = cos_sim * mult
            results.append((profile, cos_sim, scaled, dominant))

        results.sort(key=lambda item: (-item[1], item[0].lot_id))
        return results[: max(1, top_k)], query_zero_norm
