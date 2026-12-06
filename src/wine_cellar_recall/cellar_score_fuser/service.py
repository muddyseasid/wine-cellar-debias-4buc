"""Public service facade for M3 multi-channel score fusion and versioned caching."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

from wine_cellar_recall.cellar_score_fuser.contracts import (
    FusionCacheStats,
    FusionConfig,
    FusionResult,
)
from wine_cellar_recall.cellar_score_fuser.rank_calibrator import (
    VersionedFusionCache,
    fuse_multichannel_candidates,
    naive_raw_linear_fusion,
)
from wine_cellar_recall.stock_freeze_sync.contracts import FreezeStateToken
from wine_cellar_recall.terroir_vec_recall.contracts import TerroirScoredHit
from wine_cellar_recall.vintage_lex_recall.contracts import LexScoredHit


def build_fusion_signature(
    query_id: str,
    lexical_hits: Sequence[LexScoredHit],
    terroir_hits: Sequence[TerroirScoredHit],
    top_k: int,
) -> str:
    """Create a deterministic cache key signature over query and channel inputs."""
    payload = {
        "query_id": query_id,
        "top_k": top_k,
        "lex": [(h.lot_id, round(h.raw_bm25_score, 8) if h.raw_bm25_score == h.raw_bm25_score else "nan") for h in lexical_hits],
        "vec": [(h.lot_id, round(h.scaled_similarity, 8) if h.scaled_similarity == h.scaled_similarity else "nan") for h in terroir_hits],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


class CellarScoreFuserService:
    """Fuses M1 lexical & M2 terroir hits while tracking M6 freeze version invalidation."""

    def __init__(self, config: FusionConfig | None = None) -> None:
        self.config = config or FusionConfig()
        self._cache = VersionedFusionCache(capacity=self.config.cache_capacity)

    @classmethod
    def from_policy(cls, policy: dict[str, Any] | None = None) -> "CellarScoreFuserService":
        section = (policy or {}).get("fusion")
        return cls(config=FusionConfig.from_dict(section))

    def fuse(
        self,
        query_id: str,
        lexical_hits: Sequence[LexScoredHit],
        terroir_hits: Sequence[TerroirScoredHit],
        freeze_token: FreezeStateToken,
        top_k: int = 12,
        use_cache: bool = True,
    ) -> FusionResult:
        """Fuse channels with scale-invariant RRF+quantile scoring and TRAP-54 cache validation."""
        sig = build_fusion_signature(query_id, lexical_hits, terroir_hits, top_k)
        if use_cache:
            cached = self._cache.get(sig, freeze_token)
            if cached is not None:
                return cached

        result = fuse_multichannel_candidates(
            query_id=query_id,
            lexical_hits=lexical_hits,
            terroir_hits=terroir_hits,
            freeze_token=freeze_token,
            config=self.config,
            top_k=top_k,
        )
        if use_cache:
            self._cache.put(sig, freeze_token, result)
        return result

    def cache_stats(self) -> FusionCacheStats:
        """Return cache hit/miss/invalidation counters bound to freeze tokens."""
        return self._cache.stats()

    def compare_with_naive_linear(
        self,
        lexical_hits: Sequence[LexScoredHit],
        terroir_hits: Sequence[TerroirScoredHit],
    ) -> list[tuple[str, float]]:
        """Expose unnormalized linear combiner for scale-drift diagnostic comparison."""
        return naive_raw_linear_fusion(
            lexical_hits=lexical_hits,
            terroir_hits=terroir_hits,
            lexical_weight=self.config.lexical_weight,
            terroir_weight=self.config.terroir_weight,
        )
