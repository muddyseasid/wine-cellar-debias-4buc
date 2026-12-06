"""Scale-invariant RRF + quantile rank fusion and version-invalidated cache (TRAP-43, TRAP-50, TRAP-54)."""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any, Sequence

from wine_cellar_recall.cellar_score_fuser.contracts import (
    FusedWineCandidate,
    FusionCacheStats,
    FusionConfig,
    FusionResult,
)
from wine_cellar_recall.stock_freeze_sync.contracts import FreezeStateToken
from wine_cellar_recall.terroir_vec_recall.contracts import TerroirScoredHit
from wine_cellar_recall.vintage_lex_recall.contracts import LexScoredHit


def compute_rank_and_quantile(
    scored_items: Sequence[tuple[str, float]],
) -> tuple[dict[str, int], dict[str, float], int]:
    """Map raw channel scores to strict 1-based tie-aware ranks and empirical quantiles.

    Implements TRAP-43 scale invariance: because only relative ordering and tie groups
    enter rank and quantile computation, any strictly increasing affine rescale
    (e.g. score * 1000 + 500) yields identical ranks and empirical quantiles.
    """
    valid: list[tuple[str, float]] = []
    dropped = 0
    for lot_id, score in scored_items:
        if math.isfinite(score):
            valid.append((lot_id, float(score)))
        else:
            dropped += 1

    if not valid:
        return {}, {}, dropped

    valid.sort(key=lambda pair: (-pair[1], pair[0]))
    n_items = len(valid)
    ranks: dict[str, int] = {}
    quantiles: dict[str, float] = {}

    idx = 0
    while idx < n_items:
        end = idx + 1
        base_score = valid[idx][1]
        while end < n_items and abs(valid[end][1] - base_score) <= 1e-12:
            end += 1
        avg_rank_1based = (idx + 1 + end) / 2.0
        int_rank = idx + 1
        quantile = (n_items - avg_rank_1based + 1.0) / n_items
        for pos in range(idx, end):
            lot_id = valid[pos][0]
            ranks[lot_id] = int_rank
            quantiles[lot_id] = quantile
        idx = end

    return ranks, quantiles, dropped


def fuse_multichannel_candidates(
    query_id: str,
    lexical_hits: Sequence[LexScoredHit],
    terroir_hits: Sequence[TerroirScoredHit],
    freeze_token: FreezeStateToken,
    config: FusionConfig,
    top_k: int = 12,
) -> FusionResult:
    """Fuse lexical, terroir, and provenance channels with TRAP-43 & TRAP-50 guards."""
    lex_ranks, lex_quantiles, dropped_lex = compute_rank_and_quantile(
        [(h.lot_id, h.raw_bm25_score) for h in lexical_hits]
    )
    vec_ranks, vec_quantiles, dropped_vec = compute_rank_and_quantile(
        [(h.lot_id, h.scaled_similarity) for h in terroir_hits]
    )
    total_dropped = dropped_lex + dropped_vec

    meta_by_lot: dict[str, tuple[str, str, str, float]] = {}
    for hit in lexical_hits:
        if hit.lot_id in lex_ranks:
            meta_by_lot[hit.lot_id] = (
                hit.wine_name,
                hit.appellation,
                hit.cellar_zone,
                hit.provenance_score if math.isfinite(hit.provenance_score) else 0.5,
            )
    for hit in terroir_hits:
        if hit.lot_id in vec_ranks and hit.lot_id not in meta_by_lot:
            meta_by_lot[hit.lot_id] = (
                hit.wine_name,
                hit.appellation,
                hit.cellar_zone,
                hit.provenance_score if math.isfinite(hit.provenance_score) else 0.5,
            )

    # TRAP-50: Empty recall channels must return a structured empty pool cleanly.
    if not meta_by_lot:
        return FusionResult(
            query_id=query_id,
            freeze_version=freeze_token.version,
            policy_hash=freeze_token.policy_hash,
            candidates=(),
            active_channels=(),
            effective_weights={},
            fallback_mode="EMPTY_ALL_CHANNELS",
            cache_hit=False,
            dropped_nonfinite_hits=total_dropped,
        )

    prov_ranks, prov_quantiles, _ = compute_rank_and_quantile(
        [(lot_id, info[3]) for lot_id, info in meta_by_lot.items()]
    )

    raw_weights: dict[str, float] = {}
    if lex_ranks:
        raw_weights["lexical"] = config.lexical_weight
    if vec_ranks:
        raw_weights["terroir"] = config.terroir_weight
    if prov_ranks and config.provenance_weight > 0.0:
        raw_weights["provenance"] = config.provenance_weight

    weight_sum = sum(raw_weights.values())
    if weight_sum <= 0.0:
        equal_w = 1.0 / len(raw_weights)
        effective_weights = {ch: equal_w for ch in raw_weights}
    else:
        effective_weights = {ch: val / weight_sum for ch, val in raw_weights.items()}

    if lex_ranks and vec_ranks:
        fallback_mode = "FULL_MULTICHANNEL"
    else:
        fallback_mode = "PARTIAL_CHANNEL_FALLBACK"

    rrf_k = float(config.rrf_k)
    max_rrf_unit = 1.0 / (rrf_k + 1.0)
    fused_rows: list[FusedWineCandidate] = []

    for lot_id, (wine_name, appellation, cellar_zone, _) in meta_by_lot.items():
        sources: list[str] = []
        rrf_total = 0.0
        quant_total = 0.0

        l_rank = lex_ranks.get(lot_id)
        l_quant = lex_quantiles.get(lot_id, 0.0)
        if l_rank is not None and "lexical" in effective_weights:
            sources.append("lexical")
            rrf_norm = (1.0 / (rrf_k + l_rank)) / max_rrf_unit
            rrf_total += effective_weights["lexical"] * rrf_norm
            quant_total += effective_weights["lexical"] * l_quant

        v_rank = vec_ranks.get(lot_id)
        v_quant = vec_quantiles.get(lot_id, 0.0)
        if v_rank is not None and "terroir" in effective_weights:
            sources.append("terroir")
            rrf_norm = (1.0 / (rrf_k + v_rank)) / max_rrf_unit
            rrf_total += effective_weights["terroir"] * rrf_norm
            quant_total += effective_weights["terroir"] * v_quant

        p_rank = prov_ranks.get(lot_id)
        p_quant = prov_quantiles.get(lot_id, 0.0)
        if p_rank is not None and "provenance" in effective_weights:
            sources.append("provenance")
            rrf_norm = (1.0 / (rrf_k + p_rank)) / max_rrf_unit
            rrf_total += effective_weights["provenance"] * rrf_norm
            quant_total += effective_weights["provenance"] * p_quant

        fused_score = config.rrf_blend * rrf_total + config.quantile_blend * quant_total
        fused_rows.append(
            FusedWineCandidate(
                lot_id=lot_id,
                wine_name=wine_name,
                appellation=appellation,
                cellar_zone=cellar_zone,
                fused_score=fused_score,
                lexical_rank=l_rank,
                terroir_rank=v_rank,
                lexical_quantile=l_quant,
                terroir_quantile=v_quant,
                provenance_quantile=p_quant,
                source_channels=tuple(sources),
            )
        )

    fused_rows.sort(key=lambda item: (-item.fused_score, item.lot_id))
    return FusionResult(
        query_id=query_id,
        freeze_version=freeze_token.version,
        policy_hash=freeze_token.policy_hash,
        candidates=tuple(fused_rows[: max(1, top_k)]),
        active_channels=tuple(effective_weights.keys()),
        effective_weights=effective_weights,
        fallback_mode=fallback_mode,
        cache_hit=False,
        dropped_nonfinite_hits=total_dropped,
    )


def naive_raw_linear_fusion(
    lexical_hits: Sequence[LexScoredHit],
    terroir_hits: Sequence[TerroirScoredHit],
    lexical_weight: float = 0.5,
    terroir_weight: float = 0.5,
) -> list[tuple[str, float]]:
    """Unnormalized linear score combiner retained strictly as anti-naive reference."""
    totals: dict[str, float] = {}
    for hit in lexical_hits:
        totals[hit.lot_id] = totals.get(hit.lot_id, 0.0) + lexical_weight * hit.raw_bm25_score
    for hit in terroir_hits:
        totals[hit.lot_id] = totals.get(hit.lot_id, 0.0) + terroir_weight * hit.scaled_similarity
    return sorted(totals.items(), key=lambda pair: (-pair[1], pair[0]))


class VersionedFusionCache:
    """Bounded LRU cache that invalidates automatically on freeze token drift (TRAP-54)."""

    def __init__(self, capacity: int = 128) -> None:
        self.capacity = max(1, capacity)
        self._store: OrderedDict[tuple[str, int, str], FusionResult] = OrderedDict()
        self._active_token: tuple[int, str] | None = None
        self._hits = 0
        self._misses = 0
        self._invalidations = 0

    def sync_token(self, token: FreezeStateToken) -> bool:
        """Evict all cached entries if freeze version or canonical policy hash changed."""
        current = (token.version, token.policy_hash)
        if self._active_token is not None and self._active_token != current:
            if self._store:
                self._store.clear()
                self._invalidations += 1
            self._active_token = current
            return True
        self._active_token = current
        return False

    def get(self, query_signature: str, token: FreezeStateToken) -> FusionResult | None:
        self.sync_token(token)
        key = (query_signature, token.version, token.policy_hash)
        cached = self._store.get(key)
        if cached is None:
            self._misses += 1
            return None
        self._store.move_to_end(key)
        self._hits += 1
        return FusionResult(
            query_id=cached.query_id,
            freeze_version=cached.freeze_version,
            policy_hash=cached.policy_hash,
            candidates=cached.candidates,
            active_channels=cached.active_channels,
            effective_weights=dict(cached.effective_weights),
            fallback_mode=cached.fallback_mode,
            cache_hit=True,
            dropped_nonfinite_hits=cached.dropped_nonfinite_hits,
        )

    def put(self, query_signature: str, token: FreezeStateToken, result: FusionResult) -> None:
        self.sync_token(token)
        key = (query_signature, token.version, token.policy_hash)
        self._store[key] = result
        self._store.move_to_end(key)
        while len(self._store) > self.capacity:
            self._store.popitem(last=False)

    def stats(self) -> FusionCacheStats:
        ver, phash = self._active_token or (0, "")
        return FusionCacheStats(
            hits=self._hits,
            misses=self._misses,
            invalidations=self._invalidations,
            entries=len(self._store),
            last_version=ver,
            last_policy_hash=phash,
        )
