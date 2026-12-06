"""M3: Multi-channel heterogeneous score fusion with scale invariance and cache invalidation."""

from wine_cellar_recall.cellar_score_fuser.contracts import (
    FusedWineCandidate,
    FusionCacheStats,
    FusionConfig,
    FusionResult,
)
from wine_cellar_recall.cellar_score_fuser.service import CellarScoreFuserService

__all__ = [
    "CellarScoreFuserService",
    "FusedWineCandidate",
    "FusionCacheStats",
    "FusionConfig",
    "FusionResult",
]
