"""Public service facade for M4 cold-chain thermal embargo guard."""

from __future__ import annotations

from typing import Any, Sequence

from wine_cellar_recall.cellar_score_fuser.contracts import FusedWineCandidate, FusionResult
from wine_cellar_recall.stock_freeze_sync.contracts import FreezeManifestSnapshot
from wine_cellar_recall.stock_freeze_sync.service import StockFreezeSyncService
from wine_cellar_recall.thermal_ship_guard.contracts import (
    RouteThermalTelemetry,
    ThermalGuardPolicy,
    ThermalGuardReport,
)
from wine_cellar_recall.thermal_ship_guard.embargo_arbiter import evaluate_thermal_guard


class ThermalShipGuardService:
    """Enforces live SQLite WAL thermal freeze manifests against fused wine recall pools."""

    def __init__(
        self,
        freeze_sync: StockFreezeSyncService,
        policy: ThermalGuardPolicy | None = None,
    ) -> None:
        self._freeze_sync = freeze_sync
        self.policy = policy or ThermalGuardPolicy()

    @classmethod
    def from_policy(
        cls,
        freeze_sync: StockFreezeSyncService,
        policy_dict: dict[str, Any] | None = None,
    ) -> "ThermalShipGuardService":
        section = (policy_dict or {}).get("thermal_guard")
        return cls(
            freeze_sync=freeze_sync,
            policy=ThermalGuardPolicy.from_dict(section),
        )

    def evaluate_fusion_result(
        self,
        fusion_result: FusionResult,
        telemetry: RouteThermalTelemetry,
        lot_categories: dict[str, str] | None = None,
    ) -> ThermalGuardReport:
        """Load the latest WAL manifest and guard every fused wine candidate."""
        manifest = self._freeze_sync.current_snapshot()
        return evaluate_thermal_guard(
            query_id=fusion_result.query_id,
            candidates=fusion_result.candidates,
            telemetry=telemetry,
            manifest=manifest,
            policy=self.policy,
            lot_categories=lot_categories,
        )

    def evaluate_with_snapshot(
        self,
        query_id: str,
        candidates: Sequence[FusedWineCandidate],
        telemetry: RouteThermalTelemetry,
        manifest: FreezeManifestSnapshot,
        lot_categories: dict[str, str] | None = None,
    ) -> ThermalGuardReport:
        """Evaluate candidates against an explicit committed freeze snapshot."""
        return evaluate_thermal_guard(
            query_id=query_id,
            candidates=candidates,
            telemetry=telemetry,
            manifest=manifest,
            policy=self.policy,
            lot_categories=lot_categories,
        )
