"""Public service facade for M5 IPS/SNIPS vintage position debiasing."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from wine_cellar_recall.ips_vintage_debias.contracts import (
    ExposureLogRecord,
    IpsDebiasConfig,
    IpsDebiasReport,
)
from wine_cellar_recall.ips_vintage_debias.propensity_adjuster import (
    compute_clipped_weight,
    examination_propensity,
    rerank_with_ips_debias,
)
from wine_cellar_recall.thermal_ship_guard.contracts import ThermalGuardReport


class IpsVintageDebiasService:
    """Applies clipped inverse propensity weighting to thermally eligible wine candidates."""

    def __init__(self, config: IpsDebiasConfig | None = None) -> None:
        self.config = config or IpsDebiasConfig()

    @classmethod
    def from_policy(cls, policy: dict[str, Any] | None = None) -> "IpsVintageDebiasService":
        section = (policy or {}).get("ips_debias")
        return cls(config=IpsDebiasConfig.from_dict(section))

    @staticmethod
    def build_exposure_map(catalog_items: Sequence[dict[str, Any]]) -> dict[str, ExposureLogRecord]:
        """Extract per-lot historical display rank and click/order logs from catalog records."""
        result: dict[str, ExposureLogRecord] = {}
        for item in catalog_items:
            rec = ExposureLogRecord.from_catalog_item(item)
            result[rec.lot_id] = rec
        return result

    def rerank(
        self,
        guard_report: ThermalGuardReport,
        exposure_by_lot: Mapping[str, ExposureLogRecord],
        top_k: int = 8,
    ) -> IpsDebiasReport:
        """Debias eligible candidates while preserving overflow tracking for audit conservation."""
        return rerank_with_ips_debias(
            guard_report=guard_report,
            exposure_by_lot=exposure_by_lot,
            config=self.config,
            top_k=top_k,
        )

    def propensity_schedule(self, max_rank: int = 10) -> list[dict[str, Any]]:
        """Inspect bounded propensity and clipped IPS weight across ranks 1..max_rank."""
        rows: list[dict[str, Any]] = []
        for rank in range(1, max(1, max_rank) + 1):
            prop = examination_propensity(
                avg_display_rank=float(rank),
                decay_eta=self.config.decay_eta,
                min_propensity=self.config.min_propensity,
            )
            weight, clipped = compute_clipped_weight(prop, self.config.max_weight_cap)
            rows.append(
                {
                    "rank": rank,
                    "propensity": round(prop, 6),
                    "ips_weight": round(weight, 6),
                    "clipped": clipped,
                }
            )
        return rows
