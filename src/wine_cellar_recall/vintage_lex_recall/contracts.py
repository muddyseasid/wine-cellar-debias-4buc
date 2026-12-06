"""Data contracts for M1 vintage and appellation BM25 lexical recall."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class BM25Params:
    """Tunable parameters for wine lexical BM25 scoring and LSE calibration."""

    k1: float = 1.35
    b: float = 0.72
    softmax_temperature: float = 1.0
    region_boost: float = 1.4
    vintage_exact_boost: float = 1.8
    estate_boost: float = 1.5
    score_scale_override: float = 1.0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "BM25Params":
        raw = data or {}
        temp = float(raw.get("softmax_temperature", 1.0))
        if temp <= 0.0:
            raise ValueError("softmax_temperature must be strictly positive")
        k1 = float(raw.get("k1", 1.35))
        b = float(raw.get("b", 0.72))
        if k1 < 0.0 or not (0.0 <= b <= 1.0):
            raise ValueError("BM25 parameters require k1 >= 0 and 0 <= b <= 1")
        return cls(
            k1=k1,
            b=b,
            softmax_temperature=temp,
            region_boost=float(raw.get("region_boost", 1.4)),
            vintage_exact_boost=float(raw.get("vintage_exact_boost", 1.8)),
            estate_boost=float(raw.get("estate_boost", 1.5)),
            score_scale_override=float(raw.get("score_scale_override", 1.0)),
        )


@dataclass(frozen=True)
class WineLexDocument:
    """Indexable wine lot document covering estate, appellation, vintage, and notes."""

    lot_id: str
    wine_name: str
    estate: str
    appellation: str
    region_group: str
    vintage: int
    varietals: tuple[str, ...]
    tasting_notes: str
    cellar_zone: str
    provenance_score: float = 0.5
    external_boost: float = 0.0

    @classmethod
    def from_catalog_item(cls, item: dict[str, Any]) -> "WineLexDocument":
        varietals_raw = item.get("varietals", ())
        if isinstance(varietals_raw, str):
            varietals = tuple(v.strip() for v in varietals_raw.split(",") if v.strip())
        else:
            varietals = tuple(str(v).strip() for v in varietals_raw if str(v).strip())
        return cls(
            lot_id=str(item["lot_id"]),
            wine_name=str(item.get("wine_name", "")),
            estate=str(item.get("estate", "")),
            appellation=str(item.get("appellation", "")),
            region_group=str(item.get("region_group", "")),
            vintage=int(item.get("vintage", 0) or 0),
            varietals=varietals,
            tasting_notes=str(item.get("tasting_notes", "")),
            cellar_zone=str(item.get("cellar_zone", "NEW_WORLD_E")),
            provenance_score=float(item.get("provenance_score", 0.5)),
            external_boost=float(item.get("external_boost", 0.0)),
        )


@dataclass(frozen=True)
class LexRecallQuery:
    """Sommelier lexical query with optional structured region and vintage constraints."""

    query_id: str
    query_text: str
    target_vintage: int | None = None
    region_filter: str | None = None
    top_k: int = 12
    score_multiplier: float = 1.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LexRecallQuery":
        target_v = data.get("target_vintage")
        return cls(
            query_id=str(data.get("query_id", "Q-LEX-ADHOC")),
            query_text=str(data.get("query_text", "")),
            target_vintage=int(target_v) if target_v is not None else None,
            region_filter=str(data["region_filter"]) if data.get("region_filter") else None,
            top_k=max(1, int(data.get("top_k", 12))),
            score_multiplier=float(data.get("score_multiplier", 1.0)),
        )


@dataclass(frozen=True)
class LexScoredHit:
    """Single BM25 lexical recall hit with numerically stabilized calibration."""

    lot_id: str
    wine_name: str
    vintage: int
    appellation: str
    cellar_zone: str
    raw_bm25_score: float
    softmax_prob: float
    calibrated_score: float
    matched_terms: tuple[str, ...] = field(default_factory=tuple)
    provenance_score: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "lot_id": self.lot_id,
            "wine_name": self.wine_name,
            "vintage": self.vintage,
            "appellation": self.appellation,
            "cellar_zone": self.cellar_zone,
            "raw_bm25_score": round(self.raw_bm25_score, 6),
            "softmax_prob": round(self.softmax_prob, 8),
            "calibrated_score": round(self.calibrated_score, 6),
            "matched_terms": list(self.matched_terms),
            "provenance_score": round(self.provenance_score, 4),
        }


@dataclass(frozen=True)
class LexRecallSummary:
    """Output envelope returned by M1 lexical recall service."""

    query_id: str
    query_tokens: tuple[str, ...]
    hits: tuple[LexScoredHit, ...]
    corpus_size: int
    max_raw_score: float
    min_raw_score: float
    log_partition_z: float
    overflow_guarded: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "query_tokens": list(self.query_tokens),
            "corpus_size": self.corpus_size,
            "hit_count": len(self.hits),
            "max_raw_score": round(self.max_raw_score, 6),
            "min_raw_score": round(self.min_raw_score, 6),
            "log_partition_z": round(self.log_partition_z, 6),
            "overflow_guarded": self.overflow_guarded,
            "hits": [h.to_dict() for h in self.hits],
        }
