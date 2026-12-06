"""Conservation invariant verifier, SQLite WAL audit ledger, and atomic JSON exporter."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from wine_cellar_recall.cellar_score_fuser.contracts import FusionResult
from wine_cellar_recall.core.cellar_wal_db import (
    CellarWalStore,
    utc_now_iso,
    write_atomic_json,
)
from wine_cellar_recall.ips_vintage_debias.contracts import IpsDebiasReport
from wine_cellar_recall.sommelier_eval_log.contracts import (
    AuditLedgerSummary,
    ConservationAuditCheck,
    SommelierAuditRecord,
)
from wine_cellar_recall.thermal_ship_guard.contracts import ThermalGuardReport


def verify_lot_conservation(
    fusion_result: FusionResult,
    guard_report: ThermalGuardReport,
    debias_report: IpsDebiasReport,
) -> ConservationAuditCheck:
    """Verify exact set and count conservation across M3 fusion, M4 guard, and M5 debias."""
    recalled_ids = {c.lot_id for c in fusion_result.candidates}
    recommended_ids = {o.lot_id for o in debias_report.ranked_offers}
    overflow_ids = set(debias_report.overflow_lot_ids)
    embargoed_ids = {s.lot_id for s in guard_report.intercepted_slips}

    cleared_union = recommended_ids | overflow_ids
    embargo_leak = tuple(sorted(embargoed_ids & cleared_union))
    rec_overflow_overlap = recommended_ids & overflow_ids
    accounted_union = cleared_union | embargoed_ids

    missing = tuple(sorted(recalled_ids - accounted_union))
    phantom = tuple(sorted(accounted_union - recalled_ids))

    accounted_total = len(recommended_ids) + len(overflow_ids) + len(embargoed_ids)
    conservation_ok = (
        len(embargo_leak) == 0
        and len(rec_overflow_overlap) == 0
        and len(missing) == 0
        and len(phantom) == 0
        and accounted_total == len(recalled_ids)
    )

    return ConservationAuditCheck(
        unique_recalled_count=len(recalled_ids),
        eligible_recommended_count=len(recommended_ids),
        embargo_intercepted_count=len(embargoed_ids),
        overflow_truncated_count=len(overflow_ids),
        accounted_total=accounted_total,
        conservation_ok=conservation_ok,
        embargo_leak_lots=embargo_leak,
        missing_lots=missing,
        phantom_lots=phantom,
    )


def build_batch_rank_ledger(debias_report: IpsDebiasReport) -> tuple[dict[str, Any], ...]:
    """Materialize the per-batch rank -> lot -> cellar ledger entries (TRAP-60).

    Every thermally eligible lot gets exactly one row: kept recommendations are
    marked ``RECOMMENDED`` and Top-K truncations ``OVERFLOW``. The ledger is the
    authoritative trace that final ranks and cellar zones were recorded together.
    """
    kept_ids = {o.lot_id for o in debias_report.ranked_offers}
    full_ranking = debias_report.all_ranked_offers or debias_report.ranked_offers
    rows: list[dict[str, Any]] = []
    for offer in full_ranking:
        rows.append(
            {
                "final_rank": offer.final_rank,
                "lot_id": offer.lot_id,
                "wine_name": offer.wine_name,
                "cellar_zone": offer.cellar_zone,
                "dispatch_mode": offer.dispatch_mode,
                "final_rank_score": round(offer.final_rank_score, 6),
                "fused_score": round(offer.fused_score, 6),
                "is_cold_start": offer.is_cold_start,
                "cold_start_floor_applied": offer.cold_start_floor_applied,
                "sample_shrinkage": round(offer.sample_shrinkage, 6),
                "cellar_diversified": offer.cellar_diversified,
                "bucket": "RECOMMENDED" if offer.lot_id in kept_ids else "OVERFLOW",
            }
        )
    ledger_ids = {r["lot_id"] for r in rows}
    if debias_report.all_ranked_offers:
        # Full ranking is available: every eligible lot must appear exactly once.
        assert set(debias_report.overflow_lot_ids) <= ledger_ids
        assert kept_ids <= ledger_ids
    return tuple(rows)


def build_cellar_diversity(debias_report: IpsDebiasReport) -> dict[str, Any]:
    """Summarize cellar-zone coverage of the shipped batch for ledger auditing."""
    kept_zones = [o.cellar_zone for o in debias_report.ranked_offers]
    kept_counts: dict[str, int] = {}
    for zone in kept_zones:
        kept_counts[zone] = kept_counts.get(zone, 0) + 1
    max_run = 0
    run_zone: str | None = None
    run_len = 0
    for zone in kept_zones:
        if zone == run_zone:
            run_len += 1
        else:
            run_zone = zone
            run_len = 1
        max_run = max(max_run, run_len)
    return {
        "distinct_cellar_zone_count": len(kept_counts),
        "multi_cellar_batch": len(kept_counts) >= 2,
        "cellar_zone_counts": dict(sorted(kept_counts.items())),
        "max_consecutive_same_cellar": max_run,
        "diversified": debias_report.diversified,
        "eligible_pool_zone_counts": dict(debias_report.cellar_zone_counts),
    }


def build_audit_record(
    fusion_result: FusionResult,
    guard_report: ThermalGuardReport,
    debias_report: IpsDebiasReport,
    run_id: str | None = None,
) -> SommelierAuditRecord:
    """Assemble an immutable audit snapshot binding recommendations and embargo slips."""
    conservation = verify_lot_conservation(fusion_result, guard_report, debias_report)
    resolved_run_id = run_id or f"RUN-{uuid.uuid4().hex[:12].upper()}"
    return SommelierAuditRecord(
        run_id=resolved_run_id,
        query_id=fusion_result.query_id,
        destination_route=guard_report.route_code,
        freeze_version=guard_report.freeze_version,
        policy_hash=guard_report.policy_hash,
        fallback_mode=fusion_result.fallback_mode,
        cache_hit=fusion_result.cache_hit,
        telemetry_quarantined=guard_report.telemetry_quarantined,
        conflict_count=guard_report.conflict_count,
        conservation=conservation,
        recommendations=tuple(o.to_dict() for o in debias_report.ranked_offers),
        embargo_slips=tuple(s.to_dict() for s in guard_report.intercepted_slips),
        created_at=utc_now_iso(),
        batch_rank_ledger=build_batch_rank_ledger(debias_report),
        cellar_diversity=build_cellar_diversity(debias_report),
    )


class SommelierLedgerRepository:
    """Persists sommelier audit runs in SQLite WAL and exports atomic JSON reports."""

    def __init__(self, store: CellarWalStore) -> None:
        self.store = store

    def save_record(self, record: SommelierAuditRecord) -> None:
        """Persist one audit record inside a SQLite WAL immediate transaction."""
        payload_json = json.dumps(record.to_dict(), ensure_ascii=False, sort_keys=True)
        cons = record.conservation
        with self.store.immediate_transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO sommelier_audit_runs (
                    run_id, query_id, destination_route, freeze_version, policy_hash,
                    recalled_count, eligible_count, embargoed_count, overflow_count,
                    conservation_ok, payload_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.run_id,
                    record.query_id,
                    record.destination_route,
                    record.freeze_version,
                    record.policy_hash,
                    cons.unique_recalled_count,
                    cons.eligible_recommended_count,
                    cons.embargo_intercepted_count,
                    cons.overflow_truncated_count,
                    1 if cons.conservation_ok else 0,
                    payload_json,
                    record.created_at,
                ),
            )

    def fetch_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        """Retrieve recent audit run payloads in reverse chronological order."""
        with self.store.read_session() as conn:
            rows = conn.execute(
                """
                SELECT payload_json
                FROM sommelier_audit_runs
                ORDER BY created_at DESC, run_id DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        return [json.loads(r["payload_json"]) for r in rows]

    def summarize(self) -> AuditLedgerSummary:
        """Compute aggregate funnel counts and conservation pass rate from SQLite WAL."""
        with self.store.read_session() as conn:
            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_runs,
                    COALESCE(SUM(conservation_ok), 0) AS pass_cnt,
                    COALESCE(SUM(recalled_count), 0) AS sum_recalled,
                    COALESCE(SUM(eligible_count), 0) AS sum_eligible,
                    COALESCE(SUM(embargoed_count), 0) AS sum_embargoed,
                    COALESCE(SUM(overflow_count), 0) AS sum_overflow,
                    COALESCE(MAX(freeze_version), 0) AS max_ver
                FROM sommelier_audit_runs
                """
            ).fetchone()
            route_rows = conn.execute(
                """
                SELECT destination_route, COUNT(*) AS cnt
                FROM sommelier_audit_runs
                GROUP BY destination_route
                ORDER BY destination_route ASC
                """
            ).fetchall()

        total_runs = int(agg["total_runs"]) if agg else 0
        pass_cnt = int(agg["pass_cnt"]) if agg else 0
        pass_rate = (pass_cnt / total_runs) if total_runs > 0 else 1.0
        route_counts = {str(r["destination_route"]): int(r["cnt"]) for r in route_rows}

        return AuditLedgerSummary(
            total_runs=total_runs,
            conservation_pass_count=pass_cnt,
            conservation_pass_rate=pass_rate,
            total_recalled=int(agg["sum_recalled"]) if agg else 0,
            total_recommended=int(agg["sum_eligible"]) if agg else 0,
            total_embargoed=int(agg["sum_embargoed"]) if agg else 0,
            total_overflow=int(agg["sum_overflow"]) if agg else 0,
            latest_freeze_version=int(agg["max_ver"]) if agg else 0,
            route_counts=route_counts,
        )

    def export_report_atomic(self, record: SommelierAuditRecord, output_path: Path | str) -> Path:
        """Write an audit record atomically to disk via temp file + fsync + os.replace."""
        return write_atomic_json(output_path, record.to_dict())
