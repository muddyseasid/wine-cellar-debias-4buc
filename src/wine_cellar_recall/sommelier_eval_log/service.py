"""Public service facade for M7 sommelier recall & thermal embargo audit ledger."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from wine_cellar_recall.cellar_score_fuser.contracts import FusionResult
from wine_cellar_recall.core.cellar_wal_db import CellarWalStore
from wine_cellar_recall.ips_vintage_debias.contracts import IpsDebiasReport
from wine_cellar_recall.sommelier_eval_log.contracts import (
    AuditLedgerSummary,
    ConservationAuditCheck,
    SommelierAuditRecord,
)
from wine_cellar_recall.sommelier_eval_log.ledger_auditor import (
    SommelierLedgerRepository,
    build_audit_record,
    verify_lot_conservation,
)
from wine_cellar_recall.stock_freeze_sync.contracts import FreezeStateToken
from wine_cellar_recall.thermal_ship_guard.contracts import ThermalGuardReport


class SommelierEvalLogService:
    """Records audited recall pools and embargo slips with conservation verification."""

    def __init__(self, store: CellarWalStore) -> None:
        self._repo = SommelierLedgerRepository(store)

    def record_run(
        self,
        fusion_result: FusionResult,
        guard_report: ThermalGuardReport,
        debias_report: IpsDebiasReport,
        expected_token: FreezeStateToken | None = None,
        run_id: str | None = None,
        export_json_path: Path | str | None = None,
    ) -> SommelierAuditRecord:
        """Verify conservation, optionally check freeze token consistency, persist, and export."""
        if expected_token is not None:
            if (
                guard_report.freeze_version != expected_token.version
                or guard_report.policy_hash != expected_token.policy_hash
            ):
                raise ValueError(
                    "Freeze state token mismatch between M6 manifest and M4 guard report"
                )

        record = build_audit_record(
            fusion_result=fusion_result,
            guard_report=guard_report,
            debias_report=debias_report,
            run_id=run_id,
        )
        self._repo.save_record(record)
        if export_json_path is not None:
            self._repo.export_report_atomic(record, export_json_path)
        return record

    def check_conservation_only(
        self,
        fusion_result: FusionResult,
        guard_report: ThermalGuardReport,
        debias_report: IpsDebiasReport,
    ) -> ConservationAuditCheck:
        """Run lot conservation check without persisting to SQLite."""
        return verify_lot_conservation(fusion_result, guard_report, debias_report)

    def ledger_summary(self) -> AuditLedgerSummary:
        """Return aggregate audit metrics across all persisted sommelier runs."""
        return self._repo.summarize()

    def recent_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        """List recent persisted sommelier audit snapshots."""
        return self._repo.fetch_recent(limit=limit)
