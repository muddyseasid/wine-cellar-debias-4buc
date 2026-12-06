"""Command-line interface and runtime orchestrator for wine cellar recall & thermal embargo."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from wine_cellar_recall.cellar_score_fuser import CellarScoreFuserService
from wine_cellar_recall.core import CellarWalStore, load_cellar_policy
from wine_cellar_recall.ips_vintage_debias import IpsVintageDebiasService
from wine_cellar_recall.sommelier_eval_log import SommelierEvalLogService
from wine_cellar_recall.stock_freeze_sync import (
    StaleVersionConflictError,
    StockFreezeSyncService,
    ThermalEmbargoRule,
)
from wine_cellar_recall.terroir_vec_recall import TerroirQuery, TerroirVecRecallService
from wine_cellar_recall.thermal_ship_guard import (
    RouteThermalTelemetry,
    ThermalShipGuardService,
)
from wine_cellar_recall.vintage_lex_recall import LexRecallQuery, VintageLexRecallService


def project_root_dir() -> Path:
    """Resolve repository root directory relative to this module."""
    return Path(__file__).resolve().parents[2]


def load_json_file(path: Path | str) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


class CellarRecallRuntime:
    """Wires M1..M7 services over a shared SQLite WAL database and cellar catalog."""

    def __init__(
        self,
        db_path: Path | str,
        policy: dict[str, Any],
        catalog_items: list[dict[str, Any]],
        routes_by_code: dict[str, RouteThermalTelemetry] | None = None,
    ) -> None:
        self.policy = policy
        self.catalog_items = list(catalog_items)
        self.routes_by_code = dict(routes_by_code or {})
        self.lot_categories = {
            str(item["lot_id"]): str(item.get("sensitivity_category", "standard_fine_wine"))
            for item in self.catalog_items
        }

        self.store = CellarWalStore(db_path)
        self.lex_service = VintageLexRecallService.from_catalog(
            self.catalog_items, policy.get("bm25")
        )
        self.vec_service = TerroirVecRecallService.from_catalog(
            self.catalog_items, policy.get("terroir_vector")
        )
        self.freeze_service = StockFreezeSyncService.from_policy(self.store, policy)
        self.fuser_service = CellarScoreFuserService.from_policy(policy)
        self.guard_service = ThermalShipGuardService.from_policy(self.freeze_service, policy)
        self.debias_service = IpsVintageDebiasService.from_policy(policy)
        self.exposure_map = self.debias_service.build_exposure_map(self.catalog_items)
        self.audit_service = SommelierEvalLogService(self.store)

    @classmethod
    def from_sample_data(
        cls,
        db_path: Path | str,
        policy_path: Path | str | None = None,
        catalog_path: Path | str | None = None,
        routes_path: Path | str | None = None,
    ) -> "CellarRecallRuntime":
        root = project_root_dir()
        policy = load_cellar_policy(policy_path)
        cat_file = Path(catalog_path) if catalog_path else (root / "sample_data" / "cellar_catalog_normal.json")
        route_file = Path(routes_path) if routes_path else (root / "sample_data" / "thermal_routes_normal.json")
        catalog_doc = load_json_file(cat_file)
        routes_doc = load_json_file(route_file)
        routes_map = {
            r["route_code"]: RouteThermalTelemetry.from_dict(r)
            for r in (routes_doc.get("routes") or [])
        }
        return cls(
            db_path=db_path,
            policy=policy,
            catalog_items=list(catalog_doc.get("wines") or []),
            routes_by_code=routes_map,
        )

    def run_pipeline(
        self,
        query_id: str,
        query_text: str,
        telemetry: RouteThermalTelemetry,
        aroma_vector: dict[str, float] | None = None,
        target_vintage: int | None = None,
        region_filter: str | None = None,
        recall_top_k: int = 12,
        final_top_k: int = 6,
        export_json_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Execute M1+M2 recall -> M6 freeze token -> M3 fusion -> M4 guard -> M5 debias -> M7 audit."""
        token = self.freeze_service.current_state_token()
        lex_summary = self.lex_service.recall(
            LexRecallQuery(
                query_id=query_id,
                query_text=query_text,
                target_vintage=target_vintage,
                region_filter=region_filter,
                top_k=recall_top_k,
            )
        )
        vec_summary = self.vec_service.recall(
            TerroirQuery(
                query_id=query_id,
                target_vector=aroma_vector or {},
                query_text=query_text,
                top_k=recall_top_k,
            )
        )
        fusion_res = self.fuser_service.fuse(
            query_id=query_id,
            lexical_hits=lex_summary.hits,
            terroir_hits=vec_summary.hits,
            freeze_token=token,
            top_k=recall_top_k,
            use_cache=True,
        )
        guard_rep = self.guard_service.evaluate_fusion_result(
            fusion_result=fusion_res,
            telemetry=telemetry,
            lot_categories=self.lot_categories,
        )
        debias_rep = self.debias_service.rerank(
            guard_report=guard_rep,
            exposure_by_lot=self.exposure_map,
            top_k=final_top_k,
        )
        audit_rec = self.audit_service.record_run(
            fusion_result=fusion_res,
            guard_report=guard_rep,
            debias_report=debias_rep,
            expected_token=token,
            export_json_path=export_json_path,
        )
        return {
            "run_id": audit_rec.run_id,
            "query_id": query_id,
            "freeze_state": token.to_dict(),
            "lexical_recall": {
                "hit_count": len(lex_summary.hits),
                "max_raw_score": round(lex_summary.max_raw_score, 6),
                "overflow_guarded": lex_summary.overflow_guarded,
            },
            "terroir_recall": {
                "hit_count": len(vec_summary.hits),
                "zero_variance_axes": list(vec_summary.zero_variance_axes),
                "sanitized_nonfinite_count": vec_summary.sanitized_nonfinite_count,
            },
            "fusion": {
                "candidate_count": len(fusion_res.candidates),
                "fallback_mode": fusion_res.fallback_mode,
                "cache_hit": fusion_res.cache_hit,
                "active_channels": list(fusion_res.active_channels),
                "effective_weights": {k: round(v, 4) for k, v in fusion_res.effective_weights.items()},
            },
            "thermal_guard": {
                "route_code": guard_rep.route_code,
                "eligible_count": len(guard_rep.eligible_candidates),
                "intercepted_count": len(guard_rep.intercepted_slips),
                "conflict_count": guard_rep.conflict_count,
                "telemetry_quarantined": guard_rep.telemetry_quarantined,
            },
            "ips_debias": {
                "recommended_count": len(debias_rep.ranked_offers),
                "overflow_count": len(debias_rep.overflow_lot_ids),
                "clipped_weight_count": debias_rep.clipped_weight_count,
                "effective_sample_size": round(debias_rep.effective_sample_size, 4),
                "cold_start_lot_ids": list(debias_rep.cold_start_lot_ids),
                "floor_protected_lot_ids": list(debias_rep.floor_protected_lot_ids),
                "shrunken_lot_ids": list(debias_rep.shrunken_lot_ids),
                "distinct_cellar_zone_count": debias_rep.distinct_cellar_zone_count,
                "diversified": debias_rep.diversified,
            },
            "conservation": audit_rec.conservation.to_dict(),
            "recommendations": list(audit_rec.recommendations),
            "embargo_slips": list(audit_rec.embargo_slips),
            "batch_rank_ledger": list(audit_rec.batch_rank_ledger),
            "cellar_diversity": dict(audit_rec.cellar_diversity),
        }


def run_demo_scenario(db_path: Path | str | None = None) -> dict[str, Any]:
    """Run full normal sommelier recall + WAL freeze version propagation demo."""
    root = project_root_dir()
    queries_doc = load_json_file(root / "sample_data" / "sommelier_queries_normal.json")
    queries = list(queries_doc.get("queries") or [])

    if db_path is not None:
        return _execute_demo_with_db(Path(db_path), queries)

    with tempfile.TemporaryDirectory(prefix="wine_cellar_demo_") as tmpdir:
        return _execute_demo_with_db(Path(tmpdir) / "demo_cellar.db", queries)


def _execute_demo_with_db(db_file: Path, queries: list[dict[str, Any]]) -> dict[str, Any]:
    runtime = CellarRecallRuntime.from_sample_data(db_path=db_file)
    initial_token = runtime.freeze_service.current_state_token()

    runs: list[dict[str, Any]] = []
    for item in queries:
        route_code = str(item["destination_route"])
        telemetry = runtime.routes_by_code[route_code]
        runs.append(
            runtime.run_pipeline(
                query_id=str(item["query_id"]),
                query_text=str(item["query_text"]),
                telemetry=telemetry,
                aroma_vector=item.get("aroma_vector"),
                target_vintage=item.get("target_vintage"),
                final_top_k=int(item.get("top_k", 5)),
            )
        )

    # Demonstrate M6 WAL version bump propagating to M3 cache invalidation & M4 hard embargo.
    heatwave_rule = ThermalEmbargoRule(
        rule_id="R-EMERGENCY-NORTH-HEAT",
        scope_route="SH-BJ-NORTH",
        scope_zone="BORDEAUX_VAULT_B",
        action="HARD_EMBARGO",
        priority=120,
        max_ambient_c=23.0,
        reason="华北干线突发高温预警，波尔多仓暂停发运",
    )
    updated_snap = runtime.freeze_service.upsert_rule(
        expected_version=initial_token.version,
        new_rule=heatwave_rule,
        updated_by="sommelier-ops-cli",
        change_reason="summer_heatwave_escalation",
    )
    first_query = queries[0]
    post_update_run = runtime.run_pipeline(
        query_id=str(first_query["query_id"]),
        query_text=str(first_query["query_text"]),
        telemetry=runtime.routes_by_code[str(first_query["destination_route"])],
        aroma_vector=first_query.get("aroma_vector"),
        target_vintage=first_query.get("target_vintage"),
        final_top_k=int(first_query.get("top_k", 5)),
    )
    cache_stats = runtime.fuser_service.cache_stats()
    summary = runtime.audit_service.ledger_summary()
    return {
        "mode": "demo",
        "wal_journal_mode": runtime.freeze_service.wal_journal_mode(),
        "initial_freeze_state": initial_token.to_dict(),
        "updated_freeze_state": updated_snap.state_token().to_dict(),
        "cache_stats": cache_stats.to_dict(),
        "initial_runs": runs,
        "post_freeze_update_run": post_update_run,
        "ledger_summary": summary.to_dict(),
    }


def run_degraded_scenario(db_path: Path | str | None = None) -> dict[str, Any]:
    """Run dirty/degraded data resilience suite covering all registered traps."""
    root = project_root_dir()
    policy = load_cellar_policy()
    degraded_doc = load_json_file(root / "sample_data" / "cellar_degraded_batch.json")

    if db_path is not None:
        return _execute_degraded_with_db(Path(db_path), policy, degraded_doc)

    with tempfile.TemporaryDirectory(prefix="wine_cellar_degraded_") as tmpdir:
        return _execute_degraded_with_db(Path(tmpdir) / "degraded_cellar.db", policy, degraded_doc)


def _execute_degraded_with_db(
    db_file: Path,
    policy: dict[str, Any],
    degraded_doc: dict[str, Any],
) -> dict[str, Any]:
    runtime = CellarRecallRuntime(
        db_path=db_file,
        policy=policy,
        catalog_items=list(degraded_doc.get("wines") or []),
    )
    cases = degraded_doc.get("degraded_cases") or {}
    results: dict[str, Any] = {}

    for case_name, payload in cases.items():
        telemetry = RouteThermalTelemetry.from_dict(payload)
        results[case_name] = runtime.run_pipeline(
            query_id=str(payload["query_id"]),
            query_text=str(payload["query_text"]),
            telemetry=telemetry,
            aroma_vector=payload.get("aroma_vector"),
            final_top_k=5,
        )

    # Verify TRAP-26 optimistic lock conflict on stale version write.
    snap = runtime.freeze_service.current_snapshot()
    stale_conflict_caught = False
    conflict_detail = ""
    try:
        runtime.freeze_service.commit_rules(
            expected_version=snap.version + 99,
            rules=snap.rules,
            updated_by="stale-writer",
            change_reason="intentional_stale_check",
        )
    except StaleVersionConflictError as exc:
        stale_conflict_caught = True
        conflict_detail = str(exc)

    return {
        "mode": "degraded",
        "scenario_id": degraded_doc.get("scenario_id"),
        "wal_journal_mode": runtime.freeze_service.wal_journal_mode(),
        "cases": results,
        "optimistic_lock_guard": {
            "stale_conflict_caught": stale_conflict_caught,
            "detail": conflict_detail,
        },
        "ledger_summary": runtime.audit_service.ledger_summary().to_dict(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wine-cellar-cli",
        description="Fine wine multi-channel sommelier recall and cold-chain thermal embargo CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run full normal recall + WAL embargo propagation demo")
    p_demo.add_argument("--db", default=None, help="Optional SQLite WAL database path")

    p_deg = sub.add_parser("degraded", help="Run degraded/dirty data resilience verification")
    p_deg.add_argument("--db", default=None, help="Optional SQLite WAL database path")

    p_rec = sub.add_parser("recall", help="Execute a custom sommelier selection query")
    p_rec.add_argument("--query", required=True, help="Sommelier free-text query")
    p_rec.add_argument("--destination", default="SH-BJ-NORTH", help="Shipping route code")
    p_rec.add_argument("--ambient-c", type=float, default=None, help="Override ambient temp in C")
    p_rec.add_argument("--no-reefer", action="store_true", help="Disable reefer cold-chain availability")
    p_rec.add_argument("--vintage", type=int, default=None, help="Target wine vintage year")
    p_rec.add_argument("--top-k", type=int, default=5, help="Maximum recommendations to return")
    p_rec.add_argument("--db", default=None, help="Optional SQLite WAL database path")
    p_rec.add_argument("--export-json", default=None, help="Optional atomic JSON audit output path")

    p_frz = sub.add_parser("freeze-route", help="Commit a new thermal embargo rule to SQLite WAL")
    p_frz.add_argument("--db", required=True, help="SQLite WAL database path")
    p_frz.add_argument("--rule-id", required=True, help="Unique embargo rule identifier")
    p_frz.add_argument("--route", default="*", help="Route code or *")
    p_frz.add_argument("--zone", default="*", help="Cellar zone or *")
    p_frz.add_argument(
        "--action",
        choices=["HARD_EMBARGO", "TEMP_LOCK", "CONDITIONAL_REEFER", "ALLOW"],
        default="HARD_EMBARGO",
    )
    p_frz.add_argument("--priority", type=int, default=110, help="Rule priority integer")
    p_frz.add_argument("--max-temp-c", type=float, default=26.0, help="Trigger temperature cutoff (C)")
    p_frz.add_argument("--expected-version", type=int, required=True, help="Expected CAS version")
    p_frz.add_argument("--reason", default="manual_thermal_freeze", help="Audit reason")
    p_frz.add_argument("--updated-by", default="ops-cli", help="Operator identity")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        payload = run_demo_scenario(db_path=args.db)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.command == "degraded":
        payload = run_degraded_scenario(db_path=args.db)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.command == "recall":
        if args.db:
            payload = _run_custom_recall(Path(args.db), args)
        else:
            with tempfile.TemporaryDirectory(prefix="wine_cellar_rec_") as tmpdir:
                payload = _run_custom_recall(Path(tmpdir) / "recall.db", args)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.command == "freeze-route":
        runtime = CellarRecallRuntime.from_sample_data(db_path=args.db)
        rule = ThermalEmbargoRule(
            rule_id=args.rule_id,
            scope_route=args.route,
            scope_zone=args.zone,
            action=args.action,
            priority=args.priority,
            max_ambient_c=args.max_temp_c,
            reason=args.reason,
        )
        try:
            snap = runtime.freeze_service.upsert_rule(
                expected_version=args.expected_version,
                new_rule=rule,
                updated_by=args.updated_by,
                change_reason=args.reason,
            )
        except StaleVersionConflictError as exc:
            err = {
                "error": "stale_version_conflict",
                "message": str(exc),
                "expected_version": exc.expected_version,
                "actual_version": exc.actual_version,
            }
            print(json.dumps(err, ensure_ascii=False, indent=2))
            return 2
        print(json.dumps(snap.to_dict(), ensure_ascii=False, indent=2))
        return 0

    return 1


def _run_custom_recall(db_file: Path, args: argparse.Namespace) -> dict[str, Any]:
    runtime = CellarRecallRuntime.from_sample_data(db_path=db_file)
    base_tel = runtime.routes_by_code.get(
        args.destination,
        RouteThermalTelemetry(
            route_code=args.destination,
            destination_city=args.destination,
            ambient_temp=22.0,
            temp_unit="C",
            reefer_available=True,
        ),
    )
    telemetry = RouteThermalTelemetry(
        route_code=base_tel.route_code,
        destination_city=base_tel.destination_city,
        ambient_temp=args.ambient_c if args.ambient_c is not None else base_tel.ambient_temp,
        temp_unit=base_tel.temp_unit,
        reefer_available=(not args.no_reefer) and base_tel.reefer_available,
        cellar_zone_temps_c=base_tel.cellar_zone_temps_c,
        transit_hours=base_tel.transit_hours,
    )
    return runtime.run_pipeline(
        query_id="CLI-CUSTOM-RECALL",
        query_text=args.query,
        telemetry=telemetry,
        target_vintage=args.vintage,
        final_top_k=args.top_k,
        export_json_path=args.export_json,
    )


if __name__ == "__main__":
    sys.exit(main())
