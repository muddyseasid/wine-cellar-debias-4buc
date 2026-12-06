"""Pure standard-library HTTP API server for wine cellar recall and thermal embargo."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from wine_cellar_recall.cli import CellarRecallRuntime
from wine_cellar_recall.stock_freeze_sync import (
    StaleVersionConflictError,
    ThermalEmbargoRule,
)
from wine_cellar_recall.terroir_vec_recall import TerroirQuery
from wine_cellar_recall.thermal_ship_guard import RouteThermalTelemetry
from wine_cellar_recall.vintage_lex_recall import LexRecallQuery

API_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "module": "core", "summary": "Liveness and WAL state check"},
    {"method": "GET", "path": "/routes", "module": "core", "summary": "List available HTTP routes"},
    {"method": "GET", "path": "/api/freeze/state", "module": "M6", "summary": "Inspect SQLite WAL freeze version & policy hash"},
    {"method": "POST", "path": "/api/freeze/commit", "module": "M6", "summary": "Commit thermal embargo rule with CAS version"},
    {"method": "POST", "path": "/api/recall/lexical", "module": "M1", "summary": "Run BM25 vintage/appellation lexical recall"},
    {"method": "POST", "path": "/api/recall/terroir", "module": "M2", "summary": "Run Welford standardized terroir vector recall"},
    {"method": "POST", "path": "/api/recall/fuse", "module": "M3", "summary": "Run scale-invariant RRF+quantile fusion with cache"},
    {"method": "POST", "path": "/api/guard/evaluate", "module": "M4", "summary": "Evaluate fused pool against thermal embargo guard"},
    {"method": "POST", "path": "/api/debias/rerank", "module": "M5", "summary": "Inspect IPS/SNIPS position debiasing on cleared pool"},
    {"method": "POST", "path": "/api/pipeline/recommend", "module": "M1-M7", "summary": "Run full end-to-end recall, guard, debias, and audit"},
    {"method": "GET", "path": "/api/audit/summary", "module": "M7", "summary": "Retrieve conservation audit ledger summary"},
)


class CellarApiServer(ThreadingHTTPServer):
    """ThreadingHTTPServer holding an initialized CellarRecallRuntime instance."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        runtime: CellarRecallRuntime,
    ) -> None:
        self.runtime = runtime
        super().__init__(server_address, CellarRequestHandler)


class CellarRequestHandler(BaseHTTPRequestHandler):
    """JSON HTTP handler routing requests cleanly to M1..M7 service facades."""

    server: CellarApiServer

    def log_message(self, format: str, *args: object) -> None:
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _read_json_body(self) -> dict[str, Any]:
        length_header = self.headers.get("Content-Length", "0")
        try:
            content_len = int(length_header)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if content_len <= 0:
            return {}
        if content_len > 2 * 1024 * 1024:
            raise ValueError("Request body exceeds 2 MiB limit")
        raw = self.rfile.read(content_len)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        rt = self.server.runtime

        if path == "/healthz":
            token = rt.freeze_service.current_state_token()
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "service": "wine_cellar_recall",
                    "wal_journal_mode": rt.freeze_service.wal_journal_mode(),
                    "freeze_version": token.version,
                    "policy_hash": token.policy_hash,
                    "catalog_lots": rt.lex_service.corpus_size,
                },
            )
            return

        if path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": list(API_ROUTES)})
            return

        if path == "/api/freeze/state":
            snap = rt.freeze_service.current_snapshot()
            history = [entry.to_dict() for entry in rt.freeze_service.change_history(limit=10)]
            self._send_json(
                HTTPStatus.OK,
                {
                    "snapshot": snap.to_dict(),
                    "cache_stats": rt.fuser_service.cache_stats().to_dict(),
                    "history": history,
                },
            )
            return

        if path == "/api/audit/summary":
            summary = rt.audit_service.ledger_summary()
            recent = rt.audit_service.recent_runs(limit=10)
            self._send_json(
                HTTPStatus.OK,
                {
                    "summary": summary.to_dict(),
                    "recent_runs": recent,
                },
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "route_not_found", "path": path})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        rt = self.server.runtime
        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json", "detail": str(exc)})
            return

        try:
            if path == "/api/freeze/commit":
                self._handle_freeze_commit(rt, body)
                return
            if path == "/api/recall/lexical":
                summary = rt.lex_service.recall(LexRecallQuery.from_dict(body))
                self._send_json(HTTPStatus.OK, summary.to_dict())
                return
            if path == "/api/recall/terroir":
                summary = rt.vec_service.recall(TerroirQuery.from_dict(body))
                self._send_json(HTTPStatus.OK, summary.to_dict())
                return
            if path == "/api/recall/fuse":
                self._handle_fuse(rt, body)
                return
            if path == "/api/guard/evaluate":
                self._handle_guard(rt, body)
                return
            if path == "/api/debias/rerank":
                self._handle_debias(rt, body)
                return
            if path == "/api/pipeline/recommend":
                self._handle_pipeline(rt, body)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "route_not_found", "path": path})
        except StaleVersionConflictError as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {
                    "error": "stale_version_conflict",
                    "detail": str(exc),
                    "expected_version": exc.expected_version,
                    "actual_version": exc.actual_version,
                },
            )
        except (KeyError, ValueError, TypeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "bad_request", "detail": str(exc)})

    def _resolve_telemetry(self, rt: CellarRecallRuntime, body: dict[str, Any]) -> RouteThermalTelemetry:
        if isinstance(body.get("telemetry"), dict):
            return RouteThermalTelemetry.from_dict(body["telemetry"])
        route_code = str(body.get("destination_route", "SH-BJ-NORTH"))
        base = rt.routes_by_code.get(route_code)
        if base is not None and "ambient_temp" not in body and "reefer_available" not in body:
            return base
        merged = {
            "route_code": route_code,
            "destination_city": body.get("destination_city", base.destination_city if base else route_code),
            "ambient_temp": body.get("ambient_temp", base.ambient_temp if base else 22.0),
            "temp_unit": body.get("temp_unit", base.temp_unit if base else "C"),
            "reefer_available": body.get("reefer_available", base.reefer_available if base else True),
            "cellar_zone_temps_c": body.get(
                "cellar_zone_temps_c",
                dict(base.cellar_zone_temps_c) if base else {},
            ),
        }
        return RouteThermalTelemetry.from_dict(merged)

    def _handle_freeze_commit(self, rt: CellarRecallRuntime, body: dict[str, Any]) -> None:
        expected_version = int(body["expected_version"])
        updated_by = str(body.get("updated_by", "http-api"))
        reason = str(body.get("change_reason", "api_rule_update"))
        if "rule" in body and isinstance(body["rule"], dict):
            rule = ThermalEmbargoRule.from_dict(body["rule"])
            snap = rt.freeze_service.upsert_rule(
                expected_version=expected_version,
                new_rule=rule,
                updated_by=updated_by,
                change_reason=reason,
            )
        else:
            raw_rules = body.get("rules")
            if not isinstance(raw_rules, list):
                raise ValueError("Provide either 'rule' object or 'rules' list")
            rules = [ThermalEmbargoRule.from_dict(r) for r in raw_rules]
            snap = rt.freeze_service.commit_rules(
                expected_version=expected_version,
                rules=rules,
                updated_by=updated_by,
                change_reason=reason,
            )
        self._send_json(HTTPStatus.OK, snap.to_dict())

    def _handle_fuse(self, rt: CellarRecallRuntime, body: dict[str, Any]) -> None:
        query_id = str(body.get("query_id", "API-FUSE"))
        top_k = max(1, int(body.get("top_k", 10)))
        token = rt.freeze_service.current_state_token()
        lex = rt.lex_service.recall(LexRecallQuery.from_dict({**body, "query_id": query_id, "top_k": top_k}))
        vec = rt.vec_service.recall(TerroirQuery.from_dict({**body, "query_id": query_id, "top_k": top_k}))
        fused = rt.fuser_service.fuse(
            query_id=query_id,
            lexical_hits=lex.hits,
            terroir_hits=vec.hits,
            freeze_token=token,
            top_k=top_k,
            use_cache=bool(body.get("use_cache", True)),
        )
        self._send_json(
            HTTPStatus.OK,
            {
                "fusion": fused.to_dict(),
                "cache_stats": rt.fuser_service.cache_stats().to_dict(),
            },
        )

    def _handle_guard(self, rt: CellarRecallRuntime, body: dict[str, Any]) -> None:
        query_id = str(body.get("query_id", "API-GUARD"))
        top_k = max(1, int(body.get("top_k", 10)))
        token = rt.freeze_service.current_state_token()
        lex = rt.lex_service.recall(LexRecallQuery.from_dict({**body, "query_id": query_id, "top_k": top_k}))
        vec = rt.vec_service.recall(TerroirQuery.from_dict({**body, "query_id": query_id, "top_k": top_k}))
        fused = rt.fuser_service.fuse(query_id, lex.hits, vec.hits, token, top_k=top_k)
        telemetry = self._resolve_telemetry(rt, body)
        report = rt.guard_service.evaluate_fusion_result(fused, telemetry, rt.lot_categories)
        self._send_json(HTTPStatus.OK, report.to_dict())

    def _handle_debias(self, rt: CellarRecallRuntime, body: dict[str, Any]) -> None:
        query_id = str(body.get("query_id", "API-DEBIAS"))
        top_k = max(1, int(body.get("top_k", 6)))
        token = rt.freeze_service.current_state_token()
        lex = rt.lex_service.recall(LexRecallQuery.from_dict({**body, "query_id": query_id, "top_k": 12}))
        vec = rt.vec_service.recall(TerroirQuery.from_dict({**body, "query_id": query_id, "top_k": 12}))
        fused = rt.fuser_service.fuse(query_id, lex.hits, vec.hits, token, top_k=12)
        telemetry = self._resolve_telemetry(rt, body)
        guard_rep = rt.guard_service.evaluate_fusion_result(fused, telemetry, rt.lot_categories)
        debias_rep = rt.debias_service.rerank(guard_rep, rt.exposure_map, top_k=top_k)
        self._send_json(HTTPStatus.OK, debias_rep.to_dict())

    def _handle_pipeline(self, rt: CellarRecallRuntime, body: dict[str, Any]) -> None:
        query_id = str(body.get("query_id", "API-PIPELINE"))
        query_text = str(body.get("query_text", ""))
        telemetry = self._resolve_telemetry(rt, body)
        result = rt.run_pipeline(
            query_id=query_id,
            query_text=query_text,
            telemetry=telemetry,
            aroma_vector=body.get("aroma_vector"),
            target_vintage=int(body["target_vintage"]) if body.get("target_vintage") is not None else None,
            region_filter=body.get("region_filter"),
            recall_top_k=max(1, int(body.get("recall_top_k", 12))),
            final_top_k=max(1, int(body.get("top_k", 6))),
        )
        self._send_json(HTTPStatus.OK, result)


def create_cellar_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    db_path: Path | str | None = None,
    policy_path: Path | str | None = None,
) -> CellarApiServer:
    """Instantiate a ready-to-serve CellarApiServer bound to SQLite WAL."""
    resolved_db = db_path or os.environ.get("CELLAR_DB_PATH")
    if not resolved_db:
        resolved_db = str(Path(tempfile.gettempdir()) / "wine_cellar_recall_server.db")
    runtime = CellarRecallRuntime.from_sample_data(
        db_path=resolved_db,
        policy_path=policy_path,
    )
    return CellarApiServer((host, port), runtime)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wine cellar recall & thermal embargo HTTP server")
    parser.add_argument("--host", default=os.environ.get("CELLAR_APP_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("CELLAR_APP_PORT", "8000")))
    parser.add_argument("--db", default=os.environ.get("CELLAR_DB_PATH", None))
    parser.add_argument("--policy", default=os.environ.get("CELLAR_POLICY_PATH", None))
    args = parser.parse_args(argv)

    server = create_cellar_server(
        host=args.host,
        port=args.port,
        db_path=args.db,
        policy_path=args.policy,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
