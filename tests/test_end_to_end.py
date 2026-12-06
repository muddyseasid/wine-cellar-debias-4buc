"""End-to-end integration tests covering CLI, HTTP server, WAL propagation, and degraded resilience."""

from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

from wine_cellar_recall.cli import CellarRecallRuntime, main as cli_main
from wine_cellar_recall.server import create_cellar_server
from wine_cellar_recall.stock_freeze_sync import ThermalEmbargoRule


def _http_json(url: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestEndToEndCellarSystem(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="test_e2e_cellar_")
        self.db_path = Path(self._tmpdir.name) / "e2e_cellar.db"

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_cli_demo_returns_valid_json_and_propagates_freeze_version(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["demo", "--db", str(self.db_path)])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["mode"], "demo")
        self.assertEqual(payload["wal_journal_mode"], "wal")
        self.assertEqual(payload["initial_freeze_state"]["version"], 1)
        self.assertEqual(payload["updated_freeze_state"]["version"], 2)
        self.assertNotEqual(
            payload["initial_freeze_state"]["policy_hash"],
            payload["updated_freeze_state"]["policy_hash"],
        )
        self.assertGreaterEqual(payload["cache_stats"]["invalidations"], 1)
        self.assertTrue(payload["post_freeze_update_run"]["conservation"]["conservation_ok"])
        self.assertGreaterEqual(payload["post_freeze_update_run"]["thermal_guard"]["intercepted_count"], 1)
        self.assertAlmostEqual(payload["ledger_summary"]["conservation_pass_rate"], 1.0, places=6)

    def test_cli_degraded_handles_all_dirty_inputs_and_traps(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["degraded", "--db", str(self.db_path)])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["mode"], "degraded")
        self.assertTrue(payload["optimistic_lock_guard"]["stale_conflict_caught"])

        extreme_case = payload["cases"]["extreme_lexical_query"]
        self.assertTrue(extreme_case["lexical_recall"]["overflow_guarded"])
        self.assertTrue(extreme_case["conservation"]["conservation_ok"])
        self.assertIn("citrus", extreme_case["terroir_recall"]["zero_variance_axes"])

        empty_lex_case = payload["cases"]["empty_lexical_fallback_query"]
        self.assertEqual(empty_lex_case["fusion"]["fallback_mode"], "PARTIAL_CHANNEL_FALLBACK")
        self.assertTrue(empty_lex_case["conservation"]["conservation_ok"])

        missing_temp_case = payload["cases"]["missing_telemetry_query"]
        self.assertTrue(missing_temp_case["thermal_guard"]["telemetry_quarantined"])
        self.assertEqual(missing_temp_case["thermal_guard"]["eligible_count"], 0)
        self.assertTrue(missing_temp_case["conservation"]["conservation_ok"])

    def test_cli_recall_and_freeze_route_with_cas_conflict(self) -> None:
        export_path = Path(self._tmpdir.name) / "custom_audit.json"
        buf_rec = io.StringIO()
        with redirect_stdout(buf_rec):
            code = cli_main(
                [
                    "recall",
                    "--query",
                    "波尔多左岸 2016 黑醋栗",
                    "--destination",
                    "SH-BJ-NORTH",
                    "--db",
                    str(self.db_path),
                    "--export-json",
                    str(export_path),
                ]
            )
        self.assertEqual(code, 0)
        self.assertTrue(export_path.is_file())
        rec_out = json.loads(buf_rec.getvalue())
        self.assertTrue(rec_out["conservation"]["conservation_ok"])

        buf_ok = io.StringIO()
        with redirect_stdout(buf_ok):
            c_ok = cli_main(
                [
                    "freeze-route",
                    "--db",
                    str(self.db_path),
                    "--rule-id",
                    "R-CLI-FREEZE",
                    "--route",
                    "SH-BJ-NORTH",
                    "--zone",
                    "BORDEAUX_VAULT_B",
                    "--max-temp-c",
                    "22.0",
                    "--expected-version",
                    "1",
                    "--reason",
                    "cli_test_freeze",
                ]
            )
        self.assertEqual(c_ok, 0)
        self.assertEqual(json.loads(buf_ok.getvalue())["version"], 2)

        buf_conflict = io.StringIO()
        with redirect_stdout(buf_conflict):
            c_conflict = cli_main(
                [
                    "freeze-route",
                    "--db",
                    str(self.db_path),
                    "--rule-id",
                    "R-CLI-STALE",
                    "--expected-version",
                    "1",
                ]
            )
        self.assertEqual(c_conflict, 2)
        self.assertEqual(json.loads(buf_conflict.getvalue())["error"], "stale_version_conflict")

    def test_http_server_full_route_matrix_on_ephemeral_port(self) -> None:
        server = create_cellar_server(host="127.0.0.1", port=0, db_path=self.db_path)
        port = server.server_port
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            st_h, health = _http_json(f"{base}/healthz")
            self.assertEqual(st_h, 200)
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["wal_journal_mode"], "wal")

            st_r, routes = _http_json(f"{base}/routes")
            self.assertEqual(st_r, 200)
            self.assertGreaterEqual(len(routes["routes"]), 10)

            st_lex, lex = _http_json(
                f"{base}/api/recall/lexical",
                method="POST",
                body={"query_text": "勃艮第 黑皮诺 花香", "top_k": 5},
            )
            self.assertEqual(st_lex, 200)
            self.assertGreaterEqual(lex["hit_count"], 1)

            st_vec, vec = _http_json(
                f"{base}/api/recall/terroir",
                method="POST",
                body={"query_text": "高酸 矿物 柑橘", "top_k": 5},
            )
            self.assertEqual(st_vec, 200)
            self.assertGreaterEqual(vec["hit_count"], 1)

            st_f1, f1 = _http_json(
                f"{base}/api/recall/fuse",
                method="POST",
                body={"query_id": "HTTP-Q1", "query_text": "波尔多左岸 2016", "top_k": 6},
            )
            self.assertEqual(st_f1, 200)
            self.assertFalse(f1["fusion"]["cache_hit"])

            st_f2, f2 = _http_json(
                f"{base}/api/recall/fuse",
                method="POST",
                body={"query_id": "HTTP-Q1", "query_text": "波尔多左岸 2016", "top_k": 6},
            )
            self.assertEqual(st_f2, 200)
            self.assertTrue(f2["fusion"]["cache_hit"])

            st_g, guard_res = _http_json(
                f"{base}/api/guard/evaluate",
                method="POST",
                body={"query_text": "勃艮第 特级园", "destination_route": "SH-GZ-SOUTH"},
            )
            self.assertEqual(st_g, 200)
            self.assertGreaterEqual(guard_res["intercepted_count"], 1)

            st_d, debias_res = _http_json(
                f"{base}/api/debias/rerank",
                method="POST",
                body={"query_text": "波尔多左岸 2016", "destination_route": "SH-BJ-NORTH"},
            )
            self.assertEqual(st_d, 200)
            self.assertGreaterEqual(debias_res["recommended_count"], 1)

            # Commit new rule via HTTP -> version 2, then stale version 1 -> 409 Conflict
            st_c, commit_res = _http_json(
                f"{base}/api/freeze/commit",
                method="POST",
                body={
                    "expected_version": 1,
                    "updated_by": "http-test",
                    "change_reason": "http_north_embargo",
                    "rule": {
                        "rule_id": "R-HTTP-NORTH",
                        "scope_route": "SH-BJ-NORTH",
                        "scope_zone": "BORDEAUX_VAULT_B",
                        "action": "HARD_EMBARGO",
                        "priority": 130,
                        "max_ambient_c": 23.0,
                        "reason": "HTTP freeze",
                    },
                },
            )
            self.assertEqual(st_c, 200)
            self.assertEqual(commit_res["version"], 2)

            st_409, conflict_res = _http_json(
                f"{base}/api/freeze/commit",
                method="POST",
                body={
                    "expected_version": 1,
                    "rule": {
                        "rule_id": "R-STALE",
                        "scope_route": "*",
                        "scope_zone": "*",
                        "action": "TEMP_LOCK",
                        "priority": 50,
                        "max_ambient_c": 25.0,
                        "reason": "Stale",
                    },
                },
            )
            self.assertEqual(st_409, 409)
            self.assertEqual(conflict_res["error"], "stale_version_conflict")

            st_p, pipe_res = _http_json(
                f"{base}/api/pipeline/recommend",
                method="POST",
                body={
                    "query_id": "HTTP-PIPE-1",
                    "query_text": "波尔多左岸 2016 黑醋栗",
                    "destination_route": "SH-BJ-NORTH",
                    "top_k": 5,
                },
            )
            self.assertEqual(st_p, 200)
            self.assertEqual(pipe_res["freeze_state"]["version"], 2)
            self.assertTrue(pipe_res["conservation"]["conservation_ok"])
            self.assertFalse(pipe_res["fusion"]["cache_hit"])

            st_s, state_res = _http_json(f"{base}/api/freeze/state")
            self.assertEqual(st_s, 200)
            self.assertEqual(state_res["snapshot"]["version"], 2)
            self.assertGreaterEqual(state_res["cache_stats"]["invalidations"], 1)

            st_a, audit_res = _http_json(f"{base}/api/audit/summary")
            self.assertEqual(st_a, 200)
            self.assertEqual(audit_res["summary"]["total_runs"], 1)
            self.assertAlmostEqual(audit_res["summary"]["conservation_pass_rate"], 1.0, places=6)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)

    def test_wal_freeze_propagation_eliminates_bordeaux_lots_from_recommendations(self) -> None:
        rt = CellarRecallRuntime.from_sample_data(db_path=self.db_path)
        tel = rt.routes_by_code["SH-BJ-NORTH"]

        before = rt.run_pipeline(
            query_id="PROP-1",
            query_text="波尔多左岸 2016 黑醋栗 单宁",
            telemetry=tel,
            final_top_k=6,
        )
        before_zones = {item["cellar_zone"] for item in before["recommendations"]}
        self.assertIn("BORDEAUX_VAULT_B", before_zones)

        rt.freeze_service.upsert_rule(
            expected_version=1,
            new_rule=ThermalEmbargoRule(
                rule_id="R-BLOCK-BDX-VAULT",
                scope_route="SH-BJ-NORTH",
                scope_zone="BORDEAUX_VAULT_B",
                action="HARD_EMBARGO",
                priority=150,
                max_ambient_c=23.0,
                reason="Bordeaux vault chill maintenance embargo",
            ),
            updated_by="ops-e2e",
            change_reason="vault_b_embargo",
        )
        after = rt.run_pipeline(
            query_id="PROP-1",
            query_text="波尔多左岸 2016 黑醋栗 单宁",
            telemetry=tel,
            final_top_k=6,
        )
        after_zones = {item["cellar_zone"] for item in after["recommendations"]}
        self.assertNotIn("BORDEAUX_VAULT_B", after_zones)
        self.assertTrue(any(s["cellar_zone"] == "BORDEAUX_VAULT_B" for s in after["embargo_slips"]))
        self.assertTrue(after["conservation"]["conservation_ok"])

    def test_conservation_invariant_holds_across_all_normal_routes(self) -> None:
        rt = CellarRecallRuntime.from_sample_data(db_path=self.db_path)
        for route_code, telemetry in rt.routes_by_code.items():
            res = rt.run_pipeline(
                query_id=f"INV-{route_code}",
                query_text="勃艮第 波尔多 香槟 巴罗洛 矿物 高酸",
                telemetry=telemetry,
                final_top_k=4,
            )
            self.assertTrue(res["conservation"]["conservation_ok"])
            rec_ids = {r["lot_id"] for r in res["recommendations"]}
            slip_ids = {s["lot_id"] for s in res["embargo_slips"]}
            self.assertEqual(rec_ids & slip_ids, set())

    def test_http_server_rejects_malformed_json_and_unknown_route(self) -> None:
        server = create_cellar_server(host="127.0.0.1", port=0, db_path=self.db_path)
        port = server.server_port
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            st_404, body_404 = _http_json(f"{base}/api/nonexistent")
            self.assertEqual(st_404, 404)
            self.assertEqual(body_404["error"], "route_not_found")

            req = urllib.request.Request(
                f"{base}/api/recall/lexical",
                data=b"{bad json",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req, timeout=5)
            self.assertEqual(ctx.exception.code, 400)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)

    def test_runtime_reuses_wal_state_across_separate_instances(self) -> None:
        rt1 = CellarRecallRuntime.from_sample_data(db_path=self.db_path)
        rt1.freeze_service.upsert_rule(
            expected_version=1,
            new_rule=ThermalEmbargoRule("R-PERSIST", "SH-HZ-EAST", "*", "CONDITIONAL_REEFER", 80, 18.0, "Persist test"),
            updated_by="rt1",
            change_reason="cross_instance_check",
        )
        rt2 = CellarRecallRuntime.from_sample_data(db_path=self.db_path)
        snap = rt2.freeze_service.current_snapshot()
        self.assertEqual(snap.version, 2)
        self.assertIn("R-PERSIST", [r.rule_id for r in snap.rules])

    def test_selection_entry_writes_rank_cellar_ledger_and_diversifies(self) -> None:
        """TRAP-58/59/60 through the real selection entry (runtime pipeline + WAL ledger)."""
        rt = CellarRecallRuntime.from_sample_data(db_path=self.db_path)
        tel = rt.routes_by_code["SH-BJ-NORTH"]
        res = rt.run_pipeline(
            query_id="ENTRY-LEDGER",
            query_text="勃艮第 波尔多 香槟 巴罗洛 矿物 高酸",
            telemetry=tel,
            final_top_k=6,
        )
        # Conservation still holds after the new ranking stages.
        self.assertTrue(res["conservation"]["conservation_ok"])

        ledger = res["batch_rank_ledger"]
        eligible_total = res["conservation"]["unique_recalled_count"]
        self.assertEqual(len(ledger), eligible_total)
        self.assertEqual([row["final_rank"] for row in ledger], list(range(1, eligible_total + 1)))
        # Every ledger row binds a rank to a concrete cellar zone.
        self.assertTrue(all(row["cellar_zone"] for row in ledger))
        recommended = [row for row in ledger if row["bucket"] == "RECOMMENDED"]
        overflow = [row for row in ledger if row["bucket"] == "OVERFLOW"]
        self.assertEqual(len(recommended), 6)
        self.assertEqual(len(overflow), eligible_total - 6)

        # A multi-cellar eligible pool must produce a multi-cellar final batch.
        diversity = res["cellar_diversity"]
        self.assertGreaterEqual(diversity["distinct_cellar_zone_count"], 2)
        self.assertTrue(diversity["multi_cellar_batch"])
        zones = [row["cellar_zone"] for row in recommended]
        max_run = cur = 1
        for i in range(1, len(zones)):
            cur = cur + 1 if zones[i] == zones[i - 1] else 1
            max_run = max(max_run, cur)
        self.assertLessEqual(max_run, 2)

        # The ledger is persisted, not just returned inline.
        persisted = rt.audit_service.recent_runs(limit=1)[0]
        self.assertEqual(
            [row["lot_id"] for row in persisted["batch_rank_ledger"]],
            [row["lot_id"] for row in ledger],
        )
        self.assertEqual(persisted["cellar_diversity"]["cellar_zone_counts"],
                         diversity["cellar_zone_counts"])


if __name__ == "__main__":
    unittest.main()
