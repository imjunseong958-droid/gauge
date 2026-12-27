"""Tests for persistent NDJSON `gauge worker` IPC in `gpy._worker`, `Project`, and `gpy.solve`."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import gpy
from gpy import GaugeError, Project
from gpy import _worker as worker_mod


def _find_repo_bin(name: str) -> Path | None:
    env_key = "GAUGE_BIN" if name == "gauge" else "GAUGED_BIN"
    if os.environ.get(env_key):
        p = Path(os.environ[env_key])
        if p.is_file():
            return p
    root = Path(__file__).resolve().parents[3]
    for profile in ("debug", "release"):
        cand = root / "target" / profile / name
        if cand.is_file():
            return cand
    return None


class WorkerUnitTests(unittest.TestCase):
    def tearDown(self) -> None:
        worker_mod.close_all_workers()

    def test_worker_disabled_flags(self) -> None:
        prev_no = os.environ.get("GAUGE_NO_WORKER")
        prev_w = os.environ.get("GAUGE_WORKER")
        try:
            os.environ.pop("GAUGE_NO_WORKER", None)
            os.environ.pop("GAUGE_WORKER", None)
            self.assertFalse(worker_mod.worker_disabled())

            os.environ["GAUGE_NO_WORKER"] = "1"
            self.assertTrue(worker_mod.worker_disabled())
            os.environ["GAUGE_NO_WORKER"] = "0"
            self.assertFalse(worker_mod.worker_disabled())

            os.environ["GAUGE_WORKER"] = "0"
            self.assertTrue(worker_mod.worker_disabled())
        finally:
            if prev_no is None:
                os.environ.pop("GAUGE_NO_WORKER", None)
            else:
                os.environ["GAUGE_NO_WORKER"] = prev_no
            if prev_w is None:
                os.environ.pop("GAUGE_WORKER", None)
            else:
                os.environ["GAUGE_WORKER"] = prev_w

    @unittest.skipUnless(hasattr(socket, "AF_UNIX"), "AF_UNIX required")
    def test_endpoint_priority_and_directory_scoping_and_error_mapping(self) -> None:
        """Priority (a) connects to GAUGE_WORKER_ENDPOINT when project_dir matches and maps errors cleanly."""
        with tempfile.TemporaryDirectory(prefix="kw_mock_") as tmp:
            proj_dir = Path(tmp) / "proj"
            other_dir = Path(tmp) / "other"
            proj_dir.mkdir()
            other_dir.mkdir()
            sock_path = Path(tmp) / "w.sock"
            seen_methods: list[str] = []
            stop = threading.Event()

            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(str(sock_path))
            srv.listen(4)
            srv.settimeout(0.1)

            def serve() -> None:
                while not stop.is_set():
                    try:
                        conn, _ = srv.accept()
                    except socket.timeout:
                        continue
                    except OSError:
                        break
                    with conn:
                        rfile = conn.makefile("rb")
                        for raw in rfile:
                            req = json.loads(raw.decode("utf-8"))
                            method = req["method"]
                            req_id = req.get("id")
                            seen_methods.append(method)
                            if method == "ping":
                                reply = {
                                    "id": req_id,
                                    "ok": True,
                                    "result": {"pong": True, "pid": os.getpid(), "dir": str(proj_dir)},
                                }
                            elif method == "observe":
                                reply = {
                                    "id": req_id,
                                    "ok": True,
                                    "result": {"schema": "gauge.state.v1", "revision": 7},
                                }
                            elif method == "tx":
                                reply = {
                                    "id": req_id,
                                    "ok": False,
                                    "error": {
                                        "code": "REVISION_CONFLICT",
                                        "message": "project moved on",
                                        "details": {
                                            "runtimeCode": "REVISION_CONFLICT",
                                            "expectedRevision": 1,
                                            "actualRevision": 7,
                                        },
                                    },
                                }
                            else:
                                reply = {"id": req_id, "ok": True, "result": {}}
                            conn.sendall((json.dumps(reply) + "\n").encode("utf-8"))

            t = threading.Thread(target=serve, daemon=True)
            t.start()
            prev_ep = os.environ.get("GAUGE_WORKER_ENDPOINT")
            prev_no = os.environ.get("GAUGE_NO_WORKER")
            try:
                os.environ["GAUGE_WORKER_ENDPOINT"] = str(sock_path)
                os.environ.pop("GAUGE_NO_WORKER", None)
                w = worker_mod.get_worker(proj_dir)
                self.assertIsNotNone(w)
                assert w is not None
                self.assertTrue(w.is_endpoint)
                state = w.call("observe", {"op": "state"})
                self.assertEqual(state["revision"], 7)

                # Application error must raise GaugeError with exact revision fields (not WorkerUnavailable).
                with self.assertRaises(GaugeError) as ctx:
                    w.call("tx", {"baseRevision": 1, "mode": "stage", "ops": []})
                self.assertEqual(ctx.exception.code, "REVISION_CONFLICT")
                self.assertEqual(ctx.exception.expected_revision, 1)
                self.assertEqual(ctx.exception.actual_revision, 7)

                # A different project_dir must NOT reuse proj_dir's endpoint.
                self.assertIsNone(worker_mod.get_worker(other_dir))

                # Closing an endpoint client must NOT send `shutdown` to the host server.
                worker_mod.close_all_workers()
                self.assertNotIn("shutdown", seen_methods)
            finally:
                stop.set()
                srv.close()
                t.join(timeout=2)
                if prev_ep is None:
                    os.environ.pop("GAUGE_WORKER_ENDPOINT", None)
                else:
                    os.environ["GAUGE_WORKER_ENDPOINT"] = prev_ep
                if prev_no is None:
                    os.environ.pop("GAUGE_NO_WORKER", None)
                else:
                    os.environ["GAUGE_NO_WORKER"] = prev_no


class WorkerEngineIntegrationTests(unittest.TestCase):
    gauge_bin: Path | None = None
    gauged_bin: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.gauge_bin = _find_repo_bin("gauge")
        cls.gauged_bin = _find_repo_bin("gauged")

    def tearDown(self) -> None:
        worker_mod.close_all_workers()

    def _require_bins(self) -> tuple[Path, Path]:
        if self.gauge_bin is None or self.gauged_bin is None:
            self.skipTest("gauge and gauged binaries must be built")
        return self.gauge_bin, self.gauged_bin

    def test_lazy_stdio_worker_reuses_pid_recovers_once_on_crash_and_supports_all_project_ops(
        self,
    ) -> None:
        gauge_bin, gauged_bin = self._require_bins()
        with tempfile.TemporaryDirectory(prefix="gpy_worker_int_") as tmp:
            root = Path(tmp)
            proj = Project("WorkerSDK", dir=root, rate=24, size=(160, 90))
            seq = proj.sequence("main")
            seq.world = {
                "frame": "metric_y_up",
                "seconds": 1.0,
                "physics": {
                    "gravity": [0.0, 0.0, 0.0],
                    "substeps": 1,
                    "sensors": [
                        {"id": "cam", "kind": "camera", "pos": [0.0, 0.0, 0.0], "fov": 45.0}
                    ],
                    "domains": [
                        {
                            "id": "cube",
                            "kind": "visual_mesh",
                            "pos": [0.0, 0.0, -2.0],
                            "graph": {
                                "nodes": [
                                    {"id": "b", "op": "seed_box", "size": [0.5, 0.5, 0.5], "divs": [1, 1, 1]}
                                ],
                                "output": "b",
                            },
                            "color": [0.2, 0.5, 0.85],
                        }
                    ],
                    "lights": [
                        {"id": "key", "kind": "directional", "pos": [1.0, 2.0, 1.0], "intensity": 1.4}
                    ],
                },
                "output": {
                    "cuts": [
                        {"id": "c0", "observer": "cam", "out": 0, "dur": 705600000, "world": 0}
                    ],
                    "overlays": [
                        {"id": "t1", "kind": "title", "start": 0, "dur": 705600000, "text": "WORKER"}
                    ],
                },
            }
            proj.save()

            prev_no = os.environ.get("GAUGE_NO_WORKER")
            prev_ep = os.environ.get("GAUGE_WORKER_ENDPOINT")
            prev_gauge = os.environ.get("GAUGE_BIN")
            prev_gauged = os.environ.get("GAUGED_BIN")
            try:
                os.environ.pop("GAUGE_NO_WORKER", None)
                os.environ.pop("GAUGE_WORKER_ENDPOINT", None)
                os.environ["GAUGE_BIN"] = str(gauge_bin)
                os.environ["GAUGED_BIN"] = str(gauged_bin)

                # 1. Lazy per-project stdio worker is spawned once and reused across calls.
                w = worker_mod.get_worker(root, gauge_bin=gauge_bin, gauged=gauged_bin)
                self.assertIsNotNone(w)
                assert w is not None
                p1 = w.ping()
                p2 = w.ping()
                self.assertTrue(p1["pong"])
                self.assertEqual(p1["pid"], p2["pid"])
                first_pid = p1["pid"]

                # 2. All core Project + gpy.solve methods succeed through the persistent worker.
                st = proj.observe("state", gauged=gauged_bin, gauge_bin=gauge_bin)
                rev = int(st["revision"])
                chk = proj.check()
                self.assertTrue(chk["ok"], chk)

                out_png = proj.frame(root / "out.png", at="0f")
                self.assertTrue(out_png.is_file())
                self.assertGreater(out_png.stat().st_size, 100)

                staged = proj.submit(
                    [{"op": "output-op-set", "channel": "optical", "id": "grade_a", "kind": "grade.cdl"}],
                    mode="stage",
                    base_revision=rev,
                    compile_project=False,
                    gauged=gauged_bin,
                    gauge_bin=gauge_bin,
                )
                self.assertEqual(staged["status"], "awaiting_review", staged)

                # Save, inspect, and apply preset via worker.
                preset_path = proj.save_preset(
                    "presets/demo.gpreset", gauged=gauged_bin, gauge_bin=gauge_bin
                )
                self.assertTrue(preset_path.is_file())
                inspected = proj.inspect_preset(
                    "presets/demo.gpreset", gauged=gauged_bin, gauge_bin=gauge_bin
                )
                self.assertEqual(inspected["sequence"], "main", inspected)
                applied = proj.apply_preset(
                    "presets/demo.gpreset",
                    texts={"t1": "UPDATED"},
                    mode="stage",
                    base_revision=rev,
                    gauged=gauged_bin,
                    gauge_bin=gauge_bin,
                )
                self.assertIn("proposal", applied, applied)

                sheet = gpy.solve.world_sheet(root, gauge_bin=gauge_bin)
                self.assertEqual(sheet.get("schema"), "gauge.world.sheet.v1", sheet)

                # 3. Simulate worker crash (SIGKILL) -> automatic 1x restart succeeds on next call!
                if hasattr(signal, "SIGKILL"):
                    os.kill(first_pid, signal.SIGKILL)
                p3 = w.ping()
                self.assertTrue(p3["pong"])
                self.assertNotEqual(p3["pid"], first_pid)

                # 4. GAUGE_NO_WORKER=1 bypasses worker cleanly and falls back to one-shot CLI.
                os.environ["GAUGE_NO_WORKER"] = "1"
                self.assertIsNone(worker_mod.get_worker(root, gauge_bin=gauge_bin, gauged=gauged_bin))
                st_cli = proj.observe("state", gauged=gauged_bin, gauge_bin=gauge_bin)
                self.assertEqual(int(st_cli["revision"]), rev)
            finally:
                for key, val in (
                    ("GAUGE_NO_WORKER", prev_no),
                    ("GAUGE_WORKER_ENDPOINT", prev_ep),
                    ("GAUGE_BIN", prev_gauge),
                    ("GAUGED_BIN", prev_gauged),
                ):
                    if val is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = val


if __name__ == "__main__":
    unittest.main()
