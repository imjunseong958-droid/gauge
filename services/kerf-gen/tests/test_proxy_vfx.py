"""Tests for Stratified Parametric 3D VFX operators (`proxy_vfx`), 4-setting verification,
and synchronous `/v1/preview` endpoint."""
import io
import json
import os
import struct
import tempfile
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout

from kerf_gen import cli, keys as keys_mod, models as models_mod, server, vfx_verify
from kerf_gen.models import proxy_vfx


class ProxyVfxTest(unittest.TestCase):
    def test_all_builtin_vfx_operators_pass_four_setting_verification(self):
        for name in ("squash", "burst", "abduct"):
            report = vfx_verify.verify_operator(
                name, start=0.5, delta=0.5, duration=1.5, fps=24.0, total_duration=3.0
            )
            self.assertTrue(report["passed"], f"{name} failed: {report}")
            for check, ok in report["checks"].items():
                self.assertTrue(ok, f"{name} check {check} failed: {report}")

    def test_abduct_regime_synchronizes_geometry_and_prompt(self):
        mesh = proxy_vfx.make_box_mesh()
        q = proxy_vfx.SceneQuery(mesh, fps=24.0, total_duration=3.0)
        full = proxy_vfx.run_operator("abduct", q, proxy_vfx.VfxParams(start=0.5, duration=1.5, strength=1.0))
        half = proxy_vfx.run_operator("abduct", q, proxy_vfx.VfxParams(start=0.5, duration=1.5, strength=0.5))
        self.assertEqual(full.regime.name, "full_abduction")
        self.assertEqual(half.regime.name, "abort_and_release")
        self.assertNotEqual(full.prompt, half.prompt)
        v_base = proxy_vfx.sample_glb_vertices(half.glb_bytes, 0.0)[: len(mesh.positions)]
        v_half_end = proxy_vfx.sample_glb_vertices(half.glb_bytes, 2.8)[: len(mesh.positions)]
        v_full_end = proxy_vfx.sample_glb_vertices(full.glb_bytes, 2.8)[: len(mesh.positions)]
        half_return_err = max(abs(a[1] - b[1]) for a, b in zip(v_base, v_half_end))
        full_lift = sum(a[1] - b[1] for a, b in zip(v_full_end, v_base)) / len(v_base)
        self.assertLess(half_return_err, 1e-4, "abort_and_release must return subject to ground")
        self.assertGreater(full_lift, 1.5, "full_abduction must carry subject upward")

    def test_verifier_catches_hardcoded_frame_and_strength_ignored_bugs(self):
        def hardcoded_start_op(query, params, base_prompt=""):
            broken = params.with_overrides(start=0.5)
            return proxy_vfx.op_squash(query, broken, base_prompt=base_prompt)

        rep_shift = vfx_verify.verify_operator(hardcoded_start_op, start=0.5, delta=0.5)
        self.assertFalse(rep_shift["passed"])
        self.assertFalse(rep_shift["checks"]["shift_ok"])

        def strength_ignored_op(query, params, base_prompt=""):
            broken = params.with_overrides(strength=1.0)
            return proxy_vfx.op_burst(query, broken, base_prompt=base_prompt)

        rep_strength = vfx_verify.verify_operator(strength_ignored_op, start=0.5, delta=0.5)
        self.assertFalse(rep_strength["passed"])
        self.assertFalse(rep_strength["checks"]["strength_ok"])

        def stale_prompt_op(query, params, base_prompt=""):
            out = proxy_vfx.op_abduct(query, params, base_prompt=base_prompt)
            return proxy_vfx.VfxOutput(
                operator=out.operator,
                regime=out.regime,
                prompt="always full abduction",
                glb_bytes=out.glb_bytes,
                params=out.params,
                metadata=out.metadata,
            )

        rep_prompt = vfx_verify.verify_operator(stale_prompt_op, start=0.5, delta=0.5)
        self.assertFalse(rep_prompt["passed"])
        self.assertFalse(rep_prompt["checks"]["prompt_sync_ok"])

    def test_glb_roundtrip_and_cli_verify_vfx(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_glb = os.path.join(tmp, "burst.glb")
            proxy_vfx.generate(
                {"more": {"op": "burst", "start": 0.4, "duration": 1.2, "strength": 0.9}, "seconds": 2.0, "seed": 3},
                out_glb,
                lambda *_: None,
                lambda: False,
            )
            self.assertTrue(os.path.isfile(out_glb))
            self.assertTrue(os.path.isfile(f"{out_glb}.prompt.json"))
            reloaded = proxy_vfx.read_glb_mesh(out_glb)
            self.assertGreater(len(reloaded.triangles), 0)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["verify-vfx", "--op", "abduct", "--json"])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertTrue(parsed["passed"])
            self.assertEqual(parsed["operator"], "abduct")

    def test_synchronous_preview_endpoint_returns_asset_and_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            token = keys_mod.add(tmp, "preview-test")
            httpd = server.make_server(tmp, "127.0.0.1:0", {"proxy-vfx": models_mod.load("proxy-vfx")})
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                body = json.dumps({
                    "kerf-request": 1,
                    "model": "proxy-vfx",
                    "prompt": "preview cube",
                    "seconds": 1.5,
                    "seed": 5,
                    "out": "preview.glb",
                    "more": {"op": "squash", "start": 0.3, "duration": 0.8, "strength": 0.8},
                }).encode("utf-8")
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/preview",
                    data=body,
                    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=15) as resp:
                    self.assertEqual(resp.status, 200)
                    answered = json.loads(resp.read().decode("utf-8"))
                self.assertIn("out", answered)
                self.assertGreaterEqual(answered["elapsed_ms"], 0.0)
                get_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/files/{answered['out']}",
                    headers={"Authorization": f"Bearer {token}"},
                )
                with urllib.request.urlopen(get_req, timeout=15) as resp:
                    glb = resp.read()
                self.assertEqual(glb[:4], b"glTF")
            finally:
                httpd.shutdown()
                httpd.worker.stopping.set()
                httpd.server_close()

    def test_proxy_vfx_detects_extensionless_sha256_glb_by_magic(self):
        """HTTP uploads strip `.glb` extensions to content-addressed SHA-256 paths; `proxy_vfx`
        must detect `glTF` magic bytes instead of silently falling back to a unit cube."""
        with tempfile.TemporaryDirectory() as tmp:
            slab = proxy_vfx.make_box_mesh(sx=4.0, sy=0.25, sz=0.5)
            q = proxy_vfx.SceneQuery(slab, fps=24.0, total_duration=1.0)
            base_out = proxy_vfx.op_squash(
                q, proxy_vfx.VfxParams(start=0.5, duration=0.4, strength=0.0, total_duration=1.0)
            )
            sha_glb = os.path.join(tmp, "c" * 64)
            with open(sha_glb, "wb") as f:
                f.write(base_out.glb_bytes)

            self.assertTrue(proxy_vfx._is_glb_file(sha_glb))
            not_glb = os.path.join(tmp, "d" * 64)
            with open(not_glb, "wb") as f:
                f.write(b"NOT_A_GLB")
            self.assertFalse(proxy_vfx._is_glb_file(not_glb))

            out_glb = os.path.join(tmp, "vfx_out.glb")
            proxy_vfx.generate(
                {
                    "guide": sha_glb,
                    "seconds": 1.0,
                    "seed": 7,
                    "more": {"op": "squash", "start": 0.5, "duration": 0.4, "strength": 0.0},
                },
                out_glb,
                lambda *_: None,
                lambda: False,
            )
            reloaded = proxy_vfx.read_glb_mesh(out_glb)
            xs = [p[0] for p in reloaded.positions]
            x_span = max(xs) - min(xs)
            self.assertGreater(x_span, 3.5, f"expected wide slab x_span ~4.0 from extensionless glTF, got {x_span}")

    def test_burst_spin_monotonic(self):
        """Burst fragments decelerate monotonically without reversing spin after ground impact."""
        mesh = proxy_vfx.make_box_mesh()
        q = proxy_vfx.SceneQuery(mesh, fps=24.0, total_duration=3.0)
        out = proxy_vfx.op_burst(q, proxy_vfx.VfxParams(start=0.1, duration=1.5, strength=1.0))
        glb = out.glb_bytes
        json_len = struct.unpack_from("<I", glb, 12)[0]
        gltf = json.loads(glb[20 : 20 + json_len].decode("utf-8"))
        bin_chunk = glb[20 + json_len + 8 :]
        anim = gltf["animations"][0]
        checked_rot_channels = 0
        for ch in anim["channels"]:
            if ch["target"]["path"] != "rotation":
                continue
            acc = gltf["accessors"][anim["samplers"][ch["sampler"]]["output"]]
            bv = gltf["bufferViews"][acc["bufferView"]]
            off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
            raw = struct.unpack_from(f"<{acc['count'] * 4}f", bin_chunk, off)
            quats = [raw[i : i + 4] for i in range(0, len(raw), 4)]
            prev_u = None
            for k in range(3, len(quats) - 1):
                q0, q1 = quats[k], quats[k + 1]
                if sum(a * b for a, b in zip(q0, q1)) < 0.0:
                    q1 = tuple(-v for v in q1)
                x0, y0, z0, w0 = -q0[0], -q0[1], -q0[2], q0[3]
                x1, y1, z1, w1 = q1[0], q1[1], q1[2], q1[3]
                vx = w1 * x0 + x1 * w0 + y1 * z0 - z1 * y0
                vy = w1 * y0 - x1 * z0 + y1 * w0 + z1 * x0
                vz = w1 * z0 + x1 * y0 - y1 * x0 + z1 * w0
                n = (vx * vx + vy * vy + vz * vz) ** 0.5
                if n > 1e-4:
                    u = (vx / n, vy / n, vz / n)
                    if prev_u is not None:
                        dot = sum(a * b for a, b in zip(prev_u, u))
                        self.assertGreater(
                            dot,
                            0.5,
                            "burst fragment angular velocity reversed direction after ground impact",
                        )
                    prev_u = u
            if prev_u is not None:
                checked_rot_channels += 1
        self.assertGreater(checked_rot_channels, 0, "expected animated burst rotation channels")


if __name__ == "__main__":
    unittest.main()
