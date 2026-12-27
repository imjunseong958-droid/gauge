"""Tests for the unified `gpy` Python SDK:
Sequence/Project IR builders, `gpy.solve`, `Project.pack_gpb2`/`inspect_gpb2`, `Kernel.lut`,
rich title spans, and atomic `World.submit()`.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import gpy
from gpy import (
    BLEND_MODES,
    ClockStrata,
    Collider,
    Kernel,
    Material,
    MpmLiquid,
    MpmMetal,
    MpmNeoHookean,
    MpmSand,
    MpmSnow,
    Project,
    Scene3D,
    World,
    compile_check,
)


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


class GpySurfaceTests(unittest.TestCase):
    def test_gpy_surface_exports_and_27_blend_modes(self) -> None:
        self.assertIs(gpy.Project, Project)
        self.assertIs(gpy.World, World)
        self.assertIs(gpy.Scene3D, Scene3D)
        self.assertIs(gpy.Kernel, Kernel)
        self.assertIs(gpy.Collider, Collider)
        self.assertIs(gpy.ClockStrata, ClockStrata)
        for cls in (MpmLiquid, MpmNeoHookean, MpmSnow, MpmSand, MpmMetal):
            self.assertIs(getattr(gpy, cls.__name__), cls)
        self.assertTrue(hasattr(gpy, "solve"))
        self.assertTrue(callable(gpy.solve.real2sim))
        self.assertTrue(callable(gpy.GaugeEnv.real2sim))
        self.assertTrue(callable(Project.pack_gpb2))
        self.assertTrue(callable(Project.inspect_gpb2))
        self.assertTrue(callable(Project.gpb2_contract))
        self.assertFalse(hasattr(gpy, "posterior"))
        self.assertFalse(hasattr(gpy, "sim"))
        self.assertEqual(len(BLEND_MODES), 27)
        self.assertIn("vivid-light", BLEND_MODES)
        self.assertIn("luminosity", BLEND_MODES)

    def test_track_matte_and_lut_kernel_constructors(self) -> None:
        k_luma = Kernel.track_luma("V4", low=0.1, high=0.9, invert=True)
        self.assertEqual(k_luma.params["stdlib"], "matte.track_luma")
        self.assertEqual(k_luma.params["aux"], "V4")
        self.assertEqual(k_luma.params["p2"], 1.0)

        k_alpha = Kernel.track_alpha("V5", low=0.05, high=0.85)
        self.assertEqual(k_alpha.params["stdlib"], "matte.track_alpha")
        self.assertEqual(k_alpha.params["aux"], "V5")
        self.assertEqual(k_alpha.params["p2"], 0.0)

        k_lut = Kernel.lut("looks/film.cube", mix=0.75, linear=True)
        self.assertEqual(k_lut.params["op"], "lut")
        self.assertEqual(k_lut.params["file"], "looks/film.cube")
        self.assertEqual(k_lut.params["p0"], 1.0)
        self.assertEqual(k_lut.params["mix"], 0.75)


class GpyEngineIntegrationTests(unittest.TestCase):
    gauge_bin: Path | None = None
    gauged_bin: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.gauge_bin = _find_repo_bin("gauge")
        cls.gauged_bin = _find_repo_bin("gauged")

    def _require_gauge(self) -> Path:
        if self.gauge_bin is None:
            self.skipTest("gauge binary not built")
        return self.gauge_bin

    def test_sequence_world_and_kernel_compile_check_validate(self) -> None:
        gauge_bin = self._require_gauge()
        with tempfile.TemporaryDirectory(prefix="gpy_seq_") as tmp:
            root = Path(tmp)
            proj = Project("GpySurface", dir=root, rate=24, size=(320, 180))
            seq = proj.sequence("main", metres=2.2, color="rec2100-pq", start="00:00:00:00")
            seq.world = {
                "frame": "metric_y_up",
                "seconds": 2.0,
                "physics": {
                    "sensors": [{"id": "cam", "kind": "camera", "pos": [0.0, 0.0, 2.0], "q_wxyz": [1.0, 0.0, 0.0, 0.0], "fov": 45.0}],
                },
                "output": {
                    "cuts": [{"id": "c0", "observer_id": "cam", "out_start_flicks": 0, "duration_flicks": 1_411_200_000, "world_start_flicks": 0}],
                    "overlays": [{"id": "cap1", "kind": "subtitle", "text": "Hello gpy", "out_start_flicks": 0, "duration_flicks": 705_600_000}],
                },
            }

            doc_text = proj.to_gauge()
            self.assertIn("metres=2.2", doc_text)
            self.assertIn("color=rec2100-pq", doc_text)
            self.assertIn("world seconds=2", doc_text)

            res = proj.check()
            self.assertTrue(res["ok"], res)
            self.assertEqual(res.get("warnings"), [], res)

            # Verify incremental edit script compiles cleanly onto a bare project.
            script = proj.to_edit_script(existing_doc='gauge 1\nproject name="GpySurface"\n')
            self.assertIn("metres=2.2", script)
            self.assertIn("world set", script)

            # Pre-flight DSL check with aux observer succeeds.
            cc = compile_check(Kernel.track_luma("V4"), gauge_bin=gauge_bin)
            self.assertTrue(cc["ok"], cc)

            # Real frame render succeeds.
            out_png = proj.frame(root / "out.png", at="0f")
            self.assertTrue(out_png.is_file())
            self.assertGreater(out_png.stat().st_size, 100)

    def test_posterior_pack_and_inspect_roundtrip(self) -> None:
        gauge_bin = self._require_gauge()
        wire = Project.gpb2_contract(gauge_bin=gauge_bin)
        self.assertEqual(wire.get("posterior"), 2, wire)
        self.assertEqual(wire.get("container", {}).get("magic", {}).get("file"), "GPB2", wire)

        with tempfile.TemporaryDirectory(prefix="gpy_gpb2_") as tmp:
            root = Path(tmp)
            scene = Scene3D("cube")
            scene.box(size=(0.5, 0.5, 0.5), mat=Material(color="#cc6633"))
            w = World(out_dir=root, fps=24.0, duration_s=0.25, size=(160, 90))
            w.add_scene3d("cube", scene, pos=(0.0, 0.0, -2.0), height=0.5)
            w.add_light("key", kind="point", pos=(-1.0, 1.0, 0.0), intensity=1.5)
            w.save()

            proj = Project("GpyPosterior", dir=root, rate=24, size=(160, 90))
            out_gpb2 = root / "scene.gpb2"
            packed = proj.pack_gpb2(
                out_gpb2,
                frames="0..3",
                scale=0.5,
                policy="forward",
                cpu=True,
                gauge_bin=gauge_bin,
            )
            self.assertTrue(out_gpb2.is_file(), packed)

            inspected = Project.inspect_gpb2(out_gpb2, verify=True, gauge_bin=gauge_bin)
            self.assertEqual(inspected.get("frames"), 3, inspected)

    def test_solve_world_sheet_and_world_submit_atomic_cas(self) -> None:
        gauge_bin = self._require_gauge()
        if self.gauged_bin is None:
            self.skipTest("gauged binary not built")

        with tempfile.TemporaryDirectory(prefix="gpy_world_submit_") as tmp:
            root = Path(tmp)
            # Seed a clean project.gauge so gauged owns revision 0.
            seed = Project("WorldCas", dir=root, rate=24, size=(160, 90))
            seed.sequence("main")
            seed.save()

            w = World(out_dir=root, fps=24, duration_s=1.0, size=(160, 90), frame="legacy_y_down")
            scene = Scene3D()
            scene.box(size=(0.6, 0.6, 0.6), mat=Material(color="#cc6633", roughness=0.4))
            hero = w.add_scene3d("hero", scene, height=0.5, pos=(0.0, 0.0, 2.0), write=False)
            # `to_world` must work on in-memory `write=False` objects too.
            pt = hero.to_world((0.0, 0.0, 0.0))
            self.assertAlmostEqual(pt[2], 2.0, places=3)

            # 1. Stage via World.submit(): assets/ MUST remain clean until accepted!
            staged = w.submit(
                root,
                mode="stage",
                gauged=self.gauged_bin,
                gauge_bin=gauge_bin,
            )
            proposal_id = staged["proposal"]
            self.assertIsInstance(proposal_id, str, staged)
            assets_dir = root / "assets"
            self.assertFalse(
                assets_dir.exists() and any(assets_dir.iterdir()),
                f"World.submit(mode='stage') must not write assets/ before accept: {list(assets_dir.iterdir()) if assets_dir.exists() else []}",
            )

            # 2. Rejecting the proposal leaves assets/ completely untouched.
            rejected = w.submit(
                root,
                mode="reject",
                proposal=proposal_id,
                gauged=self.gauged_bin,
                gauge_bin=gauge_bin,
            )
            self.assertEqual(rejected["status"], "rejected", rejected)
            self.assertFalse(assets_dir.exists() and any(assets_dir.iterdir()))

            # 3. Re-stage and accept via gauge accept -> .glb materializes atomically and gpy.solve reads it!
            staged2 = w.submit(
                root,
                mode="stage",
                gauged=self.gauged_bin,
                gauge_bin=gauge_bin,
            )
            prop2 = staged2["proposal"]
            subprocess.run(
                [str(gauge_bin), "--dir", str(root), "--gauged", str(self.gauged_bin), "accept", "--yes", prop2],
                check=True,
                capture_output=True,
                text=True,
            )
            glbs = list((root / "assets").glob("*.glb"))
            self.assertEqual(len(glbs), 1, f"expected 1 materialized glb after accept, got {glbs}")

            sheet = gpy.solve.world_sheet(root, gauge_bin=gauge_bin)
            self.assertEqual(sheet.get("schema"), "gauge.world.sheet.v1", sheet)

            cov = gpy.solve.proxy_coverage(dir=root, at="0f", gauged=self.gauged_bin, gauge_bin=gauge_bin)
            self.assertIn("minCovered", cov.get("coverage", {}), cov)

    def test_audio_kernel_domains_tempo_warp_and_mix_wiring(self) -> None:
        gauge_bin = self._require_gauge()
        self.assertEqual(
            gpy.KERNEL_DOMAINS,
            ("image", "surface", "geometry", "audio", "field"),
        )
        ak = gpy.AudioKernel.dsl("vec2(left * 0.5, right * 0.5)", freq=220.0, mix=0.8)
        self.assertEqual(ak.fx, "audio.kernel@1")
        self.assertEqual(ak.params["freq"], 220.0)
        with self.assertRaises(ValueError):
            gpy.AudioKernel.dsl("   ")
        with self.assertRaises(ValueError):
            gpy.AudioKernel.dsl("vec2(left, right)", bogus=1.0)

        with tempfile.TemporaryDirectory(prefix="gpy_phase4_") as tmp:
            proj = Project("GpyPhase4", dir=tmp, rate=24, size=(320, 180))
            seq = proj.sequence("main")
            seq.warp([(0, 0), (24, 12, "smoothstep")], after=0.5)
            g = gpy.AtomicGraph()
            n1 = g.node()
            g.add_capacitor(n1, 1e-4, initial_e=0.5)
            g.add_conductance(n1, 1.0)
            g.tap_node(n1)
            seq.world = {
                "frame": "metric_y_up",
                "seconds": 2.0,
                "physics": {
                    "domains": [{"id": "a_graph", "kind": "circuit", "graph": g.to_spec()}],
                },
                "output": {
                    "audio_ops": [
                        {
                            "id": "k0",
                            "kind": ak.fx,
                            "code": ak.params["code"],
                            "mix": ak.params["mix"],
                            "params": {"freq": ak.params["freq"]},
                        }
                    ],
                },
            }

            doc_text = proj.to_gauge()
            self.assertIn("warp knots={0f->0f 24f->12f@smoothstep} after=0.5", doc_text)
            self.assertIn("circuit a_graph", doc_text)
            self.assertIn('audio_op k0 kind="audio.kernel@1"', doc_text)

            res = proj.check()
            self.assertTrue(res["ok"], res)

            script = proj.to_edit_script(existing_doc='gauge 1\nproject name="GpyPhase4"\n')
            self.assertIn("warp knots={0f->0f 24f->12f@smoothstep} after=0.5", script)
            self.assertIn("world set", script)

            cc_ok = compile_check(ak, gauge_bin=gauge_bin)
            self.assertTrue(cc_ok["ok"], cc_ok)
            with self.assertRaises(gpy.DocumentError):
                compile_check("vec2(unknown_symbol, 0.0)", kind="audio", gauge_bin=gauge_bin)


if __name__ == "__main__":
    unittest.main()
