"""Tests for the unified `kpy` Python SDK:
Sequence/Project IR builders, `kpy.solve`, `Project.pack_kpb2`/`inspect_kpb2`, `Kernel.lut`,
rich title spans, and atomic `World.submit()`.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import kpy
from kpy import (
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
    env_key = "KERF_BIN" if name == "kerf" else "KERFD_BIN"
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


class KpySurfaceTests(unittest.TestCase):
    def test_kpy_surface_exports_and_27_blend_modes(self) -> None:
        self.assertIs(kpy.Project, Project)
        self.assertIs(kpy.World, World)
        self.assertIs(kpy.Scene3D, Scene3D)
        self.assertIs(kpy.Kernel, Kernel)
        self.assertIs(kpy.Collider, Collider)
        self.assertIs(kpy.ClockStrata, ClockStrata)
        for cls in (MpmLiquid, MpmNeoHookean, MpmSnow, MpmSand, MpmMetal):
            self.assertIs(getattr(kpy, cls.__name__), cls)
        self.assertTrue(hasattr(kpy, "solve"))
        self.assertTrue(callable(kpy.solve.real2sim))
        self.assertTrue(callable(kpy.KerfEnv.real2sim))
        self.assertTrue(callable(Project.pack_kpb2))
        self.assertTrue(callable(Project.inspect_kpb2))
        self.assertTrue(callable(Project.kpb2_contract))
        self.assertFalse(hasattr(kpy, "posterior"))
        self.assertFalse(hasattr(kpy, "sim"))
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


class KpyEngineIntegrationTests(unittest.TestCase):
    kerf_bin: Path | None = None
    kerfd_bin: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.kerf_bin = _find_repo_bin("kerf")
        cls.kerfd_bin = _find_repo_bin("kerfd")

    def _require_kerf(self) -> Path:
        if self.kerf_bin is None:
            self.skipTest("kerf binary not built")
        return self.kerf_bin

    def test_sequence_builders_masks_aux_matte_and_27_blends_validate(self) -> None:
        kerf_bin = self._require_kerf()
        with tempfile.TemporaryDirectory(prefix="kpy_seq_") as tmp:
            proj = Project("KpySurface", dir=tmp, rate=24, size=(320, 180))
            seq = proj.sequence("main", metres=2.2, color="rec2100-pq", start="00:00:00:00")
            seq.bus("B1", name="Mix", gain=-1.5)
            seq.track("V4", kind="video", enabled=False)
            bg = seq.solid("bg", color="#182436", track="V1", at="0f", dur="48f")
            fg = (
                seq.title("KERF KPY", id="title1", track="V2", at="0f", dur="48f", blend="vivid-light")
                .mask(
                    "win",
                    rect={0: (0.1, 0.1, 0.9, 0.9), 24: ((0.2, 0.2, 0.8, 0.8), "ease")},
                    feather=6.0,
                )
                .fx(Kernel.track_luma("V4", low=0.1, high=0.9, invert=True))
            )
            seq.shape("matte", kind="ellipse", track="V4", at="0f", dur="48f", fill="#ffffff")
            rig = seq.null("rig1", track="V3", at="0f", dur="48f")
            prt = seq.particles("prt1", track="V5", at="0f", dur="48f", rate=60).parent_to(rig)
            seq.signal("sig1", value={0: 0.0, 24: 1.0}, track="V6", at="0f", dur="48f")
            seq.track("V7", kind="video", locked=True)
            seq.sound("viz1", track="V7", at="0f", dur="48f").speed("1/2")
            seq.caption("Hello kpy", id="cap1", track="S1", at="0f", dur="24f")
            seq.marker("12f", id="mk1", name="beat", color="red")
            seq.link(bg, fg, group="grp1")
            seq.attach(prt, to=bg)

            doc_text = proj.to_kerf()
            self.assertIn("at=bg.start", doc_text)
            self.assertIn("speed=1/2", doc_text)
            self.assertIn("rect={0f:0.1,0.1,0.9,0.9 24f:0.2,0.2,0.8,0.8:ease}", doc_text)

            res = proj.check()
            self.assertTrue(res["ok"], res)
            self.assertEqual(res.get("warnings"), [], res)

            # Verify incremental edit script compiles cleanly onto a bare project (deferring locked=true).
            script = proj.to_edit_script(existing_doc='kerf 1\nproject name="KpySurface"\n')
            self.assertIn("metres=2.2", script)
            self.assertIn("track set V4 enabled=false", script)
            self.assertIn("mask title1 add win", script)
            self.assertIn("marker add at=12f", script)
            self.assertIn("link bg title1 as=grp1", script)
            self.assertIn("attach prt1 to=bg", script)
            self.assertGreater(script.index("track set V7 locked=true"), script.index("overwrite gen=sound@1"))

            # Verify re-applying against the existing document reconciles bus/mask/marker with `set`.
            reconcile = proj.to_edit_script(existing_doc=doc_text)
            self.assertIn("bus set B1", reconcile)
            self.assertIn("mask title1 set win", reconcile)
            self.assertIn("marker set mk1", reconcile)

            # Pre-flight DSL check with aux track succeeds.
            cc = compile_check(Kernel.track_luma("V4"), kerf_bin=kerf_bin)
            self.assertTrue(cc["ok"], cc)

            # Real frame render succeeds with disabled aux matte track.
            out_png = proj.frame(Path(tmp) / "out.png", at="0f")
            self.assertTrue(out_png.is_file())
            self.assertGreater(out_png.stat().st_size, 100)

    def test_posterior_pack_and_inspect_roundtrip(self) -> None:
        kerf_bin = self._require_kerf()
        wire = Project.kpb2_contract(kerf_bin=kerf_bin)
        self.assertEqual(wire.get("posterior"), 2, wire)
        self.assertEqual(wire.get("container", {}).get("magic", {}).get("file"), "KPB2", wire)

        with tempfile.TemporaryDirectory(prefix="kpy_kpb2_") as tmp:
            proj = Project("KpyPosterior", dir=tmp, rate=24, size=(160, 90))
            seq = proj.sequence("main", metres=1.8)
            seq.camera("cam", at="0f", dur="6f", z=-1.0, fov=42)
            seq.mesh("cube", kind="box", at="0f", dur="6f", z=2.0, width=0.5, height=0.5, length=0.5)
            seq.light("key", kind="point", at="0f", dur="6f", x=-1.0, y=-1.0, z=0.0, intensity=1.5)

            out_kpb2 = Path(tmp) / "scene.kpb2"
            packed = proj.pack_kpb2(
                out_kpb2,
                frames="0..3",
                scale=0.5,
                policy="forward",
                cpu=True,
                kerf_bin=kerf_bin,
            )
            self.assertTrue(out_kpb2.is_file(), packed)

            inspected = Project.inspect_kpb2(out_kpb2, verify=True, kerf_bin=kerf_bin)
            self.assertEqual(inspected.get("frames"), 3, inspected)

    def test_solve_world_sheet_and_world_submit_atomic_cas(self) -> None:
        kerf_bin = self._require_kerf()
        if self.kerfd_bin is None:
            self.skipTest("kerfd binary not built")

        with tempfile.TemporaryDirectory(prefix="kpy_world_submit_") as tmp:
            root = Path(tmp)
            # Seed a clean project.kerf so kerfd owns revision 0.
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
                kerfd=self.kerfd_bin,
                kerf_bin=kerf_bin,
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
                kerfd=self.kerfd_bin,
                kerf_bin=kerf_bin,
            )
            self.assertEqual(rejected["status"], "rejected", rejected)
            self.assertFalse(assets_dir.exists() and any(assets_dir.iterdir()))

            # 3. Re-stage and accept via kerf accept -> .glb materializes atomically and kpy.solve reads it!
            staged2 = w.submit(
                root,
                mode="stage",
                kerfd=self.kerfd_bin,
                kerf_bin=kerf_bin,
            )
            prop2 = staged2["proposal"]
            subprocess.run(
                [str(kerf_bin), "--dir", str(root), "--kerfd", str(self.kerfd_bin), "accept", "--yes", prop2],
                check=True,
                capture_output=True,
                text=True,
            )
            glbs = list((root / "assets").glob("*.glb"))
            self.assertEqual(len(glbs), 1, f"expected 1 materialized glb after accept, got {glbs}")

            sheet = kpy.solve.world_sheet(root, kerf_bin=kerf_bin)
            self.assertEqual(sheet.get("schema"), "kerf.world.sheet.v1", sheet)

            cov = kpy.solve.proxy_coverage(dir=root, at="0f", kerfd=self.kerfd_bin, kerf_bin=kerf_bin)
            self.assertIn("minCovered", cov.get("coverage", {}), cov)

    def test_audio_kernel_domains_tempo_warp_and_mix_wiring(self) -> None:
        kerf_bin = self._require_kerf()
        self.assertEqual(
            kpy.KERNEL_DOMAINS,
            ("image", "surface", "geometry", "audio", "field"),
        )
        ak = kpy.AudioKernel.dsl("vec2(left * 0.5, right * 0.5)", freq=220.0, mix=0.8)
        self.assertEqual(ak.fx, "audio.kernel@1")
        self.assertEqual(ak.params["freq"], 220.0)
        with self.assertRaises(ValueError):
            kpy.AudioKernel.dsl("   ")
        with self.assertRaises(ValueError):
            kpy.AudioKernel.dsl("vec2(left, right)", bogus=1.0)

        with tempfile.TemporaryDirectory(prefix="kpy_phase4_") as tmp:
            proj = Project("KpyPhase4", dir=tmp, rate=24, size=(320, 180))
            seq = proj.sequence("main")
            seq.tempo(points=[(0, 120), (8, 136)])
            seq.warp([(0, 0), (24, 12, "smoothstep")], after=0.5)
            seq.bus("VERB", name="Hall", gain=-4.0)
            seq.bus("STEM", to="VERB", gain=-1.0)
            seq.bus_fx("STEM", ak)
            seq.bus_send("STEM", "VERB", level=-9.0, pre=True)
            seq.track(
                "A1",
                kind="audio",
                solo=True,
                gain=-2.5,
                pan=0.1,
                bus="STEM",
                sends=[("VERB", -6.0, True)],
                effects=[ak],
            )
            seq.audio_synth(
                "m_lead",
                track="A1",
                at="0f",
                dur="48f",
                recipe="vintage_analog_blade",
                bpm=128.0,
                score={
                    "notes": [
                        {"pitch_hz": 261.6256, "beat": 0.0, "duration_beats": 1.0, "velocity": 0.8}
                    ]
                },
            )
            seq.audio_sfx("s_hit", track="A2", at="0f", dur="24f", kind="impact", material="metal", intensity=0.9)
            seq.audio_foley("f_step", track="A3", at="0f", dur="24f", material="wood", scale=1.2)

            doc_text = proj.to_kerf()
            self.assertIn("tempo points={0:120 8:136}", doc_text)
            self.assertIn("warp knots={0f->0f 24f->12f@smoothstep} after=0.5", doc_text)
            self.assertIn("solo=true", doc_text)
            self.assertIn("send VERB level=-6 pre=true", doc_text)
            self.assertIn("fx audio.kernel@1", doc_text)
            self.assertIn("gen=audio.synth@1", doc_text)
            self.assertIn("gen=audio.sfx@1", doc_text)
            self.assertIn("gen=audio.foley@1", doc_text)

            res = proj.check()
            self.assertTrue(res["ok"], res)

            script = proj.to_edit_script(existing_doc='kerf 1\nproject name="KpyPhase4"\n')
            self.assertIn("tempo points={0:120 8:136}", script)
            self.assertIn("warp knots={0f->0f 24f->12f@smoothstep} after=0.5", script)
            self.assertIn("bus fx STEM add audio.kernel@1", script)
            self.assertIn("bus send STEM set VERB level=-9 pre=true", script)
            self.assertIn("track set A1 solo=true bus=STEM gain=-2.5 pan=0.1", script)
            self.assertIn("track fx A1 add audio.kernel@1", script)
            self.assertIn("track send A1 set VERB level=-6 pre=true", script)

            cc_ok = compile_check(ak, kerf_bin=kerf_bin)
            self.assertTrue(cc_ok["ok"], cc_ok)
            with self.assertRaises(kpy.DocumentError):
                compile_check("vec2(unknown_symbol, 0.0)", kind="audio", kerf_bin=kerf_bin)


if __name__ == "__main__":
    unittest.main()
