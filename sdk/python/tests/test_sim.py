"""Unified Layer-1 `World` + `PhysicsSystem` + multi-surface E2E (V5) tests."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import gpy
from gpy import (
    ClockStrata,
    Collider,
    Geo,
    InverseDesignReport,
    MpmLiquid,
    MpmMetal,
    MpmNeoHookean,
    MpmSand,
    MpmSnow,
    SimReport,
    World,
)


def _find_repo_bin(name: str = "gauge") -> Path | None:
    if os.environ.get("GAUGE_BIN"):
        p = Path(os.environ["GAUGE_BIN"])
        if p.is_file():
            return p
    root = Path(__file__).resolve().parents[3]
    for profile in ("debug", "release"):
        cand = root / "target" / profile / name
        if cand.is_file():
            return cand
    return None


class TestUnifiedWorldPhysicsIR(unittest.TestCase):
    def test_default_metric_frame_and_alias_normalization(self) -> None:
        w = World(fps=30.0, duration_s=1.0)
        self.assertEqual(w.frame, "metric_y_up")
        self.assertIn("frame=metric_y_up", w.to_gauge())

        w_legacy = World(frame="legacy_frame_heights_y_down", fps=30.0, duration_s=1.0)
        self.assertEqual(w_legacy.frame, "legacy_y_down")
        self.assertNotIn("frame=metric_y_up", w_legacy.to_gauge())

    def test_all_10_domains_5_mpm_materials_ports_sensors_emitters_and_quat_wxyz(self) -> None:
        box_geo = Geo.box(size=(0.2, 0.2, 0.2), divs=(1, 1, 1))
        grid_geo = Geo.grid(0.4, 0.4, 3, 3)

        # Verify all 5 MPM material specs format cleanly.
        self.assertEqual(MpmLiquid(300.0, 3.0, 0.04).format_spec(), "liquid:300,3,0.04")
        self.assertEqual(MpmNeoHookean(5000.0, 0.3).format_spec(), "neo_hookean:5000,0.3")
        self.assertEqual(MpmSnow(6000.0, 0.2, 0.025, 0.0075, 8.0).format_spec(), "snow:6000,0.2,0.025,0.0075,8")
        self.assertEqual(MpmSand(35370.0, 0.3, 30.0, 0.5).format_spec(), "sand:35370,0.3,30,0.5")
        self.assertEqual(MpmMetal(1e6, 0.3, 5000.0, 0.1).format_spec(), "metal:1000000,0.3,5000,0.1")

        # Verify all 5 Collider specs format cleanly.
        self.assertEqual(Collider.box((0.1, 0.2, 0.3)).format_spec(), "box:0.1,0.2,0.3")
        self.assertEqual(Collider.sphere(0.25).format_spec(), "sphere:0.25")
        self.assertEqual(Collider.capsule(0.1, 0.5).format_spec(), "capsule:0.1,0.5")
        self.assertEqual(Collider.cup(0.08, 0.07, 0.14, 0.015).format_spec(), "cup:0.08,0.07,0.14,0.015")
        self.assertEqual(Collider.plane((0.0, 1.0, 0.0), 0.0).format_spec(), "plane:0,1,0,0")

        w = (
            World(
                fps=60.0,
                duration_s=2.0,
                clock_strata=ClockStrata(60, 240, 48_000, 192_000),
                gravity=(0.0, -9.81, 0.0),
                ground_y=0.0,
                substeps=6,
            )
            .add_rigid(
                "crate_01",
                pos=(0.1, 0.8, -0.2),
                q_wxyz=(0.7071, 0.0, 0.7071, 0.0),
                mass=2.5,
                collider=Collider.box((0.15, 0.15, 0.15)),
            )
            .add_fracture("pillar", box_geo, density=2400.0, glue_strength=80.0)
            .add_cloth("banner", grid_geo, stretch=12.0, bend=0.2, use_ipc=True, pins=(0, 3))
            .add_tet_fem("gel", box_geo, youngs=4000.0, poisson=0.35, density=950.0)
            .add_mpm(
                "sand_pile",
                box_geo,
                material=MpmSand(friction_angle_deg=32.0, cohesion=0.1),
                dims=(10, 10, 10),
                voxel_size=0.08,
                origin=(-0.4, 0.0, -0.4),
                field_wrangle="vec4(0.0, -9.81, 0.0, 0.0)",
            )
            .add_fluid("plume", dims=(8, 8, 8), voxel_size=0.1, origin=(-0.4, 0.0, -0.4))
            .add_articulation("bot", pos=(0.0, 0.0, 0.0), q_wxyz=(1.0, 0.0, 0.0, 0.0), q0=(0.1, -0.2), urdf="<robot name='bot'/>")
            .add_rod("cable", points=[(0.0, 0.8, 0.0), (0.3, 0.8, 0.0), (0.6, 0.7, 0.0)], radius=0.01)
            .add_acoustic_cavity("room", dims=(8, 8, 8), voxel_size=0.25, origin=(-1.0, 0.0, -1.0))
            .add_chip_field("die", axiom_mask=7, dims=(4, 4, 4), voxel_size=1e-4)
            # Test blueprint aliases -> canonical Rust IDs
            .add_port("p_ac", "crate_01", "room", kind="acoustic_radiation", z0=413.0, multirate_substeps=200)
            .add_port("p_em", "die", "crate_01", kind="em_thermal", z0=50.0)
            .add_sensor("cam0", kind="camera", pos=(0.0, 0.9, 2.0), size=(64, 48), fov=48.0)
            .add_sensor("mic0", kind="microphone", pos=(0.2, 1.0, 1.2), mount="room")
            .add_emitter("smoke0", kind="fluid", pos=(0.0, 0.2, 0.0), vel=(0.0, 1.0, 0.0), intensity=5.0, radius=0.12)
            .add_emitter("hum0", kind="acoustic", pos=(0.5, 0.5, -0.2), intensity=0.8, freq=220.0)
        )

        doc = w.to_gauge()
        self.assertIn("frame=metric_y_up", doc)
        self.assertIn("strata=60,240,48000,192000", doc)
        self.assertIn("physics gravity=0,-9.81,0 ground=0 substeps=6", doc)
        # Verify q=w,x,y,z ordering on physics entries!
        self.assertIn("body crate_01 pos=0.1,0.8,-0.2 q=0.7071,0,0.7071,0", doc)
        self.assertIn("fracture pillar ", doc)
        self.assertIn("cloth banner ", doc)
        self.assertIn("pins=0,3", doc)
        self.assertIn("tet_fem gel ", doc)
        self.assertIn('mpm sand_pile material="sand:35370,0.3,32,0.1"', doc)
        self.assertIn("fluid plume ", doc)
        self.assertIn("articulation bot ", doc)
        self.assertIn("rod cable ", doc)
        self.assertIn("cavity room ", doc)
        self.assertIn("chip die mask=7", doc)
        self.assertIn("port p_ac a=crate_01 b=room kind=vibro_acoustic z0=413 substeps=200", doc)
        self.assertIn("port p_em a=die b=crate_01 kind=electro_thermo_elastic z0=50", doc)
        self.assertIn("sensor cam0 kind=camera", doc)
        self.assertIn("sensor mic0 kind=acoustic_mic", doc)
        self.assertIn("emitter smoke0 kind=fluid_smoke", doc)
        self.assertIn("emitter hum0 kind=acoustic_source", doc)

    def test_report_dataclasses(self) -> None:
        rep = SimReport.from_json(
            {
                "solver": "world_bake",
                "frames": 12,
                "fps": 24.0,
                "piece_count": 3,
                "min_y": 0.05,
                "max_speed": 2.4,
                "final_positions": [[0.0, 0.1, 0.0]],
                "usd_out": "/tmp/world.usda",
                "usd_bytes": 4096,
                "gpu_accelerated": False,
                "foley_event_count": 2,
            }
        )
        self.assertEqual(rep.piece_count, 3)
        self.assertEqual(rep.usd_out, Path("/tmp/world.usda"))
        self.assertEqual(rep.foley_event_count, 2)

        inv = InverseDesignReport.from_json(
            {
                "name": "opt",
                "point_count": 8,
                "optimized_param_indices": [0, 1, 2],
                "optimized_params": [0.25, 1.0, -0.15, 0.0, 0.0, 0.0, 0.0, 0.0],
                "initial_loss": 1.5,
                "final_loss": 1e-8,
                "grad_norm": 1e-7,
                "iterations": 5,
                "converged": True,
                "final_centroid": [0.25, 1.0, -0.15],
                "final_rms_extent": [0.5, 0.5, 0.5],
            }
        )
        self.assertTrue(inv.converged)
        self.assertAlmostEqual(inv.final_centroid[0], 0.25)


class TestUnifiedWorldLiveEngineE2E(unittest.TestCase):
    gauge_bin: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.gauge_bin = _find_repo_bin("gauge")

    def _require_gauge(self) -> Path:
        if self.gauge_bin is None:
            self.skipTest("gauge binary not built (cargo build -p gauge-cli)")
        return self.gauge_bin

    def test_physics_world_lossless_gauge_roundtrip_and_check(self) -> None:
        self._require_gauge()
        with tempfile.TemporaryDirectory(prefix="gpy_world_rt_") as tmp:
            w = (
                World(
                    out_dir=tmp,
                    size=(160, 90),
                    fps=30.0,
                    duration_s=1.0,
                    clock_strata=ClockStrata(30, 240, 48_000),
                    substeps=4,
                )
                .add_rigid("crate", pos=(0.0, 0.8, 0.0), mass=1.5, collider=Collider.box((0.15, 0.15, 0.15)))
                .add_mpm("water", Geo.box((0.2, 0.2, 0.2)), material=MpmLiquid(), dims=(8, 8, 8), voxel=0.1, origin=(-0.4, 0.0, -0.4))
                .add_acoustic_cavity("room", dims=(6, 6, 6), voxel=0.25, origin=(-0.75, 0.0, -0.75))
                .add_port("p0", "crate", "room", kind="acoustic_radiation", z0=413.0, substeps=200)
                .add_sensor("cam0", kind="camera", pos=(0.0, 0.8, 2.0), size=(32, 24), fov=48.0)
                .add_sensor("mic0", kind="microphone", pos=(0.0, 0.8, 1.5))
                .add_emitter("hum", kind="acoustic", pos=(0.4, 0.4, -0.2), intensity=0.8, freq=220.0)
            )
            proj = w.to_project()
            chk = proj.check()
            self.assertTrue(chk["ok"], chk)

            loaded = World._from_doc_text(
                proj.to_gauge(),
                base_dir=Path(tmp),
                out_dir=Path(tmp) / "reloaded",
            )
            self.assertEqual(loaded.frame, "metric_y_up")
            self.assertEqual(loaded.clock_strata, ClockStrata(30, 240, 48_000))
            self.assertIsNotNone(loaded.physics)
            assert loaded.physics is not None
            self.assertEqual(len(loaded.physics_domains), 3)
            self.assertEqual(len(loaded.physics_ports), 1)
            self.assertEqual(loaded.physics_ports[0]["kind"], "vibro_acoustic")
            self.assertEqual(len(loaded.physics_sensors), 2)
            self.assertEqual(len(loaded.physics_emitters), 1)

    def test_v5_single_world_multi_surface_env_render_audio_optimize_and_usd_bake(self) -> None:
        """V5 E2E: One metric_y_up World drives SimEnv, VecSimEnv+SHM, 48 kHz spatial audio,
        Project.frame/render(glint='auto'), inverse-design optimize(), and animated USD bake."""
        self._require_gauge()
        with tempfile.TemporaryDirectory(prefix="gpy_v5_e2e_") as tmp:
            root = Path(tmp)
            w = (
                World(
                    out_dir=root,
                    size=(160, 90),
                    fps=30.0,
                    duration_s=0.5,
                    clock_strata=ClockStrata(30, 240, 48_000),
                    substeps=4,
                )
                .add_rigid("crate", pos=(0.0, 0.7, 0.0), mass=1.5, collider=Collider.box((0.15, 0.15, 0.15)))
                .add_mpm(
                    "blob",
                    Geo.box((0.2, 0.2, 0.2)),
                    material=MpmNeoHookean(4000.0, 0.3),
                    dims=(8, 8, 8),
                    voxel=0.1,
                    origin=(-0.4, 0.0, -0.4),
                    field_wrangle="vec4(P.x + p0, P.y + p1, P.z + p2, 1.0)",
                )
                .add_acoustic_cavity("hall", dims=(6, 6, 6), voxel=0.25, origin=(-0.75, 0.0, -0.75))
                .add_port("va0", "crate", "hall", kind="vibro_acoustic", z0=413.0, substeps=200)
                .add_sensor("cam0", kind="camera", pos=(0.0, 0.8, 2.0), size=(32, 24), fov=48.0)
                .add_sensor("mic0", kind="acoustic_mic", pos=(0.0, 0.8, 1.5))
                .add_emitter("tone", kind="acoustic_source", pos=(0.4, 0.5, -0.2), intensity=0.9, freq=330.0)
            )

            # 1. Surface A: Closed-loop SimEnv + 48 kHz spatial audio directly from World
            with w.to_env(seed=7, render_aovs=False, action_mode="torque", geode="auto", glint="off") as env:
                obs0 = env.reset(seed=7)
                obs1, metrics1, done1 = env.step()
                self.assertGreater(obs1["time_sec"], obs0["time_sec"])
                self.assertIn("contacts_count", obs1)
                self.assertIn("min_prop_y", metrics1)
                self.assertLess(metrics1["min_prop_y"], 0.7)
                self.assertIsInstance(done1, bool)
                audio = env.render_spatial_audio(camera_idx=0, sample_rate=48_000, num_samples=256)
                self.assertEqual(audio.get("sample_rate"), 48_000, audio)
                self.assertEqual(audio.get("channels"), 2, audio)
                self.assertEqual(len(audio.get("samples_f32", [])), 512)
                self.assertGreater(float(audio.get("rms", 0.0)), 0.0)

            # 2. Surface B: VecSimEnv + zero-copy SHM from same World
            with w.to_vec_env(num_envs=2, seed=3, shm=True) as venv:
                obs_batch = venv.reset_all()
                self.assertEqual(len(obs_batch), 2)
                shm = venv.open_shm()
                self.assertEqual(shm.batch_size, 2)
                shm.step()
                self.assertGreaterEqual(shm.step_seq, 1)

            # 3. Surface C: Cinema/NLE Project frame & video render with embedded GLINT=auto from same World
            proj = w.to_project(width=160, height=90)
            frame_png = proj.frame(root / "v5_frame.png", at="2f", glint="auto")
            self.assertTrue(frame_png.is_file())
            self.assertGreater(frame_png.stat().st_size, 100)
            video_mp4 = proj.render(root / "v5_render.mp4", draft=True, glint="auto")
            self.assertTrue(video_mp4.is_file())
            self.assertGreater(video_mp4.stat().st_size, 500)

            # 4. Surface D: Differentiable inverse design optimize() on persistent worker
            opt_rep = w.optimize(
                targets={"centroid": [0.2, 0.1, -0.1]},
                params=[0, 1, 2],
                max_iters=20,
            )
            self.assertLess(opt_rep.final_loss, opt_rep.initial_loss)
            self.assertAlmostEqual(opt_rep.final_centroid[0], 0.2, places=2)

            # 5. Surface E: Animated OpenUSD bake via world.bake
            usd_out = root / "assets" / "v5_world.usda"
            bake_rep = w.export_usd(usd_out, frames=6)
            self.assertTrue(usd_out.is_file())
            self.assertGreater(bake_rep.usd_bytes, 100)
            self.assertIn("xformOp:transform.timeSamples", usd_out.read_text(encoding="utf-8"))

            # 6. Surface F: Headless dataset export from same World
            ds_rep = w.export_dataset(root / "dataset", episodes=2, steps_per_episode=3, write_gpb2=False)
            self.assertTrue(Path(ds_rep["episodes_jsonl"]).is_file())
            lines = Path(ds_rep["episodes_jsonl"]).read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)

    def test_pr4_world_add_domain_multiphase_and_cavity_roundtrip(self) -> None:
        """PR 4: Unified `World.add_domain` across all 12 domain kinds, `FluidMultiphase`,
        and `AcousticCavity(absorption, material)` lossless `.gauge` round-trip."""
        self._require_gauge()
        with tempfile.TemporaryDirectory(prefix="gpy_pr4_domains_") as tmp:
            root = Path(tmp)
            cello_graph = gpy.AtomicGraph(oversample=1, output_gain=0.9)
            n0 = cello_graph.node()
            cello_graph.add_capacitor(n0, 0.01)
            cello_graph.add_conductance(n0, 0.2)
            cello_graph.tap_node(n0)
            preamp_graph = {"num_nodes": 2, "oversample": 4, "outputs": [{"kind": "node", "node": 1}]}

            w = (
                World(out_dir=root, fps=30.0, duration_s=0.5, clock_strata=ClockStrata(30, 240, 48_000))
                .add_domain("rigid", "crate", pos=(0.0, 0.6, 0.0), mass=1.0, collider=Collider.box((0.1, 0.1, 0.1)))
                .add_domain("fracture", "glass", Geo.box((0.2, 0.2, 0.2)), density=2400.0, glue=40.0)
                .add_domain("cloth", "banner", Geo.grid(0.4, 0.4, 3, 3), pins=(0, 2))
                .add_domain("tet_fem", "gel", Geo.box((0.2, 0.2, 0.2)), youngs=4000.0)
                .add_domain("mpm", "snow_blob", Geo.box((0.2, 0.2, 0.2)), material=MpmSnow())
                .add_domain(
                    "fluid",
                    "tank",
                    dims=(8, 8, 8),
                    voxel=0.1,
                    multiphase=gpy.FluidMultiphase.water_air(interface_y=0.3),
                )
                .add_domain("articulation", "arm", pos=(0.0, 0.0, 0.0), initial_q=(0.1,))
                .add_domain("rod", "cable", [(0.0, 1.0, 0.0), (0.2, 0.9, 0.0), (0.4, 1.0, 0.0)], pins=(0,))
                .add_domain(
                    "cavity",
                    "chamber",
                    dims=(6, 6, 6),
                    voxel=0.25,
                    absorption=0.99,
                    material="anechoic",
                )
                .add_domain("chip", "die", axiom_mask=7, dims=(4, 4, 2), voxel=1e-4)
                .add_domain("acoustic_body", "cello", cello_graph, pos=(0.5, 0.8, 0.0), material="spruce")
                .add_domain("circuit", "preamp", preamp_graph, pos=(-0.5, 0.4, 0.0))
            )
            with self.assertRaises(ValueError):
                w.add_domain("unknown_kind", "bad")

            proj = w.to_project()
            chk = proj.check()
            self.assertTrue(chk["ok"], chk)

            gauge_text = proj.to_gauge()
            self.assertIn('multiphase="1000,1.2,0.072,0.3"', gauge_text)
            self.assertIn("absorption=0.99", gauge_text)
            self.assertIn("material=anechoic", gauge_text)

            loaded = World._from_doc_text(gauge_text, base_dir=root, out_dir=root / "reloaded")
            by_id = {d["id"]: d for d in loaded.physics_domains}
            self.assertEqual(len(by_id), 12)
            self.assertEqual(by_id["tank"].get("multiphase"), "1000,1.2,0.072,0.3")
            self.assertAlmostEqual(float(by_id["chamber"]["absorption"]), 0.99, places=6)
            self.assertEqual(by_id["chamber"].get("material"), "anechoic")


if __name__ == "__main__":
    unittest.main()
