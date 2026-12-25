"""Wave 6 Zero-Fake E2E Gates (Gate 8 & Gate 9):

- Gate 8a: Single unified `_worker.py` JSON-RPC worker across `Project`, `World`, `Scene3D`,
  and `GaugeEnv` (legacy `project._Worker` / `_Workers` deleted; single shared PID).
- Gate 8b: All-domain OpenUSD bake (`World.export_usd`) emitting real geometry and animation
  for RigidBody (Box/Capsule/Cup), Articulation (`SkelRoot` + `Skeleton` + `SkelAnimation`),
  Fracture (`Xform` + per-shard transforms), Cloth (`points.timeSamples`), TetFEM
  (`points.timeSamples`), CosseratRod (`BasisCurves` + `points.timeSamples`), Fluid
  (`Volume` + `.gvdb`), and MPM (`Mesh`).
- Gate 9a: `World.optimize()` on `ControlAnnotation` + `SymplecticModalAdjoint` L-BFGS
  convergence (`used_acoustic_adjoint=True`, `final_loss < initial_loss * 1e-2`).
- Gate 9b: Rayon-parallel Rust `World.export_dataset()` producing deterministic
  `meta/episodes.jsonl`, unified Flicks `meta/annotations.jsonl`, `meta/annotations_schema.json`,
  per-episode `data/episode_*.jsonl` with `timestamp_flicks`, and `.gpb2` bundles.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import gpy
from gpy import Collider, Geo, MpmLiquid, Scene3D, World, _worker, project


_TWO_LINK_URDF = """<?xml version="1.0"?>
<robot name="two_link_arm">
  <link name="base_link">
    <inertial><mass value="2.0"/><inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.02"/></inertial>
    <visual><geometry><box size="0.2 0.1 0.2"/></geometry></visual>
  </link>
  <link name="upper_arm">
    <inertial><origin xyz="0 0.2 0"/><mass value="1.0"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
    <visual><origin xyz="0 0.2 0"/><geometry><cylinder radius="0.04" length="0.4"/></geometry></visual>
  </link>
  <joint name="shoulder" type="revolute">
    <parent link="base_link"/><child link="upper_arm"/>
    <origin xyz="0 0.1 0"/><axis xyz="0 0 1"/>
    <limit lower="-1.57" upper="1.57" effort="50" velocity="10"/>
  </joint>
  <link name="forearm">
    <inertial><origin xyz="0 0.15 0"/><mass value="0.6"/><inertia ixx="0.006" ixy="0" ixz="0" iyy="0.006" iyz="0" izz="0.006"/></inertial>
    <visual><origin xyz="0 0.15 0"/><geometry><box size="0.06 0.3 0.06"/></geometry></visual>
  </link>
  <joint name="elbow" type="revolute">
    <parent link="upper_arm"/><child link="forearm"/>
    <origin xyz="0 0.4 0"/><axis xyz="0 0 1"/>
    <limit lower="-1.57" upper="1.57" effort="30" velocity="10"/>
  </joint>
</robot>
"""


def _locate_gauge() -> Path | None:
    if os.environ.get("GAUGE_BIN"):
        p = Path(os.environ["GAUGE_BIN"])
        if p.is_file():
            return p
    root = Path(__file__).resolve().parents[3]
    for rel in (
        "target/debug/gauge",
        "target/debug/gauge.exe",
        "target/release/gauge",
        "target/release/gauge.exe",
    ):
        cand = root / rel
        if cand.is_file():
            return cand
    return None


@unittest.skipUnless(_locate_gauge() is not None, "requires compiled `gauge` CLI binary")
class Wave6ZeroFakeGatesTests(unittest.TestCase):
    def setUp(self) -> None:
        self._gauge_bin = _locate_gauge()
        assert self._gauge_bin is not None
        self._env_patch = mock.patch.dict(
            os.environ,
            {
                "GAUGE_BIN": str(self._gauge_bin),
                "GAUGE_WORKER": "1",
            },
        )
        self._env_patch.start()
        os.environ.pop("GAUGE_NO_WORKER", None)
        os.environ.pop("GAUGE_WORKER_ENDPOINT", None)

    def tearDown(self) -> None:
        self._env_patch.stop()

    def test_gate8_single_worker_unification_across_project_world_scene3d_env(self) -> None:
        self.assertFalse(hasattr(project, "_Worker"), "legacy project._Worker must not exist")
        self.assertFalse(hasattr(project, "_Workers"), "legacy project._Workers must not exist")
        self.assertFalse(hasattr(project, "_workers"), "legacy project._workers must not exist")

        _worker.close_all_workers()
        try:
            with tempfile.TemporaryDirectory(prefix="gauge-gate8-worker-") as tmp:
                root = Path(tmp)

                # 1. Project surface (uses _call_project_worker + cli.exec)
                proj = gpy.Project("Gate8SingleWorker", dir=root, rate=24, size=(160, 90))
                seq = proj.sequence("main", rate=24, size=(160, 90))
                seq.solid("bg", color="#112233", track="V1", at=0.0, dur="24f")
                proj.save()

                clients_after_proj = list(_worker._registry._stdio.values())
                self.assertEqual(len(clients_after_proj), 1)
                shared_client = clients_after_proj[0]
                info = shared_client.ping()
                shared_pid = info["pid"]
                self.assertIsInstance(shared_pid, int)

                # 2. Scene3D surface (uses _gauge_ran -> cli.exec on the same worker)
                scene = Scene3D("crate")
                scene.box((0.4, 0.4, 0.4))
                glb = scene.to_glb_bytes()
                self.assertTrue(glb.startswith(b"glTF"))
                self.assertEqual(len(_worker._registry._stdio), 1)
                self.assertEqual(shared_client.pid, shared_pid)

                # 3. World + GaugeEnv surface (uses env.create_from_world on the same worker)
                w = World(out_dir=root, fps=30.0, duration_s=0.5, gravity=(0.0, -9.81, 0.0), ground_y=0.0)
                w.add_rigid("crate", pos=(0.0, 0.6, 0.0), mass=1.0, collider=Collider.box((0.1, 0.1, 0.1)))
                with w.to_env(seed=1, geode="off", glint="off") as env:
                    obs, metrics, _done = env.step([0.0] * env.dof)
                    self.assertIn("objects", obs)
                    self.assertEqual(obs["current_flicks"], 705_600_000 // 30)
                    self.assertIn("mechanical_energy", metrics)
                    self.assertIn("min_prop_y", metrics)

                self.assertEqual(
                    len(_worker._registry._stdio),
                    1,
                    "Project, Scene3D, World, and GaugeEnv must share ONE persistent worker process",
                )
                self.assertEqual(shared_client.pid, shared_pid)
        finally:
            _worker.close_all_workers()

    def test_gate8_all_domain_openusd_bake_zero_fake(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gauge-gate8-usd-") as tmp:
            root = Path(tmp)
            w = (
                World(out_dir=root, fps=30.0, duration_s=1.0, gravity=(0.0, -9.81, 0.0), ground_y=0.0, substeps=2)
                .add_rigid("pill", pos=(-0.6, 0.5, 0.0), mass=1.0, collider=Collider.capsule(0.08, 0.25))
                .add_rigid("cup_obj", pos=(0.6, 0.4, 0.0), mass=0.8, collider=Collider.cup(0.1, 0.2, 0.015))
                .add_articulation("arm", urdf=_TWO_LINK_URDF, pos=(0.0, 0.0, 0.0), q0=(0.1, -0.2))
                .add_fracture(
                    "glass_block",
                    Geo.box((0.24, 0.24, 0.24)).transform(translate=(0.0, 0.7, -0.5)),
                    glue=10.0,
                )
                .add_cloth(
                    "banner",
                    Geo.grid(0.35, 0.35, 3, 3).transform(translate=(-0.5, 0.9, -0.4)),
                    pins=(0, 2),
                )
                .add_tet_fem(
                    "gel_cube",
                    Geo.box((0.2, 0.2, 0.2)).transform(translate=(0.5, 0.6, -0.4)),
                    youngs=4000.0,
                )
                .add_rod(
                    "cable",
                    points=[(0.0, 1.0, 0.4), (0.15, 0.95, 0.4), (0.3, 0.9, 0.4), (0.45, 0.85, 0.4)],
                    radius=0.012,
                    pins=(0,),
                )
                .add_fluid("plume", dims=(6, 6, 6), voxel=0.15, origin=(-0.45, 0.0, -0.45))
                .add_emitter("smoke_src", kind="smoke", pos=(0.0, 0.2, 0.0), intensity=2.0, radius=0.15)
                .add_mpm(
                    "water_drop",
                    Geo.box((0.18, 0.18, 0.18)).transform(translate=(0.0, 0.45, 0.45)),
                    material=MpmLiquid(),
                    dims=(8, 8, 8),
                    voxel=0.08,
                    origin=(-0.32, 0.0, 0.13),
                    particle_spacing=0.06,
                )
                .add_sensor("cam0", kind="camera", pos=(0.0, 1.0, 3.0), size=(32, 24), fov=45.0)
            )

            usd_path = root / "bake" / "all_domains.usda"
            rep = w.export_usd(usd_path, frames=4, seed=3)
            self.assertTrue(usd_path.is_file())
            self.assertGreater(rep.usd_bytes, 500)

            counts = rep.domains_baked
            self.assertEqual(counts.get("rigids"), 2, f"expected 2 rigid props: {counts}")
            self.assertGreaterEqual(counts.get("articulations", 0), 1, f"missing articulation: {counts}")
            self.assertGreaterEqual(counts.get("fractures", 0), 1, f"missing fracture: {counts}")
            self.assertGreaterEqual(counts.get("fracture_shards", 0), 1, f"missing fracture shards: {counts}")
            self.assertGreaterEqual(counts.get("cloths", 0), 1, f"missing cloth: {counts}")
            self.assertGreaterEqual(counts.get("tet_fems", 0), 1, f"missing tet_fem: {counts}")
            self.assertGreaterEqual(counts.get("rods", 0), 1, f"missing rod: {counts}")
            self.assertGreaterEqual(counts.get("fluids", 0), 1, f"missing fluid: {counts}")
            self.assertGreaterEqual(counts.get("mpms", 0), 1, f"missing mpm: {counts}")
            self.assertGreaterEqual(counts.get("cameras", 0), 1, f"missing camera: {counts}")

            usda = usd_path.read_text(encoding="utf-8")
            self.assertIn("def SkelRoot ", usda)
            self.assertNotIn('def SkelRoot "world_root"', usda)
            self.assertIn("def Skeleton ", usda)
            self.assertIn("def SkelAnimation ", usda)
            self.assertIn("SkelBindingAPI", usda)
            self.assertIn("rel skel:skeleton =", usda)
            self.assertIn('interpolation = "vertex"', usda)
            self.assertIn("primvars:skel:jointIndices", usda)
            self.assertIn('def Xform "Fracture_glass_block"', usda)
            self.assertIn('def Mesh "Cloth_banner"', usda)
            self.assertIn('def Mesh "TetFem_gel_cube"', usda)
            self.assertIn('def BasisCurves "Rod_cable"', usda)
            self.assertIn("point3f[] points.timeSamples", usda)
            self.assertIn('def Volume "Fluid_plume_density"', usda)
            self.assertIn("asset filePath.timeSamples", usda)
            self.assertIn('def Mesh "Mpm_water_drop"', usda)
            self.assertIn('def Camera "Camera_cam0"', usda)

            gvdb_path = usd_path.parent / "plume_fluid.gvdb"
            self.assertTrue(gvdb_path.is_file(), f"expected sparse fluid gvdb at {gvdb_path}")
            self.assertGreater(gvdb_path.stat().st_size, 16)
            per_frame_gvdbs = sorted(usd_path.parent.glob("plume_fluid_*.gvdb"))
            self.assertGreaterEqual(
                len(per_frame_gvdbs),
                1,
                f"expected per-frame plume_fluid_*.gvdb sequence beside {usd_path}",
            )

    def test_gate9_control_annotation_symplectic_adjoint_optimize(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gauge-gate9-opt-") as tmp:
            root = Path(tmp)
            w = World(out_dir=root, fps=30.0, duration_s=1.0, gravity=(0.0, -9.81, 0.0), ground_y=0.0)
            w.annotate(
                "cello",
                "bow_contact",
                t_flicks=0,
                duration_flicks=705_600_000,
                curve=[(0, [0.05, 0.05]), (705_600_000, [0.05, 0.05])],
                interpolation="linear",
                id="bow_drive",
                curve_unit="flicks",
            )
            target_wave = [1e-4 * ((n / 23.0) ** 2) for n in range(24)]
            rep = w.optimize(
                targets={
                    "acoustic": {
                        "port": "bow_contact",
                        "modal_omega": [320.0, 740.0],
                        "modal_sigma": [8.0, 14.0],
                        "target_waveform": target_wave,
                        "steps": 24,
                        "sample_rate_hz": 48_000.0,
                    }
                },
                domain="cello",
                max_iters=40,
            )
            self.assertTrue(rep.used_acoustic_adjoint, f"expected acoustic adjoint flag: {rep}")
            self.assertEqual(rep.optimized_annotation_ids, ("bow_drive",))
            self.assertEqual(len(rep.optimized_annotations), 1)
            self.assertLess(
                rep.final_loss,
                rep.initial_loss * 1e-3,
                f"expected acoustic adjoint L-BFGS descent: init={rep.initial_loss} final={rep.final_loss}",
            )
            opt_ann = rep.optimized_annotations[0]
            self.assertEqual(opt_ann["id"], "bow_drive")
            self.assertEqual(opt_ann["value"]["kind"], "curve")

            # Coupled rollout optimize + apply_optimization roundtrip on RigidBody force control
            w_coupled = (
                World(out_dir=root, fps=30.0, duration_s=1.0, gravity=(0.0, 0.0, 0.0), ground_y=None, substeps=2)
                .add_rigid("slider", pos=(0.0, 0.5, 0.0), mass=1.0, collider=Collider.box((0.1, 0.1, 0.1)))
                .annotate("slider", "force", t_flicks=0, value=[0.5, 0.0, 0.0], id="push_slider")
            )
            rep_c = w_coupled.optimize(
                targets={"target_body_pos": {"slider": [0.35, 0.5, 0.0]}, "rollout_steps": 6},
                max_iters=20,
                geode="off",
                glint="off",
            )
            self.assertTrue(rep_c.used_coupled_multiphysics_rollout)
            self.assertLess(rep_c.final_loss, rep_c.initial_loss * 0.25)
            self.assertIn("slider", rep_c.achieved_body_pos)
            w_coupled.apply_optimization(rep_c)
            applied = [a for a in w_coupled.physics_annotations if a.get("id") == "push_slider"]
            self.assertEqual(len(applied), 1)
            self.assertGreater(applied[0]["value"]["data"][0], 1.0)

    def test_gate9_rayon_batch_dataset_export_with_flicks_annotations_and_gpb2(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gauge-gate9-ds-") as tmp:
            root = Path(tmp)
            w = (
                World(out_dir=root, fps=30.0, duration_s=1.0, gravity=(0.0, -9.81, 0.0), ground_y=0.0)
                .add_rigid(
                    "crate",
                    pos=(0.0, 0.20, 0.0),
                    vel=(0.0, -2.5, 0.0),
                    mass=1.2,
                    collider=Collider.box((0.12, 0.12, 0.12)),
                )
                .add_sensor("cam0", kind="camera", pos=(0.0, 0.8, 2.0), size=(32, 24), fov=48.0)
                .add_sensor("mic0", kind="microphone", pos=(0.0, 0.6, 1.0))
                .annotate(
                    "crate",
                    "impulse_drive",
                    t_flicks=0,
                    value=1.0,
                    interpolation="impulse",
                    id="kick_0",
                )
            )

            out_a = root / "ds_a"
            rep_a = w.export_dataset(
                out_a,
                episodes=3,
                steps_per_episode=6,
                seed=42,
                write_gpb2=True,
                write_exr=False,
                geode="off",
                glint="off",
            )
            self.assertEqual(rep_a["episodes"], 3)
            self.assertEqual(rep_a["steps_per_episode"], 6)
            self.assertGreaterEqual(rep_a["total_annotations"], 3)

            ep_meta = Path(rep_a["episodes_jsonl"])
            ann_meta = Path(rep_a["annotations_jsonl"])
            ann_arrow = Path(rep_a["annotations_arrow"])
            ann_schema = out_a / "meta" / "annotations_schema.json"
            self.assertTrue(ep_meta.is_file())
            self.assertTrue(ann_meta.is_file())
            self.assertTrue(ann_arrow.is_file())
            self.assertTrue(ann_schema.is_file())

            # Verify valid Apache Arrow IPC Stream framing (continuation 0xFFFFFFFF + EOS marker)
            arrow_bytes = ann_arrow.read_bytes()
            self.assertGreater(len(arrow_bytes), 64)
            self.assertEqual(arrow_bytes[:4], b"\xff\xff\xff\xff")
            self.assertEqual(arrow_bytes[-8:], b"\xff\xff\xff\xff\x00\x00\x00\x00")
            ep_arrow = out_a / "annotations" / "episode_000000.arrow"
            self.assertTrue(ep_arrow.is_file())
            self.assertEqual(ep_arrow.read_bytes()[:4], b"\xff\xff\xff\xff")

            ep_lines = ep_meta.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(ep_lines), 3)
            ann_lines = [json.loads(line) for line in ann_meta.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertTrue(any(rec.get("id") == "kick_0" for rec in ann_lines))
            self.assertTrue(
                any(rec.get("origin") == "auto_recorded_event" for rec in ann_lines),
                f"expected auto_recorded_event impact annotations in meta/annotations.jsonl: {ann_lines}",
            )
            self.assertTrue(all("t_flicks" in rec and "episode_index" in rec for rec in ann_lines))

            traj0 = out_a / "data" / "episode_000000.jsonl"
            self.assertTrue(traj0.is_file())
            traj_rows = [json.loads(line) for line in traj0.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(traj_rows), 6)
            self.assertTrue(all("timestamp_flicks" in row for row in traj_rows))

            gpb2_paths = rep_a.get("gpb2_paths") or []
            self.assertGreaterEqual(len(gpb2_paths), 3, f"expected >= 3 gpb2 files: {rep_a}")
            for kp in gpb2_paths:
                p = Path(kp)
                self.assertTrue(p.is_file(), f"missing gpb2 file {p}")
                raw_gpb2 = p.read_bytes()
                self.assertGreater(len(raw_gpb2), 32)
                self.assertEqual(raw_gpb2[:4], b"GPB2")

            # Determinism check: identical seed produces bit-identical metadata & annotations
            out_b = root / "ds_b"
            rep_b = w.export_dataset(
                out_b,
                episodes=3,
                steps_per_episode=6,
                seed=42,
                write_gpb2=False,
                write_exr=False,
                geode="off",
                glint="off",
            )
            self.assertEqual(
                Path(rep_a["annotations_jsonl"]).read_text(encoding="utf-8"),
                Path(rep_b["annotations_jsonl"]).read_text(encoding="utf-8"),
            )
            self.assertEqual(
                Path(rep_a["annotations_arrow"]).read_bytes(),
                Path(rep_b["annotations_arrow"]).read_bytes(),
            )


if __name__ == "__main__":
    unittest.main()
