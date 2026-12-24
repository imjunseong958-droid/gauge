"""Tests for pure-runtime closed-loop Physical AI Env SDK (`kpy.env`) lowered from `kpy.World`."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import kpy


class TestEnvSdk(unittest.TestCase):
    def test_duplicate_scene_schema_removed_and_world_to_env_params(self) -> None:
        for removed in ("EnvProp", "EnvCamera", "EnvAcousticEmitter", "sim", "posterior"):
            self.assertNotIn(removed, kpy.__all__)

        w = (
            kpy.World(fps=30.0, duration_s=1.0)
            .add_rigid("box", pos=(0.4, 0.2, 0.0), mass=0.8, collider=kpy.Collider.box((0.1, 0.1, 0.1)))
            .add_articulation("arm", urdf="<robot name='arm'/>", pos=(0.0, 0.0, 0.0))
            .add_sensor("front", kind="camera", pos=(0.0, 0.8, 2.0), size=(64, 48), fov=50.0)
            .add_sensor("wrist_ft", kind="force_torque", mount="arm")
            .add_sensor("finger_pad", kind="tactile", mount="arm")
            .add_sensor("torso_imu", kind="imu", mount="arm")
            .add_sensor("head_lidar", kind="lidar", mount="arm")
            .add_emitter("alarm", kind="acoustic", pos=(0.0, 1.0, -2.0), intensity=1.0, freq=720.0)
        )

        env = w.to_env(seed=7, render_aovs=True, action_mode="torque", geode="auto", glint="off")
        self.assertIsInstance(env, kpy.KerfEnv)
        params = env.build_create_params()
        self.assertEqual(params["seed"], 7)
        self.assertTrue(params["render_aovs"])
        self.assertEqual(params["action_mode"], "torque")
        self.assertEqual(params["geode"], "auto")
        self.assertEqual(params["glint"], "off")
        self.assertIn("frame=metric_y_up", params["doc"])
        self.assertIn("body box ", params["doc"])
        self.assertIn("articulation arm ", params["doc"])
        self.assertIn("sensor front kind=camera", params["doc"])
        self.assertIn("sensor wrist_ft kind=force_torque", params["doc"])
        self.assertIn("emitter alarm kind=acoustic_source", params["doc"])

        vec_env = w.to_vec_env(num_envs=8, seed=11, shm=True, action_mode="pd_target")
        self.assertIsInstance(vec_env, kpy.KerfVecEnv)
        vparams = vec_env.build_create_params()
        self.assertEqual(vparams["num_envs"], 8)
        self.assertEqual(vparams["seed"], 11)
        self.assertTrue(vparams["shm"])
        self.assertEqual(vparams["action_mode"], "pd_target")

        dr = kpy.DomainRandomization(
            mass_scale=(0.8, 1.2),
            friction_scale=(0.5, 1.5),
            light_azimuth_jitter_deg=30.0,
        )
        dr_spec = dr.to_spec()
        self.assertEqual(dr_spec["mass_scale"], [0.8, 1.2])
        self.assertEqual(dr_spec["friction_scale"], [0.5, 1.5])
        self.assertEqual(dr_spec["light_azimuth_jitter_deg"], 30.0)
        self.assertIn("env", kpy.__all__)
        self.assertIn("direct_stl", kpy.solve.__all__)

    def test_vec_shm_views_binary_layout_and_zero_copy_memoryview(self) -> None:
        batch_size, dof = 3, 2
        obs_stride = 2 * dof + 8
        action_offset = 64
        obs_offset = (64 + batch_size * dof * 8 + 63) & ~63
        total_bytes = obs_offset + batch_size * obs_stride * 8

        with tempfile.TemporaryDirectory(prefix="kerf_shm_test_") as tmp_s:
            shm_path = Path(tmp_s) / "vec.shm"
            buf = bytearray(total_bytes)
            struct.pack_into(
                "<4sIIIIIQQQQQ",
                buf,
                0,
                b"KVSH",
                1,
                batch_size,
                dof,
                obs_stride,
                0,
                action_offset,
                obs_offset,
                total_bytes,
                7,
                0,
            )
            row1 = [0.25, -0.5, 0.1, 0.2, 1.0, 2.0, 3.0, 0.4, 2.0, 0.05, 0.3, 1.0]
            struct.pack_into(f"<{obs_stride}d", buf, obs_offset + obs_stride * 8, *row1)
            shm_path.write_bytes(buf)

            with kpy.VecShmViews(shm_path) as views:
                self.assertEqual(views.batch_size, batch_size)
                self.assertEqual(views.dof, dof)
                self.assertEqual(views.obs_stride, obs_stride)
                self.assertEqual(views.step_seq, 7)
                self.assertEqual(len(views.actions), batch_size * dof)
                self.assertEqual(len(views.obs), batch_size * obs_stride)
                self.assertEqual(views.obs_row(1), row1)

                views.set_actions([[0.5, -0.25], [1.25, 0.0], [-0.75, 0.5]])

            raw = shm_path.read_bytes()
            unpacked = list(struct.unpack_from(f"<{batch_size * dof}d", raw, action_offset))
            self.assertEqual(unpacked, [0.5, -0.25, 1.25, 0.0, -0.75, 0.5])


if __name__ == "__main__":
    unittest.main()
