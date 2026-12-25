"""Tests for pure-runtime closed-loop Physical AI Env SDK (`gpy.env`) lowered from `gpy.World`."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import gpy


class TestEnvSdk(unittest.TestCase):
    def test_duplicate_scene_schema_removed_and_world_to_env_params(self) -> None:
        for removed in ("EnvProp", "EnvCamera", "EnvAcousticEmitter", "sim", "posterior"):
            self.assertNotIn(removed, gpy.__all__)

        w = (
            gpy.World(fps=30.0, duration_s=1.0)
            .add_rigid("box", pos=(0.4, 0.2, 0.0), mass=0.8, collider=gpy.Collider.box((0.1, 0.1, 0.1)))
            .add_articulation("arm", urdf="<robot name='arm'/>", pos=(0.0, 0.0, 0.0))
            .add_sensor("front", kind="camera", pos=(0.0, 0.8, 2.0), size=(64, 48), fov=50.0)
            .add_sensor("wrist_ft", kind="force_torque", mount="arm")
            .add_sensor("finger_pad", kind="tactile", mount="arm")
            .add_sensor("torso_imu", kind="imu", mount="arm")
            .add_sensor("head_lidar", kind="lidar", mount="arm")
            .add_emitter("alarm", kind="acoustic", pos=(0.0, 1.0, -2.0), intensity=1.0, freq=720.0)
        )

        env = w.to_env(seed=7, render_aovs=True, action_mode="torque", geode="auto", glint="off")
        self.assertIsInstance(env, gpy.GaugeEnv)
        params = env.build_create_params()
        self.assertEqual(params["seed"], 7)
        self.assertTrue(params["render_aovs"])
        self.assertEqual(params["action_mode"], "torque")
        self.assertEqual(params["geode"], "auto")
        self.assertEqual(params["glint"], "off")
        self.assertNotIn("frame=legacy_y_down", params["doc"])
        self.assertIn("  world", params["doc"])
        self.assertIn("body box ", params["doc"])
        self.assertIn("articulation arm ", params["doc"])
        self.assertIn("sensor front kind=camera", params["doc"])
        self.assertIn("sensor wrist_ft kind=force_torque", params["doc"])
        self.assertIn("emitter alarm kind=acoustic_source", params["doc"])

        vec_env = w.to_vec_env(num_envs=8, seed=11, shm=True, action_mode="pd_target", geode="off", glint="auto")
        self.assertIsInstance(vec_env, gpy.GaugeVecEnv)
        vparams = vec_env.build_create_params()
        self.assertEqual(vparams["num_envs"], 8)
        self.assertEqual(vparams["seed"], 11)
        self.assertTrue(vparams["shm"])
        self.assertEqual(vparams["action_mode"], "pd_target")
        self.assertEqual(vparams["geode"], "off")
        self.assertEqual(vparams["glint"], "auto")

        dr = gpy.DomainRandomization(
            mass_scale=(0.8, 1.2),
            friction_scale=(0.5, 1.5),
            light_azimuth_jitter_deg=30.0,
        )
        dr_spec = dr.to_spec()
        self.assertEqual(dr_spec["mass_scale"], [0.8, 1.2])
        self.assertEqual(dr_spec["friction_scale"], [0.5, 1.5])
        self.assertEqual(dr_spec["light_azimuth_jitter_deg"], 30.0)
        self.assertIn("env", gpy.__all__)
        self.assertIn("direct_stl", gpy.solve.__all__)

    def test_vec_env_geode_glint_params_worker_forwarding_and_meta_exposure(self) -> None:
        from unittest import mock

        from gpy import _worker

        # 1. GaugeVecEnv defaults match GaugeEnv (`geode="auto"`, `glint="off"`).
        default_vec = gpy.GaugeVecEnv(world_doc="gauge 1\n", num_envs=2)
        default_params = default_vec.build_create_params()
        self.assertEqual(default_params["geode"], "auto")
        self.assertEqual(default_params["glint"], "off")
        self.assertIsNone(default_vec.geode_meta)
        self.assertIsNone(default_vec.glint_meta)

        # 2. Custom geode/glint values forward through WorkerClient.env_vec_create_from_world.
        recorded: list[tuple[str, dict[str, object]]] = []

        class _FakeClient:
            def call(self, method: str, params: dict[str, object] | None = None) -> dict[str, object]:
                recorded.append((method, dict(params or {})))
                if method == "env.vec_create_from_world":
                    return {
                        "vec_id": "vec_42",
                        "dof": 3,
                        "geode": {"mode": "off", "backend": "zero_model"},
                        "glint": {"mode": "custom", "path": "/tmp/custom_glint.gmdl"},
                    }
                if method == "env.create_from_world":
                    return {
                        "env_id": "env_7",
                        "dof": 3,
                        "obs": {"time_sec": 0.0},
                        "geode": {"mode": "auto", "backend": "geode_nano"},
                        "glint": {"mode": "off"},
                    }
                return {}

        fake = _FakeClient()
        wc = object.__new__(_worker.WorkerClient)
        wc.call = fake.call  # type: ignore[method-assign]
        wc.env_vec_create_from_world(
            "gauge 1\n",
            num_envs=4,
            geode="off",
            glint="/tmp/custom_glint.gmdl",
            shm=False,
        )
        self.assertEqual(recorded[-1][0], "env.vec_create_from_world")
        self.assertEqual(recorded[-1][1]["geode"], "off")
        self.assertEqual(recorded[-1][1]["glint"], "/tmp/custom_glint.gmdl")
        self.assertEqual(recorded[-1][1]["num_envs"], 4)

        # 3. Both GaugeVecEnv and GaugeEnv expose resolved geode_meta and glint_meta properties.
        with mock.patch.object(_worker, "get_worker", return_value=fake):
            with gpy.GaugeVecEnv(
                world_doc="gauge 1\n",
                num_envs=4,
                shm=False,
                geode="off",
                glint="/tmp/custom_glint.gmdl",
            ) as vec:
                vec._ensure_session()
                self.assertEqual(vec.geode_meta, {"mode": "off", "backend": "zero_model"})
                self.assertEqual(vec.glint_meta, {"mode": "custom", "path": "/tmp/custom_glint.gmdl"})

            with gpy.GaugeEnv(world_doc="gauge 1\n", geode="auto", glint="off") as env:
                env._ensure_session()
                self.assertEqual(env.geode_meta, {"mode": "auto", "backend": "geode_nano"})
                self.assertEqual(env.glint_meta, {"mode": "off"})

    def test_sdk_pyproject_license_is_polyform_noncommercial(self) -> None:
        import tomllib

        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        self.assertEqual(data["project"]["license"], {"text": "PolyForm-Noncommercial-1.0.0"})

    def test_vec_shm_views_binary_layout_and_zero_copy_memoryview(self) -> None:
        batch_size, dof = 3, 2
        obs_stride = 2 * dof + 8
        action_offset = 64
        obs_offset = (64 + batch_size * dof * 8 + 63) & ~63
        total_bytes = obs_offset + batch_size * obs_stride * 8

        with tempfile.TemporaryDirectory(prefix="gauge_shm_test_") as tmp_s:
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

            with gpy.VecShmViews(shm_path) as views:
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
