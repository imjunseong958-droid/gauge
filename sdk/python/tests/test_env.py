"""Tests for closed-loop interactive Physical AI Env & headless dataset SDK (`kpy.env`)."""

from __future__ import annotations

import unittest

import kpy
from kpy.env import build_dataset_export_request


class TestEnvSdk(unittest.TestCase):
    def test_kerf_env_and_dataset_export_request_builders(self) -> None:
        env = kpy.KerfEnv.from_urdf(
            "<robot name='arm'/>",
            props=[kpy.EnvProp(name="box", initial_pos=(0.4, 0.2, 0.0), mass=0.8)],
            cameras=[kpy.EnvCamera(name="front", width=64, height=48)],
            diffusion=kpy.DiffusionGuide(
                prompt="clean studio robotics lab",
                reference_images=("refs/studio.png",),
            ),
            render_aovs=True,
        )
        rollout_req = env.build_rollout_request([[0.1], [0.2]])
        self.assertEqual(rollout_req["op"], "env_rollout")
        self.assertEqual(len(rollout_req["actions"]), 2)
        self.assertTrue(rollout_req["render_aovs"])

        dr = kpy.DomainRandomization(
            mass_scale=(0.8, 1.2),
            friction_scale=(0.5, 1.5),
            light_azimuth_jitter_deg=30.0,
        )
        ds_req = build_dataset_export_request(
            env.env_spec,
            "/tmp/kerf_test_ds",
            episodes=4,
            steps_per_episode=10,
            base_seed=7,
            randomization=dr,
        )
        self.assertEqual(ds_req["op"], "dataset_export")
        self.assertEqual(ds_req["episodes"], 4)
        self.assertEqual(ds_req["randomization"]["mass_scale"], [0.8, 1.2])
        self.assertTrue(ds_req["write_kpb2"])
        self.assertTrue(ds_req["write_exr"])

    def test_multimodal_sensor_specs_and_stereo_pair(self) -> None:
        ft = kpy.ForceTorqueSensor("wrist_ft", link_index=2, force_noise_std=0.05).to_spec()
        self.assertEqual(ft["link_index"], 2)
        self.assertAlmostEqual(ft["force_noise_std"], 0.05)

        tac = kpy.TactileSensor("finger_pad", link_index=2, rows=6, cols=4).to_spec()
        self.assertEqual((tac["rows"], tac["cols"]), (6, 4))

        imu = kpy.ImuSensor("torso_imu", link_index=0, gyro_bias_walk=1e-3).to_spec()
        self.assertAlmostEqual(imu["gyro_bias_walk"], 1e-3)

        lidar = kpy.LidarSensor("head_lidar", h_beams=128, v_beams=16, mount_link=1).to_spec()
        self.assertEqual(lidar["h_beams"], 128)
        self.assertEqual(lidar["mount_link"], 1)

        left, right = kpy.stereo_camera_pair(
            "stereo", eye=(0.0, 0.8, 2.0), target=(0.0, 0.3, 0.0), baseline_m=0.10
        )
        self.assertEqual(left.name, "stereo_left")
        self.assertEqual(right.name, "stereo_right")
        dx = right.eye[0] - left.eye[0]
        dz = right.eye[2] - left.eye[2]
        self.assertAlmostEqual((dx * dx + dz * dz) ** 0.5, 0.10, places=6)

        with kpy.KerfEnv.from_urdf(
            "<robot name='arm'/>",
            cameras=[left, right],
            force_torque=[kpy.ForceTorqueSensor("wrist_ft", link_index=1)],
            tactile=[kpy.TactileSensor("finger_pad", link_index=1)],
            imus=[kpy.ImuSensor("torso_imu", link_index=0)],
            lidars=[kpy.LidarSensor("head_lidar", h_beams=32, v_beams=8)],
            record_foley=True,
            foley_material="metal",
            use_worker=False,
        ) as env:
            self.assertTrue(env.env_spec["record_foley"])
            self.assertEqual(env.env_spec["foley_material"], "metal")
            self.assertEqual(len(env.env_spec["sensors"]["imus"]), 1)
            self.assertEqual(len(env.env_spec["sensors"]["lidars"]), 1)
            ds_req = build_dataset_export_request(
                env.env_spec, "/tmp/kerf_ds_9b", write_foley_wav=True
            )
            self.assertTrue(ds_req["write_foley_wav"])

        mp_env = kpy.KerfEnv.from_urdf(
            "<robot name='arm'/>",
            mpm={"dims": [8, 8, 8], "voxel_size": 0.08},
            fluid={"dims": [8, 8, 8], "voxel_size": 0.1},
            rods=[{"start": [0.0, 0.5, 0.0], "end": [0.5, 0.5, 0.0], "segments": 4}],
            field_wrangle="vec4(p0, p1, 0.0, 0.0)",
            field_params=(10.0, 2.0),
            use_worker=False,
        )
        self.assertEqual(mp_env.env_spec["mpm"]["dims"], [8, 8, 8])
        self.assertEqual(mp_env.env_spec["fluid"]["dims"], [8, 8, 8])
        self.assertEqual(len(mp_env.env_spec["rods"]), 1)
        self.assertEqual(mp_env.env_spec["field_wrangle"], "vec4(p0, p1, 0.0, 0.0)")
        self.assertEqual(mp_env.env_spec["field_params"], [10.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        vec_env = kpy.KerfVecEnv.from_urdf(
            "<robot name='arm'/>",
            batch_size=8,
            field_wrangle="vec4(0.0, p0, 0.0, 0.0)",
            field_params=(5.0,),
        )
        create_params = vec_env.build_create_params()
        self.assertEqual(create_params["batch_size"], 8)
        self.assertEqual(create_params["env"]["field_wrangle"], "vec4(0.0, p0, 0.0, 0.0)")

    def test_vec_shm_views_binary_layout_and_zero_copy_memoryview(self) -> None:
        import struct
        import tempfile
        from pathlib import Path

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
            # Pre-populate obs row 1: q=[0.25, -0.5], qd=[0.1, 0.2], ee=[1,2,3], goal=0.4, contacts=2, min_y=0.05, l2=0.3, done=1.0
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

                # Zero-copy writes through memoryview persist directly into the backing file.
                views.set_actions([[0.5, -0.25], [1.25, 0.0], [-0.75, 0.5]])

            raw = shm_path.read_bytes()
            unpacked = list(struct.unpack_from(f"<{batch_size * dof}d", raw, action_offset))
            self.assertEqual(unpacked, [0.5, -0.25, 1.25, 0.0, -0.75, 0.5])

    def test_3d_acoustic_emitter_and_wall_material_env_specs(self) -> None:
        env = kpy.KerfEnv.from_urdf(
            "<robot name='listener_bot'/>",
            props=[
                kpy.EnvProp(
                    name="partition_wall",
                    initial_pos=(0.0, 2.0, 0.0),
                    mass=0.0,
                    half_extents=(3.0, 2.0, 0.15),
                    acoustic_material="concrete",
                )
            ],
            acoustic_emitters=[
                kpy.EnvAcousticEmitter(
                    id="behind_wall_alarm",
                    position=(0.0, 1.0, -2.0),
                    velocity=(0.0, 0.0, 0.0),
                    gain=1.0,
                    freq_hz=720.0,
                )
            ],
            use_worker=False,
        )
        self.assertEqual(env.env_spec["props"][0]["acoustic_material"], "concrete")
        self.assertEqual(len(env.env_spec["acoustic_emitters"]), 1)
        em = env.env_spec["acoustic_emitters"][0]
        self.assertEqual(em["id"], "behind_wall_alarm")
        self.assertEqual(em["position"], [0.0, 1.0, -2.0])
        self.assertEqual(em["freq_hz"], 720.0)

    def test_mounted_stereo_camera_pair_and_sdk_exports(self) -> None:
        left, right = kpy.stereo_camera_pair("wrist", baseline_m=0.08, mount_link=2)
        lspec = left.to_spec()
        rspec = right.to_spec()
        self.assertEqual(lspec["mount_link"], 2)
        self.assertEqual(rspec["mount_link"], 2)
        self.assertAlmostEqual(lspec["mount_offset"]["trans"][0], -0.04, places=6)
        self.assertAlmostEqual(rspec["mount_offset"]["trans"][0], 0.04, places=6)
        cap = kpy.CoupledSolid.capsule(0.15, 0.8, position=(0.0, 0.5, 0.0)).to_spec()
        self.assertEqual(cap["shape"], {"kind": "capsule", "radius": 0.15, "length": 0.8})
        self.assertIn("env", kpy.__all__)
        self.assertIn("direct_stl", kpy.solve.__all__)


if __name__ == "__main__":
    unittest.main()
