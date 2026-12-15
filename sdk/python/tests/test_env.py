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


if __name__ == "__main__":
    unittest.main()
