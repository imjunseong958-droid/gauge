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


if __name__ == "__main__":
    unittest.main()
