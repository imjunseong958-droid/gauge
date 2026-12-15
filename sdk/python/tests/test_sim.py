"""Tests for Houdini-style DOP simulation Python SDK (`kpy.sim`)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import kpy
from kpy.sim import (
    build_articulation_request,
    build_fluid_request,
    build_fracture_request,
    build_inverse_design_request,
    build_ipc_request,
    build_mpm_request,
    build_rod_request,
)


class TestSimSpecs(unittest.TestCase):
    def test_build_fracture_ipc_fluid_and_inverse_design_requests(self) -> None:
        shards = kpy.Geo.box(size=(1.2, 1.2, 1.2)).voronoi_fracture(count=4, seed=3)
        req = build_fracture_request(
            shards,
            frames=10,
            glue_strength=80.0,
            impulses=[kpy.ShardImpulse(point=(0.0, 0.0, 0.0), radius=2.0, impulse=(5000.0, 0.0, 0.0), frame=1)],
        )
        self.assertEqual(req["op"], "sim")
        self.assertEqual(req["solver"], "rbd_fracture")
        self.assertEqual(req["frames"], 10)
        self.assertEqual(len(req["impulses"]), 1)

        sheet = kpy.Geo.grid(1.2, 1.2, 4, 4).transform(translate=(0.0, 0.6, 0.0))
        ipc_req = build_ipc_request(
            sheet,
            frames=6,
            obstacles=[kpy.IpcSphere(center=(0.0, 0.0, 0.0), radius=0.45), kpy.IpcPlane(point=(0.0, -1.0, 0.0))],
        )
        self.assertEqual(ipc_req["solver"], "ipc_cloth")
        self.assertEqual(len(ipc_req["obstacles"]), 2)

        fluid_req = build_fluid_request(
            emitters=[kpy.FluidEmitter(center=(0.0, 0.4, 0.0), radius=0.3, temperature=2100.0)],
            dims=(16, 24, 16),
            frames=8,
            render=kpy.VolumeRender(width=64, height=64),
        )
        self.assertEqual(fluid_req["solver"], "smoke_fluid")
        self.assertEqual(fluid_req["dims"], [16, 24, 16])
        self.assertEqual(fluid_req["render"]["width"], 64)

        mpm_req = build_mpm_request(
            kpy.Geo.box(size=(0.5, 0.5, 0.5)).transform(translate=(0.0, 0.8, 0.0)),
            material=kpy.MpmSnow(youngs_modulus=6000.0, hardening=8.0),
            dims=(20, 20, 20),
            frames=10,
        )
        self.assertEqual(mpm_req["op"], "sim")
        self.assertEqual(mpm_req["solver"], "mpm")
        self.assertEqual(mpm_req["material"]["kind"], "snow")
        self.assertEqual(mpm_req["material"]["hardening"], 8.0)

        inv_req = build_inverse_design_request(
            kpy.Geo.box(size=(1.0, 1.0, 1.0)),
            "vec4(P.x * p3 + p0, P.y * p4 + p1, P.z * p5 + p2, 1.0)",
            optimize_params=(0, 1, 2, 3, 4, 5),
            target_centroid=(0.25, 1.0, -0.15),
            physics=kpy.InversePhysics(gravity=(0.0, -9.81, 0.0), anchor_stiffness=50.0),
        )
        self.assertEqual(inv_req["op"], "inverse_design")
        self.assertEqual(inv_req["physics"]["anchor_stiffness"], 50.0)

        art_req = build_articulation_request(
            urdf_xml="<robot name='r'/>",
            target_q=[0.5],
            frames=12,
        )
        self.assertEqual(art_req["solver"], "articulation")
        self.assertEqual(art_req["target_q"], [0.5])

        rod_req = build_rod_request(segments=8, pinned_nodes=(0,), frames=10)
        self.assertEqual(rod_req["solver"], "cosserat_rod")
        self.assertEqual(rod_req["segments"], 8)

        from kpy.sim import build_coupled_request

        coupled_req = build_coupled_request(
            solids=[kpy.CoupledSolid.cup(position=(0.0, 0.05, 0.0))],
            mpm_geo=kpy.Geo.box(size=(0.2, 0.2, 0.2)),
            frames=8,
        )
        self.assertEqual(coupled_req["solver"], "coupled")
        self.assertEqual(coupled_req["solids"][0]["shape"]["kind"], "cup")
        self.assertEqual(coupled_req["mpm"]["material"]["kind"], "liquid")

        urdf_geo = kpy.Geo.from_urdf("<robot name='r'/>", q=[0.2]).to_graph_spec()
        self.assertEqual(urdf_geo["nodes"][0]["op"], "load_urdf")

    def test_sim_report_from_json(self) -> None:
        rep = kpy.SimReport.from_json(
            {
                "solver": "rbd_fracture",
                "frames": 12,
                "fps": 24.0,
                "piece_count": 5,
                "initial_bonds": 7,
                "intact_bonds": 2,
                "broken_bonds": 5,
                "break_events": [
                    {"time_sec": 0.04, "piece_a": 0, "piece_b": 1, "anchor": [0.1, 0.2, 0.3], "impulse": 420.0}
                ],
                "min_y": -1.2,
                "max_speed": 8.5,
                "final_positions": [[0.0, -1.2, 0.0]],
                "usd_out": "/tmp/shatter.usda",
                "usd_bytes": 12345,
                "gpu_accelerated": True,
                "momentum_residual": 1e-12,
                "energy_balance_residual": 2e-11,
                "dissipated_energy": 0.04,
            }
        )
        self.assertEqual(rep.broken_bonds, 5)
        self.assertEqual(len(rep.break_events), 1)
        self.assertEqual(rep.usd_out, Path("/tmp/shatter.usda"))
        self.assertTrue(rep.gpu_accelerated)
        self.assertAlmostEqual(rep.momentum_residual or 0.0, 1e-12)
        self.assertAlmostEqual(rep.energy_balance_residual or 0.0, 2e-11)
        self.assertAlmostEqual(rep.dissipated_energy or 0.0, 0.04)

    def test_phs_gpu_vbd_dec_inverse_and_kernel_domains(self) -> None:
        from kpy.sim import build_port_hamiltonian_request

        sheet = kpy.Geo.grid(1.0, 1.0, 2, 2)
        vbd_req = build_ipc_request(sheet, use_gpu_vbd=True, vbd_iterations=16)
        self.assertTrue(vbd_req["use_gpu_vbd"])
        self.assertEqual(vbd_req["vbd_iterations"], 16)

        phs_req = build_port_hamiltonian_request(
            sheet,
            bodies=[kpy.PhsBody(position=(0.0, -0.5, 0.0), mass=1.5)],
            ports=[kpy.PhsPort.body_to_surface(0, 4, stiffness=180.0)],
            frames=8,
        )
        self.assertEqual(phs_req["solver"], "port_hamiltonian")
        self.assertEqual(phs_req["ports"][0]["a"]["kind"], "rigid_body")
        self.assertEqual(phs_req["ports"][0]["b"]["kind"], "surface_vertex")

        dec_phys = kpy.InversePhysics(
            gravity=(0.0, -9.81, 0.0),
            anchor_stiffness=40.0,
            stretch_stiffness=8.0,
            bending_stiffness=1.5,
        ).to_spec()
        self.assertEqual(dec_phys["stretch_stiffness"], 8.0)
        self.assertEqual(dec_phys["bending_stiffness"], 1.5)
        self.assertEqual(kpy.KERNEL_DOMAINS, ("image", "surface", "geometry", "audio", "field"))

        fluid_req = kpy.sim.build_fluid_request(
            emitters=[kpy.FluidEmitter(center=(0.0, 0.2, 0.0), radius=0.15)],
            field_wrangle="vec4(-P.z * p0, p1, P.x * p0, 0.0)",
            field_params=(4.0, 9.5),
        )
        self.assertEqual(fluid_req["field_wrangle"], "vec4(-P.z * p0, p1, P.x * p0, 0.0)")
        self.assertEqual(fluid_req["field_params"][:2], [4.0, 9.5])

        mpm_req = kpy.sim.build_mpm_request(
            sheet,
            field_wrangle="vec4(p0, 0.0, 0.0, 0.0)",
            field_params=(12.0,),
        )
        self.assertEqual(mpm_req["field_wrangle"], "vec4(p0, 0.0, 0.0, 0.0)")
        self.assertEqual(mpm_req["field_params"][0], 12.0)


@unittest.skipUnless(os.environ.get("KERF_BIN"), "set KERF_BIN to run live engine DOP sim tests")
class TestSimLiveEngine(unittest.TestCase):
    def test_geo_simulate_fracture_to_animated_usda(self) -> None:
        shards = kpy.Geo.box(size=(1.0, 1.0, 1.0)).voronoi_fracture(count=4, seed=7)
        with tempfile.TemporaryDirectory() as tmp_s:
            usd_path = Path(tmp_s) / "shatter.usda"
            rep = shards.simulate_fracture(
                frames=8,
                glue_strength=40.0,
                impulses=[kpy.ShardImpulse(point=(0.0, 0.0, 0.0), radius=2.5, impulse=(9000.0, 1000.0, 0.0), frame=1)],
                usd_out=usd_path,
            )
            self.assertEqual(rep.piece_count, 4)
            self.assertGreaterEqual(rep.broken_bonds, 1)
            self.assertTrue(usd_path.is_file())
            self.assertIn("xformOp:transform.timeSamples", usd_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
