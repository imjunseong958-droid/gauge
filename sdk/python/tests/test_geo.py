"""Tests for Houdini-style procedural `kpy.Geo` SOP/VDB/Wrangle DAG SDK."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import kpy


class TestGeoDagSpec(unittest.TestCase):
    def test_diamond_dag_deduplicates_shared_nodes(self) -> None:
        base = kpy.Geo.sphere(radius=1.0, subdivisions=2)
        left = base.transform(translate=(-0.4, 0.0, 0.0)).vdb_from_geo(0.12)
        right = base.transform(translate=(0.4, 0.0, 0.0)).vdb_from_geo(0.12)
        merged = left.vdb_union(right, blend_radius=0.15).vdb_to_geo().compute_curvature()

        spec = merged.to_graph_spec()
        ops = [n["op"] for n in spec["nodes"]]
        # Shared `base` sphere appears only once in topological DAG order.
        self.assertEqual(ops.count("seed_sphere"), 1)
        self.assertEqual(ops[-1], "compute_curvature")
        self.assertEqual(spec["output"], spec["nodes"][-1]["id"])
        self.assertIn('"op":"seed_sphere"', merged.to_json())

        # Circular 1D curve absorbed into seed_line via radius + closed.
        ring = kpy.Geo.line(points=16, closed=True, radius=0.4)
        ring_node = ring.to_graph_spec()["nodes"][0]
        self.assertEqual(ring_node["op"], "seed_line")
        self.assertTrue(ring_node["closed"])
        self.assertAlmostEqual(ring_node["radius"], 0.4)

    def test_wrangle_and_scene3d_add_geo_wire_correctly(self) -> None:
        rock = (
            kpy.Geo.box(size=(2.0, 1.5, 2.0), divs=(2, 2, 2))
            .subdivide(levels=1)
            .wrangle("P + N * (p0 * sin(P.x * 3.0))", p0=0.12)
            .voronoi_fracture(count=4, seed=9)
        )
        scene = kpy.Scene3D("procedural_scene")
        nid = scene.add_geo(rock, pos=(0.0, 1.0, 0.0), split_by="piece", name="shattered")
        self.assertEqual(nid, 0)
        self.assertEqual(scene._ops[0]["op"], "geo")
        self.assertEqual(scene._ops[0]["split_by"], "piece")
        self.assertEqual(scene._ops[0]["graph"]["nodes"][-1]["op"], "voronoi_fracture")

    def test_geo_report_parses_usd_fields(self) -> None:
        rep = kpy.GeoReport.from_json(
            {
                "usd_out": "/tmp/asset.usda",
                "usd_bytes": 4096,
                "point_count": 8,
                "prim_count": 6,
                "polygon_count": 6,
                "watertight": True,
                "euler_characteristic": 2,
                "content_hash": "0123456789abcdef",
                "piece_count": 1,
                "constraints": [],
            }
        )
        self.assertEqual(rep.usd_out, Path("/tmp/asset.usda"))
        self.assertEqual(rep.usd_bytes, 4096)


@unittest.skipUnless(os.environ.get("KERF_BIN"), "set KERF_BIN to run live engine Geo tests")
class TestGeoLiveEngine(unittest.TestCase):
    def test_a_struck_solid_rings_by_its_size_and_plays_on_a_timeline(self) -> None:
        def lowest(scale: float) -> float:
            bar = kpy.Geo.box(size=(0.2 * scale, 0.01 * scale, 0.03 * scale))
            hits = bar.strike(
                (0.0, 1.0, 0.0),
                {"point": (0.09, 1.0, 0.0), "time_sec": 0.5, "contact_ms": 1.0},
                material="metal",
            )
            self.assertEqual([h["kind"] for h in hits], ["struck", "struck"])
            return float(hits[0]["modes"][0]["freq_hz"])

        self.assertAlmostEqual(lowest(1.0) / lowest(2.0), 2.0, places=5)

    def test_inspect_and_save_fractured_vdb_asset(self) -> None:
        asset = (
            kpy.Geo.sphere(radius=1.0, subdivisions=2)
            .wrangle("P + N * (p0 * sin(P.x * 4.0) * cos(P.z * 4.0))", p0=0.12)
            .vdb_from_geo(0.15)
            .vdb_smooth(iterations=1, strength=0.4)
            .vdb_to_geo()
            .voronoi_fracture(count=4, seed=42)
        )
        rep = asset.inspect()
        self.assertEqual(rep.piece_count, 4)
        self.assertGreater(rep.polygon_count, 40)
        self.assertGreaterEqual(len(rep.constraints), 3)

        with tempfile.TemporaryDirectory() as tmp_s:
            out_glb = Path(tmp_s) / "asset.glb"
            out_usda = Path(tmp_s) / "asset.usda"
            saved = asset.save(out_glb, usd_out=out_usda, split_by="piece")
            self.assertTrue(out_glb.is_file())
            self.assertTrue(out_usda.is_file())
            self.assertGreater(saved.bytes, 1000)
            self.assertGreater(saved.usd_bytes, 1000)
            self.assertTrue(out_usda.read_text(encoding="utf-8").startswith("#usda 1.0"))
            doc = kpy.read_glb(out_glb)
            self.assertEqual(len(doc.meshes()), 4)


if __name__ == "__main__":
    unittest.main()
