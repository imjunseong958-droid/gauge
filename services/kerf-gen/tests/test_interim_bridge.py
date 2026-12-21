"""Unit and property tests for the pre-custom-model interim renderer and Metric-Nyquist posterior."""
import json
import math
import os
import tempfile
import unittest

from kerf_gen import interim_posterior, kpb2, models, posterior_v2
from kerf_gen.models import interim_renderer


def _stream_c(
    mode="forward",
    threshold=100.0,
    use_nyquist=True,
    speed_ratio=1.0,
    entities=None,
):
    return {
        "camera": {
            "intrinsics": {"fx": 4.5, "fy": 4.5, "cx": 4.0, "cy": 4.0, "width": 8, "height": 8},
            "world_from_camera": {"rotation_wxyz": [1.0, 0.0, 0.0, 0.0], "translation_m": [0.0, 0.0, -3.0]},
        },
        "clock": {
            "time_flicks": 0,
            "dt_flicks": 29_400_000,
            "speed_ratio": speed_ratio,
            "shot_id": "s1",
            "continuity": "continuous",
        },
        "lighting": {"lights": []},
        "entities": entities or [],
        "policy": {
            "mode": mode,
            "preserve_observed_min_precision": threshold,
            "use_metric_nyquist_gating": use_nyquist,
        },
    }


def _pack_frame_tensors(width, height, direct, footage=None, alpha=None, precision=None, anisotropy=None):
    tensors = {
        "direct_radiance": (
            {"name": "direct_radiance", "dtype": "f16", "shape": [1, height, width, 3]},
            kpb2.pack("f16", direct),
        )
    }
    if footage is not None:
        tensors["footage_rgb"] = (
            {"name": "footage_rgb", "dtype": "f16", "shape": [1, height, width, 3]},
            kpb2.pack("f16", footage),
        )
    if alpha is not None:
        tensors["footage_alpha"] = (
            {"name": "footage_alpha", "dtype": "f16", "shape": [1, height, width, 1]},
            kpb2.pack("f16", alpha),
        )
    if precision is not None:
        tensors["precision"] = (
            {"name": "precision", "dtype": "f32", "shape": [1, height, width, 1]},
            kpb2.pack("f32", precision),
        )
    if anisotropy is not None:
        tensors["anisotropy"] = (
            {"name": "anisotropy", "dtype": "f16", "shape": [1, height, width, 3]},
            kpb2.pack("f16", anisotropy),
        )
    return tensors


class InterimRendererTest(unittest.TestCase):
    def test_region_and_move_color_tag_prompt_binding(self):
        compiled, bindings = interim_renderer.bind_region_prompts(
            "rainy neon street at dusk",
            regions=[
                {"name": "hero_car", "prompt": "a vintage red coupe", "mask": "m1"},
                {"name": "pedestrian", "prompt": "a person holding an umbrella", "mask": "m2"},
            ],
            moves=[
                {"name": "hero_car", "places": [[0.2, 0.5, 0.2, 0.2]]},
                {"name": "drone", "places": [[0.7, 0.3, 0.1, 0.1]]},
            ],
        )
        self.assertIn("rainy neon street at dusk", compiled)
        self.assertIn("[red] a vintage red coupe", compiled)
        self.assertIn("[cyan] a person holding an umbrella", compiled)
        self.assertIn("[amber] drone", compiled)
        self.assertEqual(len(bindings), 3)

    def test_dilated_edit_mask_union_covers_before_and_after_clamped(self):
        boxes = interim_renderer.compute_edit_mask_boxes(
            moves=[{"name": "car", "places": [[0.5, 0.5, 0.2, 0.2], [0.95, 0.5, 0.1, 0.2]]}],
            before_moves=[{"name": "car", "places": [[0.3, 0.5, 0.2, 0.2], None]}],
            dilation=0.05,
        )
        self.assertEqual(len(boxes), 2)
        # Frame 0 union spans [0.2, 0.4, 0.6, 0.6], dilated by 0.05 -> [0.15, 0.35, 0.65, 0.65].
        self.assertEqual(boxes[0], [0.15, 0.35, 0.65, 0.65])
        # Frame 1 spans [0.90, 0.40, 1.00, 0.60], dilated and clamped to 1.0 on right edge.
        self.assertEqual(boxes[1], [0.85, 0.35, 1.0, 0.65])

    def test_offline_fallback_generates_png_and_manifest_sidecar(self):
        mod = models.load("interim")
        self.assertEqual(mod.NAME, "interim")
        folder = tempfile.mkdtemp()
        out = os.path.join(folder, "still.png")
        events = []
        mod.generate(
            {
                "prompt": "studio scene",
                "regions": [{"name": "box", "prompt": "a wooden crate", "mask": None}],
                "moves": [{"name": "box", "places": [[0.5, 0.5, 0.25, 0.25]]}],
                "guides": {},
                "size": [128, 72],
                "seconds": 1.0,
                "more": {"backend": "offline"},
            },
            out,
            lambda p, line: events.append((p, line)),
            lambda: False,
        )
        with open(out, "rb") as handle:
            self.assertEqual(handle.read(4)[1:4], b"PNG")
        sidecar_path = f"{out}.prompt.json"
        self.assertTrue(os.path.isfile(sidecar_path))
        with open(sidecar_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
        self.assertEqual(manifest["schema"], "kerf-interim-conditioning/v1")
        self.assertIn("[red] a wooden crate", manifest["compiled_prompt"])
        self.assertEqual(manifest["resolved_backend"], "offline_cue_fallback")
        self.assertEqual(events[-1][0], 1.0)


class InterimPosteriorTest(unittest.TestCase):
    def test_eigen_2x2_symmetric_recovers_diagonal_and_rotated_tensors(self):
        # Diagonal anisotropic tensor: diag(4.0, 0.25)
        lmax, lmin, ux, uy, vx, vy = interim_posterior.eigen_2x2_symmetric(4.0, 0.0, 0.25)
        self.assertAlmostEqual(lmax, 4.0, places=6)
        self.assertAlmostEqual(lmin, 0.25, places=6)
        self.assertAlmostEqual(ux * vx + uy * vy, 0.0, places=6)
        self.assertAlmostEqual(math.hypot(ux, uy), 1.0, places=6)

        # 45-degree rotated tensor with eigenvalues 2.0 and 0.1
        g11 = 0.5 * (2.0 + 0.1)
        g22 = g11
        g12 = 0.5 * (2.0 - 0.1)
        lmax, lmin, ux, uy, vx, vy = interim_posterior.eigen_2x2_symmetric(g11, g12, g22)
        self.assertAlmostEqual(lmax, 2.0, places=6)
        self.assertAlmostEqual(lmin, 0.1, places=6)
        self.assertAlmostEqual(abs(ux), math.sqrt(0.5), places=5)
        self.assertAlmostEqual(abs(uy), math.sqrt(0.5), places=5)
        self.assertAlmostEqual(ux * vx + uy * vy, 0.0, places=6)

    def test_metric_nyquist_gating_keeps_candidate_detail_under_zoom_and_anchors_low_freq(self):
        # 8x8 frame:
        # - footage is flat warm orange (0.8, 0.4, 0.2) representing stretched blurry footage
        # - direct_radiance has high-frequency checkerboard around neutral grey (0.5 +/- 0.25)
        w, h = 8, 8
        direct = []
        footage = []
        alpha = []
        precision = []
        anisotropy_zoom = []
        for y in range(h):
            for x in range(w):
                hi = 0.25 if (x + y) % 2 == 0 else -0.25
                direct.extend([0.5 + hi, 0.5 + hi, 0.5 + hi])
                footage.extend([0.8, 0.4, 0.2])
                alpha.append(1.0)
                precision.append(500.0)
                # Zoomed 4x: G = 0.0625 * I -> lam_min = 0.0625 << 1
                anisotropy_zoom.extend([0.0625, 0.0, 0.0625])

        model = posterior_v2.MODELS["kerf-interim"]()
        state = model.new_state()
        tensors = _pack_frame_tensors(w, h, direct, footage, alpha, precision, anisotropy_zoom)
        outputs, rms, said = model.step(state, _stream_c(threshold=100.0, use_nyquist=True), "continuous", (w, h), tensors)
        self.assertEqual(said["interim"]["nyquist_gated_pixels"], w * h)
        rgb = kpb2.unpack("f16", outputs[0]["data"])

        # Center pixels should preserve footage mean color (low-freq) AND keep checkerboard contrast (high-freq)!
        even_idx = (4 * w + 4) * 3
        odd_idx = (4 * w + 5) * 3
        mean_r = 0.5 * (rgb[even_idx] + rgb[odd_idx])
        mean_b = 0.5 * (rgb[even_idx + 2] + rgb[odd_idx + 2])
        contrast_r = rgb[even_idx] - rgb[odd_idx]
        self.assertAlmostEqual(mean_r, 0.8, delta=0.05)
        self.assertAlmostEqual(mean_b, 0.2, delta=0.05)
        self.assertGreater(contrast_r, 0.25, f"expected sub-Nyquist high-freq detail preserved, got {contrast_r}")

    def test_well_sampled_observed_pixels_preserve_footage_bit_for_bit_and_flush_on_cut(self):
        w, h = 4, 4
        pixels = w * h
        direct = [0.2, 0.3, 0.4] * pixels
        footage = [0.75, 0.25, 0.125] * pixels
        alpha = [1.0] * pixels
        precision = [200.0] * pixels
        # Well-sampled 1:1 footage: G = I -> lam_min = 1.0 -> bit-for-bit preservation
        anisotropy_sharp = [1.0, 0.0, 1.0] * pixels

        model = posterior_v2.MODELS["kerf-interim"]()
        state = model.new_state()
        tensors = _pack_frame_tensors(w, h, direct, footage, alpha, precision, anisotropy_sharp)
        sc = _stream_c(threshold=100.0, use_nyquist=True, entities=[{"inst_id": 7}])
        outputs, rms, said = model.step(state, sc, "continuous", (w, h), tensors)
        self.assertEqual(rms, 0.0)
        self.assertEqual(outputs[0]["data"], tensors["footage_rgb"][1])
        self.assertEqual(said["interim"]["preserved_pixels"], pixels)
        self.assertEqual(said["interim"]["nyquist_gated_pixels"], 0)
        self.assertEqual(said["interim"]["long_term_entries"], 1)

        # Cut flushes short-term state while keeping long-term entity bank.
        _, _, said_cut = model.step(state, sc, "cut", (w, h), tensors)
        self.assertTrue(said_cut["interim"]["flushed"])
        self.assertEqual(said_cut["interim"]["short_term_frames"], 1)
        self.assertEqual(said_cut["interim"]["long_term_entries"], 1)

    def test_capabilities_keeps_reference_default_first_and_advertises_interim(self):
        caps = posterior_v2.capabilities(posterior_v2.MODELS)
        names = [m["name"] for m in caps["models"]]
        self.assertEqual(names[0], "kerf-reference")
        self.assertIn("kerf-interim", names)
        interim = next(m for m in caps["models"] if m["name"] == "kerf-interim")
        for tensor_name in ("indirect_diffuse", "indirect_specular", "volume_radiance", "sss_radiance"):
            self.assertIn(tensor_name, interim["optional"])

    def test_optional_stream_a_radiative_transport_tensors_actively_composed(self):
        w, h = 4, 4
        pixels = w * h
        direct = [0.4, 0.35, 0.3] * pixels
        tensors = _pack_frame_tensors(w, h, direct)
        for name in ("indirect_diffuse", "indirect_specular", "volume_radiance", "sss_radiance"):
            tensors[name] = (
                {"name": name, "dtype": "f16", "shape": [1, h, w, 3]},
                kpb2.pack("f16", [0.05, 0.04, 0.03] * pixels),
            )
        model = posterior_v2.MODELS["kerf-interim"]()
        state = model.new_state()
        outputs, rms, said = model.step(state, _stream_c(), "cut", (w, h), tensors)
        self.assertIsNone(rms)
        self.assertEqual(outputs[0]["name"], "hdr_linear_rgb")
        self.assertEqual(
            said["interim"]["stream_a_passes"],
            ["indirect_diffuse", "indirect_specular", "volume_radiance", "sss_radiance"],
        )
        rgb = kpb2.unpack("f16", outputs[0]["data"])
        # Expected L_phys = direct (0.4, 0.35, 0.3) + 4 * (0.05, 0.04, 0.03) = (0.6, 0.51, 0.42).
        self.assertAlmostEqual(rgb[0], 0.6, delta=0.01)
        self.assertAlmostEqual(rgb[1], 0.51, delta=0.01)
        self.assertAlmostEqual(rgb[2], 0.42, delta=0.01)

    def test_differential_radiance_cascades_harmonize_adds_indirect_delta_to_footage(self):
        w, h = 4, 4
        pixels = w * h
        direct = [0.1, 0.1, 0.1] * pixels
        footage = [0.4, 0.4, 0.4] * pixels
        alpha = [1.0] * pixels
        precision = [9.0] * pixels  # K = 9 / (9 + 1) = 0.9, below lock threshold 100
        anisotropy = [1.0, 0.0, 1.0] * pixels
        tensors = _pack_frame_tensors(w, h, direct, footage, alpha, precision, anisotropy)
        # Warm bounce + fire volume delta from an inserted CG object onto real plate
        tensors["indirect_diffuse"] = (
            {"name": "indirect_diffuse", "dtype": "f16", "shape": [1, h, w, 3]},
            kpb2.pack("f16", [0.3, 0.05, 0.0] * pixels),
        )
        tensors["volume_radiance"] = (
            {"name": "volume_radiance", "dtype": "f16", "shape": [1, h, w, 3]},
            kpb2.pack("f16", [0.1, 0.05, 0.0] * pixels),
        )
        model = posterior_v2.MODELS["kerf-interim"]()
        state = model.new_state()
        outputs, _, said = model.step(
            state, _stream_c(mode="harmonize", threshold=100.0), "cut", (w, h), tensors
        )
        self.assertTrue(said["interim"]["differential_rc_harmonize"])
        rgb = kpb2.unpack("f16", outputs[0]["data"])
        # Red channel gains strong warm bounce + volume delta over neutral grey footage (0.4).
        self.assertGreater(rgb[0], 0.72)
        self.assertGreater(rgb[0] - rgb[2], 0.30)


if __name__ == "__main__":
    unittest.main()
