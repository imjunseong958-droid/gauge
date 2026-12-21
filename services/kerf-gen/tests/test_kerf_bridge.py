"""Unit, invariant, and training-step tests for Kerf-Bridge (Metric-Nyquist Residual Flow Posterior)."""
import math
import unittest

from kerf_gen import kpb2, posterior_v2
from kerf_gen.kerf_bridge import HAS_TORCH, KerfBridgeConfig, KerfBridgePosterior

if HAS_TORCH:
    import torch
    from kerf_gen.kerf_bridge import (
        KerfBridgeFlowMatcher,
        LogRadianceCodec,
        MetricNyquistProjector,
        pack_conditioning_tensors,
        warp_feature_backward,
    )


def _stream_c(mode="forward", threshold=100.0, use_nyquist=True):
    return {
        "camera": {
            "intrinsics": {"fx": 8.0, "fy": 8.0, "cx": 4.0, "cy": 4.0, "width": 8, "height": 8},
            "world_from_camera": {"rotation_wxyz": [1.0, 0.0, 0.0, 0.0], "translation_m": [0.0, 0.0, -3.0]},
        },
        "clock": {
            "time_flicks": 0,
            "dt_flicks": 29_400_000,
            "speed_ratio": 1.0,
            "shot_id": "s1",
            "continuity": "continuous",
        },
        "lighting": {"lights": []},
        "entities": [{"inst_id": 11}],
        "policy": {
            "mode": mode,
            "preserve_observed_min_precision": threshold,
            "use_metric_nyquist_gating": use_nyquist,
            "bridge_nfe": 2,
        },
    }


@unittest.skipUnless(HAS_TORCH, "PyTorch required for Kerf-Bridge neural tests")
class KerfBridgeMathAndTrainingTest(unittest.TestCase):
    def test_log_radiance_codec_is_invertible_over_hdr_range(self):
        hdr = torch.tensor([-2.5, 0.0, 0.01, 0.5, 1.0, 12.5, 850.0], dtype=torch.float32)
        rt = LogRadianceCodec.decode(LogRadianceCodec.encode(hdr))
        self.assertTrue(torch.allclose(hdr, rt, rtol=1e-4, atol=1e-5))

    def test_zero_init_homotopy_matches_exact_physical_base(self):
        torch.manual_seed(0)
        cfg = KerfBridgeConfig.preset("tiny")
        matcher = KerfBridgeFlowMatcher(cfg)
        matcher.eval()
        l_init = torch.rand(1, 3, 8, 8) * 3.0
        gates = matcher.projector.build_gates(None, None, (8, 8), 1, l_init.device, l_init.dtype)
        cond = pack_conditioning_tensors(LogRadianceCodec.encode(l_init), gates=gates)
        out, mem = matcher.sample_ode(l_init, cond, gates, torch.tensor([0]), steps=2)
        self.assertEqual(tuple(mem.shape), (1, cfg.mem_dim, 8, 8))
        self.assertTrue(
            torch.allclose(out, l_init, rtol=1e-5, atol=1e-5),
            f"zero-init Kerf-Bridge must equal L_init exactly, max diff={(out - l_init).abs().max().item()}",
        )

    def test_metric_nyquist_projector_enforces_hard_observed_lock_and_sub_nyquist_highpass(self):
        torch.manual_seed(42)
        cfg = KerfBridgeConfig.preset("tiny")
        matcher = KerfBridgeFlowMatcher(cfg)
        # Perturb output projection to NON-ZERO random weights so velocity is genuinely non-zero!
        with torch.no_grad():
            matcher.net.out_proj.weight.normal_(0.0, 0.3)
            matcher.net.out_proj.bias.normal_(0.0, 0.2)
        matcher.eval()

        # Left half: well-sampled observed footage (prec=500, G=I -> hard_lock=True)
        # Right half: unobserved CG region (prec=0, G=I -> free flow)
        l_init = torch.full((1, 3, 8, 8), 0.5)
        precision = torch.zeros((1, 1, 8, 8))
        precision[:, :, :, :4] = 500.0
        anisotropy = torch.zeros((1, 3, 8, 8))
        anisotropy[:, 0] = 1.0
        anisotropy[:, 2] = 1.0

        gates = matcher.projector.build_gates(
            precision, anisotropy, (8, 8), 1, l_init.device, l_init.dtype, preserve_threshold=100.0
        )
        cond = pack_conditioning_tensors(LogRadianceCodec.encode(l_init), gates=gates)
        out, _ = matcher.sample_ode(l_init, cond, gates, torch.tensor([0]), steps=2)

        left_err = (out[:, :, :, :4] - l_init[:, :, :, :4]).abs().max().item()
        right_delta = (out[:, :, :, 4:] - l_init[:, :, :, 4:]).abs().mean().item()
        self.assertLess(left_err, 1e-6, f"hard-locked observed pixels drifted by {left_err}")
        self.assertGreater(right_delta, 1e-3, f"unobserved CG pixels should flow freely: {right_delta}")

        # Sub-Nyquist zoom test: 4x zoom (G = 0.0625 * I) with high precision (500):
        # Projected velocity must have near-zero low-frequency mean while allowing high-freq residual!
        proj = MetricNyquistProjector(radius=2)
        prec_all = torch.full((1, 1, 8, 8), 500.0)
        aniso_zoom = torch.zeros((1, 3, 8, 8))
        aniso_zoom[:, 0] = 0.0625
        aniso_zoom[:, 2] = 0.0625
        gates_z = proj.build_gates(
            prec_all, aniso_zoom, (8, 8), 1, l_init.device, l_init.dtype, preserve_threshold=100.0
        )
        # Constant DC shift + checkerboard high-freq velocity
        yy, xx = torch.meshgrid(torch.arange(8), torch.arange(8), indexing="ij")
        checker = ((xx + yy) % 2 * 2 - 1).float().view(1, 1, 8, 8).expand(1, 3, 8, 8)
        v_dc = torch.ones((1, 3, 8, 8))
        v_dc_proj = proj.project_velocity(v_dc, gates_z)
        v_hi_proj = proj.project_velocity(checker, gates_z)
        self.assertLess(v_dc_proj.abs().max().item(), 1e-5, "sub-Nyquist projection must cancel DC exposure drift")
        self.assertGreater(v_hi_proj.abs().mean().item(), 0.4, "sub-Nyquist projection must pass high-freq micro-detail")

    def test_causal_backward_warp_shifts_and_masks_disocclusions(self):
        feat = torch.zeros((1, 1, 8, 8))
        feat[:, :, 4, 2] = 1.0
        # Backward flow dx = -2 shifts pixel (4, 4) to read from (4, 2)
        flow = torch.zeros((1, 2, 8, 8))
        flow[:, 0] = -2.0
        disocc = torch.zeros((1, 1, 8, 8))
        disocc[:, :, 4, 6] = 1.0
        warped = warp_feature_backward(feat, flow, disocc)
        self.assertAlmostEqual(warped[0, 0, 4, 4].item(), 1.0, places=4)
        self.assertAlmostEqual(warped[0, 0, 4, 6].item(), 0.0, places=5)

    def test_training_step_backprop_reduces_residual_flow_loss(self):
        torch.manual_seed(7)
        cfg = KerfBridgeConfig.preset("tiny")
        matcher = KerfBridgeFlowMatcher(cfg)
        opt = torch.optim.AdamW(matcher.parameters(), lr=8e-4)

        # Synthetic radiative residual task: target has crisp micro-texture residual over L_init.
        l_init = torch.full((2, 3, 8, 8), 0.6)
        yy, xx = torch.meshgrid(torch.arange(8), torch.arange(8), indexing="ij")
        micro = 0.25 * torch.sin(xx.float() * 1.3) * torch.cos(yy.float() * 1.1)
        target = torch.clamp(l_init + micro.view(1, 1, 8, 8), min=0.05)

        gates = matcher.projector.build_gates(None, None, (8, 8), 2, l_init.device, l_init.dtype)
        cond = pack_conditioning_tensors(LogRadianceCodec.encode(l_init), gates=gates)
        mode_id = torch.zeros((2,), dtype=torch.long)

        init_err = (l_init - target).abs().mean().item()
        matcher.train()
        first_loss = None
        last_loss = None
        for step in range(30):
            opt.zero_grad()
            loss, _ = matcher.compute_training_loss(
                l_init, target, cond, gates, mode_id, bridge_sigma=0.0
            )
            self.assertTrue(math.isfinite(loss.item()))
            if first_loss is None:
                first_loss = loss.item()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(matcher.parameters(), 1.0)
            opt.step()
            last_loss = loss.item()

        self.assertLess(
            last_loss,
            first_loss * 0.35,
            f"Kerf-Bridge flow matching should converge rapidly on residual micro-detail: {first_loss:.4f} -> {last_loss:.4f}",
        )
        matcher.eval()
        pred_rgb, _ = matcher.sample_ode(l_init, cond, gates, mode_id, steps=2)
        final_err = (pred_rgb - target).abs().mean().item()
        self.assertLess(
            final_err,
            init_err * 0.5,
            f"2-step ODE sample should cut target L1 error by >2x: init={init_err:.4f} -> pred={final_err:.4f}",
        )


class KerfBridgePosteriorV2ProtocolTest(unittest.TestCase):
    def test_kerf_bridge_registered_in_posterior_v2_and_locks_observed_pixels(self):
        caps = posterior_v2.capabilities(posterior_v2.MODELS)
        names = [m["name"] for m in caps["models"]]
        self.assertEqual(names[0], "kerf-reference")
        self.assertIn("kerf-bridge", names)

        w, h = 8, 8
        pixels = w * h
        direct = [0.25, 0.30, 0.35] * pixels
        ind_diff = [0.10, 0.05, 0.02] * pixels
        footage = [0.75, 0.50, 0.25] * pixels
        alpha = [1.0] * pixels
        precision = [250.0] * pixels
        anisotropy = [1.0, 0.0, 1.0] * pixels
        motion = [0.0, 0.0] * pixels

        tensors = {
            "direct_radiance": ({"name": "direct_radiance", "dtype": "f16", "shape": [1, h, w, 3]}, kpb2.pack("f16", direct)),
            "indirect_diffuse": ({"name": "indirect_diffuse", "dtype": "f16", "shape": [1, h, w, 3]}, kpb2.pack("f16", ind_diff)),
            "footage_rgb": ({"name": "footage_rgb", "dtype": "f16", "shape": [1, h, w, 3]}, kpb2.pack("f16", footage)),
            "footage_alpha": ({"name": "footage_alpha", "dtype": "f16", "shape": [1, h, w, 1]}, kpb2.pack("f16", alpha)),
            "precision": ({"name": "precision", "dtype": "f32", "shape": [1, h, w, 1]}, kpb2.pack("f32", precision)),
            "anisotropy": ({"name": "anisotropy", "dtype": "f16", "shape": [1, h, w, 3]}, kpb2.pack("f16", anisotropy)),
            "motion_bwd": ({"name": "motion_bwd", "dtype": "f16", "shape": [1, h, w, 2]}, kpb2.pack("f16", motion)),
        }

        model = KerfBridgePosterior(KerfBridgeConfig.preset("tiny"))
        state = model.new_state()
        sc = _stream_c(mode="forward", threshold=100.0)
        outputs, rms, said = model.step(state, sc, "continuous", (w, h), tensors)
        self.assertEqual(rms, 0.0)
        self.assertEqual(outputs[0]["data"], tensors["footage_rgb"][1])
        self.assertEqual(said["bridge"]["preserved_pixels"], pixels)
        self.assertEqual(said["bridge"]["short_term_frames"], 1)

        # Second continuous frame carries causal memory; cut flushes it cleanly.
        _, _, said2 = model.step(state, sc, "continuous", (w, h), tensors)
        self.assertEqual(said2["bridge"]["short_term_frames"], 2)
        _, _, said_cut = model.step(state, sc, "cut", (w, h), tensors)
        self.assertTrue(said_cut["bridge"]["flushed"])
        self.assertEqual(said_cut["bridge"]["short_term_frames"], 1)


if __name__ == "__main__":
    unittest.main()
