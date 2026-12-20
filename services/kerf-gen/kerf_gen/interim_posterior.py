"""Training-free Anisotropic Metric-Nyquist Kalman/Wiener Posterior v2 bridge (`kerf-interim`).

Operates directly on Kerf's Posterior v2 `.kpb2` packets without any legacy model coupling
or GPU requirement. Bridges the pre-custom-model gap with mathematically principled
frequency-split posterior fusion grounded in:

- Kalman (1960) / Wiener (1949) precision-weighted linear MMSE fusion;
- Heckbert (1989) Elliptical Weighted Average (EWA) pullback metric tensor eigendecomposition
  of `anisotropy` $G = J^\top J = \begin{pmatrix} g_{11} & g_{12} \\ g_{12} & g_{22} \end{pmatrix}$.

At each pixel $p$:
- Exact $2 \times 2$ eigendecomposition of $G(p)$ yields eigenvalues $\lambda_{\max} \ge \lambda_{\min} \ge 0$
  and principal directions $\hat{u}_{\max}, \hat{u}_{\min}$.
- When $\lambda_i < 1$ (zoom-in or grazing foreshortening where one footage texel spans $>1$
  output pixels), the footage only carries signal up to the local directional Nyquist cutoff;
  its observation footprint has radius $\sigma_i = \frac{1}{2}\sqrt{\max(0, \lambda_i^{-1} - 1)}$.
- The candidate signal $c$ (`direct_radiance` or an optional external neural prior frame) and
  observation $y$ (`footage_rgb`) are split into anisotropic low-frequency bands
  $(\bar{c}_{\text{ani}}, \bar{y}_{\text{ani}})$ and sub-Nyquist high-frequency residuals.
- Low frequencies fuse by Kalman gain $K_{\text{eff}} = \alpha \frac{\Lambda}{\Lambda + \tau}$
  (zero color/exposure drift from observed footage), while high frequencies are weighted by
  directional Nyquist support $w_{\text{hi}} = \min(1, \sqrt{\lambda_{\min}})$ so zoomed or
  grazing regions retain sharp high-frequency detail from $c$ instead of blurry footage!
"""
import math
import os
import urllib.request

from . import kpb2


def eigen_2x2_symmetric(g11, g12, g22):
    """Exact eigendecomposition of symmetric 2x2 metric tensor [[g11, g12], [g12, g22]].

    Returns `(lam_max, lam_min, ux_max, uy_max, ux_min, uy_min)` with non-negative eigenvalues
    and unit-length orthogonal eigenvectors.
    """
    tr = g11 + g22
    diff = g11 - g22
    disc = math.hypot(diff, 2.0 * g12)
    lam_max = max(0.0, 0.5 * (tr + disc))
    lam_min = max(0.0, 0.5 * (tr - disc))

    if abs(g12) <= 1e-12 and abs(diff) <= 1e-12:
        return lam_max, lam_min, 1.0, 0.0, 0.0, 1.0

    # Principal eigenvector for lam_max: (lam_max - g22, g12) or (g12, lam_max - g11).
    vx1, vy1 = lam_max - g22, g12
    n1 = math.hypot(vx1, vy1)
    vx2, vy2 = g12, lam_max - g11
    n2 = math.hypot(vx2, vy2)
    if n1 >= n2 and n1 > 1e-12:
        ux, uy = vx1 / n1, vy1 / n1
    elif n2 > 1e-12:
        ux, uy = vx2 / n2, vy2 / n2
    else:
        ux, uy = 1.0, 0.0
    return lam_max, lam_min, ux, uy, -uy, ux


def _anisotropic_lowpass(buf, width, height, x, y, ux, uy, sigma_u, vx, vy, sigma_v):
    """Alias-free discrete elliptical Gaussian (Heckbert EWA) low-pass aligned with eigenvectors
    `(u, v)` and radii `(sigma_u, sigma_v)`.

    Returns the exact center pixel when both radii are negligible (`< 1e-4`), so well-sampled
    pixels (`lam_min >= 1`) incur zero smoothing error.
    """
    idx = (y * width + x) * 3
    c0, c1, c2 = buf[idx], buf[idx + 1], buf[idx + 2]
    if sigma_u < 1e-4 and sigma_v < 1e-4:
        return c0, c1, c2

    # Bound discrete kernel support while preserving exact elliptical orientation and aspect ratio.
    su = min(sigma_u, 4.0)
    sv = min(sigma_v, 4.0)
    radius = max(1, min(4, int(math.ceil(max(su, sv) * 2.0))))
    inv_2su2 = 0.5 / (su * su) if su >= 1e-4 else None
    inv_2sv2 = 0.5 / (sv * sv) if sv >= 1e-4 else None

    r_acc = 0.0
    g_acc = 0.0
    b_acc = 0.0
    w_sum = 0.0
    y0 = max(0, y - radius)
    y1 = min(height - 1, y + radius)
    x0 = max(0, x - radius)
    x1 = min(width - 1, x + radius)

    for ny in range(y0, y1 + 1):
        dy = float(ny - y)
        row_off = ny * width
        for nx in range(x0, x1 + 1):
            dx = float(nx - x)
            au = dx * ux + dy * uy
            av = dx * vx + dy * vy
            if inv_2su2 is None and abs(au) > 0.5:
                continue
            if inv_2sv2 is None and abs(av) > 0.5:
                continue
            expo = 0.0
            if inv_2su2 is not None:
                expo += au * au * inv_2su2
            if inv_2sv2 is not None:
                expo += av * av * inv_2sv2
            if expo > 9.0:
                continue
            w = math.exp(-expo)
            slot = (row_off + nx) * 3
            r_acc += w * buf[slot]
            g_acc += w * buf[slot + 1]
            b_acc += w * buf[slot + 2]
            w_sum += w

    if w_sum <= 0.0:
        return c0, c1, c2
    inv_w = 1.0 / w_sum
    return r_acc * inv_w, g_acc * inv_w, b_acc * inv_w


def _external_candidate(stream_c, width, height, direct_bytes):
    """Optional external neural prior hook (`KERF_INTERIM_POSTERIOR_ENDPOINT`).

    When configured, sends raw f16 direct_radiance bytes and expects raw f16 RGB candidate bytes
    of identical length back. Returns `None` when unset so local fusion stays zero-latency.
    """
    endpoint = os.environ.get("KERF_INTERIM_POSTERIOR_ENDPOINT", "").strip()
    if not endpoint:
        return None
    req = urllib.request.Request(
        endpoint,
        data=bytes(direct_bytes),
        headers={
            "Content-Type": "application/octet-stream",
            "X-Kerf-Width": str(width),
            "X-Kerf-Height": str(height),
            "X-Kerf-Mode": str((stream_c.get("policy") or {}).get("mode", "forward")),
        },
        method="POST",
    )
    timeout = float(os.environ.get("KERF_INTERIM_TIMEOUT", "30"))
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    expected = width * height * 6
    if len(data) != expected:
        raise ValueError(
            f"external posterior prior returned {len(data)} bytes, expected {expected}"
        )
    return kpb2.unpack("f16", data)


class InterimPosteriorModel:
    """Pre-custom-model Posterior v2 engine: Anisotropic Metric-Nyquist Kalman/Wiener Fusion."""

    NAME = "kerf-interim"
    CAPABILITIES = {
        "name": NAME,
        "about": (
            "training-free pre-custom-model posterior: anisotropic metric-Nyquist Kalman/Wiener "
            "fusion over .kpb2 precision and pullback metric G, with optional external prior hook"
        ),
        "modes": ["forward", "complete", "harmonize", "compose_4d"],
        "supported_chunk_frames": [1, 4, 8],
        "supports_two_stage_switch": False,
        "max_size": [2048, 2048],
        "required": ["direct_radiance"],
        "optional": [
            "indirect_diffuse",
            "indirect_specular",
            "volume_radiance",
            "sss_radiance",
            "footage_rgb",
            "footage_alpha",
            "precision",
            "anisotropy",
            "entity_id",
        ],
        "outputs": ["hdr_linear_rgb", "confidence"],
        "extra": {
            "state": "interim",
            "fusion": "anisotropic_metric_nyquist_kalman_wiener",
        },
    }

    def new_state(self):
        return {"short": None, "short_frames": 0, "bank": {}}

    def step(self, state, stream_c, continuity, size, tensors):
        from .posterior_v2 import Refused

        width, height = size
        pixels = width * height
        if "direct_radiance" not in tensors:
            raise Refused("the frame has no `direct_radiance`, which kerf-interim requires")

        def floats(name, channels):
            if name not in tensors:
                return None
            entry, data = tensors[name]
            if entry["shape"] != [1, height, width, channels]:
                raise Refused(f"`{name}` is not one frame of {width}×{height}")
            return kpb2.unpack(entry["dtype"], data)

        direct = floats("direct_radiance", 3)
        ext_candidate = _external_candidate(stream_c, width, height, tensors["direct_radiance"][1])
        candidate = ext_candidate if ext_candidate is not None else direct

        footage = floats("footage_rgb", 3)
        alpha = floats("footage_alpha", 1)
        precision = floats("precision", 1)
        anisotropy = floats("anisotropy", 3)
        footage_bytes = bytes(tensors["footage_rgb"][1]) if footage is not None else None

        policy = stream_c.get("policy") or {}
        threshold = policy.get("preserve_observed_min_precision")
        use_nyquist = bool(policy.get("use_metric_nyquist_gating", True))
        # Prior precision tau controls Kalman crossover K = Lambda / (Lambda + tau).
        tau = 1.0

        flushed = continuity in ("cut", "seek")
        if flushed:
            state["short"] = None
            state["short_frames"] = 0
        previous = state["short"]

        # Motion-aware temporal blend weight scales down under fast speed_ratio or cuts.
        clock = stream_c.get("clock") or {}
        speed_ratio = abs(float(clock.get("speed_ratio", 1.0)))
        temporal_alpha = 0.0 if previous is None else (0.35 if speed_ratio <= 1.5 else 0.15)

        rgb = bytearray(pixels * 6)
        confidence = []
        made = []
        observed_error = 0.0
        observed = 0
        nyquist_gated_pixels = 0

        for y in range(height):
            row_base = y * width
            for x in range(width):
                pixel = row_base + x
                at3 = pixel * 3

                lam_max = 1.0
                lam_min = 1.0
                ux, uy, vx, vy = 1.0, 0.0, 0.0, 1.0
                if anisotropy is not None:
                    g11, g12, g22 = anisotropy[at3], anisotropy[at3 + 1], anisotropy[at3 + 2]
                    if math.isfinite(g11) and math.isfinite(g12) and math.isfinite(g22):
                        lam_max, lam_min, ux, uy, vx, vy = eigen_2x2_symmetric(g11, g12, g22)

                # Sub-Nyquist regime: footage is stretched (eigenvalue < 1 along at least one axis).
                sub_nyquist = use_nyquist and anisotropy is not None and lam_min < 0.999
                prec = precision[pixel] if precision is not None else 0.0
                if not math.isfinite(prec) or prec < 0.0:
                    prec = 0.0

                preserved = (
                    threshold is not None
                    and footage is not None
                    and precision is not None
                    and prec >= threshold
                    and not sub_nyquist
                )

                if preserved:
                    rgb[pixel * 6:pixel * 6 + 6] = footage_bytes[pixel * 6:pixel * 6 + 6]
                    px_made = kpb2.unpack("f16", rgb[pixel * 6:pixel * 6 + 6])
                    made.extend(px_made)
                    confidence.append(1.0)
                    for ch in range(3):
                        slot = at3 + ch
                        if rgb[slot * 2:slot * 2 + 2] == footage_bytes[slot * 2:slot * 2 + 2]:
                            continue
                        diff = px_made[ch] - footage[slot]
                        if math.isfinite(diff):
                            observed_error += diff * diff
                    observed += 1
                    continue

                if footage is None:
                    fused = (candidate[at3], candidate[at3 + 1], candidate[at3 + 2])
                    k_eff = 0.0
                else:
                    cover = alpha[pixel] if alpha is not None else 1.0
                    cover = max(0.0, min(1.0, cover)) if math.isfinite(cover) else 0.0
                    k_gain = (prec / (prec + tau)) if precision is not None else 1.0
                    k_eff = cover * k_gain

                    if sub_nyquist and k_eff > 0.0:
                        nyquist_gated_pixels += 1
                        eps = 1e-4
                        sigma_u = 0.5 * math.sqrt(max(0.0, 1.0 / max(lam_max, eps) - 1.0))
                        sigma_v = 0.5 * math.sqrt(max(0.0, 1.0 / max(lam_min, eps) - 1.0))
                        y_low = _anisotropic_lowpass(
                            footage, width, height, x, y, ux, uy, sigma_u, vx, vy, sigma_v
                        )
                        c_low = _anisotropic_lowpass(
                            candidate, width, height, x, y, ux, uy, sigma_u, vx, vy, sigma_v
                        )
                        w_hi = min(1.0, math.sqrt(max(0.0, lam_min)))
                        k_hi = k_eff * w_hi
                        fused = tuple(
                            ((1.0 - k_eff) * c_low[ch] + k_eff * y_low[ch])
                            + ((1.0 - k_hi) * (candidate[at3 + ch] - c_low[ch])
                               + k_hi * (footage[at3 + ch] - y_low[ch]))
                            for ch in range(3)
                        )
                    else:
                        fused = tuple(
                            (1.0 - k_eff) * candidate[at3 + ch] + k_eff * footage[at3 + ch]
                            for ch in range(3)
                        )

                if temporal_alpha > 0.0:
                    # Only blend temporally on unobserved / low-precision residual weight so observed
                    # anchors stay responsive.
                    t_blend = temporal_alpha * (1.0 - k_eff)
                    fused = tuple(
                        (1.0 - t_blend) * fused[ch] + t_blend * previous[at3 + ch]
                        for ch in range(3)
                    )

                packed = kpb2.pack("f16", fused)
                rgb[pixel * 6:pixel * 6 + 6] = packed
                px_made = kpb2.unpack("f16", packed)
                made.extend(px_made)
                if precision is not None:
                    # Effective confidence scales by directional Nyquist support when sub-Nyquist.
                    nyq_factor = min(1.0, math.sqrt(max(0.0, lam_min))) if sub_nyquist else 1.0
                    confidence.append((prec / (tau + prec)) * nyq_factor)
                else:
                    confidence.append(0.0)

        if continuity not in ("drag_preview", "edit_delta"):
            state["short"] = made
            state["short_frames"] += 1
        for entity in stream_c.get("entities") or []:
            kept = state["bank"].setdefault(f"inst:{entity['inst_id']}", {"seen": 0})
            kept["seen"] += 1
        for reference in stream_c.get("paired_refs") or []:
            state["bank"].setdefault(f"ref:{reference['ref_rgb']}", {"seen": 0})["seen"] += 1

        outputs = [
            {"name": "hdr_linear_rgb", "dtype": "f16", "shape": [1, height, width, 3], "data": bytes(rgb)},
            {"name": "confidence", "dtype": "f16", "shape": [1, height, width, 1],
             "data": kpb2.pack("f16", confidence)},
        ]
        rms = None
        if threshold is not None and footage is not None and precision is not None:
            rms = math.sqrt(observed_error / (3 * observed)) if observed else 0.0
        said = {
            "interim": {
                "flushed": flushed,
                "short_term_frames": state["short_frames"],
                "long_term_entries": len(state["bank"]),
                "preserved_pixels": observed,
                "nyquist_gated_pixels": nyquist_gated_pixels,
                "external_prior": ext_candidate is not None,
            }
        }
        return outputs, rms, said
