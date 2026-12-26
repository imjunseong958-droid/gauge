"""Python authoring helpers for Gauge's programmable 4D kernel engine (`kernel.fx@1` & `kernel.transition@1`).

Follows the same dual-layer architecture as [`Scene3D`]: compute color matrices,
tone curves, FIR/Gaussian stencils, keyframes, and procedural math expressions in
Python (with optional NumPy), then compile deterministically into Gauge Kernel DSL
executed at full speed on Gauge's Rust/WGSL E-Graph-fused engine.

The operators, the parameters and the standard-library kernels are the engine's catalog's
(`_kernel_catalog`, which `gauge contract kernel --python` writes): what this module offers is
what the engine runs, and nothing it does not.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Sequence

from . import _kernel_catalog as _catalog


def _stdlib_ids(kind: str) -> tuple[str, ...]:
    """The ids of the catalog's standard-library kernels of `kind`, a family (`grade`,
    `stylize`, ...) at a time in the order the families first come, each family in the
    engine's order."""
    ids = [entry[0] for entry in _catalog.STDLIB if entry[1] == kind]
    families = list(dict.fromkeys(i.split(".", 1)[0] for i in ids))
    return tuple(i for family in families for i in ids if i.split(".", 1)[0] == family)


KERNEL_OPS: tuple[str, ...] = _catalog.OPS
"""Each `op` of `kernel.fx@1` (`Kernel.op`), as the engine's catalog lists them."""

KERNEL_DOMAINS: tuple[str, ...] = _catalog.DOMAINS
"""All five execution domains supported by Gauge's unified E-Graph/AD/WGSL kernel compiler."""

BLEND_MODES: tuple[str, ...] = (
    "normal",
    "add",
    "multiply",
    "screen",
    "overlay",
    "darken",
    "lighten",
    "difference",
    "dissolve",
    "color-burn",
    "linear-burn",
    "darker-color",
    "color-dodge",
    "lighter-color",
    "soft-light",
    "hard-light",
    "vivid-light",
    "linear-light",
    "pin-light",
    "hard-mix",
    "exclusion",
    "subtract",
    "divide",
    "hue",
    "saturation",
    "color",
    "luminosity",
)
"""All 27 CPU/GPU blend modes supported on clip `blend=`."""

STDLIB_OPTICS: tuple[str, ...] = _stdlib_ids("optics")
"""The camera-optics and 3D-AOV kernels (`optics.*`) of `kernel.fx@1` `op=map`."""

STDLIB_EFFECTS: tuple[str, ...] = _stdlib_ids("effect")
"""The grades, stylizers and mattes (`grade.*`, `stylize.*`, `matte.*`) of `kernel.fx@1` `op=map`."""

STDLIB_TRANSITIONS: tuple[str, ...] = _stdlib_ids("transition")
"""The transition kernels (`transition.*`) of `kernel.transition@1`."""

STDLIB_SURFACE: tuple[str, ...] = _stdlib_ids("surface")
"""The 3D surface shaders (`surface.*`) of `kernel.fx@1` `op=surface`, for `gen=mesh` clips."""

STDLIB_FX: tuple[str, ...] = STDLIB_OPTICS + STDLIB_EFFECTS
"""The picture kernels of `kernel.fx@1` (`op=map`): optics and effects."""

STDLIB_ALL: tuple[str, ...] = STDLIB_FX + STDLIB_TRANSITIONS
"""Every picture kernel: those of `kernel.fx@1` `op=map` and of `kernel.transition@1`. The
surface shaders, which draw on a mesh rather than on a picture, are `STDLIB_SURFACE`."""

_STDLIB_FX_SET = frozenset(STDLIB_FX)
_STDLIB_SURFACE_SET = frozenset(STDLIB_SURFACE)
_STDLIB_TRANSITION_SET = frozenset(STDLIB_TRANSITIONS)
_KERNEL_OP_SET = frozenset(KERNEL_OPS)
# What a kernel's numbers and colors are named: the parameters of each besides what picks the
# program (`op`, `stdlib`, `code`). `mix` is `kernel.fx`'s alone.
_PROGRAM_PARAMS = frozenset({"op", "stdlib", "code"})
_FX_USER_PARAMS = frozenset(p[0] for p in _catalog.FX_PARAMS) - _PROGRAM_PARAMS
_TRANSITION_USER_PARAMS = frozenset(p[0] for p in _catalog.TRANSITION_PARAMS) - _PROGRAM_PARAMS
_AUDIO_USER_PARAMS = frozenset(p[0] for p in _catalog.AUDIO_PARAMS) - frozenset({"code"})
_MAX_CONV1D_TAPS = 33


_F32_MAX = 3.4028234e38


def _f(value: float) -> str:
    """Format a finite float32-representable literal for Gauge Kernel DSL (always includes a decimal point)."""
    v = float(value)
    if not math.isfinite(v) or abs(v) > _F32_MAX:
        raise ValueError(f"non-finite or f32-overflow kernel constant: {value!r}")
    if abs(v) < 1e-12:
        return "0.0"
    s = f"{v:.7g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


def _filter_user_params(params: dict[str, Any], *, allow_mix: bool) -> dict[str, Any]:
    allowed = _FX_USER_PARAMS if allow_mix else _TRANSITION_USER_PARAMS
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise ValueError(
            f"unknown kernel parameter(s) {', '.join(unknown)}; expected subset of {sorted(allowed)}"
        )
    return {k: v for k, v in params.items() if v is not None}


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Small dense Gaussian elimination with partial pivoting (pure-Python fallback when NumPy is absent)."""
    n = len(b)
    m = [row[:] + [rhs] for row, rhs in zip(a, b)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            raise ValueError("singular tone-curve system; check for duplicate x points")
        if pivot != col:
            m[col], m[pivot] = m[pivot], m[col]
        div = m[col][col]
        for j in range(col, n + 1):
            m[col][j] /= div
        for r in range(n):
            if r == col:
                continue
            factor = m[r][col]
            if factor != 0.0:
                for j in range(col, n + 1):
                    m[r][j] -= factor * m[col][j]
    return [m[i][n] for i in range(n)]


def _fit_polynomial(xs: list[float], ys: list[float], degree: int) -> list[float]:
    """Fit least-squares polynomial coefficients `[c0, c1, ..., c_d]` (ascending powers)."""
    try:
        import numpy as np  # type: ignore[import-not-found]

        coeffs_desc = np.polyfit(np.asarray(xs, dtype=float), np.asarray(ys, dtype=float), degree)
        return [float(c) for c in reversed(coeffs_desc)]
    except ImportError:
        # Normal equations (A^T A) c = A^T y for small degree (<= 7) on [0, 1].
        m = degree + 1
        ata = [[0.0] * m for _ in range(m)]
        aty = [0.0] * m
        for x, y in zip(xs, ys):
            powers = [1.0]
            for _ in range(degree):
                powers.append(powers[-1] * x)
            for i in range(m):
                aty[i] += powers[i] * y
                for j in range(m):
                    ata[i][j] += powers[i] * powers[j]
        return _solve_linear_system(ata, aty)


def _horner_expr(var: str, coeffs_asc: Sequence[float]) -> str:
    """Emit a Horner-form polynomial expression in `var` for ascending coefficients `[c0..cd]`."""
    expr = _f(coeffs_asc[-1])
    for c in reversed(coeffs_asc[:-1]):
        expr = f"({expr} * {var} + {_f(c)})"
    return expr


@dataclass(frozen=True)
class Kernel:
    """Programmable `kernel.fx@1` specification authored from Python and executed by Rust/WGSL."""

    fx: str = _catalog.FX
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def stdlib(cls, id: str, **params: Any) -> Kernel:
        """Select one of Gauge's built-in mathematical stdlib kernels: a picture's (`optics.*`,
        `grade.*`, `stylize.*`, `matte.*`), or a mesh's surface shader (`surface.*`), which
        runs under `op=surface` on a `gen=mesh` clip and is written with it."""
        if id in _STDLIB_SURFACE_SET:
            return cls.surface(stdlib=id, **params)
        if id not in _STDLIB_FX_SET:
            raise ValueError(
                f"unknown kernel.fx stdlib `{id}`; expected one of {STDLIB_FX + STDLIB_SURFACE}"
            )
        clean = _filter_user_params(params, allow_mix=True)
        return cls(params={"stdlib": id, **clean})

    @classmethod
    def op(cls, op: str, **params: Any) -> Kernel:
        """Select one of the engine's unified operators (`KERNEL_OPS`: `map`, `blur`, `unsharp`,
        `bloom`, `bokeh`, `sdf_outline`, `surface`) with its numbers. `map` and `surface` run
        a program: `Kernel.dsl` and `Kernel.stdlib` give `map` one, `Kernel.surface` gives
        `surface` one."""
        if op not in _KERNEL_OP_SET:
            raise ValueError(f"unknown kernel.fx op `{op}`; expected one of {KERNEL_OPS}")
        clean = _filter_user_params(params, allow_mix=True)
        return cls(params={"op": op, **clean})

    @classmethod
    def surface(cls, code: str | None = None, *, stdlib: str | None = None, **params: Any) -> Kernel:
        """A 3D surface shader (`op=surface`) for a `gen=mesh` clip: inline Gauge Kernel DSL `code`
        returning `vec4` (or `vec3`) and reading the surface's `world_pos`, `normal`,
        `view_dir`, `base_color`, `roughness`, `metallic` and DEC mean `curvature`, or a
        standard-library shader (`stdlib`, one of `STDLIB_SURFACE`). Give one of the two."""
        if (code is None) == (stdlib is None):
            raise ValueError("Kernel.surface() takes DSL `code` or a `surface.*` `stdlib`: one of the two")
        clean = _filter_user_params(params, allow_mix=True)
        if stdlib is not None:
            if stdlib not in _STDLIB_SURFACE_SET:
                raise ValueError(f"unknown surface stdlib `{stdlib}`; expected one of {STDLIB_SURFACE}")
            return cls(params={"op": "surface", "stdlib": stdlib, **clean})
        src = str(code).strip()
        if not src:
            raise ValueError("Kernel.surface() requires non-empty Gauge Kernel DSL code")
        return cls(params={"op": "surface", "code": src, **clean})

    @classmethod
    def track_luma(
        cls,
        aux: str,
        *,
        low: Any = 0.05,
        high: Any = 0.95,
        invert: bool = False,
        mix: Any = 1.0,
    ) -> Kernel:
        """External track luminance matte (`matte.track_luma`) reading video track `aux`."""
        return cls.stdlib(
            "matte.track_luma",
            aux=str(aux),
            p0=low,
            p1=high,
            p2=1.0 if invert else 0.0,
            mix=mix,
        )

    @classmethod
    def track_alpha(
        cls,
        aux: str,
        *,
        low: Any = 0.0,
        high: Any = 1.0,
        invert: bool = False,
        mix: Any = 1.0,
    ) -> Kernel:
        """External track alpha matte (`matte.track_alpha`) reading video track `aux`."""
        return cls.stdlib(
            "matte.track_alpha",
            aux=str(aux),
            p0=low,
            p1=high,
            p2=1.0 if invert else 0.0,
            mix=mix,
        )

    @classmethod
    def lut(
        cls,
        file: str | Path,
        *,
        mix: Any = 1.0,
        linear: bool = False,
    ) -> Kernel:
        """Apply a `.cube` or `.3dl` 3D LUT (`kernel.fx@1 op=lut file=...`).

        By default evaluates in display/sRGB encoding (`p0=0`); set `linear=True` (`p0=1`) for
        scene-linear LUTs.
        """
        path = str(file).strip()
        if not path:
            raise ValueError("Kernel.lut() requires a non-empty `.cube` or `.3dl` file path")
        return cls.op("lut", file=path, p0=1.0 if linear else 0.0, mix=mix)

    @classmethod
    def dsl(cls, code: str, **params: Any) -> Kernel:
        """Compile an inline Gauge Kernel DSL expression (`vec4` or `vec3` result) executed on CPU/GPU."""
        src = str(code).strip()
        if not src:
            raise ValueError("Kernel.dsl() requires non-empty Gauge Kernel DSL code")
        clean = _filter_user_params(params, allow_mix=True)
        return cls(params={"code": src, **clean})

    @classmethod
    def color_matrix(
        cls,
        matrix: Sequence[Sequence[float]],
        offset: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        srgb: bool = False,
        mix: Any = 1.0,
    ) -> Kernel:
        """Compile a Python/NumPy 3×3 color matrix + RGB offset into fused premult-safe Kernel DSL."""
        rows = [[float(v) for v in row] for row in matrix]
        if len(rows) != 3 or any(len(r) != 3 for r in rows):
            raise ValueError("color_matrix expects a 3×3 matrix")
        off = [float(v) for v in offset]
        if len(off) != 3:
            raise ValueError("color_matrix offset expects 3 values (r, g, b)")
        for v in [x for r in rows for x in r] + off:
            if not math.isfinite(v):
                raise ValueError("color_matrix entries and offset must be finite")

        def _row_expr(r: list[float], b: float) -> str:
            return (
                f"({_f(r[0])} * rgb.x + {_f(r[1])} * rgb.y + {_f(r[2])} * rgb.z + {_f(b)})"
            )

        in_space = "let rgb = lin_to_srgb(raw);" if srgb else "let rgb = raw;"
        out_space = "let out_rgb = srgb_to_lin(mapped);" if srgb else "let out_rgb = mapped;"
        code = (
            "let a = clamp(color.w, 0.0, 1.0); "
            "let raw = color.xyz / max(a, 1e-6); "
            f"{in_space} "
            f"let mapped = vec3({_row_expr(rows[0], off[0])}, "
            f"{_row_expr(rows[1], off[1])}, {_row_expr(rows[2], off[2])}); "
            f"{out_space} "
            "vec4(out_rgb * a, color.w)"
        )
        return cls.dsl(code, mix=mix)

    @classmethod
    def cdl(
        cls,
        slope: Sequence[float] = (1.0, 1.0, 1.0),
        offset: Sequence[float] = (0.0, 0.0, 0.0),
        power: Sequence[float] = (1.0, 1.0, 1.0),
        saturation: float = 1.0,
        *,
        mix: Any = 1.0,
    ) -> Kernel:
        """Compile an exact 10-DoF sign-preserving ASC CDL grade into one fused Kernel DSL stage."""
        sl = [float(v) for v in slope]
        of = [float(v) for v in offset]
        pw = [float(v) for v in power]
        sat = float(saturation)
        if len(sl) != 3 or len(of) != 3 or len(pw) != 3:
            raise ValueError("cdl expects 3-element slope, offset, and power tuples")
        if any(p < 1e-6 or not math.isfinite(p) for p in pw):
            raise ValueError("cdl power values must be finite and >= 1e-6")
        if not math.isfinite(sat):
            raise ValueError("cdl saturation must be finite")

        code = (
            "let a = clamp(color.w, 0.0, 1.0); "
            "let raw = color.xyz / max(a, 1e-6); "
            f"let sop = raw * vec3({_f(sl[0])}, {_f(sl[1])}, {_f(sl[2])}) "
            f"+ vec3({_f(of[0])}, {_f(of[1])}, {_f(of[2])}); "
            f"let p = vec3({_f(pw[0])}, {_f(pw[1])}, {_f(pw[2])}); "
            "let pwr = sign(sop) * pow(abs(sop), p); "
            "let y = luma(pwr); "
            f"let out_rgb = mix(vec3(y, y, y), pwr, {_f(sat)}); "
            "vec4(out_rgb * a, color.w)"
        )
        return cls.dsl(code, mix=mix)

    @classmethod
    def tone_curve(
        cls,
        xs: Sequence[float],
        ys: Sequence[float],
        *,
        degree: int | None = None,
        srgb: bool = True,
        mix: Any = 1.0,
    ) -> Kernel:
        """Fit a smooth polynomial to `(xs, ys)` control points in Python and compile to Horner Kernel DSL.

        Extrapolates linearly above `max(max(xs), 1.0)` using the fitted derivative at that
        breakpoint so HDR highlights stay smooth and never explode.
        """
        x_list = [float(x) for x in xs]
        y_list = [float(y) for y in ys]
        if len(x_list) != len(y_list) or len(x_list) < 2:
            raise ValueError("tone_curve requires matching xs and ys with at least 2 points")
        if any(not math.isfinite(v) for v in x_list + y_list):
            raise ValueError("tone_curve points must be finite")
        deg = min(len(x_list) - 1, 5) if degree is None else int(degree)
        if not (1 <= deg <= 7) or deg >= len(x_list):
            raise ValueError(
                f"tone_curve degree must be in 1..=min(7, len(xs)-1), got {deg}"
            )
        if len(set(x_list)) <= deg:
            raise ValueError(
                f"tone_curve requires at least {deg + 1} distinct x values for degree {deg}"
            )
        coeffs = _fit_polynomial(x_list, y_list, deg)
        x_max = max(max(x_list), 1.0)
        # Slope at x = x_max for smooth HDR linear tail above x_max (clamped non-negative).
        slope_at_top = max(
            sum(k * c * (x_max ** (k - 1)) for k, c in enumerate(coeffs) if k >= 1),
            0.0,
        )
        poly_r = _horner_expr("x.x", coeffs)
        poly_g = _horner_expr("x.y", coeffs)
        poly_b = _horner_expr("x.z", coeffs)
        in_space = "let s = lin_to_srgb(max(raw, vec3(0.0)));" if srgb else "let s = max(raw, vec3(0.0));"
        out_space = (
            "let out_rgb = srgb_to_lin(max(curved, vec3(0.0)));"
            if srgb
            else "let out_rgb = max(curved, vec3(0.0));"
        )
        code = (
            "let a = clamp(color.w, 0.0, 1.0); "
            "let raw = color.xyz / max(a, 1e-6); "
            f"{in_space} "
            f"let x = clamp(s, vec3(0.0), vec3({_f(x_max)})); "
            f"let over = max(s - vec3({_f(x_max)}), vec3(0.0)); "
            f"let curved = vec3({poly_r}, {poly_g}, {poly_b}) + over * {_f(slope_at_top)}; "
            f"{out_space} "
            "vec4(out_rgb * a, color.w)"
        )
        return cls.dsl(code, mix=mix)

    @classmethod
    def conv1d(
        cls,
        weights: Sequence[float],
        *,
        axis: str | tuple[float, float] = "x",
        step_px: float = 1.0,
        normalize: bool = True,
        convolve_alpha: bool | None = None,
        mix: Any = 1.0,
    ) -> Kernel:
        """Compile an odd-length 1D FIR filter computed in Python/NumPy into an unrolled Kernel DSL stencil.

        By default (`convolve_alpha=None`), blurs (`normalize=True` and all weights >= 0) convolve
        RGBA premultiplied alpha smoothly, while sharpening/edge kernels (negative weights or
        `normalize=False`) preserve the original pixel alpha `color.w` to avoid alpha overshoot or
        accidental transparency.
        """
        w = [float(v) for v in weights]
        if not w or len(w) % 2 == 0:
            raise ValueError("conv1d requires an odd non-empty sequence of weights")
        if len(w) > _MAX_CONV1D_TAPS:
            raise ValueError(f"conv1d supports at most {_MAX_CONV1D_TAPS} taps, got {len(w)}")
        if any(not math.isfinite(v) for v in w):
            raise ValueError("conv1d weights must be finite")
        step = float(step_px)
        if not math.isfinite(step) or step <= 0.0:
            raise ValueError("conv1d step_px must be positive and finite")
        if normalize:
            total = sum(w)
            if abs(total) < 1e-12:
                raise ValueError("cannot normalize conv1d weights whose sum is zero")
            w = [v / total for v in w]

        if axis == "x":
            dx, dy = 1.0, 0.0
        elif axis == "y":
            dx, dy = 0.0, 1.0
        elif isinstance(axis, (tuple, list)) and len(axis) == 2:
            dx, dy = float(axis[0]), float(axis[1])
            if not (math.isfinite(dx) and math.isfinite(dy)) or (dx == 0.0 and dy == 0.0):
                raise ValueError("conv1d axis vector must be finite and non-zero")
        else:
            raise ValueError("conv1d axis must be 'x', 'y', or a (dx, dy) 2-tuple")

        blur_alpha = (
            convolve_alpha
            if convolve_alpha is not None
            else (normalize and all(v >= 0.0 for v in w))
        )

        half = len(w) // 2
        terms: list[str] = []
        for idx, weight in enumerate(w):
            offset = idx - half
            if abs(weight) < 1e-12:
                continue
            if offset == 0:
                terms.append(f"sample(color, uv) * {_f(weight)}")
            else:
                terms.append(f"sample(color, uv + step_uv * {_f(float(offset))}) * {_f(weight)}")
        if not terms:
            return cls.dsl("vec4(0.0, 0.0, 0.0, color.w)", mix=mix)
        accum = " + ".join(terms)
        if blur_alpha:
            code = (
                f"let step_uv = vec2({_f(dx * step)}, {_f(dy * step)}) / max(size, vec2(1.0, 1.0)); "
                f"{accum}"
            )
        else:
            code = (
                f"let step_uv = vec2({_f(dx * step)}, {_f(dy * step)}) / max(size, vec2(1.0, 1.0)); "
                f"let acc = {accum}; "
                "vec4(acc.xyz, color.w)"
            )
        return cls.dsl(code, mix=mix)

    @classmethod
    def gaussian_1d(
        cls,
        sigma_px: float,
        *,
        axis: str | tuple[float, float] = "x",
        radius: int | None = None,
        mix: Any = 1.0,
    ) -> Kernel:
        """Compute exact discrete 1D Gaussian weights in Python and compile to a Kernel DSL pass."""
        sigma = float(sigma_px)
        if not math.isfinite(sigma) or sigma <= 0.0:
            raise ValueError("gaussian_1d sigma_px must be positive and finite")
        r = min(max(int(math.ceil(3.0 * sigma)), 1), _MAX_CONV1D_TAPS // 2) if radius is None else int(radius)
        if r < 1 or 2 * r + 1 > _MAX_CONV1D_TAPS:
            raise ValueError(f"gaussian_1d radius must be in 1..={_MAX_CONV1D_TAPS // 2}")
        weights = [math.exp(-0.5 * (k / sigma) ** 2) for k in range(-r, r + 1)]
        return cls.conv1d(weights, axis=axis, step_px=1.0, normalize=True, mix=mix)


@dataclass(frozen=True)
class Transition:
    """Programmable `kernel.transition@1` specification authored from Python and executed by Rust/WGSL."""

    fx: str = _catalog.TRANSITION
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def stdlib(cls, id: str, **params: Any) -> Transition:
        """Select one of Gauge's built-in mathematical transition kernels (`transition.*`)."""
        if id not in _STDLIB_TRANSITION_SET:
            raise ValueError(
                f"unknown kernel.transition stdlib `{id}`; expected one of {STDLIB_TRANSITIONS}"
            )
        clean = _filter_user_params(params, allow_mix=False)
        return cls(params={"stdlib": id, **clean})

    @classmethod
    def dsl(cls, code: str, **params: Any) -> Transition:
        """Compile an inline Gauge Kernel DSL transition mixing `a`, `b`, and progress `u` (0..1)."""
        src = str(code).strip()
        if not src:
            raise ValueError("Transition.dsl() requires non-empty Gauge Kernel DSL code")
        clean = _filter_user_params(params, allow_mix=False)
        return cls(params={"code": src, **clean})

    @classmethod
    def dissolve(cls) -> Transition:
        return cls.stdlib("transition.dissolve")

    @classmethod
    def wipe(cls, *, angle_deg: Any = 0.0, softness: Any = 0.04) -> Transition:
        return cls.stdlib("transition.wipe", p0=angle_deg, p1=softness)

    @classmethod
    def track_wipe(
        cls,
        aux: str,
        *,
        softness: Any = 0.05,
        invert: bool = False,
        edge_glow: Any = 0.0,
        glow_color: str | None = None,
    ) -> Transition:
        """Reveal of `b` in the order the brightness of video track `aux` gives, dark first
        (`transition.track_wipe`); `edge_glow` lights the moving front in `glow_color`."""
        return cls.stdlib(
            "transition.track_wipe",
            aux=str(aux),
            p0=softness,
            p1=1.0 if invert else 0.0,
            p2=edge_glow,
            c0=glow_color,
        )

    @classmethod
    def dip(cls, *, color: str = "#000000") -> Transition:
        return cls.stdlib("transition.dip", c0=color)

    @classmethod
    def whip_blur(cls, *, strength: Any = 1.0) -> Transition:
        return cls.stdlib("transition.whip_blur", p0=strength)


@dataclass(frozen=True)
class AudioKernel:
    """Programmable `audio.kernel@1` DSP specification authored from Python and executed by Rust/WGSL."""

    fx: str = _catalog.AUDIO_FX
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def dsl(cls, code: str, **params: Any) -> AudioKernel:
        """Compile an inline Audio-domain Gauge Kernel DSL expression (`left`, `right`, `phase`, `freq`, `p0..p7`)."""
        src = str(code).strip()
        if not src:
            raise ValueError("AudioKernel.dsl() requires non-empty Gauge Kernel DSL code")
        unknown = sorted(set(params) - _AUDIO_USER_PARAMS)
        if unknown:
            raise ValueError(
                f"unknown audio.kernel parameter(s) {', '.join(unknown)}; expected subset of {sorted(_AUDIO_USER_PARAMS)}"
            )
        clean = {k: v for k, v in params.items() if v is not None}
        return cls(params={"code": src, **clean})


def compile_check(
    target: Kernel | Transition | AudioKernel | str,
    *,
    kind: str = "fx",
    gauge_bin: str | Path | None = None,
) -> dict[str, Any]:
    """Compile-check a [`Kernel`], [`Transition`], [`AudioKernel`], or raw DSL string against the real Rust `gauge` compiler.

    Pipes a minimal trackless in-memory `.gauge` document (`world -> physics` + `output`) to
    `gauge check -` without writing any files: a `Kernel` as a Layer-E `optical_op`, or on a
    Layer-P `visual_mesh` where it is a surface shader (`op=surface`), a `Transition` between two
    Layer-E cuts, or an `AudioKernel` as a Layer-E `audio_op`; an `aux` observer is declared as a
    second camera sensor. A DSL string is checked as `kind` says: `fx`, `transition`, `surface`, or
    `audio`. Raises [`gauge.DocumentError`] with the exact error message when the DSL fails to
    compile, or returns the `gauge check` JSON dict (`{"ok": True, ...}`) when valid.
    """
    import json

    from .project import DocumentError, GaugeError, Project

    if isinstance(target, str):
        if kind == "fx":
            target = Kernel.dsl(target)
        elif kind == "transition":
            target = Transition.dsl(target)
        elif kind == "surface":
            target = Kernel.surface(target)
        elif kind == "audio":
            target = AudioKernel.dsl(target)
        else:
            raise ValueError(
                f"compile_check kind must be 'fx', 'transition', 'surface', or 'audio', got {kind!r}"
            )
    elif not isinstance(target, (Kernel, Transition, AudioKernel)):
        raise TypeError("compile_check expects a Kernel, Transition, AudioKernel, or DSL code string")

    proj = Project("_kernel_check")
    seq = proj.sequence("s1", rate=24, size=(64, 64))
    dur_fl = 705_600_000
    sensors: list[dict[str, Any]] = [
        {"id": "cam", "kind": "camera", "pos": [0.0, 0.0, 2.0], "q_wxyz": [1.0, 0.0, 0.0, 0.0], "fov": 50.0}
    ]
    domains: list[dict[str, Any]] = []
    cuts: list[dict[str, Any]] = [
        {"id": "c0", "observer_id": "cam", "out_start_flicks": 0, "duration_flicks": dur_fl, "world_start_flicks": 0}
    ]
    optical_ops: list[dict[str, Any]] = []
    audio_ops: list[dict[str, Any]] = []

    def add_aux_sensor(params: dict[str, Any]) -> str | None:
        aux = params.get("aux")
        if isinstance(aux, str) and aux.strip():
            aux_id = aux.strip()
            if aux_id != "cam":
                sensors.append(
                    {
                        "id": aux_id,
                        "kind": "camera",
                        "pos": [0.0, 0.0, 2.0],
                        "q_wxyz": [1.0, 0.0, 0.0, 0.0],
                        "fov": 50.0,
                    }
                )
            return aux_id
        return None

    if isinstance(target, Kernel) and target.params.get("op") == "surface":
        shader = target.params.get("code") or target.params.get("stdlib")
        vm: dict[str, Any] = {
            "kind": "visual_mesh",
            "id": "m1",
            "pos": [0.0, 0.0, 0.0],
            "q_wxyz": [1.0, 0.0, 0.0, 0.0],
            "scale": [1.0, 1.0, 1.0],
            "asset_path": "m1.glb",
        }
        if shader is not None and str(shader).strip():
            vm["surface_shader"] = str(shader).strip()
        domains.append(vm)
    elif isinstance(target, Kernel):
        op_name = target.params.get("op")
        stdlib_id = target.params.get("stdlib")
        code = target.params.get("code")
        aux_id = add_aux_sensor(target.params)
        op_entry: dict[str, Any] = {
            "id": "op0",
            "kind": str(stdlib_id) if stdlib_id else (str(op_name) if op_name else "kernel.fx"),
        }
        if op_name is not None:
            op_entry["op"] = str(op_name)
        if code is not None:
            op_entry["code"] = str(code)
        if aux_id is not None:
            op_entry["aux"] = aux_id
        optical_ops.append(op_entry)
    elif isinstance(target, AudioKernel):
        code = target.params.get("code")
        aud_entry: dict[str, Any] = {"id": "aud0", "kind": "audio.kernel"}
        if code is not None:
            aud_entry["code"] = str(code)
        audio_ops.append(aud_entry)
    elif isinstance(target, Transition):
        code = target.params.get("code")
        stdlib_id = target.params.get("stdlib")
        aux_id = add_aux_sensor(target.params)
        c1: dict[str, Any] = {
            "id": "c1",
            "observer_id": "cam",
            "out_start_flicks": dur_fl,
            "duration_flicks": dur_fl,
            "world_start_flicks": dur_fl,
            "transition": str(stdlib_id) if stdlib_id else "dissolve",
            "transition_flicks": dur_fl // 2,
        }
        if code is not None:
            c1["transition_code"] = str(code)
        if aux_id is not None:
            c1["transition_aux"] = aux_id
        cuts.append(c1)

    seq.world = {
        "physics": {
            "gravity": [0.0, -9.81, 0.0],
            "ground_y": 0.0,
            "substeps": 4,
            "domains": domains,
            "ports": [],
            "sensors": sensors,
            "emitters": [],
            "annotations": [],
        },
        "output": {
            "cuts": cuts,
            **({"optical_ops": optical_ops} if optical_ops else {}),
            **({"audio_ops": audio_ops} if audio_ops else {}),
        },
    }

    try:
        res = proj._run_gauge(["check", "-"], input_text=proj.to_gauge(), gauge_bin=gauge_bin)
        return json.loads(res.stdout)
    except GaugeError as err:
        detail = str(err)
        # Extract structured document/kernel `errors` from JSON stdout; re-raise non-document GaugeErrors.
        for line in reversed(detail.splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    payload = json.loads(line)
                    errs = payload.get("errors")
                    if isinstance(errs, list) and errs:
                        msgs = [
                            str(e.get("message", e)) if isinstance(e, dict) else str(e)
                            for e in errs
                        ]
                        raise DocumentError("; ".join(msgs)) from err
                except json.JSONDecodeError:
                    pass
        raise
