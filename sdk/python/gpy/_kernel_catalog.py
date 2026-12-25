"""The engine's programmable kernel surface, as its catalog says it: the operators of
`kernel.fx`, the parameters of `kernel.fx`, `kernel.transition`, and `audio.kernel`, the
compiler execution domains, and every standard-library kernel.

Generated from the engine's catalog (`gauge_model::Catalog::builtin()` and
`gauge_model::kernel_stdlib::ALL`) by

    cargo run -p gauge-cli -- contract kernel --python --out sdk/python/gpy/_kernel_catalog.py

Do not edit it: `gauge.kernel` builds its public names from it, and a test of the `gauge` crate
fails while it is not what that command writes.
"""

FX = "kernel.fx@1"
"""The effect a `Kernel` is."""

TRANSITION = "kernel.transition@1"
"""The transition a `Transition` is."""

AUDIO_FX = "audio.kernel@1"
"""The effect an `AudioKernel` is."""

DOMAINS = (
    "image",
    "surface",
    "geometry",
    "audio",
    "field",
)
"""All five execution domains of Gauge's unified E-Graph/AD/WGSL kernel compiler."""

OPS = (
    "map",
    "blur",
    "unsharp",
    "bloom",
    "bokeh",
    "sdf_outline",
    "surface",
    "lut",
)
"""Each `op` of `kernel.fx`, in the engine's order."""

OPS_DOC = "Operator: `map` (2D DSL + `aux` + AOVs), `blur`, `unsharp`, `bloom`, `bokeh`, `sdf_outline`, `surface` (3D mesh DSL), or `lut` (`.cube`/`.3dl`)."
"""What the engine says of the operators."""

FX_PARAMS = (
    ("op", "enum", "map", "Operator: `map` (2D DSL + `aux` + AOVs), `blur`, `unsharp`, `bloom`, `bokeh`, `sdf_outline`, `surface` (3D mesh DSL), or `lut` (`.cube`/`.3dl`)."),
    ("stdlib", "text", "", "Stdlib kernel id (ignored when `code` is non-empty)."),
    ("code", "text", "", "Inline Kernel DSL expression returning `vec4` or `vec3`."),
    ("aux", "track", "", "Optional video track bound as `aux`/`b` for `op=map`."),
    ("file", "file", "", "LUT file for `op=lut` (`.cube` or `.3dl`)."),
    ("p0", "number", 0.0, "User parameter 0 (animatable)."),
    ("p1", "number", 0.0, "User parameter 1 (animatable)."),
    ("p2", "number", 0.0, "User parameter 2 (animatable)."),
    ("p3", "number", 0.0, "User parameter 3 (animatable)."),
    ("p4", "number", 0.0, "User parameter 4 (animatable)."),
    ("p5", "number", 0.0, "User parameter 5 (animatable)."),
    ("p6", "number", 0.0, "User parameter 6 (animatable)."),
    ("p7", "number", 0.0, "User parameter 7 (animatable)."),
    ("c0", "color", "#ffffff", "Primary tint/color parameter `c0`."),
    ("c1", "color", "#000000", "Secondary color parameter `c1`."),
    ("mix", "number", 1.0, "Dry/wet blend weight."),
)
"""Each parameter of `kernel.fx`: `(name, type, default, doc)`."""

TRANSITION_PARAMS = (
    ("stdlib", "text", "transition.dissolve", "Standard-library transition kernel id (used when `code` is empty)."),
    ("code", "text", "", "Inline Gauge Kernel DSL expression combining `a`, `b`, and progress `u`."),
    ("aux", "track", "", "Optional video track read as a third picture, `sample(aux, uv)`: a map or a matte that says where and when `b` comes in, hidden or not."),
    ("p0", "number", 0.0, "User parameter 0."),
    ("p1", "number", 0.0, "User parameter 1."),
    ("p2", "number", 0.0, "User parameter 2."),
    ("p3", "number", 0.0, "User parameter 3."),
    ("p4", "number", 0.0, "User parameter 4."),
    ("p5", "number", 0.0, "User parameter 5."),
    ("p6", "number", 0.0, "User parameter 6."),
    ("p7", "number", 0.0, "User parameter 7."),
    ("c0", "color", "#ffffff", "Primary color parameter `c0`."),
    ("c1", "color", "#000000", "Secondary color parameter `c1`."),
)
"""Each parameter of `kernel.transition`: `(name, type, default, doc)`."""

AUDIO_PARAMS = (
    ("code", "text", "vec2(left, right)", "Audio-domain Kernel DSL expression returning `vec2(l, r)` or `vec4(l, r, ...)`."),
    ("freq", "number", 440.0, "Carrier / oscillator frequency driving `freq` and `phase`."),
    ("p0", "number", 0.0, ""),
    ("p1", "number", 0.0, ""),
    ("p2", "number", 0.0, ""),
    ("p3", "number", 0.0, ""),
    ("p4", "number", 0.0, ""),
    ("p5", "number", 0.0, ""),
    ("p6", "number", 0.0, ""),
    ("p7", "number", 0.0, ""),
    ("mix", "number", 1.0, "Wet/dry blend."),
)
"""Each parameter of `audio.kernel`: `(name, type, default, doc)`."""

STDLIB = (
    (
        "optics.chromatic",
        "optics",
        "kernel.fx@1",
        "map",
        "Radial lens chromatic aberration (p0=strength, p1=edge_power).",
        (1.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "optics.depth_fog",
        "optics",
        "kernel.fx@1",
        "map",
        "Atmospheric 3D depth fog using the camera Depth AOV (p0=density, p1=near_cut, c0=fog_color).",
        (0.85, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "optics.depth_dof",
        "optics",
        "kernel.fx@1",
        "map",
        "Depth-aware circular bokeh DOF reading the camera Depth AOV (p0=focus_nearness, p1=aperture_blur).",
        (0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "optics.velocity_blur",
        "optics",
        "kernel.fx@1",
        "map",
        "Camera/object motion blur driven by the 3D Velocity AOV (p0=shutter_scale).",
        (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "optics.normal_relight",
        "optics",
        "kernel.fx@1",
        "map",
        "Screen-space 3D key relighting using the Normals AOV (p0=lx, p1=ly, p2=lz, p3=intensity, c0=light_color).",
        (0.6, -0.5, 0.8, 0.65, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "optics.depth_edge",
        "optics",
        "kernel.fx@1",
        "map",
        "3D geometric ink contour from Depth + Normal discontinuities (p0=threshold, p1=width_px, c0=ink_color).",
        (0.06, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "optics.lens_distort",
        "optics",
        "kernel.fx@1",
        "map",
        "Brown-Conrady radial barrel/pincushion lens distortion (p0=k1, p1=k2).",
        (0.18, 0.04, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "optics.film_halation",
        "optics",
        "kernel.fx@1",
        "map",
        "Warm red-orange cinema film halation bloom around bright highlights (p0=threshold, p1=strength, p2=radius).",
        (0.8, 0.45, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "optics.anamorphic_flare",
        "optics",
        "kernel.fx@1",
        "map",
        "Horizontal anamorphic cinema lens streak (p0=threshold, p1=intensity, p2=spread, c0=streak_tint).",
        (0.85, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "grade.exposure",
        "effect",
        "kernel.fx@1",
        "map",
        "Linear-light exposure & saturation grade (p0=stops, p1=saturation).",
        (0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "grade.filmic",
        "effect",
        "kernel.fx@1",
        "map",
        "ACES-inspired filmic shoulder tone curve with shadow lift and contrast (p0=exposure, p1=contrast, p2=saturation).",
        (0.0, 1.1, 1.05, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "grade.teal_orange",
        "effect",
        "kernel.fx@1",
        "map",
        "Split-tone cinema teal shadows / warm amber highlights (p0=strength).",
        (0.55, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "grade.vignette",
        "effect",
        "kernel.fx@1",
        "map",
        "Smooth physical cos^4 optical lens vignetting (p0=strength, p1=softness).",
        (0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "grade.mono_silver",
        "effect",
        "kernel.fx@1",
        "map",
        "High-contrast silver-gelatin monochrome with subtle film grain (p0=contrast, p1=grain).",
        (1.25, 0.03, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "stylize.duotone",
        "effect",
        "kernel.fx@1",
        "map",
        "Luminance duotone mapping between c1 (shadows) and c0 (highlights) (p0=contrast).",
        (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "stylize.scanlines",
        "effect",
        "kernel.fx@1",
        "map",
        "CRT horizontal scanlines with subtle RGB phosphor shimmer (p0=density, p1=strength).",
        (180.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "stylize.glitch",
        "effect",
        "kernel.fx@1",
        "map",
        "Deterministic time/audio-reactive horizontal RGB slice glitch (p0=strength, p1=bands).",
        (0.35, 18.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "transition.dissolve",
        "transition",
        "kernel.transition@1",
        None,
        "Smooth linear-light cross dissolve between a and b.",
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "transition.luma_wipe",
        "transition",
        "kernel.transition@1",
        None,
        "Luminance-keyed reveal of b through a's brightness map (p0=softness).",
        (0.18, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "transition.radial_wave",
        "transition",
        "kernel.transition@1",
        None,
        "Refractive concentric ripple transition from frame center (p0=frequency, p1=amplitude).",
        (22.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "transition.chromatic_dissolve",
        "transition",
        "kernel.transition@1",
        None,
        "Prism RGB split zoom dissolve peaking at the cut midpoint (p0=spread).",
        (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "transition.whip_blur",
        "transition",
        "kernel.transition@1",
        None,
        "Directional whip-pan slide with integrated motion blur (p0=blur_strength).",
        (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "transition.glitch_cut",
        "transition",
        "kernel.transition@1",
        None,
        "Digital horizontal RGB block-tear transition (p0=bands, p1=displacement).",
        (20.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "transition.iris_reveal",
        "transition",
        "kernel.transition@1",
        None,
        "Soft circular iris reveal from center (p0=softness).",
        (0.08, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "transition.burn_edge",
        "transition",
        "kernel.transition@1",
        None,
        "Glowing ember burn-through transition (p0=softness, c0=ember_color).",
        (0.16, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "optics.id_isolate",
        "optics",
        "kernel.fx@1",
        "map",
        "Exact O(1) 3D object/clip matte isolation via the camera Pass::Ids AOV (c0=target_id_color, p0=tolerance, p1=desat_bg, p2=dim_bg).",
        (0.025, 0.85, 0.35, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "grade.cdl",
        "effect",
        "kernel.fx@1",
        "map",
        "Exact ASC CDL primary grade for matchGrade (p0..p2=slope RGB, p3..p5=offset RGB, p6=power, p7=saturation).",
        (1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0),
    ),
    (
        "grade.basic",
        "effect",
        "kernel.fx@1",
        "map",
        "Linear-light primary grade (p0=exposure_ev, p1=contrast, p2=saturation, p3=temp, p4=tint).",
        (0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "grade.film_grain",
        "effect",
        "kernel.fx@1",
        "map",
        "Deterministic display-sRGB film grain calibrated for matchSensor (p0=amplitude, p1=size_px, p2=monochrome, p3=shadows, p4=midtones, p5=highlights).",
        (0.04, 1.0, 0.6, 1.0, 1.0, 1.0, 0.0, 0.0),
    ),
    (
        "transition.dip",
        "transition",
        "kernel.transition@1",
        None,
        "Dip through solid color between a and b (c0=dip_color).",
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "transition.wipe",
        "transition",
        "kernel.transition@1",
        None,
        "Angled soft linear wipe from a to b (p0=angle_deg, p1=softness).",
        (0.0, 0.04, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "transition.track_wipe",
        "transition",
        "kernel.transition@1",
        None,
        "Reveal of b in the order an `aux=<track>` picture's brightness gives, dark first (p0=softness, p1=invert, p2=edge_glow, c0=glow_color).",
        (0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "matte.luma",
        "effect",
        "kernel.fx@1",
        "map",
        "Luminance matte keyer modulating premultiplied RGBA by smoothstepped luma (p0=low, p1=high, p2=invert).",
        (0.05, 0.95, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "matte.track_luma",
        "effect",
        "kernel.fx@1",
        "map",
        "External track luminance matte using `aux=<track>` (p0=low, p1=high, p2=invert).",
        (0.05, 0.95, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "matte.track_alpha",
        "effect",
        "kernel.fx@1",
        "map",
        "External track alpha matte using `aux=<track>` (p0=low, p1=high, p2=invert).",
        (0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "surface.curvature_cavity",
        "surface",
        "kernel.fx@1",
        "surface",
        "DEC mean-curvature ridge highlight and cavity shading on gen=mesh (p0=strength, p1=bias, c0=ridge_color, c1=cavity_color).",
        (0.35, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "surface.rim_fresnel",
        "surface",
        "kernel.fx@1",
        "surface",
        "View-dependent Schlick Fresnel rim glow on gen=mesh (p0=power, p1=intensity, c0=rim_color).",
        (3.0, 0.65, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "surface.iridescent",
        "surface",
        "kernel.fx@1",
        "surface",
        "Thin-film interference shift driven by viewing angle, DEC curvature, and time (p0=strength, p1=frequency, p2=curvature_shift, p3=speed).",
        (0.55, 2.5, 0.25, 0.5, 0.0, 0.0, 0.0, 0.0),
    ),
)
"""Each standard-library kernel, in the engine's order: `(id, kind, fx, op, summary,
defaults)`. `kind` is `optics`, `effect`, `transition` or `surface`; `fx` the effect or
transition that runs it; `op` the `op` of `kernel.fx` it runs under (`map` on a picture,
`surface` on a `gen=mesh` clip), or None for a transition; `defaults` its `p0`..`p7` where a
document gives none."""
