//! Metadata registry for the standard-library programmable kernels (`kernel.fx` /
//! `kernel.transition` `stdlib="..."`).
//!
//! Kept in `gauge-model` with zero heavy dependencies so project validation, language reference,
//! MCP discovery (`look`), and the editor Inspector share a single source of truth. Exact 1-to-1
//! parity with `gauge_kernel::stdlib::ALL` is enforced by tests in `gauge-compose`.

use crate::catalog::Area;

/// All five execution domains supported by Gauge's unified E-Graph/AD/WGSL kernel compiler.
pub const DOMAINS: [&str; 5] = ["image", "surface", "geometry", "audio", "field"];

/// Which slot a standard-library kernel is intended for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelStdlibKind {
    /// Camera-attached 3D AOV optical filter (`depth`, `normal`, `velocity`, `ids`, lens optics).
    Optics,
    /// Pointwise or spatial clip/camera grade, matte, or stylizer.
    Effect,
    /// Binary transition mixing outgoing `a` and incoming `b` by progress `u`.
    Transition,
    /// 3D manifold surface shader (`kernel.fx@1 op=surface` on `gen=mesh` clips).
    Surface,
}

impl KernelStdlibKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Optics => "optics",
            Self::Effect => "effect",
            Self::Transition => "transition",
            Self::Surface => "surface",
        }
    }

    pub const fn host_fx(self) -> &'static str {
        match self {
            Self::Optics | Self::Effect | Self::Surface => "kernel.fx@1",
            Self::Transition => "kernel.transition@1",
        }
    }
}

/// Pure static descriptor for one standard-library kernel.
#[derive(Clone, Copy, Debug)]
pub struct KernelStdlibEntry {
    pub id: &'static str,
    pub kind: KernelStdlibKind,
    pub summary: &'static str,
    pub defaults: [f32; 8],
}

impl KernelStdlibEntry {
    pub fn area(&self) -> Area {
        match self.kind {
            KernelStdlibKind::Transition => Area::Edit,
            KernelStdlibKind::Optics | KernelStdlibKind::Surface => Area::Vfx,
            KernelStdlibKind::Effect => match self.id.split('.').next().unwrap_or_default() {
                "grade" => Area::Color,
                _ => Area::Vfx,
            },
        }
    }
}

/// Look up a standard-library kernel entry by id.
pub fn get(id: &str) -> Option<&'static KernelStdlibEntry> {
    ALL.iter().find(|entry| entry.id == id)
}

/// Every standard-library programmable kernel (order and defaults match `gauge_kernel::stdlib::ALL`).
pub const ALL: &[KernelStdlibEntry] = &[
    KernelStdlibEntry {
        id: "optics.chromatic",
        kind: KernelStdlibKind::Optics,
        summary: "Radial lens chromatic aberration (p0=strength, p1=edge_power).",
        defaults: [1.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "optics.depth_fog",
        kind: KernelStdlibKind::Optics,
        summary: "Atmospheric 3D depth fog using the camera Depth AOV (p0=density, p1=near_cut, c0=fog_color).",
        defaults: [0.85, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "optics.depth_dof",
        kind: KernelStdlibKind::Optics,
        summary: "Depth-aware circular bokeh DOF reading the camera Depth AOV (p0=focus_nearness, p1=aperture_blur).",
        defaults: [0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "optics.velocity_blur",
        kind: KernelStdlibKind::Optics,
        summary: "Camera/object motion blur driven by the 3D Velocity AOV (p0=shutter_scale).",
        defaults: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "optics.normal_relight",
        kind: KernelStdlibKind::Optics,
        summary: "Screen-space 3D key relighting using the Normals AOV (p0=lx, p1=ly, p2=lz, p3=intensity, c0=light_color).",
        defaults: [0.6, -0.5, 0.8, 0.65, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "optics.depth_edge",
        kind: KernelStdlibKind::Optics,
        summary: "3D geometric ink contour from Depth + Normal discontinuities (p0=threshold, p1=width_px, c0=ink_color).",
        defaults: [0.06, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "optics.lens_distort",
        kind: KernelStdlibKind::Optics,
        summary: "Brown-Conrady radial barrel/pincushion lens distortion (p0=k1, p1=k2).",
        defaults: [0.18, 0.04, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "optics.film_halation",
        kind: KernelStdlibKind::Optics,
        summary: "Warm red-orange cinema film halation bloom around bright highlights (p0=threshold, p1=strength, p2=radius).",
        defaults: [0.8, 0.45, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "optics.anamorphic_flare",
        kind: KernelStdlibKind::Optics,
        summary: "Horizontal anamorphic cinema lens streak (p0=threshold, p1=intensity, p2=spread, c0=streak_tint).",
        defaults: [0.85, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "grade.exposure",
        kind: KernelStdlibKind::Effect,
        summary: "Linear-light exposure & saturation grade (p0=stops, p1=saturation).",
        defaults: [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "grade.filmic",
        kind: KernelStdlibKind::Effect,
        summary: "ACES-inspired filmic shoulder tone curve with shadow lift and contrast (p0=exposure, p1=contrast, p2=saturation).",
        defaults: [0.0, 1.1, 1.05, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "grade.teal_orange",
        kind: KernelStdlibKind::Effect,
        summary: "Split-tone cinema teal shadows / warm amber highlights (p0=strength).",
        defaults: [0.55, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "grade.vignette",
        kind: KernelStdlibKind::Effect,
        summary: "Smooth physical cos^4 optical lens vignetting (p0=strength, p1=softness).",
        defaults: [0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "grade.mono_silver",
        kind: KernelStdlibKind::Effect,
        summary: "High-contrast silver-gelatin monochrome with subtle film grain (p0=contrast, p1=grain).",
        defaults: [1.25, 0.03, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "stylize.duotone",
        kind: KernelStdlibKind::Effect,
        summary: "Luminance duotone mapping between c1 (shadows) and c0 (highlights) (p0=contrast).",
        defaults: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "stylize.scanlines",
        kind: KernelStdlibKind::Effect,
        summary: "CRT horizontal scanlines with subtle RGB phosphor shimmer (p0=density, p1=strength).",
        defaults: [180.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "stylize.glitch",
        kind: KernelStdlibKind::Effect,
        summary: "Deterministic time/audio-reactive horizontal RGB slice glitch (p0=strength, p1=bands).",
        defaults: [0.35, 18.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "transition.dissolve",
        kind: KernelStdlibKind::Transition,
        summary: "Smooth linear-light cross dissolve between a and b.",
        defaults: [0.0; 8],
    },
    KernelStdlibEntry {
        id: "transition.luma_wipe",
        kind: KernelStdlibKind::Transition,
        summary: "Luminance-keyed reveal of b through a's brightness map (p0=softness).",
        defaults: [0.18, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "transition.radial_wave",
        kind: KernelStdlibKind::Transition,
        summary: "Refractive concentric ripple transition from frame center (p0=frequency, p1=amplitude).",
        defaults: [22.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "transition.chromatic_dissolve",
        kind: KernelStdlibKind::Transition,
        summary: "Prism RGB split zoom dissolve peaking at the cut midpoint (p0=spread).",
        defaults: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "transition.whip_blur",
        kind: KernelStdlibKind::Transition,
        summary: "Directional whip-pan slide with integrated motion blur (p0=blur_strength).",
        defaults: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "transition.glitch_cut",
        kind: KernelStdlibKind::Transition,
        summary: "Digital horizontal RGB block-tear transition (p0=bands, p1=displacement).",
        defaults: [20.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "transition.iris_reveal",
        kind: KernelStdlibKind::Transition,
        summary: "Soft circular iris reveal from center (p0=softness).",
        defaults: [0.08, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "transition.burn_edge",
        kind: KernelStdlibKind::Transition,
        summary: "Glowing ember burn-through transition (p0=softness, c0=ember_color).",
        defaults: [0.16, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "optics.id_isolate",
        kind: KernelStdlibKind::Optics,
        summary: "Exact O(1) 3D object/clip matte isolation via the camera Pass::Ids AOV (c0=target_id_color, p0=tolerance, p1=desat_bg, p2=dim_bg).",
        defaults: [0.025, 0.85, 0.35, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "grade.cdl",
        kind: KernelStdlibKind::Effect,
        summary: "Exact ASC CDL primary grade for matchGrade (p0..p2=slope RGB, p3..p5=offset RGB, p6=power, p7=saturation).",
        defaults: [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0],
    },
    KernelStdlibEntry {
        id: "grade.basic",
        kind: KernelStdlibKind::Effect,
        summary: "Linear-light primary grade (p0=exposure_ev, p1=contrast, p2=saturation, p3=temp, p4=tint).",
        defaults: [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "grade.film_grain",
        kind: KernelStdlibKind::Effect,
        summary: "Deterministic display-sRGB film grain calibrated for matchSensor (p0=amplitude, p1=size_px, p2=monochrome, p3=shadows, p4=midtones, p5=highlights).",
        defaults: [0.04, 1.0, 0.6, 1.0, 1.0, 1.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "transition.dip",
        kind: KernelStdlibKind::Transition,
        summary: "Dip through solid color between a and b (c0=dip_color).",
        defaults: [0.0; 8],
    },
    KernelStdlibEntry {
        id: "transition.wipe",
        kind: KernelStdlibKind::Transition,
        summary: "Angled soft linear wipe from a to b (p0=angle_deg, p1=softness).",
        defaults: [0.0, 0.04, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "transition.track_wipe",
        kind: KernelStdlibKind::Transition,
        summary: "Reveal of b in the order an `aux=<track>` picture's brightness gives, dark first (p0=softness, p1=invert, p2=edge_glow, c0=glow_color).",
        defaults: [0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "matte.luma",
        kind: KernelStdlibKind::Effect,
        summary: "Luminance matte keyer modulating premultiplied RGBA by smoothstepped luma (p0=low, p1=high, p2=invert).",
        defaults: [0.05, 0.95, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "matte.track_luma",
        kind: KernelStdlibKind::Effect,
        summary: "External track luminance matte using `aux=<track>` (p0=low, p1=high, p2=invert).",
        defaults: [0.05, 0.95, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "matte.track_alpha",
        kind: KernelStdlibKind::Effect,
        summary: "External track alpha matte using `aux=<track>` (p0=low, p1=high, p2=invert).",
        defaults: [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "surface.curvature_cavity",
        kind: KernelStdlibKind::Surface,
        summary: "DEC mean-curvature ridge highlight and cavity shading on gen=mesh (p0=strength, p1=bias, c0=ridge_color, c1=cavity_color).",
        defaults: [0.35, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "surface.rim_fresnel",
        kind: KernelStdlibKind::Surface,
        summary: "View-dependent Schlick Fresnel rim glow on gen=mesh (p0=power, p1=intensity, c0=rim_color).",
        defaults: [3.0, 0.65, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    KernelStdlibEntry {
        id: "surface.iridescent",
        kind: KernelStdlibKind::Surface,
        summary: "Thin-film interference shift driven by viewing angle, DEC curvature, and time (p0=strength, p1=frequency, p2=curvature_shift, p3=speed).",
        defaults: [0.55, 2.5, 0.25, 0.5, 0.0, 0.0, 0.0, 0.0],
    },
];
