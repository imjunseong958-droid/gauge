//! 4D Spacetime Acoustic Transfer Operator ($\mathcal{P}_{4\text{D}}$) primitives and
//! deterministic [`TriangleBvh`] solver.
//!
//! Promotes geometric acoustics to a first-class 4D primitive layer alongside optical rendering and
//! LiDAR: all three modalities share the exact same [`TriangleBvh`] and $SE(3)$ world poses.
//!
//! Under **LTV Adiabatic Operator Splitting**, slow geometric/kinematic evolution (60–240 Hz)
//! solves for a compact, deterministic [`AcousticTransfer`] parameter packet per emitter:
//! - **Direct Path**: exact subsonic retarded acoustic cone
//!   ($c(t - \tau_{\text{emit}}) = \|\mathbf{x}_r(t) - \mathbf{x}_s(\tau_{\text{emit}})\|$),
//!   exact source+listener Doppler frequency ratio
//!   $D = (c - \mathbf{v}_r\cdot\hat{\mathbf{u}}) / (c - \mathbf{v}_s\cdot\hat{\mathbf{u}})$,
//!   and multi-hit [`TriangleBvh`] occlusion yielding per-band transmission and low-pass cutoff.
//! - **Early Reflections (1–3 bounces)**: deterministic Fibonacci-sphere ray probing + exact
//!   first-order specular image-source validation + 2nd/3rd-order NEE path bounces.
//! - **Late Reverb**: Cauchy–Crofton / Santaló mean free path ($\bar{\ell} = 4V/S$) + Eyring
//!   per-band $RT_{60}$ estimation from actual scene geometry and surface absorption.

mod cascade;
pub use cascade::{
    solve_acoustic_radiance_cascade, solve_acoustic_transfer_with_cascade, AcousticCascadeResponse,
    AcousticRadianceCascadeConfig,
};

mod diffraction;
pub use diffraction::{
    compute_btm_edge_ir, extract_diffracting_edges, make_diffracting_edge, solve_btm_diffraction,
    BtmEdgeIr, DiffractingEdge, DEFAULT_BTM_TAPS,
};

use serde::{Deserialize, Serialize};

use crate::bvh::{try_unit3, TriangleBvh, GOLDEN_ANGLE};
use crate::lie::Se3;

/// Standard speed of sound in dry air at 20 °C (m/s).
pub const SPEED_OF_SOUND_MPS: f64 = 343.0;

/// Maximum subsonic Mach number before relativistic/shock-cone clamping ($M < 1$).
/// Supersonic Mach cones ($M \ge 1$) produce multi-valued retarded times and N-wave caustics
/// beyond single-root retarded-cone splitting.
pub const MAX_SUBSONIC_MACH: f64 = 0.95;

/// Maximum number of occluding surfaces accumulated along a single direct ray.
const MAX_DIRECT_OCCLUDERS: usize = 16;

/// Maximum number of early reflection taps emitted per [`AcousticTransfer`].
const MAX_EARLY_REFLECTIONS: usize = 24;

/// Default deterministic Fibonacci probe ray count for early reflections and room probing.
pub const DEFAULT_ACOUSTIC_RAY_COUNT: usize = 32;

/// Default maximum reflection bounce order (1..=3).
pub const DEFAULT_MAX_BOUNCES: u8 = 3;

/// ISO 9613-1 approximate air absorption in dB/m across `[250 Hz, 1 kHz, 4 kHz]`.
const AIR_ABSORPTION_DB_PER_M: [f64; 3] = [0.001, 0.004, 0.025];

/// Acoustic surface material defined over three octave-centered bands:
/// `[low (~250 Hz), mid (~1 kHz), high (~4 kHz)]`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AcousticMaterial {
    /// Fractional acoustic energy absorbed on reflection per band `[low, mid, high]` in `[0, 1]`.
    pub absorption: [f64; 3],
    /// Fractional acoustic energy transmitted through the surface per band `[low, mid, high]` in `[0, 1]`.
    pub transmission: [f64; 3],
    /// Diffuse scattering coefficient in `[0, 1]` (`0` = mirror specular, `1` = Lambertian diffuse).
    pub scattering: f64,
}

impl Default for AcousticMaterial {
    fn default() -> Self {
        Self::CONCRETE
    }
}

impl AcousticMaterial {
    /// Hard concrete / masonry wall: low absorption, strong high-frequency occlusion.
    pub const CONCRETE: Self = Self {
        absorption: [0.02, 0.04, 0.07],
        transmission: [0.08, 0.015, 0.002],
        scattering: 0.20,
    };

    /// Timber / wooden panel: moderate mid-low absorption and transmission.
    pub const WOOD: Self = Self {
        absorption: [0.15, 0.11, 0.09],
        transmission: [0.18, 0.05, 0.01],
        scattering: 0.30,
    };

    /// Architectural glass pane: specular reflection, low-frequency resonance transmission.
    pub const GLASS: Self = Self {
        absorption: [0.18, 0.06, 0.03],
        transmission: [0.22, 0.07, 0.015],
        scattering: 0.05,
    };

    /// Sheet / structural metal: bright specular reflections, strong occlusion.
    pub const METAL: Self = Self {
        absorption: [0.02, 0.03, 0.05],
        transmission: [0.10, 0.02, 0.004],
        scattering: 0.10,
    };

    /// Gypsum drywall / plaster partition.
    pub const DRYWALL: Self = Self {
        absorption: [0.22, 0.08, 0.06],
        transmission: [0.28, 0.09, 0.02],
        scattering: 0.25,
    };

    /// Heavy fabric / acoustic curtain: strong HF absorption, porous LF transmission.
    pub const FABRIC: Self = Self {
        absorption: [0.25, 0.65, 0.85],
        transmission: [0.75, 0.30, 0.08],
        scattering: 0.70,
    };

    /// Ideal anechoic boundary (absorbs 99% of incident energy).
    pub const ANECHOIC: Self = Self {
        absorption: [0.99, 0.99, 0.99],
        transmission: [0.0, 0.0, 0.0],
        scattering: 0.95,
    };

    /// Construct a sanitized, energy-conserving material (`absorption[b] + transmission[b] <= 1`).
    pub fn new(absorption: [f64; 3], transmission: [f64; 3], scattering: f64) -> Self {
        let (mut a, mut t) = ([0.0; 3], [0.0; 3]);
        for b in 0..3 {
            let ab = if absorption[b].is_finite() {
                absorption[b].clamp(0.0, 1.0)
            } else {
                0.05
            };
            let tr = if transmission[b].is_finite() {
                transmission[b].clamp(0.0, 1.0 - ab)
            } else {
                0.0
            };
            a[b] = ab;
            t[b] = tr;
        }
        let sc = if scattering.is_finite() {
            scattering.clamp(0.0, 1.0)
        } else {
            0.25
        };
        Self {
            absorption: a,
            transmission: t,
            scattering: sc,
        }
    }

    /// Look up a preset material by name (case-insensitive; defaults to [`Self::CONCRETE`]).
    pub fn from_name(name: &str) -> Self {
        match name.trim().to_ascii_lowercase().as_str() {
            "wood" | "timber" | "plywood" => Self::WOOD,
            "glass" | "window" => Self::GLASS,
            "metal" | "steel" | "aluminum" | "iron" => Self::METAL,
            "drywall" | "plaster" | "gypsum" => Self::DRYWALL,
            "fabric" | "cloth" | "curtain" | "carpet" | "foam" => Self::FABRIC,
            "anechoic" | "absorber" => Self::ANECHOIC,
            _ => Self::CONCRETE,
        }
    }

    /// Energy reflection coefficient per band $R_b = \max(0, 1 - \alpha_b - \tau_b)$.
    #[inline]
    pub fn reflection_bands(self) -> [f64; 3] {
        [0, 1, 2].map(|b| {
            let a = if self.absorption[b].is_finite() {
                self.absorption[b].clamp(0.0, 1.0)
            } else {
                0.05
            };
            let t = if self.transmission[b].is_finite() {
                self.transmission[b].clamp(0.0, 1.0)
            } else {
                0.0
            };
            (1.0 - a - t).clamp(0.0, 1.0)
        })
    }

    /// Sanitized transmission energy fraction per band.
    #[inline]
    pub fn transmission_bands(self) -> [f64; 3] {
        [0, 1, 2].map(|b| {
            if self.transmission[b].is_finite() {
                self.transmission[b].clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
    }

    /// Sanitized absorption energy fraction per band.
    #[inline]
    pub fn absorption_bands(self) -> [f64; 3] {
        [0, 1, 2].map(|b| {
            if self.absorption[b].is_finite() {
                self.absorption[b].clamp(0.0, 1.0)
            } else {
                0.05
            }
        })
    }
}

/// A 3D sound-emitting source coupled to 4D kinematics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AcousticEmitter {
    pub id: String,
    pub position: [f64; 3],
    pub velocity: [f64; 3],
    /// Emitter principal radiation direction in world space (defaults to `[0, 0, 1]`).
    #[serde(default = "default_forward")]
    pub forward: [f64; 3],
    /// Cardioid directivity weight in `[0, 1]` (`0` = omnidirectional, `1` = full cardioid).
    #[serde(default)]
    pub directivity: f64,
    /// Base linear gain multiplier.
    #[serde(default = "default_gain")]
    pub gain: f64,
    /// Optional scene `entity_id` ignored on outgoing rays so a vibrating body does not
    /// self-occlude its own surface mesh.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity_id: Option<u32>,
}

fn default_forward() -> [f64; 3] {
    [0.0, 0.0, 1.0]
}

fn default_gain() -> f64 {
    1.0
}

impl AcousticEmitter {
    /// Create an omnidirectional emitter at `position` with `velocity`.
    pub fn new(id: impl Into<String>, position: [f64; 3], velocity: [f64; 3]) -> Self {
        Self {
            id: id.into(),
            position,
            velocity,
            forward: default_forward(),
            directivity: 0.0,
            gain: 1.0,
            entity_id: None,
        }
    }
}

/// 6-DoF acoustic listener (`Se3` pose + world linear velocity).
///
/// Follows Gauge's camera/listener coordinate frame (`+X` right ear, `+Y` down, `+Z` forward).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AcousticListener {
    pub pose: Se3,
    #[serde(default)]
    pub velocity: [f64; 3],
}

impl Default for AcousticListener {
    fn default() -> Self {
        Self {
            pose: Se3::IDENTITY,
            velocity: [0.0; 3],
        }
    }
}

impl AcousticListener {
    pub const fn new(pose: Se3, velocity: [f64; 3]) -> Self {
        Self { pose, velocity }
    }
}

/// Solved direct propagation path along the retarded acoustic cone.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DirectPath {
    /// Retarded acoustic propagation delay $\Delta = t_{\text{obs}} - \tau_{\text{emit}}$ (s).
    pub delay_sec: f64,
    /// Retarded propagation distance $d = c \Delta$ (m).
    pub distance_m: f64,
    /// Exact Doppler frequency ratio $D = d\tau_{\text{emit}}/dt_{\text{obs}}$
    /// (`> 1` when approaching, `< 1` when receding).
    pub doppler_ratio: f64,
    /// Combined direct linear amplitude gain (base gain × distance rolloff × directivity ×
    /// broadband occlusion transmission).
    pub gain: f64,
    /// Free-field geometric + directivity gain prior to wall occlusion.
    pub unoccluded_gain: f64,
    /// Fractional direct occlusion in `[0, 1]` (`0` = clear line of sight, `1` = fully blocked).
    pub occlusion_factor: f64,
    /// Cumulative per-band energy transmission `[low, mid, high]` across all occluding surfaces
    /// and air absorption.
    pub transmission_bands: [f64; 3],
    /// Effective occlusion low-pass cutoff frequency (Hz) in `[240, 20_000]`.
    pub lowpass_cutoff_hz: f64,
    /// Unit direction from listener toward the retarded emitter expressed in listener-local
    /// coordinates (`+X` right ear, `+Y` down, `+Z` forward).
    pub direction_listener: [f64; 3],
    /// Number of BVH occluder surface hits crossed along the direct line of sight.
    pub occluder_count: u32,
    /// True if emitter or listener radial speed hit the subsonic Mach clamp ($M \ge 0.95$).
    pub supersonic_clamped: bool,
}

/// One deterministic early reflection path (bounce order 1..=3).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EarlyReflection {
    /// Total acoustic arrival delay $d_{\text{path}} / c$ (s).
    pub delay_sec: f64,
    /// Total path length across all bounce segments (m).
    pub distance_m: f64,
    /// Reflection bounce order (`1`, `2`, or `3`).
    pub order: u8,
    /// Broadband linear amplitude gain for this reflection tap.
    pub gain: f64,
    /// Per-band linear amplitude gains `[low, mid, high]` after surface reflection absorption.
    pub band_gains: [f64; 3],
    /// Direction of arrival in listener-local coordinates (`+X` right, `+Y` down, `+Z` forward).
    pub direction_listener: [f64; 3],
}

/// Geometry-derived late reverberation estimate (Cauchy–Crofton mean free path + Eyring RT60).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LateReverbEstimate {
    /// Eyring reverberation time $RT_{60}$ (s) per band `[low, mid, high]`.
    pub rt60_bands: [f64; 3],
    /// Broadband mid-frequency $RT_{60}$ (s).
    pub rt60_sec: f64,
    /// Estimated mean free path $\bar{\ell} = 4V/S$ (m).
    pub mean_free_path_m: f64,
    /// Fraction of isotropic probe rays enclosed by scene geometry in `[0, 1]`.
    pub enclosure_factor: f64,
    /// Late reverb wet injection linear gain in `[0, 1]`.
    pub wet_gain: f64,
    /// Estimated acoustic cavity volume $V$ ($\text{m}^3$).
    pub room_volume_m3: f64,
    /// The slower decay under the first where rooms are coupled; `rt60_bands` is then the faster.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub second_slope: Option<LateDecaySlope>,
}

/// The slower exponential of a double-slope decay
/// $w(t) \propto (1 - q)\,e^{-t/\tau_1} + q\,e^{-t/\tau_2}$.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LateDecaySlope {
    /// $RT_{60}$ (s) of the slower decay per band `[low, mid, high]`.
    pub rt60_bands: [f64; 3],
    /// Its share $q$ of the reverberant energy at $t = 0$, in `[0, 1]`.
    pub energy_share: f64,
}

impl Default for LateReverbEstimate {
    fn default() -> Self {
        Self {
            rt60_bands: [0.0; 3],
            rt60_sec: 0.0,
            mean_free_path_m: 0.0,
            enclosure_factor: 0.0,
            wet_gain: 0.0,
            room_volume_m3: 0.0,
            second_slope: None,
        }
    }
}

/// Control-rate acoustic transfer packet $\mathcal{H}(t)$ produced by [`solve_acoustic_transfer`]
/// for one emitter-listener pair.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AcousticTransfer {
    pub emitter_id: String,
    pub direct: DirectPath,
    pub early_reflections: Vec<EarlyReflection>,
    pub late_reverb: LateReverbEstimate,
    /// Optional bin-integrated Biot–Tolstoy–Medwin edge diffraction FIRs (Track 5B).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diffraction_edges: Vec<BtmEdgeIr>,
}

/// Borrowed 3D acoustic scene sharing the optical/LiDAR [`TriangleBvh`].
pub struct AcousticScene<'a> {
    pub bvh: &'a TriangleBvh,
    /// Per-triangle world-space unit normals (indexed by `RayHit::tri_index`).
    pub tri_normals: &'a [[f64; 3]],
    /// Optional per-triangle acoustic material (falls back to `default_material` if `None` or short).
    pub tri_materials: Option<&'a [AcousticMaterial]>,
    /// Optional per-triangle owning `entity_id` (used to skip emitter self-occlusion).
    pub tri_entity_ids: Option<&'a [u32]>,
    /// Optional pre-extracted convex diffracting mesh edges for BTM edge diffraction (Track 5B).
    pub diffracting_edges: Option<&'a [DiffractingEdge]>,
    /// Fallback surface material when `tri_materials` is absent.
    pub default_material: AcousticMaterial,
    /// Optional analytical horizontal ground plane at `y = ground_y` (Y-up scenes).
    pub ground_y: Option<f64>,
    /// Acoustic material of the optional analytical ground plane.
    pub ground_material: AcousticMaterial,
    /// Inverse-square rolloff coefficient $\alpha$ in $1 / (1 + \alpha r^2)$.
    pub distance_rolloff: f64,
    /// Speed of sound in medium (m/s; defaults to [`SPEED_OF_SOUND_MPS`]).
    pub speed_of_sound: f64,
    /// Deterministic Fibonacci probe ray count (defaults to [`DEFAULT_ACOUSTIC_RAY_COUNT`]).
    pub ray_count: usize,
    /// Maximum reflection bounce order (`1..=3`; defaults to [`DEFAULT_MAX_BOUNCES`]).
    pub max_bounces: u8,
}

impl<'a> AcousticScene<'a> {
    /// Create a scene wrapper over a shared [`TriangleBvh`] and triangle normals.
    pub fn new(bvh: &'a TriangleBvh, tri_normals: &'a [[f64; 3]]) -> Self {
        Self {
            bvh,
            tri_normals,
            tri_materials: None,
            tri_entity_ids: None,
            diffracting_edges: None,
            default_material: AcousticMaterial::CONCRETE,
            ground_y: None,
            ground_material: AcousticMaterial::CONCRETE,
            distance_rolloff: 0.35,
            speed_of_sound: SPEED_OF_SOUND_MPS,
            ray_count: DEFAULT_ACOUSTIC_RAY_COUNT,
            max_bounces: DEFAULT_MAX_BOUNCES,
        }
    }

    #[inline]
    fn material_of(&self, tri_index: u32) -> AcousticMaterial {
        self.tri_materials
            .and_then(|mats| mats.get(tri_index as usize).copied())
            .unwrap_or(self.default_material)
    }

    #[inline]
    fn normal_of(&self, tri_index: u32) -> [f64; 3] {
        self.tri_normals
            .get(tri_index as usize)
            .copied()
            .and_then(try_unit3)
            .unwrap_or([0.0, 1.0, 0.0])
    }

    #[inline]
    fn should_ignore(&self, tri_index: u32, ignore_entity: Option<u32>) -> bool {
        let Some(eid) = ignore_entity else {
            return false;
        };
        self.tri_entity_ids
            .and_then(|ids| ids.get(tri_index as usize).copied())
            == Some(eid)
    }
}

#[inline]
fn finite3(v: [f64; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn mul3(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn len3(v: [f64; 3]) -> f64 {
    dot3(v, v).sqrt()
}

#[inline]
fn reflect3(dir: [f64; 3], normal: [f64; 3]) -> [f64; 3] {
    let nd = dot3(dir, normal);
    [
        dir[0] - 2.0 * nd * normal[0],
        dir[1] - 2.0 * nd * normal[1],
        dir[2] - 2.0 * nd * normal[2],
    ]
}

/// Deterministic `k`-th unit vector on the unit sphere $S^2$ via golden-angle Fibonacci lattice.
#[inline]
pub fn fibonacci_sphere_dir(k: usize, count: usize) -> [f64; 3] {
    let n = count.max(1) as f64;
    let y = 1.0 - 2.0 * ((k as f64 + 0.5) / n);
    let r = (1.0 - y * y).max(0.0).sqrt();
    let phi = (k as f64) * GOLDEN_ANGLE;
    let (s, c) = phi.sin_cos();
    [r * c, y, r * s]
}

/// Convert air absorption over `distance_m` to per-band energy transmission factors in `(0, 1]`.
#[inline]
fn air_transmission_bands(distance_m: f64) -> [f64; 3] {
    let d = distance_m.max(0.0);
    [0, 1, 2].map(|b| {
        10f64
            .powf(-AIR_ABSORPTION_DB_PER_M[b] * d / 10.0)
            .clamp(0.0, 1.0)
    })
}

/// Map per-band energy transmission `[low, mid, high]` to an effective occlusion low-pass cutoff
/// frequency in `[240, 20_000]` Hz.
#[inline]
fn cutoff_from_transmission(transmission_bands: [f64; 3], occluder_count: u32) -> f64 {
    if occluder_count == 0 {
        // Gentle air-absorption HF rolloff over large free-field distances.
        let air_hf = transmission_bands[2].clamp(0.05, 1.0);
        return (20_000.0 * air_hf.powf(0.25)).clamp(4_000.0, 20_000.0);
    }
    let t_low = transmission_bands[0].max(1e-6);
    let t_high = transmission_bands[2].clamp(0.0, t_low);
    let hf_ratio = (t_high / t_low).clamp(0.0, 1.0);
    // Log-frequency interpolation from 280 Hz (thick masonry) up to 16 kHz (acoustically transparent).
    let min_hz: f64 = 280.0;
    let max_hz: f64 = 16_000.0;
    let base_hz = min_hz * (max_hz / min_hz).powf(hf_ratio.powf(0.45));
    // Multiple walls depress cutoff slightly further even when their relative band ratios match.
    let multi_wall = 1.0 / (1.0 + 0.15 * f64::from(occluder_count.saturating_sub(1)));
    (base_hz * multi_wall).clamp(240.0, 18_000.0)
}

/// Solve the exact subsonic retarded acoustic cone and Doppler ratio for a free-field direct path
/// (zero BVH overhead).
///
/// Returns `(DirectPath, retarded_emitter_position)`.
pub fn solve_retarded_direct_path(
    emitter: &AcousticEmitter,
    listener: &AcousticListener,
    distance_rolloff: f64,
    speed_of_sound: f64,
) -> (DirectPath, [f64; 3]) {
    let c = if speed_of_sound.is_finite() && speed_of_sound > 1.0 {
        speed_of_sound
    } else {
        SPEED_OF_SOUND_MPS
    };
    let rolloff = if distance_rolloff.is_finite() && distance_rolloff >= 0.0 {
        distance_rolloff
    } else {
        0.35
    };
    let sanitize3 = |v: [f64; 3]| if finite3(v) { v } else { [0.0; 3] };
    let src_pos = sanitize3(emitter.position);
    let mut src_vel = sanitize3(emitter.velocity);
    let lst_pos = sanitize3(listener.pose.trans);
    let mut lst_vel = sanitize3(listener.velocity);

    let max_v = MAX_SUBSONIC_MACH * c;
    let mut supersonic_clamped = false;
    let vs_mag = len3(src_vel);
    if vs_mag > max_v && vs_mag.is_finite() {
        src_vel = mul3(src_vel, max_v / vs_mag);
        supersonic_clamped = true;
    }
    let vr_mag = len3(lst_vel);
    if vr_mag > max_v && vr_mag.is_finite() {
        lst_vel = mul3(lst_vel, max_v / vr_mag);
        supersonic_clamped = true;
    }

    // Solve (c^2 - |v_s|^2) * Delta^2 - 2 (r . v_s) * Delta - |r|^2 = 0 for causal root Delta >= 0.
    let r_now = sub3(lst_pos, src_pos);
    let r2 = dot3(r_now, r_now);
    let a = (c * c - dot3(src_vel, src_vel)).max(1e-6);
    let b = dot3(r_now, src_vel);
    let disc = (b * b + a * r2).max(0.0);
    let delay_sec = if r2 > 0.0 {
        ((b + disc.sqrt()) / a).max(0.0)
    } else {
        0.0
    };
    let retarded_pos = sub3(src_pos, mul3(src_vel, delay_sec));
    let prop_vec = sub3(lst_pos, retarded_pos);
    let dist_m = len3(prop_vec);

    // Exact Doppler frequency ratio D = (c - v_r . u_hat) / (c - v_s . u_hat),
    // where u_hat points from retarded emitter toward listener.
    let (doppler_ratio, prop_dir) = if let Some(u_hat) = try_unit3(prop_vec) {
        let vr_proj = dot3(lst_vel, u_hat);
        let vs_proj = dot3(src_vel, u_hat);
        if vr_proj.abs() >= max_v || vs_proj.abs() >= max_v {
            supersonic_clamped = true;
        }
        let num = (c - vr_proj.clamp(-max_v, max_v)).max(1e-3);
        let den = (c - vs_proj.clamp(-max_v, max_v)).max(1e-3);
        ((num / den).clamp(0.25, 4.0), u_hat)
    } else {
        (1.0, [0.0, 0.0, 1.0])
    };

    // Transform retarded emitter position into listener-local coordinates (+X right, +Y down, +Z fwd).
    let inv_listener = listener.pose.inverse();
    let rel_local = inv_listener.apply_point(retarded_pos);
    let direction_listener = try_unit3(rel_local).unwrap_or([0.0, 0.0, 1.0]);

    // Inverse-distance rolloff + cardioid directivity weighting.
    let safe_dist = dist_m.max(0.25);
    let atten = 1.0 / (1.0 + rolloff * safe_dist * safe_dist);

    let dir_w = if emitter.directivity.is_finite() {
        emitter.directivity.clamp(0.0, 1.0)
    } else {
        0.0
    };
    // Combine independent non-negative listener forward cardioid (+Z in listener space) and
    // emitter radiation cardioid so turning either away monotonically reduces gain.
    let listener_fwd_cos = direction_listener[2].clamp(-1.0, 1.0);
    let emitter_axis = try_unit3(emitter.forward).unwrap_or([0.0, 0.0, 1.0]);
    let emitter_cos = dot3(emitter_axis, prop_dir).clamp(-1.0, 1.0);
    let listener_lobe = 0.5 + 0.5 * listener_fwd_cos;
    let emitter_lobe = 0.5 + 0.5 * emitter_cos;
    let cardioid = (listener_lobe * emitter_lobe).sqrt();
    let directivity_gain = 1.0 - dir_w + dir_w * cardioid;

    let base_gain = if emitter.gain.is_finite() && emitter.gain > 0.0 {
        emitter.gain
    } else {
        0.0
    };
    let unoccluded_gain = base_gain * atten * directivity_gain;
    let air_bands = air_transmission_bands(dist_m);
    let cutoff = cutoff_from_transmission(air_bands, 0);

    let direct = DirectPath {
        delay_sec,
        distance_m: dist_m,
        doppler_ratio,
        gain: unoccluded_gain,
        unoccluded_gain,
        occlusion_factor: 0.0,
        transmission_bands: air_bands,
        lowpass_cutoff_hz: cutoff,
        direction_listener,
        occluder_count: 0,
        supersonic_clamped,
    };
    (direct, retarded_pos)
}

/// Closest hit against both the scene [`TriangleBvh`] and optional analytical ground plane.
#[derive(Clone, Copy)]
struct SurfaceHit {
    t: f64,
    point: [f64; 3],
    normal: [f64; 3],
    material: AcousticMaterial,
    tri_index: Option<u32>,
}

fn trace_scene_surface(
    scene: &AcousticScene<'_>,
    origin: [f64; 3],
    dir: [f64; 3],
    t_min: f64,
    t_max: f64,
    ignore_entity: Option<u32>,
) -> Option<SurfaceHit> {
    let mut best: Option<SurfaceHit> = None;
    let mut cur_max = t_max;

    if !scene.bvh.is_empty() {
        let bvh_hit = match (ignore_entity, scene.tri_entity_ids) {
            (Some(eid), Some(ids)) => {
                scene
                    .bvh
                    .first_hit_filtered(origin, dir, t_min, cur_max, |tri_idx, _| {
                        ids.get(tri_idx as usize).copied() != Some(eid)
                    })
            }
            _ => scene.bvh.first_hit(origin, dir, t_min, cur_max),
        };
        if let Some(hit) = bvh_hit {
            cur_max = hit.t;
            let pt = add3(origin, mul3(dir, hit.t));
            let mut n = scene.normal_of(hit.tri_index);
            if dot3(n, dir) > 0.0 {
                n = mul3(n, -1.0);
            }
            best = Some(SurfaceHit {
                t: hit.t,
                point: pt,
                normal: n,
                material: scene.material_of(hit.tri_index),
                tri_index: Some(hit.tri_index),
            });
        }
    }

    // Analytical horizontal ground plane `y = ground_y` (normal +Y).
    if let Some(gy) = scene.ground_y
        && gy.is_finite()
        && dir[1].abs() > 1e-9
    {
        let t_g = (gy - origin[1]) / dir[1];
        if t_g.is_finite() && t_g >= t_min && t_g <= cur_max {
            let pt = add3(origin, mul3(dir, t_g));
            let n = if dir[1] < 0.0 {
                [0.0, 1.0, 0.0]
            } else {
                [0.0, -1.0, 0.0]
            };
            best = Some(SurfaceHit {
                t: t_g,
                point: pt,
                normal: n,
                material: scene.ground_material,
                tri_index: None,
            });
        }
    }

    best
}

/// Trace direct-ray occlusion between `from` and `to`, returning
/// `(transmission_bands, occluder_count)`.
fn trace_direct_occlusion(
    scene: &AcousticScene<'_>,
    from: [f64; 3],
    to: [f64; 3],
    ignore_entity: Option<u32>,
) -> ([f64; 3], u32) {
    let delta = sub3(to, from);
    let dist = len3(delta);
    let Some(dir) = try_unit3(delta) else {
        return ([1.0; 3], 0);
    };
    let mut trans = [1.0; 3];
    let mut count = 0u32;
    let eps = 1e-4_f64.min(dist * 0.05);
    let t_end = (dist - eps).max(eps);
    if t_end <= eps {
        return (trans, 0);
    }

    // Check analytical ground crossing (if source and listener sit on opposite sides of ground).
    if let Some(gy) = scene.ground_y
        && gy.is_finite()
        && dir[1].abs() > 1e-9
    {
        let t_g = (gy - from[1]) / dir[1];
        if t_g > eps && t_g < t_end {
            let gt = scene.ground_material.transmission_bands();
            for b in 0..3 {
                trans[b] *= gt[b];
            }
            count = count.saturating_add(1);
        }
    }

    if scene.bvh.is_empty() {
        return (trans, count);
    }

    let mut t_cur = eps;
    for _ in 0..MAX_DIRECT_OCCLUDERS {
        if t_cur >= t_end {
            break;
        }
        let hit = match (ignore_entity, scene.tri_entity_ids) {
            (Some(eid), Some(ids)) => {
                scene
                    .bvh
                    .first_hit_filtered(from, dir, t_cur, t_end, |tri_idx, _| {
                        ids.get(tri_idx as usize).copied() != Some(eid)
                    })
            }
            _ => scene.bvh.first_hit(from, dir, t_cur, t_end),
        };
        let Some(hit) = hit else {
            break;
        };
        if !scene.should_ignore(hit.tri_index, ignore_entity) {
            let mt = scene.material_of(hit.tri_index).transmission_bands();
            for b in 0..3 {
                trans[b] *= mt[b];
            }
            count = count.saturating_add(1);
        }
        t_cur = hit.t + 2e-4;
    }
    (trans, count)
}

/// Check clear segment visibility (no BVH triangle blocking `from -> to`).
fn segment_unoccluded(
    scene: &AcousticScene<'_>,
    from: [f64; 3],
    to: [f64; 3],
    ignore_tri: Option<u32>,
    ignore_entity: Option<u32>,
) -> bool {
    let delta = sub3(to, from);
    let dist = len3(delta);
    let Some(dir) = try_unit3(delta) else {
        return true;
    };
    let eps = 2e-3_f64.min(dist * 0.05);
    let t_end = dist - eps;
    if t_end <= eps {
        return true;
    }
    if !scene.bvh.is_empty() {
        let hit = match (ignore_entity, scene.tri_entity_ids) {
            (Some(eid), Some(ids)) => {
                scene
                    .bvh
                    .first_hit_filtered(from, dir, eps, t_end, |tri_idx, _| {
                        ignore_tri != Some(tri_idx)
                            && ids.get(tri_idx as usize).copied() != Some(eid)
                    })
            }
            _ => scene
                .bvh
                .first_hit_filtered(from, dir, eps, t_end, |tri_idx, _| {
                    ignore_tri != Some(tri_idx)
                }),
        };
        if hit.is_some() {
            return false;
        }
    }
    if let Some(gy) = scene.ground_y
        && gy.is_finite()
        && dir[1].abs() > 1e-9
    {
        let t_g = (gy - from[1]) / dir[1];
        if t_g > eps && t_g < t_end {
            return false;
        }
    }
    true
}

/// Quantized plane key for deduplicating first-order specular image sources on coplanar walls.
fn plane_key(point: [f64; 3], normal: [f64; 3]) -> [i32; 4] {
    let d = dot3(point, normal);
    [
        (normal[0] * 16.0).round() as i32,
        (normal[1] * 16.0).round() as i32,
        (normal[2] * 16.0).round() as i32,
        (d * 8.0).round() as i32,
    ]
}

/// Solve the full 4D control-rate [`AcousticTransfer`] (direct retarded path with BVH occlusion +
/// deterministic 1–3 bounce early reflections + Cauchy–Crofton/Eyring late reverb estimate) for
/// `emitter` heard by `listener` inside `scene`.
///
/// Shares the exact same [`TriangleBvh`] as optical rendering and 3D LiDAR with zero randomness.
pub fn solve_acoustic_transfer(
    scene: &AcousticScene<'_>,
    emitter: &AcousticEmitter,
    listener: &AcousticListener,
) -> AcousticTransfer {
    let c = if scene.speed_of_sound.is_finite() && scene.speed_of_sound > 1.0 {
        scene.speed_of_sound
    } else {
        SPEED_OF_SOUND_MPS
    };
    let rolloff = if scene.distance_rolloff.is_finite() && scene.distance_rolloff >= 0.0 {
        scene.distance_rolloff
    } else {
        0.35
    };

    // 1. Direct path along retarded acoustic cone + BVH multi-hit occlusion.
    let (mut direct, retarded_pos) = solve_retarded_direct_path(emitter, listener, rolloff, c);
    let listener_pos = if finite3(listener.pose.trans) {
        listener.pose.trans
    } else {
        [0.0; 3]
    };
    let inv_listener = listener.pose.inverse();

    let (wall_trans, occ_count) =
        trace_direct_occlusion(scene, retarded_pos, listener_pos, emitter.entity_id);
    if occ_count > 0 {
        for b in 0..3 {
            direct.transmission_bands[b] =
                (direct.transmission_bands[b] * wall_trans[b]).clamp(0.0, 1.0);
        }
        // Energy-weighted broadband transmission -> linear amplitude factor.
        let t_eff = (0.50 * direct.transmission_bands[0]
            + 0.35 * direct.transmission_bands[1]
            + 0.15 * direct.transmission_bands[2])
            .clamp(0.0, 1.0);
        let amp_trans = t_eff.sqrt();
        direct.gain = direct.unoccluded_gain * amp_trans;
        direct.occlusion_factor = (1.0 - amp_trans).clamp(0.0, 1.0);
        direct.lowpass_cutoff_hz = cutoff_from_transmission(direct.transmission_bands, occ_count);
        direct.occluder_count = occ_count;
    }

    // 2. Deterministic 1–3 bounce early reflections + Cauchy–Crofton room probe.
    let ray_count = scene.ray_count.clamp(8, 256);
    let max_bounces = scene.max_bounces.clamp(1, 3);
    let base_gain = if emitter.gain.is_finite() && emitter.gain > 0.0 {
        emitter.gain
    } else {
        0.0
    };

    let mut early_reflections: Vec<EarlyReflection> = Vec::new();
    let mut seen_planes: Vec<[i32; 4]> = Vec::new();
    let mut seen_delay_bins: Vec<(i32, i8)> = Vec::new();

    // 2a. Explicit analytical ground-plane 1st-order image source if enabled.
    if let Some(gy) = scene.ground_y
        && gy.is_finite()
        && retarded_pos[1] > gy + 1e-3
        && listener_pos[1] > gy + 1e-3
    {
        let image_src = [retarded_pos[0], 2.0 * gy - retarded_pos[1], retarded_pos[2]];
        let to_img = sub3(image_src, listener_pos);
        if let Some(dir_l) = try_unit3(to_img)
            && dir_l[1] < -1e-6
        {
            let t_plane = (gy - listener_pos[1]) / dir_l[1];
            let refl_pt = add3(listener_pos, mul3(dir_l, t_plane));
            if segment_unoccluded(scene, listener_pos, refl_pt, None, None)
                && segment_unoccluded(scene, refl_pt, retarded_pos, None, emitter.entity_id)
            {
                let total_dist = len3(to_img);
                let refl_e = scene.ground_material.reflection_bands();
                let air = air_transmission_bands(total_dist);
                let band_gains = [0, 1, 2].map(|b| (refl_e[b] * air[b]).max(0.0).sqrt());
                let safe_d = total_dist.max(0.25);
                let atten = 1.0 / (1.0 + rolloff * safe_d * safe_d);
                let broadband =
                    (0.33 * band_gains[0] + 0.44 * band_gains[1] + 0.23 * band_gains[2])
                        .clamp(0.0, 1.0);
                let gain = base_gain * atten * broadband;
                if gain > 1e-4 {
                    let doa =
                        try_unit3(inv_listener.apply_point(refl_pt)).unwrap_or([0.0, 1.0, 0.0]);
                    seen_planes.push(plane_key(refl_pt, [0.0, 1.0, 0.0]));
                    early_reflections.push(EarlyReflection {
                        delay_sec: total_dist / c,
                        distance_m: total_dist,
                        order: 1,
                        gain,
                        band_gains,
                        direction_listener: doa,
                    });
                }
            }
        }
    }

    // 2b. Fibonacci-sphere deterministic rays from emitter (up to `max_bounces` bounces)
    //     + isotropic listener probe rays for Santaló mean free path & Eyring RT60.
    let mut probe_hits = 0usize;
    let mut probe_dist_sum = 0.0f64;
    let mut probe_abs_sum = [0.0f64; 3];

    for k in 0..ray_count {
        let dir0 = fibonacci_sphere_dir(k, ray_count);

        // Isotropic probe from listener for room enclosure / mean free path / absorption.
        if let Some(lhit) = trace_scene_surface(scene, listener_pos, dir0, 1e-3, 120.0, None) {
            probe_hits += 1;
            probe_dist_sum += lhit.t;
            let ab = lhit.material.absorption_bands();
            for b in 0..3 {
                probe_abs_sum[b] += ab[b];
            }
        }

        if base_gain <= 0.0 || (scene.bvh.is_empty() && scene.ground_y.is_none()) {
            continue;
        }

        let mut origin = retarded_pos;
        let mut dir = dir0;
        let mut path_dist = 0.0f64;
        let mut energy_bands = [1.0f64; 3];
        let mut prev_tri: Option<u32> = None;

        for bounce in 1..=max_bounces {
            let ignore_ent = if bounce == 1 { emitter.entity_id } else { None };
            let Some(hit) = trace_scene_surface(scene, origin, dir, 1e-3, 80.0, ignore_ent) else {
                break;
            };
            if hit.tri_index.is_some() && hit.tri_index == prev_tri {
                break;
            }
            path_dist += hit.t;
            let refl_e = hit.material.reflection_bands();
            for b in 0..3 {
                energy_bands[b] *= refl_e[b];
            }
            if energy_bands[0].max(energy_bands[1]).max(energy_bands[2]) < 1e-4 {
                break;
            }

            if bounce == 1 {
                // Exact 1st-order specular image-source validation on the discovered plane.
                let key = plane_key(hit.point, hit.normal);
                if !seen_planes.contains(&key) {
                    seen_planes.push(key);
                    let dist_plane = dot3(sub3(retarded_pos, hit.point), hit.normal);
                    if dist_plane > 1e-3 {
                        let image_src = sub3(retarded_pos, mul3(hit.normal, 2.0 * dist_plane));
                        let to_img = sub3(image_src, listener_pos);
                        if let Some(dir_l) = try_unit3(to_img) {
                            let denom = dot3(dir_l, hit.normal);
                            if denom < -1e-6 {
                                let t_plane =
                                    dot3(sub3(hit.point, listener_pos), hit.normal) / denom;
                                let total_dist = len3(to_img);
                                if t_plane > 1e-3 && t_plane < total_dist - 1e-3 {
                                    let refl_pt = add3(listener_pos, mul3(dir_l, t_plane));
                                    // Verify the actual surface exists near `refl_pt` and both
                                    // legs are unobstructed.
                                    let surface_ok = if hit.tri_index.is_some() {
                                        scene
                                            .bvh
                                            .first_hit(
                                                listener_pos,
                                                dir_l,
                                                (t_plane - 0.15).max(1e-3),
                                                t_plane + 0.15,
                                            )
                                            .is_some()
                                    } else {
                                        true
                                    };
                                    if surface_ok
                                        && segment_unoccluded(
                                            scene,
                                            listener_pos,
                                            refl_pt,
                                            hit.tri_index,
                                            None,
                                        )
                                        && segment_unoccluded(
                                            scene,
                                            refl_pt,
                                            retarded_pos,
                                            hit.tri_index,
                                            emitter.entity_id,
                                        )
                                    {
                                        let air = air_transmission_bands(total_dist);
                                        let band_gains =
                                            [0, 1, 2].map(|b| (refl_e[b] * air[b]).max(0.0).sqrt());
                                        let safe_d = total_dist.max(0.25);
                                        let atten = 1.0 / (1.0 + rolloff * safe_d * safe_d);
                                        let broadband = (0.33 * band_gains[0]
                                            + 0.44 * band_gains[1]
                                            + 0.23 * band_gains[2])
                                            .clamp(0.0, 1.0);
                                        let gain = base_gain * atten * broadband;
                                        if gain > 1e-4 {
                                            let doa = try_unit3(inv_listener.apply_point(refl_pt))
                                                .unwrap_or([0.0, 0.0, 1.0]);
                                            early_reflections.push(EarlyReflection {
                                                delay_sec: total_dist / c,
                                                distance_m: total_dist,
                                                order: 1,
                                                gain,
                                                band_gains,
                                                direction_listener: doa,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                // 2nd and 3rd order bounces: Next-Event Estimation from hit point to listener.
                let to_lst = sub3(listener_pos, hit.point);
                let leg_dist = len3(to_lst);
                if let Some(to_lst_dir) = try_unit3(to_lst) {
                    let cos_out = dot3(to_lst_dir, hit.normal);
                    if cos_out > 0.05
                        && segment_unoccluded(scene, hit.point, listener_pos, hit.tri_index, None)
                    {
                        let total_dist = path_dist + leg_dist;
                        let delay_sec = total_dist / c;
                        let delay_bin = (delay_sec * 500.0).round() as i32; // 2 ms bin dedup
                        let doa = try_unit3(inv_listener.apply_point(hit.point))
                            .unwrap_or([0.0, 0.0, 1.0]);
                        let pan_bin = (doa[0] * 3.0).round() as i8;
                        if !seen_delay_bins.contains(&(delay_bin, pan_bin)) {
                            seen_delay_bins.push((delay_bin, pan_bin));
                            let air = air_transmission_bands(total_dist);
                            // Energy normalization by ray count + Lambertian cosine factor.
                            let ray_weight = (cos_out * 2.0 / (ray_count as f64)).min(0.35);
                            let band_gains =
                                [0, 1, 2].map(|b| (energy_bands[b] * air[b]).max(0.0).sqrt());
                            let safe_d = total_dist.max(0.25);
                            let atten = 1.0 / (1.0 + rolloff * safe_d * safe_d);
                            let broadband = (0.33 * band_gains[0]
                                + 0.44 * band_gains[1]
                                + 0.23 * band_gains[2])
                                .clamp(0.0, 1.0);
                            let gain = base_gain * atten * broadband * ray_weight.sqrt();
                            if gain > 5e-4 {
                                early_reflections.push(EarlyReflection {
                                    delay_sec,
                                    distance_m: total_dist,
                                    order: bounce,
                                    gain,
                                    band_gains,
                                    direction_listener: doa,
                                });
                            }
                        }
                    }
                }
            }

            // Specular reflection for next bounce leg.
            let next_dir = reflect3(dir, hit.normal);
            let Some(unit_next) = try_unit3(next_dir) else {
                break;
            };
            origin = add3(hit.point, mul3(hit.normal, 2e-3));
            dir = unit_next;
            prev_tri = hit.tri_index;
        }
    }

    // Sort reflections deterministically by arrival time, tie-breaking on order & direction.
    early_reflections.sort_by(|a, b| {
        a.delay_sec
            .total_cmp(&b.delay_sec)
            .then_with(|| a.order.cmp(&b.order))
            .then_with(|| a.direction_listener[0].total_cmp(&b.direction_listener[0]))
    });
    early_reflections.truncate(MAX_EARLY_REFLECTIONS);

    // 3. Late reverb estimate via Cauchy–Crofton / Santaló mean free path + Eyring RT60.
    let late_reverb =
        estimate_late_reverb(scene, probe_hits, ray_count, probe_dist_sum, probe_abs_sum);

    AcousticTransfer {
        emitter_id: emitter.id.clone(),
        direct,
        early_reflections,
        late_reverb,
        diffraction_edges: diffraction::solve_btm_for_scene(
            scene,
            retarded_pos,
            listener_pos,
            &inv_listener,
        ),
    }
}

/// Estimate per-band Eyring $RT_{60}$ from isotropic probe ray statistics and BVH bounds.
fn estimate_late_reverb(
    scene: &AcousticScene<'_>,
    probe_hits: usize,
    ray_count: usize,
    probe_dist_sum: f64,
    probe_abs_sum: [f64; 3],
) -> LateReverbEstimate {
    if probe_hits == 0 || ray_count == 0 {
        return LateReverbEstimate::default();
    }
    let enclosure_factor = (probe_hits as f64 / ray_count as f64).clamp(0.0, 1.0);
    // Santaló / Cauchy–Crofton: mean chord length across an interior point is ~2 * mean ray hit distance.
    let mean_ray_dist = (probe_dist_sum / probe_hits as f64).clamp(0.2, 80.0);
    let mut mean_free_path_m = 2.0 * mean_ray_dist;

    // Cross-check against BVH AABB volume when bounded so open rooms do not overestimate cavity size.
    let bbox_vol = scene.bvh.bounds().map_or(0.0, |(mn, mx)| {
        let dx = (mx[0] - mn[0]).max(0.1);
        let dy = (mx[1] - mn[1]).max(0.1);
        let dz = (mx[2] - mn[2]).max(0.1);
        dx * dy * dz
    });
    let est_vol = (mean_free_path_m * 1.5).powi(3);
    let room_volume_m3 = if bbox_vol > 0.0 && enclosure_factor >= 0.65 {
        bbox_vol.min(est_vol.max(bbox_vol * 0.25))
    } else {
        est_vol * enclosure_factor
    };
    if bbox_vol > 0.0 && enclosure_factor >= 0.75 {
        // Blend Cauchy–Crofton chord estimate with AABB 4V/S sanity cap for tight enclosed boxes.
        if let Some((mn, mx)) = scene.bvh.bounds() {
            let dx = (mx[0] - mn[0]).max(0.1);
            let dy = (mx[1] - mn[1]).max(0.1);
            let dz = (mx[2] - mn[2]).max(0.1);
            let s_box = 2.0 * (dx * dy + dy * dz + dz * dx);
            let l_box = 4.0 * bbox_vol / s_box.max(1e-6);
            mean_free_path_m = 0.5 * mean_free_path_m + 0.5 * l_box;
        }
    }

    // Eyring formula: RT60_b = 0.161 * V / (-S * ln(1 - alpha_b)) = 0.04025 * l_bar / -ln(1 - alpha_b).
    let mut rt60_bands = [0.0f64; 3];
    for b in 0..3 {
        let avg_abs = (probe_abs_sum[b] / probe_hits as f64).clamp(0.01, 0.995);
        let neg_ln = -(1.0 - avg_abs).ln();
        let raw_rt60 = (0.04025 * mean_free_path_m) / neg_ln.max(1e-4);
        rt60_bands[b] = (raw_rt60 * enclosure_factor).clamp(0.0, 12.0);
    }
    let rt60_sec = rt60_bands[1];
    // Open fields (only ground hit, enclosure <= 0.5) keep very small wet tail; enclosed rooms swell smoothly.
    let enclosure_wet = ((enclosure_factor - 0.35) / 0.65).clamp(0.0, 1.0);
    let wet_gain =
        (0.45 * enclosure_wet * enclosure_wet * (rt60_sec / (rt60_sec + 0.35))).clamp(0.0, 0.65);

    LateReverbEstimate {
        rt60_bands,
        rt60_sec,
        mean_free_path_m,
        enclosure_factor,
        wet_gain,
        room_volume_m3,
        second_slope: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lie::Quat;
    use proptest::prelude::*;

    fn build_wall_bvh(z: f64, half_w: f64, half_h: f64) -> (TriangleBvh, Vec<[f64; 3]>) {
        let positions = vec![
            [-half_w, -half_h, z],
            [half_w, -half_h, z],
            [half_w, half_h, z],
            [-half_w, half_h, z],
        ];
        let triangles = vec![[0, 1, 2], [0, 2, 3]];
        let normals = vec![[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]];
        (TriangleBvh::build(&positions, &triangles), normals)
    }

    fn build_closed_room_bvh(sx: f64, sy: f64, sz: f64) -> (TriangleBvh, Vec<[f64; 3]>) {
        let hx = sx * 0.5;
        let hy = sy * 0.5;
        let hz = sz * 0.5;
        let p = vec![
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ];
        let tris = vec![
            // -Z
            [0, 1, 2],
            [0, 2, 3],
            // +Z
            [4, 6, 5],
            [4, 7, 6],
            // -X
            [0, 3, 7],
            [0, 7, 4],
            // +X
            [1, 5, 6],
            [1, 6, 2],
            // -Y
            [0, 4, 5],
            [0, 5, 1],
            // +Y
            [3, 2, 6],
            [3, 6, 7],
        ];
        let normals = vec![
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, -1.0, 0.0],
        ];
        (TriangleBvh::build(&p, &tris), normals)
    }

    #[test]
    fn wall_occlusion_reduces_direct_gain_and_lowpass_cutoff() {
        let (wall_bvh, wall_normals) = build_wall_bvh(0.0, 4.0, 4.0);
        let empty_bvh = TriangleBvh::default();

        let emitter = AcousticEmitter::new("alarm", [0.0, 0.0, -2.0], [0.0; 3]);
        let listener = AcousticListener::new(Se3::from_translation([0.0, 0.0, 2.0]), [0.0; 3]);

        let clear_scene = AcousticScene::new(&empty_bvh, &[]);
        let mut wall_scene = AcousticScene::new(&wall_bvh, &wall_normals);
        wall_scene.default_material = AcousticMaterial::CONCRETE;

        let t_clear = solve_acoustic_transfer(&clear_scene, &emitter, &listener);
        let t_wall = solve_acoustic_transfer(&wall_scene, &emitter, &listener);

        assert_eq!(t_clear.direct.occluder_count, 0);
        assert_eq!(t_clear.direct.occlusion_factor, 0.0);
        assert!(t_wall.direct.occluder_count >= 1);
        assert!(
            t_wall.direct.gain < t_clear.direct.gain * 0.35,
            "concrete wall must strongly attenuate direct gain: clear={} wall={}",
            t_clear.direct.gain,
            t_wall.direct.gain
        );
        assert!(
            t_wall.direct.lowpass_cutoff_hz < 1_500.0
                && t_wall.direct.lowpass_cutoff_hz < t_clear.direct.lowpass_cutoff_hz * 0.2,
            "concrete wall must muffle high frequencies: clear={} wall={}",
            t_clear.direct.lowpass_cutoff_hz,
            t_wall.direct.lowpass_cutoff_hz
        );
    }

    #[test]
    fn closed_room_produces_early_reflections_and_material_dependent_eyring_rt60() {
        let (room_bvh, room_normals) = build_closed_room_bvh(10.0, 4.0, 10.0);
        let emitter = AcousticEmitter::new("speaker", [-2.0, 0.0, 0.0], [0.0; 3]);
        let listener = AcousticListener::new(Se3::from_translation([2.0, 0.0, 0.0]), [0.0; 3]);

        let mut concrete_room = AcousticScene::new(&room_bvh, &room_normals);
        concrete_room.default_material = AcousticMaterial::CONCRETE;
        let t_concrete = solve_acoustic_transfer(&concrete_room, &emitter, &listener);

        let mut fabric_room = AcousticScene::new(&room_bvh, &room_normals);
        fabric_room.default_material = AcousticMaterial::FABRIC;
        let t_fabric = solve_acoustic_transfer(&fabric_room, &emitter, &listener);

        assert!(
            !t_concrete.early_reflections.is_empty(),
            "enclosed room must produce deterministic early reflections"
        );
        assert!(
            t_concrete.early_reflections.iter().any(|r| r.order == 1),
            "must capture exact 1st-order specular wall reflections"
        );
        assert!(
            t_concrete.late_reverb.enclosure_factor > 0.9,
            "closed room must have near-unity enclosure: {}",
            t_concrete.late_reverb.enclosure_factor
        );
        assert!(
            t_concrete.late_reverb.rt60_sec > 2.0 && t_concrete.late_reverb.rt60_sec < 7.0,
            "10x4x10m concrete room Eyring RT60 should be ~3-5s, got {}",
            t_concrete.late_reverb.rt60_sec
        );
        assert!(
            t_fabric.late_reverb.rt60_sec < t_concrete.late_reverb.rt60_sec * 0.15,
            "fabric-treated room must have much shorter RT60 than concrete: fabric={} concrete={}",
            t_fabric.late_reverb.rt60_sec,
            t_concrete.late_reverb.rt60_sec
        );
    }

    proptest! {
        #[test]
        fn retarded_cone_satisfies_exact_null_equation_and_doppler_sign(
            dist in 0.5f64..100.0,
            v_approach in -180.0f64..180.0,
            v_listener_approach in -120.0f64..120.0,
        ) {
            // Source at -Z, listener at origin; +Z points from source to listener.
            let emitter = AcousticEmitter::new("s", [0.0, 0.0, -dist], [0.0, 0.0, v_approach]);
            // Listener approaching source means moving in -Z.
            let listener = AcousticListener::new(
                Se3::IDENTITY,
                [0.0, 0.0, -v_listener_approach],
            );
            let (direct, retarded_pos) =
                solve_retarded_direct_path(&emitter, &listener, 0.35, SPEED_OF_SOUND_MPS);

            // Null acoustic cone invariant: c * Delta == ||x_r - x_s(tau)||.
            let lhs = SPEED_OF_SOUND_MPS * direct.delay_sec;
            let rhs = len3(sub3(listener.pose.trans, retarded_pos));
            prop_assert!((lhs - rhs).abs() < 1e-6 * (1.0 + rhs), "lhs={lhs} rhs={rhs}");

            // Doppler sign invariant: net approach => D > 1; net recession => D < 1.
            let net = v_approach + v_listener_approach;
            if net > 1.0 {
                prop_assert!(direct.doppler_ratio > 1.0, "net={net} D={}", direct.doppler_ratio);
            } else if net < -1.0 {
                prop_assert!(direct.doppler_ratio < 1.0, "net={net} D={}", direct.doppler_ratio);
            }
        }

        #[test]
        fn acoustic_transfer_is_deterministic_and_se3_rotations_rotate_doa(
            yaw in -std::f64::consts::PI..std::f64::consts::PI,
            sx in -3.0f64..3.0,
            sz in -3.0f64..3.0,
        ) {
            let (room_bvh, room_normals) = build_closed_room_bvh(10.0, 4.0, 10.0);
            let scene = AcousticScene::new(&room_bvh, &room_normals);
            let emitter = AcousticEmitter::new("src", [sx, 0.0, sz], [0.0; 3]);
            let rot = Quat::from_axis_angle([0.0, 1.0, 0.0], yaw);
            let listener = AcousticListener::new(Se3::new(rot, [0.0, 0.0, 0.0]), [0.0; 3]);

            let a = solve_acoustic_transfer(&scene, &emitter, &listener);
            let b = solve_acoustic_transfer(&scene, &emitter, &listener);
            prop_assert_eq!(&a, &b);
            prop_assert!(a.direct.gain.is_finite());
            prop_assert!(a.direct.lowpass_cutoff_hz.is_finite());
            prop_assert!(a.late_reverb.rt60_sec.is_finite());
        }
    }

    #[test]
    fn cardioid_directivity_attenuates_off_axis_and_nulls_behind() {
        let listener = AcousticListener::new(Se3::IDENTITY, [0.0; 3]);
        // Gauge listener-local convention is (+X right, +Y down, +Z forward); emitter at +Z facing -Z is on-axis.
        let mut front = AcousticEmitter::new("front", [0.0, 0.0, 3.0], [0.0; 3]);
        front.forward = [0.0, 0.0, -1.0];
        front.directivity = 1.0;

        let mut side = front.clone();
        side.position = [3.0, 0.0, 0.0];
        side.forward = [-1.0, 0.0, 0.0];

        let mut back = front.clone();
        back.position = [0.0, 0.0, -3.0];
        back.forward = [0.0, 0.0, 1.0];

        let (d_front, _) = solve_retarded_direct_path(&front, &listener, 0.35, SPEED_OF_SOUND_MPS);
        let (d_side, _) = solve_retarded_direct_path(&side, &listener, 0.35, SPEED_OF_SOUND_MPS);
        let (d_back, _) = solve_retarded_direct_path(&back, &listener, 0.35, SPEED_OF_SOUND_MPS);

        assert!(
            d_front.gain > d_side.gain && d_side.gain > d_back.gain,
            "cardioid directivity must decrease monotonically front > side > back: front={} side={} back={}",
            d_front.gain,
            d_side.gain,
            d_back.gain
        );
        assert!(
            d_back.gain < 1e-6,
            "full cardioid behind listener must have rear null, got {}",
            d_back.gain
        );
    }
}
