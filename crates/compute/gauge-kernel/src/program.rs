//! Safe, bounded, pure-functional Kernel DSL compiler for GAUGE.
//!
//! Compiles a single declarative kernel source string into an E-Graph-optimized SSA
//! [`crate::ir::Graph`] that executes identically across three backends:
//!
//! 1. **CPU (`f32`)**: direct evaluation via [`CompiledProgram::eval_pixel`] (2D `Image`) or
//!    [`CompiledProgram::eval_surface`] / [`CompiledProgram::eval_surface_slice`] (3D `Surface`).
//! 2. **Forward-mode AD (`Dual`)**: exact analytical derivatives via [`CompiledProgram::eval_dual`]
//!    and [`CompiledProgram::eval_surface_dual`], differentiating cleanly through arithmetic,
//!    transcendentals, color-gauge ops, bilinear 2D texture/AOV sampling, and 3D surface inputs.
//! 3. **GPU (`WGSL`)**: OpenCL-safe compute shader via [`CompiledProgram::emit_wgsl`], targeting
//!    the 4-binding `gauge_gpu::kernel_layout` (effects & binary transitions), the 8-binding AOV
//!    layout (`src`, `aux`, `depth`, `normal`, `velocity`, `ids`) for 3D camera optics, or the
//!    3-binding storage-buffer layout (`gauge_gpu::surface_kernel_layout`, `fn fused_surface`) for
//!    [`KernelDomain::Surface`] shaders.
//!
//! Multiple kernel stages compose as an **operator monoid** ([`CompiledProgram::compose`] /
//! [`CompiledProgram::compose_surface`]): chaining $K$ programs wires each stage's output into
//! the next stage's `color` (`base_color`) input inside a single SSA graph before bounded E-Graph
//! saturation, collapsing multi-pass stacks into one GPU compute dispatch and cancelling redundant
//! `lin_to_srgb ∘ srgb_to_lin` color-gauge pairs.

use crate::dual::Dual;
use crate::egraph::EGraphLimits;
pub use crate::ir::CpuScratch;
use crate::ir::{CpuPixelInput, CpuPlan, Graph, GraphStats, Sym};
use crate::Num;
use std::collections::HashMap;
use std::fmt;
use std::sync::OnceLock;

/// Maximum `vec4<f32>` slots packed into one fused uniform buffer (2048 bytes, well inside the
/// 16 KB guaranteed uniform buffer limit).
pub const MAX_FUSED_VEC4S: usize = 128;

/// Maximum kernel source size in bytes (16 KiB).
pub const MAX_SOURCE_BYTES: usize = 16 * 1024;
/// Maximum AST nesting depth.
pub const MAX_AST_DEPTH: usize = 64;
/// Maximum iterations per bounded `for` loop.
pub const MAX_LOOP_ITERS: usize = 64;
/// Maximum total unrolled loop iterations across one program.
pub const MAX_TOTAL_LOOP_ITERS: usize = 256;
/// Maximum SSA nodes permitted in one compiled program.
pub const MAX_IR_NODES: usize = 8192;
/// Maximum stages fused into one composed program (`2 + 4 * 31 = 126 <= 128` vec4 uniform slots).
pub const MAX_COMPOSED_STAGES: usize = 31;

/// Texture slot indices encoded into [`crate::ir::Op::Sample2D`].
pub const TEX_COLOR: u8 = 0;
pub const TEX_AUX: u8 = 1;
pub const TEX_DEPTH: u8 = 2;
pub const TEX_NORMAL: u8 = 3;
pub const TEX_VELOCITY: u8 = 4;
pub const TEX_IDS: u8 = 5;
/// A transition's third picture, beside the two it mixes: the track its `aux` names.
pub const TEX_THIRD: u8 = 6;

/// Number of packed `vec4<f32>` elements per [`SurfacePoint`] in storage-buffer Surface WGSL.
pub const SURFACE_POINT_VEC4S: usize = 5;
/// 1D compute workgroup width for emitted Surface-domain WGSL shaders.
pub const SURFACE_WORKGROUP_SIZE: u32 = 64;

/// Execution domain of a compiled Gauge Kernel DSL program.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum KernelDomain {
    /// 2D screen-space image/AOV compute domain (`@workgroup_size(16, 16)`, `fn fused`).
    #[default]
    Image,
    /// 3D manifold surface-point compute domain (`@workgroup_size(64, 1, 1)`, `fn fused_surface`)
    /// evaluating pointwise PBR / geometric shaders over packed storage buffers (`uv`,
    /// `world_pos`, `normal`, `view_dir`, `base_color`, `roughness`, `metallic`, `curvature`).
    Surface,
    /// 3D Houdini-style Geometry Wrangle compute domain (`@workgroup_size(64, 1, 1)`,
    /// `fn fused_geometry`) evaluating pointwise procedural deformation and attribute expressions
    /// over `GeoTable` points (`P`/`pos`, `N`/`normal`, `Cd`/`color`, `rest`, `pscale`, `id`,
    /// `curvature`, `uv`, `ptnum`, `numpt`).
    Geometry,
    /// 1D sample-accurate Audio DSP / waveshaper / synthesizer compute domain
    /// (`@workgroup_size(64, 1, 1)`, `fn fused_audio`) evaluating over packed [`AudioSamplePoint`]
    /// buffers (`sample`, `left`/`L`, `right`/`R`, `env`, `gain`, `phase`, `freq`, `sr`/`sample_rate`,
    /// `sample_time`, `norm_t`, `sample_idx`/`idx`, `num_samples`).
    Audio,
    /// 3D volumetric & continuum spacetime Field compute domain (`@workgroup_size(64, 1, 1)`,
    /// `fn fused_field`) evaluating pointwise expressions over packed [`FieldSamplePoint`] grids
    /// (`P`/`pos`/`world_pos`, `N`/`normal`, `v`/`vel`, `value`/`field`, `rho`/`density`,
    /// `temp`/`temperature`, `sdf`, `uv`, `ptnum`, `numpt`).
    Field,
}

/// Bitmask of inputs read by a compiled kernel program.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct InputMask(pub u32);

impl InputMask {
    pub const EMPTY: Self = Self(0);
    /// Reads primary input image (`color` or `a`) or surface `base_color`/`color`.
    pub const COLOR: Self = Self(1 << 0);
    /// Calls `sample(...)` with arbitrary UV coordinates (spatial / warp / stencil).
    pub const SPATIAL: Self = Self(1 << 1);
    /// Reads secondary input image (`b` / `aux`, e.g., binary transitions).
    pub const AUX: Self = Self(1 << 2);
    /// Reads 3D scene `depth` AOV (2D Image domain).
    pub const DEPTH: Self = Self(1 << 3);
    /// Reads 3D scene `normal(uv)` AOV (2D Image domain).
    pub const NORMAL: Self = Self(1 << 4);
    /// Reads 3D scene `velocity` (screen-space motion) AOV (2D Image domain).
    pub const VELOCITY: Self = Self(1 << 5);
    /// Reads `audio` or `onset` reactive uniforms.
    pub const AUDIO: Self = Self(1 << 6);
    /// Reads 3D scene `ids` (exact object/clip ID matte) AOV (2D Image domain).
    pub const IDS: Self = Self(1 << 7);
    /// Reads 3D surface/geometry `world_pos` / `pos` / `P` (`vec3`).
    pub const WORLD_POS: Self = Self(1 << 8);
    /// Reads 3D surface/geometry `normal` / `N` (`vec3`).
    pub const SURFACE_NORMAL: Self = Self(1 << 9);
    /// Reads 3D surface `view_dir` or geometry `rest` (`vec3`).
    pub const VIEW_DIR: Self = Self(1 << 10);
    /// Reads 3D surface PBR `roughness` or geometry `pscale` (`float`).
    pub const ROUGHNESS: Self = Self(1 << 11);
    /// Reads 3D surface PBR `metallic` or geometry `id` (`float`).
    pub const METALLIC: Self = Self(1 << 12);
    /// Reads 3D surface/geometry discrete mean `curvature` (`float`).
    pub const CURVATURE: Self = Self(1 << 13);
    /// Reads normalized `uv` coordinates (`vec2`).
    pub const UV: Self = Self(1 << 14);
    /// Reads Geometry Wrangle point index metadata (`ptnum`, `numpt`).
    pub const PT_INFO: Self = Self(1 << 15);
    /// Reads a transition's third picture (`aux` in a `kernel.transition`).
    pub const THIRD: Self = Self(1 << 16);

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    /// True if the program reads any 2D screen-space camera AOV (`depth`, `normal(uv)`,
    /// `velocity`, or `ids`) or a transition's third picture, and therefore requires the
    /// 9-binding AOV GPU layout.
    #[inline]
    pub const fn needs_aov_layout(self) -> bool {
        let wide = Self::DEPTH.0 | Self::NORMAL.0 | Self::VELOCITY.0 | Self::IDS.0 | Self::THIRD.0;
        (self.0 & wide) != 0
    }

    /// True if the program reads any 3D surface-manifold attribute (`world_pos`, `normal`,
    /// `view_dir`, `roughness`, `metallic`, `curvature`, or `pt_info`).
    #[inline]
    pub const fn needs_surface_inputs(self) -> bool {
        (self.0
            & (Self::WORLD_POS.0
                | Self::SURFACE_NORMAL.0
                | Self::VIEW_DIR.0
                | Self::ROUGHNESS.0
                | Self::METALLIC.0
                | Self::CURVATURE.0
                | Self::PT_INFO.0))
            != 0
    }

    /// True if the program is purely pointwise in `color` (does not call `sample(color, ...)` at
    /// displaced coordinates), allowing direct SSA chaining after a previous stage.
    #[inline]
    pub const fn is_pointwise_in_color(self) -> bool {
        !self.contains(Self::SPATIAL)
    }
}

/// Compile error with byte span/message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompileError {
    pub position: usize,
    pub message: String,
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "kernel error at byte {}: {}",
            self.position, self.message
        )
    }
}

impl std::error::Error for CompileError {}

/// Runtime parameters passed into one kernel stage (4 `vec4<f32>` slots).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StageParams {
    pub p: [f32; 8],
    pub c0: [f32; 4],
    pub c1: [f32; 4],
}

impl Default for StageParams {
    fn default() -> Self {
        Self {
            p: [0.0; 8],
            c0: [1.0, 1.0, 1.0, 1.0],
            c1: [0.0, 0.0, 0.0, 1.0],
        }
    }
}

/// Frame-level uniforms passed to a compiled kernel (header + per-stage params).
#[derive(Clone, Debug, PartialEq)]
pub struct ProgramUniforms {
    /// Clip or sequence time in seconds.
    pub time: f32,
    /// Transition progress in `[0, 1]`.
    pub progress: f32,
    /// Audio percussive onset in `[0, 1]`.
    pub onset: f32,
    /// Dry/wet mix in `[0, 1]` (1.0 = full effect).
    pub mix: f32,
    /// Audio bands `[rms, bass, mid, high]` in `[0, 1]`.
    pub audio: [f32; 4],
    /// Stage parameter blocks (`len() >= 1`, one per fused stage).
    pub stages: Vec<StageParams>,
}

impl Default for ProgramUniforms {
    fn default() -> Self {
        Self {
            time: 0.0,
            progress: 0.0,
            onset: 0.0,
            mix: 1.0,
            audio: [0.0; 4],
            stages: vec![StageParams::default()],
        }
    }
}

impl ProgramUniforms {
    /// Single-stage uniforms convenience constructor.
    pub fn single(stage: StageParams) -> Self {
        Self {
            stages: vec![stage],
            ..Self::default()
        }
    }

    /// Pack into `vec4<f32>` uniform slots matching the WGSL shader layout:
    /// - `u.p[0]` = `[time, u, onset, mix]`
    /// - `u.p[1]` = `[audio.rms, audio.bass, audio.mid, audio.high]`
    /// - `u.p[2 + 4*k]` = `[p0, p1, p2, p3]`
    /// - `u.p[3 + 4*k]` = `[p4, p5, p6, p7]`
    /// - `u.p[4 + 4*k]` = `c0`
    /// - `u.p[5 + 4*k]` = `c1`
    pub fn pack(&self) -> Vec<[f32; 4]> {
        let mut out = Vec::with_capacity(2 + 4 * self.stages.len());
        out.push([self.time, self.progress, self.onset, self.mix]);
        out.push(self.audio);
        for st in &self.stages {
            out.push([st.p[0], st.p[1], st.p[2], st.p[3]]);
            out.push([st.p[4], st.p[5], st.p[6], st.p[7]]);
            out.push(st.c0);
            out.push(st.c1);
        }
        out.truncate(MAX_FUSED_VEC4S);
        out
    }

    /// Pack into the full fixed-size `[ [f32; 4]; MAX_FUSED_VEC4S ]` buffer expected by the WGSL
    /// `struct Uniforms { p: array<vec4<f32>, MAX_FUSED_VEC4S> }` binding.
    pub fn pack_padded(&self) -> Vec<[f32; 4]> {
        let mut out = self.pack();
        out.resize(MAX_FUSED_VEC4S, [0.0; 4]);
        out
    }
}

/// Borrowed RGBA32F image plane for CPU / AD evaluation.
#[derive(Clone, Copy, Debug)]
pub struct ImageView<'a> {
    pub px: &'a [f32],
    pub w: usize,
    pub h: usize,
}

impl<'a> ImageView<'a> {
    pub fn new(px: &'a [f32], w: usize, h: usize) -> Self {
        Self { px, w, h }
    }

    /// Fetch pixel `(x, y)` clamped to bounds.
    #[inline]
    pub fn at(&self, x: isize, y: isize) -> [f32; 4] {
        if self.w == 0 || self.h == 0 || self.px.len() < self.w * self.h * 4 {
            return [0.0; 4];
        }
        let cx = x.clamp(0, self.w as isize - 1) as usize;
        let cy = y.clamp(0, self.h as isize - 1) as usize;
        let base = (cy * self.w + cx) * 4;
        [
            self.px[base],
            self.px[base + 1],
            self.px[base + 2],
            self.px[base + 3],
        ]
    }

    /// Differentiable bilinear clamped sampling at normalized UV `(u, v)` generic over [`Num`].
    ///
    /// Matches the WGSL `sample_2d_*` helpers (pixel-center convention `u * w - 0.5`) and
    /// propagates exact spatial derivatives `∂I/∂u, ∂I/∂v` when `N = Dual`.
    pub fn sample_bilinear_num<N: Num>(&self, u: N, v: N, uv_val: (f32, f32)) -> [N; 4] {
        if self.w == 0 || self.h == 0 || self.px.len() < self.w * self.h * 4 {
            return [N::lit(0.0); 4];
        }
        let wf = self.w as f32;
        let hf = self.h as f32;
        let u_s = if uv_val.0.is_finite() {
            uv_val.0.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let v_s = if uv_val.1.is_finite() {
            uv_val.1.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let u_clean = if uv_val.0.is_finite() {
            u.clamp(N::lit(0.0), N::lit(1.0))
        } else {
            N::lit(0.0)
        };
        let v_clean = if uv_val.1.is_finite() {
            v.clamp(N::lit(0.0), N::lit(1.0))
        } else {
            N::lit(0.0)
        };
        let fx = u_clean * N::lit(wf) - N::lit(0.5);
        let fy = v_clean * N::lit(hf) - N::lit(0.5);
        let fx_v = u_s * wf - 0.5;
        let fy_v = v_s * hf - 0.5;
        let x0 = fx_v.floor() as isize;
        let y0 = fy_v.floor() as isize;
        let tx = fx - N::lit(x0 as f32);
        let ty = fy - N::lit(y0 as f32);
        let ox = N::lit(1.0) - tx;
        let oy = N::lit(1.0) - ty;

        let p00 = self.at(x0, y0);
        let p10 = self.at(x0 + 1, y0);
        let p01 = self.at(x0, y0 + 1);
        let p11 = self.at(x0 + 1, y0 + 1);

        let w00 = ox * oy;
        let w10 = tx * oy;
        let w01 = ox * ty;
        let w11 = tx * ty;
        std::array::from_fn(|c| {
            N::lit(p00[c]) * w00
                + N::lit(p10[c]) * w10
                + N::lit(p01[c]) * w01
                + N::lit(p11[c]) * w11
        })
    }

    /// Nearest-neighbor clamped sampling at normalized UV `(u, v)`.
    ///
    /// Used for discrete categorical buffers (`TEX_IDS`) where bilinear blending would invent
    /// nonexistent object IDs along object silhouettes.
    #[inline]
    pub fn sample_nearest(&self, u: f32, v: f32) -> [f32; 4] {
        if self.w == 0 || self.h == 0 || self.px.len() < self.w * self.h * 4 {
            return [0.0; 4];
        }
        let u_s = if u.is_finite() {
            u.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let v_s = if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let ix = (u_s * self.w as f32).floor() as isize;
        let iy = (v_s * self.h as f32).floor() as isize;
        self.at(ix, iy)
    }
}

/// Complete set of input buffers bound for CPU / Dual evaluation of a compiled program.
#[derive(Clone, Copy, Debug)]
pub struct EvalContext<'a> {
    pub color: ImageView<'a>,
    pub aux: Option<ImageView<'a>>,
    pub depth: Option<ImageView<'a>>,
    pub normal: Option<ImageView<'a>>,
    pub velocity: Option<ImageView<'a>>,
    pub ids: Option<ImageView<'a>>,
    /// A transition's third picture ([`TEX_THIRD`]).
    pub third: Option<ImageView<'a>>,
    pub uniforms: &'a ProgramUniforms,
}

/// One 3D surface sample point evaluated by a [`KernelDomain::Surface`] kernel program.
///
/// Packs losslessly into [`SURFACE_POINT_VEC4S`] (`5`) contiguous `vec4<f32>` elements (`80`
/// bytes, 16-byte aligned) for zero-padding WGSL/OpenCL storage-buffer dispatch:
/// - `[0]` = `base_color` (`rgba`)
/// - `[1]` = `[world_pos.x, world_pos.y, world_pos.z, roughness]`
/// - `[2]` = `[normal.x, normal.y, normal.z, metallic]`
/// - `[3]` = `[view_dir.x, view_dir.y, view_dir.z, curvature]`
/// - `[4]` = `[uv.x, uv.y, 0.0, 0.0]`
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfacePoint {
    pub uv: [f32; 2],
    pub world_pos: [f32; 3],
    pub normal: [f32; 3],
    pub view_dir: [f32; 3],
    pub base_color: [f32; 4],
    pub roughness: f32,
    pub metallic: f32,
    /// Optional scalar mean curvature `H` (e.g., from `gauge_geom::dec::CotangentOperator`).
    pub curvature: f32,
}

impl Default for SurfacePoint {
    fn default() -> Self {
        Self {
            uv: [0.0, 0.0],
            world_pos: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            view_dir: [0.0, 0.0, 1.0],
            base_color: [1.0, 1.0, 1.0, 1.0],
            roughness: 0.5,
            metallic: 0.0,
            curvature: 0.0,
        }
    }
}

impl SurfacePoint {
    /// Pack this surface point into `5` `vec4<f32>` slots matching the `fused_surface` WGSL
    /// storage-buffer layout.
    #[inline]
    pub const fn pack_vec4s(&self) -> [[f32; 4]; SURFACE_POINT_VEC4S] {
        [
            self.base_color,
            [
                self.world_pos[0],
                self.world_pos[1],
                self.world_pos[2],
                self.roughness,
            ],
            [
                self.normal[0],
                self.normal[1],
                self.normal[2],
                self.metallic,
            ],
            [
                self.view_dir[0],
                self.view_dir[1],
                self.view_dir[2],
                self.curvature,
            ],
            [self.uv[0], self.uv[1], 0.0, 0.0],
        ]
    }

    #[inline]
    fn to_cpu_input(self) -> CpuPixelInput {
        CpuPixelInput {
            src_px: self.base_color,
            px: [0.0, 0.0],
            size: [0.0, 0.0],
            uv: self.uv,
            world_pos: self.world_pos,
            surface_normal: self.normal,
            view_dir: self.view_dir,
            roughness: self.roughness,
            metallic: self.metallic,
            curvature: self.curvature,
            pt_info: [0.0, 0.0],
        }
    }
}

/// Pack a slice of [`SurfacePoint`] values into flat `vec4<f32>` elements (`points.len() * 5`)
/// for uploading to binding `@group(0) @binding(1)` of a [`KernelDomain::Surface`] shader.
pub fn pack_surface_points(points: &[SurfacePoint]) -> Vec<[f32; 4]> {
    let mut out = Vec::with_capacity(points.len().saturating_mul(SURFACE_POINT_VEC4S));
    for pt in points {
        out.extend_from_slice(&pt.pack_vec4s());
    }
    out
}

/// One 3D procedural geometry point evaluated by a [`KernelDomain::Geometry`] Wrangle program.
///
/// Shares the exact 5-`vec4<f32>` packed storage-buffer layout with [`SurfacePoint`]:
/// - `[0]` = `color` (`Cd`: rgba)
/// - `[1]` = `[pos.x, pos.y, pos.z, pscale]`
/// - `[2]` = `[normal.x, normal.y, normal.z, id]`
/// - `[3]` = `[rest.x, rest.y, rest.z, curvature]`
/// - `[4]` = `[uv.x, uv.y, ptnum, numpt]`
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeoPoint {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub rest: [f32; 3],
    pub color: [f32; 4],
    pub uv: [f32; 2],
    pub pscale: f32,
    pub id: f32,
    pub curvature: f32,
    pub ptnum: f32,
    pub numpt: f32,
}

impl Default for GeoPoint {
    fn default() -> Self {
        Self {
            pos: [0.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
            rest: [0.0, 0.0, 0.0],
            color: [1.0, 1.0, 1.0, 1.0],
            uv: [0.0, 0.0],
            pscale: 1.0,
            id: 0.0,
            curvature: 0.0,
            ptnum: 0.0,
            numpt: 1.0,
        }
    }
}

impl GeoPoint {
    /// Pack this geometry point into `5` `vec4<f32>` slots matching the `fused_geometry` WGSL
    /// storage-buffer layout.
    #[inline]
    pub const fn pack_vec4s(&self) -> [[f32; 4]; SURFACE_POINT_VEC4S] {
        [
            self.color,
            [self.pos[0], self.pos[1], self.pos[2], self.pscale],
            [self.normal[0], self.normal[1], self.normal[2], self.id],
            [self.rest[0], self.rest[1], self.rest[2], self.curvature],
            [self.uv[0], self.uv[1], self.ptnum, self.numpt],
        ]
    }

    #[inline]
    fn to_cpu_input(self) -> CpuPixelInput {
        CpuPixelInput {
            src_px: self.color,
            px: [0.0, 0.0],
            size: [0.0, 0.0],
            uv: self.uv,
            world_pos: self.pos,
            surface_normal: self.normal,
            view_dir: self.rest,
            roughness: self.pscale,
            metallic: self.id,
            curvature: self.curvature,
            pt_info: [self.ptnum, self.numpt],
        }
    }
}

/// Pack a slice of [`GeoPoint`] values into flat `vec4<f32>` elements (`points.len() * 5`)
/// for uploading to binding `@group(0) @binding(1)` of a [`KernelDomain::Geometry`] shader.
pub fn pack_geo_points(points: &[GeoPoint]) -> Vec<[f32; 4]> {
    let mut out = Vec::with_capacity(points.len().saturating_mul(SURFACE_POINT_VEC4S));
    for pt in points {
        out.extend_from_slice(&pt.pack_vec4s());
    }
    out
}

/// One stereo audio sample frame evaluated by a [`KernelDomain::Audio`] DSP kernel program.
///
/// Shares the exact 5-`vec4<f32>` packed storage-buffer layout with [`SurfacePoint`]/[`GeoPoint`]:
/// - `[0]` = `[left, right, env, gain]`
/// - `[1]` = `[phase, freq_hz, sample_rate, sample_time]`
/// - `[2]` = `[0.0, 0.0, 0.0, norm_t]`
/// - `[3]` = `[0.0, 0.0, 0.0, 0.0]`
/// - `[4]` = `[norm_t, sample_time, sample_idx, num_samples]`
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioSamplePoint {
    pub left: f32,
    pub right: f32,
    pub env: f32,
    pub gain: f32,
    pub phase: f32,
    pub freq_hz: f32,
    pub sample_rate: f32,
    pub sample_time: f32,
    pub norm_t: f32,
    pub sample_idx: f32,
    pub num_samples: f32,
}

impl Default for AudioSamplePoint {
    fn default() -> Self {
        Self {
            left: 0.0,
            right: 0.0,
            env: 1.0,
            gain: 1.0,
            phase: 0.0,
            freq_hz: 440.0,
            sample_rate: 48_000.0,
            sample_time: 0.0,
            norm_t: 0.0,
            sample_idx: 0.0,
            num_samples: 1.0,
        }
    }
}

impl AudioSamplePoint {
    /// Pack this sample into `5` `vec4<f32>` slots matching the `fused_audio` WGSL storage layout.
    #[inline]
    pub const fn pack_vec4s(&self) -> [[f32; 4]; SURFACE_POINT_VEC4S] {
        [
            [self.left, self.right, self.env, self.gain],
            [self.phase, self.freq_hz, self.sample_rate, self.sample_time],
            [0.0, 0.0, 0.0, self.norm_t],
            [0.0, 0.0, 0.0, 0.0],
            [
                self.norm_t,
                self.sample_time,
                self.sample_idx,
                self.num_samples,
            ],
        ]
    }

    #[inline]
    fn to_cpu_input(self) -> CpuPixelInput {
        CpuPixelInput {
            src_px: [self.left, self.right, self.env, self.gain],
            px: [0.0, 0.0],
            size: [0.0, 0.0],
            uv: [self.norm_t, self.sample_time],
            world_pos: [self.phase, self.freq_hz, self.sample_rate],
            surface_normal: [0.0, 0.0, 0.0],
            view_dir: [0.0, 0.0, 0.0],
            roughness: self.sample_time,
            metallic: self.norm_t,
            curvature: 0.0,
            pt_info: [self.sample_idx, self.num_samples],
        }
    }
}

/// Pack a slice of [`AudioSamplePoint`] values into flat `vec4<f32>` elements (`points.len() * 5`)
/// for uploading to binding `@group(0) @binding(1)` of a [`KernelDomain::Audio`] shader.
pub fn pack_audio_samples(samples: &[AudioSamplePoint]) -> Vec<[f32; 4]> {
    let mut out = Vec::with_capacity(samples.len().saturating_mul(SURFACE_POINT_VEC4S));
    for s in samples {
        out.extend_from_slice(&s.pack_vec4s());
    }
    out
}

/// One 3D spacetime continuum/volumetric field sample evaluated by a [`KernelDomain::Field`] kernel.
///
/// Shares the exact 5-`vec4<f32>` packed storage-buffer layout:
/// - `[0]` = `value` (`vec4`: arbitrary multi-channel field payload)
/// - `[1]` = `[pos.x, pos.y, pos.z, density]`
/// - `[2]` = `[normal.x, normal.y, normal.z, temperature]`
/// - `[3]` = `[vel.x, vel.y, vel.z, sdf]`
/// - `[4]` = `[uv.x, uv.y, ptnum, numpt]`
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FieldSamplePoint {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub vel: [f32; 3],
    pub value: [f32; 4],
    pub density: f32,
    pub temperature: f32,
    pub sdf: f32,
    pub uv: [f32; 2],
    pub ptnum: f32,
    pub numpt: f32,
}

impl Default for FieldSamplePoint {
    fn default() -> Self {
        Self {
            pos: [0.0; 3],
            normal: [0.0, 1.0, 0.0],
            vel: [0.0; 3],
            value: [0.0, 0.0, 0.0, 1.0],
            density: 0.0,
            temperature: 293.15,
            sdf: 0.0,
            uv: [0.0; 2],
            ptnum: 0.0,
            numpt: 1.0,
        }
    }
}

impl FieldSamplePoint {
    /// Pack this field sample into `5` `vec4<f32>` slots matching the `fused_field` WGSL layout.
    #[inline]
    pub const fn pack_vec4s(&self) -> [[f32; 4]; SURFACE_POINT_VEC4S] {
        [
            self.value,
            [self.pos[0], self.pos[1], self.pos[2], self.density],
            [
                self.normal[0],
                self.normal[1],
                self.normal[2],
                self.temperature,
            ],
            [self.vel[0], self.vel[1], self.vel[2], self.sdf],
            [self.uv[0], self.uv[1], self.ptnum, self.numpt],
        ]
    }

    #[inline]
    fn to_cpu_input(self) -> CpuPixelInput {
        CpuPixelInput {
            src_px: self.value,
            px: [0.0, 0.0],
            size: [0.0, 0.0],
            uv: self.uv,
            world_pos: self.pos,
            surface_normal: self.normal,
            view_dir: self.vel,
            roughness: self.density,
            metallic: self.temperature,
            curvature: self.sdf,
            pt_info: [self.ptnum, self.numpt],
        }
    }
}

/// Pack a slice of [`FieldSamplePoint`] values into flat `vec4<f32>` elements (`points.len() * 5`)
/// for uploading to binding `@group(0) @binding(1)` of a [`KernelDomain::Field`] shader.
pub fn pack_field_points(points: &[FieldSamplePoint]) -> Vec<[f32; 4]> {
    let mut out = Vec::with_capacity(points.len().saturating_mul(SURFACE_POINT_VEC4S));
    for pt in points {
        out.extend_from_slice(&pt.pack_vec4s());
    }
    out
}

/// Which scalar input to differentiate with respect to during [`CompiledProgram::eval_dual`] or
/// [`CompiledProgram::eval_surface_dual`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DualSeed {
    /// Differentiate w.r.t. parameter `p[index]` (`0..8`) of `stage`.
    Param { stage: usize, index: usize },
    /// Differentiate w.r.t. `time`.
    Time,
    /// Differentiate w.r.t. transition progress `u`.
    Progress,
    /// Differentiate w.r.t. horizontal normalized coordinate `uv.x`.
    UvX,
    /// Differentiate w.r.t. vertical normalized coordinate `uv.y`.
    UvY,
    /// Differentiate w.r.t. primary input color / `base_color` channel (`0..4`).
    ColorChannel(usize),
    /// Differentiate w.r.t. 3D `world_pos` axis (`0..3`, Surface domain).
    WorldPos(usize),
    /// Differentiate w.r.t. 3D `normal` axis (`0..3`, Surface domain).
    Normal(usize),
    /// Differentiate w.r.t. 3D `view_dir` axis (`0..3`, Surface domain).
    ViewDir(usize),
    /// Differentiate w.r.t. scalar `roughness` (Surface domain).
    Roughness,
    /// Differentiate w.r.t. scalar `metallic` (Surface domain).
    Metallic,
    /// Differentiate w.r.t. scalar mean `curvature` (Surface domain).
    Curvature,
}

/// Compiled WGSL shader artifact produced from a [`CompiledProgram`].
#[derive(Clone, Debug)]
pub struct ProgramShader {
    pub wgsl: String,
    pub stats: GraphStats,
    pub inputs: InputMask,
    pub domain: KernelDomain,
    pub entry_point: &'static str,
    pub uniform_vec4s: usize,
    pub stage_count: usize,
}

/// An E-Graph-optimized, validated, deterministic kernel program ready for CPU, Dual AD, and GPU.
pub struct CompiledProgram {
    graph: Graph,
    roots: [Sym; 4],
    cpu_plan: CpuPlan,
    wgsl_cache: OnceLock<ProgramShader>,
    domain: KernelDomain,
    inputs: InputMask,
    stage_count: usize,
    stats: GraphStats,
}

impl Clone for CompiledProgram {
    fn clone(&self) -> Self {
        let wgsl_cache = OnceLock::new();
        if let Some(shader) = self.wgsl_cache.get() {
            let _ = wgsl_cache.set(shader.clone());
        }
        Self {
            graph: self.graph.clone(),
            roots: self.roots,
            cpu_plan: self.cpu_plan.clone(),
            wgsl_cache,
            domain: self.domain,
            inputs: self.inputs,
            stage_count: self.stage_count,
            stats: self.stats,
        }
    }
}

impl fmt::Debug for CompiledProgram {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompiledProgram")
            .field("domain", &self.domain)
            .field("inputs", &self.inputs)
            .field("stage_count", &self.stage_count)
            .field("stats", &self.stats)
            .finish()
    }
}

impl CompiledProgram {
    /// Compile a single 2D Image-domain Gauge Kernel DSL program into an E-Graph-optimized SSA graph.
    pub fn compile(source: &str) -> Result<Self, CompileError> {
        Self::compose_in_domain(KernelDomain::Image, &[source])
    }

    /// Compile a single 3D Surface-domain Gauge Kernel DSL shader into an E-Graph-optimized SSA graph.
    ///
    /// Exposes `uv`, `world_pos` (`pos`), `normal`, `view_dir`, `base_color` (`color`),
    /// `roughness`, `metallic`, `curvature`, `time` (`t`), `u`, `onset`, `audio`, `p0..p7`, `c0`,
    /// and `c1`. Rejects 2D image-only calls (`sample(...)`, `depth(uv)`, `normal(uv)`,
    /// `velocity(uv)`, `ids(uv)`) and identifiers (`px`, `size`, `a`, `b`).
    pub fn compile_surface(source: &str) -> Result<Self, CompileError> {
        Self::compose_in_domain(KernelDomain::Surface, &[source])
    }

    /// Compose $K \ge 1$ 2D Image-domain kernel programs into a single SSA graph (operator monoid)
    /// before bounded E-Graph saturation.
    ///
    /// Stage 0 may read `color` spatially (`sample(color, ...)`) as well as any AOVs; stages
    /// `1..K` wire the previous stage's output directly into `color` (and must be pointwise in
    /// `color` so no intermediate framebuffer is required).
    pub fn compose(sources: &[&str]) -> Result<Self, CompileError> {
        Self::compose_in_domain(KernelDomain::Image, sources)
    }

    /// Compile a single 3D Geometry Wrangle program into an E-Graph-optimized SSA graph.
    ///
    /// Exposes Houdini-style point attributes: `P` / `pos` / `world_pos` (`vec3`), `N` / `normal`
    /// (`vec3`), `Cd` / `color` / `base_color` (`vec4`), `rest` (`vec3`), `pscale` (`float`),
    /// `id` (`float`), `curvature` (`float`), `uv` (`vec2`), `ptnum` (`float`), `numpt` (`float`),
    /// `time` (`t`), `u`, `p0..p7`, `c0`, `c1`. Accepts `float`, `vec2`, `vec3`, or `vec4` output.
    pub fn compile_geometry(source: &str) -> Result<Self, CompileError> {
        Self::compose_in_domain(KernelDomain::Geometry, &[source])
    }

    /// Compose $K \ge 1$ 3D Geometry Wrangle stages into a single SSA graph before E-Graph
    /// saturation.
    pub fn compose_geometry(sources: &[&str]) -> Result<Self, CompileError> {
        Self::compose_in_domain(KernelDomain::Geometry, sources)
    }

    /// Compile a single 1D Audio DSP / waveshaper / synth program into an E-Graph-optimized SSA
    /// graph (`KernelDomain::Audio`, emitting `fn fused_audio`).
    pub fn compile_audio(source: &str) -> Result<Self, CompileError> {
        Self::compose_in_domain(KernelDomain::Audio, &[source])
    }

    /// Compose $K \ge 1$ 1D Audio DSP stages into a single SSA graph (operator monoid), wiring
    /// each stage's output into the next stage's `sample`/`left`/`right` inputs before saturation.
    pub fn compose_audio(sources: &[&str]) -> Result<Self, CompileError> {
        Self::compose_in_domain(KernelDomain::Audio, sources)
    }

    /// Compile a single 3D volumetric/continuum spacetime Field kernel into an E-Graph-optimized
    /// SSA graph (`KernelDomain::Field`, emitting `fn fused_field`).
    pub fn compile_field(source: &str) -> Result<Self, CompileError> {
        Self::compose_in_domain(KernelDomain::Field, &[source])
    }

    /// Compose $K \ge 1$ 3D spacetime Field stages into a single SSA graph before saturation.
    pub fn compose_field(sources: &[&str]) -> Result<Self, CompileError> {
        Self::compose_in_domain(KernelDomain::Field, sources)
    }

    /// Compose $K \ge 1$ 3D Surface-domain shaders into a single SSA graph before bounded E-Graph
    /// saturation, chaining each stage's `vec4` output directly into the next stage's
    /// `base_color` (`color`) input.
    pub fn compose_surface(sources: &[&str]) -> Result<Self, CompileError> {
        Self::compose_in_domain(KernelDomain::Surface, sources)
    }

    /// Compile a `kernel.transition`: a 2D Image-domain program whose `b` is the picture it mixes
    /// in and whose `aux` is a third picture ([`TEX_THIRD`]), where an effect's `aux` is its `b`.
    pub fn compile_transition(source: &str) -> Result<Self, CompileError> {
        Self::compose_reading(
            KernelDomain::Image,
            (TEX_THIRD, InputMask::THIRD),
            &[source],
        )
    }

    /// Compose $K \ge 1$ kernel programs in an explicit [`KernelDomain`]. Mixing `Image` and
    /// `Surface` constructs inside the same chain returns a [`CompileError`].
    pub fn compose_in_domain(domain: KernelDomain, sources: &[&str]) -> Result<Self, CompileError> {
        Self::compose_reading(domain, (TEX_AUX, InputMask::AUX), sources)
    }

    /// [`Self::compose_in_domain`], with the slot and flag that `sample(aux, ..)` reads.
    fn compose_reading(
        domain: KernelDomain,
        aux: (u8, InputMask),
        sources: &[&str],
    ) -> Result<Self, CompileError> {
        if sources.is_empty() {
            return Err(CompileError {
                position: 0,
                message: "cannot compile an empty kernel chain".into(),
            });
        }
        if sources.len() > MAX_COMPOSED_STAGES {
            return Err(CompileError {
                position: 0,
                message: format!(
                    "kernel chain has {} stages, exceeding limit {}",
                    sources.len(),
                    MAX_COMPOSED_STAGES
                ),
            });
        }

        let mut parsed = Vec::with_capacity(sources.len());
        for src in sources {
            if src.len() > MAX_SOURCE_BYTES {
                return Err(CompileError {
                    position: 0,
                    message: format!("kernel source exceeds {MAX_SOURCE_BYTES} bytes"),
                });
            }
            let tokens = tokenize(src)?;
            let mut parser = Parser::new(&tokens, src.len());
            let block = parser.parse_program()?;
            parsed.push(block);
        }

        let (raw_graph, trace_res) = Graph::trace(
            || -> Result<([Sym; 4], InputMask), CompileError> {
                let mut total_mask = InputMask::EMPTY;
                let mut total_loop_iters = 0usize;
                let mut current_color: Option<[Sym; 4]> = None;

                for (stage_idx, block) in parsed.iter().enumerate() {
                    let mut lower = Lowerer {
                        domain,
                        aux,
                        stage: stage_idx,
                        env: HashMap::new(),
                        mask: InputMask::EMPTY,
                        incoming_color: current_color,
                        total_loop_iters: &mut total_loop_iters,
                    };
                    let out = lower.lower_block(block)?;
                    if stage_idx > 0 && lower.mask.contains(InputMask::SPATIAL) {
                        return Err(CompileError {
                            position: 0,
                            message: format!(
                                "composed stage {stage_idx} calls spatial sample(color, ...); only stage 0 may displace primary color in a fused chain"
                            ),
                        });
                    }
                    total_mask = total_mask.union(lower.mask);
                    current_color = Some(out);
                }
                Ok((current_color.expect("non-empty"), total_mask))
            },
        );

        let (roots, inputs) = trace_res?;
        if raw_graph.node_count() > MAX_IR_NODES {
            return Err(CompileError {
                position: 0,
                message: format!(
                    "compiled kernel IR has {} nodes, exceeding limit {MAX_IR_NODES}",
                    raw_graph.node_count()
                ),
            });
        }

        let (opt_graph, opt_roots) = raw_graph.saturate_egraph(&roots, EGraphLimits::default());
        let roots_arr = [opt_roots[0], opt_roots[1], opt_roots[2], opt_roots[3]];
        let cpu_plan = opt_graph.compile_cpu_plan(roots_arr);
        let (_, _, stats) = opt_graph.emit_wgsl_body(&roots_arr, "    ");
        Ok(Self {
            graph: opt_graph,
            roots: roots_arr,
            cpu_plan,
            wgsl_cache: OnceLock::new(),
            domain,
            inputs,
            stage_count: sources.len(),
            stats,
        })
    }

    #[inline]
    pub fn domain(&self) -> KernelDomain {
        self.domain
    }

    pub fn inputs(&self) -> InputMask {
        self.inputs
    }

    pub fn stage_count(&self) -> usize {
        self.stage_count
    }

    pub fn stats(&self) -> GraphStats {
        self.stats
    }

    pub fn uniform_vec4s(&self) -> usize {
        2 + 4 * self.stage_count
    }

    /// 128-bit deterministic content fingerprint of the compiled, E-Graph-optimized program
    /// (suitable as a collision-free GPU pipeline cache key without formatting WGSL per frame).
    #[inline]
    pub fn fingerprint(&self) -> (u64, u64) {
        let (h1, h2) = self.cpu_plan.fingerprint();
        let dom_bit = match self.domain {
            KernelDomain::Image => 0u64,
            KernelDomain::Surface => 1u64 << 48,
            KernelDomain::Geometry => 2u64 << 48,
            KernelDomain::Audio => 3u64 << 48,
            KernelDomain::Field => 4u64 << 48,
        };
        let meta = dom_bit | ((self.inputs.0 as u64) << 16) | (self.stage_count as u64 & 0xffff);
        let mixed = meta.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        (
            h1 ^ mixed ^ (mixed >> 32),
            h2.wrapping_add(meta.rotate_left(23)),
        )
    }

    /// Cached WGSL shader artifact built once on first GPU cache miss.
    pub fn wgsl_cached(&self) -> &ProgramShader {
        self.wgsl_cache.get_or_init(|| self.emit_wgsl())
    }

    /// Zero-allocation CPU (`f32`) evaluation at pixel `(x, y)` using a caller-owned
    /// [`CpuScratch`] buffer and caller-packed uniforms.
    ///
    /// # Panics
    /// Panics if called on a [`KernelDomain::Surface`] program (use [`Self::eval_surface`]).
    #[inline]
    pub fn eval_pixel_scratch(
        &self,
        ctx: &EvalContext<'_>,
        packed: &[[f32; 4]],
        x: usize,
        y: usize,
        scratch: &mut CpuScratch,
    ) -> [f32; 4] {
        assert_eq!(
            self.domain,
            KernelDomain::Image,
            "cannot evaluate a Surface-domain program with eval_pixel*; use eval_surface*"
        );
        let src_px = ctx.color.at(x as isize, y as isize);
        let mix = clamp_mix(ctx.uniforms.mix);
        if mix <= 0.0 {
            return src_px;
        }
        let w = ctx.color.w.max(1) as f32;
        let h = ctx.color.h.max(1) as f32;
        let px_f = x as f32;
        let py_f = y as f32;
        let uv_x = (px_f + 0.5) / w;
        let uv_y = (py_f + 0.5) / h;
        let input = CpuPixelInput {
            src_px,
            px: [px_f, py_f],
            size: [w, h],
            uv: [uv_x, uv_y],
            ..CpuPixelInput::default()
        };

        let raw = self
            .cpu_plan
            .eval_f32(scratch, &input, packed, |tex, u, v| {
                sample_ctx_f32(ctx, tex, u, v)
            });
        if mix >= 1.0 {
            raw
        } else {
            std::array::from_fn(|i| src_px[i] + (raw[i] - src_px[i]) * mix)
        }
    }

    /// Zero-allocation in-place CPU (`f32`) evaluation at pixel `(x, y)` for programs that are
    /// pointwise in `color` ([`InputMask::is_pointwise_in_color`]). Callers pass the current
    /// pixel `src_px` directly without cloning the full `color` framebuffer.
    ///
    /// # Panics
    /// Panics if called on a [`KernelDomain::Surface`] program.
    #[inline]
    pub fn eval_pixel_in_place_scratch(
        &self,
        src_px: [f32; 4],
        ctx: &EvalContext<'_>,
        packed: &[[f32; 4]],
        x: usize,
        y: usize,
        scratch: &mut CpuScratch,
    ) -> [f32; 4] {
        assert_eq!(
            self.domain,
            KernelDomain::Image,
            "cannot evaluate a Surface-domain program with eval_pixel*; use eval_surface*"
        );
        let mix = clamp_mix(ctx.uniforms.mix);
        if mix <= 0.0 {
            return src_px;
        }
        let w = ctx.color.w.max(1) as f32;
        let h = ctx.color.h.max(1) as f32;
        let px_f = x as f32;
        let py_f = y as f32;
        let uv_x = (px_f + 0.5) / w;
        let uv_y = (py_f + 0.5) / h;
        let input = CpuPixelInput {
            src_px,
            px: [px_f, py_f],
            size: [w, h],
            uv: [uv_x, uv_y],
            ..CpuPixelInput::default()
        };

        let raw = self
            .cpu_plan
            .eval_f32(scratch, &input, packed, |tex, u, v| {
                sample_ctx_f32(ctx, tex, u, v)
            });
        if mix >= 1.0 {
            raw
        } else {
            std::array::from_fn(|i| src_px[i] + (raw[i] - src_px[i]) * mix)
        }
    }

    /// Evaluate the compiled program on CPU (`f32`) at pixel `(x, y)` using a caller-packed
    /// uniform slice (avoids per-pixel uniform packing allocations during full-frame loops).
    pub fn eval_pixel_packed(
        &self,
        ctx: &EvalContext<'_>,
        packed: &[[f32; 4]],
        x: usize,
        y: usize,
    ) -> [f32; 4] {
        let mut scratch = CpuScratch::new();
        self.eval_pixel_scratch(ctx, packed, x, y, &mut scratch)
    }

    /// Evaluate the compiled program on CPU (`f32`) at pixel `(x, y)`.
    pub fn eval_pixel(&self, ctx: &EvalContext<'_>, x: usize, y: usize) -> [f32; 4] {
        let packed = ctx.uniforms.pack();
        self.eval_pixel_packed(ctx, &packed, x, y)
    }

    /// Evaluate the compiled program over an entire RGBA32F buffer on CPU (sequential row-major,
    /// reusing a single [`CpuScratch`] across all pixels with zero per-pixel heap allocations).
    ///
    /// # Panics
    /// Panics if called on a [`KernelDomain::Surface`] program (use [`Self::eval_surface_slice`]).
    pub fn eval_image(&self, ctx: &EvalContext<'_>) -> Vec<f32> {
        assert_eq!(
            self.domain,
            KernelDomain::Image,
            "cannot evaluate a Surface-domain program with eval_image; use eval_surface_slice"
        );
        let (w, h) = (ctx.color.w, ctx.color.h);
        let packed = ctx.uniforms.pack();
        let mut out = vec![0.0f32; w * h * 4];
        let mut scratch = CpuScratch::new();
        for y in 0..h {
            for x in 0..w {
                let px = self.eval_pixel_scratch(ctx, &packed, x, y, &mut scratch);
                let base = (y * w + x) * 4;
                out[base..base + 4].copy_from_slice(&px);
            }
        }
        out
    }

    /// Zero-allocation CPU (`f32`) evaluation of a [`KernelDomain::Surface`] shader at one
    /// [`SurfacePoint`] using caller-packed uniforms (`packed[0][3]` holds dry/wet `mix`,
    /// matching WGSL `u.p[0u].w`) and caller-owned [`CpuScratch`].
    ///
    /// # Panics
    /// Panics if called on a [`KernelDomain::Image`] program (use [`Self::eval_pixel_scratch`]).
    #[inline]
    pub fn eval_surface_packed(
        &self,
        point: &SurfacePoint,
        packed: &[[f32; 4]],
        scratch: &mut CpuScratch,
    ) -> [f32; 4] {
        assert_eq!(
            self.domain,
            KernelDomain::Surface,
            "cannot evaluate an Image-domain program with eval_surface*; use eval_pixel/eval_image"
        );
        let mix = clamp_mix(packed.first().map_or(0.0, |v| v[3]));
        if mix <= 0.0 {
            return point.base_color;
        }
        let input = point.to_cpu_input();
        let raw = self
            .cpu_plan
            .eval_f32(scratch, &input, packed, |_, _, _| [0.0; 4]);
        if mix >= 1.0 {
            raw
        } else {
            std::array::from_fn(|i| point.base_color[i] + (raw[i] - point.base_color[i]) * mix)
        }
    }

    /// Evaluate a [`KernelDomain::Surface`] shader on CPU (`f32`) at one [`SurfacePoint`].
    ///
    /// # Panics
    /// Panics if called on a [`KernelDomain::Image`] program.
    pub fn eval_surface(
        &self,
        point: &SurfacePoint,
        uniforms: &ProgramUniforms,
        scratch: &mut CpuScratch,
    ) -> [f32; 4] {
        let packed = uniforms.pack();
        self.eval_surface_packed(point, &packed, scratch)
    }

    /// Evaluate a [`KernelDomain::Surface`] shader across a slice of [`SurfacePoint`] values,
    /// reusing one packed uniform buffer and one [`CpuScratch`].
    ///
    /// # Panics
    /// Panics if called on a [`KernelDomain::Image`] program.
    pub fn eval_surface_slice(
        &self,
        points: &[SurfacePoint],
        uniforms: &ProgramUniforms,
    ) -> Vec<[f32; 4]> {
        assert_eq!(
            self.domain,
            KernelDomain::Surface,
            "cannot evaluate an Image-domain program with eval_surface_slice; use eval_image"
        );
        let packed = uniforms.pack();
        let mut scratch = CpuScratch::new();
        points
            .iter()
            .map(|pt| self.eval_surface_packed(pt, &packed, &mut scratch))
            .collect()
    }

    /// Evaluate the compiled program with exact Forward-Mode AD ([`Dual`]) at pixel `(x, y)` with
    /// respect to `seed`, differentiating cleanly through both scalar math and bilinear sampling.
    ///
    /// # Panics
    /// Panics if called on a [`KernelDomain::Surface`] program (use [`Self::eval_surface_dual`]).
    pub fn eval_dual(
        &self,
        ctx: &EvalContext<'_>,
        x: usize,
        y: usize,
        seed: DualSeed,
    ) -> [Dual; 4] {
        assert_eq!(
            self.domain,
            KernelDomain::Image,
            "cannot evaluate a Surface-domain program with eval_dual; use eval_surface_dual"
        );
        let src_px = ctx.color.at(x as isize, y as isize);
        let mix = clamp_mix(ctx.uniforms.mix);
        if mix <= 0.0 {
            return std::array::from_fn(|i| {
                if seed == DualSeed::ColorChannel(i) {
                    Dual::variable(src_px[i])
                } else {
                    Dual::constant(src_px[i])
                }
            });
        }
        let packed = ctx.uniforms.pack();
        let w = ctx.color.w.max(1) as f32;
        let h = ctx.color.h.max(1) as f32;
        let px_f = x as f32;
        let py_f = y as f32;
        let uv_x = (px_f + 0.5) / w;
        let uv_y = (py_f + 0.5) / h;
        let input = CpuPixelInput {
            src_px,
            px: [px_f, py_f],
            size: [w, h],
            uv: [uv_x, uv_y],
            ..CpuPixelInput::default()
        };

        let out = self.graph.eval_generic::<Dual>(
            &self.roots,
            |name| resolve_input_dual(name, &input, &packed, seed),
            |tex, u, v| sample_ctx_dual(ctx, tex, u, v),
        );
        let raw = [out[0], out[1], out[2], out[3]];
        blend_dual_mix(src_px, raw, mix, seed)
    }

    /// Evaluate a [`KernelDomain::Surface`] shader with exact Forward-Mode AD ([`Dual`]) at
    /// `point` with respect to `seed` (including `WorldPos`, `Normal`, `ViewDir`, `Roughness`,
    /// `Metallic`, `Curvature`, `ColorChannel`, `UvX`/`UvY`, `Time`, `Progress`, and `Param`).
    ///
    /// # Panics
    /// Panics if called on a [`KernelDomain::Image`] program (use [`Self::eval_dual`]).
    pub fn eval_surface_dual(
        &self,
        point: &SurfacePoint,
        uniforms: &ProgramUniforms,
        seed: DualSeed,
    ) -> [Dual; 4] {
        assert_eq!(
            self.domain,
            KernelDomain::Surface,
            "cannot evaluate an Image-domain program with eval_surface_dual; use eval_dual"
        );
        let mix = clamp_mix(uniforms.mix);
        if mix <= 0.0 {
            return std::array::from_fn(|i| {
                if seed == DualSeed::ColorChannel(i) {
                    Dual::variable(point.base_color[i])
                } else {
                    Dual::constant(point.base_color[i])
                }
            });
        }
        let packed = uniforms.pack();
        let input = point.to_cpu_input();
        let out = self.graph.eval_generic::<Dual>(
            &self.roots,
            |name| resolve_input_dual(name, &input, &packed, seed),
            |_, _, _| [Dual::constant(0.0); 4],
        );
        let raw = [out[0], out[1], out[2], out[3]];
        blend_dual_mix(point.base_color, raw, mix, seed)
    }

    /// Evaluate a [`KernelDomain::Geometry`] Wrangle at one [`GeoPoint`] using pre-packed uniforms.
    ///
    /// # Panics
    /// Panics if called on a non-`Geometry` program.
    #[inline]
    pub fn eval_geometry_packed(
        &self,
        point: &GeoPoint,
        packed: &[[f32; 4]],
        scratch: &mut CpuScratch,
    ) -> [f32; 4] {
        assert_eq!(
            self.domain,
            KernelDomain::Geometry,
            "cannot evaluate a non-Geometry program with eval_geometry*"
        );
        let input = point.to_cpu_input();
        self.cpu_plan
            .eval_f32(scratch, &input, packed, |_, _, _| [0.0; 4])
    }

    /// Evaluate a [`KernelDomain::Geometry`] Wrangle across a slice of [`GeoPoint`] values.
    ///
    /// # Panics
    /// Panics if called on a non-`Geometry` program.
    pub fn eval_geometry_slice(
        &self,
        points: &[GeoPoint],
        uniforms: &ProgramUniforms,
    ) -> Vec<[f32; 4]> {
        assert_eq!(
            self.domain,
            KernelDomain::Geometry,
            "cannot evaluate a non-Geometry program with eval_geometry_slice"
        );
        let packed = uniforms.pack();
        if points.len() >= 1024 {
            use rayon::prelude::*;
            let mut out = vec![[0.0f32; 4]; points.len()];
            out.par_chunks_mut(256)
                .zip(points.par_chunks(256))
                .for_each(|(out_chunk, pt_chunk)| {
                    let mut scratch = CpuScratch::new();
                    for (dst, pt) in out_chunk.iter_mut().zip(pt_chunk) {
                        *dst = self.eval_geometry_packed(pt, &packed, &mut scratch);
                    }
                });
            out
        } else {
            let mut scratch = CpuScratch::new();
            points
                .iter()
                .map(|pt| self.eval_geometry_packed(pt, &packed, &mut scratch))
                .collect()
        }
    }

    /// Evaluate a [`KernelDomain::Geometry`] Wrangle with exact Forward-Mode AD ([`Dual`]) at
    /// `point` with respect to `seed` (e.g. `DualSeed::Param`, `DualSeed::WorldPos`, `DualSeed::Time`).
    ///
    /// # Panics
    /// Panics if called on a non-`Geometry` program.
    pub fn eval_geometry_dual(
        &self,
        point: &GeoPoint,
        uniforms: &ProgramUniforms,
        seed: DualSeed,
    ) -> [Dual; 4] {
        assert_eq!(
            self.domain,
            KernelDomain::Geometry,
            "cannot evaluate a non-Geometry program with eval_geometry_dual"
        );
        let packed = uniforms.pack();
        let input = point.to_cpu_input();
        let out = self.graph.eval_generic::<Dual>(
            &self.roots,
            |name| resolve_input_dual(name, &input, &packed, seed),
            |_, _, _| [Dual::constant(0.0); 4],
        );
        [out[0], out[1], out[2], out[3]]
    }

    /// Evaluate a [`KernelDomain::Audio`] DSP kernel at one [`AudioSamplePoint`] using pre-packed
    /// uniforms (`[left, right, aux0, aux1]`).
    ///
    /// # Panics
    /// Panics if called on a non-`Audio` program.
    #[inline]
    pub fn eval_audio_packed(
        &self,
        sample: &AudioSamplePoint,
        packed: &[[f32; 4]],
        scratch: &mut CpuScratch,
    ) -> [f32; 4] {
        assert_eq!(
            self.domain,
            KernelDomain::Audio,
            "cannot evaluate a non-Audio program with eval_audio*"
        );
        let input = sample.to_cpu_input();
        self.cpu_plan
            .eval_f32(scratch, &input, packed, |_, _, _| [0.0; 4])
    }

    /// Evaluate a [`KernelDomain::Audio`] DSP kernel across a slice of [`AudioSamplePoint`] frames.
    ///
    /// # Panics
    /// Panics if called on a non-`Audio` program.
    pub fn eval_audio_slice(
        &self,
        samples: &[AudioSamplePoint],
        uniforms: &ProgramUniforms,
    ) -> Vec<[f32; 4]> {
        assert_eq!(
            self.domain,
            KernelDomain::Audio,
            "cannot evaluate a non-Audio program with eval_audio_slice"
        );
        let packed = uniforms.pack();
        if samples.len() >= 1024 {
            use rayon::prelude::*;
            let mut out = vec![[0.0f32; 4]; samples.len()];
            out.par_chunks_mut(256)
                .zip(samples.par_chunks(256))
                .for_each(|(out_chunk, s_chunk)| {
                    let mut scratch = CpuScratch::new();
                    for (dst, s) in out_chunk.iter_mut().zip(s_chunk) {
                        *dst = self.eval_audio_packed(s, &packed, &mut scratch);
                    }
                });
            out
        } else {
            let mut scratch = CpuScratch::new();
            samples
                .iter()
                .map(|s| self.eval_audio_packed(s, &packed, &mut scratch))
                .collect()
        }
    }

    /// Evaluate a [`KernelDomain::Audio`] DSP kernel with exact Forward-Mode AD ([`Dual`]) at
    /// `sample` with respect to `seed` (e.g. `DualSeed::Param`, `DualSeed::ColorChannel(0)` for
    /// `left`, `DualSeed::WorldPos(0)` for `phase`, `DualSeed::Time`).
    ///
    /// # Panics
    /// Panics if called on a non-`Audio` program.
    pub fn eval_audio_dual(
        &self,
        sample: &AudioSamplePoint,
        uniforms: &ProgramUniforms,
        seed: DualSeed,
    ) -> [Dual; 4] {
        assert_eq!(
            self.domain,
            KernelDomain::Audio,
            "cannot evaluate a non-Audio program with eval_audio_dual"
        );
        let packed = uniforms.pack();
        let input = sample.to_cpu_input();
        let out = self.graph.eval_generic::<Dual>(
            &self.roots,
            |name| resolve_input_dual(name, &input, &packed, seed),
            |_, _, _| [Dual::constant(0.0); 4],
        );
        [out[0], out[1], out[2], out[3]]
    }

    /// Evaluate a [`KernelDomain::Field`] spacetime kernel at one [`FieldSamplePoint`] using
    /// pre-packed uniforms.
    ///
    /// # Panics
    /// Panics if called on a non-`Field` program.
    #[inline]
    pub fn eval_field_packed(
        &self,
        point: &FieldSamplePoint,
        packed: &[[f32; 4]],
        scratch: &mut CpuScratch,
    ) -> [f32; 4] {
        assert_eq!(
            self.domain,
            KernelDomain::Field,
            "cannot evaluate a non-Field program with eval_field*"
        );
        let input = point.to_cpu_input();
        self.cpu_plan
            .eval_f32(scratch, &input, packed, |_, _, _| [0.0; 4])
    }

    /// Evaluate a [`KernelDomain::Field`] spacetime kernel across a slice of [`FieldSamplePoint`]
    /// points.
    ///
    /// # Panics
    /// Panics if called on a non-`Field` program.
    pub fn eval_field_slice(
        &self,
        points: &[FieldSamplePoint],
        uniforms: &ProgramUniforms,
    ) -> Vec<[f32; 4]> {
        assert_eq!(
            self.domain,
            KernelDomain::Field,
            "cannot evaluate a non-Field program with eval_field_slice"
        );
        let packed = uniforms.pack();
        if points.len() >= 1024 {
            use rayon::prelude::*;
            let mut out = vec![[0.0f32; 4]; points.len()];
            out.par_chunks_mut(256)
                .zip(points.par_chunks(256))
                .for_each(|(out_chunk, pt_chunk)| {
                    let mut scratch = CpuScratch::new();
                    for (dst, pt) in out_chunk.iter_mut().zip(pt_chunk) {
                        *dst = self.eval_field_packed(pt, &packed, &mut scratch);
                    }
                });
            out
        } else {
            let mut scratch = CpuScratch::new();
            points
                .iter()
                .map(|pt| self.eval_field_packed(pt, &packed, &mut scratch))
                .collect()
        }
    }

    /// Evaluate a [`KernelDomain::Field`] spacetime kernel with exact Forward-Mode AD ([`Dual`])
    /// at `point` with respect to `seed`.
    ///
    /// # Panics
    /// Panics if called on a non-`Field` program.
    pub fn eval_field_dual(
        &self,
        point: &FieldSamplePoint,
        uniforms: &ProgramUniforms,
        seed: DualSeed,
    ) -> [Dual; 4] {
        assert_eq!(
            self.domain,
            KernelDomain::Field,
            "cannot evaluate a non-Field program with eval_field_dual"
        );
        let packed = uniforms.pack();
        let input = point.to_cpu_input();
        let out = self.graph.eval_generic::<Dual>(
            &self.roots,
            |name| resolve_input_dual(name, &input, &packed, seed),
            |_, _, _| [Dual::constant(0.0); 4],
        );
        [out[0], out[1], out[2], out[3]]
    }

    /// Emit a complete OpenCL-safe WGSL `@compute` shader for this program's [`KernelDomain`].
    ///
    /// - For [`KernelDomain::Image`]: emits `fn fused` (`@workgroup_size(16, 16)`) targeting
    ///   either the 4-binding `gauge_gpu::kernel_layout` or the 8-binding AOV layout.
    /// - For [`KernelDomain::Surface`]: emits `fn fused_surface` (`@workgroup_size(64, 1, 1)`)
    ///   over 3 bindings (`uniform` `u`, read-only storage `src: array<vec4<f32>>`, read-write
    ///   storage `dst: array<vec4<f32>>`).
    /// - For [`KernelDomain::Geometry`]: emits `fn fused_geometry` (`@workgroup_size(64, 1, 1)`)
    ///   over the same 3 storage-buffer bindings (`pack_geo_points`).
    /// - For [`KernelDomain::Audio`]: emits `fn fused_audio` (`@workgroup_size(64, 1, 1)`)
    ///   over the same 3 storage-buffer bindings (`pack_audio_samples`).
    /// - For [`KernelDomain::Field`]: emits `fn fused_field` (`@workgroup_size(64, 1, 1)`)
    ///   over the same 3 storage-buffer bindings (`pack_field_points`).
    pub fn emit_wgsl(&self) -> ProgramShader {
        match self.domain {
            KernelDomain::Image => self.emit_image_wgsl_inner(),
            KernelDomain::Surface => self.emit_surface_wgsl_inner(),
            KernelDomain::Geometry => self.emit_storage_wgsl_inner(
                KernelDomain::Geometry,
                "fused_geometry",
                "Geometry Wrangle",
            ),
            KernelDomain::Audio => {
                self.emit_storage_wgsl_inner(KernelDomain::Audio, "fused_audio", "Audio DSP")
            }
            KernelDomain::Field => {
                self.emit_storage_wgsl_inner(KernelDomain::Field, "fused_field", "Spacetime Field")
            }
        }
    }

    /// Emit an OpenCL-safe storage-buffer WGSL `@compute` shader (`fn fused_surface`,
    /// `@workgroup_size(64, 1, 1)`) for a [`KernelDomain::Surface`] program.
    ///
    /// Returns [`CompileError`] if called on a [`KernelDomain::Image`] program.
    ///
    /// Bindings:
    /// - `@group(0) @binding(0) var<uniform> u: Uniforms;` (`ProgramUniforms::pack_padded()`)
    /// - `@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;` (`pack_surface_points`)
    /// - `@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;` (1 `vec4` / point)
    ///
    /// Note: uses 1D `global_invocation_id.x`, covering up to `65535 * 64 = 4,194,240` points per
    /// standard WebGPU dispatch.
    pub fn emit_surface_wgsl(&self) -> Result<ProgramShader, CompileError> {
        if self.domain != KernelDomain::Surface {
            return Err(CompileError {
                position: 0,
                message:
                    "emit_surface_wgsl requires a Surface-domain program (use compile_surface)"
                        .into(),
            });
        }
        Ok(self.emit_surface_wgsl_inner())
    }

    fn emit_image_wgsl_inner(&self) -> ProgramShader {
        let (body, root_exprs, stats) = self.graph.emit_wgsl_body(&self.roots, "    ");
        let aov = self.inputs.needs_aov_layout();

        let mut wgsl = String::with_capacity(body.len() + 2400);
        wgsl.push_str(
            "// Compiled by gauge-kernel::program (E-Graph optimized SSA -> OpenCL-safe WGSL)\n",
        );
        wgsl.push_str(&format!(
            "struct Uniforms {{ p: array<vec4<f32>, {MAX_FUSED_VEC4S}> }}\n\
             @group(0) @binding(0) var<uniform> u: Uniforms;\n\
             @group(0) @binding(1) var src: texture_2d<f32>;\n\
             @group(0) @binding(2) var dst: texture_storage_2d<rgba32float, write>;\n\
             @group(0) @binding(3) var aux: texture_2d<f32>;\n"
        ));
        if aov {
            wgsl.push_str(
                "@group(0) @binding(4) var aov_depth: texture_2d<f32>;\n\
                 @group(0) @binding(5) var aov_normal: texture_2d<f32>;\n\
                 @group(0) @binding(6) var aov_velocity: texture_2d<f32>;\n\
                 @group(0) @binding(7) var aov_ids: texture_2d<f32>;\n\
                 @group(0) @binding(8) var third: texture_2d<f32>;\n",
            );
        }
        wgsl.push_str(FUSED_HELPERS);
        // One bilinear reader, written out for each plain picture a program is bound.
        wgsl.push_str(SAMPLE_2D_HELPER_SRC);
        wgsl.push_str(&SAMPLE_2D_HELPER_SRC.replace("src", "aux"));
        if aov {
            wgsl.push_str(SAMPLE_2D_HELPERS_AOV);
            wgsl.push_str(&SAMPLE_2D_HELPER_SRC.replace("src", "third"));
        }
        wgsl.push_str(
            "\n@compute @workgroup_size(16, 16)\n\
             fn fused(@builtin(global_invocation_id) id: vec3<u32>) {\n\
                 let size = textureDimensions(dst);\n\
                 if id.x >= size.x || id.y >= size.y { return; }\n\
                 let p = vec2<i32>(id.xy);\n\
                 let c = textureLoad(src, p, 0);\n\
                 let raw_mix = u.p[0u].w;\n\
                 let mix_w = clamp(select(0.0, raw_mix, raw_mix >= 0.0), 0.0, 1.0);\n\
                 if mix_w <= 0.0 { textureStore(dst, p, c); return; }\n\
                 let sz = vec2<f32>(f32(size.x), f32(size.y));\n\
                 let px = vec2<f32>(f32(id.x), f32(id.y));\n\
                 let uv = (px + vec2<f32>(0.5, 0.5)) / sz;\n",
        );
        wgsl.push_str(&body);
        wgsl.push_str(&format!(
            "    let raw_out = vec4<f32>({}, {}, {}, {});\n\
                 if mix_w >= 1.0 {{\n\
                     textureStore(dst, p, raw_out);\n\
                 }} else {{\n\
                     textureStore(dst, p, mix(c, raw_out, mix_w));\n\
                 }}\n\
             }}\n",
            root_exprs[0], root_exprs[1], root_exprs[2], root_exprs[3]
        ));

        ProgramShader {
            wgsl,
            stats,
            inputs: self.inputs,
            domain: KernelDomain::Image,
            entry_point: "fused",
            uniform_vec4s: MAX_FUSED_VEC4S,
            stage_count: self.stage_count,
        }
    }

    fn emit_surface_wgsl_inner(&self) -> ProgramShader {
        let (body, root_exprs, stats) = self.graph.emit_wgsl_body(&self.roots, "    ");
        let stride = SURFACE_POINT_VEC4S as u32;
        let need_pr = self.inputs.contains(InputMask::WORLD_POS)
            || self.inputs.contains(InputMask::ROUGHNESS);
        let need_nm = self.inputs.contains(InputMask::SURFACE_NORMAL)
            || self.inputs.contains(InputMask::METALLIC);
        let need_vc =
            self.inputs.contains(InputMask::VIEW_DIR) || self.inputs.contains(InputMask::CURVATURE);
        let need_mat = self.inputs.contains(InputMask::ROUGHNESS)
            || self.inputs.contains(InputMask::METALLIC)
            || self.inputs.contains(InputMask::CURVATURE);
        let need_uv = self.inputs.contains(InputMask::UV);

        let mut wgsl = String::with_capacity(body.len() + 1800);
        wgsl.push_str(
            "// Compiled by gauge-kernel::program (Surface domain, E-Graph SSA -> OpenCL-safe WGSL)\n",
        );
        wgsl.push_str(&format!(
            "struct Uniforms {{ p: array<vec4<f32>, {MAX_FUSED_VEC4S}> }}\n\
             @group(0) @binding(0) var<uniform> u: Uniforms;\n\
             @group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;\n\
             @group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;\n"
        ));
        wgsl.push_str(FUSED_HELPERS);
        wgsl.push_str(&format!(
            "\n@compute @workgroup_size({SURFACE_WORKGROUP_SIZE}, 1, 1)\n\
             fn fused_surface(@builtin(global_invocation_id) id: vec3<u32>) {{\n\
                 let n_src = arrayLength(&src) / {stride}u;\n\
                 let count = min(arrayLength(&dst), n_src);\n\
                 let idx = id.x;\n\
                 if idx >= count {{ return; }}\n\
                 let base = idx * {stride}u;\n\
                 let c = src[base];\n\
                 let raw_mix = u.p[0u].w;\n\
                 let mix_w = clamp(select(0.0, raw_mix, raw_mix >= 0.0), 0.0, 1.0);\n\
                 if mix_w <= 0.0 {{ dst[idx] = c; return; }}\n"
        ));
        if need_pr {
            wgsl.push_str("    let pr = src[base + 1u];\n");
            if self.inputs.contains(InputMask::WORLD_POS) {
                wgsl.push_str("    let wp = pr.xyz;\n");
            }
        }
        if need_nm {
            wgsl.push_str("    let nm = src[base + 2u];\n");
            if self.inputs.contains(InputMask::SURFACE_NORMAL) {
                wgsl.push_str("    let wn = nm.xyz;\n");
            }
        }
        if need_vc {
            wgsl.push_str("    let vc = src[base + 3u];\n");
            if self.inputs.contains(InputMask::VIEW_DIR) {
                wgsl.push_str("    let vd = vc.xyz;\n");
            }
        }
        if need_mat {
            let rx = if need_pr { "pr.w" } else { "0.0" };
            let my = if need_nm { "nm.w" } else { "0.0" };
            let cz = if need_vc { "vc.w" } else { "0.0" };
            wgsl.push_str(&format!("    let mat = vec3<f32>({rx}, {my}, {cz});\n"));
        }
        if need_uv {
            wgsl.push_str("    let uv = src[base + 4u].xy;\n");
        }
        wgsl.push_str(&body);
        wgsl.push_str(&format!(
            "    let raw_out = vec4<f32>({}, {}, {}, {});\n\
                 if mix_w >= 1.0 {{\n\
                     dst[idx] = raw_out;\n\
                 }} else {{\n\
                     dst[idx] = mix(c, raw_out, mix_w);\n\
                 }}\n\
             }}\n",
            root_exprs[0], root_exprs[1], root_exprs[2], root_exprs[3]
        ));

        ProgramShader {
            wgsl,
            stats,
            inputs: self.inputs,
            domain: KernelDomain::Surface,
            entry_point: "fused_surface",
            uniform_vec4s: MAX_FUSED_VEC4S,
            stage_count: self.stage_count,
        }
    }

    fn emit_storage_wgsl_inner(
        &self,
        domain: KernelDomain,
        entry_point: &'static str,
        label: &str,
    ) -> ProgramShader {
        let (body, root_exprs, stats) = self.graph.emit_wgsl_body(&self.roots, "    ");
        let stride = SURFACE_POINT_VEC4S as u32;
        let need_pr = self.inputs.contains(InputMask::WORLD_POS)
            || self.inputs.contains(InputMask::ROUGHNESS);
        let need_nm = self.inputs.contains(InputMask::SURFACE_NORMAL)
            || self.inputs.contains(InputMask::METALLIC);
        let need_vc =
            self.inputs.contains(InputMask::VIEW_DIR) || self.inputs.contains(InputMask::CURVATURE);
        let need_mat = self.inputs.contains(InputMask::ROUGHNESS)
            || self.inputs.contains(InputMask::METALLIC)
            || self.inputs.contains(InputMask::CURVATURE);
        let need_uv_pt =
            self.inputs.contains(InputMask::UV) || self.inputs.contains(InputMask::PT_INFO);

        let mut wgsl = String::with_capacity(body.len() + 1800);
        wgsl.push_str(&format!(
            "// Compiled by gauge-kernel::program ({label} domain, E-Graph SSA -> OpenCL-safe WGSL)\n"
        ));
        wgsl.push_str(&format!(
            "struct Uniforms {{ p: array<vec4<f32>, {MAX_FUSED_VEC4S}> }}\n\
             @group(0) @binding(0) var<uniform> u: Uniforms;\n\
             @group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;\n\
             @group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;\n"
        ));
        wgsl.push_str(FUSED_HELPERS);
        wgsl.push_str(&format!(
            "\n@compute @workgroup_size({SURFACE_WORKGROUP_SIZE}, 1, 1)\n\
             fn {entry_point}(@builtin(global_invocation_id) id: vec3<u32>) {{\n\
                 let n_src = arrayLength(&src) / {stride}u;\n\
                 let count = min(arrayLength(&dst), n_src);\n\
                 let idx = id.x;\n\
                 if idx >= count {{ return; }}\n\
                 let base = idx * {stride}u;\n\
                 let c = src[base];\n"
        ));
        if need_pr {
            wgsl.push_str("    let pr = src[base + 1u];\n");
            if self.inputs.contains(InputMask::WORLD_POS) {
                wgsl.push_str("    let wp = pr.xyz;\n");
            }
        }
        if need_nm {
            wgsl.push_str("    let nm = src[base + 2u];\n");
            if self.inputs.contains(InputMask::SURFACE_NORMAL) {
                wgsl.push_str("    let wn = nm.xyz;\n");
            }
        }
        if need_vc {
            wgsl.push_str("    let vc = src[base + 3u];\n");
            if self.inputs.contains(InputMask::VIEW_DIR) {
                wgsl.push_str("    let vd = vc.xyz;\n");
            }
        }
        if need_mat {
            let rx = if need_pr { "pr.w" } else { "0.0" };
            let my = if need_nm { "nm.w" } else { "0.0" };
            let cz = if need_vc { "vc.w" } else { "0.0" };
            wgsl.push_str(&format!("    let mat = vec3<f32>({rx}, {my}, {cz});\n"));
        }
        if need_uv_pt {
            wgsl.push_str("    let uvpt = src[base + 4u];\n");
            if self.inputs.contains(InputMask::UV) {
                wgsl.push_str("    let uv = uvpt.xy;\n");
            }
            if self.inputs.contains(InputMask::PT_INFO) {
                wgsl.push_str("    let pt = uvpt.zw;\n");
            }
        }
        wgsl.push_str(&body);
        wgsl.push_str(&format!(
            "    dst[idx] = vec4<f32>({}, {}, {}, {});\n\
             }}\n",
            root_exprs[0], root_exprs[1], root_exprs[2], root_exprs[3]
        ));

        ProgramShader {
            wgsl,
            stats,
            inputs: self.inputs,
            domain,
            entry_point,
            uniform_vec4s: MAX_FUSED_VEC4S,
            stage_count: self.stage_count,
        }
    }
}

/// NaN-safe clamp of dry/wet `mix` to `[0.0, 1.0]` (`NaN` and negative values map to `0.0`),
/// matching `clamp(select(0.0, raw_mix, raw_mix >= 0.0), 0.0, 1.0)` in emitted WGSL.
#[inline]
fn clamp_mix(mix: f32) -> f32 {
    if mix >= 0.0 {
        mix.min(1.0)
    } else {
        0.0
    }
}

#[inline]
fn blend_dual_mix(base_color: [f32; 4], raw: [Dual; 4], mix: f32, seed: DualSeed) -> [Dual; 4] {
    if mix >= 1.0 {
        raw
    } else {
        let m = Dual::constant(mix);
        std::array::from_fn(|i| {
            let base = if seed == DualSeed::ColorChannel(i) {
                Dual::variable(base_color[i])
            } else {
                Dual::constant(base_color[i])
            };
            base + (raw[i] - base) * m
        })
    }
}

const SAMPLE_2D_HELPER_SRC: &str = r#"
fn sample_2d_src(u_in: f32, v_in: f32) -> vec4<f32> {
    let dims = textureDimensions(src);
    let wf = f32(dims.x);
    let hf = f32(dims.y);
    let fx = clamp(u_in, 0.0, 1.0) * wf - 0.5;
    let fy = clamp(v_in, 0.0, 1.0) * hf - 0.5;
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let mx = i32(dims.x) - 1;
    let my = i32(dims.y) - 1;
    let cx0 = clamp(x0, 0, mx);
    let cy0 = clamp(y0, 0, my);
    let cx1 = clamp(x0 + 1, 0, mx);
    let cy1 = clamp(y0 + 1, 0, my);
    let p00 = textureLoad(src, vec2<i32>(cx0, cy0), 0);
    let p10 = textureLoad(src, vec2<i32>(cx1, cy0), 0);
    let p01 = textureLoad(src, vec2<i32>(cx0, cy1), 0);
    let p11 = textureLoad(src, vec2<i32>(cx1, cy1), 0);
    return mix(mix(p00, p10, tx), mix(p01, p11, tx), ty);
}
"#;

const SAMPLE_2D_HELPERS_AOV: &str = r#"
fn sample_2d_depth(u_in: f32, v_in: f32) -> vec4<f32> {
    let dims = textureDimensions(aov_depth);
    if dims.x <= 1u && dims.y <= 1u {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let wf = f32(dims.x);
    let hf = f32(dims.y);
    let fx = clamp(u_in, 0.0, 1.0) * wf - 0.5;
    let fy = clamp(v_in, 0.0, 1.0) * hf - 0.5;
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let mx = i32(dims.x) - 1;
    let my = i32(dims.y) - 1;
    let cx0 = clamp(x0, 0, mx);
    let cy0 = clamp(y0, 0, my);
    let cx1 = clamp(x0 + 1, 0, mx);
    let cy1 = clamp(y0 + 1, 0, my);
    let p00 = textureLoad(aov_depth, vec2<i32>(cx0, cy0), 0);
    let p10 = textureLoad(aov_depth, vec2<i32>(cx1, cy0), 0);
    let p01 = textureLoad(aov_depth, vec2<i32>(cx0, cy1), 0);
    let p11 = textureLoad(aov_depth, vec2<i32>(cx1, cy1), 0);
    return mix(mix(p00, p10, tx), mix(p01, p11, tx), ty);
}

fn sample_2d_normal(u_in: f32, v_in: f32) -> vec4<f32> {
    let dims = textureDimensions(aov_normal);
    if dims.x <= 1u && dims.y <= 1u {
        return vec4<f32>(0.21404114, 0.21404114, 1.0, 1.0);
    }
    let wf = f32(dims.x);
    let hf = f32(dims.y);
    let fx = clamp(u_in, 0.0, 1.0) * wf - 0.5;
    let fy = clamp(v_in, 0.0, 1.0) * hf - 0.5;
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let mx = i32(dims.x) - 1;
    let my = i32(dims.y) - 1;
    let cx0 = clamp(x0, 0, mx);
    let cy0 = clamp(y0, 0, my);
    let cx1 = clamp(x0 + 1, 0, mx);
    let cy1 = clamp(y0 + 1, 0, my);
    let p00 = textureLoad(aov_normal, vec2<i32>(cx0, cy0), 0);
    let p10 = textureLoad(aov_normal, vec2<i32>(cx1, cy0), 0);
    let p01 = textureLoad(aov_normal, vec2<i32>(cx0, cy1), 0);
    let p11 = textureLoad(aov_normal, vec2<i32>(cx1, cy1), 0);
    return mix(mix(p00, p10, tx), mix(p01, p11, tx), ty);
}

fn sample_2d_velocity(u_in: f32, v_in: f32) -> vec4<f32> {
    let dims = textureDimensions(aov_velocity);
    if dims.x <= 1u && dims.y <= 1u {
        return vec4<f32>(0.21404114, 0.21404114, 1.0, 1.0);
    }
    let wf = f32(dims.x);
    let hf = f32(dims.y);
    let fx = clamp(u_in, 0.0, 1.0) * wf - 0.5;
    let fy = clamp(v_in, 0.0, 1.0) * hf - 0.5;
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let mx = i32(dims.x) - 1;
    let my = i32(dims.y) - 1;
    let cx0 = clamp(x0, 0, mx);
    let cy0 = clamp(y0, 0, my);
    let cx1 = clamp(x0 + 1, 0, mx);
    let cy1 = clamp(y0 + 1, 0, my);
    let p00 = textureLoad(aov_velocity, vec2<i32>(cx0, cy0), 0);
    let p10 = textureLoad(aov_velocity, vec2<i32>(cx1, cy0), 0);
    let p01 = textureLoad(aov_velocity, vec2<i32>(cx0, cy1), 0);
    let p11 = textureLoad(aov_velocity, vec2<i32>(cx1, cy1), 0);
    return mix(mix(p00, p10, tx), mix(p01, p11, tx), ty);
}

fn sample_2d_ids(u_in: f32, v_in: f32) -> vec4<f32> {
    let dims = textureDimensions(aov_ids);
    if dims.x <= 1u && dims.y <= 1u {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let mx = i32(dims.x) - 1;
    let my = i32(dims.y) - 1;
    let cx = clamp(i32(floor(clamp(u_in, 0.0, 1.0) * f32(dims.x))), 0, mx);
    let cy = clamp(i32(floor(clamp(v_in, 0.0, 1.0) * f32(dims.y))), 0, my);
    return textureLoad(aov_ids, vec2<i32>(cx, cy), 0);
}
"#;

// ------------------------------------------------------------------------- CPU / Dual Input Binding

fn parse_uniform_slot(name: &str) -> Option<(usize, usize)> {
    let rest = name.strip_prefix("u.p[")?;
    let (slot_str, tail) = rest.split_once("u].")?;
    let slot = slot_str.parse::<usize>().ok()?;
    let comp = match tail {
        "x" => 0,
        "y" => 1,
        "z" => 2,
        "w" => 3,
        _ => return None,
    };
    Some((slot, comp))
}

fn resolve_input_f32(name: &str, input: &CpuPixelInput, packed: &[[f32; 4]]) -> f32 {
    match name {
        "c.x" => input.src_px[0],
        "c.y" => input.src_px[1],
        "c.z" => input.src_px[2],
        "c.w" => input.src_px[3],
        "px.x" => input.px[0],
        "px.y" => input.px[1],
        "sz.x" => input.size[0],
        "sz.y" => input.size[1],
        "uv.x" => input.uv[0],
        "uv.y" => input.uv[1],
        "wp.x" => input.world_pos[0],
        "wp.y" => input.world_pos[1],
        "wp.z" => input.world_pos[2],
        "wn.x" => input.surface_normal[0],
        "wn.y" => input.surface_normal[1],
        "wn.z" => input.surface_normal[2],
        "vd.x" => input.view_dir[0],
        "vd.y" => input.view_dir[1],
        "vd.z" => input.view_dir[2],
        "mat.x" => input.roughness,
        "mat.y" => input.metallic,
        "mat.z" => input.curvature,
        "pt.x" => input.pt_info[0],
        "pt.y" => input.pt_info[1],
        _ => {
            if let Some((slot, comp)) = parse_uniform_slot(name) {
                packed.get(slot).map_or(0.0, |v| v[comp])
            } else {
                0.0
            }
        }
    }
}

fn resolve_input_dual(
    name: &str,
    input: &CpuPixelInput,
    packed: &[[f32; 4]],
    seed: DualSeed,
) -> Dual {
    let val = resolve_input_f32(name, input, packed);
    let is_var = match seed {
        DualSeed::ColorChannel(ch) => matches!(
            (name, ch),
            ("c.x", 0) | ("c.y", 1) | ("c.z", 2) | ("c.w", 3)
        ),
        DualSeed::WorldPos(ax) => matches!((name, ax), ("wp.x", 0) | ("wp.y", 1) | ("wp.z", 2)),
        DualSeed::Normal(ax) => matches!((name, ax), ("wn.x", 0) | ("wn.y", 1) | ("wn.z", 2)),
        DualSeed::ViewDir(ax) => matches!((name, ax), ("vd.x", 0) | ("vd.y", 1) | ("vd.z", 2)),
        DualSeed::Roughness => name == "mat.x",
        DualSeed::Metallic => name == "mat.y",
        DualSeed::Curvature => name == "mat.z",
        DualSeed::UvX => name == "uv.x",
        DualSeed::UvY => name == "uv.y",
        DualSeed::Time => name == "u.p[0u].x",
        DualSeed::Progress => name == "u.p[0u].y",
        DualSeed::Param { stage, index } => {
            if stage < MAX_COMPOSED_STAGES && index < 8 {
                let target_slot = 2 + 4 * stage + (index / 4);
                let target_comp = index % 4;
                parse_uniform_slot(name) == Some((target_slot, target_comp))
            } else {
                false
            }
        }
    };
    if is_var {
        Dual::variable(val)
    } else {
        Dual::constant(val)
    }
}

fn default_tex_pixel(tex: u8) -> [f32; 4] {
    match tex {
        TEX_DEPTH => [0.0, 0.0, 0.0, 1.0],
        // Linear-encoded sRGB 0.5 (`srgb_to_linear(0.5) == 0.21404114`) matching Gauge's
        // `Pass::Normals` / `Pass::Motion` working buffer convention.
        TEX_NORMAL => [0.214_041_14, 0.214_041_14, 1.0, 1.0],
        TEX_VELOCITY => [0.214_041_14, 0.214_041_14, 1.0, 1.0],
        _ => [0.0, 0.0, 0.0, 0.0],
    }
}

fn sample_ctx_f32(ctx: &EvalContext<'_>, tex: u8, u: f32, v: f32) -> [f32; 4] {
    let view = match tex {
        TEX_COLOR => Some(ctx.color),
        TEX_AUX => ctx.aux,
        TEX_DEPTH => ctx.depth,
        TEX_NORMAL => ctx.normal,
        TEX_VELOCITY => ctx.velocity,
        TEX_IDS => ctx.ids,
        TEX_THIRD => ctx.third,
        _ => None,
    };
    match view {
        Some(img) if tex == TEX_IDS => img.sample_nearest(u, v),
        Some(img) => img.sample_bilinear_num(u, v, (u, v)),
        None => default_tex_pixel(tex),
    }
}

fn sample_ctx_dual(ctx: &EvalContext<'_>, tex: u8, u: Dual, v: Dual) -> [Dual; 4] {
    let view = match tex {
        TEX_COLOR => Some(ctx.color),
        TEX_AUX => ctx.aux,
        TEX_DEPTH => ctx.depth,
        TEX_NORMAL => ctx.normal,
        TEX_VELOCITY => ctx.velocity,
        TEX_IDS => ctx.ids,
        TEX_THIRD => ctx.third,
        _ => None,
    };
    match view {
        Some(img) if tex == TEX_IDS => {
            let p = img.sample_nearest(u.value, v.value);
            std::array::from_fn(|i| Dual::constant(p[i]))
        }
        Some(img) => img.sample_bilinear_num(u, v, (u.value, v.value)),
        None => {
            let d = default_tex_pixel(tex);
            std::array::from_fn(|i| Dual::constant(d[i]))
        }
    }
}

// ------------------------------------------------------------------------- Lexer

#[derive(Clone, Debug, PartialEq)]
enum TokKind {
    Ident(String),
    Number(f32),
    Int(i32),
    Plus,
    Minus,
    Star,
    Slash,
    LParen,
    RParen,
    LBrace,
    RBrace,
    Comma,
    Semi,
    Dot,
    DotDot,
    Eq,
    Lt,
    Le,
    Gt,
    Ge,
    Let,
    If,
    Else,
    For,
    In,
}

#[derive(Clone, Debug)]
struct Token {
    kind: TokKind,
    pos: usize,
}

fn tokenize(src: &str) -> Result<Vec<Token>, CompileError> {
    let bytes = src.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let pos = i;
        if b.is_ascii_alphabetic() || b == b'_' {
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &src[pos..i];
            let kind = match word {
                "let" => TokKind::Let,
                "if" => TokKind::If,
                "else" => TokKind::Else,
                "for" => TokKind::For,
                "in" => TokKind::In,
                _ => TokKind::Ident(word.to_owned()),
            };
            out.push(Token { kind, pos });
            continue;
        }
        if b.is_ascii_digit() || (b == b'.' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit)) {
            let mut is_float = false;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'.' && bytes.get(i + 1) != Some(&b'.') {
                is_float = true;
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                is_float = true;
                i += 1;
                if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                    i += 1;
                }
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let slice = &src[pos..i];
            if is_float {
                let v = slice.parse::<f32>().map_err(|_| CompileError {
                    position: pos,
                    message: format!("invalid float literal `{slice}`"),
                })?;
                if !v.is_finite() {
                    return Err(CompileError {
                        position: pos,
                        message: format!("non-finite float literal `{slice}`"),
                    });
                }
                out.push(Token {
                    kind: TokKind::Number(v),
                    pos,
                });
            } else {
                let v = slice.parse::<i32>().map_err(|_| CompileError {
                    position: pos,
                    message: format!("invalid integer literal `{slice}`"),
                })?;
                out.push(Token {
                    kind: TokKind::Int(v),
                    pos,
                });
            }
            continue;
        }
        let kind = match b {
            b'+' => {
                i += 1;
                TokKind::Plus
            }
            b'-' => {
                i += 1;
                TokKind::Minus
            }
            b'*' => {
                i += 1;
                TokKind::Star
            }
            b'/' => {
                i += 1;
                TokKind::Slash
            }
            b'(' => {
                i += 1;
                TokKind::LParen
            }
            b')' => {
                i += 1;
                TokKind::RParen
            }
            b'{' => {
                i += 1;
                TokKind::LBrace
            }
            b'}' => {
                i += 1;
                TokKind::RBrace
            }
            b',' => {
                i += 1;
                TokKind::Comma
            }
            b';' => {
                i += 1;
                TokKind::Semi
            }
            b'.' => {
                if bytes.get(i + 1) == Some(&b'.') {
                    i += 2;
                    TokKind::DotDot
                } else {
                    i += 1;
                    TokKind::Dot
                }
            }
            b'=' => {
                i += 1;
                TokKind::Eq
            }
            b'<' => {
                if bytes.get(i + 1) == Some(&b'=') {
                    i += 2;
                    TokKind::Le
                } else {
                    i += 1;
                    TokKind::Lt
                }
            }
            b'>' => {
                if bytes.get(i + 1) == Some(&b'=') {
                    i += 2;
                    TokKind::Ge
                } else {
                    i += 1;
                    TokKind::Gt
                }
            }
            other => {
                return Err(CompileError {
                    position: pos,
                    message: format!("unexpected character `{}`", other as char),
                });
            }
        };
        out.push(Token { kind, pos });
    }
    Ok(out)
}

// ------------------------------------------------------------------------- AST & Parser

#[derive(Clone, Debug)]
struct Block {
    lets: Vec<(String, Expr, usize)>,
    result: Box<Expr>,
}

#[derive(Clone, Copy, Debug)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Clone, Copy, Debug)]
enum CmpOp {
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Debug)]
enum Expr {
    Num(f32),
    Ident(String, usize),
    Neg(Box<Expr>),
    Bin(BinOp, Box<Expr>, Box<Expr>, usize),
    Swizzle(Box<Expr>, String, usize),
    Call(String, Vec<Expr>, usize),
    If {
        lhs: Box<Expr>,
        op: CmpOp,
        rhs: Box<Expr>,
        yes: Block,
        no: Block,
        pos: usize,
    },
    For {
        iter_var: String,
        start: i32,
        end: i32,
        acc_var: String,
        init: Box<Expr>,
        body: Block,
        pos: usize,
    },
}

struct Parser<'a> {
    tokens: &'a [Token],
    at: usize,
    end_pos: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn new(tokens: &'a [Token], end_pos: usize) -> Self {
        Self {
            tokens,
            at: 0,
            end_pos,
            depth: 0,
        }
    }

    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.at)
    }

    fn pos(&self) -> usize {
        self.peek().map_or(self.end_pos, |t| t.pos)
    }

    fn next(&mut self) -> Option<&Token> {
        let tok = self.tokens.get(self.at)?;
        self.at += 1;
        Some(tok)
    }

    fn err(&self, message: impl Into<String>) -> CompileError {
        CompileError {
            position: self.pos(),
            message: message.into(),
        }
    }

    fn expect(&mut self, expected: &TokKind, desc: &str) -> Result<(), CompileError> {
        match self.peek() {
            Some(tok) if &tok.kind == expected => {
                self.at += 1;
                Ok(())
            }
            _ => Err(self.err(format!("expected {desc}"))),
        }
    }

    fn parse_program(&mut self) -> Result<Block, CompileError> {
        let block = self.parse_block_inner(false)?;
        if self.peek().is_some() {
            return Err(self.err("unexpected trailing tokens after kernel result expression"));
        }
        Ok(block)
    }

    fn parse_braced_block(&mut self) -> Result<Block, CompileError> {
        self.expect(&TokKind::LBrace, "`{`")?;
        let block = self.parse_block_inner(true)?;
        self.expect(&TokKind::RBrace, "`}`")?;
        Ok(block)
    }

    fn parse_block_inner(&mut self, in_braces: bool) -> Result<Block, CompileError> {
        let mut lets = Vec::new();
        while matches!(self.peek().map(|t| &t.kind), Some(TokKind::Let)) {
            let pos = self.pos();
            self.at += 1;
            let name = match self.next() {
                Some(Token {
                    kind: TokKind::Ident(s),
                    ..
                }) => s.clone(),
                _ => return Err(self.err("expected identifier after `let`")),
            };
            self.expect(&TokKind::Eq, "`=`")?;
            let expr = self.parse_expr()?;
            self.expect(&TokKind::Semi, "`;` after `let` binding")?;
            lets.push((name, expr, pos));
        }
        if in_braces && matches!(self.peek().map(|t| &t.kind), Some(TokKind::RBrace)) {
            return Err(self.err("block must end with a result expression"));
        }
        let result = self.parse_expr()?;
        if matches!(self.peek().map(|t| &t.kind), Some(TokKind::Semi)) {
            self.at += 1;
        }
        Ok(Block {
            lets,
            result: Box::new(result),
        })
    }

    fn enter(&mut self) -> Result<(), CompileError> {
        if self.depth >= MAX_AST_DEPTH {
            return Err(self.err("expression nesting exceeds safety limit"));
        }
        self.depth += 1;
        Ok(())
    }

    fn leave(&mut self) {
        self.depth -= 1;
    }

    fn parse_expr(&mut self) -> Result<Expr, CompileError> {
        self.enter()?;
        let res = match self.peek().map(|t| &t.kind) {
            Some(TokKind::If) => self.parse_if(),
            Some(TokKind::For) => self.parse_for(),
            _ => self.parse_add(),
        };
        self.leave();
        res
    }

    fn parse_cmp(&mut self) -> Result<(Expr, CmpOp, Expr), CompileError> {
        let lhs = self.parse_add()?;
        let op = match self.next().map(|t| &t.kind) {
            Some(TokKind::Lt) => CmpOp::Lt,
            Some(TokKind::Le) => CmpOp::Le,
            Some(TokKind::Gt) => CmpOp::Gt,
            Some(TokKind::Ge) => CmpOp::Ge,
            _ => {
                return Err(self.err("expected comparison operator (`<`, `<=`, `>`, `>=`) in `if`"))
            }
        };
        let rhs = self.parse_add()?;
        Ok((lhs, op, rhs))
    }

    fn parse_if(&mut self) -> Result<Expr, CompileError> {
        let pos = self.pos();
        self.at += 1;
        // Support both `if (a < b) { ... }` and `if (a + b) < c { ... }`: try parsing an outer
        // parenthesized comparison first and fall back to an unparenthesized comparison if the
        // `(` belongs to the LHS expression itself.
        let (lhs, op, rhs) = if matches!(self.peek().map(|t| &t.kind), Some(TokKind::LParen)) {
            let saved = self.at;
            self.at += 1;
            match self.parse_cmp() {
                Ok(cmp) if matches!(self.peek().map(|t| &t.kind), Some(TokKind::RParen)) => {
                    self.at += 1;
                    cmp
                }
                _ => {
                    self.at = saved;
                    self.parse_cmp()?
                }
            }
        } else {
            self.parse_cmp()?
        };
        let yes = self.parse_braced_block()?;
        self.expect(&TokKind::Else, "`else`")?;
        let no = if matches!(self.peek().map(|t| &t.kind), Some(TokKind::If)) {
            self.enter()?;
            let nested = self.parse_if();
            self.leave();
            Block {
                lets: Vec::new(),
                result: Box::new(nested?),
            }
        } else {
            self.parse_braced_block()?
        };
        Ok(Expr::If {
            lhs: Box::new(lhs),
            op,
            rhs: Box::new(rhs),
            yes,
            no,
            pos,
        })
    }

    fn parse_signed_int(&mut self) -> Result<i32, CompileError> {
        let neg = if matches!(self.peek().map(|t| &t.kind), Some(TokKind::Minus)) {
            self.at += 1;
            true
        } else {
            false
        };
        match self.next() {
            Some(Token {
                kind: TokKind::Int(v),
                ..
            }) => Ok(if neg { -*v } else { *v }),
            _ => Err(self.err("expected integer bound in `for` range")),
        }
    }

    fn parse_for(&mut self) -> Result<Expr, CompileError> {
        let pos = self.pos();
        self.at += 1; // `for`
        let iter_var = match self.next() {
            Some(Token {
                kind: TokKind::Ident(s),
                ..
            }) => s.clone(),
            _ => return Err(self.err("expected loop variable identifier after `for`")),
        };
        self.expect(&TokKind::In, "`in`")?;
        let start = self.parse_signed_int()?;
        self.expect(&TokKind::DotDot, "`..`")?;
        let end = self.parse_signed_int()?;
        if end <= start {
            return Err(CompileError {
                position: pos,
                message: format!("for range `{start}..{end}` must have end > start"),
            });
        }
        let span = (end as i64 - start as i64) as usize;
        if span > MAX_LOOP_ITERS {
            return Err(CompileError {
                position: pos,
                message: format!(
                    "for loop has {span} iterations, exceeding limit {MAX_LOOP_ITERS}"
                ),
            });
        }
        self.expect(&TokKind::LParen, "`(acc = init)`")?;
        let acc_var = match self.next() {
            Some(Token {
                kind: TokKind::Ident(s),
                ..
            }) => s.clone(),
            _ => return Err(self.err("expected accumulator identifier inside `for (...)`")),
        };
        if acc_var == iter_var {
            return Err(CompileError {
                position: pos,
                message: format!(
                    "for accumulator `{acc_var}` must differ from loop variable `{iter_var}`"
                ),
            });
        }
        self.expect(&TokKind::Eq, "`=`")?;
        let init = self.parse_expr()?;
        self.expect(&TokKind::RParen, "`)`")?;
        let body = self.parse_braced_block()?;
        Ok(Expr::For {
            iter_var,
            start,
            end,
            acc_var,
            init: Box::new(init),
            body,
            pos,
        })
    }

    fn parse_add(&mut self) -> Result<Expr, CompileError> {
        let mut lhs = self.parse_mul()?;
        let mut chain = 0usize;
        loop {
            let op = match self.peek().map(|t| &t.kind) {
                Some(TokKind::Plus) => BinOp::Add,
                Some(TokKind::Minus) => BinOp::Sub,
                _ => break,
            };
            if let Err(err) = self.enter() {
                self.depth -= chain;
                return Err(err);
            }
            chain += 1;
            let pos = self.pos();
            self.at += 1;
            let rhs = match self.parse_mul() {
                Ok(v) => v,
                Err(err) => {
                    self.depth -= chain;
                    return Err(err);
                }
            };
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs), pos);
        }
        self.depth -= chain;
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr, CompileError> {
        let mut lhs = self.parse_unary()?;
        let mut chain = 0usize;
        loop {
            let op = match self.peek().map(|t| &t.kind) {
                Some(TokKind::Star) => BinOp::Mul,
                Some(TokKind::Slash) => BinOp::Div,
                _ => break,
            };
            if let Err(err) = self.enter() {
                self.depth -= chain;
                return Err(err);
            }
            chain += 1;
            let pos = self.pos();
            self.at += 1;
            let rhs = match self.parse_unary() {
                Ok(v) => v,
                Err(err) => {
                    self.depth -= chain;
                    return Err(err);
                }
            };
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs), pos);
        }
        self.depth -= chain;
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, CompileError> {
        if matches!(self.peek().map(|t| &t.kind), Some(TokKind::Minus)) {
            self.at += 1;
            self.enter()?;
            let inner = self.parse_unary();
            self.leave();
            return Ok(Expr::Neg(Box::new(inner?)));
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> Result<Expr, CompileError> {
        let mut expr = self.parse_primary()?;
        let mut chain = 0usize;
        while matches!(self.peek().map(|t| &t.kind), Some(TokKind::Dot)) {
            if let Err(err) = self.enter() {
                self.depth -= chain;
                return Err(err);
            }
            chain += 1;
            let pos = self.pos();
            self.at += 1;
            let field = match self.next() {
                Some(Token {
                    kind: TokKind::Ident(s),
                    ..
                }) => s.clone(),
                _ => {
                    self.depth -= chain;
                    return Err(self.err("expected swizzle after `.`"));
                }
            };
            expr = Expr::Swizzle(Box::new(expr), field, pos);
        }
        self.depth -= chain;
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr, CompileError> {
        let pos = self.pos();
        match self.next().cloned() {
            Some(Token {
                kind: TokKind::Number(v),
                ..
            }) => Ok(Expr::Num(v)),
            Some(Token {
                kind: TokKind::Int(v),
                ..
            }) => Ok(Expr::Num(v as f32)),
            Some(Token {
                kind: TokKind::Ident(name),
                ..
            }) => {
                if matches!(self.peek().map(|t| &t.kind), Some(TokKind::LParen)) {
                    self.at += 1;
                    let mut args = Vec::new();
                    if !matches!(self.peek().map(|t| &t.kind), Some(TokKind::RParen)) {
                        loop {
                            args.push(self.parse_expr()?);
                            if matches!(self.peek().map(|t| &t.kind), Some(TokKind::Comma)) {
                                self.at += 1;
                            } else {
                                break;
                            }
                        }
                    }
                    self.expect(&TokKind::RParen, "`)`")?;
                    Ok(Expr::Call(name, args, pos))
                } else {
                    Ok(Expr::Ident(name, pos))
                }
            }
            Some(Token {
                kind: TokKind::LParen,
                ..
            }) => {
                let inner = self.parse_expr()?;
                self.expect(&TokKind::RParen, "`)`")?;
                Ok(inner)
            }
            _ => Err(CompileError {
                position: pos,
                message: "expected expression".into(),
            }),
        }
    }
}

// ------------------------------------------------------------------------- Typed SSA Lowering

#[derive(Clone, Debug)]
enum Val {
    F1(Sym),
    F2([Sym; 2]),
    F3([Sym; 3]),
    F4([Sym; 4]),
}

impl Val {
    fn arity(&self) -> usize {
        match self {
            Self::F1(_) => 1,
            Self::F2(_) => 2,
            Self::F3(_) => 3,
            Self::F4(_) => 4,
        }
    }

    fn as_slice(&self) -> &[Sym] {
        match self {
            Self::F1(a) => std::slice::from_ref(a),
            Self::F2(a) => a,
            Self::F3(a) => a,
            Self::F4(a) => a,
        }
    }

    fn from_vec(v: Vec<Sym>, pos: usize) -> Result<Self, CompileError> {
        match v.len() {
            1 => Ok(Self::F1(v[0])),
            2 => Ok(Self::F2([v[0], v[1]])),
            3 => Ok(Self::F3([v[0], v[1], v[2]])),
            4 => Ok(Self::F4([v[0], v[1], v[2], v[3]])),
            n => Err(CompileError {
                position: pos,
                message: format!("invalid vector width {n}"),
            }),
        }
    }

    fn as_f1(&self, pos: usize, ctx: &str) -> Result<Sym, CompileError> {
        match *self {
            Self::F1(s) => Ok(s),
            _ => Err(CompileError {
                position: pos,
                message: format!("{ctx} expects a scalar float, got vec{}", self.arity()),
            }),
        }
    }

    fn as_f2(&self, pos: usize, ctx: &str) -> Result<[Sym; 2], CompileError> {
        match *self {
            Self::F2(v) => Ok(v),
            _ => Err(CompileError {
                position: pos,
                message: format!("{ctx} expects vec2, got vec{}", self.arity()),
            }),
        }
    }

    fn as_f3(&self, pos: usize, ctx: &str) -> Result<[Sym; 3], CompileError> {
        match *self {
            Self::F3(v) => Ok(v),
            _ => Err(CompileError {
                position: pos,
                message: format!("{ctx} expects vec3, got vec{}", self.arity()),
            }),
        }
    }

    fn map1(&self, mut f: impl FnMut(Sym) -> Sym) -> Self {
        match *self {
            Self::F1(a) => Self::F1(f(a)),
            Self::F2([a, b]) => Self::F2([f(a), f(b)]),
            Self::F3([a, b, c]) => Self::F3([f(a), f(b), f(c)]),
            Self::F4([a, b, c, d]) => Self::F4([f(a), f(b), f(c), f(d)]),
        }
    }

    fn map2(
        &self,
        other: &Self,
        pos: usize,
        mut f: impl FnMut(Sym, Sym) -> Sym,
    ) -> Result<Self, CompileError> {
        let a = self.as_slice();
        let b = other.as_slice();
        let n = if a.len() == b.len() {
            a.len()
        } else if a.len() == 1 {
            b.len()
        } else if b.len() == 1 {
            a.len()
        } else {
            return Err(CompileError {
                position: pos,
                message: format!("mismatched vector widths vec{} and vec{}", a.len(), b.len()),
            });
        };
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let sa = if a.len() == 1 { a[0] } else { a[i] };
            let sb = if b.len() == 1 { b[0] } else { b[i] };
            out.push(f(sa, sb));
        }
        Self::from_vec(out, pos)
    }

    fn map3(
        &self,
        b_val: &Self,
        c_val: &Self,
        pos: usize,
        mut f: impl FnMut(Sym, Sym, Sym) -> Sym,
    ) -> Result<Self, CompileError> {
        let a = self.as_slice();
        let b = b_val.as_slice();
        let c = c_val.as_slice();
        let n = a.len().max(b.len()).max(c.len());
        if (a.len() != 1 && a.len() != n)
            || (b.len() != 1 && b.len() != n)
            || (c.len() != 1 && c.len() != n)
        {
            return Err(CompileError {
                position: pos,
                message: format!(
                    "mismatched vector widths vec{}, vec{}, vec{}",
                    a.len(),
                    b.len(),
                    c.len()
                ),
            });
        }
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let sa = if a.len() == 1 { a[0] } else { a[i] };
            let sb = if b.len() == 1 { b[0] } else { b[i] };
            let sc = if c.len() == 1 { c[0] } else { c[i] };
            out.push(f(sa, sb, sc));
        }
        Self::from_vec(out, pos)
    }
}

struct Lowerer<'a> {
    domain: KernelDomain,
    /// What `sample(aux, ..)` reads: an effect's second picture, or a transition's third.
    aux: (u8, InputMask),
    stage: usize,
    env: HashMap<String, Val>,
    mask: InputMask,
    incoming_color: Option<[Sym; 4]>,
    total_loop_iters: &'a mut usize,
}

impl Lowerer<'_> {
    fn color_input(&mut self) -> [Sym; 4] {
        self.mask = self.mask.union(InputMask::COLOR);
        if let Some(prev) = self.incoming_color {
            prev
        } else {
            [
                Graph::input("c.x"),
                Graph::input("c.y"),
                Graph::input("c.z"),
                Graph::input("c.w"),
            ]
        }
    }

    fn lower_block(&mut self, block: &Block) -> Result<[Sym; 4], CompileError> {
        let val = self.lower_block_val(block)?;
        match val {
            Val::F4(v) => Ok(v),
            Val::F3([r, g, b]) => {
                let a = if matches!(
                    self.domain,
                    KernelDomain::Geometry | KernelDomain::Audio | KernelDomain::Field
                ) {
                    Sym::lit(1.0)
                } else {
                    self.color_input()[3]
                };
                Ok([r, g, b, a])
            }
            Val::F2([x, y])
                if matches!(
                    self.domain,
                    KernelDomain::Geometry | KernelDomain::Audio | KernelDomain::Field
                ) =>
            {
                Ok([x, y, Sym::lit(0.0), Sym::lit(1.0)])
            }
            Val::F1(x) if self.domain == KernelDomain::Audio => {
                // Mono audio scalar broadcasts cleanly to stereo [L, R].
                Ok([x, x, Sym::lit(0.0), Sym::lit(1.0)])
            }
            Val::F1(x) if matches!(self.domain, KernelDomain::Geometry | KernelDomain::Field) => {
                Ok([x, Sym::lit(0.0), Sym::lit(0.0), Sym::lit(1.0)])
            }
            other => Err(CompileError {
                position: 0,
                message: format!(
                    "kernel must return vec4 (RGBA) or vec3 (RGB), got vec{}",
                    other.arity()
                ),
            }),
        }
    }

    fn lower_block_val(&mut self, block: &Block) -> Result<Val, CompileError> {
        let saved = self.env.clone();
        for (name, expr, _) in &block.lets {
            let val = self.lower_expr(expr)?;
            self.env.insert(name.clone(), val);
        }
        let out = self.lower_expr(&block.result);
        self.env = saved;
        out
    }

    fn lower_expr(&mut self, expr: &Expr) -> Result<Val, CompileError> {
        match expr {
            Expr::Num(v) => Ok(Val::F1(Sym::lit(*v))),
            Expr::Ident(name, pos) => self.resolve_ident(name, *pos),
            Expr::Neg(inner) => Ok(self.lower_expr(inner)?.map1(|s| -s)),
            Expr::Bin(op, lhs, rhs, pos) => {
                let a = self.lower_expr(lhs)?;
                let b = self.lower_expr(rhs)?;
                a.map2(&b, *pos, |x, y| match op {
                    BinOp::Add => x + y,
                    BinOp::Sub => x - y,
                    BinOp::Mul => x * y,
                    BinOp::Div => x / y,
                })
            }
            Expr::Swizzle(base, field, pos) => {
                let val = self.lower_expr(base)?;
                let slice = val.as_slice();
                if field.is_empty() || field.len() > 4 {
                    return Err(CompileError {
                        position: *pos,
                        message: format!("invalid swizzle `.{field}`"),
                    });
                }
                let mut comps = Vec::with_capacity(field.len());
                for ch in field.chars() {
                    let idx = match ch {
                        'x' | 'r' => 0,
                        'y' | 'g' => 1,
                        'z' | 'b' => 2,
                        'w' | 'a' => 3,
                        _ => {
                            return Err(CompileError {
                                position: *pos,
                                message: format!("unknown swizzle component `{ch}` in `.{field}`"),
                            });
                        }
                    };
                    if idx >= slice.len() {
                        return Err(CompileError {
                            position: *pos,
                            message: format!(
                                "swizzle `.{field}` out of range for vec{}",
                                slice.len()
                            ),
                        });
                    }
                    comps.push(slice[idx]);
                }
                Val::from_vec(comps, *pos)
            }
            Expr::If {
                lhs,
                op,
                rhs,
                yes,
                no,
                pos,
            } => {
                let l = self.lower_expr(lhs)?.as_f1(*pos, "`if` lhs")?;
                let r = self.lower_expr(rhs)?.as_f1(*pos, "`if` rhs")?;
                let yv = self.lower_block_val(yes)?;
                let nv = self.lower_block_val(no)?;
                if yv.arity() != nv.arity() {
                    return Err(CompileError {
                        position: *pos,
                        message: format!(
                            "`if` branches have mismatched types vec{} vs vec{}",
                            yv.arity(),
                            nv.arity()
                        ),
                    });
                }
                let ys = yv.as_slice();
                let ns = nv.as_slice();
                let mut out = Vec::with_capacity(ys.len());
                for i in 0..ys.len() {
                    // Preserve IEEE-754 NaN semantics: any comparison involving NaN is false
                    // (taking the `else` branch `ns[i]`).
                    let sel = match op {
                        CmpOp::Le => l.if_at_most(r, || [ys[i]], || [ns[i]])[0],
                        CmpOp::Gt => r.if_less(l, || [ys[i]], || [ns[i]])[0],
                        CmpOp::Ge => r.if_at_most(l, || [ys[i]], || [ns[i]])[0],
                        CmpOp::Lt => l.if_less(r, || [ys[i]], || [ns[i]])[0],
                    };
                    out.push(sel);
                }
                Val::from_vec(out, *pos)
            }
            Expr::For {
                iter_var,
                start,
                end,
                acc_var,
                init,
                body,
                pos,
            } => {
                let mut acc = self.lower_expr(init)?;
                let saved = self.env.clone();
                for step in *start..*end {
                    *self.total_loop_iters += 1;
                    if *self.total_loop_iters > MAX_TOTAL_LOOP_ITERS {
                        self.env = saved;
                        return Err(CompileError {
                            position: *pos,
                            message: format!(
                                "total loop iterations exceed safety limit {MAX_TOTAL_LOOP_ITERS}"
                            ),
                        });
                    }
                    self.env
                        .insert(iter_var.clone(), Val::F1(Sym::lit(step as f32)));
                    self.env.insert(acc_var.clone(), acc.clone());
                    let next = self.lower_block_val(body)?;
                    if next.arity() != acc.arity() {
                        self.env = saved;
                        return Err(CompileError {
                            position: *pos,
                            message: format!(
                                "`for` body returned vec{}, expected accumulator type vec{}",
                                next.arity(),
                                acc.arity()
                            ),
                        });
                    }
                    acc = next;
                }
                self.env = saved;
                Ok(acc)
            }
            Expr::Call(name, args, pos) => self.lower_call(name, args, *pos),
        }
    }

    fn resolve_ident(&mut self, name: &str, pos: usize) -> Result<Val, CompileError> {
        if let Some(val) = self.env.get(name) {
            return Ok(val.clone());
        }
        let base_slot = 2 + 4 * self.stage;
        match name {
            "pi" | "PI" => Ok(Val::F1(Sym::lit(std::f32::consts::PI))),
            "tau" | "TAU" => Ok(Val::F1(Sym::lit(std::f32::consts::TAU))),
            "e" | "E" => Ok(Val::F1(Sym::lit(std::f32::consts::E))),
            "uv" => {
                self.mask = self.mask.union(InputMask::UV);
                Ok(Val::F2([Graph::input("uv.x"), Graph::input("uv.y")]))
            }
            "px" => match self.domain {
                KernelDomain::Image => Ok(Val::F2([Graph::input("px.x"), Graph::input("px.y")])),
                _ => Err(CompileError {
                    position: pos,
                    message: "`px` is only available in Image-domain kernels".into(),
                }),
            },
            "size" => match self.domain {
                KernelDomain::Image => Ok(Val::F2([Graph::input("sz.x"), Graph::input("sz.y")])),
                _ => Err(CompileError {
                    position: pos,
                    message: "`size` is only available in Image-domain kernels".into(),
                }),
            },
            "time" | "t" => Ok(Val::F1(Graph::input("u.p[0u].x"))),
            "u" => Ok(Val::F1(Graph::input("u.p[0u].y"))),
            "onset" => {
                self.mask = self.mask.union(InputMask::AUDIO);
                Ok(Val::F1(Graph::input("u.p[0u].z")))
            }
            "audio" => {
                self.mask = self.mask.union(InputMask::AUDIO);
                Ok(Val::F4([
                    Graph::input("u.p[1u].x"),
                    Graph::input("u.p[1u].y"),
                    Graph::input("u.p[1u].z"),
                    Graph::input("u.p[1u].w"),
                ]))
            }
            "color" => Ok(Val::F4(self.color_input())),
            "value" | "field" => match self.domain {
                KernelDomain::Field => Ok(Val::F4(self.color_input())),
                _ => Err(CompileError {
                    position: pos,
                    message: format!("`{name}` is only available in Field-domain kernels"),
                }),
            },
            "sample" => match self.domain {
                KernelDomain::Audio => {
                    let c = self.color_input();
                    Ok(Val::F2([c[0], c[1]]))
                }
                _ => Err(CompileError {
                    position: pos,
                    message: "`sample` identifier is only available in Audio-domain kernels".into(),
                }),
            },
            "left" | "L" => match self.domain {
                KernelDomain::Audio => Ok(Val::F1(self.color_input()[0])),
                _ => Err(CompileError {
                    position: pos,
                    message: format!("`{name}` is only available in Audio-domain kernels"),
                }),
            },
            "right" | "R" => match self.domain {
                KernelDomain::Audio => Ok(Val::F1(self.color_input()[1])),
                _ => Err(CompileError {
                    position: pos,
                    message: format!("`{name}` is only available in Audio-domain kernels"),
                }),
            },
            "env" => match self.domain {
                KernelDomain::Audio => Ok(Val::F1(self.color_input()[2])),
                _ => Err(CompileError {
                    position: pos,
                    message: "`env` is only available in Audio-domain kernels".into(),
                }),
            },
            "gain" => match self.domain {
                KernelDomain::Audio => Ok(Val::F1(self.color_input()[3])),
                _ => Err(CompileError {
                    position: pos,
                    message: "`gain` is only available in Audio-domain kernels".into(),
                }),
            },
            "phase" => match self.domain {
                KernelDomain::Audio => {
                    self.mask = self.mask.union(InputMask::WORLD_POS);
                    Ok(Val::F1(Graph::input("wp.x")))
                }
                _ => Err(CompileError {
                    position: pos,
                    message: "`phase` is only available in Audio-domain kernels".into(),
                }),
            },
            "freq" => match self.domain {
                KernelDomain::Audio => {
                    self.mask = self.mask.union(InputMask::WORLD_POS);
                    Ok(Val::F1(Graph::input("wp.y")))
                }
                _ => Err(CompileError {
                    position: pos,
                    message: "`freq` is only available in Audio-domain kernels".into(),
                }),
            },
            "sr" | "sample_rate" => match self.domain {
                KernelDomain::Audio => {
                    self.mask = self.mask.union(InputMask::WORLD_POS);
                    Ok(Val::F1(Graph::input("wp.z")))
                }
                _ => Err(CompileError {
                    position: pos,
                    message: format!("`{name}` is only available in Audio-domain kernels"),
                }),
            },
            "sample_time" => match self.domain {
                KernelDomain::Audio => {
                    self.mask = self.mask.union(InputMask::ROUGHNESS);
                    Ok(Val::F1(Graph::input("mat.x")))
                }
                _ => Err(CompileError {
                    position: pos,
                    message: "`sample_time` is only available in Audio-domain kernels".into(),
                }),
            },
            "norm_t" => match self.domain {
                KernelDomain::Audio => {
                    self.mask = self.mask.union(InputMask::METALLIC);
                    Ok(Val::F1(Graph::input("mat.y")))
                }
                _ => Err(CompileError {
                    position: pos,
                    message: "`norm_t` is only available in Audio-domain kernels".into(),
                }),
            },
            "sample_idx" | "idx" => match self.domain {
                KernelDomain::Audio => {
                    self.mask = self.mask.union(InputMask::PT_INFO);
                    Ok(Val::F1(Graph::input("pt.x")))
                }
                _ => Err(CompileError {
                    position: pos,
                    message: format!("`{name}` is only available in Audio-domain kernels"),
                }),
            },
            "num_samples" => match self.domain {
                KernelDomain::Audio => {
                    self.mask = self.mask.union(InputMask::PT_INFO);
                    Ok(Val::F1(Graph::input("pt.y")))
                }
                _ => Err(CompileError {
                    position: pos,
                    message: "`num_samples` is only available in Audio-domain kernels".into(),
                }),
            },
            "Cd" => match self.domain {
                KernelDomain::Geometry => Ok(Val::F4(self.color_input())),
                _ => Err(CompileError {
                    position: pos,
                    message: "`Cd` is only available in Geometry Wrangle kernels".into(),
                }),
            },
            "a" => match self.domain {
                KernelDomain::Image => Ok(Val::F4(self.color_input())),
                _ => Err(CompileError {
                    position: pos,
                    message:
                        "`a` is only available in Image-domain kernels; use `base_color`, `color`, `sample`, or `value`"
                            .into(),
                }),
            },
            "b" => match self.domain {
                KernelDomain::Image => {
                    self.mask = self.mask.union(InputMask::AUX).union(InputMask::UV);
                    let uv = [Graph::input("uv.x"), Graph::input("uv.y")];
                    Ok(Val::F4(Graph::sample_2d(TEX_AUX, uv[0], uv[1])))
                }
                _ => Err(CompileError {
                    position: pos,
                    message: "`b` (secondary image) is only available in Image-domain kernels"
                        .into(),
                }),
            },
            "base_color" => match self.domain {
                KernelDomain::Surface | KernelDomain::Geometry | KernelDomain::Field => {
                    Ok(Val::F4(self.color_input()))
                }
                _ => Err(CompileError {
                    position: pos,
                    message:
                        "`base_color` is only available in Surface/Geometry/Field shaders"
                            .into(),
                }),
            },
            "world_pos" | "pos" | "P" => match self.domain {
                KernelDomain::Surface | KernelDomain::Geometry | KernelDomain::Field => {
                    self.mask = self.mask.union(InputMask::WORLD_POS);
                    Ok(Val::F3([
                        Graph::input("wp.x"),
                        Graph::input("wp.y"),
                        Graph::input("wp.z"),
                    ]))
                }
                _ => Err(CompileError {
                    position: pos,
                    message: format!(
                        "`{name}` is only available in Surface/Geometry/Field shaders"
                    ),
                }),
            },
            "normal" | "N" => match self.domain {
                KernelDomain::Surface | KernelDomain::Geometry | KernelDomain::Field => {
                    self.mask = self.mask.union(InputMask::SURFACE_NORMAL);
                    Ok(Val::F3([
                        Graph::input("wn.x"),
                        Graph::input("wn.y"),
                        Graph::input("wn.z"),
                    ]))
                }
                _ => Err(CompileError {
                    position: pos,
                    message:
                        "bare `normal`/`N` is only available in Surface/Geometry/Field shaders (or call `normal(uv)` for the 2D AOV)"
                            .into(),
                }),
            },
            "view_dir" => match self.domain {
                KernelDomain::Surface => {
                    self.mask = self.mask.union(InputMask::VIEW_DIR);
                    Ok(Val::F3([
                        Graph::input("vd.x"),
                        Graph::input("vd.y"),
                        Graph::input("vd.z"),
                    ]))
                }
                _ => Err(CompileError {
                    position: pos,
                    message:
                        "`view_dir` is only available in Surface-domain shaders (compile with `compile_surface`)"
                            .into(),
                }),
            },
            "rest" => match self.domain {
                KernelDomain::Geometry => {
                    self.mask = self.mask.union(InputMask::VIEW_DIR);
                    Ok(Val::F3([
                        Graph::input("vd.x"),
                        Graph::input("vd.y"),
                        Graph::input("vd.z"),
                    ]))
                }
                _ => Err(CompileError {
                    position: pos,
                    message:
                        "`rest` is only available in Geometry Wrangle kernels (compile with `compile_geometry`)"
                            .into(),
                }),
            },
            "vel" | "v" => match self.domain {
                KernelDomain::Field => {
                    self.mask = self.mask.union(InputMask::VIEW_DIR);
                    Ok(Val::F3([
                        Graph::input("vd.x"),
                        Graph::input("vd.y"),
                        Graph::input("vd.z"),
                    ]))
                }
                _ => Err(CompileError {
                    position: pos,
                    message: format!(
                        "`{name}` is only available in Field-domain kernels (compile with `compile_field`)"
                    ),
                }),
            },
            "roughness" => match self.domain {
                KernelDomain::Surface => {
                    self.mask = self.mask.union(InputMask::ROUGHNESS);
                    Ok(Val::F1(Graph::input("mat.x")))
                }
                _ => Err(CompileError {
                    position: pos,
                    message:
                        "`roughness` is only available in Surface-domain shaders (compile with `compile_surface`)"
                            .into(),
                }),
            },
            "pscale" => match self.domain {
                KernelDomain::Geometry => {
                    self.mask = self.mask.union(InputMask::ROUGHNESS);
                    Ok(Val::F1(Graph::input("mat.x")))
                }
                _ => Err(CompileError {
                    position: pos,
                    message:
                        "`pscale` is only available in Geometry Wrangle kernels (compile with `compile_geometry`)"
                            .into(),
                }),
            },
            "rho" | "density" => match self.domain {
                KernelDomain::Field => {
                    self.mask = self.mask.union(InputMask::ROUGHNESS);
                    Ok(Val::F1(Graph::input("mat.x")))
                }
                _ => Err(CompileError {
                    position: pos,
                    message: format!("`{name}` is only available in Field-domain kernels"),
                }),
            },
            "metallic" => match self.domain {
                KernelDomain::Surface => {
                    self.mask = self.mask.union(InputMask::METALLIC);
                    Ok(Val::F1(Graph::input("mat.y")))
                }
                _ => Err(CompileError {
                    position: pos,
                    message:
                        "`metallic` is only available in Surface-domain shaders (compile with `compile_surface`)"
                            .into(),
                }),
            },
            "id" => match self.domain {
                KernelDomain::Geometry => {
                    self.mask = self.mask.union(InputMask::METALLIC);
                    Ok(Val::F1(Graph::input("mat.y")))
                }
                _ => Err(CompileError {
                    position: pos,
                    message:
                        "`id` is only available in Geometry Wrangle kernels (compile with `compile_geometry`)"
                            .into(),
                }),
            },
            "temp" | "temperature" => match self.domain {
                KernelDomain::Field => {
                    self.mask = self.mask.union(InputMask::METALLIC);
                    Ok(Val::F1(Graph::input("mat.y")))
                }
                _ => Err(CompileError {
                    position: pos,
                    message: format!("`{name}` is only available in Field-domain kernels"),
                }),
            },
            "curvature" => match self.domain {
                KernelDomain::Surface | KernelDomain::Geometry => {
                    self.mask = self.mask.union(InputMask::CURVATURE);
                    Ok(Val::F1(Graph::input("mat.z")))
                }
                _ => Err(CompileError {
                    position: pos,
                    message:
                        "`curvature` is only available in Surface/Geometry shaders (compile with `compile_surface` or `compile_geometry`)"
                            .into(),
                }),
            },
            "sdf" => match self.domain {
                KernelDomain::Field => {
                    self.mask = self.mask.union(InputMask::CURVATURE);
                    Ok(Val::F1(Graph::input("mat.z")))
                }
                _ => Err(CompileError {
                    position: pos,
                    message: "`sdf` is only available in Field-domain kernels".into(),
                }),
            },
            "ptnum" => match self.domain {
                KernelDomain::Geometry | KernelDomain::Field => {
                    self.mask = self.mask.union(InputMask::PT_INFO);
                    Ok(Val::F1(Graph::input("pt.x")))
                }
                _ => Err(CompileError {
                    position: pos,
                    message: "`ptnum` is only available in Geometry/Field kernels".into(),
                }),
            },
            "numpt" => match self.domain {
                KernelDomain::Geometry | KernelDomain::Field => {
                    self.mask = self.mask.union(InputMask::PT_INFO);
                    Ok(Val::F1(Graph::input("pt.y")))
                }
                _ => Err(CompileError {
                    position: pos,
                    message: "`numpt` is only available in Geometry/Field kernels".into(),
                }),
            },
            "p0" => Ok(Val::F1(Graph::input(format!("u.p[{base_slot}u].x")))),
            "p1" => Ok(Val::F1(Graph::input(format!("u.p[{base_slot}u].y")))),
            "p2" => Ok(Val::F1(Graph::input(format!("u.p[{base_slot}u].z")))),
            "p3" => Ok(Val::F1(Graph::input(format!("u.p[{base_slot}u].w")))),
            "p4" => Ok(Val::F1(Graph::input(format!("u.p[{}u].x", base_slot + 1)))),
            "p5" => Ok(Val::F1(Graph::input(format!("u.p[{}u].y", base_slot + 1)))),
            "p6" => Ok(Val::F1(Graph::input(format!("u.p[{}u].z", base_slot + 1)))),
            "p7" => Ok(Val::F1(Graph::input(format!("u.p[{}u].w", base_slot + 1)))),
            "c0" => {
                let s = base_slot + 2;
                Ok(Val::F4([
                    Graph::input(format!("u.p[{s}u].x")),
                    Graph::input(format!("u.p[{s}u].y")),
                    Graph::input(format!("u.p[{s}u].z")),
                    Graph::input(format!("u.p[{s}u].w")),
                ]))
            }
            "c1" => {
                let s = base_slot + 3;
                Ok(Val::F4([
                    Graph::input(format!("u.p[{s}u].x")),
                    Graph::input(format!("u.p[{s}u].y")),
                    Graph::input(format!("u.p[{s}u].z")),
                    Graph::input(format!("u.p[{s}u].w")),
                ]))
            }
            _ => Err(CompileError {
                position: pos,
                message: format!("unknown identifier `{name}`"),
            }),
        }
    }

    fn lower_call(&mut self, name: &str, args: &[Expr], pos: usize) -> Result<Val, CompileError> {
        if self.domain != KernelDomain::Image
            && matches!(name, "sample" | "ids" | "depth" | "normal" | "velocity")
        {
            let hint = if name == "normal" {
                " (use the `vec3` identifier `normal` or `N` without parentheses in Surface/Geometry/Field shaders)"
            } else {
                ""
            };
            return Err(CompileError {
                position: pos,
                message: format!(
                    "`{name}(...)` is a 2D texture/AOV call and is only available in Image-domain kernels{hint}"
                ),
            });
        }

        // Special form: `sample(tex_handle, uv)`
        if name == "sample" {
            if args.len() != 2 {
                return Err(CompileError {
                    position: pos,
                    message: "`sample(tex, uv)` expects 2 arguments".into(),
                });
            }
            let tex_name = match &args[0] {
                Expr::Ident(s, _) => s.as_str(),
                _ => {
                    return Err(CompileError {
                        position: pos,
                        message: "first argument to `sample` must be an image handle (`color`, `a`, `b`, `aux`, `depth`, `normal`, `velocity`, `ids`)".into(),
                    });
                }
            };
            let (slot, flag) = match tex_name {
                "color" | "a" => (TEX_COLOR, InputMask::COLOR.union(InputMask::SPATIAL)),
                "b" => (TEX_AUX, InputMask::AUX),
                "aux" => self.aux,
                "depth" => (TEX_DEPTH, InputMask::DEPTH),
                "normal" => (TEX_NORMAL, InputMask::NORMAL),
                "velocity" => (TEX_VELOCITY, InputMask::VELOCITY),
                "ids" => (TEX_IDS, InputMask::IDS),
                other => {
                    return Err(CompileError {
                        position: pos,
                        message: format!("unknown image handle `{other}` in `sample`"),
                    });
                }
            };
            self.mask = self.mask.union(flag);
            let uv = self.lower_expr(&args[1])?.as_f2(pos, "`sample` uv")?;
            return Ok(Val::F4(Graph::sample_2d(slot, uv[0], uv[1])));
        }

        // Convenience AOV decoders: `depth(uv)`, `normal(uv)`, `velocity(uv)`, `ids(uv)`
        // Gauge's `Pass::Depth`, `Pass::Normals`, and `Pass::Motion` store `srgb_to_linear(encoded)`
        // premultiplied by coverage in the linear working buffer.
        if name == "ids" {
            if args.len() != 1 {
                return Err(CompileError {
                    position: pos,
                    message: "`ids(uv)` expects 1 argument".into(),
                });
            }
            self.mask = self.mask.union(InputMask::IDS);
            let uv = self.lower_expr(&args[0])?.as_f2(pos, "`ids` uv")?;
            let px = Graph::sample_2d(TEX_IDS, uv[0], uv[1]);
            return Ok(Val::F4(px));
        }
        if name == "depth" {
            if args.len() != 1 {
                return Err(CompileError {
                    position: pos,
                    message: "`depth(uv)` expects 1 argument".into(),
                });
            }
            self.mask = self.mask.union(InputMask::DEPTH);
            let uv = self.lower_expr(&args[0])?.as_f2(pos, "`depth` uv")?;
            let px = Graph::sample_2d(TEX_DEPTH, uv[0], uv[1]);
            let zero = Sym::lit(0.0);
            let one = Sym::lit(1.0);
            let cov = px[3].clamp(zero, one);
            let straight = (px[0] / cov.max(Sym::lit(1e-6))).max(zero);
            return Ok(Val::F1(straight.linear_to_srgb() * cov));
        }
        if name == "normal" {
            if args.len() != 1 {
                return Err(CompileError {
                    position: pos,
                    message: "`normal(uv)` expects 1 argument".into(),
                });
            }
            self.mask = self.mask.union(InputMask::NORMAL);
            let uv = self.lower_expr(&args[0])?.as_f2(pos, "`normal` uv")?;
            let px = Graph::sample_2d(TEX_NORMAL, uv[0], uv[1]);
            let zero = Sym::lit(0.0);
            let one = Sym::lit(1.0);
            let two = Sym::lit(2.0);
            let cov = px[3].clamp(zero, one);
            let inv_cov = cov.max(Sym::lit(1e-6));
            let nx = (px[0] / inv_cov).max(zero).linear_to_srgb() * two - one;
            let ny = (px[1] / inv_cov).max(zero).linear_to_srgb() * two - one;
            let nz = (px[2] / inv_cov).max(zero).linear_to_srgb() * two - one;
            return Ok(Val::F3([nx * cov, ny * cov, (one - cov) + nz * cov]));
        }
        if name == "velocity" {
            if args.len() != 1 {
                return Err(CompileError {
                    position: pos,
                    message: "`velocity(uv)` expects 1 argument".into(),
                });
            }
            self.mask = self.mask.union(InputMask::VELOCITY);
            let uv = self.lower_expr(&args[0])?.as_f2(pos, "`velocity` uv")?;
            let px = Graph::sample_2d(TEX_VELOCITY, uv[0], uv[1]);
            // Matches `Pass::Motion` encoding: premultiplied `to_linear(0.5 + delta / (2 * MOST_MOTION))`
            // where `MOST_MOTION = 0.125 * H`. Unpremultiply before inverting sRGB so semi-covered
            // object silhouettes decode to the true velocity rather than a dark/negative bias.
            let zero = Sym::lit(0.0);
            let one = Sym::lit(1.0);
            let half = Sym::lit(0.5);
            let scale = Sym::lit(0.25);
            let cov = px[3].clamp(zero, one);
            let inv_cov = cov.max(Sym::lit(1e-6));
            return Ok(Val::F2([
                ((px[0] / inv_cov).max(zero).linear_to_srgb() - half) * scale * cov,
                ((px[1] / inv_cov).max(zero).linear_to_srgb() - half) * scale * cov,
            ]));
        }

        // Evaluate regular arguments
        let mut vals = Vec::with_capacity(args.len());
        for a in args {
            vals.push(self.lower_expr(a)?);
        }

        match name {
            "float" => {
                check_arity(name, &vals, 1, pos)?;
                Ok(Val::F1(vals[0].as_f1(pos, "`float`")?))
            }
            "vec2" => construct_vec(&vals, 2, pos),
            "vec3" => construct_vec(&vals, 3, pos),
            "vec4" => construct_vec(&vals, 4, pos),
            // Unary element-wise
            "abs" => unary(name, &vals, pos, Sym::abs),
            "sqrt" => unary(name, &vals, pos, |x| x.max(Sym::lit(0.0)).sqrt()),
            "sin" => unary(name, &vals, pos, Sym::sin),
            "cos" => unary(name, &vals, pos, Sym::cos),
            "tan" => unary(name, &vals, pos, Sym::tan),
            "exp" => unary(name, &vals, pos, Sym::exp),
            "ln" | "log" => unary(name, &vals, pos, |x| x.max(Sym::lit(1e-7)).ln()),
            "log10" => unary(name, &vals, pos, |x| x.max(Sym::lit(1e-7)).log10()),
            "floor" => unary(name, &vals, pos, Sym::floor),
            "fract" => unary(name, &vals, pos, Sym::fract),
            "sign" => unary(name, &vals, pos, |x| {
                let z = Sym::lit(0.0);
                let pos_or_zero = x.if_at_most(z, || [z], || [Sym::lit(1.0)])[0];
                z.if_at_most(x, || [pos_or_zero], || [Sym::lit(-1.0)])[0]
            }),
            "lin_to_srgb" => unary(name, &vals, pos, |x| x.max(Sym::lit(0.0)).linear_to_srgb()),
            "srgb_to_lin" => unary(name, &vals, pos, |x| x.max(Sym::lit(0.0)).srgb_to_linear()),
            // Binary element-wise
            "min" => binary(name, &vals, pos, Sym::min),
            "max" => binary(name, &vals, pos, Sym::max),
            "pow" => binary(name, &vals, pos, |a, b| a.max(Sym::lit(0.0)).powf(b)),
            "mod" => binary(name, &vals, pos, |a, b| {
                a.rem_euclid(b.abs().max(Sym::lit(1e-6)))
            }),
            "atan2" => binary(name, &vals, pos, Sym::atan2),
            "hypot" => binary(name, &vals, pos, Sym::hypot),
            "step" => binary(name, &vals, pos, |edge, x| {
                edge.if_at_most(x, || [Sym::lit(1.0)], || [Sym::lit(0.0)])[0]
            }),
            // Ternary element-wise
            "clamp" => {
                check_arity(name, &vals, 3, pos)?;
                vals[0].map3(&vals[1], &vals[2], pos, Sym::clamp)
            }
            "mix" | "lerp" => {
                check_arity(name, &vals, 3, pos)?;
                vals[0].map3(&vals[1], &vals[2], pos, |a, b, t| a + (b - a) * t)
            }
            "smoothstep" => {
                check_arity(name, &vals, 3, pos)?;
                vals[0].map3(&vals[1], &vals[2], pos, |e0, e1, x| {
                    let denom = (e1 - e0).max(Sym::lit(1e-6));
                    let t = ((x - e0) / denom).clamp(Sym::lit(0.0), Sym::lit(1.0));
                    t * t * (Sym::lit(3.0) - Sym::lit(2.0) * t)
                })
            }
            // Vector reductions & geometry
            "dot" => {
                check_arity(name, &vals, 2, pos)?;
                let a = vals[0].as_slice();
                let b = vals[1].as_slice();
                if a.len() != b.len() {
                    return Err(CompileError {
                        position: pos,
                        message: format!("`dot` width mismatch: vec{} vs vec{}", a.len(), b.len()),
                    });
                }
                let mut acc = a[0] * b[0];
                for i in 1..a.len() {
                    acc = acc + a[i] * b[i];
                }
                Ok(Val::F1(acc))
            }
            "length" => {
                check_arity(name, &vals, 1, pos)?;
                let a = vals[0].as_slice();
                let len = match a.len() {
                    1 => a[0].abs(),
                    2 => a[0].hypot(a[1]),
                    _ => {
                        let mut sum = a[0] * a[0];
                        for &c in &a[1..] {
                            sum = sum + c * c;
                        }
                        sum.sqrt()
                    }
                };
                Ok(Val::F1(len))
            }
            "distance" => {
                check_arity(name, &vals, 2, pos)?;
                let diff = vals[0].map2(&vals[1], pos, |a, b| a - b)?;
                let a = diff.as_slice();
                let len = match a.len() {
                    1 => a[0].abs(),
                    2 => a[0].hypot(a[1]),
                    _ => {
                        let mut sum = a[0] * a[0];
                        for &c in &a[1..] {
                            sum = sum + c * c;
                        }
                        sum.sqrt()
                    }
                };
                Ok(Val::F1(len))
            }
            "normalize" => {
                check_arity(name, &vals, 1, pos)?;
                let a = vals[0].as_slice();
                let mut sum = a[0] * a[0];
                for &c in &a[1..] {
                    sum = sum + c * c;
                }
                let inv = Sym::lit(1.0) / sum.max(Sym::lit(1e-12)).sqrt();
                Ok(vals[0].map1(|c| c * inv))
            }
            "cross" => {
                check_arity(name, &vals, 2, pos)?;
                let a = vals[0].as_f3(pos, "`cross` arg 1")?;
                let b = vals[1].as_f3(pos, "`cross` arg 2")?;
                Ok(Val::F3([
                    a[1] * b[2] - a[2] * b[1],
                    a[2] * b[0] - a[0] * b[2],
                    a[0] * b[1] - a[1] * b[0],
                ]))
            }
            "reflect" => {
                check_arity(name, &vals, 2, pos)?;
                let i_v = vals[0].as_slice();
                let n_v = vals[1].as_slice();
                if i_v.len() != n_v.len() {
                    return Err(CompileError {
                        position: pos,
                        message: "`reflect` arguments must have matching vector widths".into(),
                    });
                }
                let mut d = i_v[0] * n_v[0];
                for k in 1..i_v.len() {
                    d = d + i_v[k] * n_v[k];
                }
                let two_d = Sym::lit(2.0) * d;
                vals[0].map2(&vals[1], pos, |i_c, n_c| i_c - two_d * n_c)
            }
            // Color utilities & procedural hash
            "luma" => {
                check_arity(name, &vals, 1, pos)?;
                let s = vals[0].as_slice();
                if s.len() < 3 {
                    return Err(CompileError {
                        position: pos,
                        message: "`luma` expects vec3 or vec4".into(),
                    });
                }
                Ok(Val::F1(
                    s[0] * Sym::lit(0.2126) + s[1] * Sym::lit(0.7152) + s[2] * Sym::lit(0.0722),
                ))
            }
            "rgb_to_hsv" => {
                check_arity(name, &vals, 1, pos)?;
                let [r, g, b] = vals[0].as_f3(pos, "`rgb_to_hsv`")?;
                Ok(Val::F3(rgb_to_hsv_sym([r, g, b])))
            }
            "hsv_to_rgb" => {
                check_arity(name, &vals, 1, pos)?;
                let [h, s, v] = vals[0].as_f3(pos, "`hsv_to_rgb`")?;
                Ok(Val::F3(hsv_to_rgb_sym([h, s, v])))
            }
            "hash21" => {
                check_arity(name, &vals, 1, pos)?;
                let [x, y] = vals[0].as_f2(pos, "`hash21`")?;
                // Deterministic bit-exact integer lattice hash: zero FMA/transcendental drift
                // across x86_64/ARM64 CPU, Vulkan, Apple Metal, and DX12.
                Ok(Val::F1(x.hash21(y)))
            }
            _ => Err(CompileError {
                position: pos,
                message: format!("unknown kernel function `{name}`"),
            }),
        }
    }
}

fn check_arity(name: &str, vals: &[Val], expected: usize, pos: usize) -> Result<(), CompileError> {
    if vals.len() != expected {
        return Err(CompileError {
            position: pos,
            message: format!(
                "`{name}` expects {expected} argument(s), got {}",
                vals.len()
            ),
        });
    }
    Ok(())
}

fn unary(
    name: &str,
    vals: &[Val],
    pos: usize,
    f: impl FnMut(Sym) -> Sym,
) -> Result<Val, CompileError> {
    check_arity(name, vals, 1, pos)?;
    Ok(vals[0].map1(f))
}

fn binary(
    name: &str,
    vals: &[Val],
    pos: usize,
    f: impl FnMut(Sym, Sym) -> Sym,
) -> Result<Val, CompileError> {
    check_arity(name, vals, 2, pos)?;
    vals[0].map2(&vals[1], pos, f)
}

fn construct_vec(vals: &[Val], target: usize, pos: usize) -> Result<Val, CompileError> {
    if vals.len() == 1 && vals[0].arity() == 1 {
        let s = vals[0].as_slice()[0];
        return Val::from_vec(vec![s; target], pos);
    }
    let mut comps = Vec::with_capacity(target);
    for v in vals {
        comps.extend_from_slice(v.as_slice());
    }
    if comps.len() != target {
        return Err(CompileError {
            position: pos,
            message: format!(
                "`vec{target}` requires {target} components, got {}",
                comps.len()
            ),
        });
    }
    Val::from_vec(comps, pos)
}

fn rgb_to_hsv_sym([r, g, b]: [Sym; 3]) -> [Sym; 3] {
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let delta = max_c - min_c;
    let eps = Sym::lit(1e-6);
    let s = max_c.if_at_most(eps, || [Sym::lit(0.0)], || [delta / max_c.max(eps)])[0];
    let safe_d = delta.max(eps);
    let hr = ((g - b) / safe_d).rem_euclid(Sym::lit(6.0));
    let hg = (b - r) / safe_d + Sym::lit(2.0);
    let hb = (r - g) / safe_d + Sym::lit(4.0);
    let h_gb = max_c.if_at_most(g, || [hg], || [hb])[0];
    let h_raw = max_c.if_at_most(r, || [hr], || [h_gb])[0];
    let h = delta.if_at_most(eps, || [Sym::lit(0.0)], || [h_raw / Sym::lit(6.0)])[0];
    [h, s, max_c]
}

fn hsv_to_rgb_sym([h, s, v]: [Sym; 3]) -> [Sym; 3] {
    let six = Sym::lit(6.0);
    let one = Sym::lit(1.0);
    let three = Sym::lit(3.0);
    let k_r = (h * six + Sym::lit(0.0)).rem_euclid(six);
    let k_g = (h * six + Sym::lit(4.0)).rem_euclid(six);
    let k_b = (h * six + Sym::lit(2.0)).rem_euclid(six);
    let chan = |k: Sym| {
        let p = (k - three).abs() - one;
        v * (one - s + s * p.clamp(Sym::lit(0.0), one))
    };
    [chan(k_r), chan(k_g), chan(k_b)]
}

/// WGSL helpers every emitted kernel expects in scope: the sRGB transfer pair, a `pow` that
/// is defined at zero, and the bit-exact lattice hash matching [`crate::Num::hash21`].
pub(crate) const FUSED_HELPERS: &str = r#"fn lin_to_srgb(v: f32) -> f32 {
    if v <= 0.0031308 {
        return v * 12.92;
    }
    return 1.055 * pow(max(v, 0.0), 1.0 / 2.4) - 0.055;
}

fn srgb_to_lin(v: f32) -> f32 {
    if v <= 0.04045 {
        return v / 12.92;
    }
    return pow((max(v, 0.0) + 0.055) / 1.055, 2.4);
}

fn kpow(x: f32, y: f32) -> f32 {
    if x <= 0.0 {
        if y == 0.0 {
            return 1.0;
        }
        if y > 0.0 {
            return 0.0;
        }
        return 3.0e38;
    }
    return pow(x, y);
}

fn khash21(x: f32, y: f32) -> f32 {
    let x_ok = (x - x) == 0.0;
    let y_ok = (y - y) == 0.0;
    let xc = select(0.0, clamp(x, -2147483000.0, 2147483000.0), x_ok);
    let yc = select(0.0, clamp(y, -2147483000.0, 2147483000.0), y_ok);
    let xi = select(0u, bitcast<u32>(i32(floor(xc + 1e-4))), x_ok);
    let yi = select(0u, bitcast<u32>(i32(floor(yc + 1e-4))), y_ok);
    var h = xi * 374761393u + yi * 668265263u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    return f32(h >> 8u) * (1.0 / 16777216.0);
}
"#;
