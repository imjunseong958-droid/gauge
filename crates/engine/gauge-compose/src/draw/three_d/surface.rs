//! 3D manifold `Kernel<Surface>` evaluation (`kernel.fx@1 op=surface`) with DEC discrete mean
//! curvature on `gen=mesh@1` clips.
//!
//! Evaluates per-vertex [`CompiledProgram`] shaders in resolution-independent frame-height world
//! units (`1.0 / scene.camera.height`), computing welded DEC mean curvature (`CotangentOperator`)
//! lazily only when a stage reads `curvature`, fusing consecutive full-mix stages via
//! [`CompiledProgram::compose_surface`], and dispatching over `gauge_gpu::Gpu::dispatch_surface_kernel`
//! with exact CPU fallback (`CompiledProgram::eval_surface_slice`).

use super::mesh::Mesh;
use super::{dot, minus, unit, Scene, Vector};
use crate::draw::kernel::{self, KernelOp};
use crate::draw::ClipPlan;
use gauge_geom::dec::CotangentOperator;
use gauge_geom::geo::{GeoError, GeoTable};
use gauge_gpu::{Gpu, PointKernelSpec};
use gauge_kernel::program::{
    pack_geo_points, pack_surface_points, CompiledProgram, InputMask, KernelDomain,
    ProgramUniforms, SurfacePoint, MAX_COMPOSED_STAGES, SURFACE_WORKGROUP_SIZE,
};
use gauge_kernel::stdlib::{self, StdlibKernel, StdlibKind};
use gauge_kernel::wrangle::{apply_wrangle_with_eval, WrangleTarget};
use gauge_model::{Effect, Params, Time};
use std::collections::HashMap;
use std::sync::Arc;

/// Resolve the Surface-domain Kernel DSL source string and optional stdlib definition for
/// `kernel.fx@1 op=surface`.
pub(in crate::draw) fn resolve_surface_source(
    params: &Params,
) -> Result<(String, Option<&'static StdlibKernel>), String> {
    let code = kernel::static_text_param(params, "code")
        .unwrap_or("")
        .trim();
    if !code.is_empty() {
        return Ok((code.to_owned(), None));
    }
    let stdlib_id = kernel::static_text_param(params, "stdlib")
        .unwrap_or("")
        .trim();
    if !stdlib_id.is_empty() {
        let def = stdlib::get(stdlib_id).ok_or_else(|| {
            format!(
                "unknown surface kernel stdlib `{stdlib_id}` (try e.g. `surface.curvature_cavity`, `surface.rim_fresnel`, `surface.iridescent`)"
            )
        })?;
        if def.kind != StdlibKind::Surface {
            return Err(format!(
                "stdlib `{stdlib_id}` is a 2D image/transition kernel, not a 3D surface shader (for `op=surface`, use `surface.*` or inline `code`)"
            ));
        }
        return Ok((def.code.to_owned(), Some(def)));
    }
    Ok(("base_color".to_owned(), None))
}

/// Compile (or fetch from cache) a single or fused multi-stage surface [`CompiledProgram`].
pub(in crate::draw) fn compile_surface_cached(
    sources: &[String],
) -> Result<Arc<CompiledProgram>, String> {
    kernel::compile_cached_in(KernelDomain::Surface, sources)
}

/// True when `effects` contains at least one active `kernel.fx@1 op=surface` stage at `at`.
pub(super) fn has_surface_effects(effects: &[Effect], at: Time) -> bool {
    effects.iter().any(|fx| {
        fx.enabled
            && fx.fx.as_str() == kernel::KERNEL_FX
            && kernel::kernel_op(&fx.params) == KernelOp::Surface
            && !kernel::leaves_alone(fx, at)
    })
}

struct SurfaceBatch {
    program: Arc<CompiledProgram>,
    uniforms: ProgramUniforms,
}

fn fuse_surface_effects(
    effects: &[&Effect],
    at: Time,
    audio: [f32; 4],
    onset: f32,
) -> Option<Vec<SurfaceBatch>> {
    let mut batches = Vec::new();
    let mut i = 0;
    while i < effects.len() {
        let (src0, std0) = resolve_surface_source(&effects[i].params).ok()?;
        let mut program = compile_surface_cached(std::slice::from_ref(&src0)).ok()?;
        let mix0 = kernel::eval_mix(&effects[i].params, at);
        let stage0 = kernel::eval_stage_params(&effects[i].params, std0, at);

        let mut sources = vec![src0];
        let mut stages = vec![stage0];
        let mut j = i + 1;

        if (mix0 - 1.0).abs() <= 1e-6 {
            while j < effects.len() && sources.len() < MAX_COMPOSED_STAGES {
                let mix_j = kernel::eval_mix(&effects[j].params, at);
                if (mix_j - 1.0).abs() > 1e-6 {
                    break;
                }
                let (src_j, std_j) = resolve_surface_source(&effects[j].params).ok()?;
                sources.push(src_j);
                match compile_surface_cached(&sources) {
                    Ok(composed) => {
                        program = composed;
                        stages.push(kernel::eval_stage_params(&effects[j].params, std_j, at));
                        j += 1;
                    }
                    Err(_) => {
                        sources.pop();
                        break;
                    }
                }
            }
        }

        batches.push(SurfaceBatch {
            program,
            uniforms: ProgramUniforms {
                time: at.seconds() as f32,
                progress: 0.0,
                onset,
                mix: if sources.len() == 1 { mix0 } else { 1.0 },
                audio,
                stages,
            },
        });
        i = j;
    }
    Some(batches)
}

/// Weld coincident vertices in frame-height world coordinates using a 27-cell spatial hash
/// (immune to grid-boundary splits regardless of translation) and compute signed DEC mean
/// curvature `H_i = K_welded[weld(i)] · n_hat_i` via [`CotangentOperator`].
///
/// Welding closes UV seams on spheres/cylinders and unifies split face corners on boxes and
/// hard-edged glTFs so the discrete Laplace-Beltrami operator sees a closed manifold rather than
/// artificial open boundaries.
fn compute_welded_mean_curvature(
    unit_pts: &[[f64; 3]],
    normals: &[Vector],
    tris: &[[u32; 3]],
) -> Vec<f32> {
    let n = unit_pts.len();
    if n == 0 || tris.is_empty() {
        return vec![0.0; n];
    }

    let mut min_p = [f64::INFINITY; 3];
    let mut max_p = [f64::NEG_INFINITY; 3];
    for p in unit_pts {
        if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
            return vec![0.0; n];
        }
        for k in 0..3 {
            min_p[k] = min_p[k].min(p[k]);
            max_p[k] = max_p[k].max(p[k]);
        }
    }
    let diag = ((max_p[0] - min_p[0]).powi(2)
        + (max_p[1] - min_p[1]).powi(2)
        + (max_p[2] - min_p[2]).powi(2))
    .sqrt();
    if !(diag.is_finite() && diag > 1e-12) {
        return vec![0.0; n];
    }
    let tol = diag * 1e-5;
    let tol2 = tol * tol;
    let inv_cell = 1.0 / tol;

    let mut welded_pts: Vec<[f64; 3]> = Vec::with_capacity(n);
    let mut weld_of: Vec<u32> = Vec::with_capacity(n);
    let mut buckets: HashMap<(i64, i64, i64), Vec<u32>> = HashMap::with_capacity(n);

    for &p in unit_pts {
        let cx = ((p[0] - min_p[0]) * inv_cell).floor() as i64;
        let cy = ((p[1] - min_p[1]) * inv_cell).floor() as i64;
        let cz = ((p[2] - min_p[2]) * inv_cell).floor() as i64;
        let mut found = None;
        'search: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(list) = buckets.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &cand in list {
                            let q = welded_pts[cand as usize];
                            let d2 = (p[0] - q[0]).powi(2)
                                + (p[1] - q[1]).powi(2)
                                + (p[2] - q[2]).powi(2);
                            if d2 <= tol2 {
                                found = Some(cand);
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        let wid = match found {
            Some(existing) => existing,
            None => {
                let id = welded_pts.len() as u32;
                welded_pts.push(p);
                buckets.entry((cx, cy, cz)).or_default().push(id);
                id
            }
        };
        weld_of.push(wid);
    }

    let mut welded_tris: Vec<[u32; 3]> = Vec::with_capacity(tris.len());
    for &[a, b, c] in tris {
        let (ia, ib, ic) = (a as usize, b as usize, c as usize);
        if ia >= n || ib >= n || ic >= n {
            continue;
        }
        let (wa, wb, wc) = (weld_of[ia], weld_of[ib], weld_of[ic]);
        if wa != wb && wb != wc && wc != wa {
            welded_tris.push([wa, wb, wc]);
        }
    }
    if welded_tris.is_empty() {
        return vec![0.0; n];
    }

    let Ok(op) = CotangentOperator::build(&welded_pts, &welded_tris) else {
        return vec![0.0; n];
    };
    let Ok(kn) = op.mean_curvature_normals(&welded_pts) else {
        return vec![0.0; n];
    };

    let mut out = Vec::with_capacity(n);
    for (v, &wid) in weld_of.iter().enumerate() {
        let k_vec = kn[wid as usize];
        let n_vec = normals.get(v).copied().unwrap_or([0.0, 0.0, 1.0]);
        let h = dot(k_vec, n_vec) as f32;
        out.push(if h.is_finite() { h } else { 0.0 });
    }
    out
}

/// Minimum vertex count to dispatch a Surface shader on GPU; below this threshold direct CPU
/// evaluation (`eval_surface_slice`) avoids synchronous buffer upload/readback stall overhead.
const SURFACE_GPU_MIN_POINTS: usize = 512;

fn eval_surface_batch_gpu(
    gpu: &Gpu,
    program: &CompiledProgram,
    uniforms: &ProgramUniforms,
    points: &[SurfacePoint],
) -> Option<Vec<[f32; 4]>> {
    let shader = program.wgsl_cached();
    let packed_pts = pack_surface_points(points);
    let packed_u = uniforms.pack_padded();
    gpu.dispatch_cached_point_kernel(
        PointKernelSpec {
            fingerprint: program.fingerprint(),
            wgsl: &shader.wgsl,
            entry_point: shader.entry_point,
            workgroup_size: SURFACE_WORKGROUP_SIZE,
        },
        &packed_u,
        &packed_pts,
        points.len(),
    )
}

/// Apply a compiled [`gauge_kernel::program::KernelDomain::Geometry`] Wrangle over a [`GeoTable`],
/// accelerating evaluation through `gauge-gpu`'s unified cached WGSL compute pipeline (`fused_geometry`)
/// when `gpu` is available, and falling back transparently to Rayon-parallel CPU bytecode evaluation.
pub fn apply_geometry_wrangle_gpu(
    gpu: Option<&Gpu>,
    geo: &GeoTable,
    program: &CompiledProgram,
    uniforms: &ProgramUniforms,
    target: &WrangleTarget,
    group: Option<&str>,
    recompute_normals: bool,
) -> std::result::Result<GeoTable, GeoError> {
    apply_wrangle_with_eval(
        geo,
        program,
        uniforms,
        target,
        group,
        recompute_normals,
        |points, u| {
            if let Some(gpu) = gpu {
                let shader = program.wgsl_cached();
                let packed_pts = pack_geo_points(points);
                let packed_u = u.pack_padded();
                if let Some(out) = gpu.dispatch_cached_point_kernel(
                    PointKernelSpec {
                        fingerprint: program.fingerprint(),
                        wgsl: &shader.wgsl,
                        entry_point: shader.entry_point,
                        workgroup_size: SURFACE_WORKGROUP_SIZE,
                    },
                    &packed_u,
                    &packed_pts,
                    points.len(),
                ) {
                    return out;
                }
            }
            program.eval_geometry_slice(points, u)
        },
    )
}

/// Evaluate all active `kernel.fx@1 op=surface` shaders on `plan`'s mesh vertices, returning
/// per-vertex linear RGB base colors (in `[0, +∞)`) or `None` when the clip has no active surface
/// effects.
///
/// Coordinates and DEC curvature are evaluated in resolution-independent `.gauge` frame-height
/// units (`1.0 / scene.camera.height`) so preview and full-resolution renders agree identically.
pub(super) fn evaluate_mesh_surface(
    scene: &Scene,
    plan: &ClipPlan,
    mesh: &Mesh,
    points: &[Vector],
    normals: &[Vector],
    time: Time,
    gpu: Option<&'static Gpu>,
) -> Option<Vec<[f32; 3]>> {
    if points.is_empty() || !has_surface_effects(&plan.effects, time) {
        return None;
    }
    let active: Vec<&Effect> = plan
        .effects
        .iter()
        .filter(|fx| {
            fx.enabled
                && fx.fx.as_str() == kernel::KERNEL_FX
                && kernel::kernel_op(&fx.params) == KernelOp::Surface
                && !kernel::leaves_alone(fx, time)
        })
        .collect();
    if active.is_empty() {
        return None;
    }

    let batches = fuse_surface_effects(&active, time, scene.audio(), scene.onset())?;
    eval_surface_batches(
        scene,
        scene.material(&plan.clip.id),
        mesh,
        points,
        normals,
        &batches,
        gpu,
    )
}

/// Evaluate a declarative Layer-P `VisualMesh` surface shader (`code` or `surface.*` stdlib id)
/// directly on `(mesh, points, normals)` without requiring a legacy `ClipPlan`.
pub(super) fn evaluate_mesh_surface_code(
    scene: &Scene,
    clip_mat: super::Material,
    mesh: &Mesh,
    (points, normals): (&[Vector], &[Vector]),
    shader: &str,
    time_s: f32,
    gpu: Option<&Gpu>,
) -> Option<Vec<[f32; 3]>> {
    let trimmed = shader.trim();
    if points.is_empty() || trimmed.is_empty() {
        return None;
    }
    let src = stdlib::get(trimmed)
        .filter(|def| def.kind == StdlibKind::Surface)
        .map_or_else(|| trimmed.to_owned(), |def| def.code.to_owned());
    let program = compile_surface_cached(std::slice::from_ref(&src)).ok()?;
    let uniforms = ProgramUniforms {
        time: time_s,
        audio: scene.audio(),
        onset: scene.onset(),
        ..ProgramUniforms::default()
    };
    eval_surface_batches(
        scene,
        clip_mat,
        mesh,
        points,
        normals,
        &[SurfaceBatch { program, uniforms }],
        gpu,
    )
}

fn eval_surface_batches(
    scene: &Scene,
    clip_mat: super::Material,
    mesh: &Mesh,
    points: &[Vector],
    normals: &[Vector],
    batches: &[SurfaceBatch],
    gpu: Option<&Gpu>,
) -> Option<Vec<[f32; 3]>> {
    let needs_curvature = batches
        .iter()
        .any(|b| b.program.inputs().contains(InputMask::CURVATURE));

    let inv_h = 1.0 / scene.camera.height.max(1.0);
    let unit_pts: Vec<[f64; 3]> = points
        .iter()
        .map(|p| [p[0] * inv_h, p[1] * inv_h, p[2] * inv_h])
        .collect();
    let curvatures = if needs_curvature {
        compute_welded_mean_curvature(&unit_pts, normals, mesh.tris())
    } else {
        Vec::new()
    };

    let seeds = mesh.surface_vertex_seeds(clip_mat);
    let mut surface_pts: Vec<SurfacePoint> = Vec::with_capacity(points.len());
    for v in 0..points.len() {
        let (base_color, roughness, metallic, uv) = seeds[v];
        let view_dir = unit(minus(scene.camera.eye, points[v]));
        let n = normals.get(v).copied().unwrap_or([0.0, 0.0, 1.0]);
        let wp = unit_pts[v];
        surface_pts.push(SurfacePoint {
            uv,
            world_pos: [wp[0] as f32, wp[1] as f32, wp[2] as f32],
            normal: [n[0] as f32, n[1] as f32, n[2] as f32],
            view_dir: [view_dir[0] as f32, view_dir[1] as f32, view_dir[2] as f32],
            base_color,
            roughness,
            metallic,
            curvature: curvatures.get(v).copied().unwrap_or(0.0),
        });
    }

    let use_gpu = gpu.filter(|_| surface_pts.len() >= SURFACE_GPU_MIN_POINTS);
    for batch in batches {
        let out = use_gpu
            .and_then(|g| eval_surface_batch_gpu(g, &batch.program, &batch.uniforms, &surface_pts))
            .unwrap_or_else(|| {
                batch
                    .program
                    .eval_surface_slice(&surface_pts, &batch.uniforms)
            });
        for (pt, rgba) in surface_pts.iter_mut().zip(out) {
            pt.base_color = rgba;
        }
    }

    let sanitize = |c: f32| if c.is_finite() { c.max(0.0) } else { 0.0 };
    Some(
        surface_pts
            .into_iter()
            .map(|pt| {
                [
                    sanitize(pt.base_color[0]),
                    sanitize(pt.base_color[1]),
                    sanitize(pt.base_color[2]),
                ]
            })
            .collect(),
    )
}
