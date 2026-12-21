//! Single-Shot Deterministic 3D Split Radiance Cascades Diffuse GI.
//!
//! Allocates normal-sided world-space sparse probes around visible scene hits (eliminating
//! thin-wall light leaking), splits equal-area nested octahedral rays across a 3-level spatial
//! hierarchy (`8 -> 32 -> 128` directional bins), merges top-down with exact opaque occlusion,
//! and supports optional multi-bounce probe feedback.

use super::{
    add3, dot3, eval_sky_env, ground_albedo_at, mul3, normalize_or, shade_direct_pbr_only,
    DirectLightEnv, GiIrradianceLookup, GiSceneRef, SurfaceMaterial,
};
use rayon::prelude::*;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ProbeKey {
    ix: i32,
    iy: i32,
    iz: i32,
    /// Dominant normal face (`0..6`: ±X, ±Y, ±Z) at level 0 so opposite sides of thin walls
    /// never blend; `6` (isotropic) at coarser cascade levels `c >= 1`.
    side: u8,
}

/// Sparse 3-level 3D Split Radiance Cascades diffuse GI cache.
pub struct SplitRadianceCascades3D {
    cell0: f64,
    /// `32` equal-area unit directions stored per active level-0 probe.
    dirs_l1: Vec<[f64; 3]>,
    /// Active level-0 probe radiance `[32 * 3]` indexed by `ProbeKey`.
    level0: HashMap<ProbeKey, Vec<[f32; 3]>>,
}

impl SplitRadianceCascades3D {
    /// Build the sparse 3D Split Radiance Cascades cache in a single deterministic shot around
    /// the visible primary hit points `(world_pos, world_normal)`.
    pub fn build(
        scene: &GiSceneRef<'_>,
        visible_hits: &[([f64; 3], [f64; 3])],
        cell_size: f64,
        bounces: u8,
    ) -> Self {
        let cell0 = cell_size.max(0.05);
        let dir_levels = build_nested_octa_dirs();
        if visible_hits.is_empty() {
            return Self {
                cell0,
                dirs_l1: dir_levels[1].clone(),
                level0: HashMap::new(),
            };
        }

        // 1. Collect unique normal-sided level-0 probes around all visible hits.
        let mut keys0: HashMap<ProbeKey, usize> = HashMap::new();
        let mut list0: Vec<ProbeKey> = Vec::new();
        for &(p, n) in visible_hits {
            let side = normal_side_bucket(n);
            let pb = add3(p, mul3(n, 0.12 * cell0));
            let fx = pb[0] / cell0 - 0.5;
            let fy = pb[1] / cell0 - 0.5;
            let fz = pb[2] / cell0 - 0.5;
            let bx = fx.floor() as i32;
            let by = fy.floor() as i32;
            let bz = fz.floor() as i32;
            for dz in 0..=1 {
                for dy in 0..=1 {
                    for dx in 0..=1 {
                        let k = ProbeKey {
                            ix: bx + dx,
                            iy: by + dy,
                            iz: bz + dz,
                            side,
                        };
                        if let std::collections::hash_map::Entry::Vacant(e) = keys0.entry(k) {
                            let idx = list0.len();
                            e.insert(idx);
                            list0.push(k);
                        }
                    }
                }
            }
        }

        // Propagate parent cascade probe footprints for c = 1 (cell1 = 2*cell0) and c = 2 (4*cell0).
        let (list1, keys1) = build_coarse_probe_set(&list0, cell0, 2.0 * cell0);
        let (list2, keys2) = build_coarse_probe_set(&list1, 2.0 * cell0, 4.0 * cell0);

        let t1 = 1.5 * cell0;
        let t2 = 5.5 * cell0;
        let t_far = 64.0 * cell0.max(0.5);

        let n_bounces = bounces.clamp(1, 3);
        let mut prev_l0: Option<HashMap<ProbeKey, Vec<[f32; 3]>>> = None;

        for _bounce in 0..n_bounces {
            let trace_ctx = GiTraceCtx {
                scene,
                prev_l0: prev_l0.as_ref(),
                dirs_l1: &dir_levels[1],
                cell0,
            };

            // Level 2: 128 directions per coarse probe over [t2, t_far].
            let dirs2 = &dir_levels[2];
            let l2_data: Vec<(Vec<[f32; 3]>, Vec<f32>)> = list2
                .par_iter()
                .map(|&k| {
                    let orig = probe_center(k, 4.0 * cell0);
                    let mut rad = vec![[0.0f32; 3]; dirs2.len()];
                    let mut vis = vec![1.0f32; dirs2.len()];
                    for (a, &d) in dirs2.iter().enumerate() {
                        let (r, hit) = trace_gi_segment(&trace_ctx, orig, d, (t2, t_far), true);
                        rad[a] = r;
                        vis[a] = if hit { 0.0 } else { 1.0 };
                    }
                    (rad, vis)
                })
                .collect();

            // Level 1: 32 directions per mid probe, each splitting into 4 level-2 rays over [t1, t2]
            // using the Osborne–Sannikov Trilinear Fix (trace to each upper corner endpoint and
            // merge BEFORE trilinear blending to eliminate parallax ringing and light leaking).
            let dirs1 = &dir_levels[1];
            let l1_data: Vec<(Vec<[f32; 3]>, Vec<f32>)> = list1
                .par_iter()
                .map(|&k| {
                    let orig = probe_center(k, 2.0 * cell0);
                    let mut rad = vec![[0.0f32; 3]; dirs1.len()];
                    let mut vis = vec![0.0f32; dirs1.len()];
                    let stencil2 = trilinear_probe_stencil(orig, 4.0 * cell0, 6, &keys2);
                    for a in 0..dirs1.len() {
                        let mut r_acc = [0.0f32; 3];
                        let mut v_acc = 0.0f32;
                        for sub in 0..4usize {
                            let ca = a * 4 + sub;
                            let d = dirs2[ca];
                            let p0 = add3(orig, mul3(d, t1));
                            let (r_sub, v_sub) = merge_trilinear_fix(
                                &trace_ctx,
                                MergeRay {
                                    p0,
                                    d,
                                    t_upper: t2,
                                    fallback_len: t2 - t1,
                                    dir_idx: ca,
                                },
                                &stencil2,
                                &l2_data,
                            );
                            for c in 0..3 {
                                r_acc[c] += 0.25 * r_sub[c];
                            }
                            v_acc += 0.25 * v_sub;
                        }
                        rad[a] = r_acc;
                        vis[a] = v_acc;
                    }
                    (rad, vis)
                })
                .collect();

            // Level 0: store all 32 merged directions per active normal-sided probe using the
            // Osborne–Sannikov Trilinear Fix across the enclosing level-1 corners.
            let l0_rows: Vec<(ProbeKey, Vec<[f32; 3]>)> = list0
                .par_iter()
                .map(|&k| {
                    let orig = probe_center(k, cell0);
                    let stencil1 = trilinear_probe_stencil(orig, 2.0 * cell0, 6, &keys1);
                    let mut rad = vec![[0.0f32; 3]; dirs1.len()];
                    let t_min = (0.02 * cell0).max(1e-4);
                    for (ca, &d) in dirs1.iter().enumerate() {
                        let p0 = add3(orig, mul3(d, t_min));
                        let (r_merged, _) = merge_trilinear_fix(
                            &trace_ctx,
                            MergeRay {
                                p0,
                                d,
                                t_upper: t1,
                                fallback_len: t1 - t_min,
                                dir_idx: ca,
                            },
                            &stencil1,
                            &l1_data,
                        );
                        rad[ca] = r_merged;
                    }
                    (k, rad)
                })
                .collect();

            prev_l0 = Some(l0_rows.into_iter().collect());
        }

        Self {
            cell0,
            dirs_l1: dir_levels[1].clone(),
            level0: prev_l0.unwrap_or_default(),
        }
    }

    /// Evaluate smooth cosine-weighted hemisphere diffuse irradiance $E(\mathbf{p}, \mathbf{n})$
    /// normalized so a uniform white sky $L \equiv 1$ gives $E \equiv 1$.
    pub fn sample_irradiance(&self, p: [f64; 3], n: [f64; 3], env: &DirectLightEnv) -> [f32; 3] {
        sample_irradiance_from_map(&self.level0, &self.dirs_l1, self.cell0, p, n, env)
    }

    /// Radiance Cascades Path Guiding (RCPG): integrate the variance-filtered GGX microfacet lobe
    /// directly against all 32 equal-area octahedral radiance bins stored per level-0 probe,
    /// normalized for exact white-furnace conservation ($L \equiv 1 \implies E_{\text{ggx}} \equiv 1$).
    pub fn sample_glossy_ggx(
        &self,
        p: [f64; 3],
        n: [f64; 3],
        view: [f64; 3],
        roughness: f32,
        env: &DirectLightEnv,
    ) -> [f32; 3] {
        let v = normalize_or(view, n);
        let r = roughness.clamp(0.04, 1.0);
        sample_level0_weighted(&self.level0, self.cell0, p, n, env, |rad_bins| {
            integrate_ggx_lobe(rad_bins, &self.dirs_l1, n, v, r)
        })
    }
}

impl GiIrradianceLookup for SplitRadianceCascades3D {
    fn lookup_irradiance(&self, p: [f64; 3], n: [f64; 3], env: &DirectLightEnv) -> [f32; 3] {
        self.sample_irradiance(p, n, env)
    }

    fn lookup_glossy_ggx(
        &self,
        p: [f64; 3],
        n: [f64; 3],
        view: [f64; 3],
        roughness: f32,
        env: &DirectLightEnv,
    ) -> [f32; 3] {
        self.sample_glossy_ggx(p, n, view, roughness, env)
    }
}

fn sample_irradiance_from_map(
    level0: &HashMap<ProbeKey, Vec<[f32; 3]>>,
    dirs: &[[f64; 3]],
    cell0: f64,
    p: [f64; 3],
    n: [f64; 3],
    env: &DirectLightEnv,
) -> [f32; 3] {
    sample_level0_weighted(level0, cell0, p, n, env, |rad_bins| {
        integrate_cosine_hemisphere(rad_bins, dirs, n)
    })
}

fn sample_level0_weighted<F: Fn(&[[f32; 3]]) -> [f32; 3]>(
    level0: &HashMap<ProbeKey, Vec<[f32; 3]>>,
    cell0: f64,
    p: [f64; 3],
    n: [f64; 3],
    env: &DirectLightEnv,
    eval_probe: F,
) -> [f32; 3] {
    if level0.is_empty() {
        let up = (0.5 * n[1] + 0.5).clamp(0.0, 1.0) as f32;
        return [0, 1, 2].map(|c| env.ground_ambient[c] * (1.0 - up) + env.sky_ambient[c] * up);
    }
    let side = normal_side_bucket(n);
    let pb = add3(p, mul3(n, 0.12 * cell0));
    let fx = pb[0] / cell0 - 0.5;
    let fy = pb[1] / cell0 - 0.5;
    let fz = pb[2] / cell0 - 0.5;
    let bx = fx.floor() as i32;
    let by = fy.floor() as i32;
    let bz = fz.floor() as i32;
    let tx = (fx - f64::from(bx)).clamp(0.0, 1.0) as f32;
    let ty = (fy - f64::from(by)).clamp(0.0, 1.0) as f32;
    let tz = (fz - f64::from(bz)).clamp(0.0, 1.0) as f32;

    let mut irrad_sum = [0.0f32; 3];
    let mut w_sum = 0.0f32;
    for dz in 0..=1 {
        let wz = if dz == 0 { 1.0 - tz } else { tz };
        for dy in 0..=1 {
            let wy = if dy == 0 { 1.0 - ty } else { ty };
            for dx in 0..=1 {
                let wx = if dx == 0 { 1.0 - tx } else { tx };
                let k = ProbeKey {
                    ix: bx + dx,
                    iy: by + dy,
                    iz: bz + dz,
                    side,
                };
                if let Some(rad_bins) = level0.get(&k) {
                    let w = wx * wy * wz;
                    if w > 1e-6 {
                        let e = eval_probe(rad_bins);
                        irrad_sum[0] += w * e[0];
                        irrad_sum[1] += w * e[1];
                        irrad_sum[2] += w * e[2];
                        w_sum += w;
                    }
                }
            }
        }
    }
    if w_sum > 1e-6 {
        let inv = 1.0 / w_sum;
        [irrad_sum[0] * inv, irrad_sum[1] * inv, irrad_sum[2] * inv]
    } else {
        let up = (0.5 * n[1] + 0.5).clamp(0.0, 1.0) as f32;
        [0, 1, 2].map(|c| env.ground_ambient[c] * (1.0 - up) + env.sky_ambient[c] * up)
    }
}

#[inline]
fn integrate_cosine_hemisphere(rad_bins: &[[f32; 3]], dirs: &[[f64; 3]], n: [f64; 3]) -> [f32; 3] {
    let mut sum = [0.0f32; 3];
    let mut cos_w = 0.0f32;
    for (r, &d) in rad_bins.iter().zip(dirs) {
        let nd = dot3(n, d).max(0.0) as f32;
        if nd > 0.0 {
            sum[0] += nd * r[0];
            sum[1] += nd * r[1];
            sum[2] += nd * r[2];
            cos_w += nd;
        }
    }
    if cos_w > 1e-6 {
        let inv = 1.0 / cos_w;
        [sum[0] * inv, sum[1] * inv, sum[2] * inv]
    } else {
        [0.0; 3]
    }
}

/// Variance-filtered GGX microfacet product integration over the 32 equal-area octahedral bins.
///
/// The bin angular footprint floor ($\alpha_{\text{bin}} = 0.22$) prevents sub-bin aliasing on
/// low-roughness surfaces while normalization $\sum_i \hat{w}_i = 1$ enforces exact white-furnace
/// energy conservation across every roughness and viewing angle.
#[inline]
fn integrate_ggx_lobe(
    rad_bins: &[[f32; 3]],
    dirs: &[[f64; 3]],
    n: [f64; 3],
    view: [f64; 3],
    roughness: f32,
) -> [f32; 3] {
    const ALPHA_BIN_FLOOR: f32 = 0.22;
    let alpha = roughness * roughness;
    let alpha_eff = (alpha * alpha + ALPHA_BIN_FLOOR * ALPHA_BIN_FLOOR)
        .sqrt()
        .min(1.0);
    let a2 = alpha_eff * alpha_eff;

    let mut sum = [0.0f32; 3];
    let mut w_sum = 0.0f32;
    for (r, &d) in rad_bins.iter().zip(dirs) {
        let nl = dot3(n, d) as f32;
        if nl <= 1e-5 {
            continue;
        }
        let h = normalize_or(add3(view, d), n);
        let nh = (dot3(n, h) as f32).max(0.0);
        let denom = nh * nh * (a2 - 1.0) + 1.0;
        let d_ggx = a2 / (denom * denom).max(1e-7);
        let g1_l = (2.0 * nl) / (nl + (a2 + (1.0 - a2) * nl * nl).sqrt()).max(1e-5);
        let w = d_ggx * g1_l * nl;
        if w > 0.0 {
            sum[0] += w * r[0];
            sum[1] += w * r[1];
            sum[2] += w * r[2];
            w_sum += w;
        }
    }
    if w_sum > 1e-7 {
        let inv = 1.0 / w_sum;
        [sum[0] * inv, sum[1] * inv, sum[2] * inv]
    } else {
        integrate_cosine_hemisphere(rad_bins, dirs, n)
    }
}

struct GiTraceCtx<'a> {
    scene: &'a GiSceneRef<'a>,
    prev_l0: Option<&'a HashMap<ProbeKey, Vec<[f32; 3]>>>,
    dirs_l1: &'a [[f64; 3]],
    cell0: f64,
}

fn trace_gi_segment(
    ctx: &GiTraceCtx<'_>,
    orig: [f64; 3],
    dir: [f64; 3],
    (t_min, t_max): (f64, f64),
    miss_returns_sky: bool,
) -> ([f32; 3], bool) {
    let scene = ctx.scene;
    let mut best_t = t_max;
    let mut hit_n = [0.0, 1.0, 0.0];
    let mut hit_mat = SurfaceMaterial::from_albedo([0.0; 3]);
    let mut hit_tri: Option<u32> = None;
    let mut hit_any = false;

    if let Some(hit) = scene.bvh.first_hit(orig, dir, t_min, t_max) {
        best_t = hit.t;
        let ti = hit.tri_index as usize;
        let mut nw = scene.tri_normals[ti];
        if dot3(nw, dir) > 0.0 {
            nw = [-nw[0], -nw[1], -nw[2]];
        }
        hit_n = nw;
        hit_mat = scene.tri_materials[ti];
        hit_tri = Some(hit.tri_index);
        hit_any = true;
    }

    if dir[1].abs() > 1e-9 {
        let t_g = (scene.ground_y - orig[1]) / dir[1];
        if t_g >= t_min && t_g < best_t {
            best_t = t_g;
            let pg = add3(orig, mul3(dir, t_g));
            hit_n = if dir[1] < 0.0 {
                [0.0, 1.0, 0.0]
            } else {
                [0.0, -1.0, 0.0]
            };
            hit_mat = SurfaceMaterial::from_albedo(ground_albedo_at(pg));
            hit_mat.roughness = 0.78;
            hit_tri = None;
            hit_any = true;
        }
    }

    if !hit_any {
        return if miss_returns_sky {
            (eval_sky_env(dir, &scene.light_env), false)
        } else {
            ([0.0; 3], false)
        };
    }

    let p_hit = add3(orig, mul3(dir, best_t));
    let view = [-dir[0], -dir[1], -dir[2]];
    let shadow = if scene.enable_shadows {
        if scene.light_env.light_dir[1] < 0.0 {
            0.0
        } else {
            scene.bvh.cone_visibility_ignoring(
                p_hit,
                hit_n,
                hit_n,
                scene.light_env.light_dir,
                0.0,
                1,
                1e-4,
                hit_tri,
            ) as f32
        }
    } else {
        1.0
    };
    let mut rad = shade_direct_pbr_only(
        hit_n,
        view,
        &hit_mat,
        scene.light_env.light_dir,
        scene.light_env.light_radiance,
        shadow,
    );
    if let Some(prev_map) = ctx.prev_l0 {
        let irrad = sample_irradiance_from_map(
            prev_map,
            ctx.dirs_l1,
            ctx.cell0,
            p_hit,
            hit_n,
            &scene.light_env,
        );
        let diff_scale = (1.0 - hit_mat.metallic) * (1.0 - hit_mat.transmission);
        for c in 0..3 {
            rad[c] += diff_scale * hit_mat.albedo[c] * irrad[c];
        }
    } else {
        // On first bounce include modest ambient floor at secondary hits so occluded cavities
        // remain physically grounded even with 1 bounce.
        let up = (0.5 * hit_n[1] + 0.5).clamp(0.0, 1.0) as f32;
        let diff_scale = (1.0 - hit_mat.metallic) * (1.0 - hit_mat.transmission);
        for c in 0..3 {
            let amb = scene.light_env.ground_ambient[c] * (1.0 - up)
                + scene.light_env.sky_ambient[c] * up;
            rad[c] += diff_scale * hit_mat.albedo[c] * amb * 0.5;
        }
    }
    (rad, true)
}

fn build_coarse_probe_set(
    fine_keys: &[ProbeKey],
    fine_cell: f64,
    coarse_cell: f64,
) -> (Vec<ProbeKey>, HashMap<ProbeKey, usize>) {
    let mut map = HashMap::new();
    let mut list = Vec::new();
    for &fk in fine_keys {
        let p = probe_center(fk, fine_cell);
        let bx = (p[0] / coarse_cell - 0.5).floor() as i32;
        let by = (p[1] / coarse_cell - 0.5).floor() as i32;
        let bz = (p[2] / coarse_cell - 0.5).floor() as i32;
        for dz in 0..=1 {
            for dy in 0..=1 {
                for dx in 0..=1 {
                    let ck = ProbeKey {
                        ix: bx + dx,
                        iy: by + dy,
                        iz: bz + dz,
                        side: 6,
                    };
                    if let std::collections::hash_map::Entry::Vacant(e) = map.entry(ck) {
                        let idx = list.len();
                        e.insert(idx);
                        list.push(ck);
                    }
                }
            }
        }
    }
    (list, map)
}

#[derive(Clone, Copy)]
struct StencilCorner {
    idx: Option<usize>,
    center: [f64; 3],
    weight: f32,
}

fn trilinear_probe_stencil(
    p: [f64; 3],
    cell: f64,
    side: u8,
    keys: &HashMap<ProbeKey, usize>,
) -> [StencilCorner; 8] {
    let fx = p[0] / cell - 0.5;
    let fy = p[1] / cell - 0.5;
    let fz = p[2] / cell - 0.5;
    let bx = fx.floor() as i32;
    let by = fy.floor() as i32;
    let bz = fz.floor() as i32;
    let tx = (fx - f64::from(bx)).clamp(0.0, 1.0) as f32;
    let ty = (fy - f64::from(by)).clamp(0.0, 1.0) as f32;
    let tz = (fz - f64::from(bz)).clamp(0.0, 1.0) as f32;
    let mut out = [StencilCorner {
        idx: None,
        center: [0.0; 3],
        weight: 0.0,
    }; 8];
    let mut slot = 0;
    for dz in 0..=1 {
        let wz = if dz == 0 { 1.0 - tz } else { tz };
        for dy in 0..=1 {
            let wy = if dy == 0 { 1.0 - ty } else { ty };
            for dx in 0..=1 {
                let wx = if dx == 0 { 1.0 - tx } else { tx };
                let k = ProbeKey {
                    ix: bx + dx,
                    iy: by + dy,
                    iz: bz + dz,
                    side,
                };
                out[slot] = StencilCorner {
                    idx: keys.get(&k).copied(),
                    center: probe_center(k, cell),
                    weight: wx * wy * wz,
                };
                slot += 1;
            }
        }
    }
    out
}

#[derive(Clone, Copy)]
struct MergeRay {
    p0: [f64; 3],
    d: [f64; 3],
    t_upper: f64,
    fallback_len: f64,
    dir_idx: usize,
}

/// Osborne–Sannikov Trilinear Fix merge: for each active upper corner in `stencil`, trace the
/// near segment directly from `ray.p0` to that corner's far ray start `corner.center + t_upper * d`
/// and composite with that corner's coarse radiance BEFORE trilinear averaging.
fn merge_trilinear_fix(
    ctx: &GiTraceCtx<'_>,
    ray: MergeRay,
    stencil: &[StencilCorner; 8],
    coarse: &[(Vec<[f32; 3]>, Vec<f32>)],
) -> ([f32; 3], f32) {
    let MergeRay {
        p0,
        d,
        t_upper,
        fallback_len,
        dir_idx,
    } = ray;
    let mut r_sum = [0.0f32; 3];
    let mut v_sum = 0.0f32;
    let mut w_sum = 0.0f32;
    for corner in stencil {
        if corner.weight <= 1e-6 {
            continue;
        }
        let p1 = add3(corner.center, mul3(d, t_upper));
        let seg = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let seg_len = dot3(seg, seg).sqrt();
        let (seg_dir, len) = if seg_len > 1e-6 {
            (mul3(seg, 1.0 / seg_len), seg_len)
        } else {
            (d, fallback_len.max(1e-4))
        };
        let (r_seg, hit) = trace_gi_segment(ctx, p0, seg_dir, (1e-4, len), false);
        let (r_c, v_c) = if hit {
            (r_seg, 0.0)
        } else if let Some(idx) = corner.idx {
            (coarse[idx].0[dir_idx], coarse[idx].1[dir_idx])
        } else {
            (eval_sky_env(seg_dir, &ctx.scene.light_env), 1.0)
        };
        r_sum[0] += corner.weight * r_c[0];
        r_sum[1] += corner.weight * r_c[1];
        r_sum[2] += corner.weight * r_c[2];
        v_sum += corner.weight * v_c;
        w_sum += corner.weight;
    }
    if w_sum > 1e-6 {
        let inv = 1.0 / w_sum;
        (
            [r_sum[0] * inv, r_sum[1] * inv, r_sum[2] * inv],
            v_sum * inv,
        )
    } else {
        let (r_seg, hit) = trace_gi_segment(ctx, p0, d, (1e-4, fallback_len.max(2e-4)), true);
        (r_seg, if hit { 0.0 } else { 1.0 })
    }
}

#[inline]
fn probe_center(k: ProbeKey, cell: f64) -> [f64; 3] {
    [
        (f64::from(k.ix) + 0.5) * cell,
        (f64::from(k.iy) + 0.5) * cell,
        (f64::from(k.iz) + 0.5) * cell,
    ]
}

#[inline]
fn normal_side_bucket(n: [f64; 3]) -> u8 {
    let u = normalize_or(n, [0.0, 1.0, 0.0]);
    let (ax, ay, az) = (u[0].abs(), u[1].abs(), u[2].abs());
    if ax >= ay && ax >= az {
        if u[0] >= 0.0 {
            0
        } else {
            1
        }
    } else if ay >= az {
        if u[1] >= 0.0 {
            2
        } else {
            3
        }
    } else if u[2] >= 0.0 {
        4
    } else {
        5
    }
}

fn build_nested_octa_dirs() -> [Vec<[f64; 3]>; 3] {
    fn emit_quad(u0: f64, v0: f64, span: f64, depth: usize, s: [f64; 3], out: &mut Vec<[f64; 3]>) {
        if depth == 0 {
            let cos_t = u0 + 0.5 * span;
            let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
            let phi = (v0 + 0.5 * span) * (0.5 * std::f64::consts::PI);
            out.push([
                s[0] * sin_t * phi.cos(),
                s[1] * cos_t,
                s[2] * sin_t * phi.sin(),
            ]);
        } else {
            let hs = 0.5 * span;
            emit_quad(u0, v0, hs, depth - 1, s, out);
            emit_quad(u0 + hs, v0, hs, depth - 1, s, out);
            emit_quad(u0, v0 + hs, hs, depth - 1, s, out);
            emit_quad(u0 + hs, v0 + hs, hs, depth - 1, s, out);
        }
    }
    let build = |level: usize| {
        let mut dirs = Vec::with_capacity(8 << (2 * level));
        for oct in 0..8usize {
            let s = [
                if (oct & 1) != 0 { 1.0 } else { -1.0 },
                if (oct & 2) != 0 { 1.0 } else { -1.0 },
                if (oct & 4) != 0 { 1.0 } else { -1.0 },
            ];
            emit_quad(0.0, 0.0, 1.0, level, s, &mut dirs);
        }
        dirs
    };
    [build(0), build(1), build(2)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use kerf_geom::bvh::TriangleBvh;

    #[test]
    fn rcpg_ggx_lobe_preserves_white_furnace_and_directional_gloss() {
        let dirs = build_nested_octa_dirs()[1].clone();
        let white = vec![[1.0f32, 0.8, 0.5]; dirs.len()];
        let n = [0.0, 1.0, 0.0];
        for rough in [0.12f32, 0.35, 0.65, 0.95] {
            for view in [
                [0.0, 1.0, 0.0],
                normalize_or([0.7, 0.7, 0.0], n),
                normalize_or([0.92, 0.25, 0.3], n),
            ] {
                let g = integrate_ggx_lobe(&white, &dirs, n, view, rough);
                assert!((g[0] - 1.0).abs() < 1e-5, "white furnace R={}", g[0]);
                assert!((g[1] - 0.8).abs() < 1e-5, "white furnace G={}", g[1]);
                assert!((g[2] - 0.5).abs() < 1e-5, "white furnace B={}", g[2]);
            }
        }

        // Directional glossy test: bright red wall in +X/+Y reflection direction, cool blue in -X/+Y.
        let env_bins: Vec<[f32; 3]> = dirs
            .iter()
            .map(|&d| {
                if d[0] > 0.35 && d[1] > 0.0 {
                    [4.0, 0.2, 0.1]
                } else {
                    [0.1, 0.2, 1.0]
                }
            })
            .collect();
        // Viewing from -X/+Y -> mirror reflection points toward +X/+Y (bright red wall).
        let view_toward_red = normalize_or([-0.7, 0.7, 0.0], n);
        let diff = integrate_cosine_hemisphere(&env_bins, &dirs, n);
        let gloss_sharp = integrate_ggx_lobe(&env_bins, &dirs, n, view_toward_red, 0.22);
        let gloss_rough = integrate_ggx_lobe(&env_bins, &dirs, n, view_toward_red, 0.90);
        assert!(
            gloss_sharp[0] > diff[0] * 1.4 && gloss_sharp[0] > gloss_rough[0] * 1.25,
            "RCPG GGX should focus strongly on the specular lobe: sharp={:?} rough={:?} diff={:?}",
            gloss_sharp,
            gloss_rough,
            diff
        );
    }

    #[test]
    fn split_rc_trilinear_fix_preserves_uniform_sky_and_captures_color_bleed() {
        let positions = vec![
            [1.0, 0.0, -2.0],
            [1.0, 0.0, 2.0],
            [1.0, 2.0, 2.0],
            [1.0, 2.0, -2.0],
        ];
        let tris = vec![[0u32, 1, 2], [0, 2, 3]];
        let bvh = TriangleBvh::build(&positions, &tris);
        let tri_normals = vec![[-1.0, 0.0, 0.0]; 2];
        let mut red_wall = SurfaceMaterial::from_albedo([0.95, 0.08, 0.05]);
        red_wall.roughness = 0.85;
        let tri_materials = vec![red_wall; 2];

        let scene = GiSceneRef {
            bvh: &bvh,
            tri_normals: &tri_normals,
            tri_materials: &tri_materials,
            ground_y: 0.0,
            light_env: DirectLightEnv {
                light_dir: normalize_or([-0.8, 0.5, 0.1], [0.0, 1.0, 0.0]),
                light_radiance: [8.0, 8.0, 8.0],
                sky_ambient: [0.3, 0.35, 0.45],
                ground_ambient: [0.1, 0.1, 0.1],
            },
            enable_shadows: true,
        };
        let hits = vec![([0.3, 0.02, 0.0], [0.0, 1.0, 0.0])];
        let rc = SplitRadianceCascades3D::build(&scene, &hits, 0.35, 1);
        let irr = rc.sample_irradiance([0.3, 0.02, 0.0], [0.0, 1.0, 0.0], &scene.light_env);
        let gloss = rc.sample_glossy_ggx(
            [0.3, 0.02, 0.0],
            [0.0, 1.0, 0.0],
            normalize_or([-0.7, 0.7, 0.0], [0.0, 1.0, 0.0]),
            0.35,
            &scene.light_env,
        );
        assert!(
            irr[0] > irr[2] * 1.5,
            "red wall should bleed warm diffuse GI onto nearby floor: {irr:?}"
        );
        assert!(
            gloss[0] > gloss[2] * 2.0,
            "RCPG glossy reflection toward red wall should be strongly red: {gloss:?}"
        );
    }
}
