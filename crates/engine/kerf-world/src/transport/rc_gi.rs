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

            // Level 1: 32 directions per mid probe, each splitting into 4 level-2 rays over [t1, t2].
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
                            let (r_seg, hit) =
                                trace_gi_segment(&trace_ctx, orig, d, (t1, t2), false);
                            let (r_far, v_far) = if hit {
                                ([0.0; 3], 0.0)
                            } else {
                                sample_coarse_dir(&l2_data, &stencil2, ca, || {
                                    eval_sky_env(d, &scene.light_env)
                                })
                            };
                            for c in 0..3 {
                                r_acc[c] += 0.25 * (r_seg[c] + if hit { 0.0 } else { r_far[c] });
                            }
                            v_acc += 0.25 * if hit { 0.0 } else { v_far };
                        }
                        rad[a] = r_acc;
                        vis[a] = v_acc;
                    }
                    (rad, vis)
                })
                .collect();

            // Level 0: store all 32 merged directions per active normal-sided probe (each traced
            // over [0.02 * cell0, t1] and merged with trilinear level-1 radiance!).
            let l0_rows: Vec<(ProbeKey, Vec<[f32; 3]>)> = list0
                .par_iter()
                .map(|&k| {
                    let orig = probe_center(k, cell0);
                    let stencil1 = trilinear_probe_stencil(orig, 2.0 * cell0, 6, &keys1);
                    let mut rad = vec![[0.0f32; 3]; dirs1.len()];
                    let t_min = (0.02 * cell0).max(1e-4);
                    for (ca, &d) in dirs1.iter().enumerate() {
                        let (r_seg, hit) =
                            trace_gi_segment(&trace_ctx, orig, d, (t_min, t1), false);
                        if hit {
                            rad[ca] = r_seg;
                        } else {
                            let (r_far, _) = sample_coarse_dir(&l1_data, &stencil1, ca, || {
                                eval_sky_env(d, &scene.light_env)
                            });
                            rad[ca] = r_far;
                        }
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
}

impl GiIrradianceLookup for SplitRadianceCascades3D {
    fn lookup_irradiance(&self, p: [f64; 3], n: [f64; 3], env: &DirectLightEnv) -> [f32; 3] {
        self.sample_irradiance(p, n, env)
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
                        let e = integrate_cosine_hemisphere(rad_bins, dirs, n);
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

fn trilinear_probe_stencil(
    p: [f64; 3],
    cell: f64,
    side: u8,
    keys: &HashMap<ProbeKey, usize>,
) -> [(Option<usize>, f32); 8] {
    let fx = p[0] / cell - 0.5;
    let fy = p[1] / cell - 0.5;
    let fz = p[2] / cell - 0.5;
    let bx = fx.floor() as i32;
    let by = fy.floor() as i32;
    let bz = fz.floor() as i32;
    let tx = (fx - f64::from(bx)).clamp(0.0, 1.0) as f32;
    let ty = (fy - f64::from(by)).clamp(0.0, 1.0) as f32;
    let tz = (fz - f64::from(bz)).clamp(0.0, 1.0) as f32;
    let mut out = [(None, 0.0f32); 8];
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
                out[slot] = (keys.get(&k).copied(), wx * wy * wz);
                slot += 1;
            }
        }
    }
    out
}

fn sample_coarse_dir<F: FnOnce() -> [f32; 3]>(
    coarse: &[(Vec<[f32; 3]>, Vec<f32>)],
    stencil: &[(Option<usize>, f32); 8],
    dir_idx: usize,
    fallback: F,
) -> ([f32; 3], f32) {
    let mut r = [0.0f32; 3];
    let mut v = 0.0f32;
    let mut w_sum = 0.0f32;
    for &(idx_opt, w) in stencil {
        if let Some(idx) = idx_opt
            && w > 1e-6
        {
            let cr = coarse[idx].0[dir_idx];
            r[0] += w * cr[0];
            r[1] += w * cr[1];
            r[2] += w * cr[2];
            v += w * coarse[idx].1[dir_idx];
            w_sum += w;
        }
    }
    if w_sum > 1e-6 {
        let inv = 1.0 / w_sum;
        ([r[0] * inv, r[1] * inv, r[2] * inv], v * inv)
    } else {
        (fallback(), 1.0)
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
