//! Single-Shot Deterministic 3D Split Radiance Cascades Diffuse GI with GEODE Infinite-Bounce DSA.
//!
//! Allocates normal-sided world-space sparse probes around visible scene hits (eliminating
//! thin-wall light leaking), splits equal-area nested octahedral rays across a 3-level spatial
//! hierarchy (`8 -> 32 -> 128` directional bins), merges top-down with exact opaque occlusion,
//! and solves the infinite-bounce surface radiosity equilibrium via `ScalarSpdPreconditioner`
//! (automatically accelerated by `GEODE 0006` when installed).

use super::{
    add3, dot3, ground_albedo_at, mul3, normalize_or, DirectLightEnv, GiIrradianceLookup,
    GiSceneRef, SurfaceMaterial,
};
use gauge_geom::bvh::TriangleBvh;
use gauge_sim::accel::{
    solve_spd_scalar_pcg, PhysicsAccelerator, PhysicsCouplingKind, ScalarSpdPreconditioner,
    SparseSpdScalarSystem,
};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;

/// How far ahead of the plane through `p` facing `n` a level 0 probe is, in cells. One behind it
/// may be inside what `p` is on, and sees only that; from one ahead, no way to `n`'s side meets a
/// convex thing the plane touches, so that nothing convex darkens itself.
#[inline]
fn ahead_of(key: ProbeKey, cell0: f64, p: [f64; 3], n: [f64; 3]) -> f64 {
    let at = probe_center(key, cell0);
    dot3(n, [at[0] - p[0], at[1] - p[1], at[2] - p[2]]) / cell0
}

/// How far behind the plane of a visible hit a probe is still made, in cells, for the places
/// between hits, where the hit sees it: one behind a surface, under the floor a wall stands on or
/// past the next wall, tells of another room.
const PROBES_BEHIND: f64 = -0.25;

/// `(ix, iy, iz, side)` where `side` is `0..6` (±X, ±Y, ±Z) at level 0 and `6` (isotropic) above.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ProbeKey(i32, i32, i32, u8);

#[derive(Clone, Copy, Default)]
struct ProbeBin {
    rad: [f32; 3],
    vis: f32,
    rho: [f32; 3],
}

impl ProbeBin {
    #[inline]
    fn new(rad: [f32; 3], vis: f32, rho: [f32; 3]) -> Self {
        Self { rad, vis, rho }
    }

    #[inline]
    fn add_scaled(&mut self, other: Self, w: f32) {
        for c in 0..3 {
            self.rad[c] += w * other.rad[c];
            self.rho[c] += w * other.rho[c];
        }
        self.vis += w * other.vis;
    }

    #[inline]
    fn scaled(self, s: f32) -> Self {
        Self::new(
            [0, 1, 2].map(|c| self.rad[c] * s),
            self.vis * s,
            [0, 1, 2].map(|c| self.rho[c] * s),
        )
    }
}

/// Sparse 3-level 3D Split Radiance Cascades diffuse GI cache with optional GEODE infinite-bounce
/// surface radiosity DSA equilibrium over the normal-sided probe graph.
pub struct SplitRadianceCascades3D {
    cell0: f64,
    dirs_l1: Vec<[f64; 3]>,
    level0: HashMap<ProbeKey, Vec<[f32; 3]>>,
    dsa_pcg_iters: usize,
    dsa_accelerator_used: bool,
}

impl SplitRadianceCascades3D {
    /// Build the sparse 3D Split Radiance Cascades cache around visible primary hits `(p, n)`.
    /// When `bounces >= 2`, appends the infinite-bounce surface radiosity DSA tail solved via
    /// `ScalarSpdPreconditioner` (dispatched to `GEODE 0006` when active).
    pub fn build(
        scene: &GiSceneRef<'_>,
        visible_hits: &[([f64; 3], [f64; 3])],
        cell_size: f64,
        bounces: u8,
    ) -> Self {
        Self::build_with_geode_dsa(scene, visible_hits, cell_size, bounces, bounces >= 2, None)
    }

    /// Build 3D Split Radiance Cascades GI with explicit control over the GEODE infinite-bounce
    /// surface radiosity DSA tail and optional accelerator override.
    pub fn build_with_geode_dsa(
        scene: &GiSceneRef<'_>,
        visible_hits: &[([f64; 3], [f64; 3])],
        cell_size: f64,
        bounces: u8,
        infinite_bounce_dsa: bool,
        accel: Option<&Arc<dyn PhysicsAccelerator>>,
    ) -> Self {
        let cell0 = cell_size.max(0.05);
        let dir_levels = build_nested_octa_dirs();
        if visible_hits.is_empty() {
            return Self {
                cell0,
                dirs_l1: dir_levels[1].clone(),
                level0: HashMap::new(),
                dsa_pcg_iters: 0,
                dsa_accelerator_used: false,
            };
        }

        let mut keys0: HashMap<ProbeKey, usize> = HashMap::new();
        let mut list0: Vec<ProbeKey> = Vec::new();
        for &(p, n) in visible_hits {
            let side = normal_side_bucket(n);
            let ((bx, by, bz), _) = trilinear_cell(add3(p, mul3(n, 0.12 * cell0)), cell0);
            for slot in 0..8 {
                let (dx, dy, dz) = cube_offset(slot);
                let k = ProbeKey(bx + dx, by + dy, bz + dz, side);
                if ahead_of(k, cell0, p, n) < PROBES_BEHIND
                    || (!keys0.contains_key(&k) && !sees(scene.bvh, p, n, probe_center(k, cell0)))
                {
                    continue;
                }
                if let std::collections::hash_map::Entry::Vacant(e) = keys0.entry(k) {
                    e.insert(list0.len());
                    list0.push(k);
                }
            }
        }

        let (list1, keys1) = build_coarse_probe_set(&list0, cell0, 2.0 * cell0);
        let (list2, keys2) = build_coarse_probe_set(&list1, 2.0 * cell0, 4.0 * cell0);
        let (t1, t2, t_far) = (1.5 * cell0, 5.5 * cell0, 64.0 * cell0.max(0.5));
        let n_bounces = bounces.clamp(1, 3);
        let mut prev_l0: Option<HashMap<ProbeKey, Vec<[f32; 3]>>> = None;
        let mut last_bins: Vec<Vec<ProbeBin>> = Vec::new();
        let mut prev_irrad: Option<Vec<[f64; 3]>> = None;

        for bounce in 0..n_bounces {
            let ctx = GiTraceCtx {
                scene,
                prev_l0: prev_l0.as_ref(),
                dirs_l1: &dir_levels[1],
                cell0,
                t_far,
            };
            let (dirs1, dirs2) = (&dir_levels[1], &dir_levels[2]);

            let l2_data: Vec<Vec<ProbeBin>> = list2
                .par_iter()
                .map(|&k| {
                    let orig = probe_center(k, 4.0 * cell0);
                    dirs2
                        .iter()
                        .map(|&d| {
                            let (rad, hit, rho) =
                                trace_gi_segment(&ctx, orig, d, (t2, t_far), true);
                            ProbeBin::new(rad, if hit { 0.0 } else { 1.0 }, rho)
                        })
                        .collect()
                })
                .collect();

            let l1_data: Vec<Vec<ProbeBin>> = list1
                .par_iter()
                .map(|&k| {
                    let orig = probe_center(k, 2.0 * cell0);
                    let stencil2 = trilinear_probe_stencil(orig, 4.0 * cell0, 6, &keys2);
                    (0..dirs1.len())
                        .map(|a| {
                            let mut acc = ProbeBin::default();
                            for sub in 0..4usize {
                                let ca = a * 4 + sub;
                                let d = dirs2[ca];
                                let ray = MergeRay(add3(orig, mul3(d, t1)), d, t2, t2 - t1, ca);
                                acc.add_scaled(
                                    merge_trilinear_fix(&ctx, ray, &stencil2, &l2_data),
                                    0.25,
                                );
                            }
                            acc
                        })
                        .collect()
                })
                .collect();

            let t_min = (0.02 * cell0).max(1e-4);
            let l0_bins: Vec<Vec<ProbeBin>> = list0
                .par_iter()
                .map(|&k| {
                    let orig = probe_center(k, cell0);
                    let stencil1 = trilinear_probe_stencil(orig, 2.0 * cell0, 6, &keys1);
                    dirs1
                        .iter()
                        .enumerate()
                        .map(|(ca, &d)| {
                            let ray = MergeRay(add3(orig, mul3(d, t_min)), d, t1, t1 - t_min, ca);
                            merge_trilinear_fix(&ctx, ray, &stencil1, &l1_data)
                        })
                        .collect()
                })
                .collect();

            let map_now: HashMap<ProbeKey, Vec<[f32; 3]>> = list0
                .iter()
                .copied()
                .zip(l0_bins.iter().map(|b| b.iter().map(|x| x.rad).collect()))
                .collect();
            if infinite_bounce_dsa && bounce + 1 == n_bounces {
                if bounce > 0
                    && let Some(prev_map) = prev_l0.as_ref()
                {
                    prev_irrad = Some(
                        list0
                            .iter()
                            .map(|k| {
                                let e = prev_map.get(k).map_or([0.0; 3], |rb| {
                                    integrate_cosine_hemisphere(rb, dirs1, side_bucket_normal(k.3))
                                });
                                [f64::from(e[0]), f64::from(e[1]), f64::from(e[2])]
                            })
                            .collect(),
                    );
                }
                last_bins = l0_bins;
            }
            prev_l0 = Some(map_now);
        }

        let mut level0 = prev_l0.unwrap_or_default();
        let (dsa_pcg_iters, dsa_accelerator_used) = if infinite_bounce_dsa && !last_bins.is_empty()
        {
            let dsa_ctx = DsaProbeCtx {
                scene,
                list0: &list0,
                keys0: &keys0,
                dirs_l1: &dir_levels[1],
                cell0,
                bins: &last_bins,
                prev_irrad: prev_irrad.as_deref(),
            };
            apply_geode_infinite_bounce_dsa(&dsa_ctx, &mut level0, accel)
        } else {
            (0, false)
        };

        Self {
            cell0,
            dirs_l1: dir_levels[1].clone(),
            level0,
            dsa_pcg_iters,
            dsa_accelerator_used,
        }
    }

    #[inline]
    pub fn dsa_pcg_iters(&self) -> usize {
        self.dsa_pcg_iters
    }

    #[inline]
    pub fn dsa_accelerator_used(&self) -> bool {
        self.dsa_accelerator_used
    }

    /// Evaluate smooth cosine-weighted hemisphere diffuse irradiance $E(\mathbf{p}, \mathbf{n})$
    /// normalized so a uniform white sky $L \equiv 1$ gives $E \equiv 1$.
    pub fn sample_irradiance(&self, p: [f64; 3], n: [f64; 3], env: &DirectLightEnv) -> [f32; 3] {
        self.lookup_irradiance(p, n, env.ambient(n))
    }

    /// Radiance Cascades Path Guiding (RCPG): integrate the variance-filtered GGX microfacet lobe
    /// directly against all 32 equal-area octahedral radiance bins stored per level-0 probe.
    pub fn sample_glossy_ggx(
        &self,
        p: [f64; 3],
        n: [f64; 3],
        view: [f64; 3],
        roughness: f32,
        env: &DirectLightEnv,
    ) -> [f32; 3] {
        self.lookup_glossy_ggx(p, n, view, roughness, env.ambient(n))
    }

    /// [`Self::sample_irradiance`] in `scene`, whose own light stands in where no probe is.
    pub fn irradiance_in(&self, scene: &GiSceneRef<'_>, p: [f64; 3], n: [f64; 3]) -> [f32; 3] {
        self.lookup_irradiance(p, n, scene.ambient(n))
    }
}

impl GiIrradianceLookup for SplitRadianceCascades3D {
    fn lookup_irradiance(&self, p: [f64; 3], n: [f64; 3], otherwise: [f32; 3]) -> [f32; 3] {
        sample_irradiance_from_map(&self.level0, &self.dirs_l1, self.cell0, p, n, otherwise)
    }

    fn lookup_glossy_ggx(
        &self,
        p: [f64; 3],
        n: [f64; 3],
        view: [f64; 3],
        roughness: f32,
        otherwise: [f32; 3],
    ) -> [f32; 3] {
        let v = normalize_or(view, n);
        let r = roughness.clamp(0.04, 1.0);
        sample_level0_weighted(&self.level0, self.cell0, p, n, otherwise, |rad_bins| {
            integrate_ggx_lobe(rad_bins, &self.dirs_l1, n, v, r)
        })
    }
}

#[inline]
fn cube_offset(slot: usize) -> (i32, i32, i32) {
    (
        (slot & 1) as i32,
        ((slot >> 1) & 1) as i32,
        ((slot >> 2) & 1) as i32,
    )
}

#[inline]
fn trilinear_cell(p: [f64; 3], cell: f64) -> ((i32, i32, i32), [f32; 3]) {
    let (fx, fy, fz) = (p[0] / cell - 0.5, p[1] / cell - 0.5, p[2] / cell - 0.5);
    let (bx, by, bz) = (fx.floor() as i32, fy.floor() as i32, fz.floor() as i32);
    (
        (bx, by, bz),
        [
            (fx - f64::from(bx)).clamp(0.0, 1.0) as f32,
            (fy - f64::from(by)).clamp(0.0, 1.0) as f32,
            (fz - f64::from(bz)).clamp(0.0, 1.0) as f32,
        ],
    )
}

#[inline]
fn corner_weight(d: (i32, i32, i32), t: [f32; 3]) -> f32 {
    let wx = if d.0 == 0 { 1.0 - t[0] } else { t[0] };
    let wy = if d.1 == 0 { 1.0 - t[1] } else { t[1] };
    let wz = if d.2 == 0 { 1.0 - t[2] } else { t[2] };
    wx * wy * wz
}

fn sample_irradiance_from_map(
    level0: &HashMap<ProbeKey, Vec<[f32; 3]>>,
    dirs: &[[f64; 3]],
    cell0: f64,
    p: [f64; 3],
    n: [f64; 3],
    otherwise: [f32; 3],
) -> [f32; 3] {
    sample_level0_weighted(level0, cell0, p, n, otherwise, |rb| {
        integrate_cosine_hemisphere(rb, dirs, n)
    })
}

fn sample_level0_weighted<F: Fn(&[[f32; 3]]) -> [f32; 3]>(
    level0: &HashMap<ProbeKey, Vec<[f32; 3]>>,
    cell0: f64,
    p: [f64; 3],
    n: [f64; 3],
    otherwise: [f32; 3],
    eval_probe: F,
) -> [f32; 3] {
    if level0.is_empty() {
        return otherwise;
    }
    let side = normal_side_bucket(n);
    let ((bx, by, bz), t) = trilinear_cell(add3(p, mul3(n, 0.12 * cell0)), cell0);
    let (mut irrad_sum, mut w_sum) = ([0.0f32; 3], 0.0f32);
    for slot in 0..8 {
        let d = cube_offset(slot);
        let key = ProbeKey(bx + d.0, by + d.1, bz + d.2, side);
        let w = corner_weight(d, t) * ahead_of(key, cell0, p, n).max(0.0) as f32;
        if w > 1e-6
            && let Some(rad_bins) = level0.get(&key)
        {
            let e = eval_probe(rad_bins);
            for c in 0..3 {
                irrad_sum[c] += w * e[c];
            }
            w_sum += w;
        }
    }
    if w_sum > 1e-6 {
        [0, 1, 2].map(|c| irrad_sum[c] / w_sum)
    } else {
        otherwise
    }
}

#[inline]
fn integrate_cosine_hemisphere(rad_bins: &[[f32; 3]], dirs: &[[f64; 3]], n: [f64; 3]) -> [f32; 3] {
    let (mut sum, mut cos_w) = ([0.0f32; 3], 0.0f32);
    for (r, &d) in rad_bins.iter().zip(dirs) {
        let nd = dot3(n, d).max(0.0) as f32;
        if nd > 0.0 {
            for c in 0..3 {
                sum[c] += nd * r[c];
            }
            cos_w += nd;
        }
    }
    if cos_w > 1e-6 {
        [0, 1, 2].map(|c| sum[c] / cos_w)
    } else {
        [0.0; 3]
    }
}

/// Variance-filtered GGX microfacet product integration over the 32 equal-area octahedral bins.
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
    let a2 = (alpha * alpha + ALPHA_BIN_FLOOR * ALPHA_BIN_FLOOR).min(1.0);
    let (mut sum, mut w_sum) = ([0.0f32; 3], 0.0f32);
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
            for c in 0..3 {
                sum[c] += w * r[c];
            }
            w_sum += w;
        }
    }
    if w_sum > 1e-7 {
        [0, 1, 2].map(|c| sum[c] / w_sum)
    } else {
        integrate_cosine_hemisphere(rad_bins, dirs, n)
    }
}

struct GiTraceCtx<'a> {
    scene: &'a GiSceneRef<'a>,
    prev_l0: Option<&'a HashMap<ProbeKey, Vec<[f32; 3]>>>,
    dirs_l1: &'a [[f64; 3]],
    cell0: f64,
    /// As far as light is looked for.
    t_far: f64,
}

fn trace_gi_segment(
    ctx: &GiTraceCtx<'_>,
    orig: [f64; 3],
    dir: [f64; 3],
    (t_min, t_max): (f64, f64),
    miss_returns_sky: bool,
) -> ([f32; 3], bool, [f32; 3]) {
    let scene = ctx.scene;
    let (mut best_t, mut hit_n, mut hit_mat) = (
        t_max,
        [0.0, 1.0, 0.0],
        SurfaceMaterial::from_albedo([0.0; 3]),
    );
    let (mut hit_tri, mut hit_any) = (None, false);

    if let Some(hit) = scene.bvh.first_hit(orig, dir, t_min, t_max) {
        best_t = hit.t;
        let ti = hit.tri_index as usize;
        let nw = scene.tri_normals[ti];
        hit_n = if dot3(nw, dir) > 0.0 {
            [-nw[0], -nw[1], -nw[2]]
        } else {
            nw
        };
        hit_mat = scene.tri_materials[ti];
        hit_tri = Some(hit.tri_index);
        hit_any = true;
    }

    if dir[1].abs() > 1e-9 {
        let t_g = (scene.ground_y - orig[1]) / dir[1];
        if t_g >= t_min && t_g < best_t {
            best_t = t_g;
            hit_n = [0.0, if dir[1] < 0.0 { 1.0 } else { -1.0 }, 0.0];
            hit_mat = SurfaceMaterial::from_albedo(ground_albedo_at(add3(orig, mul3(dir, t_g))));
            hit_mat.roughness = 0.78;
            hit_tri = None;
            hit_any = true;
        }
    }

    if !hit_any {
        let rad = if miss_returns_sky {
            scene.sky(dir)
        } else {
            [0.0; 3]
        };
        return (rad, false, [0.0; 3]);
    }

    let p_hit = add3(orig, mul3(dir, best_t));
    let view = [-dir[0], -dir[1], -dir[2]];
    let mut rad = scene.direct_light(p_hit, hit_n, view, &hit_mat, hit_tri);
    let diff_scale = (1.0 - hit_mat.metallic) * (1.0 - hit_mat.transmission);
    let rho = [0, 1, 2].map(|c| (diff_scale * hit_mat.albedo[c]).clamp(0.0, 0.92));
    if let Some(prev_map) = ctx.prev_l0 {
        let irrad = sample_irradiance_from_map(
            prev_map,
            ctx.dirs_l1,
            ctx.cell0,
            p_hit,
            hit_n,
            scene.ambient(hit_n),
        );
        for c in 0..3 {
            rad[c] += rho[c] * irrad[c];
        }
    } else {
        let amb = scene.ambient(hit_n);
        for c in 0..3 {
            rad[c] += rho[c] * amb[c] * 0.5;
        }
    }
    (rad, true, rho)
}

fn build_coarse_probe_set(
    fine_keys: &[ProbeKey],
    fine_cell: f64,
    coarse_cell: f64,
) -> (Vec<ProbeKey>, HashMap<ProbeKey, usize>) {
    let (mut map, mut list) = (HashMap::new(), Vec::new());
    for &fk in fine_keys {
        let ((bx, by, bz), _) = trilinear_cell(probe_center(fk, fine_cell), coarse_cell);
        for slot in 0..8 {
            let (dx, dy, dz) = cube_offset(slot);
            let ck = ProbeKey(bx + dx, by + dy, bz + dz, 6);
            if let std::collections::hash_map::Entry::Vacant(e) = map.entry(ck) {
                e.insert(list.len());
                list.push(ck);
            }
        }
    }
    (list, map)
}

#[derive(Clone, Copy)]
struct StencilCorner(Option<usize>, [f64; 3], f32);

fn trilinear_probe_stencil(
    p: [f64; 3],
    cell: f64,
    side: u8,
    keys: &HashMap<ProbeKey, usize>,
) -> [StencilCorner; 8] {
    let ((bx, by, bz), t) = trilinear_cell(p, cell);
    std::array::from_fn(|slot| {
        let d = cube_offset(slot);
        let k = ProbeKey(bx + d.0, by + d.1, bz + d.2, side);
        StencilCorner(
            keys.get(&k).copied(),
            probe_center(k, cell),
            corner_weight(d, t),
        )
    })
}

#[derive(Clone, Copy)]
struct MergeRay([f64; 3], [f64; 3], f64, f64, usize);

fn merge_trilinear_fix(
    ctx: &GiTraceCtx<'_>,
    ray: MergeRay,
    stencil: &[StencilCorner; 8],
    coarse: &[Vec<ProbeBin>],
) -> ProbeBin {
    let MergeRay(p0, d, t_upper, fallback_len, dir_idx) = ray;
    let (near, hit, rho) = trace_gi_segment(ctx, p0, d, (1e-4, fallback_len.max(2e-4)), false);
    if hit {
        return ProbeBin::new(near, 0.0, rho);
    }
    // On from there by the coarse probes the ray can go over to: one behind something says
    // nothing of this ray.
    let (mut acc, mut w_sum) = (ProbeBin::default(), 0.0f32);
    for &StencilCorner(c_idx, c_center, c_w) in stencil {
        if c_w <= 1e-6 {
            continue;
        }
        let p1 = add3(c_center, mul3(d, t_upper));
        let seg = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let seg_len = dot3(seg, seg).sqrt();
        let (seg_dir, len) = if seg_len > 1e-6 {
            (mul3(seg, 1.0 / seg_len), seg_len)
        } else {
            (d, fallback_len.max(1e-4))
        };
        let under = p0[1].min(p1[1]) < ctx.scene.ground_y;
        if under || ctx.scene.bvh.first_hit(p0, seg_dir, 1e-4, len).is_some() {
            continue;
        }
        let b = if let Some(idx) = c_idx {
            coarse[idx][dir_idx]
        } else {
            ProbeBin::new(ctx.scene.sky(seg_dir), 1.0, [0.0; 3])
        };
        acc.add_scaled(b, c_w);
        w_sum += c_w;
    }
    if w_sum > 1e-6 {
        acc.scaled(1.0 / w_sum)
    } else {
        let (rad, hit, rho) = trace_gi_segment(ctx, p0, d, (1e-4, ctx.t_far), true);
        ProbeBin::new(rad, if hit { 0.0 } else { 1.0 }, rho)
    }
}

struct DsaProbeCtx<'a> {
    scene: &'a GiSceneRef<'a>,
    list0: &'a [ProbeKey],
    keys0: &'a HashMap<ProbeKey, usize>,
    dirs_l1: &'a [[f64; 3]],
    cell0: f64,
    bins: &'a [Vec<ProbeBin>],
    prev_irrad: Option<&'a [[f64; 3]]>,
}

/// GEODE-accelerated sparse probe infinite-bounce surface radiosity DSA equilibrium.
fn apply_geode_infinite_bounce_dsa(
    ctx: &DsaProbeCtx<'_>,
    level0: &mut HashMap<ProbeKey, Vec<[f32; 3]>>,
    accel: Option<&Arc<dyn PhysicsAccelerator>>,
) -> (usize, bool) {
    let n = ctx.list0.len();
    if n == 0 {
        return (0, false);
    }
    let centers: Vec<[f64; 3]> = ctx
        .list0
        .iter()
        .map(|&k| probe_center(k, ctx.cell0))
        .collect();
    let node_pos: Vec<[f32; 3]> = centers
        .iter()
        .map(|c| [c[0] as f32, c[1] as f32, c[2] as f32])
        .collect();
    let (mut r_eff, mut occ_frac, mut e_src) = (vec![[0.0; 3]; n], vec![0.0; n], vec![[0.0; 3]; n]);
    let mut has_any_bounce = false;

    for (i, &k) in ctx.list0.iter().enumerate() {
        let nrm = side_bucket_normal(k.3);
        let (mut cos_w, mut occ_sum, mut e_sum, mut rho_sum) = (0.0, 0.0, [0.0; 3], [0.0; 3]);
        for (b, &d) in ctx.bins[i].iter().zip(ctx.dirs_l1) {
            let nd = dot3(nrm, d).max(0.0);
            if nd <= 0.0 {
                continue;
            }
            cos_w += nd;
            occ_sum += nd * f64::from((1.0 - b.vis).clamp(0.0, 1.0));
            for ch in 0..3 {
                e_sum[ch] += nd * f64::from(b.rad[ch].max(0.0));
                rho_sum[ch] += nd * f64::from(b.rho[ch].clamp(0.0, 0.92));
            }
        }
        if cos_w > 1e-6 {
            let inv = 1.0 / cos_w;
            occ_frac[i] = (occ_sum * inv).clamp(0.0, 1.0);
            for ch in 0..3 {
                let e_cur = e_sum[ch] * inv;
                let e_delta = ctx
                    .prev_irrad
                    .map_or(e_cur, |p| (e_cur - p[i][ch]).max(0.0));
                r_eff[i][ch] = (rho_sum[ch] * inv).clamp(0.0, 0.92);
                e_src[i][ch] = e_delta;
                has_any_bounce |= r_eff[i][ch] * e_delta > 1e-8;
            }
        }
    }
    if !has_any_bounce {
        return (0, false);
    }

    let mut raw_edges: Vec<(u32, u32, f64, f32, [f32; 3])> = Vec::new();
    let los_clear = |p_u: [f64; 3], p_v: [f64; 3]| -> Option<(f64, [f32; 3])> {
        let diff = [0, 1, 2].map(|a| p_v[a] - p_u[a]);
        let dist = dot3(diff, diff).sqrt();
        if dist <= 1e-6 {
            return None;
        }
        let dir = mul3(diff, 1.0 / dist);
        ctx.scene
            .bvh
            .first_hit(p_u, dir, 1e-4, (dist - 1e-4).max(2e-4))
            .is_none()
            .then_some((dist, [dir[0] as f32, dir[1] as f32, dir[2] as f32]))
    };

    for (u, &k) in ctx.list0.iter().enumerate() {
        for (dx, dy, dz) in [(1, 0, 0), (0, 1, 0), (0, 0, 1)] {
            if let Some(&v) = ctx.keys0.get(&ProbeKey(k.0 + dx, k.1 + dy, k.2 + dz, k.3))
                && let Some((dist, dir)) = los_clear(centers[u], centers[v])
            {
                raw_edges.push((u.min(v) as u32, u.max(v) as u32, 0.35, dist as f32, dir));
            }
        }
    }

    let mut coarse_buckets: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
    for (u, &k) in ctx.list0.iter().enumerate() {
        let e = coarse_buckets
            .entry((k.0.div_euclid(4), k.1.div_euclid(4), k.2.div_euclid(4)))
            .or_default();
        if e.len() < 12 {
            e.push(u);
        }
    }
    for members in coarse_buckets.values() {
        for (ia, &u) in members.iter().enumerate() {
            let nu = side_bucket_normal(ctx.list0[u].3);
            for &v in &members[ia + 1..] {
                if ctx.list0[u].3 == ctx.list0[v].3 {
                    continue;
                }
                let nv = side_bucket_normal(ctx.list0[v].3);
                if let Some((dist, dir)) = los_clear(centers[u], centers[v]) {
                    let duv = [f64::from(dir[0]), f64::from(dir[1]), f64::from(dir[2])];
                    let (cu, cv) = (dot3(nu, duv), -dot3(nv, duv));
                    if cu > 0.1 && cv > 0.1 {
                        raw_edges.push((
                            u.min(v) as u32,
                            u.max(v) as u32,
                            (0.25 * cu * cv).min(0.25),
                            dist as f32,
                            dir,
                        ));
                    }
                }
            }
        }
    }

    let (mut total_iters, mut used_accel, mut delta_rgb) = (0usize, false, vec![[0.0f32; 3]; n]);
    for ch in 0..3 {
        let mass: Vec<f64> = (0..n).map(|i| (1.0 - r_eff[i][ch]).max(0.08)).collect();
        let rhs: Vec<f64> = (0..n).map(|i| r_eff[i][ch] * e_src[i][ch]).collect();
        let mut diag = mass.clone();
        let mut edges = Vec::with_capacity(raw_edges.len());
        for &(u, v, base_w, len, dir) in &raw_edges {
            let w = base_w * r_eff[u as usize][ch].min(r_eff[v as usize][ch]);
            if w > 1e-6 {
                edges.push((u, v, w, len, dir));
                diag[u as usize] += w;
                diag[v as usize] += w;
            }
        }
        let sys = SparseSpdScalarSystem {
            n,
            diag,
            mass,
            ext: vec![0.0; n],
            edges,
            node_pos: node_pos.clone(),
            coupling_kind: PhysicsCouplingKind::ScalarFlux,
            edge_iso_ratio: None,
        };
        let pre = ScalarSpdPreconditioner::build(&sys, None, accel);
        let mut sol = vec![0.0; n];
        let rep = solve_spd_scalar_pcg(&sys, &pre, &rhs, &mut sol, 1e-5, 64);
        total_iters += rep.iters;
        used_accel |= rep.accelerator_used;
        for i in 0..n {
            delta_rgb[i][ch] = sol[i].max(0.0) as f32;
        }
    }

    for (i, &k) in ctx.list0.iter().enumerate() {
        if occ_frac[i] <= 1e-4 {
            continue;
        }
        let scale = (1.0 / occ_frac[i]).min(4.0) as f32;
        if let Some(rad_bins) = level0.get_mut(&k) {
            for (r, b) in rad_bins.iter_mut().zip(&ctx.bins[i]) {
                let w_occ = (1.0 - b.vis).clamp(0.0, 1.0) * scale;
                if w_occ > 0.0 {
                    for ch in 0..3 {
                        r[ch] += w_occ * delta_rgb[i][ch];
                    }
                }
            }
        }
    }
    (total_iters, used_accel)
}

/// Whether nothing is between a surface at `p` facing `n` and the place `at`.
fn sees(bvh: &TriangleBvh, p: [f64; 3], n: [f64; 3], at: [f64; 3]) -> bool {
    let from = add3(p, mul3(n, 2e-4));
    let way = [0, 1, 2].map(|axis| at[axis] - from[axis]);
    let far = dot3(way, way).sqrt();
    far <= 1e-9 || !bvh.any_hit(from, mul3(way, 1.0 / far), 1e-6, far)
}

#[inline]
fn probe_center(k: ProbeKey, cell: f64) -> [f64; 3] {
    [
        (f64::from(k.0) + 0.5) * cell,
        (f64::from(k.1) + 0.5) * cell,
        (f64::from(k.2) + 0.5) * cell,
    ]
}

const SIDE_NORMALS: [[f64; 3]; 6] = [
    [1.0, 0.0, 0.0],
    [-1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, -1.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, 0.0, -1.0],
];

#[inline]
fn side_bucket_normal(side: u8) -> [f64; 3] {
    SIDE_NORMALS[(side as usize).min(5)]
}

#[inline]
fn normal_side_bucket(n: [f64; 3]) -> u8 {
    let u = normalize_or(n, [0.0, 1.0, 0.0]);
    let (ax, ay, az) = (u[0].abs(), u[1].abs(), u[2].abs());
    let (axis, val) = if ax >= ay && ax >= az {
        (0, u[0])
    } else if ay >= az {
        (2, u[1])
    } else {
        (4, u[2])
    };
    axis + u8::from(val < 0.0)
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
            for (du, dv) in [(0.0, 0.0), (hs, 0.0), (0.0, hs), (hs, hs)] {
                emit_quad(u0 + du, v0 + dv, hs, depth - 1, s, out);
            }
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
    use gauge_geom::bvh::TriangleBvh;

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
            lighting: None,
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
            "red wall should bleed warm diffuse GI: {irr:?}"
        );
        assert!(
            gloss[0] > gloss[2] * 2.0,
            "RCPG glossy reflection should be red: {gloss:?}"
        );
    }

    #[test]
    fn geode_infinite_bounce_dsa_boosts_closed_room_and_blocks_thin_wall_leaks() {
        // Thin partition wall at x = 0 separates a sunlit room (x < 0, illuminated from -X/+Y)
        // from a completely enclosed dark room (x in [0, 2], roofed and walled on all sides).
        let mut p = Vec::new();
        let mut tris = Vec::new();
        let mut tri_normals = Vec::new();
        let mut add_quad = |a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3], n: [f64; 3]| {
            let base = p.len() as u32;
            p.extend_from_slice(&[a, b, c, d]);
            tris.push([base, base + 1, base + 2]);
            tris.push([base, base + 2, base + 3]);
            tri_normals.extend_from_slice(&[n, n]);
        };
        // Thin partition wall at x = 0
        add_quad(
            [0.0, 0.0, -2.5],
            [0.0, 0.0, 2.5],
            [0.0, 3.0, 2.5],
            [0.0, 3.0, -2.5],
            [-1.0, 0.0, 0.0],
        );
        // Sunlit room back wall (x = -2) & partial ceiling so sunlight enters from -X/+Y
        add_quad(
            [-2.0, 0.0, -2.5],
            [-2.0, 0.0, 2.5],
            [-2.0, 1.4, 2.5],
            [-2.0, 1.4, -2.5],
            [1.0, 0.0, 0.0],
        );
        // Enclosed dark room (x in [0, 2], y in [0, 3], z in [-2.5, 2.5])
        add_quad(
            [2.0, 0.0, -2.5],
            [2.0, 0.0, 2.5],
            [2.0, 3.0, 2.5],
            [2.0, 3.0, -2.5],
            [-1.0, 0.0, 0.0],
        );
        add_quad(
            [0.0, 3.0, -2.5],
            [2.0, 3.0, -2.5],
            [2.0, 3.0, 2.5],
            [0.0, 3.0, 2.5],
            [0.0, -1.0, 0.0],
        );
        add_quad(
            [0.0, 0.0, -2.5],
            [2.0, 0.0, -2.5],
            [2.0, 3.0, -2.5],
            [0.0, 3.0, -2.5],
            [0.0, 0.0, 1.0],
        );
        add_quad(
            [0.0, 0.0, 2.5],
            [2.0, 0.0, 2.5],
            [2.0, 3.0, 2.5],
            [0.0, 3.0, 2.5],
            [0.0, 0.0, -1.0],
        );

        let mut wall_mat = SurfaceMaterial::from_albedo([0.85, 0.80, 0.72]);
        wall_mat.roughness = 0.9;
        let tri_materials = vec![wall_mat; tris.len()];
        let bvh = TriangleBvh::build(&p, &tris);
        let scene = GiSceneRef {
            bvh: &bvh,
            tri_normals: &tri_normals,
            tri_materials: &tri_materials,
            ground_y: 0.0,
            light_env: DirectLightEnv {
                light_dir: normalize_or([-0.8, 0.6, 0.0], [0.0, 1.0, 0.0]),
                light_radiance: [10.0, 9.0, 8.0],
                sky_ambient: [0.0, 0.0, 0.0],
                ground_ambient: [0.0, 0.0, 0.0],
            },
            enable_shadows: true,
            lighting: None,
        };
        let lit_pt = ([-0.6, 0.05, 0.0], [0.0, 1.0, 0.0]);
        let lit_wall = ([-0.1, 1.2, 0.0], [-1.0, 0.0, 0.0]);
        let dark_wall = ([0.15, 1.2, 0.0], [1.0, 0.0, 0.0]);
        let hits = vec![lit_pt, lit_wall, dark_wall];

        let rc_1 =
            SplitRadianceCascades3D::build_with_geode_dsa(&scene, &hits, 0.4, 1, false, None);
        let rc_dsa =
            SplitRadianceCascades3D::build_with_geode_dsa(&scene, &hits, 0.4, 1, true, None);
        let e1 = rc_1.sample_irradiance(lit_pt.0, lit_pt.1, &scene.light_env);
        let e_dsa = rc_dsa.sample_irradiance(lit_pt.0, lit_pt.1, &scene.light_env);
        assert!(
            e_dsa[0] > e1[0] * 1.15 && e_dsa[1] > e1[1] * 1.15,
            "GEODE infinite-bounce DSA must recover multi-bounce diffuse tail: e1={e1:?} e_dsa={e_dsa:?}"
        );
        let e_dark = rc_dsa.sample_irradiance(dark_wall.0, dark_wall.1, &scene.light_env);
        assert!(
            e_dark[0] < e_dsa[0] * 0.05,
            "thin partition wall must not leak sunlit room energy to dark side: dark={e_dark:?} lit={e_dsa:?}"
        );

        // Open-sky white-furnace invariance: no walls -> DSA adds zero spurious energy.
        let empty_bvh = TriangleBvh::build(&[], &[]);
        let sky_scene = GiSceneRef {
            bvh: &empty_bvh,
            tri_normals: &[],
            tri_materials: &[],
            ground_y: -1000.0,
            light_env: DirectLightEnv {
                light_dir: [0.0, 1.0, 0.0],
                light_radiance: [0.0, 0.0, 0.0],
                sky_ambient: [1.0, 1.0, 1.0],
                ground_ambient: [1.0, 1.0, 1.0],
            },
            enable_shadows: false,
            lighting: None,
        };
        let rc_sky = SplitRadianceCascades3D::build_with_geode_dsa(
            &sky_scene,
            &[([0.0, 1.0, 0.0], [0.0, 1.0, 0.0])],
            0.5,
            1,
            true,
            None,
        );
        let e_sky =
            rc_sky.sample_irradiance([0.0, 1.0, 0.0], [0.0, 1.0, 0.0], &sky_scene.light_env);
        for c in 0..3 {
            assert!(
                (e_sky[c] - 1.0).abs() < 1e-4,
                "open-sky white furnace must remain exact 1.0 with DSA enabled: {e_sky:?}"
            );
        }
    }
}
