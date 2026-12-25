//! Track 23 — Deterministic Retarded-Time Acoustic Radiance Cascades (ARC).
//!
//! Extends 3D Radiance Cascades from optical transport ($c \to \infty$) to finite-speed acoustic
//! waves ($c \approx 343\,\text{m/s}$) by carrying BOTH 3-band incident acoustic energy
//! `[low, mid, high]` AND energy-weighted retarded arrival time $\bar{\tau} = d / c$ across a
//! 3-level nested octahedral probe cascade (`8 -> 32 -> 128` bins) around the listener.
//!
//! Unlike stochastic ray tracing, ARC guarantees bit-deterministic, noise-free early reflection
//! taps, directional energy vectors, and 3-band echogram envelopes over the exact shared
//! [`TriangleBvh`].

use super::{
    solve_acoustic_transfer, AcousticEmitter, AcousticListener, AcousticMaterial, AcousticScene,
    AcousticTransfer, EarlyReflection, SPEED_OF_SOUND_MPS,
};
use crate::bvh::try_unit3;
use serde::{Deserialize, Serialize};

/// Configuration for deterministic 3-level Retarded-Time Acoustic Radiance Cascades.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AcousticRadianceCascadeConfig {
    /// Fine probe spacing around the listener (m, default `1.25`).
    pub cell_size_m: f64,
    /// Maximum acoustic trace reach (m, default `45.0`).
    pub max_distance_m: f64,
    /// Number of time histogram bins for the solved 3-band echogram (default `32`).
    pub echogram_bins: usize,
    /// Echogram duration window in seconds (default `0.32`).
    pub echogram_duration_sec: f64,
    /// Maximum consolidated early-reflection taps extracted from the level-0 angular bins.
    pub max_taps: usize,
}

impl Default for AcousticRadianceCascadeConfig {
    fn default() -> Self {
        Self {
            cell_size_m: 1.25,
            max_distance_m: 45.0,
            echogram_bins: 32,
            echogram_duration_sec: 0.32,
            max_taps: 16,
        }
    }
}

/// Deterministic retarded-time Acoustic Radiance Cascade response at a listener pose.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AcousticCascadeResponse {
    /// Total 3-band indirect reflected acoustic energy arriving at the listener `[low, mid, high]`.
    pub indirect_energy_bands: [f64; 3],
    /// Energy-weighted mean retarded arrival delay (s) across indirect paths.
    pub mean_delay_sec: f64,
    /// Energy-weighted dominant direction of arrival in listener-local coordinates.
    pub dominant_direction_listener: [f64; 3],
    /// Directional isotropy / diffuseness index in `[0, 1]` (`0` = single echo, `1` = diffuse field).
    pub diffuseness: f64,
    /// 3-band retarded-time echogram histogram (`echogram_bins` entries over `echogram_duration_sec`).
    pub echogram_bands: Vec<[f64; 3]>,
    /// Consolidated deterministic early reflection taps compatible with [`super::AcousticTransfer`].
    pub early_taps: Vec<EarlyReflection>,
}

#[derive(Clone, Copy, Default)]
struct ArrivalSlot {
    /// 3-band reflected acoustic energy `[low, mid, high]`.
    energy: [f64; 3],
    /// Energy-weighted arrival delay sum $\sum E \cdot \tau$.
    delay_weighted: f64,
}

impl ArrivalSlot {
    #[inline]
    fn mean_energy(self) -> f64 {
        (self.energy[0] + self.energy[1] + self.energy[2]) / 3.0
    }

    #[inline]
    fn mean_delay(self) -> f64 {
        let e = self.mean_energy();
        if e > 1e-18 {
            self.delay_weighted / e
        } else {
            0.0
        }
    }

    #[inline]
    fn scaled(self, s: f64) -> Self {
        Self {
            energy: [self.energy[0] * s, self.energy[1] * s, self.energy[2] * s],
            delay_weighted: self.delay_weighted * s,
        }
    }

    #[inline]
    fn add_assign(&mut self, other: Self) {
        for b in 0..3 {
            self.energy[b] += other.energy[b];
        }
        self.delay_weighted += other.delay_weighted;
    }
}

/// 2-slot bimodal arrival bin: keeps distinct near/far echoes separated by more than `merge_dt`
/// from collapsing into a nonexistent phantom midpoint echo.
#[derive(Clone, Copy, Default)]
struct CascadeBin {
    slots: [ArrivalSlot; 2],
    /// Residual open-ray visibility (`1` = missed geometry in segment, `0` = occluded).
    vis: f64,
}

impl CascadeBin {
    fn from_single(energy: [f64; 3], delay_weighted: f64, vis: f64) -> Self {
        Self {
            slots: [
                ArrivalSlot {
                    energy,
                    delay_weighted,
                },
                ArrivalSlot::default(),
            ],
            vis,
        }
    }

    fn insert_slot(&mut self, incoming: ArrivalSlot, merge_dt: f64) {
        let e_in = incoming.mean_energy();
        if e_in <= 1e-18 {
            return;
        }
        let d_in = incoming.delay_weighted / e_in;
        let e0 = self.slots[0].mean_energy();
        let e1 = self.slots[1].mean_energy();
        if e0 <= 1e-18 {
            self.slots[0] = incoming;
            return;
        }
        let d0 = self.slots[0].mean_delay();
        if (d_in - d0).abs() <= merge_dt {
            self.slots[0].add_assign(incoming);
            return;
        }
        if e1 <= 1e-18 {
            self.slots[1] = incoming;
            if d_in < d0 {
                self.slots.swap(0, 1);
            }
            return;
        }
        let d1 = self.slots[1].mean_delay();
        if (d_in - d0).abs() <= (d_in - d1).abs() {
            self.slots[0].add_assign(incoming);
        } else {
            self.slots[1].add_assign(incoming);
        }
        if self.slots[1].mean_delay() < self.slots[0].mean_delay() {
            self.slots.swap(0, 1);
        }
    }

    fn accumulate_weighted(&mut self, other: &Self, weight: f64, merge_dt: f64) {
        if weight <= 0.0 {
            return;
        }
        for s in other.slots {
            self.insert_slot(s.scaled(weight), merge_dt);
        }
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

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn mul3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn air_attenuation(dist_m: f64) -> [f64; 3] {
    const DB_PER_M: [f64; 3] = [0.001, 0.004, 0.025];
    [0, 1, 2].map(|b| 10.0_f64.powf(-0.1 * DB_PER_M[b] * dist_m.max(0.0)))
}

fn trace_acoustic_segment(
    scene: &AcousticScene<'_>,
    emitter: &AcousticEmitter,
    orig: [f64; 3],
    dir: [f64; 3],
    t_min: f64,
    t_max: f64,
) -> CascadeBin {
    let mut best_t = t_max;
    let mut hit_n = [0.0, 1.0, 0.0];
    let mut hit_mat = scene.default_material;
    let mut hit_tri: Option<u32> = None;
    let mut hit_any = false;

    if let Some(hit) = scene.bvh.first_hit(orig, dir, t_min.max(1e-4), t_max) {
        let ti = hit.tri_index as usize;
        let skip_self = emitter.entity_id.is_some()
            && scene.tri_entity_ids.and_then(|ids| ids.get(ti).copied()) == emitter.entity_id;
        if !skip_self {
            best_t = hit.t;
            let mut n = scene
                .tri_normals
                .get(ti)
                .copied()
                .unwrap_or([0.0, 1.0, 0.0]);
            if dot3(n, dir) > 0.0 {
                n = [-n[0], -n[1], -n[2]];
            }
            hit_n = n;
            hit_mat = scene
                .tri_materials
                .and_then(|m| m.get(ti).copied())
                .unwrap_or(scene.default_material);
            hit_tri = Some(hit.tri_index);
            hit_any = true;
        }
    }

    if let Some(gy) = scene.ground_y
        && dir[1].abs() > 1e-9
    {
        let tg = (gy - orig[1]) / dir[1];
        if tg > t_min.max(1e-4) && tg < best_t {
            best_t = tg;
            hit_n = if dir[1] < 0.0 {
                [0.0, 1.0, 0.0]
            } else {
                [0.0, -1.0, 0.0]
            };
            hit_mat = scene.ground_material;
            hit_tri = None;
            hit_any = true;
        }
    }

    if !hit_any {
        return CascadeBin::from_single([0.0; 3], 0.0, 1.0);
    }

    let p_hit = add3(orig, mul3(dir, best_t));
    let to_emit = sub3(emitter.position, p_hit);
    let d_emit = dot3(to_emit, to_emit).sqrt();
    if d_emit <= 1e-5 {
        return CascadeBin::from_single([0.0; 3], 0.0, 0.0);
    }
    let l_dir = mul3(to_emit, 1.0 / d_emit);
    let cos_inc = dot3(hit_n, l_dir).max(0.0);
    if cos_inc <= 1e-5 {
        return CascadeBin::from_single([0.0; 3], 0.0, 0.0);
    }

    // Check line-of-sight from surface hit to emitter (with acoustic transmission through thin walls).
    let mut shadow_trans = [1.0f64; 3];
    let p_eps = add3(p_hit, mul3(hit_n, 1e-3));
    if let Some(occ) = scene.bvh.first_hit(p_eps, l_dir, 1e-4, d_emit - 1e-3) {
        let oti = occ.tri_index as usize;
        let is_self_occ = Some(occ.tri_index) == hit_tri
            || (emitter.entity_id.is_some()
                && scene.tri_entity_ids.and_then(|ids| ids.get(oti).copied()) == emitter.entity_id);
        if !is_self_occ {
            let occ_mat: AcousticMaterial = scene
                .tri_materials
                .and_then(|m| m.get(oti).copied())
                .unwrap_or(scene.default_material);
            shadow_trans = occ_mat.transmission_bands();
        }
    }

    let refl = hit_mat.reflection_bands();
    let total_dist = best_t + d_emit;
    let c_sound = if scene.speed_of_sound.is_finite() && scene.speed_of_sound > 50.0 {
        scene.speed_of_sound
    } else {
        SPEED_OF_SOUND_MPS
    };
    let delay = total_dist / c_sound;
    let air = air_attenuation(total_dist);
    let rolloff = 1.0 / (1.0 + scene.distance_rolloff.max(0.0) * total_dist * total_dist);

    // Specular + Lambertian micro-reflection weighting
    let spec_dir = sub3(dir, mul3(hit_n, 2.0 * dot3(dir, hit_n)));
    let spec_align = dot3(spec_dir, l_dir).max(0.0);
    let scatter = hit_mat.scattering.clamp(0.0, 1.0);
    let brdf = scatter * cos_inc + (1.0 - scatter) * (0.25 * cos_inc + 1.5 * spec_align.powi(6));
    let src_gain = (emitter.gain.max(0.0)).powi(2);

    // `rolloff` is an amplitude law, as the direct path and the image sources apply it: squared
    // here, or a distant source's cascade taps outgrow its own direct sound.
    let energy =
        [0, 1, 2].map(|b| src_gain * rolloff * rolloff * air[b] * refl[b] * shadow_trans[b] * brdf);
    let e_mean = (energy[0] + energy[1] + energy[2]) / 3.0;
    CascadeBin::from_single(energy, e_mean * delay, 0.0)
}

/// Solve deterministic 3-level Retarded-Time Acoustic Radiance Cascades around `listener`.
pub fn solve_acoustic_radiance_cascade(
    scene: &AcousticScene<'_>,
    emitter: &AcousticEmitter,
    listener: AcousticListener,
    cfg: &AcousticRadianceCascadeConfig,
) -> AcousticCascadeResponse {
    let dir_levels = build_nested_octa_dirs();
    let h = cfg.cell_size_m.max(0.25);
    let t1 = 1.6 * h;
    let t2 = 5.2 * h;
    let t_far = cfg.max_distance_m.max(t2 + h);
    let center = listener.pose.trans;
    let n_bins = cfg.echogram_bins.max(4);
    let dur = cfg.echogram_duration_sec.max(0.05);
    let merge_dt = (0.5 * dur / (n_bins as f64)).max(0.0025);

    // Level 2: single central far-field probe (128 directions over [t2, t_far]).
    let dirs2 = &dir_levels[2];
    let l2: Vec<CascadeBin> = dirs2
        .iter()
        .map(|&d| trace_acoustic_segment(scene, emitter, center, d, t2, t_far))
        .collect();

    // Level 1: 8-corner probe cube around listener (32 directions each, merging 4 child rays from L2).
    let dirs1 = &dir_levels[1];
    let half1 = 0.5 * h;
    let mut l1_corners = Vec::with_capacity(8);
    for cz in 0..2 {
        for cy in 0..2 {
            for cx in 0..2 {
                let p_c = [
                    center[0] + if cx == 0 { -half1 } else { half1 },
                    center[1] + if cy == 0 { -half1 } else { half1 },
                    center[2] + if cz == 0 { -half1 } else { half1 },
                ];
                let mut bins = vec![CascadeBin::default(); dirs1.len()];
                for (a, bin_slot) in bins.iter_mut().enumerate() {
                    let mut acc = CascadeBin::default();
                    for sub in 0..4 {
                        let ca = a * 4 + sub;
                        let d = dirs2[ca];
                        let near = trace_acoustic_segment(scene, emitter, p_c, d, t1, t2);
                        let far = l2[ca];
                        acc.accumulate_weighted(&near, 0.25, merge_dt);
                        acc.accumulate_weighted(&far, 0.25 * near.vis, merge_dt);
                        acc.vis += 0.25 * near.vis * far.vis;
                    }
                    *bin_slot = acc;
                }
                l1_corners.push(bins);
            }
        }
    }

    // Level 0: listener center probe (32 directions) merging [0.05, t1] with 8-corner L1 average
    // while keeping near and far arrival clusters distinct (zero phantom midpoint echoes).
    let mut total_energy = [0.0f64; 3];
    let mut total_delay_w = 0.0f64;
    let mut dir_vec_world = [0.0f64; 3];
    let mut echogram = vec![[0.0f64; 3]; n_bins];
    let inv_n_dirs = 1.0 / (dirs1.len() as f64);

    let inv_rot = listener.pose.rot.inverse();
    let c_sound = if scene.speed_of_sound.is_finite() && scene.speed_of_sound > 50.0 {
        scene.speed_of_sound
    } else {
        SPEED_OF_SOUND_MPS
    };
    let mut taps: Vec<(f64, EarlyReflection)> = Vec::new();

    for (a, &d) in dirs1.iter().enumerate() {
        let near = trace_acoustic_segment(scene, emitter, center, d, 0.05, t1);
        let mut far = CascadeBin::default();
        for corner in &l1_corners {
            far.accumulate_weighted(&corner[a], 0.125, merge_dt);
            far.vis += 0.125 * corner[a].vis;
        }
        let mut merged = CascadeBin {
            slots: [ArrivalSlot::default(); 2],
            vis: near.vis * far.vis,
        };
        merged.accumulate_weighted(&near, inv_n_dirs, merge_dt);
        merged.accumulate_weighted(&far, inv_n_dirs * near.vis, merge_dt);

        let dir_local = try_unit3(inv_rot.rotate_vec(d)).unwrap_or([0.0, 0.0, 1.0]);
        for (slot_idx, slot) in merged.slots.iter().enumerate() {
            let e_mean = slot.mean_energy();
            if e_mean <= 1e-12 {
                continue;
            }
            for b in 0..3 {
                total_energy[b] += slot.energy[b];
            }
            total_delay_w += slot.delay_weighted;
            let delay = (slot.delay_weighted / e_mean).max(0.0);
            let bi = ((delay / dur) * (n_bins as f64)).floor() as usize;
            if bi < n_bins {
                for b in 0..3 {
                    echogram[bi][b] += slot.energy[b];
                }
            }
            dir_vec_world = add3(dir_vec_world, mul3(d, e_mean));
            taps.push((
                e_mean,
                EarlyReflection {
                    delay_sec: delay,
                    distance_m: delay * c_sound,
                    order: if slot_idx == 0 && near.vis < 0.5 {
                        1
                    } else {
                        2
                    },
                    gain: e_mean.sqrt(),
                    band_gains: [
                        slot.energy[0].sqrt(),
                        slot.energy[1].sqrt(),
                        slot.energy[2].sqrt(),
                    ],
                    direction_listener: dir_local,
                },
            ));
        }
    }

    taps.sort_by(|a, b| b.0.total_cmp(&a.0));
    taps.truncate(cfg.max_taps);
    let mut early_taps: Vec<EarlyReflection> = taps.into_iter().map(|(_, t)| t).collect();
    early_taps.sort_by(|a, b| a.delay_sec.total_cmp(&b.delay_sec));

    let e_tot_mean = (total_energy[0] + total_energy[1] + total_energy[2]) / 3.0;
    let mean_delay_sec = if e_tot_mean > 1e-15 {
        total_delay_w / e_tot_mean
    } else {
        0.0
    };
    let dir_norm = dot3(dir_vec_world, dir_vec_world).sqrt();
    let diffuseness = if e_tot_mean > 1e-15 {
        (1.0 - (dir_norm / e_tot_mean).clamp(0.0, 1.0)).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let dom_world = try_unit3(dir_vec_world).unwrap_or([0.0, 0.0, 1.0]);
    let dominant_direction_listener =
        try_unit3(inv_rot.rotate_vec(dom_world)).unwrap_or([0.0, 0.0, 1.0]);

    AcousticCascadeResponse {
        indirect_energy_bands: total_energy,
        mean_delay_sec,
        dominant_direction_listener,
        diffuseness,
        echogram_bands: echogram,
        early_taps,
    }
}

/// [`solve_acoustic_transfer`] with the cascade's scattered arrivals beside its specular early
/// reflections: at most `cfg.max_taps` more taps, in order of arrival.
///
/// The cascade is left out where the scene has no geometry to scatter from.
pub fn solve_acoustic_transfer_with_cascade(
    scene: &AcousticScene<'_>,
    emitter: &AcousticEmitter,
    listener: &AcousticListener,
    cfg: &AcousticRadianceCascadeConfig,
) -> AcousticTransfer {
    let mut transfer = solve_acoustic_transfer(scene, emitter, listener);
    if !scene.bvh.is_empty() {
        let arc = solve_acoustic_radiance_cascade(scene, emitter, *listener, cfg);
        transfer.early_reflections.extend(arc.early_taps);
        transfer
            .early_reflections
            .sort_by(|a, b| a.delay_sec.total_cmp(&b.delay_sec));
    }
    transfer
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bvh::TriangleBvh;
    use crate::lie::Se3;

    fn make_box_room(half: f64) -> (TriangleBvh, Vec<[f64; 3]>) {
        let p = vec![
            [-half, -half, -half],
            [half, -half, -half],
            [half, half, -half],
            [-half, half, -half],
            [-half, -half, half],
            [half, -half, half],
            [half, half, half],
            [-half, half, half],
        ];
        let faces = [
            ([0u32, 1, 2, 3], [0.0, 0.0, 1.0]),
            ([5, 4, 7, 6], [0.0, 0.0, -1.0]),
            ([4, 0, 3, 7], [1.0, 0.0, 0.0]),
            ([1, 5, 6, 2], [-1.0, 0.0, 0.0]),
            ([4, 5, 1, 0], [0.0, 1.0, 0.0]),
            ([3, 2, 6, 7], [0.0, -1.0, 0.0]),
        ];
        let mut tris = Vec::new();
        let mut normals = Vec::new();
        for (f, n) in faces {
            tris.push([f[0], f[1], f[2]]);
            normals.push(n);
            tris.push([f[0], f[2], f[3]]);
            normals.push(n);
        }
        (TriangleBvh::build(&p, &tris), normals)
    }

    #[test]
    fn retarded_time_acoustic_radiance_cascade_captures_room_echoes_and_absorption() {
        let (bvh, normals) = make_box_room(4.0);
        let emitter = AcousticEmitter::new("bell", [-1.5, 0.0, -1.0], [0.0; 3]);
        let listener = AcousticListener::new(Se3::from_translation([1.2, 0.0, 0.5]), [0.0; 3]);
        let cfg = AcousticRadianceCascadeConfig::default();

        let mut scene_concrete = AcousticScene::new(&bvh, &normals);
        scene_concrete.default_material = AcousticMaterial::CONCRETE;
        let resp_hard = solve_acoustic_radiance_cascade(&scene_concrete, &emitter, listener, &cfg);

        let mut scene_anechoic = AcousticScene::new(&bvh, &normals);
        scene_anechoic.default_material = AcousticMaterial::ANECHOIC;
        let resp_soft = solve_acoustic_radiance_cascade(&scene_anechoic, &emitter, listener, &cfg);

        assert!(resp_hard.indirect_energy_bands[1] > 1e-4);
        assert!(resp_hard.mean_delay_sec > 0.005 && resp_hard.mean_delay_sec < 0.25);
        assert!(!resp_hard.early_taps.is_empty());
        assert!(
            resp_hard.indirect_energy_bands[1] > resp_soft.indirect_energy_bands[1] * 20.0,
            "concrete room must carry vastly more indirect acoustic energy than anechoic room"
        );
        // Deterministic repeatability
        let resp_hard_2 =
            solve_acoustic_radiance_cascade(&scene_concrete, &emitter, listener, &cfg);
        assert_eq!(resp_hard, resp_hard_2);
    }

    #[test]
    fn cascade_taps_join_a_full_reflection_list_and_stay_below_the_direct_sound() {
        let cfg = AcousticRadianceCascadeConfig {
            max_taps: 8,
            ..Default::default()
        };
        for half in [2.0, 6.0, 18.0] {
            let (bvh, normals) = make_box_room(half);
            let scene = AcousticScene::new(&bvh, &normals);
            let emitter = AcousticEmitter::new("s", [0.1, 0.2, -0.65 * half], [0.0; 3]);
            let listener =
                AcousticListener::new(Se3::from_translation([0.0, 0.0, 0.65 * half]), [0.0; 3]);
            let plain = solve_acoustic_transfer(&scene, &emitter, &listener);
            let full = solve_acoustic_transfer_with_cascade(&scene, &emitter, &listener, &cfg);
            assert_eq!(
                full.early_reflections.len(),
                plain.early_reflections.len() + cfg.max_taps
            );
            assert!(full
                .early_reflections
                .is_sorted_by(|a, b| a.delay_sec <= b.delay_sec));
            let arc = solve_acoustic_radiance_cascade(&scene, &emitter, listener, &cfg);
            let rms = arc
                .early_taps
                .iter()
                .map(|t| t.gain * t.gain)
                .sum::<f64>()
                .sqrt();
            assert!(
                rms > 0.0 && rms < plain.direct.gain,
                "half {half}: cascade {rms:.5} against direct {:.5}",
                plain.direct.gain
            );
        }
    }

    #[test]
    fn bimodal_cascade_bin_preserves_distinct_near_and_far_echoes_without_phantom_midpoint() {
        // Near baffle at x = +3.5 m (blocking only y > 0 half) and far wall at x = +16.0 m.
        // Rays in the +X cone split between near (t ~ 0.02 s) and far (t ~ 0.093 s); bimodal
        // clustering must keep both arrivals distinct instead of averaging into a phantom 0.056 s echo.
        let p = vec![
            // Near half-baffle at x = 3.5, y in [0.1, 6.0], z in [-4.0, 4.0]
            [3.5, 0.1, -4.0],
            [3.5, 0.1, 4.0],
            [3.5, 6.0, 4.0],
            [3.5, 6.0, -4.0],
            // Far full wall at x = 16.0, y in [-12.0, 12.0], z in [-12.0, 12.0]
            [16.0, -12.0, -12.0],
            [16.0, -12.0, 12.0],
            [16.0, 12.0, 12.0],
            [16.0, 12.0, -12.0],
        ];
        let tris = vec![[0u32, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
        let normals = vec![[-1.0, 0.0, 0.0]; 4];
        let bvh = TriangleBvh::build(&p, &tris);
        let mut scene = AcousticScene::new(&bvh, &normals);
        scene.default_material = AcousticMaterial::CONCRETE;

        let emitter = AcousticEmitter::new("clap", [0.0, 0.0, 0.0], [0.0; 3]);
        let listener = AcousticListener::new(Se3::from_translation([0.0, 0.0, 0.0]), [0.0; 3]);
        let cfg = AcousticRadianceCascadeConfig {
            cell_size_m: 1.0,
            max_distance_m: 30.0,
            echogram_bins: 64,
            echogram_duration_sec: 0.16,
            max_taps: 32,
        };
        let resp = solve_acoustic_radiance_cascade(&scene, &emitter, listener, &cfg);
        let has_near = resp
            .early_taps
            .iter()
            .any(|t| (0.015..=0.032).contains(&t.delay_sec) && t.gain > 1e-4);
        let has_far = resp
            .early_taps
            .iter()
            .any(|t| (0.085..=0.115).contains(&t.delay_sec) && t.gain > 1e-4);
        let has_phantom_mid = resp
            .early_taps
            .iter()
            .any(|t| (0.045..=0.072).contains(&t.delay_sec) && t.gain > 1e-4);
        assert!(
            has_near,
            "expected near baffle echo around 20 ms: {:?}",
            resp.early_taps
        );
        assert!(
            has_far,
            "expected far wall echo around 95 ms: {:?}",
            resp.early_taps
        );
        assert!(
            !has_phantom_mid,
            "bimodal ARC must not synthesize a phantom midpoint echo between 45-72 ms: {:?}",
            resp.early_taps
        );
    }
}
