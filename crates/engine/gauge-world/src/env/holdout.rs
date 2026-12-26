//! Cross-time holdout observation synthesis (`gauge_geom::epistemic`), deterministic 3D
//! canonical micro-detail `target_rgb`, and anchor-only `paired_refs` extraction for [`SimEnv`].

use std::collections::HashMap;

use gauge_generate_api::gpb2::{
    CrossTimeHoldout, HoldoutTarget, PartialExposure, HOLDOUT_OBSERVATION_VERSION,
};
use gauge_geom::epistemic::{
    accumulate_metric, border_weight, camera_pullback_jacobian, clamp_metric_f32, footprint_weight,
    fuse_multiview_huber, metric_from_jacobian, ray_plane_differential,
};
use gauge_geom::lie::Sim3;
use gauge_geom::place::Camera as EpistemicCamera;
use gauge_media::error::{EngineError, Result};
use serde::{Deserialize, Serialize};

use super::{add3, default_true, dot3, sub3, CameraAovFrame};

/// Cross-time holdout and micro-detail training export configuration for [`super::SimEnv`] `.gpb2`
/// files.
///
/// Synthesizes strictly leakage-free multi-view observations (`footage_rgb`, `precision`,
/// `anisotropy = Σ w JᵀJ`, `residual`, `obs_count`, `obs_source_frame`, `exposure_mask`),
/// canonical-space 3D micro-detail `target_rgb` separated from the coarse Layer 1+2 base, and
/// anchor-only `paired_refs`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpisodeHoldoutSpec {
    /// Place anchor frames every `anchor_stride` frames (`0` = every frame is a target observed
    /// from its `nearest_anchors` neighbors on each side; `>= 2` = strided anchor frames).
    #[serde(default = "default_anchor_stride")]
    pub anchor_stride: u32,
    /// Number of nearest anchor frames observing each target frame (or neighbor radius when
    /// `anchor_stride == 0`).
    #[serde(default = "default_nearest_anchors")]
    pub nearest_anchors: u32,
    /// Fraction of square patches left exposed on target frames (`0.0..=1.0`).
    #[serde(default = "default_keep_ratio")]
    pub keep_ratio: f64,
    /// Square holdout patch side in pixels.
    #[serde(default = "default_patch_px")]
    pub patch: u32,
    /// Amplitude of deterministic 3D rest-frame canonical micro-detail separating `target_rgb`
    /// from smooth Layer 1+2 shading (`0.0` disables procedural modulation).
    #[serde(default = "default_micro_detail")]
    pub micro_detail_strength: f32,
    /// Extract anchor-only `paired_refs` (`ref_rgb`, `ref_canonical_xyz`, `ref_mask`) for visible
    /// foreground entities when anchor frames exist (`anchor_stride >= 2`).
    #[serde(default = "default_true")]
    pub emit_paired_refs: bool,
    /// Deterministic RNG seed for patch masking and 3D micro-detail phase.
    #[serde(default)]
    pub seed: u64,
}

fn default_anchor_stride() -> u32 {
    2
}
fn default_nearest_anchors() -> u32 {
    2
}
fn default_keep_ratio() -> f64 {
    0.75
}
fn default_patch_px() -> u32 {
    16
}
fn default_micro_detail() -> f32 {
    0.18
}

impl Default for EpisodeHoldoutSpec {
    fn default() -> Self {
        Self {
            anchor_stride: default_anchor_stride(),
            nearest_anchors: default_nearest_anchors(),
            keep_ratio: default_keep_ratio(),
            patch: default_patch_px(),
            micro_detail_strength: default_micro_detail(),
            emit_paired_refs: true,
            seed: 0,
        }
    }
}

pub(super) struct OwnedHoldoutFrame {
    pub(super) footage_rgb: Vec<f32>,
    pub(super) footage_alpha: Vec<f32>,
    pub(super) precision: Vec<f32>,
    pub(super) anisotropy: Vec<f32>,
    pub(super) residual: Vec<f32>,
    pub(super) obs_count: Vec<u16>,
    pub(super) target_rgb: Vec<f32>,
    pub(super) obs_source_frame: Vec<i32>,
    pub(super) exposure_mask: Vec<u8>,
}

pub(super) struct OwnedPairedRef {
    pub(super) entity_id: u32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) ref_rgb: Vec<f32>,
    pub(super) ref_canonical_xyz: Vec<f32>,
    pub(super) ref_mask: Vec<u8>,
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Deterministic 3D rest-frame canonical procedural micro-detail separating `target_rgb` from the
/// coarse Layer 1+2 shading base while remaining strictly consistent across all viewpoints/frames.
fn synthesize_canonical_target_rgb(frame: &CameraAovFrame, strength: f32, seed: u64) -> Vec<f32> {
    let n_px = (frame.width as usize) * (frame.height as usize);
    if !(strength > 1e-6 && strength.is_finite()) {
        return frame.rgb.clone();
    }
    let direct = frame.direct_radiance_slice();
    let has_ind = frame.has_decomposed_indirect();
    let mut out = frame.rgb.clone();
    for i in 0..n_px {
        let eid = frame.entity_id[i];
        if eid == 0 {
            continue;
        }
        let cx = frame.canonical_xyz[3 * i];
        let cy = frame.canonical_xyz[3 * i + 1];
        let cz = frame.canonical_xyz[3 * i + 2];
        if !(cx.is_finite() && cy.is_finite() && cz.is_finite()) {
            continue;
        }
        let h = splitmix64(seed ^ (u64::from(eid).wrapping_mul(0x517c_c1b7_2722_0a95)));
        let f1 = 18.0 + ((h & 0xff) as f32) * (18.0 / 255.0);
        let f2 = 34.0 + (((h >> 8) & 0xff) as f32) * (24.0 / 255.0);
        let ph = (((h >> 16) & 0xffff) as f32) * (std::f32::consts::TAU / 65535.0);
        let wave = 0.65 * (f1 * cx + 0.5 * f1 * cy + ph).sin() * (f1 * cz - 0.35 * f1 * cx).cos()
            + 0.35 * (f2 * (cx + 0.7 * cy + cz) + 2.0 * ph).sin();
        let tints = [
            0.90 + 0.20 * ((((h >> 32) & 0xff) as f32) / 255.0),
            0.90 + 0.20 * ((((h >> 40) & 0xff) as f32) / 255.0),
            0.90 + 0.20 * ((((h >> 48) & 0xff) as f32) / 255.0),
        ];

        for (c, &tint_c) in tints.iter().enumerate() {
            let m = (1.0 + strength * tint_c * wave).clamp(0.55, 1.45);
            let idx3 = 3 * i + c;
            if has_ind {
                let d_c = direct[idx3];
                let ind_d = frame.indirect_diffuse.as_deref().map_or(0.0, |v| v[idx3]);
                let ind_s = frame.indirect_specular.as_deref().map_or(0.0, |v| v[idx3]);
                let sss_c = frame.sss_radiance.as_deref().map_or(0.0, |v| v[idx3]);
                let vol_c = frame.volume_radiance.as_deref().map_or(0.0, |v| v[idx3]);
                out[idx3] = ((d_c + ind_d) * m + ind_s + sss_c + vol_c).max(0.0);
            } else {
                out[idx3] = (frame.rgb[idx3] * m).max(0.0);
            }
        }
    }
    out
}

struct SimView {
    w: usize,
    h: usize,
    eye: [f64; 3],
    right: [f64; 3],
    down: [f64; 3],
    forward: [f64; 3],
    focal_px: f64,
    cx: f64,
    cy: f64,
    aspect: f64,
    camera: EpistemicCamera,
}

impl SimView {
    fn from_frame(f: &CameraAovFrame) -> Self {
        let w = f.width.max(1) as usize;
        let h = f.height.max(1) as usize;
        let fov_rad = f.fov_y_deg.clamp(5.0, 160.0).to_radians();
        let focal_norm = 0.5 / (0.5 * fov_rad).tan();
        let focal_px = focal_norm * (h as f64);
        let aspect = (w as f64) / (h as f64);
        let eye = f.camera_pose.trans;
        let right = f.camera_pose.rot.rotate_vec([1.0, 0.0, 0.0]);
        let down = f.camera_pose.rot.rotate_vec([0.0, 1.0, 0.0]);
        let forward = f.camera_pose.rot.rotate_vec([0.0, 0.0, 1.0]);
        Self {
            w,
            h,
            eye,
            right,
            down,
            forward,
            focal_px,
            cx: 0.5 * (w as f64),
            cy: 0.5 * (h as f64),
            aspect,
            camera: EpistemicCamera {
                eye,
                right,
                down,
                forward,
                focal: focal_norm,
                center: (0.5 * aspect, 0.5),
                height: 1.0,
            },
        }
    }

    fn project(&self, p_world: [f64; 3]) -> Option<(f64, f64, f64)> {
        let d = sub3(p_world, self.eye);
        let ahead = dot3(d, self.forward);
        if !(ahead > 1e-4 && ahead.is_finite()) {
            return None;
        }
        let x = self.cx + self.focal_px * dot3(d, self.right) / ahead;
        let y = self.cy + self.focal_px * dot3(d, self.down) / ahead;
        Some((x, y, ahead))
    }

    fn world_normal(&self, f: &CameraAovFrame, idx: usize) -> Option<[f64; 3]> {
        let nx = f64::from(f.normals_cam[3 * idx]);
        let ny = f64::from(f.normals_cam[3 * idx + 1]);
        let nz = f64::from(f.normals_cam[3 * idx + 2]);
        if !(nx.is_finite() && ny.is_finite() && nz.is_finite()) {
            return None;
        }
        let n = [0, 1, 2].map(|k| nx * self.right[k] + ny * self.down[k] + nz * self.forward[k]);
        let len = dot3(n, n).sqrt();
        (len > 1e-9).then(|| n.map(|v| v / len))
    }

    fn sight_weight(
        &self,
        p_world: [f64; 3],
        n_world: [f64; 3],
        x: f64,
        y: f64,
        ahead: f64,
    ) -> f64 {
        let to_eye_raw = sub3(self.eye, p_world);
        let reach = dot3(to_eye_raw, to_eye_raw).sqrt().max(1e-12);
        let facing = dot3(n_world, to_eye_raw.map(|v| v / reach)).abs();
        footprint_weight(
            facing,
            border_weight(x / (self.w as f64), y / (self.h as f64)),
            ahead,
        )
    }
}

type PointPairs = (Vec<[f64; 3]>, Vec<[f64; 3]>);

fn fit_frame_entities(f: &CameraAovFrame) -> HashMap<u32, Sim3> {
    let n_px = (f.width as usize) * (f.height as usize);
    let mut by_id: HashMap<u32, PointPairs> = HashMap::new();
    for i in 0..n_px {
        let eid = f.entity_id[i];
        if eid == 0 {
            continue;
        }
        let c = [
            f64::from(f.canonical_xyz[3 * i]),
            f64::from(f.canonical_xyz[3 * i + 1]),
            f64::from(f.canonical_xyz[3 * i + 2]),
        ];
        let w = [
            f64::from(f.world_xyz[3 * i]),
            f64::from(f.world_xyz[3 * i + 1]),
            f64::from(f.world_xyz[3 * i + 2]),
        ];
        if c.iter().all(|v| v.is_finite()) && w.iter().all(|v| v.is_finite()) {
            let entry = by_id.entry(eid).or_default();
            entry.0.push(c);
            entry.1.push(w);
        }
    }
    by_id
        .into_iter()
        .filter_map(|(eid, (from, to))| {
            let step = from.len().div_ceil(2048).max(1);
            let f_sub: Vec<[f64; 3]> = from.into_iter().step_by(step).collect();
            let t_sub: Vec<[f64; 3]> = to.into_iter().step_by(step).collect();
            Sim3::align_points(&f_sub, &t_sub).map(|fit| (eid, fit))
        })
        .collect()
}

fn sample_entity_bilinear(
    rgb: &[f32],
    entity_id: &[u32],
    w: usize,
    h: usize,
    eid: u32,
    ax: f64,
    ay: f64,
) -> [f64; 3] {
    let fx = (ax - 0.5).clamp(0.0, (w.saturating_sub(1)) as f64);
    let fy = (ay - 0.5).clamp(0.0, (h.saturating_sub(1)) as f64);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - (x0 as f64);
    let ty = fy - (y0 as f64);
    let taps = [
        (x0, y0, (1.0 - tx) * (1.0 - ty)),
        (x1, y0, tx * (1.0 - ty)),
        (x0, y1, (1.0 - tx) * ty),
        (x1, y1, tx * ty),
    ];
    let mut acc = [0.0f64; 3];
    let mut w_sum = 0.0f64;
    for (tx_i, ty_i, wt) in taps {
        let idx = ty_i * w + tx_i;
        if entity_id[idx] == eid && wt > 0.0 {
            acc[0] += f64::from(rgb[3 * idx]) * wt;
            acc[1] += f64::from(rgb[3 * idx + 1]) * wt;
            acc[2] += f64::from(rgb[3 * idx + 2]) * wt;
            w_sum += wt;
        }
    }
    if w_sum > 1e-12 {
        [acc[0] / w_sum, acc[1] / w_sum, acc[2] / w_sum]
    } else {
        let cx = (ax as usize).min(w - 1);
        let cy = (ay as usize).min(h - 1);
        let idx = cy * w + cx;
        [
            f64::from(rgb[3 * idx]),
            f64::from(rgb[3 * idx + 1]),
            f64::from(rgb[3 * idx + 2]),
        ]
    }
}

pub(super) struct BuiltHoldout {
    pub(super) frames: Vec<OwnedHoldoutFrame>,
    pub(super) is_target: Vec<bool>,
    pub(super) manifest: CrossTimeHoldout,
    pub(super) paired_refs: Vec<OwnedPairedRef>,
    pub(super) preserve_min_precision: f64,
}

pub(super) fn build_sim_holdout(
    frames: &[CameraAovFrame],
    spec: &EpisodeHoldoutSpec,
) -> Result<BuiltHoldout> {
    let n_frames = frames.len();
    if n_frames < 2 {
        return Err(EngineError::msg(
            "cross-time holdout requires at least 2 frames in an episode",
        ));
    }
    let w = frames[0].width as usize;
    let h = frames[0].height as usize;
    let n_px = w * h;
    let keep_ratio = spec.keep_ratio.clamp(0.0, 1.0);
    let patch = spec.patch.max(1) as usize;
    let nearest = spec.nearest_anchors.max(1) as usize;

    let mut is_target = vec![true; n_frames];
    let mut anchor_list: Vec<usize> = Vec::new();
    if spec.anchor_stride >= 2 {
        let stride = spec.anchor_stride as usize;
        for (i, slot) in is_target.iter_mut().enumerate() {
            if i % stride == 0 {
                *slot = false;
                anchor_list.push(i);
            }
        }
        if anchor_list.is_empty() {
            is_target[0] = false;
            anchor_list.push(0);
        }
        if is_target.iter().all(|&t| !t) {
            is_target[n_frames - 1] = true;
            anchor_list.retain(|&a| a != n_frames - 1);
        }
    }

    let targets_rgb: Vec<Vec<f32>> = frames
        .iter()
        .map(|f| synthesize_canonical_target_rgb(f, spec.micro_detail_strength, spec.seed))
        .collect();
    let views: Vec<SimView> = frames.iter().map(SimView::from_frame).collect();
    let fits: Vec<HashMap<u32, Sim3>> = frames.iter().map(fit_frame_entities).collect();

    let mut holdout_targets: Vec<HoldoutTarget> = Vec::new();
    let mut owned_frames: Vec<OwnedHoldoutFrame> = Vec::with_capacity(n_frames);

    for t in 0..n_frames {
        let cur = &frames[t];
        let view_t = &views[t];
        if !is_target[t] {
            let mut footage_rgb = vec![0.0f32; n_px * 3];
            let mut footage_alpha = vec![0.0f32; n_px];
            let mut precision = vec![0.0f32; n_px];
            let mut anisotropy = vec![0.0f32; n_px * 3];
            let mut obs_count = vec![0u16; n_px];
            let mut obs_source_frame = vec![-1i32; n_px];
            for idx in 0..n_px {
                if cur.entity_id[idx] == 0 || !cur.depth[idx].is_finite() {
                    continue;
                }
                let p_w = [
                    f64::from(cur.world_xyz[3 * idx]),
                    f64::from(cur.world_xyz[3 * idx + 1]),
                    f64::from(cur.world_xyz[3 * idx + 2]),
                ];
                let Some(n_w) = view_t.world_normal(cur, idx) else {
                    continue;
                };
                let Some((x, y, ahead)) = view_t.project(p_w) else {
                    continue;
                };
                let wt = view_t.sight_weight(p_w, n_w, x, y, ahead) as f32;
                if !(wt > 0.0 && wt.is_finite()) {
                    continue;
                }
                footage_rgb[3 * idx..3 * idx + 3]
                    .copy_from_slice(&targets_rgb[t][3 * idx..3 * idx + 3]);
                footage_alpha[idx] = 1.0;
                precision[idx] = wt;
                anisotropy[3 * idx] = wt;
                anisotropy[3 * idx + 2] = wt;
                obs_count[idx] = 1;
                obs_source_frame[idx] = t as i32;
            }
            owned_frames.push(OwnedHoldoutFrame {
                footage_rgb,
                footage_alpha,
                precision,
                anisotropy,
                residual: vec![0.0f32; n_px],
                obs_count,
                target_rgb: targets_rgb[t].clone(),
                obs_source_frame,
                exposure_mask: vec![255u8; n_px],
            });
            continue;
        }

        let mut anchors: Vec<usize> = if spec.anchor_stride >= 2 {
            let mut cand = anchor_list.clone();
            cand.sort_by_key(|&a| (a.abs_diff(t), a));
            cand.truncate(nearest);
            cand.sort_unstable();
            cand
        } else {
            let lo = t.saturating_sub(nearest);
            let hi = (t + nearest + 1).min(n_frames);
            (lo..hi).filter(|&s| s != t).collect()
        };
        if anchors.is_empty() {
            anchors.push(if t > 0 { t - 1 } else { 1 });
        }
        holdout_targets.push(HoldoutTarget {
            frame: t as u32,
            anchors: anchors.iter().map(|&a| a as u32).collect(),
        });

        let mut footage_rgb = vec![0.0f32; n_px * 3];
        let mut footage_alpha = vec![0.0f32; n_px];
        let mut precision = vec![0.0f32; n_px];
        let mut anisotropy = vec![0.0f32; n_px * 3];
        let mut residual = vec![0.0f32; n_px];
        let mut obs_count = vec![0u16; n_px];
        let mut obs_source_frame = vec![-1i32; n_px];
        let mut exposure_mask = vec![0u8; n_px];

        let mut samples: Vec<([f64; 3], f64)> = Vec::with_capacity(anchors.len());
        let mut metrics: Vec<[f64; 3]> = Vec::with_capacity(anchors.len());
        let mut sources: Vec<i32> = Vec::with_capacity(anchors.len());
        let mut eff_w: Vec<f64> = Vec::with_capacity(anchors.len());

        let dr_dx = view_t.right.map(|v| v / view_t.focal_px);
        let dr_dy = view_t.down.map(|v| v / view_t.focal_px);

        for py in 0..h {
            let patch_y = (py / patch) as u64;
            for px in 0..w {
                let idx = py * w + px;
                let patch_x = (px / patch) as u64;
                let h_val = splitmix64(
                    spec.seed
                        ^ ((t as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                        ^ (patch_y << 32)
                        ^ patch_x,
                );
                let u = ((h_val >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                let exposed = keep_ratio >= 1.0 || u < keep_ratio;
                exposure_mask[idx] = if exposed { 255 } else { 0 };
                if !exposed {
                    continue;
                }
                let eid = cur.entity_id[idx];
                let d_cur = f64::from(cur.depth[idx]);
                if eid == 0 || !(d_cur > 1e-4 && d_cur.is_finite()) {
                    continue;
                }
                let p_here = [
                    f64::from(cur.world_xyz[3 * idx]),
                    f64::from(cur.world_xyz[3 * idx + 1]),
                    f64::from(cur.world_xyz[3 * idx + 2]),
                ];
                if !p_here.iter().all(|v| v.is_finite()) {
                    continue;
                }
                let Some(n_here) = view_t.world_normal(cur, idx) else {
                    continue;
                };
                let rest_opt = {
                    let c = [
                        f64::from(cur.canonical_xyz[3 * idx]),
                        f64::from(cur.canonical_xyz[3 * idx + 1]),
                        f64::from(cur.canonical_xyz[3 * idx + 2]),
                    ];
                    c.iter().all(|v| v.is_finite()).then_some(c)
                };
                let ray = sub3(p_here, view_t.eye).map(|v| v / d_cur);
                let tangents = ray_plane_differential(d_cur, ray, dr_dx, dr_dy, n_here);

                samples.clear();
                metrics.clear();
                sources.clear();

                for &s in &anchors {
                    let anc = &frames[s];
                    let view_s = &views[s];
                    let moved = match (fits[t].get(&eid), fits[s].get(&eid)) {
                        (Some(now), Some(then)) => Some((now, then)),
                        _ => None,
                    };
                    let p_there = match (rest_opt, moved) {
                        (Some(rest), Some((now, then))) => {
                            let delta = sub3(then.apply_point(rest), now.apply_point(rest));
                            add3(p_here, delta)
                        }
                        _ => p_here,
                    };
                    let Some((ax, ay, ahead)) = view_s.project(p_there) else {
                        continue;
                    };
                    if !(ax >= 0.0 && ay >= 0.0 && ax < w as f64 && ay < h as f64) {
                        continue;
                    }
                    let col = ax as usize;
                    let row = ay as usize;
                    let aidx = row * w + col;
                    if anc.entity_id[aidx] != eid {
                        continue;
                    }
                    let footprint = ahead / view_s.focal_px;
                    let near = 0.02 * ahead + 3.0 * footprint;
                    if (f64::from(anc.depth[aidx]) - ahead).abs() > near {
                        continue;
                    }
                    if let Some(rest) = rest_opt {
                        let ac = [
                            f64::from(anc.canonical_xyz[3 * aidx]),
                            f64::from(anc.canonical_xyz[3 * aidx + 1]),
                            f64::from(anc.canonical_xyz[3 * aidx + 2]),
                        ];
                        if ac.iter().all(|v| v.is_finite()) {
                            let d_rest = sub3(rest, ac);
                            if dot3(d_rest, d_rest).sqrt() > near * 1.5 {
                                continue;
                            }
                        }
                    }
                    let Some(n_anc) = view_s.world_normal(anc, aidx) else {
                        continue;
                    };
                    let wt = view_s.sight_weight(p_there, n_anc, ax, ay, ahead);
                    if !(wt > 0.0 && wt.is_finite()) {
                        continue;
                    }
                    let colour =
                        sample_entity_bilinear(&targets_rgb[s], &anc.entity_id, w, h, eid, ax, ay);
                    let metric = tangents
                        .map(|(across, down)| match moved {
                            Some((now, then)) => {
                                let back = now.inverse();
                                (
                                    then.apply_vec(back.apply_vec(across)),
                                    then.apply_vec(back.apply_vec(down)),
                                )
                            }
                            None => (across, down),
                        })
                        .and_then(|(across, down)| {
                            camera_pullback_jacobian(
                                &view_s.camera,
                                p_there,
                                across,
                                down,
                                (w, h),
                                (1, 1),
                                view_s.aspect,
                            )
                        })
                        .map_or([0.0; 3], metric_from_jacobian);
                    samples.push((colour, wt));
                    metrics.push(metric);
                    sources.push(s as i32);
                }

                if samples.is_empty() {
                    continue;
                }
                let fused = fuse_multiview_huber(&samples, &mut eff_w);
                let prec_f = fused.precision as f32;
                if !(prec_f > 0.0 && prec_f.is_finite()) {
                    continue;
                }
                let g_acc = clamp_metric_f32(accumulate_metric(metrics.iter().copied(), &eff_w));
                let mut best_src = sources[0];
                let mut best_w = eff_w.first().copied().unwrap_or(0.0);
                for (&src, &ew) in sources.iter().zip(eff_w.iter()) {
                    if ew > best_w {
                        best_w = ew;
                        best_src = src;
                    }
                }
                footage_rgb[3 * idx] = fused.rgb[0] as f32;
                footage_rgb[3 * idx + 1] = fused.rgb[1] as f32;
                footage_rgb[3 * idx + 2] = fused.rgb[2] as f32;
                footage_alpha[idx] = 1.0;
                precision[idx] = prec_f;
                anisotropy[3 * idx..3 * idx + 3].copy_from_slice(&g_acc);
                residual[idx] = fused.residual_rms as f32;
                obs_count[idx] = samples.len().min(usize::from(u16::MAX)) as u16;
                obs_source_frame[idx] = best_src;
            }
        }

        owned_frames.push(OwnedHoldoutFrame {
            footage_rgb,
            footage_alpha,
            precision,
            anisotropy,
            residual,
            obs_count,
            target_rgb: targets_rgb[t].clone(),
            obs_source_frame,
            exposure_mask,
        });
    }

    let mut paired_refs: Vec<OwnedPairedRef> = Vec::new();
    if spec.emit_paired_refs && !anchor_list.is_empty() {
        let ref_fi = anchor_list[0];
        let anc = &frames[ref_fi];
        let mut counts: HashMap<u32, usize> = HashMap::new();
        for &eid in &anc.entity_id {
            if eid >= 2 {
                *counts.entry(eid).or_insert(0) += 1;
            }
        }
        let mut ranked: Vec<(u32, usize)> = counts.into_iter().filter(|&(_, c)| c >= 16).collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(4);
        for (eid, _) in ranked {
            let mut ref_canon = vec![f32::NAN; n_px * 3];
            let mut ref_mask = vec![0u8; n_px];
            for i in 0..n_px {
                if anc.entity_id[i] == eid
                    && anc.canonical_xyz[3 * i].is_finite()
                    && anc.canonical_xyz[3 * i + 1].is_finite()
                    && anc.canonical_xyz[3 * i + 2].is_finite()
                {
                    ref_canon[3 * i..3 * i + 3]
                        .copy_from_slice(&anc.canonical_xyz[3 * i..3 * i + 3]);
                    ref_mask[i] = 255;
                }
            }
            paired_refs.push(OwnedPairedRef {
                entity_id: eid,
                width: anc.width,
                height: anc.height,
                ref_rgb: targets_rgb[ref_fi].clone(),
                ref_canonical_xyz: ref_canon,
                ref_mask,
            });
        }
    }

    // Calibrate `preserve_observed_min_precision` to the episode's observed precision scale
    // (1 / ahead^2) by taking the median positive target-frame precision, so every scene exercises
    // both hard-locked and soft-weighted epistemic regimes regardless of camera distance.
    let mut pos_precs: Vec<f32> = owned_frames
        .iter()
        .zip(&is_target)
        .filter(|&(_, &tgt)| tgt)
        .flat_map(|(hf, _)| hf.precision.iter().copied())
        .filter(|&p| p > 0.0 && p.is_finite())
        .collect();
    let preserve_min_precision = if pos_precs.is_empty() {
        0.5
    } else {
        let mid = pos_precs.len() / 2;
        let (_, med, _) = pos_precs.select_nth_unstable_by(mid, f32::total_cmp);
        f64::from(*med).max(1e-6)
    };

    let manifest = CrossTimeHoldout {
        targets: holdout_targets,
        target_tensor: "target_rgb".to_owned(),
        source_tensor: "obs_source_frame".to_owned(),
        exposure: PartialExposure {
            method: "patches".to_owned(),
            keep_ratio,
            mask_tensor: Some("exposure_mask".to_owned()),
            seed: spec.seed,
        },
        observation_version: HOLDOUT_OBSERVATION_VERSION,
    };
    Ok(BuiltHoldout {
        frames: owned_frames,
        is_target,
        manifest,
        paired_refs,
        preserve_min_precision,
    })
}

/// Frame-scoped camera optics & directional light overrides driven by `ControlAnnotation` ports.
#[derive(Clone, Debug, Default)]
pub(crate) struct EnvAnnotationOverrides {
    pub camera_fov_y_deg: Vec<Option<f64>>,
    pub camera_exposure_ev: Vec<Option<f64>>,
    pub camera_aperture_fstop: Vec<Option<f64>>,
    pub light_dir: Option<[f64; 3]>,
    pub light_color: Option<[f64; 3]>,
    pub light_intensity: Option<f64>,
}

impl EnvAnnotationOverrides {
    pub(crate) fn reset_for_frame(&mut self, n_cams: usize) {
        self.camera_fov_y_deg.resize(n_cams, None);
        self.camera_fov_y_deg.fill(None);
        self.camera_exposure_ev.resize(n_cams, None);
        self.camera_exposure_ev.fill(None);
        self.camera_aperture_fstop.resize(n_cams, None);
        self.camera_aperture_fstop.fill(None);
        self.light_dir = None;
        self.light_color = None;
        self.light_intensity = None;
    }

    #[inline]
    pub(crate) fn camera_fov(&self, ci: usize, base_fov: f64) -> f64 {
        self.camera_fov_y_deg
            .get(ci)
            .copied()
            .flatten()
            .filter(|v| v.is_finite() && *v > 1.0 && *v < 175.0)
            .unwrap_or(base_fov)
    }

    #[inline]
    pub(crate) fn camera_exposure_gain(&self, ci: usize) -> f32 {
        let ev = self
            .camera_exposure_ev
            .get(ci)
            .copied()
            .flatten()
            .filter(|v| v.is_finite());
        let ap = self
            .camera_aperture_fstop
            .get(ci)
            .copied()
            .flatten()
            .filter(|v| v.is_finite() && *v > 0.1);
        let ev_gain = ev.map_or(1.0, |e| 2.0_f64.powf(e.clamp(-12.0, 12.0)));
        // Relative to nominal f/2.8 reference aperture: luminance ~ (2.8 / N)^2.
        let ap_gain = ap.map_or(1.0, |f| (2.8 / f.clamp(0.5, 64.0)).powi(2));
        (ev_gain * ap_gain).clamp(1e-4, 1e4) as f32
    }

    pub(crate) fn apply_camera_exposure(&self, ci: usize, frame: &mut CameraAovFrame) {
        let gain = self.camera_exposure_gain(ci);
        if (gain - 1.0).abs() <= 1e-6 {
            return;
        }
        for c in &mut frame.rgb {
            *c = (*c * gain).max(0.0);
        }
        if let Some(ref mut d) = frame.direct_rgb {
            for c in d {
                *c = (*c * gain).max(0.0);
            }
        }
        if let Some(ref mut v) = frame.indirect_diffuse {
            for c in v {
                *c = (*c * gain).max(0.0);
            }
        }
        if let Some(ref mut v) = frame.indirect_specular {
            for c in v {
                *c = (*c * gain).max(0.0);
            }
        }
        if let Some(ref mut v) = frame.volume_radiance {
            for c in v {
                *c = (*c * gain).max(0.0);
            }
        }
        if let Some(ref mut v) = frame.sss_radiance {
            for c in v {
                *c = (*c * gain).max(0.0);
            }
        }
    }
}

/// Apply Flicks-indexed [`ControlAnnotation`] streams targeting `Articulation` actuators
/// (`joint_torque`, `joint_target`, `action`), `Camera` (`se3_pose`, `fov`, `exposure`,
/// `aperture`), `Light` (`light`, `light_dir`, `light_intensity`, `light_color`), and
/// `AcousticMic`/`Lidar`/`Imu` (`se3_pose`).
pub(super) fn apply_annotation_controls(
    env: &mut super::SimEnv,
    frame_start_flicks: i64,
    frame_span: i64,
) {
    use gauge_sim::port_hamiltonian::{evaluate_annotation_at_flicks, EvaluatedAnnotation};

    let n_cams = env.spec.cameras.len();
    env.camera_pose_overrides.resize(n_cams, None);
    env.camera_pose_overrides.fill(None);
    env.annotation_overrides.reset_for_frame(n_cams);
    if let Some(ref mut rig) = env.sensor_rig {
        rig.sensor_pose_overrides.clear();
    }
    if env.spec.annotations.is_empty() {
        return;
    }
    for ann in &env.spec.annotations {
        let Some(ev) = evaluate_annotation_at_flicks(ann, frame_start_flicks, frame_span) else {
            continue;
        };
        if ann.domain == env.primary_articulation_id {
            apply_articulation_annotation(&mut env.articulation, &ann.port, &ev);
        } else if let Some(extra) = env
            .extra_articulations
            .iter_mut()
            .find(|a| a.id == ann.domain)
        {
            apply_articulation_annotation(&mut extra.domain, &ann.port, &ev);
        } else if matches!(ann.port.as_str(), "se3_pose" | "pose")
            && let EvaluatedAnnotation::Se3 { pose, .. } = ev
        {
            if let Some(ci) = env.spec.cameras.iter().position(|c| c.name == ann.domain) {
                env.camera_pose_overrides[ci] = Some(super::gl_pose_to_opencv_cam(pose));
            } else if let Some(ref mut rig) = env.sensor_rig {
                rig.sensor_pose_overrides.insert(ann.domain.clone(), pose);
            }
        } else if let Some(ci) = env.spec.cameras.iter().position(|c| c.name == ann.domain) {
            match ann.port.as_str() {
                "fov" | "fov_y" | "fov_y_deg" => {
                    let v = ev.as_scalar();
                    if v.is_finite() && v > 1.0 && v < 175.0 {
                        env.annotation_overrides.camera_fov_y_deg[ci] = Some(v);
                    }
                }
                "exposure" | "exposure_ev" | "ev" => {
                    let v = ev.as_scalar();
                    if v.is_finite() {
                        env.annotation_overrides.camera_exposure_ev[ci] = Some(v);
                    }
                }
                "aperture" | "f_stop" | "fstop" => {
                    let v = ev.as_scalar();
                    if v.is_finite() && v > 0.1 {
                        env.annotation_overrides.camera_aperture_fstop[ci] = Some(v);
                    }
                }
                "optics" | "camera" => {
                    if let Some(v) = ev
                        .get_field("fov", usize::MAX)
                        .or_else(|| ev.get_field("fov_y_deg", usize::MAX))
                        .filter(|v| v.is_finite() && *v > 1.0 && *v < 175.0)
                    {
                        env.annotation_overrides.camera_fov_y_deg[ci] = Some(v);
                    }
                    if let Some(v) = ev
                        .get_field("exposure", usize::MAX)
                        .or_else(|| ev.get_field("ev", usize::MAX))
                        .filter(|v| v.is_finite())
                    {
                        env.annotation_overrides.camera_exposure_ev[ci] = Some(v);
                    }
                    if let Some(v) = ev
                        .get_field("aperture", usize::MAX)
                        .or_else(|| ev.get_field("f_stop", usize::MAX))
                        .filter(|v| v.is_finite() && *v > 0.1)
                    {
                        env.annotation_overrides.camera_aperture_fstop[ci] = Some(v);
                    }
                }
                _ => {}
            }
        } else {
            apply_light_annotation(&mut env.annotation_overrides, &ann.domain, &ann.port, &ev);
        }
    }
}

fn apply_light_annotation(
    ov: &mut EnvAnnotationOverrides,
    domain: &str,
    port: &str,
    ev: &gauge_sim::port_hamiltonian::EvaluatedAnnotation,
) {
    let is_light_domain = matches!(
        domain.to_ascii_lowercase().as_str(),
        "light" | "key_light" | "sun" | "world" | "env"
    ) || port.starts_with("light");
    if !is_light_domain {
        return;
    }
    match port {
        "light_intensity" | "intensity" => {
            let v = ev.as_scalar();
            if v.is_finite() && v >= 0.0 {
                ov.light_intensity = Some(v);
            }
        }
        "enabled" | "light_enabled" => {
            if ev.as_scalar() <= 0.0 {
                ov.light_intensity = Some(0.0);
            }
        }
        "light_dir" | "direction" => {
            let v = ev.to_vec();
            if v.len() >= 3 && v[..3].iter().all(|x| x.is_finite()) {
                ov.light_dir = Some(super::normalize_or([v[0], v[1], v[2]], [0.45, 0.82, 0.35]));
            }
        }
        "light_color" | "color" => {
            let v = ev.to_vec();
            if v.len() >= 3 && v[..3].iter().all(|x| x.is_finite() && *x >= 0.0) {
                ov.light_color = Some([v[0], v[1], v[2]]);
            }
        }
        "light" => {
            let f = |k| ev.get_field(k, usize::MAX).filter(|v| v.is_finite());
            if let Some(v) = f("intensity").filter(|v| *v >= 0.0) {
                ov.light_intensity = Some(v);
            } else if let gauge_sim::port_hamiltonian::EvaluatedAnnotation::Scalar(v) = *ev
                && v.is_finite()
                && v >= 0.0
            {
                ov.light_intensity = Some(v);
            }
            if let (Some(dx), Some(dy), Some(dz)) = (
                f("dx").or_else(|| f("x")),
                f("dy").or_else(|| f("y")),
                f("dz").or_else(|| f("z")),
            ) {
                ov.light_dir = Some(super::normalize_or([dx, dy, dz], [0.45, 0.82, 0.35]));
            }
            if let (Some(r), Some(g), Some(b)) = (f("r"), f("g"), f("b")) {
                ov.light_color = Some([r.max(0.0), g.max(0.0), b.max(0.0)]);
            }
        }
        _ => {}
    }
}

fn apply_articulation_annotation(
    art: &mut gauge_sim::articulation::ArticulationState,
    port: &str,
    ev: &gauge_sim::port_hamiltonian::EvaluatedAnnotation,
) {
    let vs = ev.to_vec();
    let pick = |i: usize| -> Option<f64> {
        if vs.len() == 1 {
            vs.first().copied()
        } else {
            vs.get(i).copied()
        }
    };
    match port {
        "joint_torque" | "torque" => {
            for (i, act) in art.actuators.iter_mut().enumerate() {
                if let Some(tau) = pick(i).filter(|v| v.is_finite()) {
                    act.kp = 0.0;
                    act.kd = 0.0;
                    act.feedforward_tau += tau;
                    if act.max_effort <= 0.0 {
                        act.max_effort = 150.0;
                    }
                }
            }
        }
        "joint_target" | "q_target" | "action" => {
            for (i, act) in art.actuators.iter_mut().enumerate() {
                if let Some(q) = pick(i).filter(|v| v.is_finite()) {
                    act.target_q = q;
                    if act.kp <= 0.0 {
                        act.kp = 120.0;
                        act.kd = 18.0;
                        act.max_effort = 150.0;
                    }
                }
            }
        }
        "pd" | "pd_target" => {
            let kp_ov = ev.get_field("kp", usize::MAX).filter(|v| v.is_finite());
            let kd_ov = ev.get_field("kd", usize::MAX).filter(|v| v.is_finite());
            let q_ov = ev
                .get_field("q", usize::MAX)
                .or_else(|| ev.get_field("target_q", usize::MAX))
                .filter(|v| v.is_finite());
            for (i, act) in art.actuators.iter_mut().enumerate() {
                if let Some(q) = q_ov.or_else(|| pick(i)).filter(|v| v.is_finite()) {
                    act.target_q = q;
                }
                if let Some(kp) = kp_ov {
                    act.kp = kp.max(0.0);
                } else if act.kp <= 0.0 {
                    act.kp = 120.0;
                }
                if let Some(kd) = kd_ov {
                    act.kd = kd.max(0.0);
                } else if act.kd <= 0.0 {
                    act.kd = 18.0;
                }
                if act.max_effort <= 0.0 {
                    act.max_effort = 150.0;
                }
            }
        }
        "muscle" | "muscle_activation" => {
            for (i, act) in art.actuators.iter_mut().enumerate() {
                if let Some(a) = pick(i).filter(|v| v.is_finite()) {
                    let max_e = if act.max_effort > 0.0 {
                        act.max_effort
                    } else {
                        150.0
                    };
                    act.max_effort = max_e;
                    act.kp = 0.0;
                    act.kd = 0.0;
                    act.feedforward_tau += a.clamp(-1.0, 1.0) * max_e;
                }
            }
        }
        _ => {}
    }
}

/// Apply frame-0 control annotations during `SimEnv::reset` and sync `prev_*` poses so kinematic
/// `se3_pose` overrides take effect immediately without bogus frame-0 velocity spikes.
pub(super) fn apply_reset_annotations(env: &mut super::SimEnv) {
    if env.spec.annotations.is_empty() {
        return;
    }
    let f_sec = gauge_model::time::FLICKS_PER_SECOND;
    let fps = if env.spec.fps.is_finite() && env.spec.fps > 0.0 {
        env.spec.fps
    } else {
        24.0
    };
    let span0 = (f_sec as f64 / fps).round().max(1.0) as i64;
    apply_annotation_controls(env, 0, span0);
    env.prev_link_poses = env.articulation.link_poses().to_vec();
    env.extra_prev_link_poses = env
        .extra_articulations
        .iter()
        .map(|a| a.domain.link_poses().to_vec())
        .collect();
    env.prev_prop_poses = env.props.iter().map(|b| b.pose).collect();
    env.prev_cam_poses = env.resolved_camera_poses();
}

pub(super) fn apply_policy_actions(env: &mut super::SimEnv, action: &crate::env::EnvAction) -> f64 {
    let mut action_l2 = 0.0;
    let mode = env.spec.action_mode;
    let stiff = env.stiffness_scale;
    let apply_one = |act: &mut gauge_sim::JointActuator, cmd: f64| match mode {
        crate::env::ActionMode::PdTarget { kp, kd, max_effort } => {
            act.kp = kp * stiff;
            act.kd = kd * stiff.sqrt();
            act.target_q = cmd;
            act.target_qd = 0.0;
            act.feedforward_tau = 0.0;
            act.max_effort = max_effort;
        }
        crate::env::ActionMode::Torque { max_effort } => {
            act.kp = 0.0;
            act.kd = 0.0;
            act.target_q = 0.0;
            act.target_qd = 0.0;
            act.feedforward_tau = cmd;
            act.max_effort = max_effort;
        }
    };
    let mut offset = 0usize;
    for act in &mut env.articulation.actuators {
        let cmd = action.values.get(offset).copied().unwrap_or(0.0);
        let cmd = if cmd.is_finite() { cmd } else { 0.0 };
        action_l2 += cmd * cmd;
        apply_one(act, cmd);
        offset += 1;
    }
    for extra in &mut env.extra_articulations {
        if action.values.len() > offset {
            for act in &mut extra.domain.actuators {
                let cmd = action.values.get(offset).copied().unwrap_or(0.0);
                let cmd = if cmd.is_finite() { cmd } else { 0.0 };
                action_l2 += cmd * cmd;
                apply_one(act, cmd);
                offset += 1;
            }
        } else {
            for act in &mut extra.domain.actuators {
                act.feedforward_tau = 0.0;
            }
            offset += extra.domain.actuators.len();
        }
    }
    action_l2.sqrt()
}

pub(super) fn dedup_usd_name(used: &mut std::collections::HashSet<String>, base: String) -> String {
    if used.insert(base.clone()) {
        return base;
    }
    let mut suffix = 1usize;
    loop {
        let cand = format!("{base}_{suffix}");
        if used.insert(cand.clone()) {
            return cand;
        }
        suffix += 1;
    }
}

/// Convert an OpenCV-convention camera pose (`+X` right, `+Y` down, `+Z` forward) into an OpenUSD
/// `UsdGeomCamera` row-vector `matrix4d` (`+X` right, `+Y` up, `-Z` forward) via exact 180° X rotation.
pub(super) fn opencv_pose_to_usd_matrix(pose: gauge_geom::lie::Se3) -> [[f64; 4]; 4] {
    let q = pose.rot;
    // Right-multiply by q_rx(pi) = (w=0, x=1, y=0, z=0): q * r = (-x, w, z, -y) in (w, x, y, z).
    gauge_interchange::usd::UsdTransform::matrix_from_se3(pose.trans, [q.w, q.z, -q.y, -q.x])
}

pub(super) fn is_synthetic_world_root(env: &super::SimEnv) -> bool {
    env.primary_articulation_id == "world_root"
        && env.articulation.q.is_empty()
        && env.rest_robot_geo.point_count() == 0
        && env.articulation.skeleton.name == "world_root"
}

pub(super) fn build_plane_mesh(
    normal: [f64; 3],
    offset: f64,
    half_size: f64,
) -> gauge_geom::geo::GeoTable {
    let n = super::normalize_or(normal, [0.0, 1.0, 0.0]);
    let ref_ax = if n[1].abs() < 0.9 {
        [0.0, 1.0, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let u = super::normalize_or(super::cross3(ref_ax, n), [1.0, 0.0, 0.0]);
    let v = super::cross3(n, u);
    let c = [n[0] * offset, n[1] * offset, n[2] * offset];
    let hs = half_size.max(0.5);
    let mut geo = gauge_geom::geo::GeoTable::new();
    let corners = [(-hs, -hs), (hs, -hs), (hs, hs), (-hs, hs)];
    for (su, sv) in corners {
        let _ = geo.add_point([
            c[0] + su * u[0] + sv * v[0],
            c[1] + su * u[1] + sv * v[1],
            c[2] + su * u[2] + sv * v[2],
        ]);
    }
    let _ = geo.add_polygon(&[0, 1, 2, 3]);
    let _ = geo.compute_normals();
    geo
}

pub(super) type PointsTimeSamples = Vec<(f64, Vec<[f64; 3]>)>;

/// Build an initial surface mesh for an MPM domain and bind each mesh vertex to its up-to-4 nearest
/// frame-0 MPM particles so every baked frame emits true non-rigid `points.timeSamples`.
pub(super) fn build_mpm_deforming_mesh(
    mpm_frames: &[(f64, Vec<[f64; 3]>)],
    init_geo: gauge_geom::geo::GeoTable,
) -> (gauge_geom::geo::GeoTable, PointsTimeSamples) {
    let Some((_, p0)) = mpm_frames.first() else {
        return (init_geo, Vec::new());
    };
    if p0.is_empty() || init_geo.positions.is_empty() {
        return (init_geo, Vec::new());
    }
    let k_bind = p0.len().min(4);
    let eps2 = 1e-6;
    let bindings: Vec<Vec<(usize, f64)>> = init_geo
        .positions
        .iter()
        .map(|&v| {
            let mut best: Vec<(usize, f64)> = Vec::with_capacity(k_bind + 1);
            for (pi, &p) in p0.iter().enumerate() {
                let d2 = (v[0] - p[0]).powi(2) + (v[1] - p[1]).powi(2) + (v[2] - p[2]).powi(2);
                if best.len() < k_bind || d2 < best[best.len() - 1].1 {
                    best.push((pi, d2));
                    best.sort_by(|a, b| a.1.total_cmp(&b.1));
                    if best.len() > k_bind {
                        best.pop();
                    }
                }
            }
            let mut w_sum = 0.0;
            let mut out: Vec<(usize, f64)> = best
                .into_iter()
                .map(|(pi, d2)| {
                    let w = 1.0 / (d2 + eps2);
                    w_sum += w;
                    (pi, w)
                })
                .collect();
            let inv = 1.0 / w_sum.max(1e-18);
            for (_, w) in &mut out {
                *w *= inv;
            }
            out
        })
        .collect();
    let samples = mpm_frames
        .iter()
        .map(|(tc, pt)| {
            let pts = init_geo
                .positions
                .iter()
                .zip(&bindings)
                .map(|(&v0, bind)| {
                    let mut disp = [0.0; 3];
                    for &(pi, w) in bind {
                        if let Some(&p_cur) = pt.get(pi) {
                            disp[0] += w * (p_cur[0] - p0[pi][0]);
                            disp[1] += w * (p_cur[1] - p0[pi][1]);
                            disp[2] += w * (p_cur[2] - p0[pi][2]);
                        }
                    }
                    [v0[0] + disp[0], v0[1] + disp[1], v0[2] + disp[2]]
                })
                .collect();
            (*tc, pts)
        })
        .collect();
    (init_geo, samples)
}

/// Minimal backwards FlatBuffers builder for zero-dependency Apache Arrow IPC Stream (V5) emission.
struct Fb {
    buf: Vec<u8>,
}

impl Fb {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(512),
        }
    }
    fn pos(&self) -> usize {
        self.buf.len()
    }
    fn pad(&mut self, align: usize) {
        let rem = self.buf.len() % align;
        if rem != 0 {
            self.buf.resize(self.buf.len() + (align - rem), 0);
        }
    }
    fn push_bytes(&mut self, b: &[u8]) {
        for &byte in b.iter().rev() {
            self.buf.push(byte);
        }
    }
    fn push_u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    fn push_u16(&mut self, v: u16) {
        self.pad(2);
        self.push_bytes(&v.to_le_bytes());
    }
    fn push_i16(&mut self, v: i16) {
        self.pad(2);
        self.push_bytes(&v.to_le_bytes());
    }
    fn push_u32(&mut self, v: u32) {
        self.pad(4);
        self.push_bytes(&v.to_le_bytes());
    }
    fn push_i32(&mut self, v: i32) {
        self.pad(4);
        self.push_bytes(&v.to_le_bytes());
    }
    fn push_i64(&mut self, v: i64) {
        self.pad(8);
        self.push_bytes(&v.to_le_bytes());
    }
    fn push_uoff(&mut self, target: usize) {
        self.pad(4);
        let off = (self.pos() + 4 - target) as u32;
        self.push_bytes(&off.to_le_bytes());
    }
    fn create_string(&mut self, s: &str) -> usize {
        self.pad(4);
        let tail_pad = (4 - ((s.len() + 1) % 4)) % 4;
        self.buf.resize(self.buf.len() + tail_pad, 0);
        self.push_u8(0);
        self.push_bytes(s.as_bytes());
        self.push_u32(s.len() as u32);
        self.pos()
    }
    fn create_uoff_vec(&mut self, items: &[usize]) -> usize {
        self.pad(4);
        for &it in items.iter().rev() {
            self.push_uoff(it);
        }
        self.push_u32(items.len() as u32);
        self.pos()
    }
    fn create_i64_pair_vec(&mut self, pairs: &[(i64, i64)]) -> usize {
        self.pad(8);
        for &(a, b) in pairs.iter().rev() {
            self.push_i64(b);
            self.push_i64(a);
        }
        self.push_u32(pairs.len() as u32);
        self.pos()
    }
    fn finish_table(&mut self, table_start: usize, fields: &[Option<usize>]) -> usize {
        self.pad(4);
        let obj_pos = self.pos() + 4;
        let table_size = (obj_pos - table_start) as u16;
        let vtable_size = (4 + 2 * fields.len()) as u16;
        self.push_i32(0); // placeholder soffset to vtable
        let vtable_end = self.pos();
        for &slot in fields.iter().rev() {
            let rel = slot.map_or(0u16, |p| (obj_pos - p) as u16);
            self.push_u16(rel);
        }
        self.push_u16(table_size);
        self.push_u16(vtable_size);
        let vtable_pos = self.pos();
        let soff = (vtable_pos as i32) - (obj_pos as i32);
        let soff_bytes = soff.to_le_bytes();
        // Reverse order inside `self.buf`: bytes at [obj_pos - 4 .. obj_pos]
        for k in 0..4 {
            self.buf[vtable_end - 4 + k] = soff_bytes[3 - k];
        }
        obj_pos
    }
    fn finalize(mut self, root: usize) -> Vec<u8> {
        self.pad(4);
        if self.buf.len().is_multiple_of(8) {
            self.buf.resize(self.buf.len() + 4, 0);
        }
        self.push_uoff(root);
        self.buf.reverse();
        self.buf
    }
}

fn push_arrow_ipc_message(out: &mut Vec<u8>, fb: &[u8], body: &[u8]) {
    let pad = (8 - (fb.len() % 8)) % 8;
    let meta_len = (fb.len() + pad) as u32;
    out.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    out.extend_from_slice(&meta_len.to_le_bytes());
    out.extend_from_slice(fb);
    out.resize(out.len() + pad, 0);
    out.extend_from_slice(body);
}

fn encode_arrow_schema_msg() -> Vec<u8> {
    let cols: [(&str, bool, Option<bool>); 11] = [
        ("episode_index", false, Some(false)),
        ("seed", false, Some(false)),
        ("id", false, None),
        ("domain", false, None),
        ("port", false, None),
        ("t_flicks", false, Some(true)),
        ("duration_flicks", true, Some(true)),
        ("interpolation", false, None),
        ("origin", false, None),
        ("value", false, None),
        ("tags", false, None),
    ];
    let mut fb = Fb::new();
    let mut field_offs = Vec::with_capacity(cols.len());
    for (name, nullable, int_signed) in cols {
        let name_off = fb.create_string(name);
        let children_off = fb.create_uoff_vec(&[]);
        let (type_id, type_off) = match int_signed {
            Some(signed) => {
                let ts = fb.pos();
                fb.push_i32(64);
                let f_bw = fb.pos();
                fb.push_u8(u8::from(signed));
                let f_sg = fb.pos();
                (2u8, fb.finish_table(ts, &[Some(f_bw), Some(f_sg)]))
            }
            None => {
                let ts = fb.pos();
                (5u8, fb.finish_table(ts, &[]))
            }
        };
        let ts = fb.pos();
        fb.push_uoff(children_off);
        let f_ch = fb.pos();
        fb.push_uoff(type_off);
        let f_ty = fb.pos();
        fb.push_uoff(name_off);
        let f_nm = fb.pos();
        fb.push_u8(type_id);
        let f_tt = fb.pos();
        fb.push_u8(u8::from(nullable));
        let f_nl = fb.pos();
        field_offs.push(fb.finish_table(
            ts,
            &[
                Some(f_nm),
                Some(f_nl),
                Some(f_tt),
                Some(f_ty),
                None,
                Some(f_ch),
            ],
        ));
    }
    let fields_vec = fb.create_uoff_vec(&field_offs);
    let ss = fb.pos();
    fb.push_uoff(fields_vec);
    let f_fields = fb.pos();
    fb.push_i16(0); // Endianness::Little
    let f_end = fb.pos();
    let schema_off = fb.finish_table(ss, &[Some(f_end), Some(f_fields)]);

    let ms = fb.pos();
    fb.push_i64(0);
    let f_bl = fb.pos();
    fb.push_uoff(schema_off);
    let f_hdr = fb.pos();
    fb.push_i16(4); // MetadataVersion::V5
    let f_ver = fb.pos();
    fb.push_u8(1); // MessageHeader::Schema
    let f_ht = fb.pos();
    let msg_off = fb.finish_table(ms, &[Some(f_ver), Some(f_ht), Some(f_hdr), Some(f_bl)]);
    fb.finalize(msg_off)
}

/// Encode Flicks-indexed `AnnotationTable` rows into a standard Apache Arrow IPC Stream (`.arrow`).
pub(super) fn encode_annotations_arrow_ipc(
    rows: &[(usize, u64, &gauge_model::world::ControlAnnotation)],
) -> Vec<u8> {
    let mut out = Vec::new();
    let schema_fb = encode_arrow_schema_msg();
    push_arrow_ipc_message(&mut out, &schema_fb, &[]);

    let n = rows.len() as i64;
    let mut body = Vec::new();
    let mut nodes: Vec<(i64, i64)> = Vec::with_capacity(11);
    let mut bufs: Vec<(i64, i64)> = Vec::with_capacity(30);

    let push_buf = |body: &mut Vec<u8>, bufs: &mut Vec<(i64, i64)>, data: &[u8]| {
        let pad = (8 - (body.len() % 8)) % 8;
        body.resize(body.len() + pad, 0);
        let off = body.len() as i64;
        body.extend_from_slice(data);
        let len = data.len() as i64;
        let tail_pad = (8 - (body.len() % 8)) % 8;
        body.resize(body.len() + tail_pad, 0);
        bufs.push((off, len));
    };

    let push_fixed64 = |body: &mut Vec<u8>,
                        nodes: &mut Vec<(i64, i64)>,
                        bufs: &mut Vec<(i64, i64)>,
                        vals: &[u64]| {
        nodes.push((n, 0));
        push_buf(body, bufs, &[]);
        let mut raw = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        push_buf(body, bufs, &raw);
    };
    let push_utf8 = |body: &mut Vec<u8>,
                     nodes: &mut Vec<(i64, i64)>,
                     bufs: &mut Vec<(i64, i64)>,
                     vals: &[String]| {
        nodes.push((n, 0));
        push_buf(body, bufs, &[]);
        let mut offs = Vec::with_capacity((vals.len() + 1) * 4);
        let mut data = Vec::new();
        offs.extend_from_slice(&0i32.to_le_bytes());
        for s in vals {
            data.extend_from_slice(s.as_bytes());
            offs.extend_from_slice(&(data.len() as i32).to_le_bytes());
        }
        push_buf(body, bufs, &offs);
        push_buf(body, bufs, &data);
    };

    let eps: Vec<u64> = rows.iter().map(|r| r.0 as u64).collect();
    let seeds: Vec<u64> = rows.iter().map(|r| r.1).collect();
    let ids: Vec<String> = rows.iter().map(|r| r.2.id.clone()).collect();
    let domains: Vec<String> = rows.iter().map(|r| r.2.domain.clone()).collect();
    let ports: Vec<String> = rows.iter().map(|r| r.2.port.clone()).collect();
    let tflicks: Vec<u64> = rows.iter().map(|r| r.2.t_flicks as u64).collect();
    let interps: Vec<String> = rows
        .iter()
        .map(|r| r.2.interpolation.id().to_owned())
        .collect();
    let origins: Vec<String> = rows.iter().map(|r| r.2.origin.id().to_owned()).collect();
    let values: Vec<String> = rows.iter().map(|r| r.2.value.to_json()).collect();
    let tags: Vec<String> = rows
        .iter()
        .map(|r| serde_json::to_string(&r.2.tags).unwrap_or_else(|_| "{}".to_owned()))
        .collect();

    push_fixed64(&mut body, &mut nodes, &mut bufs, &eps);
    push_fixed64(&mut body, &mut nodes, &mut bufs, &seeds);
    push_utf8(&mut body, &mut nodes, &mut bufs, &ids);
    push_utf8(&mut body, &mut nodes, &mut bufs, &domains);
    push_utf8(&mut body, &mut nodes, &mut bufs, &ports);
    push_fixed64(&mut body, &mut nodes, &mut bufs, &tflicks);

    // Nullable `duration_flicks: int64`
    let mut null_count = 0i64;
    let mut validity = vec![0u8; rows.len().div_ceil(8)];
    let mut dur_raw = Vec::with_capacity(rows.len() * 8);
    for (i, (_, _, rec)) in rows.iter().enumerate() {
        if let Some(d) = rec.duration_flicks {
            validity[i / 8] |= 1u8 << (i % 8);
            dur_raw.extend_from_slice(&d.to_le_bytes());
        } else {
            null_count += 1;
            dur_raw.extend_from_slice(&0i64.to_le_bytes());
        }
    }
    nodes.push((n, null_count));
    push_buf(
        &mut body,
        &mut bufs,
        if null_count > 0 { &validity } else { &[] },
    );
    push_buf(&mut body, &mut bufs, &dur_raw);

    push_utf8(&mut body, &mut nodes, &mut bufs, &interps);
    push_utf8(&mut body, &mut nodes, &mut bufs, &origins);
    push_utf8(&mut body, &mut nodes, &mut bufs, &values);
    push_utf8(&mut body, &mut nodes, &mut bufs, &tags);

    let mut fb = Fb::new();
    let bufs_vec = fb.create_i64_pair_vec(&bufs);
    let nodes_vec = fb.create_i64_pair_vec(&nodes);
    let rbs = fb.pos();
    fb.push_i64(n);
    let f_len = fb.pos();
    fb.push_uoff(bufs_vec);
    let f_bufs = fb.pos();
    fb.push_uoff(nodes_vec);
    let f_nodes = fb.pos();
    let rb_off = fb.finish_table(rbs, &[Some(f_len), Some(f_nodes), Some(f_bufs)]);

    let ms = fb.pos();
    fb.push_i64(body.len() as i64);
    let f_bl = fb.pos();
    fb.push_uoff(rb_off);
    let f_hdr = fb.pos();
    fb.push_i16(4); // MetadataVersion::V5
    let f_ver = fb.pos();
    fb.push_u8(3); // MessageHeader::RecordBatch
    let f_ht = fb.pos();
    let msg_off = fb.finish_table(ms, &[Some(f_ver), Some(f_ht), Some(f_hdr), Some(f_bl)]);
    let rb_fb = fb.finalize(msg_off);

    push_arrow_ipc_message(&mut out, &rb_fb, &body);
    // Arrow IPC Stream EOS marker
    out.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out
}

pub(super) fn build_stream_c(
    f: &CameraAovFrame,
    fi: usize,
    fps: f64,
    dt_flicks: i64,
    shot_id: &str,
    role: Option<&str>,
    preserve_min_precision: Option<f64>,
) -> gauge_generate_api::posterior::StreamC {
    use gauge_generate_api::posterior::{
        AudioWindow, Camera as PosteriorCamera, Clock as PosteriorClock, Continuity, Intrinsics,
        Light, LightKind, Lighting, Pose as PosteriorPose, PosteriorPolicy, StreamC,
    };
    const FLICKS_PER_SEC: f64 = 705_600_000.0;
    let fov_rad = f.fov_y_deg.clamp(5.0, 160.0).to_radians();
    let fy = 0.5 * (f.height.max(1) as f64) / (0.5 * fov_rad).tan();
    let (fx, cx, cy) = (
        fy,
        0.5 * (f.width.max(1) as f64),
        0.5 * (f.height.max(1) as f64),
    );
    let q = f.camera_pose.rot;
    let dir = super::normalize_or(f.light_dir, [0.0, 1.0, 0.0]);
    let time_flicks = (f.time_s * FLICKS_PER_SEC).round() as i64;
    let audio_window = (!f.audio_sources.is_empty()).then(|| AudioWindow {
        start_flicks: time_flicks,
        duration_flicks: dt_flicks,
        sample_rate: 48_000,
        channels: 2,
        pcm: None,
        features: None,
        sources: f.audio_sources.clone(),
    });
    let mut policy = PosteriorPolicy::default();
    if let Some(min_p) = preserve_min_precision {
        policy.preserve_observed_min_precision = Some(min_p);
    }
    let mut extra = serde_json::Map::new();
    if let Some(r) = role {
        extra.insert("role".to_owned(), serde_json::Value::String(r.to_owned()));
    }
    StreamC {
        camera: PosteriorCamera {
            intrinsics: Intrinsics {
                fx,
                fy,
                cx,
                cy,
                width: f.width,
                height: f.height,
            },
            world_from_camera: PosteriorPose {
                rotation_wxyz: [q.w, q.x, q.y, q.z],
                translation_m: f.camera_pose.trans,
            },
            focus_distance_m: None,
            f_stop: None,
            shutter_s: Some(0.5 / fps.max(1e-6)),
        },
        clock: PosteriorClock {
            time_flicks,
            dt_flicks,
            speed_ratio: 1.0,
            shot_id: shot_id.to_owned(),
            continuity: if fi == 0 {
                Continuity::Cut
            } else {
                Continuity::Continuous
            },
            transition_alpha: None,
        },
        lighting: Lighting {
            lights: vec![Light {
                kind: LightKind::Directional,
                radiance: f.light_radiance,
                position_m: None,
                direction: Some(dir),
                cone_deg: None,
                size_m: None,
                inst_id: None,
            }],
            sh: None,
        },
        entities: f.visible_entities.clone(),
        audio_window,
        paired_refs: Vec::new(),
        policy,
        extra,
    }
}

pub(super) fn compute_sequence_disocclusion(frames: &[CameraAovFrame]) -> Vec<Vec<f32>> {
    fn shown(frame: &CameraAovFrame) -> gauge_geom::epistemic::Shown<'_> {
        gauge_geom::epistemic::Shown {
            entity: (&frame.entity_id).into(),
            depth: (&frame.depth).into(),
            canonical: (&frame.canonical_xyz).into(),
        }
    }
    frames
        .iter()
        .enumerate()
        .map(|(fi, cur)| {
            let size = (cur.width as usize, cur.height as usize);
            let before = fi
                .checked_sub(1)
                .map(|prev| &frames[prev])
                .filter(|prev| (prev.width, prev.height) == (cur.width, cur.height))
                .map(shown);
            gauge_geom::epistemic::disocclusion(size, &cur.motion_bwd, &shown(cur), before.as_ref())
        })
        .collect()
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use gauge_model::world::{
        AnnotationInterpolation, AnnotationOrigin, AnnotationValue, ControlAnnotation,
    };

    #[test]
    fn arrow_ipc_stream_encodes_schema_record_batch_and_eos_correctly() {
        let ann = ControlAnnotation {
            id: "bow_0".to_owned(),
            domain: "cello".to_owned(),
            port: "bow_contact".to_owned(),
            t_flicks: 705_600_000,
            duration_flicks: Some(352_800_000),
            interpolation: AnnotationInterpolation::Linear,
            origin: AnnotationOrigin::UserControl,
            value: AnnotationValue::Scalar(0.75),
            tags: std::collections::BTreeMap::from([("take".to_owned(), "A".to_owned())]),
        };
        let bytes = encode_annotations_arrow_ipc(&[(0, 42, &ann)]);
        assert!(bytes.len() > 64);
        // Message 1: Schema with continuation token 0xFFFFFFFF
        assert_eq!(&bytes[0..4], &0xFFFF_FFFFu32.to_le_bytes());
        let schema_len = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        assert_eq!(schema_len % 8, 0);
        // Schema FlatBuffer must contain our column names verbatim
        let schema_slice = &bytes[8..8 + schema_len];
        for col in [
            "episode_index",
            "seed",
            "t_flicks",
            "duration_flicks",
            "value",
            "tags",
        ] {
            assert!(
                schema_slice.windows(col.len()).any(|w| w == col.as_bytes()),
                "missing column `{col}` in Arrow Schema flatbuffer"
            );
        }
        // Message 2: RecordBatch starts immediately after Schema (body_length == 0)
        let rb_off = 8 + schema_len;
        assert_eq!(&bytes[rb_off..rb_off + 4], &0xFFFF_FFFFu32.to_le_bytes());
        let rb_meta_len =
            u32::from_le_bytes(bytes[rb_off + 4..rb_off + 8].try_into().unwrap()) as usize;
        assert_eq!(rb_meta_len % 8, 0);
        let rb_body = &bytes[rb_off + 8 + rb_meta_len..bytes.len() - 8];
        for needle in ["bow_0", "cello", "bow_contact", "linear", "user_control"] {
            assert!(
                rb_body
                    .windows(needle.len())
                    .any(|w| w == needle.as_bytes()),
                "missing payload `{needle}` in Arrow RecordBatch body"
            );
        }
        // Stream EOS marker (0xFFFFFFFF followed by 0x00000000)
        assert_eq!(
            &bytes[bytes.len() - 8..],
            &[0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0]
        );
    }

    #[test]
    fn opencv_pose_to_usd_matrix_maps_down_and_forward_to_up_and_neg_z() {
        // Identity OpenCV camera: +X right, +Y down, +Z forward -> OpenUSD: +X right, +Y up, -Z forward.
        let pose = gauge_geom::lie::Se3::from_translation([1.0, 2.0, 3.0]);
        let m = opencv_pose_to_usd_matrix(pose);
        // Row-vector convention: row 0 = +X, row 1 = -Y_cv, row 2 = -Z_cv, row 3 = translation.
        assert!((m[0][0] - 1.0).abs() < 1e-9);
        assert!((m[1][1] + 1.0).abs() < 1e-9);
        assert!((m[2][2] + 1.0).abs() < 1e-9);
        assert_eq!([m[3][0], m[3][1], m[3][2], m[3][3]], [1.0, 2.0, 3.0, 1.0]);
    }

    #[test]
    fn mpm_deforming_mesh_emits_non_rigid_per_frame_vertex_motion() {
        let init_geo = gauge_geom::sop::seed_box([0.2, 0.2, 0.2], [1, 1, 1]).expect("box");
        let p0 = vec![[0.0, 0.0, 0.0], [0.1, 0.1, 0.1]];
        let p1 = vec![[0.0, -0.05, 0.0], [0.15, 0.12, 0.1]];
        let (_geo, samples) = build_mpm_deforming_mesh(&[(0.0, p0), (1.0, p1)], init_geo);
        assert_eq!(samples.len(), 2);
        assert_ne!(samples[0].1, samples[1].1);
    }
}
