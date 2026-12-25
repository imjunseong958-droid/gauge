//! Cross-time holdout observation synthesis (`kerf_geom::epistemic`), deterministic 3D
//! canonical micro-detail `target_rgb`, and anchor-only `paired_refs` extraction for [`SimEnv`].

use std::collections::HashMap;

use kerf_generate_api::kpb2::{
    CrossTimeHoldout, HoldoutTarget, PartialExposure, HOLDOUT_OBSERVATION_VERSION,
};
use kerf_geom::epistemic::{
    accumulate_metric, border_weight, camera_pullback_jacobian, clamp_metric_f32, footprint_weight,
    fuse_multiview_huber, metric_from_jacobian, ray_plane_differential,
};
use kerf_geom::lie::Sim3;
use kerf_geom::place::Camera as EpistemicCamera;
use kerf_media::error::{EngineError, Result};
use serde::{Deserialize, Serialize};

use super::{add3, default_true, dot3, sub3, CameraAovFrame};

/// Cross-time holdout and micro-detail training export configuration for [`super::SimEnv`] `.kpb2`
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

/// Apply Flicks-indexed [`ControlAnnotation`] streams targeting `Articulation` actuators
/// (`joint_torque`, `joint_target`, `action`) and `Camera`/`AcousticMic`/`Lidar`/`Imu` (`se3_pose`).
pub(super) fn apply_annotation_controls(
    env: &mut super::SimEnv,
    frame_start_flicks: i64,
    frame_span: i64,
) {
    use kerf_sim::port_hamiltonian::{evaluate_annotation_at_flicks, EvaluatedAnnotation};

    env.camera_pose_overrides
        .resize(env.spec.cameras.len(), None);
    env.camera_pose_overrides.fill(None);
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
                env.camera_pose_overrides[ci] = Some(pose);
            } else if let Some(ref mut rig) = env.sensor_rig {
                rig.sensor_pose_overrides.insert(ann.domain.clone(), pose);
            }
        }
    }
}

fn apply_articulation_annotation(
    art: &mut kerf_sim::articulation::ArticulationState,
    port: &str,
    ev: &kerf_sim::port_hamiltonian::EvaluatedAnnotation,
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
    let f_sec = kerf_model::time::FLICKS_PER_SECOND;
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
    let apply_one = |act: &mut kerf_sim::JointActuator, cmd: f64| match mode {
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
