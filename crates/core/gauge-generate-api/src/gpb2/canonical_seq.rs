//! Canonical Posterior v2 `.gpb2` sequence writer shared across simulation rollouts (`gauge-world`)
//! and offline dataset generation, supporting decomposed Stream A Layer 1+2 passes, Stream B
//! `pbr`/`disocclusion`, cross-time holdout observations, and stacked `paired_refs` tensors.

use super::{
    encode, manifest_object, sha256, CrossTimeHoldout, Data, Gpb2Error, Gpb2Manifest, Kind, Result,
    TensorOut,
};
use crate::posterior::{Continuity, Dtype, PairedRef, StreamC};
use serde_json::{Map, Value};

/// One frame of pixel-aligned multi-AOV geometry, radiance, and Stream C metadata fed into the
/// single canonical Posterior v2 `.gpb2` file writer ([`encode_canonical_sequence_gpb2`]).
pub struct CanonicalSequenceFrame<'a> {
    pub width: u32,
    pub height: u32,
    /// Linear Rec.709 scene-referred radiance `[H * W * 3]` (encoded as `f16`).
    pub direct_radiance: &'a [f32],
    /// Planar Camera-Z depth in metres `[H * W]` (`+inf` on sky/miss, encoded as `f32`).
    pub depth: &'a [f32],
    /// World-space surface XYZ `[H * W * 3]` (`NaN` on sky/miss, encoded as `f32`).
    pub world_xyz: &'a [f32],
    /// Rest-frame / canonical-pose entity XYZ `[H * W * 3]` (`NaN` on sky/miss, encoded as `f32`).
    pub canonical_xyz: &'a [f32],
    /// Camera-space unit surface normals `[H * W * 3]` (`NaN` on sky/miss, encoded as `f16`).
    pub normals_cam: &'a [f32],
    /// Backward optical flow in pixels to the previous frame (`+x right, +y down`, `[H * W * 2]`, `f16`).
    pub motion_bwd: &'a [f32],
    /// Per-pixel instance ID `[H * W]` (`0` on sky/miss, encoded as `u32`).
    pub entity_id: &'a [u32],
    /// Structured per-frame Stream C world state (camera, clock, lighting, entities, audio window).
    pub stream_c: StreamC,
    /// Optional decomposed Stream A linear radiance passes `[H * W * 3]` (encoded as `f16`).
    pub indirect_diffuse: Option<&'a [f32]>,
    pub indirect_specular: Option<&'a [f32]>,
    pub volume_radiance: Option<&'a [f32]>,
    pub sss_radiance: Option<&'a [f32]>,
    /// Optional Stream B PBR material channels `[H * W * 4]` (`roughness, metallic, ao, emissive`, `f16`).
    pub pbr: Option<&'a [f32]>,
    /// Optional Stream B disocclusion mask `[H * W]` (`0` = visible in prev frame, `1` = newly uncovered, `f16`).
    pub disocclusion: Option<&'a [f32]>,
}

/// Optional per-frame cross-time holdout observation and ground-truth supervision tensors.
pub struct CanonicalHoldoutFrame<'a> {
    pub footage_rgb: &'a [f32],
    pub footage_alpha: &'a [f32],
    pub precision: &'a [f32],
    pub anisotropy: &'a [f32],
    pub residual: &'a [f32],
    pub obs_count: &'a [u16],
    pub target_rgb: &'a [f32],
    pub obs_source_frame: &'a [i32],
    pub exposure_mask: &'a [u8],
}

/// One anchor-derived paired reference (`[1, H, W, C]` stacked along the reference axis).
pub struct CanonicalPairedRef<'a> {
    pub entity_id: u32,
    pub width: u32,
    pub height: u32,
    pub ref_rgb: &'a [f32],
    pub ref_canonical_xyz: &'a [f32],
    pub ref_mask: &'a [u8],
}

/// Optional holdout and paired-reference attachments for [`encode_canonical_sequence_gpb2_with_options`].
#[derive(Default)]
pub struct CanonicalSequenceOptions<'a> {
    pub holdout_frames: Option<&'a [CanonicalHoldoutFrame<'a>]>,
    pub cross_time_holdout: Option<CrossTimeHoldout>,
    pub paired_refs: &'a [CanonicalPairedRef<'a>],
}

fn pack_f16(dst: &mut Vec<u8>, src: &[f32]) {
    for &v in src {
        dst.extend_from_slice(&crate::posterior::f16_from_f32(v).to_le_bytes());
    }
}

fn pack_f32(dst: &mut Vec<u8>, src: &[f32]) {
    for &v in src {
        dst.extend_from_slice(&v.to_le_bytes());
    }
}

/// Canonical Posterior v2 `.gpb2` sequence writer shared across interactive simulation rollouts
/// (`gauge-world`) and offline dataset generation, guaranteeing `canonical_xyz`, `entity_id`,
/// `normals_cam`, `motion_bwd`, and `StreamC` schema compliance in one place.
pub fn encode_canonical_sequence_gpb2(
    frames: &[CanonicalSequenceFrame<'_>],
    extra: Map<String, Value>,
) -> Result<Vec<u8>> {
    encode_canonical_sequence_gpb2_with_options(frames, extra, &CanonicalSequenceOptions::default())
}

/// Extended canonical `.gpb2` sequence writer supporting cross-time holdout observations,
/// ground-truth `target_rgb`, and anchor-derived `paired_refs`.
pub fn encode_canonical_sequence_gpb2_with_options(
    frames: &[CanonicalSequenceFrame<'_>],
    extra: Map<String, Value>,
    options: &CanonicalSequenceOptions<'_>,
) -> Result<Vec<u8>> {
    if frames.is_empty() {
        return Err(Gpb2Error::Manifest(
            "cannot encode an empty frame sequence to `.gpb2`".to_owned(),
        ));
    }
    let t = u32::try_from(frames.len())
        .map_err(|_| Gpb2Error::Manifest("frame count exceeds u32::MAX".to_owned()))?;
    let (w, h) = (frames[0].width, frames[0].height);
    let n_px = (w as usize)
        .checked_mul(h as usize)
        .ok_or_else(|| Gpb2Error::Manifest("frame resolution overflow".to_owned()))?;
    let total_px = frames
        .len()
        .checked_mul(n_px)
        .ok_or_else(|| Gpb2Error::Manifest("sequence pixel count overflow".to_owned()))?;

    let mut rgb_f16 = Vec::with_capacity(total_px * 6);
    let mut depth_f32 = Vec::with_capacity(total_px * 4);
    let mut world_f32 = Vec::with_capacity(total_px * 12);
    let mut canonical_f32 = Vec::with_capacity(total_px * 12);
    let mut norm_f16 = Vec::with_capacity(total_px * 6);
    let mut flow_f16 = Vec::with_capacity(total_px * 4);
    let mut id_u32 = Vec::with_capacity(total_px * 4);
    let opt_names = [
        "indirect_diffuse",
        "indirect_specular",
        "volume_radiance",
        "sss_radiance",
    ];
    fn opt_of<'a>(f: &CanonicalSequenceFrame<'a>) -> [Option<&'a [f32]>; 4] {
        [
            f.indirect_diffuse,
            f.indirect_specular,
            f.volume_radiance,
            f.sss_radiance,
        ]
    }
    let mut opt_bufs: [Option<Vec<u8>>; 4] = std::array::from_fn(|k| {
        frames
            .iter()
            .all(|f| opt_of(f)[k].is_some())
            .then(|| Vec::with_capacity(total_px * 6))
    });
    let mut pbr_buf = frames
        .iter()
        .all(|f| f.pbr.is_some())
        .then(|| Vec::with_capacity(total_px * 8));
    let mut disocc_buf = frames
        .iter()
        .all(|f| f.disocclusion.is_some())
        .then(|| Vec::with_capacity(total_px * 2));

    let mut stream_c = Vec::with_capacity(frames.len());
    for (fi, f) in frames.iter().enumerate() {
        if f.width != w || f.height != h {
            return Err(Gpb2Error::Manifest(format!(
                "frame {fi} size {}x{} disagrees with frame 0 size {w}x{h}",
                f.width, f.height
            )));
        }
        if f.direct_radiance.len() != n_px * 3
            || f.depth.len() != n_px
            || f.world_xyz.len() != n_px * 3
            || f.canonical_xyz.len() != n_px * 3
            || f.normals_cam.len() != n_px * 3
            || f.motion_bwd.len() != n_px * 2
            || f.entity_id.len() != n_px
        {
            return Err(Gpb2Error::Manifest(format!(
                "frame {fi} AOV buffer lengths do not match {w}x{h}"
            )));
        }
        pack_f16(&mut rgb_f16, f.direct_radiance);
        pack_f32(&mut depth_f32, f.depth);
        pack_f32(&mut world_f32, f.world_xyz);
        pack_f32(&mut canonical_f32, f.canonical_xyz);
        pack_f16(&mut norm_f16, f.normals_cam);
        pack_f16(&mut flow_f16, f.motion_bwd);
        for &id in f.entity_id {
            id_u32.extend_from_slice(&id.to_le_bytes());
        }
        for (slot, slice) in opt_bufs.iter_mut().zip(opt_of(f)) {
            if let (Some(dst), Some(src)) = (slot.as_mut(), slice) {
                if src.len() != n_px * 3 {
                    return Err(Gpb2Error::Manifest(format!(
                        "frame {fi} optional transport buffer length does not match {w}x{h}"
                    )));
                }
                pack_f16(dst, src);
            }
        }
        if let (Some(dst), Some(src)) = (pbr_buf.as_mut(), f.pbr) {
            if src.len() != n_px * 4 {
                return Err(Gpb2Error::Manifest(format!(
                    "frame {fi} pbr buffer length does not match {w}x{h}"
                )));
            }
            pack_f16(dst, src);
        }
        if let (Some(dst), Some(src)) = (disocc_buf.as_mut(), f.disocclusion) {
            if src.len() != n_px {
                return Err(Gpb2Error::Manifest(format!(
                    "frame {fi} disocclusion buffer length does not match {w}x{h}"
                )));
            }
            pack_f16(dst, src);
        }
        stream_c.push(f.stream_c.clone());
    }

    // Optional cross-time holdout buffers.
    let mut foot_rgb_f16 = Vec::new();
    let mut foot_alpha_f16 = Vec::new();
    let mut prec_f32 = Vec::new();
    let mut aniso_f16 = Vec::new();
    let mut resid_f16 = Vec::new();
    let mut count_u16 = Vec::new();
    let mut target_f16 = Vec::new();
    let mut src_i32 = Vec::new();
    let mut exp_u8 = Vec::new();
    let has_holdout = if let Some(hframes) = options.holdout_frames {
        if hframes.len() != frames.len() {
            return Err(Gpb2Error::Manifest(format!(
                "holdout_frames count {} != frames count {}",
                hframes.len(),
                frames.len()
            )));
        }
        foot_rgb_f16.reserve(total_px * 6);
        foot_alpha_f16.reserve(total_px * 2);
        prec_f32.reserve(total_px * 4);
        aniso_f16.reserve(total_px * 6);
        resid_f16.reserve(total_px * 2);
        count_u16.reserve(total_px * 2);
        target_f16.reserve(total_px * 6);
        src_i32.reserve(total_px * 4);
        exp_u8.reserve(total_px);
        for (fi, hf) in hframes.iter().enumerate() {
            if hf.footage_rgb.len() != n_px * 3
                || hf.footage_alpha.len() != n_px
                || hf.precision.len() != n_px
                || hf.anisotropy.len() != n_px * 3
                || hf.residual.len() != n_px
                || hf.obs_count.len() != n_px
                || hf.target_rgb.len() != n_px * 3
                || hf.obs_source_frame.len() != n_px
                || hf.exposure_mask.len() != n_px
            {
                return Err(Gpb2Error::Manifest(format!(
                    "frame {fi} holdout buffer lengths do not match {w}x{h}"
                )));
            }
            pack_f16(&mut foot_rgb_f16, hf.footage_rgb);
            pack_f16(&mut foot_alpha_f16, hf.footage_alpha);
            pack_f32(&mut prec_f32, hf.precision);
            pack_f16(&mut aniso_f16, hf.anisotropy);
            pack_f16(&mut resid_f16, hf.residual);
            for &c in hf.obs_count {
                count_u16.extend_from_slice(&c.to_le_bytes());
            }
            pack_f16(&mut target_f16, hf.target_rgb);
            for &s in hf.obs_source_frame {
                src_i32.extend_from_slice(&s.to_le_bytes());
            }
            exp_u8.extend_from_slice(hf.exposure_mask);
        }
        true
    } else {
        false
    };

    // Optional stacked paired references (`[R, H, W, C]`), linked by exact SHA-256 in every StreamC.
    let mut ref_rgb_f16 = Vec::new();
    let mut ref_canon_f32 = Vec::new();
    let mut ref_mask_u8 = Vec::new();
    let mut ref_size = [w, h];
    let mut paired_meta: Vec<PairedRef> = Vec::with_capacity(options.paired_refs.len());
    if !options.paired_refs.is_empty() {
        ref_size = [options.paired_refs[0].width, options.paired_refs[0].height];
        let r_px = (ref_size[0] as usize)
            .checked_mul(ref_size[1] as usize)
            .ok_or_else(|| Gpb2Error::Manifest("paired reference size overflow".to_owned()))?;
        for (ri, r) in options.paired_refs.iter().enumerate() {
            if r.width != ref_size[0] || r.height != ref_size[1] {
                return Err(Gpb2Error::Manifest(format!(
                    "paired_ref {ri} size {}x{} disagrees with ref 0 size {}x{}",
                    r.width, r.height, ref_size[0], ref_size[1]
                )));
            }
            if r.ref_rgb.len() != r_px * 3
                || r.ref_canonical_xyz.len() != r_px * 3
                || r.ref_mask.len() != r_px
            {
                return Err(Gpb2Error::Manifest(format!(
                    "paired_ref {ri} buffer lengths do not match {}x{}",
                    ref_size[0], ref_size[1]
                )));
            }
            let rgb_start = ref_rgb_f16.len();
            pack_f16(&mut ref_rgb_f16, r.ref_rgb);
            let xyz_start = ref_canon_f32.len();
            pack_f32(&mut ref_canon_f32, r.ref_canonical_xyz);
            let mask_start = ref_mask_u8.len();
            ref_mask_u8.extend_from_slice(r.ref_mask);
            paired_meta.push(PairedRef {
                entity_id: Some(r.entity_id),
                size: ref_size,
                ref_rgb: sha256(&ref_rgb_f16[rgb_start..]),
                ref_canonical_xyz: sha256(&ref_canon_f32[xyz_start..]),
                ref_mask: Some(sha256(&ref_mask_u8[mask_start..])),
            });
        }
        for sc in &mut stream_c {
            if sc.paired_refs.is_empty() {
                sc.paired_refs = paired_meta.clone();
            }
        }
    }

    let mk = |name, dtype, ch, bytes| TensorOut {
        name,
        dtype,
        shape: [t, h, w, ch],
        data: Data::Inline(bytes),
    };
    let mut tensors = vec![
        mk("direct_radiance", Dtype::F16, 3, &rgb_f16),
        mk("depth", Dtype::F32, 1, &depth_f32),
        mk("world_xyz", Dtype::F32, 3, &world_f32),
        mk("canonical_xyz", Dtype::F32, 3, &canonical_f32),
        mk("normals_cam", Dtype::F16, 3, &norm_f16),
        mk("motion_bwd", Dtype::F16, 2, &flow_f16),
        mk("entity_id", Dtype::U32, 1, &id_u32),
    ];
    for (name, buf) in opt_names.into_iter().zip(&opt_bufs) {
        if let Some(bytes) = buf {
            tensors.push(mk(name, Dtype::F16, 3, bytes));
        }
    }
    if let Some(ref bytes) = pbr_buf {
        tensors.push(mk("pbr", Dtype::F16, 4, bytes));
    }
    if let Some(ref bytes) = disocc_buf {
        tensors.push(mk("disocclusion", Dtype::F16, 1, bytes));
    }
    if has_holdout {
        tensors.push(mk("footage_rgb", Dtype::F16, 3, &foot_rgb_f16));
        tensors.push(mk("footage_alpha", Dtype::F16, 1, &foot_alpha_f16));
        tensors.push(mk("precision", Dtype::F32, 1, &prec_f32));
        tensors.push(mk("anisotropy", Dtype::F16, 3, &aniso_f16));
        tensors.push(mk("residual", Dtype::F16, 1, &resid_f16));
        tensors.push(mk("obs_count", Dtype::U16, 1, &count_u16));
        tensors.push(mk("target_rgb", Dtype::F16, 3, &target_f16));
        tensors.push(mk("obs_source_frame", Dtype::I32, 1, &src_i32));
        tensors.push(mk("exposure_mask", Dtype::U8, 1, &exp_u8));
    }
    if !paired_meta.is_empty() {
        let r_cnt = u32::try_from(paired_meta.len())
            .map_err(|_| Gpb2Error::Manifest("paired_refs count exceeds u32::MAX".to_owned()))?;
        tensors.push(TensorOut {
            name: "ref_rgb",
            dtype: Dtype::F16,
            shape: [r_cnt, ref_size[1], ref_size[0], 3],
            data: Data::Inline(&ref_rgb_f16),
        });
        tensors.push(TensorOut {
            name: "ref_canonical_xyz",
            dtype: Dtype::F32,
            shape: [r_cnt, ref_size[1], ref_size[0], 3],
            data: Data::Inline(&ref_canon_f32),
        });
        tensors.push(TensorOut {
            name: "ref_mask",
            dtype: Dtype::U8,
            shape: [r_cnt, ref_size[1], ref_size[0], 1],
            data: Data::Inline(&ref_mask_u8),
        });
    }

    let gpb2_manifest = Gpb2Manifest {
        frames: t,
        size: [w, h],
        tensors: Vec::new(),
        stream_c,
        cross_time_holdout: options.cross_time_holdout.clone(),
        extra,
    };
    let manifest =
        manifest_object(&gpb2_manifest).map_err(|e| Gpb2Error::Manifest(e.to_string()))?;
    encode(Kind::File, 0, Continuity::Cut, manifest, &tensors, true)
        .map_err(|e| Gpb2Error::Manifest(e.to_string()))
}

/// RFC 7386 JSON merge diff between consecutive `StreamC` frames inside [`super::FrameEncoder`].
pub(crate) fn merge_diff(old: &Value, new: &Value) -> Value {
    match (old, new) {
        (Value::Object(was), Value::Object(now)) => {
            let mut patch = Map::new();
            for (name, value) in now {
                match was.get(name) {
                    Some(before) if before == value => {}
                    Some(before) => {
                        patch.insert(name.clone(), merge_diff(before, value));
                    }
                    None => {
                        patch.insert(name.clone(), value.clone());
                    }
                }
            }
            for name in was.keys() {
                if !now.contains_key(name) {
                    patch.insert(name.clone(), Value::Null);
                }
            }
            Value::Object(patch)
        }
        _ => new.clone(),
    }
}
