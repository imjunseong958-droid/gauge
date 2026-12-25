//! Streaming 48 kHz DAW Spatial Audio Interface over [`gauge_sim::acoustics`].
//!
//! All 4D acoustic transfer DSP (`AcousticTransferNode`, `SpatialStage`, `PassiveOrthogonalFdn`)
//! and 3-Band Hybrid Room Acoustics (`gauge_sim::accel::solve_scene_transfer`) live in `gauge-sim`;
//! `gauge-audio` consumes them directly with ZERO global `OnceLock` registration.

use gauge_geom::acoustics::{
    AcousticEmitter, AcousticListener, AcousticMaterial, AcousticScene, AcousticTransfer,
};
use gauge_model::Time;

pub use gauge_sim::acoustics::{
    AcousticTransferNode, HybridRoomAcoustics, SpatialStage, SpatialTransferConfig,
};

/// Callback supplying live 4D BVH-solved [`AcousticTransfer`] packets for an `audio.world_mic`
/// stage at control rate: `(sequence_id, emitter_ref, time, emitter_hint, listener_hint)`.
pub type AcousticTransferProvider =
    dyn Fn(&str, &str, Time, &AcousticEmitter, &AcousticListener) -> AcousticTransfer + Send + Sync;

/// Solve the unified 3-Band acoustic transfer from `emitter` to `listener` in `scene` directly
/// via [`gauge_sim::accel::solve_scene_transfer`] (ARC + BTM + GEODE-accelerated CoupledRoomModel).
pub fn solve_room_transfer(
    scene: &AcousticScene<'_>,
    emitter: &AcousticEmitter,
    listener: &AcousticListener,
) -> AcousticTransfer {
    gauge_sim::accel::solve_scene_transfer(scene, emitter, listener)
}

/// Spatialize interleaved stereo PCM through full 3-Band [`HybridRoomAcoustics`] (Band 1 3D
/// volumetric DEC cavity modes + Band 2 BVH/ARC/BTM + Band 3 GEODE-accelerated `CoupledRoomModel`)
/// whenever `room_size` defines a bounded enclosure, falling back to [`AcousticTransferNode`]
/// for open-air renders.
pub fn spatialize_in_room_3band(
    dry_stereo: &[f32],
    room_size: Option<[f64; 3]>,
    room_material: &str,
    emitter: &AcousticEmitter,
    listener: &AcousticListener,
    transfer: &AcousticTransfer,
) -> Vec<f32> {
    if let Some(size) = room_size
        && let Ok(mut room) = HybridRoomAcoustics::from_box_dimensions(
            size,
            emitter.position,
            listener.pose.trans,
            AcousticMaterial::from_name(room_material),
            transfer.clone(),
            280.0,
            12,
        )
    {
        return room.process_stereo_mix(dry_stereo);
    }
    let frames = dry_stereo.len() / crate::CHANNELS;
    let mut mono = vec![0.0f32; frames];
    for i in 0..frames {
        mono[i] = 0.5 * (dry_stereo[i * crate::CHANNELS] + dry_stereo[i * crate::CHANNELS + 1]);
    }
    let mut node = AcousticTransferNode::new(SpatialTransferConfig::default());
    node.set_transfer(transfer);
    let mut out = vec![0.0f32; frames * crate::CHANNELS];
    node.process_mono(&mono, &mut out);
    out
}

/// Synthesize foley events for a planned DAW voice through a live [`AcousticTransferProvider`].
pub(crate) fn synthesize_foley_with_provider(
    events: &[gauge_sim::acoustics::FoleyEvent],
    duration_sec: f64,
    listener: gauge_sim::acoustics::FoleyListener,
    listener_yaw_deg: f64,
    sequence_id: &str,
    clip_start: Time,
    provider: &AcousticTransferProvider,
) -> Vec<f32> {
    let listener_hint = gauge_sim::acoustics::listener_to_acoustic(listener, listener_yaw_deg);
    gauge_sim::acoustics::synthesize_foley_with_transfers(events, duration_sec, |idx, ev| {
        let abs_time = Time::from_flicks(clip_start.flicks().saturating_add(ev.time().flicks()));
        let emitter_hint = AcousticEmitter::new(format!("foley_{idx}"), ev.position(), [0.0; 3]);
        provider(
            sequence_id,
            &emitter_hint.id,
            abs_time,
            &emitter_hint,
            &listener_hint,
        )
    })
}

/// Control-rate stride for Layer-P `AcousticTransducer -> AcousticMic` BVH acoustic transfer
/// updates (256 samples @ 48 kHz = 187.5 Hz, strictly chunk-size invariant).
const TRANSDUCER_CTRL_STEP: i64 = 256;

/// Layer-P spatial acoustics binding for a `MediaSourceKind::AcousticTransducer` emitting into
/// a `SensorKind::AcousticMic` through the 4D BVH [`AcousticTransferProvider`].
#[derive(Clone)]
pub(crate) struct SpatialTransducerPlan {
    pub sequence_id: String,
    pub emitter_id: String,
    pub emitter_pos: [f64; 3],
    pub listener_pose: gauge_geom::lie::Se3,
    pub provider: Option<std::sync::Arc<AcousticTransferProvider>>,
}

impl std::fmt::Debug for SpatialTransducerPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpatialTransducerPlan")
            .field("sequence_id", &self.sequence_id)
            .field("emitter_id", &self.emitter_id)
            .field("emitter_pos", &self.emitter_pos)
            .field("has_provider", &self.provider.is_some())
            .finish()
    }
}

/// Streaming, chunk-size-invariant Layer-P spatializer for `MediaSourceKind::AcousticTransducer`.
pub(crate) struct SpatialTransducerProcessor {
    plan: SpatialTransducerPlan,
    stage: SpatialStage,
    last_ctrl_bucket: Option<i64>,
}

impl SpatialTransducerProcessor {
    pub(crate) fn new(plan: SpatialTransducerPlan) -> Self {
        Self {
            plan,
            stage: SpatialStage::Bypass,
            last_ctrl_bucket: None,
        }
    }

    fn update_transfer_at(&mut self, seq_sample: i64) {
        let emitter = AcousticEmitter::new(
            self.plan.emitter_id.clone(),
            self.plan.emitter_pos,
            [0.0; 3],
        );
        let listener = AcousticListener::new(self.plan.listener_pose, [0.0; 3]);
        let t = crate::time_of(seq_sample.max(0));
        let transfer = if let Some(provider) = &self.plan.provider {
            provider(
                &self.plan.sequence_id,
                &self.plan.emitter_id,
                t,
                &emitter,
                &listener,
            )
        } else {
            let (direct, _) = gauge_geom::acoustics::solve_retarded_direct_path(
                &emitter,
                &listener,
                0.35,
                gauge_geom::acoustics::SPEED_OF_SOUND_MPS,
            );
            AcousticTransfer {
                emitter_id: self.plan.emitter_id.clone(),
                direct,
                early_reflections: Vec::new(),
                late_reverb: gauge_geom::acoustics::LateReverbEstimate::default(),
                diffraction_edges: Vec::new(),
            }
        };
        match &mut self.stage {
            SpatialStage::Active(node) => node.set_transfer(&transfer),
            SpatialStage::Bypass => {
                let mut node = AcousticTransferNode::new(SpatialTransferConfig::default());
                node.set_transfer(&transfer);
                self.stage = SpatialStage::Active(Box::new(node));
            }
        }
    }

    pub(crate) fn process_interleaved(&mut self, frames: &mut [f32], seq_sample: i64) {
        let total = (frames.len() / crate::CHANNELS) as i64;
        let mut done = 0i64;
        while done < total {
            let cur = seq_sample + done;
            let bucket = cur.div_euclid(TRANSDUCER_CTRL_STEP);
            let phase = cur.rem_euclid(TRANSDUCER_CTRL_STEP);
            let until = (done + TRANSDUCER_CTRL_STEP - phase).min(total);
            if self.stage.is_bypass() || self.last_ctrl_bucket != Some(bucket) {
                self.update_transfer_at(bucket * TRANSDUCER_CTRL_STEP);
                self.last_ctrl_bucket = Some(bucket);
            }
            let slice = &mut frames[(done * 2) as usize..(until * 2) as usize];
            if let SpatialStage::Active(node) = &mut self.stage {
                node.process_interleaved_in_place(slice);
            }
            done = until;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RATE;
    use gauge_geom::acoustics::{
        solve_acoustic_transfer, solve_retarded_direct_path, AcousticMaterial, LateReverbEstimate,
        SPEED_OF_SOUND_MPS,
    };
    use gauge_geom::bvh::TriangleBvh;
    use gauge_geom::lie::Se3;
    use gauge_sim::acoustics::FractionalDelayLine;
    use std::f64::consts::TAU;

    fn build_wall_bvh(z: f64) -> (TriangleBvh, Vec<[f64; 3]>) {
        let p = vec![
            [-4.0, -4.0, z],
            [4.0, -4.0, z],
            [4.0, 4.0, z],
            [-4.0, 4.0, z],
        ];
        let tris = vec![[0, 1, 2], [0, 2, 3]];
        let normals = vec![[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]];
        (TriangleBvh::build(&p, &tris), normals)
    }

    fn estimate_dominant_freq_hz(mono: &[f32], sample_rate: f64) -> f64 {
        let slice = &mono[mono.len() / 4..(mono.len() * 3) / 4];
        let crossings = slice
            .windows(2)
            .filter(|w| (w[0] <= 0.0 && w[1] > 0.0) || (w[0] >= 0.0 && w[1] < 0.0))
            .count();
        let dur = (slice.len().saturating_sub(1)) as f64 / sample_rate;
        if dur <= 0.0 {
            0.0
        } else {
            crossings as f64 / (2.0 * dur)
        }
    }

    #[test]
    fn identity_bypass_is_bit_identical_to_input() {
        let mut stage = SpatialStage::bypass();
        assert!(stage.is_bypass());
        let original: Vec<f32> = (0..512)
            .map(|i| ((i as f32 * 0.137).sin() * 0.73).to_bits())
            .map(f32::from_bits)
            .collect();
        let mut processed = original.clone();
        stage.process_interleaved_in_place(&mut processed);
        for (a, b) in original.iter().zip(processed.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn chunk_size_invariance_holds_across_arbitrary_splits() {
        let (wall_bvh, wall_normals) = build_wall_bvh(0.0);
        let scene = AcousticScene::new(&wall_bvh, &wall_normals);
        let emitter = AcousticEmitter::new("src", [1.5, 0.3, -2.0], [12.0, 0.0, 8.0]);
        let listener = AcousticListener::new(Se3::from_translation([0.0, 0.5, 2.0]), [0.0; 3]);
        let transfer = solve_acoustic_transfer(&scene, &emitter, &listener);

        let n = 4096usize;
        let dry: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f64 / f64::from(RATE);
                (0.6 * (TAU * 440.0 * t).sin() + 0.4 * (TAU * 3200.0 * t).sin()) as f32
            })
            .collect();

        let mut one_shot = AcousticTransferNode::new(SpatialTransferConfig::default());
        one_shot.set_transfer(&transfer);
        let mut out_full = vec![0.0f32; n * 2];
        one_shot.process_mono(&dry, &mut out_full);

        let mut chunked = AcousticTransferNode::new(SpatialTransferConfig::default());
        chunked.set_transfer(&transfer);
        let mut out_chunked = vec![0.0f32; n * 2];
        let mut offset = 0usize;
        for sz in [1, 7, 13, 64, 257, 513, 1024, 2217] {
            if offset >= n {
                break;
            }
            let take = sz.min(n - offset);
            chunked.process_mono(
                &dry[offset..offset + take],
                &mut out_chunked[offset * 2..(offset + take) * 2],
            );
            offset += take;
        }
        assert_eq!(out_full, out_chunked);
    }

    #[test]
    fn wall_occlusion_muffles_high_frequency_energy_relative_to_low_frequency() {
        let (wall_bvh, wall_normals) = build_wall_bvh(0.0);
        let empty_bvh = TriangleBvh::default();
        let emitter = AcousticEmitter::new("synth", [0.0, 0.0, -2.0], [0.0; 3]);
        let listener = AcousticListener::new(Se3::from_translation([0.0, 0.0, 2.0]), [0.0; 3]);
        let clear_scene = AcousticScene::new(&empty_bvh, &[]);
        let mut wall_scene = AcousticScene::new(&wall_bvh, &wall_normals);
        wall_scene.default_material = AcousticMaterial::CONCRETE;
        let t_clear = solve_acoustic_transfer(&clear_scene, &emitter, &listener);
        let t_wall = solve_acoustic_transfer(&wall_scene, &emitter, &listener);

        let n = 8192usize;
        let low_tone: Vec<f32> = (0..n)
            .map(|i| (TAU * 220.0 * i as f64 / f64::from(RATE)).sin() as f32)
            .collect();
        let high_tone: Vec<f32> = (0..n)
            .map(|i| (TAU * 5_500.0 * i as f64 / f64::from(RATE)).sin() as f32)
            .collect();
        let rms_of = |transfer: &AcousticTransfer, sig: &[f32]| -> f64 {
            let mut node = AcousticTransferNode::new(SpatialTransferConfig::default());
            node.set_transfer(transfer);
            let mut out = vec![0.0f32; sig.len() * 2];
            node.process_mono(sig, &mut out);
            let tail = &out[out.len() / 2..];
            (tail
                .iter()
                .map(|&s| f64::from(s) * f64::from(s))
                .sum::<f64>()
                / tail.len() as f64)
                .sqrt()
        };
        let (cl, ch) = (rms_of(&t_clear, &low_tone), rms_of(&t_clear, &high_tone));
        let (wl, wh) = (rms_of(&t_wall, &low_tone), rms_of(&t_wall, &high_tone));
        assert!(wl < cl * 0.4);
        assert!((wh / wl.max(1e-9)) < (ch / cl.max(1e-9)) * 0.15);
    }

    #[test]
    fn doppler_shifts_frequency_up_when_approaching_and_down_when_receding() {
        let n = 12_000usize;
        let dry: Vec<f32> = (0..n)
            .map(|i| (TAU * 600.0 * i as f64 / f64::from(RATE)).sin() as f32)
            .collect();
        let render_freq = |v_z: f64| -> f64 {
            let emitter = AcousticEmitter::new("car", [0.0, 0.0, -30.0], [0.0, 0.0, v_z]);
            let listener = AcousticListener::default();
            let (direct, _) =
                solve_retarded_direct_path(&emitter, &listener, 0.01, SPEED_OF_SOUND_MPS);
            let transfer = AcousticTransfer {
                emitter_id: "car".to_owned(),
                direct,
                early_reflections: Vec::new(),
                late_reverb: LateReverbEstimate::default(),
                diffraction_edges: Vec::new(),
            };
            let mut node = AcousticTransferNode::new(SpatialTransferConfig {
                enable_itd: false,
                enable_early_reflections: false,
                enable_late_reverb: false,
                ..SpatialTransferConfig::default()
            });
            node.set_transfer(&transfer);
            let mut out = vec![0.0f32; n * 2];
            node.process_mono(&dry, &mut out);
            let mono_out: Vec<f32> = out.as_chunks::<2>().0.iter().map(|c| c[0] + c[1]).collect();
            estimate_dominant_freq_hz(&mono_out, f64::from(RATE))
        };
        let f_static = render_freq(0.0);
        assert!(render_freq(50.0) > f_static * 1.12);
        assert!(render_freq(-50.0) < f_static * 0.90);
    }

    #[test]
    fn sub_sample_fractional_delay_is_strictly_causal() {
        let mut dl = FractionalDelayLine::new(64);
        for _ in 0..64 {
            dl.push(99.0);
        }
        for _ in 0..64 {
            dl.push(0.0);
        }
        dl.push(1.0);
        assert!((dl.read(0.5) - 0.5).abs() < 1e-6);
        assert!((dl.read(0.0) - 1.0).abs() < 1e-6);
    }
}
