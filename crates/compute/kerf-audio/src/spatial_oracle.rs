//! Zero-model deterministic 4D spatial acoustics implementation of [`kerf_oracle::AudioOracle`]
//! coupled to camera/listener `Se3` pose, Doppler shift, directivity, and inverse-distance
//! attenuation.

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_4, TAU};

use kerf_oracle::{
    AcousticFrame, AcousticFrameRequest, AudioOracle, OracleBackendKind, OracleContext,
    OracleDescriptor, OracleError, OracleResult,
};

const SPEED_OF_SOUND_MPS: f64 = 343.0;

/// Deterministic zero-model 4D spatial acoustics oracle coupling [`kerf_oracle::SpatialAudioSource`]
/// kinematics to the listener's `Se3` frame (`+X` right, `+Y` down, `+Z` forward).
///
/// Renders phase-continuous harmonic modal carriers per source with:
/// - **Listener-frame `Se3` coordinate pullback** (`listener_pose.inverse().apply_point(src)`),
/// - **Equal-power stereo ear panning** ($\theta = (\text{pan} + 1)\pi/4$),
/// - **Inverse-distance acoustic attenuation** ($1 / (1 + \alpha r^2)$),
/// - **Cardioid directivity weighting**, and
/// - **Line-of-sight acoustic Doppler frequency shift** ($c / (c + v_{\text{radial}})$).
#[derive(Clone, Debug)]
pub struct SpatialFoleyAudioOracle {
    /// Distance rolloff coefficient $\alpha$ in $1 / (1 + \alpha r^2)$.
    pub distance_rolloff: f64,
    /// Optional explicit fundamental frequency (Hz) per source ID.
    pub source_frequencies: BTreeMap<String, f64>,
}

impl Default for SpatialFoleyAudioOracle {
    fn default() -> Self {
        Self {
            distance_rolloff: 0.35,
            source_frequencies: BTreeMap::new(),
        }
    }
}

impl SpatialFoleyAudioOracle {
    pub fn new() -> Self {
        Self::default()
    }

    /// Assign an explicit carrier/modal fundamental frequency (Hz) for `source_id`.
    pub fn with_source_freq(mut self, source_id: impl Into<String>, freq_hz: f64) -> Self {
        self.source_frequencies
            .insert(source_id.into(), freq_hz.clamp(20.0, 12_000.0));
        self
    }

    fn base_freq_for(&self, id: &str) -> f64 {
        if let Some(&hz) = self.source_frequencies.get(id) {
            return hz;
        }
        // Deterministic hash mapping source ID -> musical modal fundamental in [140 Hz, 620 Hz].
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in id.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        140.0 + ((h % 480) as f64)
    }
}

impl AudioOracle for SpatialFoleyAudioOracle {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            id: "kerf.audio.spatial_4d".to_owned(),
            name: "Kerf Zero-Model 4D Spatial Acoustics Oracle".to_owned(),
            kind: OracleBackendKind::ZeroModel,
            deterministic: true,
            version: env!("CARGO_PKG_VERSION").to_owned(),
        }
    }

    fn render_spatial_audio(
        &self,
        req: &AcousticFrameRequest,
        ctx: &OracleContext,
    ) -> OracleResult<AcousticFrame> {
        if ctx.is_cancelled() {
            return Err(OracleError::Cancelled);
        }
        if req.sample_rate == 0 {
            return Err(OracleError::InvalidInput(
                "sample_rate must be positive".to_owned(),
            ));
        }
        let channels: u16 = 2;
        let len = req
            .num_samples
            .checked_mul(usize::from(channels))
            .ok_or_else(|| OracleError::InvalidInput("audio buffer length overflow".to_owned()))?;
        let mut out = vec![0.0f32; len];
        let inv_sr = 1.0 / f64::from(req.sample_rate);
        let inv_listener = req.listener_pose.inverse();
        let rolloff = self.distance_rolloff.max(0.0);

        for src in &req.sources {
            if !src.gain.is_finite() || src.gain <= 0.0 {
                continue;
            }
            let rel = inv_listener.apply_point(src.position);
            let dist = (rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2]).sqrt();
            let safe_dist = dist.max(0.25);
            let atten = 1.0 / (1.0 + rolloff * safe_dist * safe_dist);

            let pan = if dist > 1e-9 {
                (rel[0] / dist).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let angle = (pan + 1.0) * FRAC_PI_4;
            let (sin_a, cos_a) = angle.sin_cos();

            // Cardioid directivity along listener forward axis (+Z in Kerf right-handed coords).
            let fwd_cos = if dist > 1e-9 {
                (rel[2] / dist).clamp(-1.0, 1.0)
            } else {
                1.0
            };
            let dir_w = f64::from(src.directivity.clamp(0.0, 1.0));
            let directivity_gain = 1.0 - dir_w + dir_w * (0.5 + 0.5 * fwd_cos);

            // Line-of-sight radial velocity in world space for Doppler shift.
            let to_src = [
                src.position[0] - req.listener_pose.trans[0],
                src.position[1] - req.listener_pose.trans[1],
                src.position[2] - req.listener_pose.trans[2],
            ];
            let v_radial = if dist > 1e-9 {
                (src.velocity[0] * to_src[0]
                    + src.velocity[1] * to_src[1]
                    + src.velocity[2] * to_src[2])
                    / dist
            } else {
                0.0
            };
            let doppler = (SPEED_OF_SOUND_MPS / (SPEED_OF_SOUND_MPS + v_radial)).clamp(0.5, 2.0);
            let f0 = self.base_freq_for(&src.id) * doppler;

            let amp = f64::from(src.gain) * atten * directivity_gain;
            let gain_l = (amp * cos_a) as f32;
            let gain_r = (amp * sin_a) as f32;

            for i in 0..req.num_samples {
                let t = req.time_secs + (i as f64) * inv_sr;
                // Two-mode harmonic modal body (fundamental + 2.41x damped partial).
                let sig =
                    (0.75 * (TAU * f0 * t).sin() + 0.25 * (TAU * f0 * 2.41 * t).sin()) as f32;
                out[2 * i] += sig * gain_l;
                out[2 * i + 1] += sig * gain_r;
            }
        }

        // Soft limiter to guarantee finite [-1, 1] output under dense multi-source mixes.
        for s in &mut out {
            *s = s.tanh();
        }

        Ok(AcousticFrame {
            sample_rate: req.sample_rate,
            channels,
            interleaved_f32: out,
            source: self.descriptor(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kerf_oracle::SpatialAudioSource;

    fn channel_rms(interleaved: &[f32]) -> (f32, f32) {
        let n = (interleaved.len() / 2).max(1) as f32;
        let mut l2 = 0.0f32;
        let mut r2 = 0.0f32;
        for ch in interleaved.chunks_exact(2) {
            l2 += ch[0] * ch[0];
            r2 += ch[1] * ch[1];
        }
        ((l2 / n).sqrt(), (r2 / n).sqrt())
    }

    #[test]
    fn spatial_audio_oracle_couples_se3_pose_panning_and_distance_attenuation() {
        let oracle = SpatialFoleyAudioOracle::new().with_source_freq("bell", 440.0);
        let ctx = OracleContext::default();

        // Source placed to listener's right (+X = 2.0 m, +Z = 1.0 m).
        let req_right = AcousticFrameRequest {
            time_secs: 0.0,
            sample_rate: 48_000,
            num_samples: 1024,
            listener_pose: Default::default(),
            sources: vec![SpatialAudioSource {
                id: "bell".to_owned(),
                position: [2.0, 0.0, 1.0],
                velocity: [0.0, 0.0, 0.0],
                gain: 0.8,
                directivity: 0.2,
            }],
        };
        let frame_right = oracle.render_spatial_audio(&req_right, &ctx).unwrap();
        let (l_r, r_r) = channel_rms(&frame_right.interleaved_f32);
        assert!(
            r_r > l_r * 1.5,
            "source at +X must be louder in right ear: L={l_r}, R={r_r}"
        );

        // Rotate listener 180 deg around Y: +X world now lies in listener's -X (left ear).
        let mut req_flipped = req_right.clone();
        req_flipped.listener_pose.rot.w = 0.0;
        req_flipped.listener_pose.rot.x = 0.0;
        req_flipped.listener_pose.rot.y = 1.0;
        req_flipped.listener_pose.rot.z = 0.0;
        let frame_flipped = oracle.render_spatial_audio(&req_flipped, &ctx).unwrap();
        let (l_f, r_f) = channel_rms(&frame_flipped.interleaved_f32);
        assert!(
            l_f > r_f * 1.5,
            "180-deg listener rotation must flip dominance to left ear: L={l_f}, R={r_f}"
        );

        // Move source 5x farther away: total stereo energy must strictly attenuate.
        let mut req_far = req_right;
        req_far.sources[0].position = [10.0, 0.0, 5.0];
        let frame_far = oracle.render_spatial_audio(&req_far, &ctx).unwrap();
        let (l_far, r_far) = channel_rms(&frame_far.interleaved_f32);
        assert!(l_far + r_far < (l_r + r_r) * 0.25);

        // Cooperative cancellation must return Cancelled immediately.
        ctx.request_cancel();
        assert!(matches!(
            oracle.render_spatial_audio(&req_far, &ctx),
            Err(OracleError::Cancelled)
        ));
    }
}
