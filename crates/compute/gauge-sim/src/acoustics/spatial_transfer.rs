//! 48 kHz Linear Time-Varying (LTV) Acoustic Transfer Renderer ($\mathcal{P}_{4\text{D}}$)
//! and exact $\mathcal{P}=I$ identity bypass, backed by the unified [`PassiveOrthogonalFdn`]
//! late reverberator (supporting coupled multi-room dual-slope decay from
//! [`crate::accel::CoupledRoomModel`]).

use std::f64::consts::{FRAC_PI_4, PI, SQRT_2};

use gauge_geom::acoustics::{
    AcousticTransfer, BtmEdgeIr, DirectPath, EarlyReflection, LateReverbEstimate,
};

use super::dsp::FractionalDelayLine;
use super::fdn::PassiveOrthogonalFdn;
use super::{AUDIO_CHANNELS, AUDIO_RATE};

/// Configuration for an [`AcousticTransferNode`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpatialTransferConfig {
    pub sample_rate: u32,
    /// Maximum acoustic delay buffered in the dry delay line (seconds).
    pub max_delay_sec: f64,
    /// Enable spherical-head Interaural Time Difference (ITD) in addition to equal-power pan.
    pub enable_itd: bool,
    /// Enable deterministic early reflection taps.
    pub enable_early_reflections: bool,
    /// Enable passive orthogonal FDN late reverb tail.
    pub enable_late_reverb: bool,
    /// Control-parameter smoothing time constant (milliseconds).
    pub param_smooth_ms: f64,
    /// Smoothly slew the fractional delay cursor at `1 - doppler_ratio` samples/sample between
    /// control updates so single-block and streaming renders both exhibit exact Doppler shifts.
    pub enable_doppler_slew: bool,
}

impl Default for SpatialTransferConfig {
    fn default() -> Self {
        Self {
            sample_rate: AUDIO_RATE,
            max_delay_sec: 0.5,
            enable_itd: true,
            enable_early_reflections: true,
            enable_late_reverb: true,
            param_smooth_ms: 4.0,
            enable_doppler_slew: true,
        }
    }
}

/// 2-pole Butterworth low-pass filter (Direct Form II Transposed) for smooth wall occlusion.
#[derive(Clone, Copy, Debug)]
struct OcclusionLowpass {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
    bypass: bool,
    last_cutoff: f64,
}

impl OcclusionLowpass {
    fn new(sample_rate: f64) -> Self {
        let mut lp = Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
            bypass: true,
            last_cutoff: 20_000.0,
        };
        lp.set_cutoff(20_000.0, sample_rate);
        lp
    }

    fn set_cutoff(&mut self, cutoff_hz: f64, sample_rate: f64) {
        let sr = sample_rate.max(8_000.0);
        let fc = cutoff_hz.clamp(80.0, 0.48 * sr);
        if (fc - self.last_cutoff).abs() < 1e-3 {
            return;
        }
        self.last_cutoff = fc;
        if fc >= 0.41 * sr {
            self.bypass = true;
            (self.b0, self.b1, self.b2, self.a1, self.a2) = (1.0, 0.0, 0.0, 0.0, 0.0);
            return;
        }
        self.bypass = false;
        let w0 = 2.0 * PI * fc / sr;
        let (sin_w, cos_w) = w0.sin_cos();
        let alpha = sin_w / SQRT_2;
        let inv_a0 = 1.0 / (1.0 + alpha);
        let one_minus_cos = 1.0 - cos_w;
        self.b0 = 0.5 * one_minus_cos * inv_a0;
        self.b1 = one_minus_cos * inv_a0;
        self.b2 = self.b0;
        self.a1 = -2.0 * cos_w * inv_a0;
        self.a2 = (1.0 - alpha) * inv_a0;
    }

    #[inline]
    fn tick(&mut self, x: f64) -> f64 {
        if self.bypass {
            return x;
        }
        let y = self.b0 * x + self.z1;
        let z1 = self.b1 * x - self.a1 * y + self.z2;
        let z2 = self.b2 * x - self.a2 * y;
        self.z1 = if z1.abs() < 1e-24 { 0.0 } else { z1 };
        self.z2 = if z2.abs() < 1e-24 { 0.0 } else { z2 };
        y
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

#[derive(Clone, Copy, Debug)]
struct PreparedTap {
    delay_samples: f64,
    gain_l: f64,
    gain_r: f64,
    hf_weight: f64,
}

#[derive(Clone, Debug)]
struct PreparedDiffractionEdge {
    base_delay: usize,
    gain_l: f64,
    gain_r: f64,
    taps: Vec<f64>,
}

/// Streaming 48 kHz LTV acoustic transfer node executing one emitter's [`AcousticTransfer`].
#[derive(Clone, Debug)]
pub struct AcousticTransferNode {
    config: SpatialTransferConfig,
    sr: f64,
    smooth_alpha: f64,
    dry_delay: FractionalDelayLine,
    itd_l: FractionalDelayLine,
    itd_r: FractionalDelayLine,
    occlusion_lp: OcclusionLowpass,
    early_lp_state: [f64; 2],
    fdn: PassiveOrthogonalFdn,
    tail_fdn: PassiveOrthogonalFdn,
    initialized: bool,
    cur_delay_samples: f64,
    target_delay_samples: f64,
    doppler_ratio: f64,
    cur_gain: f64,
    target_gain: f64,
    cur_cutoff_hz: f64,
    target_cutoff_hz: f64,
    cur_pan: f64,
    target_pan: f64,
    cur_wet_gain: f64,
    target_wet_gain: f64,
    cur_tail_share: f64,
    target_tail_share: f64,
    early_taps: Vec<PreparedTap>,
    diffraction_edges: Vec<PreparedDiffractionEdge>,
}

impl AcousticTransferNode {
    pub fn new(config: SpatialTransferConfig) -> Self {
        let sr = f64::from(config.sample_rate.max(8_000));
        let max_delay_samples = (config.max_delay_sec.clamp(0.05, 4.0) * sr).ceil() as usize;
        let tau_samples = (config.param_smooth_ms.max(0.1) * 1e-3 * sr).max(1.0);
        let smooth_alpha = 1.0 - (-1.0 / tau_samples).exp();
        Self {
            config,
            sr,
            smooth_alpha,
            dry_delay: FractionalDelayLine::new(max_delay_samples),
            itd_l: FractionalDelayLine::new(64),
            itd_r: FractionalDelayLine::new(64),
            occlusion_lp: OcclusionLowpass::new(sr),
            early_lp_state: [0.0; 2],
            fdn: PassiveOrthogonalFdn::for_room_reverb(
                config.sample_rate,
                PassiveOrthogonalFdn::ROOM_PRIMES_48K,
            ),
            tail_fdn: PassiveOrthogonalFdn::for_room_reverb(
                config.sample_rate,
                PassiveOrthogonalFdn::COUPLED_TAIL_PRIMES_48K,
            ),
            initialized: false,
            cur_delay_samples: 0.0,
            target_delay_samples: 0.0,
            doppler_ratio: 1.0,
            cur_gain: 1.0,
            target_gain: 1.0,
            cur_cutoff_hz: 20_000.0,
            target_cutoff_hz: 20_000.0,
            cur_pan: 0.0,
            target_pan: 0.0,
            cur_wet_gain: 0.0,
            target_wet_gain: 0.0,
            cur_tail_share: 0.0,
            target_tail_share: 0.0,
            early_taps: Vec::new(),
            diffraction_edges: Vec::new(),
        }
    }

    pub fn set_transfer(&mut self, transfer: &AcousticTransfer) {
        self.apply_transfer_parts(
            &transfer.direct,
            &transfer.early_reflections,
            &transfer.late_reverb,
            &transfer.diffraction_edges,
        );
    }

    fn apply_transfer_parts(
        &mut self,
        direct: &DirectPath,
        early: &[EarlyReflection],
        late: &LateReverbEstimate,
        diffraction: &[BtmEdgeIr],
    ) {
        let max_d = self.dry_delay.max_delay - 8.0;
        let delay_samples = (direct.delay_sec.max(0.0) * self.sr).clamp(0.0, max_d);
        let gain = if direct.gain.is_finite() && direct.gain >= 0.0 {
            direct.gain
        } else {
            0.0
        };
        let cutoff = if direct.lowpass_cutoff_hz.is_finite() {
            direct.lowpass_cutoff_hz.clamp(80.0, 20_000.0)
        } else {
            20_000.0
        };
        let pan = if direct.direction_listener[0].is_finite() {
            direct.direction_listener[0].clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let doppler = if direct.doppler_ratio.is_finite() {
            direct.doppler_ratio.clamp(0.25, 4.0)
        } else {
            1.0
        };
        let wet = if self.config.enable_late_reverb && late.wet_gain.is_finite() {
            late.wet_gain.clamp(0.0, 0.85)
        } else {
            0.0
        };

        self.target_delay_samples = delay_samples;
        self.target_gain = gain;
        self.target_cutoff_hz = cutoff;
        self.target_pan = pan;
        self.doppler_ratio = doppler;
        self.target_wet_gain = wet;
        self.target_tail_share = late.second_slope.map_or(0.0, |s| {
            if s.energy_share.is_finite() {
                s.energy_share.clamp(0.0, 1.0)
            } else {
                0.0
            }
        });

        if !self.initialized {
            self.initialized = true;
            self.cur_delay_samples = delay_samples;
            self.cur_gain = gain;
            self.cur_cutoff_hz = cutoff;
            self.cur_pan = pan;
            self.cur_wet_gain = wet;
            self.cur_tail_share = self.target_tail_share;
            self.occlusion_lp.set_cutoff(cutoff, self.sr);
        }

        self.early_taps.clear();
        if self.config.enable_early_reflections {
            for r in early {
                if !(r.gain.is_finite() && r.gain > 1e-5 && r.delay_sec.is_finite()) {
                    continue;
                }
                let d_samp = (r.delay_sec.max(0.0) * self.sr).clamp(0.0, max_d);
                let r_pan = r.direction_listener[0].clamp(-1.0, 1.0);
                let (sin_a, cos_a) = ((r_pan + 1.0) * FRAC_PI_4).sin_cos();
                let hf_w = (r.band_gains[2] / r.band_gains[0].max(1e-4)).clamp(0.15, 1.0);
                self.early_taps.push(PreparedTap {
                    delay_samples: d_samp,
                    gain_l: r.gain * cos_a,
                    gain_r: r.gain * sin_a,
                    hf_weight: hf_w,
                });
            }
        }

        self.diffraction_edges.clear();
        if !diffraction.is_empty() && direct.unoccluded_gain.is_finite() {
            let ref_gain = direct.unoccluded_gain.clamp(0.0, 4.0);
            let scale = 4.0 * PI * direct.distance_m.max(0.25) * ref_gain;
            if scale > 1e-6 {
                for edge in diffraction {
                    if edge.taps.is_empty() || !edge.arrival_delay_sec.is_finite() {
                        continue;
                    }
                    let base_d = (edge.arrival_delay_sec.max(0.0) * self.sr)
                        .round()
                        .clamp(0.0, max_d) as usize;
                    let e_pan = if edge.direction_listener[0].is_finite() {
                        edge.direction_listener[0].clamp(-1.0, 1.0)
                    } else {
                        pan
                    };
                    let (sin_a, cos_a) = ((e_pan + 1.0) * FRAC_PI_4).sin_cos();
                    self.diffraction_edges.push(PreparedDiffractionEdge {
                        base_delay: base_d,
                        gain_l: scale * cos_a,
                        gain_r: scale * sin_a,
                        taps: edge.taps.clone(),
                    });
                }
            }
        }

        if self.config.enable_late_reverb {
            self.fdn.configure_late_reverb(late, self.sr);
            if let Some(slope) = late.second_slope {
                let slower = LateReverbEstimate {
                    rt60_bands: slope.rt60_bands,
                    rt60_sec: slope.rt60_bands[1],
                    ..*late
                };
                self.tail_fdn.configure_late_reverb(&slower, self.sr);
            }
        }
    }

    pub fn set_delay_cursor_samples(&mut self, delay_samples: f64) {
        let max_d = self.dry_delay.max_delay - 8.0;
        let clamped = delay_samples.clamp(0.0, max_d);
        self.cur_delay_samples = clamped;
        self.target_delay_samples = clamped;
    }

    pub fn set_doppler_slew_enabled(&mut self, enabled: bool) {
        self.config.enable_doppler_slew = enabled;
    }

    pub fn required_prefill_samples(&self) -> usize {
        let mut max_d = self.cur_delay_samples;
        for tap in &self.early_taps {
            max_d = max_d.max(tap.delay_samples);
        }
        for edge in &self.diffraction_edges {
            max_d = max_d.max((edge.base_delay + edge.taps.len()) as f64);
        }
        (max_d.ceil() as usize).min((self.dry_delay.max_delay - 8.0) as usize)
    }

    #[inline]
    pub fn process_sample(&mut self, dry_mono: f32) -> [f32; 2] {
        let x = f64::from(dry_mono);
        self.dry_delay.push(x);

        let a = self.smooth_alpha;
        self.cur_gain += a * (self.target_gain - self.cur_gain);
        self.cur_pan += a * (self.target_pan - self.cur_pan);
        self.cur_cutoff_hz += a * (self.target_cutoff_hz - self.cur_cutoff_hz);
        self.cur_wet_gain += a * (self.target_wet_gain - self.cur_wet_gain);
        self.cur_tail_share += a * (self.target_tail_share - self.cur_tail_share);
        self.occlusion_lp.set_cutoff(self.cur_cutoff_hz, self.sr);

        let max_d = self.dry_delay.max_delay - 8.0;
        if self.config.enable_doppler_slew && (self.doppler_ratio - 1.0).abs() > 1e-6 {
            let slew = 1.0 - self.doppler_ratio;
            self.target_delay_samples = (self.target_delay_samples + slew).clamp(0.0, max_d);
            self.cur_delay_samples = (self.cur_delay_samples
                + slew
                + a * (self.target_delay_samples - self.cur_delay_samples))
                .clamp(0.0, max_d);
        } else {
            self.cur_delay_samples += a * (self.target_delay_samples - self.cur_delay_samples);
        }

        let delayed_direct = self.dry_delay.read(self.cur_delay_samples);
        let filtered_direct = self.occlusion_lp.tick(delayed_direct) * self.cur_gain;

        let (sin_a, cos_a) = ((self.cur_pan + 1.0) * FRAC_PI_4).sin_cos();
        let (dir_l, dir_r) = if self.config.enable_itd {
            let max_itd_samples = 0.00065 * self.sr;
            let itd_l_delay = self.cur_pan.max(0.0) * max_itd_samples;
            let itd_r_delay = (-self.cur_pan).max(0.0) * max_itd_samples;
            self.itd_l.push(filtered_direct * cos_a);
            self.itd_r.push(filtered_direct * sin_a);
            (self.itd_l.read(itd_l_delay), self.itd_r.read(itd_r_delay))
        } else {
            (filtered_direct * cos_a, filtered_direct * sin_a)
        };

        let mut early_l = 0.0f64;
        let mut early_r = 0.0f64;
        if !self.early_taps.is_empty() {
            let (mut w_sum, mut hf_sum) = (0.0f64, 0.0f64);
            for tap in &self.early_taps {
                let s = self.dry_delay.read(tap.delay_samples);
                early_l += s * tap.gain_l;
                early_r += s * tap.gain_r;
                let w = tap.gain_l.abs() + tap.gain_r.abs();
                w_sum += w;
                hf_sum += w * tap.hf_weight;
            }
            let avg_hf = if w_sum > 1e-9 {
                (hf_sum / w_sum).clamp(0.15, 1.0)
            } else {
                1.0
            };
            let damp = (1.0 - avg_hf) * 0.65;
            self.early_lp_state[0] = (1.0 - damp) * early_l + damp * self.early_lp_state[0];
            self.early_lp_state[1] = (1.0 - damp) * early_r + damp * self.early_lp_state[1];
            early_l = self.early_lp_state[0];
            early_r = self.early_lp_state[1];
        }

        let (mut diff_l, mut diff_r) = (0.0f64, 0.0f64);
        for edge in &self.diffraction_edges {
            let mut conv = 0.0f64;
            for (n, &h) in edge.taps.iter().enumerate() {
                conv += h * self.dry_delay.read_int(edge.base_delay + n);
            }
            diff_l += conv * edge.gain_l;
            diff_r += conv * edge.gain_r;
        }

        let rev_in = filtered_direct * self.cur_wet_gain;
        let [mut rev_l, mut rev_r] = self
            .fdn
            .tick_mono(rev_in * (1.0 - self.cur_tail_share).max(0.0).sqrt());
        if self.tail_fdn.is_active() {
            let [l, r] = self.tail_fdn.tick_mono(rev_in * self.cur_tail_share.sqrt());
            rev_l += l;
            rev_r += r;
        }

        [
            (dir_l + early_l + diff_l + rev_l) as f32,
            (dir_r + early_r + diff_r + rev_r) as f32,
        ]
    }

    pub fn process_mono(&mut self, mono: &[f32], out_stereo: &mut [f32]) {
        let frames = mono.len().min(out_stereo.len() / AUDIO_CHANNELS);
        for i in 0..frames {
            let [l, r] = self.process_sample(mono[i]);
            out_stereo[2 * i] = l;
            out_stereo[2 * i + 1] = r;
        }
    }

    pub fn process_mono_add(&mut self, mono: &[f32], out_stereo: &mut [f32]) {
        let frames = mono.len().min(out_stereo.len() / AUDIO_CHANNELS);
        for i in 0..frames {
            let [l, r] = self.process_sample(mono[i]);
            out_stereo[2 * i] += l;
            out_stereo[2 * i + 1] += r;
        }
    }

    pub fn process_interleaved_in_place(&mut self, interleaved_stereo: &mut [f32]) {
        for frame in interleaved_stereo.as_chunks_mut::<2>().0 {
            let mono = 0.5 * (frame[0] + frame[1]);
            let [l, r] = self.process_sample(mono);
            frame[0] = l;
            frame[1] = r;
        }
    }

    pub fn reset(&mut self) {
        self.dry_delay.clear();
        self.itd_l.clear();
        self.itd_r.clear();
        self.occlusion_lp.reset();
        self.early_lp_state = [0.0; 2];
        self.fdn.reset();
        self.tail_fdn.reset();
        self.tail_fdn.deactivate();
        self.diffraction_edges.clear();
        self.initialized = false;
    }
}

/// Optional 4D acoustic transfer stage guaranteeing exact $\mathcal{P}=I$ identity bypass.
#[derive(Clone, Debug)]
pub enum SpatialStage {
    Bypass,
    Active(Box<AcousticTransferNode>),
}

impl SpatialStage {
    pub const fn bypass() -> Self {
        Self::Bypass
    }

    pub fn active(config: SpatialTransferConfig, transfer: &AcousticTransfer) -> Self {
        let mut node = AcousticTransferNode::new(config);
        node.set_transfer(transfer);
        Self::Active(Box::new(node))
    }

    pub const fn is_bypass(&self) -> bool {
        matches!(self, Self::Bypass)
    }

    pub fn process_interleaved_in_place(&mut self, interleaved_stereo: &mut [f32]) {
        if let Self::Active(node) = self {
            node.process_interleaved_in_place(interleaved_stereo);
        }
    }
}
