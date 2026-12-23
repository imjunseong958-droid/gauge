//! 48 kHz Linear Time-Varying (LTV) Acoustic Transfer Renderer ($\mathcal{P}_{4\text{D}}$)
//! and zero-overhead $\mathcal{P}=I$ identity bypass.
//!
//! Under **LTV Adiabatic Operator Splitting**, slow 4D geometric acoustics (60–240 Hz) produce
//! [`AcousticTransfer`] packets via [`kerf_geom::acoustics::solve_acoustic_transfer`], and
//! [`AcousticTransferNode`] executes them sample-by-sample at 48 kHz with strict **chunk-size
//! invariance**:
//! - **Fractional cubic-interpolated delay line** realizing retarded acoustic delay $\Delta(t)$
//!   and continuous Doppler pitch shifting ($\dot{\Delta}(t) = 1 - D(t)$).
//! - **2-pole Butterworth occlusion low-pass filter** driven by `direct.lowpass_cutoff_hz` so
//!   sources behind walls lose high frequencies naturally.
//! - **Equal-power azimuth panning + spherical-head ITD** in the listener's $SE(3)$ frame.
//! - **Early reflection tap bank** reading delayed taps from the shared dry delay line with
//!   per-tap reflection spectral damping and direction-of-arrival stereo panning.
//! - **Port-Hamiltonian Passive 4-channel Hadamard FDN** late reverberator parameterized by
//!   geometry-derived Eyring `rt60_bands` ($\|H_4/2 \cdot \operatorname{diag}(g)\|_2 < 1$).
//! - **Exact Identity Bypass ([`SpatialStage::Bypass`])**: non-spatial tracks (music, EDM risers,
//!   narration) bypass $\mathcal{P}_{4\text{D}}$ completely with zero allocation and bit-identical
//!   samples.

use std::f64::consts::{FRAC_PI_4, PI, SQRT_2};

use std::sync::OnceLock;

use kerf_geom::acoustics::{
    solve_acoustic_transfer_with_cascade, AcousticEmitter, AcousticListener,
    AcousticRadianceCascadeConfig, AcousticScene, AcousticTransfer, BtmEdgeIr, DirectPath,
    EarlyReflection, LateReverbEstimate,
};
use kerf_model::Time;

use crate::{CHANNELS, RATE};

/// Callback supplying live 4D BVH-solved [`AcousticTransfer`] packets for an `audio.world_mic`
/// stage at control rate: `(sequence_id, emitter_ref, time, emitter_hint, listener_hint)`.
pub type AcousticTransferProvider =
    dyn Fn(&str, &str, Time, &AcousticEmitter, &AcousticListener) -> AcousticTransfer + Send + Sync;

/// How a studio room's transfer is solved: `(scene, emitter, listener)`.
pub type RoomTransferSolver =
    fn(&AcousticScene<'_>, &AcousticEmitter, &AcousticListener) -> AcousticTransfer;

static ROOM_TRANSFER_SOLVER: OnceLock<RoomTransferSolver> = OnceLock::new();

/// Install the solver that knows how rooms are coupled, which this crate cannot name.
///
/// Must only be called from `kerf_engine::init_unified_backends()` (enforced via `clippy.toml`).
pub fn register_room_transfer_solver(solver: RoomTransferSolver) {
    // The process has one engine: a second start installs the same solver.
    let _ = ROOM_TRANSFER_SOLVER.set(solver);
}

/// The transfer a source at rest in `scene` has to `listener`, by the solver the engine
/// installed, or with a one-room estimate of the late decay where none is.
pub fn solve_room_transfer(
    scene: &AcousticScene<'_>,
    emitter: &AcousticEmitter,
    listener: &AcousticListener,
) -> AcousticTransfer {
    match ROOM_TRANSFER_SOLVER.get() {
        Some(solve) => solve(scene, emitter, listener),
        None => solve_acoustic_transfer_with_cascade(
            scene,
            emitter,
            listener,
            &AcousticRadianceCascadeConfig::default(),
        ),
    }
}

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
    /// Enable passive 4-channel Hadamard FDN late reverb tail.
    pub enable_late_reverb: bool,
    /// Control-parameter smoothing time constant (milliseconds).
    pub param_smooth_ms: f64,
    /// When true, smoothly slew the fractional delay cursor at `1 - doppler_ratio` samples/sample
    /// between control updates so single-block and streaming renders both exhibit exact Doppler
    /// frequency shifts.
    pub enable_doppler_slew: bool,
}

impl Default for SpatialTransferConfig {
    fn default() -> Self {
        Self {
            sample_rate: RATE,
            max_delay_sec: 0.5,
            enable_itd: true,
            enable_early_reflections: true,
            enable_late_reverb: true,
            param_smooth_ms: 4.0,
            enable_doppler_slew: true,
        }
    }
}

/// Power-of-two ring buffer with 4-point Catmull–Rom cubic fractional delay interpolation.
#[derive(Clone, Debug)]
struct FractionalDelayLine {
    buf: Vec<f64>,
    mask: usize,
    write_idx: usize,
    max_delay: f64,
}

impl FractionalDelayLine {
    fn new(min_samples: usize) -> Self {
        let cap = (min_samples + 8).next_power_of_two().max(16);
        Self {
            buf: vec![0.0; cap],
            mask: cap - 1,
            write_idx: 0,
            max_delay: (cap - 4) as f64,
        }
    }

    #[inline]
    fn push(&mut self, x: f64) {
        self.buf[self.write_idx] = x;
        self.write_idx = (self.write_idx + 1) & self.mask;
    }

    /// Read sample delayed by `delay_samples >= 0` using causal interpolation (linear for
    /// `0 < delay_samples < 1` so we never read the unwritten slot at `write_idx`, and 4-point
    /// Catmull–Rom cubic for `delay_samples >= 1`). `delay_samples = 0.0` returns the most
    /// recently pushed sample.
    #[inline]
    fn read(&self, delay_samples: f64) -> f64 {
        let d = delay_samples.clamp(0.0, self.max_delay);
        let d_int = d.floor() as usize;
        let frac = d - (d_int as f64);
        // Most recent written sample lives at `write_idx - 1`.
        let i0 = self.write_idx.wrapping_sub(1 + d_int) & self.mask;
        if frac < 1e-9 {
            return self.buf[i0];
        }
        let i1 = i0.wrapping_sub(1) & self.mask;
        if d_int == 0 {
            // Strictly causal & passive convex blend between delay 0 (`i0`) and delay 1 (`i1`).
            let y0 = self.buf[i0];
            let y1 = self.buf[i1];
            return y0 + frac * (y1 - y0);
        }
        let im1 = (i0 + 1) & self.mask;
        let i2 = i0.wrapping_sub(2) & self.mask;

        let ym1 = self.buf[im1];
        let y0 = self.buf[i0];
        let y1 = self.buf[i1];
        let y2 = self.buf[i2];

        // Catmull–Rom cubic polynomial evaluated at `frac in [0, 1)`.
        let c0 = y0;
        let c1 = 0.5 * (y1 - ym1);
        let c2 = ym1 - 2.5 * y0 + 2.0 * y1 - 0.5 * y2;
        let c3 = 0.5 * (y2 - ym1) + 1.5 * (y0 - y1);
        ((c3 * frac + c2) * frac + c1) * frac + c0
    }

    #[inline]
    fn read_int(&self, delay_samples: usize) -> f64 {
        let d = delay_samples.min(self.max_delay as usize);
        let i0 = self.write_idx.wrapping_sub(1 + d) & self.mask;
        self.buf[i0]
    }

    fn clear(&mut self) {
        self.buf.fill(0.0);
        self.write_idx = 0;
    }
}

/// 2-pole Butterworth low-pass filter (RBJ cookbook, Direct Form II Transposed) for smooth
/// time-varying wall occlusion muffling.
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
            self.b0 = 1.0;
            self.b1 = 0.0;
            self.b2 = 0.0;
            self.a1 = 0.0;
            self.a2 = 0.0;
            return;
        }
        self.bypass = false;
        let w0 = 2.0 * PI * fc / sr;
        let (sin_w, cos_w) = w0.sin_cos();
        let alpha = sin_w / SQRT_2; // Q = 1 / sqrt(2) Butterworth
        let a0 = 1.0 + alpha;
        let inv_a0 = 1.0 / a0;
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
        // Flush denormals.
        self.z1 = if z1.abs() < 1e-24 { 0.0 } else { z1 };
        self.z2 = if z2.abs() < 1e-24 { 0.0 } else { z2 };
        y
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// Port-Hamiltonian passive 4-channel Hadamard Feedback Delay Network (FDN) late reverberator.
///
/// The feedback matrix $U = \frac{1}{2} H_4$ is strictly orthogonal ($U^T U = I$), and every
/// delay line carries a strictly sub-unit scalar gain $g_k \in [0, 0.9985]$ cascaded with a
/// passive 1-pole high-frequency damping filter, guaranteeing strict Lyapunov passivity for all
/// positive $RT_{60}$.
#[derive(Clone, Debug)]
struct PassiveHadamardFdn {
    lines: [Vec<f64>; 4],
    pos: [usize; 4],
    lp_state: [f64; 4],
    gains: [f64; 4],
    hf_damp: f64,
    active: bool,
}

impl PassiveHadamardFdn {
    const BASE_PRIMES_48K: [usize; 4] = [1487, 1783, 2111, 2473];
    /// Lengths of a second network, apart from the first's so that the two add in energy.
    const TAIL_PRIMES_48K: [usize; 4] = [1601, 1867, 2267, 2593];

    fn new(sample_rate: u32, primes: [usize; 4]) -> Self {
        let scale = f64::from(sample_rate.max(8_000)) / f64::from(RATE);
        let lens = primes.map(|p| ((p as f64 * scale).round() as usize).max(64));
        Self {
            lines: [
                vec![0.0; lens[0]],
                vec![0.0; lens[1]],
                vec![0.0; lens[2]],
                vec![0.0; lens[3]],
            ],
            pos: [0; 4],
            lp_state: [0.0; 4],
            gains: [0.0; 4],
            hf_damp: 0.25,
            active: false,
        }
    }

    fn configure(&mut self, reverb: &LateReverbEstimate, sample_rate: f64) {
        let rt_mid = reverb.rt60_bands[1].max(reverb.rt60_sec);
        if !(rt_mid.is_finite() && rt_mid > 0.03 && reverb.wet_gain > 1e-4) {
            self.active = false;
            self.gains = [0.0; 4];
            return;
        }
        self.active = true;
        let sr = sample_rate.max(8_000.0);
        for k in 0..4 {
            let len = self.lines[k].len() as f64;
            // Exact Sabine/Eyring amplitude decay per loop: g_k = 10^(-3 * L_k / (fs * RT60)).
            let g = 10f64.powf(-3.0 * len / (sr * rt_mid)).clamp(0.0, 0.9985);
            self.gains[k] = g;
        }
        // High-frequency damping pole from ratio of high-band to low-band RT60.
        let rt_lo = reverb.rt60_bands[0].max(rt_mid).max(0.05);
        let rt_hi = reverb.rt60_bands[2].clamp(0.02, rt_lo);
        let ratio = (rt_hi / rt_lo).clamp(0.05, 1.0);
        self.hf_damp = (0.75 * (1.0 - ratio)).clamp(0.05, 0.80);
    }

    #[inline]
    fn tick(&mut self, input: f64) -> [f64; 2] {
        if !self.active {
            return [0.0, 0.0];
        }
        let mut d = [0.0f64; 4];
        for k in 0..4 {
            let raw = self.lines[k][self.pos[k]];
            // Passive 1-pole HF damping filter inside each feedback loop.
            let lp = (1.0 - self.hf_damp) * raw + self.hf_damp * self.lp_state[k];
            self.lp_state[k] = if lp.abs() < 1e-24 { 0.0 } else { lp };
            d[k] = self.lp_state[k] * self.gains[k];
        }
        // Orthogonal normalized Hadamard H_4 / 2 feedback mixing.
        let f0 = 0.5 * (d[0] + d[1] + d[2] + d[3]);
        let f1 = 0.5 * (d[0] - d[1] + d[2] - d[3]);
        let f2 = 0.5 * (d[0] + d[1] - d[2] - d[3]);
        let f3 = 0.5 * (d[0] - d[1] - d[2] + d[3]);
        let fb = [f0, f1, f2, f3];

        // Inject mono excitation with alternating polarity to avoid DC buildup.
        let inj = [0.5 * input, -0.5 * input, 0.5 * input, -0.5 * input];
        for k in 0..4 {
            let w = fb[k] + inj[k];
            self.lines[k][self.pos[k]] = if w.abs() < 1e-24 { 0.0 } else { w };
            self.pos[k] += 1;
            if self.pos[k] >= self.lines[k].len() {
                self.pos[k] = 0;
            }
        }
        // Decorrelated stereo tap-out.
        let out_l = 0.5 * (d[0] + d[1] + d[2] - d[3]);
        let out_r = 0.5 * (d[0] - d[1] + d[2] + d[3]);
        [out_l, out_r]
    }

    fn reset(&mut self) {
        for line in &mut self.lines {
            line.fill(0.0);
        }
        self.pos = [0; 4];
        self.lp_state = [0.0; 4];
    }
}

/// Precomputed stereo early reflection tap read from the dry delay line.
#[derive(Clone, Copy, Debug)]
struct PreparedTap {
    delay_samples: f64,
    gain_l: f64,
    gain_r: f64,
    hf_weight: f64,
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
    fdn: PassiveHadamardFdn,
    /// The slower decay of a coupled room under the first.
    tail_fdn: PassiveHadamardFdn,
    // Control targets & smoothed states:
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

#[derive(Clone, Debug)]
struct PreparedDiffractionEdge {
    base_delay: usize,
    gain_l: f64,
    gain_r: f64,
    taps: Vec<f64>,
}

impl AcousticTransferNode {
    /// Create a new streaming acoustic transfer node with `config`.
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
            fdn: PassiveHadamardFdn::new(config.sample_rate, PassiveHadamardFdn::BASE_PRIMES_48K),
            tail_fdn: PassiveHadamardFdn::new(
                config.sample_rate,
                PassiveHadamardFdn::TAIL_PRIMES_48K,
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

    /// Update the control-rate [`AcousticTransfer`] parameters (typically at 60–240 Hz).
    ///
    /// On the first call after creation or [`Self::reset`], parameters snap directly without an
    /// artificial ramp from silence/zero-delay. Subsequent updates smooth continuously.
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
                let angle = (r_pan + 1.0) * FRAC_PI_4;
                let (sin_a, cos_a) = angle.sin_cos();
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
                    let angle = (e_pan + 1.0) * FRAC_PI_4;
                    let (sin_a, cos_a) = angle.sin_cos();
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
            self.fdn.configure(late, self.sr);
            // Left as it was where the slope goes away, so what it still holds rings out.
            if let Some(slope) = late.second_slope {
                let slower = LateReverbEstimate {
                    rt60_bands: slope.rt60_bands,
                    rt60_sec: slope.rt60_bands[1],
                    ..*late
                };
                self.tail_fdn.configure(&slower, self.sr);
            }
        }
    }

    /// Snap the internal delay cursor directly to `delay_samples` (useful when pre-filling the
    /// delay line with historical audio for single-block oracle rendering).
    pub fn set_delay_cursor_samples(&mut self, delay_samples: f64) {
        let max_d = self.dry_delay.max_delay - 8.0;
        let clamped = delay_samples.clamp(0.0, max_d);
        self.cur_delay_samples = clamped;
        self.target_delay_samples = clamped;
    }

    /// Toggle continuous per-sample Doppler delay slew (`d(delay)/dt = 1 - D`).
    pub fn set_doppler_slew_enabled(&mut self, enabled: bool) {
        self.config.enable_doppler_slew = enabled;
    }

    /// Maximum sample delay needed to prime the dry delay line for all active direct & early
    /// paths.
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

    /// Advance the processor by exactly one sample (strictly chunk-size invariant).
    #[inline]
    pub fn process_sample(&mut self, dry_mono: f32) -> [f32; 2] {
        let x = f64::from(dry_mono);
        self.dry_delay.push(x);

        // Smooth control-rate parameters per sample.
        let a = self.smooth_alpha;
        self.cur_gain += a * (self.target_gain - self.cur_gain);
        self.cur_pan += a * (self.target_pan - self.cur_pan);
        self.cur_cutoff_hz += a * (self.target_cutoff_hz - self.cur_cutoff_hz);
        self.cur_wet_gain += a * (self.target_wet_gain - self.cur_wet_gain);
        self.cur_tail_share += a * (self.target_tail_share - self.cur_tail_share);
        self.occlusion_lp.set_cutoff(self.cur_cutoff_hz, self.sr);

        // Delay cursor tracks target delay + continuous Doppler rate (d(delay)/dt = 1 - D),
        // with proportional lock (`a * (target - cur)`) preventing unbounded drift across updates.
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

        // 1. Direct retarded path -> occlusion low-pass -> equal-power pan + optional ITD.
        let delayed_direct = self.dry_delay.read(self.cur_delay_samples);
        let filtered_direct = self.occlusion_lp.tick(delayed_direct) * self.cur_gain;

        let angle = (self.cur_pan + 1.0) * FRAC_PI_4;
        let (sin_a, cos_a) = angle.sin_cos();
        let (dir_l, dir_r) = if self.config.enable_itd {
            // Woodworth spherical-head ITD approximation (max ~0.65 ms at +-90 deg).
            let max_itd_samples = 0.00065 * self.sr;
            let itd_l_delay = (self.cur_pan.max(0.0)) * max_itd_samples;
            let itd_r_delay = ((-self.cur_pan).max(0.0)) * max_itd_samples;
            self.itd_l.push(filtered_direct * cos_a);
            self.itd_r.push(filtered_direct * sin_a);
            (self.itd_l.read(itd_l_delay), self.itd_r.read(itd_r_delay))
        } else {
            (filtered_direct * cos_a, filtered_direct * sin_a)
        };

        // 2. Early reflection taps from the shared dry delay line.
        let mut early_l = 0.0f64;
        let mut early_r = 0.0f64;
        let mut avg_hf = 1.0f64;
        if !self.early_taps.is_empty() {
            let mut w_sum = 0.0f64;
            let mut hf_sum = 0.0f64;
            for tap in &self.early_taps {
                let s = self.dry_delay.read(tap.delay_samples);
                early_l += s * tap.gain_l;
                early_r += s * tap.gain_r;
                let w = tap.gain_l.abs() + tap.gain_r.abs();
                w_sum += w;
                hf_sum += w * tap.hf_weight;
            }
            if w_sum > 1e-9 {
                avg_hf = (hf_sum / w_sum).clamp(0.15, 1.0);
            }
            // Gentle 1-pole reflection air/surface damping.
            let damp = (1.0 - avg_hf) * 0.65;
            self.early_lp_state[0] = (1.0 - damp) * early_l + damp * self.early_lp_state[0];
            self.early_lp_state[1] = (1.0 - damp) * early_r + damp * self.early_lp_state[1];
            early_l = self.early_lp_state[0];
            early_r = self.early_lp_state[1];
        }

        // 2b. Bin-integrated BTM edge diffraction FIRs from the shared dry delay line.
        let mut diff_l = 0.0f64;
        let mut diff_r = 0.0f64;
        for edge in &self.diffraction_edges {
            let mut conv = 0.0f64;
            for (n, &h) in edge.taps.iter().enumerate() {
                conv += h * self.dry_delay.read_int(edge.base_delay + n);
            }
            diff_l += conv * edge.gain_l;
            diff_r += conv * edge.gain_r;
        }

        // 3. Passive Hadamard FDN late reverb tail driven by gain- and occlusion-attenuated energy
        //    so muted, distant, or occluded sources cannot inject unattenuated phantom reverb.
        let rev_in = filtered_direct * self.cur_wet_gain;
        let [mut rev_l, mut rev_r] = self
            .fdn
            .tick(rev_in * (1.0 - self.cur_tail_share).max(0.0).sqrt());
        if self.tail_fdn.active {
            let [l, r] = self.tail_fdn.tick(rev_in * self.cur_tail_share.sqrt());
            rev_l += l;
            rev_r += r;
        }

        [
            (dir_l + early_l + diff_l + rev_l) as f32,
            (dir_r + early_r + diff_r + rev_r) as f32,
        ]
    }

    /// Spatialize mono input samples into interleaved stereo `out_stereo` (`out_stereo.len() == 2 * mono.len()`).
    pub fn process_mono(&mut self, mono: &[f32], out_stereo: &mut [f32]) {
        let frames = mono.len().min(out_stereo.len() / CHANNELS);
        for i in 0..frames {
            let [l, r] = self.process_sample(mono[i]);
            out_stereo[2 * i] = l;
            out_stereo[2 * i + 1] = r;
        }
    }

    /// Spatialize mono input samples and accumulate (`+=`) into interleaved stereo `out_stereo`.
    pub fn process_mono_add(&mut self, mono: &[f32], out_stereo: &mut [f32]) {
        let frames = mono.len().min(out_stereo.len() / CHANNELS);
        for i in 0..frames {
            let [l, r] = self.process_sample(mono[i]);
            out_stereo[2 * i] += l;
            out_stereo[2 * i + 1] += r;
        }
    }

    /// Spatialize an interleaved stereo buffer in-place (summing to acoustic mono emitter feed
    /// `0.5 * (L + R)` before applying 4D spatial transfer).
    pub fn process_interleaved_in_place(&mut self, interleaved_stereo: &mut [f32]) {
        for frame in interleaved_stereo.as_chunks_mut::<2>().0 {
            let mono = 0.5 * (frame[0] + frame[1]);
            let [l, r] = self.process_sample(mono);
            frame[0] = l;
            frame[1] = r;
        }
    }

    /// Clear all delay lines and filter memories.
    pub fn reset(&mut self) {
        self.dry_delay.clear();
        self.itd_l.clear();
        self.itd_r.clear();
        self.occlusion_lp.reset();
        self.early_lp_state = [0.0; 2];
        self.fdn.reset();
        self.tail_fdn.reset();
        self.tail_fdn.active = false;
        self.diffraction_edges.clear();
        self.initialized = false;
    }
}

/// Optional 4D acoustic transfer stage guaranteeing exact $\mathcal{P}=I$ identity bypass for
/// non-spatial tracks (music, EDM risers, narration).
#[derive(Clone, Debug)]
pub enum SpatialStage {
    /// $\mathcal{P} = I$: zero-allocation, bit-identical pass-through.
    Bypass,
    /// Active 4D spatial transfer processor ($\mathcal{P}_{4\text{D}}$).
    Active(Box<AcousticTransferNode>),
}

impl SpatialStage {
    /// Create a zero-overhead bypass stage ($\mathcal{P} = I$).
    pub const fn bypass() -> Self {
        Self::Bypass
    }

    /// Create an active spatial transfer stage initialized with `transfer`.
    pub fn active(config: SpatialTransferConfig, transfer: &AcousticTransfer) -> Self {
        let mut node = AcousticTransferNode::new(config);
        node.set_transfer(transfer);
        Self::Active(Box::new(node))
    }

    /// True if this stage is an exact identity bypass ($\mathcal{P} = I$).
    pub const fn is_bypass(&self) -> bool {
        matches!(self, Self::Bypass)
    }

    /// Process an interleaved stereo buffer in-place. Under [`Self::Bypass`], performs zero work
    /// and leaves every bit of `interleaved_stereo` unchanged.
    #[inline]
    pub fn process_interleaved_in_place(&mut self, interleaved_stereo: &mut [f32]) {
        if let Self::Active(node) = self {
            node.process_interleaved_in_place(interleaved_stereo);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kerf_geom::acoustics::{
        solve_acoustic_transfer, solve_retarded_direct_path, AcousticEmitter, AcousticListener,
        AcousticMaterial, AcousticScene, SPEED_OF_SOUND_MPS,
    };
    use kerf_geom::bvh::TriangleBvh;
    use kerf_geom::lie::Se3;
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
        // Zero-crossing rate estimator on a pure sine burst (skips transient onset).
        let start = mono.len() / 4;
        let end = (mono.len() * 3) / 4;
        let slice = &mono[start..end];
        let mut crossings = 0usize;
        for w in slice.windows(2) {
            if (w[0] <= 0.0 && w[1] > 0.0) || (w[0] >= 0.0 && w[1] < 0.0) {
                crossings += 1;
            }
        }
        let duration_sec = (slice.len().saturating_sub(1)) as f64 / sample_rate;
        if duration_sec <= 0.0 {
            0.0
        } else {
            (crossings as f64) / (2.0 * duration_sec)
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
            assert_eq!(a.to_bits(), b.to_bits(), "P=I bypass must be bit-identical");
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

        // Single pass:
        let mut one_shot = AcousticTransferNode::new(SpatialTransferConfig::default());
        one_shot.set_transfer(&transfer);
        let mut out_full = vec![0.0f32; n * 2];
        one_shot.process_mono(&dry, &mut out_full);

        // Chunked with irregular prime sizes:
        let mut chunked = AcousticTransferNode::new(SpatialTransferConfig::default());
        chunked.set_transfer(&transfer);
        let mut out_chunked = vec![0.0f32; n * 2];
        let sizes = [1, 7, 13, 64, 257, 513, 1024, 2217];
        let mut offset = 0usize;
        for &sz in &sizes {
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
        assert_eq!(offset, n);
        assert_eq!(
            out_full, out_chunked,
            "AcousticTransferNode must be bit-identical across arbitrary chunk splits"
        );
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

        let clear_low = rms_of(&t_clear, &low_tone);
        let clear_high = rms_of(&t_clear, &high_tone);
        let wall_low = rms_of(&t_wall, &low_tone);
        let wall_high = rms_of(&t_wall, &high_tone);

        assert!(
            wall_low < clear_low * 0.4,
            "wall must attenuate overall level"
        );
        let clear_hf_ratio = clear_high / clear_low.max(1e-9);
        let wall_hf_ratio = wall_high / wall_low.max(1e-9);
        assert!(
            wall_hf_ratio < clear_hf_ratio * 0.15,
            "wall occlusion must drastically attenuate 5.5 kHz relative to 220 Hz: clear_ratio={clear_hf_ratio} wall_ratio={wall_hf_ratio}"
        );
    }

    #[test]
    fn doppler_shifts_frequency_up_when_approaching_and_down_when_receding() {
        let base_hz = 600.0;
        let n = 12_000usize;
        let dry: Vec<f32> = (0..n)
            .map(|i| (TAU * base_hz * i as f64 / f64::from(RATE)).sin() as f32)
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
        let f_approach = render_freq(50.0);
        let f_recede = render_freq(-50.0);

        assert!(
            f_approach > f_static * 1.12,
            "approaching source must shift pitch upward: static={f_static} approach={f_approach}"
        );
        assert!(
            f_recede < f_static * 0.90,
            "receding source must shift pitch downward: static={f_static} recede={f_recede}"
        );
    }

    #[test]
    fn sub_sample_fractional_delay_is_strictly_causal() {
        let mut dl = FractionalDelayLine::new(64);
        // Fill ring with sentinel non-zero values, then push a clean step from 0 -> 1.
        for _ in 0..64 {
            dl.push(99.0);
        }
        for _ in 0..64 {
            dl.push(0.0);
        }
        dl.push(1.0);
        let y_half = dl.read(0.5);
        assert!(
            (y_half - 0.5).abs() < 1e-6,
            "delay 0.5 after pushing 1.0 onto zeros must interpolate (0.5*1.0 + 0.5*0.0)=0.5, got {y_half}"
        );
        let y_zero = dl.read(0.0);
        assert!(
            (y_zero - 1.0).abs() < 1e-6,
            "delay 0.0 must equal latest sample, got {y_zero}"
        );
    }

    #[test]
    fn muted_emitter_injects_zero_phantom_reverb() {
        let emitter = AcousticEmitter::new("muted", [0.0, 0.0, 1.7], [0.0; 3]);
        let listener = AcousticListener::default();
        let (mut direct, _) =
            solve_retarded_direct_path(&emitter, &listener, 0.35, SPEED_OF_SOUND_MPS);
        direct.gain = 0.0;
        let mut transfer = AcousticTransfer {
            emitter_id: "muted".to_owned(),
            direct,
            early_reflections: Vec::new(),
            late_reverb: LateReverbEstimate {
                rt60_sec: 2.0,
                wet_gain: 0.8,
                ..LateReverbEstimate::default()
            },
            diffraction_edges: Vec::new(),
        };
        let mut node = AcousticTransferNode::new(SpatialTransferConfig::default());
        node.set_transfer(&transfer);
        // Converge smoothers first, then feed loud impulse train and verify zero output.
        let mut out = vec![0.0f32; 8192 * 2];
        let dry = vec![1.0f32; 8192];
        node.process_mono(&dry, &mut out);
        // After smoother settles (second half), muted emitter must output silence (no phantom reverb).
        let tail_peak = out[out.len() / 2..]
            .iter()
            .map(|s| s.abs())
            .fold(0.0f32, f32::max);
        assert!(
            tail_peak < 1e-4,
            "muted emitter (direct.gain == 0) must not inject phantom FDN reverb, peak={tail_peak}"
        );

        // Sanity: non-zero direct gain produces audible reverb.
        transfer.direct.gain = 0.5;
        node.set_transfer(&transfer);
        node.process_mono(&dry, &mut out);
        let active_peak = out.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(active_peak > 0.05, "audible emitter must produce signal");
    }

    /// Energy still to come `t` seconds after a short 400 Hz burst, in dB, at each of `times`.
    fn reverb_left(late: LateReverbEstimate, times: &[f64]) -> Vec<f64> {
        let (direct, _) = kerf_geom::acoustics::solve_retarded_direct_path(
            &AcousticEmitter::new("s", [0.0, 0.0, -1.0], [0.0; 3]),
            &AcousticListener::default(),
            0.35,
            SPEED_OF_SOUND_MPS,
        );
        let mut node = AcousticTransferNode::new(SpatialTransferConfig::default());
        node.set_transfer(&AcousticTransfer {
            emitter_id: "s".to_owned(),
            direct,
            early_reflections: Vec::new(),
            late_reverb: late,
            diffraction_edges: Vec::new(),
        });
        let rate = f64::from(RATE);
        let mut left: Vec<f64> = (0..6 * RATE as usize)
            .map(|i| {
                let t = i as f64 / rate;
                let burst = if t < 0.01 {
                    (PI * t / 0.01).sin() * (2.0 * PI * 400.0 * t).sin()
                } else {
                    0.0
                };
                let [l, r] = node.process_sample(burst as f32);
                f64::from(l).powi(2) + f64::from(r).powi(2)
            })
            .collect();
        for i in (0..left.len() - 1).rev() {
            left[i] += left[i + 1];
        }
        times
            .iter()
            .map(|t| 10.0 * left[(t * rate) as usize].log10())
            .collect()
    }

    /// The curve of a double-slope decay falls as the sum of its two exponentials does.
    #[test]
    fn a_second_slope_rings_on_under_the_first() {
        const TIMES: [f64; 6] = [0.1, 0.2, 0.4, 0.8, 1.6, 2.4];
        let (fast, slow, share) = (0.4, 3.0, 1e-2);
        let one = LateReverbEstimate {
            rt60_bands: [fast; 3],
            rt60_sec: fast,
            wet_gain: 0.3,
            ..LateReverbEstimate::default()
        };
        let two = LateReverbEstimate {
            second_slope: Some(kerf_geom::acoustics::LateDecaySlope {
                rt60_bands: [slow; 3],
                energy_share: share,
            }),
            ..one
        };
        let fall = |t: f64, rt: f64| rt * 10f64.powf(-6.0 * t / rt);
        let wanted =
            TIMES.map(|t| 10.0 * ((1.0 - share) * fall(t, fast) + share * fall(t, slow)).log10());
        let got = reverb_left(two, &TIMES);
        for i in 1..TIMES.len() {
            let (got, wanted) = (got[i] - got[0], wanted[i] - wanted[0]);
            assert!(
                (got - wanted).abs() < 3.0,
                "{} s: {got:.1} dB, not {wanted:.1}",
                TIMES[i]
            );
        }
        let alone = reverb_left(one, &TIMES);
        assert!(got[3] - alone[3] > 20.0, "{got:?} against {alone:?}");
    }
}
