//! The audio effects of the catalog (`audio.*`), as processors with state of their own.
//!
//! Each effect reads its parameters at its owner's time (a clip's own time, a bus's sequence
//! time) every [`CONTROL`](crate::CONTROL) samples, counted from that time's zero, so the
//! samples a processor makes do not depend on where blocks start. One whose parameters do not
//! change is set once.
//!
//! The linear effects are the filters FFmpeg has by those names (the same biquads, the same
//! echoes); the dynamics follow FFmpeg's detectors where its formulas are known
//! (`acompressor`, `agate`), and are Kerf's own where they are not
//! (the limiter, the de-esser, the denoiser).

mod biquad;
mod denoise;
mod dynamics;
mod echo;

pub use biquad::KWeighting;

use crate::curve::number;
use crate::spatial::{
    AcousticTransferNode, AcousticTransferProvider, SpatialStage, SpatialTransferConfig,
};
use crate::synth::{
    AnalogFilter, AnalogFilterKind, BbdChorus, BodyProfile, BodyResonator, HallFdnReverb,
    TapeHysteresis, Transformer,
};
use crate::{time_of, CONTROL, RATE};
use kerf_geom::acoustics::{
    solve_retarded_direct_path, AcousticEmitter, AcousticListener, AcousticTransfer,
    LateReverbEstimate, SPEED_OF_SOUND_MPS,
};
use kerf_geom::lie::{Quat, Se3};
use kerf_kernel::program::{AudioSamplePoint, CompiledProgram, CpuScratch};
use kerf_model::{Catalog, Param, Time, Value};
use std::f32::consts::TAU;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The kinds of effect the catalog has for sound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Eq3,
    Eq,
    PassiveEq,
    Limiter,
    Compressor,
    Gate,
    Deesser,
    Denoise,
    Delay,
    Reverb,
    AnalogFx,
    Kernel,
    WorldMic,
}

impl Kind {
    pub(crate) fn of(fx: &str) -> Option<Self> {
        Some(match fx {
            "audio.eq3" => Self::Eq3,
            "audio.eq" => Self::Eq,
            "audio.passive_eq" => Self::PassiveEq,
            "audio.limiter" => Self::Limiter,
            "audio.compressor" => Self::Compressor,
            "audio.gate" => Self::Gate,
            "audio.deesser" => Self::Deesser,
            "audio.denoise" => Self::Denoise,
            "audio.delay" => Self::Delay,
            "audio.reverb" => Self::Reverb,
            "audio.analog_fx" => Self::AnalogFx,
            "audio.kernel" => Self::Kernel,
            "audio.world_mic" => Self::WorldMic,
            _ => return None,
        })
    }

    fn fx(self) -> &'static str {
        match self {
            Self::Eq3 => "audio.eq3",
            Self::Eq => "audio.eq",
            Self::PassiveEq => "audio.passive_eq",
            Self::Limiter => "audio.limiter",
            Self::Compressor => "audio.compressor",
            Self::Gate => "audio.gate",
            Self::Deesser => "audio.deesser",
            Self::Denoise => "audio.denoise",
            Self::Delay => "audio.delay",
            Self::Reverb => "audio.reverb",
            Self::AnalogFx => "audio.analog_fx",
            Self::Kernel => "audio.kernel",
            Self::WorldMic => "audio.world_mic",
        }
    }

    /// Its parameters, in the order its processor reads them.
    fn names(self) -> &'static [&'static str] {
        match self {
            Self::Eq3 => &["low", "mid", "high"],
            Self::Eq => &["lowcut_hz", "presence_db"],
            Self::PassiveEq => &[
                "low_hz",
                "low_boost_db",
                "low_cut_db",
                "high_hz",
                "high_boost_db",
                "width",
                "high_cut_db",
                "high_cut_hz",
            ],
            Self::Limiter => &["limit_db", "release_ms"],
            Self::Compressor => &[
                "threshold_db",
                "ratio",
                "attack_ms",
                "release_ms",
                "makeup_db",
            ],
            Self::Gate => &["threshold_db", "ratio", "attack_ms", "release_ms"],
            Self::Deesser => &["amount"],
            Self::Denoise => &["reduction_db", "noise_db"],
            Self::Delay => &["time_ms", "feedback", "mix"],
            Self::Reverb => &["size", "mix"],
            Self::AnalogFx => &[
                "drive",
                "cutoff",
                "resonance",
                "tone",
                "rate",
                "decay",
                "mix",
            ],
            Self::Kernel => &[
                "freq", "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "mix",
            ],
            Self::WorldMic => &[
                "x",
                "y",
                "z",
                "vx",
                "vy",
                "vz",
                "listener_x",
                "listener_y",
                "listener_z",
                "listener_yaw",
                "directivity",
                "bypass",
                "mix",
            ],
        }
    }
}

/// Static topology selection for a pure-code `audio.analog_fx` stage.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct AnalogFxPlan {
    pub kind: String,
    pub drive: f64,
    pub cutoff: f64,
    pub resonance: f64,
    pub tone: f64,
    pub rate: f64,
    pub decay: f64,
    pub seed: u64,
}

/// Pre-compiled [`kerf_kernel::program::CompiledProgram`] for an `audio.kernel` stage.
#[derive(Clone)]
pub(crate) struct CompiledAudioKernel {
    pub code: String,
    pub program: Arc<CompiledProgram>,
}

impl std::fmt::Debug for CompiledAudioKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledAudioKernel")
            .field("code", &self.code)
            .finish()
    }
}

impl PartialEq for CompiledAudioKernel {
    fn eq(&self, other: &Self) -> bool {
        self.code == other.code
    }
}

fn static_text(params: &kerf_model::Params, name: &str) -> Option<String> {
    match params.get(name) {
        Some(Param::Static(Value::Text(t) | Value::Enum(t))) if !t.trim().is_empty() => {
            Some(t.trim().to_owned())
        }
        _ => None,
    }
}

fn static_number(params: &kerf_model::Params, name: &str, default: f64) -> f64 {
    match params.get(name) {
        Some(Param::Static(Value::Number(v))) if v.is_finite() => *v,
        _ => default,
    }
}

/// Static configuration for an `audio.world_mic` 4D acoustic transfer stage.
#[derive(Clone)]
pub(crate) struct WorldMicPlan {
    pub sequence_id: String,
    pub emitter_ref: String,
    pub provider: Option<Arc<AcousticTransferProvider>>,
}

impl std::fmt::Debug for WorldMicPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorldMicPlan")
            .field("sequence_id", &self.sequence_id)
            .field("emitter_ref", &self.emitter_ref)
            .field("has_provider", &self.provider.is_some())
            .finish()
    }
}

impl PartialEq for WorldMicPlan {
    fn eq(&self, other: &Self) -> bool {
        self.sequence_id == other.sequence_id
            && self.emitter_ref == other.emitter_ref
            && self.provider.is_some() == other.provider.is_some()
    }
}

/// An effect as the model gives it, its parameters filled in from the catalog.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct EffectPlan {
    kind: Kind,
    params: Vec<Param>,
    /// Which compressor an `audio.compressor` is.
    model: Option<String>,
    analog_fx: Option<AnalogFxPlan>,
    kernel: Option<CompiledAudioKernel>,
    world_mic: Option<WorldMicPlan>,
}

impl EffectPlan {
    /// External sidecar file referenced by this effect, if any.
    pub(crate) fn external_file(&self) -> Option<PathBuf> {
        None
    }

    /// `effect` as a plan with optional 4D BVH [`AcousticTransferProvider`] binding for
    /// `audio.world_mic`.
    pub(crate) fn lower_with_acoustic(
        catalog: &Catalog,
        effect: &kerf_model::Effect,
        _base_dir: Option<&Path>,
        sequence_id: &str,
        acoustic_provider: Option<Arc<AcousticTransferProvider>>,
    ) -> Option<Self> {
        let kind = Kind::of(effect.fx.as_str())?;
        let params = kind
            .names()
            .iter()
            .map(|name| {
                effect.params.get(*name).cloned().unwrap_or_else(|| {
                    Param::Static(
                        catalog
                            .fx(kind.fx())
                            .and_then(|fx| fx.find(name))
                            .map_or(Value::Number(0.0), |def| def.default.clone()),
                    )
                })
            })
            .collect();
        let analog_fx = if kind == Kind::AnalogFx {
            let fx_kind = static_text(&effect.params, "kind").unwrap_or_else(|| "tape".to_owned());
            Some(AnalogFxPlan {
                kind: fx_kind,
                drive: static_number(&effect.params, "drive", 1.2),
                cutoff: static_number(&effect.params, "cutoff", 4000.0),
                resonance: static_number(&effect.params, "resonance", 0.25),
                tone: static_number(&effect.params, "tone", 0.45),
                rate: static_number(&effect.params, "rate", 0.5),
                decay: static_number(&effect.params, "decay", 2.2),
                seed: static_number(&effect.params, "seed", 1.0).max(0.0).round() as u64,
            })
        } else {
            None
        };
        let kernel = if kind == Kind::Kernel {
            let code = static_text(&effect.params, "code")
                .unwrap_or_else(|| "vec2(left, right)".to_owned());
            let program = CompiledProgram::compile_audio(&code).ok()?;
            Some(CompiledAudioKernel {
                code,
                program: Arc::new(program),
            })
        } else {
            None
        };
        let world_mic = if kind == Kind::WorldMic {
            let emitter_ref = static_text(&effect.params, "emitter").unwrap_or_default();
            Some(WorldMicPlan {
                sequence_id: sequence_id.to_owned(),
                emitter_ref,
                provider: acoustic_provider,
            })
        } else {
            None
        };
        Some(Self {
            kind,
            params,
            model: static_text(&effect.params, "model"),
            analog_fx,
            kernel,
            world_mic,
        })
    }

    /// The value of each parameter at `at`; 0 for one that is not a number (an expression that
    /// divides by nought), which each effect then keeps inside its range.
    fn values(&self, at: Time, into: &mut Vec<f64>) {
        into.clear();
        into.extend(
            self.params
                .iter()
                .map(|param| finite(number(param, at, 0.0))),
        );
    }

    /// Whether parameter `index` is one number all through, and that number.
    fn fixed(&self, index: usize) -> Option<f64> {
        match &self.params[index] {
            Param::Static(value) => Some(value.as_number().unwrap_or(0.0)),
            param if !param.varies() => Some(number(param, Time::ZERO, 0.0)),
            _ => None,
        }
    }
}

/// What runs an effect on stereo samples. Its output is [`Processor::latency`] samples behind
/// its input; whatever holds it reads that much further ahead.
trait Processor: Send {
    /// Take the parameters' values (in [`Kind::names`] order) from here on.
    fn set(&mut self, values: &[f64]);
    /// How many samples its output is behind its input.
    fn latency(&self) -> usize {
        0
    }
    /// Run on interleaved stereo frames, in place.
    fn run(&mut self, frames: &mut [f32]);
    /// Run on interleaved stereo frames starting at `clip_sample` (relative to the effect origin)
    /// and `seq_sample` (absolute sample index in the enclosing sequence).
    fn run_at(&mut self, frames: &mut [f32], _clip_sample: i64, _seq_sample: i64) {
        self.run(frames);
    }
}

/// Zero-allocation sample-accurate [`Processor`] executing a pre-compiled `KernelDomain::Audio`
/// [`CompiledProgram`] across stereo audio streams.
struct AudioKernelProcessor {
    program: Option<Arc<CompiledProgram>>,
    scratch: CpuScratch,
    freq_hz: f32,
    mix: f32,
    /// Fixed 1-stage packed uniforms (`[time/prog/onset/mix, audio, p0..p3, p4..p7, c0, c1]`).
    packed: [[f32; 4]; 6],
}

impl AudioKernelProcessor {
    fn new(spec: Option<&CompiledAudioKernel>) -> Self {
        let program = spec.map(|k| Arc::clone(&k.program));
        let mut scratch = CpuScratch::new();
        let packed = [
            [0.0, 0.0, 0.0, 1.0],
            [0.0; 4],
            [0.0; 4],
            [0.0; 4],
            [1.0; 4],
            [0.0; 4],
        ];
        // Pre-warm scratch buffer capacity once at construction so real-time `run_at` allocates nothing.
        if let Some(ref prog) = program {
            let _ = prog.eval_audio_packed(&AudioSamplePoint::default(), &packed, &mut scratch);
        }
        Self {
            program,
            scratch,
            freq_hz: 440.0,
            mix: 1.0,
            packed,
        }
    }
}

impl Processor for AudioKernelProcessor {
    fn set(&mut self, values: &[f64]) {
        if let Some(&f) = values.first() {
            self.freq_hz = (f as f32).clamp(0.0, 24_000.0);
        }
        for i in 0..4 {
            self.packed[2][i] = values.get(1 + i).copied().unwrap_or(0.0) as f32;
            self.packed[3][i] = values.get(5 + i).copied().unwrap_or(0.0) as f32;
        }
        if let Some(&m) = values.get(9) {
            self.mix = m.clamp(0.0, 1.0) as f32;
            self.packed[0][3] = self.mix;
        }
    }

    fn run(&mut self, frames: &mut [f32]) {
        self.run_at(frames, 0, 0);
    }

    fn run_at(&mut self, frames: &mut [f32], clip_sample: i64, _seq_sample: i64) {
        let Some(program) = self.program.as_ref() else {
            return;
        };
        let wet = self.mix;
        if wet <= 1e-6 {
            return;
        }
        let dry = 1.0 - wet;
        let sr = RATE as f32;
        let inv_sr = 1.0 / sr;
        for (i, pair) in frames.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let sample_idx = clip_sample + i as i64;
            let sample_time = (sample_idx as f64 / f64::from(RATE)) as f32;
            let phase = (TAU as f64
                * f64::from(self.freq_hz)
                * (sample_idx as f64 * f64::from(inv_sr))) as f32;
            self.packed[0][0] = sample_time;
            let pt = AudioSamplePoint {
                left: pair[0],
                right: pair[1],
                env: 1.0,
                gain: 1.0,
                phase,
                freq_hz: self.freq_hz,
                sample_rate: sr,
                sample_time,
                norm_t: 0.0,
                sample_idx: sample_idx as f32,
                num_samples: sr,
            };
            let out = program.eval_audio_packed(&pt, &self.packed, &mut self.scratch);
            let wl = if out[0].is_finite() { out[0] } else { 0.0 };
            let wr = if out[1].is_finite() { out[1] } else { 0.0 };
            pair[0] = pair[0] * dry + wl * wet;
            pair[1] = pair[1] * dry + wr * wet;
        }
    }
}

enum AnalogFxEngine {
    Transformer(Box<Transformer>),
    Tape(Box<TapeHysteresis>),
    Chorus(Box<BbdChorus>),
    HallReverb(Box<HallFdnReverb>),
    Filter(Box<(AnalogFilter, AnalogFilter)>),
    Body(Box<(BodyResonator, BodyResonator)>),
}

/// Pure-code continuous-time analog/physical coloration [`Processor`] (`audio.analog_fx`)
/// with zero latency and bit-exact chunk-size invariance.
struct AnalogFxProcessor {
    engine: AnalogFxEngine,
    drive: f64,
    cutoff: f64,
    resonance: f64,
    tone: f64,
    mix: f32,
}

impl AnalogFxProcessor {
    fn new(spec: Option<&AnalogFxPlan>) -> Self {
        let sr = f64::from(RATE);
        let default = AnalogFxPlan {
            kind: "tape".to_owned(),
            drive: 1.2,
            cutoff: 4000.0,
            resonance: 0.25,
            tone: 0.45,
            rate: 0.5,
            decay: 2.2,
            seed: 1,
        };
        let p = spec.unwrap_or(&default);
        let engine = match p.kind.to_ascii_lowercase().as_str() {
            "transformer" => AnalogFxEngine::Transformer(Box::new(Transformer::new(sr))),
            "chorus" => AnalogFxEngine::Chorus(Box::new(BbdChorus::new(
                sr,
                p.rate.clamp(0.05, 10.0),
                p.tone.clamp(0.0, 1.0),
                1.0,
            ))),
            "hall_reverb" => AnalogFxEngine::HallReverb(Box::new(HallFdnReverb::new(
                sr,
                p.decay.clamp(0.1, 12.0),
                p.tone.clamp(0.0, 1.0),
                18.0,
                p.rate.clamp(0.0, 1.0),
                1.0,
            ))),
            "ladder_filter" => AnalogFxEngine::Filter(Box::new((
                AnalogFilter::new(AnalogFilterKind::Ladder4P, sr),
                AnalogFilter::new(AnalogFilterKind::Ladder4P, sr),
            ))),
            "svf_filter" => AnalogFxEngine::Filter(Box::new((
                AnalogFilter::new(AnalogFilterKind::Svf2P, sr),
                AnalogFilter::new(AnalogFilterKind::Svf2P, sr),
            ))),
            "sallen_key" => AnalogFxEngine::Filter(Box::new((
                AnalogFilter::new(AnalogFilterKind::SallenKey2P, sr),
                AnalogFilter::new(AnalogFilterKind::SallenKey2P, sr),
            ))),
            "diode_ladder" => AnalogFxEngine::Filter(Box::new((
                AnalogFilter::new(AnalogFilterKind::DiodeLadder4P, sr),
                AnalogFilter::new(AnalogFilterKind::DiodeLadder4P, sr),
            ))),
            "body_resonator" => {
                let profile = match p.decay.round() as i32 {
                    1 => BodyProfile::AcousticGuitar,
                    2 => BodyProfile::BowedWoodBody,
                    3 => BodyProfile::ElectricTinePickup,
                    4 => BodyProfile::Transparent,
                    _ => BodyProfile::SpruceSoundboard,
                };
                AnalogFxEngine::Body(Box::new((
                    BodyResonator::from_profile(profile, sr),
                    BodyResonator::from_profile(profile, sr),
                )))
            }
            _ => AnalogFxEngine::Tape(Box::new(TapeHysteresis::new(
                sr,
                p.drive.clamp(0.1, 8.0),
                p.tone.clamp(0.0, 1.0),
                0.35,
                p.rate.clamp(0.0, 1.0) * 0.25,
                p.seed,
            ))),
        };
        Self {
            engine,
            drive: p.drive.clamp(0.1, 8.0),
            cutoff: p.cutoff.clamp(25.0, 20_000.0),
            resonance: p.resonance.clamp(0.0, 1.05),
            tone: p.tone.clamp(0.0, 1.0),
            mix: 1.0,
        }
    }
}

impl Processor for AnalogFxProcessor {
    fn set(&mut self, values: &[f64]) {
        if values.len() < 7 {
            return;
        }
        self.drive = values[0].clamp(0.1, 8.0);
        self.cutoff = values[1].clamp(25.0, 20_000.0);
        self.resonance = values[2].clamp(0.0, 1.05);
        self.tone = values[3].clamp(0.0, 1.0);
        self.mix = values[6].clamp(0.0, 1.0) as f32;
    }

    fn run(&mut self, frames: &mut [f32]) {
        let sr = f64::from(RATE);
        let wet = self.mix;
        let dry = 1.0 - wet;
        for pair in frames.as_chunks_mut::<2>().0 {
            let l = f64::from(pair[0]);
            let r = f64::from(pair[1]);
            let (wl, wr) = match &mut self.engine {
                AnalogFxEngine::Transformer(t) => t.process_stereo(l, r, self.drive),
                AnalogFxEngine::Tape(t) => t.process_stereo(l, r),
                AnalogFxEngine::Chorus(c) => c.process_stereo(l, r),
                AnalogFxEngine::HallReverb(h) => h.process_stereo(l, r),
                AnalogFxEngine::Filter(pair_f) => (
                    pair_f
                        .0
                        .process(l, self.cutoff, self.resonance, self.drive, self.tone, sr),
                    pair_f
                        .1
                        .process(r, self.cutoff, self.resonance, self.drive, self.tone, sr),
                ),
                AnalogFxEngine::Body(pair_b) => (pair_b.0.process(l), pair_b.1.process(r)),
            };
            pair[0] = pair[0] * dry + (wl as f32) * wet;
            pair[1] = pair[1] * dry + (wr as f32) * wet;
        }
    }
}

/// Control-rate stride for `audio.world_mic` BVH acoustic transfer updates (256 samples @ 48 kHz
/// = 187.5 Hz, within the 60–240 Hz LTV adiabatic control band and strictly chunk-size invariant).
const WORLD_MIC_CTRL_STEP: i64 = 256;

/// Streaming 4D acoustic transfer [`Processor`] executing `audio.world_mic` via
/// [`AcousticTransferNode`] or exact bit-identical [`SpatialStage::Bypass`] ($\mathcal{P}=I$).
struct WorldMicProcessor {
    plan: Option<WorldMicPlan>,
    stage: SpatialStage,
    emitter_pos: [f64; 3],
    emitter_vel: [f64; 3],
    listener_pos: [f64; 3],
    listener_yaw_deg: f64,
    directivity: f64,
    bypass: bool,
    mix: f32,
    transfer_dirty: bool,
    last_ctrl_bucket: Option<i64>,
}

impl WorldMicProcessor {
    fn new(plan: Option<&WorldMicPlan>) -> Self {
        Self {
            plan: plan.cloned(),
            stage: SpatialStage::Bypass,
            emitter_pos: [0.0; 3],
            emitter_vel: [0.0; 3],
            listener_pos: [0.0, 1.0, 2.5],
            listener_yaw_deg: 0.0,
            directivity: 0.0,
            bypass: false,
            mix: 1.0,
            transfer_dirty: true,
            last_ctrl_bucket: None,
        }
    }

    fn update_transfer_at(&mut self, seq_sample: i64) {
        let emitter_id = self
            .plan
            .as_ref()
            .filter(|p| !p.emitter_ref.is_empty())
            .map_or_else(|| "world_mic".to_owned(), |p| p.emitter_ref.clone());
        let emitter = AcousticEmitter {
            id: emitter_id.clone(),
            position: self.emitter_pos,
            velocity: self.emitter_vel,
            forward: [0.0, 0.0, 1.0],
            directivity: self.directivity.clamp(0.0, 1.0),
            gain: 1.0,
            entity_id: None,
        };
        let yaw_rad = self.listener_yaw_deg.to_radians();
        let listener = AcousticListener::new(
            Se3::new(
                Quat::from_axis_angle([0.0, 1.0, 0.0], yaw_rad),
                self.listener_pos,
            ),
            [0.0; 3],
        );
        let t = time_of(seq_sample.max(0));
        let transfer = if let Some(plan) = &self.plan
            && let Some(provider) = &plan.provider
        {
            provider(&plan.sequence_id, &plan.emitter_ref, t, &emitter, &listener)
        } else {
            let (direct, _) =
                solve_retarded_direct_path(&emitter, &listener, 0.35, SPEED_OF_SOUND_MPS);
            AcousticTransfer {
                emitter_id,
                direct,
                early_reflections: Vec::new(),
                late_reverb: LateReverbEstimate::default(),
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
        self.transfer_dirty = false;
    }
}

impl Processor for WorldMicProcessor {
    fn set(&mut self, values: &[f64]) {
        if values.len() < 13 {
            return;
        }
        self.emitter_pos = [values[0], values[1], values[2]];
        self.emitter_vel = [values[3], values[4], values[5]];
        self.listener_pos = [values[6], values[7], values[8]];
        self.listener_yaw_deg = values[9];
        self.directivity = values[10].clamp(0.0, 1.0);
        self.bypass = values[11] >= 0.5;
        self.mix = values[12].clamp(0.0, 1.0) as f32;
        if self.bypass {
            self.stage = SpatialStage::Bypass;
        }
        self.transfer_dirty = true;
    }

    fn run(&mut self, frames: &mut [f32]) {
        self.run_at(frames, 0, 0);
    }

    fn run_at(&mut self, frames: &mut [f32], _clip_sample: i64, seq_sample: i64) {
        // Exact bit-identical P = I bypass (zero overhead when bypassed or mix == 0).
        if self.bypass || self.mix <= 1e-6 {
            return;
        }
        let total = (frames.len() / 2) as i64;
        let wet = self.mix;
        let dry = 1.0 - wet;
        let full_wet = (wet - 1.0).abs() <= 1e-6;
        let mut done = 0i64;
        while done < total {
            let cur = seq_sample + done;
            let bucket = cur.div_euclid(WORLD_MIC_CTRL_STEP);
            let phase = cur.rem_euclid(WORLD_MIC_CTRL_STEP);
            let until = (done + WORLD_MIC_CTRL_STEP - phase).min(total);
            if self.transfer_dirty
                || self.stage.is_bypass()
                || self.last_ctrl_bucket != Some(bucket)
            {
                let ctrl_sample = bucket * WORLD_MIC_CTRL_STEP;
                self.update_transfer_at(ctrl_sample);
                self.last_ctrl_bucket = Some(bucket);
            }
            let slice = &mut frames[(done * 2) as usize..(until * 2) as usize];
            if let SpatialStage::Active(node) = &mut self.stage {
                if full_wet {
                    node.process_interleaved_in_place(slice);
                } else {
                    for pair in slice.as_chunks_mut::<2>().0 {
                        let mono = 0.5 * (pair[0] + pair[1]);
                        let [wl, wr] = node.process_sample(mono);
                        pair[0] = pair[0] * dry + wl * wet;
                        pair[1] = pair[1] * dry + wr * wet;
                    }
                }
            }
            done = until;
        }
    }
}

fn processor(plan: &EffectPlan) -> Box<dyn Processor> {
    match plan.kind {
        Kind::Eq3 => Box::new(biquad::Eq3::new([
            plan.fixed(0) != Some(0.0),
            plan.fixed(1) != Some(0.0),
            plan.fixed(2) != Some(0.0),
        ])),
        Kind::Eq => Box::new(biquad::ChannelEq::new([
            plan.fixed(0).is_none_or(|lowcut| lowcut > 0.0),
            plan.fixed(1) != Some(0.0),
        ])),
        Kind::PassiveEq => Box::new(biquad::PassiveEq::new()),
        Kind::Limiter => Box::new(dynamics::Limiter::new()),
        Kind::Compressor => match plan.model.as_deref() {
            Some("opto") => Box::new(dynamics::Opto::default()),
            Some("fet") => Box::new(dynamics::Fet::default()),
            _ => Box::new(dynamics::Compressor::default()),
        },
        Kind::Gate => Box::new(dynamics::Gate::default()),
        Kind::Deesser => Box::new(dynamics::Deesser::new(plan.fixed(0) != Some(0.0))),
        Kind::Denoise => Box::new(denoise::Denoise::new()),
        Kind::Delay => Box::new(echo::Echo::delay()),
        Kind::Reverb => Box::new(echo::Echo::reverb()),
        Kind::AnalogFx => Box::new(AnalogFxProcessor::new(plan.analog_fx.as_ref())),
        Kind::Kernel => Box::new(AudioKernelProcessor::new(plan.kernel.as_ref())),
        Kind::WorldMic => Box::new(WorldMicProcessor::new(plan.world_mic.as_ref())),
    }
}

/// An effect running, its parameters read at times counted from `origin`.
pub(crate) struct Effect {
    plan: EffectPlan,
    origin: Time,
    /// The sample of `origin`, which parameters are read again every CONTROL samples from.
    zero: i64,
    varies: bool,
    /// The values last set, once they are.
    set: bool,
    values: Vec<f64>,
    /// The values read at the latest control point, held so that reading them allocates
    /// nothing.
    read: Vec<f64>,
    processor: Box<dyn Processor>,
}

impl Effect {
    /// `plan` running, its parameters keyed to times counted from sample `origin`'s time.
    pub(crate) fn new(plan: &EffectPlan, origin: Time) -> Self {
        let count = plan.params.len();
        Self {
            varies: plan.params.iter().any(Param::varies),
            processor: processor(plan),
            plan: plan.clone(),
            origin,
            zero: crate::sample_of(origin),
            set: false,
            values: Vec::with_capacity(count),
            read: Vec::with_capacity(count),
        }
    }

    pub(crate) fn latency(&self) -> usize {
        self.processor.latency()
    }

    /// Run on interleaved stereo `frames`, the first of which is sample `at` of the sequence.
    pub(crate) fn run(&mut self, frames: &mut [f32], at: i64) {
        if !self.varies {
            if !self.set {
                self.plan.values(Time::ZERO, &mut self.values);
                self.processor.set(&self.values);
                self.set = true;
            }
            self.processor.run_at(frames, at - self.zero, at);
            return;
        }
        let total = (frames.len() / 2) as i64;
        let mut done = 0;
        while done < total {
            let n = at + done;
            // Up to the next multiple of CONTROL counted from the origin's sample.
            let phase = (n - self.zero).rem_euclid(CONTROL);
            let until = (done + CONTROL - phase).min(total);
            if !self.set || phase == 0 {
                self.plan.values(time_of(n) - self.origin, &mut self.read);
                if !self.set || self.read != self.values {
                    self.processor.set(&self.read);
                    std::mem::swap(&mut self.read, &mut self.values);
                    self.set = true;
                }
            }
            self.processor.run_at(
                &mut frames[(done * 2) as usize..(until * 2) as usize],
                n - self.zero,
                n,
            );
            done = until;
        }
    }
}

/// Effects run one after another, and how far behind their input the last one's output is.
pub(crate) struct Chain {
    effects: Vec<Effect>,
}

impl Chain {
    pub(crate) fn new(plans: &[EffectPlan], origin: Time) -> Self {
        Self {
            effects: plans.iter().map(|plan| Effect::new(plan, origin)).collect(),
        }
    }

    pub(crate) fn latency(&self) -> usize {
        self.effects.iter().map(Effect::latency).sum()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.effects.is_empty()
    }

    /// Run every effect on `frames`, whose first is sample `at` as the first effect hears it;
    /// each effect after one that delays hears it that much later.
    pub(crate) fn run(&mut self, frames: &mut [f32], at: i64) {
        let mut at = at;
        for effect in &mut self.effects {
            effect.run(frames, at);
            at -= effect.latency() as i64;
        }
    }
}

/// `value`, or 0 where it is not a finite number.
pub(crate) fn finite(value: f64) -> f64 {
    if value.is_finite() {
        value
    } else {
        0.0
    }
}

/// What a filter or detector holds, flushed to nought once it has decayed 600 dB below full
/// scale, far past hearing, before it becomes subnormal and slow to compute with.
pub(crate) fn flushed(value: f64) -> f64 {
    if value.abs() < 1e-30 {
        0.0
    } else {
        value
    }
}
