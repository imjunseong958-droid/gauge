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
use crate::plugin::{process_fx_chunked, PluginInstance, DEFAULT_PLUGIN_BLOCK_FRAMES};
use crate::spatial::{
    AcousticTransferNode, AcousticTransferProvider, SpatialStage, SpatialTransferConfig,
};
use crate::{time_of, CHANNELS, CONTROL, RATE};
use kerf_geom::acoustics::{
    solve_retarded_direct_path, AcousticEmitter, AcousticListener, AcousticTransfer,
    LateReverbEstimate, SPEED_OF_SOUND_MPS,
};
use kerf_geom::lie::{Quat, Se3};
use kerf_kernel::program::{AudioSamplePoint, CompiledProgram, CpuScratch};
use kerf_model::{Catalog, Param, Time, Value};
use std::collections::VecDeque;
use std::f32::consts::TAU;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The kinds of effect the catalog has for sound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Eq3,
    Eq,
    Limiter,
    Compressor,
    Gate,
    Deesser,
    Denoise,
    Delay,
    Reverb,
    Plugin,
    Kernel,
    WorldMic,
}

impl Kind {
    pub(crate) fn of(fx: &str) -> Option<Self> {
        Some(match fx {
            "audio.eq3" => Self::Eq3,
            "audio.eq" => Self::Eq,
            "audio.limiter" => Self::Limiter,
            "audio.compressor" => Self::Compressor,
            "audio.gate" => Self::Gate,
            "audio.deesser" => Self::Deesser,
            "audio.denoise" => Self::Denoise,
            "audio.delay" => Self::Delay,
            "audio.reverb" => Self::Reverb,
            "audio.plugin" => Self::Plugin,
            "audio.kernel" => Self::Kernel,
            "audio.world_mic" => Self::WorldMic,
            _ => return None,
        })
    }

    fn fx(self) -> &'static str {
        match self {
            Self::Eq3 => "audio.eq3",
            Self::Eq => "audio.eq",
            Self::Limiter => "audio.limiter",
            Self::Compressor => "audio.compressor",
            Self::Gate => "audio.gate",
            Self::Deesser => "audio.deesser",
            Self::Denoise => "audio.denoise",
            Self::Delay => "audio.delay",
            Self::Reverb => "audio.reverb",
            Self::Plugin => "audio.plugin",
            Self::Kernel => "audio.kernel",
            Self::WorldMic => "audio.world_mic",
        }
    }

    /// Its parameters, in the order its processor reads them.
    fn names(self) -> &'static [&'static str] {
        match self {
            Self::Eq3 => &["low", "mid", "high"],
            Self::Eq => &["lowcut_hz", "presence_db"],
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
            Self::Plugin => &["mix"],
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

/// Static configuration for an `audio.plugin` (built-in or CLAP/VST3/NKS) effect stage.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PluginFxPlan {
    pub plugin_id: String,
    pub patch_path: Option<String>,
    pub params: Option<Vec<f32>>,
    pub macro_deltas: Vec<f32>,
    pub host_cmd: Option<Vec<String>>,
    pub base_dir: PathBuf,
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

fn parse_csv_f32(raw: &str) -> Option<Vec<f32>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let vals: Vec<f32> = trimmed
        .split(',')
        .filter_map(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .collect();
    (!vals.is_empty()).then_some(vals)
}

fn parse_host_cmd(raw: &str) -> Option<Vec<String>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(vec) = serde_json::from_str::<Vec<String>>(trimmed)
        && !vec.is_empty()
    {
        return Some(vec);
    }
    let parts: Vec<String> = trimmed.split_whitespace().map(str::to_owned).collect();
    (!parts.is_empty()).then_some(parts)
}

fn static_text(params: &kerf_model::Params, name: &str) -> Option<String> {
    match params.get(name) {
        Some(Param::Static(Value::Text(t))) if !t.trim().is_empty() => Some(t.trim().to_owned()),
        _ => None,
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
    plugin: Option<PluginFxPlan>,
    kernel: Option<CompiledAudioKernel>,
    world_mic: Option<WorldMicPlan>,
}

impl EffectPlan {
    /// External sidecar file referenced by this effect (such as a `.kerfpatch` snapshot),
    /// resolved against its `base_dir` for audio cache invalidation.
    pub(crate) fn external_file(&self) -> Option<PathBuf> {
        let plugin = self.plugin.as_ref()?;
        let raw = plugin.patch_path.as_deref()?;
        if raw.is_empty() {
            return None;
        }
        let p = Path::new(raw);
        Some(if p.is_absolute() {
            p.to_path_buf()
        } else {
            plugin.base_dir.join(p)
        })
    }

    /// `effect` as a plan resolving relative sidecar paths (`.kerfpatch`) against `base_dir`
    /// with optional 4D BVH [`AcousticTransferProvider`] binding for `audio.world_mic`.
    pub(crate) fn lower_with_acoustic(
        catalog: &Catalog,
        effect: &kerf_model::Effect,
        base_dir: Option<&Path>,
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
        let plugin = if kind == Kind::Plugin {
            let plugin_id = static_text(&effect.params, "plugin")
                .unwrap_or_else(|| "builtin.tape_channel".to_owned());
            let patch_path = static_text(&effect.params, "patch");
            let raw_params = static_text(&effect.params, "params").and_then(|s| parse_csv_f32(&s));
            let macro_deltas = static_text(&effect.params, "macros")
                .and_then(|s| parse_csv_f32(&s))
                .unwrap_or_default();
            let host_cmd = static_text(&effect.params, "host").and_then(|s| parse_host_cmd(&s));
            Some(PluginFxPlan {
                plugin_id,
                patch_path,
                params: raw_params,
                macro_deltas,
                host_cmd,
                base_dir: base_dir
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| PathBuf::from(".")),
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
            plugin,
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

/// Wraps a built-in or out-of-process CLAP/VST3/NKS [`PluginInstance`] as a streaming
/// chunk-size-invariant [`Processor`] with exact PDC latency reporting and latency-aligned
/// wet/dry mix.
struct PluginFxProcessor {
    instance: Option<Box<dyn PluginInstance>>,
    latency: usize,
    mix: f32,
    dry_scratch: Vec<f32>,
    dry_delay: VecDeque<f32>,
}

impl PluginFxProcessor {
    fn new(spec: Option<&PluginFxPlan>) -> Self {
        let Some(spec) = spec else {
            return Self {
                instance: None,
                latency: 0,
                mix: 1.0,
                dry_scratch: Vec::new(),
                dry_delay: VecDeque::new(),
            };
        };
        match crate::daw::PreparedPluginPool::global().checkout(
            &spec.plugin_id,
            spec.patch_path.as_deref(),
            spec.params.as_deref(),
            &spec.macro_deltas,
            spec.host_cmd.as_deref(),
            &spec.base_dir,
        ) {
            Ok(inst) => {
                let inst: Box<dyn PluginInstance> = Box::new(inst);
                let latency = inst.latency_samples();
                let mut dry_delay = VecDeque::with_capacity(latency * CHANNELS);
                dry_delay.resize(latency * CHANNELS, 0.0);
                Self {
                    instance: Some(inst),
                    latency,
                    mix: 1.0,
                    dry_scratch: Vec::new(),
                    dry_delay,
                }
            }
            Err(err) => {
                log::warn!(
                    "audio.plugin checkout failed for `{}` (passing dry signal through): {err}",
                    spec.plugin_id
                );
                Self {
                    instance: None,
                    latency: 0,
                    mix: 1.0,
                    dry_scratch: Vec::new(),
                    dry_delay: VecDeque::new(),
                }
            }
        }
    }
}

impl Processor for PluginFxProcessor {
    fn set(&mut self, values: &[f64]) {
        if let Some(&m) = values.first() {
            self.mix = m.clamp(0.0, 1.0) as f32;
        }
    }

    fn latency(&self) -> usize {
        self.latency
    }

    fn run(&mut self, frames: &mut [f32]) {
        let Some(inst) = self.instance.as_mut() else {
            return;
        };
        // Always maintain the latency-aligned dry delay line and advance the plugin state even
        // when `mix == 0` so PDC timing and stateful automation transitions stay phase-exact.
        let need_dry_blend = (self.mix - 1.0).abs() > 1e-6;
        if self.latency > 0 {
            self.dry_scratch.clear();
            if need_dry_blend {
                self.dry_scratch.reserve(frames.len());
            }
            for &orig in frames.iter() {
                self.dry_delay.push_back(orig);
                let delayed = self.dry_delay.pop_front().unwrap_or(0.0);
                if need_dry_blend {
                    self.dry_scratch.push(delayed);
                }
            }
        } else if need_dry_blend {
            self.dry_scratch.clear();
            self.dry_scratch.extend_from_slice(frames);
        }

        process_fx_chunked(inst.as_mut(), frames, DEFAULT_PLUGIN_BLOCK_FRAMES);

        if need_dry_blend {
            let wet = self.mix;
            let dry = 1.0 - wet;
            for (dst, &orig) in frames.iter_mut().zip(&self.dry_scratch) {
                *dst = orig * dry + *dst * wet;
            }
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
        Kind::Limiter => Box::new(dynamics::Limiter::new()),
        Kind::Compressor => Box::new(dynamics::Compressor::default()),
        Kind::Gate => Box::new(dynamics::Gate::default()),
        Kind::Deesser => Box::new(dynamics::Deesser::new(plan.fixed(0) != Some(0.0))),
        Kind::Denoise => Box::new(denoise::Denoise::new()),
        Kind::Delay => Box::new(echo::Echo::delay()),
        Kind::Reverb => Box::new(echo::Echo::reverb()),
        Kind::Plugin => Box::new(PluginFxProcessor::new(plan.plugin.as_ref())),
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
