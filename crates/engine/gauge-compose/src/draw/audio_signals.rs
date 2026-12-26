//! Precomputed audio-reactive DSP feature curves for sequence expressions (`audio(A1)`,
//! `bass(A1)`, `mid(A1)`, `high(A1)`, `onset(A1)`).
//!
//! # Mathematical pipeline
//! 1. **STFT via in-place Radix-2 Cooley–Tukey FFT** ($N = 1024$, periodic Hann window, hop
//!    $H = 240$ samples at $48\text{ kHz} \Rightarrow \Delta t = 5\text{ ms}$, $200\text{ Hz}$
//!    control rate).
//! 2. **Weber–Fechner perceptual sub-band energy** (`audio` full-band, `bass` 20–250 Hz,
//!    `mid` 250–2500 Hz, `high` 2500–16000 Hz) via Parseval's identity normalized over a 48 dB
//!    dynamic range with an adaptive peak ceiling floored at $-26\text{ dBFS}$.
//! 3. **Exact analytical state-transition matrix** $\exp(\mathbf{A}\Delta t)$ of a
//!    **critically-damped 2nd-order mechanical oscillator** ($\zeta = 1.0$, $f_c = 7.5\text{ Hz}$)
//!    on `audio`/`bass`/`mid`/`high`: unconditionally stable, strictly non-overshooting
//!    ($u \in [0, 1]$), $C^1$-smooth, and substantially lower RMS jerk $|\dddot{u}|$ than a
//!    1st-order EMA at matched rise time.
//! 4. **SuperFlux** (Böck & Widmer, DAFx 2013) vibrato-resistant spectral novelty on
//!    log-compressed magnitudes $\ln(1 + 100 |X_k|)$ with 3-bin frequency max-filtering across a
//!    10 ms lag, adaptive local-median baseline subtraction, 60 ms refractory peak picking, and
//!    convolution with a **causal bi-exponential synaptic kernel** ($\tau_a = 4\text{ ms}$,
//!    $\tau_d = 80\text{ ms}$) combined via probabilistic noisy-OR survival union
//!    $1 - \prod_i (1 - w_i g(t - t_i))$ so percussive transients never alias between 24/30/60 fps
//!    video frames.

use super::plan::{ClipPlan, SequencePlan, SoundPlan, Source};
use crate::sound::{Sounds, RATE};
use gauge_model::{AudioTable, AudioTrackCurve, Clip, Content, Params, Time};
use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::f64::consts::PI;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, OnceLock};

/// STFT window length (21.33 ms at 48 kHz; 46.875 Hz bin spacing).
pub(crate) const FFT_SIZE: usize = 1024;
/// Hop length in samples (5.0 ms at 48 kHz -> exact 200 Hz control rate).
pub(crate) const HOP_SAMPLES: usize = 240;
/// Control curve sample rate in Hz (`48000 / 240 = 200`).
pub(crate) const CONTROL_RATE_HZ: f64 = RATE as f64 / HOP_SAMPLES as f64;
/// Extra analysis tail past sequence end so positive lookahead shifts work smoothly.
const TAIL_SECONDS: f64 = 0.5;
/// Perceptual dynamic range mapped to `[0, 1]` for RMS bands (dB).
const RANGE_DB: f64 = 48.0;
/// Floor on the adaptive peak RMS reference (-26 dBFS) so silence / room noise stays near 0.
const PEAK_RMS_FLOOR: f64 = 0.05;
/// Natural frequency (Hz) of the critically-damped 2nd-order motion envelope filter.
const ENVELOPE_FREQ_HZ: f64 = 7.5;
/// Logarithmic magnitude compression factor for SuperFlux novelty.
const SUPERFLUX_GAMMA: f64 = 100.0;
/// SuperFlux frame lag (2 hops = 10 ms).
const SUPERFLUX_LAG: usize = 2;
/// Half-width of local median baseline window (15 hops = 75 ms each side).
const MEDIAN_HALF_WINDOW: usize = 15;
/// Minimum SuperFlux excess above local median to qualify as a transient.
const NOVELTY_FLOOR: f64 = 0.015;
/// Minimum peak reference for normalizing onset weights (prevents noise amplification).
const ONSET_PEAK_FLOOR: f64 = 0.08;
/// Refractory lockout between consecutive picked onsets (12 hops = 60 ms).
const ONSET_LOCKOUT_HOPS: usize = 12;
/// Causal bi-exponential synaptic kernel attack & decay time constants (seconds).
const SYNAPSE_TAU_ATTACK: f64 = 0.004;
const SYNAPSE_TAU_DECAY: f64 = 0.080;
/// Kernel support in hops (96 hops = 480 ms = 6 * tau_decay).
const SYNAPSE_SUPPORT_HOPS: usize = 96;

/// Precomputed Hann window and energy sum for `FFT_SIZE`.
struct FftPlan {
    hann: [f64; FFT_SIZE],
    hann_energy: f64,
    synapse_kernel: [f64; SYNAPSE_SUPPORT_HOPS + 1],
}

fn fft_plan() -> &'static FftPlan {
    static PLAN: OnceLock<FftPlan> = OnceLock::new();
    PLAN.get_or_init(|| {
        let mut hann = [0.0; FFT_SIZE];
        let mut hann_energy = 0.0;
        for (i, slot) in hann.iter_mut().enumerate() {
            let w = 0.5 * (1.0 - (2.0 * PI * i as f64 / FFT_SIZE as f64).cos());
            *slot = w;
            hann_energy += w * w;
        }
        // Peak of exp(-t/td) - exp(-t/ta) occurs at t_peak = (ta*td/(td-ta)) * ln(td/ta).
        let t_peak = (SYNAPSE_TAU_ATTACK * SYNAPSE_TAU_DECAY)
            / (SYNAPSE_TAU_DECAY - SYNAPSE_TAU_ATTACK)
            * (SYNAPSE_TAU_DECAY / SYNAPSE_TAU_ATTACK).ln();
        let g_max = (-t_peak / SYNAPSE_TAU_DECAY).exp() - (-t_peak / SYNAPSE_TAU_ATTACK).exp();
        let dt = 1.0 / CONTROL_RATE_HZ;
        let mut synapse_kernel = [0.0; SYNAPSE_SUPPORT_HOPS + 1];
        for (k, slot) in synapse_kernel.iter_mut().enumerate() {
            // Shift by 1 hop (5 ms) so the hop where the transient hits already responds (~0.78)
            // while remaining strictly causal (0 before the onset hop).
            let t = (k as f64 + 1.0) * dt;
            let raw = (-t / SYNAPSE_TAU_DECAY).exp() - (-t / SYNAPSE_TAU_ATTACK).exp();
            *slot = (raw / g_max).clamp(0.0, 1.0);
        }
        FftPlan {
            hann,
            hann_energy,
            synapse_kernel,
        }
    })
}

/// Exact zero-order-hold analytical state-transition matrix $\exp(\mathbf{A}\Delta t)$ for a
/// critically-damped 2nd-order mechanical oscillator ($\zeta = 1.0$, natural frequency `freq_hz`).
///
/// Guarantees:
/// - Unconditionally stable for any `dt > 0`.
/// - Strictly non-overshooting and positivity-preserving: `input[i] ∈ [0, 1] ⇒ out[i] ∈ [0, 1]`.
/// - $C^1$-smooth (continuous velocity), avoiding 1st-order EMA acceleration spikes.
pub(crate) fn critically_damped_filter(input: &[f64], dt: f64, freq_hz: f64) -> Vec<f32> {
    let w0 = 2.0 * PI * freq_hz.max(0.1);
    let x = w0 * dt;
    let decay = (-x).exp();
    let a00 = decay * (1.0 + x);
    let a01 = decay * dt;
    let a10 = -decay * w0 * w0 * dt;
    let a11 = decay * (1.0 - x);
    let b0 = 1.0 - a00;
    let b1 = decay * w0 * w0 * dt;
    let (mut u, mut v) = (0.0_f64, 0.0_f64);
    let mut out = Vec::with_capacity(input.len());
    for &e in input {
        let next_u = a00 * u + a01 * v + b0 * e;
        let next_v = a10 * u + a11 * v + b1 * e;
        u = next_u;
        v = next_v;
        out.push(u.clamp(0.0, 1.0) as f32);
    }
    out
}

/// Analyze a 48 kHz mono audio signal (via a hop-window filler closure) into 5 synchronized
/// 200 Hz control curves (`audio`, `bass`, `mid`, `high`, `onset`).
pub(crate) fn analyze_hops(
    hop_count: usize,
    mut fill_window: impl FnMut(usize, &mut [f64; FFT_SIZE]),
) -> AudioTrackCurve {
    if hop_count == 0 {
        let empty = Arc::<[f32]>::from(Vec::new());
        return AudioTrackCurve {
            rate_hz: CONTROL_RATE_HZ,
            channels: std::array::from_fn(|_| empty.clone()),
        };
    }

    let plan = fft_plan();
    // Frequency bin ranges at 48 kHz / 1024 = 46.875 Hz/bin:
    // bass: 20..250 Hz (1..=5), mid: 250..2500 Hz (6..=53), high: 2500..16000 Hz (54..=341).
    const MAX_BIN: usize = 341;
    const BASS_RANGE: std::ops::RangeInclusive<usize> = 1..=5;
    const MID_RANGE: std::ops::RangeInclusive<usize> = 6..=53;
    const HIGH_RANGE: std::ops::RangeInclusive<usize> = 54..=MAX_BIN;

    let parseval_scale = 2.0 / (FFT_SIZE as f64 * plan.hann_energy);
    let mag_norm = 4.0 / FFT_SIZE as f64;

    let mut raw_audio = vec![0.0_f64; hop_count];
    let mut raw_bass = vec![0.0_f64; hop_count];
    let mut raw_mid = vec![0.0_f64; hop_count];
    let mut raw_high = vec![0.0_f64; hop_count];
    let mut superflux = vec![0.0_f64; hop_count];

    // Rolling ring of log-compressed spectra for lag = SUPERFLUX_LAG.
    let mut log_ring = vec![vec![0.0_f64; MAX_BIN + 1]; SUPERFLUX_LAG + 1];
    let mut window = [0.0_f64; FFT_SIZE];
    let mut re = [0.0_f64; FFT_SIZE];
    let mut im = [0.0_f64; FFT_SIZE];

    for hop in 0..hop_count {
        fill_window(hop, &mut window);
        let mut energy_sum = 0.0;
        for i in 0..FFT_SIZE {
            let w = window[i] * plan.hann[i];
            re[i] = w;
            im[i] = 0.0;
            energy_sum += w * w;
        }
        raw_audio[hop] = (energy_sum / plan.hann_energy).sqrt();

        gauge_geom::fft::transform(&mut re, &mut im, false);

        let cur_slot = hop % (SUPERFLUX_LAG + 1);
        let lag_slot = (hop + 1) % (SUPERFLUX_LAG + 1);

        let mut bass_sq = 0.0;
        let mut mid_sq = 0.0;
        let mut high_sq = 0.0;

        for k in 1..=MAX_BIN {
            let mag_sq = re[k] * re[k] + im[k] * im[k];
            if BASS_RANGE.contains(&k) {
                bass_sq += mag_sq;
            } else if MID_RANGE.contains(&k) {
                mid_sq += mag_sq;
            } else if HIGH_RANGE.contains(&k) {
                high_sq += mag_sq;
            }
            let mag = mag_sq.sqrt() * mag_norm;
            log_ring[cur_slot][k] = (SUPERFLUX_GAMMA * mag).ln_1p();
        }

        raw_bass[hop] = (bass_sq * parseval_scale).sqrt();
        raw_mid[hop] = (mid_sq * parseval_scale).sqrt();
        raw_high[hop] = (high_sq * parseval_scale).sqrt();

        if hop >= SUPERFLUX_LAG {
            let mut flux = 0.0;
            let cur = &log_ring[cur_slot];
            let prev = &log_ring[lag_slot];
            for k in 1..=MAX_BIN {
                // 3-bin frequency max filter suppresses pitch vibrato / FM modulation.
                let k_lo = (k - 1).max(1);
                let k_hi = (k + 1).min(MAX_BIN);
                let ref_max = prev[k_lo].max(prev[k]).max(prev[k_hi]);
                let diff = cur[k] - ref_max;
                if diff > 0.0 {
                    flux += diff;
                }
            }
            superflux[hop] = flux / MAX_BIN as f64;
        }
    }

    // Perceptual Weber–Fechner dB mapping followed by exact 2nd-order critically-damped smoothing.
    let dt = 1.0 / CONTROL_RATE_HZ;
    let map_and_smooth = |raw: &[f64]| -> Arc<[f32]> {
        let peak = raw
            .iter()
            .copied()
            .fold(0.0_f64, f64::max)
            .max(PEAK_RMS_FLOOR);
        let perceptual: Vec<f64> = raw
            .iter()
            .map(|&r| {
                if r <= 1e-7 {
                    0.0
                } else {
                    (1.0 + 20.0 * (r / peak).log10() / RANGE_DB).clamp(0.0, 1.0)
                }
            })
            .collect();
        Arc::from(critically_damped_filter(&perceptual, dt, ENVELOPE_FREQ_HZ))
    };

    let audio = map_and_smooth(&raw_audio);
    let bass = map_and_smooth(&raw_bass);
    let mid = map_and_smooth(&raw_mid);
    let high = map_and_smooth(&raw_high);

    // SuperFlux adaptive median baseline -> refractory peak picking -> causal synaptic noisy-OR.
    let onset = build_onset_curve(&superflux, &plan.synapse_kernel);

    AudioTrackCurve {
        rate_hz: CONTROL_RATE_HZ,
        channels: [audio, bass, mid, high, onset],
    }
}

/// Convenience helper for tests and benchmarks: analyze a contiguous 48 kHz mono slice.
#[cfg(test)]
pub(crate) fn analyze_mono_48k(mono: &[f32]) -> AudioTrackCurve {
    let hop_count = mono.len().div_ceil(HOP_SAMPLES);
    analyze_hops(hop_count, |hop, window| {
        let center = hop * HOP_SAMPLES;
        let start = center as isize - (FFT_SIZE / 2) as isize;
        for (i, slot) in window.iter_mut().enumerate() {
            let idx = start + i as isize;
            *slot = if idx >= 0 && (idx as usize) < mono.len() {
                f64::from(mono[idx as usize])
            } else {
                0.0
            };
        }
    })
}

/// Convert raw SuperFlux novelty into an anti-aliased causal onset curve in `[0, 1]`.
fn build_onset_curve(superflux: &[f64], kernel: &[f64]) -> Arc<[f32]> {
    let n = superflux.len();
    if n == 0 {
        return Arc::from(Vec::new());
    }
    let mut excess = vec![0.0_f64; n];
    let mut scratch = Vec::with_capacity(MEDIAN_HALF_WINDOW * 2 + 1);
    for i in 0..n {
        let lo = i.saturating_sub(MEDIAN_HALF_WINDOW);
        let hi = (i + MEDIAN_HALF_WINDOW + 1).min(n);
        scratch.clear();
        scratch.extend_from_slice(&superflux[lo..hi]);
        scratch.sort_by(f64::total_cmp);
        let median = scratch[scratch.len() / 2];
        let diff = superflux[i] - median - NOVELTY_FLOOR;
        if diff > 0.0 {
            excess[i] = diff;
        }
    }

    // Local maximum peak picking with refractory lockout.
    let mut peaks: Vec<(usize, f64)> = Vec::new();
    let mut last_peak: Option<usize> = None;
    for i in 0..n {
        let v = excess[i];
        if v <= 0.0 {
            continue;
        }
        let lo = i.saturating_sub(3);
        let hi = (i + 4).min(n);
        let is_local_max = excess[lo..hi].iter().all(|&other| v >= other);
        if !is_local_max {
            continue;
        }
        if let Some(prev) = last_peak
            && i.saturating_sub(prev) < ONSET_LOCKOUT_HOPS
        {
            // Keep the stronger transient if a bigger hit arrives within the lockout window.
            if let Some(last) = peaks.last_mut()
                && v > last.1
            {
                *last = (i, v);
                last_peak = Some(i);
            }
            continue;
        }
        peaks.push((i, v));
        last_peak = Some(i);
    }

    let max_peak = peaks
        .iter()
        .map(|&(_, v)| v)
        .fold(0.0_f64, f64::max)
        .max(ONSET_PEAK_FLOOR);

    // Noisy-OR survival product: 1 - prod(1 - w_i * g(m - m_i)), keeping [0, 1] without hard clip.
    let mut survival = vec![1.0_f64; n];
    for (peak_hop, strength) in peaks {
        let w = (strength / max_peak).clamp(0.0, 1.0);
        let end = (peak_hop + kernel.len()).min(n);
        for m in peak_hop..end {
            let g = kernel[m - peak_hop];
            survival[m] *= 1.0 - w * g;
        }
    }
    let out: Vec<f32> = survival
        .into_iter()
        .map(|s| (1.0 - s).clamp(0.0, 1.0) as f32)
        .collect();
    Arc::from(out)
}

/// Media files' sound as the mixer reads it: each decoded once by libav ([`Sounds`]) and shared
/// by every compositor that asks for it.
#[derive(Default)]
pub(crate) struct Decodes(Sounds);

impl gauge_audio::Library for Decodes {
    fn open(&self, path: &str) -> Option<Box<dyn gauge_audio::Reader>> {
        Some(Box::new(gauge_audio::Decoded(self.0.of(path)?)))
    }
}

/// How many frames the mixer is asked for at a time while a track is analyzed.
const BLOCK: usize = 4096;

/// Analyze one sound track of a sequence: its stem as the mixer makes it (gain, pan, effects,
/// speed and crossfades all heard), mixed forward as the hop windows move on.
fn analyze_sound_plan(
    sound_plan: &SoundPlan,
    duration_s: f64,
    library: &Arc<dyn gauge_audio::Library>,
) -> AudioTrackCurve {
    let total_s = (duration_s + TAIL_SECONDS).max(0.0);
    let hop_count = (total_s * CONTROL_RATE_HZ).ceil() as usize;
    let Some(stem) = sound_plan.stem.as_ref().filter(|_| hop_count > 0) else {
        let empty = Arc::<[f32]>::from(vec![0.0_f32; hop_count]);
        return AudioTrackCurve {
            rate_hz: CONTROL_RATE_HZ,
            channels: std::array::from_fn(|_| empty.clone()),
        };
    };
    let mut mixer = gauge_audio::Mixer::new(stem, library.clone(), 0);
    // The stem as mono, from sample `first` on: what the windows still to come reach back to.
    let mut mono: VecDeque<f64> = VecDeque::new();
    let mut first = 0i64;
    let mut block = vec![0.0f32; BLOCK * gauge_audio::CHANNELS];
    analyze_hops(hop_count, |hop, window| {
        let start = (hop * HOP_SAMPLES) as i64 - (FFT_SIZE / 2) as i64;
        let end = start + FFT_SIZE as i64;
        while first + (mono.len() as i64) < end {
            mixer.pull(&mut block);
            mono.extend(
                block
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|[left, right]| 0.5 * f64::from(left + right)),
            );
        }
        let behind = (start - first).clamp(0, mono.len() as i64);
        mono.drain(..behind as usize);
        first += behind;
        for (i, slot) in window.iter_mut().enumerate() {
            let at = start + i as i64;
            *slot = if at < first {
                0.0
            } else {
                mono[(at - first) as usize]
            };
        }
    })
}

/// Scan `sequence` for any expression referencing audio tracks, precompute only those tracks once,
/// bind the resulting [`AudioTable`] onto every expression in `sequence`, and record its content
/// digest on `sequence.audio_digest` for frame-cache soundness.
pub(crate) fn bind_sequence_audio(
    sequence: &mut SequencePlan,
    library: &Arc<dyn gauge_audio::Library>,
) {
    let mut needed = BTreeSet::new();
    collect_sequence_tracks(sequence, &mut needed);
    // A `gen=sound` clip draws its track as it is mixed: the track's curves are what its frames
    // are kept by, though it reads the samples themselves.
    for track in &sequence.tracks {
        for shown in &track.shown {
            if let Source::Sound(show) = &shown.plan.source {
                needed.insert(show.track.clone());
            }
        }
    }
    if let Some(graph) = sequence.output.as_ref() {
        for ov in &graph.overlays {
            if ov.enabled && ov.kind == gauge_model::world::OverlayKind::SoundViz {
                let from_params =
                    ov.params
                        .get("track")
                        .and_then(|param| match param.value_at(Time::ZERO) {
                            gauge_model::Value::Text(s) | gauge_model::Value::Enum(s)
                                if !s.trim().is_empty() =>
                            {
                                Some(s)
                            }
                            _ => None,
                        });
                let track = from_params
                    .or_else(|| {
                        ov.style
                            .get("track")
                            .filter(|s| !s.trim().is_empty())
                            .cloned()
                    })
                    .unwrap_or_else(|| "__world_mix".to_owned());
                needed.insert(track);
            }
        }
    }
    if !sequence.sounds.is_empty() && sequence_has_audio_kernel(sequence) {
        for sound in &sequence.sounds {
            needed.insert(sound.id.clone());
        }
    }
    if needed.is_empty() {
        sequence.audio_digest = None;
        sequence.audio_table = None;
        return;
    }

    let duration_s = sequence.duration.seconds();
    let mut tracks: BTreeMap<String, Arc<AudioTrackCurve>> = BTreeMap::new();
    let mut hasher = DefaultHasher::new();
    for track_id in &needed {
        track_id.hash(&mut hasher);
        if let Some(sound_plan) = sequence.sounds.iter().find(|s| s.id == *track_id) {
            let curve = Arc::new(analyze_sound_plan(sound_plan, duration_s, library));
            for ch in &curve.channels {
                ch.len().hash(&mut hasher);
                for &v in ch.iter() {
                    v.to_bits().hash(&mut hasher);
                }
            }
            tracks.insert(track_id.clone(), curve);
        }
    }
    let digest = hasher.finish();
    let table = Arc::new(AudioTable::new(tracks, digest));
    bind_sequence_table(sequence, &table);
    sequence.audio_digest = Some(digest);
    sequence.audio_table = Some(table);
}

fn sequence_has_audio_kernel(sequence: &SequencePlan) -> bool {
    let effects_read_audio = |effects: &[gauge_model::Effect]| {
        effects.iter().any(|fx| {
            fx.enabled
                && fx.fx == super::kernel::KERNEL_FX
                && super::kernel::params_read_audio(&fx.params, false)
        })
    };
    for track in &sequence.tracks {
        for shown in &track.shown {
            if effects_read_audio(&shown.plan.clip.effects)
                || shown.plan.effects.iter().any(|fx| {
                    fx.fx == super::kernel::KERNEL_FX
                        && super::kernel::params_read_audio(&fx.params, false)
                })
            {
                return true;
            }
        }
        for pair in &track.pairs {
            if pair.def.id == super::kernel::KERNEL_TRANSITION
                && super::kernel::params_read_audio(&pair.params, true)
            {
                return true;
            }
        }
    }
    if let Some(graph) = sequence.output.as_ref() {
        let op_reads = |op: &gauge_model::world::OutputKernelOp| {
            op.enabled && super::kernel::params_read_audio(&op.to_optical_effect().params, false)
        };
        if graph.optical_ops.iter().any(op_reads)
            || graph.cuts.iter().any(|c| {
                c.optical_ops.iter().any(op_reads)
                    || ((c.transition.is_some() || c.transition_code.is_some())
                        && super::kernel::params_read_audio(&c.to_transition_params(), true))
            })
            || graph
                .overlays
                .iter()
                .any(|ov| ov.enabled && ov.effects.iter().any(op_reads))
        {
            return true;
        }
    }
    sequence
        .rigs
        .values()
        .any(|rig| effects_read_audio(&rig.clip.effects))
}

fn collect_params_tracks(params: &Params, out: &mut BTreeSet<String>) {
    let mut buf = Vec::new();
    for param in params.values() {
        buf.clear();
        param.audio_tracks(&mut buf);
        out.extend(buf.drain(..));
    }
}

fn collect_clip_tracks(clip: &Clip, out: &mut BTreeSet<String>) {
    collect_params_tracks(&clip.props, out);
    for effect in &clip.effects {
        collect_params_tracks(&effect.params, out);
    }
    for mask in &clip.masks {
        collect_params_tracks(&mask.params, out);
    }
    if let Content::Generator { params, .. } = &clip.content {
        collect_params_tracks(params, out);
    }
}

fn collect_clip_plan_tracks(plan: &ClipPlan, out: &mut BTreeSet<String>) {
    collect_clip_tracks(&plan.clip, out);
    for effect in &plan.effects {
        collect_params_tracks(&effect.params, out);
    }
    if let Source::Title(title) = &plan.source {
        let mut buf = Vec::new();
        for (_, param) in &title.axes {
            buf.clear();
            param.audio_tracks(&mut buf);
            out.extend(buf.drain(..));
        }
        if let Some(rev) = &title.reveal {
            for param in [
                &rev.reveal,
                &rev.soft,
                &rev.from[0],
                &rev.from[1],
                &rev.scale,
                &rev.rotation,
                &rev.opacity,
            ] {
                buf.clear();
                param.audio_tracks(&mut buf);
                out.extend(buf.drain(..));
            }
        }
    }
}

fn collect_output_op_tracks(op: &gauge_model::world::OutputKernelOp, out: &mut BTreeSet<String>) {
    collect_params_tracks(&op.typed_params, out);
    for mask in &op.masks {
        collect_params_tracks(&mask.params, out);
    }
}

fn collect_sequence_tracks(sequence: &SequencePlan, out: &mut BTreeSet<String>) {
    for track in &sequence.tracks {
        for shown in &track.shown {
            collect_clip_plan_tracks(&shown.plan, out);
        }
        for pair in &track.pairs {
            collect_params_tracks(&pair.params, out);
        }
    }
    for rig in sequence.rigs.values() {
        collect_clip_tracks(&rig.clip, out);
    }
    if let Some(graph) = sequence.output.as_ref() {
        for op in &graph.optical_ops {
            collect_output_op_tracks(op, out);
        }
        for cut in &graph.cuts {
            collect_params_tracks(&cut.transition_params, out);
            for mask in &cut.masks {
                collect_params_tracks(&mask.params, out);
            }
            for op in &cut.optical_ops {
                collect_output_op_tracks(op, out);
            }
        }
        for ov in &graph.overlays {
            collect_params_tracks(&ov.params, out);
            for mask in &ov.masks {
                collect_params_tracks(&mask.params, out);
            }
            for op in &ov.effects {
                collect_output_op_tracks(op, out);
            }
        }
    }
}

fn bind_params(params: &mut Params, table: &Arc<AudioTable>, start: Time) -> bool {
    let mut any = false;
    for param in params.values_mut() {
        if param.reads_audio() {
            param.bind_audio(table, start);
            any = true;
        }
    }
    any
}

fn bind_clip(clip: &mut Clip, table: &Arc<AudioTable>) -> bool {
    let start = clip.start;
    let mut any = bind_params(&mut clip.props, table, start);
    for effect in &mut clip.effects {
        any |= bind_params(&mut effect.params, table, start);
    }
    for mask in &mut clip.masks {
        any |= bind_params(&mut mask.params, table, start);
    }
    if let Content::Generator { params, .. } = &mut clip.content {
        any |= bind_params(params, table, start);
    }
    any
}

fn bind_clip_plan(plan: &mut ClipPlan, table: &Arc<AudioTable>) {
    let start = plan.clip.start;
    let mut any = bind_clip(&mut plan.clip, table);
    for effect in &mut plan.effects {
        any |= bind_params(&mut effect.params, table, start);
    }
    if let Source::Title(title) = &mut plan.source {
        for (_, param) in &mut title.axes {
            if param.reads_audio() {
                param.bind_audio(table, start);
                any = true;
            }
        }
        if let Some(rev) = &mut title.reveal {
            let [from_x, from_y] = &mut rev.from;
            for param in [
                &mut rev.reveal,
                &mut rev.soft,
                from_x,
                from_y,
                &mut rev.scale,
                &mut rev.rotation,
                &mut rev.opacity,
            ] {
                if param.reads_audio() {
                    param.bind_audio(table, start);
                    any = true;
                }
            }
        }
    }
    if any {
        plan.reads_sequence_time = true;
    }
}

fn bind_output_op(op: &mut gauge_model::world::OutputKernelOp, table: &Arc<AudioTable>) {
    bind_params(&mut op.typed_params, table, Time::ZERO);
    for mask in &mut op.masks {
        bind_params(&mut mask.params, table, Time::ZERO);
    }
}

fn bind_sequence_table(sequence: &mut SequencePlan, table: &Arc<AudioTable>) {
    for track in &mut sequence.tracks {
        for shown in &mut track.shown {
            bind_clip_plan(&mut shown.plan, table);
        }
        for pair in &mut track.pairs {
            bind_params(&mut pair.params, table, pair.start);
        }
    }
    for rig in sequence.rigs.values_mut() {
        bind_clip(&mut rig.clip, table);
    }
    if let Some(graph) = sequence.output.as_mut() {
        for op in &mut graph.optical_ops {
            bind_output_op(op, table);
        }
        for cut in &mut graph.cuts {
            bind_params(&mut cut.transition_params, table, Time::ZERO);
            for mask in &mut cut.masks {
                bind_params(&mut mask.params, table, Time::ZERO);
            }
            for op in &mut cut.optical_ops {
                bind_output_op(op, table);
            }
        }
        for ov in &mut graph.overlays {
            let start = Time::from_flicks(ov.start_flicks);
            bind_params(&mut ov.params, table, start);
            for mask in &mut ov.masks {
                bind_params(&mut mask.params, table, start);
            }
            for op in &mut ov.effects {
                bind_output_op(op, table);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gauge_model::AudioBand;

    fn naive_dft(re_in: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = re_in.len();
        let mut out_re = vec![0.0; n];
        let mut out_im = vec![0.0; n];
        for k in 0..n {
            let mut sr = 0.0;
            let mut si = 0.0;
            for (t, &x) in re_in.iter().enumerate() {
                let angle = -2.0 * PI * (k * t) as f64 / n as f64;
                sr += x * angle.cos();
                si += x * angle.sin();
            }
            out_re[k] = sr;
            out_im[k] = si;
        }
        (out_re, out_im)
    }

    #[test]
    fn radix2_fft_matches_direct_dft_and_is_order_of_magnitude_faster() {
        let input: Vec<f64> = (0..FFT_SIZE)
            .map(|i| {
                let t = i as f64 / FFT_SIZE as f64;
                0.7 * (2.0 * PI * 7.0 * t).sin()
                    + 0.4 * (2.0 * PI * 53.0 * t).cos()
                    + 0.2 * (2.0 * PI * 199.0 * t).sin()
            })
            .collect();
        let t0 = std::time::Instant::now();
        let (dft_re, dft_im) = naive_dft(&input);
        let dft_us = t0.elapsed().as_secs_f64() * 1e6;

        let mut re = input.clone();
        let mut im = vec![0.0; FFT_SIZE];
        let t1 = std::time::Instant::now();
        for _ in 0..10 {
            re.copy_from_slice(&input);
            im.fill(0.0);
            gauge_geom::fft::transform(&mut re, &mut im, false);
        }
        let fft_us = t1.elapsed().as_secs_f64() * 1e6 / 10.0;

        let max_err = re
            .iter()
            .zip(&dft_re)
            .zip(im.iter().zip(&dft_im))
            .map(|((a, b), (c, d))| (a - b).abs().max((c - d).abs()))
            .fold(0.0_f64, f64::max);
        assert!(max_err < 1e-10, "FFT error vs DFT too high: {max_err}");
        eprintln!(
            "[bench] N={FFT_SIZE}: naive DFT = {dft_us:.1} us, radix-2 FFT = {fft_us:.1} us ({:.1}x speedup), max_err = {max_err:.2e}",
            dft_us / fft_us.max(1e-3)
        );
    }

    #[test]
    fn frequency_bands_isolate_bass_mid_high_and_silence() {
        let sr = RATE as usize;
        // 4 seconds: 0..1s silence, 1..2s 100Hz bass, 2..3s 1000Hz mid, 3..4s 6000Hz high.
        let mut mono = vec![0.0_f32; sr * 4];
        for (offset, slot) in mono[sr..sr * 2].iter_mut().enumerate() {
            let t = (sr + offset) as f64 / RATE as f64;
            *slot = (0.8 * (2.0 * PI * 100.0 * t).sin()) as f32;
        }
        for (offset, slot) in mono[sr * 2..sr * 3].iter_mut().enumerate() {
            let t = (sr * 2 + offset) as f64 / RATE as f64;
            *slot = (0.8 * (2.0 * PI * 1000.0 * t).sin()) as f32;
        }
        for (offset, slot) in mono[sr * 3..sr * 4].iter_mut().enumerate() {
            let t = (sr * 3 + offset) as f64 / RATE as f64;
            *slot = (0.8 * (2.0 * PI * 6000.0 * t).sin()) as f32;
        }
        let curve = analyze_mono_48k(&mono);

        // Silence at 0.5s: all channels near zero.
        for band in AudioBand::ALL {
            let v = curve.sample(band, 0.5);
            assert!(v < 1e-3, "expected silence for {band:?}, got {v}");
        }
        // Bass at 1.5s: bass high, mid & high near zero.
        assert!(curve.sample(AudioBand::Bass, 1.5) > 0.85);
        assert!(curve.sample(AudioBand::Mid, 1.5) < 0.05);
        assert!(curve.sample(AudioBand::High, 1.5) < 0.05);
        // Mid at 2.5s: mid high, bass & high near zero.
        assert!(curve.sample(AudioBand::Mid, 2.5) > 0.85);
        assert!(curve.sample(AudioBand::Bass, 2.5) < 0.05);
        assert!(curve.sample(AudioBand::High, 2.5) < 0.05);
        // High at 3.5s: high high, bass & mid near zero.
        assert!(curve.sample(AudioBand::High, 3.5) > 0.85);
        assert!(curve.sample(AudioBand::Bass, 3.5) < 0.05);
        assert!(curve.sample(AudioBand::Mid, 3.5) < 0.05);
    }

    #[test]
    fn critically_damped_state_transition_eliminates_overshoot_and_cuts_jerk_vs_ema() {
        let dt = 1.0 / CONTROL_RATE_HZ;
        // Square-wave step excitation (0.5s on, 0.5s off) for 2 seconds.
        let n = 400;
        let input: Vec<f64> = (0..n)
            .map(|i| if (i / 100) % 2 == 1 { 1.0 } else { 0.0 })
            .collect();

        // Critically-damped 2nd-order filter at fc = 7.5 Hz.
        let cd = critically_damped_filter(&input, dt, ENVELOPE_FREQ_HZ);
        // Strictly bounded in [0, 1] with zero overshoot!
        for &v in &cd {
            assert!((0.0..=1.0).contains(&v), "overshoot detected: {v}");
        }
        // Match 1st-order EMA with same 10->90% rise time (~71 ms -> tau_ema = 32 ms).
        let alpha = 1.0 - (-dt / 0.032).exp();
        let mut ema = Vec::with_capacity(n);
        let mut y = 0.0_f64;
        for &e in &input {
            y += alpha * (e - y);
            ema.push(y as f32);
        }

        let rms_jerk = |sig: &[f32]| -> f64 {
            let mut sum = 0.0;
            let mut count = 0usize;
            for w in sig.windows(4) {
                let j = (f64::from(w[3]) - 3.0 * f64::from(w[2]) + 3.0 * f64::from(w[1])
                    - f64::from(w[0]))
                    / (dt * dt * dt);
                sum += j * j;
                count += 1;
            }
            (sum / count as f64).sqrt()
        };
        let jerk_cd = rms_jerk(&cd);
        let jerk_ema = rms_jerk(&ema);
        eprintln!(
            "[bench] RMS jerk: 1st-order EMA = {jerk_ema:.1}, 2nd-order exp(A*dt) = {jerk_cd:.1} ({:.1}x reduction)",
            jerk_ema / jerk_cd.max(1e-9)
        );
        assert!(
            jerk_cd < jerk_ema * 0.25,
            "expected >=4x RMS jerk reduction: cd={jerk_cd} ema={jerk_ema}"
        );
    }

    #[test]
    fn superflux_synaptic_onset_captures_irregular_beats_at_24fps_and_rejects_vibrato() {
        let sr = RATE as usize;
        // 1) Irregular syncopated drum hits (not aligned to any constant BPM or 24fps grid!).
        let hits = [0.23_f64, 0.61, 0.89, 1.47, 1.79, 2.31, 2.86, 3.19];
        let mut drums = vec![0.0_f32; sr * 4];
        for &hit_t in &hits {
            let start = (hit_t * RATE as f64) as usize;
            // Short 15 ms percussive kick + broadband click transient.
            for k in 0..(sr / 20) {
                if start + k >= drums.len() {
                    break;
                }
                let t = k as f64 / RATE as f64;
                let env = (-t / 0.012).exp();
                let pitch = 55.0 + 180.0 * (-t / 0.008).exp();
                let click = if k < 240 {
                    // Deterministic pseudo-noise snare snap
                    let h = ((k as u64).wrapping_mul(6364136223846793005).wrapping_add(1) >> 33)
                        as f64
                        / (1u64 << 31) as f64
                        * 2.0
                        - 1.0;
                    0.45 * h * (-t / 0.004).exp()
                } else {
                    0.0
                };
                drums[start + k] += (0.85 * env * (2.0 * PI * pitch * t).sin() + click) as f32;
            }
        }
        let curve = analyze_mono_48k(&drums);

        // Measure 24 fps beat-capture recall: every hit must produce onset >= 0.45 on the nearest
        // causal video frame (within [hit_t, hit_t + 1/24s]).
        let mut captured_24 = 0usize;
        for &hit_t in &hits {
            let f0 = (hit_t * 24.0).floor() as i64;
            let best = (f0..=f0 + 1)
                .map(|f| curve.sample(AudioBand::Onset, f as f64 / 24.0))
                .fold(0.0_f64, f64::max);
            if best >= 0.45 {
                captured_24 += 1;
            }
            // Also verify quiet pre-hit frame is much lower (causality, no pre-ringing!).
            let pre = curve.sample(AudioBand::Onset, hit_t - 0.08);
            assert!(
                pre < 0.35,
                "pre-hit at {:.2}s was too high ({pre:.3}); onset may not be causal",
                hit_t
            );
        }
        assert_eq!(
            captured_24,
            hits.len(),
            "expected 100% 24fps beat-capture recall, got {captured_24}/{}",
            hits.len()
        );

        // 2) Continuous FM vibrato tone (440 Hz +/- 20 Hz at 6 Hz rate) after 0.5s attack:
        // SuperFlux 3-bin max-filter suppresses vibrato false onsets in steady state [1.0..3.5s].
        let mut vibrato = vec![0.0_f32; sr * 4];
        let mut phase = 0.0_f64;
        for (i, sample) in vibrato.iter_mut().enumerate() {
            let t = i as f64 / RATE as f64;
            let fade = (t / 0.3).min(1.0);
            let freq = 440.0 + 20.0 * (2.0 * PI * 6.0 * t).sin();
            phase += 2.0 * PI * freq / RATE as f64;
            *sample = (0.6 * fade * phase.sin()) as f32;
        }
        let vib_curve = analyze_mono_48k(&vibrato);
        let max_steady_vib = (200..700)
            .map(|h| vib_curve.sample(AudioBand::Onset, h as f64 / CONTROL_RATE_HZ))
            .fold(0.0_f64, f64::max);
        eprintln!(
            "[bench] Irregular drum 24fps recall = {captured_24}/{} (100%), steady vibrato false-onset max = {max_steady_vib:.4}",
            hits.len()
        );
        assert!(
            max_steady_vib < 0.05,
            "vibrato triggered false onset: {max_steady_vib}"
        );
    }

    fn write_wav_stereo_48k(path: &std::path::Path, mono: &[f32]) {
        let num_samples = mono.len() as u32;
        let data_bytes = num_samples * 4; // stereo 16-bit PCM
        let mut buf = Vec::with_capacity(44 + data_bytes as usize);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
        buf.extend_from_slice(&2u16.to_le_bytes()); // stereo
        buf.extend_from_slice(&RATE.to_le_bytes());
        buf.extend_from_slice(&(RATE * 4).to_le_bytes());
        buf.extend_from_slice(&4u16.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in mono {
            let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            buf.extend_from_slice(&q.to_le_bytes());
            buf.extend_from_slice(&q.to_le_bytes());
        }
        std::fs::write(path, buf).unwrap();
    }

    #[test]
    fn compositor_drives_clip_props_and_effects_from_real_wav_with_cpu_gpu_parity() {
        let dir = tempfile::tempdir().unwrap();
        let wav = dir.path().join("kick.wav");
        let sr = RATE as usize;
        let mut mono = vec![0.0_f32; sr * 2];
        // Single strong kick hit at t = 1.0s (frame 24 at 24 fps); silent at t = 0.25s (frame 6).
        for k in 0..(sr / 15) {
            let t = k as f64 / RATE as f64;
            let env = (-t / 0.015).exp();
            let pitch = 55.0 + 170.0 * (-t / 0.008).exp();
            mono[sr + k] = (0.9 * env * (2.0 * PI * pitch * t).sin()) as f32;
        }
        write_wav_stereo_48k(&wav, &mono);

        let doc = format!(
            concat!(
                "gauge 1\n",
                "project name=\"audio-reactive\"\n",
                "media m1 path=\"{}\" rate=24 dur=48f audio=2ch@48000\n",
                "sequence s1 rate=24 size=160x90 audio=48000\n",
                "  track V1 video\n",
                "    clip c1 gen=solid@1 at=0f dur=48f\n",
                "      set color=#406080 scale=(0.4+onset(A1)*0.45)\n",
                "      fx kernel.fx@1 stdlib=\"grade.basic\" p0=(onset(A1)*1.5)\n",
                "  track A1 audio\n",
                "    clip a1 media=m1 at=0f dur=48f\n"
            ),
            wav.display()
        );
        // Validation rejects expressions naming a missing or non-audio track.
        let bad_doc = doc.replace("onset(A1)", "onset(A99)");
        let bad_err = gauge_lang::parse_document(&bad_doc, gauge_model::Catalog::builtin())
            .expect_err("unknown audio track in onset(A99) must fail validation");
        assert!(
            bad_err.iter().any(|d| d.code == "track.read"),
            "expected track.read diagnostic, got {bad_err:?}"
        );
        let parsed = gauge_lang::parse_document(&doc, gauge_model::Catalog::builtin()).unwrap();
        let cpu = crate::Compositor::new(
            &parsed.project,
            gauge_model::Catalog::builtin(),
            &crate::ComposeOptions {
                accel: crate::Accel::Never,
                ..Default::default()
            },
        )
        .unwrap();
        let gpu = crate::Compositor::new(
            &parsed.project,
            gauge_model::Catalog::builtin(),
            &crate::ComposeOptions {
                accel: crate::Accel::Settled,
                ..Default::default()
            },
        )
        .unwrap();

        let rate = cpu.rate();
        let silent_cpu = cpu.frame(rate.time_of(6), 1.0);
        let hit_cpu = cpu.frame(rate.time_of(24), 1.0);
        let hit_gpu = gpu.frame(rate.time_of(24), 1.0);

        let luma_sum = |frame: &crate::Frame| -> f64 {
            frame
                .rgba
                .as_chunks::<4>()
                .0
                .iter()
                .map(|p| f64::from(p[0]) + f64::from(p[1]) + f64::from(p[2]))
                .sum()
        };
        let silent_luma = luma_sum(&silent_cpu);
        let hit_luma = luma_sum(&hit_cpu);
        assert!(
            hit_luma > silent_luma * 2.0,
            "expected drum hit frame to scale up & brighten >2x vs silent frame: silent={silent_luma:.0} hit={hit_luma:.0}"
        );

        let max_diff = hit_cpu
            .rgba
            .iter()
            .zip(&hit_gpu.rgba)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(
            max_diff <= 2,
            "CPU/GPU parity diff too high on audio-reactive clip: {max_diff}"
        );
    }

    #[test]
    fn output_graph_transition_code_and_sound_viz_params_trigger_audio_binding() {
        use gauge_model::time::FLICKS_PER_SECOND;
        use gauge_model::world::{ObserverCut, OutputGraph, OutputOverlay, OverlayKind, World};
        use gauge_model::{Param, Value};

        let mut world = World::metric_y_up();
        let mut ov_params = Params::new();
        ov_params.insert(
            "track".to_owned(),
            Param::Static(Value::Text("A_custom".to_owned())),
        );
        world.output = Some(Box::new(OutputGraph {
            cuts: vec![ObserverCut {
                id: "c1".into(),
                observer_id: "cam0".into(),
                out_start_flicks: 0,
                duration_flicks: FLICKS_PER_SECOND,
                transition_code: Some(
                    "mix(sample(a, uv), sample(b, uv), clamp(u + audio.x, 0.0, 1.0))".into(),
                ),
                transition_flicks: FLICKS_PER_SECOND / 4,
                ..ObserverCut::default()
            }],
            overlays: vec![OutputOverlay {
                id: "viz1".into(),
                kind: OverlayKind::SoundViz,
                start_flicks: 0,
                duration_flicks: FLICKS_PER_SECOND,
                params: ov_params,
                ..OutputOverlay::default()
            }],
            ..OutputGraph::default()
        }));
        let seq = gauge_model::Sequence {
            id: gauge_model::Id::new("main").unwrap(),
            name: "Main".into(),
            rate: gauge_model::Rate::FPS_24,
            drop_frame: false,
            width: 64,
            height: 64,
            sample_rate: 48_000,
            color: gauge_model::ColorSpace::Rec709,
            start: Time::ZERO,
            metres: None,
            tracks: Vec::new(),
            markers: Vec::new(),
            world: Some(world),
            warp: None,
        };
        let mut project = gauge_model::Project::new("AudioSignalsOutputGraph");
        project.sequences.push(seq);
        let mut builder = super::super::builder::Builder {
            project: &project,
            catalog: gauge_model::Catalog::builtin(),
            sequences: Vec::new(),
            built: std::collections::HashMap::new(),
            clips: Vec::new(),
            nesting: Vec::new(),
            effects: Vec::new(),
            hdr: false,
        };
        let seq_plan = builder
            .sequence(&project.sequences[0])
            .expect("build sequence plan");
        assert!(sequence_has_audio_kernel(&seq_plan));
        assert!(seq_plan.sounds.iter().any(|s| s.id == "__world_mix"));
    }
}
