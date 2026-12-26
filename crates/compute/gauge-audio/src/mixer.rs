//! A program played: streaming audio tracks pulled block by block from any sample on.
//!
//! Tracks (with clip-level sources — decoded media, nested sequences, 5-Atom Sound Physics
//! graphs (`audio.atomic`), physics modal foley (`audio.foley`), and unified Layer-P World
//! PCM — plus latency-compensated track insert effects and fader/pan) sum directly into the
//! stereo mix with strict chunk-size invariance and $O(\text{block})$ streaming memory.

use crate::curve::{amplitude, number, pan};
use crate::foley::synthesize_foley;
use crate::fx::Chain;
use crate::program::{AtomicVoicePlan, FoleyVoicePlan, Program, SeqPlan, SourcePlan, VoicePlan};
use crate::source::{copy_from, Library, Reader};
use crate::stretch::{Input, Stretch, HOP, WINDOW};
use crate::{sample_of, time_of, CHANNELS, RATE};
use gauge_model::{Param, Time, Value};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError, Weak};

/// A program's sound from some sample on, block by block.
pub struct Mixer {
    root: SeqNode,
    /// What the program keeps, kept while this plays though the program may not be.
    _held: Arc<Held>,
}

impl Mixer {
    /// `program` mixed from sample `at` of its sequence on, media read from `library`.
    pub fn new(program: &Program, library: Arc<dyn Library>, at: i64) -> Self {
        let held = Arc::downgrade(&program.held);
        Self {
            root: SeqNode::new(program.sequence.clone(), library, at, &held),
            _held: program.held.clone(),
        }
    }

    /// The next `out.len() / 2` frames of the mix, interleaved stereo.
    pub fn pull(&mut self, out: &mut [f32]) {
        self.root.pull(out);
    }

    /// The sample the next frame pulled plays at.
    pub fn position(&self) -> i64 {
        self.root.cursor
    }

    /// Maximum lookahead PDC latency (in samples) across the sequence's track insert chains.
    pub fn pdc_latency_samples(&self) -> usize {
        self.root.max_pdc_samples()
    }
}

impl Program {
    /// `frames` of the mix from sample `from` on, in one pass.
    pub fn render(&self, library: Arc<dyn Library>, from: i64, frames: usize) -> Vec<f32> {
        let mut out = vec![0.0; frames * CHANNELS];
        Mixer::new(self, library, from).pull(&mut out);
        out
    }
}

/// The amplitude of a gain in decibels; silence for one that is not a number or is endless (an
/// expression that divides by nought), which would otherwise stay in every filter after it.
fn gain_of(db: f64) -> f64 {
    let factor = amplitude(db);
    if factor.is_finite() {
        factor
    } else {
        0.0
    }
}

/// Gain and pan, read at times counted from `origin`, on frames starting at sample `at`.
fn level(frames: &mut [f32], at: i64, origin: Time, gain: &Param, pan_param: &Param) {
    match gain {
        Param::Static(Value::Number(db)) => {
            if *db != 0.0 {
                let factor = gain_of(*db) as f32;
                for sample in frames.iter_mut() {
                    *sample *= factor;
                }
            }
        }
        Param::Static(_) => {}
        gain => {
            for (index, frame) in frames.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let time = time_of(at + index as i64) - origin;
                let factor = gain_of(number(gain, time, 0.0));
                frame[0] = (f64::from(frame[0]) * factor) as f32;
                frame[1] = (f64::from(frame[1]) * factor) as f32;
            }
        }
    }
    match pan_param {
        Param::Static(Value::Number(p)) => {
            if *p != 0.0 {
                let (l, r) = pan(*p);
                for frame in frames.as_chunks_mut::<2>().0 {
                    frame[0] *= l as f32;
                    frame[1] *= r as f32;
                }
            }
        }
        Param::Static(_) => {}
        pan_param => {
            for (index, frame) in frames.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let time = time_of(at + index as i64) - origin;
                let (l, r) = pan(number(pan_param, time, 0.0));
                frame[0] = (f64::from(frame[0]) * l) as f32;
                frame[1] = (f64::from(frame[1]) * r) as f32;
            }
        }
    }
}

/// A sequence's streaming audio mixer: latency-compensated tracks summed into stereo and
/// processed through the Layer-E `OutputGraph::audio_ops` master finishing chain with full PDC.
struct SeqNode {
    plan: Arc<SeqPlan>,
    cursor: i64,
    sum_cursor: i64,
    tracks: Vec<TrackNode>,
    master_chain: Chain,
    master_primed: bool,
    scratch: Vec<f32>,
}

impl SeqNode {
    fn new(plan: Arc<SeqPlan>, library: Arc<dyn Library>, at: i64, held: &Weak<Held>) -> Self {
        let tracks = (0..plan.tracks.len())
            .map(|idx| TrackNode::new(plan.clone(), idx, library.clone(), at, held.clone()))
            .collect();
        let master_chain = Chain::new(&plan.master_effects, Time::ZERO);
        Self {
            plan,
            cursor: at,
            sum_cursor: at,
            tracks,
            master_chain,
            master_primed: false,
            scratch: Vec::new(),
        }
    }

    fn max_pdc_samples(&self) -> usize {
        self.tracks
            .iter()
            .map(|tr| tr.chain.latency())
            .max()
            .unwrap_or(0)
            + self.master_chain.latency()
    }

    fn pull_tracks(&mut self, out: &mut [f32]) {
        out.fill(0.0);
        let n_samples = out.len();
        let frames = (n_samples / CHANNELS) as i64;
        self.scratch.resize(n_samples, 0.0);

        for (t_idx, tr) in self.tracks.iter_mut().enumerate() {
            tr.pull_pre_fader(&mut self.scratch);
            let tp = &self.plan.tracks[t_idx];
            level(
                &mut self.scratch,
                self.sum_cursor,
                Time::ZERO,
                &tp.gain,
                &tp.pan,
            );
            for (dst, &src) in out.iter_mut().zip(self.scratch.iter()) {
                *dst += src;
            }
        }
        self.sum_cursor += frames;
    }

    fn pull(&mut self, out: &mut [f32]) {
        let latency = self.master_chain.latency() as i64;
        if !self.master_primed {
            self.master_primed = true;
            if latency > 0 {
                let mut ahead = vec![0.0; latency as usize * CHANNELS];
                self.pull_tracks(&mut ahead);
                self.master_chain.run(&mut ahead, self.cursor);
            }
        }
        self.pull_tracks(out);
        if !self.master_chain.is_empty() {
            self.master_chain.run(out, self.cursor + latency);
        }
        self.cursor += (out.len() / CHANNELS) as i64;
    }
}

/// A track: its clips summed, then through its optional track-level insert FX chain (latency-
/// compensated so output sample `k` is always aligned to timeline sample `k`).
struct TrackNode {
    plan: Arc<SeqPlan>,
    index: usize,
    library: Arc<dyn Library>,
    /// The next clip to open, by place in the track's voices.
    next: usize,
    voices: Vec<VoiceNode>,
    chain: Chain,
    primed: bool,
    /// Sample cursor of the clips sum (`cursor + chain.latency()` once primed).
    clip_cursor: i64,
    /// Sample cursor of the track's aligned pre-fader output.
    cursor: i64,
    held: Weak<Held>,
}

impl TrackNode {
    fn new(
        plan: Arc<SeqPlan>,
        index: usize,
        library: Arc<dyn Library>,
        at: i64,
        held: Weak<Held>,
    ) -> Self {
        let chain = Chain::new(&plan.tracks[index].effects, Time::ZERO);
        Self {
            plan,
            index,
            library,
            next: 0,
            voices: Vec::new(),
            chain,
            primed: false,
            clip_cursor: at,
            cursor: at,
            held,
        }
    }

    fn pull_clips(&mut self, out: &mut [f32]) {
        out.fill(0.0);
        let frames = (out.len() / CHANNELS) as i64;
        let end = self.clip_cursor + frames;
        let voices = &self.plan.tracks[self.index].voices;
        while let Some(voice) = voices.get(self.next) {
            if voice.lo >= end {
                break;
            }
            if voice.hi > self.clip_cursor {
                self.voices.push(VoiceNode::new(
                    self.plan.clone(),
                    (self.index, self.next),
                    &self.library,
                    voice.lo.max(self.clip_cursor),
                    &self.held,
                ));
            }
            self.next += 1;
        }
        for voice in &mut self.voices {
            voice.add(out, self.clip_cursor);
        }
        self.voices.retain(|voice| voice.cursor < voice.hi);
        self.clip_cursor = end;
    }

    fn pull_pre_fader(&mut self, out: &mut [f32]) {
        let latency = self.chain.latency() as i64;
        if !self.primed {
            self.primed = true;
            if latency > 0 {
                let mut ahead = vec![0.0; latency as usize * CHANNELS];
                self.pull_clips(&mut ahead);
                self.chain.run(&mut ahead, self.cursor);
            }
        }
        self.pull_clips(out);
        if !self.chain.is_empty() {
            self.chain.run(out, self.cursor + latency);
        }
        self.cursor += (out.len() / CHANNELS) as i64;
    }
}

/// How a clip reads its source.
enum Play {
    /// Sample for sample, forward or backward.
    Direct,
    /// At another speed, by grains.
    Stretched(Stretch),
}

/// A clip or Layer-P media source, heard from where it opened.
struct VoiceNode {
    plan: Arc<SeqPlan>,
    at: (usize, usize),
    input: Input,
    play: Play,
    /// Where its grains and its input are counted from.
    anchor: i64,
    spatial: Option<crate::spatial::SpatialTransducerProcessor>,
    chain: Chain,
    /// The sample its next output frame plays at, and where it stops being heard.
    cursor: i64,
    hi: i64,
    /// The sample its source is read at next: `cursor` plus its effects' latency.
    reading: i64,
    primed: bool,
    /// What it made for the last block.
    sound: Vec<f32>,
}

/// What a voice reads when its media or nested sequence has nothing to give.
struct Silence;

impl Reader for Silence {
    fn read(&mut self, _first: i64, out: &mut [f32]) {
        out.fill(0.0);
    }
}

/// Streaming, chunk-size-invariant, zero-latency 5-Atom physical sound graph [`Reader`]
/// backed directly by [`CompiledAtomicGraph`](gauge_sim::acoustics::CompiledAtomicGraph).
struct AtomicReader {
    /// Compiled initial state (at sample 0) cloned on backward seek to avoid re-running DEC/modal
    /// compilation, or `None` if compilation failed (falls back to silence).
    initial: Option<gauge_sim::acoustics::CompiledAtomicGraph>,
    compiled: Option<gauge_sim::acoustics::CompiledAtomicGraph>,
    internal_cursor: i64,
    buf_start: i64,
    buf: Vec<f32>,
}

impl AtomicReader {
    const BLOCK_FRAMES: usize = 256;
    const KEEP_BEHIND: i64 = 4096;

    fn new(spec: &AtomicVoicePlan) -> Self {
        let initial = gauge_sim::acoustics::CompiledAtomicGraph::compile(&spec.graph).ok();
        let compiled = initial.clone();
        Self {
            initial,
            compiled,
            internal_cursor: 0,
            buf_start: 0,
            buf: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.compiled = self.initial.clone();
        self.internal_cursor = 0;
        self.buf_start = 0;
        self.buf.clear();
    }

    fn advance_block(&mut self) {
        let prev_len = self.buf.len();
        self.buf
            .resize(prev_len + Self::BLOCK_FRAMES * CHANNELS, 0.0);
        if let Some(graph) = &mut self.compiled {
            graph.render_block(Self::BLOCK_FRAMES, &mut self.buf[prev_len..]);
        }
        self.internal_cursor += Self::BLOCK_FRAMES as i64;
    }
}

impl Reader for AtomicReader {
    fn read(&mut self, first: i64, out: &mut [f32]) {
        let req_frames = (out.len() / CHANNELS) as i64;
        if req_frames == 0 {
            return;
        }
        let target_end = first + req_frames;
        if target_end <= 0 || self.compiled.is_none() {
            out.fill(0.0);
            return;
        }
        if first.max(0) < self.buf_start {
            self.reset();
        }
        // Keep streaming memory O(KEEP_BEHIND + block + req) even across large forward seeks.
        let discard_until = (first - Self::KEEP_BEHIND).max(0);
        if self.internal_cursor <= discard_until {
            self.buf.clear();
            self.buf_start = self.internal_cursor;
            if let Some(graph) = &mut self.compiled {
                let mut scratch = [0.0f32; Self::BLOCK_FRAMES * CHANNELS];
                while self.internal_cursor + Self::BLOCK_FRAMES as i64 <= discard_until {
                    graph.render_block(Self::BLOCK_FRAMES, &mut scratch);
                    self.internal_cursor += Self::BLOCK_FRAMES as i64;
                    self.buf_start = self.internal_cursor;
                }
            }
        }
        while self.internal_cursor < target_end {
            self.advance_block();
        }
        copy_from(&self.buf, first - self.buf_start, out);

        if discard_until > self.buf_start {
            let drop_frames = (discard_until - self.buf_start) as usize;
            let drop_samples = (drop_frames * CHANNELS).min(self.buf.len());
            self.buf.drain(..drop_samples);
            self.buf_start += (drop_samples / CHANNELS) as i64;
        }
    }
}

/// Lazily synthesized physics modal foley [`Reader`].
struct FoleyReader {
    spec: Arc<FoleyVoicePlan>,
    pcm: Option<Vec<f32>>,
}

impl FoleyReader {
    fn ensure_pcm(&mut self) -> &[f32] {
        self.pcm.get_or_insert_with(|| {
            let spec = &self.spec;
            let mut pcm = if let Some(provider) = spec.acoustic_provider.as_deref() {
                crate::spatial::synthesize_foley_with_provider(
                    &spec.events,
                    spec.duration_sec,
                    spec.listener,
                    spec.listener_yaw_deg,
                    &spec.sequence_id,
                    spec.clip_start,
                    provider,
                )
            } else {
                synthesize_foley(&spec.events, spec.duration_sec, spec.listener)
            };
            if (spec.scale - 1.0).abs() > 1e-6 {
                for s in &mut pcm {
                    *s *= spec.scale;
                }
            }
            pcm
        })
    }
}

impl Reader for FoleyReader {
    fn read(&mut self, first: i64, out: &mut [f32]) {
        let pcm = self.ensure_pcm();
        copy_from(pcm, first, out);
    }
}

/// Zero-copy, chunk-size-invariant [`Reader`] over unified Layer-P 48 kHz world PCM.
struct WorldPcmReader {
    pcm: Arc<Vec<f32>>,
}

impl Reader for WorldPcmReader {
    fn read(&mut self, first: i64, out: &mut [f32]) {
        copy_from(&self.pcm, first, out);
    }
}

impl VoiceNode {
    fn new(
        plan: Arc<SeqPlan>,
        at: (usize, usize),
        library: &Arc<dyn Library>,
        open: i64,
        held: &Weak<Held>,
    ) -> Self {
        let voice = &plan.tracks[at.0].voices[at.1];
        let anchor = sample_of(voice.from);
        let origin = sample_of(voice.map.source(voice.from));
        let reverse = voice.map.is_reverse();
        let direct = voice
            .map
            .speed()
            .constant()
            .is_some_and(|ratio| ratio.value().abs() == 1.0);
        let first = open - anchor;
        let play = if direct {
            Play::Direct
        } else {
            Play::Stretched(Stretch::new(voice.hi - anchor, first))
        };
        let reader: Box<dyn Reader> = match &voice.source {
            SourcePlan::Media(path) => library.open(path).unwrap_or_else(|| Box::new(Silence)),
            SourcePlan::Nested(nested) => {
                let margin = if direct { 0 } else { (2 * WINDOW + HOP) as i64 };
                let floor = if reverse {
                    let last = if direct {
                        voice.hi - anchor
                    } else {
                        position(voice, voice.hi - anchor).ceil() as i64
                    };
                    origin - last - margin
                } else {
                    let near = if direct {
                        first
                    } else {
                        position(voice, first).floor() as i64
                    };
                    origin + near - margin
                };
                Box::new(Nested::new(nested, library, floor, reverse, held))
            }
            SourcePlan::Foley(spec) => Box::new(FoleyReader {
                spec: spec.clone(),
                pcm: None,
            }),
            SourcePlan::Atomic(spec) => Box::new(AtomicReader::new(spec)),
            SourcePlan::WorldPcm(pcm) => Box::new(WorldPcmReader { pcm: pcm.clone() }),
        };
        let spatial = voice
            .spatial
            .clone()
            .map(crate::spatial::SpatialTransducerProcessor::new);
        let chain = Chain::new(&voice.effects, voice.start);
        let hi = voice.hi;
        Self {
            // Grains reach back; a clip read sample for sample never does.
            input: Input::new(reader, origin, reverse, !direct),
            plan,
            at,
            play,
            anchor,
            spatial,
            chain,
            cursor: open,
            hi,
            reading: open,
            primed: false,
            sound: Vec::new(),
        }
    }

    fn voice(&self) -> &VoicePlan {
        &self.plan.tracks[self.at.0].voices[self.at.1]
    }

    /// The source through speed, gain, and pan for the next `out.len() / 2` samples read:
    /// silence once the clip is no longer heard.
    fn source(&mut self, out: &mut [f32]) {
        let frames = (out.len() / CHANNELS) as i64;
        let from = self.reading;
        let heard = (self.hi - from).clamp(0, frames);
        let (sounding, after) = out.split_at_mut(heard as usize * CHANNELS);
        after.fill(0.0);
        if heard > 0 {
            let k = from - self.anchor;
            match &mut self.play {
                Play::Direct => {
                    sounding.copy_from_slice(self.input.frames(k, k + heard));
                }
                Play::Stretched(stretch) => {
                    let plan = self.plan.clone();
                    let voice = &plan.tracks[self.at.0].voices[self.at.1];
                    stretch.fill(sounding, &mut self.input, |k| position(voice, k));
                }
            }
            let plan = self.plan.clone();
            let voice = &plan.tracks[self.at.0].voices[self.at.1];
            level(sounding, from, voice.start, &voice.gain, &voice.pan);
        }
        self.reading += frames;
    }

    /// Add this clip's sound to `out`, whose first frame plays at `at`, where it is heard.
    fn add(&mut self, out: &mut [f32], at: i64) {
        let end = (at + (out.len() / CHANNELS) as i64).min(self.hi);
        if end <= self.cursor {
            return;
        }
        let latency = self.chain.latency() as i64;
        if !self.primed {
            self.primed = true;
            if latency > 0 {
                let mut ahead = vec![0.0; latency as usize * CHANNELS];
                let r0 = self.reading;
                self.source(&mut ahead);
                if let Some(spatial) = &mut self.spatial {
                    spatial.process_interleaved(&mut ahead, r0);
                }
                self.chain.run(&mut ahead, self.cursor);
            }
        }
        let frames = end - self.cursor;
        // Kept from block to block, so that a block once as long allocates nothing.
        let mut sound = std::mem::take(&mut self.sound);
        sound.resize(frames as usize * CHANNELS, 0.0);
        let reading = self.reading;
        self.source(&mut sound);
        if let Some(spatial) = &mut self.spatial {
            spatial.process_interleaved(&mut sound, reading);
        }
        if !self.chain.is_empty() {
            self.chain.run(&mut sound, reading);
        }
        let voice = self.voice();
        let (fade_in, fade_out) = (voice.fade_in, voice.fade_out);
        if fade_in.is_some() || fade_out.is_some() {
            for (index, frame) in sound.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let n = self.cursor + index as i64;
                let mut gain = 1.0;
                if let Some(fade) = fade_in {
                    gain *= fade.gain(n, true);
                }
                if let Some(fade) = fade_out {
                    gain *= fade.gain(n, false);
                }
                frame[0] = (f64::from(frame[0]) * gain) as f32;
                frame[1] = (f64::from(frame[1]) * gain) as f32;
            }
        }
        let into = ((self.cursor - at) * CHANNELS as i64) as usize;
        for (out, sample) in out[into..].iter_mut().zip(&sound) {
            *out += *sample;
        }
        self.sound = sound;
        self.cursor = end;
    }
}

/// Which frame of its input a clip plays `k` frames after its anchor: how much source has played
/// by then since the anchor, in frames.
fn position(voice: &VoicePlan, k: i64) -> f64 {
    let speed = voice.map.speed();
    let zero = (voice.from - voice.start).seconds();
    let at = k as f64 / f64::from(RATE) + zero;
    (speed.played_seconds(at) - speed.played_seconds(zero)) * f64::from(RATE)
}

/// The mixes of nested sequences played backward that a program keeps, by the plan mixed, the
/// library it reads, and the sample it is mixed from: each the same whichever mixer made it.
/// Each holds its plan and library, so no other takes their place while it is kept.
#[derive(Default)]
pub(crate) struct Held(Mutex<HashMap<MixKey, Arc<Mutex<Mix>>>>);

/// Where a nested plan and a library are held, and the sample a mix of them starts at.
type MixKey = (usize, usize, i64);

/// A nested sequence's mix, rendered forward from `floor` as far as it is read.
struct Mix {
    plan: Arc<SeqPlan>,
    library: Arc<dyn Library>,
    held: Weak<Held>,
    floor: i64,
    mixer: Option<SeqNode>,
    /// Frames `[base, base + frames.len() / 2)` of the mix.
    base: i64,
    frames: Vec<f32>,
}

/// How much of a nested mix is rendered at once, and kept behind what is read.
const NESTED_CHUNK: i64 = 8192;

impl Mix {
    fn end(&self) -> i64 {
        self.base + (self.frames.len() / CHANNELS) as i64
    }

    /// Frames `[first, first + out.len() / 2)` of the mix; letting go of what is well behind
    /// them when `forget`.
    fn read(&mut self, first: i64, out: &mut [f32], forget: bool) {
        let last = first + (out.len() / CHANNELS) as i64;
        if self.mixer.is_none() || first < self.base {
            // Read before where it started: start again from there.
            let start = self.floor.min(first);
            let mixer = SeqNode::new(self.plan.clone(), self.library.clone(), start, &self.held);
            self.mixer = Some(mixer);
            self.base = start;
            self.frames.clear();
        }
        while self.end() < last {
            let from = self.frames.len();
            self.frames
                .resize(from + NESTED_CHUNK as usize * CHANNELS, 0.0);
            if let Some(mixer) = &mut self.mixer {
                mixer.pull(&mut self.frames[from..]);
            }
        }
        copy_from(&self.frames, first - self.base, out);
        // Let go of a chunk at a time, so that what is kept moves seldom.
        if forget && first - 2 * NESTED_CHUNK > self.base {
            let drop = first - NESTED_CHUNK - self.base;
            self.frames.drain(..drop as usize * CHANNELS);
            self.base += drop;
        }
    }
}

/// A nested sequence's mix, read as a clip reads media. A clip that reads it forward mixes it as
/// it goes and lets go of what it has passed. One that reads it backward has had all of it
/// rendered by its first read, which the program keeps for every mixer of it to read: one that
/// starts anew (a picture drawing the sound about each of its frames, playback seeking) reads
/// what the first made.
struct Nested {
    mix: Arc<Mutex<Mix>>,
    reverse: bool,
}

impl Nested {
    fn new(
        plan: &Arc<SeqPlan>,
        library: &Arc<dyn Library>,
        floor: i64,
        reverse: bool,
        held: &Weak<Held>,
    ) -> Self {
        let mix = || {
            Arc::new(Mutex::new(Mix {
                plan: plan.clone(),
                library: library.clone(),
                held: held.clone(),
                floor,
                mixer: None,
                base: floor,
                frames: Vec::new(),
            }))
        };
        let kept = held.upgrade().filter(|_| reverse);
        let mix = match kept {
            Some(kept) => {
                let key = (
                    Arc::as_ptr(plan) as usize,
                    Arc::as_ptr(library).cast::<()>() as usize,
                    floor,
                );
                let mut kept = kept.0.lock().unwrap_or_else(PoisonError::into_inner);
                kept.entry(key).or_insert_with(mix).clone()
            }
            None => mix(),
        };
        Self { mix, reverse }
    }
}

impl Reader for Nested {
    fn read(&mut self, first: i64, out: &mut [f32]) {
        self.mix
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .read(first, out, !self.reverse);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atomic::{
        atomic_snare_spec, neve_bjt_ladder_spec, render_atomic_graph, AtomicAutomationCurve,
        AtomicAutomationTarget, AtomicEventSpec,
    };

    struct EmptyLibrary;
    impl Library for EmptyLibrary {
        fn open(&self, _path: &str) -> Option<Box<dyn Reader>> {
            None
        }
    }

    fn assert_bit_exact(a: &[f32], b: &[f32], context: &str) {
        assert_eq!(a.len(), b.len(), "{context}: length mismatch");
        for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{context}: bit mismatch at sample {i}: {x} vs {y}"
            );
        }
    }

    fn rms(pcm: &[f32]) -> f64 {
        let sum: f64 = pcm.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        (sum / pcm.len().max(1) as f64).sqrt()
    }

    fn test_snare() -> crate::atomic::AtomicGraphSpec {
        atomic_snare_spec(185.0, 1.35, 1.0, 0.25, 5.0)
    }

    fn test_excited_ladder_4x() -> crate::atomic::AtomicGraphSpec {
        let mut ladder = neve_bjt_ladder_spec(2400.0, 1.8, 2.2, 4);
        ladder.curves.push(AtomicAutomationCurve {
            target: AtomicAutomationTarget::FlowSource { port_law_id: 0 },
            points: vec![(0.0, 1.5), (0.04, -1.2), (0.12, 1.8), (0.25, -0.8)],
        });
        ladder.events.push(AtomicEventSpec::SetFlowSource {
            time_sec: 0.08,
            port_law_id: 0,
            value: 2.0,
        });
        ladder
    }

    #[test]
    fn atomic_reader_matches_offline_bit_for_bit_across_chunk_sizes() {
        let dur_sec = 0.25;
        let frames = (dur_sec * f64::from(RATE)).round() as usize;
        for (label, graph) in [
            ("atomic_snare", test_snare()),
            ("neve_bjt_ladder_4x", test_excited_ladder_4x()),
        ] {
            let offline = render_atomic_graph(&graph, dur_sec).expect("offline render");
            assert_eq!(offline.len(), frames * CHANNELS);
            assert!(rms(&offline) > 1e-4, "{label} must be non-silent");

            let plan = AtomicVoicePlan {
                graph,
                external_files: Vec::new(),
            };

            // Uniform chunk sizes (prime, sub-block, exact block, multi-block).
            for &chunk in &[1usize, 7, 13, 64, 127, 256, 513, 1024, 4096] {
                let mut reader = AtomicReader::new(&plan);
                let mut streamed = vec![0.0f32; frames * CHANNELS];
                let mut pos = 0usize;
                while pos < frames {
                    let take = chunk.min(frames - pos);
                    reader.read(
                        pos as i64,
                        &mut streamed[pos * CHANNELS..(pos + take) * CHANNELS],
                    );
                    pos += take;
                }
                assert_bit_exact(&streamed, &offline, &format!("{label} chunk={chunk}"));
            }

            // Irregular mixed chunk sequence.
            let pattern = [3usize, 257, 19, 1023, 1, 512, 4097, 63];
            let mut reader = AtomicReader::new(&plan);
            let mut streamed = vec![0.0f32; frames * CHANNELS];
            let mut pos = 0usize;
            let mut step = 0usize;
            while pos < frames {
                let take = pattern[step % pattern.len()].min(frames - pos);
                reader.read(
                    pos as i64,
                    &mut streamed[pos * CHANNELS..(pos + take) * CHANNELS],
                );
                pos += take;
                step += 1;
            }
            assert_bit_exact(&streamed, &offline, &format!("{label} irregular"));
        }
    }

    #[test]
    fn atomic_reader_handles_backward_seeks_negative_straddle_and_bounded_memory() {
        let dur_sec = 0.5; // 24_000 frames (> 5 * KEEP_BEHIND)
        let frames = (dur_sec * f64::from(RATE)).round() as usize;
        let graph = test_snare();
        let offline = render_atomic_graph(&graph, dur_sec).expect("offline render");
        assert!(rms(&offline) > 1e-4, "snare must be non-silent");
        let plan = AtomicVoicePlan {
            graph,
            external_files: Vec::new(),
        };
        let mut reader = AtomicReader::new(&plan);

        // 1. Negative straddle across frame 0: [-17, 43) -> 17 frames silence + 43 frames audio.
        let mut straddle = vec![1.0f32; 60 * CHANNELS];
        reader.read(-17, &mut straddle);
        assert!(
            straddle[..17 * CHANNELS].iter().all(|&s| s == 0.0),
            "frames before 0 must be silent"
        );
        assert_bit_exact(
            &straddle[17 * CHANNELS..],
            &offline[..43 * CHANNELS],
            "negative straddle",
        );

        // 2. Stream past 12_000 frames so buf_start advances well past 0.
        let mut scratch = vec![0.0f32; 512 * CHANNELS];
        let mut pos = 0usize;
        while pos < 12_000 {
            let take = 512.min(12_000 - pos);
            reader.read(pos as i64, &mut scratch[..take * CHANNELS]);
            pos += take;
        }
        assert!(
            reader.buf_start > 0,
            "streaming past KEEP_BEHIND must trim old frames"
        );
        let max_expected_samples =
            (AtomicReader::KEEP_BEHIND as usize + AtomicReader::BLOCK_FRAMES + 512) * CHANNELS;
        assert!(
            reader.buf.len() <= max_expected_samples,
            "rolling buffer must stay O(KEEP_BEHIND): len={}",
            reader.buf.len()
        );

        // 3. Small backward seek STILL inside KEEP_BEHIND window (no reset required).
        let small_back = (reader.buf_start + 128) as usize;
        let mut window_a = vec![0.0f32; 333 * CHANNELS];
        let prev_buf_start = reader.buf_start;
        reader.read(small_back as i64, &mut window_a);
        assert_eq!(
            reader.buf_start, prev_buf_start,
            "seek within KEEP_BEHIND must serve directly without reset"
        );
        assert_bit_exact(
            &window_a,
            &offline[small_back * CHANNELS..(small_back + 333) * CHANNELS],
            "small backward seek within KEEP_BEHIND",
        );

        // 4. Large backward seek BEFORE buf_start triggers deterministic reset() and matches bit-for-bit.
        let mut replay = vec![0.0f32; 2048 * CHANNELS];
        reader.read(17, &mut replay);
        assert_eq!(reader.buf_start, 0, "seek before buf_start must reset");
        assert_bit_exact(
            &replay,
            &offline[17 * CHANNELS..(17 + 2048) * CHANNELS],
            "large backward seek after reset",
        );

        // 5. Large forward jump keeps rolling buffer O(KEEP_BEHIND) and matches offline bit-for-bit.
        let jump_start = frames - 600;
        let mut jumped = vec![0.0f32; 600 * CHANNELS];
        reader.read(jump_start as i64, &mut jumped);
        assert_bit_exact(
            &jumped,
            &offline[jump_start * CHANNELS..frames * CHANNELS],
            "large forward jump",
        );
        let max_jump_samples =
            (AtomicReader::KEEP_BEHIND as usize + AtomicReader::BLOCK_FRAMES + 600) * CHANNELS;
        assert!(
            reader.buf.len() <= max_jump_samples,
            "large forward jump must not allocate full clip: len={}",
            reader.buf.len()
        );
    }

    #[test]
    fn mixer_streams_audio_atomic_clip_bit_identically_to_offline() {
        let graph = test_snare();
        let dur_sec = 0.25;
        let frames = (dur_sec * f64::from(RATE)).round() as usize;
        let offline = render_atomic_graph(&graph, dur_sec).expect("offline render");
        let graph_path =
            std::env::temp_dir().join(format!("gauge_atomic_stream_{}.json", std::process::id()));
        std::fs::write(&graph_path, serde_json::to_vec(&graph).expect("serialize"))
            .expect("write graph");

        let doc = format!(
            concat!(
                "gauge 1\n",
                "project name=\"atomic_stream\"\n",
                "sequence s1 rate=24 size=640x360 audio=48000\n",
                "  track A1 audio\n",
                "    clip c_atomic gen=audio.atomic@1 at=0f dur=6f\n",
                "      set file=\"{}\"\n"
            ),
            graph_path.display()
        );
        let parsed =
            gauge_lang::parse_document(&doc, gauge_model::Catalog::builtin()).expect("parse doc");
        let prog = Program::new(&parsed.project, gauge_model::Catalog::builtin(), Some("s1"))
            .expect("plan audio.atomic");
        assert_eq!(prog.external_files(), vec![graph_path.clone()]);
        let _ = std::fs::remove_file(&graph_path);

        let lib: Arc<dyn Library> = Arc::new(EmptyLibrary);
        let single = prog.render(lib.clone(), 0, frames);
        assert_bit_exact(&single, &offline, "Program::render audio.atomic vs offline");

        let mut mixer = Mixer::new(&prog, lib, 0);
        let mut chunked = vec![0.0f32; frames * CHANNELS];
        let mut pos = 0usize;
        while pos < frames {
            let take = 137.min(frames - pos);
            mixer.pull(&mut chunked[pos * CHANNELS..(pos + take) * CHANNELS]);
            pos += take;
        }
        assert_bit_exact(
            &chunked,
            &offline,
            "Mixer chunked pull audio.atomic vs offline",
        );
    }

    #[test]
    fn trackless_world_output_graph_audio_bed_transducer_and_master_ops_work() {
        use gauge_geom::acoustics::{solve_acoustic_transfer, AcousticScene};
        use gauge_geom::bvh::TriangleBvh;
        use gauge_model::world::physics::Se3;
        use gauge_model::world::{MediaSourceDecl, MediaSourceKind, SensorDecl, SensorKind};
        use gauge_model::{Catalog, Id, OutputKernelOp, Sequence, World};
        use std::collections::BTreeMap;

        // Synthesize a 0.25s 440 Hz stereo sine stem in memory.
        struct ToneLibrary;
        struct ToneReader;
        impl Reader for ToneReader {
            fn read(&mut self, first: i64, out: &mut [f32]) {
                for (i, pair) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let t = (first + i as i64) as f64 / f64::from(RATE);
                    let v = (std::f64::consts::TAU * 440.0 * t).sin() as f32 * 0.5;
                    pair[0] = v;
                    pair[1] = v;
                }
            }
        }
        impl Library for ToneLibrary {
            fn open(&self, path: &str) -> Option<Box<dyn Reader>> {
                (!path.is_empty()).then(|| Box::new(ToneReader) as Box<dyn Reader>)
            }
        }

        let build_project = |kind: MediaSourceKind, with_master_kernel: bool| {
            let mut w = World::metric_y_up();
            w.seconds = Some(0.25);
            w.physics_mut().sensors.push(SensorDecl {
                id: "mic0".into(),
                kind: SensorKind::AcousticMic,
                pose: Se3::from_translation([0.0, 0.0, 2.0]),
                mount_domain: None,
                width: None,
                height: None,
                fov_y_deg: None,
                toric: None,
            });
            w.add_media_source(MediaSourceDecl {
                id: "stem0".into(),
                kind,
                media_path: "virtual/tone.wav".into(),
                pose: Se3::from_translation([0.0, 0.0, -2.0]),
                duration_flicks: Some(gauge_model::time::FLICKS_PER_SECOND / 4),
                ..Default::default()
            });
            if with_master_kernel {
                w.add_audio_op(OutputKernelOp {
                    id: "k_half".into(),
                    kind: "audio.kernel".into(),
                    code: Some("vec2(left * 0.5, right * 0.5)".into()),
                    enabled: true,
                    ..Default::default()
                })
                .add_audio_op(OutputKernelOp {
                    id: "lim0".into(),
                    kind: "audio.limiter".into(),
                    params: BTreeMap::from([("limit_db".into(), -6.0)]),
                    enabled: true,
                    ..Default::default()
                });
            }
            let seq = Sequence {
                id: Id::new("main").unwrap(),
                name: "Main".into(),
                rate: gauge_model::Rate::FPS_24,
                drop_frame: false,
                width: 640,
                height: 360,
                sample_rate: RATE,
                color: gauge_model::ColorSpace::Rec709,
                start: Time::ZERO,
                metres: None,
                tracks: Vec::new(), // ZERO DAW tracks!
                markers: Vec::new(),
                world: Some(w),
                warp: None,
            };
            let mut p = gauge_model::Project::new("TracklessAudio");
            p.sequences.push(seq);
            p
        };

        let lib: Arc<dyn Library> = Arc::new(ToneLibrary);
        let frames = 12_000usize;

        // 1. Trackless AudioBed + Layer-E master audio.kernel (0.5x) + audio.limiter (PDC).
        let dry_proj = build_project(MediaSourceKind::AudioBed, false);
        let fx_proj = build_project(MediaSourceKind::AudioBed, true);
        let dry_prog = Program::new(&dry_proj, Catalog::builtin(), Some("main")).unwrap();
        let fx_prog = Program::new(&fx_proj, Catalog::builtin(), Some("main")).unwrap();
        let dry_pcm = dry_prog.render(lib.clone(), 0, frames);
        let fx_pcm = fx_prog.render(lib.clone(), 0, frames);
        assert!(rms(&dry_pcm) > 0.25, "AudioBed must be audible");
        assert!(
            rms(&fx_pcm) < rms(&dry_pcm) * 0.65 && rms(&fx_pcm) > 0.05,
            "Layer-E OutputGraph::audio_ops must process trackless audio: dry={} fx={}",
            rms(&dry_pcm),
            rms(&fx_pcm)
        );

        // 2. Layer-P AcousticTransducer behind a 3D BVH wall attenuates cleanly + stays chunk-size invariant.
        let p_wall = vec![
            [-4.0, -4.0, 0.0],
            [4.0, -4.0, 0.0],
            [4.0, 4.0, 0.0],
            [-4.0, 4.0, 0.0],
        ];
        let tris = vec![[0, 1, 2], [0, 2, 3]];
        let normals = vec![[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]];
        let bvh = Arc::new(TriangleBvh::build(&p_wall, &tris));
        let bvh_normals = Arc::new(normals);
        let walled_provider: Arc<crate::spatial::AcousticTransferProvider> =
            Arc::new(move |_seq, _em, _t, emitter, listener| {
                let scene = AcousticScene::new(&bvh, &bvh_normals);
                solve_acoustic_transfer(&scene, emitter, listener)
            });

        let trans_proj = build_project(MediaSourceKind::AcousticTransducer, true);
        let open_prog = Program::new(&trans_proj, Catalog::builtin(), Some("main")).unwrap();
        let walled_prog = Program::new_in_dir_with_providers(
            &trans_proj,
            Catalog::builtin(),
            Some("main"),
            None,
            None,
            Some(walled_provider),
        )
        .unwrap();
        let open_pcm = open_prog.render(lib.clone(), 0, frames);
        let walled_pcm = walled_prog.render(lib.clone(), 0, frames);
        assert!(
            rms(&walled_pcm) < rms(&open_pcm) * 0.6,
            "Layer-P AcousticTransducer behind BVH wall must attenuate: open={} walled={}",
            rms(&open_pcm),
            rms(&walled_pcm)
        );

        // Chunk-size invariance across arbitrary block splits with PDC master chain + BVH spatializer.
        let mut mixer = Mixer::new(&walled_prog, lib, 0);
        assert!(mixer.pdc_latency_samples() > 0, "limiter must report PDC");
        let mut chunked = vec![0.0f32; frames * CHANNELS];
        let mut pos = 0usize;
        for &sz in &[13usize, 79, 257, 1024, 3000, 7627] {
            let take = sz.min(frames - pos);
            mixer.pull(&mut chunked[pos * CHANNELS..(pos + take) * CHANNELS]);
            pos += take;
        }
        assert_eq!(pos, frames);
        assert_bit_exact(
            &walled_pcm,
            &chunked,
            "Trackless World + AcousticTransducer + master OutputGraph PDC chunk-size invariance",
        );
    }
}
