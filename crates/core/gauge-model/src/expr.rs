//! A number worked out from the time: what a parameter is when a document
//! writes it as `(…)`, as in `rotation=(t*90)`, `x=(sin(t*6.28)*0.1)`,
//! `scale=(1+pulse(t,128,12)*0.22)`, `scale=(1+onset(A1)*0.25)`, or
//! `y=(-0.15*spring(beat(t,128)/(128/60),5,0.35))`.
//!
//! `t` is seconds from the clip's first frame. There are numbers, `+ - * /`,
//! parentheses, `pi`, pure math functions (`sin`, `cos`, `abs`, `floor`,
//! `min`, `max`, `noise`, `exp`, `pow`, `sqrt`, `clamp`, `fract`, `mod`,
//! `sign`, `step`, `smoothstep`, `lerp`, `spring`, `beat`, `pulse`), and
//! sequence audio-reactive envelopes (`audio`, `bass`, `mid`, `high`, `onset`)
//! reading a sound track by id with an optional time shift in seconds.

use crate::value::{Interp, Keyframe};
use crate::Time;
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

/// Which precomputed audio-reactive signal curve an expression reads from a sound track.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AudioBand {
    /// Full-band perceptual loudness envelope in `[0, 1]` (critically damped).
    Audio,
    /// Low-frequency energy (`20–250 Hz`) in `[0, 1]` (critically damped).
    Bass,
    /// Mid-frequency energy (`250–2500 Hz`) in `[0, 1]` (critically damped).
    Mid,
    /// High-frequency energy (`2500–16000 Hz`) in `[0, 1]` (critically damped).
    High,
    /// Vibrato-resistant SuperFlux percussive onset response in `[0, 1]`.
    Onset,
}

impl AudioBand {
    pub const ALL: [Self; 5] = [Self::Audio, Self::Bass, Self::Mid, Self::High, Self::Onset];

    pub const fn index(self) -> usize {
        match self {
            Self::Audio => 0,
            Self::Bass => 1,
            Self::Mid => 2,
            Self::High => 3,
            Self::Onset => 4,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Audio => "audio",
            Self::Bass => "bass",
            Self::Mid => "mid",
            Self::High => "high",
            Self::Onset => "onset",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|band| band.name() == name)
    }
}

/// Precomputed `[0, 1]` audio-reactive signal curves for one sound track of a sequence,
/// sampled uniformly at `rate_hz` from sequence time `0`.
#[derive(Clone, Debug)]
pub struct AudioTrackCurve {
    pub rate_hz: f64,
    pub channels: [Arc<[f32]>; 5],
}

impl AudioTrackCurve {
    /// Sample `band` at sequence time `seconds` with linear interpolation; returns `0.0` outside
    /// the analyzed range.
    pub fn sample(&self, band: AudioBand, seconds: f64) -> f64 {
        if !seconds.is_finite() || seconds < 0.0 || !self.rate_hz.is_finite() || self.rate_hz <= 0.0
        {
            return 0.0;
        }
        let samples = &self.channels[band.index()];
        if samples.is_empty() {
            return 0.0;
        }
        let pos = seconds * self.rate_hz;
        let idx = pos.floor() as usize;
        if idx >= samples.len() {
            return 0.0;
        }
        let frac = pos - idx as f64;
        let a = f64::from(samples[idx]);
        let b = samples.get(idx + 1).map_or(0.0, |v| f64::from(*v));
        a + (b - a) * frac
    }
}

/// Precomputed audio-reactive feature table for all referenced sound tracks of a sequence.
#[derive(Clone, Debug, Default)]
pub struct AudioTable {
    tracks: BTreeMap<String, Arc<AudioTrackCurve>>,
    digest: u64,
}

impl AudioTable {
    pub fn new(tracks: BTreeMap<String, Arc<AudioTrackCurve>>, digest: u64) -> Self {
        Self { tracks, digest }
    }

    pub fn sample(&self, track: &str, band: AudioBand, seconds: f64) -> f64 {
        self.tracks
            .get(track)
            .map_or(0.0, |curve| curve.sample(band, seconds))
    }

    pub fn digest(&self) -> u64 {
        self.digest
    }

    pub fn is_empty(&self) -> bool {
        self.tracks.is_empty()
    }
}

/// An expression as it was written, and what it means.
#[derive(Clone, Debug)]
pub struct Expression {
    node: Node,
    /// Seconds added to the clip time before `t` is read: what a clip's cut
    /// or trimmed head took away, so the rest plays as it did.
    offset: f64,
    /// The least and the most it may give, as its parameter allows.
    range: (Option<f64>, Option<f64>),
    /// Runtime-bound sequence audio curves and the clip's sequence start time in seconds.
    /// Ignored by equality and serialization so documents stay pure.
    audio: Option<(Arc<AudioTable>, f64)>,
}

impl PartialEq for Expression {
    fn eq(&self, other: &Self) -> bool {
        self.node == other.node && self.offset == other.offset && self.range == other.range
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Node {
    Number(f64),
    Time,
    Neg(Box<Node>),
    Op(char, Box<Node>, Box<Node>),
    Call(Function, Vec<Node>),
    /// Audio-reactive envelope reading a sound track id at sequence time `clip_start + t_clip + shift`.
    Audio(AudioBand, String, Option<Box<Node>>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Function {
    Sin,
    Cos,
    Abs,
    Floor,
    Min,
    Max,
    Noise,
    Exp,
    Pow,
    Sqrt,
    Clamp,
    Fract,
    Mod,
    Sign,
    Step,
    Smoothstep,
    Lerp,
    Spring,
    Beat,
    Pulse,
}

impl Function {
    const ALL: [(&'static str, Self, usize); 20] = [
        ("sin", Self::Sin, 1),
        ("cos", Self::Cos, 1),
        ("abs", Self::Abs, 1),
        ("floor", Self::Floor, 1),
        ("min", Self::Min, 2),
        ("max", Self::Max, 2),
        ("noise", Self::Noise, 1),
        ("exp", Self::Exp, 1),
        ("pow", Self::Pow, 2),
        ("sqrt", Self::Sqrt, 1),
        ("clamp", Self::Clamp, 3),
        ("fract", Self::Fract, 1),
        ("mod", Self::Mod, 2),
        ("sign", Self::Sign, 1),
        ("step", Self::Step, 2),
        ("smoothstep", Self::Smoothstep, 3),
        ("lerp", Self::Lerp, 3),
        ("spring", Self::Spring, 3),
        ("beat", Self::Beat, 2),
        ("pulse", Self::Pulse, 3),
    ];

    fn name(self) -> &'static str {
        Self::ALL
            .iter()
            .find(|(_, function, _)| *function == self)
            .map_or("", |(name, ..)| name)
    }
}

/// The deepest an expression may nest, so reading one cannot run away.
const MAX_DEPTH: usize = 64;

impl Expression {
    /// Read what is between the parentheses of `(…)`; spaces are passed
    /// over. What is wrong is said in words.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut reader = Reader {
            text: text.as_bytes(),
            at: 0,
            depth: 0,
        };
        let node = reader.sum()?;
        reader.spaces();
        if reader.at < reader.text.len() {
            return Err(format!(
                "`{}` is not part of an expression",
                &text[reader.at..]
            ));
        }
        Ok(Self {
            node,
            offset: 0.0,
            range: (None, None),
            audio: None,
        })
    }

    /// The same, kept between `min` and `max` where its parameter has them.
    pub fn within(mut self, min: Option<f64>, max: Option<f64>) -> Self {
        self.range = (min, max);
        self
    }

    /// Optional `(min, max)` clamp bounds on this expression's evaluated output.
    pub fn range(&self) -> (Option<f64>, Option<f64>) {
        self.range
    }

    /// Whether any node reads an audio-reactive signal (`audio`, `bass`, `mid`, `high`, `onset`).
    pub fn reads_audio(&self) -> bool {
        reads_audio(&self.node)
    }

    /// Append every sound track id referenced by audio-reactive functions in this expression.
    pub fn audio_tracks(&self, out: &mut Vec<String>) {
        collect_audio_tracks(&self.node, out);
    }

    /// Rewrite sound track ids inside audio-reactive functions (e.g. `audio(A1)`) in place.
    pub fn rename_audio_tracks(&mut self, rename: &impl Fn(&str) -> Option<String>) {
        rename_audio_tracks_node(&mut self.node, rename);
    }

    /// Attach a precomputed sequence audio table and this clip's sequence start time so subsequent
    /// [`Self::value_at`] calls sample real audio envelopes in O(1).
    pub fn bind_audio(&mut self, table: Arc<AudioTable>, clip_start: Time) {
        if self.reads_audio() {
            self.audio = Some((table, clip_start.seconds()));
        }
    }

    /// Its number at clip time `at`. What is not a number (a division by
    /// zero) is 0.
    pub fn value_at(&self, at: Time) -> f64 {
        let clip_t = at.seconds();
        let t = clip_t + self.offset;
        let value = match &self.audio {
            Some((table, clip_start)) => eval(
                &self.node,
                t,
                *clip_start + clip_t,
                &|band, track, seq_t| table.sample(track, band, seq_t),
            ),
            None => eval(&self.node, t, clip_t, &|_, _, _| 0.0),
        };
        self.clamp_finite(value)
    }

    /// Evaluate at clip time `at` with an explicit audio signal lookup callback (stateless).
    pub fn value_at_with<F>(&self, at: Time, clip_start: Time, lookup: F) -> f64
    where
        F: Fn(AudioBand, &str, f64) -> f64,
    {
        let clip_t = at.seconds();
        let value = eval(
            &self.node,
            clip_t + self.offset,
            clip_start.seconds() + clip_t,
            &lookup,
        );
        self.clamp_finite(value)
    }

    fn clamp_finite(&self, value: f64) -> f64 {
        let value = if value.is_finite() { value } else { 0.0 };
        let value = self.range.0.map_or(value, |min| value.max(min));
        self.range.1.map_or(value, |max| value.min(max))
    }

    /// The same expression for a clip that starts `by` later in it, as the
    /// second half of a cut does.
    pub fn starting(&self, by: Time) -> Self {
        Self {
            offset: self.offset + by.seconds(),
            ..self.clone()
        }
    }

    /// It added to (`+`) or multiplied by (`*`) `number`, as a look does to
    /// a clip's own value.
    pub fn with(&self, op: char, number: f64) -> Self {
        Self {
            node: Node::Op(
                op,
                Box::new(self.node.clone()),
                Box::new(Node::Number(number)),
            ),
            ..self.clone()
        }
    }

    /// Combine two expressions algebraically (`+`, `-`, `*`, `/`), rebasing
    /// any stored offsets so both read the same clip-local `t`.
    pub fn combine(&self, op: char, other: &Self) -> Self {
        let left = if self.offset == 0.0 {
            self.node.clone()
        } else {
            substitute(&self.node, self.offset)
        };
        let right = if other.offset == 0.0 {
            other.node.clone()
        } else {
            substitute(&other.node, other.offset)
        };
        Self {
            node: Node::Op(op, Box::new(left), Box::new(right)),
            offset: 0.0,
            range: (
                self.range.0.or(other.range.0),
                self.range.1.or(other.range.1),
            ),
            audio: self.audio.clone().or_else(|| other.audio.clone()),
        }
    }

    /// Lower numeric keyframes into an exact pure `Expression` so animated looks
    /// compose cleanly on top of procedural expressions without rejecting them.
    pub fn from_keyframes(keys: &[Keyframe]) -> Option<Self> {
        if keys.is_empty() {
            return None;
        }
        let val = |k: &Keyframe| k.value.as_number();
        let first_val = val(&keys[0])?;
        if keys.len() == 1 {
            return Some(Self {
                node: Node::Number(first_val),
                offset: 0.0,
                range: (None, None),
                audio: None,
            });
        }
        let mut acc = Node::Number(first_val);
        for pair in keys.windows(2) {
            let (left, right) = (&pair[0], &pair[1]);
            let (v0, v1) = (val(left)?, val(right)?);
            let dv = v1 - v0;
            if dv == 0.0 {
                continue;
            }
            let t0 = left.at.seconds();
            let t1 = right.at.seconds();
            let dt = t1 - t0;
            let delta = if dt <= 0.0 {
                Node::Op(
                    '*',
                    Box::new(Node::Number(dv)),
                    Box::new(Node::Call(
                        Function::Step,
                        vec![Node::Number(t0), Node::Time],
                    )),
                )
            } else {
                let u = Node::Call(
                    Function::Clamp,
                    vec![
                        Node::Op(
                            '/',
                            Box::new(Node::Op(
                                '-',
                                Box::new(Node::Time),
                                Box::new(Node::Number(t0)),
                            )),
                            Box::new(Node::Number(dt)),
                        ),
                        Node::Number(0.0),
                        Node::Number(1.0),
                    ],
                );
                let curve = match left.interp {
                    Interp::Hold => Node::Call(Function::Step, vec![Node::Number(t1), Node::Time]),
                    Interp::Linear => u,
                    Interp::EaseIn => Node::Op('*', Box::new(u.clone()), Box::new(u)),
                    Interp::EaseOut => {
                        let one_minus_u = Node::Op('-', Box::new(Node::Number(1.0)), Box::new(u));
                        Node::Op(
                            '-',
                            Box::new(Node::Number(1.0)),
                            Box::new(Node::Op(
                                '*',
                                Box::new(one_minus_u.clone()),
                                Box::new(one_minus_u),
                            )),
                        )
                    }
                    Interp::Ease => Node::Call(
                        Function::Smoothstep,
                        vec![Node::Number(t0), Node::Number(t1), Node::Time],
                    ),
                    Interp::Bezier(bezier) => {
                        // Piecewise-linear 16-panel representation of arbitrary cubic Bezier
                        // (including overshooting spring/bounce curves).
                        const PIECES: usize = 16;
                        let mut sum = Node::Number(0.0);
                        let mut prev_y = bezier.at(0.0);
                        for p in 1..=PIECES {
                            let s0 = (p - 1) as f64 / PIECES as f64;
                            let s1 = p as f64 / PIECES as f64;
                            let cur_y = bezier.at(s1);
                            let dy = cur_y - prev_y;
                            prev_y = cur_y;
                            if dy.abs() < 1e-12 {
                                continue;
                            }
                            let seg_t0 = t0 + dt * s0;
                            let seg_dt = dt * (s1 - s0);
                            let seg_u = Node::Call(
                                Function::Clamp,
                                vec![
                                    Node::Op(
                                        '/',
                                        Box::new(Node::Op(
                                            '-',
                                            Box::new(Node::Time),
                                            Box::new(Node::Number(seg_t0)),
                                        )),
                                        Box::new(Node::Number(seg_dt)),
                                    ),
                                    Node::Number(0.0),
                                    Node::Number(1.0),
                                ],
                            );
                            let term = Node::Op('*', Box::new(Node::Number(dy)), Box::new(seg_u));
                            sum = if matches!(sum, Node::Number(0.0)) {
                                term
                            } else {
                                Node::Op('+', Box::new(sum), Box::new(term))
                            };
                        }
                        sum
                    }
                };
                Node::Op('*', Box::new(Node::Number(dv)), Box::new(curve))
            };
            acc = Node::Op('+', Box::new(acc), Box::new(delta));
        }
        Some(Self {
            node: acc,
            offset: 0.0,
            range: (None, None),
            audio: None,
        })
    }

    /// Whether it gives the same number at every time.
    pub fn is_constant(&self) -> bool {
        !reads_time(&self.node) && !reads_audio(&self.node)
    }
}

fn reads_time(node: &Node) -> bool {
    match node {
        Node::Number(_) => false,
        Node::Time => true,
        Node::Audio(_, _, shift) => shift.as_deref().is_some_and(reads_time),
        Node::Neg(inner) => reads_time(inner),
        Node::Op(_, left, right) => reads_time(left) || reads_time(right),
        Node::Call(_, arguments) => arguments.iter().any(reads_time),
    }
}

fn reads_audio(node: &Node) -> bool {
    match node {
        Node::Number(_) | Node::Time => false,
        Node::Audio(..) => true,
        Node::Neg(inner) => reads_audio(inner),
        Node::Op(_, left, right) => reads_audio(left) || reads_audio(right),
        Node::Call(_, arguments) => arguments.iter().any(reads_audio),
    }
}

fn collect_audio_tracks(node: &Node, out: &mut Vec<String>) {
    match node {
        Node::Number(_) | Node::Time => {}
        Node::Audio(_, track, shift) => {
            if !out.iter().any(|existing| existing == track) {
                out.push(track.clone());
            }
            if let Some(shift) = shift {
                collect_audio_tracks(shift, out);
            }
        }
        Node::Neg(inner) => collect_audio_tracks(inner, out),
        Node::Op(_, left, right) => {
            collect_audio_tracks(left, out);
            collect_audio_tracks(right, out);
        }
        Node::Call(_, arguments) => {
            for arg in arguments {
                collect_audio_tracks(arg, out);
            }
        }
    }
}

fn rename_audio_tracks_node(node: &mut Node, rename: &impl Fn(&str) -> Option<String>) {
    match node {
        Node::Number(_) | Node::Time => {}
        Node::Audio(_, track, shift) => {
            if let Some(new) = rename(track.as_str()) {
                *track = new;
            }
            if let Some(shift) = shift {
                rename_audio_tracks_node(shift, rename);
            }
        }
        Node::Neg(inner) => rename_audio_tracks_node(inner, rename),
        Node::Op(_, left, right) => {
            rename_audio_tracks_node(left, rename);
            rename_audio_tracks_node(right, rename);
        }
        Node::Call(_, arguments) => {
            for arg in arguments {
                rename_audio_tracks_node(arg, rename);
            }
        }
    }
}

fn eval(node: &Node, t: f64, seq_t: f64, audio: &dyn Fn(AudioBand, &str, f64) -> f64) -> f64 {
    match node {
        Node::Number(number) => *number,
        Node::Time => t,
        Node::Audio(band, track, shift) => {
            let delta = shift
                .as_deref()
                .map_or(0.0, |expr| eval(expr, t, seq_t, audio));
            let at = if delta.is_finite() {
                seq_t + delta
            } else {
                seq_t
            };
            audio(*band, track, at)
        }
        Node::Neg(inner) => -eval(inner, t, seq_t, audio),
        Node::Op(op, left, right) => {
            let (left, right) = (eval(left, t, seq_t, audio), eval(right, t, seq_t, audio));
            match op {
                '+' => left + right,
                '-' => left - right,
                '*' => left * right,
                _ => left / right,
            }
        }
        Node::Call(function, arguments) => {
            let argument = |index: usize| {
                arguments
                    .get(index)
                    .map_or(0.0, |node| eval(node, t, seq_t, audio))
            };
            match function {
                Function::Sin => argument(0).sin(),
                Function::Cos => argument(0).cos(),
                Function::Abs => argument(0).abs(),
                Function::Floor => argument(0).floor(),
                Function::Min => argument(0).min(argument(1)),
                Function::Max => argument(0).max(argument(1)),
                Function::Noise => noise(argument(0)),
                Function::Exp => argument(0).clamp(-50.0, 50.0).exp(),
                Function::Pow => argument(0).powf(argument(1)),
                Function::Sqrt => argument(0).max(0.0).sqrt(),
                Function::Clamp => {
                    let (x, lo, hi) = (argument(0), argument(1), argument(2));
                    let (a, b) = (lo.min(hi), lo.max(hi));
                    x.clamp(a, b)
                }
                Function::Fract => {
                    let x = argument(0);
                    x - x.floor()
                }
                Function::Mod => {
                    let (a, b) = (argument(0), argument(1));
                    if b.abs() > 1e-12 {
                        a - b * (a / b).floor()
                    } else {
                        0.0
                    }
                }
                Function::Sign => {
                    let x = argument(0);
                    if x > 0.0 {
                        1.0
                    } else if x < 0.0 {
                        -1.0
                    } else {
                        0.0
                    }
                }
                Function::Step => {
                    if argument(1) < argument(0) {
                        0.0
                    } else {
                        1.0
                    }
                }
                Function::Smoothstep => {
                    let (e0, e1, x) = (argument(0), argument(1), argument(2));
                    let span = e1 - e0;
                    if span.abs() <= 1e-12 {
                        if x < e0 {
                            0.0
                        } else {
                            1.0
                        }
                    } else {
                        let u = ((x - e0) / span).clamp(0.0, 1.0);
                        u * u * (3.0 - 2.0 * u)
                    }
                }
                Function::Lerp => {
                    let (a, b, u) = (argument(0), argument(1), argument(2));
                    a + (b - a) * u
                }
                Function::Spring => spring(argument(0), argument(1), argument(2)),
                Function::Beat => {
                    let (time, bpm) = (argument(0), argument(1));
                    if bpm > 0.0 {
                        let q = time * bpm / 60.0;
                        q - q.floor()
                    } else {
                        0.0
                    }
                }
                Function::Pulse => {
                    let (time, bpm, decay) = (argument(0), argument(1), argument(2));
                    if time < 0.0 || bpm <= 0.0 {
                        0.0
                    } else {
                        let period = 60.0 / bpm;
                        let u = time - period * (time / period).floor();
                        (-decay.max(0.0) * u).clamp(-50.0, 0.0).exp()
                    }
                }
            }
        }
    }
}

/// Causal damped harmonic oscillator envelope starting at 1 with zero initial velocity (`dt >= 0`,
/// `0` for `dt < 0`), parameterized by natural frequency `freq` (Hz) and damping ratio `damp`
/// (`< 1` underdamped overshoot, `= 1` critically damped, `> 1` overdamped).
fn spring(dt: f64, freq: f64, damp: f64) -> f64 {
    if !dt.is_finite() || dt < 0.0 {
        return 0.0;
    }
    let w0 = 2.0 * std::f64::consts::PI * freq.max(0.01);
    let z = damp.max(0.0);
    if z < 1.0 - 1e-6 {
        let s = (1.0 - z * z).sqrt();
        let wd = w0 * s;
        let decay = (-z * w0 * dt).clamp(-50.0, 0.0).exp();
        decay * ((wd * dt).cos() + (z / s) * (wd * dt).sin())
    } else if z <= 1.0 + 1e-6 {
        let decay = (-w0 * dt).clamp(-50.0, 0.0).exp();
        decay * (1.0 + w0 * dt)
    } else {
        let s = (z * z - 1.0).sqrt();
        let r1 = (-(z - s) * w0 * dt).clamp(-50.0, 0.0).exp();
        let r2 = (-(z + s) * w0 * dt).clamp(-50.0, 0.0).exp();
        0.5 * ((1.0 + z / s) * r1 + (1.0 - z / s) * r2)
    }
}

/// A smooth wander between -1 and 1: a value fixed at each whole number,
/// eased between them.
fn noise(x: f64) -> f64 {
    if !x.is_finite() {
        return 0.0;
    }
    let at = |whole: f64| {
        // A hash of the whole number, the same wherever it runs.
        let mut bits = (whole as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        bits ^= bits >> 32;
        bits = bits.wrapping_mul(0xD6E8_FEB8_6659_FD93);
        bits ^= bits >> 32;
        (bits >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    let whole = x.floor();
    let part = x - whole;
    let eased = part * part * (3.0 - 2.0 * part);
    at(whole) + (at(whole + 1.0) - at(whole)) * eased
}

struct Reader<'a> {
    text: &'a [u8],
    at: usize,
    depth: usize,
}

impl Reader<'_> {
    fn spaces(&mut self) {
        while self.text.get(self.at).is_some_and(u8::is_ascii_whitespace) {
            self.at += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.spaces();
        self.text.get(self.at).copied()
    }

    fn take(&mut self, byte: u8) -> bool {
        if self.peek() == Some(byte) {
            self.at += 1;
            true
        } else {
            false
        }
    }

    fn sum(&mut self) -> Result<Node, String> {
        let mut left = self.product()?;
        while let Some(op @ (b'+' | b'-')) = self.peek() {
            self.at += 1;
            left = Node::Op(char::from(op), Box::new(left), Box::new(self.product()?));
        }
        Ok(left)
    }

    fn product(&mut self) -> Result<Node, String> {
        let mut left = self.unary()?;
        while let Some(op @ (b'*' | b'/')) = self.peek() {
            self.at += 1;
            left = Node::Op(char::from(op), Box::new(left), Box::new(self.unary()?));
        }
        Ok(left)
    }

    fn unary(&mut self) -> Result<Node, String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err("the expression nests too deep".to_owned());
        }
        let node = if self.take(b'-') {
            Node::Neg(Box::new(self.unary()?))
        } else {
            self.atom()?
        };
        self.depth -= 1;
        Ok(node)
    }

    fn atom(&mut self) -> Result<Node, String> {
        match self.peek() {
            Some(b'(') => {
                self.at += 1;
                let inner = self.sum()?;
                if !self.take(b')') {
                    return Err("a `(` is not closed".to_owned());
                }
                Ok(inner)
            }
            Some(byte) if byte.is_ascii_digit() || byte == b'.' => {
                let start = self.at;
                while self
                    .text
                    .get(self.at)
                    .is_some_and(|byte| byte.is_ascii_digit() || *byte == b'.')
                {
                    self.at += 1;
                }
                let written = std::str::from_utf8(&self.text[start..self.at]).unwrap_or("");
                written
                    .parse()
                    .map(Node::Number)
                    .map_err(|_| format!("`{written}` is not a number"))
            }
            Some(byte) if byte.is_ascii_alphabetic() => {
                let start = self.at;
                while self.text.get(self.at).is_some_and(u8::is_ascii_alphabetic) {
                    self.at += 1;
                }
                let name = std::str::from_utf8(&self.text[start..self.at]).unwrap_or("");
                match name {
                    "t" => return Ok(Node::Time),
                    "pi" => return Ok(Node::Number(std::f64::consts::PI)),
                    _ => {}
                }
                if let Some(band) = AudioBand::parse(name) {
                    if !self.take(b'(') {
                        return Err(format!(
                            "`{name}` takes a sound track id in parentheses, e.g. `{name}(A1)`"
                        ));
                    }
                    self.spaces();
                    let id_start = self.at;
                    while self
                        .text
                        .get(self.at)
                        .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-')
                    {
                        self.at += 1;
                    }
                    let track = std::str::from_utf8(&self.text[id_start..self.at]).unwrap_or("");
                    if track.is_empty()
                        || !track
                            .as_bytes()
                            .first()
                            .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
                    {
                        return Err(format!(
                            "`{name}` expects a sound track id first, e.g. `{name}(A1)`"
                        ));
                    }
                    let shift = if self.take(b',') {
                        Some(Box::new(self.sum()?))
                    } else {
                        None
                    };
                    if !self.take(b')') {
                        return Err(format!("`{name}(` is not closed"));
                    }
                    return Ok(Node::Audio(band, track.to_owned(), shift));
                }
                let Some((_, function, count)) =
                    Function::ALL.iter().find(|(known, ..)| *known == name)
                else {
                    let mut known: Vec<&str> =
                        Function::ALL.iter().map(|(name, ..)| *name).collect();
                    known.extend(AudioBand::ALL.iter().map(|band| band.name()));
                    return Err(format!(
                        "`{name}` is not known in an expression: there are `t`, `pi`, and {}",
                        known.join(", ")
                    ));
                };
                if !self.take(b'(') {
                    return Err(format!("`{name}` takes its numbers in parentheses"));
                }
                let mut arguments = vec![self.sum()?];
                while self.take(b',') {
                    arguments.push(self.sum()?);
                }
                if !self.take(b')') {
                    return Err(format!("`{name}(` is not closed"));
                }
                if arguments.len() != *count {
                    return Err(format!(
                        "`{name}` takes {count} number{}, not {}",
                        if *count == 1 { "" } else { "s" },
                        arguments.len()
                    ));
                }
                Ok(Node::Call(*function, arguments))
            }
            Some(byte) => Err(format!(
                "`{}` is not part of an expression",
                char::from(byte)
            )),
            None => Err("the expression ends early".to_owned()),
        }
    }
}

/// How tightly a node binds, to print only the parentheses it needs.
fn binding(node: &Node) -> u8 {
    match node {
        Node::Op('+' | '-', ..) => 1,
        Node::Op(..) => 2,
        Node::Neg(_) => 3,
        _ => 4,
    }
}

fn write_node(node: &Node, out: &mut fmt::Formatter<'_>) -> fmt::Result {
    let child = |inner: &Node, least: u8, out: &mut fmt::Formatter<'_>| {
        if binding(inner) < least {
            write!(out, "(")?;
            write_node(inner, out)?;
            write!(out, ")")
        } else {
            write_node(inner, out)
        }
    };
    match node {
        Node::Number(number) if *number == std::f64::consts::PI => write!(out, "pi"),
        Node::Number(number) => write!(out, "{number}"),
        Node::Time => write!(out, "t"),
        Node::Audio(band, track, shift) => {
            write!(out, "{}({track}", band.name())?;
            if let Some(shift) = shift {
                write!(out, ",")?;
                write_node(shift, out)?;
            }
            write!(out, ")")
        }
        Node::Neg(inner) => {
            write!(out, "-")?;
            child(inner, 3, out)
        }
        Node::Op(op, left, right) => {
            let own = binding(node);
            child(left, own, out)?;
            write!(out, "{op}")?;
            // What is taken away or divided by keeps its own parentheses.
            child(right, own + 1, out)
        }
        Node::Call(function, arguments) => {
            write!(out, "{}(", function.name())?;
            for (index, argument) in arguments.iter().enumerate() {
                if index > 0 {
                    write!(out, ",")?;
                }
                write_node(argument, out)?;
            }
            write!(out, ")")
        }
    }
}

/// As a document writes it between its parentheses, with no spaces. A clip
/// cut from a later part of it reads `t` that much on.
impl fmt::Display for Expression {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.offset == 0.0 {
            return write_node(&self.node, out);
        }
        let moved = substitute(&self.node, self.offset);
        write_node(&moved, out)
    }
}

/// `node` with `t` read `offset` seconds on.
fn substitute(node: &Node, offset: f64) -> Node {
    let again = |inner: &Node| Box::new(substitute(inner, offset));
    match node {
        Node::Time => Node::Op('+', Box::new(Node::Time), Box::new(Node::Number(offset))),
        Node::Number(_) => node.clone(),
        Node::Audio(band, track, shift) => Node::Audio(
            *band,
            track.clone(),
            shift
                .as_deref()
                .map(|inner| Box::new(substitute(inner, offset))),
        ),
        Node::Neg(inner) => Node::Neg(again(inner)),
        Node::Op(op, left, right) => Node::Op(*op, again(left), again(right)),
        Node::Call(function, arguments) => Node::Call(
            *function,
            arguments
                .iter()
                .map(|argument| substitute(argument, offset))
                .collect(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_prints_as_it_reads_with_the_parentheses_it_needs() {
        for (written, printed) in [
            ("t * 90", "t*90"),
            ("(1+2)*3", "(1+2)*3"),
            ("1+(2*3)", "1+2*3"),
            ("10-(2-3)", "10-(2-3)"),
            ("8/(2/2)", "8/(2/2)"),
            ("-(t+1)", "-(t+1)"),
            ("sin( t*pi ) * 0.1", "sin(t*pi)*0.1"),
            ("max(0,min(t,1))", "max(0,min(t,1))"),
        ] {
            let expression = Expression::parse(written).unwrap();
            assert_eq!(expression.to_string(), printed);
            let again = Expression::parse(printed).unwrap();
            assert_eq!(again.to_string(), printed);
            for step in 0..5 {
                let time = Time::from_seconds(f64::from(step) * 0.37).unwrap();
                assert_eq!(expression.value_at(time), again.value_at(time), "{written}");
            }
        }
    }

    #[test]
    fn kinetic_functions_and_keyframe_lowering_match_reference() {
        use crate::{Param, Value};
        // Causal damped harmonic oscillator: 0 before trigger, 1 at dt=0, underdamped overshoot.
        let sp = Expression::parse("spring(t - 0.5, 4, 0.25)").unwrap();
        assert_eq!(sp.value_at(Time::from_seconds(0.25).unwrap()), 0.0);
        assert!((sp.value_at(Time::from_seconds(0.5).unwrap()) - 1.0).abs() < 1e-9);
        assert!(
            sp.value_at(Time::from_seconds(0.625).unwrap()) < 0.0,
            "underdamped spring should overshoot below 0 at half-period"
        );
        // Critically damped & overdamped stay non-negative and decay smoothly.
        let crit = Expression::parse("spring(t, 3, 1.0)").unwrap();
        let over = Expression::parse("spring(t, 3, 1.6)").unwrap();
        for s in [0.0, 0.05, 0.15, 0.4] {
            let t = Time::from_seconds(s).unwrap();
            assert!(crit.value_at(t) >= 0.0 && over.value_at(t) >= 0.0);
        }

        // Beat sawtooth & causal exponential pulse at 120 BPM (period = 0.5s).
        let bt = Expression::parse("beat(t, 120)").unwrap();
        assert!((bt.value_at(Time::from_seconds(0.25).unwrap()) - 0.5).abs() < 1e-9);
        let pl = Expression::parse("pulse(t, 120, 10)").unwrap();
        assert!((pl.value_at(Time::from_seconds(0.0).unwrap()) - 1.0).abs() < 1e-9);
        assert!((pl.value_at(Time::from_seconds(0.5).unwrap()) - 1.0).abs() < 1e-9);
        assert!((pl.value_at(Time::from_seconds(0.1).unwrap()) - (-1.0f64).exp()).abs() < 1e-9);

        // Shaping utilities.
        let shape = Expression::parse(
            "lerp(clamp(smoothstep(0, 1, fract(t)), 0, 1), step(0.5, mod(t, 1)) * sign(t - 0.25), 0.5) + sqrt(pow(exp(0), 2))",
        )
        .unwrap();
        let v = shape.value_at(Time::from_seconds(0.5).unwrap());
        assert!(v.is_finite() && (v - 1.75).abs() < 1e-6, "got {v}");

        // Keyframe lowering + expression combination round-trips through text & matches direct eval.
        let keys = vec![
            Keyframe {
                at: Time::from_seconds(0.0).unwrap(),
                value: Value::Number(0.0),
                interp: Interp::Ease,
            },
            Keyframe {
                at: Time::from_seconds(1.0).unwrap(),
                value: Value::Number(2.0),
                interp: Interp::Hold,
            },
            Keyframe {
                at: Time::from_seconds(2.0).unwrap(),
                value: Value::Number(1.0),
                interp: Interp::Linear,
            },
        ];
        let base = Expression::parse("sin(t * pi) * 0.25").unwrap();
        let lowered = Expression::from_keyframes(&keys).expect("lowers numeric keyframes");
        let combined = base.combine('+', &lowered);
        let reparsed = Expression::parse(&combined.to_string()).expect("round-trips");
        let param = Param::Animated(keys);
        for step in 0..=20 {
            let t = Time::from_seconds(f64::from(step) * 0.1).unwrap();
            let expected = base.value_at(t) + param.value_at(t).as_number().unwrap();
            let actual = reparsed.value_at(t);
            assert!(
                (actual - expected).abs() < 1e-6,
                "at {step}: actual={actual} expected={expected}"
            );
        }
    }

    #[test]
    fn audio_reactive_expressions_parse_print_bind_and_split_cleanly() {
        for (written, printed) in [
            ("onset(A1)", "onset(A1)"),
            ("1 + bass(A1) * 0.25", "1+bass(A1)*0.25"),
            (
                "audio(bgm_main, -0.04) + high(drums-1, 0.02)",
                "audio(bgm_main,-0.04)+high(drums-1,0.02)",
            ),
            ("mid(A2, sin(t)*0.05)", "mid(A2,sin(t)*0.05)"),
        ] {
            let expr = Expression::parse(written).expect(written);
            assert_eq!(expr.to_string(), printed);
            assert_eq!(Expression::parse(printed).unwrap(), expr);
            assert!(expr.reads_audio());
            assert!(!expr.is_constant());
        }

        // Invalid track id or syntax is rejected.
        for bad in ["onset()", "onset(123)", "bass(A1", "audio"] {
            assert!(Expression::parse(bad).is_err(), "{bad} should fail");
        }

        // Binding & split invariance: a clip at start=2.0s split at 1.0s samples identical sequence time.
        let mut channels = std::array::from_fn(|_| Arc::<[f32]>::from(vec![0.0; 100]));
        let mut onset = vec![0.0_f32; 100];
        onset[30] = 1.0; // t = 3.0s at 10 Hz
        onset[31] = 0.5; // t = 3.1s at 10 Hz
        channels[AudioBand::Onset.index()] = Arc::from(onset);
        let curve = Arc::new(AudioTrackCurve {
            rate_hz: 10.0,
            channels,
        });
        let mut tracks = BTreeMap::new();
        tracks.insert("A1".to_owned(), curve);
        let table = Arc::new(AudioTable::new(tracks, 42));

        let mut before = Expression::parse("1 + onset(A1, -0.05) * 0.4").unwrap();
        let mut after_split = before.starting(Time::from_seconds(1.0).unwrap());
        before.bind_audio(table.clone(), Time::from_seconds(2.0).unwrap());
        after_split.bind_audio(table.clone(), Time::from_seconds(3.0).unwrap());

        // Sequence time 3.1s -> sampled at 3.05s -> midpoint between 1.0 and 0.5 = 0.75 -> 1 + 0.3 = 1.3.
        let v_before = before.value_at(Time::from_seconds(1.1).unwrap());
        let v_after = after_split.value_at(Time::from_seconds(0.1).unwrap());
        assert!((v_before - 1.3).abs() < 1e-6, "got {v_before}");
        assert!(
            (v_after - v_before).abs() < 1e-6,
            "split drift: {v_before} vs {v_after}"
        );

        // Reloading serialized split expression on c2 (start=3.0, offset=0) produces the exact same value.
        let mut reloaded = Expression::parse(&after_split.to_string()).unwrap();
        reloaded.bind_audio(table, Time::from_seconds(3.0).unwrap());
        let v_reloaded = reloaded.value_at(Time::from_seconds(0.1).unwrap());
        assert!(
            (v_reloaded - v_before).abs() < 1e-6,
            "reload drift: {v_before} vs {v_reloaded}"
        );
    }
}
