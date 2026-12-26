//! A signal's keys from what a sound does: a model is told when with a
//! `gen=signal@1` clip, and where the moments are a sound's,
//! the beats of a track or a ball on a floor, they are read from it and not
//! written by ear.
//!
//! An agent reads them with `look` (`signal`) and a person asks for them in
//! the signal's card of a shot's graph, from the one reading here.

use crate::ShotError;
use gauge_engine::media::derivatives::DerivativeCache;
use gauge_model::{Content, Project, Rate, Time};
use std::path::Path;

/// How many frames a signal holds at 1 from each onset, unless told: long
/// enough to reach a model that makes two frames for a sequence's three
/// whole.
pub const HOLD: i64 = 3;

/// The keys of a signal that is 1 for `hold` frames from each of `onsets`
/// and 0 between, as `set <clip> value=…` takes them, with how many of the
/// onsets fall in the clip. `onsets` are times on the sequence, and the clip
/// runs from `start` for `duration`; its keys are from its own first frame.
/// Onsets nearer each other than `hold` run together.
pub fn pulses(
    onsets: &[Time],
    (start, duration): (Time, Time),
    rate: Rate,
    hold: i64,
) -> (String, usize) {
    let length = rate.frames_round(duration);
    let mut frames: Vec<i64> = onsets
        .iter()
        .map(|onset| rate.frames_round(*onset - start))
        .filter(|frame| (0..length).contains(frame))
        .collect();
    frames.sort_unstable();
    frames.dedup();
    // Each run of 1: from a frame, to the frame it is 0 again on.
    let mut runs: Vec<(i64, i64)> = Vec::new();
    for frame in &frames {
        match runs.last_mut() {
            Some((_, end)) if *frame <= *end => *end = (*frame + hold).max(*end),
            _ => runs.push((*frame, *frame + hold)),
        }
    }
    let mut keys = Vec::new();
    if runs.first().is_none_or(|(from, _)| *from > 0) {
        keys.push("0f:0:hold".to_owned());
    }
    for (from, to) in runs {
        keys.push(format!("{from}f:1:hold"));
        if to < length {
            keys.push(format!("{to}f:0:hold"));
        }
    }
    (format!("{{{}}}", keys.join(" ")), frames.len())
}

/// Exact Flicks-indexed `StepZoh` pulse curve (`AnnotationValue::Curve`) for Layer-P/E
/// `ControlAnnotation` signals, holding at `1.0` for `hold` frames from each onset and `0.0`
/// between. Returns `(curve_points, placed_onsets)`.
pub fn pulse_curve(
    onsets: &[Time],
    (start, duration): (Time, Time),
    rate: Rate,
    hold: i64,
) -> (Vec<(i64, Vec<f64>)>, usize) {
    let length = rate.frames_round(duration);
    let mut frames: Vec<i64> = onsets
        .iter()
        .map(|onset| rate.frames_round(*onset - start))
        .filter(|frame| (0..length).contains(frame))
        .collect();
    frames.sort_unstable();
    frames.dedup();
    let mut runs: Vec<(i64, i64)> = Vec::new();
    for frame in &frames {
        match runs.last_mut() {
            Some((_, end)) if *frame <= *end => *end = (*frame + hold).max(*end),
            _ => runs.push((*frame, *frame + hold)),
        }
    }
    let mut points = Vec::new();
    let to_flicks = |f: i64| start.flicks().saturating_add(rate.time_of(f).flicks());
    if runs.first().is_none_or(|(from, _)| *from > 0) {
        points.push((to_flicks(0), vec![0.0]));
    }
    for (from, to) in runs {
        points.push((to_flicks(from), vec![1.0]));
        if to < length {
            points.push((to_flicks(to), vec![0.0]));
        }
    }
    (points, frames.len())
}

/// A signal's keys read from a sound: what an edit sets its clip's value to, and how many
/// of the sound's onsets it has.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FromSound {
    /// The keys, as `set <clip> value=…` takes them.
    pub keys: String,
    /// How many frames each onset is held at 1.
    pub hold: i64,
    /// The onsets that fall in the signal's clip, and those the sound plays outside it.
    pub placed: usize,
    pub outside: usize,
}

impl FromSound {
    /// The line that, in an edit, has the signal clip `clip` be it.
    pub fn script(&self, clip: &str) -> String {
        format!("set {clip} {}={}", gauge_model::SIGNAL_VALUE, self.keys)
    }
}

enum SoundOrigin<'a> {
    World {
        seq_idx: usize,
        src: &'a gauge_model::world::MediaSourceDecl,
    },
    Legacy(gauge_model::ClipAt),
}

enum SignalTarget {
    World {
        seq_idx: usize,
        start: Time,
        duration: Time,
    },
    Legacy(gauge_model::ClipAt),
}

/// The keys of signal `clip` (a Layer-P/E `ControlAnnotation` or legacy `gen=signal@1` clip)
/// from the onsets of sound `of` (a Layer-P `MediaSourceDecl` or legacy media clip), each held at
/// 1 for `hold` frames ([`HOLD`] unless said): both in one sequence of `project`, kept in
/// `directory`.
pub fn from_sound(
    project: &Project,
    directory: &Path,
    of: &str,
    clip: &str,
    hold: Option<i64>,
) -> Result<FromSound, ShotError> {
    let sound_origin = project
        .sequences
        .iter()
        .enumerate()
        .find_map(|(seq_idx, seq)| {
            seq.world
                .as_ref()?
                .physics
                .as_ref()?
                .media_sources
                .iter()
                .find(|m| m.id == of)
                .map(|src| SoundOrigin::World { seq_idx, src })
        })
        .or_else(|| project.locate(of).map(SoundOrigin::Legacy))
        .ok_or_else(|| ShotError::NoClip(project.no_clip(of)))?;

    let signal_target = project
        .sequences
        .iter()
        .enumerate()
        .find_map(|(seq_idx, seq)| {
            let world = seq.world.as_ref()?;
            let ann = world
                .physics
                .as_ref()
                .and_then(|p| p.annotations.iter().find(|a| a.id == clip))
                .or_else(|| {
                    world
                        .output
                        .as_ref()
                        .and_then(|o| o.annotations.iter().find(|a| a.id == clip))
                })?;
            let start = Time::from_flicks(ann.t_flicks);
            let duration = ann
                .duration_flicks
                .map(Time::from_flicks)
                .unwrap_or_else(|| seq.duration());
            Some(SignalTarget::World {
                seq_idx,
                start,
                duration,
            })
        })
        .or_else(|| project.locate(clip).map(SignalTarget::Legacy))
        .ok_or_else(|| ShotError::NoClip(project.no_clip(clip)))?;

    let (sig_seq_idx, sig_window) = match signal_target {
        SignalTarget::World {
            seq_idx,
            start,
            duration,
        } => (seq_idx, (start, duration)),
        SignalTarget::Legacy(at) => {
            let signal = project.clip_at(at);
            if !matches!(&signal.content, Content::Generator { fx, .. } if fx.as_str() == gauge_model::SIGNAL)
            {
                return Err(format!(
                    "`{clip}` is not a signal: a signal is a `gen={}@1` clip or Layer-P/E annotation",
                    gauge_model::SIGNAL
                )
                .into());
            }
            (at.sequence, (signal.start, signal.duration))
        }
    };

    let sound_seq_idx = match &sound_origin {
        SoundOrigin::World { seq_idx, .. } => *seq_idx,
        SoundOrigin::Legacy(at) => at.sequence,
    };
    if sound_seq_idx != sig_seq_idx {
        return Err(format!(
            "`{of}` and `{clip}` are in different sequences: a signal's time is its own sequence's"
        )
        .into());
    }

    let (media_label, raw_path) = match &sound_origin {
        SoundOrigin::World { src, .. } => {
            if let Some(media) = project.media(&src.media_path) {
                (media.id.to_string(), media.path.as_str())
            } else if !src.media_path.is_empty() {
                (src.id.clone(), src.media_path.as_str())
            } else {
                return Err(format!(
                    "`{of}` plays no media: `of` is a sound source or footage clip with sound"
                )
                .into());
            }
        }
        SoundOrigin::Legacy(at) => {
            let sound = project.clip_at(*at);
            let media = match &sound.content {
                Content::Media { media, .. } => project.media(media.as_str()),
                _ => None,
            }
            .ok_or_else(|| {
                format!("`{of}` plays no media: `of` is a clip of music or of footage with sound")
            })?;
            (media.id.to_string(), media.path.as_str())
        }
    };

    let hold = hold.unwrap_or(HOLD);
    if !(1..=240).contains(&hold) {
        return Err(format!("`hold` is frames, from 1 to 240, not {hold}").into());
    }
    // A path the project's folder is the start of, as a document writes one.
    let file = if Path::new(raw_path).is_absolute() {
        Path::new(raw_path).to_path_buf()
    } else {
        directory.join(raw_path)
    };
    let index = gauge_engine::media_index(
        &file,
        &DerivativeCache::new(directory),
        &gauge_engine::CancellationToken::new(),
    )
    .map_err(ShotError::from)?;
    // The onsets the sound plays, where on the sequence it plays them.
    let heard: Vec<Time> = match &sound_origin {
        SoundOrigin::World { src, .. } => {
            let scale = if src.rate_scale.is_finite() && src.rate_scale > 0.0 {
                src.rate_scale
            } else {
                1.0
            };
            let end_flicks = src
                .duration_flicks
                .map(|d| src.start_flicks.saturating_add(d));
            index
                .onsets
                .iter()
                .filter_map(|seconds| Time::from_seconds(*seconds))
                .filter_map(|source| {
                    let delta = source.flicks().checked_sub(src.source_in_flicks)?;
                    if delta < 0 {
                        return None;
                    }
                    let out = src
                        .start_flicks
                        .saturating_add((delta as f64 / scale).round() as i64);
                    if let Some(end) = end_flicks
                        && out >= end
                    {
                        return None;
                    }
                    Some(Time::from_flicks(out))
                })
                .collect()
        }
        SoundOrigin::Legacy(at) => {
            let sound = project.clip_at(*at);
            index
                .onsets
                .iter()
                .filter_map(|seconds| Time::from_seconds(*seconds))
                .filter_map(|source| sound.played_at(source))
                .filter(|at| sound.start <= *at && *at < sound.end())
                .collect()
        }
    };
    if heard.is_empty() {
        return Err(format!(
            "`{of}` plays no sound onsets of `{media_label}`: nothing to place a signal on"
        )
        .into());
    }
    let rate = project.sequences[sig_seq_idx].rate;
    let (keys, placed) = pulses(&heard, sig_window, rate, hold);
    if placed == 0 {
        return Err(format!(
            "none of the {} onsets `{of}` plays fall in `{clip}`: have the signal run where the sound does",
            heard.len()
        )
        .into());
    }
    Ok(FromSound {
        keys,
        hold,
        placed,
        outside: heard.len() - placed,
    })
}
