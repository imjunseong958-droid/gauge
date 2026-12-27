//! A signal's keys from what a sound does: a model is told when with a
//! `gen=signal@1` clip, and where the moments are a sound's,
//! the beats of a track or a ball on a floor, they are read from it and not
//! written by ear.
//!
//! An agent reads them with `look` (`signal`) and a person asks for them in
//! the signal's card of a shot's graph, from the one reading here.

use crate::ShotError;
use gauge_engine::media::derivatives::DerivativeCache;
use gauge_model::{Project, Rate, Time};
use std::path::Path;

/// How many frames a signal holds at 1 from each onset, unless told: long
/// enough to reach a model that makes two frames for a sequence's three
/// whole.
pub const HOLD: i64 = 3;

/// The keys of a signal that is 1 for `hold` frames from each of `onsets`
/// and 0 between, with how many of the onsets fall in the window.
/// `onsets` are times on the sequence, and the signal runs from `start` for `duration`.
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

/// A signal's keys read from a sound: the Flicks-indexed `StepZoh` pulse curve and how many
/// of the sound's onsets it has.
#[derive(Clone, Debug, PartialEq)]
pub struct FromSound {
    /// Sequence index holding both sound source and signal annotation.
    pub sequence_index: usize,
    /// Formatted frame-indexed pulse key summary.
    pub keys: String,
    /// Exact Flicks-indexed `StepZoh` pulse curve for `AnnotationValue::Curve`.
    pub points: Vec<(i64, Vec<f64>)>,
    /// How many frames each onset is held at 1.
    pub hold: i64,
    /// The onsets that fall in the signal's window, and those the sound plays outside it.
    pub placed: usize,
    pub outside: usize,
}

impl FromSound {
    /// Summary string for callers displaying the frame-indexed pulse keys.
    pub fn script(&self, clip: &str) -> String {
        format!("set {clip} value={}", self.keys)
    }
}

/// The keys of Layer-P/E `ControlAnnotation` signal `clip` from the onsets of Layer-P
/// `MediaSourceDecl` sound `of`, each held at 1 for `hold` frames ([`HOLD`] unless said):
/// both in one sequence of `project`, kept in `directory`.
pub fn from_sound(
    project: &Project,
    directory: &Path,
    of: &str,
    clip: &str,
    hold: Option<i64>,
) -> Result<FromSound, ShotError> {
    let (sound_seq_idx, src) = project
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
                .map(|src| (seq_idx, src))
        })
        .ok_or_else(|| ShotError::NoClip(format!("no sound source `{of}` in project")))?;

    let (sig_seq_idx, sig_start, sig_duration) = project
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
            Some((seq_idx, start, duration))
        })
        .ok_or_else(|| ShotError::NoClip(format!("no signal annotation `{clip}` in project")))?;

    if sound_seq_idx != sig_seq_idx {
        return Err(format!(
            "`{of}` and `{clip}` are in different sequences: a signal's time is its own sequence's"
        )
        .into());
    }

    let (media_label, raw_path) = if let Some(media) = project.media(&src.media_path) {
        (media.id.to_string(), media.path.as_str())
    } else if !src.media_path.is_empty() {
        (src.id.clone(), src.media_path.as_str())
    } else {
        return Err(format!("`{of}` plays no media: `of` is a sound source with audio").into());
    };

    let hold = hold.unwrap_or(HOLD);
    if !(1..=240).contains(&hold) {
        return Err(format!("`hold` is frames, from 1 to 240, not {hold}").into());
    }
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
    let scale = if src.rate_scale.is_finite() && src.rate_scale > 0.0 {
        src.rate_scale
    } else {
        1.0
    };
    let end_flicks = src
        .duration_flicks
        .map(|d| src.start_flicks.saturating_add(d));
    let heard: Vec<Time> = index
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
        .collect();
    if heard.is_empty() {
        return Err(format!(
            "`{of}` plays no sound onsets of `{media_label}`: nothing to place a signal on"
        )
        .into());
    }
    let rate = project.sequences[sig_seq_idx].rate;
    let sig_window = (sig_start, sig_duration);
    let (keys, placed) = pulses(&heard, sig_window, rate, hold);
    let (points, _) = pulse_curve(&heard, sig_window, rate, hold);
    if placed == 0 {
        return Err(format!(
            "none of the {} onsets `{of}` plays fall in `{clip}`: have the signal run where the sound does",
            heard.len()
        )
        .into());
    }
    Ok(FromSound {
        sequence_index: sig_seq_idx,
        keys,
        points,
        hold,
        placed,
        outside: heard.len() - placed,
    })
}
