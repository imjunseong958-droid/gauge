//! Captions out: a sequence's Layer-E subtitle overlays as SubRip (`.srt`)
//! and WebVTT (`.vtt`) files, plus shared speech/caption readability metrics.

use gauge_model::time::FLICKS_PER_SECOND;
use gauge_model::{Id, Sequence, Time};

/// A spoken word, timed in seconds of its media.
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

/// The most characters a viewer reads in a second (Netflix's limit for
/// adult programmes).
pub const READING_SPEED: f64 = 17.0;
/// The least time a caption may stay up, in sixths of a second (5/6 s).
pub const SHORT_CAPTION_SIXTHS: i64 = 5;
/// The least gap between two captions, in frames; back to back is fine.
pub const CAPTION_GAP_FRAMES: i64 = 2;

/// What a viewer reads of a caption: its characters, with each run of
/// spaces and line breaks one space.
pub fn caption_characters(text: &str) -> usize {
    text.split_whitespace()
        .map(|word| word.chars().count())
        .sum::<usize>()
        + text.split_whitespace().count().saturating_sub(1)
}

/// Whether `text` is a transcriber's note of a sound, such as whisper's
/// `[BLANK_AUDIO]` or `[MUSIC]`, and not something said.
pub fn is_a_sound_note(text: &str) -> bool {
    let text = text.trim();
    text.len() > 2 && text.starts_with('[') && text.ends_with(']')
}

/// One caption as a file carries it: sequence offsets and its lines.
struct Cue {
    start: Time,
    end: Time,
    lines: Vec<String>,
}

/// The Layer-E subtitle overlays of `sequence` in start order. Disabled
/// overlays and empty text are omitted; blank lines inside a caption are
/// dropped, as both SRT and VTT end a cue at one.
fn cues(sequence: &Sequence, filter: Option<&Id>) -> Vec<Cue> {
    let Some(output) = sequence
        .world
        .as_ref()
        .and_then(|world| world.output.as_deref())
    else {
        return Vec::new();
    };
    let mut cues: Vec<(usize, Cue)> = Vec::new();
    for (i, ov) in output.overlays.iter().enumerate() {
        if !ov.enabled || ov.kind != gauge_model::OverlayKind::Subtitle {
            continue;
        }
        if let Some(id) = filter
            && ov.id != id.as_str()
        {
            continue;
        }
        let Some(text) = ov.text.as_deref() else {
            continue;
        };
        let lines: Vec<String> = text
            .lines()
            .map(|line| line.trim().to_owned())
            .filter(|line| !line.is_empty())
            .collect();
        if lines.is_empty() {
            continue;
        }
        cues.push((
            i,
            Cue {
                start: Time::from_flicks(ov.start_flicks),
                end: Time::from_flicks(ov.end_flicks()),
                lines,
            },
        ));
    }
    cues.sort_by_key(|(index, cue)| (cue.start, *index));
    cues.into_iter().map(|(_, cue)| cue).collect()
}

/// `HH:MM:SS` then `separator` and milliseconds, rounded to the nearest.
fn cue_time(time: Time, separator: char) -> String {
    let flicks = i128::from(time.flicks().max(0));
    let per_second = i128::from(FLICKS_PER_SECOND);
    let ms = (flicks * 1000 + per_second / 2) / per_second;
    format!(
        "{:02}:{:02}:{:02}{separator}{:03}",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1000 % 60,
        ms % 1000
    )
}

/// The subtitle overlays of `sequence` (all, or the single overlay matching
/// `filter`) as a SubRip file, timed from the sequence's first frame.
pub fn to_srt(sequence: &Sequence, filter: Option<&Id>) -> String {
    let mut out = String::new();
    for (number, cue) in cues(sequence, filter).iter().enumerate() {
        out.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            number + 1,
            cue_time(cue.start, ','),
            cue_time(cue.end, ','),
            cue.lines.join("\n")
        ));
    }
    out
}

/// The subtitle overlays of `sequence` (all, or the single overlay matching
/// `filter`) as a WebVTT file, timed from the sequence's first frame.
pub fn to_vtt(sequence: &Sequence, filter: Option<&Id>) -> String {
    let mut out = String::from("WEBVTT\n\n");
    for cue in cues(sequence, filter) {
        let lines: Vec<String> = cue
            .lines
            .iter()
            .map(|line| {
                line.replace('&', "&amp;")
                    .replace('<', "&lt;")
                    .replace('>', "&gt;")
            })
            .collect();
        out.push_str(&format!(
            "{} --> {}\n{}\n\n",
            cue_time(cue.start, '.'),
            cue_time(cue.end, '.'),
            lines.join("\n")
        ));
    }
    out
}

#[cfg(test)]
mod file_tests {
    use super::*;
    use crate::parse_document;
    use gauge_model::Catalog;

    const DOCUMENT: &str = "gauge 1
project name=\"Captions\"
sequence s1 rate=24 size=1920x1080 start=01:00:00:00
  world frame=metric_y_up
    output
      overlay k1 kind=subtitle stage=post_grade start=176400000 dur=1411200000 text=\"So here we\\n\\n  are. \"
      overlay k2 kind=subtitle stage=post_grade start=2116800000 dur=1058400000 text=\"Fish & <chips>\"
      overlay k4 kind=subtitle stage=post_grade start=4233600000 dur=705600000 text=\"Off\" enabled=false
      overlay k3 kind=subtitle stage=post_grade start=705600000 dur=382200000 text=\"[music]\"
      overlay k5 kind=subtitle stage=post_grade start=5644800000 dur=705600000 text=\"  \"
";

    fn sequence() -> Sequence {
        let project = parse_document(DOCUMENT, Catalog::builtin())
            .unwrap_or_else(|errors| panic!("{errors:?}"))
            .project;
        project.sequences[0].clone()
    }

    #[test]
    fn vtt_escapes_markup_and_can_filter_overlay() {
        assert_eq!(
            to_vtt(&sequence(), None),
            "WEBVTT

00:00:00.250 --> 00:00:02.250
So here we
are.

00:00:01.000 --> 00:00:01.542
[music]

00:00:03.000 --> 00:00:04.500
Fish &amp; &lt;chips&gt;

"
        );
        let k3 = Id::new("k3").unwrap();
        assert_eq!(
            to_vtt(&sequence(), Some(&k3)),
            "WEBVTT\n\n00:00:01.000 --> 00:00:01.542\n[music]\n\n"
        );
        assert_eq!(to_srt(&sequence(), Some(&Id::new("missing").unwrap())), "");
    }
}
