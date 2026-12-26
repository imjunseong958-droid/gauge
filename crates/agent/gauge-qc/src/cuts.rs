//! How the cuts of a sequence's sound sit in the sound, and what the
//! sequence still plays once they are made: the pauses left between words
//! and the words said twice in a row.
//!
//! A cut is judged by the levels its media's index kept, a hundredth of a
//! second at a time, and by the words its transcripts heard. Where the two
//! disagree the levels are right: a transcript times a word to within a
//! tenth of a second or two and has no word for a breath or for what it
//! missed. Everything here is measured from what analysis already made, so
//! an edit can be checked by its numbers without anyone listening to it.

use gauge_lang::{is_a_sound_note, Clock, EdgeSound, Facts, Heard, Sound, Speech, Word};
use gauge_model::{Clip, Content, Id, Media, Project, Sequence, Time, Track, TrackKind};
use serde_json::{json, Value};
use std::collections::HashMap;

/// A pause is said from this length, as it plays, in seconds: long enough
/// to hear as a wait.
pub const KEPT_PAUSE_SECONDS: f64 = 0.75;
/// The shortest pause a report may be asked to list, in seconds: under it
/// a gap between two words is the rhythm of speech.
pub const LEAST_PAUSE_SECONDS: f64 = 0.3;
/// A phrase taken again is this many words or more, or two with at most a
/// word between its two sayings: less is how anybody speaks.
const RESTART_WORDS: usize = 3;
/// The second saying of a phrase taken again starts within this many words
/// and this many seconds of where the first ends, as it plays.
const RESTART_BETWEEN_WORDS: usize = 12;
const RESTART_WITHIN_SECONDS: f64 = 12.0;
/// How many words either side of a join are given as what it plays, and
/// how many of what it took out from each end of that.
const JOIN_WORDS: usize = 4;
const TOOK_WORDS: usize = 6;
/// The second saying of a word or phrase starts within this long of the
/// first, as it plays, in seconds.
const REPEAT_WITHIN_SECONDS: f64 = 3.0;
/// The longest phrase looked for twice in a row, in words.
const REPEAT_WORDS: usize = 8;
/// A word a join took is said again where one of this many words played
/// either side of the join says it, and a start is taken again within as
/// many.
const AGAIN_WORDS: usize = 6;
/// The most words a join is said to have taken with a restart: off the end
/// of the phrase it kept, and off the start of the take it goes on with.
/// More at an end is a passage taken out on purpose, as an aside is.
const MORE_OUT_WORDS: usize = 2;
const MORE_IN_WORDS: usize = 3;
/// A join goes on with a start taken again within this many words: at
/// once, or after the one word more a second saying may hold.
const GOES_ON_WORDS: usize = 2;

/// Which end of a clip a cut is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    Starts,
    Ends,
}

impl End {
    pub fn verb(self) -> &'static str {
        match self {
            Self::Starts => "starts",
            Self::Ends => "ends",
        }
    }
}

/// A cut into a media's sound: an end of a clip or Layer-P/E sound span that is not an end of
/// its media and that the next span does not play on from.
pub struct SoundCut<'a> {
    pub clip: &'a str,
    pub media: &'a Media,
    pub end: End,
    /// The position of its media the span starts at, or stops before.
    pub source: Time,
    /// The frame of the sequence the span plays beside the cut: its first,
    /// or its last.
    pub frame: Time,
    /// A transition plays across the cut, or the gain is down by
    /// [`FADED_GAIN_DB`] or more on its frame beside the cut, which fades
    /// what it goes through.
    pub faded: bool,
    /// It is the gain that fades it, under hearing: there is no word
    /// for anybody to hear cut, so nothing is left unchecked.
    pub silenced: bool,
    /// What of its media the clip plays past the cut under that transition,
    /// fading: from when to when, in seconds of the media.
    pub fade: Option<(f64, f64)>,
}

/// A clip's gain this low on its first or last frame fades its sound in or
/// out there, as a transition across the cut would: speech at -24 dB plays
/// under -60, which nobody hears as a cut.
pub const FADED_GAIN_DB: f64 = -36.0;

/// Whether `clip`'s gain at clip time `at` is down by [`FADED_GAIN_DB`] or more.
fn faded_by_gain(clip: &Clip, at: Time) -> bool {
    clip.props
        .get("gain")
        .and_then(|gain| gain.value_at(at).as_number())
        .is_some_and(|db| db <= FADED_GAIN_DB)
}

/// The tracks of `sequence` that sound.
fn sounding(sequence: &Sequence) -> impl Iterator<Item = &Track> {
    sequence
        .tracks
        .iter()
        .filter(|track| track.kind == TrackKind::Audio && track.enabled && !track.muted)
}

/// `clip`'s media and the range of it the clip plays, where it plays one
/// forward.
fn played<'a>(project: &'a Project, clip: &Clip) -> Option<(&'a Media, Time, Time)> {
    let Content::Media { media, speed, .. } = &clip.content else {
        return None;
    };
    if !clip.enabled || speed.is_reverse() {
        return None;
    }
    let (from, to) = clip.source_range()?;
    Some((project.media(media.as_str())?, from, to))
}

/// Unified playable forward audio span backed by either Layer-P `MediaSourceDecl` (optionally
/// windowed through Layer-E `ObserverCut`s) or a legacy audio track `Clip`.
#[derive(Clone, Copy)]
pub(crate) struct SoundSpan<'a> {
    pub(crate) id: &'a str,
    pub(crate) media: &'a Media,
    pub(crate) start: Time,
    pub(crate) end: Time,
    pub(crate) source_in: Time,
    pub(crate) source_out: Time,
    pub(crate) speed: f64,
    pub(crate) lane: usize,
    pub(crate) gain_db: Option<f64>,
    pub(crate) legacy: Option<(&'a Clip, &'a Track)>,
}

impl SoundSpan<'_> {
    pub(crate) fn played_at(&self, source: Time) -> Option<Time> {
        if let Some((clip, _)) = self.legacy {
            return clip.played_at(source);
        }
        if self.speed <= 0.0 || !self.speed.is_finite() {
            return None;
        }
        let delta = source.flicks() - self.source_in.flicks();
        let out = self
            .start
            .flicks()
            .saturating_add((delta as f64 / self.speed).round() as i64);
        Some(Time::from_flicks(out))
    }

    fn plays_on_to(&self, next: &Self) -> bool {
        self.lane == next.lane
            && self.end == next.start
            && self.media.id == next.media.id
            && self.source_out == next.source_in
            && (self.speed - next.speed).abs() < 1e-9
    }
}

/// Collect all playable forward sound spans in `sequence` across Layer-P/E and legacy tracks,
/// grouped by lane and sorted by start time within each lane.
pub(crate) fn sound_spans<'a>(project: &'a Project, sequence: &'a Sequence) -> Vec<SoundSpan<'a>> {
    let mut spans = Vec::new();
    if let Some(world) = &sequence.world
        && let Some(phys) = &world.physics
    {
        let out_cuts = world
            .output
            .as_ref()
            .map(|o| o.cuts.as_slice())
            .unwrap_or(&[]);
        for (src_idx, src) in phys.media_sources.iter().enumerate() {
            if !src.enabled {
                continue;
            }
            let Some(media) = project
                .media(&src.media_path)
                .or_else(|| project.media.iter().find(|m| m.path == src.media_path))
            else {
                continue;
            };
            let is_audio = matches!(
                src.kind,
                gauge_model::world::MediaSourceKind::AudioBed
                    | gauge_model::world::MediaSourceKind::AcousticTransducer
            ) || media.audio.is_some();
            if !is_audio {
                continue;
            }
            let src_speed = if src.rate_scale.is_finite() && src.rate_scale > 0.0 {
                src.rate_scale
            } else {
                1.0
            };
            let w_start = src.start_flicks;
            let src_in = src.source_in_flicks.max(0);
            let w_dur = src.duration_flicks.unwrap_or_else(|| {
                let rem = (media.duration.flicks() - src_in).max(0);
                (rem as f64 / src_speed).round() as i64
            });
            if w_dur <= 0 {
                continue;
            }
            let w_end = w_start.saturating_add(w_dur);
            if out_cuts.is_empty() {
                let src_out = src_in
                    .saturating_add((w_dur as f64 * src_speed).round() as i64)
                    .min(media.duration.flicks());
                if src_out > src_in {
                    spans.push(SoundSpan {
                        id: src.id.as_str(),
                        media,
                        start: Time::from_flicks(w_start),
                        end: Time::from_flicks(w_end),
                        source_in: Time::from_flicks(src_in),
                        source_out: Time::from_flicks(src_out),
                        speed: src_speed,
                        lane: src_idx,
                        gain_db: Some(src.gain_db),
                        legacy: None,
                    });
                }
            } else {
                for cut in out_cuts {
                    if !(cut.time_scale.is_finite() && cut.time_scale > 0.0)
                        || cut.duration_flicks <= 0
                    {
                        continue;
                    }
                    let cw_start = cut.world_start_flicks;
                    let cw_end = cut.out_to_world_flicks(cut.out_end_flicks());
                    let iw_start = w_start.max(cw_start);
                    let iw_end = w_end.min(cw_end);
                    if iw_end <= iw_start {
                        continue;
                    }
                    let out_s = cut.out_start_flicks.saturating_add(
                        ((iw_start - cw_start) as f64 / cut.time_scale).round() as i64,
                    );
                    let out_e = cut.out_start_flicks.saturating_add(
                        ((iw_end - cw_start) as f64 / cut.time_scale).round() as i64,
                    );
                    let s_in = src_in
                        .saturating_add(((iw_start - w_start) as f64 * src_speed).round() as i64);
                    let s_out = src_in
                        .saturating_add(((iw_end - w_start) as f64 * src_speed).round() as i64)
                        .min(media.duration.flicks());
                    if out_e > out_s && s_out > s_in {
                        spans.push(SoundSpan {
                            id: src.id.as_str(),
                            media,
                            start: Time::from_flicks(out_s),
                            end: Time::from_flicks(out_e),
                            source_in: Time::from_flicks(s_in),
                            source_out: Time::from_flicks(s_out),
                            speed: src_speed * cut.time_scale,
                            lane: (cut.layer.max(0) as usize) * 1024 + src_idx,
                            gain_db: Some(src.gain_db),
                            legacy: None,
                        });
                    }
                }
            }
        }
    }
    for (track_idx, track) in sounding(sequence).enumerate() {
        let lane = 1_000_000 + track_idx;
        for clip in &track.clips {
            let Some((media, source_in, source_out)) = played(project, clip) else {
                continue;
            };
            spans.push(SoundSpan {
                id: clip.id.as_str(),
                media,
                start: clip.start,
                end: clip.end(),
                source_in,
                source_out,
                speed: clip.speed().constant().map_or(1.0, |r| r.value()),
                lane,
                gain_db: None,
                legacy: Some((clip, track)),
            });
        }
    }
    spans.sort_by_key(|s| (s.lane, s.start));
    spans
}

/// Every cut into a media's sound across Layer-P/E spans and legacy tracks that sound,
/// in lane order and then in time.
pub fn sound_cuts<'a>(project: &'a Project, sequence: &'a Sequence) -> Vec<SoundCut<'a>> {
    let frame = sequence.rate.frame_duration();
    let spans = sound_spans(project, sequence);
    let mut cuts = Vec::new();
    for (index, span) in spans.iter().enumerate() {
        let before = index
            .checked_sub(1)
            .map(|i| &spans[i])
            .filter(|b| b.lane == span.lane);
        if span.source_in > Time::ZERO && !before.is_some_and(|b| b.plays_on_to(span)) {
            let (faded, silenced, fade) = match span.legacy {
                Some((clip, track)) => {
                    let t = track.transitions.iter().find(|t| t.to == clip.id);
                    let sil = faded_by_gain(clip, Time::ZERO);
                    let range = t
                        .map(|f| f.split_at_cut(sequence.rate).0)
                        .filter(|b| b.is_positive())
                        .and_then(|b| clip.source_at(clip.start - b))
                        .map(|from| (from.seconds(), span.source_in.seconds()));
                    (t.is_some() || sil, sil, range)
                }
                None => {
                    let sil = span.gain_db.is_some_and(|db| db <= FADED_GAIN_DB);
                    (sil, sil, None)
                }
            };
            cuts.push(SoundCut {
                clip: span.id,
                media: span.media,
                end: End::Starts,
                source: span.source_in,
                frame: span.start,
                faded,
                silenced,
                fade,
            });
        }
        let after = spans.get(index + 1).filter(|a| a.lane == span.lane);
        if span.source_out < span.media.duration && !after.is_some_and(|a| span.plays_on_to(a)) {
            let (faded, silenced, fade) = match span.legacy {
                Some((clip, track)) => {
                    let t = track.transitions.iter().find(|t| t.from == clip.id);
                    let sil = faded_by_gain(clip, clip.duration - frame);
                    let range = t
                        .map(|f| f.split_at_cut(sequence.rate).1)
                        .filter(|a| a.is_positive())
                        .and_then(|a| clip.source_at(clip.end() + a))
                        .map(|to| (span.source_out.seconds(), to.seconds()));
                    (t.is_some() || sil, sil, range)
                }
                None => {
                    let sil = span.gain_db.is_some_and(|db| db <= FADED_GAIN_DB);
                    (sil, sil, None)
                }
            };
            cuts.push(SoundCut {
                clip: span.id,
                media: span.media,
                end: End::Ends,
                source: span.source_out,
                frame: span.end - frame,
                faded,
                silenced,
                fade,
            });
        }
    }
    cuts
}

/// What analysis made of each media, looked up once.
pub(crate) struct Known<'a> {
    facts: &'a dyn Facts,
    speech: HashMap<Id, Speech>,
    sound: HashMap<Id, Option<Sound>>,
}

impl<'a> Known<'a> {
    pub(crate) fn new(facts: &'a dyn Facts) -> Self {
        Self {
            facts,
            speech: HashMap::new(),
            sound: HashMap::new(),
        }
    }

    /// Look up every media the sound of `sequence` plays.
    pub(crate) fn hear(&mut self, project: &Project, sequence: &Sequence) {
        for span in sound_spans(project, sequence) {
            self.speech(span.media);
            self.sound(span.media);
        }
    }

    pub(crate) fn speech(&mut self, media: &Media) -> &Speech {
        self.speech
            .entry(media.id.clone())
            .or_insert_with(|| self.facts.speech(media))
    }

    pub(crate) fn sound(&mut self, media: &Media) -> Option<&Sound> {
        self.sound
            .entry(media.id.clone())
            .or_insert_with(|| self.facts.sound(media))
            .as_ref()
    }
}

/// What a cut goes through.
pub(crate) struct Judged {
    /// The word its transcript has there, from when to when in seconds of
    /// the media, unless the sound says the cut is in a pause, or between
    /// two words said in one breath.
    pub word: Option<Word>,
    /// The sound either side of it, where its media's index measured it and
    /// no transition fades it.
    pub edge: Option<EdgeSound>,
    /// How long it has been quiet on the side the clip plays, in seconds.
    pub air: Option<f64>,
    /// Whether a transcript covers it.
    pub transcribed: bool,
    /// What a transition across it plays past it, where the cut is in quiet
    /// and that is sound at the level of speech: a word the cut left out,
    /// heard fading.
    pub fade: Option<Fade>,
}

/// The sound a transition plays past a cut that is itself in quiet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Fade {
    /// How long the clip plays past the cut, fading, in seconds of its media.
    pub seconds: f64,
    /// The loudest of it, in dBFS.
    pub level: f64,
}

impl Judged {
    /// Whether the cut goes through sound an ear follows that no word of a
    /// transcript accounts for.
    pub(crate) fn in_sound(&self) -> bool {
        self.word.is_none() && self.edge.is_some_and(|edge| edge.heard == Heard::Sound)
    }

    /// Whether nothing looked at the cut: no transcript covers it and its
    /// sound was not measured.
    pub(crate) fn unchecked(&self) -> bool {
        !self.transcribed && self.edge.is_none()
    }
}

pub(crate) fn judge(cut: &SoundCut<'_>, known: &mut Known<'_>) -> Judged {
    let at = cut.source.seconds();
    let measured = known
        .sound(cut.media)
        .and_then(|sound| Some((sound, sound.edge(at)?)));
    // A transition fades what its cut goes through, so the cut is not
    // judged. What it plays past a cut that is in quiet is another thing:
    // sound a hard cut there would not have played.
    let fade = match (cut.fade, measured) {
        (Some((from, to)), Some((sound, edge))) if edge.heard == Heard::Quiet => sound
            .loudest(from, to)
            .filter(|_| sound.heard(from, to) == Some(Heard::Sound))
            .map(|level| Fade {
                seconds: to - from,
                level,
            }),
        _ => None,
    };
    let edge = measured.filter(|_| !cut.faded);
    let (air, in_pause, parts) = match edge {
        Some((sound, _)) => (
            Some(sound.air(at, cut.end == End::Ends)),
            sound.in_pause(at),
            sound.parts(at),
        ),
        None => (None, false, None),
    };
    let edge = edge.map(|(_, edge)| edge);
    let speech = known.speech(cut.media);
    let transcribed = speech.reaches(at);
    // A transcript's times are loose, and the sound is not. A cut in a
    // pause takes nothing off the word a transcript stretches over it. One
    // in the shorter gap two words said in one breath part for takes
    // nothing off either, unless a word's times go right through the gap,
    // which is then a consonant held inside it: what `snap=pause` goes by.
    let word = match (in_pause, parts) {
        (true, _) => None,
        (false, Some((from, to))) => speech.through(from, to),
        (false, None) => speech.through(at, at),
    }
    .filter(|_| transcribed)
    .cloned();
    Judged {
        word,
        edge,
        air,
        transcribed,
        fade,
    }
}

/// A word as the sequence plays it.
pub(crate) struct Played<'a> {
    pub clip: &'a str,
    pub span_key: (usize, Time),
    pub media: &'a Media,
    pub text: &'a str,
    /// From when to when on the sequence.
    pub start: Time,
    pub end: Time,
    /// From when to when in its media, in seconds.
    pub source: (f64, f64),
}

/// The words the sound of `sequence` plays, in the order it plays them, by
/// the transcripts `known` has [heard](Known::hear). A word plays where its
/// middle does, as a caption goes by. Of two heard at once, on two lanes,
/// the first to start is kept.
pub(crate) fn played_words<'a>(
    project: &'a Project,
    sequence: &'a Sequence,
    known: &'a Known<'_>,
) -> Vec<Played<'a>> {
    // Each media's words once, however many spans play it.
    let heard: HashMap<&Id, Vec<&Word>> = known
        .speech
        .iter()
        .map(|(media, speech)| (media, speech.heard()))
        .collect();
    let mut words = Vec::new();
    for span in sound_spans(project, sequence) {
        let Some(heard) = heard.get(&span.media.id) else {
            continue;
        };
        let (from, to) = (span.source_in.seconds(), span.source_out.seconds());
        for word in heard {
            let middle = (word.start + word.end) / 2.0;
            if middle < from || middle >= to || plain(&word.text).is_empty() {
                continue;
            }
            let on_sequence = |seconds: f64| {
                Time::from_seconds(seconds.clamp(from, to)).and_then(|at| span.played_at(at))
            };
            if let (Some(start), Some(end)) = (on_sequence(word.start), on_sequence(word.end)) {
                words.push(Played {
                    clip: span.id,
                    span_key: (span.lane, span.start),
                    media: span.media,
                    text: word.text.trim(),
                    start,
                    end,
                    source: (word.start, word.end),
                });
            }
        }
    }
    words.sort_by_key(|word| word.start);
    let mut kept: Vec<Played<'a>> = Vec::new();
    for word in words {
        let middle = (word.start.seconds() + word.end.seconds()) / 2.0;
        if kept.last().is_none_or(|last| middle >= last.end.seconds()) {
            kept.push(word);
        }
    }
    kept
}

/// `text` as matching reads it: letters and digits, lowercase.
fn plain(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

/// Whether `said`, a word as [`plain`] leaves it, is the sound of somebody
/// hesitating, however long it is drawn out: "uh", "um", "er", "ah", "eh",
/// "hmm", "mm-hmm". No sentence needs one.
fn hesitation(said: &str) -> bool {
    let mut sounds = String::new();
    for c in said.chars() {
        if !sounds.ends_with(c) {
            sounds.push(c);
        }
    }
    matches!(
        sounds.as_str(),
        "uh" | "uhm" | "um" | "er" | "erm" | "ah" | "eh" | "hm" | "mh" | "mhm"
    ) || (sounds == "m" && said.len() > 1)
}

/// `text` as matching reads it, where it is a word a sentence may need:
/// not a transcriber's note of a sound, such as `[MUSIC]`, and not a
/// [`hesitation`].
fn needed(text: &str) -> Option<String> {
    Some(plain(text)).filter(|said| !said.is_empty() && !is_a_sound_note(text) && !hesitation(said))
}

/// Whether `text` ends a sentence: "…it. It…" ends one and starts the next.
fn ends_sentence(text: &str) -> bool {
    text.trim_end_matches(['"', '\'', '”', '’', ')', ']'])
        .ends_with(['.', '?', '!'])
}

/// A pause the sequence plays between two words.
pub(crate) struct KeptPause<'a> {
    pub after: &'a Played<'a>,
    pub before: &'a Played<'a>,
    /// How long it is quiet for, as it plays, in seconds.
    pub seconds: f64,
}

impl KeptPause<'_> {
    /// Whether a cut sits in the pause: it is what the cut left of two.
    pub(crate) fn at_cut(&self) -> bool {
        self.after.span_key != self.before.span_key
    }
}

/// A word or phrase the sequence plays twice in a row.
pub(crate) struct Repeat<'a> {
    /// Both sayings, in the order they play.
    pub words: &'a [Played<'a>],
}

impl Repeat<'_> {
    /// Whether a cut sits between the first word of the first saying and
    /// the last of the second: the cut may have made the repeat.
    pub(crate) fn at_cut(&self) -> bool {
        self.words
            .iter()
            .any(|word| word.span_key != self.words[0].span_key)
    }

    pub(crate) fn text(&self) -> String {
        let said: Vec<&str> = self.words.iter().map(|word| word.text).collect();
        said.join(" ")
    }
}

/// How long the stretch of a media from `from` to `to` seconds is quiet
/// for, by its sound where that was measured and tells, and else all of it.
fn quiet_seconds(sound: Option<&Sound>, from: f64, to: f64) -> f64 {
    sound
        .filter(|sound| sound.tells())
        .and_then(|sound| sound.quiet_seconds(from, to))
        .unwrap_or((to - from).max(0.0))
}

/// The pauses of `least` seconds or more that `words` play between them,
/// longest first: within one span, or across the cut between two spans that
/// play one after the other on one lane.
pub(crate) fn kept_pauses<'a>(
    project: &Project,
    sequence: &Sequence,
    words: &'a [Played<'a>],
    known: &Known<'_>,
    least: f64,
) -> Vec<KeptPause<'a>> {
    let spans = sound_spans(project, sequence);
    let following_pair = |a_key: (usize, Time), b_key: (usize, Time)| {
        spans.windows(2).find_map(|pair| {
            ((pair[0].lane, pair[0].start) == a_key
                && (pair[1].lane, pair[1].start) == b_key
                && pair[0].lane == pair[1].lane
                && pair[0].end == pair[1].start)
                .then_some((pair[0].source_out, pair[1].source_in))
        })
    };
    let sound_of = |media: &Media| known.sound.get(&media.id).and_then(Option::as_ref);
    let mut pauses = Vec::new();
    for pair in words.windows(2) {
        let (after, before) = (&pair[0], &pair[1]);
        let plays = (before.start - after.end).seconds();
        if plays < least {
            continue;
        }
        // What the sequence plays between the two, as stretches of media.
        let stretches = if after.span_key == before.span_key {
            vec![(after.media, after.source.1, before.source.0)]
        } else if let Some((out, into)) = following_pair(after.span_key, before.span_key) {
            vec![
                (after.media, after.source.1, out.seconds()),
                (before.media, into.seconds(), before.source.0),
            ]
        } else {
            // Something else plays between them, or nothing: not a pause
            // in what is said.
            continue;
        };
        let (mut quiet, mut whole) = (0.0, 0.0);
        for (media, from, to) in stretches {
            quiet += quiet_seconds(sound_of(media), from, to);
            whole += (to - from).max(0.0);
        }
        // As it plays: a clip at another speed plays its pauses shorter or
        // longer.
        let seconds = if whole > 0.0 {
            quiet / whole * plays
        } else {
            0.0
        };
        if seconds >= least {
            pauses.push(KeptPause {
                after,
                before,
                seconds,
            });
        }
    }
    pauses.sort_by(|a, b| b.seconds.total_cmp(&a.seconds));
    pauses
}

/// The words and phrases `words` play twice in a row, in the order they
/// play: the longest at each place, the second saying starting within
/// [`REPEAT_WITHIN_SECONDS`] of the first.
pub(crate) fn repeats<'a>(words: &'a [Played<'a>]) -> Vec<Repeat<'a>> {
    let said: Vec<String> = words.iter().map(|word| plain(word.text)).collect();
    let mut repeats = Vec::new();
    let mut at = 0;
    while at < words.len() {
        let found = (1..=REPEAT_WORDS).rev().find(|&count| {
            at + 2 * count <= words.len()
                && said[at..at + count] == said[at + count..at + 2 * count]
                && (words[at + count].start - words[at + count - 1].end).seconds()
                    < REPEAT_WITHIN_SECONDS
                && !(count == 1 && ends_sentence(words[at].text))
        });
        match found {
            Some(count) => {
                repeats.push(Repeat {
                    words: &words[at..at + 2 * count],
                });
                at += count;
            }
            None => at += 1,
        }
    }
    repeats
}

/// A phrase the sequence plays and plays again a moment later: a start
/// taken again, or a take left beside the one that replaced it. What is
/// said between the two, or a word more or less in the second, keeps it
/// from being a [`Repeat`]. It may be meant, as a list or an emphasis is:
/// which takes the sentence to tell, so this says only where.
pub(crate) struct Restart<'a> {
    pub first: &'a [Played<'a>],
    /// What is said between the two sayings.
    pub between: &'a [Played<'a>],
    pub second: &'a [Played<'a>],
}

impl Restart<'_> {
    /// Whether a cut sits between the first word of the first saying and
    /// the last of the second: the cut may have left both takes in.
    pub(crate) fn at_cut(&self) -> bool {
        self.between
            .iter()
            .chain(self.second)
            .any(|word| word.span_key != self.first[0].span_key)
    }
}

fn text_of(words: &[Played<'_>]) -> String {
    let said: Vec<&str> = words.iter().map(|word| word.text).collect();
    said.join(" ")
}

/// How far the words from `first` and from `second` say the same, as how
/// many of each: word for word, or with one word more or less in either
/// where they say the same again after it. The first saying stops short of
/// the second.
fn same_run(said: &[String], first: usize, second: usize) -> (usize, usize) {
    let same = |a: usize, b: usize| {
        a < second && b < said.len() && !said[a].is_empty() && said[a] == said[b]
    };
    let mut exact = 0;
    while same(first + exact, second + exact) {
        exact += 1;
    }
    let mut run = (exact, exact);
    if exact == 0 {
        return run;
    }
    for (skip_first, skip_second) in [(1, 0), (0, 1)] {
        let (mut a, mut b) = (first + exact + skip_first, second + exact + skip_second);
        let mut more = 0;
        while same(a, b) {
            (a, b, more) = (a + 1, b + 1, more + 1);
        }
        if more > 0 && a - first > run.0 {
            run = (a - first, b - second);
        }
    }
    run
}

/// The phrases `words` play and then take again, in the order they play:
/// [`RESTART_WORDS`] words or more of at least two different ones, said
/// again within [`RESTART_BETWEEN_WORDS`] words and
/// [`RESTART_WITHIN_SECONDS`], or two words said again with at most one
/// between. What [`repeats`] finds, a phrase said twice in a row at once,
/// is left to it.
pub(crate) fn restarts<'a>(words: &'a [Played<'a>]) -> Vec<Restart<'a>> {
    let said: Vec<String> = words.iter().map(|word| plain(word.text)).collect();
    let mut found = Vec::new();
    // Where a second saying starts: it is the second of one phrase only.
    let mut again = std::collections::HashSet::new();
    let mut at = 0;
    while at < words.len() {
        let mut best: Option<(usize, usize, usize)> = None;
        // How long a phrase said twice at once from here is: its words are
        // a repeat's, and no start of anything taken again.
        let mut repeated = 0;
        let reach = (at + 2 * RESTART_BETWEEN_WORDS + 2).min(words.len());
        for second in at + 1..reach {
            if again.contains(&second) {
                continue;
            }
            let (length, length_again) = same_run(&said, at, second);
            if length == 0 {
                continue;
            }
            let between = second - (at + length);
            let different = said[at..at + length]
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len();
            let waits = (words[second].start - words[at + length - 1].end).seconds();
            let phrase = (length.min(length_again) >= RESTART_WORDS && different >= 2)
                || (length == 2 && length_again == 2 && different == 2 && between <= 1);
            // Said twice in a row at once is a repeat.
            let repeat = between == 0
                && length == length_again
                && length <= REPEAT_WORDS
                && waits < REPEAT_WITHIN_SECONDS;
            if repeat {
                repeated = repeated.max(length);
            }
            if phrase
                && !repeat
                && between <= RESTART_BETWEEN_WORDS
                && waits <= RESTART_WITHIN_SECONDS
                && best.is_none_or(|(most, ..)| length > most)
            {
                best = Some((length, second, length_again));
            }
        }
        match best {
            Some((length, second, length_again)) => {
                again.insert(second);
                found.push(Restart {
                    first: &words[at..at + length],
                    between: &words[at + length..second],
                    second: &words[second..second + length_again],
                });
                at += length;
            }
            None => at += repeated.max(1),
        }
    }
    found
}

/// Where the sound of a sequence goes from one stretch of footage to
/// another: two spans that play one after the other on a lane, the second
/// not playing on from where the first stops.
pub(crate) struct Join<'a> {
    pub from: &'a str,
    pub to: &'a str,
    pub at: Time,
    /// The last words the sequence plays before it, and the first after.
    pub before: &'a [Played<'a>],
    pub after: &'a [Played<'a>],
    /// What the join left out, where both spans play one media and the
    /// second starts later in it: the words a transcript has there, and how
    /// long it is, in seconds.
    pub took: Option<(Vec<String>, f64)>,
    /// How far back in its media the second span starts from where the
    /// first stopped, in seconds, where it does: what plays twice.
    pub replays: Option<f64>,
    /// The words it took with a restart it took out.
    pub more: TookMore,
}

/// The words a join took with the restart it took out, which nothing beside
/// the join says again: a cut that takes "beautiful. The detail, the, the"
/// out of "absolutely beautiful. The detail, the, the detail, the spatial
/// awareness" takes the start that was taken again and "beautiful." with
/// it, and plays "absolutely ‖ detail, the spatial awareness". Every word
/// it plays is whole and both its edges may be in quiet. The sentence may
/// do without the word, as it does without a correction: which takes
/// reading it, so this says only where.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct TookMore {
    /// Off the end of the phrase kept before the join.
    pub out: Option<String>,
    /// Off the start of the take the join goes on with.
    pub into: Option<String>,
}

impl TookMore {
    pub(crate) fn any(&self) -> bool {
        self.out.is_some() || self.into.is_some()
    }
}

/// What a join took with a restart, by the words alone: `took` is what it
/// left out, in the order it was said, and `before` and `after` what the
/// sequence plays up to it and from it on.
fn took_more(before: &[Played<'_>], took: &[String], after: &[Played<'_>]) -> TookMore {
    let taken: Vec<(&str, String)> = took
        .iter()
        .filter_map(|text| Some((text.as_str(), needed(text)?)))
        .collect();
    let said: Vec<&String> = taken.iter().map(|(_, said)| said).collect();
    // The nearest of what plays either side, in the order it plays.
    let mut before: Vec<(&str, String)> = before
        .iter()
        .rev()
        .filter_map(|word| Some((word.text, needed(word.text)?)))
        .take(AGAIN_WORDS)
        .collect();
    before.reverse();
    let after: Vec<String> = after
        .iter()
        .filter_map(|word| needed(word.text))
        .take(AGAIN_WORDS)
        .collect();
    let again = |word: &String| before.iter().any(|(_, said)| said == word) || after.contains(word);
    let text = |words: &[(&str, String)]| {
        let texts: Vec<&str> = words.iter().map(|(text, _)| *text).collect();
        texts.join(" ")
    };

    // Off the start of the take the join goes on with: the last words taken.
    let last = said.iter().rev().take_while(|word| !again(word)).count();
    if last == said.len() {
        // Nothing the join took is said beside it: no restart, and nothing
        // was taken with one.
        return TookMore::default();
    }
    let starts = said.len() - last;
    let into = ((1..=MORE_IN_WORDS).contains(&last)
        && said[starts.saturating_sub(AGAIN_WORDS)..starts].contains(&said[starts]))
    .then(|| text(&taken[starts..]));

    // Off the end of the phrase kept: the first words taken. One said again
    // in the few taken after it is the restart's own.
    let next = |at: usize| &said[at..(at + AGAIN_WORDS).min(said.len())];
    let first = (0..said.len())
        .take_while(|&at| !again(said[at]) && !next(at + 1).contains(&said[at]))
        .count();
    let restarts = next(first).iter().enumerate().any(|(at, word)| {
        next(first)[at + 1..].contains(word)
            || after.iter().take(GOES_ON_WORDS).any(|on| on == *word)
    });
    let cut_short = before.last().is_some_and(|(text, _)| !ends_sentence(text));
    let out = ((1..=MORE_OUT_WORDS).contains(&first) && restarts && cut_short)
        .then(|| text(&taken[..first]));
    TookMore { out, into }
}

impl Join<'_> {
    /// What the join plays, the cut marked: "we went to ‖ the store."
    pub(crate) fn plays(&self) -> String {
        format!("{} ‖ {}", text_of(self.before), text_of(self.after))
    }

    /// What it took out, the middle of a long stretch left out.
    pub(crate) fn took_text(&self) -> Option<String> {
        let (words, _) = self.took.as_ref()?;
        Some(if words.len() > 2 * TOOK_WORDS {
            format!(
                "{} … {}",
                words[..TOOK_WORDS].join(" "),
                words[words.len() - TOOK_WORDS..].join(" ")
            )
        } else {
            words.join(" ")
        })
    }
}

/// The joins of `sequence`'s sound, in the order they play, with the
/// `words` it plays either side of each, what each left out, and what of
/// that it took with a restart.
pub(crate) fn joins<'a>(
    project: &'a Project,
    sequence: &'a Sequence,
    words: &'a [Played<'a>],
    known: &Known<'_>,
) -> Vec<Join<'a>> {
    let spans = sound_spans(project, sequence);
    let mut joins = Vec::new();
    for pair in spans.windows(2) {
        let (from, to) = (&pair[0], &pair[1]);
        if from.lane != to.lane || from.end != to.start || from.plays_on_to(to) {
            continue;
        }
        let from_key = (from.lane, from.start);
        let to_key = (to.lane, to.start);
        let first = words.partition_point(|word| word.start < to.start);
        let before = &words[..first];
        let before = &before[before
            .iter()
            .rposition(|word| word.span_key != from_key)
            .map_or(0, |at| at + 1)..];
        let after = &words[first..];
        let after = &after[..after
            .iter()
            .position(|word| word.span_key != to_key)
            .unwrap_or(after.len())];
        let one_take = from.media.id == to.media.id && (from.speed - to.speed).abs() < 1e-9;
        let (out, into) = (from.source_out.seconds(), to.source_in.seconds());
        let took = (one_take && into > out).then(|| {
            let said = known
                .speech
                .get(&from.media.id)
                .map_or_else(Vec::new, |speech| {
                    speech
                        .heard()
                        .into_iter()
                        .filter(|word| {
                            let middle = (word.start + word.end) / 2.0;
                            out <= middle && middle < into && !plain(&word.text).is_empty()
                        })
                        .map(|word| word.text.trim().to_owned())
                        .collect()
                });
            (said, into - out)
        });
        let more = took.as_ref().map_or_else(TookMore::default, |(took, _)| {
            took_more(&words[..first], took, &words[first..])
        });
        joins.push(Join {
            from: from.id,
            to: to.id,
            at: to.start,
            before: &before[before.len().saturating_sub(JOIN_WORDS)..],
            after: &after[..after.len().min(JOIN_WORDS)],
            took,
            replays: (one_take && into < out).then_some(out - into),
            more,
        });
    }
    joins.sort_by_key(|join| join.at);
    joins
}

/// A cut that is quiet but nearer than this to the sound its clip plays,
/// in seconds, takes the end of a word's decay or the breath before one.
const TIGHT_SECONDS: f64 = 0.05;
/// How many cuts, pauses, and repeats a report lists at most.
const LISTED_CUTS: usize = 40;
const LISTED_LEFTOVERS: usize = 8;

fn rounded(value: f64, places: i32) -> f64 {
    let scale = 10f64.powi(places);
    (value * scale).round() / scale + 0.0
}

/// What a report is asked for of its sequence.
pub struct Asked {
    /// A pause is listed from this length, as it plays, in seconds.
    pub pauses: f64,
    /// From when to when on the sequence, where less than all of it is
    /// asked for: what lies outside is neither counted nor listed.
    pub range: Option<(Time, Time)>,
}

impl Default for Asked {
    fn default() -> Self {
        Self {
            pauses: KEPT_PAUSE_SECONDS,
            range: None,
        }
    }
}

/// How the cuts of `sequence`'s sound sit in the sound, and what it still
/// plays between and of its words, for `look` with `cuts`: counts of every
/// cut, each cut that is not clean with what was measured of it, the pauses
/// and the words said twice that it still plays, and what each join plays,
/// left out, and took with a restart.
pub fn report(project: &Project, sequence: &Sequence, facts: &dyn Facts, asked: &Asked) -> Value {
    let clock = Clock::of_sequence(sequence);
    let within = |at: Time| asked.range.is_none_or(|(from, to)| from <= at && at < to);
    let mut known = Known::new(facts);
    known.hear(project, sequence);
    let cuts: Vec<SoundCut<'_>> = sound_cuts(project, sequence)
        .into_iter()
        .filter(|cut| within(cut.frame))
        .collect();
    let (mut quiet, mut low, mut sound, mut in_words, mut faded, mut unmeasured, mut tight) =
        (0, 0, 0, 0, 0, 0, 0);
    let mut airs = Vec::new();
    let mut listed = Vec::new();
    let (mut unclean, mut fades) = (0, 0);
    for cut in &cuts {
        let judged = judge(cut, &mut known);
        let heard = judged.edge.map(|edge| edge.heard);
        match heard {
            Some(Heard::Quiet) => quiet += 1,
            Some(Heard::Low) => low += 1,
            Some(Heard::Sound) => sound += 1,
            None if cut.faded => faded += 1,
            None => unmeasured += 1,
        }
        in_words += usize::from(judged.word.is_some());
        let is_tight =
            heard == Some(Heard::Quiet) && judged.air.is_some_and(|air| air < TIGHT_SECONDS);
        tight += usize::from(is_tight);
        if let (Some(Heard::Quiet), Some(air)) = (heard, judged.air) {
            airs.push(air);
        }
        fades += usize::from(judged.fade.is_some());
        let clean = judged.word.is_none()
            && heard.is_none_or(|heard| heard == Heard::Quiet)
            && !is_tight
            && judged.fade.is_none();
        unclean += usize::from(!clean);
        if clean || listed.len() == LISTED_CUTS {
            continue;
        }
        let mut entry = json!({
            "clip": cut.clip,
            "end": cut.end.verb(),
            "at": clock.print_position(cut.frame),
            "media": cut.media.id.as_str(),
            "source": Clock::of_media(cut.media).print_position(cut.media.rate.round(cut.source)),
        });
        if let Some(edge) = judged.edge {
            entry["heard"] = json!(match edge.heard {
                Heard::Quiet => "quiet",
                Heard::Low => "low",
                Heard::Sound => "sound",
            });
            entry["before"] = json!(rounded(edge.before, 1));
            entry["after"] = json!(rounded(edge.after, 1));
        }
        if let Some(air) = judged.air.filter(|_| heard == Some(Heard::Quiet)) {
            entry["air"] = json!(rounded(air, 2));
        }
        if let Some(word) = &judged.word {
            entry["word"] = json!(word.text.trim());
        }
        if let Some(fade) = &judged.fade {
            entry["fade"] = json!({
                "seconds": rounded(fade.seconds, 2),
                "level": rounded(fade.level, 1),
            });
        }
        listed.push(entry);
    }
    airs.sort_by(f64::total_cmp);
    let mut summary = json!({
        "cuts": cuts.len(),
        "quiet": quiet,
        "low": low,
        "sound": sound,
        "inWords": in_words,
        "tight": tight,
        "faded": faded,
        "fadesInSound": fades,
        "notMeasured": unmeasured,
    });
    if let (Some(least), Some(median)) = (airs.first(), airs.get(airs.len() / 2)) {
        summary["air"] = json!({"least": rounded(*least, 2), "median": rounded(*median, 2)});
    }

    let mut media: Vec<Value> = known
        .sound
        .iter()
        .map(|(id, sound)| match sound {
            Some(sound) if sound.tells() => json!({
                "media": id.as_str(),
                "speech": rounded(sound.speech(), 1),
                "quietBelow": rounded(sound.quiet_below(), 1),
            }),
            Some(_) => json!({"media": id.as_str(), "judged": false,
                "why": "its sound holds one level, so its levels do not tell a word from a pause"}),
            None => json!({"media": id.as_str(), "judged": false,
                "why": "it is not indexed yet; look at it with media first"}),
        })
        .collect();
    media.sort_by(|a, b| a["media"].as_str().cmp(&b["media"].as_str()));

    let words = played_words(project, sequence, &known);
    let mut pauses = kept_pauses(project, sequence, &words, &known, asked.pauses);
    pauses.retain(|pause| within(pause.after.end));
    let mut repeats = repeats(&words);
    repeats.retain(|repeat| within(repeat.words[0].start));
    let mut restarts = restarts(&words);
    restarts.retain(|restart| within(restart.first[0].start));
    let mut joins = joins(project, sequence, &words, &known);
    joins.retain(|join| within(join.at));
    summary["tookMore"] = json!(joins.iter().filter(|join| join.more.any()).count());
    let at = |time: Time| clock.print_position(sequence.rate.round(time));
    let pause = |pause: &KeptPause<'_>| {
        let mut entry = json!({
            "at": at(pause.after.end),
            "seconds": rounded(pause.seconds, 2),
            "after": pause.after.text,
            "before": pause.before.text,
            "clip": pause.after.clip,
        });
        if pause.at_cut() {
            entry["cutTo"] = json!(pause.before.clip);
        }
        entry
    };
    let repeat = |repeat: &Repeat<'_>| {
        let first = &repeat.words[0];
        let mut entry = json!({
            "at": at(first.start),
            "said": repeat.text(),
            "clip": first.clip,
        });
        if repeat.at_cut() {
            let last = &repeat.words[repeat.words.len() - 1];
            entry["cutTo"] = json!(last.clip);
        }
        entry
    };
    let restart = |restart: &Restart<'_>| {
        let (first, second) = (&restart.first[0], &restart.second[0]);
        let mut entry = json!({
            "at": at(first.start),
            "said": text_of(restart.first),
            "again": text_of(restart.second),
            "againAt": at(second.start),
            "clip": first.clip,
        });
        if !restart.between.is_empty() {
            entry["between"] = json!(text_of(restart.between));
        }
        if restart.at_cut() {
            let last = &restart.second[restart.second.len() - 1];
            entry["cutTo"] = json!(last.clip);
        }
        entry
    };
    let join = |join: &Join<'_>| {
        let mut entry = json!({
            "at": at(join.at),
            "from": join.from,
            "to": join.to,
        });
        if !join.before.is_empty() || !join.after.is_empty() {
            entry["plays"] = json!(join.plays());
        }
        if let (Some(took), Some((_, seconds))) = (join.took_text(), &join.took) {
            entry["took"] = json!(took);
            entry["tookSeconds"] = json!(rounded(*seconds, 2));
        }
        if let Some(seconds) = join.replays {
            entry["replays"] = json!(rounded(seconds, 2));
        }
        if let Some(out) = &join.more.out {
            entry["tookMore"]["out"] = json!(out);
        }
        if let Some(into) = &join.more.into {
            entry["tookMore"]["in"] = json!(into);
        }
        entry
    };
    let mut report = json!({
        "summary": summary,
        "cuts": listed,
        "media": media,
    });
    // What a list leaves out is said, with how to read on.
    if unclean > LISTED_CUTS {
        report["cutsNotListed"] = json!(unclean - LISTED_CUTS);
    }
    if let Some((from, to)) = asked.range {
        report["from"] = json!(clock.print_position(from));
        report["to"] = json!(clock.print_position(to));
    }
    report["joins"] = json!({
        "count": joins.len(),
        "first": joins.iter().take(LISTED_CUTS).map(join).collect::<Vec<_>>(),
    });
    if words.is_empty() {
        report["words"] = json!(
            "no transcript covers what the sequence plays, so its pauses and repeated words are \
             not looked for: look at its media with transcript first"
        );
    } else {
        report["pauses"] = json!({
            "from": asked.pauses,
            "count": pauses.len(),
            "seconds": rounded(pauses.iter().map(|pause| pause.seconds).sum(), 1),
            "longest": pauses.iter().take(LISTED_LEFTOVERS).map(pause).collect::<Vec<_>>(),
        });
        report["repeats"] = json!({
            "count": repeats.len(),
            "atCuts": repeats.iter().filter(|repeat| repeat.at_cut()).count(),
            "first": repeats.iter().take(LISTED_LEFTOVERS).map(repeat).collect::<Vec<_>>(),
        });
        report["restarts"] = json!({
            "count": restarts.len(),
            "atCuts": restarts.iter().filter(|restart| restart.at_cut()).count(),
            "first": restarts.iter().take(LISTED_LEFTOVERS).map(restart).collect::<Vec<_>>(),
        });
    }
    report
}
