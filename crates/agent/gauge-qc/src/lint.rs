//! What an editor would catch in a cut that validation does not: black
//! frames, flash frames, sound cut inside a word or through a sound,
//! pauses and repeated words the cut still plays, a word it took with a
//! restart (see `cuts`), and text and captions a viewer cannot read, or
//! that no installed font can draw (see `text_lint`).

use crate::cuts::{self, Known};
use crate::qc::{Finding, Severity};
use crate::text_lint;
use gauge_lang::{Clock, Facts};
use gauge_model::{Catalog, Id, Project, Sequence, Time};

/// A Layer-E cut or Layer-P media span shorter than this many frames is a flash frame.
const FLASH_FRAMES: i64 = 3;

/// Findings for every sequence of `project`, whose media paths are
/// resolved. `facts` knows what transcripts and indexes already made of its
/// media heard and found; nothing is analysed for a check.
pub(crate) fn findings(project: &Project, _catalog: &Catalog, facts: &dyn Facts) -> Vec<Finding> {
    let mut findings = Vec::new();
    for sequence in &project.sequences {
        picture(sequence, &mut findings);
        flash_frames(sequence, &mut findings);
        let mut known = Known::new(facts);
        cuts_in_sound(project, sequence, &mut known, &mut findings);
        leftovers(project, sequence, &mut known, &mut findings);
        speech_unheard(project, sequence, facts, &mut findings);
        text_lint::text(sequence, &mut findings);
        text_lint::undrawable(sequence, &mut findings);
        text_lint::captions(sequence, &mut findings);
        does_nothing(sequence, &mut findings);
    }
    findings
}

/// Numbers and choices set where nothing reads them, which validation has no reason to refuse and
/// which show nothing in a frame.
fn does_nothing(sequence: &Sequence, findings: &mut Vec<Finding>) {
    crate::qc::world_does_nothing(sequence, NO_EFFECT, findings);
}

/// What [`does_nothing`] calls what it finds.
const NO_EFFECT: &str = "no_effect";

/// Summary row finding codes retained for stable QC report grouping.
pub(crate) const TRANSITION_OTHER_SHOT: &str = "transition.other_shot";
pub(crate) const PICTURE_FLASH: &str = "picture.flash";
pub(crate) const SYNC_SLIPPED: &str = "sync.slipped";

fn finding(code: &str, entity: &str, message: String) -> Finding {
    Finding::warning(code, entity, message)
}

/// Black stretches with no Layer-P/E picture.
fn picture(sequence: &Sequence, findings: &mut Vec<Finding>) {
    let duration = sequence.duration();
    let world_pictured = crate::qc::world_pictured_spans(sequence, duration);
    if duration <= Time::ZERO || world_pictured.is_empty() {
        return;
    }
    let clock = Clock::of_sequence(sequence);
    let pictured = union(world_pictured.into_iter());
    for (from, to) in complement(&pictured, duration) {
        findings.push(
            finding(
                "picture.black",
                sequence.id.as_str(),
                format!(
                    "nothing is on screen in `{}` from {} to {}",
                    sequence.id,
                    clock.print_position(from),
                    clock.print_position(to)
                ),
            )
            .during(sequence, from, to),
        );
    }
}

fn flash_frames(sequence: &Sequence, findings: &mut Vec<Finding>) {
    let rate = sequence.rate;
    for (id, label, start, dur) in crate::qc::world_flash_spans(sequence) {
        let frames = rate.frames_round(dur);
        if frames < FLASH_FRAMES {
            findings.push(
                finding(
                    "clip.flash",
                    &id,
                    format!(
                        "{label} is {frames} frame{} long",
                        if frames == 1 { "" } else { "s" }
                    ),
                )
                .during(sequence, start, start + dur),
            );
        }
    }
}

/// What cuts no transcript covers are called: information, since nothing is known to be wrong with
/// them, only that nobody looked.
pub(crate) const CUT_UNHEARD: &str = "cut.unheard";

/// What a cut inside a word a transcript heard is called.
pub const CUT_IN_WORD: &str = "cut.in_word";

/// What a cut through a sound no transcript has a word for is called.
pub const CUT_IN_SOUND: &str = "cut.in_sound";

/// What a transition is called that plays sound past a cut which is itself in quiet.
pub const CUT_FADE_IN_SOUND: &str = "cut.fade_in_sound";

/// Sound spans whose first or last frame falls inside a word, by a transcript, or in the middle of
/// a sound, by the levels their media's index kept; and, as information, the cuts that could not be
/// checked because no transcript of their media covers them and its sound was not measured, once
/// for each media.
fn cuts_in_sound(
    project: &Project,
    sequence: &Sequence,
    known: &mut Known<'_>,
    findings: &mut Vec<Finding>,
) {
    let mut unheard: Vec<(&Id, Vec<&str>, usize, Time)> = Vec::new();
    let frame = sequence.rate.frame_duration();
    for cut in cuts::sound_cuts(project, sequence) {
        let (clip, media, end) = (cut.clip, cut.media, cut.end.verb());
        let judged = cuts::judge(&cut, known);
        let clock = Clock::of_media(media);
        let position = |seconds: f64| {
            let time = Time::from_seconds(seconds).unwrap_or(Time::ZERO);
            clock.print_position(clock.rate.round(time))
        };
        if let Some(word) = &judged.word {
            findings.push(
                finding(
                    CUT_IN_WORD,
                    clip,
                    format!(
                        "clip `{clip}` {end} inside the word \"{}\" ({}–{} of `{}`, by its transcript)",
                        word.text.trim(),
                        position(word.start),
                        position(word.end),
                        media.id,
                    ),
                )
                .during(sequence, cut.frame, cut.frame + frame),
            );
        } else if let (true, Some(edge), Some(sound)) =
            (judged.in_sound(), judged.edge, known.sound(media))
        {
            let mut finding = finding(
                CUT_IN_SOUND,
                clip,
                format!(
                    "clip `{clip}` {end} in the middle of a sound{}: {:.0} dB at {} of `{}`, which speaks at \
                     {:.0} dB and pauses under {:.0} dB",
                    if judged.transcribed {
                        " its transcript has no word for"
                    } else {
                        ""
                    },
                    edge.through(),
                    position(cut.source.seconds()),
                    media.id,
                    sound.speech(),
                    sound.quiet_below(),
                ),
            )
            .during(sequence, cut.frame, cut.frame + frame);
            finding.value = Some((edge.through() * 10.0).round() / 10.0);
            finding.unit = Some("dB".to_owned());
            findings.push(finding);
        } else if let (Some(fade), Some(sound)) = (judged.fade, known.sound(media)) {
            let mut finding = finding(
                CUT_FADE_IN_SOUND,
                clip,
                format!(
                    "the transition where clip `{clip}` {end} plays {:.2} s {} the cut, at {} of `{}`, \
                     into a sound at {:.0} dB, where `{}` speaks at {:.0} dB: what the cut left out \
                     is heard fading {}",
                    fade.seconds,
                    if cut.end == cuts::End::Ends { "past" } else { "before" },
                    position(cut.source.seconds()),
                    media.id,
                    fade.level,
                    media.id,
                    sound.speech(),
                    if cut.end == cuts::End::Ends { "out" } else { "in" },
                ),
            )
            .during(sequence, cut.frame, cut.frame + frame);
            finding.value = Some((fade.level * 10.0).round() / 10.0);
            finding.unit = Some("dB".to_owned());
            findings.push(finding);
        } else if judged.unchecked() && !cut.silenced {
            match unheard.iter_mut().find(|(id, ..)| *id == &media.id) {
                Some((_, clips, cuts, _)) => {
                    if !clips.contains(&clip) {
                        clips.push(clip);
                    }
                    *cuts += 1;
                }
                None => unheard.push((&media.id, vec![clip], 1, cut.frame)),
            }
        }
    }
    for (media, clips, cuts, first) in unheard {
        let named: Vec<String> = clips.iter().take(3).map(|id| format!("`{id}`")).collect();
        let more = match clips.len() - named.len() {
            0 => String::new(),
            more => format!(" and {more} more"),
        };
        let mut finding = Finding::new(
            Severity::Info,
            CUT_UNHEARD,
            Some(media.as_str()),
            format!(
                "{cuts} {} of `{media}` {} not checked for words, since no transcript covers {} ({}{more}); \
                 look at `{media}` with transcript, from, and to around {} first",
                if cuts == 1 { "cut" } else { "cuts" },
                if cuts == 1 { "was" } else { "were" },
                if cuts == 1 { "it" } else { "them" },
                named.join(", "),
                if cuts == 1 { "it" } else { "them" },
            ),
        )
        .during(sequence, first, first + frame);
        finding.value = Some(cuts as f64);
        finding.unit = Some("cuts".to_owned());
        findings.push(finding);
    }
}

/// What a pause the sequence still plays between two words is called, and a word it plays twice
/// in a row: information, since a pause may be meant and a word may have been said twice.
pub const PAUSE_KEPT: &str = "pause.kept";
pub const WORD_REPEATED: &str = "word.repeated";
/// What a phrase the sequence plays and takes again a moment later is called, with other words
/// between its two sayings or a word more or less in the second: information, as a repeat is.
pub const PHRASE_RESTARTED: &str = "phrase.restarted";
/// What a join is called that took a restart out and a word or two with it, which nothing beside
/// it says again: information, as a restart is, since the sentence may do without them and only
/// reading it tells.
pub(crate) const CUT_TOOK_MORE: &str = "cut.took_more";
/// How many pauses or repeats one finding names.
const NAMED: usize = 4;

/// What the sound of `sequence` still plays, by the transcripts of its media: the pauses of three
/// quarters of a second or more between words, and the words and phrases said twice in a row.
fn leftovers(
    project: &Project,
    sequence: &Sequence,
    known: &mut Known<'_>,
    findings: &mut Vec<Finding>,
) {
    known.hear(project, sequence);
    let words = cuts::played_words(project, sequence, known);
    if words.is_empty() {
        return;
    }
    let clock = Clock::of_sequence(sequence);
    let at = |time: Time| clock.print_position(sequence.rate.round(time));
    let and_more = |named: usize, all: usize| match all - named {
        0 => String::new(),
        more => format!("; and {more} more"),
    };

    let pauses = cuts::kept_pauses(project, sequence, &words, known, cuts::KEPT_PAUSE_SECONDS);
    if let Some(longest) = pauses.first() {
        let named: Vec<String> = pauses
            .iter()
            .take(NAMED)
            .map(|pause| {
                format!(
                    "{:.1} s after \"{}\" at {} {}",
                    pause.seconds,
                    pause.after.text,
                    at(pause.after.end),
                    if pause.at_cut() {
                        format!(
                            "across the cut from `{}` to `{}`",
                            pause.after.clip, pause.before.clip
                        )
                    } else {
                        format!("in `{}`", pause.after.clip)
                    },
                )
            })
            .collect();
        let total: f64 = pauses.iter().map(|pause| pause.seconds).sum();
        let mut finding = Finding::new(
            Severity::Info,
            PAUSE_KEPT,
            Some(sequence.id.as_str()),
            format!(
                "`{}` plays {} of {} s or more between words, {total:.1} s in all: {}{}",
                sequence.id,
                match pauses.len() {
                    1 => "1 pause".to_owned(),
                    count => format!("{count} pauses"),
                },
                cuts::KEPT_PAUSE_SECONDS,
                named.join("; "),
                and_more(named.len(), pauses.len()),
            ),
        )
        .during(sequence, longest.after.end, longest.before.start);
        finding.value = Some((total * 10.0).round() / 10.0);
        finding.unit = Some("s".to_owned());
        findings.push(finding);
    }

    let repeats = cuts::repeats(&words);
    let (at_cuts, said): (Vec<_>, Vec<_>) = repeats.iter().partition(|repeat| repeat.at_cut());
    for repeat in at_cuts {
        let (first, last) = (&repeat.words[0], &repeat.words[repeat.words.len() - 1]);
        findings.push(
            Finding::new(
                Severity::Info,
                WORD_REPEATED,
                Some(last.clip),
                format!(
                    "\"{}\" is said twice in a row at {}, across the cut from `{}` to `{}`: the cut \
                     may have kept two takes of it",
                    repeat.text(),
                    at(first.start),
                    first.clip,
                    last.clip,
                ),
            )
            .during(sequence, first.start, last.end),
        );
    }
    if let Some(first) = said.first() {
        let named: Vec<String> = said
            .iter()
            .take(NAMED)
            .map(|repeat| {
                format!(
                    "\"{}\" at {} in `{}`",
                    repeat.text(),
                    at(repeat.words[0].start),
                    repeat.words[0].clip
                )
            })
            .collect();
        let mut finding = Finding::new(
            Severity::Info,
            WORD_REPEATED,
            Some(sequence.id.as_str()),
            format!(
                "`{}` plays {} twice in a row, as it was said: {}{}",
                sequence.id,
                match said.len() {
                    1 => "1 word or phrase".to_owned(),
                    count => format!("{count} words or phrases"),
                },
                named.join("; "),
                and_more(named.len(), said.len()),
            ),
        )
        .during(
            sequence,
            first.words[0].start,
            first.words[first.words.len() - 1].end,
        );
        finding.value = Some(said.len() as f64);
        finding.unit = Some("repeats".to_owned());
        findings.push(finding);
    }

    let restarts = cuts::restarts(&words);
    let (at_cuts, said): (Vec<_>, Vec<_>) = restarts.iter().partition(|restart| restart.at_cut());
    let quoted = |words: &[cuts::Played<'_>]| {
        let said: Vec<&str> = words.iter().map(|word| word.text).collect();
        said.join(" ")
    };
    for restart in at_cuts {
        let (first, last) = (&restart.first[0], &restart.second[restart.second.len() - 1]);
        findings.push(
            Finding::new(
                Severity::Info,
                PHRASE_RESTARTED,
                Some(last.clip),
                format!(
                    "\"{}\" is said at {} and taken again at {}, across the cut from `{}` to `{}`: \
                     the cut may have kept two takes of it",
                    quoted(restart.first),
                    at(first.start),
                    at(restart.second[0].start),
                    first.clip,
                    last.clip,
                ),
            )
            .during(sequence, first.start, last.end),
        );
    }
    if let Some(first) = said.first() {
        let named: Vec<String> = said
            .iter()
            .take(NAMED)
            .map(|restart| {
                format!(
                    "\"{}\" at {} in `{}`",
                    quoted(restart.first),
                    at(restart.first[0].start),
                    restart.first[0].clip
                )
            })
            .collect();
        let mut finding = Finding::new(
            Severity::Info,
            PHRASE_RESTARTED,
            Some(sequence.id.as_str()),
            format!(
                "`{}` plays {} that {} taken again a moment later, as said: {}{}",
                sequence.id,
                match said.len() {
                    1 => "1 phrase".to_owned(),
                    count => format!("{count} phrases"),
                },
                if said.len() == 1 { "is" } else { "are" },
                named.join("; "),
                and_more(named.len(), said.len()),
            ),
        )
        .during(
            sequence,
            first.first[0].start,
            first.second[first.second.len() - 1].end,
        );
        finding.value = Some(said.len() as f64);
        finding.unit = Some("restarts".to_owned());
        findings.push(finding);
    }

    for join in cuts::joins(project, sequence, &words, known) {
        let (out, into) = (&join.more.out, &join.more.into);
        let ends: Vec<String> = [
            out.as_ref().map(|took| {
                format!(
                    "\"{took}\" with it, the end of what `{}` was saying",
                    join.from
                )
            }),
            into.as_ref().map(|took| {
                format!(
                    "\"{took}\", the start of the take `{}` goes on with",
                    join.to
                )
            }),
        ]
        .into_iter()
        .flatten()
        .collect();
        if ends.is_empty() {
            continue;
        }
        let trims = match (out, into) {
            (Some(_), Some(_)) => format!("`{}` out and `{}` in", join.from, join.to),
            (Some(_), None) => format!("`{}` out", join.from),
            _ => format!("`{}` in", join.to),
        };
        let one = out
            .iter()
            .chain(into)
            .flat_map(|took| took.split(' '))
            .count()
            == 1;
        let it = if one { "it" } else { "them" };
        findings.push(
            Finding::new(
                Severity::Info,
                CUT_TOOK_MORE,
                Some(join.to),
                format!(
                    "the cut from `{}` to `{}` at {} took a restart out and {}, which nothing \
                     beside the cut says again: it plays \"{}\"; if the sentence needs {it}, trim \
                     {trims} to play {it}",
                    join.from,
                    join.to,
                    at(join.at),
                    ends.join(" and "),
                    join.plays(),
                ),
            )
            .during(
                sequence,
                join.before.first().map_or(join.at, |word| word.start),
                join.after.last().map_or(join.at, |word| word.end),
            ),
        );
    }
}

/// What a stretch that sounds like speech and has no words is called: information, since a
/// transcriber leaving something out is not the cut's fault, and what reads as speech may be a beat.
pub(crate) const SPEECH_UNHEARD: &str = "speech.unheard";
/// How much of such a stretch a clip has to play for it to be said, in seconds.
const UNHEARD_PLAYED: f64 = 1.0;

/// Sound spans that play a stretch of their media that sounds like speech and that its
/// transcripts have no words for: what a caption or a cut made from the transcript would miss.
fn speech_unheard(
    project: &Project,
    sequence: &Sequence,
    facts: &dyn Facts,
    findings: &mut Vec<Finding>,
) {
    let mut known: std::collections::HashMap<Id, Vec<(f64, f64)>> =
        std::collections::HashMap::new();
    let clock = Clock::of_sequence(sequence);
    for span in cuts::sound_spans(project, sequence) {
        let unheard = known
            .entry(span.media.id.clone())
            .or_insert_with(|| facts.unheard(span.media));
        for (from, to) in unheard.iter() {
            let (from, to) = (
                from.max(span.source_in.seconds()),
                to.min(span.source_out.seconds()),
            );
            if to - from < UNHEARD_PLAYED {
                continue;
            }
            let at = |seconds: f64| {
                let source = Time::from_seconds(seconds).unwrap_or(span.source_in);
                sequence
                    .rate
                    .round(span.played_at(source).unwrap_or(span.start))
            };
            let (start, end) = (at(from), at(to));
            let mut finding = Finding::new(
                Severity::Info,
                SPEECH_UNHEARD,
                Some(span.id),
                format!(
                    "clip `{}` sounds like speech from {} to {} and the transcript of `{}` has no words there; \
                     the transcriber may have missed it, so listen before trusting captions or cuts made from it",
                    span.id,
                    clock.print_position(start),
                    clock.print_position(end),
                    span.media.id,
                ),
            )
            .during(sequence, start, end);
            finding.value = Some(((to - from) * 10.0).round() / 10.0);
            finding.unit = Some("s".to_owned());
            findings.push(finding);
        }
    }
}

/// Merge spans into sorted, disjoint spans.
fn union(spans: impl Iterator<Item = (Time, Time)>) -> Vec<(Time, Time)> {
    let mut spans: Vec<_> = spans.filter(|(from, to)| to > from).collect();
    spans.sort();
    let mut merged: Vec<(Time, Time)> = Vec::new();
    for (from, to) in spans {
        match merged.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => merged.push((from, to)),
        }
    }
    merged
}

/// The parts of `[0, duration)` outside `spans`, which are sorted and
/// disjoint.
fn complement(spans: &[(Time, Time)], duration: Time) -> Vec<(Time, Time)> {
    subtract(&[(Time::ZERO, duration)], spans)
}

/// The parts of `spans` outside `removed`; both are sorted and disjoint.
fn subtract(spans: &[(Time, Time)], removed: &[(Time, Time)]) -> Vec<(Time, Time)> {
    let mut left = Vec::new();
    for &(from, to) in spans {
        let mut start = from;
        for &(cut_from, cut_to) in removed {
            if cut_to <= start || cut_from >= to {
                continue;
            }
            if cut_from > start {
                left.push((start, cut_from));
            }
            start = start.max(cut_to);
        }
        if start < to {
            left.push((start, to));
        }
    }
    left
}

#[cfg(test)]
mod tests {
    use super::*;
    use gauge_lang::{Breaks, Sound, Speech};
    use gauge_model::world::{
        ObserverCut, OutputGraph, OutputOverlay, OverlayKind, PhysicsDomainSpec, PhysicsSystem,
        World,
    };
    use gauge_model::{ColorSpace, Media, Rate};

    #[derive(Default)]
    struct EmptyFacts;

    impl Facts for EmptyFacts {
        fn speech(&self, _: &Media) -> Speech {
            Speech {
                words: Vec::new(),
                covered: Vec::new(),
            }
        }
        fn breaks(&self, _: &Media) -> Option<Breaks> {
            None
        }
        fn unheard(&self, _: &Media) -> Vec<(f64, f64)> {
            Vec::new()
        }
        fn sound(&self, _: &Media) -> Option<Sound> {
            None
        }
    }

    #[test]
    fn layer_pe_world_lint_flags_flash_cut_and_zero_opacity_overlay() {
        let rate = Rate::FPS_24;
        let mut phys = PhysicsSystem::default();
        phys.domains.push(PhysicsDomainSpec::VisualMesh {
            id: "box1".into(),
            asset_path: None,
            geo_graph: None,
            pose: Default::default(),
            scale: [1.0, 1.0, 1.0],
            is_environment_shell: false,
            material_override: None,
            props: None,
        });
        let mut world = World::metric_y_up();
        world.physics = Some(Box::new(phys));
        world.output = Some(Box::new(OutputGraph {
            cuts: vec![
                ObserverCut {
                    id: "c_ok".into(),
                    observer_id: "cam".into(),
                    out_start_flicks: 0,
                    duration_flicks: rate.time_of(24).flicks(),
                    ..ObserverCut::default()
                },
                ObserverCut {
                    id: "c_flash".into(),
                    observer_id: "cam".into(),
                    out_start_flicks: rate.time_of(24).flicks(),
                    duration_flicks: rate.time_of(1).flicks(),
                    ..ObserverCut::default()
                },
            ],
            overlays: vec![OutputOverlay {
                id: "ov_hidden".into(),
                kind: OverlayKind::Solid,
                start_flicks: 0,
                duration_flicks: rate.time_of(24).flicks(),
                opacity: 0.0,
                ..OutputOverlay::default()
            }],
            ..OutputGraph::default()
        }));
        let mut project = Project::new("Test");
        project.sequences.push(Sequence {
            id: Id::new("s1").unwrap(),
            name: "s1".into(),
            rate,
            drop_frame: false,
            width: 1920,
            height: 1080,
            sample_rate: 48_000,
            color: ColorSpace::Rec709,
            start: Time::ZERO,
            metres: None,
            tracks: Vec::new(),
            markers: Vec::new(),
            world: Some(world),
            warp: None,
        });
        let found = findings(&project, Catalog::builtin(), &EmptyFacts);
        assert!(found.iter().any(|f| f.code == "clip.flash"));
        assert!(found.iter().any(|f| f.code == NO_EFFECT));
    }
}
