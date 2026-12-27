//! Project invariants.
//!
//! Operations keep these invariants; `validate` checks a whole project, such
//! as one just read from text or converted from another format.

use crate::catalog::Catalog;
use crate::diag::{Diagnostic, MissingKind};
use crate::id::Id;
use crate::model::{Project, Sequence};
use std::collections::{HashMap, HashSet};

pub fn validate(project: &Project, catalog: &Catalog) -> Vec<Diagnostic> {
    let mut validator = Validator {
        project,
        _catalog: catalog,
        out: Vec::new(),
    };
    validator.ids();
    validator.media();
    for sequence in &project.sequences {
        validator.sequence(sequence);
    }
    validator.out
}

/// Errors only.
pub fn errors(project: &Project, catalog: &Catalog) -> Vec<Diagnostic> {
    validate(project, catalog)
        .into_iter()
        .filter(Diagnostic::is_error)
        .collect()
}

struct Validator<'a> {
    project: &'a Project,
    _catalog: &'a Catalog,
    out: Vec<Diagnostic>,
}

impl Validator<'_> {
    fn error(&mut self, code: &'static str, entity: &Id, message: String) {
        self.out
            .push(Diagnostic::error(code, message).entity(entity));
    }

    fn warning(&mut self, code: &'static str, entity: &Id, message: String) {
        self.out
            .push(Diagnostic::warning(code, message).entity(entity));
    }

    /// A sequence's world holds finite numbers, a rate and a length above nothing, unique entities
    /// and lights, valid Layer-P physics domains and media sources, and a valid Layer-E output graph.
    fn world(&mut self, sequence: &Sequence) {
        let Some(world) = &sequence.world else {
            return;
        };
        let id = &sequence.id;
        if crate::world::numbers(world).any(|number| !number.is_finite()) {
            self.error(
                "world.number",
                id,
                format!("the world of sequence `{id}` holds a number that is not finite"),
            );
        }
        if world.fps.is_some_and(|fps| fps <= 0.0) || world.seconds.is_some_and(|s| s <= 0.0) {
            self.error(
                "world.clock",
                id,
                format!("the world of sequence `{id}` has a rate or a length of nothing"),
            );
        }
        let mut seen = HashSet::new();
        for entity in &world.entities {
            if !seen.insert(&entity.id) {
                self.error(
                    "world.duplicate",
                    &entity.id,
                    format!("the world of sequence `{id}` keeps `{}` twice", entity.id),
                );
            }
        }
        let mut seen = HashSet::new();
        for light in &world.auto_lights {
            if !seen.insert(&light.id) {
                self.error(
                    "world.duplicate",
                    &light.id,
                    format!(
                        "the world of sequence `{id}` names `{}` twice among the lights it wrote",
                        light.id
                    ),
                );
            }
        }
        if world.clock_strata.as_deref().is_some_and(|s| !s.is_valid()) {
            self.error(
                "world.clock_strata",
                id,
                format!("sequence `{id}` has a zero-Hz clock stratum"),
            );
        }
        if let Some(p) = &world.physics {
            for (code, msg) in p.validate_issues(id.as_str()) {
                self.error(code, id, msg);
            }
            for ms in &p.media_sources {
                let Some(media) = self
                    .project
                    .media(&ms.media_path)
                    .or_else(|| self.project.media.iter().find(|m| m.path == ms.media_path))
                else {
                    continue;
                };
                let needs_video = matches!(
                    ms.kind,
                    crate::world::MediaSourceKind::BackdropPlate
                        | crate::world::MediaSourceKind::VideoScreen
                );
                if needs_video && media.video.is_none() {
                    self.error(
                        "media.stream",
                        id,
                        format!("media_source `{}` needs picture from `{}`", ms.id, media.id),
                    );
                } else if !needs_video && media.audio.is_none() {
                    self.error(
                        "media.stream",
                        id,
                        format!("media_source `{}` needs sound from `{}`", ms.id, media.id),
                    );
                }
                if !ms.loop_media {
                    let rate = if ms.rate_scale.is_finite() && ms.rate_scale != 0.0 {
                        ms.rate_scale.abs()
                    } else {
                        1.0
                    };
                    let src_in = ms.source_in_flicks.max(0);
                    let src_end = ms.duration_flicks.map_or(src_in, |d| {
                        src_in.saturating_add((d.max(0) as f64 * rate).round() as i64)
                    });
                    if src_end > media.duration.flicks() {
                        self.error(
                            "media.range",
                            id,
                            format!(
                                "media_source `{}` reads past the end of `{}`",
                                ms.id, media.id
                            ),
                        );
                    }
                }
            }
        }
        if let Some(out) = &world.output {
            for (code, msg) in out.validate_issues(id.as_str()) {
                self.error(code, id, msg);
            }
        }
    }

    fn ids(&mut self) {
        let project = self.project;
        let mut seen = HashMap::<&str, &str>::new();
        let mut entities: Vec<(&Id, &str)> = Vec::new();
        entities.extend(project.media.iter().map(|m| (&m.id, "media")));
        entities.extend(project.sequences.iter().map(|s| (&s.id, "sequence")));
        for (id, kind) in entities {
            if project.retired.contains(id) {
                self.error(
                    "id.retired",
                    id,
                    format!("`{id}` is retired and cannot name a {kind}"),
                );
            }
            if let Some(previous) = seen.insert(id.as_str(), kind) {
                self.error(
                    "id.duplicate",
                    id,
                    format!("`{id}` names both a {previous} and a {kind}"),
                );
            }
        }
    }

    fn media(&mut self) {
        for media in &self.project.media {
            if media.path.is_empty() {
                self.error(
                    "media.path",
                    &media.id,
                    format!("media `{}` has no path", media.id),
                );
            }
            if !media.duration.is_positive() {
                self.error(
                    "media.duration",
                    &media.id,
                    format!("media `{}` needs a positive duration", media.id),
                );
            }
            if media.start.is_negative() || !media.rate.is_aligned(media.start) {
                self.error(
                    "media.timecode",
                    &media.id,
                    format!("media `{}` start timecode is not on a frame", media.id),
                );
            }
            if media.drop_frame && !media.rate.supports_drop_frame() {
                self.error(
                    "media.timecode",
                    &media.id,
                    format!("media `{}` uses drop-frame at {}", media.id, media.rate),
                );
            }
            if let Err(why) = crate::making::check(&media.steps) {
                self.error(
                    "step.order",
                    &media.id,
                    format!("media `{}`: {why}", media.id),
                );
            }
            if let Err(why) = crate::making::check_out(&media.steps, &media.path) {
                self.error(
                    "step.out",
                    &media.id,
                    format!("media `{}`: {why}", media.id),
                );
            }
            if let (Some(recipe), false) = (&media.recipe, media.steps.is_empty()) {
                self.error(
                    "step.recipe",
                    &media.id,
                    format!(
                        "media `{}` has steps under its line and names a recipe file, `{recipe}`: how it is made is written in one of the two",
                        media.id
                    ),
                );
            }
            if let Some(sync) = &media.sync {
                if self.project.media(sync.with.as_str()).is_none() {
                    self.out.push(
                        Diagnostic::error(
                            "ref.missing",
                            format!(
                                "media `{}` is lined up with unknown media `{}`",
                                media.id, sync.with
                            ),
                        )
                        .entity(&media.id)
                        .missing(MissingKind::Media, sync.with.as_str()),
                    );
                } else if self.project.sync_comes_back(&media.id, &sync.with) {
                    self.error(
                        "sync.ring",
                        &media.id,
                        format!(
                            "media `{}` is lined up with `{}`, which is lined up with it",
                            media.id, sync.with
                        ),
                    );
                }
            }
            if media.video.is_none() && media.audio.is_none() {
                self.error(
                    "media.streams",
                    &media.id,
                    format!("media `{}` has neither video nor audio", media.id),
                );
            }
            if media.video.is_some_and(|v| v.width == 0 || v.height == 0)
                || media
                    .audio
                    .is_some_and(|a| a.channels == 0 || a.sample_rate == 0)
            {
                self.error(
                    "media.streams",
                    &media.id,
                    format!("media `{}` has an empty stream", media.id),
                );
            }
        }
    }

    fn sequence(&mut self, sequence: &Sequence) {
        let id = &sequence.id;
        if let Some(warp) = &sequence.warp
            && !warp.is_valid()
        {
            self.error(
                "warp.invalid",
                id,
                format!(
                    "`{id}` has an invalid time warp: knots must be non-empty with strictly increasing observer times and finite boundary rates"
                ),
            );
        }
        self.world(sequence);
        if sequence.width == 0 || sequence.height == 0 || sequence.sample_rate == 0 {
            self.error(
                "sequence.format",
                id,
                format!("sequence `{id}` needs a frame size and sample rate"),
            );
        } else if sequence.width % 2 == 1 || sequence.height % 2 == 1 {
            self.warning(
                "sequence.format",
                id,
                format!("sequence `{id}` has an odd frame size that most codecs reject"),
            );
        }
        if sequence
            .metres
            .is_some_and(|metres| !(metres.is_finite() && metres > 0.0))
        {
            self.error(
                "sequence.metres",
                id,
                format!("sequence `{id}` needs a frame height of a number of metres above 0"),
            );
        }
        if sequence.start.is_negative() || !sequence.rate.is_aligned(sequence.start) {
            self.error(
                "sequence.timecode",
                id,
                format!("sequence `{id}` start timecode is not on a frame"),
            );
        }
        if sequence.drop_frame && !sequence.rate.supports_drop_frame() {
            self.error(
                "sequence.timecode",
                id,
                format!("sequence `{id}` uses drop-frame at {}", sequence.rate),
            );
        }
    }
}
