//! Project invariants.
//!
//! Operations keep these invariants; `validate` checks a whole project, such
//! as one just read from text or converted from another format.

use crate::catalog::{Catalog, Domain, FxKind, ParamType};
use crate::diag::{Diagnostic, MissingKind};
use crate::id::Id;
use crate::model::{Align, Clip, Content, Params, Project, Sequence, Track, TrackKind, Transition};
use crate::time::{Rate, Time};
use crate::value::{Param, Value};
use std::collections::{HashMap, HashSet};

pub fn validate(project: &Project, catalog: &Catalog) -> Vec<Diagnostic> {
    let mut validator = Validator {
        project,
        catalog,
        out: Vec::new(),
    };
    validator.ids();
    validator.media();
    for sequence in &project.sequences {
        validator.sequence(sequence);
    }
    validator.nesting();
    validator.links();
    validator.parents();
    validator.follows();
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
    catalog: &'a Catalog,
    out: Vec<Diagnostic>,
}

impl Validator<'_> {
    /// Every parent is a clip of the same sequence, and none moves with itself.
    fn parents(&mut self) {
        let project = self.project;
        for sequence in &project.sequences {
            if !sequence
                .tracks
                .iter()
                .flat_map(|track| &track.clips)
                .any(|clip| clip.parent.is_some())
            {
                continue;
            }
            let parents: HashMap<&Id, Option<&Id>> = sequence
                .tracks
                .iter()
                .flat_map(|track| &track.clips)
                .map(|clip| (&clip.id, clip.parent.as_ref()))
                .collect();
            let mut acyclic: HashSet<&Id> = HashSet::new();
            for (clip, parent) in &parents {
                let Some(parent) = parent else {
                    acyclic.insert(clip);
                    continue;
                };
                if !parents.contains_key(parent) {
                    self.error(
                        "clip.parent",
                        clip,
                        format!("`{clip}` moves with `{parent}`, not a clip of its sequence"),
                    );
                    continue;
                }
                let mut seen = 0;
                let mut at = Some(*parent);
                let mut path = vec![*clip];
                let mut is_cycle = false;
                while let Some(id) = at {
                    if acyclic.contains(id) {
                        break;
                    }
                    if id == *clip || seen > parents.len() {
                        is_cycle = true;
                        break;
                    }
                    path.push(id);
                    seen += 1;
                    at = parents.get(id).copied().flatten();
                }
                if is_cycle {
                    self.error(
                        "clip.parent",
                        clip,
                        format!("`{clip}` moves with itself through `{parent}`"),
                    );
                } else {
                    acyclic.extend(path);
                }
            }
        }
    }

    /// Every clip another follows is a clip of the same sequence, and none follows itself.
    fn follows(&mut self) {
        let project = self.project;
        for sequence in &project.sequences {
            if !sequence
                .tracks
                .iter()
                .flat_map(|track| &track.clips)
                .any(|clip| clip.follows.is_some())
            {
                continue;
            }
            let follows: HashMap<&Id, Option<&Id>> = sequence
                .tracks
                .iter()
                .flat_map(|track| &track.clips)
                .map(|clip| (&clip.id, clip.follows.as_ref()))
                .collect();
            let mut acyclic: HashSet<&Id> = HashSet::new();
            for (clip, followed) in &follows {
                let Some(followed) = followed else {
                    acyclic.insert(clip);
                    continue;
                };
                if !follows.contains_key(followed) {
                    self.error(
                        "clip.follows",
                        clip,
                        format!("`{clip}` follows `{followed}`, not a clip of its sequence"),
                    );
                    continue;
                }
                let mut seen = 0;
                let mut at = Some(*followed);
                let mut path = vec![*clip];
                let mut is_cycle = false;
                while let Some(id) = at {
                    if acyclic.contains(id) {
                        break;
                    }
                    if id == *clip || seen > follows.len() {
                        is_cycle = true;
                        break;
                    }
                    path.push(id);
                    seen += 1;
                    at = follows.get(id).copied().flatten();
                }
                if is_cycle {
                    self.error(
                        "clip.follows",
                        clip,
                        format!("`{clip}` follows itself through `{followed}`"),
                    );
                } else {
                    acyclic.extend(path);
                }
            }
        }
    }

    fn error(&mut self, code: &'static str, entity: &Id, message: String) {
        self.out
            .push(Diagnostic::error(code, message).entity(entity));
    }

    fn warning(&mut self, code: &'static str, entity: &Id, message: String) {
        self.out
            .push(Diagnostic::warning(code, message).entity(entity));
    }

    /// A sequence's world holds finite numbers, a rate and a length above nothing, and keeps
    /// each object and each light it wrote on its own once. What it keeps of a clip that is not
    /// there is read by no one, and is no error.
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
        }
    }

    fn ids(&mut self) {
        let project = self.project;
        let mut seen = HashMap::<&str, &str>::new();
        let mut entities: Vec<(&Id, &str)> = Vec::new();
        entities.extend(project.media.iter().map(|m| (&m.id, "media")));
        for sequence in &project.sequences {
            entities.push((&sequence.id, "sequence"));
            entities.extend(sequence.markers.iter().map(|m| (&m.id, "marker")));
            for track in &sequence.tracks {
                entities.extend(track.clips.iter().map(|c| (&c.id, "clip")));
                entities.extend(track.transitions.iter().map(|t| (&t.id, "transition")));
            }
        }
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
        let links: HashSet<&Id> = project
            .sequences
            .iter()
            .flat_map(|s| &s.tracks)
            .flat_map(|t| &t.clips)
            .filter_map(|c| c.link.as_ref())
            .collect();
        for link in links {
            if project.retired.contains(link) {
                self.error(
                    "id.retired",
                    link,
                    format!("`{link}` is retired and cannot name a link group"),
                );
            }
            if let Some(kind) = seen.get(link.as_str()) {
                self.error(
                    "id.duplicate",
                    link,
                    format!("link group `{link}` reuses the id of a {kind}"),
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

    /// Buses have their own ids, feed buses of the sequence without a loop, and hold sound effects;
    /// tracks feeding a bus are sound tracks.
    fn buses(&mut self, sequence: &Sequence) {
        let id = &sequence.id;
        let mut names = std::collections::HashSet::new();
        for bus in &sequence.buses {
            if !names.insert(bus.id.as_str()) {
                self.error(
                    "bus.duplicate",
                    &bus.id,
                    format!("`{id}` has two buses `{}`", bus.id),
                );
            }
            if let Some(to) = &bus.to
                && sequence.bus(to.as_str()).is_none()
            {
                self.error(
                    "bus.unknown",
                    &bus.id,
                    format!("bus `{}` feeds `{to}`, which `{id}` does not have", bus.id),
                );
            }
            for send in &bus.sends {
                if sequence.bus(send.to.as_str()).is_none() {
                    self.error(
                        "bus.unknown",
                        &bus.id,
                        format!(
                            "bus `{}` sends to `{}`, which `{id}` does not have",
                            bus.id, send.to
                        ),
                    );
                }
                if let Some(gain_def) = self.catalog.prop(Domain::Audio, "gain")
                    && let Err(message) = gain_def.check(&send.level)
                {
                    self.error("param.invalid", &bus.id, message);
                }
            }
            // Following primary `to` and auxiliary `sends` must stay acyclic (DAG).
            let mut visited = std::collections::HashSet::new();
            let mut stack: Vec<&str> = Vec::new();
            if let Some(to) = &bus.to {
                stack.push(to.as_str());
            }
            for send in &bus.sends {
                stack.push(send.to.as_str());
            }
            while let Some(next_id) = stack.pop() {
                if next_id == bus.id.as_str() {
                    self.error(
                        "bus.loop",
                        &bus.id,
                        format!("bus `{}` feeds itself", bus.id),
                    );
                    break;
                }
                if !visited.insert(next_id) {
                    continue;
                }
                if let Some(next_bus) = sequence.bus(next_id) {
                    if let Some(to) = &next_bus.to {
                        stack.push(to.as_str());
                    }
                    for send in &next_bus.sends {
                        stack.push(send.to.as_str());
                    }
                }
            }
            for (key, param) in &bus.params {
                match self.catalog.prop(Domain::Audio, key) {
                    None => self.error(
                        "param.unknown",
                        &bus.id,
                        format!("bus `{}` has no property `{key}`", bus.id),
                    ),
                    Some(def) => {
                        if let Err(message) = def.check(param) {
                            self.error("param.invalid", &bus.id, message);
                        }
                    }
                }
            }
            for effect in &bus.effects {
                self.fx_params(
                    &bus.id,
                    (&effect.fx, effect.version),
                    FxKind::Effect,
                    Domain::Audio,
                    &effect.params,
                );
            }
        }
        for track in &sequence.tracks {
            if let Some(bus) = &track.bus {
                if track.kind != TrackKind::Audio {
                    self.error(
                        "bus.track",
                        &track.id,
                        format!(
                            "only sound tracks feed a bus, and `{}` is not one",
                            track.id
                        ),
                    );
                } else if sequence.bus(bus.as_str()).is_none() {
                    self.error(
                        "bus.unknown",
                        &track.id,
                        format!(
                            "track `{}` feeds `{bus}`, which `{id}` does not have",
                            track.id
                        ),
                    );
                }
            }
            for send in &track.sends {
                if track.kind != TrackKind::Audio {
                    self.error(
                        "bus.track",
                        &track.id,
                        format!(
                            "only sound tracks send to a bus, and `{}` is not one",
                            track.id
                        ),
                    );
                } else if sequence.bus(send.to.as_str()).is_none() {
                    self.error(
                        "bus.unknown",
                        &track.id,
                        format!(
                            "track `{}` sends to `{}`, which `{id}` does not have",
                            track.id, send.to
                        ),
                    );
                }
                if let Some(gain_def) = self.catalog.prop(Domain::Audio, "gain")
                    && let Err(message) = gain_def.check(&send.level)
                {
                    self.error("param.invalid", &track.id, message);
                }
            }
            if track.solo && track.kind != TrackKind::Audio {
                self.error(
                    "bus.track",
                    &track.id,
                    format!(
                        "only sound tracks can be soloed, and `{}` is not one",
                        track.id
                    ),
                );
            }
            if !track.params.is_empty() && track.kind != TrackKind::Audio {
                self.error(
                    "bus.track",
                    &track.id,
                    format!(
                        "only sound tracks carry mix properties, and `{}` is not one",
                        track.id
                    ),
                );
            }
            for (key, param) in &track.params {
                match self.catalog.prop(Domain::Audio, key) {
                    None => self.error(
                        "param.unknown",
                        &track.id,
                        format!("track `{}` has no property `{key}`", track.id),
                    ),
                    Some(def) => {
                        if let Err(message) = def.check(param) {
                            self.error("param.invalid", &track.id, message);
                        }
                    }
                }
            }
            if !track.effects.is_empty() && track.kind != TrackKind::Audio {
                self.error(
                    "bus.track",
                    &track.id,
                    format!(
                        "only sound tracks carry track insert effects, and `{}` is not one",
                        track.id
                    ),
                );
            }
            for effect in &track.effects {
                self.fx_params(
                    &track.id,
                    (&effect.fx, effect.version),
                    FxKind::Effect,
                    Domain::Audio,
                    &effect.params,
                );
            }
        }
        if let Some(tempo) = &sequence.tempo {
            for pt in &tempo.points {
                if !pt.beat.is_finite() || pt.beat < 0.0 || !pt.bpm.is_finite() || pt.bpm <= 0.0 {
                    self.error(
                        "tempo.invalid",
                        id,
                        format!(
                            "`{id}` has invalid tempo point beat={} bpm={}",
                            pt.beat, pt.bpm
                        ),
                    );
                }
            }
        }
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
        self.audio_effects(sequence);
    }

    /// Validate audio effect invariants across clips, tracks, and buses:
    /// - `audio.world_mic` `emitter` (when non-empty) must name a clip in `sequence`.
    /// - `audio.kernel` `code` (when static text) must be non-empty.
    fn audio_effects(&mut self, sequence: &Sequence) {
        let clip_ids: HashSet<&str> = sequence
            .tracks
            .iter()
            .flat_map(|t| t.clips.iter().map(|c| c.id.as_str()))
            .collect();
        let check_effect = |this: &mut Self, owner: &Id, effect: &crate::Effect| {
            if effect.fx == "audio.world_mic"
                && let Some(Param::Static(Value::Text(emitter))) = effect.params.get("emitter")
            {
                let trimmed = emitter.trim();
                if !trimmed.is_empty() && !clip_ids.contains(trimmed) {
                    this.error(
                        "audio.emitter_unknown",
                        owner,
                        format!(
                            "`{owner}` audio.world_mic: `emitter` names `{trimmed}`, which is not a clip of sequence `{}`",
                            sequence.id
                        ),
                    );
                }
            }
            if effect.fx == "audio.kernel"
                && let Some(Param::Static(Value::Text(code))) = effect.params.get("code")
                && code.trim().is_empty()
            {
                this.error(
                    "kernel.code_empty",
                    owner,
                    format!("`{owner}` audio.kernel: `code` must be a non-empty Audio Kernel DSL expression"),
                );
            }
        };
        for track in &sequence.tracks {
            for effect in &track.effects {
                check_effect(self, &track.id, effect);
            }
            for clip in &track.clips {
                for effect in &clip.effects {
                    check_effect(self, &clip.id, effect);
                }
            }
        }
        for bus in &sequence.buses {
            for effect in &bus.effects {
                check_effect(self, &bus.id, effect);
            }
        }
    }

    fn sequence(&mut self, sequence: &Sequence) {
        self.buses(sequence);
        self.world(sequence);
        let id = &sequence.id;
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
        let mut track_ids = HashSet::new();
        for track in &sequence.tracks {
            if !track_ids.insert(track.id.as_str()) {
                self.error(
                    "track.duplicate",
                    &track.id,
                    format!("sequence `{id}` has two tracks named `{}`", track.id),
                );
            }
            self.track(sequence, track);
        }
        self.track_reads(sequence);
        self.marker_reads(sequence);
        for marker in &sequence.markers {
            if marker.at.is_negative()
                || marker.duration.is_negative()
                || !sequence.rate.is_aligned(marker.at)
                || !sequence.rate.is_aligned(marker.duration)
            {
                self.error(
                    "marker.time",
                    &marker.id,
                    format!("marker `{}` must start and last whole frames", marker.id),
                );
            }
        }
    }

    /// Effects', transitions', and generators' track parameters name another
    /// picture track of the sequence, and no tracks read each other in a loop:
    /// a track an effect reads is drawn on its own for it. Sound parameters
    /// name a sound track.
    fn track_reads(&mut self, sequence: &Sequence) {
        let of_kind = |kind: TrackKind, id: &str| {
            sequence
                .tracks
                .iter()
                .any(|track| track.kind == kind && track.id == id)
        };
        let picture = |id: &str| of_kind(TrackKind::Video, id);
        let sound = |id: &str| of_kind(TrackKind::Audio, id);
        // (reading track, read track, clip or transition)
        let mut reads: Vec<(&str, &str, &Id)> = Vec::new();
        for track in &sequence.tracks {
            // Validate sound tracks referenced by audio-reactive expressions (`audio(A1)`, `onset(A1)`…).
            let check_expr_param = |this: &mut Self, owner: &Id, name: &str, param: &Param| {
                let mut expr_tracks = Vec::new();
                param.audio_tracks(&mut expr_tracks);
                for read in &expr_tracks {
                    if !sound(read) {
                        this.error(
                                "track.read",
                                owner,
                                format!(
                                    "`{owner}`: `{name}` expression reads `{read}`, which is not a sound track of this sequence"
                                ),
                            );
                    }
                }
            };
            let check_expr_params = |this: &mut Self, owner: &Id, params: &Params| {
                for (name, param) in params {
                    check_expr_param(this, owner, name, param);
                }
            };
            // (owner, effect or transition, its parameters)
            let mut uses: Vec<(&Id, &Id, &Params)> = Vec::new();
            check_expr_params(self, &track.id, &track.params);
            for send in &track.sends {
                check_expr_param(self, &track.id, "level", &send.level);
            }
            for effect in &track.effects {
                check_expr_params(self, &track.id, &effect.params);
                uses.push((&track.id, &effect.fx, &effect.params));
            }
            for clip in &track.clips {
                check_expr_params(self, &clip.id, &clip.props);
                for effect in &clip.effects {
                    check_expr_params(self, &clip.id, &effect.params);
                }
                for mask in &clip.masks {
                    check_expr_params(self, &clip.id, &mask.params);
                }
                if let Content::Generator { fx, params, .. } = &clip.content {
                    check_expr_params(self, &clip.id, params);
                    uses.push((&clip.id, fx, params));
                }
                uses.extend(
                    clip.effects
                        .iter()
                        .map(|effect| (&clip.id, &effect.fx, &effect.params)),
                );
            }
            for transition in &track.transitions {
                check_expr_params(self, &transition.id, &transition.params);
            }
            uses.extend(track.transitions.iter().map(|t| (&t.id, &t.fx, &t.params)));
            for (id, fx, params) in uses {
                let Some(def) = self.catalog.fx(fx.as_str()) else {
                    continue;
                };
                for (name, param) in params {
                    let (ty, read) = match (def.find(name), param) {
                        (Some(param_def), Param::Static(Value::Text(read)))
                            if matches!(param_def.ty, ParamType::Track | ParamType::Sound)
                                && !read.is_empty() =>
                        {
                            (&param_def.ty, read.as_str())
                        }
                        _ => continue,
                    };
                    // A sound track is only heard: it reads nothing back.
                    if *ty == ParamType::Sound {
                        if !sound(read) {
                            self.error(
                                "track.read",
                                id,
                                format!("`{id}` {fx}: `{name}` names `{read}`, which is not a sound track of this sequence"),
                            );
                        }
                        continue;
                    }
                    if !picture(read) {
                        self.error(
                            "track.read",
                            id,
                            format!("`{id}` {fx}: `{name}` names `{read}`, which is not a picture track of this sequence"),
                        );
                    } else if read == track.id.as_str() {
                        self.error(
                            "track.read",
                            id,
                            format!("`{id}` {fx}: `{name}` cannot read the track it is on"),
                        );
                    } else {
                        reads.push((track.id.as_str(), read, id));
                    }
                }
            }
        }
        // Validate audio-reactive expressions & Sound/Track params on audio buses too.
        let mut bus_expr_tracks = Vec::new();
        for bus in &sequence.buses {
            for (name, param) in &bus.params {
                bus_expr_tracks.clear();
                param.audio_tracks(&mut bus_expr_tracks);
                for read in &bus_expr_tracks {
                    if !sound(read) {
                        self.error(
                            "track.read",
                            &bus.id,
                            format!(
                                "`{}`: `{name}` expression reads `{read}`, which is not a sound track of this sequence",
                                bus.id
                            ),
                        );
                    }
                }
            }
            for send in &bus.sends {
                bus_expr_tracks.clear();
                send.level.audio_tracks(&mut bus_expr_tracks);
                for read in &bus_expr_tracks {
                    if !sound(read) {
                        self.error(
                            "track.read",
                            &bus.id,
                            format!(
                                "`{}`: `level` expression reads `{read}`, which is not a sound track of this sequence",
                                bus.id
                            ),
                        );
                    }
                }
            }
            for effect in &bus.effects {
                for (name, param) in &effect.params {
                    bus_expr_tracks.clear();
                    param.audio_tracks(&mut bus_expr_tracks);
                    for read in &bus_expr_tracks {
                        if !sound(read) {
                            self.error(
                                "track.read",
                                &bus.id,
                                format!(
                                    "`{}`: `{name}` expression reads `{read}`, which is not a sound track of this sequence",
                                    bus.id
                                ),
                            );
                        }
                    }
                }
                if let Some(def) = self.catalog.fx(effect.fx.as_str()) {
                    for (name, param) in &effect.params {
                        if let (Some(param_def), Param::Static(Value::Text(read))) =
                            (def.find(name), param)
                            && param_def.ty == ParamType::Sound
                            && !read.is_empty()
                            && !sound(read.as_str())
                        {
                            self.error(
                                "track.read",
                                &bus.id,
                                format!(
                                    "`{}` {}: `{name}` names `{read}`, which is not a sound track of this sequence",
                                    bus.id, effect.fx
                                ),
                            );
                        }
                    }
                }
            }
        }
        let reaches = |from: &str, to: &str| {
            let mut stack = vec![from];
            let mut seen = HashSet::new();
            while let Some(at) = stack.pop() {
                if at == to {
                    return true;
                }
                if seen.insert(at) {
                    stack.extend(
                        reads
                            .iter()
                            .filter(|(r, _, _)| *r == at)
                            .map(|(_, t, _)| *t),
                    );
                }
            }
            false
        };
        let loops: Vec<(&str, &str, &Id)> = reads
            .iter()
            .filter(|(reader, read, _)| reaches(read, reader))
            .copied()
            .collect();
        for (reader, read, clip) in loops {
            self.error(
                "track.read",
                clip,
                format!("`{clip}` reads track {read}, which reads track {reader} back"),
            );
        }
    }

    /// A look's time that names a marker lands on it: the marker must be
    /// the clip's sequence's, and transitions' times count across the cut.
    fn marker_reads(&mut self, sequence: &Sequence) {
        let markers: HashSet<&str> = sequence.markers.iter().map(|m| m.id.as_str()).collect();
        for track in &sequence.tracks {
            let track_effects = track
                .effects
                .iter()
                .map(|effect| (&track.id, &effect.fx, &effect.params, false));
            let effects = track.clips.iter().flat_map(|clip| {
                clip.effects
                    .iter()
                    .map(move |effect| (&clip.id, &effect.fx, &effect.params, false))
            });
            let generators = track.clips.iter().filter_map(|clip| match &clip.content {
                Content::Generator { fx, params, .. } => Some((&clip.id, fx, params, false)),
                _ => None,
            });
            let transitions = track
                .transitions
                .iter()
                .map(|t| (&t.id, &t.fx, &t.params, true));
            for (owner, fx, params, transition) in track_effects
                .chain(effects)
                .chain(generators)
                .chain(transitions)
            {
                let Some(def) = self.catalog.fx(fx.as_str()) else {
                    continue;
                };
                for (name, param) in params {
                    let marker = match (def.find(name), param) {
                        (Some(param_def), Param::Static(Value::Text(marker)))
                            if param_def.ty == ParamType::Time =>
                        {
                            marker
                        }
                        _ => continue,
                    };
                    if transition {
                        self.error(
                            "marker.read",
                            owner,
                            format!("`{owner}` {fx}: `{name}` names marker `{marker}`, but a transition's times count across the cut"),
                        );
                    } else if !markers.contains(marker.as_str()) {
                        self.error(
                            "marker.read",
                            owner,
                            format!("`{owner}` {fx}: `{name}` names `{marker}`, which is not a marker of sequence `{}`", sequence.id),
                        );
                    }
                }
            }
        }
        for bus in &sequence.buses {
            for effect in &bus.effects {
                let Some(def) = self.catalog.fx(effect.fx.as_str()) else {
                    continue;
                };
                for (name, param) in &effect.params {
                    if let (Some(param_def), Param::Static(Value::Text(marker))) =
                        (def.find(name), param)
                        && param_def.ty == ParamType::Time
                        && !markers.contains(marker.as_str())
                    {
                        self.error(
                            "marker.read",
                            &bus.id,
                            format!(
                                "`{}` {}: `{name}` names `{marker}`, which is not a marker of sequence `{}`",
                                bus.id, effect.fx, sequence.id
                            ),
                        );
                    }
                }
            }
        }
    }

    fn track(&mut self, sequence: &Sequence, track: &Track) {
        let rate = sequence.rate;
        let transitions_by_from: HashMap<&str, Vec<&Transition>> = if track.transitions.is_empty() {
            HashMap::new()
        } else {
            let mut map: HashMap<&str, Vec<&Transition>> =
                HashMap::with_capacity(track.transitions.len());
            for transition in &track.transitions {
                map.entry(transition.from.as_str())
                    .or_default()
                    .push(transition);
            }
            map
        };
        let mut previous: Option<&Clip> = None;
        for clip in &track.clips {
            if clip.start.is_negative() || !clip.duration.is_positive() {
                self.error(
                    "clip.time",
                    &clip.id,
                    format!(
                        "clip `{}` needs a non-negative start and a positive duration",
                        clip.id
                    ),
                );
            }
            if !rate.is_aligned(clip.start) || !rate.is_aligned(clip.duration) {
                self.error(
                    "clip.misaligned",
                    &clip.id,
                    format!("clip `{}` does not start and end on {rate} frames", clip.id),
                );
            }
            if let Some(previous) = previous
                && clip.start < previous.end()
            {
                self.error(
                    "clip.overlap",
                    &clip.id,
                    format!(
                        "clip `{}` overlaps `{}` on track {}",
                        clip.id, previous.id, track.id
                    ),
                );
            }
            previous = Some(clip);
            let outgoing = transitions_by_from
                .get(clip.id.as_str())
                .map_or(&[][..], Vec::as_slice);
            self.clip(sequence, track, clip, outgoing);
        }
        self.transitions(sequence, track);
    }

    /// A picture clip's masks: unique names, outlines that enclose
    /// something, and properties from the catalog; and the masks its
    /// effects (and the transitions out of it) read are its own.
    fn masks(&mut self, track: &Track, clip: &Clip, outgoing: &[&Transition]) {
        let id = &clip.id;
        if !clip.masks.is_empty() && track.kind != TrackKind::Video {
            self.error(
                "mask.domain",
                id,
                format!("clip `{id}`: only pictures carry masks"),
            );
        }
        let mut names = HashSet::new();
        for mask in &clip.masks {
            let name = &mask.name;
            if !names.insert(name.as_str()) {
                self.error(
                    "mask.duplicate",
                    id,
                    format!("clip `{id}` has two masks named `{name}`"),
                );
            }
            if let Some(problem) = mask.shape.problem() {
                self.error(
                    "mask.shape",
                    id,
                    format!("clip `{id}` mask `{name}`: {problem}"),
                );
            }
            for (key, param) in &mask.params {
                match self.catalog.mask_prop(key) {
                    None => self.error(
                        "param.unknown",
                        id,
                        format!("clip `{id}` mask `{name}` has no property `{key}`"),
                    ),
                    Some(def) => {
                        if let Err(message) = def.check(param) {
                            self.error(
                                "param.invalid",
                                id,
                                format!("clip `{id}` mask `{name}`: {message}"),
                            );
                        }
                    }
                }
            }
        }
        if clip.effects.is_empty() && outgoing.is_empty() {
            return;
        }
        let uses = clip
            .effects
            .iter()
            .map(|effect| (id, &effect.fx, &effect.params))
            .chain(outgoing.iter().map(|t| (&t.id, &t.fx, &t.params)));
        for (owner, fx, params) in uses.collect::<Vec<_>>() {
            let Some(def) = self.catalog.fx(fx.as_str()) else {
                continue;
            };
            for (key, param) in params {
                let named = match (def.find(key), param) {
                    (Some(param_def), Param::Static(Value::Text(named)))
                        if param_def.ty == ParamType::Mask && !named.is_empty() =>
                    {
                        named
                    }
                    _ => continue,
                };
                if clip.mask(named).is_none() {
                    self.error(
                        "mask.read",
                        owner,
                        format!("`{owner}` {fx}: `{key}` names `{named}`, which is not a mask of clip `{id}`"),
                    );
                }
            }
        }
    }

    fn clip(&mut self, sequence: &Sequence, track: &Track, clip: &Clip, outgoing: &[&Transition]) {
        self.angle(track, clip);
        self.masks(track, clip, outgoing);
        let id = &clip.id;
        let domain = track.kind.domain();
        match (&clip.content, domain) {
            (Content::Caption { text }, None) => {
                if text.trim().is_empty() {
                    self.warning("clip.caption", id, format!("caption `{id}` is empty"));
                }
            }
            (Content::Caption { .. }, Some(_)) | (_, None) => self.error(
                "clip.domain",
                id,
                format!(
                    "clip `{id}`: subtitle tracks hold captions only, and captions belong on subtitle tracks"
                ),
            ),
            (Content::Media { media, .. }, Some(domain)) => match self.project.media(media.as_str()) {
                None => self.out.push(
                    Diagnostic::error("ref.missing", format!("clip `{id}` uses unknown media `{media}`"))
                        .entity(id)
                        .missing(MissingKind::Media, media.as_str()),
                ),
                Some(found) => {
                    if !found.supports(domain) {
                        self.error(
                            "clip.domain",
                            id,
                            format!(
                                "clip `{id}` is on {} track {} but media `{media}` has no {} stream",
                                domain.name(),
                                track.id,
                                domain.name()
                            ),
                        );
                    }
                    self.source_bounds(clip, found.duration);
                }
            },
            (Content::Sequence { sequence: nested, .. }, Some(_)) => {
                if nested == &sequence.id {
                    self.error("sequence.cycle", id, format!("clip `{id}` nests its own sequence"));
                } else if let Some(found) = self.project.sequence(nested.as_str()) {
                    if !found.is_procedural(self.project) {
                        self.source_bounds(clip, found.duration());
                    }
                } else {
                    self.error(
                        "ref.missing",
                        id,
                        format!("clip `{id}` uses unknown sequence `{nested}`"),
                    );
                }
            }
            (
                Content::Generator {
                    fx,
                    version,
                    params,
                },
                Some(domain),
            ) => {
                self.fx_params(id, (fx, *version), FxKind::Generator, domain, params);
            }
        }
        match domain {
            Some(domain) => {
                if let Some(Param::Static(Value::Text(text))) = clip.props.get("path")
                    && !text.is_empty()
                    && let Err(problem) = crate::path::parse_path_points(text)
                {
                    self.error("param.invalid", &clip.id, format!("`path`: {problem}"));
                }
                for (name, param) in &clip.props {
                    match self.catalog.prop(domain, name) {
                        None => {
                            let hint = crate::catalog::suggest_param(
                                name,
                                self.catalog.props(domain).iter().map(|d| d.name.as_str()),
                            )
                            .map(|s| format!("; did you mean `{s}`?"))
                            .unwrap_or_default();
                            self.error(
                                "param.unknown",
                                id,
                                format!(
                                    "clip `{id}` has no {} property `{name}`{hint}",
                                    domain.name()
                                ),
                            );
                        }
                        Some(def) => {
                            if let Err(message) = def.check(param) {
                                self.error("param.invalid", id, format!("clip `{id}`: {message}"));
                            }
                        }
                    }
                }
                self.semantic_clip_warnings(sequence, clip);
                for effect in &clip.effects {
                    self.fx_params(
                        id,
                        (&effect.fx, effect.version),
                        FxKind::Effect,
                        domain,
                        &effect.params,
                    );
                    if effect.fx == crate::SHAPE_OUTLINE {
                        if !matches!(&clip.content, Content::Generator { fx, .. } if fx == "shape")
                        {
                            self.error(
                                "shape.outline",
                                id,
                                format!("`{id}`: `{}` goes on a `gen=shape` clip", effect.fx),
                            );
                        }
                        let path = matches!(effect.params.get("kind"), Some(Param::Static(Value::Enum(kind))) if kind == "path");
                        if let (true, Some(Param::Static(Value::Text(points)))) =
                            (path, effect.params.get("points"))
                            && crate::path::parse_points(points)
                                .is_ok_and(|points| points.len() < 3)
                        {
                            self.error(
                                    "param.invalid",
                                    id,
                                    format!("`{id}`: an outline's `points` need at least three to hold an area"),
                                );
                        }
                    }
                }
            }
            None if !clip.props.is_empty() || !clip.effects.is_empty() => self.error(
                "clip.domain",
                id,
                format!("caption `{id}` cannot carry properties or effects"),
            ),
            None => {}
        }
    }

    fn source_bounds(&mut self, clip: &Clip, available: Time) {
        let Some((source_in, source_out)) = clip.source_range() else {
            return;
        };
        if source_in.is_negative() || source_out > available {
            self.error(
                "clip.source_range",
                &clip.id,
                format!(
                    "clip `{}` uses source {source_in}–{source_out} but its source is {available} long",
                    clip.id
                ),
            );
        }
    }

    fn fx_params(
        &mut self,
        owner: &Id,
        (fx, version): (&Id, u32),
        kind: FxKind,
        domain: Domain,
        params: &Params,
    ) {
        let Some(def) = self.catalog.fx(fx.as_str()) else {
            self.error(
                "fx.unknown",
                owner,
                format!(
                    "`{owner}`: {}",
                    crate::catalog::unknown(kind.name(), fx.as_str())
                ),
            );
            return;
        };
        if let Err(message) = def.reads(version) {
            self.error("fx.version", owner, format!("`{owner}`: {message}"));
            return;
        }
        if version < def.version {
            self.warning(
                "fx.version_older",
                owner,
                format!(
                    "`{owner}` names `{fx}@{version}`, which this Gauge draws as `{fx}@{}`",
                    def.version
                ),
            );
        }
        if def.kind != kind || def.domain != domain {
            self.error(
                "fx.kind",
                owner,
                format!(
                    "`{owner}` needs a {} {}, but `{fx}` is a {} {}",
                    domain.name(),
                    kind.name(),
                    def.domain.name(),
                    def.kind.name()
                ),
            );
            return;
        }
        for (name, param) in params {
            match def.find(name) {
                None => {
                    let hint = crate::catalog::suggest_param(
                        name,
                        def.params.iter().map(|p| p.name.as_str()),
                    )
                    .map(|s| format!("; did you mean `{s}`?"))
                    .unwrap_or_default();
                    self.error(
                        "param.unknown",
                        owner,
                        format!("`{fx}` has no parameter `{name}`{hint}"),
                    );
                }
                Some(param_def) => {
                    if let Err(message) = param_def.check(param) {
                        self.error("param.invalid", owner, format!("`{owner}` {fx}: {message}"));
                    }
                }
            }
        }
        let has_inline_code = matches!(
            params.get("code"),
            Some(Param::Static(Value::Text(s))) if !s.trim().is_empty()
        );
        let wants_transition = fx.as_str() == "kernel.transition";
        let op_name = match params.get("op") {
            Some(Param::Static(Value::Enum(s) | Value::Text(s))) => s.as_str(),
            _ => "map",
        };
        let wants_surface = fx.as_str() == "kernel.fx" && op_name == "surface";
        let is_dsl_op = wants_transition
            || (fx.as_str() == "kernel.fx" && matches!(op_name, "map" | "surface"));
        if is_dsl_op
            && !has_inline_code
            && let Some(Param::Static(Value::Text(stdlib_id))) = params.get("stdlib")
        {
            let trimmed = stdlib_id.trim();
            if !trimmed.is_empty() {
                match crate::kernel_stdlib::get(trimmed) {
                    None => {
                        let hint = crate::catalog::nearest(
                            trimmed,
                            crate::kernel_stdlib::ALL
                                .iter()
                                .filter(|entry| {
                                    if wants_transition {
                                        entry.kind
                                            == crate::kernel_stdlib::KernelStdlibKind::Transition
                                    } else if wants_surface {
                                        entry.kind
                                            == crate::kernel_stdlib::KernelStdlibKind::Surface
                                    } else {
                                        matches!(
                                            entry.kind,
                                            crate::kernel_stdlib::KernelStdlibKind::Optics
                                                | crate::kernel_stdlib::KernelStdlibKind::Effect
                                        )
                                    }
                                })
                                .map(|entry| entry.id),
                        )
                        .map(|s| format!("; did you mean `{s}`?"))
                        .unwrap_or_default();
                        self.error(
                            "kernel.stdlib_unknown",
                            owner,
                            format!("`{owner}` {fx}: unknown kernel stdlib `{trimmed}`{hint}"),
                        );
                    }
                    Some(entry) => {
                        let is_transition_kernel =
                            entry.kind == crate::kernel_stdlib::KernelStdlibKind::Transition;
                        let is_surface_kernel =
                            entry.kind == crate::kernel_stdlib::KernelStdlibKind::Surface;
                        if wants_transition && !is_transition_kernel {
                            self.error(
                                "kernel.stdlib_kind",
                                owner,
                                format!(
                                    "`{owner}` `kernel.transition` cannot use {} stdlib `{trimmed}`; use `kernel.fx@1` instead",
                                    entry.kind.name()
                                ),
                            );
                        } else if fx.as_str() == "kernel.fx" && is_transition_kernel {
                            self.error(
                                "kernel.stdlib_kind",
                                owner,
                                format!(
                                    "`{owner}` `kernel.fx` cannot use transition stdlib `{trimmed}`; use `kernel.transition@1` instead",
                                ),
                            );
                        } else if fx.as_str() == "kernel.fx" && is_surface_kernel && !wants_surface
                        {
                            self.error(
                                "kernel.stdlib_kind",
                                owner,
                                format!(
                                    "`{owner}` `kernel.fx` surface stdlib `{trimmed}` requires `op=surface` on a `gen=mesh` clip",
                                ),
                            );
                        } else if wants_surface && !is_surface_kernel {
                            self.error(
                                "kernel.stdlib_kind",
                                owner,
                                format!(
                                    "`{owner}` `kernel.fx` with `op=surface` cannot use {} stdlib `{trimmed}`; use a `surface.*` stdlib or inline Surface DSL `code`",
                                    entry.kind.name()
                                ),
                            );
                        }
                    }
                }
            }
        }
    }

    /// Dimensional (Buckingham Π-group) and unit-consistency semantic warnings for a clip.
    ///
    /// Catches parameter combinations that parse cleanly but degenerate visually (e.g., dot radius
    /// exceeding cell spacing and collapsing a `dots` pattern into a solid fill, or overly thick
    /// 3D silhouette ink).
    fn semantic_clip_warnings(&mut self, sequence: &Sequence, clip: &Clip) {
        let id = &clip.id;
        if clip.physics() == crate::Physics::Cloth
            && !matches!(&clip.content, Content::Generator { fx, .. } if fx == "mesh")
        {
            self.warning(
                "physics.cloth_no_mesh",
                id,
                format!(
                    "clip `{id}`: `physics=cloth` requires a `gen=mesh` clip (e.g. `gen=mesh@1` with `kind=grid`, `geo`, or a `.glb` `file`)"
                ),
            );
        }
        if let Content::Generator { fx, params, .. } = &clip.content
            && fx == "mesh"
            && let Some(Param::Static(Value::Text(geo_json))) = params.get("geo")
            && !geo_json.trim().is_empty()
        {
            match gauge_geom::graph::GeoGraphSpec::parse_json(geo_json)
                .and_then(|spec| spec.validate())
            {
                Ok(()) => {}
                Err(err) => {
                    self.error(
                        "mesh.invalid_geo_graph",
                        id,
                        format!("clip `{id}`: invalid `geo` DAG: {err}"),
                    );
                }
            }
        }
        if let Content::Generator { fx, params, .. } = &clip.content
            && fx == "shape"
        {
            let def = self.catalog.fx("shape");
            let static_num = |name: &str| -> Option<f64> {
                match params.get(name) {
                    Some(Param::Static(Value::Number(n))) => Some(*n),
                    Some(_) => None,
                    None => def
                        .and_then(|d| d.find(name))
                        .and_then(|p| p.default.as_number()),
                }
            };
            let shape_kind = match params.get("kind") {
                Some(Param::Static(Value::Enum(k))) => k.as_str(),
                _ => "rect",
            };
            let aspect = f64::from(sequence.width) / f64::from(sequence.height.max(1));
            if shape_kind == "rect"
                && aspect >= 1.15
                && let (Some(w), Some(h)) = (static_num("width"), static_num("height"))
                && h >= 0.98
                && (0.95..=1.05).contains(&w)
                && !clip.props.contains_key("scale")
            {
                let full_w = (aspect * 1000.0).round() / 1000.0;
                self.warning(
                    "shape.pillarbox",
                    id,
                    format!(
                        "clip `{id}`: `gen=shape@1` `width={w}` is in frame-height units (1.0 = square), leaving side pillarboxes on {}x{}; set `width={full_w}` for a full-bleed background",
                        sequence.width, sequence.height
                    ),
                );
            }
            let fill_kind = match params.get("fill_kind") {
                Some(Param::Static(Value::Enum(k))) => k.as_str(),
                _ => "solid",
            };
            if matches!(fill_kind, "dots" | "grid" | "triangles" | "checker") {
                let c1 = params.get("fill").and_then(|p| match p {
                    Param::Static(Value::Color(c)) => Some(*c),
                    _ => None,
                });
                let c2 = params.get("fill_2").and_then(|p| match p {
                    Param::Static(Value::Color(c)) => Some(*c),
                    _ => None,
                });
                if let (Some(a), Some(b)) = (c1, c2)
                    && a == b
                {
                    self.warning(
                        "pattern.same_color",
                        id,
                        format!(
                            "clip `{id}` has `fill_kind={fill_kind}` with identical `fill` and `fill_2`, so the pattern is invisible"
                        ),
                    );
                }
            }
            if let (Some(cell), Some(line)) = (static_num("fill_cell"), static_num("fill_line"))
                && cell > 0.0
                && line > 0.0
            {
                let suggested = ((cell * 0.28) * 1000.0).round() / 1000.0;
                match fill_kind {
                    "dots" => {
                        let pi_diam = (2.0 * line) / cell;
                        if pi_diam >= std::f64::consts::SQRT_2 {
                            self.warning(
                                "pattern.occluded",
                                id,
                                format!(
                                    "clip `{id}`: `fill_line={line}` (frame-height radius) >= 0.707*`fill_cell` ({cell}); dots completely cover the background into a solid color (try `fill_line={suggested}` or `fill_line=0.28cell`)"
                                ),
                            );
                        } else if pi_diam >= 1.0 {
                            self.warning(
                                "pattern.overlap",
                                id,
                                format!(
                                    "clip `{id}`: dot diameter `2*fill_line` ({:.4}) >= `fill_cell` ({cell}); adjacent dots touch/overlap (try `fill_line={suggested}` or `fill_line=0.28cell`)",
                                    2.0 * line
                                ),
                            );
                        }
                    }
                    "grid" => {
                        if line >= cell {
                            let grid_sugg = ((cell * 0.12) * 1000.0).round() / 1000.0;
                            self.warning(
                                "pattern.occluded",
                                id,
                                format!(
                                    "clip `{id}`: `fill_line={line}` >= `fill_cell={cell}`; grid lines fill every cell into a solid color (try `fill_line={grid_sugg}` or `fill_line=0.12cell`)"
                                ),
                            );
                        }
                    }
                    "triangles" => {
                        let pi_diam = (2.0 * line) / cell;
                        if pi_diam >= 1.5 {
                            self.warning(
                                "pattern.occluded",
                                id,
                                format!(
                                    "clip `{id}`: `fill_line={line}` is too large for `fill_cell={cell}`; triangles overwhelm the background (try `fill_line={suggested}` or `fill_line=0.28cell`)"
                                ),
                            );
                        } else if pi_diam >= 1.0 {
                            self.warning(
                                "pattern.overlap",
                                id,
                                format!(
                                    "clip `{id}`: triangle motif `2*fill_line` ({:.4}) >= `fill_cell` ({cell}); motifs overlap (try `fill_line={suggested}` or `fill_line=0.28cell`)",
                                    2.0 * line
                                ),
                            );
                        }
                    }
                    _ => {}
                }
            }
        }
        if let Some(Param::Static(Value::Number(ink))) = clip.props.get("ink")
            && *ink >= 0.08
        {
            self.warning(
                "ink.too_thick",
                id,
                format!(
                    "clip `{id}`: `ink={ink}` (in frame heights) is very thick and will swamp the 3D silhouette (typical cel ink is 0.003–0.015)"
                ),
            );
        }
    }

    fn transitions(&mut self, sequence: &Sequence, track: &Track) {
        if track.transitions.is_empty() {
            return;
        }
        let mut clip_indices: HashMap<&str, usize> = HashMap::with_capacity(track.clips.len());
        for (index, clip) in track.clips.iter().enumerate() {
            clip_indices.entry(clip.id.as_str()).or_insert(index);
        }
        let mut cuts = HashSet::new();
        let mut incoming: HashMap<&Id, (Time, &Id)> = HashMap::new();
        let mut outgoing: HashMap<&Id, (Time, &Id)> = HashMap::new();
        for transition in &track.transitions {
            let id = &transition.id;
            let from = clip_indices.get(transition.from.as_str()).copied();
            let to = clip_indices.get(transition.to.as_str()).copied();
            let (Some(from), Some(to)) = (from, to) else {
                self.error(
                    "transition.ref",
                    id,
                    format!(
                        "transition `{id}` joins `{}` and `{}`, which are not both on track {}",
                        transition.from, transition.to, track.id
                    ),
                );
                continue;
            };
            let (from, to) = (&track.clips[from], &track.clips[to]);
            if from.end() != to.start {
                self.error(
                    "transition.not_adjacent",
                    id,
                    format!(
                        "transition `{id}` needs `{}` to end where `{}` starts",
                        from.id, to.id
                    ),
                );
                continue;
            }
            if !cuts.insert((&from.id, &to.id)) {
                self.error(
                    "transition.duplicate",
                    id,
                    format!(
                        "the cut between `{}` and `{}` has two transitions",
                        from.id, to.id
                    ),
                );
            }
            let Some(domain) = track.kind.domain() else {
                self.error(
                    "transition.domain",
                    id,
                    "subtitle tracks have no transitions".into(),
                );
                continue;
            };
            self.fx_params(
                id,
                (&transition.fx, transition.version),
                FxKind::Transition,
                domain,
                &transition.params,
            );
            if !transition.duration.is_positive() || !sequence.rate.is_aligned(transition.duration)
            {
                self.error(
                    "transition.time",
                    id,
                    format!("transition `{id}` must last a positive number of frames"),
                );
                continue;
            }
            let (before, after) = transition.split_at_cut(sequence.rate);
            if before > from.duration || after > to.duration {
                self.error(
                    "transition.too_long",
                    id,
                    format!("transition `{id}` is longer than the clips it joins"),
                );
            }
            outgoing.entry(&from.id).or_insert((before, id));
            incoming.entry(&to.id).or_insert((after, id));
            let (head, tail) = (self.head_handle(to), self.tail_handle(from));
            if head.is_some_and(|handle| handle < before)
                || tail.is_some_and(|handle| handle < after)
            {
                let message = self.short_handles(sequence.rate, transition, from, to, head, tail);
                self.error("transition.handles", id, message);
            }
        }
        for clip in &track.clips {
            if let (Some(&(in_after, in_id)), Some(&(out_before, out_id))) =
                (incoming.get(&clip.id), outgoing.get(&clip.id))
                && in_after + out_before > clip.duration
            {
                self.error(
                    "transition.overlap",
                    out_id,
                    format!(
                        "transitions `{in_id}` and `{out_id}` overlap on clip `{}`",
                        clip.id
                    ),
                );
            }
        }
    }

    /// What to say of a transition that plays media its clips do not have:
    /// which side is short and by how much, in frames, and the lines that
    /// would give it what it needs. `head` is the media `to` has before its
    /// first frame and `tail` what `from` has after its last, where they are
    /// media at all.
    fn short_handles(
        &self,
        rate: Rate,
        transition: &Transition,
        from: &Clip,
        to: &Clip,
        head: Option<Time>,
        tail: Option<Time>,
    ) -> String {
        let id = &transition.id;
        let frames = |time: Time| rate.frames_floor(time).max(0);
        let count = |frames: i64| match frames {
            1 => "1 frame".to_owned(),
            frames => format!("{frames} frames"),
        };
        let (before, after) = transition.split_at_cut(rate);
        let (before, after, whole) = (frames(before), frames(after), frames(transition.duration));
        // A clip that is not media has all it could be asked for.
        let (head, tail) = (head.map(frames), tail.map(frames));
        let mut short = Vec::new();
        let mut fixes = Vec::new();
        if let Some(head) = head.filter(|head| *head < before) {
            short.push(format!(
                "plays {} of `{}` from before its first, where its media has {head}",
                count(before),
                to.id
            ));
            // Later frames of the same media, in the same place.
            let more = before - head;
            if self.tail_handle(to).is_none_or(|room| frames(room) >= more) {
                fixes.push(format!(
                    "`slip {} +{more}f` first, to play it from later in its media",
                    to.id
                ));
            }
        }
        if let Some(tail) = tail.filter(|tail| *tail < after) {
            short.push(format!(
                "plays {} of `{}` from after its last, where its media has {tail}",
                count(after),
                from.id
            ));
            let more = after - tail;
            if self
                .head_handle(from)
                .is_none_or(|room| frames(room) >= more)
            {
                fixes.push(format!(
                    "`slip {} -{more}f` first, to play it from earlier in its media",
                    from.id
                ));
            }
        }
        let (head, tail) = (head.unwrap_or(i64::MAX), tail.unwrap_or(i64::MAX));
        // The longest it can be where it is, and the ends that have room
        // for all of it.
        let fits = match transition.align {
            Align::Start => tail,
            Align::End => head,
            Align::Center => head
                .saturating_mul(2)
                .saturating_add(1)
                .min(tail.saturating_mul(2)),
        };
        // Said of the transition, not as a line: one refused as it was added
        // is not there to be set.
        if (2..whole).contains(&fits) {
            fixes.push(format!("give it `dur={fits}f`, which is what there is"));
        }
        if transition.align != Align::Start && tail >= whole {
            fixes.push("give it `align=start`, to play all of it after the cut".to_owned());
        }
        if transition.align != Align::End && head >= whole {
            fixes.push("give it `align=end`, to play all of it before the cut".to_owned());
        }
        let fixes = match fixes.as_slice() {
            [] => "shorten it, or trim the clips so their media has more".to_owned(),
            fixes => fixes.join("; or "),
        };
        format!(
            "transition `{id}` from `{}` to `{}` {}: {fixes}",
            from.id,
            to.id,
            short.join(" and ")
        )
    }

    fn source_length(&self, clip: &Clip) -> Option<Time> {
        match &clip.content {
            Content::Media { media, .. } => self.project.media(media.as_str()).map(|m| m.duration),
            Content::Sequence { sequence, .. } => self
                .project
                .sequence(sequence.as_str())
                .filter(|seq| !seq.is_procedural(self.project))
                .map(Sequence::duration),
            Content::Generator { .. } | Content::Caption { .. } => None,
        }
    }

    /// Unused source available before the clip's first frame, in timeline
    /// time. `None` means unlimited.
    fn head_handle(&self, clip: &Clip) -> Option<Time> {
        let length = self.source_length(clip)?;
        let (source_in, source_out) = clip.source_range()?;
        let handle = if clip.speed().is_reverse() {
            length - source_out
        } else {
            source_in
        };
        Some(clip.time_before(handle))
    }

    fn tail_handle(&self, clip: &Clip) -> Option<Time> {
        let length = self.source_length(clip)?;
        let (source_in, source_out) = clip.source_range()?;
        let handle = if clip.speed().is_reverse() {
            source_in
        } else {
            length - source_out
        };
        Some(clip.time_after(handle))
    }

    /// An angle is a track of the sequence the clip holds, of the kind the clip plays on.
    fn angle(&mut self, track: &Track, clip: &Clip) {
        let Some(angle) = &clip.angle else {
            return;
        };
        let id = &clip.id;
        let problem = match &clip.content {
            Content::Sequence { sequence, .. } => match self.project.sequence(sequence.as_str()) {
                Some(nested) => match nested.track(angle.as_str()) {
                    Some(found) if found.kind == track.kind => None,
                    Some(_) => Some(format!(
                        "clip `{id}`: `{angle}` of `{sequence}` is not the kind of track it plays on"
                    )),
                    None => Some(format!("clip `{id}`: `{sequence}` has no track `{angle}`")),
                },
                None => None,
            },
            _ => Some(format!("clip `{id}` holds no sequence to show one track of")),
        };
        if let Some(problem) = problem {
            self.error("clip.angle", id, problem);
        }
    }

    fn nesting(&mut self) {
        let project = self.project;
        let children: HashMap<&str, Vec<&str>> = project
            .sequences
            .iter()
            .map(|sequence| {
                let nested = sequence
                    .tracks
                    .iter()
                    .flat_map(|t| &t.clips)
                    .filter_map(|c| match &c.content {
                        Content::Sequence { sequence, .. } => Some(sequence.as_str()),
                        _ => None,
                    })
                    .collect();
                (sequence.id.as_str(), nested)
            })
            .collect();
        // O(V + E) memoized reachability: report only sequences that actually reach themselves.
        fn can_reach<'a>(
            node: &'a str,
            target: &'a str,
            children: &HashMap<&'a str, Vec<&'a str>>,
            visited: &mut HashSet<&'a str>,
        ) -> bool {
            let Some(next) = children.get(node) else {
                return false;
            };
            for &child in next {
                if child == target {
                    return true;
                }
                if visited.insert(child) && can_reach(child, target, children, visited) {
                    return true;
                }
            }
            false
        }
        let mut visited = HashSet::new();
        for sequence in &project.sequences {
            visited.clear();
            if can_reach(
                sequence.id.as_str(),
                sequence.id.as_str(),
                &children,
                &mut visited,
            ) {
                self.error(
                    "sequence.cycle",
                    &sequence.id,
                    format!("sequence `{}` contains itself through nesting", sequence.id),
                );
            }
        }
    }

    fn links(&mut self) {
        let mut groups = HashMap::<&Id, Vec<&Id>>::new();
        for sequence in &self.project.sequences {
            for clip in sequence.tracks.iter().flat_map(|t| &t.clips) {
                if let Some(link) = &clip.link {
                    groups.entry(link).or_default().push(&sequence.id);
                }
            }
        }
        for (link, sequences) in groups {
            if sequences.len() < 2 {
                self.warning(
                    "link.single",
                    link,
                    format!("link group `{link}` has one clip"),
                );
            }
            if sequences.windows(2).any(|pair| pair[0] != pair[1]) {
                self.error(
                    "link.sequences",
                    link,
                    format!("link group `{link}` spans sequences"),
                );
            }
        }
    }
}

/// The track kind a content type may be placed on.
pub fn accepts(kind: TrackKind, content: &Content) -> bool {
    matches!(
        (kind, content),
        (TrackKind::Subtitle, Content::Caption { .. })
            | (
                TrackKind::Video | TrackKind::Audio,
                Content::Media { .. } | Content::Sequence { .. } | Content::Generator { .. }
            )
    )
}
