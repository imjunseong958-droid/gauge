//! Building the timeline view ([`TimelineView`]) editor snapshots carry:
//! parameter definitions as [`ViewParamDef`]s (their defaults JSON), and
//! values as [`ViewParam`]s.

use crate::{
    TimelineView, ViewClip, ViewEffect, ViewKey, ViewMarker, ViewMask, ViewOutline, ViewOutlineKey,
    ViewParam, ViewParamDef, ViewSequence, ViewSource, ViewSpeedKey, ViewTake, ViewTrack,
    ViewTrackKind, ViewTransition, ViewWarp, ViewWarpKnot,
};
use gauge_model::{
    Catalog, Clip, Content, Domain, Effect, FxKind, Mask, MaskMode, MaskShape, Media, Param,
    ParamDef, ParamType, Params, Project, Rate, Sequence, Speed, Time, TimeWarp, Track, TrackKind,
    Value, WarpInterp,
};
use serde_json::{json, Value as Json};
use std::collections::BTreeMap;

/// The view as the JSON a snapshot carries, with keys in canonical sorted order so
/// `StateSnapshot::timeline` serializes identically regardless of `serde_json/preserve_order`.
pub(crate) fn to_json(view: &TimelineView) -> Json {
    let mut value = serde_json::to_value(view).unwrap_or_default();
    gauge_protocol::canonicalize_json(&mut value);
    value
}

/// [`timeline_view_for_with_catalog`] with each source's takes and the cast and styles it shows.
pub(crate) fn timeline_with_takes_for(
    project: &Project,
    catalog: &Catalog,
    directory: &std::path::Path,
    sequence: Option<&str>,
) -> TimelineView {
    let mut view = timeline_view_for_with_catalog(project, catalog, sequence);
    for (source, media) in view.sources.iter_mut().zip(&project.media) {
        source.takes = gauge_engine::recipe::takes::listed(directory, media)
            .into_iter()
            .map(|(number, path, chosen)| ViewTake {
                number,
                path,
                chosen,
            })
            .collect();
        let (cast, styles) = gauge_engine::recipe::cast::named_by(media);
        source.shows = [cast, styles].concat();
    }
    view
}

/// The most points a signal's curve is sent as: a long clip is read every few frames.
const SIGNAL_POINTS: usize = 512;

/// The timeline view of `project`'s `sequence` (or its first sequence when `None`), without takes.
pub fn timeline_view_for(project: &Project, sequence: Option<&str>) -> TimelineView {
    timeline_view_for_with_catalog(project, Catalog::bundled(), sequence)
}

/// [`timeline_view_for`] using an explicit project-scoped `catalog`.
pub fn timeline_view_for_with_catalog(
    project: &Project,
    catalog: &Catalog,
    sequence: Option<&str>,
) -> TimelineView {
    let mut view = TimelineView {
        name: project.name.clone(),
        sources: project.media.iter().map(source_view).collect(),
        sequences: project.sequences.iter().map(sequence_view).collect(),
        properties: clip_properties(),
        mask_properties: catalog.mask_props().iter().map(param_def_view).collect(),
        mask_modes: MaskMode::ALL.map(|mode| mode.name().to_owned()).into(),
        generators: catalog
            .all()
            .filter(|def| def.kind == FxKind::Generator)
            .map(|def| {
                let params = def.params.iter().map(param_def_view).collect();
                (def.id.to_string(), params)
            })
            .collect(),
        fps: 30.0,
        ..TimelineView::default()
    };
    let Some(sequence) = sequence
        .and_then(|id| project.sequence(id))
        .or_else(|| project.sequences.first())
    else {
        return view;
    };
    let rate = sequence.rate;
    view.sequence = Some(sequence.id.as_str().to_owned());
    view.fps = rate.fps();
    view.rate = Some(rate.to_string());
    view.drop_frame = Some(sequence.drop_frame);
    view.sample_rate = Some(sequence.sample_rate);
    view.width = Some(sequence.width);
    view.height = Some(sequence.height);
    view.start = Some(sequence.start.seconds());
    view.duration = sequence.duration().seconds();
    view.world = sequence.world.as_ref().map(world_view);
    view.tracks = sequence
        .tracks
        .iter()
        .map(|track| track_view(project, catalog, sequence, track))
        .collect();
    view.markers = sequence
        .markers
        .iter()
        .map(|marker| ViewMarker {
            id: marker.id.as_str().to_owned(),
            time: marker.at.seconds(),
            frame: frames(rate, marker.at),
            duration: marker.duration.seconds(),
            label: marker.name.clone(),
            color: marker.color.map(|color| color.name().to_owned()),
            note: marker.note.clone(),
        })
        .collect();
    view
}

fn world_view(world: &gauge_model::World) -> crate::ViewWorld {
    use gauge_model::time::FLICKS_PER_SECOND;
    let to_sec = |f: i64| f as f64 / FLICKS_PER_SECOND as f64;
    let op_view = |op: &gauge_model::OutputKernelOp| crate::ViewOutputKernelOp {
        id: op.id.clone(),
        kind: op.kind.clone(),
        op: op.op.clone(),
        code: op.code.clone(),
        asset_path: op.asset_path.clone(),
        params: op.params.clone(),
        mix: op.mix,
        opacity: op.opacity,
        blend: op.blend.clone(),
        enabled: op.enabled,
    };
    let output = world.output.as_deref().map(|out| crate::ViewOutputGraph {
        cuts: out
            .cuts
            .iter()
            .map(|c| crate::ViewObserverCut {
                id: c.id.clone(),
                observer_id: c.observer_id.clone(),
                layer: c.layer,
                out_start: to_sec(c.out_start_flicks),
                duration: to_sec(c.duration_flicks),
                world_start: to_sec(c.world_start_flicks),
                time_scale: c.time_scale,
                audio_observer_id: c.audio_observer_id.clone(),
                audio_offset: to_sec(c.audio_offset_flicks),
                transition: c.transition.clone(),
                transition_duration: to_sec(c.transition_flicks),
                blend: c.blend.clone(),
                opacity: c.opacity,
            })
            .collect(),
        optical_ops: out.optical_ops.iter().map(op_view).collect(),
        audio_ops: out.audio_ops.iter().map(op_view).collect(),
        overlays: out
            .overlays
            .iter()
            .map(|ov| crate::ViewOutputOverlay {
                id: ov.id.clone(),
                kind: ov.kind.id().to_owned(),
                stage: ov.stage.id().to_owned(),
                z_order: ov.z_order,
                start: to_sec(ov.start_flicks),
                duration: to_sec(ov.duration_flicks),
                text: ov.text.clone(),
                asset_path: ov.asset_path.clone(),
                rect_norm: ov.rect_norm,
                opacity: ov.opacity,
                blend: ov.blend.clone(),
                enabled: ov.enabled,
            })
            .collect(),
        annotations: out.annotations.len(),
    });
    let phys = world.physics.as_deref();
    crate::ViewWorld {
        frame: world.frame.id().to_owned(),
        seconds: world.seconds,
        domains: phys.map_or(0, |p| p.domains.len()),
        sensors: phys.map_or_else(Vec::new, |p| {
            p.sensors.iter().map(|s| s.id.clone()).collect()
        }),
        lights: phys.map_or(0, |p| p.lights.len()),
        media_sources: phys.map_or(0, |p| p.media_sources.len()),
        annotations: phys.map_or(0, |p| p.annotations.len()),
        output,
    }
}

fn source_view(media: &Media) -> ViewSource {
    ViewSource {
        id: media.id.as_str().to_owned(),
        path: media.path.clone(),
        duration: media.duration.seconds(),
        rate: media.rate.to_string(),
        fps: media.rate.fps(),
        has_audio: media.audio.is_some(),
        width: media.video.map(|video| video.width),
        height: media.video.map(|video| video.height),
        channels: media.audio.map(|audio| audio.channels),
        sample_rate: media.audio.map(|audio| audio.sample_rate),
        recipe: media.recipe.clone(),
        steps: media.steps.len(),
        takes: Vec::new(),
        shows: Vec::new(),
    }
}

fn effect_view(catalog: &Catalog, rate: Rate, effect: &Effect) -> ViewEffect {
    ViewEffect {
        fx: effect.fx.as_str().to_owned(),
        version: effect.version,
        enabled: effect.enabled,
        doc: catalog.fx(effect.fx.as_str()).map(|def| def.doc.clone()),
        params: params_json(&effect.params, rate),
    }
}

fn warp_view(warp: &TimeWarp) -> Option<ViewWarp> {
    fn flatten(warp: &TimeWarp, out: &mut Vec<ViewWarpKnot>, before: &mut f64, after: &mut f64) {
        match warp {
            TimeWarp::Identity => {}
            TimeWarp::Piecewise {
                knots,
                before_rate,
                after_rate,
            } => {
                if out.is_empty() {
                    *before = *before_rate;
                }
                *after = *after_rate;
                for knot in knots {
                    let interp = match knot.interp {
                        WarpInterp::Linear => "linear",
                        WarpInterp::Hold => "hold",
                        WarpInterp::QuadEaseIn => "ease_in",
                        WarpInterp::QuadEaseOut => "ease_out",
                        WarpInterp::Smoothstep => "smoothstep",
                    };
                    out.push(ViewWarpKnot {
                        obs: knot.obs.seconds(),
                        world: knot.world.seconds(),
                        interp: interp.to_owned(),
                    });
                }
            }
            TimeWarp::Composed { inner, outer } => {
                flatten(inner, out, before, after);
                flatten(outer, out, before, after);
            }
        }
    }
    let mut knots = Vec::new();
    let mut before_rate = 1.0;
    let mut after_rate = 1.0;
    flatten(warp, &mut knots, &mut before_rate, &mut after_rate);
    (!knots.is_empty()).then_some(ViewWarp {
        knots,
        before_rate,
        after_rate,
    })
}

fn sequence_view(sequence: &Sequence) -> ViewSequence {
    ViewSequence {
        id: sequence.id.as_str().to_owned(),
        name: sequence.name.clone(),
        width: sequence.width,
        height: sequence.height,
        rate: sequence.rate.to_string(),
        fps: sequence.rate.fps(),
        drop_frame: sequence.drop_frame,
        duration: sequence.duration().seconds(),
        color: sequence.color.id().to_owned(),
        metres: sequence.metres,
        warp: sequence.warp.as_ref().and_then(warp_view),
    }
}

/// The properties a clip has by its track's type, `video` and `audio`, as a timeline's
/// `properties` carries them.
fn clip_properties() -> BTreeMap<String, Vec<ViewParamDef>> {
    [Domain::Video, Domain::Audio]
        .into_iter()
        .map(|domain| {
            let defs = Catalog::builtin().props(domain).iter();
            (domain.name().to_owned(), defs.map(param_def_view).collect())
        })
        .collect()
}

fn frames(rate: Rate, time: Time) -> i64 {
    rate.frames_round(time)
}

fn track_view(
    project: &Project,
    catalog: &Catalog,
    sequence: &Sequence,
    track: &Track,
) -> ViewTrack {
    let rate = sequence.rate;
    ViewTrack {
        id: track.id.as_str().to_owned(),
        kind: match track.kind {
            TrackKind::Video => ViewTrackKind::Video,
            TrackKind::Audio => ViewTrackKind::Audio,
            TrackKind::Subtitle => ViewTrackKind::Subtitle,
        },
        enabled: track.enabled,
        locked: track.locked,
        muted: track.muted,
        role: track.role_or_default().map(str::to_owned),
        role_assigned: track.role.is_some(),
        sync_locked: track.sync_locked,
        clips: track
            .clips
            .iter()
            .map(|clip| clip_view(project, catalog, rate, clip))
            .collect(),
        transitions: track
            .transitions
            .iter()
            .map(|transition| {
                let cut = track
                    .clip(transition.from.as_str())
                    .map_or(Time::ZERO, Clip::end);
                let (before, after) = transition.split_at_cut(rate);
                ViewTransition {
                    id: transition.id.as_str().to_owned(),
                    from: transition.from.as_str().to_owned(),
                    to: transition.to.as_str().to_owned(),
                    fx: transition.fx.as_str().to_owned(),
                    version: transition.version,
                    align: transition.align.name().to_owned(),
                    start: (cut - before).seconds(),
                    end: (cut + after).seconds(),
                    duration: transition.duration.seconds(),
                }
            })
            .collect(),
        name: track.name.clone(),
        solo: track.solo,
        params: params_json(&track.params, rate),
        effects: track
            .effects
            .iter()
            .map(|effect| effect_view(catalog, rate, effect))
            .collect(),
    }
}

fn clip_view(project: &Project, catalog: &Catalog, rate: Rate, clip: &Clip) -> ViewClip {
    let mut view = ViewClip {
        id: clip.id.as_str().to_owned(),
        timeline_start: clip.start.seconds(),
        duration: clip.duration.seconds(),
        start_frame: frames(rate, clip.start),
        duration_frames: frames(rate, clip.duration),
        enabled: clip.enabled,
        name: clip.name.clone(),
        link: clip.link.as_ref().map(|link| link.as_str().to_owned()),
        parent: clip
            .parent
            .as_ref()
            .map(|parent| parent.as_str().to_owned()),
        follows: clip
            .follows
            .as_ref()
            .map(|followed| followed.as_str().to_owned()),
        ..ViewClip::default()
    };
    if let Some((source_in, source_out)) = clip.source_range() {
        let speed = clip.speed();
        view.source_in = Some(source_in.seconds());
        view.source_out = Some(source_out.seconds());
        view.speed = Some(speed.average(clip.duration));
        view.speed_ratio = Some(speed.to_string());
        if let Speed::Ramp(ramp) = speed {
            view.speed_keys = ramp
                .keys()
                .iter()
                .map(|key| ViewSpeedKey {
                    at: key.at.seconds(),
                    speed: key.speed.to_string(),
                    interp: key.interp,
                })
                .collect();
        }
        view.reverse = speed.is_reverse();
    }
    let mut params = None;
    match &clip.content {
        Content::Media { media, .. } => {
            view.kind = "media".into();
            view.source_id = Some(media.as_str().to_owned());
            view.source_rate = project
                .media(media.as_str())
                .map(|media| media.rate.to_string());
        }
        Content::Sequence { sequence, .. } => {
            view.kind = "sequence".into();
            view.sequence_id = Some(sequence.as_str().to_owned());
            // By the name it goes by, or its id with none.
            view.name = view.name.take().or_else(|| {
                let nested = project
                    .sequences
                    .iter()
                    .find(|nested| nested.id == *sequence);
                let name = nested
                    .map(|nested| nested.name.trim())
                    .filter(|name| !name.is_empty());
                Some(name.unwrap_or(sequence.as_str()).to_owned())
            });
        }
        Content::Generator {
            fx,
            version,
            params: generator,
        } => {
            view.kind = "generator".into();
            view.fx = Some(fx.as_str().to_owned());
            view.version = Some(*version);
            view.name = view.name.take().or_else(|| match generator.get("text") {
                Some(Param::Static(Value::Text(text))) => Some(text.clone()),
                _ => Some(fx.to_string()),
            });
            // A signal draws nothing, so what there is to show of it is its number: what
            // it comes to along the clip, for an editor to draw as a curve.
            if fx.as_str() == gauge_model::SIGNAL {
                view.signal = signal(generator, rate, clip);
            }
            params = Some(generator);
        }
        Content::Caption { text } => {
            view.kind = "caption".into();
            view.text = Some(text.clone());
            view.name = view.name.take().or_else(|| Some(text.clone()));
        }
    }
    view.props = clip
        .props
        .iter()
        .chain(params.into_iter().flatten())
        .map(|(name, param)| (name.clone(), param_json(param, rate)))
        .collect();
    view.effects = clip
        .effects
        .iter()
        .map(|effect| ViewEffect {
            fx: effect.fx.as_str().to_owned(),
            version: effect.version,
            enabled: effect.enabled,
            doc: catalog.fx(effect.fx.as_str()).map(|def| def.doc.clone()),
            params: params_json(&effect.params, rate),
        })
        .collect();
    view.masks = clip
        .masks
        .iter()
        .map(|mask| mask_view(mask, rate))
        .collect();
    view
}

/// A signal's number on frames along the clip, at most [`SIGNAL_POINTS`] and its last frame.
fn signal(params: &Params, rate: Rate, clip: &Clip) -> Vec<f64> {
    let length = frames(rate, clip.duration).max(1);
    let step = (length as usize).div_ceil(SIGNAL_POINTS).max(1);
    let read = |frame: i64| match params
        .get(gauge_model::SIGNAL_VALUE)
        .map(|value| value.value_at(rate.time_of(frame)))
    {
        Some(Value::Number(number)) if number.is_finite() => {
            (number.clamp(0.0, 1.0) * 1e4).round() / 1e4
        }
        _ => 0.0,
    };
    let mut values: Vec<f64> = (0..length).step_by(step).map(read).collect();
    // Its last frame too, so that the curve ends where the clip does.
    if (length - 1) % step as i64 != 0 {
        values.push(read(length - 1));
    }
    values
}

fn mask_view(mask: &Mask, rate: Rate) -> ViewMask {
    let (outline, keys) = match &mask.shape {
        // Where it starts, as a still outline reads, and its keyframes.
        MaskShape::Moving(keys) => (
            keys.first()
                .map_or_else(ViewOutline::default, |first| outline_view(&first.shape)),
            Some(
                keys.iter()
                    .map(|key| ViewOutlineKey {
                        at: key.at.seconds(),
                        frame: frames(rate, key.at),
                        interp: key.interp.name().into_owned(),
                        outline: outline_view(&key.shape),
                    })
                    .collect(),
            ),
        ),
        still => (outline_view(still), None),
    };
    ViewMask {
        name: mask.name.as_str().to_owned(),
        mode: mask.mode.name().to_owned(),
        inverted: mask.inverted,
        params: params_json(&mask.params, rate),
        outline,
        keys,
    }
}

fn outline_view(shape: &MaskShape) -> ViewOutline {
    match shape {
        MaskShape::Rect(rect) => ViewOutline {
            rect: Some(*rect),
            ..ViewOutline::default()
        },
        MaskShape::Ellipse(ellipse) => ViewOutline {
            ellipse: Some(*ellipse),
            ..ViewOutline::default()
        },
        MaskShape::Polygon {
            points,
            closed,
            soft,
        } => ViewOutline {
            points: Some(points.clone()),
            closed: Some(*closed),
            soft: soft.clone(),
            ..ViewOutline::default()
        },
        MaskShape::Moving(_) => ViewOutline::default(),
    }
}

fn params_json(params: &Params, rate: Rate) -> BTreeMap<String, ViewParam> {
    params
        .iter()
        .map(|(name, param)| (name.clone(), param_json(param, rate)))
        .collect()
}

fn param_def_view(def: &ParamDef) -> ViewParamDef {
    let (options, extensions) = match &def.ty {
        ParamType::Enum(options) => (Some(options.clone()), None),
        ParamType::File(extensions) => (None, Some(extensions.clone())),
        _ => (None, None),
    };
    ViewParamDef {
        name: def.name.clone(),
        kind: def.ty.name().to_owned(),
        default: value_json(&def.default),
        animatable: def.animatable,
        doc: def.doc.clone(),
        min: def.min,
        max: def.max,
        unit: def.unit.clone(),
        options,
        extensions,
    }
}

fn param_json(param: &Param, rate: Rate) -> ViewParam {
    match param {
        Param::Static(value) => ViewParam::Value(value_json(value)),
        // The editor has numbers and keyframes: an expression shows as what it gives at the
        // clip's first frame, and setting it there replaces it.
        Param::Expr(_) => ViewParam::Value(value_json(&param.value_at(Time::ZERO))),
        Param::Animated(keys) => ViewParam::Keyed(
            keys.iter()
                .map(|key| ViewKey {
                    at: key.at.seconds(),
                    frame: frames(rate, key.at),
                    value: value_json(&key.value),
                    interp: key.interp,
                })
                .collect(),
        ),
    }
}

fn value_json(value: &Value) -> Json {
    match value {
        Value::Number(n) => json!(n),
        Value::Bool(b) => json!(b),
        Value::Text(text) | Value::Enum(text) => json!(text),
        Value::Color(color) => json!(color.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timeline_view_exposes_sequence_warp_and_track_mixer_state() {
        let src = r#"gauge 1

sequence main rate=24 size=320x180 audio=48000
  warp knots={0s->0s 1s->0.5s@smoothstep}
  track a1 audio solo=true gain=-3
    fx audio.eq3 low=1.5
    clip fol1 gen=audio.foley@1 at=0s dur=1s
      set material=metal
"#;
        let project = gauge_lang::parse_document(src, Catalog::builtin())
            .expect("parse audio/warp doc")
            .project;
        let view = timeline_view_for_with_catalog(&project, Catalog::builtin(), Some("main"));

        let warp = view.sequences[0]
            .warp
            .as_ref()
            .expect("sequence warp exposed in ViewSequence");
        assert_eq!(warp.knots.len(), 2);

        assert_eq!(view.tracks.len(), 1);
        let a1 = &view.tracks[0];
        assert!(a1.solo);
        assert_eq!(
            a1.params.get("gain").and_then(|p| p.number_at(0.0)),
            Some(-3.0)
        );
        assert_eq!(a1.effects.len(), 1);
        assert_eq!(a1.effects[0].fx, "audio.eq3");

        // JSON round-trip preserves every field cleanly.
        let encoded = serde_json::to_string(&view).expect("serialize TimelineView");
        let decoded: TimelineView =
            serde_json::from_str(&encoded).expect("deserialize TimelineView");
        assert_eq!(decoded, view);
    }
}
