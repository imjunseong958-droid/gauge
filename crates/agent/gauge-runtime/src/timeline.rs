//! Building the project snapshot view ([`TimelineView`]) carried on `WIRE_VERSION = 3`:
//! 4D World + Layer-E OutputGraph summaries, sequences, and media.

use crate::{TimelineView, ViewSequence, ViewSource, ViewTake, ViewWarp, ViewWarpKnot};
use gauge_model::{Catalog, Media, Project, Sequence, TimeWarp, WarpInterp};
use serde_json::Value as Json;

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

/// The timeline view of `project`'s `sequence` (or its first sequence when `None`), without takes.
pub fn timeline_view_for(project: &Project, sequence: Option<&str>) -> TimelineView {
    timeline_view_for_with_catalog(project, Catalog::bundled(), sequence)
}

/// [`timeline_view_for`] using an explicit project-scoped `catalog`.
pub fn timeline_view_for_with_catalog(
    project: &Project,
    _catalog: &Catalog,
    sequence: Option<&str>,
) -> TimelineView {
    let mut view = TimelineView {
        name: project.name.clone(),
        sources: project.media.iter().map(source_view).collect(),
        sequences: project.sequences.iter().map(sequence_view).collect(),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timeline_view_exposes_sequence_warp_and_world_output_graph() {
        let src = r#"gauge 1

sequence main rate=24 size=320x180 audio=48000
  warp knots={0s->0s 1s->0.5s@smoothstep}
  world frame=metric_y_up seconds=2
    output
      cut main observer=cam0 out=0 dur=1411200000 world=0
      optical_op filmic kind=grade.filmic mix=1
      audio_op lim kind=audio.limiter mix=1
      overlay title1 kind=title start=0 dur=705600000 text="Hello"
"#;
        let project = gauge_lang::parse_document(src, Catalog::builtin())
            .expect("parse world/output/warp doc")
            .project;
        let view = timeline_view_for_with_catalog(&project, Catalog::builtin(), Some("main"));

        let warp = view.sequences[0]
            .warp
            .as_ref()
            .expect("sequence warp exposed in ViewSequence");
        assert_eq!(warp.knots.len(), 2);
        assert!(view.has_world_program());
        assert!(view.has_clips());
        assert!(view.output_cut("main").is_some());

        let out = view
            .world
            .as_ref()
            .and_then(|w| w.output.as_ref())
            .expect("world.output exposed in TimelineView");
        assert_eq!(out.cuts.len(), 1);
        assert_eq!(out.optical_ops.len(), 1);
        assert_eq!(out.audio_ops.len(), 1);
        assert_eq!(out.overlays.len(), 1);

        let encoded = serde_json::to_string(&view).expect("serialize TimelineView");
        let decoded: TimelineView =
            serde_json::from_str(&encoded).expect("deserialize TimelineView");
        assert_eq!(decoded, view);
    }
}
