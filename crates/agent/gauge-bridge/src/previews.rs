//! `effect_previews`: how effects or generators look as small RGBA pictures for the browser's
//! thumbnails, hover scrub, and colour chip previews.
//!
//! All previews render through the Layer-E [`OutputGraph`] on Gauge's compositor, respecting
//! `Shared::drawers` cancellation when the bridge closes.

use crate::event::{EffectPreview, Event};
use crate::wake::Outbox;
use crate::{emit, Shared};
use gauge_compose::{ComposeOptions, Compositor};
use gauge_model::world::{OutputGraph, OutputKernelOp, OutputOverlay, OverlayKind, World};
use gauge_model::{
    Catalog, FxDef, FxKind, Id, Param, ParamType, Params, Project, Rgba, Sequence, Time, Value,
};
use gauge_playback::Drawers;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value as Json};
use std::sync::atomic::Ordering;

/// One entry of `effects`: an id, or an id with parameters and the key
/// its preview echoes.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum PreviewEffect {
    /// The effect added after the sequence's own, at its defaults; a generator drawn alone.
    Id(String),
    /// The effect with these static parameters (numbers kept in range, unknown names
    /// ignored), in place of the sequence's own effect of that id when it has one, and the
    /// key its preview echoes.
    Params {
        fx: String,
        #[serde(default)]
        params: Map<String, Json>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        key: Option<String>,
    },
}

impl PreviewEffect {
    fn fx(&self) -> &str {
        match self {
            Self::Id(fx) | Self::Params { fx, .. } => fx,
        }
    }

    fn params(&self) -> Option<&Map<String, Json>> {
        match self {
            Self::Id(_) => None,
            Self::Params { params, .. } => Some(params),
        }
    }

    fn key(&self) -> Option<&str> {
        match self {
            Self::Id(_) => None,
            Self::Params { key, .. } => key.as_deref(),
        }
    }
}

/// `effect_previews {clip, at, effects, width, key?}`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Request {
    /// Optional target entity or sequence id; `""` for generators alone.
    #[serde(default)]
    pub clip: String,
    /// Sequence time, in seconds.
    #[serde(default)]
    pub at: f64,
    pub effects: Vec<PreviewEffect>,
    /// Pixels wide: at most 640, even.
    pub width: u32,
    /// Echoed on every preview of an entry that has no key of its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
}

/// The longest edge a preview may have, in pixels.
const MAX_WIDTH: u32 = 640;

/// A generator previewed with no text of its own shows this, so a title
/// thumbnail is not an empty black frame.
const SAMPLE_TITLE: &str = "Title";

/// `params` for the parameters `def` has, as the model holds them: static
/// values of the parameter's type, numbers kept inside its range. Unknown
/// names and values of the wrong type are left out (so they keep their
/// defaults), as are keyframes: a preview is one picture.
pub(crate) fn params(def: &FxDef, params: &Map<String, Json>) -> Params {
    let mut out = Params::new();
    for (name, value) in params {
        let Some(param) = def.params.iter().find(|param| &param.name == name) else {
            continue;
        };
        let value = match (&param.ty, value) {
            (ParamType::Number | ParamType::Time, Json::Number(number)) => {
                let Some(mut number) = number.as_f64() else {
                    continue;
                };
                if let Some(min) = param.min {
                    number = number.max(min);
                }
                if let Some(max) = param.max {
                    number = number.min(max);
                }
                Value::Number(number)
            }
            (ParamType::Bool, Json::Bool(flag)) => Value::Bool(*flag),
            (ParamType::Enum(_), Json::String(text)) => Value::Enum(text.clone()),
            (ParamType::Color, Json::String(text)) => match Rgba::parse(text) {
                Some(color) => Value::Color(color),
                None => continue,
            },
            (
                ParamType::Text
                | ParamType::File(_)
                | ParamType::Track
                | ParamType::Sound
                | ParamType::Mask
                | ParamType::Time,
                Json::String(text),
            ) => Value::Text(text.clone()),
            _ => continue,
        };
        out.insert(name.clone(), Param::Static(value));
    }
    out
}

/// What a request previews of each entry.
#[derive(Debug, PartialEq)]
enum Plan {
    /// A generator overlay alone on black.
    Generator,
    /// A picture effect applied on the sequence's Layer-E output graph.
    Effect,
}

fn plan(def: &FxDef) -> Option<Plan> {
    if def.domain != gauge_model::Domain::Video {
        return None;
    }
    match def.kind {
        FxKind::Generator if def.id == "adjustment" => None,
        FxKind::Generator => Some(Plan::Generator),
        FxKind::Effect if gauge_compose::draws_effect(def.id.as_str()) => Some(Plan::Effect),
        _ => None,
    }
}

/// Convert a catalog effect preview entry into a Layer-E [`OutputKernelOp`].
fn preview_kernel_op(def: &FxDef, entry: &PreviewEffect) -> OutputKernelOp {
    let mut typed_params = entry
        .params()
        .map(|given| params(def, given))
        .unwrap_or_default();
    let kind = if def.id == "kernel.fx" {
        match typed_params.remove("stdlib") {
            Some(Param::Static(Value::Text(s))) if !s.trim().is_empty() => s,
            _ => "kernel.fx".to_owned(),
        }
    } else {
        def.id.to_string()
    };
    let op = match typed_params.remove("op") {
        Some(Param::Static(Value::Enum(s) | Value::Text(s))) if !s.trim().is_empty() => Some(s),
        _ => None,
    };
    let code = match typed_params.remove("code") {
        Some(Param::Static(Value::Text(s))) if !s.trim().is_empty() => Some(s),
        _ => None,
    };
    let asset_path = match typed_params.remove("file") {
        Some(Param::Static(Value::Text(s))) if !s.trim().is_empty() => Some(s),
        _ => None,
    };
    OutputKernelOp {
        id: format!("preview_{}", def.id),
        kind,
        op,
        code,
        typed_params,
        asset_path,
        enabled: true,
        ..OutputKernelOp::default()
    }
}

/// One preview event.
fn preview_event(
    request: &Request,
    entry: &PreviewEffect,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Event {
    use base64::Engine as _;
    Event::EffectPreview(EffectPreview {
        clip: request.clip.clone(),
        fx: entry.fx().to_owned(),
        width,
        height,
        rgba: base64::engine::general_purpose::STANDARD.encode(rgba),
        key: entry.key().or(request.key.as_deref()).map(str::to_owned),
    })
}

/// Find the sequence owning Layer-P/E entity `id`, or matching `id` as a sequence id.
fn find_sequence<'a>(project: &'a Project, id: &str) -> Option<&'a Sequence> {
    if id.is_empty() {
        return None;
    }
    if let Some(seq) = project.sequence(id) {
        return Some(seq);
    }
    project.sequences.iter().find(|seq| {
        seq.world.as_ref().is_some_and(|w| {
            w.physics.as_ref().is_some_and(|p| {
                p.domains.iter().any(|d| d.id() == id)
                    || p.sensors.iter().any(|s| s.id == id)
                    || p.lights.iter().any(|l| l.id == id)
                    || p.media_sources.iter().any(|m| m.id == id)
            }) || w.output.as_ref().is_some_and(|o| {
                o.cuts.iter().any(|c| c.id == id)
                    || o.overlays.iter().any(|ov| ov.id == id)
                    || o.optical_ops.iter().any(|op| op.id == id)
            })
        })
    })
}

/// Draw `sequence` of `project` at `at`, `width` pixels wide (even). Nothing once `drawers`
/// are closed.
fn compose(
    drawers: &Drawers,
    project: &Project,
    catalog: &Catalog,
    sequence: &Sequence,
    at: Time,
    width: u32,
) -> Option<(u32, u32, Vec<u8>)> {
    let _drawing = drawers.begin()?;
    let compositor = Compositor::new(
        project,
        catalog,
        &ComposeOptions {
            sequence: Some(sequence.id.to_string()),
            captions: false,
            keep_frames: true,
            frame_folder: gauge_compose::default_frame_folder(),
            ..Default::default()
        },
    )
    .ok()?;
    let (canvas, _) = compositor.size();
    let frame = compositor.frame(at, f64::from(width) / f64::from(canvas.max(1)));
    if frame.width == 0 || frame.height == 0 {
        return None;
    }
    let height =
        ((u64::from(width) * u64::from(frame.height) / u64::from(frame.width)) as u32).max(2) & !1;
    let rgba = resample(&frame.rgba, (frame.width, frame.height), (width, height))?;
    Some((width, height, rgba))
}

/// `rgba`, `from` pixels in size, averaged over each pixel's area into
/// `to`, or sampled up from the nearest pixel.
pub(crate) fn resample(rgba: &[u8], from: (u32, u32), to: (u32, u32)) -> Option<Vec<u8>> {
    let (fw, fh) = (from.0 as usize, from.1 as usize);
    let (tw, th) = (to.0 as usize, to.1 as usize);
    if rgba.len() < fw * fh * 4 || fw == 0 || fh == 0 || tw == 0 || th == 0 {
        return None;
    }
    if (fw, fh) == (tw, th) {
        return Some(rgba[..fw * fh * 4].to_vec());
    }
    let mut out = vec![0u8; tw * th * 4];
    for y in 0..th {
        let (y0, y1) = (
            y * fh / th,
            ((y + 1) * fh).div_ceil(th).max(y * fh / th + 1),
        );
        for x in 0..tw {
            let (x0, x1) = (
                x * fw / tw,
                ((x + 1) * fw).div_ceil(tw).max(x * fw / tw + 1),
            );
            let mut sum = [0u32; 4];
            for row in y0..y1.min(fh) {
                for column in x0..x1.min(fw) {
                    let at = (row * fw + column) * 4;
                    for (channel, total) in sum.iter_mut().enumerate() {
                        *total += u32::from(rgba[at + channel]);
                    }
                }
            }
            let count = ((y1.min(fh) - y0) * (x1.min(fw) - x0)).max(1) as u32;
            let at = (y * tw + x) * 4;
            for (channel, total) in sum.iter_mut().enumerate() {
                out[at + channel] = ((*total + count / 2) / count) as u8;
            }
        }
    }
    Some(out)
}

/// Sequence `sequence` of `project` with `op` previewed in its Layer-E `OutputGraph::optical_ops`.
fn compose_effect(
    shared: &Shared,
    project: &Project,
    sequence: &Sequence,
    op: OutputKernelOp,
    replace: bool,
    at: Time,
    width: u32,
) -> Option<(u32, u32, Vec<u8>)> {
    let at_sequence = project.sequences.iter().position(|s| s.id == sequence.id)?;
    let mut project = project.clone();
    let seq = &mut project.sequences[at_sequence];
    let world = seq.world.get_or_insert_with(World::metric_y_up);
    let out = world.output_mut();
    if replace
        && let Some(existing) = out
            .optical_ops
            .iter_mut()
            .find(|existing| existing.kind == op.kind)
    {
        existing.enabled = true;
        existing.typed_params.extend(op.typed_params);
        if op.op.is_some() {
            existing.op = op.op;
        }
        if op.code.is_some() {
            existing.code = op.code;
        }
        if op.asset_path.is_some() {
            existing.asset_path = op.asset_path;
        }
    } else {
        out.optical_ops.push(op);
    }
    let seq_clone = seq.clone();
    let catalog = shared.catalog();
    compose(&shared.drawers, &project, &catalog, &seq_clone, at, width)
}

/// Generator `def` with `given` parameters alone on black as a Layer-E overlay.
fn compose_generator(
    drawers: &Drawers,
    catalog: &Catalog,
    def: &FxDef,
    given: Option<&Map<String, Json>>,
    like: Option<&Sequence>,
    width: u32,
) -> Option<(u32, u32, Vec<u8>)> {
    let kind = match def.id.as_str() {
        "solid" => OverlayKind::Solid,
        "title" => OverlayKind::Title,
        "shape" => OverlayKind::Shape,
        "particles" => OverlayKind::Particles,
        _ => OverlayKind::Solid,
    };
    let mut chosen = given.map(|given| params(def, given)).unwrap_or_default();
    let text = if kind == OverlayKind::Title {
        match chosen.get("text") {
            Some(Param::Static(Value::Text(s))) if !s.is_empty() => Some(s.clone()),
            _ => {
                chosen.insert(
                    "text".into(),
                    Param::Static(Value::Text(SAMPLE_TITLE.into())),
                );
                Some(SAMPLE_TITLE.to_owned())
            }
        }
    } else {
        None
    };
    let rate = like.map_or(gauge_model::Rate::FPS_24, |sequence| sequence.rate);
    let duration = Time::from_seconds(1.0)?;
    let (width_px, height_px) =
        like.map_or((1920, 1080), |sequence| (sequence.width, sequence.height));
    let mut world = World::metric_y_up();
    world.output = Some(Box::new(OutputGraph {
        overlays: vec![OutputOverlay {
            id: "preview-generator".into(),
            kind,
            text,
            start_flicks: 0,
            duration_flicks: duration.flicks(),
            params: chosen,
            ..OutputOverlay::default()
        }],
        ..OutputGraph::default()
    }));
    let sequence = Sequence {
        id: Id::new("preview").ok()?,
        name: String::new(),
        rate,
        drop_frame: false,
        width: width_px,
        height: height_px,
        sample_rate: 48_000,
        color: Default::default(),
        start: Time::ZERO,
        metres: None,
        tracks: Vec::new(),
        markers: Vec::new(),
        world: Some(world),
        warp: None,
    };
    let project = Project {
        sequences: vec![sequence.clone()],
        ..Project::default()
    };
    compose(drawers, &project, catalog, &sequence, Time::ZERO, width)
}

/// Emit a preview of each entry of `request`. Stops when a newer request
/// than `generation` arrives, and when the bridge closes.
pub(crate) fn run(
    shared: &Shared,
    generation: u64,
    request: &Request,
    tx: &Outbox,
) -> Result<(), String> {
    let project = shared
        .model
        .lock()
        .map_err(|_| "the project is unavailable".to_owned())?
        .clone()
        .ok_or_else(|| "no project is open".to_owned())?;
    let found = find_sequence(&project, &request.clip);
    let width = request.width.clamp(16, MAX_WIDTH) & !1;
    let catalog = shared.catalog();
    for entry in &request.effects {
        if shared.closed.load(Ordering::SeqCst)
            || shared.effect_previews.load(Ordering::SeqCst) != generation
        {
            return Ok(());
        }
        let Some(def) = catalog.fx(entry.fx()) else {
            continue;
        };
        let Some(plan) = plan(def) else {
            continue;
        };
        let replace = entry.params().is_some();
        let drawn = match plan {
            Plan::Generator => {
                let like = found.or(project.sequences.first());
                compose_generator(&shared.drawers, &catalog, def, entry.params(), like, width)
            }
            Plan::Effect => {
                let sequence = found
                    .or_else(|| {
                        request
                            .clip
                            .is_empty()
                            .then(|| project.sequences.first())
                            .flatten()
                    })
                    .ok_or_else(|| format!("no target `{}`", request.clip))?;
                let op = preview_kernel_op(def, entry);
                let max_t = (sequence.duration() - sequence.rate.frame_duration()).max(Time::ZERO);
                let at = Time::from_seconds(request.at)
                    .unwrap_or(Time::ZERO)
                    .clamp(Time::ZERO, max_t);
                compose_effect(shared, &project, sequence, op, replace, at, width)
            }
        };
        if let Some((width, height, rgba)) = drawn {
            emit(tx, preview_event(request, entry, width, height, &rgba));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_newer_request_stops_an_older_one() {
        let shared = crate::tests_support::shared(&std::env::temp_dir());
        *shared.model.lock().unwrap() = Some(gauge_model::Project::default());
        shared.effect_previews.store(2, Ordering::SeqCst);
        let (tx, rx) = crate::wake::outbox(8);
        let request = Request {
            clip: String::new(),
            at: 0.0,
            effects: vec![PreviewEffect::Id("solid".into())],
            width: 64,
            key: None,
        };
        run(&shared, 1, &request, &tx).unwrap();
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn a_closed_bridge_draws_no_preview() {
        let thumbnail = Request {
            clip: String::new(),
            at: 0.0,
            effects: vec![PreviewEffect::Id("solid".into())],
            width: 64,
            key: None,
        };
        let batch = |shared: &Shared| {
            *shared.model.lock().unwrap() = Some(gauge_model::Project::default());
            let (tx, rx) = crate::wake::outbox(8);
            run(shared, 0, &thumbnail, &tx).unwrap();
            rx.try_recv().is_ok()
        };
        let shared = crate::tests_support::shared(&std::env::temp_dir());
        assert!(batch(&shared));
        shared.drawers.close();
        assert!(!batch(&shared));
        let shared = crate::tests_support::shared(&std::env::temp_dir());
        shared.closed.store(true, Ordering::SeqCst);
        assert!(!batch(&shared));
    }
}
