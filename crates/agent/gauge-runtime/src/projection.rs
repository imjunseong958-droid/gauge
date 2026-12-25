//! Structured JSON & text projections of Gauge documents, edit scripts, and the
//! built-in catalog.
//!
//! Shared between the thin `gauge` CLI, `gauge worker`, and any agent/tool surface
//! that needs the engine's canonical document view, frame-by-frame pose keyframe
//! projections, diagnostic auto-fix scripts, or catalog descriptions.

use gauge_model::{
    Catalog, Diagnostic, FxDef, Interp, Keyframe, Param, ParamDef, ParamType, Project, Rate, Time,
};
use gauge_protocol::{ViewClip, ViewKey};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Built-in edit-script macro reference rows `(name, syntax, doc)`.
pub const CATALOG_MACROS: [(&str, &str, &str); 4] = [
    (
        "let",
        "let <var> = <expr>",
        "Pure immutable scalar/time binding (`let step = 24f`).",
    ),
    (
        "for",
        "for <var> in <start>..<end> | [...] ... end",
        "Total bounded loop (<=256 iters) with `${expr}` interpolation and tuple destructuring.",
    ),
    (
        "grid",
        "grid rows=<R> cols=<C> at=<t> dur=<d> on=V1,... items=seq:s1,... [gap=0.02] [prefix=quad]",
        "Idempotent N-way split-screen layout with deterministic provenance IDs.",
    ),
    (
        "pills",
        "pills on=V2,V3 prefix=sub y=0.38 bg=#161624 color=#fff size=0.05 [prune=true] ... end",
        "Idempotent Lens-reconciled subtitle pill + title pairs (`0f..48f \"Text\"`).",
    ),
];

/// Extract deterministic auto-fix edit scripts suggested by validation diagnostics.
pub fn extract_suggested_scripts(diags: &[Diagnostic]) -> Vec<Value> {
    let mut fixes = Vec::new();
    for diag in diags {
        let entity = diag.entity.as_ref().map(gauge_model::Id::as_str);
        if diag.code == "pattern.occluded" || diag.code == "pattern.overlap" {
            if let (Some(clip), Some(rest)) = (entity, diag.message.split("try `fill_line=").nth(1))
                && let Some(val) = rest.split('`').next()
            {
                fixes.push(json!({
                    "code": diag.code,
                    "entity": clip,
                    "script": format!("set {clip} fill_line={val}"),
                }));
            }
        } else if diag.code == "transition.handles" {
            // Collect backticked `slip ...` suggestions directly from the validator message.
            let mut rest = diag.message.as_str();
            let mut scripts = Vec::new();
            while let Some(idx) = rest.find("`slip ") {
                let after = &rest[idx + 1..];
                if let Some(end) = after.find('`') {
                    scripts.push(after[..end].to_owned());
                    rest = &after[end + 1..];
                } else {
                    break;
                }
            }
            if !scripts.is_empty() {
                fixes.push(json!({
                    "code": diag.code,
                    "entity": entity,
                    "script": scripts.join("\n"),
                }));
            }
        } else if diag.code == "shape.pillarbox"
            && let (Some(clip), Some((_, rest))) = (entity, diag.message.split_once("set `"))
            && let Some(cmd) = rest.split('`').next()
        {
            let script = if cmd.starts_with(clip) {
                format!("set {cmd}")
            } else {
                format!("set {clip} {cmd}")
            };
            fixes.push(json!({
                "code": diag.code,
                "entity": clip,
                "script": script,
            }));
        }
    }
    fixes
}

/// The parameters that place a clip, in the order a clip that moves along one path
/// (`geodesic=true`) looks to them for how it eases from a key, and then those keyed on the
/// same frames with them.
pub fn pose_names(clip: &ViewClip) -> (&'static [&'static str], &'static [&'static str]) {
    if clip.kind == "generator" && clip.fx.as_deref() == Some("camera") {
        (&["pan", "tilt", "roll", "x", "y", "z"], &["fov"])
    } else {
        (&["rotate_x", "rotate_y", "rotation", "x", "y", "z"], &[])
    }
}

/// A clip's keyed pose numbers, each with a key on every frame where any of them has one, as
/// `{parameter: [[frame, value, easing], …]}`: for a program that keeps a pose per frame (a
/// world) and writes each back as it read it. A key a parameter did not have is where its
/// curve was at that frame, and the curve is cut there in two that draw it as before
/// ([`gauge_model::Param::keyed_at`]). A clip on one path eases every number alike, as the
/// first of `lead` with a key on the frame says, and that is the easing told for all of
/// them. None for a clip with no keyed pose number.
///
/// Frames are the sequence's, or with `fps` those of that rate: a key is then on the frame
/// nearest it (a half going to the later one), where two keys meet the first's value and
/// the last's easing stand, and a frame is `frame / fps` seconds. A number that is not
/// part of the one path (a camera's `fov`) keeps its own easing on it. A clip that is not
/// a camera with a key before its first frame or past its last has one on that frame too.
pub fn pose_keys(clip: &ViewClip, rate: Rate, fps: Option<f64>) -> Option<Value> {
    let (lead, others) = pose_names(clip);
    let frame_of = |key: &ViewKey| match fps {
        Some(fps) => (key.at * fps + 0.5).floor() as i64,
        None => key.frame,
    };
    let time_of = |frame: i64| match fps {
        Some(fps) => Time::from_seconds(frame as f64 / fps),
        None => Some(rate.time_of(frame)),
    };
    let keyed: Vec<(&str, &[ViewKey])> = lead
        .iter()
        .chain(others)
        .filter_map(|name| Some((*name, clip.props.get(*name)?.keys())))
        .filter(|(_, keys)| !keys.is_empty() && keys.iter().all(|key| key.value.is_number()))
        .collect();
    if keyed.is_empty() {
        return None;
    }
    let mut frames: BTreeSet<i64> = keyed
        .iter()
        .flat_map(|(_, keys)| keys.iter().map(frame_of))
        .collect();
    // A world keeps an object's keys within its clip: one past either end is told on the
    // clip's first or last frame too, where its curve is then.
    if others.is_empty() {
        let last = match fps {
            Some(fps) => (clip.duration * fps).round() as i64 - 1,
            None => clip.duration_frames - 1,
        };
        if last >= 0 && frames.iter().any(|frame| *frame > last) {
            frames.insert(last);
        }
        if frames.iter().any(|frame| *frame < 0) {
            frames.insert(0);
        }
    }
    let one_path = matches!(
        clip.props.get("geodesic").and_then(|param| param.value()),
        Some(Value::Bool(true))
    );
    // Keys one to a frame, told on every frame of the clip's pose: the value the keys come
    // to there, and the easing from there once their curves are cut at the frames they had
    // no key on. The value is the uncut curve's, which a cut only draws to four places.
    let on_frames = |own: &BTreeMap<i64, (f64, Interp)>| {
        let placed: Vec<Keyframe> = own
            .iter()
            .map(|(frame, (value, interp))| {
                Some(Keyframe {
                    at: time_of(*frame)?,
                    value: gauge_model::Value::Number(*value),
                    interp: *interp,
                })
            })
            .collect::<Option<_>>()?;
        let times: Vec<Time> = frames
            .iter()
            .map(|frame| time_of(*frame))
            .collect::<Option<_>>()?;
        let uncut = Param::Animated(placed);
        let Param::Animated(cut) = uncut.keyed_at(&times) else {
            return None;
        };
        let cut_interp: HashMap<Time, Interp> =
            cut.iter().map(|key| (key.at, key.interp)).collect();
        times
            .iter()
            .map(|at| {
                let easing = *cut_interp.get(at)?;
                Some((uncut.value_at(*at).as_number()?, easing))
            })
            .collect::<Option<Vec<(f64, Interp)>>>()
    };
    let keys_by_frame = |keys: &[ViewKey]| {
        let mut own: BTreeMap<i64, (f64, Interp)> = BTreeMap::new();
        for key in keys {
            // Where two keys meet on a frame the first's value and the last's easing stand.
            own.entry(frame_of(key))
                .and_modify(|(_, interp)| *interp = key.interp)
                .or_insert((key.value.as_f64().unwrap_or_default(), key.interp));
        }
        own
    };
    // A clip on one path eases all of `lead` alike from a key: as the first of them with a
    // key on that frame says. Those easings are a curve of their own, cut like any other
    // where only another parameter has a key.
    let leading = one_path
        .then(|| {
            let mut own: BTreeMap<i64, (f64, Interp)> = BTreeMap::new();
            for name in lead.iter().rev() {
                if let Some((_, keys)) = keyed.iter().find(|(keyed, _)| keyed == name) {
                    for (frame, (_, interp)) in keys_by_frame(keys) {
                        own.insert(frame, (0.0, interp));
                    }
                }
            }
            (!own.is_empty()).then(|| on_frames(&own)).flatten()
        })
        .flatten();
    let mut said = serde_json::Map::new();
    for (name, keys) in &keyed {
        let told = on_frames(&keys_by_frame(keys))?;
        let listed: Vec<Value> = frames
            .iter()
            .zip(told.iter().enumerate())
            .map(|(frame, (index, (value, interp)))| {
                let interp = match &leading {
                    Some(leading) if lead.contains(name) => leading[index].1,
                    _ => *interp,
                };
                json!([frame, value, interp.name()])
            })
            .collect();
        said.insert((*name).to_owned(), Value::Array(listed));
    }
    Some(Value::Object(said))
}

/// `project` as the engine reads it, for a program that would otherwise read the text
/// itself: each sequence's timeline view (the one the editor draws from), the media as
/// written and the retired ids. A clip's keyed parameters are also there as `text` writes
/// them (`written`), for a program that writes the document back, and its pose numbers
/// keyed frame by frame (`poseKeys`, [`pose_keys`]): on the sequence's frames, or on those
/// of `pose_fps` in a sequence of another rate, which then says so (`poseFps`).
pub fn document_view(
    project: &Project,
    catalog: &Catalog,
    text: &str,
    pose_fps: Option<f64>,
) -> Value {
    let written = gauge_lang::keyed_as_written(text);
    let mut written_by_clip: HashMap<(&str, &str), Vec<(&str, &str)>> = HashMap::new();
    for w in &written {
        written_by_clip
            .entry((w.sequence.as_str(), w.clip.as_str()))
            .or_default()
            .push((w.param.as_str(), w.text.as_str()));
    }
    let sequences: Vec<Value> = project
        .sequences
        .iter()
        .map(|sequence| {
            let view =
                crate::timeline_view_for_with_catalog(project, catalog, Some(sequence.id.as_str()));
            // A rate a program holds as a number is the sequence's where the document's own
            // words for that number come to it: `29.97` is 30000/1001.
            let pose_fps = pose_fps.filter(|fps| {
                // Up to the fastest rate a sequence may have, where two frames are two times.
                Rate::from_fps(*fps).is_ok()
                    && Rate::parse(&fps.to_string()).ok() != Some(sequence.rate)
            });
            let pose: HashMap<&str, Value> = view
                .tracks
                .iter()
                .flat_map(|track| &track.clips)
                .filter_map(|clip| {
                    Some((clip.id.as_str(), pose_keys(clip, sequence.rate, pose_fps)?))
                })
                .collect();
            let mut tracks = json!(view.tracks);
            for clip in tracks
                .as_array_mut()
                .into_iter()
                .flatten()
                .filter_map(|track| track.get_mut("clips")?.as_array_mut())
                .flatten()
            {
                let id = clip["id"].as_str().unwrap_or_default().to_owned();
                if let Some(pose) = pose.get(id.as_str()) {
                    clip["poseKeys"] = pose.clone();
                }
                if let Some(entries) = written_by_clip.get(&(sequence.id.as_str(), id.as_str())) {
                    let as_written: serde_json::Map<String, Value> = entries
                        .iter()
                        .map(|&(param, val)| (param.to_owned(), json!(val)))
                        .collect();
                    if !as_written.is_empty() {
                        clip["written"] = Value::Object(as_written);
                    }
                }
            }
            let mut said = json!({
                "id": sequence.id.as_str(),
                "rate": view.rate,
                "fps": view.fps,
                "dropFrame": view.drop_frame,
                "width": sequence.width,
                "height": sequence.height,
                "start": view.start,
                "duration": view.duration,
                "tracks": tracks,
            });
            if let Some(fps) = pose_fps {
                said["poseFps"] = json!(fps);
            }
            // How many metres a frame height is, where the sequence says.
            if let Some(metres) = sequence.metres {
                said["metres"] = json!(metres);
            }
            said
        })
        .collect();
    json!({
        "media": project
            .media
            .iter()
            .map(|media| json!({"id": media.id.as_str(), "path": media.path}))
            .collect::<Vec<_>>(),
        "retired": project.retired.iter().map(gauge_model::Id::as_str).collect::<Vec<_>>(),
        "sequences": sequences,
        // Each line's words as `[key, said]`, for what the view above leaves unsaid.
        "lines": gauge_lang::words_as_lexed(text),
    })
}

/// What a script's operations set of clips, in the order it did: for each `set`, the clip,
/// the names of what was set, which of those were put back to what they are unsaid
/// (`cleared`), and the keyed values as that line of `expanded` writes them; for each clip
/// put on the timeline under an id, that it is there `whole`.
pub fn script_sets(applied: &gauge_lang::Applied, expanded: &str) -> Vec<Value> {
    use gauge_model::{ClipChange, Op};
    let written = gauge_lang::keyed_as_a_script_writes(expanded);
    let mut sets = Vec::new();
    for (op, line) in applied.ops.iter().zip(&applied.lines) {
        match op {
            Op::Insert { targets, .. } | Op::Overwrite { targets, .. } => {
                sets.extend(
                    targets
                        .iter()
                        .filter_map(|(_, clip)| clip.id.as_ref())
                        .map(|id| json!({"clip": id.as_str(), "whole": true})),
                );
            }
            Op::Set { clip, changes } => {
                let (mut names, mut cleared) = (Vec::new(), Vec::new());
                for change in changes {
                    let (name, unsaid) = match change {
                        ClipChange::Param(name, value) => (name.as_str(), value.is_none()),
                        ClipChange::Enabled(_) => ("enabled", false),
                        ClipChange::Parent(parent) => ("parent", parent.is_none()),
                        _ => continue,
                    };
                    names.push(name);
                    if unsaid {
                        cleared.push(name);
                    }
                }
                let as_written: serde_json::Map<String, Value> = written
                    .iter()
                    .filter(|(at, of, param, _)| {
                        at == line && of == clip.as_str() && names.contains(&param.as_str())
                    })
                    .map(|(_, _, param, text)| (param.clone(), json!(text)))
                    .collect();
                sets.push(json!({
                    "clip": clip.as_str(),
                    "params": names,
                    "cleared": cleared,
                    "written": as_written,
                }));
            }
            _ => {}
        }
    }
    sets
}

/// JSON summary of an effect, transition, or generator definition.
pub fn fx_json(def: &FxDef, include_params: bool) -> Value {
    let mut obj = json!({
        "id": def.id.as_str(),
        "ref": format!("{}@{}", def.id, def.version),
        "kind": def.kind.name(),
        "domain": def.domain.name(),
        "category": def.category,
        "doc": def.doc,
    });
    if include_params {
        obj["params"] = Value::Array(def.params.iter().map(|p| param_json(p, None)).collect());
    }
    obj
}

/// Compact string formatting of a catalog default value.
pub fn format_value(value: &gauge_model::Value) -> String {
    match value {
        gauge_model::Value::Number(v) => {
            if v.fract() == 0.0 && v.abs() < 1e12 {
                format!("{v:.0}")
            } else {
                format!("{v}")
            }
        }
        gauge_model::Value::Bool(v) => v.to_string(),
        gauge_model::Value::Text(v) | gauge_model::Value::Enum(v) => v.clone(),
        gauge_model::Value::Color(c) => c.to_string(),
    }
}

/// JSON summary of a catalog parameter definition.
pub fn param_json(p: &ParamDef, domain: Option<&str>) -> Value {
    let mut obj = json!({
        "name": p.name,
        "type": p.ty.name(),
        "default": format_value(&p.default),
        "animatable": p.animatable,
        "doc": p.doc,
    });
    if let Some(domain) = domain {
        obj["domain"] = json!(domain);
    }
    if let Some(min) = p.min {
        obj["min"] = json!(min);
    }
    if let Some(max) = p.max {
        obj["max"] = json!(max);
    }
    if let Some(unit) = &p.unit {
        obj["unit"] = json!(unit);
    }
    if let ParamType::Enum(options) = &p.ty {
        obj["options"] = json!(options);
    }
    obj
}

/// Human-readable single-line description of a catalog parameter.
pub fn describe_param(p: &ParamDef) -> String {
    let mut parts = vec![format!("{}={}", p.ty.name(), format_value(&p.default))];
    if let (Some(min), Some(max)) = (p.min, p.max) {
        parts.push(format!("{min}..{max}"));
    } else if let ParamType::Enum(options) = &p.ty {
        parts.push(options.join("|"));
    }
    if let Some(unit) = &p.unit {
        parts.push(format!("({unit})"));
    }
    if !p.doc.is_empty() {
        parts.push(format!("— {}", p.doc));
    }
    parts.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn document_view_projects_sequences_and_pose_keys() {
        let catalog = Catalog::builtin();
        let text = "gauge 1\nproject name=\"Demo\"\nsequence s1 name=\"Main\" rate=24 size=1920x1080 audio=48000 start=00:00:00:00\n  track V1 video\n    clip c1 gen=solid@1 at=00:00:00:00 dur=00:00:02:00\n      set x={0f:0:linear 24f:0.5:ease} y={12f:0.25:linear}\n";
        let parsed = gauge_lang::parse_document(text, catalog).expect("valid document");
        let view = document_view(&parsed.project, catalog, text, None);
        let clip = &view["sequences"][0]["tracks"][0]["clips"][0];
        assert_eq!(clip["id"], "c1");
        // Both x and y must be projected onto the union of frames [0, 12, 24].
        let x_keys = clip["poseKeys"]["x"].as_array().expect("x poseKeys");
        let y_keys = clip["poseKeys"]["y"].as_array().expect("y poseKeys");
        assert_eq!(x_keys.len(), 3);
        assert_eq!(y_keys.len(), 3);
        assert_eq!(x_keys[1][0], 12);
        assert!((x_keys[1][1].as_f64().unwrap() - 0.25).abs() < 1e-6);
    }

    #[test]
    fn extract_suggested_scripts_reads_fill_line_and_pillarbox() {
        let diags = vec![
            Diagnostic::warning("pattern.overlap", "text overlaps; try `fill_line=0.82`")
                .entity(&gauge_model::Id::new("c1").unwrap()),
            Diagnostic::warning("shape.pillarbox", "narrow clip; set `fit=cover`")
                .entity(&gauge_model::Id::new("c2").unwrap()),
        ];
        let fixes = extract_suggested_scripts(&diags);
        assert_eq!(fixes.len(), 2);
        assert_eq!(fixes[0]["script"], "set c1 fill_line=0.82");
        assert_eq!(fixes[1]["script"], "set c2 fit=cover");
    }
}
