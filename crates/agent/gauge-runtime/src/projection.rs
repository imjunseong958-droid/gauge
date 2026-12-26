//! Structured JSON & text projections of Gauge documents, edit scripts, and the
//! built-in catalog.
//!
//! Shared between the thin `gauge` CLI, `gauge worker`, and any agent/tool surface
//! that needs the engine's canonical document view, frame-by-frame pose keyframe
//! projections, diagnostic auto-fix scripts, or catalog descriptions.

use gauge_model::{Catalog, Diagnostic, FxDef, ParamDef, ParamType, Project};
use serde_json::{json, Value};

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

/// `project` as the engine reads it, for a program that would otherwise read the text
/// itself: each sequence's timing/canvas metadata, media, retired ids, and lexed lines.
pub fn document_view(
    project: &Project,
    catalog: &Catalog,
    text: &str,
    _pose_fps: Option<f64>,
) -> Value {
    let sequences: Vec<Value> = project
        .sequences
        .iter()
        .map(|sequence| {
            let view =
                crate::timeline_view_for_with_catalog(project, catalog, Some(sequence.id.as_str()));
            let mut said = json!({
                "id": sequence.id.as_str(),
                "rate": view.rate,
                "fps": view.fps,
                "dropFrame": view.drop_frame,
                "width": sequence.width,
                "height": sequence.height,
                "start": view.start,
                "duration": view.duration,
            });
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
    fn document_view_projects_world_sequences_and_lines() {
        let catalog = Catalog::builtin();
        let text = "gauge 1\nproject name=\"Demo\"\nsequence s1 name=\"Main\" rate=24 size=1920x1080 audio=48000 start=00:00:00:00\n  world frame=metric_y_up seconds=2\n    output\n      cut main observer=cam0 out=0 dur=1411200000 world=0\n";
        let parsed = gauge_lang::parse_document(text, catalog).expect("valid document");
        let view = document_view(&parsed.project, catalog, text, None);
        let seq = &view["sequences"][0];
        assert_eq!(seq["id"], "s1");
        assert_eq!(seq["width"], 1920);
        assert_eq!(seq["height"], 1080);
        assert_eq!(seq["fps"], 24.0);
        assert!(seq.get("tracks").is_none());
        assert!(!view["lines"].as_array().unwrap().is_empty());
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
