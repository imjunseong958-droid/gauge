//! The agent's tools beside `tx`: `observe` reads, `solve` computes what an edit would be,
//! `produce` makes deliverables, `script` runs Python. Each is a view of the readings,
//! solvers and makers `look`, `render`, `make` and `run` answer with (kept callable by those
//! names, unlisted), with a schema of its own made from theirs.
//!
//! `observe` and `solve` change nothing in the project folder but its cache
//! (`.gauge/cache/`): `solve` never stages, and a file a solver would write anywhere else is
//! written to the cache instead, kept in the content store, and named in `casArtifacts`, for
//! a `tx` to attach by its `sha256`. What they compute changes the project only as a `tx`.

use super::tools::{input, input_schema, strip_top_level_nulls, LookInput, RenderInput};
use super::{program, program_position, MAX_LOOK_FRAMES};
use crate::{GaugeMcpRouter, McpCode, McpError, ToolAnnotations};
use gauge_lang::{print_document, Clock, PrintOptions};
use gauge_model::{Project, TrackKind};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::BTreeSet;

/// The most bytes `observe` `state` answers with, but the `document` it is asked to include.
pub(crate) const MAX_STATE_BYTES: usize = 4096;

/// Where `solve` writes the files its solvers write, in the project's cache.
const SOLVE_CACHE: &str = ".gauge/cache/solve";

/// `look`'s arguments `observe` takes, by its `op`.
pub(super) const FRAME_FIELDS: &[&str] = &[
    "at", "sheet", "from", "to", "width", "pass", "media", "sequence", "proposal",
];
pub(super) const MEASURE_FIELDS: &[&str] = &[
    "media",
    "at",
    "from",
    "to",
    "width",
    "sequence",
    "proposal",
    "transcript",
    "words",
    "audio",
    "scopes",
    "facts",
    "contrast",
    "loudness",
    "cuts",
    "eye",
    "shows",
    "stands",
    "interactions",
    "cost",
    "flicker",
    "follows",
    "placed",
    "held",
    "graph",
    "takes",
    "pick",
    "world",
    "geo",
];
pub(super) const CATALOG_FIELDS: &[&str] = &[
    "skill", "help", "preset", "presets", "effect", "effects", "font", "area", "file",
];
/// `look`'s solvers, each of which `solve` takes as its one key.
pub(super) const SOLVERS: &[&str] = &[
    "track",
    "trackCamera",
    "fit",
    "direct",
    "proxy",
    "matchGrade",
    "matchSensor",
    "mesh",
    "sync",
    "signal",
];
/// What a solver is given beside its own key.
const SOLVE_CONTEXT: &[&str] = &["media", "at", "from", "to", "width", "sequence", "proposal"];
/// Keys of a solver's arguments that name a file it writes.
const WRITES: &[&str] = &["overlay", "matteOut", "trustOut", "out"];

/// `produce`'s ops, each with the tool that makes it and the arguments of that tool it takes.
const PRODUCE: &[(&str, &str, &[&str], &[&str])] = &[
    (
        "render",
        "render",
        &[
            "quality", "codec", "name", "from", "to", "sequence", "proposal", "glint", "geode",
        ],
        &[],
    ),
    (
        "handoff",
        "render",
        &["handoff", "sequence", "proposal"],
        &["handoff"],
    ),
    (
        "export_gpb2",
        "render",
        &["gpb2", "sequence", "proposal"],
        &["gpb2"],
    ),
    (
        "make",
        "make",
        &["media", "why", "rolls", "wait"],
        &["media"],
    ),
    (
        "preview",
        "make",
        &["preview", "sequence", "proposal"],
        &["preview"],
    ),
    ("job", "", &["job", "cancel", "wait"], &["job"]),
    ("scene", "look", &["proxy"], &["proxy"]),
    (
        "save_preset",
        "edit",
        &["savePreset", "sequence", "name"],
        &["savePreset"],
    ),
];

/// What `observe` `state` may include beside its summary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub(crate) enum StateSlice {
    /// The whole annotated document (not counted in the 4 KiB bound).
    Document,
    /// Each clip's own lines of the document (or those of `clips`).
    Clips,
    /// The compact 4D world sheet at the first `at`.
    World,
    /// The cast file's names.
    Cast,
    /// What the project would make, and what would refuse it.
    ToMake,
    /// The models a `generate` step can name, as the person has set them up.
    Models,
}

/// `observe` `state`: a summary of the project, or of what `proposal` would make of it, in
/// at most 4 KiB, with the slices `include` asks for.
#[derive(Debug, Default, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct StateQuery {
    /// Slices beside the summary.
    #[serde(default)]
    pub(crate) include: Vec<StateSlice>,
    /// Sequence positions: the clips on screen at each, top first.
    #[serde(default)]
    #[schemars(length(max = MAX_LOOK_FRAMES))]
    pub(crate) at: Vec<String>,
    /// Clip ids whose own lines to include.
    #[serde(default)]
    pub(crate) clips: Vec<String>,
    /// Sequence id for `at` (default: first).
    pub(crate) sequence: Option<String>,
    /// Pending proposal id: the project as it would make it.
    pub(crate) proposal: Option<String>,
}

/// The tool descriptions and schemas of the five tools but `tx`.
///
/// Each field's schema is written once, under `properties`; each `oneOf` variant only says
/// which `op` it is and which of those fields it takes (`propertyNames`), so that a field two
/// ops share costs its schema once.
pub(crate) fn metadata(name: &str) -> Option<(&'static str, Value, ToolAnnotations)> {
    let reads = ToolAnnotations {
        read_only_hint: Some(true),
        destructive_hint: Some(false),
        idempotent_hint: Some(true),
    };
    let writes = ToolAnnotations {
        read_only_hint: Some(false),
        destructive_hint: Some(false),
        idempotent_hint: Some(false),
    };
    let look = input_schema::<LookInput>();
    let (about, schema, annotations) = match name {
        "observe" => {
            let state = input_schema::<StateQuery>();
            let state_fields: Vec<&str> = state["properties"]
                .as_object()
                .map(|fields| fields.keys().map(String::as_str).collect())
                .unwrap_or_default();
            (
                "Read the project; changes nothing. `op`: `state` (revision, sequences, proposals, clips on screen `at` positions, in ≤4 KiB; `include` `document`/`clips`/`world`/`cast`/`toMake`/`models`), `frame` (program or media frames, contact `sheet`, G-buffer `pass`), `measure` (transcript, raw audio clip, scopes, loudness, cuts, eye, shows/stands, flicker, takes, pick, world sheet), `catalog` (`help` manuals, or a field's whole schema, which this lists two deep; `skill` playbooks, effects, fonts, presets, project files).",
                ops_schema(&[
                    ("state", &state, &state_fields, &[]),
                    ("frame", &look, FRAME_FIELDS, &[]),
                    ("measure", &look, MEASURE_FIELDS, &[]),
                    ("catalog", &look, CATALOG_FIELDS, &[]),
                ]),
                reads,
            )
        }
        "solve" => {
            let mut fields: Vec<&str> = SOLVERS.to_vec();
            fields.extend(SOLVE_CONTEXT);
            let mut schema = fields_of(&look, &fields);
            // What `solve` refuses it does not offer: staging, and the projections `produce`
            // `scene` writes.
            unstaged(&mut schema);
            // What a solver reads is named as `observe` names it, and described there.
            for field in SOLVE_CONTEXT {
                if let Some(Value::Object(said)) = schema["properties"].get_mut(*field) {
                    said.insert("description".into(), json!("As `observe` takes it."));
                }
            }
            if let Some(Value::Object(proxy)) = schema.pointer_mut("/properties/proxy") {
                if let Some(Value::Object(fields)) = proxy.get_mut("properties") {
                    fields.remove("project");
                    fields.remove("vdtm");
                }
                if let Some(Value::String(said)) = proxy.get_mut("description") {
                    *said = said.replace(", `project`, `vdtm`", "");
                }
            }
            schema["oneOf"] = json!(SOLVERS
                .iter()
                .map(|solver| json!({"required": [solver]}))
                .collect::<Vec<_>>());
            (
                "Run one solver (one field below) and say what edit it finds, without staging it. Returns `{metrics, gaugeIdentifiability, diagnostics, previewImages?, casArtifacts, patch}`: apply `patch` (tx ops) with `tx`; files it writes are in `casArtifacts`, for `tx` `attachments` `{path, sha256}`.",
                schema,
                reads,
            )
        }
        "produce" => {
            let render = input_schema::<RenderInput>();
            let make = crate::making::metadata().1;
            let edit = input_schema::<super::tools::EditInput>();
            let mut scene = json!({"properties": {}});
            scene["properties"]["proxy"] = json!({
                "type": "object",
                "description": "A `project` or `vdtm` projection spec (`help: \"proxy\"`).",
                "properties": {
                    "project": look["properties"]["proxy"]["properties"]["project"],
                    "vdtm": look["properties"]["proxy"]["properties"]["vdtm"],
                },
            });
            let job = json!({"properties": {
                "job": {"type": "string", "description": "Render or making job id."},
                "cancel": {"type": "boolean", "description": "Stop the job."},
                "wait": {"type": "boolean", "description": "Wait until the render or making job ends (up to 20 min)."},
            }});
            let sources: Vec<(&str, &Value, &[&str], &[&str])> = PRODUCE
                .iter()
                .map(|(op, tool, fields, required)| {
                    let base = match (*op, *tool) {
                        ("job", _) => &job,
                        ("scene", _) => &scene,
                        (_, "make") => &make,
                        (_, "edit") => &edit,
                        _ => &render,
                    };
                    (*op, base, *fields, *required)
                })
                .collect();
            (
                "Make a deliverable or a media: `op` `render` (draft/full video job, or the `review`/`master` file into `deliveries/`), `handoff`, `export_gpb2` (Posterior v2 packets), `make` (run a media's generation steps), `preview`, `job`, `scene` (proxy `project`/`vdtm` projections), `save_preset` (the sequence as a new `.gpreset`). Makings ask the person unless they allow them.",
                ops_schema(&sources),
                writes,
            )
        }
        "python" | "script" => {
            let (_, schema, annotations) = crate::script::metadata();
            (
                "Run a sandboxed Python authoring script with the bundled `gpy` SDK in the project folder: timeline/world IR edits, procedural `.glb` (`Scene3D`), unified 4D `World` scenes & physics, `Kernel`/`Transition` math & `.cube` LUTs, Rust solvers (`gpy.solve`), offline `.gpb2` packets (`Project.pack_gpb2()`), inline visual inspection (`gpy.show_image`), and atomic CAS proposals (`Project.submit()` / `World.submit()`). Automatically collects staged `proposals`, `casAttachments`, and optional inline `images`. Gated by permissions (`asked` when scripts are not allowed).",
                schema,
                annotations,
            )
        }
        _ => return None,
    };
    Some((about, schema, annotations))
}

/// How deep into a tool's fields `tools/list` describes them: a field, and the fields of a
/// field (`proxy.autoBlock`). Of what is deeper it says the type (and the words an `enum`
/// takes); the whole schema of a field is `observe` `catalog` `help: "<tool>.<field>"`, read
/// when it is used. A turn begins with every tool's schema, and most of its deepest fields
/// are for one solver a turn may never call.
const DESCRIBED_DEPTH: usize = 2;

/// Marks a field `tools/list` gives its type and description alone, at whatever depth: a
/// field of many fields for an op a turn seldom asks, read whole when it is used (`observe`
/// `catalog` `help: "<tool>.<field>"`). Set with `#[schemars(extend(...))]`.
const DESCRIBED_ON_ASKING: &str = "x-described-on-asking";

/// `schema` as `tools/list` shows it: described to [`DESCRIBED_DEPTH`], and of what is
/// deeper, the types; of a field [`DESCRIBED_ON_ASKING`], its type and description.
pub(crate) fn disclosed(mut schema: Value) -> Value {
    disclose(&mut schema, 0);
    schema
}

fn disclose(schema: &mut Value, depth: usize) {
    let Value::Object(fields) = schema else {
        return;
    };
    if let Some(Value::Object(properties)) = fields.get_mut("properties") {
        for field in properties.values_mut() {
            if field.get(DESCRIBED_ON_ASKING).is_some() {
                let mut named = typed(field);
                if let Some(about) = field.get("description") {
                    named["description"] = about.clone();
                }
                *field = named;
            } else if depth + 1 > DESCRIBED_DEPTH {
                *field = typed(field);
            } else {
                disclose(field, depth + 1);
            }
        }
    }
    for key in ["items", "additionalProperties"] {
        if let Some(inner) = fields.get_mut(key) {
            disclose(inner, depth);
        }
    }
    for key in ["oneOf", "anyOf", "allOf"] {
        if let Some(Value::Array(variants)) = fields.get_mut(key) {
            variants
                .iter_mut()
                .for_each(|variant| disclose(variant, depth));
        }
    }
}

/// Of `field`, its type and the words an `enum` takes; and of an array, what its items are
/// likewise, which a schema of an array always says.
fn typed(field: &Value) -> Value {
    let mut kept: Map<String, Value> = ["type", "enum"]
        .into_iter()
        .filter_map(|key| Some((key.to_owned(), field.get(key)?.clone())))
        .collect();
    let array = match field.get("type") {
        Some(Value::String(kind)) => kind == "array",
        Some(Value::Array(kinds)) => kinds.iter().any(|kind| kind == "array"),
        _ => false,
    };
    if array {
        kept.insert(
            "items".into(),
            field.get("items").map_or_else(|| json!({}), typed),
        );
    }
    Value::Object(kept)
}

/// The whole schema of the field `path` names (`solve.proxy.fitScene`), as [`disclosed`]
/// leaves it out of `tools/list`.
fn field_schema(path: &str) -> Result<Value, McpError> {
    let mut names = path.split('.');
    let tool = names.next().unwrap_or_default();
    let not_one = || {
        McpError::new(
            McpCode::InvalidArguments,
            format!("`{path}` is no field of a tool: `<tool>.<field>`, as `produce.gpb2`"),
        )
    };
    let (_, mut schema, _) = super::metadata(tool)
        .filter(|_| super::TOOL_NAMES.contains(&tool))
        .ok_or_else(not_one)?;
    let mut said = false;
    for name in names {
        schema = field_of(&schema, name).ok_or_else(not_one)?;
        said = true;
    }
    if !said {
        return Err(not_one());
    }
    if let Some(fields) = schema.as_object_mut() {
        fields.remove(DESCRIBED_ON_ASKING);
    }
    Ok(json!({"field": path, "schema": schema}))
}

/// The schema of `schema`'s field `name`, in its own `properties` or those of what its items,
/// or its variants, are.
fn field_of(schema: &Value, name: &str) -> Option<Value> {
    if let Some(field) = schema.pointer(&format!("/properties/{name}")) {
        return Some(field.clone());
    }
    if let Some(items) = schema.get("items") {
        return field_of(items, name);
    }
    ["oneOf", "anyOf", "allOf"].into_iter().find_map(|key| {
        schema
            .get(key)?
            .as_array()?
            .iter()
            .find_map(|variant| field_of(variant, name))
    })
}

/// `schema` without a `stage` field at any depth.
fn unstaged(schema: &mut Value) {
    match schema {
        Value::Object(fields) => {
            if let Some(Value::Object(properties)) = fields.get_mut("properties") {
                properties.remove("stage");
            }
            if let Some(Value::String(said)) = fields.get_mut("description") {
                *said = said.replace(" (staged when `stage: true`)", "");
            }
            fields.values_mut().for_each(unstaged);
        }
        Value::Array(items) => items.iter_mut().for_each(unstaged),
        _ => {}
    }
}

/// A schema of `fields` as `base` gives each.
fn fields_of(base: &Value, fields: &[&str]) -> Value {
    let mut properties = Map::new();
    for field in fields {
        if let Some(schema) = base["properties"].get(*field) {
            properties.insert((*field).to_owned(), schema.clone());
        }
    }
    json!({"type": "object", "properties": properties})
}

/// The schema of a tool of `op`s: each op's fields (as its base gives them) said once under
/// `properties`, and a `oneOf` variant per op that names the op, what it takes, and what it
/// needs.
fn ops_schema(ops: &[(&str, &Value, &[&str], &[&str])]) -> Value {
    let mut properties = Map::new();
    properties.insert(
        "op".into(),
        json!({"enum": ops.iter().map(|(op, ..)| *op).collect::<Vec<_>>()}),
    );
    let mut variants = Vec::new();
    for (op, base, fields, required) in ops {
        for field in *fields {
            if let Some(schema) = base["properties"].get(*field) {
                properties
                    .entry((*field).to_owned())
                    .or_insert_with(|| schema.clone());
            }
        }
        let mut names = vec!["op"];
        names.extend(fields.iter());
        let mut needed = vec!["op"];
        needed.extend(required.iter());
        variants.push(json!({
            "properties": {"op": {"const": op}},
            "required": needed,
            "propertyNames": {"enum": names},
        }));
    }
    json!({
        "type": "object",
        "properties": properties,
        "required": ["op"],
        "oneOf": variants,
    })
}

/// `arguments` but `op`, and the `op`.
fn op_of(arguments: Value) -> Result<(String, Map<String, Value>), McpError> {
    let Value::Object(mut given) = arguments else {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            "the arguments are an object",
        ));
    };
    let op = match given.remove("op") {
        Some(Value::String(op)) => op,
        _ => {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "name what to do as `op`",
            ))
        }
    };
    Ok((op, given))
}

/// Refuse what of `given` is not one of `fields` of `op`.
fn only(op: &str, given: &Map<String, Value>, fields: &[&str]) -> Result<(), McpError> {
    if let Some(other) = given.keys().find(|name| !fields.contains(&name.as_str())) {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            format!(
                "`{op}` takes {}, not `{other}`",
                fields
                    .iter()
                    .map(|field| format!("`{field}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        ));
    }
    Ok(())
}

impl GaugeMcpRouter {
    /// `observe`: a reading, which changes nothing.
    pub(crate) fn observe(&self, arguments: Value) -> Result<Value, McpError> {
        let (op, given) = op_of(strip_top_level_nulls(arguments))?;
        let fields = match op.as_str() {
            "state" => return self.state(input(Value::Object(given))?),
            "frame" => FRAME_FIELDS,
            "measure" => MEASURE_FIELDS,
            "catalog" => CATALOG_FIELDS,
            other => {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    format!("no `observe` op `{other}`: `state`, `frame`, `measure`, or `catalog`"),
                ))
            }
        };
        only(&op, &given, fields)?;
        if op == "catalog"
            && let Some(Value::String(help)) = given.get("help")
            && help.contains('.')
        {
            if given.len() > 1 {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`help` with a field's path is asked alone",
                ));
            }
            return field_schema(help);
        }
        if given.is_empty() && op != "catalog" {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!("`{op}` says what to read; `state` reads the project as a whole"),
            ));
        }
        if op == "catalog" && given.is_empty() {
            return self.look(json!({"help": ""}));
        }
        self.look(Value::Object(given))
    }

    /// `observe` `state`.
    fn state(&self, query: StateQuery) -> Result<Value, McpError> {
        let catalog = self.catalog();
        let state = self.runtime.get_state()?;
        let (revision, project) =
            self.project_at_from_state(&state, &catalog, query.proposal.as_deref())?;
        let includes = |slice: StateSlice| query.include.contains(&slice);
        let mut ir = Map::new();
        ir.insert("schema".into(), json!("gauge.state.v1"));
        ir.insert("revision".into(), json!(revision));
        if let Some(id) = &query.proposal {
            ir.insert("proposal".into(), json!(id));
        }
        ir.insert("project".into(), json!(project.name));
        ir.insert("media".into(), json!(project.media.len()));
        ir.insert("sequences".into(), sequences_of(&project));
        let pending: Vec<Value> = state
            .proposals
            .iter()
            .filter(|entry| entry.is_pending())
            .map(|entry| {
                let mut said = json!({
                    "id": entry.proposal_id,
                    "version": entry.version,
                    "freshness": entry.freshness,
                    "author": entry.author.name,
                    "baseRevision": entry.base_revision,
                });
                if !entry.files.is_empty() {
                    said["files"] = json!(entry
                        .files
                        .iter()
                        .map(|file| &file.path)
                        .collect::<Vec<_>>());
                }
                said
            })
            .collect();
        ir.insert("proposals".into(), json!(pending));
        if !query.at.is_empty() {
            let sequence = program(&project, query.sequence.as_deref())?;
            let clock = Clock::of_sequence(sequence);
            let mut frames = Vec::new();
            for at in &query.at {
                let time = program_position(&project, sequence, at)?;
                let mut on: Vec<String> = sequence
                    .tracks
                    .iter()
                    .rev()
                    .filter(|track| track.enabled)
                    .flat_map(|track| &track.clips)
                    .filter(|clip| clip.start <= time && time < clip.start + clip.duration)
                    .map(|clip| clip.id.to_string())
                    .collect();
                if let Some(world) = sequence.world.as_ref() {
                    let f = time.flicks();
                    if let Some(out) = world.output.as_deref() {
                        for ov in &out.overlays {
                            if ov.is_active_at(f) {
                                on.push(ov.id.clone());
                            }
                        }
                        for c in &out.cuts {
                            if c.contains_out_flicks(f) {
                                on.push(c.id.clone());
                            }
                        }
                    }
                    if let Some(phys) = world.physics.as_deref() {
                        for d in &phys.domains {
                            on.push(d.id().to_owned());
                        }
                        for ms in &phys.media_sources {
                            if ms.enabled
                                && f >= ms.start_flicks
                                && ms
                                    .duration_flicks
                                    .is_none_or(|d| f < ms.start_flicks.saturating_add(d))
                            {
                                on.push(ms.id.clone());
                            }
                        }
                    }
                }
                frames.push(json!({"at": clock.print_position(time), "clips": on}));
            }
            ir.insert("frames".into(), json!(frames));
        }
        let mut clips = Map::new();
        if includes(StateSlice::Clips) || !query.clips.is_empty() {
            let document = print_document(&project, &catalog, PrintOptions::default());
            let wanted: Vec<String> = if query.clips.is_empty() {
                let mut ids: Vec<String> = project
                    .sequences
                    .iter()
                    .flat_map(|sequence| &sequence.tracks)
                    .flat_map(|track| &track.clips)
                    .map(|clip| clip.id.to_string())
                    .collect();
                for sequence in &project.sequences {
                    if let Some(world) = sequence.world.as_ref() {
                        if let Some(phys) = world.physics.as_deref() {
                            ids.extend(phys.domains.iter().map(|d| d.id().to_owned()));
                            ids.extend(phys.sensors.iter().map(|s| s.id.clone()));
                            ids.extend(phys.lights.iter().map(|l| l.id.clone()));
                            ids.extend(phys.media_sources.iter().map(|m| m.id.clone()));
                        }
                        if let Some(out) = world.output.as_deref() {
                            ids.extend(out.cuts.iter().map(|c| c.id.clone()));
                            ids.extend(out.overlays.iter().map(|o| o.id.clone()));
                        }
                    }
                }
                ids
            } else {
                query.clips.clone()
            };
            for id in wanted {
                let Some(lines) = clip_lines(&document, &id) else {
                    return Err(McpError::new(
                        McpCode::InvalidArguments,
                        format!("no clip `{id}` in the project"),
                    ));
                };
                clips.insert(id, json!(lines));
            }
        }
        let mut extra = Map::new();
        if includes(StateSlice::World) {
            let mut look = LookInput {
                world: Some(true),
                sequence: query.sequence.clone(),
                proposal: query.proposal.clone(),
                ..LookInput::default()
            };
            look.at = query.at.iter().take(1).cloned().collect();
            extra.insert("world".into(), self.look_world(&look)?);
        }
        if includes(StateSlice::Cast) {
            let mut listed = json!({});
            self.cast_listed(&mut listed);
            extra.insert("cast".into(), listed);
        }
        if includes(StateSlice::Models) {
            let listed = match gauge_generate::Generator::load() {
                Ok(models) => {
                    use gauge_engine::recipe::model::Generator as _;
                    json!(super::models_listed(models.catalog()))
                }
                Err(error) => json!({"error": error.to_string()}),
            };
            extra.insert("models".into(), listed);
        }
        if includes(StateSlice::ToMake) {
            extra.insert(
                "toMake".into(),
                json!(self.to_make(&project, query.proposal.is_some())),
            );
        }
        let ir = bounded(ir, clips, extra);
        let mut ir = ir;
        if includes(StateSlice::Document) {
            ir.insert(
                "document".into(),
                json!(print_document(
                    &project,
                    &catalog,
                    PrintOptions { annotate: true }
                )),
            );
        }
        Ok(Value::Object(ir))
    }

    /// `solve`: what one solver finds, as the edit it would be.
    pub(crate) fn solve(&self, arguments: Value) -> Result<Value, McpError> {
        let Value::Object(mut given) = strip_top_level_nulls(arguments) else {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "the arguments are an object",
            ));
        };
        let asked: Vec<&str> = SOLVERS
            .iter()
            .copied()
            .filter(|solver| given.contains_key(*solver))
            .collect();
        let [solver] = asked.as_slice() else {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!("give exactly one solver: {}", SOLVERS.join(", ")),
            ));
        };
        let solver = (*solver).to_owned();
        let mut fields = vec![solver.as_str()];
        fields.extend(SOLVE_CONTEXT);
        only(&solver, &given, &fields)?;
        if solver == "proxy"
            && let Some(proxy) = given.get("proxy")
            && (proxy.get("project").is_some() || proxy.get("vdtm").is_some())
        {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "`proxy` `project` and `vdtm` write projections into the project: `produce` `op: \"scene\"`",
            ));
        }
        let mut written = Vec::new();
        if let Some(arguments) = given.get_mut(&solver) {
            to_cache(arguments, &mut written)?;
        }
        let mut answer = self.look(Value::Object(given))?;
        // What it found names each file where it was asked to go, which is where the `tx` that
        // attaches it puts it.
        as_asked(&mut answer, &written);
        let (_, project) = self.project_at(None)?;
        // Each file a solver wrote is kept in the content store, for a `tx` to attach by its
        // `sha256`; one no edit ever names is not kept beyond it.
        let mut artifacts = Vec::new();
        for (asked, cached) in written {
            let source = self.dir.join(&cached);
            let kept = if source.is_file() {
                Some(
                    gauge_runtime::cas::put_file(&self.dir, &source)
                        .map_err(|error| McpError::new(McpCode::HandlerFailed, error.message))?,
                )
            } else {
                None
            };
            artifacts.push(json!({
                "path": asked,
                "from": cached,
                "sha256": kept.as_ref().map(|(name, _)| name),
                "bytes": kept.map(|(_, length)| length),
            }));
        }
        Ok(solved(answer, artifacts, &project))
    }

    /// `produce`: a deliverable or a making, by the tool that makes it.
    pub(crate) fn produce(&self, arguments: Value) -> Result<Value, McpError> {
        let (op, given) = op_of(strip_top_level_nulls(arguments))?;
        let Some((_, tool, fields, required)) = PRODUCE.iter().find(|(name, ..)| *name == op)
        else {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!(
                    "no `produce` op `{op}`: {}",
                    PRODUCE
                        .iter()
                        .map(|(name, ..)| format!("`{name}`"))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            ));
        };
        only(&op, &given, fields)?;
        if let Some(absent) = required.iter().find(|name| !given.contains_key(**name)) {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!("`{op}` needs `{absent}`"),
            ));
        }
        let tool = match *tool {
            "" => match given.get("job").and_then(Value::as_str) {
                Some(job) if job.starts_with("make-") => "make",
                _ => "render",
            },
            tool => tool,
        };
        if op == "scene" {
            let proxy = given.get("proxy").and_then(Value::as_object);
            if !proxy.is_some_and(|proxy| {
                proxy.keys().all(|key| key == "project" || key == "vdtm") && !proxy.is_empty()
            }) {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`scene` takes `proxy` with `project` or `vdtm`; the other proxy readings are `solve`'s",
                ));
            }
        }
        match tool {
            "make" => self.make(Value::Object(given)),
            "edit" => self.edit(Value::Object(given)),
            "look" => self.look(Value::Object(given)),
            _ => self.render(Value::Object(given)),
        }
    }
}

/// Each sequence of `project`: its rate, size, end, tracks, and Layer-P/E world summary.
fn sequences_of(project: &Project) -> Value {
    json!(project
        .sequences
        .iter()
        .map(|sequence| {
            let clock = Clock::of_sequence(sequence);
            let mut obj = json!({
                "id": sequence.id.to_string(),
                "rate": sequence.rate.to_string(),
                "size": format!("{}x{}", sequence.width, sequence.height),
                "end": clock.print_position(sequence.duration()),
                "tracks": sequence
                    .tracks
                    .iter()
                    .map(|track| {
                        format!(
                            "{} {} {}",
                            track.id,
                            match track.kind {
                                TrackKind::Video => "video",
                                TrackKind::Audio => "audio",
                                _ => "other",
                            },
                            track.clips.len()
                        )
                    })
                    .collect::<Vec<_>>(),
            });
            if let Some(world) = sequence.world.as_ref() {
                let phys = world.physics.as_deref();
                let out = world.output.as_deref();
                obj["world"] = json!({
                    "domains": phys.map_or(0, |p| p.domains.len()),
                    "sensors": phys.map_or(0, |p| p.sensors.len()),
                    "lights": phys.map_or(0, |p| p.lights.len()),
                    "mediaSources": phys.map_or(0, |p| p.media_sources.len()),
                    "cuts": out.map_or(0, |o| o.cuts.len()),
                    "overlays": out.map_or(0, |o| o.overlays.len()),
                });
            }
            obj
        })
        .collect::<Vec<_>>())
}

/// The lines of `document` that say the clip or Layer-P/E entity `id`: its own, and those under it.
fn clip_lines(document: &str, id: &str) -> Option<String> {
    const PREFIXES: &[&str] = &[
        "clip ",
        "visual_mesh ",
        "visual_text ",
        "rigid ",
        "cloth ",
        "fem ",
        "fluid ",
        "smoke ",
        "articulation ",
        "mpm ",
        "hair ",
        "sensor ",
        "light ",
        "media_source ",
        "cut ",
        "overlay ",
        "optical_op ",
        "audio_op ",
    ];
    let lines: Vec<&str> = document.lines().collect();
    let indent = |line: &str| line.len() - line.trim_start().len();
    let start = lines.iter().position(|line| {
        let trimmed = line.trim_start();
        PREFIXES.iter().any(|prefix| {
            trimmed
                .strip_prefix(prefix)
                .is_some_and(|rest| rest.split_whitespace().next() == Some(id))
        })
    })?;
    let depth = indent(lines[start]);
    let end = lines[start + 1..]
        .iter()
        .position(|line| line.trim().is_empty() || indent(line) <= depth)
        .map_or(lines.len(), |offset| start + 1 + offset);
    Some(
        lines[start..end]
            .iter()
            .map(|line| &line[depth..])
            .collect::<Vec<_>>()
            .join("\n"),
    )
}

/// `ir` with as many of `clips` and of `extra` as keep it within [`MAX_STATE_BYTES`], and
/// how many of each it leaves out.
fn bounded(
    mut ir: Map<String, Value>,
    clips: Map<String, Value>,
    extra: Map<String, Value>,
) -> Map<String, Value> {
    let json_len =
        |value: &Value| serde_json::to_vec(value).map_or(usize::MAX, |bytes| bytes.len());
    let map_len =
        |ir: &Map<String, Value>| serde_json::to_vec(ir).map_or(usize::MAX, |bytes| bytes.len());
    // Room kept for what says what was left out.
    const OMITTED: usize = 96;
    let mut current_bytes = map_len(&ir);
    let mut omitted = Map::new();
    for (name, value) in extra {
        let entry_bytes = json_len(&Value::String(name.clone()))
            .saturating_add(1) // `:`
            .saturating_add(json_len(&value))
            .saturating_add(usize::from(!ir.is_empty())); // `,`
        if current_bytes
            .saturating_add(entry_bytes)
            .saturating_add(OMITTED)
            <= MAX_STATE_BYTES
        {
            ir.insert(name, value);
            current_bytes = current_bytes.saturating_add(entry_bytes);
        } else {
            omitted.insert(name, json!(true));
        }
    }
    let mut kept = Map::new();
    let mut left = 0usize;
    if !clips.is_empty() {
        // Overhead of `,"clips":{}` (or `"clips":{}` if ir is empty).
        let wrapper_bytes = "\"clips\":{}".len() + usize::from(!ir.is_empty());
        let mut clips_bytes = 0usize;
        for (id, lines) in clips {
            let entry_bytes = json_len(&Value::String(id.clone()))
                .saturating_add(1)
                .saturating_add(json_len(&lines))
                .saturating_add(usize::from(!kept.is_empty()));
            let candidate = current_bytes
                .saturating_add(wrapper_bytes)
                .saturating_add(clips_bytes)
                .saturating_add(entry_bytes);
            if candidate.saturating_add(OMITTED) <= MAX_STATE_BYTES {
                kept.insert(id, lines);
                clips_bytes = clips_bytes.saturating_add(entry_bytes);
            } else {
                left += 1;
            }
        }
        if !kept.is_empty() {
            ir.insert("clips".into(), Value::Object(kept));
            current_bytes = current_bytes
                .saturating_add(wrapper_bytes)
                .saturating_add(clips_bytes);
        }
    }
    if left > 0 {
        omitted.insert("clips".into(), json!(left));
    }
    // Then the last of each list, frames before proposals before sequences, each counted.
    if current_bytes.saturating_add(OMITTED) > MAX_STATE_BYTES {
        for list in ["frames", "proposals", "sequences"] {
            while current_bytes.saturating_add(OMITTED) > MAX_STATE_BYTES {
                let Some(Value::Array(items)) = ir.get_mut(list) else {
                    break;
                };
                let Some(removed) = items.pop() else {
                    break;
                };
                let removed_bytes = json_len(&removed) + usize::from(!items.is_empty());
                current_bytes = current_bytes.saturating_sub(removed_bytes);
                *omitted.entry(list).or_insert(json!(0)) =
                    json!(omitted.get(list).and_then(Value::as_u64).unwrap_or(0) + 1);
            }
        }
    }
    if !omitted.is_empty() {
        ir.insert("omitted".into(), Value::Object(omitted));
    }
    ir
}

/// Point each file `arguments` asks a solver to write into [`SOLVE_CACHE`], saying where each
/// asked went; refuse `stage`, since what a solver finds is a `tx`'s to stage.
fn to_cache(arguments: &mut Value, written: &mut Vec<(String, String)>) -> Result<(), McpError> {
    match arguments {
        Value::Object(fields) => {
            if fields.get("stage") == Some(&Value::Bool(true)) {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`solve` stages nothing: apply its `patch` with `tx`",
                ));
            }
            fields.remove("stage");
            for (name, value) in fields.iter_mut() {
                if WRITES.contains(&name.as_str())
                    && let Value::String(path) = value
                {
                    let cached = format!(
                        "{SOLVE_CACHE}/{}",
                        path.trim_start_matches("./").replace(['/', '\\'], "_")
                    );
                    written.push((path.clone(), cached.clone()));
                    *value = Value::String(cached);
                } else {
                    to_cache(value, written)?;
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                to_cache(item, written)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Name in `value` each file [`to_cache`] moved by the path it was asked for.
fn as_asked(value: &mut Value, written: &[(String, String)]) {
    match value {
        Value::String(text) => {
            for (asked, cached) in written {
                if text.contains(cached.as_str()) {
                    *text = text.replace(cached.as_str(), asked);
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(|item| as_asked(item, written)),
        Value::Object(fields) => fields.values_mut().for_each(|item| as_asked(item, written)),
        _ => {}
    }
}

/// Keys of a solver's answer that say how well what it fits is fixed by what it saw.
const GAUGE: &[&str] = &[
    "gaugeRank",
    "unconstrained",
    "sensitivity",
    "identifiable",
    "nullspace",
    "gauge",
    "conditioning",
];
/// Keys of a solver's answer that say what went wrong or what to mind.
const DIAGNOSTICS: &[&str] = &[
    "warnings",
    "notes",
    "diagnostics",
    "cannot",
    "errors",
    "hint",
    "note",
];

/// A solver's answer as `solve` says it.
fn solved(answer: Value, artifacts: Vec<Value>, project: &Project) -> Value {
    let Value::Object(mut metrics) = answer else {
        return json!({
            "metrics": answer,
            "gaugeIdentifiability": {},
            "diagnostics": [],
            "casArtifacts": artifacts,
            "patch": [],
        });
    };
    let mut patch = Vec::new();
    let mut gauge = Map::new();
    let mut diagnostics = Vec::new();
    let mut images = Vec::new();
    let sequence = metrics
        .get("sequence")
        .and_then(Value::as_str)
        .map(str::to_owned);
    take_from(
        &mut metrics,
        &mut patch,
        &mut gauge,
        &mut diagnostics,
        &mut images,
        "",
    );
    for (name, value) in metrics.iter_mut() {
        if let Value::Object(inner) = value {
            take_from(
                inner,
                &mut patch,
                &mut gauge,
                &mut diagnostics,
                &mut images,
                name,
            );
        }
    }
    // A script of a project of several sequences says which it is of, as a staged one would.
    let multiple = project.sequences.len() > 1;
    let target = sequence.or_else(|| project.sequences.first().map(|s| s.id.to_string()));
    let patch: Vec<Value> = patch
        .into_iter()
        .filter(|script| !script.trim().is_empty())
        .map(|script| {
            let script = match &target {
                Some(id) if multiple && !script.trim_start().starts_with("use ") => {
                    format!("use {id}\n{}", script.trim())
                }
                _ => script.trim().to_owned(),
            };
            json!({"op": "script", "script": script})
        })
        .collect();
    let mut solved = json!({
        "metrics": metrics,
        "gaugeIdentifiability": gauge,
        "diagnostics": diagnostics,
        "casArtifacts": artifacts,
        "patch": patch,
    });
    if !images.is_empty() {
        solved["previewImages"] = json!(images);
    }
    solved
}

/// Move out of `fields` what `solve` says apart: scripts into `patch`, gauge readings,
/// diagnostics, and pictures.
fn take_from(
    fields: &mut Map<String, Value>,
    patch: &mut Vec<String>,
    gauge: &mut Map<String, Value>,
    diagnostics: &mut Vec<Value>,
    images: &mut Vec<Value>,
    under: &str,
) {
    let named = |name: &str| {
        if under.is_empty() {
            name.to_owned()
        } else {
            format!("{under}.{name}")
        }
    };
    if let Some(Value::String(script)) = fields.remove("script") {
        patch.push(script);
    }
    for key in GAUGE {
        if let Some(value) = fields.remove(*key) {
            gauge.insert(named(key), value);
        }
    }
    for key in DIAGNOSTICS {
        if let Some(value) = fields.remove(*key) {
            match value {
                Value::Array(items) => diagnostics.extend(items),
                Value::Null => {}
                other => diagnostics.push(json!({named(key): other})),
            }
        }
    }
    let pictures: BTreeSet<String> = fields
        .iter()
        .filter(|(_, value)| has_image(value))
        .map(|(name, _)| name.clone())
        .collect();
    for name in pictures {
        if let Some(value) = fields.remove(&name) {
            images.push(json!({"of": named(&name), "image": value}));
        }
    }
}

fn has_image(value: &Value) -> bool {
    match value {
        Value::Object(fields) => fields.contains_key("imageBase64"),
        Value::Array(items) => items.first().is_some_and(has_image),
        _ => false,
    }
}
