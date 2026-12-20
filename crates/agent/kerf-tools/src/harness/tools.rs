//! What an agent is told of the tools, and what each is given: the compact Turn-0 guide,
//! action-space tool descriptions, and typed input schemas (with full observation/workflow
//! manuals loaded on demand via `look(help="<topic>")` or `kerf://manual/<topic>`).

use super::{MAX_LOOK_FRAMES, MAX_SHEET_FRAMES};
use crate::{McpCode, McpError, ToolAnnotations};
use kerf_lang::reference_compact;
use kerf_model::Catalog;
use kerf_skills::Skill;
use schemars::generate::SchemaSettings;
use schemars::transform::RecursiveTransform;
use schemars::{json_schema, JsonSchema, Schema, SchemaGenerator};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer};
use serde_json::{json, Value};
use std::borrow::Cow;
use std::collections::BTreeMap;

const GUIDE: &str = "You edit video in Kerf. A project is a `.kerf` text document \
(annotated with clip ends and source outs).

## Tools (Code-First 3-Tool Surface)
- `observe`: reads state, frames, G-buffers, numeric measures, catalog, manuals, and skills; changes nothing.
- `python`: runs sandboxed Python with the bundled `kpy` SDK (`Project`, `Sequence`, `World`, `Scene3D`, `Kernel`, `Transition`, `kpy.solve`, `kpy.posterior`) and automatically collects the CAS `proposals` it submits (`Project.submit()` / `World.submit()`: accepted where the person allows, else staged; `help: \"python\"`).
- `produce`: renders video (the finished file too: `render` `quality: \"master\"` or `\"review\"` into `deliveries/`, then `job` with `wait` and say where it is), hands off `.otio`/`.fcpxml` and `.srt`/`.vtt` captions, exports `.kpb`/`.kpb2`, saves `.kerfpreset`, and runs generation `make` steps.

## Authoring & manuals
- Compute edits, curves, 3D `.glb` geometry, 4D `World` scenes, `Kernel`/`Transition` shaders, `.cube` LUTs, and Rust solver passes (`kpy.solve.*`) in Python via `python`, submitting atomically with `Project.submit()` / `World.submit()` (internal `kerf tx` / `kerf look` handles transactions and CAS attachments).
- A shot that follows a reference video is one loop: measure it (`kpy.solve.track_camera`, `cuts`, `horizon`, `match_grade`, `match_sensor`), author a 3D scene, compare/fit passes (`kpy.solve.fit_scene`, `fit`), refine, then generate pixels (`produce` `make`). Measurements are targets, never the result (`skill: \"proxy-scene\"`).
- Manuals: `observe` `catalog` `help: \"<topic>\"` (`\"\"` lists them; or `kerf://manual/<topic>`); playbooks: `skill: \"<name>\"` (or `kerf://skill/<name>`).

## Editorial standards
Work like an editor. Inspect footage before choosing ranges, and verify proposals (preview, \
check findings, `snapped`, `proposal` frames/transcript/cuts) before finishing. Base every time, word, \
and frame on what you observed; never invent them. A `captions` line requires a prior \
`observe` `measure` with `media` and `transcript`. A refused script names the line and clip that stopped it.";

/// Fixed Turn-0 system prompt: compact guide, compact language reference, and
/// progressive-disclosure skill index (stable prefix for KV prompt caching).
pub fn system_prompt(skills: &[Skill]) -> String {
    kerf_skills::compose_system_prompt(
        &format!("{GUIDE}\n\n{}", reference_compact(Catalog::builtin())),
        skills,
    )
}

/// What a time is given as, said of each argument that takes one.
const TIME: &str = "Timecode (`01:00:04:12`), frames (`96f`), or seconds (`4.5s`).";
/// What a position of the sequence takes besides.
const ANCHORS: &str = "Or anchor (`c3.end-1f`, `c3.start`, marker id, `end`, `c3@<media tc>`).";
const PROPOSAL: &str = "Pending proposal id to inspect.";
const SEQUENCE: &str = "Sequence id (default: first sequence).";

pub(crate) fn metadata(name: &str) -> Option<(&'static str, Value, ToolAnnotations)> {
    Some(match name {
        "look" => (
            "Read project state, media, frames, G-buffers, numeric analyses, catalog, playbooks (`skill`), or topic manuals (`help`). No arguments returns the annotated document, proposals, `unplaced`, `toMake`, `cast`, `styles`, `brand`, and `models`.",
            input_schema::<LookInput>(),
            ToolAnnotations {
                read_only_hint: Some(true),
                destructive_hint: Some(false),
                idempotent_hint: Some(true),
            },
        ),
        "edit" => (
            "Run an edit script atomically as a reviewable proposal (returns diff, check findings, `snapped`, and before/after preview sheets; auto-accepted when user permissions allow). Supports `extend`/`revise`/`forward`, `restoreTake`, `carry`, `cast`, `scopes`, and `.kerfpreset` save/apply (`look(help=\"edit\")`).",
            input_schema::<EditInput>(),
            ToolAnnotations {
                read_only_hint: Some(false),
                destructive_hint: Some(false),
                idempotent_hint: Some(false),
            },
        ),
        "render" => (
            "Render a sequence (or `from`–`to` range, or `proposal`) to video as an async `job`, write a lossless `.kpb` G-buffer `bundle`, or export `.otio`/`.fcpxml` and `.srt`/`.vtt` captions via `handoff` (`look(help=\"handoff\")`).",
            input_schema::<RenderInput>(),
            ToolAnnotations {
                read_only_hint: Some(false),
                destructive_hint: Some(false),
                idempotent_hint: Some(false),
            },
        ),
        "tx" => (
            "Change the project: one atomic transaction on `baseRevision`, made one proposal: accepted at once where the person allows an agent's edits, else staged for their review (`stage`: always left for review). Other modes act on this agent's own proposal or last step. Returns `{proposal, status, revision, targets, detail}` (diff, checks, `snapped`, previews; `help: \"tx\"`).",
            input_schema::<super::tx::TransactionEnvelope>(),
            ToolAnnotations {
                read_only_hint: Some(false),
                destructive_hint: Some(false),
                idempotent_hint: Some(false),
            },
        ),
        _ => return None,
    })
}

/// The input schema of a tool that reads its arguments into `T`, as an agent is shown it:
/// `T`'s schema, with each type in it written out in place, less what [`as_written`] leaves
/// out.
pub(crate) fn input_schema<T: JsonSchema>() -> Value {
    let mut schema = SchemaSettings::draft2020_12()
        .with(|settings| {
            settings.meta_schema = None;
            settings.inline_subschemas = true;
        })
        .with_transform(RecursiveTransform(as_written))
        .into_generator()
        .into_root_schema_for::<T>();
    // The type's name, which tells an agent nothing.
    schema.remove("title");
    schema.to_value()
}

/// Leave out of a schema what schemars adds and the input schemas do not say, which agents
/// have been shown and work by: a number's `format`, a field's `default` (where it matters,
/// the field's description says it), and the `null` schemars adds to an optional field's
/// type. The schemas say what a field is when it is given.
fn as_written(schema: &mut Schema) {
    let Some(object) = schema.as_object_mut() else {
        return;
    };
    object.remove("format");
    object.remove("default");
    // A choice of words is an `enum`: what each means is said where the field is described,
    // not once more per word.
    let words: Option<Vec<Value>> = match object.get("oneOf") {
        Some(Value::Array(variants)) if !variants.is_empty() => variants
            .iter()
            .map(|variant| {
                let fields = variant.as_object()?;
                let only_said = fields
                    .keys()
                    .all(|key| matches!(key.as_str(), "const" | "description" | "type"));
                only_said
                    .then(|| fields.get("const").filter(|word| word.is_string()).cloned())
                    .flatten()
            })
            .collect(),
        _ => None,
    };
    if let Some(words) = words {
        object.remove("oneOf");
        object.insert("type".to_owned(), Value::from("string"));
        object.insert("enum".to_owned(), Value::Array(words));
    }
    if let Some(Value::Array(types)) = object.get_mut("type") {
        types.retain(|name| name != "null");
        if let [only] = types.as_slice() {
            let only = only.clone();
            object.insert("type".to_owned(), only);
        }
    }
}

/// What `cuts` is said to take: `true`, `false`, or an object. What the object says is in the
/// field's description; the schema does not list it.
fn true_or_object(_: &mut SchemaGenerator) -> Schema {
    json_schema!({"type": ["boolean", "object"]})
}

// On a type that derives `JsonSchema`, a doc comment is what an agent is shown: on a field,
// its description in the input schema, and on the type, the description of a field of that
// type that has none of its own. What is said of these for the code alone is a plain comment.

#[derive(Debug, Default, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct LookInput {
    /// Load a full editorial playbook by exact name (or `""` to list all). Use alone.
    pub(super) skill: Option<String>,
    /// A manual topic (`""` lists them), or a field's whole schema as `<tool>.<field>` (`solve.proxy.fitScene`). Use alone.
    pub(super) help: Option<String>,
    /// Inspect a `.kerfpreset` file (slots, `fits`, `made`). Use alone; see `help: "presets"`.
    pub(super) preset: Option<String>,
    /// List `.kerfpreset` files in the project. Use alone with `true`.
    #[serde(default)]
    pub(super) presets: bool,
    /// Inspect every parameter of one effect, transition, generator, or clip property id. Use alone.
    pub(super) effect: Option<String>,
    /// Search effects, transitions, generators, and clip properties by intent words (e.g. `"glow neon"`). Use alone or with `area`.
    pub(super) effects: Option<String>,
    /// Inspect a font family/face (`style`, `weight`, variable axes); `""` lists all families. Use alone.
    pub(super) font: Option<String>,
    /// With `effects`: filter by editor area.
    #[schemars(extend("enum" = kerf_model::Area::ALL.map(kerf_model::Area::name)))]
    pub(super) area: Option<String>,
    /// Media id to inspect (index, takes, source frames/sheet/transcript).
    pub(super) media: Option<String>,
    #[serde(default, deserialize_with = "one_or_many_strings")]
    #[schemars(
        length(min = 1, max = MAX_LOOK_FRAMES),
        description = format!("Frames to read: media positions with `media`, else sequence positions. {TIME} {ANCHORS}")
    )]
    pub(super) at: Vec<String>,
    /// Local speech transcript (up to 15 min/call) of `media` or sequence; reports `unheard` speech-like gaps.
    #[serde(default)]
    pub(super) transcript: bool,
    /// With `transcript`: include per-word timings for speech cuts.
    #[serde(default)]
    pub(super) words: bool,
    /// Bounded raw audio clip (16 kHz mono WAV, up to 2 min/call) of `media` or sequence for native audio models; requires no whisper sidecar.
    #[serde(default)]
    pub(super) audio: bool,
    /// With `at`: numeric luma/RGB/zones/histogram/vectorscope/HDR scopes (`before` included with `proposal`). See `help: "scopes"`.
    #[serde(default)]
    pub(super) scopes: bool,
    /// With `media`: shot camera motion and LUFS loudness fact sheet.
    #[serde(default)]
    pub(super) facts: bool,
    /// Check title/caption readability contrast over `from`–`to`.
    #[serde(default)]
    pub(super) contrast: bool,
    /// Measure sequence EBU R128 loudness (LUFS, range, truePeak). Use with `sequence`/`proposal` only.
    #[serde(default)]
    pub(super) loudness: bool,
    /// Audio/speech cut audit (`true` or `{"pauses": <seconds>}` min 0.3): unclean cuts, `joins`, `pauses`, `repeats`, `restarts` (`cutTo`). See `help: "cuts"`.
    #[serde(default)]
    #[schemars(schema_with = "true_or_object")]
    pub(super) cuts: Option<Toggle<CutsWith>>,
    /// Eye-trace across video cuts between guided shots (`true` or `{"subjects": {"<media>": "<clip>"}}`). See `help: "eye"`.
    pub(super) eye: Option<Toggle<EyeWith>>,
    /// Zero-model visual tracker over `from`–`to`: point (`x`,`y`), planar (`corners`), roto (`inside`/`outside`/`box`), or 3D solve (`camera: true`). See `help: "track"`.
    pub(super) track: Option<TrackInput>,
    /// Multicam audio alignment for media ids (offsets, drift/jumps, `script`). See `help: "sync"`.
    #[serde(default)]
    pub(super) sync: Vec<String>,
    /// Contact sheet of N frames over `from`–`to` as one image (`media` or sequence, optional `pass`).
    #[schemars(range(min = 2, max = MAX_SHEET_FRAMES))]
    pub(super) sheet: Option<usize>,
    #[schemars(description = format!("Range start. {TIME} {ANCHORS}"))]
    pub(super) from: Option<String>,
    /// Range end.
    pub(super) to: Option<String>,
    /// Frame width in pixels (default 960; 320 per contact-sheet tile).
    #[schemars(range(min = 64, max = 1920))]
    pub(super) width: Option<u32>,
    /// With `at` or `sheet` on a sequence: G-buffer pass (`clay`, `cue`, `depth`, `relative`, `normals`, `motion`, `ids`) instead of `picture`.
    #[schemars(extend("enum" = ["picture", "clay", "cue", "depth", "relative", "normals", "motion", "ids"]))]
    pub(super) pass: Option<String>,
    #[schemars(description = SEQUENCE)]
    pub(super) sequence: Option<String>,
    #[schemars(description = PROPOSAL)]
    pub(super) proposal: Option<String>,
    /// Inspect a project file or folder (`"."`, `"media"`) and return `media add` lines. Use alone.
    pub(super) file: Option<String>,
    /// With `at` on a sequence: GPU/CPU render attribution and per-frame ms cost.
    #[serde(default)]
    pub(super) cost: bool,
    /// With `at` on a sequence: per-clip screen-space `box`, visible share, occlusion (`hidden`/`by`), and `edges`. See `help: "shows"`.
    #[serde(default)]
    pub(super) shows: bool,
    /// 3D floor contact check (`floats`, `sunk`, `through`, grounding `script`). See `help: "stands"`.
    #[serde(default)]
    pub(super) stands: bool,
    /// Full-shot spatiotemporal interaction compiler report (screen overlaps vs 3D contacts, sub-frame Z-order swaps, occlusions, frame crossings).
    #[serde(default)]
    pub(super) interactions: bool,
    /// Beat/onset keyframes for a `gen=signal@1` clip from an audio clip (`of`, `clip`, `hold`). Use alone.
    pub(super) signal: Option<SignalInput>,
    /// Inspect a `gen=mesh@1` glTF clip, extract embedded/external cameras, align sets (`beside`), or fit scale (`fits`). See `help: "mesh"`.
    pub(super) mesh: Option<MeshInput>,
    /// Compare a take's estimated depth media against the sequence guide's depth pass. See `help: "takes"`.
    pub(super) follows: Option<String>,
    /// Track one guide clip's subject in a generated take (`take`, `clip`). See `help: "takes"`.
    pub(super) placed: Option<PlacedInput>,
    /// Combined `follows` + `placed` take score (`take`, `depth`, `clips`). See `help: "takes"`.
    pub(super) held: Option<HeldInput>,
    /// Shot step DAG (`nodes`, `edges`, `takes`, `cannot`) for a generated media id. See `help: "takes"`.
    pub(super) graph: Option<String>,
    /// Score all kept takes of a generated media against its guide (`overlap`, `best`). See `help: "takes"`.
    pub(super) takes: Option<String>,
    /// Physics/camera/avoidance solver (`clip`+`target`+`at`, cloth `clip`, `follow`, `cameraPath`, `separate`). See `help: "direct"`.
    pub(super) direct: Option<DirectInput>,
    /// Fit an authored 3D proxy to the reference and check it (`compare`, `fitScene`, `autoBlock`, `horizon`, `matte`, `coverage`, `lift`, `fit`/`fitTrack`, `refs`, `trustOut`, `project`, `vdtm`). See `help: "proxy"`.
    pub(super) proxy: Option<ProxyInput>,
    /// Differentiable ASC CDL auto-grade solver (`clip`, `targetAt`/`targetMedia`) → `fx kernel.fx@1 stdlib="grade.cdl"` script.
    #[serde(rename = "matchGrade")]
    pub(super) match_grade: Option<MatchGradeInput>,
    /// L5 optical PSF & grain matcher (`clip`, `targetAt`/`targetMedia`) → `fx` script. See `help: "stability"`.
    #[serde(rename = "matchSensor")]
    pub(super) match_sensor: Option<MatchSensorInput>,
    /// Temporal stability audit (`true` or `{"maxFrames"?, "compensateCamera"?, "regions"?}`) over `from`–`to`. See `help: "stability"`.
    #[serde(default)]
    #[schemars(schema_with = "true_or_object")]
    pub(super) flicker: Option<Toggle<FlickerWith>>,
    /// Reynolds-Transport 7-DoF rigid or 4D trajectory adjoint fit (`clip` against `matte` or raw-video `box`). See `help: "proxy"`.
    pub(super) fit: Option<AdjointFitInput>,
    /// Zero-model GRIC SO(3)/SE(3) moving-camera tracker → `gen=camera@1` keyframes. See `help: "track"`.
    #[serde(rename = "trackCamera")]
    pub(super) track_camera: Option<TrackCameraInput>,
    /// O(1) hard-edged `Pass::Ids` pixel pick at normalized `{x, y, at?}` returning the hit clip id.
    pub(super) pick: Option<PickInput>,
    /// The compact (< 4 KB) 4D world sheet (`kerf.world.sheet.v1`), at one `at`, of `sequence` or `proposal`.
    #[serde(default)]
    pub(super) world: Option<bool>,
    /// 4-class Geometry Spreadsheet (`true` or `{"clip"?, "rows"?}`) for `gen=mesh@1` clips at `at`.
    #[serde(default)]
    #[schemars(schema_with = "true_or_object")]
    pub(super) geo: Option<Toggle<GeoSpreadsheetWith>>,
}

/// Optional filter for `observe(op="measure", geo={...})`.
#[derive(Debug, Default, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct GeoSpreadsheetWith {
    /// Optional clip id to inspect (default: every `gen=mesh@1` clip in the sequence).
    pub(super) clip: Option<String>,
    /// Maximum sample rows per attribute column (default 16, max 256).
    pub(super) rows: Option<usize>,
}

/// What `cuts` or `eye` is given: `true`, or an object that says more of what is asked
/// (`With`). It takes whatever it is given, and keeps what is neither as `Wrong`, to be
/// refused where `look` reads it: a call is refused for the arguments `look` reads first
/// before it is refused for this one.
#[derive(Debug)]
pub(super) enum Toggle<T> {
    Off,
    On,
    With(T),
    Wrong,
}

impl<'de, T: DeserializeOwned> Deserialize<'de> for Toggle<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(match Value::deserialize(deserializer)? {
            Value::Bool(false) => Self::Off,
            Value::Bool(true) => Self::On,
            with @ Value::Object(_) => serde_json::from_value(with).map_or(Self::Wrong, Self::With),
            _ => Self::Wrong,
        })
    }
}

impl<T: JsonSchema> JsonSchema for Toggle<T> {
    fn schema_name() -> Cow<'static, str> {
        format!("Toggle_{}", T::schema_name()).into()
    }

    fn inline_schema() -> bool {
        true
    }

    fn json_schema(generator: &mut SchemaGenerator) -> Schema {
        let mut schema = T::json_schema(generator);
        schema.insert("type".to_owned(), json!(["boolean", "object"]));
        schema
    }
}

// What `cuts` says as an object: from what length a pause is listed, in seconds.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct CutsWith {
    #[serde(default, deserialize_with = "given")]
    pub(super) pauses: Option<f64>,
}

// What `eye` says as an object: the clip of its guide the eye is on in a shot, by the
// shot's media.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct EyeWith {
    /// Map of generated shot media id to the guide clip id the eye tracks in that shot.
    #[serde(default, deserialize_with = "given")]
    pub(super) subjects: Option<BTreeMap<String, String>>,
}

/// A field that is a `T` where it is given: `null` is not one, where an `Option` read as it
/// comes would take it as the field not given.
fn given<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    deserializer: D,
) -> Result<Option<T>, D::Error> {
    T::deserialize(deserializer).map(Some)
}

// A take of a media, to go back to the steps it was made from.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct RestoreInput {
    /// Generated media id whose take steps should be restored.
    pub(super) media: String,
    /// 1-based kept take number to restore.
    #[schemars(range(min = 1))]
    pub(super) take: u32,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = fields_unsaid)]
pub(super) struct HeldInput {
    /// Generated take media id to evaluate.
    pub(super) take: String,
    /// Estimated depth media id corresponding to `take`.
    pub(super) depth: String,
    /// Guide sequence clip ids to score for spatial alignment.
    pub(super) clips: Vec<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = fields_unsaid)]
pub(super) struct PlacedInput {
    /// Generated take media id to inspect.
    pub(super) take: String,
    /// Guide sequence clip id whose subject to locate in `take`.
    pub(super) clip: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = fields_unsaid)]
pub(super) struct PickInput {
    /// Normalized horizontal viewport coordinate in `0.0..=1.0` (left to right).
    pub(super) x: f64,
    /// Normalized vertical viewport coordinate in `0.0..=1.0` (top to bottom).
    pub(super) y: f64,
    /// Sequence position to sample (default: `0f`).
    pub(super) at: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = fields_unsaid)]
pub(super) struct MeshInput {
    /// Target `gen=mesh@1` clip id.
    pub(super) clip: String,
    /// Embedded glTF camera name or 0-based index to extract as keyframes.
    pub(super) camera: Option<CameraName>,
    /// External camera-path file (relative to project folder) to import onto `clip`.
    pub(super) from: Option<String>,
    /// 0-based frame of `from` whose camera space the mesh file is in (default 0).
    pub(super) frame: Option<usize>,
    /// Frame rate (fps) of the external camera path `from`.
    #[schemars(extend("exclusiveMinimum" = 0))]
    pub(super) rate: Option<f64>,
    /// Scale factor converting one unit of `from` into the mesh file's units.
    #[schemars(extend("exclusiveMinimum" = 0))]
    pub(super) scale: Option<f64>,
    /// Another mesh clip id whose file is in the same space as this one's, to place them together.
    pub(super) beside: Option<String>,
    /// Footage media id that `from` tracks, used to solve metric `scale`.
    pub(super) fits: Option<String>,
    /// Override vertical field-of-view in degrees (`0 < lens < 180`).
    #[schemars(extend("exclusiveMinimum" = 0, "exclusiveMaximum" = 180))]
    pub(super) lens: Option<f64>,
    /// Camera clip id to write extracted camera keyframes onto.
    #[serde(rename = "as")]
    pub(super) onto: Option<String>,
    /// Return posed world-space skin/cage joint handles (`index`, `name`, `world`, `axes`).
    #[serde(default)]
    pub(super) handles: bool,
    /// Sequence position at which to evaluate `handles` (default: clip start).
    pub(super) at: Option<String>,
    /// Stage the generated edit script immediately as a reviewable proposal.
    #[serde(default)]
    pub(super) stage: bool,
}

/// A camera of a mesh's file, by its name or its number, as text: a number is read as the
/// text it is written as, and so is anything else given.
#[derive(Debug)]
pub(super) struct CameraName(pub(super) String);

impl<'de> Deserialize<'de> for CameraName {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(Self(match Value::deserialize(deserializer)? {
            Value::String(name) => name,
            other => other.to_string(),
        }))
    }
}

impl JsonSchema for CameraName {
    fn schema_name() -> Cow<'static, str> {
        "CameraName".into()
    }

    fn inline_schema() -> bool {
        true
    }

    fn json_schema(_: &mut SchemaGenerator) -> Schema {
        json_schema!({"type": ["string", "integer"]})
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = fields_unsaid)]
pub(crate) struct MatchGradeInput {
    /// Clip id to solve an ASC CDL grade for.
    pub(crate) clip: String,
    /// Sequence position of `clip` to sample (default: clip midpoint).
    pub(crate) at: Option<String>,
    /// Sequence position of the reference look to match.
    #[serde(rename = "targetAt")]
    pub(crate) target_at: Option<String>,
    /// Reference media id whose color palette to match.
    #[serde(rename = "targetMedia")]
    pub(crate) target_media: Option<String>,
    /// Stage the generated `fx kernel.fx@1 stdlib="grade.cdl"` script immediately as a proposal.
    #[serde(default)]
    pub(crate) stage: bool,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = fields_unsaid)]
pub(crate) struct MatchSensorInput {
    pub(crate) clip: String,
    pub(crate) at: Option<String>,
    #[serde(rename = "targetAt")]
    pub(crate) target_at: Option<String>,
    #[serde(rename = "targetMedia")]
    pub(crate) target_media: Option<String>,
    #[serde(default)]
    pub(crate) stage: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FlickerWith {
    #[serde(rename = "maxFrames")]
    pub(crate) max_frames: Option<usize>,
    #[serde(rename = "compensateCamera")]
    pub(crate) compensate_camera: Option<bool>,
    pub(crate) regions: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = fields_unsaid)]
pub(crate) struct DirectInput {
    /// Moving 3D clip id to solve a launch for, or a cloth's to read.
    pub(crate) clip: Option<String>,
    /// World-space `[x, y, z]` target position at `at`.
    pub(crate) target: Option<[f64; 3]>,
    /// Sequence position `clip` reaches `target` at, or a cloth is read to.
    pub(crate) at: Option<String>,
    /// Target 3D clip id for a tracking camera to follow.
    pub(crate) follow: Option<String>,
    /// Procedural camera rig motion (`orbit`, `crane`, or `whip`).
    #[serde(rename = "cameraPath")]
    #[schemars(extend("enum" = ["orbit", "crane", "whip"]))]
    pub(crate) camera_path: Option<String>,
    /// Angular sweep in degrees for `cameraPath` (`orbit` / `whip`).
    pub(crate) degrees: Option<f64>,
    /// Vertical lift distance for `cameraPath: "crane"`.
    pub(crate) rise: Option<f64>,
    /// Focus distance from camera for `cameraPath`.
    #[serde(rename = "focusDepth")]
    pub(crate) focus_depth: Option<f64>,
    /// Clip ids to separate via collision-avoidance steering.
    #[serde(default)]
    pub(crate) separate: Vec<String>,
    /// Collision avoidance radius per separated actor.
    pub(crate) radius: Option<f64>,
    /// Extra safety clearance margin between separated actors.
    pub(crate) margin: Option<f64>,
    /// Control barrier function stiffness gain `gamma` for `separate`.
    pub(crate) gamma: Option<f64>,
    /// Camera clip id to write generated camera keyframes onto (default: `"cam"`).
    pub(crate) camera: Option<String>,
    /// World-space `[dx, dy, dz]` camera offset when following `follow`.
    pub(crate) offset: Option<[f64; 3]>,
    /// Temporal smoothing factor for tracking camera motion.
    pub(crate) smoothing: Option<f64>,
    /// Vertical field-of-view in degrees for generated camera keyframes.
    pub(crate) fov: Option<f64>,
    /// Keyframe sampling stride in frames (minimum 1).
    #[schemars(range(min = 1))]
    pub(crate) every: Option<u32>,
    /// Stage the generated edit script immediately as a reviewable proposal.
    #[serde(default)]
    pub(crate) stage: bool,
    /// Differentiable Signal Temporal Logic (STL) trajectory director over XPBD physics.
    pub(crate) stl: Option<StlDirectInput>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = fields_unsaid)]
pub(crate) struct StlConstraintInput {
    /// Predicate kind (`minClearance`, `maxDistance`, `reachPoint`, `inFrontOf`, `abovePlane`, `speedBelow`, `speedAbove`).
    #[schemars(extend("enum" = [
        "minClearance",
        "maxDistance",
        "reachPoint",
        "inFrontOf",
        "abovePlane",
        "speedBelow",
        "speedAbove"
    ]))]
    pub(crate) kind: String,
    /// Temporal operator: `always` (globally G, default) or `eventually` (finally F).
    #[schemars(extend("enum" = ["always", "eventually"]))]
    pub(crate) temporal: Option<String>,
    /// Temporal window start (default `"0s"`).
    pub(crate) from: Option<String>,
    /// Temporal window end (e.g. `"1.5s"` or `"36f"`).
    pub(crate) to: String,
    /// Primary clip id (defaults to `stl.clip`).
    pub(crate) a: Option<String>,
    /// Secondary clip id (required for `minClearance`, `maxDistance`, `inFrontOf`).
    pub(crate) b: Option<String>,
    /// World-space `[x, y, z]` target position (for `reachPoint`).
    pub(crate) target: Option<[f64; 3]>,
    /// World-space plane normal `[nx, ny, nz]` (for `abovePlane`, default `[0, -1, 0]`).
    pub(crate) normal: Option<[f64; 3]>,
    /// Signed threshold (`minDist`, `maxDist`, `radius`, `minMargin`, `offset`, `maxSpeed`, or `minSpeed`).
    pub(crate) value: f64,
    /// Negate the atomic predicate before applying the temporal operator.
    #[serde(default)]
    pub(crate) negate: bool,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = fields_unsaid)]
pub(crate) struct StlDirectInput {
    /// Dynamic 3D physics clip id whose initial velocity is synthesized.
    pub(crate) clip: String,
    /// Declarative spatiotemporal constraints combined by conjunction.
    pub(crate) constraints: Vec<StlConstraintInput>,
    /// Optional initial velocity guess `[vx, vy, vz]` (defaults to the clip's current velocity).
    #[serde(rename = "initialVelocity")]
    pub(crate) initial_velocity: Option<[f64; 3]>,
    /// Target exact robustness margin (default `0.02`).
    #[serde(rename = "targetMargin")]
    pub(crate) target_margin: Option<f64>,
    /// Optional velocity axes to hold fixed via `GaugeConnection` horizontal projection (`"x"`, `"y"`, `"z"`).
    #[serde(default, rename = "lockAxes")]
    pub(crate) lock_axes: Vec<String>,
    /// Optional bullet-time freeze window `[freezeStart, freezeDuration]` under which STL is evaluated.
    #[serde(rename = "freezeWindow")]
    pub(crate) freeze_window: Option<[String; 2]>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = fields_unsaid)]
pub(crate) struct LiftObsInput {
    /// 0-based sequence frame index of the 2D observation.
    pub(crate) frame: i64,
    /// Normalized horizontal image coordinate `[0, 1]`.
    pub(crate) u: f64,
    /// Normalized vertical image coordinate `[0, 1]`.
    pub(crate) v: f64,
    /// Optional observed vertical screen height fraction `[0, 1]`.
    #[serde(rename = "heightShare")]
    pub(crate) height_share: Option<f64>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = fields_unsaid)]
pub(crate) struct LiftInput {
    /// 3D proxy clip id to lift from 2D observations into world space.
    pub(crate) clip: String,
    /// Multi-frame 2D contact/centroid observations to lift.
    pub(crate) points: Vec<LiftObsInput>,
    /// World-space ground plane Y elevation (default: `0.55`).
    #[serde(rename = "groundY")]
    pub(crate) ground_y: Option<f64>,
    /// Trajectory smoothness regularization weight.
    pub(crate) smooth: Option<f64>,
    /// Known real-world height of the object in world units.
    pub(crate) height: Option<f64>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = fields_unsaid)]
pub(crate) struct AutoBlockInput {
    /// Atomic 3D seed kind (`box`, `ball`, `cylinder`, or `sheet`; prefer authored `kpy.Geo` `.glb`/`.usda` assets for hero geometry).
    #[schemars(extend("enum" = ["box", "ball", "cylinder", "sheet"]))]
    pub(crate) kind: Option<String>,
    /// Target clip id for the generated 3D proxy block.
    pub(crate) clip: Option<String>,
    /// Normalized `[x, y]` foreground seed points inside the subject.
    #[serde(default)]
    #[schemars(with = "Vec<Vec<f64>>")]
    pub(crate) inside: Vec<[f64; 2]>,
    /// Normalized `[x, y]` background seed points outside the subject.
    #[serde(default)]
    #[schemars(with = "Vec<Vec<f64>>")]
    pub(crate) outside: Vec<[f64; 2]>,
    /// Normalized `[x0, y0, x1, y1]` subject bounding box.
    #[serde(rename = "box")]
    #[schemars(with = "Option<Vec<f64>>")]
    pub(crate) bbox: Option<[f64; 4]>,
    /// Range start position for tracking and blocking.
    pub(crate) from: Option<String>,
    /// Range end position for tracking and blocking.
    pub(crate) to: Option<String>,
    /// World-space ground plane Y elevation.
    #[serde(rename = "groundY")]
    pub(crate) ground_y: Option<f64>,
    /// Trajectory smoothness regularization weight.
    pub(crate) smooth: Option<f64>,
    /// Number of trajectory spline knots (`2..=6`).
    #[schemars(range(min = 2, max = 6))]
    pub(crate) knots: Option<usize>,
    /// Run Reynolds-Transport adjoint refinement after initial lifting.
    pub(crate) refine: Option<bool>,
    /// Also synthesize an enclosing room/stage proxy clip.
    #[serde(rename = "addRoom")]
    #[serde(default)]
    pub(crate) add_room: bool,
    /// Project-relative path to write the subject's tracked silhouette to, as a matte video.
    #[serde(rename = "matteOut")]
    pub(crate) matte_out: Option<String>,
    /// Project-relative output path for the per-pixel trust map video.
    #[serde(rename = "trustOut")]
    pub(crate) trust_out: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = fields_unsaid)]
pub(crate) struct CompareInput {
    /// Project-relative reference video or media id, its first frame at the sequence's start.
    pub(crate) reference: String,
    /// Sequence positions to compare at (`"0f"`, `"1.5s"`); without them, `frames` evenly spaced.
    #[serde(default)]
    pub(crate) at: Vec<String>,
    /// Evenly spaced frames to compare when `at` is not given (`1..=24`, default 6).
    #[schemars(range(min = 1, max = 24))]
    pub(crate) frames: Option<usize>,
    /// Clip ids whose `x`, `y`, `z`, `scale` and `rotate_y` are weighed: how far a step of each moves the picture (`sensitivity`), and the combinations it does not fix (`unconstrained`).
    #[serde(default)]
    pub(crate) weigh: Vec<String>,
    /// Project-relative `.png` to write the worst frame to, the reference with the scene's region boundaries over it in red.
    pub(crate) overlay: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = fields_unsaid)]
pub(crate) struct FitSceneInput {
    /// Project-relative reference video or media id, its first frame at the sequence's start.
    pub(crate) reference: String,
    /// Sequence positions to fit at; without them, `frames` evenly spaced.
    #[serde(default)]
    pub(crate) at: Vec<String>,
    /// Evenly spaced frames to fit at when `at` is not given (`1..=24`, default 6).
    #[schemars(range(min = 1, max = 24))]
    pub(crate) frames: Option<usize>,
    /// The numbers to move, by clip: `[{"clip": "box0", "params": ["x", "z"]}]`.
    pub(crate) numbers: Vec<FitNumbersInput>,
    /// Weight of the prior holding each number near where it is, in pixels of edge distance for a move of its prior width (`x`, `y`, `scale` 0.1, `width`, `height`, `length` 0.2, `z` 0.5, `rotate_x`, `rotate_y`, `rotation`, `pan`, `tilt`, `roll`, `fov` 10); default 0.01.
    pub(crate) prior: Option<f64>,
    /// Optional weight of multi-frame interior normalized-luma projection consistency (`0..=10`, default 0.0); breaks silhouette-only ambiguity on rotating or parallax-viewed textured surfaces when at least 2 frames are fitted.
    #[serde(rename = "photoWeight")]
    #[schemars(range(min = 0.0, max = 10.0))]
    pub(crate) photo_weight: Option<f64>,
    /// Most scenes the coarse search draws, the fine one half as many again (`10..=2000`, default 600).
    #[schemars(range(min = 10, max = 2000))]
    pub(crate) evals: Option<usize>,
    /// Project-relative `.png` to write the fitted scene's worst frame to, its region boundaries in red over the reference: the check after a fit, in the same call.
    pub(crate) overlay: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = fields_unsaid)]
pub(crate) struct FitNumbersInput {
    /// The clip's id.
    pub(crate) clip: String,
    /// Which of `x`, `y`, `z`, `scale`, `rotate_x`, `rotate_y`, `rotation`, the sizes its generator says (`width`, `height`, `length`), or a camera clip's `pan`, `tilt`, `roll`, `fov` to move.
    pub(crate) params: Vec<String>,
    /// It stands on something: as its `scale` or `height` moves, its `y` moves so its bottom stays where it is (needs a `height`).
    #[serde(default)]
    pub(crate) stand: bool,
}

/// Input for sandboxed multi-frame camera projection (`proxy.project`) or UV-free novel-view VDTM
/// rendering (`proxy.vdtm`). Provide either inline `spec` JSON or a project-relative `specPath`.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = fields_unsaid)]
pub(crate) struct ProxySpecInput {
    /// Inline JSON specification matching `kerf scene` `op: "project"` / `op: "vdtm"` (every input
    /// and output path must stay relative inside the project folder).
    pub(crate) spec: Option<Value>,
    /// Project-relative path to a JSON spec file on disk (compatible with `kerf scene <spec.json>`).
    #[serde(rename = "specPath")]
    pub(crate) spec_path: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = fields_unsaid)]
pub(crate) struct ProxyInput {
    /// Project-relative matte video or media id to compare proxies against.
    pub(crate) matte: Option<String>,
    /// How well the authored scene reproduces a reference video, with no matte, frame by frame: `edgePx` (to lower), `bitsPerPx`; `weigh` says which numbers the picture does not fix, `overlay` draws the worst frame (`help: "proxy"`).
    pub(crate) compare: Option<CompareInput>,
    /// Move the named numbers of authored clips (pose, sizes, camera `pan`/`tilt`/`roll`/`fov`) so the scene's region boundaries sit on the reference's edges (`compare`'s `edgePx`), off Fisher nullspace directions; returns `before`/`after`, `moves`, `gaugeRank` and a `script` of `set` lines (`help: "proxy"`).
    #[serde(rename = "fitScene")]
    pub(crate) fit_scene: Option<FitSceneInput>,
    /// Subset of 3D proxy clip ids to evaluate (default: all 3D clips).
    #[serde(default)]
    pub(crate) clips: Vec<String>,
    /// How much of the frame the 3D set covers at `at` from orbit and crane views about `focusDepth` (`minCovered`, `worstView`).
    #[serde(default)]
    pub(crate) coverage: bool,
    /// Measure the horizon row (`v`) and camera tilt (`tiltDeg`; roll is not measured) from the vanishing lines of the program frame at `at`.
    #[serde(default)]
    pub(crate) horizon: bool,
    /// Single sequence position for `horizon` and `coverage` (default `0f`).
    pub(crate) at: Option<String>,
    /// World `z` (frame heights) of the point the `coverage` views turn about (default 2).
    #[serde(rename = "focusDepth")]
    pub(crate) focus_depth: Option<f64>,
    /// Proxy clip id whose one pose (`x`, `y`, `z`, `scale`, `rotate_y`) is fitted to `matte` over `frames` sampled frames.
    pub(crate) fit: Option<String>,
    /// Proxy clip id to fit as a multi-knot 4D trajectory across `matte`.
    #[serde(rename = "fitTrack")]
    pub(crate) fit_track: Option<String>,
    /// Number of trajectory spline knots (`2..=6`) for `fitTrack`.
    #[schemars(range(min = 2, max = 6))]
    pub(crate) knots: Option<usize>,
    /// Lift 2D frame observations of a clip into a 3D world trajectory.
    pub(crate) lift: Option<LiftInput>,
    /// Place a built-in `kind` proxy and fit it to the reference in one call: horizon, silhouette track, ground lift, and fit, returned as a `script`.
    #[serde(rename = "autoBlock")]
    pub(crate) auto_block: Option<AutoBlockInput>,
    /// Number of evenly spaced matte frames `fit` (default 5) or `fitTrack` (default 6) samples (`1..=24`).
    #[schemars(range(min = 1, max = 24))]
    pub(crate) frames: Option<usize>,
    /// Select N diverse reference frames (`1..=16`) covering motion/viewpoints.
    #[schemars(range(min = 1, max = 16))]
    pub(crate) refs: Option<usize>,
    /// Source media id that `refs` names in its `recipeArgs` (`first=`, `ref=`).
    pub(crate) media: Option<String>,
    /// Project-relative output path for the trust map video.
    #[serde(rename = "trustOut")]
    pub(crate) trust_out: Option<String>,
    /// Multi-frame calibrated camera projection onto an authored mesh's UV atlas, writing radiance, trust and residual maps into the project (`help: "proxy"`).
    pub(crate) project: Option<ProxySpecInput>,
    /// UV-free novel-view camera projection (Unstructured Lumigraph Rendering), writing RGB and trust maps into the project (`help: "proxy"`).
    pub(crate) vdtm: Option<ProxySpecInput>,
    /// Stage the generated edit script immediately as a reviewable proposal.
    #[serde(default)]
    pub(crate) stage: bool,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = fields_unsaid)]
pub(super) struct SignalInput {
    /// Audio clip id whose beat/onset envelope to analyze.
    pub(super) of: String,
    /// Target `gen=signal@1` clip id to receive the generated keyframes.
    pub(super) clip: String,
    /// Minimum hold duration in frames between consecutive peaks.
    #[schemars(range(min = 1))]
    pub(super) hold: Option<i64>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = fields_unsaid)]
pub(super) struct TrackInput {
    /// Normalized horizontal seed coordinate `[0, 1]` for point tracking.
    pub(super) x: Option<f64>,
    /// Normalized vertical seed coordinate `[0, 1]` for point tracking.
    pub(super) y: Option<f64>,
    /// Four normalized `[x, y]` quad corners for planar homography tracking.
    #[schemars(with = "Option<Vec<Vec<f64>>>")]
    pub(super) corners: Option<[[f64; 2]; 4]>,
    /// Normalized `[x, y]` foreground seed points for zero-model roto tracking.
    #[serde(default)]
    #[schemars(with = "Vec<Vec<f64>>")]
    pub(super) inside: Vec<[f64; 2]>,
    /// Normalized `[x, y]` background seed points for zero-model roto tracking.
    #[serde(default)]
    #[schemars(with = "Vec<Vec<f64>>")]
    pub(super) outside: Vec<[f64; 2]>,
    /// Normalized `[x0, y0, x1, y1]` bounding box for roto segmentation.
    #[serde(rename = "box")]
    #[schemars(with = "Option<Vec<f64>>")]
    pub(super) bbox: Option<[f64; 4]>,
    /// Run 3D camera solve over `from`–`to`.
    #[serde(default)]
    pub(super) camera: bool,
    /// Override vertical field-of-view in degrees for camera tracking.
    pub(super) fov: Option<f64>,
    /// Target clip id to bind tracked keyframes onto.
    pub(super) clip: Option<String>,
}

/// What the schemas of `look`'s `track`, `mesh`, `held`, `placed` and `signal` say
/// of fields they do not have: nothing, though each of them refuses one.
fn fields_unsaid(schema: &mut Schema) {
    schema.remove("additionalProperties");
}

#[derive(Debug, Default, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(extend("anyOf" = [{"required": ["script"]}, {"required": ["restoreTake"]}, {"required": ["carry"]}, {"required": ["cast"]}, {"required": ["preset"]}, {"required": ["savePreset"]}, {"required": ["forward"]}]))]
pub(super) struct EditInput {
    /// Edit script (one operation per line, atomic).
    #[schemars(length(min = 1))]
    pub(super) script: Option<String>,
    /// Save accepted sequence to a new `.kerfpreset` file (never overwrites).
    #[serde(rename = "savePreset")]
    pub(super) save_preset: Option<String>,
    /// Display name for `savePreset`.
    pub(super) name: Option<String>,
    /// `.kerfpreset` file to apply (inspect with `look(preset=...)` first; see `help: "presets"`).
    pub(super) preset: Option<String>,
    /// Sequence id to save or replace with a preset (default: first).
    pub(super) sequence: Option<String>,
    /// Slot bindings `{slot: {media, from}}` for `preset`.
    #[serde(default)]
    pub(super) bindings: BTreeMap<String, crate::presets::BindingInput>,
    /// Replacement text per template clip id for `preset`.
    #[serde(default)]
    pub(super) texts: BTreeMap<String, String>,
    /// Named parameter overrides `{name: value}` for `.kerfpreset` v2 (`param <name>: ...`).
    #[serde(default)]
    pub(super) params: BTreeMap<String, String>,
    /// Pending proposal id (newest version) to append lines onto.
    pub(super) extend: Option<String>,
    /// Pending proposal id to replace from the base project.
    pub(super) revise: Option<String>,
    /// Stale pending proposal id (alone) to rebase onto the current revision.
    pub(super) forward: Option<String>,
    /// Restore a media's steps from a previous kept take (`{media, take}`). Use alone.
    #[serde(rename = "restoreTake")]
    pub(super) restore_take: Option<RestoreInput>,
    /// Media ids with legacy `recipe=` files to inline as document steps.
    #[serde(default, deserialize_with = "one_or_many_strings")]
    #[schemars(length(min = 1))]
    pub(super) carry: Vec<String>,
    /// New `cast`/`style` lines for the project cast file, written with the proposal.
    #[serde(default, deserialize_with = "one_or_many_strings")]
    pub(super) cast: Vec<String>,
    /// Sequence positions to read post-edit + `before` color scopes in the same call.
    #[serde(default, deserialize_with = "one_or_many_strings")]
    #[schemars(length(max = MAX_LOOK_FRAMES))]
    pub(super) scopes: Vec<String>,
    /// Project files the proposal writes beside its script (a transaction's attachments).
    #[serde(skip)]
    pub(super) files: Vec<kerf_runtime::FileChange>,
    /// Stage only: leave accepting to the transaction that asks for it, whatever the
    /// person's permissions let an agent's edit be.
    #[serde(skip)]
    pub(super) stage_only: bool,
    /// The revision a transaction was written on: refused where the project is at another.
    #[serde(skip)]
    pub(super) base_revision: Option<u64>,
    /// Skip rendering before/after contact-sheet preview frames when the caller omits images.
    #[serde(skip)]
    pub(super) skip_preview: bool,
}

#[derive(Debug, Default, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct RenderInput {
    /// `draft` (360p 15fps, default), `full` (sequence resolution/rate), `review` (full-size H.264 to send round) or `master` (the finished file: ProRes 422 HQ). A whole sequence that is not a draft goes to `deliveries/`.
    #[schemars(extend("enum" = ["draft", "full", "review", "master"]))]
    pub(super) quality: Option<String>,
    /// In place of the quality's own codec.
    #[schemars(extend("enum" = ["h264", "hevc", "hevc_hdr", "prores_hq"]))]
    pub(super) codec: Option<String>,
    /// The file's name, without its extension (default: the sequence's name).
    pub(super) name: Option<String>,
    #[schemars(description = format!("Range start. {TIME} {ANCHORS}"))]
    pub(super) from: Option<String>,
    /// Range end.
    pub(super) to: Option<String>,
    #[schemars(description = SEQUENCE)]
    pub(super) sequence: Option<String>,
    #[schemars(description = PROPOSAL)]
    pub(super) proposal: Option<String>,
    /// Render job id to poll or cancel.
    pub(super) job: Option<String>,
    /// With `job`: cancel the render.
    #[serde(default)]
    pub(super) cancel: bool,
    /// With `job`: wait until the render finishes (up to 20 min).
    #[serde(default)]
    pub(super) wait: bool,
    /// Export timeline file (`otio` or `fcpxml`, reporting `notCarried`) or the captions (`srt` or `vtt`) to `deliveries/` instead of rendering.
    #[schemars(extend("enum" = ["otio", "fcpxml", "srt", "vtt"]))]
    pub(super) handoff: Option<String>,
    /// Single-batch lossless `.kpb` G-buffer bundle instead of video rendering.
    pub(super) bundle: Option<BundleInput>,
    /// Or a Posterior v2 `.kpb2`, packed or streamed `live`: `help: "produce.kpb2"`.
    #[schemars(extend("x-described-on-asking" = true))]
    pub(super) kpb2: Option<Kpb2Input>,
}

/// A Posterior v2 `.kpb2` file of a sequence's frames: each frame's picture as linear light,
/// the surface each pixel sees, and its camera, clock, lights and meshes in view.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
#[schemars(transform = fields_unsaid)]
pub(crate) struct Kpb2Input {
    /// Project-relative `.kpb2` path; only a `.kpb2` file there is written over.
    pub(crate) out: String,
    /// The frames: `a..b` or `a..=b`; with `live`, several, comma-joined, at most 33 in all. All when absent.
    pub(crate) frames: Option<String>,
    /// Share of the sequence's size, 1/16 to 1 (default 1).
    pub(crate) scale: Option<f64>,
    /// What every frame asks of the model: a mode (`forward`, `inverse`, `relight`, `harmonize`, `complete`, `compose_4d`) or a whole `PosteriorPolicy` object.
    #[schemars(extend("type" = ["string", "object"]))]
    pub(crate) policy: Option<Value>,
    /// Packed only: each target frame held out of its own observations, `anchors=near2` or `anchors=0+8+16`, `nearest=2`, `seed=N`, `exposure=0.75`, `patch=16`, comma-separated.
    pub(crate) holdout: Option<String>,
    /// Metres in a frame height (default: the sequence's `metres=`, else 1).
    pub(crate) metres_per_frame_height: Option<f64>,
    /// Paired references every frame names, each `<frame>:<clip>`: that frame as the `gen=mesh` clip shows in it, bound to its places at rest.
    #[serde(default)]
    pub(crate) refs: Vec<String>,
    /// Instead of packing: the frames streamed through the person's Posterior v2 render model, those it made written; only in `auto`, as a `preview`.
    pub(crate) live: Option<LiveInput>,
}

/// How frames are streamed live through a Posterior v2 provider's render model, as
/// `kerf posterior stream` streams them.
#[derive(Debug, Default, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = fields_unsaid)]
pub(crate) struct LiveInput {
    /// Frames one request carries, one the model takes (default: the most it takes, up to 8).
    pub(crate) chunk: Option<u32>,
    /// The provider, by its name in the person's generation settings (default: the only Posterior v2 one).
    pub(crate) provider: Option<String>,
    /// The model (default: the first that does `forward`).
    pub(crate) model: Option<String>,
    /// Words that hold for the whole session.
    pub(crate) prompt: Option<String>,
}

// Reynolds-Transport 7-DoF rigid or 4D Euler-Lagrange trajectory adjoint fit.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = fields_unsaid)]
pub(crate) struct AdjointFitInput {
    /// Target `gen=mesh@1` clip id to optimize in 7-DoF / 4D space.
    pub(crate) clip: String,
    /// Project-relative matte video or media id defining the target silhouette.
    pub(crate) matte: Option<String>,
    /// Normalized `[x0, y0, x1, y1]` target box on raw footage when `matte` is omitted.
    #[serde(rename = "box")]
    #[schemars(with = "Option<Vec<f64>>")]
    pub(crate) bbox: Option<[f64; 4]>,
    /// Normalized `[x, y]` foreground seed points for raw-footage silhouette extraction.
    #[serde(default)]
    #[schemars(with = "Vec<Vec<f64>>")]
    pub(crate) inside: Vec<[f64; 2]>,
    /// Normalized `[x, y]` background seed points for raw-footage silhouette extraction.
    #[serde(default)]
    #[schemars(with = "Vec<Vec<f64>>")]
    pub(crate) outside: Vec<[f64; 2]>,
    /// Single sequence position for static 7-DoF fitting.
    pub(crate) at: Option<String>,
    /// Trajectory start position for multi-keyframe 4D fitting.
    pub(crate) from: Option<String>,
    /// Trajectory end position for multi-keyframe 4D fitting.
    pub(crate) to: Option<String>,
    /// Number of 4D trajectory keyframes to solve (`1..=16`).
    #[schemars(range(min = 1, max = 16))]
    pub(crate) keyframes: Option<usize>,
    /// Permit non-zero pitch/roll rotation during rigid fitting.
    #[serde(rename = "allowTiltRoll")]
    pub(crate) allow_tilt_roll: Option<bool>,
    /// Maximum adjoint optimization iterations (`5..=160`).
    #[schemars(range(min = 5, max = 160))]
    pub(crate) iterations: Option<usize>,
    /// Fit the handles of a clip whose file has a cage as well, so the mesh bends: the
    /// script then sets `handles` with the pose.
    pub(crate) cage: Option<bool>,
    /// Stage the solved pose/handles edit script immediately as a reviewable proposal.
    #[serde(default)]
    pub(crate) stage: bool,
}

// Single-batch multi-pass lossless `.kpb` G-buffer bundle export.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = fields_unsaid)]
pub(crate) struct BundleInput {
    /// Project-relative `.kpb` output file path.
    pub(crate) out: String,
    /// G-buffer passes to pack (`clay`, `depth`, `relative`, `normals`, `ids`, `motion`, `picture`).
    #[serde(default)]
    pub(crate) passes: Vec<String>,
    /// Output width in pixels.
    pub(crate) width: Option<u32>,
    /// Output height in pixels.
    pub(crate) height: Option<u32>,
    /// Output frame rate in fps.
    pub(crate) fps: Option<u32>,
    /// Total number of frames to export.
    pub(crate) frames: Option<usize>,
    /// Single sequence position for a 1-frame still bundle.
    pub(crate) at: Option<String>,
    /// Include the clean background video plate (`guide_bg`) inside the bundle.
    #[serde(rename = "includeBg")]
    pub(crate) include_bg: Option<bool>,
    /// Synthesize a ghost-free inpainted clean plate behind moving foreground meshes.
    #[serde(rename = "cleanPlate")]
    pub(crate) clean_plate: Option<bool>,
    /// Optional project-relative PNG/video path or media id for projected appearance packed as `"projected"` (RGB8).
    pub(crate) projected: Option<String>,
    /// Optional project-relative PNG/video path or media id for epistemic trust packed as `"trust"` (L8).
    pub(crate) trust: Option<String>,
}

// Zero-model GRIC SO(3)/SE(3) camera tracking -> `gen=camera@1` keyframes.
#[derive(Debug, Default, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = fields_unsaid)]
pub(crate) struct TrackCameraInput {
    /// Sequence range start position to track.
    pub(crate) from: Option<String>,
    /// Sequence range end position to track.
    pub(crate) to: Option<String>,
    /// Maximum frames sampled for visual odometry (`3..=240`).
    #[serde(rename = "maxFrames")]
    #[schemars(range(min = 3, max = 240))]
    pub(crate) max_frames: Option<usize>,
    /// Override vertical field-of-view in degrees.
    pub(crate) fov: Option<f64>,
    /// Normalized `[x0, y0, x1, y1]` foreground box excluded from background feature tracking.
    #[serde(rename = "excludeBox")]
    pub(crate) exclude_box: Option<[f64; 4]>,
    /// Target video track id (defaults to existing camera track or `"V_cam"`).
    pub(crate) track: Option<String>,
    /// Target camera clip id (defaults to next free non-retired `cam{N}`).
    pub(crate) clip: Option<String>,
    /// Working image width in pixels for optical flow (`160..=640`).
    #[serde(rename = "workWidth")]
    #[schemars(range(min = 160, max = 640))]
    pub(crate) work_width: Option<u32>,
    /// Strip existing `gen=mesh`/`gen=camera` overlays before tracking (default: true on video footage).
    #[serde(rename = "backgroundOnly")]
    pub(crate) background_only: Option<bool>,
    /// Automatically split editorial cuts and solve each shot independently (default: true).
    #[serde(rename = "splitCuts")]
    pub(crate) split_cuts: Option<bool>,
    /// Stage the generated camera edit script immediately as a reviewable proposal.
    #[serde(default)]
    pub(crate) stage: bool,
}

// Synchronous low-latency neural preview (`POST /v1/preview`, requires `auto` permissions).
#[derive(Debug, Default, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = fields_unsaid)]
pub(crate) struct PreviewInput {
    /// Specific generated media id whose `generate` step seeds this preview (multi-shot projects).
    pub(crate) media: Option<String>,
    /// Override text prompt for neural lookdev rendering.
    pub(crate) prompt: Option<String>,
    /// Override generation model id from `generation.json`.
    pub(crate) model: Option<String>,
    /// Render a single still frame (`true`, default) or a short video clip (`false`).
    pub(crate) still: Option<bool>,
    /// Sequence position for `still: true` lookdev (default: `0f`).
    pub(crate) at: Option<String>,
    /// Preview clip duration in seconds for `still: false` (`0.25..=2.0`).
    pub(crate) seconds: Option<f64>,
    /// Latent decode path (`vae` for quality or `surrogate` for low-latency).
    #[schemars(extend("enum" = ["vae", "surrogate"]))]
    pub(crate) decode: Option<String>,
    /// Preserve original background pixels via clean-background conditioning.
    #[serde(rename = "bgPreserve")]
    pub(crate) bg_preserve: Option<bool>,
    /// Inpaint clean plate behind foreground proxies for video previews.
    #[serde(rename = "cleanPlate")]
    pub(crate) clean_plate: Option<bool>,
    /// Override Frame 0 anchor image (media id, `media@anchor`, or relative path).
    pub(crate) first: Option<String>,
    /// Reference image paths or `media@anchor` specs for identity/style locking.
    #[serde(default, deserialize_with = "one_or_many_strings")]
    pub(crate) refs: Vec<String>,
    /// Deterministic RNG seed.
    pub(crate) seed: Option<u64>,
    /// Continuation-homotopy edit strength `lambda` in `0.0..=1.0`.
    #[serde(rename = "editLambda")]
    pub(crate) edit_lambda: Option<f64>,
    /// Per-clip/region edit lambda overrides string passed to the generator.
    #[serde(rename = "regionLambdas")]
    pub(crate) region_lambdas: Option<String>,
    /// Comma-separated diffusion step indices to checkpoint.
    #[serde(rename = "checkpointSteps")]
    pub(crate) checkpoint_steps: Option<String>,
    /// Branch identifier to fork from a checkpointed denoising trajectory.
    #[serde(rename = "forkBranch")]
    pub(crate) fork_branch: Option<String>,
    /// Denoising step index at which to re-enter a forked branch.
    #[serde(rename = "reentryStep")]
    pub(crate) reentry_step: Option<u32>,
    /// Run code/latent-only dry pass without full pixel decode when supported.
    #[serde(rename = "codeOnly")]
    pub(crate) code_only: Option<bool>,
    /// Named episodic visual memory bank identifier (`[A-Za-z0-9][A-Za-z0-9._-]{0,63}`).
    #[serde(rename = "memoryBank")]
    pub(crate) memory_bank: Option<String>,
    /// Write this preview's latent features into `memoryBank`.
    #[serde(rename = "memoryWrite")]
    pub(crate) memory_write: Option<bool>,
    /// Memory conditioning strength in `0.0..=1.0`.
    #[serde(rename = "memoryStrength")]
    pub(crate) memory_strength: Option<f64>,
    /// Optional project-relative `.png` (still) or `.mp4` (clip) path to save the preview.
    pub(crate) out: Option<String>,
}

/// A list of strings, or a single string taken as a one-element list, or null as empty.
fn one_or_many_strings<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<String>, D::Error> {
    match Value::deserialize(deserializer)? {
        Value::Null => Ok(Vec::new()),
        Value::String(one) => Ok(vec![one]),
        other => Vec::<String>::deserialize(other).map_err(serde::de::Error::custom),
    }
}

/// Remove top-level `null` entries from a tool argument object so models that
/// explicitly pass `null` for unused optional fields (including `bool`, `Vec`,
/// and `BTreeMap` defaults) do not trigger spurious `INVALID_ARGUMENTS` errors.
pub(crate) fn strip_top_level_nulls(arguments: Value) -> Value {
    match arguments {
        Value::Null => json!({}),
        Value::Object(mut fields) => {
            fields.retain(|_, value| !value.is_null());
            Value::Object(fields)
        }
        other => other,
    }
}

pub(crate) fn input<T: DeserializeOwned>(arguments: Value) -> Result<T, McpError> {
    serde_json::from_value(strip_top_level_nulls(arguments))
        .map_err(|error| McpError::new(McpCode::InvalidArguments, error.to_string()))
}
