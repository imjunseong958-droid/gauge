//! `tx`: the one door through which an agent changes the project. A transaction is one
//! [`TransactionEnvelope`]: the revision it was written on, what it does with a proposal
//! (`mode`), the files it attaches, and its operations ([`TxOp`]). Its operations are lowered
//! one after another onto the model's own operations ([`gauge_model::Op`]), against the project
//! as the earlier ones leave it, and kept as one script: one proposal, one journal record
//! when it is accepted, one undo. The files it writes besides the document (the cast file, an
//! attached asset) go with it as blobs of the project's content store
//! ([`gauge_runtime::cas`]), and are written only when it is accepted. Nothing is staged or
//! written when one operation is refused.

use super::preview::changed_range;
use super::tools::EditInput;
use super::{program_position, MAX_LOOK_FRAMES};
use crate::{GaugeMcpRouter, McpCode, McpError};
use base64::Engine;
use gauge_lang::{apply_script_with, print_document, print_ops, Clock, PrintOptions};
use gauge_model::{Catalog, Content, Id, Op, Project, Synced};
use gauge_runtime::{
    cas, CachedFacts, EditKey, EditOp, EditParam, FileChange, GeneratorSpec, Interp,
};
use schemars::{json_schema, JsonSchema, Schema, SchemaGenerator};
use serde::{Deserialize, Deserializer};
use serde_json::{json, Map, Value};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

/// The ops a transaction takes as gauged's typed edits ([`EditOp`]), by their `op`: the
/// editor's own vocabulary of timeline, effect, mask, bus, track and sequence edits.
pub(crate) const EDIT_OPS: &[&str] = &[
    "trim",
    "roll",
    "slip",
    "slide",
    "move",
    "split",
    "blade",
    "delete",
    "ripple-delete",
    "extract",
    "lift",
    "set",
    "speed",
    "fx-add",
    "fx-set",
    "fx-remove",
    "fx-move",
    "transition-add",
    "transition-set",
    "transition-remove",
    "bus-add",
    "bus-set",
    "bus-remove",
    "bus-fx-add",
    "bus-fx-set",
    "bus-fx-remove",
    "bus-send-set",
    "bus-send-remove",
    "bus-send-clear",
    "track-fx-add",
    "track-fx-set",
    "track-fx-remove",
    "track-send-set",
    "track-send-remove",
    "track-send-clear",
    "mask-add",
    "mask-set",
    "mask-remove",
    "insert",
    "overwrite",
    "add-marker",
    "set-marker",
    "remove-marker",
    "link",
    "unlink",
    "attach",
    "detach",
    "set-track",
    "add-track",
    "remove-track",
    "add-sequence",
    "set-sequence",
    "remove-sequence",
];

/// The ops a transaction has of its own, beside [`EDIT_OPS`].
pub(crate) const OWN_OPS: &[&str] = &[
    "script",
    "media-add",
    "media-replace",
    "media-relink",
    "media-remove",
    "media-sync",
    "step-add",
    "step-set",
    "step-remove",
    "set-pose",
    "set-camera",
    "set-handles",
    "set-soft-surface",
    "upsert-light",
    "upsert-kernel",
    "bind-field",
    "set-cast",
    "apply-preset",
    "restore-take",
    "world-set",
    "world-remove",
    "set-role",
];

/// The [`TxOp`] by whose `op` a transaction writes each of the model's operations. It has
/// no arm for any other: a model operation added without one does not build, so the two
/// vocabularies cannot drift apart again.
pub(crate) fn tx_op_for(op: &Op) -> &'static str {
    match op {
        Op::AddMedia(_) => "media-add",
        Op::RelinkMedia { .. } => "media-relink",
        Op::ReplaceMedia(_) => "media-replace",
        Op::RemoveMedia { .. } => "media-remove",
        Op::SyncMedia { .. } => "media-sync",
        Op::AddStep { .. } => "step-add",
        Op::SetStep { .. } => "step-set",
        Op::RemoveStep { .. } => "step-remove",
        Op::AddSequence(_) => "add-sequence",
        Op::SetSequence { .. } => "set-sequence",
        Op::RemoveSequence { .. } => "remove-sequence",
        Op::SetWorld { world: Some(_), .. } => "world-set",
        Op::SetWorld { world: None, .. } => "world-remove",
        Op::AddBus { .. } => "bus-add",
        Op::SetBus { .. } => "bus-set",
        Op::RemoveBus { .. } => "bus-remove",
        Op::BusFx { change, .. } => match change {
            gauge_model::BusFx::Add { .. } => "bus-fx-add",
            gauge_model::BusFx::Set { .. } => "bus-fx-set",
            gauge_model::BusFx::Remove { .. } => "bus-fx-remove",
        },
        Op::TrackFx { change, .. } => match change {
            gauge_model::BusFx::Add { .. } => "track-fx-add",
            gauge_model::BusFx::Set { .. } => "track-fx-set",
            gauge_model::BusFx::Remove { .. } => "track-fx-remove",
        },
        Op::SetSend { target, change, .. } => match (target, change) {
            (gauge_model::SendTarget::Bus(_), gauge_model::SendChange::Set(_)) => "bus-send-set",
            (gauge_model::SendTarget::Bus(_), gauge_model::SendChange::Remove(_)) => {
                "bus-send-remove"
            }
            (gauge_model::SendTarget::Bus(_), gauge_model::SendChange::Clear) => "bus-send-clear",
            (gauge_model::SendTarget::Track(_), gauge_model::SendChange::Set(_)) => {
                "track-send-set"
            }
            (gauge_model::SendTarget::Track(_), gauge_model::SendChange::Remove(_)) => {
                "track-send-remove"
            }
            (gauge_model::SendTarget::Track(_), gauge_model::SendChange::Clear) => {
                "track-send-clear"
            }
        },
        Op::AddTrack { .. } => "add-track",
        Op::SetTrack { .. } | Op::SetTrackRole { .. } => "set-track",
        Op::RemoveTrack { .. } => "remove-track",
        Op::Insert { .. } => "insert",
        Op::Overwrite { .. } => "overwrite",
        Op::Delete { .. } => "delete",
        Op::RippleDelete { .. } => "ripple-delete",
        Op::Lift { .. } => "lift",
        Op::Extract { .. } => "extract",
        Op::Trim { .. } => "trim",
        Op::Roll { .. } => "roll",
        Op::Slip { .. } => "slip",
        Op::Slide { .. } => "slide",
        Op::Split { .. } => "split",
        Op::Blade { .. } => "blade",
        Op::Move { .. } => "move",
        Op::Set { changes, .. }
            if changes
                .iter()
                .any(|change| matches!(change, gauge_model::ClipChange::Role(_))) =>
        {
            "set-role"
        }
        Op::Set { .. } => "set",
        Op::Speed { .. } => "speed",
        Op::FxAdd { .. } => "fx-add",
        Op::FxSet { .. } => "fx-set",
        Op::FxRemove { .. } => "fx-remove",
        Op::FxMove { .. } => "fx-move",
        Op::MaskAdd { .. } => "mask-add",
        Op::MaskSet { .. } => "mask-set",
        Op::MaskRemove { .. } => "mask-remove",
        Op::AddTransition { .. } => "transition-add",
        Op::SetTransition { .. } => "transition-set",
        Op::RemoveTransition { .. } => "transition-remove",
        Op::AddMarker { .. } => "add-marker",
        Op::SetMarker { .. } => "set-marker",
        Op::RemoveMarker { .. } => "remove-marker",
        Op::Link { .. } => "link",
        Op::Unlink { .. } => "unlink",
        Op::Attach { .. } => "attach",
        Op::Detach { .. } => "detach",
    }
}

// On the types below that derive `JsonSchema`, a doc comment is what an agent is shown.

/// `apply` (default: accepted where the person allows, else staged), `stage` (always left
/// for review), or act on this agent's own `proposal`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub(crate) enum TxMode {
    /// Stage `ops` as a new proposal and leave it for the person's review, whatever they
    /// allow: for one they asked to see first, or one of several to choose between.
    Stage,
    /// Stage `ops`, then accept where the person allows; else it waits, staged.
    // The default: a person who chose `accept-edits` or `auto` chose not to accept each edit
    // by hand, and a default that only staged left them doing just that.
    #[default]
    Apply,
    /// Replace open `proposal` with `ops`, written on the project, as its next version.
    Revise,
    /// Add `ops` after what open `proposal` does, as its next version.
    Extend,
    /// Bring stale `proposal` onto the project as it is now (no `ops`).
    Forward,
    /// Accept this agent's own `proposal`, not forwarded (where the person allows).
    Accept,
    /// Reject this agent's own `proposal`.
    Reject,
    /// Undo this agent's own last accept.
    Undo,
    /// Redo this agent's own last undo.
    Redo,
}

/// One transaction: what it was written on, what it does, and what it attaches.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub(crate) struct TransactionEnvelope {
    /// The revision `observe` `state` said; `REVISION_CONFLICT` once the project has moved.
    #[serde(alias = "base_revision")]
    pub(crate) base_revision: u64,
    #[serde(default)]
    pub(crate) mode: TxMode,
    /// The proposal `revise`, `extend`, `forward`, `accept` and `reject` act on.
    pub(crate) proposal: Option<String>,
    /// Files written on accept (the cast file, or under `assets/`, `media/`, `guides/`, `.gauge/fields/`; ≤256 MiB), shown in the diff.
    #[serde(default)]
    pub(crate) attachments: Vec<CasAttachment>,
    /// The operations, applied in order as one atomic change: one refused, nothing is staged.
    #[serde(default)]
    pub(crate) ops: Vec<TxOp>,
    /// What to read of the result in the same call.
    pub(crate) verify: Option<VerifySpec>,
}

/// One of `sha256`, `from`, `base64`.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct CasAttachment {
    /// Project-relative place to write.
    pub(crate) path: String,
    /// A blob in `solve`'s `casArtifacts`.
    pub(crate) sha256: Option<String>,
    /// A project file to copy (`.gauge/cache/...` too).
    pub(crate) from: Option<String>,
    /// The bytes themselves, base64.
    pub(crate) base64: Option<String>,
}

/// What a transaction reads of what it makes, in the same call.
#[derive(Debug, Default, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct VerifySpec {
    /// Sequence positions to read numeric color scopes at, after and before.
    #[serde(default)]
    #[schemars(length(max = MAX_LOOK_FRAMES))]
    pub(crate) scopes: Vec<String>,
}

/// One operation of a transaction.
#[derive(Debug, Clone)]
pub(crate) enum TxOp {
    /// One of gauged's typed edits ([`EDIT_OPS`]).
    Edit(EditOp),
    Script(ScriptOp),
    Media(String, MediaOp),
    Step(String, StepOp),
    SetPose(SetPose),
    SetCamera(SetCamera),
    SetHandles(SetHandles),
    SetSoftSurface(SetSoftSurface),
    UpsertLight(UpsertLight),
    UpsertKernel(UpsertKernel),
    BindField(BindField),
    SetCast(SetCast),
    ApplyPreset(ApplyPreset),
    RestoreTake(RestoreTake),
    World(String, WorldOp),
    SetRole(SetRole),
}

impl TxOp {
    /// The `op` it was given as.
    pub(crate) fn name(&self) -> String {
        match self {
            Self::Edit(edit) => serde_json::to_value(edit)
                .ok()
                .and_then(|value| value.get("op")?.as_str().map(str::to_owned))
                .unwrap_or_default(),
            Self::Script(_) => "script".into(),
            Self::Media(name, _) | Self::Step(name, _) => name.clone(),
            Self::SetPose(_) => "set-pose".into(),
            Self::SetCamera(_) => "set-camera".into(),
            Self::SetHandles(_) => "set-handles".into(),
            Self::SetSoftSurface(_) => "set-soft-surface".into(),
            Self::UpsertLight(_) => "upsert-light".into(),
            Self::UpsertKernel(_) => "upsert-kernel".into(),
            Self::BindField(_) => "bind-field".into(),
            Self::SetCast(_) => "set-cast".into(),
            Self::ApplyPreset(_) => "apply-preset".into(),
            Self::RestoreTake(_) => "restore-take".into(),
            Self::World(name, _) => name.clone(),
            Self::SetRole(_) => "set-role".into(),
        }
    }
}

/// Edit-language lines for ops without a typed form (`snap=`, `said=`, `captions`).
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct ScriptOp {
    #[schemars(length(min = 1))]
    pub(crate) script: String,
}

/// `media-add`/`replace`/`relink`/`remove`/`sync` (`with`: `m1@1.5s` or empty).
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct MediaOp {
    pub(crate) id: String,
    pub(crate) path: Option<String>,
    pub(crate) rate: Option<String>,
    pub(crate) dur: Option<String>,
    pub(crate) tc: Option<String>,
    pub(crate) video: Option<String>,
    #[serde(default)]
    pub(crate) alpha: bool,
    pub(crate) audio: Option<String>,
    pub(crate) reel: Option<String>,
    pub(crate) with: Option<String>,
}

/// Making step (`index` from 1; `step` e.g. `render s1 {out} size=160x90`).
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct StepOp {
    pub(crate) media: String,
    #[schemars(range(min = 1))]
    pub(crate) index: Option<usize>,
    pub(crate) step: Option<String>,
}

/// Pose key at `at`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct PoseKey {
    /// Sequence position.
    pub(crate) at: String,
    pub(crate) position: Option<[f64; 3]>,
    pub(crate) rotation: Option<[f64; 3]>,
    pub(crate) scale: Option<f64>,
    /// `linear`, `ease`, `hold`, or `x1,y1,x2,y2`.
    pub(crate) interp: Option<String>,
}

/// 3D pose (`position` `[x,y,z]` in frame widths/heights, `rotation` deg; `geodesic`/`cubic` SE(3)).
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct SetPose {
    pub(crate) clip: String,
    pub(crate) position: Option<[f64; 3]>,
    pub(crate) rotation: Option<[f64; 3]>,
    pub(crate) scale: Option<f64>,
    #[serde(default)]
    pub(crate) keys: Vec<PoseKey>,
    pub(crate) geodesic: Option<bool>,
    pub(crate) cubic: Option<bool>,
}

/// `gen=camera@1` (`fov` deg, `lookAt` clip id, `framing`: `none|ecu|closeup|mcu|medium|full|wide`).
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub(crate) struct SetCamera {
    pub(crate) clip: String,
    pub(crate) position: Option<[f64; 3]>,
    pub(crate) pan: Option<f64>,
    pub(crate) tilt: Option<f64>,
    pub(crate) roll: Option<f64>,
    pub(crate) fov: Option<f64>,
    pub(crate) focus: Option<f64>,
    pub(crate) aperture: Option<f64>,
    pub(crate) look_at: Option<String>,
    pub(crate) geodesic: Option<bool>,
    pub(crate) cubic: Option<bool>,
    pub(crate) framing: Option<String>,
    pub(crate) headroom: Option<f64>,
    pub(crate) frame_x: Option<f64>,
    pub(crate) avoid: Option<String>,
}

/// `gen=mesh@1` joint handles (`id:dx,dy,dz[,rx,ry,rz] …`).
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct SetHandles {
    pub(crate) clip: String,
    pub(crate) handles: String,
}

/// DEC cloth (`physics=cloth`; `pin`: `top|corners|left|right|none`).
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub(crate) struct SetSoftSurface {
    pub(crate) clip: String,
    pub(crate) stretch: Option<f64>,
    pub(crate) bending: Option<f64>,
    pub(crate) pin: Option<String>,
    pub(crate) mass: Option<f64>,
    pub(crate) wind_x: Option<f64>,
    pub(crate) wind_z: Option<f64>,
    pub(crate) world_gravity: Option<f64>,
    pub(crate) linear_drag: Option<f64>,
    pub(crate) friction: Option<f64>,
}

/// `gen=light@1` (updates `clip` or adds on `track`/`at`/`dur`; `kind`: `point|ambient|directional|environment|sh|bounce`; `bounce` sends the other lights' on from mesh to mesh, `intensity` how much, 0..1, `size` its finest detail in frame heights; `shCoeffs`: 27 numbers).
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub(crate) struct UpsertLight {
    pub(crate) clip: String,
    pub(crate) track: Option<String>,
    pub(crate) at: Option<String>,
    pub(crate) dur: Option<String>,
    pub(crate) kind: Option<String>,
    pub(crate) position: Option<[f64; 3]>,
    pub(crate) color: Option<String>,
    pub(crate) intensity: Option<f64>,
    pub(crate) shadow: Option<f64>,
    pub(crate) size: Option<f64>,
    pub(crate) sh_coeffs: Option<String>,
    pub(crate) image: Option<String>,
}

/// `kernel.fx@1` on `clip` (`index` or append) or `kernel.transition@1`; `params`: `op`, `stdlib`, `code`, `aux`, `p0`..`p7`, `c0`, `c1`, `mix`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct UpsertKernel {
    pub(crate) clip: Option<String>,
    pub(crate) index: Option<usize>,
    pub(crate) transition: Option<String>,
    #[serde(default)]
    pub(crate) params: BTreeMap<String, Value>,
}

/// Bind a clip file param (`file`, `image`, …) to a project or attached `path`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct BindField {
    pub(crate) clip: String,
    pub(crate) param: String,
    pub(crate) path: String,
}

/// 4D `world` block (`world-set` `fields`/`lines`, or `world-remove`).
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct WorldOp {
    pub(crate) sequence: Option<String>,
    pub(crate) fields: Option<String>,
    #[serde(default)]
    pub(crate) lines: Vec<String>,
}

/// `clip`'s part in its 4D world.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct SetRole {
    pub(crate) clip: String,
    pub(crate) role: RoleName,
}

/// `shell`: environment geometry; `plate`: flat backdrop.
#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub(crate) enum RoleName {
    Foreground,
    Shell,
    Plate,
}

/// Cast lines (`cast <name> "…"`, `style <name> "…"`) written with the tx.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct SetCast {
    #[schemars(length(min = 1))]
    pub(crate) lines: Vec<String>,
}

impl<'de> Deserialize<'de> for TxOp {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error;
        let value = Value::deserialize(deserializer)?;
        let Some(name) = value.get("op").and_then(Value::as_str).map(str::to_owned) else {
            return Err(D::Error::custom("each op names what it is in `op`"));
        };
        let mut fields = value.clone();
        if let Some(object) = fields.as_object_mut() {
            object.remove("op");
        }
        fn read<T: serde::de::DeserializeOwned, E: Error>(
            name: &str,
            fields: Value,
        ) -> Result<T, E> {
            serde_json::from_value(fields).map_err(|error| E::custom(format!("`{name}`: {error}")))
        }
        Ok(match name.as_str() {
            "script" => Self::Script(read(&name, fields)?),
            "media-add" | "media-replace" | "media-relink" | "media-remove" | "media-sync" => {
                let media = read(&name, fields)?;
                Self::Media(name, media)
            }
            "step-add" | "step-set" | "step-remove" => {
                let step = read(&name, fields)?;
                Self::Step(name, step)
            }
            "set-pose" => Self::SetPose(read(&name, fields)?),
            "set-camera" => Self::SetCamera(read(&name, fields)?),
            "set-handles" => Self::SetHandles(read(&name, fields)?),
            "set-soft-surface" => Self::SetSoftSurface(read(&name, fields)?),
            "upsert-light" => Self::UpsertLight(read(&name, fields)?),
            "upsert-kernel" => Self::UpsertKernel(read(&name, fields)?),
            "bind-field" => Self::BindField(read(&name, fields)?),
            "set-cast" => Self::SetCast(read(&name, fields)?),
            "apply-preset" => Self::ApplyPreset(read(&name, fields)?),
            "restore-take" => Self::RestoreTake(read(&name, fields)?),
            "world-set" | "world-remove" => {
                let world = read(&name, fields)?;
                Self::World(name, world)
            }
            "set-role" => Self::SetRole(read(&name, fields)?),
            known if EDIT_OPS.contains(&known) => Self::Edit(read(&name, value)?),
            other => {
                return Err(D::Error::custom(format!(
                    "no op `{other}`: the ops are {}, {}",
                    OWN_OPS.join(", "),
                    EDIT_OPS.join(", ")
                )))
            }
        })
    }
}

impl JsonSchema for TxOp {
    fn schema_name() -> Cow<'static, str> {
        "TxOp".into()
    }

    fn inline_schema() -> bool {
        true
    }

    fn json_schema(generator: &mut SchemaGenerator) -> Schema {
        fn tagged<T: JsonSchema>(generator: &mut SchemaGenerator, names: &[&str]) -> Value {
            let mut schema = T::json_schema(generator).to_value();
            let tag = if let [one] = names {
                json!({"const": one})
            } else {
                json!({"enum": names})
            };
            if let Some(object) = schema.as_object_mut() {
                let properties = object
                    .entry("properties")
                    .or_insert_with(|| json!({}))
                    .as_object_mut()
                    .map(|properties| {
                        let mut with_tag = Map::new();
                        with_tag.insert("op".into(), tag);
                        with_tag.extend(std::mem::take(properties));
                        with_tag
                    })
                    .unwrap_or_default();
                object.insert("properties".into(), Value::Object(properties));
                let mut required = vec![json!("op")];
                if let Some(Value::Array(given)) = object.remove("required") {
                    required.extend(given);
                }
                object.insert("required".into(), Value::Array(required));
                object.remove("additionalProperties");
            }
            schema
        }
        let variants = vec![
            tagged::<ScriptOp>(generator, &["script"]),
            tagged::<SetPose>(generator, &["set-pose"]),
            tagged::<SetCamera>(generator, &["set-camera"]),
            tagged::<SetHandles>(generator, &["set-handles"]),
            tagged::<SetSoftSurface>(generator, &["set-soft-surface"]),
            tagged::<UpsertLight>(generator, &["upsert-light"]),
            tagged::<UpsertKernel>(generator, &["upsert-kernel"]),
            tagged::<BindField>(generator, &["bind-field"]),
            tagged::<SetCast>(generator, &["set-cast"]),
            tagged::<ApplyPreset>(generator, &["apply-preset"]),
            tagged::<RestoreTake>(generator, &["restore-take"]),
            tagged::<MediaOp>(
                generator,
                &[
                    "media-add",
                    "media-replace",
                    "media-relink",
                    "media-remove",
                    "media-sync",
                ],
            ),
            tagged::<StepOp>(generator, &["step-add", "step-set", "step-remove"]),
            tagged::<WorldOp>(generator, &["world-set", "world-remove"]),
            tagged::<SetRole>(generator, &["set-role"]),
            json!({
                "type": "object",
                "description": "An editor typed edit (frames from the sequence start, ids explicit); fields in `catalog` `help: \"tx\"`.",
                "properties": {"op": {"enum": EDIT_OPS}},
                "required": ["op"],
            }),
        ];
        json_schema!({"oneOf": variants})
    }
}

/// Apply a `.gpreset` (`observe` `catalog` `preset` first): slots bound in `bindings` (`{slot: {media, from}}`), text in `texts`, v2 params in `params`; `sequence` to replace (default: new). Ids given: `detail.ids`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct ApplyPreset {
    pub(crate) preset: String,
    pub(crate) sequence: Option<String>,
    #[serde(default)]
    pub(crate) bindings: BTreeMap<String, crate::presets::BindingInput>,
    #[serde(default)]
    pub(crate) texts: BTreeMap<String, String>,
    #[serde(default)]
    pub(crate) params: BTreeMap<String, String>,
}

/// Set a generated media's steps back to those a kept take (from 1) was made from.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct RestoreTake {
    pub(crate) media: String,
    #[schemars(range(min = 1))]
    pub(crate) take: u32,
}

/// What a transaction's ops make: the script that writes them, the project files it
/// writes besides, and what else to say of them.
pub(crate) struct Lowered {
    pub(crate) script: String,
    pub(crate) files: Vec<FileChange>,
    pub(crate) after: Project,
    pub(crate) said: Map<String, Value>,
}

/// The most files one transaction attaches: each is read and kept in the content store before
/// anything is staged, so an envelope of a great many would hold the project's tools for long.
pub(crate) const MAX_ATTACHMENTS: usize = 64;

impl GaugeMcpRouter {
    /// `tx`: one transaction, as [`TransactionEnvelope`] says it.
    pub(crate) fn tx(&self, arguments: Value) -> Result<Value, McpError> {
        self.tx_with_preview(arguments, true)
    }

    pub(crate) fn tx_with_preview(
        &self,
        arguments: Value,
        include_preview: bool,
    ) -> Result<Value, McpError> {
        let envelope: TransactionEnvelope =
            super::input(super::tools::strip_top_level_nulls(arguments))?;
        if envelope.attachments.len() > MAX_ATTACHMENTS {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!(
                    "a transaction attaches at most {MAX_ATTACHMENTS} files, not {}: split it, \
                     or attach what `solve` wrote by its `sha256`",
                    envelope.attachments.len()
                ),
            ));
        }
        let needs_project_doc = matches!(
            envelope.mode,
            TxMode::Stage | TxMode::Apply | TxMode::Revise
        );
        let (revision, doc_opt) = self.runtime.get_document(needs_project_doc)?;
        if envelope.base_revision != revision {
            return Err(super::revision_conflict(envelope.base_revision, revision));
        }
        let proposal = || {
            envelope.proposal.clone().ok_or_else(|| {
                McpError::new(
                    McpCode::InvalidArguments,
                    "this mode acts on a proposal: name it as `proposal`",
                )
            })
        };
        let alone = |what: &str| {
            if envelope.ops.is_empty() && envelope.attachments.is_empty() {
                Ok(())
            } else {
                Err(McpError::new(
                    McpCode::InvalidArguments,
                    format!("`{what}` takes no `ops` or `attachments`"),
                ))
            }
        };
        // Everything below acts on the project at the revision the transaction was written on,
        // which gauged checks again under its own lock.
        let revision = envelope.base_revision;
        let answer = match envelope.mode {
            TxMode::Stage | TxMode::Apply | TxMode::Revise | TxMode::Extend => {
                if matches!(envelope.mode, TxMode::Stage | TxMode::Apply)
                    && envelope.proposal.is_some()
                {
                    return Err(McpError::new(
                        McpCode::InvalidArguments,
                        "`stage` and `apply` make a new proposal: pass `revise` or `extend` to act on one",
                    ));
                }
                let target = match envelope.mode {
                    TxMode::Stage | TxMode::Apply => None,
                    TxMode::Revise => Some(self.own_proposal(&proposal()?, "revising")?),
                    _ => Some(self.own_proposal(&proposal()?, "extending")?),
                };
                return self.tx_stage(
                    &envelope,
                    target.as_deref(),
                    needs_project_doc.then_some(doc_opt.as_str()),
                    include_preview,
                );
            }
            TxMode::Forward => {
                alone("forward")?;
                let id = self.own_proposal(&proposal()?, "bringing forward")?;
                self.forward_at(&id, Some(revision))?
            }
            TxMode::Accept => {
                alone("accept")?;
                self.tx_accept(&proposal()?, revision)?
            }
            TxMode::Reject => {
                alone("reject")?;
                let id = self.own_proposal(&proposal()?, "rejecting")?;
                let state = self.runtime.reject_proposal_request_by(
                    &id,
                    self.actor(),
                    &super::operation_key("agent-reject"),
                    revision,
                    self.decider()?.as_deref(),
                )?;
                json!({"proposal": id, "status": "rejected", "revision": state.revision})
            }
            TxMode::Undo | TxMode::Redo => {
                alone(if envelope.mode == TxMode::Undo {
                    "undo"
                } else {
                    "redo"
                })?;
                self.tx_history(envelope.mode == TxMode::Undo, revision)?
            }
        };
        Ok(envelope_of(answer, None))
    }

    /// The proposal `id` names, where it is one this router's own session staged: what an
    /// agent does to a proposal (`what`) it does only to its own. Another's, the person's or
    /// another agent's of whatever name, is the person's to decide. gauged checks it again
    /// under its lock as it decides; a router of the person's own decides any.
    pub(super) fn own_proposal(&self, id: &str, what: &str) -> Result<String, McpError> {
        let Some(session) = self.decider()? else {
            return Ok(id.to_owned());
        };
        let entry = self.proposal_entry(id)?;
        if entry.author.session.as_deref() != Some(session.as_str()) {
            return Err(McpError::new(
                McpCode::Permissions,
                format!(
                    "{what} proposal {id} is the person's to decide: it is {}'s, not this agent's",
                    entry.author.name
                ),
            ));
        }
        Ok(id.to_owned())
    }

    /// The proposal `id` is a version of, as gauged lists it.
    pub(super) fn proposal_entry(
        &self,
        id: &str,
    ) -> Result<gauge_runtime::ProposalEntry, McpError> {
        self.runtime
            .get_state()?
            .proposals
            .into_iter()
            .find(|entry| {
                entry.proposal_id == id
                    || entry
                        .versions
                        .iter()
                        .any(|version| version.proposal_id == id)
            })
            .ok_or_else(|| super::not_pending(id))
    }

    /// Who gauged records an agent's accept, undo or redo as.
    pub(super) fn actor(&self) -> &'static str {
        if self.author().kind == gauge_runtime::AuthorKind::Mcp {
            "mcp"
        } else {
            "agent"
        }
    }

    /// Refuse what only the person may do unless they let an agent's edits be accepted.
    fn edits_accepted(&self, what: &str) -> Result<(), McpError> {
        match self.permissions() {
            Ok(permissions) if permissions.accepts_edits() => Ok(()),
            Ok(_) => Err(McpError::new(
                McpCode::Permissions,
                format!("{what} is the person's to do: their permissions keep an agent's edits for their review"),
            )),
            Err(error) => Err(McpError::new(McpCode::Permissions, error)),
        }
    }

    /// Refuse to accept a proposal this agent may not: another's, or one brought forward onto
    /// a later project, which makes there what no one looked at. gauged checks both again under
    /// its lock as it accepts.
    pub(super) fn may_accept(&self, id: &str) -> Result<(), McpError> {
        let Some(session) = self.decider()? else {
            return Ok(());
        };
        let entry = self.proposal_entry(id)?;
        if entry.author.session.as_deref() != Some(session.as_str()) {
            return Err(McpError::new(
                McpCode::Permissions,
                format!(
                    "accepting proposal {id} is the person's to decide: it is {}'s, not this agent's",
                    entry.author.name
                ),
            ));
        }
        if entry.versions.iter().any(|version| version.forwarded) {
            return Err(McpError::new(
                McpCode::Permissions,
                format!(
                    "accepting proposal {id} is the person's to decide: it was brought forward onto a later project, so what it makes there is not what was looked at"
                ),
            ));
        }
        Ok(())
    }

    fn tx_accept(&self, id: &str, revision: u64) -> Result<Value, McpError> {
        self.may_accept(id)?;
        self.edits_accepted("accepting a proposal")?;
        let state = self.runtime.accept_proposal_by(
            id,
            self.actor(),
            &super::operation_key("agent-accept"),
            revision,
            self.decider()?.as_deref(),
        )?;
        Ok(json!({"proposal": id, "status": "accepted", "revision": state.revision}))
    }

    /// Undo this agent's own accept, or redo its own undo, where it is the last thing that
    /// happened to the project; any other step of the history is the person's. gauged keeps
    /// whose session took each step, and checks it under its lock; and refuses a step whose
    /// files someone changed since, which stepping would write over.
    fn tx_history(&self, undo: bool, revision: u64) -> Result<Value, McpError> {
        self.edits_accepted(if undo { "undoing" } else { "redoing" })?;
        let key = super::operation_key(if undo { "agent-undo" } else { "agent-redo" });
        let by = self.decider()?;
        let stepped = if undo {
            self.runtime
                .undo_request_by(self.actor(), &key, revision, by.as_deref())
        } else {
            self.runtime
                .redo_request_by(self.actor(), &key, revision, by.as_deref())
        };
        let state = stepped.map_err(|error| {
            if error.code == gauge_runtime::ErrorCode::HistoryNotYours {
                McpError::new(
                    McpCode::Permissions,
                    if undo {
                        "undoing the project's last change is the person's to decide: it is not an accept of this agent's own with nothing after it"
                    } else {
                        "redoing is the person's to decide: what would come back is not what this agent's own undo just took back"
                    },
                )
            } else {
                McpError::from(error)
            }
        })?;
        let status = if state.revision == revision {
            "unchanged"
        } else if undo {
            "undone"
        } else {
            "redone"
        };
        Ok(json!({"proposal": null, "status": status, "revision": state.revision}))
    }

    /// Stage the envelope's ops as a proposal, or as the next version of `target`.
    fn tx_stage(
        &self,
        envelope: &TransactionEnvelope,
        target: Option<&str>,
        preloaded_doc: Option<&str>,
        include_preview: bool,
    ) -> Result<Value, McpError> {
        if envelope.ops.is_empty() && envelope.attachments.is_empty() {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "a transaction that stages gives `ops` or `attachments`",
            ));
        }
        let extend = (envelope.mode == TxMode::Extend)
            .then_some(target)
            .flatten();
        let (revision, before) = match (extend, preloaded_doc) {
            (None, Some(doc)) => (envelope.base_revision, super::parse(doc, &self.catalog())?),
            _ => self.project_at(extend)?,
        };
        if revision != envelope.base_revision {
            return Err(super::revision_conflict(envelope.base_revision, revision));
        }
        let lowered = self.lower_tx(&before, &envelope.ops, &envelope.attachments)?;
        let input = EditInput {
            script: (!lowered.script.trim().is_empty()).then(|| lowered.script.clone()),
            extend: extend.map(str::to_owned),
            revise: (envelope.mode == TxMode::Revise)
                .then(|| target.map(str::to_owned))
                .flatten(),
            scopes: envelope
                .verify
                .as_ref()
                .map(|verify| verify.scopes.clone())
                .unwrap_or_default(),
            files: lowered.files,
            stage_only: envelope.mode != TxMode::Apply,
            base_revision: Some(envelope.base_revision),
            skip_preview: !include_preview,
            ..EditInput::default()
        };
        let mut answer =
            self.run_edit_preloaded(input, revision, before.clone(), lowered.after.clone())?;
        if let Some(object) = answer.as_object_mut() {
            object.extend(lowered.said);
            // What `apply` left waiting, it says why.
            if envelope.mode == TxMode::Apply
                && object.get("status") != Some(&json!("accepted"))
                && !object.contains_key("notAccepted")
                && !object.contains_key("permissionsError")
            {
                object.insert(
                    "notAccepted".into(),
                    json!("the person's permissions keep an agent's edits for their review: it waits, staged"),
                );
            }
        }
        Ok(envelope_of(answer, Some((&before, &lowered.after))))
    }

    /// Dry-run validate `ops` (and optional `attachments`) against the current project (or
    /// `proposal`) without staging a proposal or mutating disk, returning the compiled script
    /// and full Merkle-cached `gauge_qc::check_full` report.
    pub(crate) fn validate_tx_ops(
        &self,
        base_revision: Option<u64>,
        proposal: Option<&str>,
        ops_val: Value,
        attachments_val: Option<Value>,
    ) -> Result<Value, McpError> {
        let ops: Vec<TxOp> = serde_json::from_value(ops_val).map_err(|error| {
            McpError::new(
                McpCode::InvalidArguments,
                format!("invalid tx `ops`: {error}"),
            )
        })?;
        let attachments: Vec<CasAttachment> = match attachments_val {
            Some(val) if !val.is_null() => serde_json::from_value(val).map_err(|error| {
                McpError::new(
                    McpCode::InvalidArguments,
                    format!("invalid tx `attachments`: {error}"),
                )
            })?,
            _ => Vec::new(),
        };
        let (revision, before) = self.project_at(proposal)?;
        if let Some(expected) = base_revision
            && revision != expected
        {
            return Err(super::revision_conflict(expected, revision));
        }
        let lowered = self.lower_tx(&before, &ops, &attachments)?;
        let catalog = self.catalog();
        let report = gauge_qc::check_with_catalog(&lowered.after, &catalog, &self.dir);
        let valid = report.valid;
        Ok(json!({
            "ok": valid,
            "valid": valid,
            "mode": "validate",
            "revision": revision,
            "script": lowered.script,
            "check": report,
        }))
    }

    /// Lower `ops` and `attachments` against `before`: the script, the files, the project they
    /// make. Refused, naming the op, where one is.
    pub(crate) fn lower_tx(
        &self,
        before: &Project,
        ops: &[TxOp],
        attachments: &[CasAttachment],
    ) -> Result<Lowered, McpError> {
        let catalog = self.catalog();
        let facts = CachedFacts::new(&self.dir);
        let mut state = before.clone();
        let mut model_ops = Vec::new();
        let mut files = Vec::new();
        let mut said = Map::new();
        let mut snapped = Vec::new();
        for attachment in attachments {
            files.push(self.attached(attachment)?);
        }
        for (index, op) in ops.iter().enumerate() {
            let named = |error: McpError| {
                let mut error = error;
                error.message = format!("ops[{index}] (`{}`): {}", op.name(), error.message);
                error
            };
            let lowered = self
                .lower_one(
                    &state,
                    &catalog,
                    &facts,
                    op,
                    &files,
                    &mut said,
                    &mut snapped,
                )
                .map_err(named)?;
            match lowered {
                One::Ops(lowered) => {
                    state = gauge_model::apply(&state, &catalog, &lowered)
                        .map_err(|rejected| {
                            McpError::new(
                                McpCode::ScriptRefused,
                                super::diagnostics(&rejected.diagnostics),
                            )
                        })
                        .map_err(named)?
                        .0;
                    model_ops.extend(lowered);
                }
                One::File(file) => match files.iter().position(|had| had.path == file.path) {
                    // Two ops that add to the cast add both.
                    Some(at) if !file.lines.is_empty() && !files[at].lines.is_empty() => {
                        let mut lines = files[at].lines.clone();
                        lines.extend(file.lines);
                        files[at] = cast_change(&self.dir, &lines)?;
                    }
                    _ => files.push(file),
                },
                One::OpsAndFiles(lowered, added_files) => {
                    state = gauge_model::apply(&state, &catalog, &lowered)
                        .map_err(|rejected| {
                            McpError::new(
                                McpCode::ScriptRefused,
                                super::diagnostics(&rejected.diagnostics),
                            )
                        })
                        .map_err(named)?
                        .0;
                    model_ops.extend(lowered);
                    for file in added_files {
                        files.retain(|had| had.path != file.path);
                        files.push(file);
                    }
                }
            }
        }
        cas::check_changes(&self.dir, &files)
            .map_err(|error| McpError::new(McpCode::InvalidArguments, error.message))?;
        let script = print_ops(before, &catalog, &model_ops);
        // The script is what is kept: it has to make what the ops made.
        let replayed = apply_script_with(before, &catalog, &facts, &script)
            .map_err(|errors| McpError::new(McpCode::ScriptRefused, super::diagnostics(&errors)))?;
        if gauge_model::ProjectMerkle::compute(&replayed.project).root
            != gauge_model::ProjectMerkle::compute(&state).root
        {
            let printed =
                |project: &Project| print_document(project, &catalog, PrintOptions::default());
            if printed(&replayed.project) != printed(&state) {
                return Err(McpError::new(
                    McpCode::ScriptRefused,
                    "the ops, written as one script, make something else than they make one by one; split the transaction",
                ));
            }
        }
        if !snapped.is_empty() {
            said.insert("snapped".into(), json!(snapped));
        }
        // What the model is asked to do, by the op of a transaction that says each.
        said.insert(
            "lowered".into(),
            json!(model_ops.iter().map(tx_op_for).collect::<Vec<_>>()),
        );
        Ok(Lowered {
            script,
            files,
            after: state,
            said,
        })
    }

    /// The file `attachment` writes, its bytes kept in the content store.
    fn attached(&self, attachment: &CasAttachment) -> Result<FileChange, McpError> {
        let invalid = |message: String| McpError::new(McpCode::InvalidArguments, message);
        cas::check_path(&attachment.path)
            .and_then(|()| cas::check_on_disk(&self.dir, &attachment.path))
            .map_err(|error| invalid(error.message))?;
        let sha256 = match (&attachment.sha256, &attachment.from, &attachment.base64) {
            (Some(name), None, None) => {
                if !cas::has(&self.dir, name) {
                    return Err(invalid(format!("the content store has no blob {name}")));
                }
                name.clone()
            }
            (None, Some(from), None) => {
                let path = crate::script::inside(&self.dir, from).map_err(invalid)?;
                cas::put_file(&self.dir, &path)
                    .map_err(|error| invalid(format!("`{from}`: {}", error.message)))?
                    .0
            }
            (None, None, Some(text)) => {
                if text.len() as u64 / 4 * 3 > cas::MAX_FILE_BYTES {
                    return Err(invalid(format!(
                        "`{}` holds more than {} MiB, the most an edit writes",
                        attachment.path,
                        cas::MAX_FILE_BYTES / (1024 * 1024)
                    )));
                }
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(text.trim())
                    .map_err(|error| {
                        invalid(format!("`base64` of `{}`: {error}", attachment.path))
                    })?;
                cas::put(&self.dir, &bytes).map_err(|error| invalid(error.message))?
            }
            _ => {
                return Err(invalid(format!(
                    "attachment `{}` takes exactly one of `sha256`, `from`, or `base64`",
                    attachment.path
                )))
            }
        };
        Ok(FileChange {
            path: attachment.path.clone(),
            sha256: Some(sha256),
            ..FileChange::default()
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one op, and what the transaction has made so far"
    )]
    fn lower_one(
        &self,
        state: &Project,
        catalog: &Catalog,
        facts: &CachedFacts,
        op: &TxOp,
        files: &[FileChange],
        said: &mut Map<String, Value>,
        snapped: &mut Vec<String>,
    ) -> Result<One, McpError> {
        let edits = |edits: Vec<EditOp>| -> Result<One, McpError> {
            gauge_runtime::lower_ops(state, catalog, &edits)
                .map(One::Ops)
                .map_err(|error| McpError::new(McpCode::ScriptRefused, error.message))
        };
        let lines = |script: String| -> Result<One, McpError> {
            apply_script_with(state, catalog, facts, &script)
                .map(|applied| One::Ops(applied.ops))
                .map_err(|errors| {
                    McpError::new(McpCode::ScriptRefused, super::diagnostics(&errors))
                })
        };
        let invalid = |message: String| McpError::new(McpCode::InvalidArguments, message);
        match op {
            TxOp::Edit(edit) => edits(vec![edit.clone()]),
            TxOp::Script(ScriptOp { script }) => {
                let applied =
                    apply_script_with(state, catalog, facts, script).map_err(|errors| {
                        McpError::new(McpCode::ScriptRefused, super::diagnostics(&errors))
                    })?;
                snapped.extend(applied.snapped);
                Ok(One::Ops(applied.ops))
            }
            TxOp::Media(name, media) => {
                let id = Id::new(&media.id).map_err(|error| invalid(error.to_string()))?;
                match name.as_str() {
                    "media-relink" => Ok(One::Ops(vec![Op::RelinkMedia {
                        media: id,
                        path: media
                            .path
                            .clone()
                            .ok_or_else(|| invalid("`media-relink` names its `path`".into()))?,
                    }])),
                    "media-remove" => Ok(One::Ops(vec![Op::RemoveMedia { media: id }])),
                    "media-sync" => match media.with.as_deref().filter(|with| !with.is_empty()) {
                        None => Ok(One::Ops(vec![Op::SyncMedia {
                            media: id,
                            sync: None::<Synced>,
                        }])),
                        Some(with) => lines(format!("media sync {id} with={with}")),
                    },
                    _ => lines(media_line(name, media)?),
                }
            }
            TxOp::Step(name, step) => {
                let index = step.index.map(|index| index.to_string());
                let text = step.step.as_deref();
                let line = match (name.as_str(), index, text) {
                    ("step-add", index, Some(text)) => format!(
                        "step {} add {}{text}",
                        step.media,
                        index.map(|index| format!("{index} ")).unwrap_or_default()
                    ),
                    ("step-set", Some(index), Some(text)) => {
                        format!("step {} set {index} {text}", step.media)
                    }
                    ("step-remove", Some(index), None) => format!("step {} remove {index}", step.media),
                    _ => {
                        return Err(invalid(
                            "`step-add` takes `step` (and `index`), `step-set` `index` and `step`, `step-remove` `index`".into(),
                        ))
                    }
                };
                lines(line)
            }
            TxOp::SetPose(pose) => edits(vec![set_pose(state, catalog, pose)?]),
            TxOp::SetCamera(camera) => {
                let mut props = BTreeMap::new();
                put_position(&mut props, camera.position);
                for (name, value) in [
                    ("pan", camera.pan),
                    ("tilt", camera.tilt),
                    ("roll", camera.roll),
                    ("fov", camera.fov),
                    ("focus", camera.focus),
                    ("aperture", camera.aperture),
                    ("headroom", camera.headroom),
                    ("frame_x", camera.frame_x),
                ] {
                    put_number(&mut props, name, value);
                }
                if let Some(target) = &camera.look_at {
                    props.insert("look_at".into(), EditParam::Value(json!(target)));
                }
                if let Some(framing) = &camera.framing {
                    props.insert("framing".into(), EditParam::Value(json!(framing)));
                }
                if let Some(avoid) = &camera.avoid {
                    props.insert("avoid".into(), EditParam::Value(json!(avoid)));
                }
                if let Some(geodesic) = camera.geodesic
                    && has_param(state, catalog, &camera.clip, "geodesic")
                {
                    props.insert("geodesic".into(), EditParam::Value(json!(geodesic)));
                }
                if let Some(cubic) = camera.cubic
                    && has_param(state, catalog, &camera.clip, "cubic")
                {
                    props.insert("cubic".into(), EditParam::Value(json!(cubic)));
                }
                edits(vec![set(&camera.clip, props)])
            }
            TxOp::SetHandles(handles) => {
                let mut props = BTreeMap::new();
                props.insert("handles".into(), EditParam::Value(json!(handles.handles)));
                edits(vec![set(&handles.clip, props)])
            }
            TxOp::SetSoftSurface(surface) => {
                let mut props = BTreeMap::new();
                props.insert("physics".into(), EditParam::Value(json!("cloth")));
                put_number(&mut props, "stretch", surface.stretch);
                put_number(&mut props, "bending", surface.bending);
                put_number(&mut props, "mass", surface.mass);
                put_number(&mut props, "wind_x", surface.wind_x);
                put_number(&mut props, "wind_z", surface.wind_z);
                put_number(&mut props, "world_gravity", surface.world_gravity);
                put_number(&mut props, "linear_drag", surface.linear_drag);
                put_number(&mut props, "friction", surface.friction);
                if let Some(pin) = &surface.pin {
                    props.insert("cloth_pin".into(), EditParam::Value(json!(pin)));
                }
                edits(vec![set(&surface.clip, props)])
            }
            TxOp::UpsertLight(light) => {
                let mut params = BTreeMap::new();
                for (name, value) in [
                    ("kind", light.kind.as_ref()),
                    ("color", light.color.as_ref()),
                    ("sh_coeffs", light.sh_coeffs.as_ref()),
                    ("image", light.image.as_ref()),
                ] {
                    if let Some(value) = value {
                        params.insert(name.to_owned(), EditParam::Value(json!(value)));
                    }
                }
                put_number(&mut params, "intensity", light.intensity);
                put_number(&mut params, "shadow", light.shadow);
                put_number(&mut params, "size", light.size);
                let mut position = BTreeMap::new();
                put_position(&mut position, light.position);
                if state.clip(&light.clip).is_some() {
                    params.extend(position);
                    return edits(vec![set(&light.clip, params)]);
                }
                let (Some(track), Some(at), Some(dur)) = (&light.track, &light.at, &light.dur)
                else {
                    return Err(invalid(format!(
                        "there is no clip `{}`: to place a light, give `track`, `at` and `dur`",
                        light.clip
                    )));
                };
                let (at, frames) = self.span(state, track, at, dur)?;
                let mut placed = vec![EditOp::Overwrite {
                    media: None,
                    source_in: 0,
                    generator: Some(GeneratorSpec {
                        fx: "light".into(),
                        params,
                    }),
                    frames,
                    at,
                    tracks: vec![track.clone()],
                    ids: vec![light.clip.clone()],
                    sequence: None,
                    mode: None,
                }];
                if !position.is_empty() {
                    placed.push(set(&light.clip, position));
                }
                edits(placed)
            }
            TxOp::UpsertKernel(kernel) => {
                let params: BTreeMap<String, EditParam> = kernel
                    .params
                    .iter()
                    .map(|(name, value)| (name.clone(), EditParam::from_json(value.clone())))
                    .collect();
                match (&kernel.clip, &kernel.transition, kernel.index) {
                    (Some(clip), None, Some(index)) => edits(vec![EditOp::FxSet {
                        clip: clip.clone(),
                        index,
                        enabled: None,
                        params,
                    }]),
                    (Some(clip), None, None) => edits(vec![EditOp::FxAdd {
                        clip: clip.clone(),
                        fx: "kernel.fx".into(),
                        params,
                        index: None,
                    }]),
                    (None, Some(id), None) => edits(vec![EditOp::TransitionSet {
                        id: id.clone(),
                        frames: None,
                        align: None,
                        params,
                    }]),
                    _ => Err(invalid(
                        "`upsert-kernel` names a `clip` (with `index` to set one it has) or a `transition`".into(),
                    )),
                }
            }
            TxOp::BindField(bind) => {
                let attached = files.iter().any(|file| file.path == bind.path);
                if !attached {
                    crate::script::inside(&self.dir, &bind.path)
                        .ok()
                        .filter(|path| path.is_file())
                        .ok_or_else(|| {
                            invalid(format!(
                                "`{}` is neither a project file nor attached by this transaction",
                                bind.path
                            ))
                        })?;
                }
                let mut props = BTreeMap::new();
                props.insert(bind.param.clone(), EditParam::Value(json!(bind.path)));
                edits(vec![set(&bind.clip, props)])
            }
            TxOp::ApplyPreset(apply) => {
                let (script, ids, asset_files) = self.preset_script(
                    state,
                    &apply.preset,
                    apply.sequence.as_deref(),
                    &apply.bindings,
                    &apply.texts,
                    &apply.params,
                )?;
                let ids_said = said.entry("ids").or_insert_with(|| json!({}));
                if let Some(ids_said) = ids_said.as_object_mut() {
                    ids_said.extend(ids.into_iter().map(|(from, to)| (from, json!(to))));
                }
                if !asset_files.is_empty() {
                    let asset_paths: Vec<&str> =
                        asset_files.iter().map(|f| f.path.as_str()).collect();
                    said.insert("assets".into(), json!(asset_paths));
                }
                let applied =
                    apply_script_with(state, catalog, facts, &script).map_err(|errors| {
                        McpError::new(McpCode::ScriptRefused, super::diagnostics(&errors))
                    })?;
                if asset_files.is_empty() {
                    Ok(One::Ops(applied.ops))
                } else {
                    Ok(One::OpsAndFiles(applied.ops, asset_files))
                }
            }
            TxOp::RestoreTake(restore) => {
                let input = EditInput {
                    restore_take: Some(super::tools::RestoreInput {
                        media: restore.media.clone(),
                        take: restore.take,
                    }),
                    ..EditInput::default()
                };
                lines(self.shot_changes(state, &input)?.join("\n"))
            }
            TxOp::World(name, world) => {
                let mut script = String::new();
                if let Some(sequence) = &world.sequence {
                    script.push_str(&format!("use {sequence}\n"));
                }
                match (name.as_str(), &world.fields, world.lines.is_empty()) {
                    ("world-remove", None, true) => script.push_str("world remove"),
                    ("world-set", fields, _) => {
                        script.push_str("world set");
                        if let Some(fields) = fields.as_deref().filter(|f| !f.trim().is_empty()) {
                            script.push(' ');
                            script.push_str(fields.trim());
                        }
                        for line in &world.lines {
                            if line.contains('\n') {
                                return Err(invalid(
                                    "each of `lines` is one line: give the lines under `world` one by one".into(),
                                ));
                            }
                            script.push_str("\n  ");
                            script.push_str(line.trim_end());
                        }
                    }
                    _ => return Err(invalid("`world-remove` takes only `sequence`".into())),
                }
                lines(script)
            }
            TxOp::SetRole(role) => {
                let word = match role.role {
                    RoleName::Foreground => gauge_model::EntityRole::Foreground,
                    RoleName::Shell => gauge_model::EntityRole::EnvironmentShell,
                    RoleName::Plate => gauge_model::EntityRole::BackdropPlate,
                }
                .id();
                if state.clip(&role.clip).is_none() {
                    return Err(invalid(format!("no clip `{}` in the project", role.clip)));
                }
                lines(format!("set {} role={word}", role.clip))
            }
            TxOp::SetCast(cast) => {
                let (_, added) =
                    gauge_engine::recipe::cast::Cast::with_added(&self.dir, &cast.lines)
                        .map_err(|error| McpError::new(McpCode::InvalidCast, error.to_string()))?;
                let names = said.entry("cast").or_insert_with(|| json!([]));
                if let Some(names) = names.as_array_mut() {
                    names.extend(added.into_iter().map(Value::String));
                }
                Ok(One::File(cast_change(&self.dir, &cast.lines)?))
            }
        }
    }

    /// Where `at` is on the sequence `track` is on, and how many of its frames `dur` is.
    fn span(
        &self,
        state: &Project,
        track: &str,
        at: &str,
        dur: &str,
    ) -> Result<(i64, i64), McpError> {
        let sequence = state
            .sequences
            .iter()
            .find(|sequence| sequence.tracks.iter().any(|t| t.id == track))
            .ok_or_else(|| {
                McpError::new(McpCode::InvalidArguments, format!("no track `{track}`"))
            })?;
        let start = program_position(state, sequence, at)?;
        let length = Clock::of_sequence(sequence)
            .duration(dur)
            .map_err(|error| McpError::new(McpCode::InvalidArguments, error))?;
        Ok((
            sequence.rate.frames_round(start),
            sequence.rate.frames_round(length),
        ))
    }
}

/// The change to the cast file that adds `lines` to it: the file as it would be with them now,
/// and the lines, which gauged merges with the file as it is when the change is accepted.
pub(crate) fn cast_change(
    directory: &std::path::Path,
    lines: &[String],
) -> Result<FileChange, McpError> {
    let (text, _) = gauge_engine::recipe::cast::Cast::with_added(directory, lines)
        .map_err(|error| McpError::new(McpCode::InvalidCast, error.to_string()))?;
    let sha256 = cas::put(directory, text.as_bytes())
        .map_err(|error| McpError::new(McpCode::HandlerFailed, error.message))?;
    Ok(FileChange {
        path: gauge_engine::recipe::cast::FILE.into(),
        sha256: Some(sha256),
        lines: lines.to_vec(),
        ..FileChange::default()
    })
}

/// What one op lowers to: the model's operations, a file, or both (e.g. `.gpreset` v2 with bundled CAS assets).
enum One {
    Ops(Vec<Op>),
    File(FileChange),
    OpsAndFiles(Vec<Op>, Vec<FileChange>),
}

fn set(clip: &str, props: BTreeMap<String, EditParam>) -> EditOp {
    EditOp::Set {
        clip: clip.to_owned(),
        props,
        name: None,
        enabled: None,
        parent: None,
        retime: None,
        angle: None,
        caption: None,
    }
}

fn put_number(props: &mut BTreeMap<String, EditParam>, name: &str, value: Option<f64>) {
    if let Some(value) = value {
        props.insert(name.to_owned(), EditParam::Value(json!(value)));
    }
}

fn put_position(props: &mut BTreeMap<String, EditParam>, position: Option<[f64; 3]>) {
    if let Some([x, y, z]) = position {
        put_number(props, "x", Some(x));
        put_number(props, "y", Some(y));
        put_number(props, "z", Some(z));
    }
}

/// Whether `clip` is a generator that has the parameter `name`.
fn has_param(project: &Project, catalog: &Catalog, clip: &str, name: &str) -> bool {
    project.clip(clip).is_some_and(|clip| match &clip.content {
        Content::Generator { fx, .. } => catalog
            .fx(fx.as_str())
            .is_some_and(|def| def.find(name).is_some()),
        _ => false,
    })
}

/// `set-pose` as gauged's typed `set`: each property it gives, static or keyed.
fn set_pose(project: &Project, catalog: &Catalog, pose: &SetPose) -> Result<EditOp, McpError> {
    let invalid = |message: String| McpError::new(McpCode::InvalidArguments, message);
    let at = project
        .locate(&pose.clip)
        .ok_or_else(|| invalid(format!("no clip `{}` in the project", pose.clip)))?;
    let sequence = &project.sequences[at.sequence];
    let start = project.clip_at(at).start;
    let names = ["x", "y", "z", "rotate_x", "rotate_y", "rotation", "scale"];
    let of = |position: Option<[f64; 3]>, rotation: Option<[f64; 3]>, scale: Option<f64>| {
        let mut values = [None; 7];
        if let Some(position) = position {
            values[..3].copy_from_slice(&position.map(Some));
        }
        if let Some(rotation) = rotation {
            values[3..6].copy_from_slice(&rotation.map(Some));
        }
        values[6] = scale;
        values
    };
    let mut props = BTreeMap::new();
    for (name, value) in names
        .iter()
        .zip(of(pose.position, pose.rotation, pose.scale))
    {
        put_number(&mut props, name, value);
    }
    let mut keyed: BTreeMap<&str, Vec<EditKey>> = BTreeMap::new();
    for key in &pose.keys {
        let when = program_position(project, sequence, &key.at)?;
        let frame = sequence.rate.frames_round(when - start);
        let interp = match key.interp.as_deref() {
            None => Interp::Linear,
            Some(text) => {
                Interp::parse(text).ok_or_else(|| invalid(format!("no interpolation `{text}`")))?
            }
        };
        for (name, value) in names.iter().zip(of(key.position, key.rotation, key.scale)) {
            if let Some(value) = value {
                keyed.entry(name).or_default().push(EditKey {
                    at: frame,
                    value: json!(value),
                    interp,
                });
            }
        }
    }
    for (name, keys) in keyed {
        if props.contains_key(name) {
            return Err(invalid(format!(
                "`{name}` is given both static and in `keys`"
            )));
        }
        props.insert(name.to_owned(), EditParam::Keyed(keys));
    }
    if props.is_empty() {
        return Err(invalid(
            "`set-pose` gives `position`, `rotation`, `scale`, or `keys`".into(),
        ));
    }
    // A pose places a flat clip in depth only where it is drawn in 3D: one that is not yet is
    // made so. A mesh, camera, or light is in 3D as it is.
    let in_depth = matches!(&project.clip_at(at).content, Content::Generator { fx, .. }
        if matches!(fx.as_str(), "mesh" | "camera" | "light"));
    if !in_depth {
        props
            .entry("three_d".into())
            .or_insert(EditParam::Value(json!(true)));
    }
    if let Some(geodesic) = pose.geodesic
        && has_param(project, catalog, &pose.clip, "geodesic")
    {
        props.insert("geodesic".into(), EditParam::Value(json!(geodesic)));
    }
    if let Some(cubic) = pose.cubic
        && has_param(project, catalog, &pose.clip, "cubic")
    {
        props.insert("cubic".into(), EditParam::Value(json!(cubic)));
    }
    Ok(set(&pose.clip, props))
}

/// `media-add` or `media-replace` as the language's line.
fn media_line(name: &str, media: &MediaOp) -> Result<String, McpError> {
    let (Some(path), Some(rate), Some(dur)) = (&media.path, &media.rate, &media.dur) else {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            format!("`{name}` gives `path`, `rate`, and `dur`"),
        ));
    };
    let verb = if name == "media-add" {
        "add"
    } else {
        "replace"
    };
    let mut line = format!(
        "media {verb} {} path={} rate={rate} dur={dur}",
        media.id,
        quote(path)
    );
    if let Some(tc) = &media.tc {
        line.push_str(&format!(" tc={tc}"));
    }
    if let Some(video) = &media.video {
        line.push_str(&format!(" video={video}"));
        if media.alpha {
            line.push_str(" alpha=true");
        }
    }
    if let Some(audio) = &media.audio {
        line.push_str(&format!(" audio={audio}"));
    }
    if let Some(reel) = &media.reel {
        line.push_str(&format!(" reel={}", quote(reel)));
    }
    Ok(line)
}

/// `text` as the language quotes it.
fn quote(text: &str) -> String {
    let mut out = String::from('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// A tool's answer as its envelope says it: `proposal`, `status`, `revision` and `targets`
/// first and always, whatever else it says after them (`detail`). `change` is the project
/// before and after, which `targets` is read from.
pub(crate) fn envelope_of(answer: Value, change: Option<(&Project, &Project)>) -> Value {
    let mut detail = match answer {
        Value::Object(object) => object,
        other => {
            let mut object = Map::new();
            object.insert("result".into(), other);
            object
        }
    };
    let proposal = detail.remove("proposal").unwrap_or(Value::Null);
    let status = detail.remove("status").unwrap_or(Value::Null);
    let revision = detail
        .remove("revision")
        .or_else(|| detail.get("baseRevision").cloned())
        .unwrap_or(Value::Null);
    let targets = change.map_or_else(
        || json!({"clips": [], "tracks": [], "times": []}),
        |(before, after)| targets(before, after),
    );
    json!({
        "proposal": proposal,
        "status": status,
        "revision": revision,
        "targets": targets,
        "detail": detail,
    })
}

/// The most of each kind of target an envelope names.
const MAX_TARGETS: usize = 16;

/// The clips a change makes, changes or removes, the tracks they are on, and where on the
/// program each starts.
fn targets(before: &Project, after: &Project) -> Value {
    let mut clips = Vec::new();
    let mut tracks = BTreeSet::new();
    let mut times = Vec::new();
    for sequence in &after.sequences {
        let clock = Clock::of_sequence(sequence);
        for track in &sequence.tracks {
            for clip in &track.clips {
                if before.clip(clip.id.as_str()) != Some(clip) && clips.len() < MAX_TARGETS {
                    clips.push(clip.id.to_string());
                    tracks.insert(track.id.to_string());
                    let time = clock.print_position(clip.start);
                    if !times.contains(&time) && times.len() < MAX_TARGETS {
                        times.push(time);
                    }
                }
            }
        }
    }
    for sequence in &before.sequences {
        for track in &sequence.tracks {
            for clip in &track.clips {
                if after.clip(clip.id.as_str()).is_none() && clips.len() < MAX_TARGETS {
                    clips.push(clip.id.to_string());
                    tracks.insert(track.id.to_string());
                }
            }
        }
    }
    if clips.is_empty()
        && let Some((sequence, from, _)) = changed_range(before, after)
    {
        times.push(Clock::of_sequence(&sequence).print_position(from));
    }
    json!({
        "clips": clips,
        "tracks": tracks.into_iter().take(MAX_TARGETS).collect::<Vec<_>>(),
        "times": times,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every name [`tx_op_for`] writes a model operation by is one a transaction reads, and
    /// each of gauged's typed edits it reads is one gauged has: no model operation is out of
    /// a transaction's reach.
    #[test]
    fn every_model_operation_is_reachable_as_a_tx_op() {
        let source = include_str!("tx.rs");
        let start = source.find("fn tx_op_for").unwrap();
        let body = &source[start..start + source[start..].find("\n}\n").unwrap()];
        let names: BTreeSet<&str> = body
            .split("=> \"")
            .skip(1)
            .filter_map(|rest| rest.split('"').next())
            .collect();
        assert!(names.len() > 40, "{names:?}");
        for name in names {
            let read = serde_json::from_value::<TxOp>(json!({"op": name}));
            if let Err(error) = read {
                assert!(!error.to_string().contains("no op"), "{name}: {error}");
            }
        }
        for name in EDIT_OPS {
            let read = serde_json::from_value::<EditOp>(json!({"op": name}));
            if let Err(error) = read {
                assert!(
                    !error.to_string().contains("unknown variant"),
                    "{name}: {error}"
                );
            }
        }
    }
}
