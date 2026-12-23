//! The forms a world was written in before a document said it itself, and how they are read
//! into the one it says now. Nothing writes them any more.
//!
//! An environment shell was a mesh clip named `bg_shell…`: a clip a document gives no role
//! reads as a shell where its id says so ([`role_unsaid`]). What a world kept beyond its clips
//! was in the `asset.extras.kerf` (`kerf.world.v2`) of a `.glb` that a disabled clip,
//! `world_meta`, named: [`lift_world_anchor`] reads it into the sequence's world and takes
//! the clip away.

use kerf_model::world::{AutoLight, Entity, EntityRole, LensKey, LightSaid, PoseKey, Said};
use kerf_model::{Clip, Content, Id, Param, Project, Value, World};
use serde_json::{Map, Value as Json};

/// The role a clip whose document writes none has: a mesh named as an environment shell was
/// before roles (`bg_shell…`) is one, and any other clip is a thing in front. A
/// clip an edit makes takes the same ([`EntityRole::unsaid`]).
pub fn role_unsaid(clip: &Clip) -> EntityRole {
    EntityRole::unsaid(clip.id.as_str(), &clip.content)
}

/// The id of the clip that named a world's anchor file: `world_meta`, or `world_meta_<n>`,
/// which an author took where a document had deleted that id.
const ANCHOR_CLIP: &str = "world_meta";

/// What the anchor's `asset.extras.kerf` names itself by.
pub const ANCHOR_SCHEMA: &str = "kerf.world.v2";

/// Whether `id` is an anchor clip's.
pub fn is_anchor_id(id: &str) -> bool {
    id == ANCHOR_CLIP
        || id
            .strip_prefix(ANCHOR_CLIP)
            .and_then(|rest| rest.strip_prefix('_'))
            .is_some_and(|count| !count.is_empty() && count.bytes().all(|b| b.is_ascii_digit()))
}

/// An anchor file as the one who reads files found it.
pub enum AnchorFile {
    /// There is no such file.
    Missing,
    /// There is one and it cannot be read, for this reason.
    Unread(String),
    /// The JSON of its glTF.
    Read(Json),
}

/// What lifting a sequence's world anchor did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Lifted {
    /// The sequence has no anchor clip.
    Nothing,
    /// The anchor clip `clip` is gone, and what its file says is the sequence's world (where
    /// the sequence had none of its own, which is then what holds).
    Lifted { clip: Id, file: String },
    /// The anchor clip `clip` is gone, and the file it named is not there.
    Missing { clip: Id, file: String },
    /// The anchor clip names a file that cannot be read, for `why`: it stays as it was.
    Unread { clip: Id, file: String, why: String },
}

/// Lift the world anchor of sequence `s` of `project`, if it has one: read the file its clip
/// names with `read` (the file as the clip names it, from the document's folder), keep what it
/// says as the sequence's world, take the clip away and retire its id, as an edit that
/// deletes a clip does. A file that is not there leaves a world of nothing more than the
/// clips say, as such a world always read; one that cannot be read leaves everything as it
/// was. Nothing renders differently: the clip was off, and a world renders nothing.
pub fn lift_world_anchor(
    project: &mut Project,
    s: usize,
    read: &mut dyn FnMut(&str) -> AnchorFile,
) -> Lifted {
    let Some(sequence) = project.sequences.get_mut(s) else {
        return Lifted::Nothing;
    };
    let Some((t, c)) = sequence.tracks.iter().enumerate().find_map(|(t, track)| {
        track
            .clips
            .iter()
            .position(|clip| is_anchor_id(clip.id.as_str()))
            .map(|c| (t, c))
    }) else {
        return Lifted::Nothing;
    };
    let clip = &sequence.tracks[t].clips[c];
    let file = match &clip.content {
        Content::Generator { params, .. } => match params.get("file") {
            Some(Param::Static(Value::Text(file))) => file.trim().to_owned(),
            _ => String::new(),
        },
        _ => String::new(),
    };
    let id = clip.id.clone();
    let lifted = if sequence.world.is_some() || file.is_empty() {
        // The world the document says holds; an anchor that names no file says nothing.
        Lifted::Lifted {
            clip: id.clone(),
            file,
        }
    } else {
        match read(&file) {
            AnchorFile::Unread(why) => {
                return Lifted::Unread {
                    clip: id,
                    file,
                    why,
                }
            }
            AnchorFile::Missing => Lifted::Missing {
                clip: id.clone(),
                file,
            },
            AnchorFile::Read(gltf) => {
                let says = gltf
                    .get("asset")
                    .and_then(|asset| asset.get("extras"))
                    .and_then(|extras| extras.get("kerf"))
                    .and_then(Json::as_object)
                    .filter(|says| {
                        says.get("schema").and_then(Json::as_str) == Some(ANCHOR_SCHEMA)
                    });
                sequence.world = says
                    .map(world_of_anchor)
                    .filter(|world| *world != World::default());
                Lifted::Lifted {
                    clip: id.clone(),
                    file,
                }
            }
        }
    };
    sequence.tracks[t].clips.remove(c);
    project.retired.insert(id);
    lifted
}

/// A world as an anchor's `asset.extras.kerf` said it.
fn world_of_anchor(says: &Map<String, Json>) -> World {
    let ids = |key: &str| -> Vec<Id> {
        says.get(key)
            .and_then(Json::as_array)
            .into_iter()
            .flatten()
            .filter_map(|id| Id::new(id.as_str()?).ok())
            .collect()
    };
    let auto: Vec<Id> = ids("auto_lights");
    let said: Option<&Vec<Json>> = says.get("auto_lights_said").and_then(Json::as_array);
    World {
        fps: number(says.get("fps")),
        seconds: number(says.get("duration_s")),
        base_camera: says
            .get("camera_base_keys")
            .and_then(Json::as_array)
            .into_iter()
            .flatten()
            .map(lens_key)
            .collect(),
        auto_lights: auto
            .into_iter()
            .enumerate()
            .map(|(at, id)| AutoLight {
                id,
                said: said.and_then(|said| said.get(at)).and_then(light_said),
            })
            .collect(),
        light_order: ids("light_order"),
        object_order: ids("object_order"),
        entities: says
            .get("objects")
            .and_then(Json::as_object)
            .into_iter()
            .flatten()
            .filter_map(|(id, record)| {
                Some(entity(Id::new(id.as_str()).ok()?, record.as_object()?))
            })
            .collect(),
        ..World::default()
    }
}

fn number(value: Option<&Json>) -> Option<f64> {
    value
        .and_then(Json::as_f64)
        .filter(|number| number.is_finite())
}

fn places<const N: usize>(value: Option<&Json>) -> Option<[f64; N]> {
    let list = value?.as_array().filter(|list| list.len() >= N)?;
    let mut out = [0.0; N];
    for (slot, value) in out.iter_mut().zip(list) {
        *slot = number(Some(value))?;
    }
    Some(out)
}

/// The field of view of a lens at rest (`kerf_geom::place::Camera::RESTING_FOV`).
const RESTING_FOV: f64 = 40.0;

/// A camera key as `CameraKey.to_dict()` wrote one, with what it leaves out as a lens at
/// rest has it.
fn lens_key(value: &Json) -> LensKey {
    let get = |name: &str, default: f64| number(value.get(name)).unwrap_or(default);
    let t = number(value.get("t"))
        .or_else(|| number(value.get("at_secs")))
        .or_else(|| number(value.get("atSecs")))
        .unwrap_or(0.0);
    LensKey {
        t,
        x: get("x", 0.0),
        y: get("y", 0.0),
        z: get("z", 0.0),
        pan: get("pan", 0.0),
        tilt: get("tilt", 0.0),
        roll: get("roll", 0.0),
        fov: get("fov", RESTING_FOV),
    }
}

fn light_said(value: &Json) -> Option<LightSaid> {
    let text = |name: &str| value.get(name).and_then(Json::as_str).map(str::to_owned);
    Some(LightSaid {
        kind: text("kind")?,
        at: places::<3>(value.get("pos"))?,
        color: text("color")?,
        intensity: number(value.get("intensity"))?,
        shadow: number(value.get("shadow"))?,
        size: number(value.get("size")),
        image: text("image"),
        sh: value.get("sh_coeffs").and_then(Json::as_array).map(|list| {
            list.iter()
                .filter_map(|value| number(Some(value)))
                .collect()
        }),
    })
}

/// What an anchor kept of one object. Its stashes of a material and of physics, and its
/// other fields, are one list of what the object has; what the document said of them, one
/// list of what it said.
fn entity(id: Id, record: &Map<String, Json>) -> Entity {
    let mut entity = Entity::new(id);
    entity.retime = places::<2>(record.get("retime"));
    entity.parent = record.get("parent_id").map(|parent| {
        parent
            .as_str()
            .filter(|parent| !parent.is_empty())
            .and_then(|parent| Id::new(parent).ok())
    });
    entity.mid = places::<3>(record.get("mid_world"));
    entity.min = places::<3>(record.get("bbox_min"));
    entity.max = places::<3>(record.get("bbox_max"));
    entity.base = record
        .get("base_track")
        .and_then(Json::as_array)
        .into_iter()
        .flatten()
        .filter_map(pose_key)
        .collect();
    let flat = |record: &Map<String, Json>| -> Vec<(String, Said)> {
        let mut flat: Vec<(String, Said)> = Vec::new();
        let mut put = |name: &str, value: &Json| {
            if let Some(said) = said_of(value)
                && !flat.iter().any(|(had, _)| had == name)
            {
                flat.push((name.to_owned(), said));
            }
        };
        for group in ["material", "physics", "fields"] {
            for (name, value) in record
                .get(group)
                .and_then(Json::as_object)
                .into_iter()
                .flatten()
            {
                put(name, value);
            }
        }
        if let Some(parent) = record.get("parent_id") {
            put("parent_id", parent);
        }
        flat
    };
    // The object's own parent is kept as its own, not among what it has.
    let mut has_record = record.clone();
    has_record.remove("parent_id");
    entity.has = flat(&has_record);
    if let Some(doc) = record.get("doc").and_then(Json::as_object) {
        entity.said = flat(doc);
    }
    entity
}

fn said_of(value: &Json) -> Option<Said> {
    Some(match value {
        Json::Null => Said::None,
        Json::Bool(flag) => Said::Bool(*flag),
        Json::Number(_) => Said::Number(number(Some(value))?),
        Json::String(text) => Said::Text(text.clone()),
        Json::Array(_) | Json::Object(_) => return None,
    })
}

/// A key of a track as `[seconds, {"t", "euler_deg", "q"}]`.
fn pose_key(key: &Json) -> Option<PoseKey> {
    let [t, pose] = key.as_array()?.as_slice() else {
        return None;
    };
    // A key whose pose is not an object is no key, as the sheet of before read it.
    let pose = pose.as_object()?;
    Some(PoseKey {
        t: number(Some(t))?,
        at: places::<3>(pose.get("t")).unwrap_or_default(),
        turn: places::<3>(pose.get("euler_deg")),
        q: places::<4>(pose.get("q")),
    })
}

/// A world as JSON, for a program that reads a document's world through the engine (`world`
/// of a sequence in `kerf check --view`): `fps`, `seconds`, `base_camera`, `auto_lights`,
/// `light_order`, `object_order` and `objects`, each only where the world says it.
pub fn world_json(world: &World) -> Json {
    let mut out = Map::new();
    if let Some(fps) = world.fps {
        out.insert("fps".into(), fps.into());
    }
    if let Some(seconds) = world.seconds {
        out.insert("seconds".into(), seconds.into());
    }
    if !world.base_camera.is_empty() {
        let keys: Vec<Json> = world
            .base_camera
            .iter()
            .map(|key| {
                serde_json::json!({
                    "t": key.t, "x": key.x, "y": key.y, "z": key.z,
                    "pan": key.pan, "tilt": key.tilt, "roll": key.roll, "fov": key.fov,
                })
            })
            .collect();
        out.insert("base_camera".into(), keys.into());
    }
    if !world.auto_lights.is_empty() {
        let lights: Vec<Json> = world
            .auto_lights
            .iter()
            .map(|light| {
                let mut said = Map::new();
                said.insert("id".into(), light.id.as_str().into());
                if let Some(light) = &light.said {
                    said.insert(
                        "said".into(),
                        serde_json::json!({
                            "kind": light.kind,
                            "pos": light.at,
                            "color": light.color,
                            "intensity": light.intensity,
                            "shadow": light.shadow,
                            "size": light.size,
                            "image": light.image,
                            "sh_coeffs": light.sh,
                        }),
                    );
                }
                Json::Object(said)
            })
            .collect();
        out.insert("auto_lights".into(), lights.into());
    }
    for (key, ids) in [
        ("light_order", &world.light_order),
        ("object_order", &world.object_order),
    ] {
        if !ids.is_empty() {
            let ids: Vec<&str> = ids.iter().map(Id::as_str).collect();
            out.insert(key.into(), ids.into());
        }
    }
    if !world.entities.is_empty() {
        let objects: Vec<Json> = world.entities.iter().map(entity_json).collect();
        out.insert("objects".into(), objects.into());
    }
    Json::Object(out)
}

fn entity_json(entity: &Entity) -> Json {
    let mut out = Map::new();
    out.insert("id".into(), entity.id.as_str().into());
    if let Some(retime) = entity.retime {
        out.insert("retime".into(), retime.to_vec().into());
    }
    if let Some(parent) = &entity.parent {
        out.insert(
            "parent".into(),
            parent
                .as_ref()
                .map_or(Json::Null, |parent| parent.as_str().into()),
        );
    }
    for (key, place) in [
        ("mid", entity.mid),
        ("min", entity.min),
        ("max", entity.max),
    ] {
        if let Some(place) = place {
            out.insert(key.into(), place.to_vec().into());
        }
    }
    if !entity.base.is_empty() {
        let keys: Vec<Json> = entity
            .base
            .iter()
            .map(|key| {
                let mut pose = Map::new();
                pose.insert("t".into(), key.t.into());
                pose.insert("at".into(), key.at.to_vec().into());
                if let Some(turn) = key.turn {
                    pose.insert("turn".into(), turn.to_vec().into());
                }
                if let Some(q) = key.q {
                    pose.insert("q".into(), q.to_vec().into());
                }
                Json::Object(pose)
            })
            .collect();
        out.insert("base".into(), keys.into());
    }
    for (key, values) in [("has", &entity.has), ("said", &entity.said)] {
        if !values.is_empty() {
            let values: Map<String, Json> = values
                .iter()
                .map(|(name, value)| {
                    let value = match value {
                        Said::None => Json::Null,
                        Said::Bool(flag) => (*flag).into(),
                        Said::Number(number) => (*number).into(),
                        Said::Text(text) => text.as_str().into(),
                    };
                    (name.clone(), value)
                })
                .collect();
            out.insert(key.into(), Json::Object(values));
        }
    }
    Json::Object(out)
}
