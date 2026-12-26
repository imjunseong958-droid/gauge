//! The forms a world was written in before a document said it itself, and how they are read
//! into the one it says now. Nothing writes them any more.
//!
//! An environment shell was a mesh clip named `bg_shell…`: a clip a document gives no role
//! reads as a shell where its id says so ([`role_unsaid`]). What a world kept beyond its clips
//! was in the `asset.extras.gauge` (`gauge.world.v2`) of a `.glb` that a disabled clip,
//! `world_meta`, named: [`lift_world_anchor`] reads it into the sequence's world and takes
//! the clip away.

use gauge_model::world::{
    AutoLight, Entity, EntityRole, FluidAdvectionDecl, FluidTurbulenceDecl, LensKey, LightSaid,
    MpmIntegratorDecl, MultirateClockStrata, PhysicsDomainSpec, PhysicsSystem, PoseKey, Said,
};
use gauge_model::{Clip, Content, Id, Param, Project, Value, World};
use serde_json::{json, Map, Value as Json};

/// The role a clip whose document writes none has: a mesh named as an environment shell was
/// before roles (`bg_shell…`) is one, and any other clip is a thing in front. A
/// clip an edit makes takes the same ([`EntityRole::unsaid`]).
pub fn role_unsaid(clip: &Clip) -> EntityRole {
    EntityRole::unsaid(clip.id.as_str(), &clip.content)
}

/// The id of the clip that named a world's anchor file: `world_meta`, or `world_meta_<n>`,
/// which an author took where a document had deleted that id.
const ANCHOR_CLIP: &str = "world_meta";

/// What the anchor's `asset.extras.gauge` names itself by.
pub const ANCHOR_SCHEMA: &str = "gauge.world.v2";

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
                    .and_then(|extras| extras.get("gauge"))
                    .and_then(Json::as_object)
                    .filter(|says| {
                        says.get("schema").and_then(Json::as_str) == Some(ANCHOR_SCHEMA)
                    });
                let empty_legacy = World {
                    frame: gauge_model::world::SpatialFrame::LegacyFrameHeightsYDown,
                    ..World::default()
                };
                sequence.world = says
                    .map(world_of_anchor)
                    .filter(|world| *world != World::default() && *world != empty_legacy);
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

/// A world as an anchor's `asset.extras.gauge` said it.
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
    let frame = says
        .get("frame")
        .and_then(Json::as_str)
        .and_then(gauge_model::world::SpatialFrame::from_id)
        .unwrap_or(gauge_model::world::SpatialFrame::LegacyFrameHeightsYDown);
    World {
        frame,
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

/// The field of view of a lens at rest (`gauge_geom::place::Camera::RESTING_FOV`).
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
/// of a sequence in `gauge check --view`): `frame`, `clock_strata`, `fps`, `seconds`,
/// `base_camera`, `auto_lights`, `light_order`, `object_order`, `objects`, `physics`, and
/// `output`, each where the world says it.
pub fn world_json(world: &World) -> Json {
    let mut out = Map::new();
    out.insert("frame".into(), world.frame.id().into());
    if let Some(strata) = world.clock_strata.as_deref() {
        out.insert("clock_strata".into(), clock_strata_json(strata));
    }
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
                json!({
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
                        json!({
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
    if let Some(physics) = world.physics.as_deref() {
        out.insert("physics".into(), physics_json(physics));
    }
    if let Some(output) = world.output.as_deref() {
        out.insert("output".into(), output_json(output));
    }
    Json::Object(out)
}

fn clock_strata_json(strata: &MultirateClockStrata) -> Json {
    let mut out = Map::new();
    out.insert("optical_hz".into(), strata.optical_hz.into());
    out.insert("macro_hz".into(), strata.macro_hz.into());
    out.insert("acoustic_hz".into(), strata.acoustic_hz.into());
    if let Some(micro) = strata.micro_hz {
        out.insert("micro_hz".into(), micro.into());
    }
    Json::Object(out)
}

fn physics_json(phys: &PhysicsSystem) -> Json {
    let mut out = Map::new();
    out.insert("gravity".into(), json!(phys.gravity));
    out.insert(
        "ground_y".into(),
        phys.ground_y.map_or(Json::Null, Json::from),
    );
    out.insert("substeps".into(), phys.substeps.into());

    let domains: Vec<Json> = phys.domains.iter().map(physics_domain_json).collect();
    out.insert("domains".into(), Json::Array(domains));

    let ports: Vec<Json> = phys
        .ports
        .iter()
        .map(|p| {
            let mut m = Map::new();
            m.insert("id".into(), p.id.as_str().into());
            m.insert("a".into(), p.endpoint_a.as_str().into());
            m.insert("b".into(), p.endpoint_b.as_str().into());
            m.insert("kind".into(), p.kind.id().into());
            m.insert("z0".into(), p.z0_impedance.into());
            if let Some(sub) = p.multirate_substeps {
                m.insert("substeps".into(), sub.into());
            }
            Json::Object(m)
        })
        .collect();
    out.insert("ports".into(), Json::Array(ports));

    let sensors: Vec<Json> = phys
        .sensors
        .iter()
        .map(|s| {
            let mut m = Map::new();
            m.insert("id".into(), s.id.as_str().into());
            m.insert("kind".into(), s.kind.id().into());
            m.insert("pos".into(), json!(s.pose.trans));
            m.insert(
                "q_wxyz".into(),
                json!([s.pose.rot.w, s.pose.rot.x, s.pose.rot.y, s.pose.rot.z]),
            );
            if let Some(mount) = &s.mount_domain {
                m.insert("mount".into(), mount.as_str().into());
            }
            if let (Some(w), Some(h)) = (s.width, s.height) {
                m.insert("width".into(), w.into());
                m.insert("height".into(), h.into());
            }
            if let Some(fov) = s.fov_y_deg {
                m.insert("fov".into(), fov.into());
            }
            if let Some(t) = &s.toric {
                let mut tm = Map::new();
                if !t.look_at.is_empty() {
                    tm.insert("look_at".into(), t.look_at.as_str().into());
                }
                if let Some(f) = &t.framing {
                    tm.insert("framing".into(), f.as_str().into());
                }
                if let Some(h) = t.headroom {
                    tm.insert("headroom".into(), h.into());
                }
                if let Some(x) = t.frame_x {
                    tm.insert("frame_x".into(), x.into());
                }
                if let Some(a) = &t.avoid {
                    tm.insert("avoid".into(), a.as_str().into());
                }
                m.insert("toric".into(), Json::Object(tm));
            }
            Json::Object(m)
        })
        .collect();
    out.insert("sensors".into(), Json::Array(sensors));

    let emitters: Vec<Json> = phys
        .emitters
        .iter()
        .map(|e| {
            let mut m = Map::new();
            m.insert("id".into(), e.id.as_str().into());
            m.insert("kind".into(), e.kind.id().into());
            m.insert("pos".into(), json!(e.position));
            m.insert("vel".into(), json!(e.velocity));
            m.insert("intensity".into(), e.intensity.into());
            if let Some(r) = e.radius {
                m.insert("radius".into(), r.into());
            }
            if let Some(f) = e.freq_hz {
                m.insert("freq".into(), f.into());
            }
            Json::Object(m)
        })
        .collect();
    out.insert("emitters".into(), Json::Array(emitters));

    let lights: Vec<Json> = phys
        .lights
        .iter()
        .map(|l| {
            let mut m = Map::new();
            m.insert("id".into(), l.id.as_str().into());
            m.insert("kind".into(), l.kind.id().into());
            m.insert("pos".into(), json!(l.pose.trans));
            m.insert(
                "q_wxyz".into(),
                json!([l.pose.rot.w, l.pose.rot.x, l.pose.rot.y, l.pose.rot.z]),
            );
            m.insert("color_rgb".into(), json!(l.color_rgb));
            m.insert("intensity".into(), l.intensity.into());
            if let Some(r) = l.radius_m {
                m.insert("radius_m".into(), r.into());
            }
            if let Some(deg) = l.spot_cone_deg {
                m.insert("spot_cone_deg".into(), deg.into());
            }
            m.insert("shadow".into(), l.shadow.into());
            if let Some(ss) = l.shadow_strength {
                m.insert("shadow_strength".into(), ss.into());
            }
            if let Some(env_path) = &l.environment_path {
                m.insert("environment_path".into(), env_path.as_str().into());
            }
            if let Some(sh) = &l.sh_coeffs {
                m.insert("sh_coeffs".into(), json!(sh.as_slice()));
            }
            Json::Object(m)
        })
        .collect();
    if !lights.is_empty() {
        out.insert("lights".into(), Json::Array(lights));
    }

    let media_sources: Vec<Json> = phys
        .media_sources
        .iter()
        .map(|ms| {
            let mut m = Map::new();
            m.insert("id".into(), ms.id.as_str().into());
            m.insert("kind".into(), ms.kind.id().into());
            m.insert("media_path".into(), ms.media_path.as_str().into());
            m.insert("pos".into(), json!(ms.pose.trans));
            m.insert(
                "q_wxyz".into(),
                json!([ms.pose.rot.w, ms.pose.rot.x, ms.pose.rot.y, ms.pose.rot.z]),
            );
            m.insert("size_m".into(), json!(ms.size_m));
            m.insert("start_flicks".into(), ms.start_flicks.into());
            if ms.source_in_flicks != 0 {
                m.insert("source_in_flicks".into(), ms.source_in_flicks.into());
            }
            if let Some(dur) = ms.duration_flicks {
                m.insert("duration_flicks".into(), dur.into());
            }
            m.insert("rate_scale".into(), ms.rate_scale.into());
            m.insert("gain_db".into(), ms.gain_db.into());
            if ms.loop_media {
                m.insert("loop_media".into(), true.into());
            }
            if !ms.enabled {
                m.insert("enabled".into(), false.into());
            }
            Json::Object(m)
        })
        .collect();
    if !media_sources.is_empty() {
        out.insert("media_sources".into(), Json::Array(media_sources));
    }

    let annotations: Vec<Json> = phys
        .annotations
        .iter()
        .map(|a| {
            let mut m = Map::new();
            m.insert("id".into(), a.id.as_str().into());
            m.insert("domain".into(), a.domain.as_str().into());
            m.insert("port".into(), a.port.as_str().into());
            m.insert("t_flicks".into(), a.t_flicks.into());
            if let Some(dur) = a.duration_flicks {
                m.insert("duration_flicks".into(), dur.into());
            }
            m.insert("interpolation".into(), a.interpolation.id().into());
            m.insert("origin".into(), a.origin.id().into());
            m.insert(
                "value".into(),
                serde_json::from_str(&a.value.to_json()).unwrap_or_else(|_| json!({})),
            );
            if !a.tags.is_empty() {
                let tags: Map<String, Json> = a
                    .tags
                    .iter()
                    .map(|(k, v)| (k.clone(), Json::String(v.clone())))
                    .collect();
                m.insert("tags".into(), Json::Object(tags));
            }
            Json::Object(m)
        })
        .collect();
    out.insert("annotations".into(), Json::Array(annotations));

    Json::Object(out)
}

fn output_json(output: &gauge_model::OutputGraph) -> Json {
    let op_json = |op: &gauge_model::OutputKernelOp| -> Json {
        let mut m = Map::new();
        m.insert("id".into(), op.id.as_str().into());
        m.insert("kind".into(), op.kind.as_str().into());
        if let Some(sub) = &op.op {
            m.insert("op".into(), sub.as_str().into());
        }
        if let Some(code) = &op.code {
            m.insert("code".into(), code.as_str().into());
        }
        if let Some(aux) = &op.aux {
            m.insert("aux".into(), aux.as_str().into());
        }
        m.insert("enabled".into(), op.enabled.into());
        if (op.opacity - 1.0).abs() > 0.0 {
            m.insert("opacity".into(), op.opacity.into());
        }
        if (op.mix - 1.0).abs() > 0.0 {
            m.insert("mix".into(), op.mix.into());
        }
        if let Some(blend) = &op.blend {
            m.insert("blend".into(), blend.as_str().into());
        }
        if let Some(start) = op.start_flicks {
            m.insert("start_flicks".into(), start.into());
        }
        if let Some(dur) = op.duration_flicks {
            m.insert("duration_flicks".into(), dur.into());
        }
        if let Some(a) = &op.asset_path {
            m.insert("asset_path".into(), a.as_str().into());
        }
        if !op.params.is_empty() {
            m.insert("params".into(), json!(op.params));
        }
        Json::Object(m)
    };
    let cuts: Vec<Json> = output
        .cuts
        .iter()
        .map(|c| {
            let mut m = Map::new();
            m.insert("id".into(), c.id.as_str().into());
            m.insert("observer_id".into(), c.observer_id.as_str().into());
            if c.layer != 0 {
                m.insert("layer".into(), c.layer.into());
            }
            m.insert("out_start_flicks".into(), c.out_start_flicks.into());
            m.insert("duration_flicks".into(), c.duration_flicks.into());
            m.insert("world_start_flicks".into(), c.world_start_flicks.into());
            m.insert("time_scale".into(), c.time_scale.into());
            if let Some(aobs) = &c.audio_observer_id {
                m.insert("audio_observer_id".into(), aobs.as_str().into());
            }
            if c.audio_offset_flicks != 0 {
                m.insert("audio_offset_flicks".into(), c.audio_offset_flicks.into());
            }
            if let Some(tr) = &c.transition {
                m.insert("transition".into(), tr.as_str().into());
            }
            if c.transition_flicks != 0 {
                m.insert("transition_flicks".into(), c.transition_flicks.into());
            }
            if let Some(code) = &c.transition_code {
                m.insert("transition_code".into(), code.as_str().into());
            }
            if let Some(cf) = &c.audio_crossfade {
                m.insert("audio_crossfade".into(), cf.as_str().into());
            }
            if !c.optical_ops.is_empty() {
                m.insert(
                    "optical_ops".into(),
                    Json::Array(c.optical_ops.iter().map(op_json).collect()),
                );
            }
            if !c.audio_ops.is_empty() {
                m.insert(
                    "audio_ops".into(),
                    Json::Array(c.audio_ops.iter().map(op_json).collect()),
                );
            }
            if c.rect_norm != [0.0, 0.0, 1.0, 1.0] {
                m.insert("rect_norm".into(), json!(c.rect_norm));
            }
            if let Some(blend) = &c.blend {
                m.insert("blend".into(), blend.as_str().into());
            }
            if (c.opacity - 1.0).abs() > 0.0 {
                m.insert("opacity".into(), c.opacity.into());
            }
            Json::Object(m)
        })
        .collect();
    let optical_ops: Vec<Json> = output.optical_ops.iter().map(op_json).collect();
    let audio_ops: Vec<Json> = output.audio_ops.iter().map(op_json).collect();
    let overlays: Vec<Json> = output
        .overlays
        .iter()
        .map(|ov| {
            let mut m = Map::new();
            m.insert("id".into(), ov.id.as_str().into());
            m.insert("kind".into(), ov.kind.id().into());
            m.insert("stage".into(), ov.stage.id().into());
            if ov.z_order != 0 {
                m.insert("z_order".into(), ov.z_order.into());
            }
            m.insert("start_flicks".into(), ov.start_flicks.into());
            m.insert("duration_flicks".into(), ov.duration_flicks.into());
            m.insert("rect_norm".into(), json!(ov.rect_norm));
            m.insert("opacity".into(), ov.opacity.into());
            if let Some(blend) = &ov.blend {
                m.insert("blend".into(), blend.as_str().into());
            }
            if !ov.enabled {
                m.insert("enabled".into(), false.into());
            }
            if let Some(t) = &ov.text {
                m.insert("text".into(), t.as_str().into());
            }
            if let Some(a) = &ov.asset_path {
                m.insert("asset_path".into(), a.as_str().into());
            }
            if !ov.style.is_empty() {
                m.insert("style".into(), json!(ov.style));
            }
            if !ov.effects.is_empty() {
                m.insert(
                    "effects".into(),
                    Json::Array(ov.effects.iter().map(op_json).collect()),
                );
            }
            Json::Object(m)
        })
        .collect();
    json!({
        "cuts": cuts,
        "optical_ops": optical_ops,
        "audio_ops": audio_ops,
        "overlays": overlays,
    })
}

fn physics_domain_json(domain: &PhysicsDomainSpec) -> Json {
    let mut m = Map::new();
    match domain {
        PhysicsDomainSpec::RigidBody {
            id,
            pose,
            linear_vel,
            angular_vel,
            mass,
            restitution,
            friction,
            collider,
            color,
            is_static,
        } => {
            m.insert("kind".into(), "body".into());
            m.insert("id".into(), id.as_str().into());
            m.insert("pos".into(), json!(pose.trans));
            m.insert(
                "q_wxyz".into(),
                json!([pose.rot.w, pose.rot.x, pose.rot.y, pose.rot.z]),
            );
            m.insert("vel".into(), json!(linear_vel));
            m.insert("omega".into(), json!(angular_vel));
            m.insert("mass".into(), (*mass).into());
            m.insert("restitution".into(), (*restitution).into());
            m.insert("friction".into(), (*friction).into());
            m.insert("shape".into(), collider.format_spec().into());
            m.insert("color".into(), json!(color));
            m.insert("is_static".into(), (*is_static).into());
        }
        PhysicsDomainSpec::Fracture {
            id,
            graph,
            density,
            glue_strength,
            restitution,
            friction,
        } => {
            m.insert("kind".into(), "fracture".into());
            m.insert("id".into(), id.as_str().into());
            m.insert("density".into(), (*density).into());
            m.insert("glue".into(), (*glue_strength).into());
            m.insert("restitution".into(), (*restitution).into());
            m.insert("friction".into(), (*friction).into());
            m.insert(
                "graph".into(),
                serde_json::to_value(graph).unwrap_or_else(|_| json!({})),
            );
        }
        PhysicsDomainSpec::Cloth {
            id,
            graph,
            stretch_stiffness,
            bending_stiffness,
            damping,
            use_ipc,
            pinned_vertices,
            area_density,
            contact_margin,
            self_collision,
        } => {
            m.insert("kind".into(), "cloth".into());
            m.insert("id".into(), id.as_str().into());
            m.insert("stretch".into(), (*stretch_stiffness).into());
            m.insert("bend".into(), (*bending_stiffness).into());
            m.insert("damping".into(), (*damping).into());
            m.insert("ipc".into(), (*use_ipc).into());
            m.insert("pins".into(), json!(pinned_vertices));
            if let Some(rho) = area_density {
                m.insert("area_density".into(), (*rho).into());
            }
            if let Some(margin) = contact_margin {
                m.insert("contact_margin".into(), (*margin).into());
            }
            if *self_collision {
                m.insert("self_collision".into(), true.into());
            }
            m.insert(
                "graph".into(),
                serde_json::to_value(graph).unwrap_or_else(|_| json!({})),
            );
        }
        PhysicsDomainSpec::TetFem {
            id,
            graph,
            youngs_modulus,
            poisson_ratio,
            density,
            damping,
            pinned_vertices,
        } => {
            m.insert("kind".into(), "tet_fem".into());
            m.insert("id".into(), id.as_str().into());
            m.insert("youngs".into(), (*youngs_modulus).into());
            m.insert("poisson".into(), (*poisson_ratio).into());
            m.insert("density".into(), (*density).into());
            if let Some(d) = damping {
                m.insert("damping".into(), (*d).into());
            }
            if !pinned_vertices.is_empty() {
                m.insert("pins".into(), json!(pinned_vertices));
            }
            m.insert(
                "graph".into(),
                serde_json::to_value(graph).unwrap_or_else(|_| json!({})),
            );
        }
        PhysicsDomainSpec::Mpm {
            id,
            graph,
            material,
            dims,
            voxel_size,
            origin,
            density,
            field_wrangle,
            particle_spacing,
            initial_velocity,
            integrator,
            flip_ratio,
            boundary_friction,
            cfl,
        } => {
            m.insert("kind".into(), "mpm".into());
            m.insert("id".into(), id.as_str().into());
            m.insert("material".into(), material.format_spec().into());
            m.insert("dims".into(), json!(dims));
            m.insert("voxel".into(), (*voxel_size).into());
            m.insert("origin".into(), json!(origin));
            m.insert("density".into(), (*density).into());
            if let Some(sp) = particle_spacing {
                m.insert("particle_spacing".into(), (*sp).into());
            }
            if *initial_velocity != [0.0; 3] {
                m.insert("initial_velocity".into(), json!(initial_velocity));
            }
            if *integrator != MpmIntegratorDecl::ExplicitApic {
                m.insert("integrator".into(), integrator.format_spec().into());
            }
            if *flip_ratio != 0.0 {
                m.insert("flip_ratio".into(), (*flip_ratio).into());
            }
            if let Some(mu) = boundary_friction {
                m.insert("boundary_friction".into(), (*mu).into());
            }
            if let Some(c) = cfl {
                m.insert("cfl".into(), (*c).into());
            }
            if let Some(fw) = field_wrangle {
                m.insert("wrangle".into(), fw.as_str().into());
            }
            m.insert(
                "graph".into(),
                serde_json::to_value(graph).unwrap_or_else(|_| json!({})),
            );
        }
        PhysicsDomainSpec::Fluid {
            id,
            dims,
            voxel_size,
            origin,
            buoyancy_beta,
            vorticity_confinement,
            field_wrangle,
            advection,
            turbulence,
            open_top,
            use_mgpcg,
            density_dissipation,
            temperature_cooling,
            multiphase,
        } => {
            m.insert("kind".into(), "fluid".into());
            m.insert("id".into(), id.as_str().into());
            m.insert("dims".into(), json!(dims));
            m.insert("voxel".into(), (*voxel_size).into());
            m.insert("origin".into(), json!(origin));
            m.insert("buoyancy".into(), (*buoyancy_beta).into());
            m.insert("vorticity".into(), (*vorticity_confinement).into());
            if *advection != FluidAdvectionDecl::MacCormack {
                m.insert("advection".into(), advection.format_spec().into());
            }
            if *turbulence != FluidTurbulenceDecl::LegacyVorticity {
                m.insert("turbulence".into(), turbulence.format_spec().into());
            }
            if !*open_top {
                m.insert("open_top".into(), false.into());
            }
            if !*use_mgpcg {
                m.insert("use_mgpcg".into(), false.into());
            }
            if let Some(d) = density_dissipation {
                m.insert("density_dissipation".into(), (*d).into());
            }
            if let Some(c) = temperature_cooling {
                m.insert("temperature_cooling".into(), (*c).into());
            }
            if let Some(mp) = multiphase {
                m.insert("multiphase".into(), mp.format_spec().into());
            }
            if let Some(fw) = field_wrangle {
                m.insert("wrangle".into(), fw.as_str().into());
            }
        }
        PhysicsDomainSpec::Articulation {
            id,
            urdf_xml,
            base_pose,
            initial_q,
            use_hydroelastic,
            enable_self_collision,
            hydroelastic_modulus,
        } => {
            m.insert("kind".into(), "articulation".into());
            m.insert("id".into(), id.as_str().into());
            m.insert("pos".into(), json!(base_pose.trans));
            m.insert(
                "q_wxyz".into(),
                json!([
                    base_pose.rot.w,
                    base_pose.rot.x,
                    base_pose.rot.y,
                    base_pose.rot.z
                ]),
            );
            m.insert("q0".into(), json!(initial_q));
            if *use_hydroelastic {
                m.insert("use_hydroelastic".into(), true.into());
            }
            if *enable_self_collision {
                m.insert("enable_self_collision".into(), true.into());
            }
            if let Some(e) = hydroelastic_modulus {
                m.insert("hydroelastic_modulus".into(), (*e).into());
            }
            if let Some(xml) = urdf_xml {
                m.insert("urdf".into(), xml.as_str().into());
            }
        }
        PhysicsDomainSpec::CosseratRod {
            id,
            points,
            radius,
            density,
            stretch_compliance,
            bend_compliance,
            twist_compliance,
            pinned_nodes,
        } => {
            m.insert("kind".into(), "rod".into());
            m.insert("id".into(), id.as_str().into());
            m.insert("points".into(), json!(points));
            m.insert("radius".into(), (*radius).into());
            m.insert("density".into(), (*density).into());
            m.insert("stretch".into(), (*stretch_compliance).into());
            m.insert("bend".into(), (*bend_compliance).into());
            m.insert("twist".into(), (*twist_compliance).into());
            if !pinned_nodes.is_empty() {
                m.insert("pins".into(), json!(pinned_nodes));
            }
        }
        PhysicsDomainSpec::AcousticCavity {
            id,
            dims,
            voxel_size,
            origin,
            speed_of_sound,
            air_density,
            absorption,
            material,
        } => {
            m.insert("kind".into(), "cavity".into());
            m.insert("id".into(), id.as_str().into());
            m.insert("dims".into(), json!(dims));
            m.insert("voxel".into(), (*voxel_size).into());
            m.insert("origin".into(), json!(origin));
            m.insert("c".into(), (*speed_of_sound).into());
            m.insert("rho".into(), (*air_density).into());
            if let Some(a) = absorption {
                m.insert("absorption".into(), (*a).into());
            }
            if let Some(mat) = material {
                m.insert("material".into(), mat.as_str().into());
            }
        }
        PhysicsDomainSpec::ChipCochainField {
            id,
            axiom_mask,
            dims,
            voxel_size,
            origin,
        } => {
            m.insert("kind".into(), "chip".into());
            m.insert("id".into(), id.as_str().into());
            m.insert("mask".into(), (*axiom_mask).into());
            m.insert("dims".into(), json!(dims));
            m.insert("voxel".into(), (*voxel_size).into());
            m.insert("origin".into(), json!(origin));
        }
        PhysicsDomainSpec::AcousticBody {
            id,
            pose,
            graph_json,
            material,
        } => {
            m.insert("kind".into(), "acoustic_body".into());
            m.insert("id".into(), id.as_str().into());
            m.insert("pos".into(), json!(pose.trans));
            m.insert(
                "q_wxyz".into(),
                json!([pose.rot.w, pose.rot.x, pose.rot.y, pose.rot.z]),
            );
            m.insert("material".into(), material.as_str().into());
            m.insert(
                "graph".into(),
                serde_json::from_str::<Json>(graph_json)
                    .unwrap_or_else(|_| Json::String(graph_json.clone())),
            );
        }
        PhysicsDomainSpec::AnalogCircuit {
            id,
            pose,
            graph_json,
        } => {
            m.insert("kind".into(), "circuit".into());
            m.insert("id".into(), id.as_str().into());
            m.insert("pos".into(), json!(pose.trans));
            m.insert(
                "q_wxyz".into(),
                json!([pose.rot.w, pose.rot.x, pose.rot.y, pose.rot.z]),
            );
            m.insert(
                "graph".into(),
                serde_json::from_str::<Json>(graph_json)
                    .unwrap_or_else(|_| Json::String(graph_json.clone())),
            );
        }
        PhysicsDomainSpec::VisualMesh {
            id,
            asset_path,
            geo_graph,
            pose,
            scale,
            is_environment_shell,
            material_override,
            props,
        } => {
            m.insert("kind".into(), "visual_mesh".into());
            m.insert("id".into(), id.as_str().into());
            m.insert("pos".into(), json!(pose.trans));
            m.insert(
                "q_wxyz".into(),
                json!([pose.rot.w, pose.rot.x, pose.rot.y, pose.rot.z]),
            );
            m.insert("scale".into(), json!(scale));
            m.insert(
                "is_environment_shell".into(),
                (*is_environment_shell).into(),
            );
            if let Some(asset) = asset_path {
                m.insert("asset_path".into(), asset.as_str().into());
            }
            if let Some(mat) = material_override {
                m.insert("material_override".into(), mat.as_str().into());
            }
            if let Some(g) = geo_graph {
                m.insert(
                    "graph".into(),
                    serde_json::to_value(g).unwrap_or_else(|_| json!({})),
                );
            }
            if let Some(p) = props.as_deref() {
                if let Some(parent) = &p.parent {
                    m.insert("parent".into(), parent.as_str().into());
                }
                if let Some(h) = p.fit_height {
                    m.insert("fit_height".into(), json!(h));
                }
                if let Some(u) = p.unlit {
                    m.insert("unlit".into(), u.into());
                }
                if let Some(rgb) = p.color_rgb {
                    m.insert("color_rgb".into(), json!(rgb));
                }
                if let Some(r) = p.roughness {
                    m.insert("roughness".into(), json!(r));
                }
                if let Some(met) = p.metallic {
                    m.insert("metallic".into(), json!(met));
                }
                if let Some(em) = p.emissive {
                    m.insert("emissive".into(), json!(em));
                }
                if let Some(op) = p.opacity {
                    m.insert("opacity".into(), json!(op));
                }
                if let Some(role) = &p.role {
                    m.insert("role".into(), role.as_str().into());
                }
                if let Some(en) = p.enabled {
                    m.insert("enabled".into(), en.into());
                }
                if let Some(hd) = &p.handles {
                    m.insert("handles".into(), hd.as_str().into());
                }
                if let Some(sh) = &p.surface_shader {
                    m.insert("surface_shader".into(), sh.as_str().into());
                }
                if let Some(fl) = p.filmed {
                    m.insert("filmed".into(), fl.into());
                }
                if let Some(pr) = &p.prompt {
                    m.insert("prompt".into(), pr.as_str().into());
                }
            }
        }
        PhysicsDomainSpec::VisualText {
            id,
            text,
            pose,
            scale,
            parent,
            font,
            size_m,
            color_rgb,
            opacity,
            enabled,
        } => {
            m.insert("kind".into(), "visual_text".into());
            m.insert("id".into(), id.as_str().into());
            m.insert("text".into(), text.as_str().into());
            m.insert("pos".into(), json!(pose.trans));
            m.insert(
                "q_wxyz".into(),
                json!([pose.rot.w, pose.rot.x, pose.rot.y, pose.rot.z]),
            );
            m.insert("scale".into(), json!(scale));
            if let Some(p) = parent {
                m.insert("parent".into(), p.as_str().into());
            }
            if let Some(f) = font {
                m.insert("font".into(), f.as_str().into());
            }
            m.insert("size_m".into(), json!(size_m));
            m.insert("color_rgb".into(), json!(color_rgb));
            m.insert("opacity".into(), json!(opacity));
            m.insert("enabled".into(), (*enabled).into());
        }
    }
    Json::Object(m)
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

#[cfg(test)]
mod tests {
    use super::*;
    use gauge_model::world::physics::{GeoGraphSpec, Quat, Se3};
    use gauge_model::world::{
        AnnotationInterpolation, AnnotationOrigin, AnnotationValue, ColliderDecl,
        ControlAnnotation, DiracCouplingKind, DiracPortDecl, EmitterDecl, EmitterKind,
        MpmMaterialDecl, SensorDecl, SensorKind,
    };
    use std::collections::BTreeMap;

    #[test]
    fn world_json_emits_frame_clock_strata_and_full_wave1_physics() {
        let mut world = World::metric_y_up();
        world.clock_strata = Some(Box::new(MultirateClockStrata {
            optical_hz: 60,
            macro_hz: 240,
            acoustic_hz: 48_000,
            micro_hz: Some(960_000),
        }));
        world.fps = Some(60.0);
        world.seconds = Some(2.0);
        let box_graph = GeoGraphSpec {
            nodes: Vec::new(),
            output: "out".into(),
        };
        let mut ann_tags = BTreeMap::new();
        ann_tags.insert("phrase".into(), "A".into());
        world.physics = Some(Box::new(PhysicsSystem {
            gravity: [0.0, -9.81, 0.0],
            ground_y: Some(0.0),
            substeps: 6,
            domains: vec![
                PhysicsDomainSpec::RigidBody {
                    id: "hero".into(),
                    pose: Se3::new(Quat::IDENTITY, [0.0, 1.0, 0.0]),
                    linear_vel: [0.5, 0.0, 0.0],
                    angular_vel: [0.0, 1.2, 0.0],
                    mass: 2.0,
                    restitution: 0.3,
                    friction: 0.6,
                    collider: ColliderDecl::Capsule {
                        radius: 0.1,
                        length: 0.5,
                    },
                    color: [0.75, 0.35, 0.22],
                    is_static: false,
                },
                PhysicsDomainSpec::Cloth {
                    id: "cape".into(),
                    graph: box_graph.clone(),
                    stretch_stiffness: 12.0,
                    bending_stiffness: 0.2,
                    damping: 0.03,
                    use_ipc: true,
                    pinned_vertices: vec![0, 1],
                    area_density: Some(0.4),
                    contact_margin: Some(0.02),
                    self_collision: true,
                },
                PhysicsDomainSpec::TetFem {
                    id: "gel".into(),
                    graph: box_graph.clone(),
                    youngs_modulus: 6000.0,
                    poisson_ratio: 0.35,
                    density: 1100.0,
                    damping: Some(0.05),
                    pinned_vertices: vec![0],
                },
                PhysicsDomainSpec::Mpm {
                    id: "snow".into(),
                    graph: box_graph.clone(),
                    material: MpmMaterialDecl::NeoHookean {
                        youngs_modulus: 4000.0,
                        poisson_ratio: 0.25,
                    },
                    dims: [8, 8, 8],
                    voxel_size: 0.1,
                    origin: [-0.4, 0.0, -0.4],
                    density: 900.0,
                    field_wrangle: Some("v.y -= 1.0".into()),
                    particle_spacing: Some(0.05),
                    initial_velocity: [0.1, 0.0, 0.0],
                    integrator: MpmIntegratorDecl::ImplicitCg {
                        max_cg_iters: 24,
                        tol: 1e-5,
                    },
                    flip_ratio: 0.25,
                    boundary_friction: Some(0.4),
                    cfl: Some(0.35),
                },
                PhysicsDomainSpec::Fluid {
                    id: "smoke".into(),
                    dims: [12, 12, 12],
                    voxel_size: 0.1,
                    origin: [-0.6, 0.0, -0.6],
                    buoyancy_beta: 1.8,
                    vorticity_confinement: 0.35,
                    field_wrangle: Some("d *= 0.99".into()),
                    advection: FluidAdvectionDecl::CovectorFlowMap { reinit_interval: 6 },
                    turbulence: FluidTurbulenceDecl::WavePacketSgs {
                        strength: 0.2,
                        viscosity: 1e-4,
                        energy_budget_eta: 0.1,
                    },
                    open_top: false,
                    use_mgpcg: false,
                    density_dissipation: Some(0.01),
                    temperature_cooling: Some(0.02),
                    multiphase: Some(gauge_model::world::FluidMultiphaseDecl::default()),
                },
                PhysicsDomainSpec::Articulation {
                    id: "arm".into(),
                    urdf_xml: Some("<robot/>".into()),
                    base_pose: Se3::from_translation([0.0, 0.5, 0.0]),
                    initial_q: vec![0.25],
                    use_hydroelastic: true,
                    enable_self_collision: true,
                    hydroelastic_modulus: Some(1e5),
                },
                PhysicsDomainSpec::CosseratRod {
                    id: "wire".into(),
                    points: vec![[0.0, 1.0, 0.0], [0.2, 0.9, 0.0], [0.4, 1.0, 0.0]],
                    radius: 0.01,
                    density: 1200.0,
                    stretch_compliance: 1e-4,
                    bend_compliance: 1e-3,
                    twist_compliance: 1e-3,
                    pinned_nodes: vec![0, 2],
                },
                PhysicsDomainSpec::AcousticCavity {
                    id: "room".into(),
                    dims: [8, 8, 8],
                    voxel_size: 0.25,
                    origin: [-1.0, 0.0, -1.0],
                    speed_of_sound: 343.0,
                    air_density: 1.225,
                    absorption: Some(0.99),
                    material: Some("anechoic".into()),
                },
                PhysicsDomainSpec::ChipCochainField {
                    id: "die".into(),
                    axiom_mask: 0x46,
                    dims: [8, 8, 2],
                    voxel_size: 1e-4,
                    origin: [0.0; 3],
                },
                PhysicsDomainSpec::AcousticBody {
                    id: "cello".into(),
                    pose: Se3::from_translation([0.5, 0.8, 0.0]),
                    graph_json: "{\"num_nodes\":2}".into(),
                    material: "wood".into(),
                },
                PhysicsDomainSpec::AnalogCircuit {
                    id: "ladder".into(),
                    pose: Se3::from_translation([-0.5, 0.4, 0.0]),
                    graph_json: "{\"num_nodes\":3}".into(),
                },
            ],
            ports: vec![DiracPortDecl {
                id: "p0".into(),
                endpoint_a: "hero".into(),
                endpoint_b: "room".into(),
                kind: DiracCouplingKind::VibroAcoustic,
                z0_impedance: 415.0,
                multirate_substeps: Some(200),
            }],
            sensors: vec![SensorDecl {
                id: "cam0".into(),
                kind: SensorKind::Camera,
                pose: Se3::from_translation([0.0, 0.8, 2.0]),
                mount_domain: Some("arm".into()),
                width: Some(320),
                height: Some(180),
                fov_y_deg: Some(45.0),
                toric: None,
            }],
            emitters: vec![EmitterDecl {
                id: "hum".into(),
                kind: EmitterKind::AcousticSource,
                position: [0.2, 0.5, 0.0],
                velocity: [0.0; 3],
                intensity: 0.8,
                radius: Some(0.1),
                freq_hz: Some(220.0),
            }],
            lights: Vec::new(),
            media_sources: Vec::new(),
            annotations: vec![ControlAnnotation {
                id: "bow0".into(),
                domain: "cello".into(),
                port: "bow_contact".into(),
                t_flicks: 0,
                duration_flicks: Some(705_600_000),
                value: AnnotationValue::Curve(vec![
                    (0, vec![0.4, 0.8]),
                    (705_600_000, vec![0.2, 0.5]),
                ]),
                interpolation: AnnotationInterpolation::Pchip,
                origin: AnnotationOrigin::UserControl,
                tags: ann_tags,
            }],
        }));

        let v = world_json(&world);
        assert_eq!(v["frame"], "metric_y_up");
        assert_eq!(v["clock_strata"]["optical_hz"], 60);
        assert_eq!(v["clock_strata"]["micro_hz"], 960_000);
        assert_eq!(v["physics"]["substeps"], 6);
        assert_eq!(v["physics"]["ground_y"], 0.0);
        let domains = v["physics"]["domains"].as_array().expect("domains array");
        assert_eq!(domains.len(), 11);
        assert_eq!(domains[0]["kind"], "body");
        assert_eq!(domains[0]["shape"], "capsule:0.1,0.5");
        assert_eq!(domains[1]["area_density"], 0.4);
        assert_eq!(domains[1]["contact_margin"], 0.02);
        assert_eq!(domains[1]["self_collision"], true);
        assert_eq!(domains[2]["damping"], 0.05);
        assert_eq!(domains[2]["pins"], json!([0]));
        assert_eq!(domains[3]["particle_spacing"], 0.05);
        assert_eq!(domains[3]["integrator"], "implicit_cg:24,0.00001");
        assert_eq!(domains[3]["flip_ratio"], 0.25);
        assert_eq!(domains[3]["boundary_friction"], 0.4);
        assert_eq!(domains[3]["cfl"], 0.35);
        assert_eq!(domains[4]["advection"], "covector_flow_map:6");
        assert_eq!(domains[4]["open_top"], false);
        assert_eq!(domains[4]["use_mgpcg"], false);
        assert_eq!(domains[4]["density_dissipation"], 0.01);
        assert_eq!(domains[4]["temperature_cooling"], 0.02);
        assert_eq!(domains[5]["use_hydroelastic"], true);
        assert_eq!(domains[5]["enable_self_collision"], true);
        assert_eq!(domains[5]["hydroelastic_modulus"], 1e5);
        assert_eq!(domains[6]["pins"], json!([0, 2]));
        assert_eq!(domains[7]["kind"], "cavity");
        assert_eq!(domains[8]["mask"], 0x46);
        assert_eq!(domains[9]["kind"], "acoustic_body");
        assert_eq!(domains[9]["material"], "wood");
        assert_eq!(domains[9]["graph"]["num_nodes"], 2);
        assert_eq!(domains[10]["kind"], "circuit");
        assert_eq!(domains[10]["graph"]["num_nodes"], 3);
        assert_eq!(v["physics"]["ports"][0]["substeps"], 200);
        assert_eq!(v["physics"]["sensors"][0]["width"], 320);
        assert_eq!(v["physics"]["emitters"][0]["freq"], 220.0);
        assert_eq!(v["physics"]["annotations"][0]["id"], "bow0");
        assert_eq!(v["physics"]["annotations"][0]["interpolation"], "pchip");
        assert_eq!(v["physics"]["annotations"][0]["tags"]["phrase"], "A");
        assert_eq!(v["physics"]["annotations"][0]["value"]["kind"], "curve");

        // Canonical default world reports `metric_y_up` frame and omits optional blocks.
        let default_w = world_json(&World::default());
        assert_eq!(default_w["frame"], "metric_y_up");
        assert!(default_w.get("clock_strata").is_none());
        assert!(default_w.get("physics").is_none());
        assert!(default_w.get("output").is_none());
    }
}
