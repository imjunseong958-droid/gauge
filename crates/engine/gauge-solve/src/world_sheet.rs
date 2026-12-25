//! The Matrix Sheet of a 4D World (`gauge.world.sheet.v1`): where its camera, its lights and its
//! objects are at the world's first moment, in a few kilobytes an agent reads before it edits.
//! `gauge world sheet` prints it and an agent's `look` with `world` returns it, both from here.
//!
//! A world is the clips of the first sequence of its `project.gauge` and the `.glb` files they
//! name. The document's clips say what shows: the camera's keys, the lights, each object's
//! place, material and physics. The sequence's `world` ([`gauge_model::world`]) says what they
//! cannot: the camera's keys before its delta, each object's base track, and what else a world
//! keeps that no clip holds. A world saved before a document said that kept it in the `extras`
//! of an anchor `.glb` that a disabled clip `world_meta` names (`gauge.world.v2`): it is read as
//! the world it says ([`lift_world_anchors`]). Only the header and the JSON chunk of a `.glb`
//! are read: its geometry may be tens of megabytes, and none of it is in the sheet.
//!
//! The numbers are those `World.matrix_sheet()` of `sdk/python/gpy/world.py` gives for the same
//! world, rounded as Python rounds them. Places are in frame heights, x right, y down and z
//! away; a document's `x` is in frame widths, so a light's and an object's is multiplied by the
//! frame's aspect, and a camera's is not: its `x`, `y` and `z` are its lens's numbers as its clip
//! writes them, `x` in frame widths and `z` from where a camera rests, in front of the frame.
//! Its `eye` beside them is where those put it in the places a light and an object are said in,
//! so that a camera and an object at one point of the world say the same three numbers. An
//! object is where its showing parents carry it, as the compositor carries it: a parent that
//! does not show carries nothing, and a camera's `eye` is its own, before any parent moves it.

use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};

use gauge_geom::glb;
use gauge_geom::lie::{Quat, Se3};
use gauge_geom::place::{Camera, Lens};
use gauge_lang::legacy::{is_anchor_id, lift_world_anchor, AnchorFile, Lifted};
use gauge_model::world::{place_in_world, retimed, LightSaid, PoseKey};
use gauge_model::{Catalog, Clip, ClockMorphism, Content, Domain, Param, Project, Sequence, Time};
use serde::Deserialize;
use serde_json::{json, Map, Value};

use gauge_media::error::{EngineError, Result};

/// The schema a world's matrix sheet names itself by.
pub const SCHEMA: &str = "gauge.world.sheet.v1";
/// The document of a world's folder.
const DOCUMENT: &str = "project.gauge";
/// The manifest a world was saved as before its document held it, which is no longer read.
const MANIFEST_OF_BEFORE: &str = "world.json";

/// What to do with a folder whose world is still a manifest of before, for the error that
/// finds no world there. Nothing where the folder has none.
fn of_before(folder: &Path) -> &'static str {
    if folder.join(MANIFEST_OF_BEFORE).is_file() {
        ": the `world.json` there is a world saved before its document held it, which is no longer read; load and save it once with the Gauge it was made with"
    } else {
        ""
    }
}
/// The schema of the `asset.extras.gauge` of a world's anchor of before, which is still read.
pub const ANCHOR_SCHEMA: &str = gauge_lang::legacy::ANCHOR_SCHEMA;
/// What an object a Gauge of before `cli` contract 2 made from footage named its `.glb` by: such
/// a world is refused, as the Python SDK refuses it, not read as if it were authored.
const FOOTAGE_OBJECT_SCHEMA: &str = "gauge.world.object.v1";

/// A camera's numbers, as its clip names them.
const LENS: [&str; 7] = ["x", "y", "z", "pan", "tilt", "roll", "fov"];
/// The numbers that place an object.
const POSE: [&str; 6] = ["x", "y", "z", "rotate_x", "rotate_y", "rotation"];

/// How far an object may be from its base track, and how far turned from it (as the entries
/// of the turn's matrix differ from no turn's), and still be on it. The document writes five
/// decimals, a parent's among them, which puts an unedited object up to a few 1e-5 from the
/// track its file holds to six.
const SAME_PLACE: f64 = 1e-4;
const SAME_TURN: f64 = 1e-5;

type Vector = [f64; 3];
/// A camera key: its time in seconds, and its numbers in the order of [`LENS`].
type LensKey = (f64, [f64; 7]);
/// A track of poses, each with its time in seconds, in order.
type Track = Vec<(f64, Se3)>;

/// The sheet of the world `path` names: a world's folder or its `.gauge` document.
pub fn sheet_at(path: &Path) -> Result<Value> {
    let (folder, document) = if path.is_dir() {
        let document = path.join(DOCUMENT);
        (path, document.is_file().then_some(document))
    } else if path.is_file()
        && path
            .extension()
            .is_some_and(|extension| extension == "gauge")
    {
        let folder = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        (folder, Some(path.to_path_buf()))
    } else {
        // Only the manifest itself is one: a path that is not there says nothing of its folder.
        let named = path.is_file()
            && path
                .file_name()
                .is_some_and(|name| name == MANIFEST_OF_BEFORE);
        let beside = path
            .parent()
            .filter(|_| named)
            .map(|folder| {
                if folder.as_os_str().is_empty() {
                    Path::new(".")
                } else {
                    folder
                }
            })
            .map(of_before)
            .unwrap_or_default();
        return Err(EngineError::msg(format!(
            "no 4D world at {}: it is not a world's folder or a `.gauge` document{beside}",
            path.display()
        )));
    };
    let project = match &document {
        Some(document) => Some(gauge_render::still::load_project_document(document)?.0),
        None => None,
    };
    let sheet = match &project {
        Some(project) => sheet_of(project, folder)?,
        None => None,
    };
    sheet.ok_or_else(|| {
        EngineError::msg(format!(
            "no 4D world in {}: looked for a `{DOCUMENT}` with a camera, light, mesh or 3D title clip{}",
            folder.display(),
            of_before(folder)
        ))
    })
}

/// The sheet of the world in `folder`, whose document is `project`. None where the folder
/// holds no world: no camera, light, mesh or 3D title in the document's first sequence.
pub fn sheet_of(project: &Project, folder: &Path) -> Result<Option<Value>> {
    sheet_of_at(project, folder, None, Time::ZERO)
}

/// The sheet of the world in `folder` for `sequence` (or the first sequence when `None`),
/// evaluated at sequence time `at`.
pub fn sheet_of_at(
    project: &Project,
    folder: &Path,
    sequence: Option<&str>,
    at: Time,
) -> Result<Option<Value>> {
    let at = if at.is_negative() { Time::ZERO } else { at };
    let index = match sequence {
        Some(id) => project.sequences.iter().position(|s| s.id.as_str() == id),
        None => (!project.sequences.is_empty()).then_some(0),
    };
    let Some(index) = index
        .filter(|&index| clips_of(&project.sequences[index]).any(|(clip, _)| is_world_clip(clip)))
    else {
        return Ok(None);
    };
    // A world of before is read as the world its anchor says, its anchor clip no object of it.
    let mut lifted = None;
    let mut anchor_missing = false;
    if clips_of(&project.sequences[index]).any(|(clip, _)| is_anchor_id(clip.id.as_str())) {
        let mut project = project.clone();
        match lift_world_anchor(&mut project, index, &mut read_anchor(folder)) {
            Lifted::Unread { why, .. } => return Err(EngineError::msg(why)),
            Lifted::Missing { .. } => anchor_missing = true,
            Lifted::Lifted { .. } | Lifted::Nothing => {}
        }
        lifted = Some(project);
    }
    let project = lifted.as_ref().unwrap_or(project);
    let mut world = World::of(&project.sequences[index], folder);
    world.anchor_missing = anchor_missing;
    world.sheet(at).map(Some)
}

/// Lift each sequence's world of before, the anchor `.glb` its `world_meta` clip names from
/// `folder`, into the world the sequence says ([`gauge_lang::legacy::lift_world_anchor`]): what
/// each did, by sequence. A program that reads a world of before reads it so, and writes it as
/// the document says it.
pub fn lift_world_anchors(project: &mut Project, folder: &Path) -> Vec<Lifted> {
    (0..project.sequences.len())
        .map(|index| lift_world_anchor(project, index, &mut read_anchor(folder)))
        .collect()
}

/// What reads an anchor file a clip names from `folder`.
fn read_anchor(folder: &Path) -> impl FnMut(&str) -> AnchorFile + '_ {
    move |file| match read_glb_json(&folder.join(file)) {
        Ok(Some(gltf)) => AnchorFile::Read(gltf),
        Ok(None) => AnchorFile::Missing,
        Err(error) => AnchorFile::Unread(error.to_string()),
    }
}

/// Every clip of `sequence` in the document's order, with whether it shows: enabled, on an
/// enabled track.
fn clips_of(sequence: &Sequence) -> impl Iterator<Item = (&Clip, bool)> {
    sequence.tracks.iter().flat_map(|track| {
        track
            .clips
            .iter()
            .map(move |clip| (clip, track.enabled && clip.enabled))
    })
}

fn generator(clip: &Clip) -> Option<&str> {
    match &clip.content {
        Content::Generator { fx, .. } => Some(fx.as_str()),
        _ => None,
    }
}

/// Whether a clip is a thing of the world: a mesh, or a title in depth.
fn is_object(clip: &Clip) -> bool {
    match generator(clip) {
        Some("mesh") => true,
        Some("title") => clip.in_depth(),
        _ => false,
    }
}

fn is_world_clip(clip: &Clip) -> bool {
    matches!(generator(clip), Some("camera" | "light")) || is_object(clip)
}

/// What a clip sets for `name`: its generator's parameter, or its own property.
fn param<'a>(clip: &'a Clip, name: &str) -> Option<&'a Param> {
    match &clip.content {
        Content::Generator { params, .. } => params.get(name).or_else(|| clip.props.get(name)),
        _ => clip.props.get(name),
    }
}

/// What a clip says for `name` at its own time `time`, by the model's own keyframes, or the
/// catalog's default where it sets none.
fn said(clip: &Clip, name: &str, time: Time) -> Option<gauge_model::Value> {
    if let Some(param) = param(clip, name) {
        return Some(param.value_at(time));
    }
    let catalog = Catalog::builtin();
    generator(clip)
        .and_then(|fx| catalog.fx(fx))
        .and_then(|fx| fx.find(name))
        .or_else(|| catalog.prop(Domain::Video, name))
        .map(|def| def.default.clone())
}

fn number(clip: &Clip, name: &str, time: Time) -> f64 {
    said(clip, name, time)
        .and_then(|value| value.as_number())
        .filter(|number| number.is_finite())
        .unwrap_or(0.0)
}

fn words(clip: &Clip, name: &str, time: Time) -> String {
    match said(clip, name, time) {
        Some(gauge_model::Value::Text(words) | gauge_model::Value::Enum(words)) => words,
        Some(gauge_model::Value::Color(color)) => color.to_string(),
        Some(gauge_model::Value::Bool(flag)) => flag.to_string(),
        Some(gauge_model::Value::Number(number)) => number.to_string(),
        None => String::new(),
    }
}

/// The clip's own times at which any of `names` has a keyframe, in order.
fn key_times(clip: &Clip, names: &[&str]) -> Vec<Time> {
    let mut times: Vec<Time> = names
        .iter()
        .filter_map(|name| match param(clip, name) {
            Some(Param::Animated(keys)) => Some(keys),
            _ => None,
        })
        .flatten()
        .map(|key| key.at)
        .collect();
    times.sort_unstable();
    times.dedup();
    times
}

/// A sequence read as a world.
struct World<'a> {
    sequence: &'a Sequence,
    /// What the sequence says of its world beyond its clips.
    kept: Option<&'a gauge_model::World>,
    /// Its world is of before, and the anchor file its clip names is not there.
    anchor_missing: bool,
    /// Where the files its clips name are named from.
    folder: &'a Path,
    /// How many frame heights a frame width is.
    aspect: f64,
    /// Every clip by its id, with whether it shows.
    clips: HashMap<&'a str, (&'a Clip, bool)>,
}

impl<'a> World<'a> {
    fn of(sequence: &'a Sequence, folder: &'a Path) -> Self {
        Self {
            sequence,
            kept: sequence.world.as_ref(),
            anchor_missing: false,
            folder,
            aspect: f64::from(sequence.width) / f64::from(sequence.height.max(1)),
            clips: clips_of(sequence)
                .map(|(clip, shows)| (clip.id.as_str(), (clip, shows)))
                .collect(),
        }
    }

    fn sheet(&self, at: Time) -> Result<Value> {
        let mut objects = Vec::new();
        let mut lights = Vec::new();
        for (clip, shows) in clips_of(self.sequence) {
            if is_anchor_id(clip.id.as_str()) {
                // A world's anchor of before whose file is not there, which is no object.
                continue;
            }
            if is_object(clip) {
                objects.push(self.object(clip, shows, at)?);
            } else if generator(clip) == Some("light") && shows {
                // A light that does not show is not one of the world's, as `World.load` has it.
                lights.push((self.light(clip, at), self.light_in_full(clip, at)));
            }
        }
        let in_full: Vec<&Value> = lights.iter().map(|(_, in_full)| in_full).collect();
        let lights = if self.lit_it_itself(&in_full) {
            Vec::new()
        } else {
            lights.into_iter().map(|(light, _)| light).collect()
        };
        let mut sheet = Map::new();
        sheet.insert("schema".into(), json!(SCHEMA));
        sheet.insert(
            "size".into(),
            json!([self.sequence.width, self.sequence.height]),
        );
        sheet.insert("fps".into(), json!(rounded(self.sequence.rate.fps(), 3)));
        sheet.insert("duration_s".into(), json!(rounded(self.duration(), 3)));
        if at != Time::ZERO {
            sheet.insert("at_s".into(), json!(rounded(at.seconds(), 3)));
        }
        sheet.insert("camera".into(), self.camera(at));
        sheet.insert("objects".into(), Value::Array(objects));
        sheet.insert("lights".into(), Value::Array(lights));
        if self.anchor_missing {
            sheet.insert("anchor_missing".into(), json!(true));
        }
        Ok(Value::Object(sheet))
    }

    /// The file a mesh clip names, from the world's folder where it names it from there.
    fn file_of(&self, clip: &Clip) -> Option<PathBuf> {
        let Content::Generator { params, .. } = &clip.content else {
            return None;
        };
        match params.get("file") {
            Some(Param::Static(gauge_model::Value::Text(file))) if !file.trim().is_empty() => {
                Some(self.folder.join(file))
            }
            _ => None,
        }
    }

    /// How long the world is: what it keeps where a clip's length cannot say it, and
    /// otherwise its clips' length less the frame they are padded by to show their last moment.
    fn duration(&self) -> f64 {
        let told = self.kept.and_then(|kept| kept.seconds);
        if let Some(told) = told.filter(|told| told.is_finite() && *told > 0.0) {
            return told;
        }
        let rate = self.sequence.rate;
        let end = clips_of(self.sequence)
            .filter(|(clip, _)| is_world_clip(clip))
            .map(|(clip, _)| clip.end())
            .max()
            .unwrap_or(Time::ZERO);
        (rate.frames_round(end) - 1).max(1) as f64 / rate.fps()
    }

    /// The world's camera: the clip `cam`, or the first camera, or one at rest.
    fn camera(&self, at: Time) -> Value {
        let is_camera = |clip: &&Clip| generator(clip) == Some("camera");
        let clip = self
            .clips
            .get("cam")
            .map(|(clip, _)| *clip)
            .filter(is_camera)
            .or_else(|| {
                clips_of(self.sequence)
                    .map(|(clip, _)| clip)
                    .find(is_camera)
            });
        let lens_at = |clip: &Clip, time: Time| LENS.map(|name| number(clip, name, time));
        let resting = {
            let Lens {
                at,
                tilt,
                pan,
                roll,
                fov,
            } = Lens::RESTING;
            [at[0], at[1], at[2], pan, tilt, roll, fov]
        };
        let active_at_time = if at == Time::ZERO {
            None
        } else {
            self.sequence
                .tracks
                .iter()
                .rev()
                .filter(|t| t.enabled)
                .flat_map(|t| t.clips.iter().rev())
                .find(|c| {
                    c.enabled && generator(c) == Some("camera") && c.start <= at && at < c.end()
                })
        };
        let (keys, first, sampled, sampled_clip_id): (
            Vec<LensKey>,
            [f64; 7],
            [f64; 7],
            Option<&str>,
        ) = match clip {
            None => (vec![(0.0, resting)], resting, resting, None),
            Some(clip) => {
                let first = lens_at(clip, clip.time_at(Time::ZERO));
                let (sampled, active_id) = if at == Time::ZERO {
                    (first, None)
                } else if let Some(active) = active_at_time {
                    let differs = active.id != clip.id;
                    (
                        lens_at(active, active.time_at(at)),
                        differs.then_some(active.id.as_str()),
                    )
                } else {
                    (lens_at(clip, clip.time_at(at)), None)
                };
                let times = key_times(clip, &LENS);
                let keys = if times.is_empty() {
                    vec![(0.0, first)]
                } else {
                    times
                        .into_iter()
                        .map(|time| (clip.sequence_time(time).seconds(), lens_at(clip, time)))
                        .collect()
                };
                (keys, first, sampled, active_id)
            }
        };
        // A delta is applied where the world keeps the keys from before it and the document's
        // are no longer those.
        let delta_applied = self
            .kept
            .map(|kept| &kept.base_camera)
            .filter(|base| !base.is_empty())
            .is_some_and(|base| {
                let base: Vec<LensKey> = base.iter().map(|key| (key.t, key.lens())).collect();
                !same_keys(&base, &keys)
            });
        // The lens's numbers as the clip writes them, and beside them where they put its eye in
        // the world: the place the engine's own camera is drawn from, on a frame one high.
        let pose_obj = |[x, y, z, pan, tilt, roll, fov]: [f64; 7]| {
            let lens = Lens {
                at: [x, y, z],
                tilt,
                pan,
                roll,
                fov,
            };
            let eye = Camera::of(&lens, (self.aspect, 1.0), None).eye;
            json!({
                "x": rounded(x, 3),
                "y": rounded(y, 3),
                "z": rounded(z, 3),
                "pan": rounded(pan, 2),
                "tilt": rounded(tilt, 2),
                "roll": rounded(roll, 2),
                "fov": rounded(fov, 2),
                "eye": places(eye),
            })
        };
        let mut out = Map::new();
        out.insert("keys".into(), json!(keys.len()));
        out.insert("delta_applied".into(), json!(delta_applied));
        out.insert("t0".into(), pose_obj(first));
        if at != Time::ZERO {
            let mut at_pose = pose_obj(sampled);
            if let Some(id) = sampled_clip_id {
                at_pose["clip"] = json!(id);
            }
            out.insert("at".into(), at_pose);
        }
        Value::Object(out)
    }

    fn light(&self, clip: &Clip, at: Time) -> Value {
        let time = clip.time_at(at);
        let kind = words(clip, "kind", time);
        let pos = self.place(clip, time);
        let mut light = Map::new();
        light.insert("id".into(), json!(clip.id.as_str()));
        light.insert("pos".into(), places(pos));
        light.insert("color".into(), json!(words(clip, "color", time)));
        light.insert(
            "intensity".into(),
            json!(rounded(number(clip, "intensity", time), 3)),
        );
        light.insert(
            "shadow".into(),
            json!(rounded(number(clip, "shadow", time), 2)),
        );
        if kind == "sh" && is_sh9(&words(clip, "sh_coeffs", time)) {
            light.insert("sh_order".into(), json!(2));
        }
        light.insert("kind".into(), Value::String(kind));
        Value::Object(light)
    }

    /// Everything a light clip says, as a world keeps it of a light an author wrote on its own
    /// ([`said_in_full`]): what the sheet leaves out or rounds is here as it is.
    fn light_in_full(&self, clip: &Clip, at: Time) -> Value {
        let time = clip.time_at(at);
        let coeffs = words(clip, "sh_coeffs", time);
        let sh: Option<Vec<f64>> = is_sh9(&coeffs).then(|| {
            coeffs
                .split(|c: char| c == ',' || c.is_whitespace())
                .filter_map(|number| number.parse().ok())
                .collect()
        });
        let image = words(clip, "image", time);
        json!({
            "id": clip.id.as_str(),
            "kind": words(clip, "kind", time),
            "pos": self.place(clip, time),
            "color": words(clip, "color", time),
            "intensity": number(clip, "intensity", time),
            "shadow": number(clip, "shadow", time),
            "size": param(clip, "size").map(|_| number(clip, "size", time)),
            "image": (!image.is_empty()).then_some(image),
            "sh_coeffs": sh,
        })
    }

    /// Where a clip's `x`, `y` and `z` put it at its own time `time`, in the world's units.
    fn place(&self, clip: &Clip, time: Time) -> Vector {
        let [x, y, z] = ["x", "y", "z"].map(|name| number(clip, name, time));
        place_in_world([x, y, z], self.aspect)
    }

    /// Where a clip's own numbers put it at sequence time `at`: in the world, or in its
    /// parent where one carries it.
    fn own_pose(&self, clip: &Clip, at: Time) -> Se3 {
        let time = clip.time_at(at);
        let [rotate_x, rotate_y, rotation] =
            ["rotate_x", "rotate_y", "rotation"].map(|name| number(clip, name, time));
        Se3::new(
            Quat::from_euler_yxz_deg(rotate_x, rotate_y, rotation),
            self.place(clip, time),
        )
    }

    /// Where a clip is in the world at sequence time `at`, each parent that shows having
    /// carried it, as the compositor has them carry it: the first that does not show ends them.
    fn pose(&self, clip: &Clip, at: Time) -> Se3 {
        let mut pose = self.own_pose(clip, at);
        let mut parent = clip.parent.as_ref();
        // A ring of parents, which a checked document has none of, ends here.
        for _ in 0..self.clips.len() {
            let Some((carrier, true)) = parent.and_then(|id| self.clips.get(id.as_str())) else {
                break;
            };
            pose = self.own_pose(carrier, at).compose(&pose);
            parent = carrier.parent.as_ref();
        }
        pose
    }

    fn object(&self, clip: &Clip, shows: bool, at: Time) -> Result<Value> {
        let title = generator(clip) == Some("title");
        let missing = match self.file_of(clip).filter(|_| !title) {
            None => false,
            // A `.gltf` is all JSON, with no extras of Gauge's, which only writes `.glb`.
            Some(path) if has_extension(&path, "gltf") => !path.is_file(),
            Some(path) => match read_glb(&path)? {
                None => true,
                Some(gltf) if gltf.gauge(FOOTAGE_OBJECT_SCHEMA).is_some() => {
                    return Err(EngineError::msg(format!(
                        "`{}` is an object an earlier Gauge made from footage (`{}`, \
                         `{FOOTAGE_OBJECT_SCHEMA}`). Gauge now authors worlds and no longer reads \
                         those: author it again, or read this world with the Gauge that saved it",
                        clip.id,
                        path.file_name().unwrap_or_default().to_string_lossy()
                    )));
                }
                Some(_) => false,
            },
        };
        let record = self.kept.and_then(|kept| kept.entity(clip.id.as_str()));
        let time = clip.time_at(at);
        let pose = self.pose(clip, at);
        let (rotate_x, rotate_y, rotation) = pose.rot.to_euler_yxz_deg();
        let height = number(clip, if title { "size" } else { "height" }, time);
        let kind = if title { "title_3d" } else { "python_3d" };
        let unlit = title || words(clip, "unlit", time) == "true";

        let mut object = Map::new();
        object.insert("id".into(), json!(clip.id.as_str()));
        object.insert("kind".into(), json!(kind));
        object.insert("visible".into(), json!(shows));
        object.insert("origin".into(), places(pose.trans));
        object.insert(
            "rot_deg".into(),
            json!([
                rounded(rotate_x, 2),
                rounded(rotate_y, 2),
                rounded(rotation, 2)
            ]),
        );
        object.insert("height".into(), json!(rounded(height, 3)));
        object.insert(
            "material".into(),
            json!(if unlit {
                "unlit_footage"
            } else {
                "relightable_pbr"
            }),
        );
        object.insert("physics".into(), json!(words(clip, "physics", time)));
        // The track it is held to, as the world keeps it.
        let base: Track = record
            .map(|record| {
                record
                    .base
                    .iter()
                    .map(|key| (key.t, pose_of(key)))
                    .collect()
            })
            .unwrap_or_default();
        let clock = retimed(record.and_then(|record| record.retime));
        if let Some(delta) = self.edit(clip, &base, &clock) {
            object.insert("se3_delta".into(), places(delta));
        }
        // A parent that does not show is not named by the clip, which is then where it is in
        // the world; the world keeps its name.
        let parent = clip.parent.as_ref().map(|id| id.as_str()).or_else(|| {
            record
                .and_then(|record| record.parent.as_ref())
                .and_then(|parent| parent.as_ref())
                .map(|parent| parent.as_str())
        });
        if let Some(parent) = parent {
            object.insert("parent".into(), json!(parent));
        }
        if missing {
            object.insert("missing".into(), json!(true));
        }
        Ok(Value::Object(object))
    }

    /// Whether `lights`, the document's, are the ones an author wrote on its own for a world
    /// that has an object to light and no light: those are not the world's. The world names
    /// them and says each in full as it was written, so a light the document has changed since
    /// is the world's again, as `World.load` has it.
    fn lit_it_itself(&self, lights: &[&Value]) -> bool {
        let Some(wrote) = self
            .kept
            .map(|kept| &kept.auto_lights)
            .filter(|wrote| !wrote.is_empty())
        else {
            return false;
        };
        lights.len() == wrote.len()
            && lights.iter().zip(wrote).all(|(light, wrote)| {
                light.get("id").and_then(Value::as_str) == Some(wrote.id.as_str())
                    && wrote.said.as_ref().is_none_or(|said| {
                        says_the_same(light, &said_in_full(wrote.id.as_str(), said), 5e-5)
                    })
            })
    }

    /// How far an object is from where its `base` track has it, at the first of its keys
    /// where it is not on it. None where it is on its track at each of them, or has no track.
    /// A track is read at the object's own time, which `clock` gives from the world's.
    fn edit(&self, clip: &Clip, base: &Track, clock: &ClockMorphism<'_>) -> Option<Vector> {
        let mut times = key_times(clip, &POSE);
        if times.is_empty() {
            times.push(clip.time_at(Time::ZERO));
        }
        times.into_iter().find_map(|time| {
            let at = clip.sequence_time(time);
            let on_track = track_at(base, clock.apply_seconds(at.seconds()))?;
            let pose = self.pose(clip, at);
            // About the object's own middle, as an edit turns it: the turn, and the move apart.
            let turned = pose.rot * on_track.rot.inverse();
            let moved = minus(pose.trans, on_track.trans);
            (!is_nothing(turned, moved, SAME_PLACE, SAME_TURN)).then_some(moved)
        })
    }
}

/// A light an author wrote, as [`World::light_in_full`] says a light clip.
fn said_in_full(id: &str, said: &LightSaid) -> Value {
    json!({
        "id": id,
        "kind": said.kind,
        "pos": said.at,
        "color": said.color,
        "intensity": said.intensity,
        "shadow": said.shadow,
        "size": said.size,
        "image": said.image,
        "sh_coeffs": said.sh,
    })
}

/// Whether a light as its clip says it now is the light the world says was written: numbers
/// to within `near`, which is what a document's text keeps of one (`World.load` compares the
/// same way), and the light probe's coefficients to the six places they are written with.
fn says_the_same(now: &Value, was: &Value, near: f64) -> bool {
    match (now, was) {
        (Value::Number(a), Value::Number(b)) => match (a.as_f64(), b.as_f64()) {
            (Some(a), Some(b)) => (a - b).abs() <= near,
            _ => false,
        },
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| says_the_same(a, b, near))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter().all(|(key, a)| {
                    let near = if key == "sh_coeffs" { 2e-6 } else { near };
                    b.get(key).is_some_and(|b| says_the_same(a, b, near))
                })
        }
        _ => now == was,
    }
}

/// Whether a turn and a move are none: the move within `place` each way, and the turn's
/// matrix within `turn` of no turn's, entry by entry.
fn is_nothing(turned: Quat, moved: Vector, place: f64, turn: f64) -> bool {
    let basis = turned.to_basis();
    moved.iter().all(|by| by.abs() <= place)
        && (0..3).all(|column| {
            (0..3).all(|row| {
                let none = if row == column { 1.0 } else { 0.0 };
                (basis[column][row] - none).abs() <= turn
            })
        })
}

fn minus(a: Vector, b: Vector) -> Vector {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn has_extension(path: &Path, extension: &str) -> bool {
    path.extension()
        .is_some_and(|has| has.eq_ignore_ascii_case(extension))
}

/// Whether a light's `sh_coeffs` is the 27 numbers of an order-2 probe.
fn is_sh9(text: &str) -> bool {
    let numbers: Vec<&str> = text
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|number| !number.is_empty())
        .collect();
    numbers.len() == 27
        && numbers
            .iter()
            .all(|number| number.parse::<f64>().is_ok_and(f64::is_finite))
}

/// A key of a track as a world keeps it: its move, and its turn as the quaternion `q`
/// (x, y, z, w) or else as `turn` in degrees.
fn pose_of(key: &PoseKey) -> Se3 {
    let rot = if let Some([x, y, z, w]) = key.q {
        Quat::new(w, x, y, z).normalized()
    } else if let Some([x, y, z]) = key.turn {
        Quat::from_euler_yxz_deg(x, y, z)
    } else {
        Quat::IDENTITY
    };
    Se3::new(rot, key.at)
}

/// Where a track is at `seconds`: held before its first key and after its last, and between
/// two along the shortest way from one to the other, as Python's `World` reads its tracks.
fn track_at(track: &Track, seconds: f64) -> Option<Se3> {
    let (first, last) = (track.first()?, track.last()?);
    if seconds <= first.0 {
        return Some(first.1);
    }
    if seconds >= last.0 {
        return Some(last.1);
    }
    let between = track
        .windows(2)
        .find(|pair| pair[0].0 <= seconds && seconds <= pair[1].0)
        .map(|pair| {
            let along = (seconds - pair[0].0) / (pair[1].0 - pair[0].0).max(1e-9);
            pair[0].1.interpolate(&pair[1].1, along)
        });
    Some(between.unwrap_or(last.1))
}

/// Whether two cameras' keys are the same to what a document's five decimals keep: Python's
/// own test of a camera against its base, with an angle a whole turn on being the same angle,
/// since a document's angles run on past a half turn and a key's do not.
fn same_keys(a: &[LensKey], b: &[LensKey]) -> bool {
    let apart = |a: f64, b: f64| ((a - b + 180.0).rem_euclid(360.0) - 180.0).abs();
    a.len() == b.len()
        && a.iter().zip(b).all(|((at_a, a), (at_b, b))| {
            (at_a - at_b).abs() < 1e-4
                && (0..3).all(|place| (a[place] - b[place]).abs() < 1e-5)
                && (3..6).all(|angle| apart(a[angle], b[angle]) < 1e-4)
                && (a[6] - b[6]).abs() < 1e-4
        })
}

/// `value` to `places` decimals as Python's `round` gives it, which is the nearest decimal
/// to the number as it is held, an exact half going to the even digit; and never `-0`.
fn rounded(value: f64, places: usize) -> f64 {
    let rounded: f64 = format!("{value:.places$}").parse().unwrap_or(0.0);
    if rounded == 0.0 || !rounded.is_finite() {
        0.0
    } else {
        rounded
    }
}

/// A place, each of its numbers to three decimals.
fn places(at: Vector) -> Value {
    json!(at.map(|number| rounded(number, 3)))
}

/// What of a `.glb`'s JSON is read: the `extras` of its `asset`.
#[derive(Deserialize)]
struct Gltf {
    #[serde(default)]
    asset: Option<Extended>,
}

/// A thing of a glTF file that may carry `extras`, which are any JSON its writer likes.
#[derive(Deserialize)]
struct Extended {
    #[serde(default)]
    extras: Option<Value>,
}

impl Gltf {
    /// Its `asset.extras.gauge`, where that is of `schema`.
    fn gauge(&self, schema: &str) -> Option<&Map<String, Value>> {
        self.asset
            .as_ref()?
            .extras
            .as_ref()?
            .get("gauge")?
            .as_object()
            .filter(|says| says.get("schema").and_then(Value::as_str) == Some(schema))
    }
}

/// The JSON of the `.glb` at `path`, of which only the header and the JSON chunk are read.
/// None where there is no such file; a file that is not a `.glb` is refused by name.
fn read_glb(path: &Path) -> Result<Option<Gltf>> {
    let Some(json) = read_glb_json(path)? else {
        return Ok(None);
    };
    Gltf::deserialize(&json).map(Some).map_err(|error| {
        EngineError::msg(format!(
            "reading {}: its JSON chunk is not glTF: {error}",
            path.display()
        ))
    })
}

/// The JSON chunk of the `.glb` at `path`, read as [`read_glb`] reads it, whole.
fn read_glb_json(path: &Path) -> Result<Option<Value>> {
    let unread = |why: String| EngineError::msg(format!("reading {}: {why}", path.display()));
    let mut file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(unread(error.to_string())),
    };
    let length = file
        .metadata()
        .map_err(|error| unread(error.to_string()))?
        .len();
    let json = json_chunk(&mut file, length).map_err(unread)?;
    let json: Value = serde_json::from_slice(&json)
        .map_err(|error| unread(format!("its JSON chunk is not glTF: {error}")))?;
    // What is JSON and no glTF is refused here as one that is not JSON is.
    Gltf::deserialize(&json)
        .map_err(|error| unread(format!("its JSON chunk is not glTF: {error}")))?;
    Ok(Some(json))
}

/// The JSON chunk of a binary glTF of `length` bytes, which a `.glb` starts with: 12 bytes of
/// header (`glTF`, version 2, the file's length), then the chunk's own length and kind, then
/// the chunk ([`glb::json_length`]). Nothing past it is read.
fn json_chunk(file: &mut impl Read, length: u64) -> std::result::Result<Vec<u8>, String> {
    if length < glb::HEAD as u64 {
        return Err(glb::Error::TooShort { length }.to_string());
    }
    let mut header = [0u8; glb::HEAD];
    file.read_exact(&mut header)
        .map_err(|error| format!("its header: {error}"))?;
    let chunk = glb::json_length(&header, length).map_err(|error| error.to_string())?;
    let mut json = vec![0u8; chunk as usize];
    file.read_exact(&mut json)
        .map_err(|error| format!("its JSON chunk: {error}"))?;
    Ok(json)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `.glb` of `json` and then `binary` bytes of geometry.
    fn glb(json: &[u8], binary: usize) -> Vec<u8> {
        let total = 20 + json.len() + 8 + binary;
        let mut bytes = Vec::with_capacity(total);
        bytes.extend_from_slice(b"glTF");
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&(total as u32).to_le_bytes());
        bytes.extend_from_slice(&(json.len() as u32).to_le_bytes());
        bytes.extend_from_slice(b"JSON");
        bytes.extend_from_slice(json);
        bytes.extend_from_slice(&(binary as u32).to_le_bytes());
        bytes.extend_from_slice(b"BIN\0");
        bytes.resize(total, 0xAB);
        bytes
    }

    /// A file that counts what is read of it.
    struct Counted<'a> {
        bytes: &'a [u8],
        read: usize,
    }

    impl Read for Counted<'_> {
        fn read(&mut self, into: &mut [u8]) -> std::io::Result<usize> {
            let read = self.bytes.read(into)?;
            self.read += read;
            Ok(read)
        }
    }

    #[test]
    fn a_glb_gives_its_json_and_none_of_its_geometry_is_read() {
        let json = br#"{"asset":{"version":"2.0"}}"#;
        let bytes = glb(json, 4096);
        let mut file = Counted {
            bytes: &bytes,
            read: 0,
        };
        let chunk = json_chunk(&mut file, bytes.len() as u64).unwrap();
        assert_eq!(chunk, json);
        assert_eq!(file.read, 20 + json.len(), "read past the JSON chunk");
    }

    #[test]
    fn what_is_not_a_whole_glb_is_refused_and_says_why() {
        let json = br#"{"asset":{"version":"2.0"}}"#;
        let whole = glb(json, 16);
        let with = |change: &dyn Fn(&mut Vec<u8>)| {
            let mut bytes = whole.clone();
            change(&mut bytes);
            bytes
        };
        let cases: [(&str, Vec<u8>, &str); 6] = [
            ("shorter than a header", whole[..19].to_vec(), "too few"),
            (
                "another file's first bytes",
                with(&|bytes| bytes[..4].copy_from_slice(b"PK\x03\x04")),
                "does not start with `glTF`",
            ),
            (
                "version 1",
                with(&|bytes| bytes[4..8].copy_from_slice(&1u32.to_le_bytes())),
                "version 1",
            ),
            (
                "cut off in its geometry",
                with(&|bytes| bytes.truncate(bytes.len() - 8)),
                "cut short",
            ),
            (
                "geometry first",
                with(&|bytes| bytes[16..20].copy_from_slice(b"BIN\0")),
                "not JSON",
            ),
            (
                "a JSON chunk longer than the file",
                with(&|bytes| bytes[12..16].copy_from_slice(&u32::MAX.to_le_bytes())),
                "runs past its end",
            ),
        ];
        for (what, bytes, why) in cases {
            let refused = json_chunk(&mut bytes.as_slice(), bytes.len() as u64)
                .expect_err(&format!("{what} was read as a `.glb`"));
            assert!(refused.contains(why), "{what}: {refused}");
        }
    }

    /// Whatever bytes a file holds, its JSON chunk is read whole or it is refused by its
    /// header alone: none make the reader panic, read past the chunk the header marks, or read
    /// into a chunk the file does not hold. Held to every length a `.glb` can be cut to and
    /// every value of every byte of its header.
    #[test]
    fn any_bytes_give_the_chunk_their_header_marks_or_are_refused_by_the_header() {
        let whole = &glb(br#"{"asset":{"version":"2.0"}}"#, 16);
        let cut = (0..=whole.len()).map(|length| whole[..length].to_vec());
        let changed = (0..20usize).flat_map(|at| {
            (0..=u8::MAX).map(move |byte| {
                let mut bytes = whole.clone();
                bytes[at] = byte;
                bytes
            })
        });
        let mut read_whole = 0;
        for bytes in cut.chain(changed) {
            let mut file = Counted {
                bytes: &bytes,
                read: 0,
            };
            match json_chunk(&mut file, bytes.len() as u64) {
                Ok(chunk) => {
                    let marked =
                        u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
                    assert_eq!(chunk, bytes[20..20 + marked]);
                    assert_eq!(file.read, 20 + marked, "read past the JSON chunk");
                    read_whole += 1;
                }
                Err(why) => assert!(
                    file.read <= 20,
                    "refused only after {} bytes were read: {why}",
                    file.read
                ),
            }
        }
        assert!(read_whole > 0, "no file was read at all");
    }
}
