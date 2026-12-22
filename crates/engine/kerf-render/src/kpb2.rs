//! Posterior v2 from a document: each frame of a sequence as the packet a render model is sent
//! ([`Packets`]), and a `.kpb2` file of those packets ([`pack`]), optionally held out across
//! time for training, where a frame's observed colours come from other frames alone.
//!
//! A live session and a file are made by the same function ([`Packets::request`]): frame `k` of a
//! file is, tensor for tensor and byte for byte, what a session is sent for frame `k`.
//!
//! Every tensor is one of the catalog's ([`CATALOG`]) and holds the numbers the engine computed:
//! the scene's light, its meshes as lit before anything flat, a title, a grade or a camera
//! effect is laid over them ([`Compositor::scene_radiance`]), and the surface seen at each pixel
//! as one visibility buffer of the program's meshes has it ([`Compositor::mesh_aovs`]). An `f32`
//! tensor is the engine's `f32` bit for bit and an `f16`
//! one its nearest half, as the catalog's dtype has it; nothing is clamped, encoded for a
//! display or rescaled. The engine's world is in frame heights (`x` right, `y` down, `z` away);
//! the catalog's is in metres, so each length is multiplied by how many metres a frame height
//! is ([`Packets::metres_per_frame_height`]): what is asked
//! ([`PacketOptions::metres_per_frame_height`]), else what the document's sequence says
//! (`metres=` on its line), else 1. Where there is no surface, `depth` is `+inf` and every other float
//! of the surface (its places, normal and motion) is NaN; a place at rest a mesh has none of is
//! NaN too. `entity_id` is 0 there.
//!
//! In a file held out across time ([`HoldoutOptions`]), each target frame `t` is observed only
//! through other frames `s`: each point of the surface `t` sees is moved to where it is at `s`
//! (the move its mesh made between them, fitted from the two frames' places at rest), seen
//! through `s`'s camera, and kept where `s` sees that same point there (the same mesh, as near
//! as its depth, and the same place at rest), with `s`'s colour. What `t` itself looks like is
//! read for `target_rgb` alone, never for an observation.
//!
//! What the anchors saw of a point is fused as the texture projection of `kerf-world` fuses
//! what its cameras saw of a texel, by the one definition both read
//! ([`kerf_geom::epistemic`]). Each anchor's sight weighs `w = facing² · border / (ahead² +
//! 0.05)`, `ahead` in frame heights, and an outlier among three or more is weighed down. Then
//! `precision` is `Λ = Σ w`, `footage_rgb` the mean `Σ w c / Λ`, `residual` the weighted root
//! mean square distance of the colours from that mean, and `anisotropy` the metric `G = Σ w
//! JᵀJ`, where `J` is how many pixels of the anchor a pixel of `t` covers there, along `x` and
//! along `y`. An anchor frame is one sight of itself, through its own camera: `J` is the
//! identity there.
//!
//! A paired reference ([`Packets::paired_ref`]) is a frame of the sequence as one mesh shows in
//! it: the frame's light, and where each pixel of that mesh is on it at rest. Every frame's
//! Stream C names the references asked for ([`PacketOptions::refs`]) by the SHA-256 of their
//! tensors' bytes, which a session is sent as slabs before it opens and a file holds as its
//! `ref_rgb`, `ref_canonical_xyz` and `ref_mask`: one `[1, H, W, C]` after another, as many as
//! there are references and not as many as there are frames.

use std::collections::{BTreeMap, HashMap};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::Instant;

use kerf_compose::{
    Accel, ComposeOptions, Compositor, SceneAt, SceneLight, SurfaceAovs, SurfacePixel,
};
use kerf_generate_api::kpb2::{
    sha256, CrossTimeHoldout, FrameRequest, HoldoutTarget, Kind, Kpb2Manifest, PacketTensor,
    PartialExposure, TensorEntry, ALIGN, FORMAT_VERSION, HEADER_LEN,
};
use kerf_generate_api::posterior::{
    tensor_spec, Camera, Clock, Continuity, Dtype, Intrinsics, Light, LightKind, Lighting,
    PairedRef, Pose, PosteriorPolicy, StreamC, VisibleEntity, CATALOG,
};
use kerf_geom::epistemic::{
    accumulate_metric, border_weight, camera_pullback_jacobian, clamp_metric_f32, footprint_weight,
    fuse_multiview_huber, metric_from_jacobian, ray_plane_differential,
};
use kerf_geom::lie::{Quat, Sim3};
use kerf_model::{Catalog, Clip, Content, Project, Sequence, Time};
use serde_json::{json, Map, Value};
use sha2::Digest;

/// What [`Packets`] draws and how it says it.
#[derive(Clone, Debug, PartialEq)]
pub struct PacketOptions {
    /// The sequence, by its id; the first when none.
    pub sequence: Option<String>,
    /// The share of the sequence's size the frames are drawn at, from 1/16 to 1.
    pub scale: f64,
    /// What every frame asks of the model.
    pub policy: PosteriorPolicy,
    /// How many metres a frame height is, for every length the catalog says in metres; what
    /// the sequence says when none, and 1 where it says nothing.
    pub metres_per_frame_height: Option<f64>,
    /// Where the surfaces are measured: on the GPU where there is one ([`Accel::Settled`]), or
    /// on the CPU ([`Accel::Never`]). The picture is the CPU's either way.
    pub accel: Accel,
    /// The paired references every frame names ([`Packets::paired_ref`]), in this order.
    pub refs: Vec<RefAsk>,
    /// Optional non-monotone observer-to-world [`kerf_model::TimeWarp`] applied to physics
    /// evaluation, `StreamC.clock.speed_ratio`, and $T(SE(3))$ pulled-back `VisibleEntity::velocity`.
    pub warp: Option<kerf_model::TimeWarp>,
}

/// A paired reference asked for: a frame of the sequence, and the mesh clip it is of.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefAsk {
    pub frame: i64,
    pub clip: String,
}

/// The reference `said`: `<frame>:<clip>`, a frame of the sequence and a `gen=mesh` clip's id,
/// as `12:hero`. A refusal names what was asked as `named` (`--ref`, `kpb2.refs`).
pub fn parse_ref(said: &str, named: &str) -> Result<RefAsk, String> {
    let wrong = || format!("`{named}` is `<frame>:<clip>`, as 12:hero, and `{said}` is not");
    let (frame, clip) = said.split_once(':').ok_or_else(wrong)?;
    let frame = frame.trim().parse().map_err(|_| wrong())?;
    let clip = clip.trim();
    if clip.is_empty() {
        return Err(wrong());
    }
    Ok(RefAsk {
        frame,
        clip: clip.to_owned(),
    })
}

/// A paired reference ([`Packets::paired_ref`]): what a frame's Stream C says of it, and the
/// tensors that names.
#[derive(Clone, Debug, PartialEq)]
pub struct Reference {
    pub ask: RefAsk,
    /// Its tensors by the SHA-256 of their bytes, its entity and its size.
    pub said: PairedRef,
    /// `ref_rgb`, `ref_canonical_xyz` and `ref_mask`, each `[1, H, W, C]`.
    pub tensors: [PacketTensor; 3],
    /// How many pixels its mask keeps.
    pub pixels: u64,
    /// The gauge its places at rest are in ([`Reference::about`]'s `gauge`).
    gauge: Value,
}

impl Reference {
    /// What a file's manifest and a report say of it: the frame and clip it is of, its entity,
    /// its tensors' SHA-256, how many pixels its mask keeps, and the gauge of its places at
    /// rest: the box its mesh fills at rest and the clip's height, in metres, and how many
    /// metres a frame height is. A reference of another gauge (the clip sized otherwise, another
    /// mesh, other metres) is told apart by it.
    pub fn about(&self) -> Value {
        json!({
            "frame": self.ask.frame,
            "clip": self.ask.clip,
            "inst_id": self.said.entity_id,
            "size": self.said.size,
            "pixels": self.pixels,
            "ref_rgb": self.said.ref_rgb,
            "ref_canonical_xyz": self.said.ref_canonical_xyz,
            "ref_mask": self.said.ref_mask,
            "gauge": self.gauge,
        })
    }

    /// Each of its tensors' bytes, as a session is sent them as slabs.
    pub fn slabs(&self) -> impl Iterator<Item = &[u8]> {
        self.tensors.iter().filter_map(PacketTensor::bytes)
    }
}

/// The tensors of a paired reference, in a file's order.
const REFERENCE: [&str; 3] = ["ref_rgb", "ref_canonical_xyz", "ref_mask"];

impl Default for PacketOptions {
    fn default() -> Self {
        Self {
            sequence: None,
            scale: 1.0,
            policy: PosteriorPolicy::default(),
            metres_per_frame_height: None,
            accel: Accel::Settled,
            refs: Vec::new(),
            warp: None,
        }
    }
}

/// What makes the packets of a sequence's frames, one a frame, as a live session sends them and
/// as a `.kpb2` file holds them.
pub struct Packets {
    compositor: Compositor,
    sequence: Sequence,
    /// Every mesh of the sequence, by its clip's id, as an `inst_id` ([`inst_ids`]).
    inst: HashMap<String, InstId>,
    options: PacketOptions,
    /// How many metres a frame height is ([`Packets::metres_per_frame_height`]).
    metres: f64,
    /// The frame sent last, and its shot.
    last: Option<(i64, String)>,
    /// The references asked for ([`PacketOptions::refs`]), which every frame names.
    refs: Vec<Reference>,
}

/// A frame as the engine drew it: the scene's light ([`Compositor::scene_radiance`]), and what
/// is seen at each pixel.
struct Drawn {
    seen: Seen,
    /// Linear Rec.709, three floats a pixel: all of the light, or where `beside` holds the rest
    /// of it, what comes straight from a light.
    rgb: Vec<f32>,
    /// The light that is not `rgb`'s, by the tensor it goes in ([`BESIDE`]).
    beside: Option<[Vec<f32>; 4]>,
    /// How much of each pixel the meshes cover, one float a pixel.
    alpha: Vec<f32>,
}

/// What a frame sees, without its colours: all the cross-time holdout reads of a target frame.
struct Seen {
    frame: i64,
    at: Time,
    scene: SceneAt,
    aovs: SurfaceAovs,
    /// The clip of each of the visibility buffer's entities.
    clips: Vec<String>,
}

impl Seen {
    fn pixels(&self) -> usize {
        self.aovs.w * self.aovs.h
    }

    fn pixel(&self, at: usize) -> SurfacePixel {
        self.aovs.at(at % self.aovs.w, at / self.aovs.w)
    }

    fn clip_of(&self, pixel: &SurfacePixel) -> Option<&str> {
        pixel
            .entity
            .and_then(|entity| self.clips.get(entity as usize))
            .map(String::as_str)
    }
}

impl Packets {
    pub fn new(
        project: &Project,
        catalog: &Catalog,
        options: &PacketOptions,
    ) -> Result<Self, String> {
        if !(1.0 / 16.0..=1.0).contains(&options.scale) {
            return Err(format!(
                "a scale is from 1/16 to 1 of the sequence's size, and {} is not",
                options.scale
            ));
        }
        let sequence = match options.sequence.as_deref() {
            Some(id) => project
                .sequence(id)
                .ok_or_else(|| format!("the project has no sequence `{id}`"))?,
            None => project
                .sequences
                .first()
                .ok_or("the project has no sequence")?,
        }
        .clone();
        let metres = options
            .metres_per_frame_height
            .unwrap_or_else(|| sequence.metres_per_frame_height());
        if !(metres.is_finite() && metres > 0.0) {
            return Err("a frame height is a number of metres above 0".to_owned());
        }
        let mut effective_options = options.clone();
        if effective_options.warp.is_none() {
            effective_options.warp = sequence.warp.clone();
        }
        let compositor = Compositor::new(
            project,
            catalog,
            &ComposeOptions {
                sequence: Some(sequence.id.to_string()),
                accel: effective_options.accel,
                warp: effective_options.warp.clone(),
                ..ComposeOptions::default()
            },
        )
        .map_err(|error| error.to_string())?;
        let inst = inst_ids(
            sequence
                .tracks
                .iter()
                .flat_map(|track| &track.clips)
                .filter(|clip| generator(clip) == Some("mesh"))
                .map(|clip| clip.id.as_str()),
        );
        let mut packets = Self {
            compositor,
            sequence,
            inst,
            options: effective_options,
            metres,
            last: None,
            refs: Vec::new(),
        };
        packets.refs = options
            .refs
            .iter()
            .map(|ask| packets.paired_ref(ask.frame, &ask.clip))
            .collect::<Result<_, _>>()?;
        Ok(packets)
    }

    /// The references asked for ([`PacketOptions::refs`]), which every frame's Stream C names:
    /// a session is sent their tensors as slabs before it opens, and a file holds them.
    pub fn refs(&self) -> &[Reference] {
        &self.refs
    }

    /// The paired reference that sequence frame `frame` is of the mesh clip `clip`.
    ///
    /// `ref_rgb` is all of the frame's light (which is also what an anchor frame of a held-out file
    /// observes of itself), the whole picture. `ref_canonical_xyz` is that frame's `canonical_xyz`, bit for bit, where the
    /// mask keeps a pixel and NaN elsewhere, so that another mesh's places, which are in its own
    /// rest frame, are not read as this one's. `ref_mask` keeps a pixel whose surface is the
    /// clip's and has a place at rest, and which is the light of that surface alone: the scene's
    /// light covers it whole (alpha 1, as a pixel is observed) and each of its subsamples sees
    /// a mesh, so what is behind a silhouette does not bleed into it.
    ///
    /// Refused for a clip that is no mesh of the sequence, a frame the sequence has not, a
    /// mesh that has no place at rest then, and a frame the mesh fills no pixel of.
    pub fn paired_ref(&self, frame: i64, clip: &str) -> Result<Reference, String> {
        let sequence = self.sequence.id.as_str();
        let inst = self.inst.get(clip).ok_or_else(|| {
            format!(
                "clip `{clip}` is no mesh of sequence `{sequence}`: a reference is of a \
                 `gen=mesh` clip"
            )
        })?;
        let whole = self.frames();
        if !whole.contains(&frame) {
            return Err(format!(
                "frame {frame} is not of sequence `{sequence}`: its frames are {}..{}, from the \
                 first up to, not with, the last",
                whole.start, whole.end
            ));
        }
        let drawn = self.draw(frame, false);
        let seen = &drawn.seen;
        let pixels = seen.pixels();
        let metres = self.metres as f32;
        let mut canonical = vec![f32::NAN; pixels * 3];
        let mut mask = vec![0i64; pixels];
        let (mut filled, mut at_rest, mut kept) = (0u64, 0u64, 0u64);
        for at in 0..pixels {
            let pixel = seen.pixel(at);
            if pixel.triangle.is_none() || seen.clip_of(&pixel) != Some(clip) {
                continue;
            }
            filled += 1;
            let Some(rest) = pixel.canonical else {
                continue;
            };
            at_rest += 1;
            if drawn.alpha[at] != 1.0 || pixel.covered != 15 {
                continue;
            }
            canonical[at * 3..at * 3 + 3].copy_from_slice(&rest.map(|value| value * metres));
            mask[at] = 255;
            kept += 1;
        }
        let nothing =
            |fills: &str| format!("clip `{clip}` {fills} frame {frame}: it is no reference there");
        if filled == 0 {
            return Err(nothing("fills no pixel of"));
        }
        if at_rest == 0 {
            return Err(format!(
                "clip `{clip}` has no place at rest at frame {frame}: its mesh has other corners \
                 then than it has at rest, so no pixel of it says where on it it is"
            ));
        }
        if kept == 0 {
            return Err(nothing("fills no pixel whole, only silhouettes, of"));
        }
        let size = self.size();
        let tensors = [
            floats("ref_rgb", &drawn.rgb, size),
            floats("ref_canonical_xyz", &canonical, size),
            PacketTensor::integers("ref_mask", Dtype::U8, shape(size, 1), &mask),
        ];
        let [rgb, xyz, keeps] = tensors
            .each_ref()
            .map(|tensor| sha256(tensor.bytes().expect("a tensor made here holds its bytes")));
        let rest = self.compositor.mesh_rest(clip);
        let lengths = |lengths: [f64; 3]| lengths.map(|length| length * self.metres);
        Ok(Reference {
            ask: RefAsk {
                frame,
                clip: clip.to_owned(),
            },
            said: PairedRef {
                ref_rgb: rgb,
                ref_canonical_xyz: xyz,
                ref_mask: Some(keeps),
                entity_id: Some(inst.id),
                size,
            },
            tensors,
            pixels: kept,
            gauge: json!({
                "rest_box_m": rest.map(|rest| [lengths(rest.low), lengths(rest.high)]),
                "clip_height_m": rest.map(|rest| rest.height * self.metres),
                "metres_per_frame_height": self.metres,
            }),
        })
    }

    /// How many metres a frame height is in every length these packets say: what was asked,
    /// else what the sequence says, else 1.
    pub fn metres_per_frame_height(&self) -> f64 {
        self.metres
    }

    /// The width and height of every frame's tensors.
    pub fn size(&self) -> [u32; 2] {
        let (width, height) = self.compositor.size();
        let side = |side: u32| ((f64::from(side) * self.options.scale).round() as u32).max(1);
        [side(width), side(height)]
    }

    /// The sequence's frames, from its start to its end.
    pub fn frames(&self) -> std::ops::Range<i64> {
        0..self
            .sequence
            .rate
            .frames_floor(self.sequence.duration())
            .max(1)
    }

    /// The meshes of the sequence a frame may show, each with its `inst_id`, its clip, what it
    /// is to the world (`foreground`, `shell` or `plate`), and, where its id's hash was taken,
    /// how many times it was hashed again ([`inst_ids`]): the table of `entity_id`.
    pub fn entities(&self) -> Vec<Value> {
        let mut said: Vec<(InstId, &Clip)> = self
            .sequence
            .tracks
            .iter()
            .flat_map(|track| &track.clips)
            .filter(|clip| generator(clip) == Some("mesh"))
            .map(|clip| (self.inst[clip.id.as_str()], clip))
            .collect();
        said.sort_by_key(|(inst, _)| inst.id);
        said.into_iter()
            .map(|(inst, clip)| {
                let mut entity =
                    json!({"inst_id": inst.id, "clip": clip.id.as_str(), "role": clip.role.id()});
                if inst.probes > 0 {
                    entity["probes"] = json!(inst.probes);
                }
                entity
            })
            .collect()
    }

    /// The packet of sequence frame `frame` as a session sends it, its continuity from the frame
    /// this sent before it ([`continuity_after`]): every tensor `[1, H, W, C]`.
    pub fn request(&mut self, frame: i64) -> FrameRequest {
        let drawn = self.draw(frame, self.compositor.has_indirect_light());
        let stream_c = self.stream_c(&drawn.seen);
        let mut tensors = vec![radiance("direct_radiance", &drawn.rgb, self.size())];
        for (name, light) in BESIDE.iter().zip(drawn.beside.iter().flatten()) {
            tensors.push(radiance(name, light, self.size()));
        }
        tensors.extend(self.geometry(&drawn.seen));
        FrameRequest {
            seq_id: frame.max(0) as u64,
            stream_c,
            tensors,
        }
    }

    /// Frame `frame` as the engine draws it, its light `in_parts` or whole.
    fn draw(&self, frame: i64, in_parts: bool) -> Drawn {
        let at = self.sequence.rate.time_of(frame);
        let scale = self.options.scale;
        let (picture, beside) = if in_parts {
            let light = self.compositor.scene_radiance_parts(at, scale);
            let (diffuse, specular) = (light.indirect_diffuse, light.indirect_specular);
            let beside = [diffuse, specular, light.volume, light.subsurface];
            (light.direct, Some(beside))
        } else {
            (self.compositor.scene_radiance(at, scale), None)
        };
        let aovs = self.compositor.mesh_aovs(at, scale);
        Drawn {
            seen: Seen {
                frame,
                at,
                scene: self.compositor.scene_at(at, scale),
                aovs: aovs.pixels,
                clips: aovs.clips,
            },
            rgb: picture.rgb,
            beside,
            alpha: picture.alpha,
        }
    }

    /// The tensors of Stream B the visibility buffer gives, `[1, H, W, C]`.
    fn geometry(&self, seen: &Seen) -> Vec<PacketTensor> {
        let size = self.size();
        let metres = self.metres as f32;
        let pixels = seen.pixels();
        let (mut depth, mut world, mut canonical, mut normals, mut motion, mut ids) = (
            Vec::with_capacity(pixels),
            Vec::with_capacity(pixels * 3),
            Vec::with_capacity(pixels * 3),
            Vec::with_capacity(pixels * 3),
            Vec::with_capacity(pixels * 2),
            Vec::with_capacity(pixels),
        );
        for at in 0..pixels {
            let pixel = seen.pixel(at);
            let Some(clip) = seen.clip_of(&pixel).filter(|_| pixel.triangle.is_some()) else {
                depth.push(f32::INFINITY);
                world.extend([f32::NAN; 3]);
                canonical.extend([f32::NAN; 3]);
                normals.extend([f32::NAN; 3]);
                motion.extend([f32::NAN; 2]);
                ids.push(0);
                continue;
            };
            depth.push(pixel.depth * metres);
            world.extend(pixel.world.map(|value| value * metres));
            canonical.extend(
                pixel
                    .canonical
                    .map_or([f32::NAN; 3], |rest| rest.map(|value| value * metres)),
            );
            normals.extend(pixel.normal);
            motion.extend(pixel.motion.unwrap_or([f32::NAN; 2]));
            ids.push(i64::from(self.inst.get(clip).map_or(0, |inst| inst.id)));
        }
        vec![
            floats("depth", &depth, size),
            floats("world_xyz", &world, size),
            floats("canonical_xyz", &canonical, size),
            floats("normals_cam", &normals, size),
            floats("motion_fwd", &motion, size),
            PacketTensor::integers("entity_id", Dtype::U32, shape(size, 1), &ids),
        ]
    }

    /// Stream C of the frame `seen` is of, sent after the one this sent last.
    fn stream_c(&mut self, seen: &Seen) -> StreamC {
        let [width, height] = self.size();
        let metres = self.metres;
        let camera = &seen.scene.camera;
        let focal = camera.focal_norm * f64::from(height);
        let rotation = Quat::from_basis(camera.right, camera.down, camera.forward);
        let shot = shot_of(&self.sequence, &seen.scene);
        let continuity = continuity_after(self.last.as_ref(), seen.frame, &shot);
        self.last = Some((seen.frame, shot.clone()));
        let rate = self.sequence.rate;
        let mut lighting = Lighting::default();
        let mut beyond = Vec::new();
        for light in &seen.scene.lights {
            match light {
                SceneLight::Point {
                    place,
                    color,
                    radius,
                } => {
                    let position = place.map(|value| value * metres);
                    lighting.lights.push(Light {
                        kind: LightKind::Point,
                        radiance: *color,
                        position_m: Some(position),
                        direction: None,
                        cone_deg: None,
                        size_m: None,
                        inst_id: None,
                    });
                    if *radius > 0.0 {
                        // A point light's disc, which the catalog's lights have no field for.
                        beyond.push(json!({
                            "kind": "point_radius",
                            "position_m": position,
                            "radius_m": radius * metres,
                        }));
                    }
                }
                SceneLight::Directional { way, color } => lighting.lights.push(Light {
                    kind: LightKind::Directional,
                    radiance: *color,
                    position_m: None,
                    direction: Some(*way),
                    cone_deg: None,
                    size_m: None,
                    inst_id: None,
                }),
                SceneLight::Sh { tint, coeffs } if lighting.sh.is_none() => {
                    lighting.sh = Some(std::array::from_fn(|basis| {
                        std::array::from_fn(|channel| coeffs[channel][basis] * tint[channel])
                    }));
                }
                SceneLight::Sh { tint, coeffs } => {
                    beyond.push(json!({"kind": "sh", "tint": tint, "coeffs": coeffs}));
                }
                SceneLight::Ambient { color } => {
                    beyond.push(json!({"kind": "ambient", "radiance": color}));
                }
                SceneLight::Environment { color, track } => {
                    beyond.push(json!({"kind": "environment", "radiance": color, "track": track}));
                }
            }
        }
        let physics_twists = self.compositor.physics_twists_at(seen.at);
        let inst_to_twist: HashMap<u32, kerf_generate_api::posterior::Twist> = physics_twists
            .into_iter()
            .filter_map(|(clip_id, tw)| {
                let inst = self.inst.get(&clip_id)?;
                Some((
                    inst.id,
                    kerf_generate_api::posterior::Twist {
                        angular: tw.omega,
                        linear: tw.v.map(|v| v * metres),
                    },
                ))
            })
            .collect();
        let speed_ratio = self
            .options
            .warp
            .as_ref()
            .map_or(1.0, |w| w.speed_ratio(seen.at));
        let mut entities: Vec<u32> = (0..seen.pixels())
            .filter_map(|at| {
                let pixel = seen.pixel(at);
                seen.clip_of(&pixel)
                    .and_then(|clip| self.inst.get(clip).map(|inst| inst.id))
            })
            .collect();
        entities.sort_unstable();
        entities.dedup();
        let mut extra = Map::new();
        extra.insert("frame".to_owned(), json!(seen.frame));
        if !beyond.is_empty() {
            // Lights the catalog has no kind for, as the engine has them.
            extra.insert("lights_beyond_catalog".to_owned(), Value::Array(beyond));
        }
        StreamC {
            camera: Camera {
                intrinsics: Intrinsics {
                    fx: focal,
                    fy: focal,
                    cx: f64::from(width) / 2.0,
                    cy: f64::from(height) / 2.0,
                    width,
                    height,
                },
                world_from_camera: Pose {
                    rotation_wxyz: [rotation.w, rotation.x, rotation.y, rotation.z],
                    translation_m: camera.eye.map(|value| value * metres),
                },
                focus_distance_m: None,
                f_stop: None,
                shutter_s: None,
            },
            clock: Clock {
                time_flicks: seen.at.flicks(),
                dt_flicks: rate.frame_duration().flicks(),
                speed_ratio,
                shot_id: shot,
                continuity,
                transition_alpha: None,
            },
            lighting,
            entities: entities
                .into_iter()
                .map(|inst_id| VisibleEntity {
                    inst_id,
                    velocity: inst_to_twist.get(&inst_id).copied().unwrap_or_default(),
                    dirty: false,
                    ref_hash: None,
                })
                .collect(),
            audio_window: None,
            paired_refs: self.refs.iter().map(|held| held.said.clone()).collect(),
            policy: self.options.policy.clone(),
            extra,
        }
    }
}

fn generator(clip: &Clip) -> Option<&str> {
    match &clip.content {
        Content::Generator { fx, .. } => Some(fx.as_str()),
        _ => None,
    }
}

/// A mesh's `inst_id`, and how many times its clip's id was hashed again to find it one no
/// other mesh has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InstId {
    pub id: u32,
    pub probes: u32,
}

/// The `inst_id` of each clip of `clips`, by its id: the first four bytes of the SHA-256 of
/// the id, little-endian, so that a clip keeps its number whatever is added to the document,
/// removed from it or moved in it. One that is 0, which `entity_id` keeps for no surface, or
/// that a clip met before has (the clips taken in the order of their ids), is hashed again with
/// `#1`, `#2`, … after the id, and the probes are said with it.
pub fn inst_ids<'a>(clips: impl IntoIterator<Item = &'a str>) -> HashMap<String, InstId> {
    let mut ids: Vec<&str> = clips.into_iter().collect();
    ids.sort_unstable();
    ids.dedup();
    let mut taken = std::collections::HashSet::new();
    let mut said = HashMap::new();
    for id in ids {
        let mut probes = 0u32;
        let number = loop {
            let hashed = match probes {
                0 => sha2::Sha256::digest(id.as_bytes()),
                n => sha2::Sha256::digest(format!("{id}#{n}").as_bytes()),
            };
            let number = u32::from_le_bytes([hashed[0], hashed[1], hashed[2], hashed[3]]);
            if number != 0 && taken.insert(number) {
                break number;
            }
            probes += 1;
        };
        said.insert(id.to_owned(), InstId { id: number, probes });
    }
    said
}

/// The shot a frame is of: the camera clip the compositor sees it through, or, where none
/// shows, the sequence's own camera, named by the sequence's id.
fn shot_of(sequence: &Sequence, scene: &SceneAt) -> String {
    scene
        .camera_clip
        .clone()
        .unwrap_or_else(|| sequence.id.to_string())
}

/// The continuity of `frame` of shot `shot` after `last`, the frame sent before it and its
/// shot: the first frame, and one that is not the next after the last, is a seek; the next
/// frame of another shot is a cut; the next of the same shot follows on. Every frame's
/// continuity is this function's, the one place a rule of the document's own may take over.
pub fn continuity_after(last: Option<&(i64, String)>, frame: i64, shot: &str) -> Continuity {
    match last {
        None => Continuity::Seek,
        Some((was, _)) if *was + 1 != frame => Continuity::Seek,
        Some((_, before)) if before != shot => Continuity::Cut,
        Some(_) => Continuity::Continuous,
    }
}

fn shape([width, height]: [u32; 2], channels: u32) -> [u32; 4] {
    [1, height, width, channels]
}

/// A float tensor of the catalog's `name`, in the catalog's dtype.
fn floats(name: &str, values: &[f32], size: [u32; 2]) -> PacketTensor {
    let spec = tensor_spec(name).expect("a tensor of the catalog");
    PacketTensor::floats(name, spec.dtype, shape(size, spec.channels), values)
}

fn radiance(name: &str, rgb: &[f32], size: [u32; 2]) -> PacketTensor {
    floats(name, rgb, size)
}

/// Which frames a held-out file observes each target from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Anchors {
    /// Every frame is a target, observed from up to this many frames on each side of it.
    Near(u32),
    /// These frames of the file, counted from 0, are observed as themselves; every other is a
    /// target observed from the [`HoldoutOptions::nearest`] of them nearest it.
    Frames(Vec<u32>),
}

/// How a file is held out across time.
#[derive(Clone, Debug, PartialEq)]
pub struct HoldoutOptions {
    pub anchors: Anchors,
    /// With [`Anchors::Frames`], how many of the frames given, the nearest, observe each target:
    /// only those are kept drawn meanwhile.
    pub nearest: u32,
    /// What picks the hidden patches.
    pub seed: u64,
    /// The share of patches of a target frame left exposed, from 0 to 1.
    pub keep_ratio: f64,
    /// The side of a square patch, in pixels of the frames.
    pub patch: u32,
}

impl Default for HoldoutOptions {
    fn default() -> Self {
        Self {
            anchors: Anchors::Near(2),
            nearest: 2,
            seed: 0,
            keep_ratio: 1.0,
            patch: 16,
        }
    }
}

/// What [`pack`] makes.
#[derive(Clone, Debug, PartialEq)]
pub struct PackOptions {
    pub packets: PacketOptions,
    /// The sequence's frames, the first and one past the last; the whole sequence when none.
    pub frames: Option<std::ops::Range<i64>>,
    pub holdout: Option<HoldoutOptions>,
}

/// The frames `said` names: `a..b` (from frame a up to, not with, b) or `a..=b`. How a pack's
/// frames are said wherever one is asked for, a terminal's `--frames` or an agent's tool; a
/// refusal names what was asked as `named` (`--frames`, `kpb2.frames`).
pub fn parse_frames(said: &str, named: &str) -> Result<std::ops::Range<i64>, String> {
    let wrong = || format!("`{named}` is `a..b` or `a..=b`, as 0..24, and `{said}` is not");
    let (first, last) = said.split_once("..").ok_or_else(wrong)?;
    let (last, past) = match last.strip_prefix('=') {
        Some(last) => (last, 1),
        None => (last, 0),
    };
    let first: i64 = first.trim().parse().map_err(|_| wrong())?;
    let last: i64 = last.trim().parse().map_err(|_| wrong())?;
    let end = last.checked_add(past).ok_or_else(wrong)?;
    Ok(first..end)
}

/// What every frame asks of the model, as `said`: a mode by its name (`forward`, `inverse`,
/// `relight`, `harmonize`, `complete`, `compose_4d`), or a whole policy as JSON. A policy of a
/// mode this Kerf does not know is refused: it would be asked of no model. A refusal names what
/// was asked as `named` (`--policy`, `kpb2.policy`).
pub fn parse_policy(said: &str, named: &str) -> Result<PosteriorPolicy, String> {
    let policy = if said.trim_start().starts_with('{') {
        serde_json::from_str(said).map_err(|error| format!("`{named}` is not a policy: {error}"))?
    } else {
        let mode: kerf_generate_api::posterior::Mode =
            serde_json::from_value(Value::String(said.trim().to_owned()))
                .map_err(|_| format!("`{named}` is a mode or a policy as JSON"))?;
        PosteriorPolicy {
            mode,
            ..PosteriorPolicy::default()
        }
    };
    if policy.mode == kerf_generate_api::posterior::Mode::Unknown {
        return Err(format!("`{named} {said}` asks for no mode this Kerf knows"));
    }
    Ok(policy)
}

/// The holdout `said`: `anchors=…,nearest=…,seed=…,exposure=…,patch=…`, each optional and
/// comma-separated: the anchors as `nearN` (every frame a target, observed from up to N frames
/// on each side) or as frames of the file joined by `+` (those shown as themselves, each other
/// frame observed from the `nearest` of them nearest it), `exposure` the share of patches left
/// observed ([`HoldoutOptions::keep_ratio`]) and `patch` a patch's side in pixels. Empty is
/// every default. A refusal names what was asked as `named` (`--holdout`, `kpb2.holdout`).
pub fn parse_holdout(said: &str, named: &str) -> Result<HoldoutOptions, String> {
    let mut options = HoldoutOptions::default();
    let mut nearest_said = false;
    for part in said
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
    {
        let (key, value) = part
            .split_once('=')
            .ok_or_else(|| format!("`{named}` takes `key=value`s, and `{part}` is not one"))?;
        let number = || format!("`{named} {key}=` is a number, and `{value}` is not");
        match key {
            "anchors" => {
                options.anchors = match value.strip_prefix("near") {
                    Some(reach) => Anchors::Near(reach.parse().map_err(|_| number())?),
                    None => Anchors::Frames(
                        value
                            .split('+')
                            .map(|frame| frame.trim().parse::<u32>())
                            .collect::<Result<_, _>>()
                            .map_err(|_| {
                                format!(
                                    "`anchors={value}` is `nearN`, or frames of the file joined by `+`"
                                )
                            })?,
                    ),
                };
            }
            "nearest" => {
                options.nearest = value.parse().map_err(|_| number())?;
                nearest_said = true;
                if options.nearest == 0 {
                    return Err(format!(
                        "`{named} nearest=` is 1 or more: how many anchors observe a target"
                    ));
                }
            }
            "seed" => options.seed = value.parse().map_err(|_| number())?,
            "exposure" => options.keep_ratio = value.parse().map_err(|_| number())?,
            "patch" => options.patch = value.parse().map_err(|_| number())?,
            _ => {
                return Err(format!(
                    "`{named}` has no `{key}`: it takes anchors, nearest, seed, exposure and patch"
                ))
            }
        }
    }
    if nearest_said && matches!(options.anchors, Anchors::Near(_)) {
        return Err(format!(
            "`{named} nearest=` is for anchors listed as frames (`anchors=0+8+16`): with \
             `anchors=nearN` every frame is observed from the N on each side of it"
        ));
    }
    Ok(options)
}

/// What [`pack`] wrote.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct PackReport {
    pub frames: u32,
    /// The sequence's frames packed, the first and one past the last.
    pub range: [i64; 2],
    pub size: [u32; 2],
    pub bytes: u64,
    pub tensors: Vec<String>,
    /// Each paired reference the file holds ([`Reference::about`]), in the order its `ref_rgb`,
    /// `ref_canonical_xyz` and `ref_mask` hold them.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub refs: Vec<Value>,
    /// The catalog's tensors of Streams A and B a frame does not carry, which the engine has
    /// nothing to fill from.
    pub absent: Vec<String>,
    pub seconds: f64,
    /// Of a held-out file: pixels of its target frames observed from another frame, and not.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unobserved: Option<u64>,
    /// Of each `f16` tensor with any, how many of its numbers are infinite: a number above
    /// 65504, which a half cannot hold, written as infinity.
    pub f16_infinite: BTreeMap<String, u64>,
}

/// The greatest finite value a half float holds.
const F16_MOST: f32 = 65504.0;

/// The tensors of a frame of a file, in the file's order: those of [`Packets::request`], then
/// those of a held-out file.
const PLAIN: [&str; 7] = [
    "direct_radiance",
    "depth",
    "world_xyz",
    "canonical_xyz",
    "normals_cam",
    "motion_fwd",
    "entity_id",
];
/// After `direct_radiance`, where the document asks for light by way of other surfaces: the light
/// that did not come straight from a light, which is then not in `direct_radiance`. A held-out file
/// has none of them, all of its light being in `direct_radiance`: they would show a model of a
/// target frame what it is to make.
const BESIDE: [&str; 4] = [
    "indirect_diffuse",
    "indirect_specular",
    "volume_radiance",
    "sss_radiance",
];
const HELD_OUT: [&str; 9] = [
    "footage_rgb",
    "footage_alpha",
    "precision",
    "anisotropy",
    "residual",
    "obs_count",
    "target_rgb",
    "obs_source_frame",
    "exposure_mask",
];

/// How much room a file leaves for its manifest before its data, and how long a manifest may be.
#[derive(Clone, Copy, Debug)]
struct Limits {
    reserve: u64,
    reserve_per_frame: u64,
    max_manifest: u64,
    /// A test's: the pack panics once this many frames are written.
    #[cfg(test)]
    panic_after: Option<usize>,
}

const LIMITS: Limits = Limits {
    reserve: 64 * 1024,
    reserve_per_frame: 4096,
    max_manifest: kerf_generate_api::kpb2::MAX_MANIFEST_LEN,
    #[cfg(test)]
    panic_after: None,
};

/// Write the frames of `options` of `project` to the `.kpb2` file `out`, each as it is drawn:
/// only the frames a held-out target is observed from are kept meanwhile, and nothing else.
/// The file is written beside `out` under another name and takes its name when whole: a pack
/// that fails leaves what was at `out` as it was. Needs no key and no network.
pub fn pack(
    project: &Project,
    catalog: &Catalog,
    options: &PackOptions,
    out: &Path,
) -> Result<PackReport, String> {
    pack_with(project, catalog, options, out, LIMITS)
}

fn pack_with(
    project: &Project,
    catalog: &Catalog,
    options: &PackOptions,
    out: &Path,
    limits: Limits,
) -> Result<PackReport, String> {
    let mut packets = Packets::new(project, catalog, &options.packets)?;
    let whole = packets.frames();
    let range = options.frames.clone().unwrap_or_else(|| whole.clone());
    if range.start < whole.start || range.end > whole.end || range.end <= range.start {
        return Err(format!(
            "frames {}..{} are not of sequence `{}`: its frames are {}..{}, from the first up to, not with, the last",
            range.start, range.end, packets.sequence.id, whole.start, whole.end
        ));
    }
    let name = out
        .file_name()
        .ok_or_else(|| format!("{} names no file", out.display()))?;
    refuse_to_replace(out)?;
    let partial = Partial {
        path: out.with_file_name(format!(
            ".{}.{}.partial",
            name.to_string_lossy(),
            std::process::id()
        )),
        whole: false,
    };
    let report = write_pack(&mut packets, options, range, &partial.path, limits)?;
    std::fs::rename(&partial.path, out)
        .map_err(|error| format!("cannot write {}: {error}", out.display()))?;
    partial.taken();
    Ok(report)
}

/// The file a pack is written to before it takes its name: removed, as it is dropped, unless it
/// took it, however the pack ended (refused, failed or panicked). One left by a process that was
/// killed stays, named for that process.
struct Partial {
    path: std::path::PathBuf,
    whole: bool,
}

impl Partial {
    fn taken(mut self) {
        self.whole = true;
    }
}

impl Drop for Partial {
    fn drop(&mut self) {
        if !self.whole {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Refused where `out` is something other than an empty file or a `.kpb2` file: a document, a
/// picture or anything else a pack must not write over.
fn refuse_to_replace(out: &Path) -> Result<(), String> {
    let Ok(there) = std::fs::metadata(out) else {
        return Ok(());
    };
    let mut magic = [0u8; 4];
    let is_kpb2 = there.is_file()
        && File::open(out)
            .and_then(|mut file| file.read_exact(&mut magic))
            .is_ok()
        && magic == Kind::File.magic();
    match is_kpb2 || (there.is_file() && there.len() == 0) {
        true => Ok(()),
        false => Err(format!(
            "{} is there and is not a .kpb2 file: a pack writes over a .kpb2 file alone",
            out.display()
        )),
    }
}

/// [`pack`]'s frames of `range` to the file `path`.
fn write_pack(
    packets: &mut Packets,
    options: &PackOptions,
    range: std::ops::Range<i64>,
    path: &Path,
    limits: Limits,
) -> Result<PackReport, String> {
    let started = Instant::now();
    let count = u32::try_from(range.end - range.start)
        .map_err(|_| "too many frames for one file".to_owned())?;
    let size = packets.size();
    let mut names: Vec<&str> = match options.holdout {
        Some(_) => PLAIN.iter().chain(HELD_OUT.iter()).copied().collect(),
        None => PLAIN.to_vec(),
    };
    if options.holdout.is_none() && packets.compositor.has_indirect_light() {
        names.splice(1..1, BESIDE);
    }
    let held = options
        .holdout
        .as_ref()
        .map(|holdout| Holdout::new(holdout, count))
        .transpose()?;
    // A reference of a frame the file holds out would show a model the frame it is to make.
    if let Some(held) = &held {
        let shown = packets.refs.iter().find(|held_ref| {
            u32::try_from(held_ref.ask.frame - range.start)
                .is_ok_and(|index| index < count && held.is_target(index))
        });
        if let Some(shown) = shown {
            return Err(format!(
                "frame {} is held out of this file, and a reference of it would show what a \
                 model is to make of it: take the reference of an anchor frame, or of a frame \
                 the file does not hold",
                shown.ask.frame
            ));
        }
    }
    let mut file = Writing::create(path, &names, count, packets.refs.len(), size, limits)?;
    file.references(&packets.refs)?;
    let names: Vec<&str> = match packets.refs.is_empty() {
        true => names,
        false => names.into_iter().chain(REFERENCE).collect(),
    };
    let mut stream_c: Vec<StreamC> = Vec::with_capacity(count as usize);
    // Refused before the rest are drawn where the frames so far say the manifest will be well
    // past what a reader takes: their Stream C's mean, times the frames, over twice that. Where
    // it is less clear, `Writing::finish` says, by the manifest as it is.
    let mut said_so_far = 0u64;
    let mut fits_in = |stream_c: &[StreamC]| -> Result<(), String> {
        let Some(last) = stream_c.last() else {
            return Ok(());
        };
        said_so_far += serde_json::to_vec(last).map_or(0, |text| text.len() as u64);
        let likely = said_so_far / stream_c.len() as u64 * u64::from(count);
        #[cfg(test)]
        if limits.panic_after == Some(stream_c.len()) {
            panic!("a pack that panics, as a test asks");
        }
        match likely > 2 * limits.max_manifest {
            true => Err(too_long(likely, limits, true)),
            false => Ok(()),
        }
    };
    let (mut observed, mut unobserved) = (0u64, 0u64);
    match &held {
        None => {
            for frame in range.clone() {
                let request = packets.request(frame);
                file.frame(&request.tensors)?;
                stream_c.push(request.stream_c);
                fits_in(&stream_c)?;
            }
        }
        Some(held) => {
            let mut kept: HashMap<u32, Drawn> = HashMap::new();
            let mut fits: HashMap<u32, Fits> = HashMap::new();
            for index in 0..count {
                for needed in held.anchors_of(index).iter().chain(std::iter::once(&index)) {
                    if !kept.contains_key(needed) {
                        let drawn = packets.draw(range.start + i64::from(*needed), false);
                        fits.insert(*needed, fit_meshes(&drawn.seen));
                        kept.insert(*needed, drawn);
                    }
                }
                let target = &kept[&index];
                let mut tensors = Vec::new();
                let observation = if held.is_target(index) {
                    let anchors: Vec<Anchor<'_>> = held
                        .anchors_of(index)
                        .iter()
                        .map(|frame| Anchor {
                            index: *frame,
                            drawn: &kept[frame],
                            fits: &fits[frame],
                        })
                        .collect();
                    let seen = observe(&target.seen, &fits[&index], &anchors);
                    let exposed = held.exposure(index, size);
                    seen.hidden(&exposed)
                } else {
                    Observation::itself(index, &target.seen, &target.rgb, &target.alpha)
                };
                if held.is_target(index) {
                    for source in &observation.source {
                        if *source < 0 {
                            unobserved += 1;
                        } else {
                            observed += 1;
                        }
                    }
                }
                // A target's light is what it observes; an anchor's, its own.
                let light = match held.is_target(index) {
                    true => &observation.rgb,
                    false => &target.rgb,
                };
                tensors.push(radiance("direct_radiance", light, size));
                tensors.extend(packets.geometry(&target.seen));
                tensors.extend(observation.tensors(&target.rgb, size));
                let mut said = packets.stream_c(&target.seen);
                // Which frames a model is to make, and which it is shown as they are.
                let role = if held.is_target(index) {
                    "target"
                } else {
                    "anchor"
                };
                said.extra.insert("role".to_owned(), json!(role));
                stream_c.push(said);
                file.frame(&tensors)?;
                fits_in(&stream_c)?;
                kept.retain(|frame, _| held.needed_after(*frame, index));
                fits.retain(|frame, _| kept.contains_key(frame));
            }
        }
    }
    let absent: Vec<String> = CATALOG
        .iter()
        .filter(|spec| {
            matches!(
                spec.stream,
                kerf_generate_api::posterior::StreamKind::Photometric
                    | kerf_generate_api::posterior::StreamKind::Geometric
            ) && !names.contains(&spec.name)
        })
        .map(|spec| spec.name.to_owned())
        .collect();
    // Each reference, in the order `ref_rgb`, `ref_canonical_xyz` and `ref_mask` hold them.
    let refs: Vec<Value> = packets.refs.iter().map(Reference::about).collect();
    let mut extra = Map::new();
    extra.insert(
        "kerf".to_owned(),
        json!({
            "sequence": packets.sequence.id.as_str(),
            "frames": [range.start, range.end],
            "rate": [packets.sequence.rate.num(), packets.sequence.rate.den()],
            "scale": options.packets.scale,
            "metres_per_frame_height": packets.metres_per_frame_height(),
            "pixels": "a pixel (x, y) is the square from x to x + 1 and y to y + 1. Stream A is the pixel's light. Stream B is of one point: of the pixel's four subsamples (at x + 0.25 or x + 0.75, y + 0.25 or y + 0.75) the one the visibility buffer chose, which a mesh covers; world_xyz is that point, depth its distance along the camera's forward axis. Unprojecting depth through the pixel's centre (x + 0.5, y + 0.5) misses the point by up to about 0.35 of a pixel; which subsample it is, the catalog has no tensor for",
            "sh_basis": "[1, y, z, x, xy, yz, 3z^2 - 1, xz, x^2 - y^2] of the world way the light comes from",
            "entities": packets.entities(),
            "absent": absent,
            "f16_infinite": file.f16_infinite(),
            "measured_on": match options.packets.accel {
                Accel::Never => "cpu",
                _ => "gpu where there is one",
            },
        }),
    );
    if !refs.is_empty() {
        extra["kerf"]["refs"] = json!({
            "held": refs,
            "tensors": "ref_rgb, ref_canonical_xyz and ref_mask hold one [1, H, W, C] a reference, in the order of `held`, not one a frame: each frame's stream_c.paired_refs names every reference by the SHA-256 of those bytes, which a session is sent as slabs",
            "ref_rgb": "the light of the reference's frame: the whole picture, which is direct_radiance of that frame with indirect_diffuse, indirect_specular, volume_radiance and sss_radiance added where the file holds them",
            "ref_canonical_xyz": "canonical_xyz of the reference's frame where ref_mask keeps a pixel, NaN elsewhere: metres on the reference's clip at rest, in the gauge said with it",
            "ref_mask": "255 where the pixel's surface is the reference's clip, has a place at rest, the scene's light covers the pixel whole and every subsample of it is covered; 0 elsewhere",
            "gauge": "rest_box_m is the least and greatest corner of the clip's mesh at rest, in the axes of canonical_xyz; clip_height_m the clip's height at its first frame, which sizes the mesh; both in metres of metres_per_frame_height. Places at rest of two references are one space only where all three agree",
        });
    }
    if let Some(held) = &held {
        extra.insert(
            "holdout".to_owned(),
            json!({
                "exposure_patch_px": held.options.patch,
                "roles": "each frame's stream_c.extra.role: target, made by the model, or anchor, shown it as it is",
                "direct_radiance": "of a target frame, its observation from other frames, as footage_rgb; of an anchor frame, its own light",
                "observation_version": kerf_generate_api::kpb2::HOLDOUT_OBSERVATION_VERSION,
                "weight": "one frame's sight of a surface point weighs w = facing^2 * border / (ahead^2 + 0.05): facing is the cosine between the surface's normal and the way to that frame's camera, ahead is how far the point is along that camera's forward axis in frame heights (not metres, whatever metres_per_frame_height is), and border is 1 inside that frame's picture, falling to 0.25 at its edge over the outer twentieth of each side. Where three or more anchors see a point, one whose colour is further than 0.06 (linear radiance, the distance over R, G and B) from their estimate weighs 0.06 over that distance of its w. It is the weight the texture projection gives a camera's sight of a texel",
                "precision": "the sum of the weights w of the anchors that see the pixel's point; of an anchor frame, the w of its own sight of itself. Finite, above 0 where the pixel is observed and 0 where it is not. An inverse variance of radiance, 1 / radiance^2, in the unit in which a sight of weight 1 has variance 1: the noise of the engine's own pictures is not measured, so it says how well one pixel is known beside another, not an absolute variance. A policy's preserve_observed_min_precision is a threshold on it, and any above 0 up to the least precision of the file holds a model to every observed pixel",
                "footage_rgb": "the mean of the colours of the anchors that see the pixel's point, each by its weight w: sum(w c) / sum(w). Each anchor's colour is that of its one pixel the point falls in. Of an anchor frame, its own colour",
                "residual": "the root of the mean, by the weights before any anchor is weighed down, of the squared distance (over R, G and B together) of the anchors' colours from footage_rgb, in linear radiance; 0 where fewer than two anchors see the point",
                "anisotropy": "G = sum(w J^T J) over the anchors that see the pixel's point, as (g11, g12, g22). J is the 2x2 Jacobian of where the point falls in the anchor's picture, in the anchor's pixels (x right, y down), by where it is in this frame's, in this frame's pixels (x right, y down), the surface taken as its tangent plane at the point; w is the anchor's weight as in precision, so G over precision is the weighted mean of J^T J. Of an anchor frame J is the identity and G is (w, 0, w). An axis along which G is small is one the anchors saw the surface foreshortened or from further off",
                "obs_source_frame": "of the anchors a pixel's colour is fused from, the one that weighs most, the nearest in time of those that weigh the same; -1 where none sees it",
                "observed": "a pixel is observed, of an anchor frame and of a target's anchor alike, only where the meshes cover it whole (the scene's light has alpha 1): footage_alpha is 1 there and 0 elsewhere, where obs_source_frame is -1, obs_count 0, precision 0, anisotropy 0 and footage_rgb 0. A pixel covered in part, at a silhouette, is the light of a surface and of what is behind it, and is not observed",
            }),
        );
    }
    let manifest = Kpb2Manifest {
        frames: count,
        size,
        tensors: Vec::new(),
        stream_c,
        cross_time_holdout: held.as_ref().map(Holdout::manifest),
        extra,
    };
    let f16_infinite = file.f16_infinite();
    let bytes = file.finish(&manifest)?;
    Ok(PackReport {
        frames: count,
        range: [range.start, range.end],
        size,
        bytes,
        tensors: names.iter().map(|name| (*name).to_owned()).collect(),
        refs,
        absent,
        seconds: started.elapsed().as_secs_f64(),
        observed: held.as_ref().map(|_| observed),
        unobserved: held.as_ref().map(|_| unobserved),
        f16_infinite,
    })
}

/// A manifest of `manifest` bytes refused, as the frames so far say it is likely to be (`likely`)
/// or as it is.
fn too_long(manifest: u64, limits: Limits, likely: bool) -> String {
    let is = if likely { "would be about" } else { "is" };
    format!(
        "the file's manifest {is} {manifest} bytes, more than the {} a reader takes: pack fewer frames at a time, splitting the range",
        limits.max_manifest
    )
}

/// A `.kpb2` file written as its frames come: each tensor's place is known from the shapes, so
/// each frame's slice of it is written there and hashed in order, and the manifest, which needs
/// every frame's Stream C and every hash, goes in the room left before the data at the end.
struct Writing {
    file: File,
    tensors: Vec<(String, Dtype, [u32; 4], u64, sha2::Sha256)>,
    /// Where the data starts, as first reserved.
    data_at: u64,
    data_len: u64,
    frames: u32,
    /// How many of `tensors`, the first, hold a slice a frame: the rest are the references'.
    per_frame: usize,
    written: u32,
    limits: Limits,
    /// Of each `f16` tensor, by its place in the file, how many of its numbers are infinite.
    infinite: Vec<u64>,
}

fn round_up(value: u64) -> u64 {
    value.div_ceil(ALIGN) * ALIGN
}

/// How many of the halves `bytes` are, are infinite.
fn infinite_halves(bytes: &[u8]) -> u64 {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .filter(|half| u16::from_le_bytes(**half) & 0x7fff == 0x7c00)
        .count() as u64
}

impl Writing {
    fn create(
        out: &Path,
        names: &[&str],
        frames: u32,
        refs: usize,
        [width, height]: [u32; 2],
        limits: Limits,
    ) -> Result<Self, String> {
        let refs = u32::try_from(refs).map_err(|_| "too many references".to_owned())?;
        // A frame's tensors, each of as many slices as there are frames, then the references',
        // each of as many as there are references.
        let held = names.iter().map(|name| (name, frames)).chain(
            REFERENCE
                .iter()
                .filter(|_| refs > 0)
                .map(|name| (name, refs)),
        );
        // Read too: a manifest longer than the room left moves the data, reading it back.
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(out)
            .map_err(|error| format!("cannot write {}: {error}", out.display()))?;
        let mut tensors = Vec::with_capacity(names.len());
        let mut data_len = 0;
        for (name, slices) in held {
            let spec = tensor_spec(name).expect("a tensor of the catalog");
            let shape = [slices, height, width, spec.channels];
            let length = kerf_generate_api::kpb2::byte_length(spec.dtype, shape)
                .ok_or_else(|| format!("tensor `{name}` is too large"))?;
            tensors.push((
                (*name).to_owned(),
                spec.dtype,
                shape,
                data_len,
                sha2::Sha256::new(),
            ));
            data_len = round_up(data_len + length);
        }
        // Room for the manifest: its tensors, and a few kilobytes a frame of Stream C and holdout.
        let data_at =
            round_up(HEADER_LEN + limits.reserve + u64::from(frames) * limits.reserve_per_frame);
        file.set_len(data_at + data_len)
            .map_err(|error| format!("cannot write {}: {error}", out.display()))?;
        Ok(Self {
            file,
            infinite: vec![0; tensors.len()],
            tensors,
            data_at,
            data_len,
            frames,
            per_frame: names.len(),
            written: 0,
            limits,
        })
    }

    /// The references' tensors, each reference's `[1, H, W, C]` after the one before it.
    fn references(&mut self, refs: &[Reference]) -> Result<(), String> {
        let infinite = &mut self.infinite[self.per_frame..];
        for (slot, ((name, dtype, shape, offset, hash), infinite)) in self.tensors[self.per_frame..]
            .iter_mut()
            .zip(infinite)
            .enumerate()
        {
            let length =
                kerf_generate_api::kpb2::byte_length(*dtype, [1, shape[1], shape[2], shape[3]])
                    .unwrap_or_default();
            self.file
                .seek(SeekFrom::Start(self.data_at + *offset))
                .map_err(|error| error.to_string())?;
            for held in refs {
                let tensor = &held.tensors[slot];
                let bytes = tensor.bytes().unwrap_or_default();
                if tensor.name != *name || bytes.len() as u64 != length {
                    return Err(format!(
                        "the reference of frame {} is not `{name}` of the file",
                        held.ask.frame
                    ));
                }
                self.file
                    .write_all(bytes)
                    .map_err(|error| error.to_string())?;
                hash.update(bytes);
                if *dtype == Dtype::F16 {
                    *infinite += infinite_halves(bytes);
                }
            }
        }
        Ok(())
    }

    /// Of each `f16` tensor with any, how many of its numbers written are infinite.
    fn f16_infinite(&self) -> BTreeMap<String, u64> {
        self.tensors
            .iter()
            .zip(&self.infinite)
            .filter(|(_, count)| **count > 0)
            .map(|((name, ..), count)| (name.clone(), *count))
            .collect()
    }

    /// The next frame's tensors, `[1, H, W, C]` each, in the file's order.
    fn frame(&mut self, tensors: &[PacketTensor]) -> Result<(), String> {
        let wrong = |why: String| format!("frame {}: {why}", self.written);
        if tensors.len() != self.per_frame || self.written >= self.frames {
            return Err(wrong("not the tensors of the file".to_owned()));
        }
        for ((tensor, (name, dtype, shape, offset, hash)), infinite) in tensors
            .iter()
            .zip(&mut self.tensors[..self.per_frame])
            .zip(&mut self.infinite)
        {
            let bytes = tensor
                .bytes()
                .ok_or_else(|| wrong(format!("`{name}` is a slab")))?;
            let length =
                kerf_generate_api::kpb2::byte_length(*dtype, [1, shape[1], shape[2], shape[3]])
                    .unwrap_or_default();
            if tensor.name != *name || tensor.dtype != *dtype || bytes.len() as u64 != length {
                return Err(wrong(format!(
                    "`{}` is not `{name}` of the file",
                    tensor.name
                )));
            }
            self.file
                .seek(SeekFrom::Start(
                    self.data_at + *offset + u64::from(self.written) * length,
                ))
                .and_then(|_| self.file.write_all(bytes))
                .map_err(|error| wrong(error.to_string()))?;
            hash.update(bytes);
            if *dtype == Dtype::F16 {
                *infinite += infinite_halves(bytes);
            }
        }
        self.written += 1;
        Ok(())
    }

    /// Write the header and `manifest`, its tensors filled in; gives back the file's bytes.
    fn finish(mut self, manifest: &Kpb2Manifest) -> Result<u64, String> {
        if self.written != self.frames {
            return Err(format!(
                "{} of {} frames were written",
                self.written, self.frames
            ));
        }
        let entries: Vec<TensorEntry> = self
            .tensors
            .into_iter()
            .map(|(name, dtype, shape, offset, hash)| TensorEntry {
                length: kerf_generate_api::kpb2::byte_length(dtype, shape).unwrap_or_default(),
                name,
                dtype,
                shape,
                offset: Some(offset),
                sha256: Some(
                    kerf_generate_api::Sha256::parse(&hex::encode(hash.finalize()))
                        .expect("a SHA-256 is 64 hex digits"),
                ),
                slab: None,
            })
            .collect();
        let mut manifest = manifest.clone();
        manifest.tensors = entries;
        let value = serde_json::to_value(&manifest).map_err(|error| error.to_string())?;
        let text = serde_json::to_vec(&kerf_protocol::canonical_json(&value))
            .map_err(|error| error.to_string())?;
        let manifest_len = text.len() as u64;
        if manifest_len > self.limits.max_manifest {
            return Err(too_long(manifest_len, self.limits, false));
        }
        let needed = round_up(HEADER_LEN + manifest_len);
        let data_at = if needed > self.data_at {
            shift(&mut self.file, self.data_at, needed, self.data_len)?;
            needed
        } else {
            self.data_at
        };
        let total = data_at + self.data_len;
        let mut header = [0u8; HEADER_LEN as usize];
        header[0..4].copy_from_slice(&Kind::File.magic());
        header[4..8].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        header[8..16].copy_from_slice(&total.to_le_bytes());
        header[16..24].copy_from_slice(&HEADER_LEN.to_le_bytes());
        header[24..32].copy_from_slice(&manifest_len.to_le_bytes());
        header[32..40].copy_from_slice(&data_at.to_le_bytes());
        header[40..48].copy_from_slice(&self.data_len.to_le_bytes());
        self.file
            .seek(SeekFrom::Start(0))
            .and_then(|_| self.file.write_all(&header))
            .and_then(|_| self.file.write_all(&text))
            .and_then(|_| {
                // Zeros up to the data, where a longer manifest of before may have been.
                let gap = data_at - HEADER_LEN - manifest_len;
                std::io::copy(&mut std::io::repeat(0).take(gap), &mut self.file).map(|_| ())
            })
            .and_then(|_| self.file.flush())
            // On the disk before it takes its name.
            .and_then(|_| self.file.sync_all())
            .map_err(|error| error.to_string())?;
        Ok(total)
    }
}

/// Move `len` bytes of `file` at `from` to `to`, a later place, from the end back.
fn shift(file: &mut File, from: u64, to: u64, len: u64) -> Result<(), String> {
    let mut chunk = vec![0u8; 1 << 20];
    let mut left = len;
    file.set_len(to + len).map_err(|error| error.to_string())?;
    while left > 0 {
        let take = left.min(chunk.len() as u64);
        left -= take;
        let part = &mut chunk[..take as usize];
        file.seek(SeekFrom::Start(from + left))
            .and_then(|_| file.read_exact(part))
            .and_then(|_| file.seek(SeekFrom::Start(to + left)))
            .and_then(|_| file.write_all(part))
            .map_err(|error| error.to_string())?;
    }
    Ok(())
}

/// The targets of a held-out file and where each is observed from.
struct Holdout {
    options: HoldoutOptions,
    frames: u32,
    /// Each frame's anchors, nearest first; none for a frame that is no target.
    anchors: Vec<Vec<u32>>,
    /// The last frame that needs each frame drawn.
    last_use: Vec<u32>,
}

impl Holdout {
    fn new(options: &HoldoutOptions, frames: u32) -> Result<Self, String> {
        if !(0.0..=1.0).contains(&options.keep_ratio) {
            return Err(format!(
                "the share of patches kept is from 0 to 1, and {} is not",
                options.keep_ratio
            ));
        }
        if options.patch == 0 {
            return Err("a patch is a pixel or more across".to_owned());
        }
        if options.nearest == 0 {
            return Err(
                "a target is observed from the nearest 1 or more of the frames given".to_owned(),
            );
        }
        let nearest = |frame: u32, of: &mut Vec<u32>| {
            of.sort_by_key(|anchor| (anchor.abs_diff(frame), *anchor));
        };
        let anchors: Vec<Vec<u32>> = match &options.anchors {
            Anchors::Near(reach) => {
                if *reach == 0 || frames < 2 {
                    return Err(
                        "a frame held out is observed from another: at least two frames, and a reach of 1 or more"
                            .to_owned(),
                    );
                }
                (0..frames)
                    .map(|frame| {
                        let mut of: Vec<u32> = (frame.saturating_sub(*reach)
                            ..=frame.saturating_add(*reach).min(frames - 1))
                            .filter(|anchor| *anchor != frame)
                            .collect();
                        nearest(frame, &mut of);
                        of
                    })
                    .collect()
            }
            Anchors::Frames(given) => {
                if let Some(past) = given.iter().find(|anchor| **anchor >= frames) {
                    return Err(format!("anchor {past} is past the file's {frames} frames"));
                }
                if (0..frames).all(|frame| given.contains(&frame)) || given.is_empty() {
                    return Err(
                        "the anchors leave no frame to hold out, or there are none".to_owned()
                    );
                }
                let mut given = given.clone();
                given.sort_unstable();
                given.dedup();
                (0..frames)
                    .map(|frame| {
                        if given.binary_search(&frame).is_ok() {
                            return Vec::new();
                        }
                        let mut of = given.clone();
                        nearest(frame, &mut of);
                        of.truncate(options.nearest as usize);
                        of
                    })
                    .collect()
            }
        };
        let mut last_use: Vec<u32> = (0..frames).collect();
        for (frame, of) in anchors.iter().enumerate() {
            for anchor in of {
                let used = &mut last_use[*anchor as usize];
                *used = (*used).max(frame as u32);
            }
        }
        Ok(Self {
            options: options.clone(),
            frames,
            anchors,
            last_use,
        })
    }

    fn anchors_of(&self, frame: u32) -> &[u32] {
        &self.anchors[frame as usize]
    }

    fn is_target(&self, frame: u32) -> bool {
        !self.anchors[frame as usize].is_empty()
    }

    /// Whether `frame` is needed by a frame after `done`.
    fn needed_after(&self, frame: u32, done: u32) -> bool {
        frame < self.frames && self.last_use[frame as usize] > done
    }

    /// Which pixels of target `frame` the partial exposure leaves: whole patches, each kept
    /// with the chance [`HoldoutOptions::keep_ratio`], by the seed, the frame and the patch alone.
    fn exposure(&self, frame: u32, [width, height]: [u32; 2]) -> Vec<bool> {
        let patch = self.options.patch;
        let keeps = |across: u32, down: u32| {
            let mixed = splitmix(
                splitmix(splitmix(self.options.seed ^ u64::from(frame)) ^ u64::from(across))
                    ^ u64::from(down),
            );
            ((mixed >> 11) as f64) / ((1u64 << 53) as f64) < self.options.keep_ratio
        };
        (0..height)
            .flat_map(|row| (0..width).map(move |column| (column, row)))
            .map(|(column, row)| keeps(column / patch, row / patch))
            .collect()
    }

    fn manifest(&self) -> CrossTimeHoldout {
        CrossTimeHoldout {
            targets: (0..self.frames)
                .filter(|frame| self.is_target(*frame))
                .map(|frame| HoldoutTarget {
                    frame,
                    anchors: self.anchors_of(frame).to_vec(),
                })
                .collect(),
            target_tensor: "target_rgb".to_owned(),
            source_tensor: "obs_source_frame".to_owned(),
            exposure: PartialExposure {
                method: "patches".to_owned(),
                keep_ratio: self.options.keep_ratio,
                seed: self.options.seed,
                mask_tensor: Some("exposure_mask".to_owned()),
            },
            observation_version: kerf_generate_api::kpb2::HOLDOUT_OBSERVATION_VERSION,
        }
    }
}

/// SplitMix64's step: a well-mixed 64 bits of `value`.
fn splitmix(value: u64) -> u64 {
    let mut z = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// How each mesh a frame sees is placed: its places at rest to its places in the world then, a
/// similarity fitted to the pixels that see it (Umeyama), by its clip.
type Fits = HashMap<String, Sim3>;

/// The most pixels of a mesh a fit reads.
const MOST_FITTED: usize = 4096;

/// A mesh's places at rest, and where each is in the world.
type Pairs = (Vec<[f64; 3]>, Vec<[f64; 3]>);

fn fit_meshes(seen: &Seen) -> Fits {
    let mut by_clip: HashMap<&str, Pairs> = HashMap::new();
    for at in 0..seen.pixels() {
        let pixel = seen.pixel(at);
        if let (Some(clip), Some(rest)) = (seen.clip_of(&pixel), pixel.canonical) {
            let (from, to) = by_clip.entry(clip).or_default();
            from.push(rest.map(f64::from));
            to.push(pixel.world.map(f64::from));
        }
    }
    by_clip
        .into_iter()
        .filter_map(|(clip, (from, to))| {
            let step = from.len().div_ceil(MOST_FITTED).max(1);
            let from: Vec<[f64; 3]> = from.into_iter().step_by(step).collect();
            let to: Vec<[f64; 3]> = to.into_iter().step_by(step).collect();
            Sim3::align_points(&from, &to).map(|fit| (clip.to_owned(), fit))
        })
        .collect()
}

/// An anchor frame of a target: its index in the file, as it was drawn, and its meshes' fits.
struct Anchor<'a> {
    index: u32,
    drawn: &'a Drawn,
    fits: &'a Fits,
}

/// What a frame of a held-out file observes, a pixel at a time.
struct Observation {
    /// Linear Rec.709, three floats a pixel, the mean of what was seen by its weights; 0 where
    /// nothing is observed.
    rgb: Vec<f32>,
    /// The frame of the file that weighs most in each pixel's colour; -1 where none.
    source: Vec<i32>,
    count: Vec<u16>,
    residual: Vec<f32>,
    /// `Λ`, the sum of the weights of what was seen; 0 where nothing is observed.
    precision: Vec<f32>,
    /// `G = Σ w JᵀJ` as `(g11, g12, g22)`, three floats a pixel; 0 where nothing is observed.
    metric: Vec<f32>,
    exposed: Vec<bool>,
}

impl Observation {
    /// Of `pixels` pixels, none of them observed.
    fn none(pixels: usize) -> Self {
        Self {
            rgb: vec![0.0; pixels * 3],
            source: vec![-1; pixels],
            count: vec![0; pixels],
            residual: vec![0.0; pixels],
            precision: vec![0.0; pixels],
            metric: vec![0.0; pixels * 3],
            exposed: vec![true; pixels],
        }
    }

    /// An anchor frame, observed as itself where its meshes cover a pixel whole (`alpha` 1). A
    /// pixel they cover in part, at a silhouette, is the light of a surface and of what is
    /// behind it, which is no one surface's light: it is unobserved, as one they do not cover.
    /// It is one sight of itself through its own camera, weighed as an anchor's sight of a
    /// target is: a pixel of it covers one pixel of it, so `J` is the identity and `G` is
    /// `(w, 0, w)`.
    fn itself(frame: u32, seen: &Seen, rgb: &[f32], alpha: &[f32]) -> Self {
        let pixels = alpha.len();
        let view = View::of(seen);
        let mut observed = Self::none(pixels);
        for at in 0..pixels {
            let pixel = seen.pixel(at);
            if alpha[at] != 1.0 || pixel.triangle.is_none() {
                continue;
            }
            let point = pixel.world.map(f64::from);
            let Some(weight) = view
                .project(point)
                .map(|(x, y, ahead)| view.weight(point, view.normal(&pixel), [x, y], ahead) as f32)
                .filter(|weight| *weight > 0.0 && weight.is_finite())
            else {
                continue;
            };
            observed.rgb[at * 3..at * 3 + 3].copy_from_slice(&rgb[at * 3..at * 3 + 3]);
            observed.source[at] = frame as i32;
            observed.count[at] = 1;
            observed.precision[at] = weight;
            observed.metric[at * 3..at * 3 + 3].copy_from_slice(&[weight, 0.0, weight]);
        }
        observed
    }

    /// The same, with every pixel `exposed` does not leave hidden: no observation there.
    fn hidden(mut self, exposed: &[bool]) -> Self {
        for (at, keep) in exposed.iter().enumerate() {
            if !keep {
                self.rgb[at * 3..at * 3 + 3].fill(0.0);
                self.source[at] = -1;
                self.count[at] = 0;
                self.residual[at] = 0.0;
                self.precision[at] = 0.0;
                self.metric[at * 3..at * 3 + 3].fill(0.0);
            }
        }
        self.exposed = exposed.to_vec();
        self
    }

    /// The tensors of a held-out file beside Stream A and B's own, `[1, H, W, C]`, in the file's
    /// order; `truth` is the frame's own colour, for `target_rgb` alone.
    fn tensors(&self, truth: &[f32], size: [u32; 2]) -> Vec<PacketTensor> {
        let seen = |at: usize| self.source[at] >= 0;
        let pixels = self.source.len();
        let alpha: Vec<f32> = (0..pixels)
            .map(|at| if seen(at) { 1.0 } else { 0.0 })
            .collect();
        let count: Vec<i64> = self.count.iter().map(|count| i64::from(*count)).collect();
        let source: Vec<i64> = self
            .source
            .iter()
            .map(|source| i64::from(*source))
            .collect();
        let mask: Vec<i64> = self
            .exposed
            .iter()
            .map(|keep| if *keep { 255 } else { 0 })
            .collect();
        vec![
            radiance("footage_rgb", &self.rgb, size),
            floats("footage_alpha", &alpha, size),
            floats("precision", &self.precision, size),
            floats("anisotropy", &self.metric, size),
            floats("residual", &self.residual, size),
            PacketTensor::integers("obs_count", Dtype::U16, shape(size, 1), &count),
            radiance("target_rgb", truth, size),
            PacketTensor::integers("obs_source_frame", Dtype::I32, shape(size, 1), &source),
            PacketTensor::integers("exposure_mask", Dtype::U8, shape(size, 1), &mask),
        ]
    }
}

/// What `target` (a frame's surfaces, without its colours) observes of `anchors`' colours,
/// nearest anchor first: each surface point it sees, moved to where its mesh has it at the
/// anchor (`fits` of the target and of the anchor), seen through the anchor's camera at the
/// pixel it falls in, and kept where the anchor sees the same point there. What the anchors
/// saw of a point is fused by their weights ([`kerf_geom::epistemic`]), as the texture
/// projection fuses what its cameras saw of a texel. Only the anchors' colours are read: what
/// the target looks like cannot reach what it observes.
fn observe(target: &Seen, fits: &Fits, anchors: &[Anchor<'_>]) -> Observation {
    let pixels = target.pixels();
    let mut observed = Observation::none(pixels);
    let own = View::of(target);
    let views: Vec<(View<'_>, &Anchor<'_>)> = anchors
        .iter()
        .map(|anchor| (View::of(&anchor.drawn.seen), anchor))
        .collect();
    let mut samples: Vec<([f64; 3], f64)> = Vec::with_capacity(anchors.len());
    let mut metrics: Vec<[f64; 3]> = Vec::with_capacity(anchors.len());
    let mut from: Vec<u32> = Vec::with_capacity(anchors.len());
    let mut effective: Vec<f64> = Vec::with_capacity(anchors.len());
    for at in 0..pixels {
        let pixel = target.pixel(at);
        let Some(clip) = target.clip_of(&pixel).filter(|_| pixel.triangle.is_some()) else {
            continue;
        };
        let tangents = own.tangents(&pixel);
        samples.clear();
        metrics.clear();
        from.clear();
        for (view, anchor) in &views {
            if let Some(sight) = view.sees(anchor, clip, &pixel, fits.get(clip), tangents) {
                samples.push((sight.colour.map(f64::from), sight.weight));
                metrics.push(sight.metric);
                from.push(anchor.index);
            }
        }
        let fused = fuse_multiview_huber(&samples, &mut effective);
        let precision = fused.precision as f32;
        // Nothing saw it, or what did weighs less than an `f32` holds: unobserved either way,
        // so that a pixel is observed exactly where its precision is above 0.
        if !(precision > 0.0 && precision.is_finite()) {
            continue;
        }
        let heaviest = (1..effective.len()).fold(0, |heaviest, next| {
            match effective[next] > effective[heaviest] {
                true => next,
                false => heaviest,
            }
        });
        // The tensor is f16: a metric past its greatest finite value is scaled down whole, so
        // that a grazing shading normal writes a long ellipse and never an infinity.
        let mut metric = clamp_metric_f32(accumulate_metric(metrics.iter().copied(), &effective));
        let most = metric.iter().fold(0.0f32, |most, g| most.max(g.abs()));
        if most > F16_MOST {
            metric = metric.map(|g| g * (F16_MOST / most));
        }
        observed.source[at] = from[heaviest] as i32;
        for channel in 0..3 {
            observed.rgb[at * 3 + channel] = fused.rgb[channel] as f32;
        }
        observed.count[at] = samples.len().min(usize::from(u16::MAX)) as u16;
        observed.residual[at] = fused.residual_rms as f32;
        observed.precision[at] = precision;
        observed.metric[at * 3..at * 3 + 3].copy_from_slice(&metric);
    }
    observed
}

/// A frame's camera, and what it sees.
struct View<'a> {
    seen: &'a Seen,
    eye: [f64; 3],
    right: [f64; 3],
    down: [f64; 3],
    forward: [f64; 3],
    /// Focal length, and the picture's middle, in pixels.
    focal: f64,
    centre: [f64; 2],
    /// The same camera of a frame one high, as [`camera_pullback_jacobian`] reads it.
    camera: kerf_geom::place::Camera,
}

/// One anchor's sight of a point a target sees.
struct Sight {
    colour: [f32; 3],
    /// [`footprint_weight`] of the sight.
    weight: f64,
    /// `JᵀJ` as `(g11, g12, g22)`, `J` the anchor's pixels a pixel of the target covers there;
    /// 0 where the target's surface has no tangent plane the anchor's camera can be told of.
    metric: [f64; 3],
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    dot(d, d).sqrt()
}

impl<'a> View<'a> {
    fn of(seen: &'a Seen) -> Self {
        let camera = &seen.scene.camera;
        let aovs = &seen.aovs;
        let aspect = aovs.w as f64 / aovs.h as f64;
        Self {
            seen,
            eye: camera.eye,
            right: camera.right,
            down: camera.down,
            forward: camera.forward,
            focal: camera.focal_norm * aovs.h as f64,
            centre: [aovs.w as f64 / 2.0, aovs.h as f64 / 2.0],
            camera: kerf_geom::place::Camera {
                eye: camera.eye,
                right: camera.right,
                down: camera.down,
                forward: camera.forward,
                focal: camera.focal_norm,
                center: (aspect / 2.0, 0.5),
                height: 1.0,
            },
        }
    }

    /// Where the world's `point` falls in the picture, in pixels, and how far ahead of the eye
    /// it is; none for one not ahead of it.
    fn project(&self, point: [f64; 3]) -> Option<(f64, f64, f64)> {
        let from = [0, 1, 2].map(|k| point[k] - self.eye[k]);
        let ahead = dot(from, self.forward);
        if ahead <= 1e-6 {
            return None;
        }
        Some((
            self.centre[0] + self.focal * dot(from, self.right) / ahead,
            self.centre[1] + self.focal * dot(from, self.down) / ahead,
            ahead,
        ))
    }

    /// The unit normal of the surface `pixel` of this frame shows, in the world: the buffer has
    /// it in the camera's axes.
    fn normal(&self, pixel: &SurfacePixel) -> [f64; 3] {
        let [x, y, z] = pixel.normal.map(f64::from);
        let normal = [0, 1, 2].map(|k| x * self.right[k] + y * self.down[k] + z * self.forward[k]);
        let length = dot(normal, normal).sqrt();
        match length > 0.0 {
            true => normal.map(|value| value / length),
            false => normal,
        }
    }

    /// What this camera's sight of the world's `point` weighs ([`footprint_weight`]), the
    /// surface's unit `normal` there, where it falls in the picture `at`, in pixels, and how
    /// far `ahead` it is. A surface is seen from the side it shows, whichever way its normal
    /// is said.
    fn weight(&self, point: [f64; 3], normal: [f64; 3], at: [f64; 2], ahead: f64) -> f64 {
        let reach = distance(self.eye, point);
        let to_eye = [0, 1, 2].map(|k| (self.eye[k] - point[k]) / reach.max(1e-300));
        let facing = dot(normal, to_eye).abs();
        let (w, h) = (self.seen.aovs.w as f64, self.seen.aovs.h as f64);
        footprint_weight(facing, border_weight(at[0] / w, at[1] / h), ahead)
    }

    /// How the point `pixel` of this frame shows moves in the world as the pixel moves one to
    /// the right and one down, on the surface's tangent plane there
    /// ([`ray_plane_differential`]); none where the camera sees the plane edge on.
    fn tangents(&self, pixel: &SurfacePixel) -> Option<([f64; 3], [f64; 3])> {
        let ahead = f64::from(pixel.depth);
        if !(ahead > 0.0 && ahead.is_finite()) {
            return None;
        }
        let point = pixel.world.map(f64::from);
        // The ray whose length along the camera's forward axis is 1: the point is the eye plus
        // `ahead` of it, and a pixel across moves it by a right over the focal length.
        let ray = [0, 1, 2].map(|k| (point[k] - self.eye[k]) / ahead);
        ray_plane_differential(
            ahead,
            ray,
            self.right.map(|value| value / self.focal),
            self.down.map(|value| value / self.focal),
            self.normal(pixel),
        )
    }

    /// This frame's sight, as `anchor`, of the point of mesh `clip` a target sees at `pixel`,
    /// where this frame sees that point; `fit` is how the target has the mesh placed, and
    /// `tangents` how the point moves in the target's world across a pixel of the target
    /// ([`View::tangents`]).
    fn sees(
        &self,
        anchor: &Anchor<'_>,
        clip: &str,
        pixel: &SurfacePixel,
        fit: Option<&Sim3>,
        tangents: Option<([f64; 3], [f64; 3])>,
    ) -> Option<Sight> {
        let seen = self.seen;
        let here = pixel.world.map(f64::from);
        // Where the point is at the anchor: moved as its mesh moved between the two frames.
        let rest = pixel.canonical.map(|rest| rest.map(f64::from));
        let moved = match (fit, anchor.fits.get(clip)) {
            (Some(now), Some(then)) => Some((now, then)),
            _ => None,
        };
        let there = match (rest, moved) {
            (Some(rest), Some((now, then))) => {
                let (a, b) = (then.apply_point(rest), now.apply_point(rest));
                [0, 1, 2].map(|k| here[k] + a[k] - b[k])
            }
            _ => here,
        };
        let (x, y, ahead) = self.project(there)?;
        let (w, h) = (seen.aovs.w, seen.aovs.h);
        if !(x >= 0.0 && y >= 0.0 && x < w as f64 && y < h as f64) {
            return None;
        }
        let (column, row) = (x as usize, y as usize);
        let hit = seen.aovs.at(column, row);
        // A pixel all of whose subsamples the same mesh covers, as do the pixels beside it: its
        // colour is that mesh's alone.
        if hit.covered != 15 || seen.clip_of(&hit) != Some(clip) {
            return None;
        }
        let beside = [(-1i64, 0i64), (1, 0), (0, -1), (0, 1)];
        for (dx, dy) in beside {
            let (cx, cy) = (column as i64 + dx, row as i64 + dy);
            if cx >= 0 && cy >= 0 && (cx as usize) < w && (cy as usize) < h {
                let next = seen.aovs.at(cx as usize, cy as usize);
                if seen.clip_of(&next) != Some(clip) {
                    return None;
                }
            }
        }
        // As near as a pixel's width there, and a hundredth of the way, either way.
        let footprint = ahead / self.focal;
        let near = 0.01 * ahead + 3.0 * footprint;
        if (f64::from(hit.depth) - ahead).abs() > near {
            return None;
        }
        // The same point of the mesh: the same place at rest where both know it, else the
        // same place in the world.
        let same = match (rest, hit.canonical) {
            (Some(rest), Some(then)) => {
                let per = anchor
                    .fits
                    .get(clip)
                    .map_or(1.0, |fit| fit.scale.max(1e-12));
                distance(rest, then.map(f64::from)) <= near / per
            }
            _ => distance(there, hit.world.map(f64::from)) <= near,
        };
        if !same {
            return None;
        }
        // Its light is the mesh's own, whole: nothing behind it shows through it.
        let drawn = anchor.drawn;
        if drawn.alpha[row * w + column] != 1.0 {
            return None;
        }
        // The surface faces the anchor's camera as the anchor's own buffer says it does there.
        let weight = self.weight(there, self.normal(&hit), [x, y], ahead);
        if !(weight > 0.0 && weight.is_finite()) {
            return None;
        }
        // The target's tangents, turned and scaled as the mesh was between the two frames.
        let metric = tangents
            .map(|(across, down)| match moved {
                Some((now, then)) => {
                    let back = now.inverse();
                    (
                        then.apply_vec(back.apply_vec(across)),
                        then.apply_vec(back.apply_vec(down)),
                    )
                }
                None => (across, down),
            })
            .and_then(|(across, down)| {
                camera_pullback_jacobian(
                    &self.camera,
                    there,
                    across,
                    down,
                    (w, h),
                    (1, 1),
                    w as f64 / h as f64,
                )
            })
            .map_or([0.0; 3], metric_from_jacobian);
        let at = (row * w + column) * 3;
        Some(Sight {
            colour: [drawn.rgb[at], drawn.rgb[at + 1], drawn.rgb[at + 2]],
            weight,
            metric,
        })
    }
}

#[cfg(test)]
mod tests;
