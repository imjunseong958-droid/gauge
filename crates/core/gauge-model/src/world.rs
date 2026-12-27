//! What a sequence that holds a 4D world keeps of it beyond what its clips say.
//!
//! A world is the camera, light and object clips of a sequence. The clips say everything that
//! renders. The world block ([`World`], `world` under a sequence in a document) says what an
//! author of the world needs to edit it again and no clip can say: the camera's keys before
//! the edit on top of them, each object's track before its edits, a parent that carries
//! nothing while it does not show, the lights written for a world that had none, and the
//! world's exact rate and length where the sequence's clock rounds them. Nothing of it renders.
//!
//! A world's canonical Layer-1 spatial frame is Right-Handed Y-up in SI meters ($SE(3)$,
//! [`SpatialFrame::MetricYUp`]) together with optional multirate `Flicks` clock strata
//! ([`MultirateClockStrata`]) and declarative Exterior-GENERIC [`PhysicsSystem`]. Legacy `gauge 1`
//! documents without `frame=metric_y_up` keep [`SpatialFrame::LegacyFrameHeightsYDown`] (`x`
//! right, `y` down, `z` away in frame heights), with [`place_in_world`] and [`place_in_document`]
//! converting clip-width `x` into frame heights at the legacy boundary.
//! A camera key's numbers are a lens's own (`x y z pan tilt roll fov`), as a camera clip says
//! them, not a place.

mod output;

pub use gauge_spacetime::physics;
pub use output::{
    ObserverCut, OutputEdit, OutputGraph, OutputKernelOp, OutputOverlay, OverlayKind, OverlayStage,
};

pub use physics::{
    evaluate_annotation_at_flicks, minimum_jerk_ease, solve_cubic_bezier_easing,
    AnnotationInterpolation, AnnotationOrigin, AnnotationTable, AnnotationValue,
    BezierAnnotationKey, ColliderDecl, ControlAnnotation, DiracCouplingKind, DiracPortDecl,
    EmitterDecl, EmitterKind, EvaluatedAnnotation, FluidAdvectionDecl, FluidMultiphaseDecl,
    FluidTurbulenceDecl, LightDecl, LightKind, MediaSourceDecl, MediaSourceKind, MpmIntegratorDecl,
    MpmMaterialDecl, MultirateClockStrata, PhysicsDomainSpec, PhysicsSystem, SensorDecl,
    SensorKind, SpatialFrame, ToricFramingDecl, VisualMeshProps,
};

use sha2::{Digest, Sha256};

use crate::clock::ClockMorphism;
use crate::id::Id;
use crate::model::{Clip, Content};
use crate::value::{Param, Value};

/// What a clip is to the world it is in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum EntityRole {
    /// A thing in the world, in front of its environment: what a picture of the background
    /// alone leaves out.
    #[default]
    Foreground,
    /// The world's surroundings as geometry in depth, a room or a sky dome: part of the
    /// background.
    EnvironmentShell,
    /// A flat picture behind the world: part of the background.
    BackdropPlate,
}

impl EntityRole {
    pub const ALL: [Self; 3] = [
        Self::Foreground,
        Self::EnvironmentShell,
        Self::BackdropPlate,
    ];

    /// The word a document writes it with (`role=shell`).
    pub const fn id(self) -> &'static str {
        match self {
            Self::Foreground => "foreground",
            Self::EnvironmentShell => "shell",
            Self::BackdropPlate => "plate",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|role| role.id() == id)
    }

    /// Whether it is part of the world's background: drawn in a picture of the background
    /// alone.
    pub const fn is_background(self) -> bool {
        !matches!(self, Self::Foreground)
    }

    /// The role of a new clip that is given none, however it is made (a document's line, an
    /// edit's `insert` or `overwrite`, a program): a mesh named as an environment shell was
    /// before roles ([`LEGACY_SHELL_PREFIX`]) is one, and any other clip is a thing in front.
    /// So a document or a script of before means what it meant.
    pub fn unsaid(id: &str, content: &Content) -> Self {
        if is_mesh(content) && id.starts_with(LEGACY_SHELL_PREFIX) {
            Self::EnvironmentShell
        } else {
            Self::Foreground
        }
    }
}

fn is_mesh(content: &Content) -> bool {
    matches!(content, Content::Generator { fx, .. } if fx.as_str() == "mesh")
}

/// What a clip is to the simulation of the world it is in (`physics=cloth`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Physics {
    /// No part of it: it is where its own numbers put it.
    #[default]
    None,
    /// A rigid body the simulation moves.
    Dynamic,
    /// A rigid body that stays where it is, for the others to meet.
    Static,
    /// A sheet of cloth.
    Cloth,
}

impl Physics {
    pub const ALL: [Self; 4] = [Self::None, Self::Dynamic, Self::Static, Self::Cloth];

    /// The word a document writes it with.
    pub const fn id(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Dynamic => "dynamic",
            Self::Static => "static",
            Self::Cloth => "cloth",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|physics| physics.id() == id)
    }

    /// Whether what it is at one time takes what it was before: a body the simulation moves,
    /// and a cloth. A body that stays is the same at every time.
    pub const fn carries_state(self) -> bool {
        matches!(self, Self::Dynamic | Self::Cloth)
    }
}

impl Clip {
    /// What it is to its sequence's simulation. Everything that asks reads it here: a clip
    /// that says nothing is no part of it.
    pub fn physics(&self) -> Physics {
        match self.props.get("physics") {
            Some(Param::Static(Value::Enum(word))) => Physics::from_id(word).unwrap_or_default(),
            _ => Physics::None,
        }
    }

    /// Whether the simulation carries it from each time to the next, as the compositor runs
    /// it: a body in depth that it moves, or a mesh of cloth. What such a clip is at one time
    /// takes every time before it, so nothing of it is known from that time alone.
    pub fn simulated_through_time(&self) -> bool {
        match self.physics() {
            Physics::Dynamic => self.in_depth(),
            Physics::Cloth => is_mesh(&self.content),
            Physics::None | Physics::Static => false,
        }
    }
}

/// The id a mesh clip of an environment shell was named by before clips had a role: `bg_shell`,
/// or any id that starts with it. A document that writes no role for such a clip means a shell.
pub const LEGACY_SHELL_PREFIX: &str = "bg_shell";

/// What a world keeps that its clips do not say, plus canonical Layer-1 spatial frame,
/// multirate `Flicks` clock strata, declarative Layer-P [`PhysicsSystem`], and thin functional
/// Layer-E [`OutputGraph`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct World {
    /// Coordinate basis and length unit of this world (defaults to canonical [`SpatialFrame::MetricYUp`]
    /// in Right-Handed Y-up SI meters; legacy `gauge 1` documents write `frame=legacy_y_down`).
    pub frame: SpatialFrame,
    /// Optional multirate `Flicks` clock strata unifying optical, macro mechanics, acoustic, and
    /// micro chip/EM scheduling on exact integer flick divisors.
    pub clock_strata: Option<Box<MultirateClockStrata>>,
    /// Optional declarative Exterior-GENERIC multi-physics system (domains, Dirac ports, sensors,
    /// emitters, lights, media sources, annotations) shared across `CompiledWorldsheet` and `SimEnv`.
    pub physics: Option<Box<PhysicsSystem>>,
    /// Optional thin Layer-E post-observer view and finishing DAG (observer cuts, optical/audio
    /// finishing kernels, screen-space overlays) with strictly zero feedback into Layer P.
    pub output: Option<Box<OutputGraph>>,
    /// The world's exact frame rate, where the sequence's rate is not it.
    pub fps: Option<f64>,
    /// The world's exact length in seconds, where its clips' length in frames is not it.
    pub seconds: Option<f64>,
    /// The camera's keys before the edit on top of them, in order of time. The camera clip
    /// says the keys with the edit; none here means the camera has no edit.
    pub base_camera: Vec<LensKey>,
    /// The lights an author wrote on its own for a world that has no light of its own, in the
    /// order it wrote them, each with what it said of it then: a light the document has changed
    /// since is the world's own.
    pub auto_lights: Vec<AutoLight>,
    /// The order of the world's lights, where the document's order of their clips is not it.
    pub light_order: Vec<Id>,
    /// The order of the world's objects, where the document's order of their clips is not it.
    pub object_order: Vec<Id>,
    /// What the world keeps of each of its objects, by the id of the object's clip.
    pub entities: Vec<Entity>,
}

impl World {
    /// Construct a new canonical Layer-1 world in Right-Handed Y-up SI meters ($SE(3)$).
    pub fn metric_y_up() -> Self {
        Self {
            frame: SpatialFrame::MetricYUp,
            clock_strata: Some(Box::new(MultirateClockStrata::default())),
            ..Self::default()
        }
    }

    /// Ensure this world carries a declarative Layer-P [`PhysicsSystem`] and return a mutable
    /// reference to it.
    pub fn physics_mut(&mut self) -> &mut PhysicsSystem {
        self.physics
            .get_or_insert_with(|| Box::new(PhysicsSystem::default()))
    }

    /// Ensure this world carries a thin Layer-E [`OutputGraph`] and return a mutable reference.
    pub fn output_mut(&mut self) -> &mut OutputGraph {
        self.output
            .get_or_insert_with(|| Box::new(OutputGraph::default()))
    }

    /// Register or replace a Layer-P [`PhysicsDomainSpec`] EPHS box by its domain `id`.
    pub fn add_domain(&mut self, domain: PhysicsDomainSpec) -> &mut Self {
        let physics = self.physics_mut();
        if let Some(existing) = physics
            .domains
            .iter_mut()
            .find(|existing| existing.id() == domain.id())
        {
            *existing = domain;
        } else {
            physics.domains.push(domain);
        }
        self
    }

    /// Append a Post-DAW [`ControlAnnotation`] stream record to this world's [`PhysicsSystem`].
    pub fn annotate(&mut self, annotation: ControlAnnotation) -> &mut Self {
        self.physics_mut().annotations.push(annotation);
        self
    }

    /// Register or replace a 5-Atom Port-Hamiltonian [`PhysicsDomainSpec::AcousticBody`] domain.
    pub fn add_acoustic_body(
        &mut self,
        id: impl Into<String>,
        pose: physics::Se3,
        graph_json: impl Into<String>,
        material: impl Into<String>,
    ) -> &mut Self {
        self.add_domain(PhysicsDomainSpec::AcousticBody {
            id: id.into(),
            pose,
            graph_json: graph_json.into(),
            material: material.into(),
        })
    }

    /// Register or replace a 5-Atom Port-Hamiltonian [`PhysicsDomainSpec::AnalogCircuit`] domain.
    pub fn add_circuit(
        &mut self,
        id: impl Into<String>,
        pose: physics::Se3,
        graph_json: impl Into<String>,
    ) -> &mut Self {
        self.add_domain(PhysicsDomainSpec::AnalogCircuit {
            id: id.into(),
            pose,
            graph_json: graph_json.into(),
        })
    }

    /// Register or replace a Layer-P [`PhysicsDomainSpec::VisualMesh`] geometry/environment domain.
    pub fn add_visual_mesh(
        &mut self,
        id: impl Into<String>,
        pose: physics::Se3,
        asset_path: Option<String>,
        geo_graph: Option<physics::GeoGraphSpec>,
        is_environment_shell: bool,
    ) -> &mut Self {
        self.add_domain(PhysicsDomainSpec::VisualMesh {
            id: id.into(),
            asset_path,
            geo_graph,
            pose,
            scale: [1.0, 1.0, 1.0],
            is_environment_shell,
            material_override: None,
            props: None,
        })
    }

    /// Register or replace a Layer-P physically-based [`LightDecl`] by `id`.
    pub fn add_light(&mut self, light: LightDecl) -> &mut Self {
        let lights = &mut self.physics_mut().lights;
        if let Some(existing) = lights.iter_mut().find(|l| l.id == light.id) {
            *existing = light;
        } else {
            lights.push(light);
        }
        self
    }

    /// Register or replace an in-world Layer-P [`MediaSourceDecl`] by `id`.
    pub fn add_media_source(&mut self, source: MediaSourceDecl) -> &mut Self {
        let sources = &mut self.physics_mut().media_sources;
        if let Some(existing) = sources.iter_mut().find(|s| s.id == source.id) {
            *existing = source;
        } else {
            sources.push(source);
        }
        self
    }

    /// Register or replace a Layer-E [`ObserverCut`] in this world's [`OutputGraph`] by `id`.
    pub fn add_observer_cut(&mut self, cut: ObserverCut) -> &mut Self {
        let cuts = &mut self.output_mut().cuts;
        if let Some(existing) = cuts.iter_mut().find(|c| c.id == cut.id) {
            *existing = cut;
        } else {
            cuts.push(cut);
        }
        self
    }

    /// Register or replace a Layer-E optical finishing kernel [`OutputKernelOp`] by `id`.
    pub fn add_optical_op(&mut self, op: OutputKernelOp) -> &mut Self {
        let ops = &mut self.output_mut().optical_ops;
        if let Some(existing) = ops.iter_mut().find(|o| o.id == op.id) {
            *existing = op;
        } else {
            ops.push(op);
        }
        self
    }

    /// Register or replace a Layer-E audio finishing kernel [`OutputKernelOp`] by `id`.
    pub fn add_audio_op(&mut self, op: OutputKernelOp) -> &mut Self {
        let ops = &mut self.output_mut().audio_ops;
        if let Some(existing) = ops.iter_mut().find(|o| o.id == op.id) {
            *existing = op;
        } else {
            ops.push(op);
        }
        self
    }

    /// Register or replace a Layer-E screen-space [`OutputOverlay`] by `id`.
    pub fn add_overlay(&mut self, overlay: OutputOverlay) -> &mut Self {
        let overlays = &mut self.output_mut().overlays;
        if let Some(existing) = overlays.iter_mut().find(|o| o.id == overlay.id) {
            *existing = overlay;
        } else {
            overlays.push(overlay);
        }
        self
    }

    /// Total duration spanned by this world in exact integer Flicks: maximum of Layer-E
    /// [`OutputGraph::duration_flicks`] and declared `seconds` (when positive and finite).
    pub fn duration_flicks(&self) -> i64 {
        let out_f = self
            .output
            .as_deref()
            .map_or(0, OutputGraph::duration_flicks);
        let sec_f = self
            .seconds
            .filter(|s| s.is_finite() && *s > 0.0)
            .map_or(0, |s| {
                (s * crate::time::FLICKS_PER_SECOND as f64).round() as i64
            });
        out_f.max(sec_f).max(0)
    }

    /// Resolve all relative asset file paths stored across Layer-P physics declarations, Layer-E
    /// [`OutputGraph`], and legacy auto-lights.
    pub fn resolve_paths(&mut self, resolve: &mut impl FnMut(&mut String)) {
        self.resolve_paths_skipping_media(resolve, |_| false);
    }

    pub(crate) fn resolve_paths_skipping_media(
        &mut self,
        resolve: &mut impl FnMut(&mut String),
        is_media_id: impl Fn(&str) -> bool,
    ) {
        for light in &mut self.auto_lights {
            if let Some(said) = &mut light.said
                && let Some(image) = &mut said.image
            {
                resolve(image);
            }
        }
        if let Some(phys) = self.physics.as_deref_mut() {
            for dom in &mut phys.domains {
                if let PhysicsDomainSpec::VisualMesh {
                    asset_path: Some(p),
                    ..
                } = dom
                {
                    resolve(p);
                }
            }
            for light in &mut phys.lights {
                if let Some(p) = &mut light.environment_path {
                    resolve(p);
                }
            }
            for ms in &mut phys.media_sources {
                if !is_media_id(ms.media_path.as_str()) {
                    resolve(&mut ms.media_path);
                }
            }
        }
        if let Some(out) = self.output.as_deref_mut() {
            out.resolve_paths(resolve);
        }
    }

    /// Pure Layer-P deterministic SHA-256 digest over spatial frame, clock strata, timing, and
    /// [`PhysicsSystem`]. Strictly invariant under any Layer-E [`OutputGraph`] mutation.
    pub fn physics_digest(&self) -> [u8; 32] {
        let mut h = WorldDigest::new(b"gauge.world.layer_p.v2");
        h.str(self.frame.id());
        match &self.clock_strata {
            Some(s) => {
                h.u8(1);
                h.u32(s.optical_hz);
                h.u32(s.macro_hz);
                h.u32(s.acoustic_hz);
                h.opt_u32(s.micro_hz);
            }
            None => h.u8(0),
        }
        h.opt_f64(self.fps);
        h.opt_f64(self.seconds);
        match &self.physics {
            Some(p) => {
                h.u8(1);
                hash_physics_system(&mut h, p);
            }
            None => h.u8(0),
        }
        h.finish()
    }

    /// Pure Layer-E deterministic SHA-256 digest over [`OutputGraph`] only.
    pub fn output_digest(&self) -> [u8; 32] {
        let mut h = WorldDigest::new(b"gauge.world.layer_e.v2");
        match &self.output {
            Some(o) => {
                h.u8(1);
                hash_output_graph(&mut h, o);
            }
            None => h.u8(0),
        }
        h.finish()
    }

    /// Deterministic domain-separated SHA-256 structural digest over every Layer-P and Layer-E
    /// field of this [`World`], independent of Rust `Debug` formatting and canonicalizing `-0.0`.
    pub fn structural_digest(&self) -> [u8; 32] {
        let mut h = WorldDigest::new(b"gauge.world.structural.v2");
        h.str(self.frame.id());
        match &self.clock_strata {
            Some(s) => {
                h.u8(1);
                h.u32(s.optical_hz);
                h.u32(s.macro_hz);
                h.u32(s.acoustic_hz);
                h.opt_u32(s.micro_hz);
            }
            None => h.u8(0),
        }
        match &self.physics {
            Some(p) => {
                h.u8(1);
                hash_physics_system(&mut h, p);
            }
            None => h.u8(0),
        }
        match &self.output {
            Some(o) => {
                h.u8(1);
                hash_output_graph(&mut h, o);
            }
            None => h.u8(0),
        }
        h.opt_f64(self.fps);
        h.opt_f64(self.seconds);
        h.usize(self.base_camera.len());
        for k in &self.base_camera {
            h.f64(k.t);
            for v in k.lens() {
                h.f64(v);
            }
        }
        h.usize(self.auto_lights.len());
        for l in &self.auto_lights {
            h.str(l.id.as_str());
            match &l.said {
                Some(s) => {
                    h.u8(1);
                    h.str(&s.kind);
                    h.f64_arr(&s.at);
                    h.str(&s.color);
                    h.f64(s.intensity);
                    h.f64(s.shadow);
                    h.opt_f64(s.size);
                    h.opt_str(s.image.as_deref());
                    match &s.sh {
                        Some(sh) => {
                            h.u8(1);
                            h.f64_arr(sh);
                        }
                        None => h.u8(0),
                    }
                }
                None => h.u8(0),
            }
        }
        h.usize(self.light_order.len());
        for id in &self.light_order {
            h.str(id.as_str());
        }
        h.usize(self.object_order.len());
        for id in &self.object_order {
            h.str(id.as_str());
        }
        h.usize(self.entities.len());
        for e in &self.entities {
            h.str(e.id.as_str());
            match e.retime {
                Some(r) => {
                    h.u8(1);
                    h.f64_arr(&r);
                }
                None => h.u8(0),
            }
            match &e.parent {
                None => h.u8(0),
                Some(None) => h.u8(1),
                Some(Some(pid)) => {
                    h.u8(2);
                    h.str(pid.as_str());
                }
            }
            for opt_v in [e.mid, e.min, e.max] {
                match opt_v {
                    Some(v) => {
                        h.u8(1);
                        h.f64_arr(&v);
                    }
                    None => h.u8(0),
                }
            }
            h.usize(e.base.len());
            for pk in &e.base {
                h.f64(pk.t);
                h.f64_arr(&pk.at);
                match pk.turn {
                    Some(t) => {
                        h.u8(1);
                        h.f64_arr(&t);
                    }
                    None => h.u8(0),
                }
                match pk.q {
                    Some(q) => {
                        h.u8(1);
                        h.f64_arr(&q);
                    }
                    None => h.u8(0),
                }
            }
            for kv in [&e.has, &e.said] {
                h.usize(kv.len());
                for (k, v) in kv {
                    h.str(k);
                    match v {
                        Said::None => h.u8(0),
                        Said::Bool(b) => {
                            h.u8(1);
                            h.bool(*b);
                        }
                        Said::Number(n) => {
                            h.u8(2);
                            h.f64(*n);
                        }
                        Said::Text(t) => {
                            h.u8(3);
                            h.str(t);
                        }
                    }
                }
            }
        }
        h.finish()
    }

    pub fn entity(&self, id: &str) -> Option<&Entity> {
        self.entities.iter().find(|entity| entity.id == id)
    }

    /// Each clip id it names, as one to rename: what renames a clip renames it here too.
    pub fn ids_mut(&mut self) -> impl Iterator<Item = &mut Id> {
        let lights = self.auto_lights.iter_mut().map(|light| &mut light.id);
        let entities = self.entities.iter_mut().flat_map(|entity| {
            let Entity { id, parent, .. } = entity;
            std::iter::once(id).chain(parent.iter_mut().flatten())
        });
        lights
            .chain(self.light_order.iter_mut())
            .chain(self.object_order.iter_mut())
            .chain(entities)
    }

    /// The clips it keeps something of: its objects, the parents it keeps for them, and those
    /// its orders name. The lights it wrote itself are not among them: they are named as
    /// they were written, a deleted one too.
    pub fn clips_kept(&self) -> impl Iterator<Item = &Id> {
        self.entities
            .iter()
            .flat_map(|entity| std::iter::once(&entity.id).chain(entity.parent.iter().flatten()))
            .chain(&self.light_order)
            .chain(&self.object_order)
    }

    /// Forget every clip it keeps something of that is not `live` ([`World::forget`]).
    pub fn keep_live(&mut self, live: impl Fn(&Id) -> bool) {
        let gone: Vec<Id> = self.clips_kept().filter(|id| !live(id)).cloned().collect();
        for id in &gone {
            self.forget(id);
        }
    }

    /// Keep for the clip `tail`, cut off the end of the clip `head`, what it keeps of `head`:
    /// the tail is the same thing of the world for the rest of its time, and comes right after
    /// it in the world's order. The lights it wrote itself are as they were written.
    pub fn split(&mut self, head: &Id, tail: &Id) {
        if let Some(kept) = self.entity(head.as_str()).cloned() {
            self.entities.push(Entity {
                id: tail.clone(),
                ..kept
            });
        }
        for order in [&mut self.light_order, &mut self.object_order] {
            if let Some(at) = order.iter().position(|id| id == head) {
                order.insert(at + 1, tail.clone());
            }
        }
    }

    /// Forget what it keeps of the clip `id`, which no longer exists, as a parent too: a clip
    /// no longer moves with one that is gone. The lights it wrote itself are as they were
    /// written: that one of them is gone is what makes the rest the world's own.
    pub fn forget(&mut self, id: &Id) {
        self.entities.retain(|entity| entity.id != *id);
        for entity in &mut self.entities {
            if matches!(&entity.parent, Some(Some(parent)) if parent == id) {
                entity.parent = None;
            }
        }
        self.light_order.retain(|light| light != id);
        self.object_order.retain(|object| object != id);
    }
}

/// A camera key as a camera clip says it: when, in seconds of the world, and the lens's numbers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LensKey {
    pub t: f64,
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub pan: f64,
    pub tilt: f64,
    pub roll: f64,
    pub fov: f64,
}

impl LensKey {
    /// Its numbers in the order `x y z pan tilt roll fov`.
    pub const fn lens(&self) -> [f64; 7] {
        [
            self.x, self.y, self.z, self.pan, self.tilt, self.roll, self.fov,
        ]
    }
}

/// A light written on its own, and what it was written as.
#[derive(Clone, Debug, PartialEq)]
pub struct AutoLight {
    pub id: Id,
    /// What its clip said when it was written; none where that was not kept.
    pub said: Option<LightSaid>,
}

/// A light as it was written, in full.
#[derive(Clone, Debug, PartialEq)]
pub struct LightSaid {
    pub kind: String,
    /// Its place in the world, or the way it shines for one that shines one way.
    pub at: [f64; 3],
    pub color: String,
    pub intensity: f64,
    pub shadow: f64,
    pub size: Option<f64>,
    pub image: Option<String>,
    /// A light probe's coefficients.
    pub sh: Option<Vec<f64>>,
}

/// What a world keeps of one object.
#[derive(Clone, Debug, PartialEq)]
pub struct Entity {
    /// The object's clip.
    pub id: Id,
    /// How the object's own time runs from the world's: its time is the world's times the
    /// first, plus the second.
    pub retime: Option<[f64; 2]>,
    /// The object's parent where its clip does not name it, as for a parent that does not
    /// show and so carries nothing; `Some(None)` where it has none though its clip names one.
    pub parent: Option<Option<Id>>,
    /// Its middle, and the corners of the box it fills, in the world.
    pub mid: Option<[f64; 3]>,
    pub min: Option<[f64; 3]>,
    pub max: Option<[f64; 3]>,
    /// The track it is held to before its edits, in order of time. Empty where its clip's
    /// own keys are that track.
    pub base: Vec<PoseKey>,
    /// What the object has that its clip does not say, by name, in the order written.
    pub has: Vec<(String, Said)>,
    /// What its clip said of those when they were kept: each is the object's only while its
    /// clip still says that.
    pub said: Vec<(String, Said)>,
}

impl Entity {
    pub fn new(id: Id) -> Self {
        Self {
            id,
            retime: None,
            parent: None,
            mid: None,
            min: None,
            max: None,
            base: Vec::new(),
            has: Vec::new(),
            said: Vec::new(),
        }
    }
}

/// The clock an object's `retime` ([`Entity::retime`]) gives it from its world's, in seconds:
/// its scale, then its offset, and the world's own where it has none.
pub fn retimed(retime: Option<[f64; 2]>) -> ClockMorphism<'static> {
    let [scale, offset] = retime.unwrap_or([1.0, 0.0]);
    ClockMorphism::scaled(scale).then(ClockMorphism::shifted(offset))
}

/// A pose of a track: when, in seconds of the object's own time, where, and how it is turned.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoseKey {
    pub t: f64,
    /// Where, in the world.
    pub at: [f64; 3],
    /// The turn as an author writes it: degrees about `x`, `y` and `z`, applied `y`, `x`, `z`.
    pub turn: Option<[f64; 3]>,
    /// The same turn as the unit quaternion `x y z w` it comes to, as it was written beside it.
    pub q: Option<[f64; 4]>,
}

/// One value a world keeps of an object.
#[derive(Clone, Debug, PartialEq)]
pub enum Said {
    None,
    Bool(bool),
    Number(f64),
    Text(String),
}

/// A place a document's clip writes, `x` in frame widths, as a place in its world, in frame
/// heights each way. `aspect` is how many frame heights a frame width is.
pub fn place_in_world([x, y, z]: [f64; 3], aspect: f64) -> [f64; 3] {
    [x * aspect, y, z]
}

/// A place in a world as a document's clip writes it: the inverse of [`place_in_world`].
pub fn place_in_document([x, y, z]: [f64; 3], aspect: f64) -> [f64; 3] {
    [x / aspect, y, z]
}

struct WorldDigest(Sha256);

impl WorldDigest {
    fn new(domain: &[u8]) -> Self {
        let mut h = Sha256::new();
        h.update(domain);
        h.update([0u8]);
        Self(h)
    }

    fn u8(&mut self, v: u8) {
        self.0.update([v]);
    }
    fn bool(&mut self, v: bool) {
        self.u8(u8::from(v));
    }
    fn u16(&mut self, v: u16) {
        self.0.update(v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.0.update(v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.update(v.to_le_bytes());
    }
    fn i32(&mut self, v: i32) {
        self.0.update(v.to_le_bytes());
    }
    fn i64(&mut self, v: i64) {
        self.0.update(v.to_le_bytes());
    }
    fn bytes(&mut self, b: &[u8]) {
        self.0.update(b);
    }
    fn usize(&mut self, v: usize) {
        self.u64(v as u64);
    }
    fn f32(&mut self, v: f32) {
        let bits = if v == 0.0 {
            0.0_f32.to_bits()
        } else {
            v.to_bits()
        };
        self.0.update(bits.to_le_bytes());
    }
    fn f64(&mut self, v: f64) {
        let bits = if v == 0.0 {
            0.0_f64.to_bits()
        } else {
            v.to_bits()
        };
        self.0.update(bits.to_le_bytes());
    }
    fn f64_arr(&mut self, vs: &[f64]) {
        self.usize(vs.len());
        for &v in vs {
            self.f64(v);
        }
    }
    fn str(&mut self, s: &str) {
        self.usize(s.len());
        self.0.update(s.as_bytes());
    }
    fn opt_str(&mut self, s: Option<&str>) {
        match s {
            Some(v) => {
                self.u8(1);
                self.str(v);
            }
            None => self.u8(0),
        }
    }
    fn opt_u32(&mut self, v: Option<u32>) {
        match v {
            Some(x) => {
                self.u8(1);
                self.u32(x);
            }
            None => self.u8(0),
        }
    }
    fn opt_f64(&mut self, v: Option<f64>) {
        match v {
            Some(x) => {
                self.u8(1);
                self.f64(x);
            }
            None => self.u8(0),
        }
    }
    fn opt_i64(&mut self, v: Option<i64>) {
        match v {
            Some(x) => {
                self.u8(1);
                self.i64(x);
            }
            None => self.u8(0),
        }
    }
    fn se3(&mut self, p: &physics::Se3) {
        self.f64_arr(&p.trans);
        self.f64_arr(&[p.rot.w, p.rot.x, p.rot.y, p.rot.z]);
    }
    fn finish(self) -> [u8; 32] {
        self.0.finalize().into()
    }
}

fn hash_physics_system(h: &mut WorldDigest, p: &PhysicsSystem) {
    h.f64_arr(&p.gravity);
    h.opt_f64(p.ground_y);
    h.u32(p.substeps);
    h.usize(p.domains.len());
    for d in &p.domains {
        hash_physics_domain(h, d);
    }
    h.usize(p.ports.len());
    for port in &p.ports {
        h.str(&port.id);
        h.str(&port.endpoint_a);
        h.str(&port.endpoint_b);
        h.str(port.kind.id());
        h.f64(port.z0_impedance);
        h.opt_u32(port.multirate_substeps);
    }
    h.usize(p.sensors.len());
    for s in &p.sensors {
        h.str(&s.id);
        h.str(s.kind.id());
        h.se3(&s.pose);
        h.opt_str(s.mount_domain.as_deref());
        h.opt_u32(s.width);
        h.opt_u32(s.height);
        h.opt_f64(s.fov_y_deg);
        match &s.toric {
            Some(t) => {
                h.u8(1);
                h.str(&t.look_at);
                h.opt_str(t.framing.as_deref());
                h.opt_f64(t.headroom);
                h.opt_f64(t.frame_x);
                h.opt_str(t.avoid.as_deref());
            }
            None => h.u8(0),
        }
    }
    h.usize(p.emitters.len());
    for e in &p.emitters {
        h.str(&e.id);
        h.str(e.kind.id());
        h.f64_arr(&e.position);
        h.f64_arr(&e.velocity);
        h.f64(e.intensity);
        h.opt_f64(e.radius);
        h.opt_f64(e.freq_hz);
    }
    h.usize(p.lights.len());
    for l in &p.lights {
        h.str(&l.id);
        h.str(l.kind.id());
        h.se3(&l.pose);
        h.f64_arr(&l.color_rgb);
        h.f64(l.intensity);
        h.opt_f64(l.radius_m);
        h.opt_f64(l.spot_cone_deg);
        h.bool(l.shadow);
        h.opt_f64(l.shadow_strength);
        h.opt_str(l.environment_path.as_deref());
        match &l.sh_coeffs {
            Some(sh) => {
                h.u8(1);
                h.f64_arr(sh);
            }
            None => h.u8(0),
        }
    }
    h.usize(p.media_sources.len());
    for ms in &p.media_sources {
        h.str(&ms.id);
        h.str(ms.kind.id());
        h.str(&ms.media_path);
        h.se3(&ms.pose);
        h.f64_arr(&ms.size_m);
        h.i64(ms.start_flicks);
        h.i64(ms.source_in_flicks);
        h.opt_i64(ms.duration_flicks);
        h.f64(ms.rate_scale);
        h.f64(ms.gain_db);
        h.bool(ms.loop_media);
        h.bool(ms.enabled);
    }
    h.usize(p.annotations.len());
    for ann in &p.annotations {
        hash_annotation(h, ann);
    }
}

fn hash_physics_domain(h: &mut WorldDigest, d: &PhysicsDomainSpec) {
    match d {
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
            h.u8(0);
            h.str(id);
            h.se3(pose);
            h.f64_arr(linear_vel);
            h.f64_arr(angular_vel);
            h.f64(*mass);
            h.f64(*restitution);
            h.f64(*friction);
            h.str(&collider.format_spec());
            for &c in color {
                h.f32(c);
            }
            h.bool(*is_static);
        }
        PhysicsDomainSpec::Fracture {
            id,
            graph,
            density,
            glue_strength,
            restitution,
            friction,
        } => {
            h.u8(1);
            h.str(id);
            h.u64(graph.canonical_hash());
            h.f64(*density);
            h.f64(*glue_strength);
            h.f64(*restitution);
            h.f64(*friction);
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
            h.u8(2);
            h.str(id);
            h.u64(graph.canonical_hash());
            h.f64(*stretch_stiffness);
            h.f64(*bending_stiffness);
            h.f64(*damping);
            h.bool(*use_ipc);
            h.usize(pinned_vertices.len());
            for &v in pinned_vertices {
                h.usize(v);
            }
            h.opt_f64(*area_density);
            h.opt_f64(*contact_margin);
            h.bool(*self_collision);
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
            h.u8(3);
            h.str(id);
            h.u64(graph.canonical_hash());
            h.f64(*youngs_modulus);
            h.f64(*poisson_ratio);
            h.f64(*density);
            h.opt_f64(*damping);
            h.usize(pinned_vertices.len());
            for &v in pinned_vertices {
                h.usize(v);
            }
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
            h.u8(4);
            h.str(id);
            h.u64(graph.canonical_hash());
            h.str(&material.format_spec());
            for &n in dims {
                h.usize(n);
            }
            h.f64(*voxel_size);
            h.f64_arr(origin);
            h.f64(*density);
            h.opt_str(field_wrangle.as_deref());
            h.opt_f64(*particle_spacing);
            h.f64_arr(initial_velocity);
            h.str(&integrator.format_spec());
            h.f64(*flip_ratio);
            h.opt_f64(*boundary_friction);
            h.opt_f64(*cfl);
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
            h.u8(5);
            h.str(id);
            for &n in dims {
                h.usize(n);
            }
            h.f64(*voxel_size);
            h.f64_arr(origin);
            h.f64(*buoyancy_beta);
            h.f64(*vorticity_confinement);
            h.opt_str(field_wrangle.as_deref());
            h.str(&advection.format_spec());
            h.str(&turbulence.format_spec());
            h.bool(*open_top);
            h.bool(*use_mgpcg);
            h.opt_f64(*density_dissipation);
            h.opt_f64(*temperature_cooling);
            match multiphase {
                Some(mp) => {
                    h.u8(1);
                    h.str(&mp.format_spec());
                }
                None => h.u8(0),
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
            h.u8(6);
            h.str(id);
            h.opt_str(urdf_xml.as_deref());
            h.se3(base_pose);
            h.f64_arr(initial_q);
            h.bool(*use_hydroelastic);
            h.bool(*enable_self_collision);
            h.opt_f64(*hydroelastic_modulus);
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
            h.u8(7);
            h.str(id);
            h.usize(points.len());
            for pt in points {
                h.f64_arr(pt);
            }
            h.f64(*radius);
            h.f64(*density);
            h.f64(*stretch_compliance);
            h.f64(*bend_compliance);
            h.f64(*twist_compliance);
            h.usize(pinned_nodes.len());
            for &n in pinned_nodes {
                h.usize(n);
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
            h.u8(8);
            h.str(id);
            for &n in dims {
                h.usize(n);
            }
            h.f64(*voxel_size);
            h.f64_arr(origin);
            h.f64(*speed_of_sound);
            h.f64(*air_density);
            h.opt_f64(*absorption);
            h.opt_str(material.as_deref());
        }
        PhysicsDomainSpec::ChipCochainField {
            id,
            axiom_mask,
            dims,
            voxel_size,
            origin,
        } => {
            h.u8(9);
            h.str(id);
            h.u16(*axiom_mask);
            for &n in dims {
                h.usize(n);
            }
            h.f64(*voxel_size);
            h.f64_arr(origin);
        }
        PhysicsDomainSpec::AcousticBody {
            id,
            pose,
            graph_json,
            material,
        } => {
            h.u8(10);
            h.str(id);
            h.se3(pose);
            h.str(graph_json);
            h.str(material);
        }
        PhysicsDomainSpec::AnalogCircuit {
            id,
            pose,
            graph_json,
        } => {
            h.u8(11);
            h.str(id);
            h.se3(pose);
            h.str(graph_json);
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
            h.u8(12);
            h.str(id);
            h.opt_str(asset_path.as_deref());
            match geo_graph {
                Some(g) => {
                    h.u8(1);
                    h.u64(g.canonical_hash());
                }
                None => h.u8(0),
            }
            h.se3(pose);
            h.f64_arr(scale);
            h.bool(*is_environment_shell);
            h.opt_str(material_override.as_deref());
            match props.as_deref().filter(|p| !p.is_empty()) {
                Some(p) => {
                    h.u8(1);
                    h.opt_str(p.parent.as_deref());
                    h.opt_f64(p.fit_height);
                    match p.unlit {
                        Some(b) => {
                            h.u8(1);
                            h.bool(b);
                        }
                        None => h.u8(0),
                    }
                    match p.color_rgb {
                        Some(rgb) => {
                            h.u8(1);
                            h.f64_arr(&rgb);
                        }
                        None => h.u8(0),
                    }
                    h.opt_f64(p.roughness);
                    h.opt_f64(p.metallic);
                    h.opt_f64(p.emissive);
                    h.opt_f64(p.opacity);
                    match p.enabled {
                        Some(b) => {
                            h.u8(1);
                            h.bool(b);
                        }
                        None => h.u8(0),
                    }
                    h.opt_str(p.role.as_deref());
                    h.opt_str(p.handles.as_deref());
                    h.opt_str(p.surface_shader.as_deref());
                    match p.filmed {
                        Some(b) => {
                            h.u8(1);
                            h.bool(b);
                        }
                        None => h.u8(0),
                    }
                    h.opt_str(p.prompt.as_deref());
                }
                None => h.u8(0),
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
            h.u8(13);
            h.str(id);
            h.str(text);
            h.se3(pose);
            h.f64_arr(scale);
            h.opt_str(parent.as_deref());
            h.opt_str(font.as_deref());
            h.f64(*size_m);
            h.f64_arr(color_rgb);
            h.f64(*opacity);
            h.bool(*enabled);
        }
    }
}

fn hash_annotation(h: &mut WorldDigest, ann: &ControlAnnotation) {
    h.str(&ann.id);
    h.str(&ann.domain);
    h.str(&ann.port);
    h.i64(ann.t_flicks);
    h.opt_i64(ann.duration_flicks);
    h.str(ann.interpolation.id());
    h.str(ann.origin.id());
    match &ann.value {
        AnnotationValue::Scalar(v) => {
            h.u8(0);
            h.f64(*v);
        }
        AnnotationValue::Vec(vs) => {
            h.u8(1);
            h.f64_arr(vs);
        }
        AnnotationValue::Map(m) => {
            h.u8(2);
            h.usize(m.len());
            for (k, v) in m {
                h.str(k);
                h.f64(*v);
            }
        }
        AnnotationValue::Curve(pts) => {
            h.u8(3);
            h.usize(pts.len());
            for (t, vs) in pts {
                h.i64(*t);
                h.f64_arr(vs);
            }
        }
        AnnotationValue::Se3Spline(pts) => {
            h.u8(4);
            h.usize(pts.len());
            for (t, p) in pts {
                h.i64(*t);
                h.se3(p);
            }
        }
        AnnotationValue::Bool(b) => {
            h.u8(5);
            h.bool(*b);
        }
        AnnotationValue::Symbol(s) => {
            h.u8(6);
            h.str(s);
        }
        AnnotationValue::Color(rgba) => {
            h.u8(7);
            h.f64_arr(rgba);
        }
        AnnotationValue::BezierCurve(keys) => {
            h.u8(8);
            h.usize(keys.len());
            for k in keys {
                h.i64(k.t_flicks);
                h.f64_arr(&k.values);
                h.f64_arr(&k.out_tangent);
                h.f64_arr(&k.in_tangent);
            }
        }
    }
    h.usize(ann.tags.len());
    for (k, v) in &ann.tags {
        h.str(k);
        h.str(v);
    }
}

fn hash_output_op(h: &mut WorldDigest, op: &OutputKernelOp) {
    h.str(&op.id);
    h.str(&op.kind);
    h.opt_str(op.op.as_deref());
    h.opt_str(op.code.as_deref());
    h.usize(op.params.len());
    for (k, v) in &op.params {
        h.str(k);
        h.f64(*v);
    }
    h.bytes(&crate::merkle::digest_params(&op.typed_params).0);
    h.opt_str(op.aux.as_deref());
    h.opt_str(op.asset_path.as_deref());
    h.opt_i64(op.start_flicks);
    h.opt_i64(op.duration_flicks);
    h.usize(op.masks.len());
    for m in &op.masks {
        h.bytes(&crate::merkle::digest_mask(m).0);
    }
    h.opt_str(op.blend.as_deref());
    h.f64(op.opacity);
    h.f64(op.mix);
    h.bool(op.enabled);
}

fn hash_output_graph(h: &mut WorldDigest, o: &OutputGraph) {
    h.usize(o.cuts.len());
    for c in &o.cuts {
        h.str(&c.id);
        h.str(&c.observer_id);
        h.i32(c.layer);
        h.i64(c.out_start_flicks);
        h.i64(c.duration_flicks);
        h.i64(c.world_start_flicks);
        h.f64(c.time_scale);
        match &c.warp {
            Some(w) => {
                h.u8(1);
                h.str(&format!("{w:?}"));
            }
            None => h.u8(0),
        }
        h.opt_str(c.audio_observer_id.as_deref());
        h.i64(c.audio_offset_flicks);
        h.opt_str(c.transition.as_deref());
        h.i64(c.transition_flicks);
        h.opt_str(c.transition_code.as_deref());
        h.bytes(&crate::merkle::digest_params(&c.transition_params).0);
        h.opt_str(c.transition_aux.as_deref());
        h.str(c.transition_align.name());
        h.opt_str(c.audio_crossfade.as_deref());
        h.usize(c.optical_ops.len());
        for op in &c.optical_ops {
            hash_output_op(h, op);
        }
        h.usize(c.audio_ops.len());
        for op in &c.audio_ops {
            hash_output_op(h, op);
        }
        h.f64_arr(&c.rect_norm);
        h.opt_str(c.blend.as_deref());
        h.f64(c.opacity);
        h.usize(c.masks.len());
        for m in &c.masks {
            h.bytes(&crate::merkle::digest_mask(m).0);
        }
    }
    for ops in [&o.optical_ops, &o.audio_ops] {
        h.usize(ops.len());
        for op in ops {
            hash_output_op(h, op);
        }
    }
    h.usize(o.overlays.len());
    for ov in &o.overlays {
        h.str(&ov.id);
        h.str(ov.kind.id());
        h.str(ov.stage.id());
        h.i32(ov.z_order);
        h.i64(ov.start_flicks);
        h.i64(ov.duration_flicks);
        h.opt_str(ov.text.as_deref());
        h.opt_str(ov.asset_path.as_deref());
        h.f64_arr(&ov.rect_norm);
        h.f64(ov.opacity);
        h.opt_str(ov.blend.as_deref());
        h.usize(ov.style.len());
        for (k, v) in &ov.style {
            h.str(k);
            h.str(v);
        }
        h.bytes(&crate::merkle::digest_params(&ov.params).0);
        h.usize(ov.masks.len());
        for m in &ov.masks {
            h.bytes(&crate::merkle::digest_mask(m).0);
        }
        h.usize(ov.effects.len());
        for op in &ov.effects {
            hash_output_op(h, op);
        }
        h.bool(ov.enabled);
    }
    h.usize(o.annotations.len());
    for ann in &o.annotations {
        hash_annotation(h, ann);
    }
}

/// Every number a world holds, for a check that each is finite.
pub(crate) fn numbers(world: &World) -> impl Iterator<Item = f64> + '_ {
    let header = world.fps.into_iter().chain(world.seconds);
    let camera = world
        .base_camera
        .iter()
        .flat_map(|key| std::iter::once(key.t).chain(key.lens()));
    let lights = world
        .auto_lights
        .iter()
        .filter_map(|light| light.said.as_ref())
        .flat_map(|said| {
            said.at
                .into_iter()
                .chain([said.intensity, said.shadow])
                .chain(said.size)
                .chain(said.sh.iter().flatten().copied())
        });
    let entities = world.entities.iter().flat_map(|entity| {
        let saids = entity
            .has
            .iter()
            .chain(&entity.said)
            .filter_map(|(_, said)| match said {
                Said::Number(number) => Some(*number),
                _ => None,
            });
        entity
            .retime
            .into_iter()
            .flatten()
            .chain(entity.mid.into_iter().flatten())
            .chain(entity.min.into_iter().flatten())
            .chain(entity.max.into_iter().flatten())
            .chain(entity.base.iter().flat_map(|key| {
                std::iter::once(key.t)
                    .chain(key.at)
                    .chain(key.turn.into_iter().flatten())
                    .chain(key.q.into_iter().flatten())
            }))
            .chain(saids)
    });
    let physics_nums: Vec<f64> = world
        .physics
        .as_deref()
        .map(PhysicsSystem::numbers)
        .unwrap_or_default();
    let output_nums: Vec<f64> = world
        .output
        .as_deref()
        .map(OutputGraph::numbers)
        .unwrap_or_default();
    header
        .chain(camera)
        .chain(lights)
        .chain(entities)
        .chain(physics_nums)
        .chain(output_nums)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::{Catalog, Domain, ParamType};
    use std::collections::BTreeMap;

    #[test]
    fn the_words_the_catalog_takes_for_physics_are_the_ones_a_clip_is_read_by() {
        let def = Catalog::builtin()
            .prop(Domain::Video, "physics")
            .expect("clips have a `physics`");
        let ParamType::Enum(words) = &def.ty else {
            panic!("`physics` is one of a few words");
        };
        let read: Vec<&str> = Physics::ALL.into_iter().map(Physics::id).collect();
        assert_eq!(words.iter().map(String::as_str).collect::<Vec<_>>(), read);
        // What a clip that says nothing is: the catalog's own default.
        assert_eq!(def.default, Value::Enum(Physics::default().id().to_owned()));
    }

    #[test]
    fn post_daw_world_builders_register_replace_domains_and_append_annotations() {
        let mut world = World::metric_y_up();
        world
            .add_acoustic_body("cello", physics::Se3::IDENTITY, "{}", "spruce")
            .add_circuit("ladder", physics::Se3::IDENTITY, "{}")
            .add_acoustic_body("cello", physics::Se3::IDENTITY, "{}", "maple")
            .add_visual_mesh(
                "stage",
                physics::Se3::IDENTITY,
                Some("assets/stage.glb".into()),
                None,
                true,
            )
            .add_light(LightDecl {
                id: "key".into(),
                kind: LightKind::Directional,
                pose: physics::Se3::from_translation([0.0, 5.0, 2.0]),
                color_rgb: [1.0, 0.95, 0.9],
                intensity: 3.0,
                shadow: true,
                ..Default::default()
            })
            .add_media_source(MediaSourceDecl {
                id: "screen".into(),
                kind: MediaSourceKind::VideoScreen,
                media_path: "media/plate.mp4".into(),
                pose: physics::Se3::from_translation([0.0, 1.5, -2.0]),
                size_m: [3.2, 1.8],
                start_flicks: 0,
                rate_scale: 1.0,
                gain_db: 0.0,
                ..Default::default()
            })
            .annotate(ControlAnnotation {
                id: "ann_bow_1".into(),
                domain: "cello".into(),
                port: "bow_contact".into(),
                t_flicks: 705_600_000,
                duration_flicks: None,
                value: AnnotationValue::Scalar(0.4),
                interpolation: AnnotationInterpolation::StepZoh,
                origin: AnnotationOrigin::UserControl,
                tags: BTreeMap::new(),
            });
        let physics = world.physics.as_deref().expect("physics initialized");
        assert_eq!(physics.domains.len(), 3);
        assert!(matches!(
            &physics.domains[0],
            PhysicsDomainSpec::AcousticBody { id, material, .. }
                if id == "cello" && material == "maple"
        ));
        assert!(matches!(
            &physics.domains[1],
            PhysicsDomainSpec::AnalogCircuit { id, .. } if id == "ladder"
        ));
        assert!(matches!(
            &physics.domains[2],
            PhysicsDomainSpec::VisualMesh { id, is_environment_shell: true, .. } if id == "stage"
        ));
        assert_eq!(physics.lights.len(), 1);
        assert_eq!(physics.media_sources.len(), 1);
        assert_eq!(physics.annotations.len(), 1);
    }

    #[test]
    fn output_graph_validation_and_structural_digest_determinism() {
        let mut w1 = World::metric_y_up();
        w1.add_observer_cut(ObserverCut {
            id: "cut_a".into(),
            observer_id: "cam_main".into(),
            out_start_flicks: 0,
            duration_flicks: 705_600_000,
            world_start_flicks: 0,
            time_scale: 1.0,
            ..Default::default()
        })
        .add_observer_cut(ObserverCut {
            id: "cut_b".into(),
            observer_id: "cam_side".into(),
            out_start_flicks: 705_600_000,
            duration_flicks: 705_600_000,
            world_start_flicks: 352_800_000,
            time_scale: 1.0,
            transition: Some("dissolve".into()),
            transition_flicks: 11_760_000,
            ..Default::default()
        })
        .add_observer_cut(ObserverCut {
            id: "cut_pip".into(),
            observer_id: "cam_pip".into(),
            layer: 1,
            out_start_flicks: 100_000_000,
            duration_flicks: 500_000_000,
            world_start_flicks: 0,
            rect_norm: [0.65, 0.05, 0.3, 0.3],
            ..Default::default()
        })
        .add_optical_op(OutputKernelOp {
            id: "grade".into(),
            kind: "lut".into(),
            params: BTreeMap::from([("mix".into(), 0.85)]),
            asset_path: Some("luts/film.cube".into()),
            enabled: true,
            ..Default::default()
        })
        .add_audio_op(OutputKernelOp {
            id: "master".into(),
            kind: "audio.limiter".into(),
            params: BTreeMap::from([("ceiling".into(), -1.0)]),
            enabled: true,
            ..Default::default()
        })
        .add_overlay(OutputOverlay {
            id: "title_1".into(),
            kind: OverlayKind::Title,
            stage: OverlayStage::PostGrade,
            start_flicks: 0,
            duration_flicks: 352_800_000,
            text: Some("GAUGE".into()),
            rect_norm: [0.1, 0.8, 0.8, 0.1],
            opacity: 1.0,
            ..Default::default()
        });
        let out = w1.output.as_deref().unwrap();
        assert!(out.validate_issues("main").is_empty());
        assert_eq!(w1.duration_flicks(), 1_411_200_000);
        // Pullback chart & transition progress invariants.
        assert_eq!(out.cuts[1].out_to_world_flicks(705_600_000), 352_800_000);
        assert!(
            (out.cuts[1]
                .transition_progress_at(705_600_000)
                .expect("transition midpoint")
                - 0.5)
                .abs()
                < 1e-9
        );

        let mut w2 = w1.clone();
        // Canonicalizes -0.0 vs +0.0 identically.
        w2.fps = Some(-0.0);
        w1.fps = Some(0.0);
        assert_eq!(w1.structural_digest(), w2.structural_digest());
        assert_eq!(w1.physics_digest(), w2.physics_digest());
        assert_eq!(w1.output_digest(), w2.output_digest());

        // Skew-product causal isolation: mutating Layer-E optical_ops changes output_digest and
        // structural_digest, while physics_digest remains strictly identical!
        w2.output_mut().optical_ops[0].enabled = false;
        assert_eq!(w1.physics_digest(), w2.physics_digest());
        assert_ne!(w1.output_digest(), w2.output_digest());
        assert_ne!(w1.structural_digest(), w2.structural_digest());

        // Overlapping cuts on the SAME layer are rejected (layer 1 PiP above was accepted).
        w2.output_mut().cuts[1].out_start_flicks = 500_000_000;
        let issues = w2.output.as_deref().unwrap().validate_issues("main");
        assert!(issues
            .iter()
            .any(|(code, _)| *code == "world.output.cut_overlap"));

        // Trackless Sequence::duration derives cleanly from World::duration_flicks.
        let seq = crate::Sequence {
            id: Id::new("main").unwrap(),
            name: "Main".into(),
            rate: crate::Rate::FPS_24,
            drop_frame: false,
            width: 1920,
            height: 1080,
            sample_rate: 48_000,
            color: crate::ColorSpace::Rec709,
            start: crate::Time::ZERO,
            metres: None,
            tracks: Vec::new(),
            markers: Vec::new(),
            world: Some(w1),
            warp: None,
        };
        assert_eq!(seq.duration().flicks(), 1_411_200_000);
    }
}
