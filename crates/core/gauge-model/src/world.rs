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

pub use gauge_spacetime::physics;

pub use physics::{
    AnnotationInterpolation, AnnotationOrigin, AnnotationTable, AnnotationValue, ColliderDecl,
    ControlAnnotation, DiracCouplingKind, DiracPortDecl, EmitterDecl, EmitterKind,
    FluidAdvectionDecl, FluidMultiphaseDecl, FluidTurbulenceDecl, MpmIntegratorDecl,
    MpmMaterialDecl, MultirateClockStrata, PhysicsDomainSpec, PhysicsSystem, SensorDecl,
    SensorKind, SpatialFrame,
};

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
/// multirate `Flicks` clock strata, and declarative [`PhysicsSystem`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct World {
    /// Coordinate basis and length unit of this world (defaults to legacy Y-down frame heights
    /// when omitted from `gauge 1` documents; new 4D worlds use [`SpatialFrame::MetricYUp`]).
    pub frame: SpatialFrame,
    /// Optional multirate `Flicks` clock strata unifying optical, macro mechanics, acoustic, and
    /// micro chip/EM scheduling on exact integer flick divisors.
    pub clock_strata: Option<Box<MultirateClockStrata>>,
    /// Optional declarative Exterior-GENERIC multi-physics system (domains, Dirac ports, sensors,
    /// emitters) shared across `CompiledWorldsheet` and `SimEnv`.
    pub physics: Option<Box<PhysicsSystem>>,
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
    header
        .chain(camera)
        .chain(lights)
        .chain(entities)
        .chain(physics_nums)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::{Catalog, Domain, ParamType};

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
            .annotate(ControlAnnotation {
                id: "ann_bow_1".into(),
                domain: "cello".into(),
                port: "bow_contact".into(),
                t_flicks: 705_600_000,
                duration_flicks: None,
                value: AnnotationValue::Scalar(0.4),
                interpolation: AnnotationInterpolation::StepZoh,
                origin: AnnotationOrigin::UserControl,
                tags: std::collections::BTreeMap::new(),
            });
        let physics = world.physics.as_deref().expect("physics initialized");
        assert_eq!(physics.domains.len(), 2);
        assert!(matches!(
            &physics.domains[0],
            PhysicsDomainSpec::AcousticBody { id, material, .. }
                if id == "cello" && material == "maple"
        ));
        assert!(matches!(
            &physics.domains[1],
            PhysicsDomainSpec::AnalogCircuit { id, .. } if id == "ladder"
        ));
        assert_eq!(physics.annotations.len(), 1);
        assert_eq!(physics.annotations[0].domain, "cello");
    }
}
