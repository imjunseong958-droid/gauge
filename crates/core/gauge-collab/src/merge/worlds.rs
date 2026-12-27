//! Each sequence's 4D world merged three ways, entry by entry across Layer-P
//! physics and Layer-E output graph.

use super::three_way::{changed_on_both, merge_list, pick};
use super::Conflict;
use gauge_model::world::Entity;
use gauge_model::{Id, Project, World};

/// Merge the world of every sequence of the merged `project` from the three sides it was
/// merged from (`theirs` with its ids renamed as the merge renamed them).
pub(super) fn merge_worlds(
    project: &mut Project,
    [base, ours, theirs]: [&Project; 3],
    conflicts: &mut Vec<Conflict>,
) {
    for sequence in &mut project.sequences {
        let side = |side: &Project| -> Option<World> {
            side.sequences
                .iter()
                .find(|other| other.id == sequence.id)
                .and_then(|other| other.world.clone())
        };
        let base_world = side(base);
        let ours_world = side(ours);
        let theirs_world = side(theirs);
        let world = if ours_world == base_world {
            theirs_world
        } else if theirs_world == base_world || theirs_world == ours_world {
            ours_world
        } else if let (Some(o), Some(t)) = (&ours_world, &theirs_world) {
            let mut clashes = Vec::new();
            let world = merge_world(
                &base_world.clone().unwrap_or_default(),
                o,
                t,
                &sequence.id,
                &mut clashes,
                conflicts,
            );
            if !clashes.is_empty() {
                conflicts.push(Conflict {
                    path: format!("sequence {} world", sequence.id),
                    what: changed_on_both(&clashes),
                    kept: "ours",
                });
            }
            Some(world)
        } else {
            conflicts.push(Conflict {
                path: format!("sequence {} world", sequence.id),
                what: "changed here, removed there".to_owned(),
                kept: "ours",
            });
            ours_world
        };
        sequence.world = world;
    }
}

/// Two worlds both changed from `base`: each number on its own, the orders as lists, and the
/// objects by id, each object's fields on their own.
fn merge_world(
    base: &World,
    ours: &World,
    theirs: &World,
    sequence: &Id,
    clashes: &mut Vec<String>,
    conflicts: &mut Vec<Conflict>,
) -> World {
    let order = |name: &str, [b, o, t]: [&Vec<Id>; 3], conflicts: &mut Vec<Conflict>| {
        let keyed =
            |ids: &Vec<Id>| -> Vec<(Id, ())> { ids.iter().map(|id| (id.clone(), ())).collect() };
        merge_list(
            [&keyed(b), &keyed(o), &keyed(t)],
            |_, _, _, _| (),
            |id, ()| format!("{sequence} world {name} {id}"),
            conflicts,
        )
        .into_iter()
        .map(|(id, ())| id)
        .collect()
    };
    let keyed = |world: &World| -> Vec<(Id, Entity)> {
        world
            .entities
            .iter()
            .map(|entity| (entity.id.clone(), entity.clone()))
            .collect()
    };
    World {
        frame: pick("frame", &base.frame, &ours.frame, &theirs.frame, clashes),
        clock_strata: pick(
            "clock strata",
            &base.clock_strata,
            &ours.clock_strata,
            &theirs.clock_strata,
            clashes,
        ),
        physics: merge_physics_opt(
            base.physics.as_deref(),
            ours.physics.as_deref(),
            theirs.physics.as_deref(),
            sequence,
            clashes,
            conflicts,
        ),
        output: merge_output_opt(
            base.output.as_deref(),
            ours.output.as_deref(),
            theirs.output.as_deref(),
            sequence,
            clashes,
            conflicts,
        ),
        fps: pick("fps", &base.fps, &ours.fps, &theirs.fps, clashes),
        seconds: pick(
            "seconds",
            &base.seconds,
            &ours.seconds,
            &theirs.seconds,
            clashes,
        ),
        base_camera: pick(
            "camera keys",
            &base.base_camera,
            &ours.base_camera,
            &theirs.base_camera,
            clashes,
        ),
        auto_lights: pick(
            "lights written for it",
            &base.auto_lights,
            &ours.auto_lights,
            &theirs.auto_lights,
            clashes,
        ),
        light_order: order(
            "light order",
            [&base.light_order, &ours.light_order, &theirs.light_order],
            conflicts,
        ),
        object_order: order(
            "object order",
            [&base.object_order, &ours.object_order, &theirs.object_order],
            conflicts,
        ),
        entities: merge_list(
            [&keyed(base), &keyed(ours), &keyed(theirs)],
            merge_entity,
            |id, _| format!("{sequence} world object {id}"),
            conflicts,
        )
        .into_iter()
        .map(|(_, entity)| entity)
        .collect(),
    }
}

fn merge_entity(
    base: &Entity,
    ours: &Entity,
    theirs: &Entity,
    clashes: &mut Vec<String>,
) -> Entity {
    Entity {
        id: ours.id.clone(),
        retime: pick(
            "retime",
            &base.retime,
            &ours.retime,
            &theirs.retime,
            clashes,
        ),
        parent: pick(
            "parent",
            &base.parent,
            &ours.parent,
            &theirs.parent,
            clashes,
        ),
        mid: pick("mid", &base.mid, &ours.mid, &theirs.mid, clashes),
        min: pick("min", &base.min, &ours.min, &theirs.min, clashes),
        max: pick("max", &base.max, &ours.max, &theirs.max, clashes),
        base: pick("keys", &base.base, &ours.base, &theirs.base, clashes),
        has: pick("has", &base.has, &ours.has, &theirs.has, clashes),
        said: pick("said", &base.said, &ours.said, &theirs.said, clashes),
    }
}

fn merge_by_id<T: Clone + PartialEq>(
    [base, ours, theirs]: [&[T]; 3],
    id_of: impl Fn(&T) -> &str,
    label: &str,
    sequence: &Id,
    conflicts: &mut Vec<Conflict>,
) -> Vec<T> {
    let keyed = |list: &[T]| -> Vec<(String, T)> {
        list.iter()
            .map(|item| (id_of(item).to_owned(), item.clone()))
            .collect()
    };
    merge_list(
        [&keyed(base), &keyed(ours), &keyed(theirs)],
        super::three_way::whole,
        |id, _| format!("{sequence} world {label} {id}"),
        conflicts,
    )
    .into_iter()
    .map(|(_, item)| item)
    .collect()
}

fn merge_physics_opt(
    base: Option<&gauge_model::world::PhysicsSystem>,
    ours: Option<&gauge_model::world::PhysicsSystem>,
    theirs: Option<&gauge_model::world::PhysicsSystem>,
    sequence: &Id,
    clashes: &mut Vec<String>,
    conflicts: &mut Vec<Conflict>,
) -> Option<Box<gauge_model::world::PhysicsSystem>> {
    if ours == base {
        return theirs.cloned().map(Box::new);
    }
    if theirs == base || theirs == ours {
        return ours.cloned().map(Box::new);
    }
    let (Some(o), Some(t)) = (ours, theirs) else {
        clashes.push("physics".to_owned());
        return ours.cloned().map(Box::new);
    };
    let default_base = gauge_model::world::PhysicsSystem::default();
    let b = base.unwrap_or(&default_base);
    Some(Box::new(gauge_model::world::PhysicsSystem {
        gravity: pick(
            "physics.gravity",
            &b.gravity,
            &o.gravity,
            &t.gravity,
            clashes,
        ),
        ground_y: pick(
            "physics.ground_y",
            &b.ground_y,
            &o.ground_y,
            &t.ground_y,
            clashes,
        ),
        substeps: pick(
            "physics.substeps",
            &b.substeps,
            &o.substeps,
            &t.substeps,
            clashes,
        ),
        domains: merge_by_id(
            [&b.domains, &o.domains, &t.domains],
            gauge_model::world::PhysicsDomainSpec::id,
            "physics domain",
            sequence,
            conflicts,
        ),
        ports: merge_by_id(
            [&b.ports, &o.ports, &t.ports],
            |p| p.id.as_str(),
            "physics port",
            sequence,
            conflicts,
        ),
        sensors: merge_by_id(
            [&b.sensors, &o.sensors, &t.sensors],
            |s| s.id.as_str(),
            "physics sensor",
            sequence,
            conflicts,
        ),
        emitters: merge_by_id(
            [&b.emitters, &o.emitters, &t.emitters],
            |e| e.id.as_str(),
            "physics emitter",
            sequence,
            conflicts,
        ),
        lights: merge_by_id(
            [&b.lights, &o.lights, &t.lights],
            |l| l.id.as_str(),
            "physics light",
            sequence,
            conflicts,
        ),
        media_sources: merge_by_id(
            [&b.media_sources, &o.media_sources, &t.media_sources],
            |ms| ms.id.as_str(),
            "physics media_source",
            sequence,
            conflicts,
        ),
        annotations: merge_by_id(
            [&b.annotations, &o.annotations, &t.annotations],
            |a| a.id.as_str(),
            "physics annotation",
            sequence,
            conflicts,
        ),
    }))
}

fn merge_output_opt(
    base: Option<&gauge_model::OutputGraph>,
    ours: Option<&gauge_model::OutputGraph>,
    theirs: Option<&gauge_model::OutputGraph>,
    sequence: &Id,
    clashes: &mut Vec<String>,
    conflicts: &mut Vec<Conflict>,
) -> Option<Box<gauge_model::OutputGraph>> {
    if ours == base {
        return theirs.cloned().map(Box::new);
    }
    if theirs == base || theirs == ours {
        return ours.cloned().map(Box::new);
    }
    let (Some(o), Some(t)) = (ours, theirs) else {
        clashes.push("output".to_owned());
        return ours.cloned().map(Box::new);
    };
    let default_base = gauge_model::OutputGraph::default();
    let b = base.unwrap_or(&default_base);
    Some(Box::new(gauge_model::OutputGraph {
        cuts: merge_by_id(
            [&b.cuts, &o.cuts, &t.cuts],
            |c| c.id.as_str(),
            "output cut",
            sequence,
            conflicts,
        ),
        optical_ops: merge_by_id(
            [&b.optical_ops, &o.optical_ops, &t.optical_ops],
            |op| op.id.as_str(),
            "output optical_op",
            sequence,
            conflicts,
        ),
        audio_ops: merge_by_id(
            [&b.audio_ops, &o.audio_ops, &t.audio_ops],
            |op| op.id.as_str(),
            "output audio_op",
            sequence,
            conflicts,
        ),
        overlays: merge_by_id(
            [&b.overlays, &o.overlays, &t.overlays],
            |ov| ov.id.as_str(),
            "output overlay",
            sequence,
            conflicts,
        ),
        annotations: merge_by_id(
            [&b.annotations, &o.annotations, &t.annotations],
            |a| a.id.as_str(),
            "output annotation",
            sequence,
            conflicts,
        ),
    }))
}
