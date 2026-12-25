//! Each sequence's 4D world merged three ways, entry by entry, and made to agree with the
//! merged clips.
//!
//! An edit of a clip changes its sequence's world as well: deleting a clip forgets what the
//! world kept of it, and splitting one gives the new part what the world kept of the old. So
//! a side that deleted a clip removed its entry only because the clip went, and that removal
//! is the clip merge's to decide: where the merge keeps the clip, the entry stays as the
//! other side has it. What a world names that the merge leaves without a clip goes.

use super::three_way::{changed_on_both, merge_list, pick};
use super::Conflict;
use gauge_model::world::Entity;
use gauge_model::{Id, Project, World};
use std::collections::HashSet;

/// Merge the world of every sequence of the merged `project` from the three sides it was
/// merged from (`theirs` with its ids renamed as the merge renamed them).
pub(super) fn merge_worlds(
    project: &mut Project,
    [base, ours, theirs]: [&Project; 3],
    conflicts: &mut Vec<Conflict>,
) {
    for sequence in &mut project.sequences {
        let side = |side: &Project| -> (Option<World>, HashSet<Id>) {
            side.sequences
                .iter()
                .find(|other| other.id == sequence.id)
                .map(|other| (other.world.clone(), clips(other)))
                .unwrap_or_default()
        };
        let (base_world, _) = side(base);
        let (ours_world, ours_clips) = side(ours);
        let (theirs_world, theirs_clips) = side(theirs);
        let ours_world = as_meant(base_world.as_ref(), ours_world, &ours_clips);
        let theirs_world = as_meant(base_world.as_ref(), theirs_world, &theirs_clips);
        let mut world = if ours_world == base_world {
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
        if let Some(world) = &mut world {
            let live = clips(sequence);
            world.keep_live(|id| live.contains(id));
        }
        sequence.world = world;
    }
}

/// The ids of a sequence's clips.
fn clips(sequence: &gauge_model::Sequence) -> HashSet<Id> {
    sequence
        .tracks
        .iter()
        .flat_map(|track| &track.clips)
        .map(|clip| clip.id.clone())
        .collect()
}

/// A side's world as it meant it: what it removed from the base's only because it deleted
/// the clip it was of is put back as the base had it, for the clip merge to settle.
fn as_meant(base: Option<&World>, side: Option<World>, side_clips: &HashSet<Id>) -> Option<World> {
    // No world on the side, or none in the base: nothing was removed with a clip.
    let Some(base) = base else {
        return side;
    };
    let mut world = side?;
    let gone = |id: &Id| !side_clips.contains(id);
    for (at, entity) in base.entities.iter().enumerate() {
        match world.entities.iter_mut().find(|had| had.id == entity.id) {
            Some(had) => {
                // A parent forgotten with its clip.
                if had.parent.is_none()
                    && matches!(&entity.parent, Some(Some(parent)) if gone(parent))
                {
                    had.parent.clone_from(&entity.parent);
                }
            }
            None if gone(&entity.id) => {
                let after = base.entities[..at]
                    .iter()
                    .rev()
                    .find_map(|before| world.entities.iter().position(|had| had.id == before.id));
                world
                    .entities
                    .insert(after.map_or(0, |after| after + 1), entity.clone());
            }
            None => {}
        }
    }
    put_back(&base.light_order, &mut world.light_order, &gone);
    put_back(&base.object_order, &mut world.object_order, &gone);
    Some(world)
}

/// Put the ids of `base`'s order that a side's order lacks because their clips are gone back
/// after the id before them.
fn put_back(base: &[Id], order: &mut Vec<Id>, gone: &impl Fn(&Id) -> bool) {
    for (at, id) in base.iter().enumerate() {
        if order.contains(id) || !gone(id) {
            continue;
        }
        let after = base[..at]
            .iter()
            .rev()
            .find_map(|before| order.iter().position(|had| had == before));
        order.insert(after.map_or(0, |after| after + 1), id.clone());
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
        physics: pick(
            "physics",
            &base.physics,
            &ours.physics,
            &theirs.physics,
            clashes,
        ),
        output: pick(
            "output",
            &base.output,
            &ours.output,
            &theirs.output,
            clashes,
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
