//! Ids both sides added for different things: theirs get fresh ids, and
//! what theirs names by them follows.

use gauge_model::{Id, IdGen, Media, Project, Sequence};
use std::collections::{HashMap, HashSet};

/// What an id names, compared to tell whether both sides added the same thing.
#[derive(PartialEq)]
enum Thing<'a> {
    Media(&'a Media),
    Sequence(&'a Sequence),
}

fn things(project: &Project) -> Vec<(&Id, Thing<'_>)> {
    let mut out = Vec::new();
    for m in &project.media {
        out.push((&m.id, Thing::Media(m)));
    }
    for s in &project.sequences {
        out.push((&s.id, Thing::Sequence(s)));
    }
    out
}

/// Apply renamed ids everywhere in `project`.
fn apply_renames(project: &mut Project, renames: &HashMap<Id, Id>) {
    let rename = |id: &mut Id| {
        if let Some(new) = renames.get(id) {
            *id = new.clone();
        }
    };
    let rename_str = |text: &mut String| {
        if let Some(new) = renames.get(text.as_str()) {
            *text = new.to_string();
        }
    };
    for media in &mut project.media {
        rename(&mut media.id);
        if let Some(sync) = &mut media.sync {
            rename(&mut sync.with);
        }
        for step in &mut media.steps {
            match step {
                gauge_model::making::Step::Render {
                    sequence, matte, ..
                } => {
                    rename_str(sequence);
                    if let Some(target) = matte {
                        rename_str(target);
                    }
                }
                gauge_model::making::Step::Generate(ask) => {
                    for signal in &mut ask.signals {
                        rename_str(signal);
                    }
                    for mv in &mut ask.moves {
                        rename_str(mv);
                    }
                }
                gauge_model::making::Step::Join { .. } => {}
            }
        }
    }
    for sequence in &mut project.sequences {
        rename(&mut sequence.id);
        if let Some(world) = &mut sequence.world {
            world.ids_mut().for_each(rename);
            if let Some(phys) = world.physics.as_deref_mut() {
                for ms in &mut phys.media_sources {
                    rename_str(&mut ms.media_path);
                }
            }
        }
    }
}

/// What a fresh id in place of `id` starts with: `id` without its number.
pub(super) fn prefix(id: &Id) -> &str {
    let text = id.as_str().trim_end_matches(|c: char| c.is_ascii_digit());
    &text[..text.len().min(Id::MAX_LEN - 8)]
}

/// Give theirs' additions that collide with ours' different additions fresh
/// ids, and rewrite theirs' references to them. Returns the renames.
pub(super) fn rename_collisions(
    base: &Project,
    ours: &Project,
    theirs: &mut Project,
) -> Vec<(Id, Id)> {
    let in_base: HashSet<&Id> = base.ids().collect();
    let ours_things: HashMap<&Id, Thing> = things(ours).into_iter().collect();
    let mut ids = IdGen::new(base.ids().chain(ours.ids()).chain(theirs.ids()));
    for id in base
        .retired
        .iter()
        .chain(&ours.retired)
        .chain(&theirs.retired)
    {
        ids.retire(id);
    }
    let mut renamed = Vec::new();
    let mut renames = HashMap::new();
    for (id, thing) in things(theirs) {
        if in_base.contains(id) {
            continue;
        }
        let collides = match ours_things.get(id) {
            Some(other) => *other != thing,
            None => ours.retired.contains(id),
        };
        if collides {
            let new = ids.next(prefix(id));
            renamed.push((id.clone(), new.clone()));
            renames.insert(id.clone(), new);
        }
    }
    if !renames.is_empty() {
        apply_renames(theirs, &renames);
    }
    renamed
}
