//! Three-way merges: of one field, of one kind of element by key, and of
//! the fields of media and sequences.

use super::Conflict;
use gauge_model::{Media, Sequence};
use std::collections::BTreeMap;

/// One field merged three ways: the side that changed it, or ours when both
/// changed it differently, which names it in `clashes`.
pub(super) fn pick<T: Clone + PartialEq>(
    name: &str,
    base: &T,
    ours: &T,
    theirs: &T,
    clashes: &mut Vec<String>,
) -> T {
    if ours == base {
        return theirs.clone();
    }
    if theirs != base && theirs != ours {
        clashes.push(name.to_owned());
    }
    ours.clone()
}

/// An element merged as one unit.
pub(super) fn whole<T: Clone + PartialEq>(
    base: &T,
    ours: &T,
    theirs: &T,
    clashes: &mut Vec<String>,
) -> T {
    pick("", base, ours, theirs, clashes)
}

/// "name, rate changed on both sides"; an element merged whole names no field.
pub(super) fn changed_on_both(clashes: &[String]) -> String {
    let named: Vec<&str> = clashes
        .iter()
        .map(String::as_str)
        .filter(|name| !name.is_empty())
        .collect();
    if named.is_empty() {
        "changed on both sides".to_owned()
    } else {
        format!("{} changed on both sides", named.join(", "))
    }
}

fn index<K: Ord, T>(list: &[(K, T)]) -> BTreeMap<&K, &T> {
    list.iter().map(|(key, item)| (key, item)).collect()
}

/// Merge one kind of element by key. An element changed on one side takes
/// that side's version, including its removal; changed on both, its fields
/// merge; removed on one side and changed on the other, ours wins. Ours'
/// order holds, and theirs' additions follow the element before them in
/// theirs, after any of ours' own additions there.
pub(super) fn merge_list<K: Ord + Clone, T: Clone + PartialEq>(
    [base, ours, theirs]: [&[(K, T)]; 3],
    fields: impl Fn(&T, &T, &T, &mut Vec<String>) -> T,
    path: impl Fn(&K, &T) -> String,
    conflicts: &mut Vec<Conflict>,
) -> Vec<(K, T)> {
    let (in_base, in_theirs) = (index(base), index(theirs));
    let mut conflict = |key: &K, item: &T, what: String| {
        conflicts.push(Conflict {
            path: path(key, item),
            what,
            kept: "ours",
        });
    };
    let mut merged = Vec::with_capacity(ours.len());
    for (key, o) in ours {
        let kept = match (in_base.get(key), in_theirs.get(key)) {
            (None, None) => Some(o.clone()),
            (None, Some(&t)) => {
                if o != t {
                    conflict(key, o, "added differently on both sides".to_owned());
                }
                Some(o.clone())
            }
            (Some(&b), None) if o == b => None,
            (Some(_), None) => {
                conflict(key, o, "changed here, removed there".to_owned());
                Some(o.clone())
            }
            (Some(&b), Some(&t)) if o == b => Some(t.clone()),
            (Some(&b), Some(&t)) if t == b || t == o => Some(o.clone()),
            (Some(&b), Some(&t)) => {
                let mut clashes = Vec::new();
                let item = fields(b, o, t, &mut clashes);
                if !clashes.is_empty() {
                    conflict(key, o, changed_on_both(&clashes));
                }
                Some(item)
            }
        };
        merged.extend(kept.map(|item| (key.clone(), item)));
    }
    // Slot `i` holds theirs' additions that go before `merged[i]`.
    let after: BTreeMap<&K, usize> = merged
        .iter()
        .enumerate()
        .map(|(i, (key, _))| (key, i + 1))
        .collect();
    let ours_only = |i: usize| {
        merged
            .get(i)
            .is_some_and(|(key, _)| !in_base.contains_key(key) && !in_theirs.contains_key(key))
    };
    let mut slots: Vec<Vec<(K, T)>> = (0..=merged.len()).map(|_| Vec::new()).collect();
    let mut slot = 0;
    for (key, t) in theirs {
        if let Some(&next) = after.get(key) {
            slot = next;
            continue;
        }
        match in_base.get(key) {
            None => {
                while ours_only(slot) {
                    slot += 1;
                }
                slots[slot].push((key.clone(), t.clone()));
            }
            Some(&b) if t != b => conflict(key, t, "removed here, changed there".to_owned()),
            Some(_) => {}
        }
    }
    let mut slots = slots.into_iter();
    let mut out = slots.next().unwrap_or_default();
    for (element, added) in merged.into_iter().zip(slots) {
        out.push(element);
        out.extend(added);
    }
    out
}

/// The file merges as one unit, path and what it holds together: a relink
/// on one side and a replacement on the other must not make one record of
/// both. The reel and the recipe are labels, and each merges on its own, as do the
/// steps that say how the file is made and the recording it is lined up with.
pub(super) fn merge_media(
    base: &Media,
    ours: &Media,
    theirs: &Media,
    clashes: &mut Vec<String>,
) -> Media {
    let file = |media: &Media| Media {
        reel: None,
        recipe: None,
        steps: Vec::new(),
        sync: None,
        ..media.clone()
    };
    Media {
        sync: pick("sync", &base.sync, &ours.sync, &theirs.sync, clashes),
        reel: pick("reel", &base.reel, &ours.reel, &theirs.reel, clashes),
        recipe: pick(
            "recipe",
            &base.recipe,
            &ours.recipe,
            &theirs.recipe,
            clashes,
        ),
        steps: pick("steps", &base.steps, &ours.steps, &theirs.steps, clashes),
        ..pick("file", &file(base), &file(ours), &file(theirs), clashes)
    }
}

pub(super) fn merge_sequence(
    base: &Sequence,
    ours: &Sequence,
    theirs: &Sequence,
    clashes: &mut Vec<String>,
) -> Sequence {
    let size = |s: &Sequence| (s.width, s.height);
    let (width, height) = pick("size", &size(base), &size(ours), &size(theirs), clashes);
    Sequence {
        id: ours.id.clone(),
        name: pick("name", &base.name, &ours.name, &theirs.name, clashes),
        rate: pick("rate", &base.rate, &ours.rate, &theirs.rate, clashes),
        drop_frame: pick(
            "drop frame",
            &base.drop_frame,
            &ours.drop_frame,
            &theirs.drop_frame,
            clashes,
        ),
        width,
        height,
        color: pick("color", &base.color, &ours.color, &theirs.color, clashes),
        sample_rate: pick(
            "sample rate",
            &base.sample_rate,
            &ours.sample_rate,
            &theirs.sample_rate,
            clashes,
        ),
        start: pick("start", &base.start, &ours.start, &theirs.start, clashes),
        metres: pick(
            "metres",
            &base.metres,
            &ours.metres,
            &theirs.metres,
            clashes,
        ),
        // Merged entry by entry in `worlds::merge_worlds`.
        world: ours.world.clone(),
        warp: pick("warp", &base.warp, &ours.warp, &theirs.warp, clashes),
    }
}
