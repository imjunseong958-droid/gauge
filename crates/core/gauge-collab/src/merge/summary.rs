//! Lines that say how one project differs from another, for commit
//! messages and pull-request bodies.

use gauge_model::{Media, Project, Sequence};

/// Human-readable lines describing how `after` differs from `before`, for
/// commit messages and pull-request bodies: media, then sequences in order
/// (including Layer-P/E world and warp changes).
pub fn summarize(before: &Project, after: &Project) -> Vec<String> {
    let mut lines = Vec::new();
    if before.name != after.name {
        lines.push(format!("Renamed the project to \"{}\"", after.name));
    }
    for media in &after.media {
        match before.media(media.id.as_str()) {
            None => lines.push(format!("Added media {} ({})", media.id, media.path)),
            Some(was) => changed(
                &mut lines,
                format!("media {}", media.id),
                media_changes(was, media),
            ),
        }
    }
    for media in &before.media {
        if after.media(media.id.as_str()).is_none() {
            lines.push(format!("Removed media {}", media.id));
        }
    }
    for sequence in &after.sequences {
        let Some(was) = before.sequence(sequence.id.as_str()) else {
            lines.push(if sequence.name.is_empty() {
                format!("Added sequence {}", sequence.id)
            } else {
                format!("Added sequence {} ({})", sequence.id, sequence.name)
            });
            continue;
        };
        changed(
            &mut lines,
            format!("sequence {}", sequence.id),
            sequence_changes(was, sequence),
        );
    }
    for sequence in &before.sequences {
        if after.sequence(sequence.id.as_str()).is_none() {
            lines.push(format!("Removed sequence {}", sequence.id));
        }
    }
    lines
}

fn changed(lines: &mut Vec<String>, what: String, fields: Vec<String>) {
    if !fields.is_empty() {
        lines.push(format!("Changed {what}: {}", fields.join(", ")));
    }
}

fn differs<T: PartialEq>(fields: &mut Vec<String>, name: &str, before: &T, after: &T) {
    if before != after {
        fields.push(name.to_owned());
    }
}

fn media_changes(before: &Media, after: &Media) -> Vec<String> {
    let mut fields = Vec::new();
    differs(&mut fields, "path", &before.path, &after.path);
    differs(&mut fields, "rate", &before.rate, &after.rate);
    differs(
        &mut fields,
        "drop frame",
        &before.drop_frame,
        &after.drop_frame,
    );
    differs(&mut fields, "timecode", &before.start, &after.start);
    differs(&mut fields, "duration", &before.duration, &after.duration);
    differs(&mut fields, "video", &before.video, &after.video);
    differs(&mut fields, "audio", &before.audio, &after.audio);
    differs(&mut fields, "reel", &before.reel, &after.reel);
    differs(&mut fields, "recipe", &before.recipe, &after.recipe);
    differs(&mut fields, "steps", &before.steps, &after.steps);
    differs(&mut fields, "sync", &before.sync, &after.sync);
    fields
}

fn sequence_changes(before: &Sequence, after: &Sequence) -> Vec<String> {
    let mut fields = Vec::new();
    differs(&mut fields, "name", &before.name, &after.name);
    differs(&mut fields, "rate", &before.rate, &after.rate);
    differs(
        &mut fields,
        "drop frame",
        &before.drop_frame,
        &after.drop_frame,
    );
    differs(
        &mut fields,
        "size",
        &(before.width, before.height),
        &(after.width, after.height),
    );
    differs(
        &mut fields,
        "sample rate",
        &before.sample_rate,
        &after.sample_rate,
    );
    differs(&mut fields, "color", &before.color, &after.color);
    differs(&mut fields, "start", &before.start, &after.start);
    differs(&mut fields, "metres", &before.metres, &after.metres);
    differs(&mut fields, "world", &before.world, &after.world);
    differs(&mut fields, "warp", &before.warp, &after.warp);
    fields
}
