//! Portable editing patterns, written in the Gauge language. A media
//! declaration is a typed slot (`path="slot:slot1"`), never a reference to the
//! author's files, or a media the preset makes from the steps under its line
//! (`path="made:man.mp4"`), whose steps name slots for the footage they read
//! (`guide=slot:slot1`). The sequences those steps draw travel with it.
//! Instantiation produces an ordinary edit script for the runtime to propose.

use crate::{apply_script, parse_document, print_document, print_ops, PrintOptions};
use base64::Engine as _;
use gauge_model::making::{Named, Step};
use gauge_model::{
    Catalog, Clip, ClipChange, Content, Id, Media, NewClip, Op, Param, ParamType, Project, Rate,
    Sequence, SequenceChange, Time, TrackChange, TrackKind, TrackRoleChange, Transition, Value,
};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Header line for parameterized, self-contained `.gpreset` v2 bundles.
pub const PRESET_V2_HEADER: &str = "gauge preset 2";
/// URI prefix for bundled CAS assets inside a `.gpreset` v2 file (`asset:<id>`).
pub const ASSET: &str = "asset:";
/// URI prefix for named kernels inside a `.gpreset` v2 file (`preset:<name>`).
pub const KERNEL_PREFIX: &str = "preset:";
/// Maximum decoded byte length of a single embedded asset in a `.gpreset` v2 bundle (24 MiB).
const MAX_ASSET_BYTES: usize = 24 * 1024 * 1024;

#[derive(Clone, Debug)]
pub struct Binding {
    pub media: Id,
    /// Offset from the replacement media's first frame, including handles.
    pub from: Time,
    /// The replacement's sound onsets, in its own time, when it is music the
    /// pattern's markers should land on; empty leaves the markers where
    /// they are.
    pub beats: Vec<Time>,
}

/// Typed schema of a `.gpreset` v2 parameter (`param <name>: text|color|number|enum`).
#[derive(Clone, Debug, PartialEq)]
pub enum PresetParamType {
    Text,
    Color,
    Number { min: Option<f64>, max: Option<f64> },
    Enum { options: Vec<String> },
}

impl PresetParamType {
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Color => "color",
            Self::Number { .. } => "number",
            Self::Enum { .. } => "enum",
        }
    }
}

/// A declared parameter in a `.gpreset` v2 header.
#[derive(Clone, Debug, PartialEq)]
pub struct PresetParam {
    pub name: String,
    pub ty: PresetParamType,
    pub default: String,
}

/// Kind of a named embedded kernel in a `.gpreset` v2 header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresetKernelKind {
    Fx,
    Transition,
}

impl PresetKernelKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fx => "fx",
            Self::Transition => "transition",
        }
    }
}

/// A named reusable kernel bundled in a `.gpreset` v2 header (`stdlib="preset:<name>"`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PresetKernel {
    pub name: String,
    pub kind: PresetKernelKind,
    pub op: Option<String>,
    pub code: String,
}

/// A binary asset (`.glb`, `.cube`, texture, etc.) embedded in a `.gpreset` v2 bundle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PresetAsset {
    pub id: String,
    pub path: String,
    pub sha256: String,
    pub bytes: Vec<u8>,
}

/// An asset materialized by instantiating a `.gpreset` v2 bundle, ready for atomic CAS staging.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagedAsset {
    pub path: String,
    pub sha256: String,
    pub bytes: Vec<u8>,
}

/// Options for [`export_v2`].
#[derive(Clone, Debug, Default)]
pub struct ExportV2Options<'a> {
    /// Declared parameters to emit in the `gauge preset 2` header.
    pub params: &'a [PresetParam],
    /// Declared named kernels to emit in the `gauge preset 2` header.
    pub kernels: &'a [PresetKernel],
    /// Project directory used to locate and bundle `ParamType::File` assets (`.glb`, `.cube`, etc.).
    pub project_dir: Option<&'a Path>,
}

/// Result of instantiating a v1 or v2 `.gpreset`: edit script, pattern-to-project id map,
/// and any bundled binary assets to stage atomically via CAS.
#[derive(Clone, Debug)]
pub struct InstantiatedPreset {
    pub script: String,
    pub ids: BTreeMap<String, String>,
    pub assets: Vec<StagedAsset>,
}

/// A read preset (v1 `gauge 1` or v2 `gauge preset 2`).
#[derive(Clone, Debug)]
pub struct Preset {
    pub version: u32,
    pub pattern: Project,
    /// The catalog the pattern was read against.
    pub catalog: Catalog,
    /// Declared parameters (`gauge preset 2`; empty for v1).
    pub params: Vec<PresetParam>,
    /// Declared named kernels (`gauge preset 2`; empty for v1).
    pub kernels: Vec<PresetKernel>,
    /// Embedded CAS assets (`gauge preset 2`; empty for v1).
    pub assets: Vec<PresetAsset>,
}

fn diagnostics(errors: impl IntoIterator<Item = gauge_model::Diagnostic>) -> String {
    errors
        .into_iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join("; ")
}

fn valid(project: &Project, catalog: &Catalog) -> Result<(), String> {
    let errors: Vec<_> = gauge_model::validate(project, catalog)
        .into_iter()
        .filter(|d| d.is_error())
        .collect();
    if errors.is_empty() {
        Ok(())
    } else {
        Err(diagnostics(errors))
    }
}

/// Sequences, and what they nest, in children-first order from each of `roots`
/// in turn, each once.
fn order_all(project: &Project, roots: &[Id]) -> Result<Vec<Id>, String> {
    fn visit(
        project: &Project,
        id: &Id,
        seen: &mut BTreeSet<Id>,
        out: &mut Vec<Id>,
    ) -> Result<(), String> {
        if !seen.insert(id.clone()) {
            return Ok(());
        }
        let sequence = project
            .sequence(id.as_str())
            .ok_or_else(|| format!("no sequence `{id}`"))?;
        for clip in sequence.tracks.iter().flat_map(|t| &t.clips) {
            if let Content::Sequence { sequence, .. } = &clip.content {
                visit(project, sequence, seen, out)?;
            }
        }
        out.push(id.clone());
        Ok(())
    }
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for root in roots {
        visit(project, root, &mut seen, &mut out)?;
    }
    Ok(out)
}

/// What a media's path is in a preset where the project it is applied to
/// supplies the media: `slot:<id>`.
pub const SLOT: &str = "slot:";
/// What a media's path starts with in a preset that makes the media from the
/// steps under its line: `made:<id>`, and its file's extension.
pub const MADE: &str = "made:";
/// The folder of the project a preset is applied to that a media it makes is
/// written in, as `shots/<id>.mp4`, its takes beside it in `shots/<id>.takes/`.
pub const MADE_FOLDER: &str = "shots";

/// Whether `media` of a preset is one it makes from its steps, not a slot.
pub fn is_made(media: &Media) -> bool {
    media.path.starts_with(MADE)
}

/// The slots of a preset's pattern: the media the project it is applied to
/// supplies, each bound to one of its own.
pub fn slots(pattern: &Project) -> impl Iterator<Item = &Media> {
    pattern.media.iter().filter(|media| !is_made(media))
}

/// The media a preset's pattern makes from the steps under their lines. They
/// take no binding: applying the preset adds each to the project.
pub fn made(pattern: &Project) -> impl Iterator<Item = &Media> {
    pattern.media.iter().filter(|media| is_made(media))
}

/// The slot a media the preset makes is of, frame for frame: where its steps
/// read a slot's file (`guide=slot:slot1`), every slot they read is that one,
/// and no step draws a sequence. A matte or a plate of footage is of it; a
/// shot from a guide is not.
pub fn footage_of(media: &Media) -> Option<Id> {
    if !is_made(media) {
        return None;
    }
    let mut slot = None;
    for step in &media.steps {
        for (named, name) in step.names() {
            match (named, name.strip_prefix(SLOT)) {
                (Named::Sequence, _) => return None,
                (Named::File, Some(read)) => match slot {
                    None => slot = Some(read),
                    Some(one) if one == read => {}
                    Some(_) => return None,
                },
                _ => {}
            }
        }
    }
    slot.and_then(|id| Id::new(id).ok())
}

/// The extension of the file at `path`, with its dot (`.mp4`), or nothing
/// where it has none a made media's path can keep.
fn extension(path: &str) -> &str {
    let name = path.rsplit(['/', '\\']).next().unwrap_or(path);
    match name.rfind('.') {
        Some(dot) if dot > 0 && plain_extension(&name[dot + 1..]) => &name[dot..],
        _ => "",
    }
}

fn plain_extension(extension: &str) -> bool {
    !extension.is_empty() && extension.chars().all(|c| c.is_ascii_alphanumeric())
}

/// What of a project travels in a preset of `root`: its sequences, the media
/// its steps make, and the footage those steps read.
struct Travelling {
    /// The root first, then each sequence it nests or a step names.
    sequences: Vec<Id>,
    /// The media with steps that a clip plays or a step reads.
    made: Vec<Id>,
    /// The footage a step reads, by its path.
    footage: BTreeMap<String, Id>,
}

/// What travels with `root`: what it nests; each media with steps a clip of
/// what travels plays; the sequences those steps draw and the ones that hold
/// the clips they name; and so on, until nothing more does. A media a step
/// reads by its path travels as made where it has steps, and is footage to
/// bind where it has none and names no recipe file.
fn seq_has_entity(s: &Sequence, name: &str) -> bool {
    s.tracks.iter().flat_map(|t| &t.clips).any(|c| c.id == name)
        || s.world.as_ref().is_some_and(|w| {
            w.physics.as_deref().is_some_and(|p| {
                p.domains.iter().any(|d| d.id() == name)
                    || p.media_sources.iter().any(|m| m.id == name)
            }) || w
                .output
                .as_deref()
                .is_some_and(|o| o.overlays.iter().any(|ov| ov.id == name))
        })
}

fn travelling(project: &Project, root: &Id) -> Result<Travelling, String> {
    let mut travel = Travelling {
        sequences: Vec::new(),
        made: Vec::new(),
        footage: BTreeMap::new(),
    };
    let mut sequences = vec![root.clone()];
    let mut made: Vec<Id> = Vec::new();
    let home = |clip: &str| {
        project
            .sequences
            .iter()
            .find(|s| seq_has_entity(s, clip))
            .map(|s| s.id.clone())
    };
    loop {
        if let Some(id) = sequences.pop() {
            if travel.sequences.contains(&id) {
                continue;
            }
            let sequence = project
                .sequence(id.as_str())
                .ok_or_else(|| format!("no sequence `{id}`"))?;
            travel.sequences.push(id);
            let mut check_media = |media: &str| -> Result<(), String> {
                let Some(source) = project.media(media) else {
                    return Ok(());
                };
                if let Some(recipe) = &source.recipe {
                    return Err(format!(
                        "the steps of media `{}` are in the recipe file `{recipe}`, which a preset does not carry: carry them into the document first (`gauge carry {}`, or an agent's `edit` with `carry`)",
                        source.id, source.id
                    ));
                }
                if !source.steps.is_empty() {
                    made.push(source.id.clone());
                }
                Ok(())
            };
            for clip in sequence.tracks.iter().flat_map(|t| &t.clips) {
                match &clip.content {
                    Content::Sequence { sequence, .. } => sequences.push(sequence.clone()),
                    Content::Media { media, .. } => check_media(media.as_str())?,
                    _ => {}
                }
            }
            if let Some(phys) = sequence.world.as_ref().and_then(|w| w.physics.as_deref()) {
                for ms in &phys.media_sources {
                    check_media(&ms.media_path)?;
                }
            }
            continue;
        }
        let Some(id) = made.pop() else {
            break;
        };
        if travel.made.contains(&id) {
            continue;
        }
        let media = project
            .media(id.as_str())
            .expect("travelling puts in `made` only media it found in the project");
        travel.made.push(id.clone());
        for step in &media.steps {
            for (named, name) in step.names() {
                match named {
                    Named::Sequence => sequences.push(
                        project
                            .sequence(name)
                            .ok_or_else(|| {
                                format!("media `{id}`'s steps draw sequence `{name}`, which the project has not")
                            })?
                            .id
                            .clone(),
                    ),
                    Named::Clip => sequences.push(home(name).ok_or_else(|| {
                        format!("media `{id}`'s steps name clip `{name}`, which no sequence of the project has")
                    })?),
                    Named::File => {
                        let Some(read) = project.media.iter().find(|m| m.path == name) else {
                            continue;
                        };
                        if !read.steps.is_empty() {
                            made.push(read.id.clone());
                        } else if read.recipe.is_none() {
                            travel.footage.insert(name.to_owned(), read.id.clone());
                        }
                    }
                }
            }
        }
    }
    Ok(travel)
}

/// Export a sequence, the sequences it nests, and those the steps of a media
/// it plays draw. Each cut of footage has a separate media slot; linked
/// picture and sound from the same source share one, and footage the steps of
/// a media read is one slot for every cut of it. Source ranges start at zero,
/// with just enough room for the original transition handles. A media with
/// steps is one the preset makes (`made:<id>`), its steps naming the slots
/// for the footage they read.
pub fn export(
    project: &Project,
    catalog: &Catalog,
    sequence: &Id,
    name: &str,
) -> Result<String, String> {
    let pattern = export_pattern(project, catalog, sequence, name)?;
    Ok(print_document(&pattern, catalog, PrintOptions::default()))
}

fn export_pattern(
    project: &Project,
    catalog: &Catalog,
    sequence: &Id,
    name: &str,
) -> Result<Project, String> {
    valid(project, catalog)?;
    let travel = travelling(project, sequence)?;
    let mut pattern = Project::new(name);
    for id in &travel.sequences {
        pattern.sequences.push(
            project
                .sequence(id.as_str())
                .expect("travelling keeps only sequences it found in the project")
                .clone(),
        );
    }
    pattern.sequences[0].name = name.to_owned();
    let mut slot_ids = project.id_gen();
    let mut groups = BTreeMap::<(Id, Id), usize>::new();
    // Each slot and the source it plays, where a clip plays it.
    let mut ranges: Vec<(Media, Option<(Time, Time)>)> = Vec::new();
    let new_slot = |source: &Media, id: Id| {
        let mut slot = source.clone();
        slot.path = format!("{SLOT}{id}");
        slot.id = id;
        slot.start = Time::ZERO;
        slot.reel = None;
        slot.recipe = None;
        // What it was recorded beside is the project's, and the pattern has no such media.
        slot.sync = None;
        slot.steps.clear();
        slot.video = None;
        slot.audio = None;
        slot
    };
    // Footage a making reads is one slot: the making is of that one file.
    let mut footage_slots = BTreeMap::<Id, Id>::new();
    for footage in travel.footage.values() {
        let source = project
            .media(footage.as_str())
            .expect("travelling keeps as footage only media it found in the project");
        let mut slot = new_slot(source, slot_ids.next("slot"));
        // A model reads its picture.
        slot.video = source.video;
        footage_slots.insert(footage.clone(), slot.id.clone());
        groups.insert((footage.clone(), footage.clone()), ranges.len());
        ranges.push((slot, None));
    }
    let made_paths: BTreeMap<String, String> = travel
        .made
        .iter()
        .map(|id| {
            let media = project
                .media(id.as_str())
                .expect("travelling puts in `made` only media it found in the project");
            (
                media.path.clone(),
                format!("{MADE}{id}{}", extension(&media.path)),
            )
        })
        .collect();
    let mut made: Vec<Media> = travel
        .made
        .iter()
        .map(|id| {
            let mut media = project
                .media(id.as_str())
                .expect("travelling puts in `made` only media it found in the project")
                .clone();
            media.path.clone_from(&made_paths[&media.path]);
            media.start = Time::ZERO;
            media.reel = None;
            media.sync = None;
            for step in &mut media.steps {
                step.rename(|named, name| match named {
                    Named::File => travel
                        .footage
                        .get(name)
                        .map(|footage| format!("{SLOT}{}", footage_slots[footage]))
                        .or_else(|| made_paths.get(name).cloned()),
                    Named::Sequence | Named::Clip => None,
                });
            }
            media
        })
        .collect();
    // The slot each made media is of, frame for frame, by the slot's index.
    let made_of: BTreeMap<Id, usize> = made
        .iter()
        .filter_map(|media| {
            let slot = footage_of(media)?;
            let index = ranges.iter().position(|(m, _)| m.id == slot)?;
            Some((media.id.clone(), index))
        })
        .collect();
    let mut bind_slot = |id: &Id, group: Id, is_video: bool, low: Time, high: Time| -> Option<Id> {
        let (index, replaced) = if travel.made.contains(id) {
            (*made_of.get(id)?, None)
        } else {
            let source = project.media(id.as_str())?;
            let key = if footage_slots.contains_key(id) {
                (id.clone(), id.clone())
            } else {
                (group, id.clone())
            };
            let next = ranges.len();
            let idx = *groups.entry(key).or_insert_with(|| {
                ranges.push((new_slot(source, slot_ids.next("slot")), None));
                next
            });
            let slot = &mut ranges[idx].0;
            if is_video {
                slot.video = source.video;
            } else {
                slot.audio = source.audio;
            }
            (idx, Some(slot.id.clone()))
        };
        let range = &mut ranges[index].1;
        *range = Some(match *range {
            Some((from, to)) => (from.min(low), to.max(high)),
            None => (low, high),
        });
        replaced
    };
    for sequence in &mut pattern.sequences {
        for track in &mut sequence.tracks {
            for clip in &mut track.clips {
                let Some((low, high)) = required_source(clip, &track.transitions, sequence.rate)
                else {
                    continue;
                };
                let Content::Media { media, .. } = &mut clip.content else {
                    continue;
                };
                let group = clip.link.clone().unwrap_or_else(|| clip.id.clone());
                if let Some(slot_id) =
                    bind_slot(media, group, track.kind == TrackKind::Video, low, high)
                {
                    *media = slot_id;
                }
            }
        }
        if let Some(phys) = sequence
            .world
            .as_mut()
            .and_then(|w| w.physics.as_deref_mut())
        {
            for ms in &mut phys.media_sources {
                let Some(source) = project.media(&ms.media_path) else {
                    continue;
                };
                let rate = if ms.rate_scale.is_finite() && ms.rate_scale > 0.0 {
                    ms.rate_scale
                } else {
                    1.0
                };
                let low = Time::from_flicks(ms.source_in_flicks.max(0));
                let high = ms.duration_flicks.map_or(source.duration, |d| {
                    Time::from_flicks(
                        ms.source_in_flicks.max(0) + (d.max(0) as f64 * rate).round() as i64,
                    )
                });
                let is_video = matches!(
                    ms.kind,
                    gauge_model::world::MediaSourceKind::BackdropPlate
                        | gauge_model::world::MediaSourceKind::VideoScreen
                );
                if let Some(slot_id) = bind_slot(&source.id, source.id.clone(), is_video, low, high)
                {
                    ms.media_path = slot_id.to_string();
                }
            }
        }
    }
    // A slot no clip plays is the whole of the footage a making reads.
    let ranges: Vec<(Media, Time, Time)> = ranges
        .into_iter()
        .map(|(media, range)| {
            let (from, to) = range.unwrap_or((Time::ZERO, media.duration));
            (media, from, to)
        })
        .collect();
    let mut offsets: BTreeMap<_, _> = ranges
        .iter()
        .map(|(m, from, _)| (m.id.clone(), *from))
        .collect();
    for media in &mut made {
        if let Some(index) = made_of.get(&media.id) {
            let (_, from, to) = &ranges[*index];
            offsets.insert(media.id.clone(), *from);
            media.duration = *to - *from;
        }
    }
    for sequence in &mut pattern.sequences {
        for clip in sequence.tracks.iter_mut().flat_map(|t| &mut t.clips) {
            if let Content::Media {
                media, source_in, ..
            } = &mut clip.content
                && let Some(offset) = offsets.get(media)
            {
                *source_in -= *offset;
            }
        }
        if let Some(phys) = sequence
            .world
            .as_mut()
            .and_then(|w| w.physics.as_deref_mut())
        {
            for ms in &mut phys.media_sources {
                if let Some(offset) = Id::new(&ms.media_path).ok().and_then(|id| offsets.get(&id)) {
                    ms.source_in_flicks = (ms.source_in_flicks - offset.flicks()).max(0);
                }
            }
        }
    }
    pattern.media = ranges
        .into_iter()
        .map(|(mut media, from, to)| {
            media.duration = to - from;
            media
        })
        .chain(made)
        .collect();
    valid(&pattern, catalog)?;
    Ok(pattern)
}

/// Export a sequence and its dependencies as a `.gpreset` v2 bundle when `options` specify
/// parameters, named kernels, or a `project_dir` containing referenced `ParamType::File` assets
/// (`.glb` meshes, `.cube` LUTs, textures). When none of those v2 features are present, emits
/// standard `gauge 1` text for full backward compatibility.
pub fn export_v2(
    project: &Project,
    catalog: &Catalog,
    sequence: &Id,
    name: &str,
    options: &ExportV2Options<'_>,
) -> Result<String, String> {
    let mut pattern = export_pattern(project, catalog, sequence, name)?;
    for param in options.params {
        validate_param_def(param)?;
    }
    for kernel in options.kernels {
        validate_kernel_def(kernel)?;
    }
    let bundled_assets = match options.project_dir {
        Some(dir) => bundle_file_assets(&mut pattern, catalog, dir)?,
        None => Vec::new(),
    };
    valid(&pattern, catalog)?;
    let body = print_document(&pattern, catalog, PrintOptions::default());
    if options.params.is_empty() && options.kernels.is_empty() && bundled_assets.is_empty() {
        return Ok(body);
    }
    let body_without_header = body
        .strip_prefix("gauge 1\n")
        .or_else(|| body.strip_prefix("gauge 1\r\n"))
        .unwrap_or(&body);
    Ok(format_v2_document(
        options.params,
        options.kernels,
        &bundled_assets,
        body_without_header,
    ))
}

/// The source interval a clip plays plus the handles its transitions read
/// before its first and after its last frame. Handles round up, so the
/// validator's handle check holds for a slot cut to exactly this interval.
fn required_source(clip: &Clip, transitions: &[Transition], rate: Rate) -> Option<(Time, Time)> {
    let (mut low, mut high) = clip.source_range()?;
    let speed = clip.speed();
    for transition in transitions {
        let (before, after) = transition.split_at_cut(rate);
        let head = if transition.to == clip.id {
            speed.played_covering(-before, Time::ZERO)
        } else {
            Time::ZERO
        };
        let tail = if transition.from == clip.id {
            speed.played_covering(clip.duration, clip.duration + after)
        } else {
            Time::ZERO
        };
        // Reverse clips read their head from later source and their tail from earlier.
        if speed.is_reverse() {
            low -= tail;
            high += head;
        } else {
            low -= head;
            high += tail;
        }
    }
    Some((low, high))
}

/// Read and validate a portable preset (`gauge 1` or `gauge preset 2`). Every media input must be
/// a slot or a made media; unbound file paths and hidden, unused sequences are rejected.
pub fn parse(document: &str, catalog: &Catalog) -> Result<Preset, String> {
    parse_with_params(document, catalog, &BTreeMap::new())
}

fn parse_with_params(
    document: &str,
    catalog: &Catalog,
    overrides: &BTreeMap<String, String>,
) -> Result<Preset, String> {
    if is_v2_document(document) {
        let parsed_v2 = parse_v2_sections(document)?;
        let resolved = resolve_param_values(&parsed_v2.params, overrides)?;
        let expanded = expand_v2_body(
            &parsed_v2.body,
            &parsed_v2.params,
            &resolved,
            &parsed_v2.kernels,
        )?;
        let gauge_doc = format!("gauge 1\n{expanded}");
        let project = parse_and_validate_pattern(&gauge_doc, catalog, &parsed_v2.assets)?;
        return Ok(Preset {
            version: 2,
            pattern: project,
            catalog: catalog.clone(),
            params: parsed_v2.params,
            kernels: parsed_v2.kernels,
            assets: parsed_v2.assets,
        });
    }
    if !overrides.is_empty() {
        let unknown = overrides.keys().next().map(String::as_str).unwrap_or("");
        return Err(format!(
            "preset v1 declares no params; unknown param `{unknown}`"
        ));
    }
    let project = parse_and_validate_pattern(document, catalog, &[])?;
    Ok(Preset {
        version: 1,
        pattern: project,
        catalog: catalog.clone(),
        params: Vec::new(),
        kernels: Vec::new(),
        assets: Vec::new(),
    })
}

fn parse_and_validate_pattern(
    document: &str,
    catalog: &Catalog,
    assets: &[PresetAsset],
) -> Result<Project, String> {
    let project = parse_document(document, catalog)
        .map_err(diagnostics)?
        .project;
    valid(&project, catalog)?;
    let root = project
        .sequences
        .first()
        .ok_or("the preset has no sequence")?;
    if root.duration() <= Time::ZERO {
        return Err("the preset is empty".into());
    }
    if !project.retired.is_empty() {
        return Err("presets cannot contain retired ids".into());
    }
    let clips: Vec<&Clip> = project
        .sequences
        .iter()
        .flat_map(|s| &s.tracks)
        .flat_map(|t| &t.clips)
        .collect();
    // The files the preset's makings read, as their steps name them.
    let read: BTreeSet<&str> = project
        .media
        .iter()
        .flat_map(|m| &m.steps)
        .flat_map(Step::names)
        .filter_map(|(named, name)| (named == Named::File).then_some(name))
        .collect();
    for media in &project.media {
        if media.start != Time::ZERO || media.reel.is_some() {
            return Err(format!(
                "media `{}` must be a portable slot with zero timecode",
                media.id
            ));
        }
        if is_made(media) {
            made_media(&project, media)?;
        } else if media.path != format!("{SLOT}{}", media.id) {
            return Err(format!(
                "media `{}` must be a portable slot with zero timecode, `path=\"{SLOT}{}\"`, or one the preset makes, `path=\"{MADE}{}.mp4\"` with the steps that make it under its line",
                media.id, media.id, media.id
            ));
        } else if !media.steps.is_empty() {
            return Err(format!(
                "slot `{}` has steps under it: a media the preset makes has the path `{MADE}{}` and its file's extension",
                media.id, media.id
            ));
        }
        let played = clips
            .iter()
            .any(|c| matches!(&c.content, Content::Media { media: id, .. } if *id == media.id))
            || project.sequences.iter().any(|s| {
                s.world
                    .as_ref()
                    .and_then(|w| w.physics.as_deref())
                    .is_some_and(|p| {
                        p.media_sources
                            .iter()
                            .any(|ms| ms.media_path == media.id.as_str())
                    })
            });
        if !played && !read.contains(media.path.as_str()) {
            return Err(match is_made(media) {
                true => format!(
                    "unused made media `{}`: no clip plays it and no step reads it",
                    media.id
                ),
                false => format!("unused slot `{}`", media.id),
            });
        }
    }
    if order_all(&project, &roots(&project))?.len() != project.sequences.len() {
        return Err("the preset contains sequences outside its pattern".into());
    }
    validate_asset_references(&project, catalog, assets)?;
    Ok(project)
}

/// Where a pattern's sequences are reached from: its first, and each a step
/// of a media it makes draws or holds a clip a step names.
fn roots(pattern: &Project) -> Vec<Id> {
    let mut roots: Vec<Id> = pattern
        .sequences
        .first()
        .map(|s| s.id.clone())
        .into_iter()
        .collect();
    for (named, name) in made(pattern).flat_map(|m| &m.steps).flat_map(Step::names) {
        let found = match named {
            Named::Sequence => pattern.sequence(name).map(|s| s.id.clone()),
            Named::Clip => pattern
                .sequences
                .iter()
                .find(|s| seq_has_entity(s, name))
                .map(|s| s.id.clone()),
            Named::File => None,
        };
        if let Some(id) = found.filter(|id| !roots.contains(id)) {
            roots.push(id);
        }
    }
    roots
}

/// Check a media the preset makes: its path is `made:<id>` and an extension,
/// it names no recipe file, it has steps, and what they name is the pattern's.
fn made_media(pattern: &Project, media: &Media) -> Result<(), String> {
    let id = &media.id;
    let rest = &media.path[MADE.len()..];
    let fits = rest
        .strip_prefix(id.as_str())
        .is_some_and(|ext| ext.is_empty() || ext.strip_prefix('.').is_some_and(plain_extension));
    if !fits {
        return Err(format!(
            "made media `{id}` has the path `{MADE}{id}` and its file's extension, such as `{MADE}{id}.mp4`"
        ));
    }
    if media.recipe.is_some() {
        return Err(format!(
            "made media `{id}` names a recipe file: a preset carries the steps under its line"
        ));
    }
    if media.steps.is_empty() {
        return Err(format!(
            "made media `{id}` has no steps: a preset makes it from the steps under its line"
        ));
    }
    let has_clip = |name: &str| pattern.sequences.iter().any(|s| seq_has_entity(s, name));
    for (named, name) in media.steps.iter().flat_map(Step::names) {
        let missing = match named {
            Named::Sequence => pattern.sequence(name).is_none().then_some("sequence"),
            Named::Clip => (!has_clip(name)).then_some("clip"),
            Named::File => match (name.strip_prefix(SLOT), name.strip_prefix(MADE)) {
                (Some(slot), _) => pattern.media(slot).is_none_or(is_made).then_some("slot"),
                (_, Some(_)) => (!made(pattern).any(|m| m.path == name)).then_some("made media"),
                // A file of the project it is applied to, which its making reads there.
                _ => None,
            },
        };
        if let Some(kind) = missing {
            return Err(format!(
                "made media `{id}`'s steps name {kind} `{name}`, which the preset has not"
            ));
        }
    }
    Ok(())
}

/// How far into `media` a binding may start and still fill `slot`; negative
/// when the media is too short. Errors when it lacks a stream the slot needs.
fn room(slot: &Media, media: &Media) -> Result<Time, String> {
    let missing: Vec<_> = [
        ("video", slot.video.is_some() && media.video.is_none()),
        ("audio", slot.audio.is_some() && media.audio.is_none()),
    ]
    .into_iter()
    .filter_map(|(stream, missing)| missing.then_some(stream))
    .collect();
    if !missing.is_empty() {
        return Err(format!(
            "slot `{}` needs {}, which `{}` lacks",
            slot.id,
            missing.join(" and "),
            media.id
        ));
    }
    Ok(media.duration - slot.duration)
}

/// The latest whole frame of `media` from which it can fill `slot`, or `None`
/// when it lacks a needed stream or enough material.
pub fn latest_start(slot: &Media, media: &Media) -> Option<Time> {
    let room = room(slot, media).ok().filter(|room| !room.is_negative())?;
    Some(media.rate.time_of(media.rate.frames_floor(room)))
}

/// Why a binding of a media the preset makes is refused.
pub fn made_takes_no_binding(id: &str) -> String {
    format!("`{id}` is made by the preset from the steps under its line, so it takes no binding; bind the slots its steps read")
}

/// Captions and title generator text that can be overridden by template clip id.
pub fn text_slots(project: &Project) -> BTreeMap<String, String> {
    let mut slots: BTreeMap<String, String> = project
        .sequences
        .iter()
        .flat_map(|s| &s.tracks)
        .flat_map(|t| &t.clips)
        .filter_map(|clip| match &clip.content {
            Content::Caption { text } => Some((clip.id.to_string(), text.clone())),
            Content::Generator { fx, params, .. } if fx == "title" => {
                let text = match params.get("text") {
                    Some(Param::Static(Value::Text(t))) => t.clone(),
                    _ => String::new(),
                };
                Some((clip.id.to_string(), text))
            }
            _ => None,
        })
        .collect();
    for ov in project
        .sequences
        .iter()
        .filter_map(|s| s.world.as_ref()?.output.as_deref())
        .flat_map(|o| &o.overlays)
    {
        if matches!(
            ov.kind,
            gauge_model::world::OverlayKind::Title | gauge_model::world::OverlayKind::Subtitle
        ) {
            slots.insert(ov.id.clone(), ov.text.clone().unwrap_or_default());
        }
    }
    slots
}

/// Replace a target sequence with a bound pattern, leaving other sequences and
/// all existing media intact. Fresh ids avoid both live and retired identifiers.
/// No project state changes here: callers stage the returned script as a proposal.
pub fn instantiate(
    project: &Project,
    catalog: &Catalog,
    document: &str,
    target: &Id,
    bindings: &BTreeMap<String, Binding>,
    texts: &BTreeMap<String, String>,
) -> Result<String, String> {
    instantiate_with_ids(project, catalog, document, target, bindings, texts)
        .map(|(script, _)| script)
}

/// [`instantiate`], with the id each of the pattern's sequences, clips,
/// markers, transitions and links was given in the project, by the id the
/// pattern has for it: what was `sa` in the preset may be `p9` here, and
/// whoever applied it goes on by that name. A slot is given the media it
/// was bound to, and the pattern's first sequence the target's id. A media
/// the preset makes is given the id of the new media it became, whose file
/// is `shots/<id>` and the extension it had, and whose steps are added after
/// the sequences they draw, naming the ids those were given and the paths of
/// the media bound to the slots they read.
pub fn instantiate_with_ids(
    project: &Project,
    catalog: &Catalog,
    document: &str,
    target: &Id,
    bindings: &BTreeMap<String, Binding>,
    texts: &BTreeMap<String, String>,
) -> Result<(String, BTreeMap<String, String>), String> {
    let inst = instantiate_v2(
        project,
        catalog,
        document,
        target,
        bindings,
        texts,
        &BTreeMap::new(),
    )?;
    Ok((inst.script, inst.ids))
}

/// Instantiate a v1 or v2 `.gpreset`, applying `params` overrides (for `gauge preset 2`),
/// slot `bindings`, and `texts`, and returning the edit script, id mapping, and any bundled
/// binary assets (`.glb`, `.cube`, etc.) to stage atomically via CAS.
pub fn instantiate_v2(
    project: &Project,
    catalog: &Catalog,
    document: &str,
    target: &Id,
    bindings: &BTreeMap<String, Binding>,
    texts: &BTreeMap<String, String>,
    params: &BTreeMap<String, String>,
) -> Result<InstantiatedPreset, String> {
    let Preset {
        mut pattern,
        catalog: carried,
        assets: preset_assets,
        ..
    } = parse_with_params(document, catalog, params)?;
    let catalog = &carried;
    let destination = project
        .sequence(target.as_str())
        .ok_or_else(|| format!("no sequence `{target}`"))?;
    if destination.tracks.iter().any(|t| t.locked) {
        return Err("unlock the target sequence's tracks before applying a preset".into());
    }
    if project
        .sequences
        .iter()
        .flat_map(|s| &s.tracks)
        .flat_map(|t| &t.clips)
        .any(|c| matches!(&c.content, Content::Sequence { sequence, .. } if sequence == target))
    {
        return Err("cannot replace a sequence used by another sequence".into());
    }
    for slot in bindings.keys() {
        match pattern.media(slot) {
            None => return Err(format!("unknown slot `{slot}`")),
            Some(media) if is_made(media) => return Err(made_takes_no_binding(slot)),
            Some(_) => {}
        }
    }
    for slot in slots(&pattern) {
        let binding = bindings
            .get(slot.id.as_str())
            .ok_or_else(|| format!("missing binding for `{}`", slot.id))?;
        let media = project
            .media(binding.media.as_str())
            .ok_or_else(|| format!("no media `{}`", binding.media))?;
        if binding.from.is_negative() || binding.from > room(slot, media)? {
            return Err(format!("slot `{}` needs {} of media from {} (including transition handles), but `{}` is {} long",
                slot.id, slot.duration, binding.from, media.id, media.duration));
        }
    }
    let allowed_texts = text_slots(&pattern);
    for key in texts.keys() {
        if !allowed_texts.contains_key(key) {
            return Err(format!("unknown text slot `{key}`"));
        }
    }
    let staged_assets = rewrite_asset_references(&mut pattern, catalog, &preset_assets)?;
    let root = pattern.sequences[0].id.clone();
    let sequence_order = order_all(&pattern, &roots(&pattern))?;
    let mut generator = project.id_gen();
    // The clips that play music a binding re-times, and its onsets.
    let mut beats = BTreeMap::<Id, &[Time]>::new();
    let mut ids = BTreeMap::new();
    ids.insert(root.clone(), target.clone());
    // A media the preset makes is a new one of the project's, its file by its id.
    let mut made_paths = BTreeMap::<String, String>::new();
    for media in made(&pattern) {
        let extension = &media.path[MADE.len() + media.id.as_str().len()..];
        let (id, path) = loop {
            let id = generator.next("p");
            let path = format!("{MADE_FOLDER}/{id}{extension}");
            if !project.media.iter().any(|m| m.path == path) {
                break (id, path);
            }
        };
        ids.insert(media.id.clone(), id);
        made_paths.insert(media.path.clone(), path);
    }
    for id in pattern.ids() {
        if !ids.contains_key(id) {
            ids.insert(id.clone(), generator.next("p"));
        }
    }
    // Each made media as the project has it: a matte or a plate of footage is
    // of the media bound to its slot, frame for frame, and its clips move with
    // that slot's.
    let mut made_shift = BTreeMap::<Id, Time>::new();
    let mut made_media = Vec::new();
    for media in made(&pattern) {
        let mut placed = media.clone();
        placed.id = ids[&media.id].clone();
        placed.path.clone_from(&made_paths[&media.path]);
        if let Some(slot) = footage_of(media) {
            let binding = &bindings[slot.as_str()];
            let bound = project
                .media(binding.media.as_str())
                .expect("parse checked the step names a slot, and the slots loop its binding");
            placed.rate = bound.rate;
            placed.drop_frame = bound.drop_frame;
            placed.duration = bound.duration;
            placed.video = bound.video;
            made_shift.insert(media.id.clone(), binding.from);
        }
        for step in &mut placed.steps {
            step.rename(|named, name| match named {
                Named::Sequence | Named::Clip => Id::new(name)
                    .ok()
                    .and_then(|id| ids.get(&id))
                    .map(Id::to_string),
                Named::File => match name.strip_prefix(SLOT) {
                    Some(slot) => bindings
                        .get(slot)
                        .and_then(|binding| project.media(binding.media.as_str()))
                        .map(|bound| bound.path.clone()),
                    None => made_paths.get(name).cloned(),
                },
            });
        }
        made_media.push(placed);
    }
    for sequence in &mut pattern.sequences {
        sequence.id = ids[&sequence.id].clone();
        for marker in &mut sequence.markers {
            marker.id = ids[&marker.id].clone();
        }
        for track in &mut sequence.tracks {
            for transition in &mut track.transitions {
                transition.id = ids[&transition.id].clone();
                transition.from = ids[&transition.from].clone();
                transition.to = ids[&transition.to].clone();
            }
            for clip in &mut track.clips {
                if let Some(text) = texts.get(clip.id.as_str()) {
                    match &mut clip.content {
                        Content::Caption { text: current } => current.clone_from(text),
                        Content::Generator { params, .. } => {
                            params.insert("text".into(), Param::Static(Value::Text(text.clone())));
                        }
                        _ => unreachable!("checked text slot"),
                    }
                }
                clip.id = ids[&clip.id].clone();
                clip.link = clip.link.as_ref().map(|id| ids[id].clone());
                clip.follows = clip.follows.as_ref().map(|id| ids[id].clone());
                // A look's time that lands on a marker follows its new id.
                for effect in &mut clip.effects {
                    let Some(def) = catalog.fx(effect.fx.as_str()) else {
                        continue;
                    };
                    for (name, param) in &mut effect.params {
                        let time = def.find(name).is_some_and(|d| d.ty == ParamType::Time);
                        if let (true, Param::Static(Value::Text(marker))) = (time, param)
                            && let Some(id) =
                                Id::new(marker.as_str()).ok().and_then(|id| ids.get(&id))
                        {
                            *marker = id.to_string();
                        }
                    }
                }
                match &mut clip.content {
                    Content::Media {
                        media, source_in, ..
                    } => match bindings.get(media.as_str()) {
                        Some(binding) => {
                            *media = binding.media.clone();
                            *source_in += binding.from;
                            if !binding.beats.is_empty() {
                                beats.insert(clip.id.clone(), &binding.beats);
                            }
                        }
                        None => {
                            if let Some(shift) = made_shift.get(media) {
                                *source_in += *shift;
                            }
                            *media = ids[media].clone();
                        }
                    },
                    Content::Sequence { sequence, .. } => *sequence = ids[sequence].clone(),
                    _ => {}
                }
            }
        }
        if let Some(world) = sequence.world.as_mut() {
            if let Some(phys) = world.physics.as_deref_mut() {
                for ms in &mut phys.media_sources {
                    if let Some(binding) = bindings.get(ms.media_path.as_str()) {
                        ms.media_path = binding.media.to_string();
                        ms.source_in_flicks += binding.from.flicks();
                    } else if let Ok(id) = Id::new(&ms.media_path) {
                        if let Some(shift) = made_shift.get(&id) {
                            ms.source_in_flicks += shift.flicks();
                        }
                        if let Some(mapped) = ids.get(&id) {
                            ms.media_path = mapped.to_string();
                        }
                    }
                }
            }
            if let Some(out) = world.output.as_deref_mut() {
                for ov in &mut out.overlays {
                    if let Some(text) = texts.get(ov.id.as_str()) {
                        ov.text = Some(text.clone());
                    }
                }
            }
        }
    }
    for sequence in &mut pattern.sequences {
        place_on_beats(sequence, &beats);
    }
    let mut ops = Vec::new();
    let clips: Vec<_> = destination
        .tracks
        .iter()
        .flat_map(|t| &t.clips)
        .map(|c| c.id.clone())
        .collect();
    if !clips.is_empty() {
        ops.push(Op::Delete { clips });
    }
    for marker in &destination.markers {
        ops.push(Op::RemoveMarker {
            id: marker.id.clone(),
        });
    }
    for track in &destination.tracks {
        ops.push(Op::RemoveTrack {
            sequence: target.clone(),
            track: track.id.clone(),
        });
    }
    // The media first, for the clips that play them; their steps last, once
    // the sequences they draw and the clips they name are there.
    let mut steps = Vec::new();
    for mut media in made_media {
        for step in std::mem::take(&mut media.steps) {
            steps.push(Op::AddStep {
                media: media.id.clone(),
                index: None,
                step,
            });
        }
        ops.push(Op::AddMedia(media));
    }
    for original in sequence_order {
        let sequence = pattern
            .sequence(ids[&original].as_str())
            .expect("each sequence of the pattern was given its new id above");
        if original == root {
            ops.push(Op::SetSequence {
                sequence: target.clone(),
                change: SequenceChange {
                    name: Some(sequence.name.clone()),
                    rate: Some(sequence.rate),
                    size: Some((sequence.width, sequence.height)),
                    sample_rate: Some(sequence.sample_rate),
                    color: Some(sequence.color),
                    start: Some((sequence.start, sequence.drop_frame)),
                    metres: Some(sequence.metres),
                    warp: Some(sequence.warp.clone()),
                },
            });
            if destination.world.is_some() && sequence.world.is_none() {
                ops.push(Op::SetWorld {
                    sequence: target.clone(),
                    world: None,
                });
            }
        } else {
            let mut empty = sequence.clone();
            empty.tracks.clear();
            empty.markers.clear();
            empty.world = None;
            ops.push(Op::AddSequence(empty));
        }
        if sequence.world.is_some() {
            ops.push(Op::SetWorld {
                sequence: sequence.id.clone(),
                world: sequence.world.clone(),
            });
        }
        append_sequence(sequence, &mut ops);
    }
    ops.extend(steps);
    let script = print_ops(project, catalog, &ops);
    apply_script(project, catalog, &script).map_err(diagnostics)?;
    // A slot became the media it was bound to.
    let ids = ids
        .into_iter()
        .map(|(pattern, placed)| {
            let placed = bindings
                .get(pattern.as_str())
                .map_or(placed, |binding| binding.media.clone());
            (pattern.to_string(), placed.to_string())
        })
        .collect();
    Ok(InstantiatedPreset {
        script,
        ids,
        assets: staged_assets,
    })
}

/// Move each of `sequence`'s markers over a clip in `beats` to the onset of
/// its music nearest it, on a whole frame and after the marker before; the
/// looks whose times land on them follow. Markers over other clips, or with
/// no onset left in their clip, stay.
fn place_on_beats(sequence: &mut Sequence, beats: &BTreeMap<Id, &[Time]>) {
    let rate = sequence.rate;
    let clips: Vec<(&Clip, &[Time])> = sequence
        .tracks
        .iter()
        .flat_map(|t| &t.clips)
        .filter_map(|clip| beats.get(&clip.id).map(|onsets| (clip, *onsets)))
        .collect();
    if clips.is_empty() {
        return;
    }
    let mut order: Vec<usize> = (0..sequence.markers.len()).collect();
    order.sort_by_key(|&index| sequence.markers[index].at);
    let mut moved = Vec::new();
    let mut last: Option<Time> = None;
    for index in order {
        let at = sequence.markers[index].at;
        let Some((clip, onsets)) = clips
            .iter()
            .find(|(clip, _)| clip.start <= at && at < clip.end())
        else {
            continue;
        };
        let nearest = onsets
            .iter()
            .filter(|onset| {
                clip.source_range()
                    .is_some_and(|(low, high)| (low..high).contains(*onset))
            })
            .filter_map(|onset| clip.played_at(*onset))
            .map(|time| rate.round(time))
            .filter(|time| clip.start <= *time && *time < clip.end())
            .filter(|time| last.is_none_or(|last| *time > last))
            .min_by(|a, b| {
                let distance = |time: &Time| (time.seconds() - at.seconds()).abs();
                distance(a).total_cmp(&distance(b))
            });
        let placed = nearest.unwrap_or(at);
        moved.push((index, placed));
        last = Some(last.map_or(placed, |last| last.max(placed)));
    }
    for (index, placed) in moved {
        sequence.markers[index].at = placed;
    }
}

fn append_sequence(sequence: &Sequence, ops: &mut Vec<Op>) {
    // Markers first: a look's time may land on one.
    for marker in &sequence.markers {
        ops.push(Op::AddMarker {
            sequence: sequence.id.clone(),
            id: Some(marker.id.clone()),
            at: marker.at,
            duration: marker.duration,
            name: marker.name.clone(),
            color: marker.color,
            note: marker.note.clone(),
        });
    }
    let mut links = BTreeMap::<Id, Vec<Id>>::new();
    let mut follows = Vec::new();
    // Every track before any clip: an effect may name another track, as a
    // track matte names the one above it.
    for track in &sequence.tracks {
        ops.push(Op::AddTrack {
            sequence: sequence.id.clone(),
            id: track.id.clone(),
            kind: track.kind,
            index: None,
        });
    }
    for track in &sequence.tracks {
        for clip in &track.clips {
            ops.push(Op::Overwrite {
                sequence: sequence.id.clone(),
                at: clip.start,
                duration: clip.duration,
                targets: vec![(
                    track.id.clone(),
                    NewClip {
                        id: Some(clip.id.clone()),
                        content: clip.content.clone(),
                        name: clip.name.clone(),
                        props: clip.props.clone(),
                    },
                )],
            });
            if !clip.enabled {
                ops.push(Op::Set {
                    clip: clip.id.clone(),
                    changes: vec![ClipChange::Enabled(false)],
                });
            }
            for effect in &clip.effects {
                ops.push(Op::FxAdd {
                    clip: clip.id.clone(),
                    effect: effect.clone(),
                    index: None,
                });
            }
            if let Some(link) = &clip.link {
                links.entry(link.clone()).or_default().push(clip.id.clone());
            }
            if let Some(followed) = &clip.follows {
                follows.push((clip.id.clone(), followed.clone()));
            }
        }
        for transition in &track.transitions {
            ops.push(Op::AddTransition {
                id: Some(transition.id.clone()),
                from: transition.from.clone(),
                to: transition.to.clone(),
                fx: transition.fx.clone(),
                version: transition.version,
                duration: transition.duration,
                align: transition.align,
                params: transition.params.clone(),
            });
        }
    }
    // Once every clip is placed, and before any is linked: attaching one takes what is
    // linked to it, and each says for itself what it follows.
    for (clip, to) in follows {
        ops.push(Op::Attach {
            clips: vec![clip],
            to,
        });
    }
    for (group, clips) in links {
        ops.push(Op::Link {
            clips,
            group: Some(group),
        });
    }
    // Lock only after all content and link groups have been installed.
    for track in &sequence.tracks {
        ops.push(Op::SetTrack {
            sequence: sequence.id.clone(),
            track: track.id.clone(),
            change: TrackChange {
                name: Some(track.name.clone()),
                enabled: Some(track.enabled),
                locked: Some(track.locked),
                muted: Some(track.muted),
                solo: Some(track.solo),
                params: track
                    .params
                    .iter()
                    .map(|(k, v)| (k.clone(), Some(v.clone())))
                    .collect(),
            },
        });
        for effect in &track.effects {
            ops.push(Op::TrackFx {
                sequence: sequence.id.clone(),
                track: track.id.clone(),
                change: gauge_model::ChannelFx::Add {
                    effect: effect.clone(),
                    index: None,
                },
            });
        }
        if track.role.is_some() || !track.sync_locked {
            ops.push(Op::SetTrackRole {
                sequence: sequence.id.clone(),
                track: track.id.clone(),
                change: TrackRoleChange {
                    role: Some(track.role.clone()),
                    sync_locked: Some(track.sync_locked),
                },
            });
        }
    }
}

// ---------------------------------------------------------------------------
// .gpreset v2 (`gauge preset 2`): params, named kernels, embedded CAS assets
// ---------------------------------------------------------------------------

struct ParsedV2 {
    params: Vec<PresetParam>,
    kernels: Vec<PresetKernel>,
    assets: Vec<PresetAsset>,
    body: String,
}

fn is_v2_document(document: &str) -> bool {
    document
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty() && !line.starts_with('#'))
        == Some(PRESET_V2_HEADER)
}

fn parse_v2_sections(document: &str) -> Result<ParsedV2, String> {
    let lines: Vec<&str> = document.lines().collect();
    let mut idx = 0usize;
    while idx < lines.len() {
        let trimmed = lines[idx].trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            idx += 1;
            continue;
        }
        if trimmed == PRESET_V2_HEADER {
            idx += 1;
            break;
        }
        return Err(format!("expected `{PRESET_V2_HEADER}` header"));
    }

    let (mut params, mut param_names) = (Vec::new(), BTreeSet::new());
    let (mut kernels, mut kernel_names) = (Vec::new(), BTreeSet::new());
    let (mut assets, mut asset_ids, mut asset_paths) =
        (Vec::new(), BTreeSet::new(), BTreeSet::new());

    while idx < lines.len() {
        let raw = lines[idx];
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            idx += 1;
            continue;
        }
        if trimmed.starts_with("project ") || trimmed == "project" {
            break;
        }
        if let Some(rest) = trimmed.strip_prefix("param ") {
            let param = parse_param_line(rest)?;
            if !param_names.insert(param.name.clone()) {
                return Err(format!("duplicate preset param `{}`", param.name));
            }
            params.push(param);
            idx += 1;
        } else if let Some(rest) = trimmed.strip_prefix("kernel ") {
            let kernel = parse_kernel_line(rest)?;
            if !kernel_names.insert(kernel.name.clone()) {
                return Err(format!("duplicate preset kernel `{}`", kernel.name));
            }
            kernels.push(kernel);
            idx += 1;
        } else if let Some(rest) = trimmed.strip_prefix("asset ") {
            let (id, path, sha256) = parse_asset_header(rest)?;
            if !asset_ids.insert(id.clone()) {
                return Err(format!("duplicate preset asset `{id}`"));
            }
            if !asset_paths.insert(path.clone()) {
                return Err(format!("duplicate preset asset path `{path}`"));
            }
            idx += 1;
            let mut b64 = String::new();
            while idx < lines.len() {
                let next = lines[idx];
                let nt = next.trim();
                if nt.is_empty() || nt.starts_with('#') {
                    idx += 1;
                    continue;
                }
                if !next.starts_with([' ', '\t']) {
                    break;
                }
                let chunk = parse_quoted_str(nt).ok_or_else(|| {
                    format!("asset `{id}` data line must be a quoted base64 string")
                })?;
                b64.push_str(&chunk);
                idx += 1;
            }
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(b64.as_bytes())
                .map_err(|e| format!("asset `{id}` invalid base64: {e}"))?;
            if bytes.len() > MAX_ASSET_BYTES {
                return Err(format!("asset `{id}` exceeds {MAX_ASSET_BYTES} bytes"));
            }
            let actual_sha = sha256_hex(&bytes);
            if actual_sha != sha256 {
                return Err(format!("asset `{id}` sha256 mismatch: header says `{sha256}`, payload hashes to `{actual_sha}`"));
            }
            assets.push(PresetAsset {
                id,
                path,
                sha256,
                bytes,
            });
        } else {
            return Err(format!(
                "unexpected preset v2 header directive before `project`: `{trimmed}`"
            ));
        }
    }
    if idx >= lines.len() {
        return Err("preset v2 is missing `project` body".into());
    }
    Ok(ParsedV2 {
        params,
        kernels,
        assets,
        body: lines[idx..].join("\n"),
    })
}

fn parse_param_line(rest: &str) -> Result<PresetParam, String> {
    let (name_part, after_colon) = rest
        .split_once(':')
        .ok_or_else(|| format!("param declaration missing `:`: `param {rest}`"))?;
    let name = name_part.trim().to_owned();
    if !is_ident(&name, false) {
        return Err(format!("invalid preset param name `{name}`"));
    }
    let tokens = split_kv_tokens(after_colon.trim())?;
    let kind = tokens
        .first()
        .ok_or_else(|| format!("param `{name}` missing type (text|color|number|enum)"))?;
    let (mut default, mut min, mut max, mut options) = (None, None, None, None);
    let parse_f64 = |k: &str, v: &str| {
        v.parse::<f64>()
            .ok()
            .filter(|n| n.is_finite())
            .ok_or_else(|| format!("param `{name}` invalid {k} `{v}`"))
    };
    for tok in &tokens[1..] {
        let (k, v) = tok
            .split_once('=')
            .ok_or_else(|| format!("param `{name}` expected key=value, got `{tok}`"))?;
        match k {
            "default" => default = Some(unquote_if_quoted(v)?),
            "min" => min = Some(parse_f64(k, v)?),
            "max" => max = Some(parse_f64(k, v)?),
            "options" => options = Some(parse_brace_list(v)?),
            other => return Err(format!("param `{name}` has unknown attribute `{other}`")),
        }
    }
    let ty = match kind.as_str() {
        "text" | "color" => {
            if min.is_some() || max.is_some() || options.is_some() {
                return Err(format!(
                    "{kind} param `{name}` does not take min/max/options"
                ));
            }
            if kind == "text" {
                PresetParamType::Text
            } else {
                PresetParamType::Color
            }
        }
        "number" => {
            if options.is_some() {
                return Err(format!("number param `{name}` does not take options"));
            }
            if let (Some(lo), Some(hi)) = (min, max)
                && lo > hi
            {
                return Err(format!("number param `{name}` has min > max"));
            }
            PresetParamType::Number { min, max }
        }
        "enum" => {
            if min.is_some() || max.is_some() {
                return Err(format!("enum param `{name}` does not take min/max"));
            }
            let opts = options
                .ok_or_else(|| format!("enum param `{name}` requires options={{a,b,...}}"))?;
            if opts.is_empty() {
                return Err(format!("enum param `{name}` options cannot be empty"));
            }
            PresetParamType::Enum { options: opts }
        }
        other => {
            return Err(format!(
                "param `{name}` has unsupported type `{other}` (expected text|color|number|enum)"
            ));
        }
    };
    let default = default.ok_or_else(|| format!("param `{name}` requires `default=...`"))?;
    let param = PresetParam { name, ty, default };
    validate_param_def(&param)?;
    Ok(param)
}

fn parse_kernel_line(rest: &str) -> Result<PresetKernel, String> {
    let tokens = split_kv_tokens(rest.trim())?;
    let name = tokens
        .first()
        .cloned()
        .ok_or("kernel declaration missing name")?;
    if !is_ident(&name, true) {
        return Err(format!("invalid preset kernel name `{name}`"));
    }
    let (mut kind, mut op, mut code) = (None, None, None);
    for tok in &tokens[1..] {
        let (k, v) = tok
            .split_once('=')
            .ok_or_else(|| format!("kernel `{name}` expected key=value, got `{tok}`"))?;
        let val = unquote_if_quoted(v)?;
        match k {
            "kind" => {
                kind = Some(match val.as_str() {
                    "fx" => PresetKernelKind::Fx,
                    "transition" => PresetKernelKind::Transition,
                    other => {
                        return Err(format!(
                            "kernel `{name}` invalid kind `{other}` (expected fx|transition)"
                        ))
                    }
                });
            }
            "op" => op = Some(val),
            "code" => code = Some(val),
            other => return Err(format!("kernel `{name}` has unknown attribute `{other}`")),
        }
    }
    let kernel = PresetKernel {
        kind: kind.ok_or_else(|| format!("kernel `{name}` requires `kind=fx|transition`"))?,
        code: code.ok_or_else(|| format!("kernel `{name}` requires `code=\"...\"`"))?,
        name,
        op,
    };
    validate_kernel_def(&kernel)?;
    Ok(kernel)
}

fn parse_asset_header(rest: &str) -> Result<(String, String, String), String> {
    let tokens = split_kv_tokens(rest.trim())?;
    let id = tokens
        .first()
        .cloned()
        .ok_or("asset declaration missing id")?;
    if !is_asset_ident(&id) {
        return Err(format!("invalid preset asset id `{id}`"));
    }
    let (mut path, mut sha256, mut encoding) = (None, None, None);
    for tok in &tokens[1..] {
        let (k, v) = tok
            .split_once('=')
            .ok_or_else(|| format!("asset `{id}` expected key=value, got `{tok}`"))?;
        let val = unquote_if_quoted(v)?;
        match k {
            "path" => path = Some(val),
            "sha256" => sha256 = Some(val),
            "encoding" => encoding = Some(val),
            other => return Err(format!("asset `{id}` has unknown attribute `{other}`")),
        }
    }
    let path = path.ok_or_else(|| format!("asset `{id}` requires `path=\"assets/...\"`"))?;
    validate_asset_path(&path)?;
    let sha256 = sha256.ok_or_else(|| format!("asset `{id}` requires `sha256=\"...\"`"))?;
    if sha256.len() != 64
        || !sha256
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(format!(
            "asset `{id}` sha256 must be 64 lowercase hex characters"
        ));
    }
    let encoding = encoding.unwrap_or_else(|| "base64".into());
    if encoding != "base64" {
        return Err(format!(
            "asset `{id}` unsupported encoding `{encoding}` (expected base64)"
        ));
    }
    Ok((id, path, sha256))
}

fn validate_param_def(param: &PresetParam) -> Result<(), String> {
    if !is_ident(&param.name, false) {
        return Err(format!("invalid preset param name `{}`", param.name));
    }
    validate_param_value(&param.name, &param.ty, &param.default)
}

fn validate_param_value(name: &str, ty: &PresetParamType, value: &str) -> Result<(), String> {
    match ty {
        PresetParamType::Text => Ok(()),
        PresetParamType::Color => {
            let hex = value.strip_prefix('#').ok_or_else(|| {
                format!("color param `{name}` must start with `#` (got `{value}`)")
            })?;
            if (hex.len() != 6 && hex.len() != 8) || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(format!(
                    "color param `{name}` must be `#RRGGBB` or `#RRGGBBAA` (got `{value}`)"
                ));
            }
            Ok(())
        }
        PresetParamType::Number { min, max } => {
            let n = value
                .parse::<f64>()
                .ok()
                .filter(|n| n.is_finite())
                .ok_or_else(|| {
                    format!("number param `{name}` must be a finite number (got `{value}`)")
                })?;
            if let Some(lo) = min
                && n < *lo
            {
                return Err(format!("number param `{name}` value {n} is below min {lo}"));
            }
            if let Some(hi) = max
                && n > *hi
            {
                return Err(format!("number param `{name}` value {n} is above max {hi}"));
            }
            Ok(())
        }
        PresetParamType::Enum { options } => {
            if !options.iter().any(|opt| opt == value) {
                return Err(format!(
                    "enum param `{name}` value `{value}` is not one of {{{}}}",
                    options.join(",")
                ));
            }
            Ok(())
        }
    }
}

fn validate_kernel_def(kernel: &PresetKernel) -> Result<(), String> {
    if !is_ident(&kernel.name, true) {
        return Err(format!("invalid preset kernel name `{}`", kernel.name));
    }
    if kernel.code.trim().is_empty() {
        return Err(format!(
            "preset kernel `{}` code cannot be empty",
            kernel.name
        ));
    }
    Ok(())
}

fn validate_asset_path(path: &str) -> Result<(), String> {
    if !path.starts_with("assets/") || path.contains('\\') || path.contains("//") {
        return Err(format!(
            "preset asset path `{path}` must be a normalized relative path under `assets/`"
        ));
    }
    let rest = &path["assets/".len()..];
    if rest.is_empty() {
        return Err(format!("preset asset path `{path}` has no filename"));
    }
    for seg in rest.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(format!(
                "preset asset path `{path}` contains invalid segment"
            ));
        }
    }
    Ok(())
}

fn resolve_param_values(
    defs: &[PresetParam],
    overrides: &BTreeMap<String, String>,
) -> Result<BTreeMap<String, String>, String> {
    let by_name: BTreeMap<&str, &PresetParam> = defs.iter().map(|p| (p.name.as_str(), p)).collect();
    for key in overrides.keys() {
        if !by_name.contains_key(key.as_str()) {
            return Err(format!("unknown preset param `{key}`"));
        }
    }
    let mut resolved = BTreeMap::new();
    for def in defs {
        let value = overrides
            .get(&def.name)
            .cloned()
            .unwrap_or_else(|| def.default.clone());
        validate_param_value(&def.name, &def.ty, &value)?;
        resolved.insert(def.name.clone(), value);
    }
    Ok(resolved)
}

fn expand_v2_body(
    body: &str,
    param_defs: &[PresetParam],
    values: &BTreeMap<String, String>,
    kernels: &[PresetKernel],
) -> Result<String, String> {
    let substituted = substitute_params(body, param_defs, values)?;
    inline_preset_kernels(&substituted, kernels)
}

/// Lex-aware `$name` / `${name}` substitution with `$$` literal escape.
fn substitute_params(
    body: &str,
    param_defs: &[PresetParam],
    values: &BTreeMap<String, String>,
) -> Result<String, String> {
    let types: BTreeMap<&str, &PresetParamType> = param_defs
        .iter()
        .map(|p| (p.name.as_str(), &p.ty))
        .collect();
    let chars: Vec<char> = body.chars().collect();
    let (mut out, mut i, mut in_string, mut escaped) =
        (String::with_capacity(body.len()), 0, false, false);
    while i < chars.len() {
        let c = chars[i];
        if in_string && (escaped || c == '\\' || c == '"') {
            escaped = !escaped && c == '\\';
            if !escaped && c == '"' {
                in_string = false;
            }
            out.push(c);
            i += 1;
            continue;
        }
        if !in_string && c == '"' {
            in_string = true;
            out.push(c);
            i += 1;
            continue;
        }
        if c == '$' && i + 1 < chars.len() {
            let next = chars[i + 1];
            if next == '$' {
                out.push('$');
                i += 2;
                continue;
            }
            let span = if next == '{' {
                let mut end = i + 2;
                while end < chars.len() && chars[end] != '}' {
                    end += 1;
                }
                if end >= chars.len() {
                    return Err("unclosed `${...}` preset param reference".into());
                }
                Some((i + 2, end, end + 1))
            } else if next.is_ascii_alphabetic() || next == '_' {
                let mut end = i + 1;
                while end < chars.len()
                    && (chars[end].is_ascii_alphanumeric() || matches!(chars[end], '_' | '-'))
                {
                    end += 1;
                }
                Some((i + 1, end, end))
            } else {
                None
            };
            if let Some((from, to, resume)) = span {
                let name: String = chars[from..to].iter().collect();
                let value = values
                    .get(&name)
                    .ok_or_else(|| format!("unknown preset param `{name}`"))?;
                push_substituted_value(&mut out, value, types[name.as_str()], in_string);
                i = resume;
                continue;
            }
        }
        out.push(c);
        i += 1;
    }
    Ok(out)
}

fn push_substituted_value(out: &mut String, value: &str, ty: &PresetParamType, in_string: bool) {
    if in_string {
        out.push_str(&escape_gauge_str(value));
        return;
    }
    match ty {
        PresetParamType::Text => {
            out.push('"');
            out.push_str(&escape_gauge_str(value));
            out.push('"');
        }
        PresetParamType::Color | PresetParamType::Number { .. } => {
            out.push_str(value);
        }
        PresetParamType::Enum { .. } => {
            if !value.is_empty()
                && value
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
            {
                out.push_str(value);
            } else {
                out.push('"');
                out.push_str(&escape_gauge_str(value));
                out.push('"');
            }
        }
    }
}

/// Inline `stdlib="preset:<name>"` or `stdlib=preset:<name>` references to declared v2 kernels.
fn inline_preset_kernels(body: &str, kernels: &[PresetKernel]) -> Result<String, String> {
    let by_name: BTreeMap<&str, &PresetKernel> =
        kernels.iter().map(|k| (k.name.as_str(), k)).collect();
    let mut out_lines = Vec::new();
    for line in body.lines() {
        if !line.contains("stdlib=") {
            out_lines.push(line.to_owned());
            continue;
        }
        let mut expanded = line.to_owned();
        while let Some(pos) = expanded.find("stdlib=") {
            let after = &expanded[pos + "stdlib=".len()..];
            let (raw_val, consumed) = if let Some(quoted) = after.strip_prefix('"') {
                let Some(end_q) = quoted.find('"') else {
                    break;
                };
                (&quoted[..end_q], 1 + end_q + 1)
            } else {
                let end = after.find(char::is_whitespace).unwrap_or(after.len());
                (&after[..end], end)
            };
            let Some(kernel_name) = raw_val.strip_prefix(KERNEL_PREFIX) else {
                break;
            };
            let kernel = by_name
                .get(kernel_name)
                .ok_or_else(|| format!("unknown preset kernel `{kernel_name}`"))?;
            let is_transition = expanded.trim_start().starts_with("transition ");
            if is_transition && kernel.kind != PresetKernelKind::Transition {
                return Err(format!(
                    "preset kernel `{kernel_name}` has kind=fx, cannot be used on a transition"
                ));
            }
            if !is_transition && kernel.kind != PresetKernelKind::Fx {
                return Err(format!(
                    "preset kernel `{kernel_name}` has kind=transition, cannot be used on an effect"
                ));
            }
            let mut replacement = String::new();
            if let Some(op) = &kernel.op
                && !expanded.contains(" op=")
            {
                replacement.push_str(&format!("op={op} "));
            }
            replacement.push_str(&format!("code=\"{}\"", escape_gauge_str(&kernel.code)));
            expanded.replace_range(pos..pos + "stdlib=".len() + consumed, &replacement);
        }
        out_lines.push(expanded);
    }
    Ok(out_lines.join("\n"))
}

fn visit_file_params_mut(
    project: &mut Project,
    catalog: &Catalog,
    mut f: impl FnMut(&mut String) -> Result<(), String>,
) -> Result<(), String> {
    let mut visit_map = |fx_id: &str, params: &mut gauge_model::Params| -> Result<(), String> {
        let Some(def) = catalog.fx(fx_id) else {
            return Ok(());
        };
        for pdef in &def.params {
            if matches!(pdef.ty, ParamType::File(_))
                && let Some(Param::Static(Value::Text(text))) = params.get_mut(&pdef.name)
                && !text.is_empty()
            {
                f(text)?;
            }
        }
        Ok(())
    };
    for seq in &mut project.sequences {
        for track in &mut seq.tracks {
            for clip in &mut track.clips {
                if let Content::Generator { fx, params, .. } = &mut clip.content {
                    visit_map(fx.as_str(), params)?;
                }
                for fx in &mut clip.effects {
                    visit_map(fx.fx.as_str(), &mut fx.params)?;
                }
            }
            for tr in &mut track.transitions {
                visit_map(tr.fx.as_str(), &mut tr.params)?;
            }
        }
    }
    Ok(())
}

fn validate_asset_references(
    project: &Project,
    catalog: &Catalog,
    assets: &[PresetAsset],
) -> Result<(), String> {
    let known: BTreeSet<&str> = assets.iter().map(|a| a.id.as_str()).collect();
    let mut clone = project.clone();
    visit_file_params_mut(&mut clone, catalog, |text| {
        if let Some(asset_id) = text.strip_prefix(ASSET)
            && !known.contains(asset_id)
        {
            return Err(format!(
                "preset references unknown asset `{ASSET}{asset_id}`"
            ));
        }
        Ok(())
    })
}

fn rewrite_asset_references(
    pattern: &mut Project,
    catalog: &Catalog,
    assets: &[PresetAsset],
) -> Result<Vec<StagedAsset>, String> {
    let by_id: BTreeMap<&str, &PresetAsset> = assets.iter().map(|a| (a.id.as_str(), a)).collect();
    let mut staged = Vec::new();
    let mut seen_paths = BTreeSet::new();
    visit_file_params_mut(pattern, catalog, |text| {
        if let Some(asset_id) = text.strip_prefix(ASSET) {
            let asset = by_id
                .get(asset_id)
                .ok_or_else(|| format!("preset references unknown asset `{ASSET}{asset_id}`"))?;
            *text = asset.path.clone();
            if seen_paths.insert(asset.path.clone()) {
                staged.push(StagedAsset {
                    path: asset.path.clone(),
                    sha256: asset.sha256.clone(),
                    bytes: asset.bytes.clone(),
                });
            }
        }
        Ok(())
    })?;
    Ok(staged)
}

fn bundle_file_assets(
    pattern: &mut Project,
    catalog: &Catalog,
    project_dir: &Path,
) -> Result<Vec<PresetAsset>, String> {
    let mut assets = Vec::new();
    let mut by_sha: BTreeMap<String, String> = BTreeMap::new();
    let mut used_paths: BTreeSet<String> = BTreeSet::new();
    visit_file_params_mut(pattern, catalog, |text| {
        if text.starts_with(SLOT) || text.starts_with(MADE) || text.starts_with(ASSET) {
            return Ok(());
        }
        let resolved = if Path::new(text.as_str()).is_absolute() {
            std::path::PathBuf::from(text.as_str())
        } else {
            project_dir.join(text.as_str())
        };
        if !resolved.is_file() {
            return Ok(());
        }
        let bytes =
            std::fs::read(&resolved).map_err(|e| format!("cannot bundle asset `{text}`: {e}"))?;
        if bytes.len() > MAX_ASSET_BYTES {
            return Err(format!(
                "asset `{text}` exceeds {MAX_ASSET_BYTES} bytes limit for .gpreset v2"
            ));
        }
        let sha256 = sha256_hex(&bytes);
        if let Some(existing_id) = by_sha.get(&sha256) {
            *text = format!("{ASSET}{existing_id}");
            return Ok(());
        }
        let id = format!("asset{}", assets.len() + 1);
        let file_name = resolved
            .file_name()
            .and_then(|n| n.to_str())
            .map(sanitize_asset_filename)
            .filter(|n| !n.is_empty())
            .unwrap_or_else(|| format!("{id}.bin"));
        let mut rel_path = format!("assets/{file_name}");
        if used_paths.contains(&rel_path) {
            let short = &sha256[..8];
            let (stem, ext) = match file_name.rfind('.') {
                Some(dot) if dot > 0 => (&file_name[..dot], &file_name[dot..]),
                _ => (file_name.as_str(), ""),
            };
            rel_path = format!("assets/{stem}_{short}{ext}");
        }
        validate_asset_path(&rel_path)?;
        used_paths.insert(rel_path.clone());
        by_sha.insert(sha256.clone(), id.clone());
        assets.push(PresetAsset {
            id: id.clone(),
            path: rel_path,
            sha256,
            bytes,
        });
        *text = format!("{ASSET}{id}");
        Ok(())
    })?;
    Ok(assets)
}

fn format_v2_document(
    params: &[PresetParam],
    kernels: &[PresetKernel],
    assets: &[PresetAsset],
    body_without_header: &str,
) -> String {
    use std::fmt::Write as _;
    let mut out = format!("{PRESET_V2_HEADER}\n");
    for p in params {
        let _ = write!(out, "param {}: {}", p.name, p.ty.kind_name());
        match &p.ty {
            PresetParamType::Text => {
                let _ = write!(out, " default=\"{}\"", escape_gauge_str(&p.default));
            }
            PresetParamType::Color => {
                let _ = write!(out, " default={}", p.default);
            }
            PresetParamType::Number { min, max } => {
                let _ = write!(out, " default={}", p.default);
                if let Some(lo) = min {
                    let _ = write!(out, " min={lo}");
                }
                if let Some(hi) = max {
                    let _ = write!(out, " max={hi}");
                }
            }
            PresetParamType::Enum { options } => {
                let _ = write!(
                    out,
                    " default={} options={{{}}}",
                    p.default,
                    options.join(",")
                );
            }
        }
        out.push('\n');
    }
    for k in kernels {
        let _ = write!(out, "kernel {} kind={}", k.name, k.kind.as_str());
        if let Some(op) = &k.op {
            let _ = write!(out, " op={op}");
        }
        let _ = writeln!(out, " code=\"{}\"", escape_gauge_str(&k.code));
    }
    for a in assets {
        let _ = writeln!(
            out,
            "asset {} path=\"{}\" sha256=\"{}\" encoding=base64",
            a.id,
            escape_gauge_str(&a.path),
            a.sha256
        );
        let encoded = base64::engine::general_purpose::STANDARD.encode(&a.bytes);
        for chunk in encoded.as_bytes().chunks(76) {
            let _ = writeln!(out, "  \"{}\"", std::str::from_utf8(chunk).expect("ASCII"));
        }
    }
    out.push('\n');
    out.push_str(body_without_header);
    out
}

fn sha256_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(64);
    for b in Sha256::digest(bytes) {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn sanitize_asset_filename(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect::<String>()
        .trim_start_matches('.')
        .to_owned()
}

fn is_ident(s: &str, allow_dot: bool) -> bool {
    let mut chars = s.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-') || (allow_dot && c == '.'))
}

fn is_asset_ident(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

fn split_kv_tokens(input: &str) -> Result<Vec<String>, String> {
    let (mut tokens, mut cur, mut in_quotes, mut escaped, mut brace_depth) =
        (Vec::new(), String::new(), false, false, 0usize);
    for c in input.chars() {
        if in_quotes {
            cur.push(c);
            escaped = !escaped && c == '\\';
            if !escaped && c == '"' {
                in_quotes = false;
            }
            continue;
        }
        match c {
            '"' => {
                in_quotes = true;
                cur.push(c);
            }
            '{' => {
                brace_depth += 1;
                cur.push(c);
            }
            '}' => {
                brace_depth = brace_depth.saturating_sub(1);
                cur.push(c);
            }
            _ if c.is_whitespace() && brace_depth == 0 => {
                if !cur.is_empty() {
                    tokens.push(std::mem::take(&mut cur));
                }
            }
            _ => cur.push(c),
        }
    }
    if in_quotes {
        return Err("unterminated quoted string in preset v2 header".into());
    }
    if brace_depth > 0 {
        return Err("unclosed `{...}` in preset v2 header".into());
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    Ok(tokens)
}

fn parse_quoted_str(s: &str) -> Option<String> {
    let inner = s.strip_prefix('"')?.strip_suffix('"')?;
    unescape_gauge_str(inner).ok()
}

fn unquote_if_quoted(s: &str) -> Result<String, String> {
    match s.strip_prefix('"') {
        Some(inner) => unescape_gauge_str(
            inner
                .strip_suffix('"')
                .ok_or_else(|| format!("unterminated string `{s}`"))?,
        ),
        None => Ok(s.to_owned()),
    }
}

fn parse_brace_list(s: &str) -> Result<Vec<String>, String> {
    let inner = s
        .strip_prefix('{')
        .and_then(|v| v.strip_suffix('}'))
        .ok_or_else(|| format!("expected `{{a,b,...}}`, got `{s}`"))?;
    inner
        .split(',')
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(unquote_if_quoted)
        .collect()
}

fn escape_gauge_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}

fn unescape_gauge_str(s: &str) -> Result<String, String> {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('\\') => out.push('\\'),
                Some('"') => out.push('"'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some(other) => {
                    return Err(format!("invalid escape `\\{other}` in preset string"));
                }
                None => return Err("trailing backslash in preset string".into()),
            }
        } else {
            out.push(c);
        }
    }
    Ok(out)
}
