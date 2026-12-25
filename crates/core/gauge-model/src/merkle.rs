//! Content-addressed Merkle-DAG hashing for Gauge projects.
//!
//! Assigns every [`Media`], [`Clip`], [`Transition`], [`Track`], [`Sequence`], and [`Project`]
//! a deterministic 128-bit domain-separated SHA-256 digest ([`MerkleHash`]). Unchanged subtrees
//! carry identical digests across sparse edit transactions, allowing downstream stages
//! (`CompiledWorldsheet` compilation, `gauge-qc` checks, and `tx(stage)` preview synthesis) to
//! achieve $O(1)$ subtree cutoff invalidation.

use crate::catalog::Catalog;
use crate::id::Id;
use crate::model::{
    Clip, Content, Effect, Marker, Mask, MaskShape, Media, Params, Project, Sequence, Track,
    TrackKind, Transition,
};
use crate::speed::Speed;
use crate::time::{Rate, Ratio, Time};
use crate::value::{Interp, Param, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Deterministic 128-bit truncated SHA-256 content digest.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct MerkleHash(pub [u8; 16]);

impl MerkleHash {
    pub fn to_hex(self) -> String {
        let mut out = String::with_capacity(32);
        for byte in self.0 {
            use fmt::Write;
            let _ = write!(&mut out, "{byte:02x}");
        }
        out
    }

    pub fn as_u128(self) -> u128 {
        u128::from_be_bytes(self.0)
    }
}

impl fmt::Debug for MerkleHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "MerkleHash({})", self.to_hex())
    }
}

impl fmt::Display for MerkleHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// Per-track Merkle digests for its clips, transitions, and track metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrackMerkle {
    pub root: MerkleHash,
    pub clips: BTreeMap<Id, MerkleHash>,
    pub transitions: BTreeMap<Id, MerkleHash>,
}

/// Per-sequence Merkle digests for its tracks and sequence-wide settings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SequenceMerkle {
    pub root: MerkleHash,
    pub tracks: BTreeMap<Id, TrackMerkle>,
}

impl SequenceMerkle {
    /// Look up the Merkle digest of a clip anywhere inside this sequence.
    pub fn clip(&self, id: &str) -> Option<MerkleHash> {
        self.tracks
            .values()
            .find_map(|track| track.clips.get(id).copied())
    }

    /// Return clip IDs added, removed, or modified relative to `other`.
    pub fn changed_clips(&self, other: &Self) -> Vec<Id> {
        if self.root == other.root {
            return Vec::new();
        }
        let mut changed = BTreeSet::new();
        let all_tracks: BTreeSet<&Id> = self.tracks.keys().chain(other.tracks.keys()).collect();
        for track_id in all_tracks {
            match (self.tracks.get(track_id), other.tracks.get(track_id)) {
                (Some(a), Some(b)) if a.root == b.root => {}
                (Some(a), Some(b)) => {
                    for (cid, hash) in &a.clips {
                        if b.clips.get(cid) != Some(hash) {
                            changed.insert(cid.clone());
                        }
                    }
                    for cid in b.clips.keys() {
                        if !a.clips.contains_key(cid) {
                            changed.insert(cid.clone());
                        }
                    }
                }
                (Some(a), None) => changed.extend(a.clips.keys().cloned()),
                (None, Some(b)) => changed.extend(b.clips.keys().cloned()),
                (None, None) => {}
            }
        }
        changed.into_iter().collect()
    }
}

/// Complete bottom-up Merkle-DAG for a [`Project`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectMerkle {
    pub root: MerkleHash,
    pub media: BTreeMap<Id, MerkleHash>,
    pub sequences: BTreeMap<Id, SequenceMerkle>,
}

impl ProjectMerkle {
    /// Compute the deterministic Merkle-DAG of `project`.
    pub fn compute(project: &Project) -> Self {
        let mut media = BTreeMap::new();
        let mut media_ordered = Vec::with_capacity(project.media.len());
        for item in &project.media {
            let mh = hash_media(item);
            media.insert(item.id.clone(), mh);
            media_ordered.push((item.id.as_str(), mh));
        }

        let mut sequences = BTreeMap::new();
        let mut seq_ordered = Vec::with_capacity(project.sequences.len());
        let mut visiting = BTreeSet::new();
        for seq in &project.sequences {
            let sh = compute_sequence_entry(project, seq, &media, &mut sequences, &mut visiting);
            seq_ordered.push((seq.id.as_str(), sh));
        }

        let mut h = Hasher::new(b"gauge.merkle.project.v1");
        h.str(&project.name);
        h.usize(media_ordered.len());
        for (id, mh) in media_ordered {
            h.str(id);
            h.hash(mh);
        }
        h.usize(seq_ordered.len());
        for (id, sh) in seq_ordered {
            h.str(id);
            h.hash(sh);
        }
        h.usize(project.retired.len());
        for retired in &project.retired {
            h.str(retired.as_str());
        }

        Self {
            root: h.finish(),
            media,
            sequences,
        }
    }

    pub fn sequence(&self, id: &str) -> Option<&SequenceMerkle> {
        self.sequences.get(id)
    }

    /// Return sequence IDs added, removed, or modified relative to `other`.
    pub fn changed_sequences(&self, other: &Self) -> Vec<Id> {
        if self.root == other.root {
            return Vec::new();
        }
        let mut changed = BTreeSet::new();
        for (id, seq) in &self.sequences {
            if other.sequences.get(id).map(|s| s.root) != Some(seq.root) {
                changed.insert(id.clone());
            }
        }
        for id in other.sequences.keys() {
            if !self.sequences.contains_key(id) {
                changed.insert(id.clone());
            }
        }
        changed.into_iter().collect()
    }
}

/// Deterministic digest of a [`Catalog`] (all fx definitions, video/audio/mask intrinsic props,
/// parameter types/ranges/options/animatable flags, and `reads_from` metadata).
pub fn catalog_digest(catalog: &Catalog) -> MerkleHash {
    let is_builtin = std::ptr::eq(catalog, Catalog::builtin())
        || std::ptr::eq(catalog, Catalog::builtin_arc().as_ref());
    if is_builtin {
        static BUILTIN_DIGEST: std::sync::OnceLock<MerkleHash> = std::sync::OnceLock::new();
        return *BUILTIN_DIGEST.get_or_init(|| compute_catalog_digest(Catalog::builtin()));
    }
    compute_catalog_digest(catalog)
}

fn compute_catalog_digest(catalog: &Catalog) -> MerkleHash {
    let mut h = Hasher::new(b"gauge.merkle.catalog.v2");
    hash_param_defs(&mut h, catalog.props(crate::Domain::Video));
    hash_param_defs(&mut h, catalog.props(crate::Domain::Audio));
    hash_param_defs(&mut h, catalog.mask_props());
    let mut defs: Vec<_> = catalog.all().collect();
    defs.sort_by(|a, b| a.id.cmp(&b.id).then_with(|| a.version.cmp(&b.version)));
    h.usize(defs.len());
    for def in defs {
        h.str(def.id.as_str());
        h.u32(def.version);
        h.u8(def.kind as u8);
        h.u8(def.domain as u8);
        h.u8(def.engine as u8);
        h.u32(def.reads_from);
        hash_param_defs(&mut h, &def.params);
    }
    h.finish()
}

fn hash_param_defs(h: &mut Hasher, defs: &[crate::ParamDef]) {
    h.usize(defs.len());
    for param in defs {
        h.str(&param.name);
        hash_param_type(h, &param.ty);
        hash_value(h, &param.default);
        h.opt_f64(param.min);
        h.opt_f64(param.max);
        h.bool(param.animatable);
    }
}

fn hash_param_type(h: &mut Hasher, ty: &crate::ParamType) {
    match ty {
        crate::ParamType::Number => h.u8(0),
        crate::ParamType::Time => h.u8(1),
        crate::ParamType::Bool => h.u8(2),
        crate::ParamType::Text => h.u8(3),
        crate::ParamType::File(exts) => {
            h.u8(4);
            h.usize(exts.len());
            for ext in exts {
                h.str(ext);
            }
        }
        crate::ParamType::Sound => h.u8(5),
        crate::ParamType::Mask => h.u8(6),
        crate::ParamType::Track => h.u8(7),
        crate::ParamType::Points => h.u8(8),
        crate::ParamType::Moves => h.u8(9),
        crate::ParamType::Features => h.u8(10),
        crate::ParamType::Color => h.u8(11),
        crate::ParamType::Enum(options) => {
            h.u8(12);
            h.usize(options.len());
            for opt in options {
                h.str(opt);
            }
        }
    }
}

/// Collect every unique non-empty external file path referenced by `project` (media files plus
/// `ParamType::File` parameters on generators, effects, and transitions), in canonical sorted
/// order.
pub fn referenced_files(project: &Project, catalog: &Catalog) -> Vec<String> {
    let mut paths = BTreeSet::new();
    for media in &project.media {
        if !media.path.is_empty() {
            paths.insert(media.path.clone());
        }
        if let Some(recipe) = media.recipe.as_deref()
            && !recipe.is_empty()
        {
            paths.insert(recipe.to_owned());
        }
        for step in &media.steps {
            for (named, name) in step.names() {
                if named == crate::making::Named::File && !name.is_empty() {
                    paths.insert(name.to_owned());
                }
            }
        }
    }
    let collect_params = |paths: &mut BTreeSet<String>, fx_id: &str, params: &Params| {
        let Some(def) = catalog.fx(fx_id) else {
            return;
        };
        for pdef in &def.params {
            if matches!(pdef.ty, crate::ParamType::File(_))
                && let Some(Param::Static(Value::Text(text))) = params.get(&pdef.name)
                && !text.is_empty()
            {
                paths.insert(text.clone());
            }
        }
    };
    for seq in &project.sequences {
        if let Some(world) = &seq.world {
            for light in &world.auto_lights {
                if let Some(said) = &light.said
                    && let Some(image) = said.image.as_deref()
                    && !image.is_empty()
                {
                    paths.insert(image.to_owned());
                }
            }
            if let Some(physics) = &world.physics {
                for domain in &physics.domains {
                    if let crate::world::PhysicsDomainSpec::VisualMesh {
                        asset_path: Some(path),
                        ..
                    } = domain
                        && !path.is_empty()
                    {
                        paths.insert(path.clone());
                    }
                }
                for light in &physics.lights {
                    if let Some(env_path) = light.environment_path.as_deref()
                        && !env_path.is_empty()
                    {
                        paths.insert(env_path.to_owned());
                    }
                }
                for ms in &physics.media_sources {
                    if !ms.media_path.is_empty() {
                        paths.insert(ms.media_path.clone());
                    }
                }
            }
            if let Some(output) = &world.output {
                for path in output.referenced_files() {
                    if !path.is_empty() {
                        paths.insert(path.to_owned());
                    }
                }
            }
        }
        for track in &seq.tracks {
            for fx in &track.effects {
                collect_params(&mut paths, fx.fx.as_str(), &fx.params);
            }
            for clip in &track.clips {
                if let Content::Generator { fx, params, .. } = &clip.content {
                    collect_params(&mut paths, fx.as_str(), params);
                }
                for fx in &clip.effects {
                    collect_params(&mut paths, fx.fx.as_str(), &fx.params);
                }
            }
            for tr in &track.transitions {
                collect_params(&mut paths, tr.fx.as_str(), &tr.params);
            }
        }
    }
    paths.into_iter().collect()
}

/// Deterministic digest of `(path, is_file, len, mtime_ns)` for every external file referenced by
/// `project` (media, `.glb` meshes, `.cube` LUTs, synth patch/score `.json`, textures, etc.) so caches
/// invalidate immediately on in-place file edits, creation, or removal.
pub fn file_stamps_digest(project: &Project, catalog: &Catalog) -> MerkleHash {
    file_stamps_digest_in_dir(project, catalog, None)
}

/// [`file_stamps_digest`] resolving relative file parameters against `base_dir` when provided.
pub fn file_stamps_digest_in_dir(
    project: &Project,
    catalog: &Catalog,
    base_dir: Option<&std::path::Path>,
) -> MerkleHash {
    let files = referenced_files(project, catalog);
    let mut h = Hasher::new(b"gauge.merkle.file-stamps.v1");
    match base_dir {
        Some(dir) => {
            h.u8(1);
            h.str(&dir.to_string_lossy());
        }
        None => h.u8(0),
    }
    h.usize(files.len());
    for path in files {
        h.str(&path);
        let resolved = match base_dir {
            Some(dir) if std::path::Path::new(&path).is_relative() => dir.join(&path),
            _ => std::path::PathBuf::from(&path),
        };
        match std::fs::metadata(&resolved) {
            Ok(meta) => {
                h.u8(1);
                h.bool(meta.is_file());
                h.i64(meta.len() as i64);
                let mtime = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map_or(0u128, |d| d.as_nanos());
                h.bytes(&mtime.to_le_bytes());
            }
            Err(_) => h.u8(0),
        }
    }
    h.finish()
}

fn compute_sequence_entry(
    project: &Project,
    seq: &Sequence,
    media: &BTreeMap<Id, MerkleHash>,
    out: &mut BTreeMap<Id, SequenceMerkle>,
    visiting: &mut BTreeSet<Id>,
) -> MerkleHash {
    if !visiting.insert(seq.id.clone()) {
        let mut h = Hasher::new(b"gauge.merkle.seq-cycle.v1");
        h.str(seq.id.as_str());
        return h.finish();
    }

    // Resolve nested sequences first so nested clip hashes include the child sequence digest.
    for track in &seq.tracks {
        for clip in &track.clips {
            if let Content::Sequence { sequence, .. } = &clip.content
                && !out.contains_key(sequence)
                && !visiting.contains(sequence)
                && let Some(nested) = project.sequence(sequence.as_str())
            {
                compute_sequence_entry(project, nested, media, out, visiting);
            }
        }
    }

    let mut tracks = BTreeMap::new();
    let mut h = Hasher::new(b"gauge.merkle.sequence.v1");
    h.str(seq.id.as_str());
    h.str(&seq.name);
    hash_rate(&mut h, seq.rate);
    h.bool(seq.drop_frame);
    h.u32(seq.width);
    h.u32(seq.height);
    h.u32(seq.sample_rate);
    h.str(seq.color.id());
    hash_time(&mut h, seq.start);
    h.opt_f64(seq.metres);
    h.usize(seq.tracks.len());
    for track in &seq.tracks {
        let tm = hash_track(track, media, out, visiting);
        h.str(track.id.as_str());
        h.hash(tm.root);
        tracks.insert(track.id.clone(), tm);
    }
    h.usize(seq.markers.len());
    for marker in &seq.markers {
        h.hash(hash_marker(marker));
    }
    match &seq.world {
        Some(world) => {
            h.u8(1);
            h.bytes(&world.structural_digest());
        }
        None => h.u8(0),
    }
    match &seq.warp {
        Some(warp) => {
            h.u8(1);
            let dbg = format!("{warp:?}");
            h.str(&dbg);
        }
        None => h.u8(0),
    }

    let root = h.finish();
    visiting.remove(&seq.id);
    out.insert(seq.id.clone(), SequenceMerkle { root, tracks });
    root
}

fn hash_media(media: &Media) -> MerkleHash {
    let mut h = Hasher::new(b"gauge.merkle.media.v1");
    h.str(media.id.as_str());
    h.str(&media.path);
    hash_rate(&mut h, media.rate);
    h.bool(media.drop_frame);
    hash_time(&mut h, media.start);
    hash_time(&mut h, media.duration);
    match media.video {
        Some(v) => {
            h.u8(1);
            h.u32(v.width);
            h.u32(v.height);
            h.bool(v.alpha);
            h.u8(v.bits);
            h.str(v.color.id());
        }
        None => h.u8(0),
    }
    match media.audio {
        Some(a) => {
            h.u8(1);
            h.u16(a.channels);
            h.u32(a.sample_rate);
        }
        None => h.u8(0),
    }
    h.opt_str(media.reel.as_deref());
    h.opt_str(media.recipe.as_deref());
    h.usize(media.steps.len());
    for step in &media.steps {
        h.str(&format!("{step:?}"));
    }
    match &media.sync {
        Some(sync) => {
            h.u8(1);
            h.str(sync.with.as_str());
            hash_time(&mut h, sync.at);
        }
        None => h.u8(0),
    }
    h.finish()
}

fn hash_marker(marker: &Marker) -> MerkleHash {
    let mut h = Hasher::new(b"gauge.merkle.marker.v1");
    h.str(marker.id.as_str());
    hash_time(&mut h, marker.at);
    hash_time(&mut h, marker.duration);
    h.opt_str(marker.name.as_deref());
    h.opt_str(marker.color.map(|c| c.name()));
    h.opt_str(marker.note.as_deref());
    h.finish()
}

fn hash_track(
    track: &Track,
    media: &BTreeMap<Id, MerkleHash>,
    sequences: &BTreeMap<Id, SequenceMerkle>,
    visiting: &BTreeSet<Id>,
) -> TrackMerkle {
    let mut clips = BTreeMap::new();
    let mut transitions = BTreeMap::new();
    let mut h = Hasher::new(b"gauge.merkle.track.v1");
    h.str(track.id.as_str());
    h.u8(match track.kind {
        TrackKind::Video => 0,
        TrackKind::Audio => 1,
        TrackKind::Subtitle => 2,
    });
    h.opt_str(track.name.as_deref());
    h.bool(track.enabled);
    h.bool(track.locked);
    h.bool(track.muted);
    h.bool(track.solo);
    h.opt_str(track.role.as_deref());
    h.bool(track.sync_locked);
    hash_params(&mut h, &track.params);
    h.usize(track.effects.len());
    for fx in &track.effects {
        hash_effect(&mut h, fx);
    }
    h.usize(track.clips.len());
    for clip in &track.clips {
        let ch = hash_clip(clip, media, sequences, visiting);
        h.str(clip.id.as_str());
        h.hash(ch);
        clips.insert(clip.id.clone(), ch);
    }
    h.usize(track.transitions.len());
    for tr in &track.transitions {
        let th = hash_transition(tr);
        h.str(tr.id.as_str());
        h.hash(th);
        transitions.insert(tr.id.clone(), th);
    }
    TrackMerkle {
        root: h.finish(),
        clips,
        transitions,
    }
}

fn hash_clip(
    clip: &Clip,
    media: &BTreeMap<Id, MerkleHash>,
    sequences: &BTreeMap<Id, SequenceMerkle>,
    visiting: &BTreeSet<Id>,
) -> MerkleHash {
    let mut h = Hasher::new(b"gauge.merkle.clip.v1");
    h.str(clip.id.as_str());
    hash_time(&mut h, clip.start);
    hash_time(&mut h, clip.duration);
    h.bool(clip.enabled);
    h.opt_str(clip.name.as_deref());
    h.opt_str(clip.link.as_ref().map(Id::as_str));
    h.opt_str(clip.parent.as_ref().map(Id::as_str));
    h.opt_str(clip.follows.as_ref().map(Id::as_str));
    h.str(clip.retime.id());
    h.opt_str(clip.angle.as_ref().map(Id::as_str));
    h.str(&format!("{:?}", clip.role));
    match &clip.content {
        Content::Media {
            media: mid,
            source_in,
            speed,
        } => {
            h.u8(0);
            h.str(mid.as_str());
            if let Some(&mh) = media.get(mid) {
                h.u8(1);
                h.hash(mh);
            } else {
                h.u8(0);
            }
            hash_time(&mut h, *source_in);
            hash_speed(&mut h, speed);
        }
        Content::Sequence {
            sequence: sid,
            source_in,
            speed,
        } => {
            h.u8(1);
            h.str(sid.as_str());
            if let Some(sm) = sequences.get(sid) {
                h.u8(1);
                h.hash(sm.root);
            } else if visiting.contains(sid) {
                h.u8(2);
                let mut ch = Hasher::new(b"gauge.merkle.seq-cycle.v1");
                ch.str(sid.as_str());
                h.hash(ch.finish());
            } else {
                h.u8(0);
            }
            hash_time(&mut h, *source_in);
            hash_speed(&mut h, speed);
        }
        Content::Generator {
            fx,
            version,
            params,
        } => {
            h.u8(2);
            h.str(fx.as_str());
            h.u32(*version);
            if fx == "mesh"
                && let Some(Param::Static(Value::Text(geo_json))) = params.get("geo")
                && !geo_json.trim().is_empty()
                && let Ok(spec) = gauge_geom::graph::GeoGraphSpec::parse_json(geo_json)
            {
                // Hash all other params verbatim and replace raw `geo` text with canonical DAG hash.
                let mut filtered = params.clone();
                filtered.remove("geo");
                hash_params(&mut h, &filtered);
                h.u8(0x67);
                h.u64(spec.canonical_hash());
            } else {
                hash_params(&mut h, params);
            }
        }
        Content::Caption { text } => {
            h.u8(3);
            h.str(text);
        }
    }
    hash_params(&mut h, &clip.props);
    h.usize(clip.masks.len());
    for mask in &clip.masks {
        hash_mask(&mut h, mask);
    }
    h.usize(clip.effects.len());
    for fx in &clip.effects {
        hash_effect(&mut h, fx);
    }
    h.finish()
}

fn hash_transition(tr: &Transition) -> MerkleHash {
    let mut h = Hasher::new(b"gauge.merkle.transition.v1");
    h.str(tr.id.as_str());
    h.str(tr.from.as_str());
    h.str(tr.to.as_str());
    h.str(tr.fx.as_str());
    h.u32(tr.version);
    hash_time(&mut h, tr.duration);
    h.str(tr.align.name());
    hash_params(&mut h, &tr.params);
    h.finish()
}

fn hash_effect(h: &mut Hasher, fx: &Effect) {
    h.str(fx.fx.as_str());
    h.u32(fx.version);
    h.bool(fx.enabled);
    hash_params(h, &fx.params);
}

pub(crate) fn digest_params(params: &Params) -> MerkleHash {
    let mut h = Hasher::new(b"gauge.merkle.params.v1");
    hash_params(&mut h, params);
    h.finish()
}

pub(crate) fn digest_mask(mask: &Mask) -> MerkleHash {
    let mut h = Hasher::new(b"gauge.merkle.mask.v1");
    hash_mask(&mut h, mask);
    h.finish()
}

fn hash_mask(h: &mut Hasher, mask: &Mask) {
    h.str(mask.name.as_str());
    h.str(mask.mode.name());
    h.bool(mask.inverted);
    hash_mask_shape(h, &mask.shape);
    hash_params(h, &mask.params);
}

fn hash_mask_shape(h: &mut Hasher, shape: &MaskShape) {
    match shape {
        MaskShape::Rect(r) => {
            h.u8(0);
            for v in r {
                h.f64(*v);
            }
        }
        MaskShape::Ellipse(e) => {
            h.u8(1);
            for v in e {
                h.f64(*v);
            }
        }
        MaskShape::Polygon {
            points,
            closed,
            soft,
        } => {
            h.u8(2);
            h.bool(*closed);
            h.usize(points.len());
            for [x, y] in points {
                h.f64(*x);
                h.f64(*y);
            }
            h.usize(soft.len());
            for s in soft {
                h.f64(*s);
            }
        }
        MaskShape::Moving(keys) => {
            h.u8(3);
            h.usize(keys.len());
            for key in keys {
                hash_time(h, key.at);
                hash_interp(h, key.interp);
                hash_mask_shape(h, &key.shape);
            }
        }
    }
}

fn hash_param(h: &mut Hasher, param: &Param) {
    match param {
        Param::Static(v) => {
            h.u8(0);
            hash_value(h, v);
        }
        Param::Animated(keys) => {
            h.u8(1);
            h.usize(keys.len());
            for key in keys {
                hash_time(h, key.at);
                hash_value(h, &key.value);
                hash_interp(h, key.interp);
            }
        }
        Param::Expr(expr) => {
            h.u8(2);
            h.str(&expr.to_string());
            let (min, max) = expr.range();
            h.opt_f64(min);
            h.opt_f64(max);
        }
    }
}

fn hash_params(h: &mut Hasher, params: &Params) {
    h.usize(params.len());
    for (name, param) in params {
        h.str(name);
        hash_param(h, param);
    }
}

fn hash_value(h: &mut Hasher, value: &Value) {
    match value {
        Value::Number(n) => {
            h.u8(0);
            h.f64(*n);
        }
        Value::Bool(b) => {
            h.u8(1);
            h.bool(*b);
        }
        Value::Text(s) => {
            h.u8(2);
            h.str(s);
        }
        Value::Color(c) => {
            h.u8(3);
            h.bytes(&[c.r, c.g, c.b, c.a]);
        }
        Value::Enum(e) => {
            h.u8(4);
            h.str(e);
        }
    }
}

fn hash_interp(h: &mut Hasher, interp: Interp) {
    h.str(&interp.name());
}

fn hash_speed(h: &mut Hasher, speed: &Speed) {
    match speed {
        Speed::Constant(r) => {
            h.u8(0);
            hash_ratio(h, *r);
        }
        Speed::Ramp(ramp) => {
            h.u8(1);
            h.usize(ramp.keys().len());
            for key in ramp.keys() {
                hash_time(h, key.at);
                hash_ratio(h, key.speed);
                hash_interp(h, key.interp);
            }
        }
    }
}

fn hash_rate(h: &mut Hasher, rate: Rate) {
    h.u32(rate.num());
    h.u32(rate.den());
}

fn hash_ratio(h: &mut Hasher, ratio: Ratio) {
    h.i64(i64::from(ratio.num()));
    h.i64(i64::from(ratio.den()));
}

fn hash_time(h: &mut Hasher, time: Time) {
    h.i64(time.flicks());
}

struct Hasher(Sha256);

impl Hasher {
    fn new(domain: &[u8]) -> Self {
        let mut sha = Sha256::new();
        sha.update((domain.len() as u32).to_le_bytes());
        sha.update(domain);
        Self(sha)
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

    fn i64(&mut self, v: i64) {
        self.0.update(v.to_le_bytes());
    }

    fn usize(&mut self, v: usize) {
        self.0.update((v as u64).to_le_bytes());
    }

    fn f64(&mut self, v: f64) {
        let canonical = if v == 0.0 {
            0.0_f64.to_bits()
        } else if v.is_nan() {
            f64::NAN.to_bits()
        } else {
            v.to_bits()
        };
        self.0.update(canonical.to_le_bytes());
    }

    fn opt_f64(&mut self, v: Option<f64>) {
        match v {
            Some(n) => {
                self.u8(1);
                self.f64(n);
            }
            None => self.u8(0),
        }
    }

    fn bytes(&mut self, b: &[u8]) {
        self.usize(b.len());
        self.0.update(b);
    }

    fn str(&mut self, s: &str) {
        self.bytes(s.as_bytes());
    }

    fn opt_str(&mut self, s: Option<&str>) {
        match s {
            Some(text) => {
                self.u8(1);
                self.str(text);
            }
            None => self.u8(0),
        }
    }

    fn hash(&mut self, hash: MerkleHash) {
        self.0.update(hash.0);
    }

    fn finish(self) -> MerkleHash {
        let digest = self.0.finalize();
        let mut out = [0u8; 16];
        out.copy_from_slice(&digest[..16]);
        MerkleHash(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Clip, Content, Id, Param, Project, Rate, Sequence, Time, Track, TrackKind, Value};

    fn sample_project() -> Project {
        let mut project = Project::new("MerkleTest");
        let mut seq = Sequence {
            id: Id::new("s1").unwrap(),
            name: String::new(),
            rate: Rate::FPS_24,
            drop_frame: false,
            width: 1920,
            height: 1080,
            sample_rate: 48_000,
            color: crate::ColorSpace::Rec709,
            start: Time::ZERO,
            metres: None,
            tracks: Vec::new(),
            markers: Vec::new(),
            world: None,
            warp: None,
        };
        let mut v1 = Track::new(Id::new("V1").unwrap(), TrackKind::Video);
        let mut c1 = Clip::new(
            Id::new("c1").unwrap(),
            Content::Generator {
                fx: Id::new("solid").unwrap(),
                version: 1,
                params: Params::new(),
            },
            Time::ZERO,
            Rate::FPS_24.time_of(24),
        );
        c1.props
            .insert("opacity".into(), Param::Static(Value::Number(1.0)));
        v1.clips.push(c1);

        let mut v2 = Track::new(Id::new("V2").unwrap(), TrackKind::Video);
        let mut c2 = Clip::new(
            Id::new("c2").unwrap(),
            Content::Generator {
                fx: Id::new("title").unwrap(),
                version: 1,
                params: Params::new(),
            },
            Time::ZERO,
            Rate::FPS_24.time_of(24),
        );
        c2.props
            .insert("x".into(), Param::Static(Value::Number(-0.0)));
        v2.clips.push(c2);

        seq.tracks.push(v1);
        seq.tracks.push(v2);
        project.sequences.push(seq);
        project
    }

    #[test]
    fn merkle_dag_is_deterministic_canonical_and_preserves_untouched_subtrees() {
        let a = sample_project();
        let mut b = sample_project();
        // Canonical -0.0 == +0.0 invariance.
        b.sequences[0].tracks[1].clips[0]
            .props
            .insert("x".into(), Param::Static(Value::Number(0.0)));

        let ma = ProjectMerkle::compute(&a);
        let mb = ProjectMerkle::compute(&b);
        assert_eq!(ma.root, mb.root);
        assert!(ma.sequences[&Id::new("s1").unwrap()]
            .changed_clips(&mb.sequences[&Id::new("s1").unwrap()])
            .is_empty());

        // Mutating c2 must invalidate V2 & s1 & root, while V1 & c1 stay bit-identical!
        b.sequences[0].tracks[1].clips[0]
            .props
            .insert("x".into(), Param::Static(Value::Number(0.25)));
        let mc = ProjectMerkle::compute(&b);
        assert_ne!(ma.root, mc.root);
        let sa = &ma.sequences[&Id::new("s1").unwrap()];
        let sc = &mc.sequences[&Id::new("s1").unwrap()];
        assert_ne!(sa.root, sc.root);
        assert_eq!(
            sa.tracks[&Id::new("V1").unwrap()].root,
            sc.tracks[&Id::new("V1").unwrap()].root,
            "untouched track V1 must keep identical Merkle digest"
        );
        assert_eq!(sa.clip("c1"), sc.clip("c1"));
        assert_ne!(sa.clip("c2"), sc.clip("c2"));
        assert_eq!(sa.changed_clips(sc), vec![Id::new("c2").unwrap()]);
    }
}
