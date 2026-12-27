//! Content-addressed Merkle-DAG hashing for Gauge projects.
//!
//! Assigns every [`Media`], [`Sequence`], and [`Project`] a deterministic 128-bit
//! domain-separated SHA-256 digest ([`MerkleHash`]). Unchanged subtrees carry identical digests
//! across sparse edit transactions, allowing downstream stages (`CompiledWorldsheet` compilation,
//! `gauge-qc` checks, and `tx(stage)` preview synthesis) to achieve $O(1)$ subtree cutoff
//! invalidation.

use crate::catalog::Catalog;
use crate::id::Id;
use crate::model::{Mask, MaskShape, Media, Params, Project, Sequence};
use crate::time::{Rate, Time};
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

/// Per-sequence Merkle digest for sequence settings, Layer-P/E world, and warp.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SequenceMerkle {
    pub root: MerkleHash,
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
        for seq in &project.sequences {
            let sh = hash_sequence(seq);
            sequences.insert(seq.id.clone(), SequenceMerkle { root: sh });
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

/// Collect every unique non-empty external file path referenced by `project` (media files,
/// recipes, making steps, and Layer-P/E world assets), in canonical sorted order.
pub fn referenced_files(project: &Project, _catalog: &Catalog) -> Vec<String> {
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

fn hash_sequence(seq: &Sequence) -> MerkleHash {
    let mut h = Hasher::new(b"gauge.merkle.sequence.v2");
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
    h.finish()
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

fn hash_rate(h: &mut Hasher, rate: Rate) {
    h.u32(rate.num());
    h.u32(rate.den());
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
    use crate::{
        Id, OutputOverlay, OverlayKind, OverlayStage, Param, Project, Rate, Sequence, Time, Value,
        World,
    };

    fn sample_seq(id: &str, x: f64) -> Sequence {
        let mut world = World::metric_y_up();
        let mut params = Params::new();
        params.insert("x".into(), Param::Static(Value::Number(x)));
        world.output_mut().overlays.push(OutputOverlay {
            id: format!("ov_{id}"),
            kind: OverlayKind::Title,
            stage: OverlayStage::PostGrade,
            start_flicks: 0,
            duration_flicks: Rate::FPS_24.time_of(24).flicks(),
            text: Some("hello".into()),
            params,
            ..Default::default()
        });
        Sequence {
            id: Id::new(id).unwrap(),
            name: String::new(),
            rate: Rate::FPS_24,
            drop_frame: false,
            width: 1920,
            height: 1080,
            sample_rate: 48_000,
            color: crate::ColorSpace::Rec709,
            start: Time::ZERO,
            metres: None,
            world: Some(world),
            warp: None,
        }
    }

    fn sample_project() -> Project {
        let mut project = Project::new("MerkleTest");
        project.sequences.push(sample_seq("s1", 1.0));
        project.sequences.push(sample_seq("s2", -0.0));
        project
    }

    #[test]
    fn merkle_dag_is_deterministic_canonical_and_preserves_untouched_subtrees() {
        let a = sample_project();
        let mut b = sample_project();
        // Canonical -0.0 == +0.0 invariance.
        b.sequences[1].world.as_mut().unwrap().output_mut().overlays[0]
            .params
            .insert("x".into(), Param::Static(Value::Number(0.0)));

        let ma = ProjectMerkle::compute(&a);
        let mb = ProjectMerkle::compute(&b);
        assert_eq!(ma.root, mb.root);
        assert!(ma.changed_sequences(&mb).is_empty());

        // Mutating s2 must invalidate s2 & root, while s1 stays bit-identical.
        b.sequences[1].world.as_mut().unwrap().output_mut().overlays[0]
            .params
            .insert("x".into(), Param::Static(Value::Number(0.25)));
        let mc = ProjectMerkle::compute(&b);
        assert_ne!(ma.root, mc.root);
        assert_eq!(ma.sequence("s1"), mc.sequence("s1"));
        assert_ne!(ma.sequence("s2"), mc.sequence("s2"));
        assert_eq!(ma.changed_sequences(&mc), vec![Id::new("s2").unwrap()]);
    }
}
