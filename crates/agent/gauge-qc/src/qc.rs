//! Quality control: what stands between a project and its delivery, as a
//! report the editor shows as a table of checks ("6 of 8 pass") and an MCP
//! agent reads as a list of findings.
//!
//! [`check`] runs every check that needs no rendering: media that cannot be
//! read, features the renderer cannot lower, the model's warnings, and what
//! an editor would catch in the cut (see `lint`). Each check is one row of
//! the [`Summary`], whether it passes or not.

use crate::lint;
use gauge_lang::Clock;
use gauge_model::{Catalog, Content, Media, Project, Sequence, Time};
use gauge_runtime::CachedFacts;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::Path;

/// How serious a finding is. Errors block delivery. A finding read without one is
/// information, which blocks nothing.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Error,
    Warning,
    #[default]
    Info,
}

impl Severity {
    pub fn is_blocking(self) -> bool {
        self == Self::Error
    }

    /// Whether a finding of this severity fails its row.
    pub fn fails(self) -> bool {
        self != Self::Info
    }
}

/// A rectangle on the picture, in fractions of the frame (0,0 top left).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

/// One thing a check found. Read leniently, as the editor reads a check: a field left out
/// reads as its default.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Finding {
    #[serde(default)]
    pub severity: Severity,
    /// Stable machine-readable code, such as `text.overlap`.
    #[serde(default)]
    pub code: String,
    /// The clip, media, or sequence the finding is about.
    pub entity: Option<String>,
    #[serde(default)]
    pub message: String,
    /// The sequence the finding is on, when it is on one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sequence: Option<String>,
    /// Where it starts on its sequence, in seconds from the sequence's
    /// first frame.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<f64>,
    /// How long it lasts, in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration: Option<f64>,
    /// `at` as its sequence's timecode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timecode: Option<String>,
    /// Where on the picture, in fractions of the frame.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rect: Option<Rect>,
    /// What was measured, in `unit`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// The most (or least) the check allows, in `unit`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
}

impl Finding {
    pub fn new(
        severity: Severity,
        code: impl Into<String>,
        entity: Option<&str>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            severity,
            code: code.into(),
            entity: entity.map(str::to_owned),
            message: message.into(),
            sequence: None,
            at: None,
            duration: None,
            timecode: None,
            rect: None,
            value: None,
            limit: None,
            unit: None,
        }
    }

    pub fn warning(code: &str, entity: &str, message: impl Into<String>) -> Self {
        Self::new(Severity::Warning, code, Some(entity), message)
    }

    /// The finding placed on `sequence` from `from` to `to`.
    pub fn during(mut self, sequence: &Sequence, from: Time, to: Time) -> Self {
        let clock = Clock::of_sequence(sequence);
        self.sequence = Some(sequence.id.to_string());
        self.at = Some(from.seconds());
        self.duration = Some((to - from).seconds().max(0.0));
        self.timecode = Some(clock.print_position(clock.rate.round(from)));
        self
    }

    /// The finding with a measurement against a limit.
    pub fn measured(mut self, value: f64, limit: f64, unit: &str) -> Self {
        self.value = Some(value);
        self.limit = Some(limit);
        self.unit = Some(unit.to_owned());
        self
    }

    pub fn on(mut self, rect: Rect) -> Self {
        self.rect = Some(rect);
        self
    }
}

/// One row of the summary: a check, and whether it passed. Read leniently, as the
/// editor reads a check: a field left out reads as its default.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Row {
    #[serde(default)]
    pub code: String,
    /// What the editor calls the check, such as `Title safe 90%`.
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub passed: bool,
    /// What it found, for the table: `0 outside`, `1 at 00:00:17:08`.
    #[serde(default)]
    pub value: String,
    /// What it allows, for the table: `≤ 17 cps`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<String>,
    /// Where its first failing finding starts, in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<f64>,
    /// How many findings fail it.
    #[serde(default)]
    pub count: usize,
    /// How many of those block delivery.
    #[serde(default)]
    pub blocking: usize,
}

/// The checks at a glance. Read leniently, as the editor reads a check: a field left out
/// reads as its default.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Summary {
    /// Rows that pass.
    pub passed: usize,
    /// Rows.
    pub total: usize,
    /// Findings that block delivery.
    pub blocking: usize,
    pub rows: Vec<Row>,
}

impl Summary {
    /// Count the rows again after rows were added or changed.
    pub fn recount(&mut self) {
        self.total = self.rows.len();
        self.passed = self.rows.iter().filter(|row| row.passed).count();
        self.blocking = self.rows.iter().map(|row| row.blocking).sum();
    }
}

/// Everything [`check`] found.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CheckReport {
    /// Nothing blocks delivery.
    pub valid: bool,
    pub findings: Vec<Finding>,
    pub summary: Summary,
}

impl CheckReport {
    /// A report of `findings`, summarised in `rows`. A finding goes to the
    /// first row that lists its code, or else to the row that lists none.
    pub fn new(findings: Vec<Finding>, rows: &[RowDef]) -> Self {
        let mut summary = Summary {
            rows: rows.iter().map(|def| def.row(&findings, rows)).collect(),
            ..Summary::default()
        };
        // A check that could not look at every cut says so beside what it found: `0 in words`
        // of cuts nothing heard would read as none.
        let unheard: f64 = findings
            .iter()
            .filter(|finding| finding.code == crate::lint::CUT_UNHEARD)
            .filter_map(|finding| finding.value)
            .sum();
        if unheard > 0.0 {
            for row in &mut summary.rows {
                if row.code == CUTS_IN_WORDS.code {
                    row.value = format!("{} · {unheard} not checked", row.value);
                }
            }
        }
        summary.recount();
        let valid = !findings
            .iter()
            .any(|finding| finding.severity.is_blocking());
        Self {
            valid,
            findings,
            summary,
        }
    }

    /// The report as MCP tools have always returned it: `valid` and the
    /// findings, each with its severity, code, entity, and message (and,
    /// when known, where it is and what was measured).
    pub fn to_json(&self) -> Value {
        json!({"valid": self.valid, "findings": self.findings})
    }
}

/// A row of the summary: the codes its findings carry, and how it reads.
#[derive(Clone, Copy, Debug)]
pub struct RowDef {
    pub code: &'static str,
    pub name: &'static str,
    /// Finding codes that fail this row. Empty takes every code no other
    /// row lists.
    pub codes: &'static [&'static str],
    /// What one finding is, after a count: `0 outside`.
    pub noun: &'static str,
    pub limit: Option<&'static str>,
}

impl RowDef {
    fn takes(&self, code: &str, rows: &[RowDef]) -> bool {
        if self.codes.is_empty() {
            !rows.iter().any(|row| row.codes.contains(&code))
        } else {
            self.codes.contains(&code)
        }
    }

    fn row(&self, findings: &[Finding], rows: &[RowDef]) -> Row {
        let failing: Vec<&Finding> = findings
            .iter()
            .filter(|finding| finding.severity.fails() && self.takes(&finding.code, rows))
            .collect();
        let first = failing.first();
        let value = match (failing.len(), first.and_then(|f| f.timecode.as_deref())) {
            (0, _) => format!("0 {}", self.noun),
            (1, Some(timecode)) => format!("1 at {timecode}"),
            (count, Some(timecode)) => format!("{count} · first at {timecode}"),
            (count, None) => format!("{count} {}", self.noun),
        };
        Row {
            code: self.code.to_owned(),
            name: self.name.to_owned(),
            passed: failing.is_empty(),
            value,
            limit: self.limit.map(str::to_owned),
            at: first.and_then(|finding| finding.at),
            count: failing.len(),
            blocking: failing
                .iter()
                .filter(|finding| finding.severity.is_blocking())
                .count(),
        }
    }
}

/// The rows [`check`] reports, in the order the editor lists them. Checks
/// that need the program rendered or measured (loudness, true peak, gamut,
/// luma levels, flashing) are in [`crate::FULL_ROWS`], which
/// [`crate::check_full`] reports.
pub const ROWS: &[RowDef] = &[
    MEDIA,
    RENDER,
    DOCUMENT,
    BLACK_FRAMES,
    FRAME_EDGES,
    FLASH_FRAMES,
    CUTS_IN_WORDS,
    IN_STEP,
    TITLE_SAFE,
    CAPTION_OVERLAP,
    READING_SPEED_ROW,
    CAPTION_DURATION,
    CAPTION_GAPS,
];

pub(crate) const MEDIA: RowDef = RowDef {
    code: "media",
    name: "Media online",
    codes: &["missing_media"],
    noun: "missing",
    limit: None,
};

pub(crate) const RENDER: RowDef = RowDef {
    code: "render",
    name: "Renders",
    codes: &["unrenderable", "kernel.compile"],
    noun: "unrenderable",
    limit: None,
};

pub(crate) const DOCUMENT: RowDef = RowDef {
    code: "document",
    name: "Document",
    codes: &[],
    noun: "problems",
    limit: None,
};

pub(crate) const BLACK_FRAMES: RowDef = RowDef {
    code: "picture.black",
    name: "Black frames",
    codes: &["picture.black"],
    noun: "black",
    limit: None,
};

pub(crate) const FRAME_EDGES: RowDef = RowDef {
    code: "picture.edges",
    name: "Frame edges",
    codes: &["picture.edges"],
    noun: "uncovered",
    limit: None,
};

pub(crate) const FLASH_FRAMES: RowDef = RowDef {
    code: "clip.flash",
    name: "Flash frames",
    codes: &[
        "clip.flash",
        "cut.near_scene_cut",
        lint::PICTURE_FLASH,
        lint::TRANSITION_OTHER_SHOT,
    ],
    noun: "flash frames",
    limit: Some("≥ 3 frames"),
};

pub(crate) const CUTS_IN_WORDS: RowDef = RowDef {
    code: crate::lint::CUT_IN_WORD,
    name: "Cuts in words",
    codes: &[
        crate::lint::CUT_IN_WORD,
        crate::lint::CUT_IN_SOUND,
        crate::lint::CUT_FADE_IN_SOUND,
    ],
    noun: "in words",
    limit: None,
};

pub(crate) const IN_STEP: RowDef = RowDef {
    code: crate::lint::SYNC_SLIPPED,
    name: "Picture and sound in step",
    codes: &[crate::lint::SYNC_SLIPPED],
    noun: "out of step",
    limit: Some("≤ 1 frame"),
};

pub(crate) const TITLE_SAFE: RowDef = RowDef {
    code: "text.safe_area",
    name: "Title safe 90%",
    codes: &["text.safe_area"],
    noun: "outside",
    limit: Some("90%"),
};

pub(crate) const CAPTION_OVERLAP: RowDef = RowDef {
    code: "text.overlap",
    name: "Caption overlap",
    codes: &["text.overlap"],
    noun: "overlapping",
    limit: None,
};

pub(crate) const READING_SPEED_ROW: RowDef = RowDef {
    code: "caption.reading_speed",
    name: "Caption reading speed",
    codes: &["caption.reading_speed"],
    noun: "too fast",
    limit: Some("≤ 17 cps"),
};

pub(crate) const CAPTION_DURATION: RowDef = RowDef {
    code: "caption.short",
    name: "Caption duration",
    codes: &["caption.short"],
    noun: "too short",
    limit: Some("≥ 5/6 s"),
};

pub(crate) const CAPTION_GAPS: RowDef = RowDef {
    code: "caption.gap",
    name: "Caption gaps",
    codes: &["caption.gap"],
    noun: "too close",
    limit: Some("≥ 2 frames or none"),
};

/// What a sequence with nothing on it is called: information, since it stands in the way of
/// nothing but its own render.
pub(crate) const EMPTY_SEQUENCE: &str = "sequence.empty";

/// What stands between a project and its render: media that cannot be
/// read, features the renderer cannot lower, and the model's warnings;
/// and what an editor would catch in the cut. `project` has its media paths
/// resolved; `dir` is the project, whose transcripts show where words are.
pub fn check(project: &Project, dir: &Path) -> CheckReport {
    check_with_catalog(project, Catalog::builtin(), dir)
}

/// [`check`] using an explicit project-scoped `catalog`.
///
/// Backed by a Merkle-DAG cache keyed by `(project Merkle root, catalog digest, media existence,
/// brand/derived file stamps)` so repeated checks on identical project states return in O(1), and
/// untouched sequences skip redundant `renderable_with_catalog` compiles.
pub fn check_with_catalog(project: &Project, catalog: &Catalog, dir: &Path) -> CheckReport {
    let merkle = gauge_model::ProjectMerkle::compute(project);
    let cat_hash = gauge_model::catalog_digest(catalog);
    let files_stamp = gauge_model::file_stamps_digest(project, catalog);
    let used: Vec<&Media> = used_media(project).collect();
    let mut media_presence: Vec<(String, bool)> = Vec::with_capacity(used.len());
    for media in &used {
        media_presence.push((media.path.clone(), Path::new(&media.path).is_file()));
    }
    let cache_key = QcCacheKey {
        project_root: merkle.root,
        catalog_hash: cat_hash,
        files_stamp,
        dir: dir.to_path_buf(),
        media_presence: media_presence.clone(),
        brand_stamp: path_stamp(&dir.join("brand.gaugebrand")),
        derived_stamp: derived_dir_stamp(&dir.join(".gauge/cache/derived")),
    };
    if let Some(hit) = qc_cache_get(&cache_key) {
        return hit;
    }

    let mut findings = Vec::new();
    for (media, (_, exists)) in used.iter().zip(&media_presence) {
        if !*exists {
            findings.push(Finding::new(
                Severity::Error,
                "missing_media",
                Some(media.id.as_str()),
                // One its steps make is not lost: it has yet to be made.
                match (gauge_engine::recipe::uncarried(media), media.steps.is_empty()) {
                    (Some(recipe), _) => format!(
                        "media `{}` is not made yet, and its steps are in the recipe file `{recipe}`: `gauge carry {}` writes them under the media, and it is then made from them",
                        media.id, media.id
                    ),
                    (None, false) => format!(
                        "media `{}` is not made yet: `make` makes it from the steps under its line (`gauge make {}` where the person is asked)",
                        media.id, media.id
                    ),
                    // As the document writes it: where the project folder
                    // is on this computer says nothing of what is missing.
                    (None, true) => format!(
                        "media `{}` is missing: no file at `{}`",
                        media.id,
                        Path::new(&media.path)
                            .strip_prefix(dir)
                            .map_or(media.path.as_str().into(), Path::to_string_lossy)
                    ),
                },
            ));
        }
    }
    let mut kernel_error_sequences = std::collections::HashSet::new();
    for err in gauge_compose::validate_kernels(project) {
        kernel_error_sequences.insert(err.sequence.clone());
        let mut finding = Finding::new(
            Severity::Error,
            "kernel.compile",
            Some(err.entity.as_str()),
            err.message,
        );
        finding.sequence = Some(err.sequence);
        findings.push(finding);
    }
    // A kernel that reads a scene pass (or surface manifold) where none is given renders,
    // but as a no-op / empty scene.
    for warning in gauge_compose::kernel_scene_warnings(project) {
        let code = if warning.message.contains("op=surface") {
            "kernel.no_mesh"
        } else {
            "kernel.no_scene"
        };
        let mut finding = Finding::new(
            Severity::Warning,
            code,
            Some(warning.entity.as_str()),
            warning.message,
        );
        finding.sequence = Some(warning.sequence);
        findings.push(finding);
    }
    // Propagate kernel compile failures across nested sequence clips so an outer sequence
    // embedding a broken inner sequence does not emit a duplicate generic `unrenderable` row.
    if !kernel_error_sequences.is_empty() {
        loop {
            let mut grew = false;
            for sequence in &project.sequences {
                if kernel_error_sequences.contains(sequence.id.as_str()) {
                    continue;
                }
                let embeds_broken = sequence.tracks.iter().filter(|t| t.enabled).any(|t| {
                    t.clips.iter().filter(|c| c.enabled).any(|c| {
                        matches!(
                            &c.content,
                            Content::Sequence { sequence: nested, .. }
                                if kernel_error_sequences.contains(nested.as_str())
                        )
                    })
                });
                if embeds_broken {
                    kernel_error_sequences.insert(sequence.id.to_string());
                    grew = true;
                }
            }
            if !grew {
                break;
            }
        }
    }
    for sequence in &project.sequences {
        let id = sequence.id.as_str();
        // A sequence with nothing on it yet is no fault of a cut: a new project's first one
        // is empty while footage is imported and a guide is blocked beside it. It is said,
        // and it blocks nothing. Rendering it is refused where that is asked for, and the
        // full check fails the rows it cannot measure of it.
        if !sequence.duration().is_positive() {
            let mut finding = Finding::new(
                Severity::Info,
                EMPTY_SEQUENCE,
                Some(id),
                format!("sequence `{id}` is empty: nothing is on it to render yet"),
            );
            finding.sequence = Some(id.to_owned());
            findings.push(finding);
            continue;
        }
        if kernel_error_sequences.contains(id) {
            continue;
        }
        let seq_hash = merkle.sequence(id).map_or(merkle.root, |s| s.root);
        let render_check = renderable_cached(seq_hash, cat_hash, files_stamp, || {
            gauge_engine::render::renderable_with_catalog(project, catalog, Some(id))
                .map_err(|error| (error.entity().map(str::to_owned), error.to_string()))
        });
        if let Err((entity, message)) = render_check {
            let mut finding = Finding::new(
                Severity::Error,
                "unrenderable",
                Some(entity.as_deref().unwrap_or(id)),
                message,
            );
            finding.sequence = Some(id.to_owned());
            findings.push(finding);
        }
    }
    for warning in gauge_model::validate(project, catalog) {
        findings.push(Finding::new(
            if warning.is_error() {
                Severity::Error
            } else {
                Severity::Warning
            },
            warning.code,
            warning.entity.as_ref().map(|id| id.as_str()),
            warning.message,
        ));
    }
    findings.extend(lint::findings(project, catalog, &CachedFacts::new(dir)));
    findings.extend(crate::brand::findings(project, dir));
    for finding in &mut findings {
        place(project, finding);
    }
    let report = CheckReport::new(findings, ROWS);
    qc_cache_put(cache_key, report.clone());
    report
}

type PathStamp = Option<(u64, u128)>;

fn path_stamp(path: &Path) -> PathStamp {
    std::fs::metadata(path).ok().map(|meta| {
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos());
        (meta.len(), mtime)
    })
}

/// Stamp `.gauge/cache/derived` including each 1-level child entry (`<kind>-<hash>/`) and its
/// `manifest.json` so updating an existing derivative's manifest invalidates [`QcCacheKey`].
fn derived_dir_stamp(root: &Path) -> Option<Vec<(String, PathStamp, PathStamp)>> {
    let entries = std::fs::read_dir(root).ok()?;
    let mut children = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let path = entry.path();
        let dir_stamp = path_stamp(&path);
        let manifest_stamp = path_stamp(&path.join("manifest.json"));
        children.push((name, dir_stamp, manifest_stamp));
    }
    children.sort_by(|a, b| a.0.cmp(&b.0));
    Some(children)
}

#[derive(Clone, PartialEq, Eq)]
struct QcCacheKey {
    project_root: gauge_model::MerkleHash,
    catalog_hash: gauge_model::MerkleHash,
    files_stamp: gauge_model::MerkleHash,
    dir: std::path::PathBuf,
    media_presence: Vec<(String, bool)>,
    brand_stamp: PathStamp,
    derived_stamp: Option<Vec<(String, PathStamp, PathStamp)>>,
}

const QC_CACHE_CAP: usize = 32;
const RENDERABLE_CACHE_CAP: usize = 64;

fn qc_cache() -> std::sync::MutexGuard<'static, gauge_model::Recent<QcCacheKey, CheckReport>> {
    static CACHE: std::sync::Mutex<gauge_model::Recent<QcCacheKey, CheckReport>> =
        std::sync::Mutex::new(gauge_model::Recent::holding(QC_CACHE_CAP));
    CACHE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

static QC_CACHE_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static QC_CACHE_MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Return cumulative `(hits, misses)` for the process-wide Merkle-keyed QC cache.
pub fn qc_cache_stats() -> (u64, u64) {
    (
        QC_CACHE_HITS.load(std::sync::atomic::Ordering::Relaxed),
        QC_CACHE_MISSES.load(std::sync::atomic::Ordering::Relaxed),
    )
}

fn qc_cache_get(key: &QcCacheKey) -> Option<CheckReport> {
    let mut cache = qc_cache();
    let Some(hit) = cache.get(key) else {
        QC_CACHE_MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return None;
    };
    QC_CACHE_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Some(hit.clone())
}

fn qc_cache_put(key: QcCacheKey, report: CheckReport) {
    qc_cache().insert(key, report);
}

type RenderableResult = Result<(), (Option<String>, String)>;

fn renderable_cached(
    seq_hash: gauge_model::MerkleHash,
    catalog_hash: gauge_model::MerkleHash,
    files_stamp: gauge_model::MerkleHash,
    compute: impl FnOnce() -> RenderableResult,
) -> RenderableResult {
    type Key = (
        gauge_model::MerkleHash,
        gauge_model::MerkleHash,
        gauge_model::MerkleHash,
    );
    static CACHE: std::sync::Mutex<gauge_model::Recent<Key, RenderableResult>> =
        std::sync::Mutex::new(gauge_model::Recent::holding(RENDERABLE_CACHE_CAP));
    let cache = || {
        CACHE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    };
    let key = (seq_hash, catalog_hash, files_stamp);
    if let Some(hit) = cache().get(&key) {
        return hit.clone();
    }
    let result = compute();
    cache().insert(key, result.clone());
    result
}

/// Put a finding about a clip or Layer-P/E entity where it lies, when nothing placed it.
fn place(project: &Project, finding: &mut Finding) {
    if finding.at.is_some() {
        return;
    }
    let Some(entity) = finding.entity.as_deref() else {
        return;
    };
    for sequence in &project.sequences {
        if let Some(world) = &sequence.world {
            if let Some(out) = &world.output {
                if let Some(cut) = out.cuts.iter().find(|c| c.id == entity) {
                    *finding = finding.clone().during(
                        sequence,
                        Time::from_flicks(cut.out_start_flicks),
                        Time::from_flicks(cut.out_end_flicks()),
                    );
                    return;
                }
                if let Some(ov) = out.overlays.iter().find(|o| o.id == entity) {
                    *finding = finding.clone().during(
                        sequence,
                        Time::from_flicks(ov.start_flicks),
                        Time::from_flicks(ov.end_flicks()),
                    );
                    return;
                }
                if let Some(op) = out
                    .optical_ops
                    .iter()
                    .chain(&out.audio_ops)
                    .find(|o| o.id == entity)
                {
                    let start = Time::from_flicks(op.start_flicks.unwrap_or(0));
                    let end = op
                        .end_flicks()
                        .map(Time::from_flicks)
                        .unwrap_or_else(|| sequence.duration());
                    *finding = finding.clone().during(sequence, start, end);
                    return;
                }
                if let Some(ann) = out.annotations.iter().find(|a| a.id == entity) {
                    let start = Time::from_flicks(ann.t_flicks);
                    let end = ann
                        .duration_flicks
                        .map(|d| Time::from_flicks(ann.t_flicks.saturating_add(d)))
                        .unwrap_or_else(|| sequence.duration());
                    *finding = finding.clone().during(sequence, start, end);
                    return;
                }
            }
            if let Some(phys) = &world.physics {
                if let Some(src) = phys.media_sources.iter().find(|m| m.id == entity) {
                    let start = Time::from_flicks(src.start_flicks);
                    let end = src
                        .duration_flicks
                        .map(|d| Time::from_flicks(src.start_flicks.saturating_add(d)))
                        .unwrap_or_else(|| sequence.duration());
                    *finding = finding.clone().during(sequence, start, end);
                    return;
                }
                if let Some(ann) = phys.annotations.iter().find(|a| a.id == entity) {
                    let start = Time::from_flicks(ann.t_flicks);
                    let end = ann
                        .duration_flicks
                        .map(|d| Time::from_flicks(ann.t_flicks.saturating_add(d)))
                        .unwrap_or_else(|| sequence.duration());
                    *finding = finding.clone().during(sequence, start, end);
                    return;
                }
                if phys.domains.iter().any(|d| d.id() == entity)
                    || phys.lights.iter().any(|l| l.id == entity)
                    || phys.sensors.iter().any(|s| s.id == entity)
                {
                    *finding = finding
                        .clone()
                        .during(sequence, Time::ZERO, sequence.duration());
                    return;
                }
            }
        }
        if let Some(clip) = sequence.tracks.iter().find_map(|track| track.clip(entity)) {
            let placed = finding.clone().during(sequence, clip.start, clip.end());
            *finding = placed;
            return;
        }
    }
}

/// Media that some clip or Layer-P/E entity uses.
pub fn used_media(project: &Project) -> impl Iterator<Item = &Media> {
    project.media.iter().filter(|media| {
        project.sequences.iter().any(|sequence| {
            let in_tracks = sequence.tracks.iter().any(|track| {
                track.clips.iter().any(|clip| {
                    matches!(&clip.content, Content::Media { media: id, .. } if *id == media.id)
                })
            });
            let in_world = sequence.world.as_ref().is_some_and(|w| {
                let in_phys = w.physics.as_ref().is_some_and(|p| {
                    p.media_sources
                        .iter()
                        .any(|m| m.media_path == media.id.as_str() || m.media_path == media.path)
                        || p.domains.iter().any(|d| {
                            matches!(
                                d,
                                gauge_model::world::PhysicsDomainSpec::VisualMesh {
                                    asset_path: Some(path),
                                    ..
                                } if *path == media.path
                            )
                        })
                        || p.lights
                            .iter()
                            .any(|l| l.environment_path.as_deref() == Some(media.path.as_str()))
                });
                let in_out = w.output.as_ref().is_some_and(|o| {
                    o.referenced_files()
                        .into_iter()
                        .any(|p| p == media.path.as_str() || p == media.id.as_str())
                });
                in_phys || in_out
            });
            in_tracks || in_world
        })
    })
}

/// Layer-P/E no-effect findings (zero-intensity lights, zero-opacity overlays, zero-mix ops).
pub(crate) fn world_does_nothing(
    sequence: &Sequence,
    code: &'static str,
    findings: &mut Vec<Finding>,
) {
    let Some(world) = &sequence.world else {
        return;
    };
    let seq_end = sequence.duration();
    let mut push = |id: &str, msg: &str, start: Time, end: Time| {
        findings.push(
            Finding::new(Severity::Info, code, Some(id), format!("`{id}`: {msg}"))
                .during(sequence, start, end),
        );
    };
    if let Some(phys) = &world.physics {
        for light in phys.lights.iter().filter(|l| l.intensity <= 0.0) {
            push(
                &light.id,
                "intensity is 0, so it lights nothing",
                Time::ZERO,
                seq_end,
            );
        }
    }
    if let Some(out) = &world.output {
        for ov in out
            .overlays
            .iter()
            .filter(|ov| ov.enabled && ov.opacity <= 0.0)
        {
            push(
                &ov.id,
                "opacity is 0, so it draws nothing",
                Time::from_flicks(ov.start_flicks),
                Time::from_flicks(ov.end_flicks()),
            );
        }
        for op in out
            .optical_ops
            .iter()
            .chain(&out.audio_ops)
            .filter(|op| op.enabled && (op.mix <= 0.0 || op.opacity <= 0.0))
        {
            let start = Time::from_flicks(op.start_flicks.unwrap_or(0));
            let end = op.end_flicks().map(Time::from_flicks).unwrap_or(seq_end);
            push(
                &op.id,
                "mix or opacity is 0, so it changes nothing",
                start,
                end,
            );
        }
    }
}

/// Pictured time spans contributed by Layer-P visual domains/media and Layer-E cuts/overlays.
pub(crate) fn world_pictured_spans(sequence: &Sequence, duration: Time) -> Vec<(Time, Time)> {
    use gauge_model::world::{MediaSourceKind as MK, PhysicsDomainSpec as PD};
    let Some(world) = &sequence.world else {
        return Vec::new();
    };
    let mut spans = Vec::new();
    let phys_visual = world.physics.as_ref().is_some_and(|p| {
        p.domains.iter().any(|d| match d {
            PD::VisualMesh { props, .. } => {
                props.as_deref().and_then(|pr| pr.enabled).unwrap_or(true)
                    && props.as_deref().and_then(|pr| pr.opacity).unwrap_or(1.0) > 0.0
            }
            PD::VisualText {
                enabled, opacity, ..
            } => *enabled && *opacity > 0.0,
            _ => false,
        }) || p
            .media_sources
            .iter()
            .any(|m| m.enabled && matches!(m.kind, MK::VideoScreen | MK::BackdropPlate))
    });
    if phys_visual {
        let cuts = world
            .output
            .as_ref()
            .map(|o| o.cuts.as_slice())
            .unwrap_or(&[]);
        if !cuts.is_empty() {
            spans.extend(cuts.iter().filter(|c| c.duration_flicks > 0).map(|c| {
                (
                    Time::from_flicks(c.out_start_flicks),
                    Time::from_flicks(c.out_end_flicks()),
                )
            }));
        } else {
            spans.push((Time::ZERO, duration));
        }
    }
    if let Some(out) = &world.output {
        spans.extend(
            out.overlays
                .iter()
                .filter(|ov| ov.enabled && ov.opacity > 0.0 && ov.duration_flicks > 0)
                .map(|ov| {
                    (
                        Time::from_flicks(ov.start_flicks),
                        Time::from_flicks(ov.end_flicks()),
                    )
                }),
        );
    }
    spans
}

/// Flash-frame spans from Layer-E observer cuts and Layer-P media sources.
pub(crate) fn world_flash_spans(sequence: &Sequence) -> Vec<(String, String, Time, Time)> {
    let Some(world) = &sequence.world else {
        return Vec::new();
    };
    let mut out = Vec::new();
    if let Some(graph) = &world.output {
        for cut in &graph.cuts {
            out.push((
                cut.id.clone(),
                format!("cut `{}`", cut.id),
                Time::from_flicks(cut.out_start_flicks),
                Time::from_flicks(cut.duration_flicks.max(0)),
            ));
        }
    }
    if let Some(phys) = &world.physics {
        for src in phys.media_sources.iter().filter(|m| m.enabled) {
            if let Some(dur_flicks) = src.duration_flicks {
                out.push((
                    src.id.clone(),
                    format!("media source `{}`", src.id),
                    Time::from_flicks(src.start_flicks),
                    Time::from_flicks(dur_flicks.max(0)),
                ));
            }
        }
    }
    out
}
