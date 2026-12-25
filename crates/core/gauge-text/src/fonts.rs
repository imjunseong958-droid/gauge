//! The font database: bundled fonts (always available, also on the web) plus fonts discovered by
//! [`FontSource`]s (system font folders on native platforms).
//!
//! Faces are addressed by [`FaceId`] (an index that never changes for the life of the process).
//! [`resolve`] maps a family + style name (as stored in projects) to a face and the synthetic
//! bold/italic needed when the family lacks that style. A family is also found by the name of one
//! of its faces ("Inter Black", "Inter-Black") or written with its style ("NanumSquare Bold"), and
//! a style can name a weight by number ("900 Italic"). Unknown families fall back to Inter.
//!
//! [`face_for_cluster`] picks the face a grapheme cluster is drawn in when the requested face lacks
//! it: emoji go to a colour emoji face, everything else to the bundled faces and
//! then any installed face that has it. Which characters a face has is read from its `cmap` alone
//! ([`Face::covers`]), so looking does not load every installed font.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock, PoisonError, RwLock};

use skrifa::instance::{Location, LocationRef, NormalizedCoord, Size};
use skrifa::Tag;
use skrifa::{FontRef, MetadataProvider};

use crate::sfnt::{read_faces, read_faces_bytes, FaceNames};

/// Bundled fonts (SIL OFL 1.1; see `licenses/README.md` at the repository root).
pub static INTER_REGULAR: &[u8] = include_bytes!("../fonts/Inter-Regular.ttf");
pub static INTER_MEDIUM: &[u8] = include_bytes!("../fonts/Inter-Medium.ttf");
pub static INTER_SEMIBOLD: &[u8] = include_bytes!("../fonts/Inter-SemiBold.ttf");
pub static INTER_BOLD: &[u8] = include_bytes!("../fonts/Inter-Bold.ttf");
pub static INTER_ITALIC: &[u8] = include_bytes!("../fonts/Inter-Italic.ttf");
pub static JETBRAINS_MONO_REGULAR: &[u8] = include_bytes!("../fonts/JetBrainsMono-Regular.ttf");
pub static NOTO_SERIF_REGULAR: &[u8] = include_bytes!("../fonts/NotoSerif-Regular.ttf");

/// A variable-font axis by OpenType tag (`wght`, `wdth`, ...) and the value to set it to.
pub type Axis = ([u8; 4], f32);

/// An OpenType feature by tag (`tnum`, `smcp`, `ss01`, ...) and its setting: 0 off, 1 on, and for
/// a feature with alternates, which alternate.
pub type Feature = ([u8; 4], u32);

/// A face's index in the database; it stays the same for as long as the process runs.
pub type FaceId = usize;

/// The family new text starts in.
pub const DEFAULT_FAMILY: &str = "Inter";

/// An axis a variable font has, on the scale it has it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AxisRange {
    pub tag: [u8; 4],
    pub min: f32,
    pub default: f32,
    pub max: f32,
}

/// Axes are held to this many steps of a unit, so that what a keyframe sweeps through comes to a
/// number of instances a cache can hold.
const AXIS_STEPS: f32 = 64.0;

/// A face and its axis settings in steps of 1/[`AXIS_STEPS`].
type InstanceKey = (FaceId, Vec<([u8; 4], i32)>);

/// Where axes are set, as each face reads them.
#[derive(Default)]
struct Instances {
    ids: HashMap<InstanceKey, u32>,
    locations: Vec<Arc<Location>>,
}

fn instances() -> &'static Mutex<Instances> {
    static I: OnceLock<Mutex<Instances>> = OnceLock::new();
    I.get_or_init(Default::default)
}

/// `axes` at the steps they are held to, which shaping and drawing both go by.
pub(crate) fn settled(axes: &[Axis]) -> impl Iterator<Item = ([u8; 4], f32)> + '_ {
    axes.iter()
        .map(|(tag, value)| (*tag, (value * AXIS_STEPS).round() / AXIS_STEPS))
}

/// Which instance of `face` `axes` set: 0 is the font as it comes, which is also what they come to
/// on a face without those axes, or at their defaults.
pub fn instance(face: FaceId, axes: &[Axis]) -> u32 {
    if axes.is_empty() {
        return 0;
    }
    let key = (
        face,
        axes.iter()
            .map(|(tag, value)| (*tag, (value * AXIS_STEPS).round() as i32))
            .collect::<Vec<_>>(),
    );
    if let Some(id) = instances()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .ids
        .get(&key)
    {
        return *id;
    }
    let f = self::face(face);
    let location = f.font().map(|font| {
        font.axes()
            .location(settled(axes).map(|(tag, value)| (Tag::new(&tag), value)))
    });
    let mut held = instances().lock().unwrap_or_else(PoisonError::into_inner);
    let id = match location.filter(|at| {
        at.coords()
            .iter()
            .any(|coord| *coord != NormalizedCoord::default())
    }) {
        Some(at) => {
            held.locations.push(Arc::new(at));
            held.locations.len() as u32
        }
        None => 0,
    };
    held.ids.insert(key, id);
    id
}

/// Where instance `id` sets its axes; none for the font as it comes.
pub(crate) fn location_of(id: u32) -> Option<Arc<Location>> {
    // Instance 0 is the font as it comes; instance k is `locations[k - 1]`.
    let slot = usize::try_from(id.checked_sub(1)?).ok()?;
    let held = instances().lock().unwrap_or_else(PoisonError::into_inner);
    held.locations.get(slot).cloned()
}

/// Anything that offers faces: the system's font folders, a project's, a web font picker.
pub trait FontSource: Send + Sync {
    fn faces(&self) -> Vec<FaceInfo>;
}

/// Where a face's bytes come from.
#[derive(Clone, Debug)]
pub enum FaceData {
    Static(&'static [u8]),
    Shared(Arc<Vec<u8>>),
    /// A file read on first use.
    File(PathBuf),
}

/// Description of a face offered by a [`FontSource`].
#[derive(Clone, Debug)]
pub struct FaceInfo {
    pub family: String,
    pub style: String,
    pub weight: u16,
    pub italic: bool,
    pub index: u32,
    pub data: FaceData,
    /// "bundled", "system", …
    pub origin: &'static str,
    /// Other names the face goes by (full name, PostScript name, legacy family), which
    /// [`resolve`] takes for a family.
    pub names: Vec<String>,
    /// Whether it draws in colour (`COLR`, `CBDT` or `sbix`): an emoji font.
    pub color: bool,
}

impl FaceInfo {
    fn from_names(names: FaceNames, data: FaceData, origin: &'static str) -> FaceInfo {
        let FaceNames {
            family,
            style,
            weight,
            italic,
            index,
            names: aliases,
            color,
            ..
        } = names;
        FaceInfo {
            family,
            style,
            weight,
            italic,
            index,
            data,
            origin,
            names: aliases,
            color,
        }
    }
}

/// Font folders on disk, of which only the name tables are read. On the web there are no folders
/// and it finds nothing.
pub struct DirectorySource {
    pub dirs: Vec<PathBuf>,
}

impl DirectorySource {
    /// Where this platform keeps installed fonts, for all users and for the user.
    pub fn system() -> Self {
        let dirs = if cfg!(target_os = "macos") {
            under_home(
                &["/System/Library/Fonts", "/Library/Fonts"],
                &["Library/Fonts"],
            )
        } else if cfg!(windows) {
            let windows = std::env::var_os("WINDIR")
                .map_or_else(|| PathBuf::from("C:\\Windows"), PathBuf::from);
            let per_user = std::env::var_os("LOCALAPPDATA")
                .map(|local| PathBuf::from(local).join("Microsoft\\Windows\\Fonts"));
            std::iter::once(windows.join("Fonts"))
                .chain(per_user)
                .collect()
        } else if cfg!(unix) && !cfg!(target_arch = "wasm32") {
            under_home(
                &["/usr/share/fonts", "/usr/local/share/fonts"],
                &[".local/share/fonts", ".fonts"],
            )
        } else {
            Vec::new()
        };
        DirectorySource { dirs }
    }
}

/// The folders `shared`, then `personal` inside the home folder where `HOME` names one. Only the
/// macOS and Linux font folders are found this way, which is why `HOME` is read directly.
fn under_home(shared: &[&str], personal: &[&str]) -> Vec<PathBuf> {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    let mut dirs: Vec<PathBuf> = shared.iter().map(PathBuf::from).collect();
    if let Some(home) = home {
        dirs.extend(personal.iter().map(|sub| home.join(sub)));
    }
    dirs
}

/// How many folders deep a font folder is searched.
const MAX_FONT_DEPTH: u32 = 4;

/// Whether `path` names a font file Gauge reads: TrueType or OpenType, single or collection.
fn is_font_file(path: &std::path::Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    ["ttf", "otf", "ttc", "otc"]
        .iter()
        .any(|known| ext.eq_ignore_ascii_case(known))
}

/// Add the font files in `dir` and its subfolders, `depth` folders down already, to `found`.
///
/// The search stays inside the folders it was given: a link to a folder is never followed, so it
/// can lead neither round in a loop nor out into an unrelated tree. A link to a font file still
/// counts (NixOS, home-manager and Debian alternatives install fonts that way).
fn collect_font_files(dir: &std::path::Path, depth: u32, found: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        let path = entry.path();
        if kind.is_dir() {
            if depth < MAX_FONT_DEPTH {
                collect_font_files(&path, depth + 1, found);
            }
            continue;
        }
        let file = match kind.is_symlink() {
            true => std::fs::metadata(&path).is_ok_and(|target| target.is_file()),
            false => kind.is_file(),
        };
        if file && is_font_file(&path) {
            found.push(path);
        }
    }
}

#[cfg(all(test, unix))]
mod directory_tests {
    use super::collect_font_files;
    use std::fs;

    #[test]
    fn directory_source_does_not_follow_symlinked_font_trees() {
        // A configured folder holding one font, a link to a folder outside it and a link to a
        // font outside it.
        let scratch = tempfile::tempdir().unwrap();
        let (inside, outside) = (
            scratch.path().join("configured"),
            scratch.path().join("foreign"),
        );
        for dir in [&inside, &outside] {
            fs::create_dir_all(dir).unwrap();
        }
        fs::write(inside.join("inside.ttf"), b"").unwrap();
        fs::write(outside.join("outside.ttf"), b"").unwrap();
        std::os::unix::fs::symlink(&outside, inside.join("loop")).unwrap();
        std::os::unix::fs::symlink(outside.join("outside.ttf"), inside.join("linked.ttf")).unwrap();

        let mut listed = Vec::new();
        collect_font_files(&inside, 0, &mut listed);
        listed.sort();
        let expected = ["inside.ttf", "linked.ttf"].map(|name| inside.join(name));
        assert_eq!(listed, expected);
    }
}

/// The faces in `files`, read in path order, as coming from `origin`.
fn faces_in_files(mut files: Vec<PathBuf>, origin: &'static str) -> Vec<FaceInfo> {
    files.sort();
    let mut faces = Vec::new();
    for path in files {
        let Ok(mut handle) = std::fs::File::open(&path) else {
            continue;
        };
        let named = read_faces(&mut handle);
        faces.extend(
            named
                .into_iter()
                .map(|names| FaceInfo::from_names(names, FaceData::File(path.clone()), origin)),
        );
    }
    faces
}

impl FontSource for DirectorySource {
    fn faces(&self) -> Vec<FaceInfo> {
        let mut files = Vec::new();
        for dir in &self.dirs {
            collect_font_files(dir, 0, &mut files);
        }
        faces_in_files(files, "system")
    }
}

/// A project's own font folder.
struct ProjectDirectorySource {
    dir: PathBuf,
}

impl FontSource for ProjectDirectorySource {
    fn faces(&self) -> Vec<FaceInfo> {
        let mut files = Vec::new();
        collect_font_files(&self.dir, 0, &mut files);
        faces_in_files(files, "project")
    }
}

/// A face of the database, its bytes read the first time they are needed.
pub struct Face {
    pub id: FaceId,
    pub info: FaceInfo,
    /// The font data, once read; None inside when it could not be.
    loaded: OnceLock<Option<FontBytes>>,
    /// The face as harfrust shapes it. It shares the bytes, and keeps the layout tables harfrust
    /// reads from them, so they are read once for every instance shaped.
    shaper: OnceLock<Option<harfrust::Font>>,
    /// The code points it maps, as sorted ranges.
    charset: OnceLock<Vec<(u32, u32)>>,
}

/// A face's font data in memory: compiled in, or read and shared.
#[derive(Clone)]
enum FontBytes {
    Static(&'static [u8]),
    Shared(Arc<Vec<u8>>),
}

impl FontBytes {
    fn as_slice(&self) -> &[u8] {
        match self {
            FontBytes::Static(bytes) => bytes,
            FontBytes::Shared(bytes) => bytes.as_slice(),
        }
    }
}

/// A face's vertical metrics at a pixel size. Every value is a positive distance; the underline
/// position is measured down from the baseline.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VMetrics {
    pub ascent: f32,
    pub descent: f32,
    pub line_gap: f32,
    pub cap_height: f32,
    pub x_height: f32,
    pub underline_pos: f32,
    pub underline_thickness: f32,
}

impl Face {
    fn new(id: FaceId, info: FaceInfo) -> Face {
        Face {
            id,
            info,
            loaded: OnceLock::new(),
            shaper: OnceLock::new(),
            charset: OnceLock::new(),
        }
    }
    fn font_bytes(&self) -> Option<&FontBytes> {
        let loaded = self.loaded.get_or_init(|| {
            let bytes = match &self.info.data {
                FaceData::Static(bytes) => FontBytes::Static(bytes),
                FaceData::Shared(bytes) => FontBytes::Shared(Arc::clone(bytes)),
                FaceData::File(path) => FontBytes::Shared(Arc::new(std::fs::read(path).ok()?)),
            };
            Some(bytes)
        });
        loaded.as_ref()
    }
    fn bytes(&self) -> Option<&[u8]> {
        Some(self.font_bytes()?.as_slice())
    }
    /// The parsed font (None if the file is missing or unreadable).
    pub fn font(&self) -> Option<FontRef<'_>> {
        FontRef::from_index(self.bytes()?, self.info.index).ok()
    }
    /// The face for harfrust, which shapes only what [`Face::font`] can read and draw.
    pub(crate) fn shaping_font(&self) -> Option<&harfrust::Font> {
        self.shaper
            .get_or_init(|| {
                self.font()?;
                let blob = match self.font_bytes()? {
                    FontBytes::Static(b) => harfrust::font::Blob::Static(b),
                    FontBytes::Shared(b) => harfrust::font::Blob::Shared(b.clone()),
                };
                harfrust::Font::new(blob, self.info.index)
            })
            .as_ref()
    }
    pub fn units_per_em(&self) -> f32 {
        self.font()
            .map(|f| {
                f.metrics(Size::unscaled(), LocationRef::default())
                    .units_per_em as f32
            })
            .filter(|u| *u > 0.0)
            .unwrap_or(1000.0)
    }
    /// The axes of a variable font, in the order it lists them; none for any other.
    pub fn axes(&self) -> Vec<AxisRange> {
        let Some(font) = self.font() else {
            return Vec::new();
        };
        font.axes()
            .iter()
            .map(|axis| AxisRange {
                tag: axis.tag().to_be_bytes(),
                min: axis.min_value(),
                default: axis.default_value(),
                max: axis.max_value(),
            })
            .collect()
    }
    /// The OpenType features the face has, substitutions and positioning alike, by tag in
    /// alphabetical order; none for a face without layout tables.
    pub fn features(&self) -> Vec<[u8; 4]> {
        use skrifa::raw::TableProvider;
        let Some(font) = self.font() else {
            return Vec::new();
        };
        let mut tags = std::collections::BTreeSet::new();
        if let Ok(list) = font.gsub().and_then(|table| table.feature_list()) {
            tags.extend(
                list.feature_records()
                    .iter()
                    .map(|record| record.feature_tag().to_be_bytes()),
            );
        }
        if let Ok(list) = font.gpos().and_then(|table| table.feature_list()) {
            tags.extend(
                list.feature_records()
                    .iter()
                    .map(|record| record.feature_tag().to_be_bytes()),
            );
        }
        tags.into_iter().collect()
    }
    /// Glyph for a character (None when the face does not cover it).
    pub fn glyph(&self, c: char) -> Option<u32> {
        self.font()?
            .charmap()
            .map(c)
            .map(|g| g.to_u32())
            .filter(|g| *g != 0)
    }
    pub fn has_char(&self, c: char) -> bool {
        self.glyph(c).is_some()
    }
    /// Whether the face maps `c` to a glyph, read from its `cmap` alone: a face not yet loaded
    /// stays unloaded.
    pub fn covers(&self, c: char) -> bool {
        let c = c as u32;
        let ranges = self.charset();
        let i = ranges.partition_point(|r| r.1 < c);
        ranges.get(i).is_some_and(|r| r.0 <= c)
    }
    fn charset(&self) -> &[(u32, u32)] {
        self.charset.get_or_init(|| {
            use skrifa::raw::TableProvider;
            if let (FaceData::File(path), None) = (&self.info.data, self.loaded.get()) {
                let Ok(mut file) = std::fs::File::open(path) else {
                    return Vec::new();
                };
                return crate::sfnt::read_charset(&mut file, self.info.index)
                    .map(|(ranges, _)| ranges)
                    .unwrap_or_default();
            }
            let Some(font) = self.font() else {
                return Vec::new();
            };
            let glyphs = font
                .maxp()
                .map_or(u32::from(u16::MAX), |m| u32::from(m.num_glyphs()));
            font.table_data(Tag::new(b"cmap"))
                .map(|cmap| crate::sfnt::charset_of(cmap.as_bytes(), glyphs))
                .unwrap_or_default()
        })
    }
    /// How far above its baseline glyph `gid`'s vertical origin is, in pixels: by `VORG` where
    /// the font has it, else the top of the glyph's ink plus its top side bearing in `vmtx`.
    pub(crate) fn vertical_origin(&self, gid: u32, px: f32) -> Option<f32> {
        use skrifa::raw::TableProvider as _;
        let font = self.font()?;
        let glyph = skrifa::GlyphId::new(gid);
        let in_units = if let Ok(vorg) = font.vorg() {
            f32::from(vorg.vertical_origin_y(glyph))
        } else {
            let ink = font.glyph_metrics(Size::unscaled(), LocationRef::default());
            let top = ink.bounds(glyph)?.y_max;
            let bearing = font.vmtx().ok()?.side_bearing(glyph)?;
            top + f32::from(bearing)
        };
        let origin = in_units * px / self.units_per_em();
        let plausible = origin.is_finite() && origin.abs() < px * 4.0;
        plausible.then_some(origin)
    }

    /// The face's vertical metrics at `px` pixels to the em; rough proportions of `px` for a face
    /// that cannot be read.
    pub fn metrics(&self, px: f32) -> VMetrics {
        let of_size = |share: f32| px * share;
        let Some(font) = self.font() else {
            return VMetrics {
                ascent: of_size(0.8),
                descent: of_size(0.2),
                line_gap: 0.0,
                cap_height: of_size(0.7),
                x_height: of_size(0.5),
                underline_pos: of_size(0.1),
                underline_thickness: of_size(0.06),
            };
        };
        let read = font.metrics(Size::new(px), LocationRef::default());
        let of_ascent = |share: f32| read.ascent * share;
        let (underline_pos, underline_thickness) = match read.underline {
            Some(line) => (-line.offset, line.thickness.max(of_size(0.03))),
            None => (of_size(0.1), of_size(0.06)),
        };
        VMetrics {
            ascent: read.ascent,
            descent: -read.descent,
            line_gap: read.leading,
            cap_height: read.cap_height.unwrap_or_else(|| of_ascent(0.7)),
            x_height: read.x_height.unwrap_or_else(|| of_ascent(0.5)),
            underline_pos,
            underline_thickness,
        }
    }
}

/// Every face known, in the order they were registered, and whether the system's font folders
/// have been looked through yet.
struct Db {
    faces: Vec<Arc<Face>>,
    scanned: bool,
}

/// The fonts compiled into every build.
const BUNDLED: [&[u8]; 7] = [
    INTER_REGULAR,
    INTER_MEDIUM,
    INTER_SEMIBOLD,
    INTER_BOLD,
    INTER_ITALIC,
    JETBRAINS_MONO_REGULAR,
    NOTO_SERIF_REGULAR,
];

impl Db {
    /// The bundled faces, before anything a [`FontSource`] finds, so that an installed copy of the same family and style is the one skipped as a duplicate.
    fn built_in() -> Db {
        let mut db = Db {
            faces: Vec::new(),
            scanned: false,
        };
        for &bytes in BUNDLED.iter() {
            for names in read_faces_bytes(bytes) {
                db.add(FaceInfo::from_names(
                    names,
                    FaceData::Static(bytes),
                    "bundled",
                ));
            }
        }
        db
    }

    fn add(&mut self, info: FaceInfo) {
        let id = self.faces.len();
        self.faces.push(Arc::new(Face::new(id, info)));
    }

    fn has_style(&self, family: &str, style: &str) -> bool {
        self.faces.iter().any(|f| {
            f.info.family.eq_ignore_ascii_case(family) && f.info.style.eq_ignore_ascii_case(style)
        })
    }
}

fn db() -> &'static RwLock<Db> {
    static FACES: OnceLock<RwLock<Db>> = OnceLock::new();
    FACES.get_or_init(|| RwLock::new(Db::built_in()))
}

fn read_db() -> std::sync::RwLockReadGuard<'static, Db> {
    db().read().unwrap_or_else(PoisonError::into_inner)
}

fn write_db() -> std::sync::RwLockWriteGuard<'static, Db> {
    db().write().unwrap_or_else(PoisonError::into_inner)
}

/// Add the faces a source offers, leaving out those whose family and style are there already.
/// Returns how many it added.
pub fn add_source(src: &dyn FontSource) -> usize {
    let offered = src.faces();
    let mut db = write_db();
    let before = db.faces.len();
    for info in offered {
        if !db.has_style(&info.family, &info.style) {
            db.add(info);
        }
    }
    db.faces.len() - before
}

/// Register fonts from a directory (`.ttf`, `.otf`, `.ttc`, `.otc`) as project-local faces.
/// Deduplicates unchanged directories by canonical path and directory mtime so repeated loads
/// remain free while picking up newly added font files. Returns how many new faces were added.
pub fn register_directory(dir: &std::path::Path) -> usize {
    if cfg!(target_arch = "wasm32") || !dir.is_dir() {
        return 0;
    }
    let canonical = std::path::absolute(dir).unwrap_or_else(|_| dir.to_path_buf());
    let mtime = std::fs::metadata(&canonical)
        .ok()
        .and_then(|m| m.modified().ok());
    static REGISTERED: OnceLock<Mutex<HashMap<PathBuf, Option<std::time::SystemTime>>>> =
        OnceLock::new();
    let seen = REGISTERED.get_or_init(Default::default);
    {
        let guard = seen.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.get(&canonical) == Some(&mtime) {
            return 0;
        }
    }
    let added = add_source(&ProjectDirectorySource {
        dir: canonical.clone(),
    });
    seen.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(canonical, mtime);
    added
}

/// Register project-local fonts from `<project_dir>/.gauge/fonts` and `<project_dir>/fonts`.
/// Project fonts participate in both explicit `font=` resolution and missing-glyph fallback
/// ahead of OS system fonts.
pub fn register_project_fonts(project_dir: &std::path::Path) -> usize {
    register_directory(&project_dir.join(".gauge").join("fonts"))
        + register_directory(&project_dir.join("fonts"))
}

/// Characters in `text` that neither the resolved `(family, style)` face nor any bundled,
/// project-local, or installed fallback font can draw (in order of first appearance, deduplicated).
/// Whitespace, control characters, and Unicode joiners/variation selectors are skipped.
pub fn missing_glyphs(text: &str, family: &str, style: &str) -> Vec<char> {
    let resolved = resolve(family, style);
    let want = style_wants(style);
    let mut seen = std::collections::HashSet::new();
    let mut missing = Vec::new();
    for c in text.chars() {
        if c.is_whitespace() || is_joiner(c) || !seen.insert(c) {
            continue;
        }
        let chosen = face_for_cluster(&[c], resolved.face, want);
        if !face(chosen).covers(c) {
            missing.push(c);
        }
    }
    missing
}

/// Look through the system's font folders, once (native builds only; on wasm it finds nothing).
/// Returns how many faces this call added.
pub fn scan_system() -> usize {
    // Whoever scans holds this until the database is complete, so a second caller waits for the
    // whole list rather than resolving against part of it.
    static SCANNING: Mutex<()> = Mutex::new(());
    let _turn = SCANNING.lock().unwrap_or_else(PoisonError::into_inner);
    if system_scanned() {
        return 0;
    }
    let added = match cfg!(target_arch = "wasm32") {
        true => 0,
        false => add_source(&DirectorySource::system()),
    };
    write_db().scanned = true;
    added
}

/// Whether [`scan_system`] has run.
pub fn system_scanned() -> bool {
    read_db().scanned
}

/// The face with id `id`; the first face (bundled Inter Regular) for an id no face has.
#[expect(
    clippy::expect_used,
    reason = "the database starts out holding the bundled faces, compiled in with `include_bytes!`, and faces are never removed"
)]
pub fn face(id: FaceId) -> Arc<Face> {
    let db = read_db();
    let found = db.faces.get(id).or_else(|| db.faces.first());
    Arc::clone(found.expect("the bundled faces are always in the database"))
}

/// Every face, bundled ones first.
pub fn all_faces() -> Vec<Arc<Face>> {
    read_db().faces.clone()
}

/// Every family with the names of its styles: families in name order, each family's upright
/// styles before its italic ones and lighter before heavier.
pub fn families() -> Vec<(String, Vec<String>)> {
    let mut by_family: std::collections::BTreeMap<String, Vec<(bool, u16, String)>> =
        std::collections::BTreeMap::new();
    for f in all_faces() {
        let info = &f.info;
        let styles = by_family.entry(info.family.clone()).or_default();
        if styles.iter().all(|(_, _, name)| *name != info.style) {
            styles.push((info.italic, info.weight, info.style.clone()));
        }
    }
    let mut listed = Vec::with_capacity(by_family.len());
    for (family, mut styles) in by_family {
        styles.sort();
        listed.push((
            family,
            styles.into_iter().map(|(_, _, name)| name).collect(),
        ));
    }
    listed
}

/// The faces of a family, found as [`resolve`] finds it: none when no font has that name.
pub fn faces_of(family: &str) -> Vec<Arc<Face>> {
    let of = || {
        all_faces()
            .into_iter()
            .filter(|f| f.info.family.eq_ignore_ascii_case(family))
            .collect::<Vec<_>>()
    };
    let found = of();
    if !found.is_empty() || family.is_empty() || system_scanned() {
        return found;
    }
    scan_system();
    of()
}

/// The face chosen for a family/style request, plus synthetic emboldening / slant when the family
/// lacks a real bold / italic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Resolved {
    pub face: FaceId,
    pub synth_bold: bool,
    pub synth_italic: bool,
    /// The requested family was not found (Premiere shows such fonts as missing).
    pub missing: bool,
}

/// The weight a style name asks for (100 thin … 900 black), where it names one: by a word
/// ("SemiBold", "Black"), a number from 100 to 1000 ("900", "700 Italic") or a Japanese W-number
/// ("W6"). None for "Regular", "Italic" and names with no weight in them.
pub fn style_weight(style: &str) -> Option<u16> {
    let lower = style.to_ascii_lowercase();
    let is_separator = |c: char| c.is_whitespace() || matches!(c, '-' | '_' | ',');
    for word in lower.split(is_separator) {
        let number = word
            .parse::<u16>()
            .ok()
            .filter(|n| (100..=1000).contains(n));
        // Japanese faces count W1 (thin) to W9 (black).
        let w_number = word
            .strip_prefix('w')
            .and_then(|digits| digits.parse::<u16>().ok())
            .filter(|n| (1..=9).contains(n))
            .map(|n| n * 100);
        if let Some(weight) = number.or(w_number) {
            return Some(weight);
        }
    }
    // Checked in this order, so that "extralight" is not read as light nor "semibold" as bold.
    const NAMED: [(&[&str], u16); 8] = [
        (&["thin", "hairline"], 100),
        (&["extralight", "ultralight"], 200),
        (&["light"], 300),
        (&["medium"], 500),
        (&["semibold", "demibold"], 600),
        (&["extrabold", "ultrabold"], 800),
        (&["black", "heavy"], 900),
        (&["bold"], 700),
    ];
    let joined = lower.replace([' ', '-', '_'], "");
    let named = NAMED
        .iter()
        .find(|(words, _)| words.iter().any(|w| joined.contains(w)))
        .map(|&(_, weight)| weight);
    named.or((joined == "demi").then_some(600))
}

/// Whether a style name asks for italic (or oblique).
pub fn style_italic(style: &str) -> bool {
    let s = style.to_ascii_lowercase();
    s.contains("italic") || s.contains("oblique")
}

fn style_wants(style: &str) -> (u16, bool) {
    (style_weight(style).unwrap_or(400), style_italic(style))
}

/// A style that asks for nothing past the face it names: the face as it comes.
fn is_plain_style(style: &str) -> bool {
    let s = style.trim();
    s.is_empty()
        || ["regular", "normal", "book", "roman", "plain", "standard"]
            .iter()
            .any(|p| s.eq_ignore_ascii_case(p))
}

/// Whether every word of `words` is one a style name is made of, so "NanumSquare Bold" can be read
/// as the family NanumSquare in Bold, and "Noto Sans KR" is not.
fn is_style_words(words: &str) -> bool {
    const WORDS: &[&str] = &[
        "thin",
        "hairline",
        "extralight",
        "ultralight",
        "light",
        "regular",
        "normal",
        "book",
        "roman",
        "medium",
        "semibold",
        "demibold",
        "demi",
        "bold",
        "extrabold",
        "ultrabold",
        "black",
        "heavy",
        "italic",
        "oblique",
        "extra",
        "ultra",
        "semi",
    ];
    !words.trim().is_empty()
        && words.split_whitespace().all(|w| {
            let w = w.to_ascii_lowercase();
            WORDS.contains(&w.as_str())
                || w.parse::<u16>().is_ok_and(|n| (100..=1000).contains(&n))
                || style_weight(&w).is_some() && w.len() == 2 && w.starts_with('w')
        })
}

/// Resolve a family + style name. Family matching is case-insensitive; a style that the family
/// lacks picks the nearest weight and synthesises bold (≥ 600 requested, ≤ 500 found) or italic.
/// A family no font has is also looked for as a face's own name ("Inter Black", whose Italic is
/// then Inter Black Italic) and as a family followed by a style ("NanumSquare Bold"). Unknown
/// names come to Inter, flagged `missing`.
pub fn resolve(family: &str, style: &str) -> Resolved {
    if let Some(r) = lookup(family, style) {
        return r;
    }
    let mut r = find(DEFAULT_FAMILY, style).map_or(
        Resolved {
            face: 0,
            synth_bold: false,
            synth_italic: false,
            missing: true,
        },
        |f| f.resolved,
    );
    r.missing = !family.trim().is_empty() && !family.trim().eq_ignore_ascii_case(DEFAULT_FAMILY);
    r
}

/// [`resolve`] without the fall back to Inter: None when no font goes by `family`.
pub fn lookup(family: &str, style: &str) -> Option<Resolved> {
    let family = family.trim();
    if family.is_empty() {
        return None;
    }
    match find(family, style) {
        // A face of that style, or one of the weight and slant asked for, is there.
        Some(found) if found.exact || system_scanned() => Some(found.resolved),
        // Installed fonts may have the face the bundled ones lack (Inter Black).
        _ if !system_scanned() => {
            scan_system();
            find(family, style).map(|found| found.resolved)
        }
        _ => None,
    }
}

/// The family a font name stands for, and the style when the name is a face's own ("Inter Black"
/// is Inter's Black) or names one ("NanumSquare Bold"). None when no font goes by it.
pub fn family_named(name: &str) -> Option<(String, Option<String>)> {
    lookup(name, "")?;
    let found = find(name.trim(), "")?;
    let f = face(found.resolved.face);
    Some((
        f.info.family.clone(),
        found.named.then(|| f.info.style.clone()),
    ))
}

/// What [`find`] found.
struct Found {
    resolved: Resolved,
    /// A face of the style asked for, by name or by weight and slant.
    exact: bool,
    /// Found by a face's name or by a family written with a style, not by the family alone.
    named: bool,
}

/// `family` among the faces registered so far: as a family, a face's own name, or a family
/// written with a style.
fn find(family: &str, style: &str) -> Option<Found> {
    let faces = all_faces();
    if let Some(found) = in_family(&faces, family, style) {
        return Some(found);
    }
    if let Some(found) = by_face_name(&faces, family, style) {
        return Some(found);
    }
    let words: Vec<&str> = family.split_whitespace().collect();
    for k in (1..words.len()).rev() {
        let (fam, tail) = (words[..k].join(" "), words[k..].join(" "));
        let has_style = faces.iter().any(|f| {
            f.info.family.eq_ignore_ascii_case(&fam) && f.info.style.eq_ignore_ascii_case(&tail)
        });
        if !has_style && !is_style_words(&tail) {
            continue;
        }
        let combined = if is_plain_style(style) {
            tail
        } else {
            format!("{tail} {style}")
        };
        if let Some(found) =
            in_family(&faces, &fam, &combined).or_else(|| by_face_name(&faces, &fam, &combined))
        {
            return Some(Found {
                named: true,
                ..found
            });
        }
    }
    None
}

fn in_family(faces: &[Arc<Face>], family: &str, style: &str) -> Option<Found> {
    let fam: Vec<&Arc<Face>> = faces
        .iter()
        .filter(|f| f.info.family.eq_ignore_ascii_case(family))
        .collect();
    pick(&fam, style).map(|(resolved, exact)| Found {
        resolved,
        exact,
        named: false,
    })
}

/// A face whose own name is `name`, with `style` asked of it: as it comes for a plain style, else
/// the face of its family at the weight `style` names (or its own) and italic if either is.
fn by_face_name(faces: &[Arc<Face>], name: &str, style: &str) -> Option<Found> {
    let named = faces
        .iter()
        .find(|f| f.info.names.iter().any(|n| n.eq_ignore_ascii_case(name)))?;
    if is_plain_style(style) {
        let resolved = Resolved {
            face: named.id,
            synth_bold: false,
            synth_italic: false,
            missing: false,
        };
        return Some(Found {
            resolved,
            exact: true,
            named: true,
        });
    }
    let weight = style_weight(style).unwrap_or(named.info.weight);
    let italic = style_italic(style) || named.info.italic;
    let fam: Vec<&Arc<Face>> = faces
        .iter()
        .filter(|f| f.info.family == named.info.family)
        .collect();
    let (resolved, exact) = pick(
        &fam,
        &format!("{weight}{}", if italic { " Italic" } else { "" }),
    )?;
    Some(Found {
        resolved,
        exact,
        named: true,
    })
}

/// The face of `fam` for `style`: the one of that name, else the one nearest the weight it asks
/// for, a face of the wrong slant counting as 1000 units of weight away. The flag says whether it
/// is exact: of that name, or of that weight and slant.
fn pick(fam: &[&Arc<Face>], style: &str) -> Option<(Resolved, bool)> {
    let as_is = |id: FaceId| Resolved {
        face: id,
        synth_bold: false,
        synth_italic: false,
        missing: false,
    };
    let wanted_name = style.trim();
    if let Some(named) = fam
        .iter()
        .find(|f| f.info.style.eq_ignore_ascii_case(wanted_name))
    {
        return Some((as_is(named.id), true));
    }
    let (weight, italic) = style_wants(style);
    let distance = |f: &&&Arc<Face>| {
        let slant_miss: u32 = if f.info.italic != italic { 1000 } else { 0 };
        slant_miss + (i32::from(f.info.weight) - i32::from(weight)).unsigned_abs()
    };
    let best = fam.iter().min_by_key(distance)?;
    let exact = (best.info.weight, best.info.italic) == (weight, italic);
    // What the face lacks is synthesised, unless it is variable and sets it with its own `wght`
    // or `ital` axis (`style_axes`).
    let lacks_bold = weight >= 600 && best.info.weight <= 500;
    let lacks_italic = italic && !best.info.italic;
    let axes = match lacks_bold || lacks_italic {
        true => best.axes(),
        false => Vec::new(),
    };
    let has_axis = |tag: &[u8; 4]| axes.iter().any(|a| &a.tag == tag);
    let resolved = Resolved {
        synth_bold: lacks_bold && !has_axis(b"wght"),
        synth_italic: lacks_italic && !has_axis(b"ital"),
        ..as_is(best.id)
    };
    Some((resolved, exact))
}

/// The axes text in `style` is shaped and drawn at in the face `r` resolved it to: `axes`, and
/// where the face is variable, its `wght` at the weight `style` names and its `ital` at 1 for an
/// italic it is not, unless `axes` sets them.
pub fn style_axes(r: &Resolved, style: &str, axes: &[Axis]) -> Vec<Axis> {
    let mut out = axes.to_vec();
    let (weight, italic) = (style_weight(style), style_italic(style));
    if weight.is_none() && !italic {
        return out;
    }
    let f = face(r.face);
    let ranges = f.axes();
    let range = |tag: &[u8; 4]| {
        ranges
            .iter()
            .find(|a| &a.tag == tag)
            .filter(|_| !axes.iter().any(|(t, _)| t == tag))
    };
    if let Some(w) = weight.filter(|w| *w != f.info.weight)
        && let Some(a) = range(b"wght")
    {
        out.push((*b"wght", f32::from(w).clamp(a.min, a.max)));
    }
    if italic
        && !f.info.italic
        && let Some(a) = range(b"ital")
    {
        out.push((*b"ital", a.max.min(1.0)));
    }
    out
}

/// Whether a family's name says it is a serif face (Noto Serif, Shippori Mincho, ...): serif text
/// falls back to Mincho faces, other text to Gothic ones.
fn is_serif(family: &str) -> bool {
    let name = family.to_ascii_lowercase();
    let says_serif = name.contains("serif") && !name.contains("sans");
    says_serif || name.contains("mincho")
}

/// A face that covers `c`, preferring `prefer`: [`face_for_cluster`] for one character, at the
/// weight and slant of `prefer` itself.
pub fn fallback_for(c: char, prefer: FaceId) -> FaceId {
    let preferred = face(prefer);
    let FaceInfo { weight, italic, .. } = preferred.info;
    face_for_cluster(&[c], prefer, (weight, italic))
}

/// Characters that only join or vary the cluster they are in, and that no face needs to have for
/// the cluster to draw: joiners, variation selectors and tags.
fn is_joiner(c: char) -> bool {
    matches!(c as u32, 0x200C | 0x200D | 0xFE00..=0xFE0F | 0xE0020..=0xE007F | 0xE0100..=0xE01EF)
        || c.is_control()
}

/// Whether a character is drawn as an emoji by itself (Unicode's `Emoji_Presentation`, in the
/// blocks where it is most of what they hold).
fn emoji_presentation(c: char) -> bool {
    matches!(
        c as u32,
        0x231A..=0x231B
            | 0x23E9..=0x23EC
            | 0x23F0
            | 0x23F3
            | 0x25FD..=0x25FE
            | 0x2614..=0x2615
            | 0x2648..=0x2653
            | 0x267F
            | 0x2693
            | 0x26A1
            | 0x26AA..=0x26AB
            | 0x26BD..=0x26BE
            | 0x26C4..=0x26C5
            | 0x26CE
            | 0x26D4
            | 0x26EA
            | 0x26F2..=0x26F3
            | 0x26F5
            | 0x26FA
            | 0x26FD
            | 0x2705
            | 0x270A..=0x270B
            | 0x2728
            | 0x274C
            | 0x274E
            | 0x2753..=0x2755
            | 0x2757
            | 0x2795..=0x2797
            | 0x27B0
            | 0x27BF
            | 0x2B1B..=0x2B1C
            | 0x2B50
            | 0x2B55
            | 0x1F004
            | 0x1F0CF
            | 0x1F18E
            | 0x1F191..=0x1F19A
            | 0x1F1E6..=0x1F1FF
            | 0x1F201
            | 0x1F21A
            | 0x1F22F
            | 0x1F232..=0x1F236
            | 0x1F238..=0x1F23A
            | 0x1F250..=0x1F251
            | 0x1F300..=0x1F64F
            | 0x1F680..=0x1F6FF
            | 0x1F7E0..=0x1F7EB
            | 0x1F7F0
            | 0x1F90C..=0x1F9FF
            | 0x1FA70..=0x1FAFF
    )
}

/// Whether a cluster is drawn as an emoji: an emoji character, or one followed by U+FE0F, unless
/// U+FE0E asks for it as text.
pub fn wants_emoji(cluster: &[char]) -> bool {
    if cluster.contains(&'\u{FE0E}') {
        return false;
    }
    cluster.contains(&'\u{FE0F}')
        || cluster.first().is_some_and(|c| emoji_presentation(*c))
        || cluster
            .iter()
            .any(|c| matches!(*c as u32, 0x1F3FB..=0x1F3FF))
}

/// Emoji families, best first.
const EMOJI_FAMILIES: &[&str] = &[
    "Apple Color Emoji",
    "Segoe UI Emoji",
    "Noto Color Emoji",
    "Twemoji Mozilla",
    "Twitter Color Emoji",
    "JoyPixels",
    "EmojiOne Color",
    "Noto Emoji",
    "Segoe UI Symbol",
    "Symbola",
];

/// Installed families to draw what a sans face lacks, best first: Korean, Japanese and Chinese
/// Gothics, then faces with many scripts and symbols.
const FALLBACK_SANS: &[&str] = &[
    "Apple SD Gothic Neo",
    "Malgun Gothic",
    "Noto Sans KR",
    "Noto Sans CJK KR",
    "Source Han Sans K",
    "Source Han Sans KR",
    "Pretendard",
    "NanumGothic",
    "Nanum Gothic",
    "NanumBarunGothic",
    "Hiragino Sans",
    "Hiragino Kaku Gothic ProN",
    "Yu Gothic",
    "Meiryo",
    "Noto Sans JP",
    "Noto Sans CJK JP",
    "Source Han Sans",
    "IPAexGothic",
    "IPAGothic",
    "TakaoGothic",
    "PingFang SC",
    "PingFang TC",
    "Microsoft YaHei",
    "Microsoft JhengHei",
    "Noto Sans SC",
    "Noto Sans TC",
    "Noto Sans CJK SC",
    "Noto Sans CJK TC",
    "Source Han Sans SC",
    "WenQuanYi Zen Hei",
    "WenQuanYi Micro Hei",
    "Heiti SC",
    "Noto Sans",
    "Segoe UI",
    "Helvetica Neue",
    "Arial",
    "Arial Unicode MS",
    "DejaVu Sans",
    "FreeSans",
    "Liberation Sans",
    "Segoe UI Symbol",
    "Apple Symbols",
    "Noto Sans Symbols",
    "Noto Sans Symbols 2",
    "Symbola",
];

/// Installed families to draw what a serif face lacks, best first: Myeongjo and Mincho faces, then
/// serif faces with many scripts. Sans faces come after them.
const FALLBACK_SERIF: &[&str] = &[
    "AppleMyungjo",
    "Batang",
    "Noto Serif KR",
    "Noto Serif CJK KR",
    "Source Han Serif K",
    "NanumMyeongjo",
    "Hiragino Mincho ProN",
    "Yu Mincho",
    "Noto Serif JP",
    "Noto Serif CJK JP",
    "Source Han Serif",
    "IPAexMincho",
    "IPAMincho",
    "Songti SC",
    "SimSun",
    "Noto Serif SC",
    "Noto Serif CJK SC",
    "Noto Serif",
    "Times New Roman",
    "DejaVu Serif",
    "FreeSerif",
    "Liberation Serif",
];

/// Faces that map every character to a placeholder, or to nothing visible: never a fallback.
fn is_placeholder(family: &str) -> bool {
    let f = family.trim_start_matches('.').to_ascii_lowercase();
    f.starts_with("lastresort") || f.starts_with("last resort") || f.starts_with("adobe blank")
}

/// Where a family comes among installed fallbacks for serif or sans text: listed ones in their
/// order, then the rest, then colour faces and bitmap-looking catch-alls (Unifont).
fn fallback_rank(family: &str, color: bool, serif: bool) -> usize {
    let listed = |list: &[&str]| list.iter().position(|f| f.eq_ignore_ascii_case(family));
    let (first, second) = if serif {
        (FALLBACK_SERIF, FALLBACK_SANS)
    } else {
        (FALLBACK_SANS, FALLBACK_SERIF)
    };
    if let Some(i) = listed(first) {
        return i;
    }
    if let Some(i) = listed(second) {
        return 100 + i;
    }
    if color {
        return 400;
    }
    if family.to_ascii_lowercase().starts_with("unifont") {
        return 300;
    }
    200
}

/// The installed and other registered faces (not bundled) by family, in the
/// order they are looked through for what a serif or sans face lacks.
fn fallback_families(serif: bool) -> Arc<Vec<Vec<FaceId>>> {
    type Order = (usize, Option<Arc<Vec<Vec<FaceId>>>>);
    static ORDER: Mutex<[Order; 2]> = Mutex::new([(0, None), (0, None)]);
    let faces = all_faces();
    let mut held = ORDER.lock().unwrap_or_else(PoisonError::into_inner);
    let slot = &mut held[usize::from(serif)];
    if slot.0 == faces.len()
        && let Some(order) = &slot.1
    {
        return order.clone();
    }
    let mut families: std::collections::BTreeMap<(u8, usize, String), Vec<FaceId>> =
        Default::default();
    for f in faces
        .iter()
        .filter(|f| f.info.origin != "bundled" && !is_placeholder(&f.info.family))
    {
        // Project-local fonts (`.gauge/fonts/`, `fonts/`) rank ahead of OS system fallbacks.
        let tier = u8::from(f.info.origin != "project");
        let key = (
            tier,
            fallback_rank(&f.info.family, f.info.color, serif),
            f.info.family.to_ascii_lowercase(),
        );
        families.entry(key).or_default().push(f.id);
    }
    let order = Arc::new(families.into_values().collect::<Vec<_>>());
    *slot = (faces.len(), Some(order.clone()));
    order
}

/// Colour emoji faces, best first.
fn emoji_faces() -> Vec<FaceId> {
    let mut faces: Vec<Arc<Face>> = all_faces()
        .into_iter()
        .filter(|f| f.info.color && !is_placeholder(&f.info.family))
        .collect();
    faces.sort_by_key(|f| {
        (
            EMOJI_FAMILIES
                .iter()
                .position(|e| e.eq_ignore_ascii_case(&f.info.family))
                .unwrap_or(usize::MAX),
            f.id,
        )
    });
    faces.into_iter().map(|f| f.id).collect()
}

/// Recently chosen fallbacks, by cluster and preferred face, for as long as no face is added.
/// The fallbacks chosen while the database held a number of faces: by cluster, preferred face,
/// weight and slant.
type FallbackCache = (usize, HashMap<(String, FaceId, u16, bool), FaceId>);

fn fallback_cache() -> &'static Mutex<FallbackCache> {
    static CHOSEN: OnceLock<Mutex<FallbackCache>> = OnceLock::new();
    CHOSEN.get_or_init(Default::default)
}

/// The face a grapheme cluster is drawn in when its text is set in `prefer`, at `want` (the
/// weight and slant the text asks for). `prefer` itself when it has every character of the cluster
/// (joiners and variation selectors aside), except that an emoji goes to a colour emoji face first.
/// Otherwise the first face with all of them: the bundled faces, then installed faces, family by family (`FALLBACK_SANS`
/// or `FALLBACK_SERIF` first), each family's face nearest `want`. The system font folders are
/// scanned the first time an installed face is needed. When no face has all of the cluster, the
/// first that has its first character; when none has that, `prefer`.
pub fn face_for_cluster(cluster: &[char], prefer: FaceId, want: (u16, bool)) -> FaceId {
    let need: Vec<char> = cluster.iter().copied().filter(|c| !is_joiner(*c)).collect();
    let Some(&first) = need.first() else {
        return prefer;
    };
    let emoji = wants_emoji(cluster);
    let p = face(prefer);
    let all = |f: &Face| need.iter().all(|c| f.covers(*c));
    if !emoji && all(&p) {
        return prefer;
    }
    let key = (cluster.iter().collect::<String>(), prefer, want.0, want.1);
    let generation = read_db().faces.len();
    {
        let cache = fallback_cache()
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if cache.0 == generation
            && let Some(id) = cache.1.get(&key)
        {
            return *id;
        }
    }
    let found = search(&need, first, emoji, &p, want);
    let generation = read_db().faces.len();
    let mut cache = fallback_cache()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if cache.0 != generation || cache.1.len() > 4096 {
        *cache = (generation, HashMap::new());
    }
    cache.1.insert(key, found);
    found
}

fn search(
    need: &[char],
    first: char,
    emoji: bool,
    p: &Face,
    (weight, italic): (u16, bool),
) -> FaceId {
    let mut by_first: Option<FaceId> = p.covers(first).then_some(p.id);
    let mut consider = |f: &Face| -> bool {
        if need.iter().all(|c| f.covers(*c)) {
            return true;
        }
        if by_first.is_none() && f.covers(first) {
            by_first = Some(f.id);
        }
        false
    };
    if emoji {
        if !system_scanned() {
            scan_system();
        }
        for id in emoji_faces() {
            if consider(&face(id)) {
                return id;
            }
        }
        if consider(p) {
            return p.id;
        }
    }
    let faces = all_faces();
    for f in faces.iter().filter(|f| f.info.origin == "bundled") {
        if consider(f) {
            return f.id;
        }
    }
    let serif = is_serif(&p.info.family);
    if !system_scanned() {
        scan_system();
    }
    for family in fallback_families(serif).iter() {
        let mut members: Vec<Arc<Face>> = family.iter().map(|id| face(*id)).collect();
        members.sort_by_key(|f| {
            (
                f.info.italic != italic,
                f.info.weight.abs_diff(weight),
                f.id,
            )
        });
        for f in &members {
            if consider(f) {
                return f.id;
            }
        }
    }
    by_first.unwrap_or(p.id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_family_falls_back_to_inter() {
        let unknown = resolve("No Such Font Family 123", "Regular");
        assert!(unknown.missing);
        assert_eq!(face(unknown.face).info.family, "Inter");
    }

    #[test]
    fn missing_glyphs_reports_uncovered_codepoints_and_passes_latin() {
        assert!(missing_glyphs("Hello, Gauge! 123\n\t", "Inter", "Regular").is_empty());
        // Permanently unassigned Unicode codepoint U+0378 is never mapped by any font cmap.
        let uncovered = missing_glyphs("OK \u{0378} \u{0378}", "Inter", "Regular");
        assert_eq!(uncovered, vec!['\u{0378}']);
    }

    #[test]
    fn register_project_fonts_scans_project_folders_and_ignores_missing() {
        let dir = tempfile::tempdir().unwrap();
        // Missing `.gauge/fonts` and `fonts` folders safely return 0.
        assert_eq!(register_project_fonts(dir.path()), 0);
        // Copy a bundled font under `fonts/` and verify registration walks cleanly without error.
        let fonts_dir = dir.path().join("fonts");
        std::fs::create_dir_all(&fonts_dir).unwrap();
        std::fs::write(fonts_dir.join("test_inter.ttf"), INTER_REGULAR).unwrap();
        // Repeated call on unchanged directory is deduplicated.
        let _first = register_project_fonts(dir.path());
        assert_eq!(register_project_fonts(dir.path()), 0);
    }
}
