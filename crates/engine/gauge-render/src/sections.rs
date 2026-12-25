//! A render's picture, encoded a stretch at a time and kept by what each
//! stretch's frames depend on, so that rendering again after an edit draws
//! and encodes only the stretches the edit touched and joins the rest as
//! they are.
//!
//! Frames kept on disk (`gauge_compose::disk`) spare the drawing and not the
//! encoding, which is most of a render of plain footage, and at four
//! megabytes a frame of 1080p they hold a minute and a half of it. A
//! stretch of H.264 is a thousandth of that, so a whole program stays.
//!
//! Where one stretch ends and the next begins is decided by the frames
//! themselves: by the numbers that say what each depends on
//! (`Compositor::frame_key`), which do not change when a frame moves along
//! the timeline. So a cut near the start of a program moves the stretches
//! after it and leaves them the same stretches.

use super::CacheFolder;
use sha2::{Digest, Sha256};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

/// The shortest stretch, in seconds: each is a file and an encoder of its
/// own, which cost more than they save under this.
const LEAST_SECONDS: f64 = 2.0;
/// Past the shortest, a stretch ends at one frame in this many seconds'
/// worth, so a stretch is about four seconds.
const EVERY_SECONDS: f64 = 2.0;
/// The longest stretch, in seconds: an edit to one frame of it draws and
/// encodes all of it again.
const MOST_SECONDS: f64 = 10.0;
/// How long a folder of another Gauge's stretches stays, unread, and a file
/// an encoder was stopped before finishing.
const STALE: Duration = Duration::from_secs(3 * 24 * 3600);
const DEFAULT_GIGABYTES: u64 = 10;

/// A stretch of a render's frames.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stretch {
    pub frames: Range<usize>,
    /// Whether every frame of it has a number for what it depends on. One
    /// that reads more than the document says, a LUT's file or another
    /// track, has none, and its stretch is encoded each time.
    pub keyed: bool,
}

/// How many frames the shortest stretch holds at `rate` frames a second. A
/// render with fewer is encoded whole.
pub fn least_frames(rate: f64) -> usize {
    ((LEAST_SECONDS * rate).round() as usize).max(LEAST_FRAMES)
}

/// No stretch is shorter than this many frames, however slow the rate. An
/// encoder that puts frames out of order holds a few back before the first
/// leaves it, and gives each file's frames times that allow for that; a file
/// of fewer frames than it holds back is timed as if it held none, and does
/// not join.
const LEAST_FRAMES: usize = 8;

/// The frames of a render as stretches, in order, where `keys` has each
/// frame's number and the render draws `rate` frames a second.
pub fn stretches(keys: &[Option<u64>], rate: f64) -> Vec<Stretch> {
    let frames = |seconds: f64| ((seconds * rate).round() as usize).max(1);
    let (least, every, most) = (
        least_frames(rate),
        frames(EVERY_SECONDS) as u64,
        frames(MOST_SECONDS).max(least_frames(rate)),
    );
    let mut stretches: Vec<Stretch> = Vec::new();
    let mut start = 0;
    for at in 1..=keys.len() {
        let length = at - start;
        let ends = match keys.get(at) {
            None => true,
            Some(next) => {
                next.is_some() != keys[at - 1].is_some()
                    || length >= most
                    // The frame decides, not where it falls, so that the same
                    // frames end a stretch wherever an edit has moved them.
                    || (length >= least && next.is_some_and(|key| key % every == 0))
            }
        };
        if ends {
            let keyed = keys[start].is_some();
            match stretches.last_mut() {
                // What is left at the end, or a few frames with no number among ones that have
                // one, is too short to be a file of its own: it goes with the stretch before
                // it, which is then kept only if both would be.
                Some(before) if length < least => {
                    before.frames.end = at;
                    before.keyed &= keyed;
                }
                _ => stretches.push(Stretch {
                    frames: start..at,
                    keyed,
                }),
            }
            start = at;
        }
    }
    // A short one at the very start goes with the one after it.
    if stretches.len() > 1 && stretches[0].frames.len() < least {
        let first = stretches.remove(0);
        stretches[0].frames.start = first.frames.start;
        stretches[0].keyed &= first.keyed;
    }
    stretches
}

/// The name a stretch is kept by: everything its file depends on. `encoded`
/// says how it is encoded, the same for every stretch of a render, and
/// `keys` what each of its frames is.
pub fn name(encoded: &[u8], keys: &[Option<u64>]) -> String {
    let mut hash = Sha256::new();
    hash.update((encoded.len() as u64).to_le_bytes());
    hash.update(encoded);
    for key in keys.iter().flatten() {
        hash.update(key.to_le_bytes());
    }
    hex::encode(&hash.finalize()[..16])
}

/// What renders have done with their stretches since this process started.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SectionStats {
    /// Stretches joined as they were kept, and the frames in them.
    pub kept: u64,
    pub kept_frames: u64,
    /// Stretches drawn and encoded, and the frames in them.
    pub encoded: u64,
    pub encoded_frames: u64,
    /// Renders whose sound was copied as it was kept, and renders that mixed and encoded it.
    pub sound_kept: u64,
    pub sound_mixed: u64,
    /// Of the renders that mixed it: the clips whose sound was read as it was kept decoded,
    /// and the clips decoded.
    pub sound_clips_kept: u64,
    pub sound_clips_decoded: u64,
    /// The pieces of encoded sound used as they were kept, and the pieces encoded.
    pub sound_pieces_kept: u64,
    pub sound_pieces_encoded: u64,
    /// Renders whose sound one encoder made from start to end, and of those the renders whose
    /// pieces had no frame to join at.
    pub sound_whole: u64,
    pub sound_unjoined: u64,
    /// Renders that gave up on stretches and encoded the picture whole.
    pub whole: u64,
}

/// [`SectionStats`] as it is counted: one count for each of its numbers.
struct Counts {
    kept: AtomicU64,
    kept_frames: AtomicU64,
    encoded: AtomicU64,
    encoded_frames: AtomicU64,
    sound_kept: AtomicU64,
    sound_mixed: AtomicU64,
    sound_clips_kept: AtomicU64,
    sound_clips_decoded: AtomicU64,
    sound_pieces_kept: AtomicU64,
    sound_pieces_encoded: AtomicU64,
    sound_whole: AtomicU64,
    sound_unjoined: AtomicU64,
    whole: AtomicU64,
}

/// What renders in this process have done, whichever of them did it: a render has nothing
/// of its own to count in, and what reads these (the benchmark, the tests) asks before and
/// after one.
static COUNTS: Counts = Counts {
    kept: AtomicU64::new(0),
    kept_frames: AtomicU64::new(0),
    encoded: AtomicU64::new(0),
    encoded_frames: AtomicU64::new(0),
    sound_kept: AtomicU64::new(0),
    sound_mixed: AtomicU64::new(0),
    sound_clips_kept: AtomicU64::new(0),
    sound_clips_decoded: AtomicU64::new(0),
    sound_pieces_kept: AtomicU64::new(0),
    sound_pieces_encoded: AtomicU64::new(0),
    sound_whole: AtomicU64::new(0),
    sound_unjoined: AtomicU64::new(0),
    whole: AtomicU64::new(0),
};

fn add(count: &AtomicU64, more: usize) {
    count.fetch_add(more as u64, Ordering::Relaxed);
}

/// What renders in this process have done with their stretches.
pub fn section_stats() -> SectionStats {
    let read = |count: &AtomicU64| count.load(Ordering::Relaxed);
    SectionStats {
        kept: read(&COUNTS.kept),
        kept_frames: read(&COUNTS.kept_frames),
        encoded: read(&COUNTS.encoded),
        encoded_frames: read(&COUNTS.encoded_frames),
        sound_kept: read(&COUNTS.sound_kept),
        sound_mixed: read(&COUNTS.sound_mixed),
        sound_clips_kept: read(&COUNTS.sound_clips_kept),
        sound_clips_decoded: read(&COUNTS.sound_clips_decoded),
        sound_pieces_kept: read(&COUNTS.sound_pieces_kept),
        sound_pieces_encoded: read(&COUNTS.sound_pieces_encoded),
        sound_whole: read(&COUNTS.sound_whole),
        sound_unjoined: read(&COUNTS.sound_unjoined),
        whole: read(&COUNTS.whole),
    }
}

pub fn count_sound(kept: bool) {
    add(
        if kept {
            &COUNTS.sound_kept
        } else {
            &COUNTS.sound_mixed
        },
        1,
    );
}

pub fn count_sound_clips(kept: usize, decoded: usize) {
    add(&COUNTS.sound_clips_kept, kept);
    add(&COUNTS.sound_clips_decoded, decoded);
}

pub fn count_sound_pieces(kept: usize, encoded: usize) {
    add(&COUNTS.sound_pieces_kept, kept);
    add(&COUNTS.sound_pieces_encoded, encoded);
}

pub fn count_sound_whole() {
    add(&COUNTS.sound_whole, 1);
}

pub fn count_sound_unjoined() {
    add(&COUNTS.sound_unjoined, 1);
}

pub fn count_kept(frames: usize) {
    add(&COUNTS.kept, 1);
    add(&COUNTS.kept_frames, frames);
}

pub fn count_encoded(frames: usize) {
    add(&COUNTS.encoded, 1);
    add(&COUNTS.encoded_frames, frames);
}

pub fn count_whole() {
    add(&COUNTS.whole, 1);
}

/// The folder stretches are kept in: `sections` in Gauge's cache folder
/// ([`gauge_paths::cache_dir`]), or `GAUGE_SECTION_CACHE`, which `off` turns into none.
fn default_folder() -> Option<PathBuf> {
    match std::env::var_os("GAUGE_SECTION_CACHE") {
        Some(value) if value == "off" || value == "0" || value.is_empty() => return None,
        Some(value) => return Some(PathBuf::from(value)),
        None => {}
    }
    gauge_paths::cache_dir().map(|folder| folder.join("sections"))
}

/// A folder of kept stretches: `<root>/<stamp>/<2 hex>/<32 hex>.<extension>`.
/// The stamp is the code that draws, so a new Gauge never joins what an older
/// one drew. A file is there whole or not at all: an encoder writes under
/// another name, in `<root>/<stamp>/making`, and the file is renamed when the
/// encoder ends well. Past a size limit the least recently joined go.
#[derive(Clone, Debug)]
pub struct Kept {
    root: PathBuf,
    folder: PathBuf,
    budget: u64,
}

/// A file an encoder is writing, unlike any other's.
static MAKING: AtomicU64 = AtomicU64::new(0);

impl Kept {
    /// The folder `cache` says, unless it is none or cannot be made.
    pub fn open(cache: &CacheFolder) -> Option<Self> {
        let gigabytes = std::env::var("GAUGE_SECTION_CACHE_GB")
            .ok()
            .and_then(|value| value.parse::<f64>().ok())
            .filter(|gigabytes| *gigabytes > 0.0)
            .unwrap_or(DEFAULT_GIGABYTES as f64);
        Self::at(
            &cache.folder(default_folder)?,
            gauge_compose::DRAW_STAMP,
            (gigabytes * (1u64 << 30) as f64) as u64,
        )
    }

    pub fn at(root: &Path, stamp: &str, budget: u64) -> Option<Self> {
        let folder = root.join(stamp);
        // A folder of its own that is a link would have what is made or kept there land where
        // it leads: then a render keeps no stretches, and makes nothing through it.
        for own in [folder.clone(), folder.join("making")] {
            std::fs::create_dir_all(&own).ok()?;
            if !gauge_paths::is_own_folder(&own) {
                return None;
            }
        }
        Some(Self {
            root: root.to_owned(),
            folder,
            budget,
        })
    }

    fn path(&self, name: &str, extension: &str) -> PathBuf {
        self.folder
            .join(&name[..2])
            .join(format!("{name}.{extension}"))
    }

    /// The stretch kept as `name`, if it is, marked as just read.
    pub fn find(&self, name: &str, extension: &str) -> Option<PathBuf> {
        let path = self.path(name, extension);
        let file = std::fs::File::options().append(true).open(&path).ok()?;
        // Unmarked, it is only put out sooner by [`Self::tidy`].
        let _ = file.set_modified(SystemTime::now());
        Some(path)
    }

    /// A file for an encoder to write, with `extension`. The encoder opens it by name: one left
    /// at that name, a link among them, goes first, so nothing is written through it.
    pub fn making(&self, extension: &str) -> PathBuf {
        let path = self.folder.join("making").join(format!(
            "{}-{}.{extension}",
            std::process::id(),
            MAKING.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_file(&path);
        path
    }

    /// Keep what an encoder wrote to `made` as `name`.
    pub fn keep(&self, made: &Path, name: &str, extension: &str) -> std::io::Result<PathBuf> {
        let path = self.path(name, extension);
        let shard = path
            .parent()
            .expect("`path` joins a file name onto a folder of the stretches");
        std::fs::create_dir_all(shard)?;
        // A folder on its way that is a link would have the stretch land where it leads; a
        // rename replaces a link at the name itself.
        if !gauge_paths::is_own_folder(shard) || !gauge_paths::is_own_folder(&self.folder) {
            return Err(std::io::Error::other(format!(
                "{} is a link, not a folder of the stretches",
                shard.display()
            )));
        }
        std::fs::rename(made, &path)?;
        Ok(path)
    }

    /// Whether something is kept as `name`, without marking it as read.
    pub fn has(&self, name: &str, extension: &str) -> bool {
        self.path(name, extension).is_file()
    }

    /// Where an encoder writes, and a render keeps what it makes for itself while it runs:
    /// what is left there once it is stale goes when the folder is tidied.
    fn making_folder(&self) -> PathBuf {
        self.folder.join("making")
    }

    /// Put out the least recently joined stretches past the size limit, but
    /// none of `joined`, which a render has just used; and what older Gauges
    /// and stopped encoders left behind. Only what a Gauge writes goes: a folder named by a
    /// stamp, and in it only a stretch's or an encoder's file
    /// ([`gauge_compose::remove_stamped`]). The folder may be one a variable moved anywhere, and
    /// anything else in it stays, whatever its age.
    pub fn tidy(&self, joined: &[PathBuf]) {
        let old = stale;
        for other in listed(&self.root) {
            let stamped = other
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(gauge_compose::is_stamp);
            if other != self.folder && stamped && old(&other) {
                // Tidying is best effort: what stays is tried again by the next render.
                gauge_compose::remove_stamped(&other);
            }
        }
        let mut files = Vec::new();
        for folder in listed(&self.folder) {
            let Some(shard) = folder.file_name().and_then(|name| name.to_str()) else {
                continue;
            };
            let making = shard == "making";
            if !gauge_paths::is_own_folder(&folder) {
                continue;
            }
            for file in listed(&folder) {
                let named = file
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| {
                        if making {
                            gauge_compose::is_making_file(name)
                        } else {
                            gauge_compose::is_kept_file(shard, name)
                        }
                    });
                if !named {
                    continue;
                }
                if making {
                    if old(&file) {
                        // Tidying is best effort: what stays is tried again by the next render.
                        let _ = std::fs::remove_file(&file);
                    }
                } else if let Ok(data) = std::fs::metadata(&file) {
                    let read = data.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                    files.push((read, data.len(), file));
                }
            }
        }
        let mut held: u64 = files.iter().map(|(_, size, _)| size).sum();
        if held <= self.budget {
            return;
        }
        files.sort();
        for (_, size, file) in files {
            if held <= self.budget / 10 * 9 {
                break;
            }
            if !joined.contains(&file) && std::fs::remove_file(&file).is_ok() {
                held -= size;
            }
        }
    }
}

/// Whether `path` was last changed longer ago than [`STALE`].
fn stale(path: &Path) -> bool {
    std::fs::metadata(path)
        .and_then(|data| data.modified())
        .ok()
        .and_then(|modified| modified.elapsed().ok())
        .is_some_and(|age| age > STALE)
}

fn listed(folder: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(folder)
        .map(|entries| entries.flatten().map(|entry| entry.path()).collect())
        .unwrap_or_default()
}

/// A folder for the files a render writes for itself, a program's mixed sound and the media's
/// decoded sound, which go when it is done with them: beside what `cache` keeps, where it
/// keeps anything, and `sound` in Gauge's cache folder otherwise; `None` where neither can be
/// made. They are as large as an hour of sound is, 1.4 GB, more than a system's temporary
/// folder holds where it is memory. What a stopped render left goes once it is stale: tidied
/// with the rest of what is kept, or here.
pub fn scratch_folder(cache: &CacheFolder) -> Option<PathBuf> {
    if let Some(kept) = Kept::open(cache) {
        return Some(kept.making_folder());
    }
    let folder = gauge_paths::cache_dir()?.join("sound");
    std::fs::create_dir_all(&folder).ok()?;
    for file in listed(&folder) {
        let ours = file
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with("gauge-"));
        if ours && stale(&file) {
            // Best effort: what stays is tried again by the next render.
            let _ = std::fs::remove_file(&file);
        }
    }
    Some(folder)
}

/// How renders and the sound made for them in this process have decoded media's sound for the
/// mixer, a block of ten seconds at a time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SoundDecodes {
    /// Decodes of a file from its start, each an FFmpeg, and the blocks read from them.
    pub streams: u64,
    pub streamed: u64,
    /// Blocks decoded on their own, each an FFmpeg.
    pub sought: u64,
    /// The decodes from a start running now, and the most that ever ran at once.
    pub open: u64,
    pub most_open: u64,
    /// Where nothing is kept, the scratch files made for decoded sound, one for each file
    /// decoded from its start that has blocks to keep, and the bytes written to them.
    pub scratch_files: u64,
    pub scratch_bytes: u64,
}

static SCRATCH_FILES: AtomicU64 = AtomicU64::new(0);
static SCRATCH_BYTES: AtomicU64 = AtomicU64::new(0);
static STREAMS: AtomicU64 = AtomicU64::new(0);
static STREAMED: AtomicU64 = AtomicU64::new(0);
static SOUGHT: AtomicU64 = AtomicU64::new(0);
static OPEN: AtomicU64 = AtomicU64::new(0);
static MOST_OPEN: AtomicU64 = AtomicU64::new(0);

/// [`SoundDecodes`] so far.
pub fn sound_decodes() -> SoundDecodes {
    SoundDecodes {
        streams: STREAMS.load(Ordering::Relaxed),
        streamed: STREAMED.load(Ordering::Relaxed),
        sought: SOUGHT.load(Ordering::Relaxed),
        open: OPEN.load(Ordering::Relaxed),
        most_open: MOST_OPEN.load(Ordering::Relaxed),
        scratch_files: SCRATCH_FILES.load(Ordering::Relaxed),
        scratch_bytes: SCRATCH_BYTES.load(Ordering::Relaxed),
    }
}

pub(crate) fn count_stream_opened() {
    STREAMS.fetch_add(1, Ordering::Relaxed);
    let open = OPEN.fetch_add(1, Ordering::Relaxed) + 1;
    MOST_OPEN.fetch_max(open, Ordering::Relaxed);
}

pub(crate) fn count_stream_closed() {
    OPEN.fetch_sub(1, Ordering::Relaxed);
}

pub(crate) fn count_streamed() {
    STREAMED.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn count_sought() {
    SOUGHT.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn count_scratch(files: u64, bytes: u64) {
    SCRATCH_FILES.fetch_add(files, Ordering::Relaxed);
    SCRATCH_BYTES.fetch_add(bytes, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers for `count` frames that come out the same every time.
    fn keys(count: usize, seed: u64) -> Vec<Option<u64>> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                Some(state)
            })
            .collect()
    }

    #[test]
    fn an_edit_changes_the_stretches_around_it_and_no_others() {
        let before = keys(24 * 300, 11);
        let names = |keys: &[Option<u64>]| -> Vec<String> {
            stretches(keys, 24.0)
                .into_iter()
                .map(|stretch| name(b"h264", &keys[stretch.frames]))
                .collect()
        };
        let kept = names(&before);
        // Two seconds cut out a minute in: what follows moves, and is the same.
        let mut cut = before.clone();
        cut.drain(24 * 60..24 * 62);
        let after = names(&cut);
        let lost = kept.iter().filter(|name| !after.contains(name)).count();
        assert!((1..=3).contains(&lost), "{lost} of {}", kept.len());
        // Five seconds drawn another way: the stretches they are in, and no more.
        let mut graded = before.clone();
        graded.splice(24 * 100..24 * 105, keys(24 * 5, 99));
        let after = names(&graded);
        let lost = kept.iter().filter(|name| !after.contains(name)).count();
        assert!((1..=5).contains(&lost), "{lost} of {}", kept.len());
        // Another encoding is other files.
        let other: Vec<String> = stretches(&before, 24.0)
            .into_iter()
            .map(|stretch| name(b"prores", &before[stretch.frames]))
            .collect();
        assert!(other.iter().all(|name| !kept.contains(name)));
    }
}
