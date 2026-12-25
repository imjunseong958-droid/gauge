//! Frames kept on disk by what they depend on, between sessions and renders.
//!
//! A frame is a file named for its key, `<folder>/<stamp>/<2 hex>/<32 hex>`, compressed with LZ4. The
//! key is everything the frame depends on (`Drawing::frame_key`), footage files' sizes and times
//! among them, so a changed document or file never reads stale pixels: its keys simply change. The
//! stamp is the code that draws (`build.rs`), so neither does a new Gauge. Each file ends up whole or
//! not at all, written under another name and renamed, and one that does not read back as written
//! is deleted and drawn again, so any number of processes can share a folder. Writing goes on behind
//! the drawing, and when it falls behind a frame is dropped rather than making drawing wait. Past a
//! size limit the least recently used go.
//!
//! The folder may be one a variable moved anywhere, a person's own among them. What is taken
//! away is only what has the form of what Gauge writes ([`remove_stamped`]): a folder of another
//! Gauge's frames by its stamp's name, and in it only files by a key's name in folders of two hex
//! digits. Anything else there stays, whatever its age.

use crate::Frame;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, SystemTime};

const MAGIC: &[u8; 4] = b"KRFF";
const HEADER: usize = 4 + 4 + 4 + 1 + 8;
/// Frames waiting to be written before more are dropped.
const QUEUE: usize = 48;
/// How many threads compress and write.
const WRITERS: usize = 2;
/// How long a folder of another Gauge's frames stays, unread, before it goes.
const STALE: Duration = Duration::from_secs(3 * 24 * 3600);
const DEFAULT_GIGABYTES: u64 = 10;

/// What a folder of frames has done since this process opened it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub writes: u64,
    pub dropped: u64,
    pub damaged: u64,
    pub evicted: u64,
}

/// Encoded pixel layout stored in one on-disk frame cache entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum DiskFormat {
    Rgba8 = 0,
    Rgba16 = 1,
    Yuv420p = 2,
    Yuv420p10 = 3,
}

impl DiskFormat {
    fn from_deep(deep: bool) -> Self {
        if deep {
            Self::Rgba16
        } else {
            Self::Rgba8
        }
    }

    fn tag(self) -> u8 {
        self as u8
    }

    fn suffix(self) -> &'static str {
        match self {
            Self::Rgba8 => "",
            Self::Rgba16 => "d",
            Self::Yuv420p => "y",
            Self::Yuv420p10 => "p",
        }
    }

    fn expected_len(self, width: u32, height: u32) -> usize {
        let (w, h) = (width as usize, height as usize);
        match self {
            Self::Rgba8 => w * h * 4,
            Self::Rgba16 => w * h * 8,
            Self::Yuv420p => w * h + 2 * w.div_ceil(2) * h.div_ceil(2),
            Self::Yuv420p10 => (w * h + 2 * w.div_ceil(2) * h.div_ceil(2)) * 2,
        }
    }
}

struct Job {
    key: u128,
    format: DiskFormat,
    frame: Arc<Frame>,
}

pub(crate) struct DiskFrames {
    folder: PathBuf,
    queue: SyncSender<Job>,
    /// Frames asked to be written and not yet.
    pending: Arc<AtomicU64>,
    hits: AtomicU64,
    misses: AtomicU64,
    writes: Arc<AtomicU64>,
    dropped: AtomicU64,
    damaged: AtomicU64,
    evicted: Arc<AtomicU64>,
}

fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xCBF2_9CE4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01B3)
    })
}

fn encode(frame: &Frame, format: DiskFormat) -> Vec<u8> {
    let packed = lz4_flex::compress_prepend_size(&frame.rgba);
    let mut out = Vec::with_capacity(HEADER + packed.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&frame.width.to_le_bytes());
    out.extend_from_slice(&frame.height.to_le_bytes());
    out.push(format.tag());
    out.extend_from_slice(&checksum(&packed).to_le_bytes());
    out.extend_from_slice(&packed);
    out
}

/// The frame in `bytes`, unless they are not what [`encode`] wrote.
fn decode(bytes: &[u8], format: DiskFormat) -> Option<Frame> {
    if bytes.len() < HEADER || &bytes[..4] != MAGIC || bytes[12] != format.tag() {
        return None;
    }
    let word =
        |at: usize| u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
    let (width, height) = (word(4), word(8));
    let mut stored = [0u8; 8];
    stored.copy_from_slice(&bytes[13..21]);
    let packed = &bytes[HEADER..];
    if checksum(packed) != u64::from_le_bytes(stored) {
        return None;
    }
    let rgba = lz4_flex::decompress_size_prepended(packed).ok()?;
    (rgba.len() == format.expected_len(width, height)).then_some(Frame {
        width,
        height,
        rgba,
    })
}

/// Whether `name` has the form of a stamp of the code that draws ([`crate::DRAW_STAMP`]):
/// sixteen lowercase hex digits. A folder of a cache's of another name is none a Gauge made.
pub fn is_stamp(name: &str) -> bool {
    name.len() == 16 && is_hex(name)
}

fn is_hex(text: &str) -> bool {
    text.bytes()
        .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// Whether a file named `name`, in the folder `shard` of a stamped folder, is one a Gauge writes
/// there: in a folder of two hex digits, by a key of 32 hex digits and what a frame or a
/// stretch adds to it (a format's letter, an extension, or the name it is written under first,
/// `.<key>….new` or `<key>….partial`).
pub fn is_kept_file(shard: &str, name: &str) -> bool {
    let name = name.strip_prefix('.').unwrap_or(name);
    shard.len() == 2
        && is_hex(shard)
        && name.len() >= 32
        && name.is_char_boundary(32)
        && is_hex(&name[..32])
        && name[..2] == *shard
        && name[32..]
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-'))
}

/// Whether a file named `name` in `making` is one an encoder of a Gauge writes there:
/// `<process>-<count>.<extension>`.
pub fn is_making_file(name: &str) -> bool {
    let Some((stem, extension)) = name.split_once('.') else {
        return false;
    };
    let Some((process, count)) = stem.split_once('-') else {
        return false;
    };
    [process, count]
        .iter()
        .all(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()))
        && !extension.is_empty()
        && extension.bytes().all(|byte| byte.is_ascii_alphanumeric())
}

/// Take away a folder a Gauge kept its frames or stretches in, `stamped` (named by a stamp,
/// [`is_stamp`]): each file in it of a name Gauge gives one there ([`is_kept_file`], and in
/// `making` an encoder's), then each folder left empty. A file of any other name, a link, a
/// folder of any other name, and so the folders that hold one, stay: a cache's folder moved onto
/// a person's own is never emptied of what Gauge did not write. Best effort: what stays is tried
/// again by the next Gauge.
pub fn remove_stamped(stamped: &Path) {
    if !stamped
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(is_stamp)
        || !gauge_paths::is_own_folder(stamped)
    {
        return;
    }
    for shard in std::fs::read_dir(stamped).into_iter().flatten().flatten() {
        let shard_path = shard.path();
        let Some(shard_name) = shard.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if !gauge_paths::is_own_folder(&shard_path) {
            continue;
        }
        let making = shard_name == "making";
        for file in std::fs::read_dir(&shard_path)
            .into_iter()
            .flatten()
            .flatten()
        {
            let ours = file.file_name().to_str().is_some_and(|name| {
                if making {
                    is_making_file(name)
                } else {
                    is_kept_file(&shard_name, name)
                }
            });
            if ours && file.file_type().is_ok_and(|kind| kind.is_file()) {
                let _ = std::fs::remove_file(file.path());
            }
        }
        let _ = std::fs::remove_dir(&shard_path);
    }
    let _ = std::fs::remove_dir(stamped);
}

/// The files a Gauge keeps in `folder`, a stamped folder: only those by a name it gives one
/// ([`is_kept_file`]), in folders of their own, not links.
fn files_under(folder: &Path) -> Vec<(PathBuf, u64, SystemTime)> {
    let mut found = Vec::new();
    let Ok(shards) = std::fs::read_dir(folder) else {
        return found;
    };
    for shard in shards.flatten() {
        let Some(shard_name) = shard.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if !gauge_paths::is_own_folder(&shard.path()) {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(shard.path()) else {
            continue;
        };
        for entry in entries.flatten() {
            let ours = entry
                .file_name()
                .to_str()
                .is_some_and(|name| is_kept_file(&shard_name, name));
            if !ours {
                continue;
            }
            if let Ok(metadata) = entry.metadata()
                && metadata.is_file()
            {
                let used = metadata.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                found.push((entry.path(), metadata.len(), used));
            }
        }
    }
    found
}

/// The default folder for frames: `frames` in Gauge's cache folder ([`gauge_paths::cache_dir`]), or
/// `GAUGE_FRAME_CACHE`, which `off` turns them off. `None` when frames are off or there is nowhere to
/// put them.
pub fn default_frame_folder() -> Option<PathBuf> {
    match std::env::var_os("GAUGE_FRAME_CACHE") {
        Some(value) if value == "off" || value == "0" || value.is_empty() => return None,
        Some(value) => return Some(PathBuf::from(value)),
        None => {}
    }
    gauge_paths::cache_dir().map(|folder| folder.join("frames"))
}

/// What `folder` has done since this process opened it; nothing if it has not.
pub fn frame_cache_stats(folder: &Path) -> FrameCacheStats {
    opened()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(folder)
        .map_or_else(FrameCacheStats::default, |frames| frames.stats())
}

fn opened() -> &'static Mutex<HashMap<PathBuf, Arc<DiskFrames>>> {
    static OPENED: OnceLock<Mutex<HashMap<PathBuf, Arc<DiskFrames>>>> = OnceLock::new();
    OPENED.get_or_init(Default::default)
}

/// The frames in `folder`, shared by every compositor in this process.
pub(crate) fn open(folder: &Path) -> Arc<DiskFrames> {
    let mut opened = opened().lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(frames) = opened.get(folder) {
        return frames.clone();
    }
    let gigabytes = std::env::var("GAUGE_FRAME_CACHE_GB")
        .ok()
        .and_then(|text| text.parse().ok())
        .unwrap_or(DEFAULT_GIGABYTES);
    let frames = Arc::new(DiskFrames::new(
        folder,
        env!("GAUGE_DRAW_STAMP"),
        gigabytes << 30,
    ));
    opened.insert(folder.to_owned(), frames.clone());
    frames
}

impl DiskFrames {
    fn new(root: &Path, stamp: &str, budget: u64) -> Self {
        let folder = root.join(stamp);
        let (queue, jobs) = sync_channel(QUEUE);
        let jobs = Arc::new(Mutex::new(jobs));
        let total = Arc::new(AtomicU64::new(0));
        let writes = Arc::new(AtomicU64::new(0));
        let evicted = Arc::new(AtomicU64::new(0));
        let evicting = Arc::new(Mutex::new(()));
        let pending = Arc::new(AtomicU64::new(0));
        let writer = || Writer {
            jobs: jobs.clone(),
            folder: folder.clone(),
            budget,
            total: total.clone(),
            writes: writes.clone(),
            evicted: evicted.clone(),
            evicting: evicting.clone(),
            pending: pending.clone(),
        };
        let first = writer();
        let others: Vec<Writer> = (1..WRITERS).map(|_| writer()).collect();
        let (root, stamp) = (root.to_owned(), stamp.to_owned());
        start_writer(0, move || {
            // Before anyone writes: a frame written during the count might be counted as well,
            // and a count too high sends frames away that fit.
            first.count();
            for (index, other) in (1..).zip(others) {
                start_writer(index, move || other.run());
            }
            first.tidy(&root, &stamp);
            first.run();
        });
        Self {
            folder,
            queue,
            pending,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            writes,
            dropped: AtomicU64::new(0),
            damaged: AtomicU64::new(0),
            evicted,
        }
    }

    fn path(folder: &Path, key: u128, format: DiskFormat) -> PathBuf {
        let name = format!("{key:032x}{}", format.suffix());
        folder.join(&name[..2]).join(name)
    }

    /// The frame kept under `key`, which then counts as just used.
    pub fn get(&self, key: u128, deep: bool) -> Option<Frame> {
        self.get_as(key, DiskFormat::from_deep(deep))
    }

    /// The frame kept under `key` with encoded `format`, which then counts as just used.
    pub fn get_as(&self, key: u128, format: DiskFormat) -> Option<Frame> {
        let path = Self::path(&self.folder, key, format);
        let Ok(bytes) = std::fs::read(&path) else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        match decode(&bytes, format) {
            Some(frame) => {
                self.hits.fetch_add(1, Ordering::Relaxed);
                if let Ok(file) = std::fs::File::options().write(true).open(&path) {
                    // Only the order of eviction goes by it: untouched, it goes a little sooner.
                    let _ = file.set_modified(SystemTime::now());
                }
                Some(frame)
            }
            None => {
                self.damaged.fetch_add(1, Ordering::Relaxed);
                self.misses.fetch_add(1, Ordering::Relaxed);
                // Left there, it is a miss each time it is asked for, and the frame is drawn.
                let _ = std::fs::remove_file(&path);
                None
            }
        }
    }

    /// Keep `frame` under `key`, soon, or not at all if writing has fallen behind.
    pub fn put(&self, key: u128, deep: bool, frame: Frame) {
        self.put_as_shared(key, DiskFormat::from_deep(deep), Arc::new(frame));
    }

    /// Keep `frame` under `key` with encoded `format`.
    pub fn put_as(&self, key: u128, format: DiskFormat, frame: Frame) {
        self.put_as_shared(key, format, Arc::new(frame));
    }

    /// Keep a shared `frame` under `key` with encoded `format` without re-cloning pixel bytes.
    pub fn put_as_shared(&self, key: u128, format: DiskFormat, frame: Arc<Frame>) {
        self.pending.fetch_add(1, Ordering::SeqCst);
        if let Err(error) = self.queue.try_send(Job { key, format, frame }) {
            self.pending.fetch_sub(1, Ordering::SeqCst);
            if matches!(error, TrySendError::Full(_)) {
                self.dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Wait for what has been asked to be written.
    pub fn flush(&self) {
        while self.pending.load(Ordering::SeqCst) > 0 {
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    pub fn stats(&self) -> FrameCacheStats {
        FrameCacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            writes: self.writes.load(Ordering::Relaxed),
            dropped: self.dropped.load(Ordering::Relaxed),
            damaged: self.damaged.load(Ordering::Relaxed),
            evicted: self.evicted.load(Ordering::Relaxed),
        }
    }
}

fn start_writer(index: usize, work: impl FnOnce() + Send + 'static) {
    if let Err(error) = std::thread::Builder::new()
        .name(format!("gauge-frames-{index}"))
        .spawn(work)
    {
        log::warn!("frame cache writer {index} did not start: {error}");
    }
}

struct Writer {
    jobs: Arc<Mutex<Receiver<Job>>>,
    folder: PathBuf,
    budget: u64,
    total: Arc<AtomicU64>,
    writes: Arc<AtomicU64>,
    evicted: Arc<AtomicU64>,
    /// Keeps eviction to one writer at a time.
    evicting: Arc<Mutex<()>>,
    pending: Arc<AtomicU64>,
}

impl Writer {
    /// Count what is there.
    fn count(&self) {
        let here: u64 = files_under(&self.folder).iter().map(|file| file.1).sum();
        self.total.fetch_add(here, Ordering::Relaxed);
    }

    /// Let another Gauge's frames go once nothing has read them for a while: only a folder named
    /// by a stamp, and in it only what a Gauge writes ([`remove_stamped`]).
    fn tidy(&self, root: &Path, stamp: &str) {
        let Ok(entries) = std::fs::read_dir(root) else {
            return;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            if name == stamp || !is_stamp(name) {
                continue;
            }
            let newest = files_under(&entry.path())
                .iter()
                .map(|file| file.2)
                .max()
                .unwrap_or(SystemTime::UNIX_EPOCH);
            if newest.elapsed().is_ok_and(|age| age > STALE) {
                // Another Gauge may be tidying too; what is left goes when one next starts.
                remove_stamped(&entry.path());
            }
        }
    }

    fn run(&self) {
        loop {
            let job = self
                .jobs
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .recv();
            let Ok(job) = job else {
                return;
            };
            self.write(job.key, job.format, &job.frame);
            self.pending.fetch_sub(1, Ordering::SeqCst);
        }
    }

    fn write(&self, key: u128, format: DiskFormat, frame: &Frame) {
        let path = DiskFrames::path(&self.folder, key, format);
        if path.is_file() {
            return;
        }
        let Some(shard) = path.parent() else {
            return;
        };
        if std::fs::create_dir_all(shard).is_err() {
            return;
        }
        // A folder on its way that is a link would have the frame land where it leads.
        if !gauge_paths::is_own_folder(shard) || !gauge_paths::is_own_folder(&self.folder) {
            return;
        }
        let bytes = encode(frame, format);
        // Made new beside and renamed: a link at its name is replaced, never written through.
        if gauge_paths::write_replacing(&path, &bytes).is_err() {
            return;
        }
        self.writes.fetch_add(1, Ordering::Relaxed);
        let total =
            self.total.fetch_add(bytes.len() as u64, Ordering::Relaxed) + bytes.len() as u64;
        if total > self.budget {
            self.evict();
        }
    }

    /// Delete the least recently used down to nine tenths of the budget, going by what is really
    /// there, since other processes write here too.
    fn evict(&self) {
        let Ok(_alone) = self.evicting.try_lock() else {
            return;
        };
        let mut files = files_under(&self.folder);
        files.sort_by_key(|file| file.2);
        let mut total: u64 = files.iter().map(|file| file.1).sum();
        let goal = self.budget / 10 * 9;
        for (path, bytes, _) in files {
            if total <= goal {
                break;
            }
            if std::fs::remove_file(path).is_ok() {
                total -= bytes;
                self.evicted.fetch_add(1, Ordering::Relaxed);
            }
        }
        self.total.store(total, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(seed: u8, width: u32, height: u32, deep: bool) -> Frame {
        let size = width as usize * height as usize * if deep { 8 } else { 4 };
        Frame {
            width,
            height,
            rgba: (0..size)
                .map(|i| (i as u8).wrapping_mul(seed).wrapping_add(seed))
                .collect(),
        }
    }

    #[test]
    fn a_damaged_file_is_a_miss_and_goes() {
        let dir = tempfile::tempdir().expect("a folder");
        let frames = DiskFrames::new(dir.path(), "stamp", 1 << 30);
        for (index, damage) in [
            // A bit flipped in the picture.
            (
                1u128,
                Box::new(|bytes: &mut Vec<u8>| {
                    let last = bytes.len() - 1;
                    bytes[last] ^= 1;
                }) as Box<dyn Fn(&mut Vec<u8>)>,
            ),
            // Cut short.
            (
                2,
                Box::new(|bytes: &mut Vec<u8>| bytes.truncate(bytes.len() / 2)),
            ),
            // Not a frame at all.
            (3, Box::new(|bytes: &mut Vec<u8>| *bytes = vec![0; 7])),
        ] {
            frames.put(index, false, frame(9, 32, 18, false));
            frames.flush();
            let path = DiskFrames::path(&frames.folder, index, DiskFormat::Rgba8);
            let mut bytes = std::fs::read(&path).expect("written");
            damage(&mut bytes);
            std::fs::write(&path, bytes).expect("damaged");
            assert_eq!(frames.get(index, false), None);
            assert!(!path.exists(), "the damaged file stays");
        }
        assert_eq!(frames.stats().damaged, 3);
    }

    #[test]
    fn a_full_queue_drops_rather_than_waits() {
        let dir = tempfile::tempdir().expect("a folder");
        let frames = DiskFrames::new(dir.path(), "stamp", 1 << 40);
        // Far more than the queue holds, in no time at all.
        let many = frame(3, 128, 128, false);
        for key in 0..2_000u128 {
            frames.put(key, false, many.clone());
        }
        frames.flush();
        let stats = frames.stats();
        assert!(stats.dropped > 0, "{stats:?}");
        assert_eq!(stats.writes + stats.dropped, 2_000, "{stats:?}");
    }
}
