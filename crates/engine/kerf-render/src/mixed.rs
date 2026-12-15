//! A render's sound as `kerf_audio` mixes it: the same mix playback plays and audio-reactive
//! pictures read, written as stereo floats for FFmpeg to encode.
//!
//! The mixer reads media through a [`Library`]. Here FFmpeg decodes each file's first sound
//! [`BLOCK`] frames at a time, as stereo floats at the mix's rate, and each block is kept beside
//! the render's stretches, named by the FFmpeg that decoded it, the file as it is now, and where
//! the block is. A block is the samples decoding the whole file has there ([`Decoding`]).
//! FFmpeg's own seek lands near a block, not on it: into AAC it starts up to a frame (about 1024
//! samples) off, by an amount that changes along the file. So where a file's times are exact, a
//! block is decoded from [`BEFORE`] it, with the file's own times kept, and cut where its times
//! say (see [`block_filters`]); where they are not, the file is decoded from its start, on as the
//! mix reads on, and what it passes on the way that the program reads too is kept, so that
//! nothing is decoded from the start twice ([`Program::reads`]). What the mixer reads is decoded
//! when it is first read, so nothing the mix needs (a grain reaching back, a nested sequence
//! mixed from before where it is heard) can be missed.
//!
//! The sound is the file's first sound stream, as playback plays it.

use crate::sections::{self, Kept};
use kerf_audio::{Library, Mixer, Program, Reader, CHANNELS, RATE};
use kerf_media::error::{EngineError, Result};
use kerf_media::ffmpeg_encode::{ffmpeg_version, finished_well};
use kerf_media::process::ffmpeg::secs;
use kerf_media::process::ffmpeg::{
    hidden_command, probe_timeout, resolve_ffmpeg_bin, resolve_ffprobe_bin,
    run_allow_failure_timeout,
};
use kerf_media::process::sidecar::{self, CancellationToken, Sidecar};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

/// Frames of a file decoded at once: ten seconds.
const BLOCK: i64 = 480_000;
/// How far before a block FFmpeg is asked to seek: one second, more than an AAC frame or a
/// keyframe-less stretch of most files reaches, and long enough for a resampler to settle.
const BEFORE: i64 = 48_000;
/// A twenty-fifth of a second, in frames: a whole number of samples at 48 kHz, 44.1 kHz and every
/// other rate media commonly has, all multiples of 25 Hz.
const GRID: i64 = 1_920;
/// Blocks held in memory at once, besides those a reader is on: about 120 MB. Only blocks read
/// are held; those a decode from a file's start passes are kept on disk, so that one file read
/// on does not put out another's.
const HELD: usize = 32;
/// Decodes from a file's start running at once that no clip reads now: starting another stops
/// one of them ([`Decodes::make_room`]). Decodes clips read are stopped for another only past
/// [`CEILING`].
const STREAMS: usize = 8;
/// Decodes from a file's start running at once, clips reading them or not. Each is an FFmpeg,
/// two pipes and two threads: 64 of them hold 128 descriptors, half the 256 a process may open
/// by default on macOS, which leaves room for the render's encoders, its scratch files and the
/// files clips read. Past it, or where the system refuses another process, the decode read
/// least lately is first read on to keep what the program still reads of it, and stopped.
const CEILING: usize = 64;
/// [`CEILING`], or what a test set instead.
static CEILING_SET: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(CEILING);

/// Run no more than `ceiling` decodes from a file's start at once, in place of [`CEILING`], for
/// a test to reach it with few files; `None` for [`CEILING`] again.
#[doc(hidden)]
pub fn set_decode_ceiling(ceiling: Option<usize>) {
    CEILING_SET.store(ceiling.unwrap_or(CEILING).max(1), Ordering::Relaxed);
}
/// How far around what the program reads of a file a decode from its start keeps the blocks it
/// passes: a second, more than an effect looks ahead or a grain reaches back.
const MARGIN: i64 = 48_000;
/// How often what stops a decode looks for a cancel.
const WATCH: Duration = Duration::from_millis(20);
/// How long FFprobe is given to say what a media file holds, unless `KERF_MEDIA_PROBE_TIMEOUT_MS`
/// says: ten minutes. Not the seconds a capability probe gets ([`probe_timeout`]): a disk that
/// spins up, a network share or a file a cloud folder fetches first is slow to open. A cancel
/// stops it sooner.
const MEDIA_PROBE: Duration = Duration::from_secs(600);
/// Frames mixed at a time.
const CHUNK: usize = 1 << 16;
/// What changes whenever the mixer would mix the same program otherwise; part of the name the
/// sound of a render is kept by.
pub(crate) const MIXER: &str = "kerf-audio 2";
/// What changes whenever a file would be decoded into other samples; part of the names blocks
/// and a render's sound are kept by.
pub(crate) const DECODE: &str = "decode 4";
/// The filters every decode ends with: stereo floats at the mix's rate.
const MIX_FORMAT: &str = "aformat=sample_fmts=flt:sample_rates=48000:channel_layouts=stereo";

/// How a file's sound is decoded into blocks. Either way a block is the samples a decode of
/// the whole file from its start has there, after as much silence as the file's sound starts
/// after the file does: when it is heard, as playback times it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Decoding {
    /// Each block on its own, sought ([`block_filters`]): where that lands on the same samples
    /// (measured to the bit on MP4 and MOV), which is where the sound starts with the file, each
    /// of its timestamps is a whole sample, and its rate meets the mix's on [`GRID`].
    Sought,
    /// One decode from the file's start, read on as the mix reads on, after `lead` frames of
    /// silence. Timestamps coarser than a sample (Matroska and WebM keep milliseconds) put a
    /// sought block off by as much as they are, a sound that starts late puts the first block
    /// off by that, and a rate off the grid resamples each block a fraction of a sample apart.
    Streamed { lead: i64 },
}

/// A file being decoded from its start, as far as `next`, the block it reads next.
struct Stream {
    path: String,
    decoding: Decoding,
    sidecar: Sidecar,
    out: std::io::BufReader<std::process::ChildStdout>,
    stderr: Option<std::thread::JoinHandle<String>>,
    next: i64,
    /// Frames of silence before the file's sound still to give.
    lead: i64,
    /// When it was read last, counted in reads of any stream.
    last: u64,
    /// Set once it is dropped, for what stops it on a cancel to end with it.
    gone: Arc<AtomicBool>,
}

/// The blocks kept where nothing is kept: one file for every media file's, each block added at
/// its end, held open for as long as the decodes are. So it costs one descriptor however many
/// files are read, what tidies the folder cannot take it from them, and a file system that does
/// not leave gaps sparse writes nothing it need not.
struct Scratch {
    file: tempfile::NamedTempFile,
    /// The blocks in it, by the identity of the file each is of and where in it: where each
    /// starts, and how many samples it is.
    blocks: HashMap<(String, i64), (u64, usize)>,
    /// Where the blocks in it end, and how long the file is.
    end: u64,
    size: u64,
}

/// Media files' sound for the mixer, decoded by FFmpeg a block at a time.
pub(crate) struct Decodes {
    kept: Option<Kept>,
    /// The folder for the [`Scratch`] file, which goes with this (the system's temporary folder
    /// when `None`).
    scratch: Option<PathBuf>,
    cancellation: CancellationToken,
    /// Blocks read lately, by name, the latest last.
    held: Mutex<VecDeque<(String, Arc<Vec<f32>>)>>,
    /// The blocks kept where nothing is kept, once there are any.
    blocks: Mutex<Option<Scratch>>,
    /// The kept files read, which a render marks as used.
    used: Mutex<BTreeSet<PathBuf>>,
    /// What went wrong first, which the mix reads as silence and the render fails with.
    failed: Mutex<Option<String>>,
    /// How each file is decoded, by its identity; `None` for one that could not be, which is
    /// not tried again.
    decodings: Mutex<HashMap<String, Option<Decoding>>>,
    /// The blocks the programs mixed read of each file, by path, and how many of the clips'
    /// reads each is in.
    needs: Mutex<HashMap<String, BTreeMap<i64, u32>>>,
    /// The first block past each file's end, by identity, where it is known; `None` where it
    /// was looked for among what is kept and not found.
    ends: Mutex<HashMap<String, Option<i64>>>,
    /// How many of the mixer's readers each file has, by identity.
    readers: Mutex<HashMap<String, usize>>,
    /// The files being decoded from their start, by identity.
    streams: Mutex<HashMap<String, Stream>>,
    /// Reads of the streams so far.
    reads: AtomicU64,
}

impl std::fmt::Debug for Decodes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Decodes")
            .field("kept", &self.kept)
            .finish_non_exhaustive()
    }
}

impl Decodes {
    /// Blocks kept in `kept`, or where there is none, those that cost a decode from a file's
    /// start in files in `scratch` (the system's temporary folder when `None`) for as long as
    /// this is.
    pub(crate) fn new(
        kept: Option<Kept>,
        scratch: Option<PathBuf>,
        cancellation: &CancellationToken,
    ) -> Arc<Self> {
        Arc::new(Self {
            kept,
            scratch,
            cancellation: cancellation.clone(),
            held: Mutex::new(VecDeque::new()),
            blocks: Mutex::new(None),
            used: Mutex::new(BTreeSet::new()),
            failed: Mutex::new(None),
            decodings: Mutex::new(HashMap::new()),
            needs: Mutex::new(HashMap::new()),
            ends: Mutex::new(HashMap::new()),
            readers: Mutex::new(HashMap::new()),
            streams: Mutex::new(HashMap::new()),
            reads: AtomicU64::new(0),
        })
    }

    /// The kept files read, which a render marks as used.
    pub(crate) fn used(&self) -> Vec<PathBuf> {
        lock(&self.used).iter().cloned().collect()
    }

    /// Fail if any file could not be decoded, or the work was stopped.
    pub(crate) fn check(&self) -> Result<()> {
        if self.cancellation.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        match lock(&self.failed).clone() {
            Some(what) => Err(EngineError::msg(what)),
            None => Ok(()),
        }
    }

    fn fail(&self, what: String) {
        lock(&self.failed).get_or_insert(what);
    }

    /// Note the blocks of each file that mixing `frames` of `program` from sample `from` reads,
    /// and how many clips' reads cross each: what a decode from a file's start passes on the
    /// way to another is kept for them, and what a reader asks for is kept where it is read
    /// again.
    fn need(&self, program: &Program, from: i64, frames: u64) {
        let to = from.saturating_add(i64::try_from(frames).unwrap_or(i64::MAX));
        let mut needs = lock(&self.needs);
        for (path, first, last) in program.reads(from, to, MARGIN) {
            let (first, last) = (first.max(0) / BLOCK, (last - 1).max(0) / BLOCK);
            let blocks = needs.entry(path.to_owned()).or_default();
            for block in first..=last {
                *blocks.entry(block).or_default() += 1;
            }
        }
    }

    /// The blocks the programs read of the file at `path`, and how many reads cross each.
    fn reads_of(&self, path: &str) -> BTreeMap<i64, u32> {
        lock(&self.needs).get(path).cloned().unwrap_or_default()
    }

    /// Whether any block from `from` on that `reads` names is neither kept nor past the end of
    /// the file `identity` names: what a decode of it from its start still has to give.
    fn missing(
        &self,
        identity: &str,
        decoding: Decoding,
        reads: &BTreeMap<i64, u32>,
        from: i64,
    ) -> bool {
        let end = self.end(identity, decoding);
        reads
            .range(from..)
            .map(|(block, _)| *block)
            .take_while(|block| end.is_none_or(|end| *block < end))
            .any(|block| !self.stored(identity, block, decoding))
    }

    /// A reader of the file `identity` names opens.
    fn opened(&self, identity: &str) {
        *lock(&self.readers).entry(identity.to_owned()).or_default() += 1;
    }

    /// A reader of the file `identity` names, at `path`, is done. Once it has none, its decode
    /// from its start stops, unless it has more to give that the program reads.
    fn closed(&self, path: &str, identity: &str) {
        {
            let mut readers = lock(&self.readers);
            let count = readers.entry(identity.to_owned()).or_default();
            *count = count.saturating_sub(1);
            if *count > 0 {
                return;
            }
        }
        let mut streams = lock(&self.streams);
        let Some((decoding, next)) = streams
            .get(identity)
            .map(|stream| (stream.decoding, stream.next))
        else {
            return;
        };
        if !self.missing(identity, decoding, &self.reads_of(path), next) {
            // Dropped, it is stopped.
            streams.remove(identity);
        }
    }

    /// Block `index` of the file `identity` names, at `path`.
    /// `None` once the file has failed to decode: it is not tried again.
    fn block(&self, path: &str, identity: &str, index: i64) -> Option<Arc<Vec<f32>>> {
        let decoding = self.decoding(path, identity)?;
        if self.end(identity, decoding).is_some_and(|end| index >= end) {
            return Some(Arc::new(Vec::new()));
        }
        let name = block_name(identity, index, decoding);
        {
            let mut held = lock(&self.held);
            if let Some(at) = held.iter().position(|(held, _)| *held == name) {
                let found = held.remove(at)?;
                let block = found.1.clone();
                held.push_back(found);
                return Some(block);
            }
        }
        // Counted where they are kept: kept, or decoded (or tried) now.
        let counted = |kept, decoded| {
            if self.kept.is_some() {
                sections::count_sound_clips(kept, decoded);
            }
        };
        if let Some(block) = self.read_stored(identity, index, decoding) {
            counted(1, 0);
            return Some(self.hold(name, block));
        }
        let decoded = match decoding {
            Decoding::Sought => self.decode(path, index).map(|block| {
                self.ends_in(identity, decoding, index, &block);
                // Where nothing is kept, a block sought again costs only itself.
                if self.kept.is_some() {
                    self.store(identity, index, decoding, &block);
                }
                self.hold(name, block)
            }),
            Decoding::Streamed { .. } => self.stream(path, identity, index, decoding),
        };
        counted(0, 1);
        match decoded {
            Ok(block) => Some(block),
            Err(EngineError::Cancelled) => None,
            Err(error) => {
                self.fail(format!("decoding the sound of {path}: {error}"));
                lock(&self.decodings).insert(identity.to_owned(), None);
                None
            }
        }
    }

    /// How the file `identity` names, at `path`, is decoded: `None` once it has failed to.
    fn decoding(&self, path: &str, identity: &str) -> Option<Decoding> {
        if let Some(known) = lock(&self.decodings).get(identity) {
            return *known;
        }
        match probe(path, &self.cancellation) {
            Ok(decoding) => {
                lock(&self.decodings).insert(identity.to_owned(), Some(decoding));
                Some(decoding)
            }
            // Asked again, a probe that was stopped is tried again.
            Err(EngineError::Cancelled) => None,
            Err(error) => {
                // The one try at decoding the file, counted as a decode tried is.
                if self.kept.is_some() {
                    sections::count_sound_clips(0, 1);
                }
                self.fail(format!("decoding the sound of {path}: {error}"));
                lock(&self.decodings).insert(identity.to_owned(), None);
                None
            }
        }
    }

    /// The first block past the end of the file `identity` names, where that is known: found
    /// by a decode, or kept by an earlier one.
    fn end(&self, identity: &str, decoding: Decoding) -> Option<i64> {
        if let Some(known) = lock(&self.ends).get(identity) {
            return *known;
        }
        let kept = self.kept.as_ref()?;
        let end = kept
            .find(&end_name(identity, decoding), "end")
            .and_then(|file| {
                let end = std::fs::read_to_string(&file).ok()?.trim().parse().ok()?;
                lock(&self.used).insert(file);
                Some(end)
            });
        lock(&self.ends).insert(identity.to_owned(), end);
        end
    }

    /// Note where the file `identity` names ends, if block `index` of it, `block`, is its last.
    fn ends_in(&self, identity: &str, decoding: Decoding, index: i64, block: &[f32]) {
        if block.len() >= BLOCK as usize * CHANNELS {
            return;
        }
        let end = if block.is_empty() { index } else { index + 1 };
        lock(&self.ends).insert(identity.to_owned(), Some(end));
        if let Some(kept) = &self.kept {
            let making = kept.making("end");
            let written = std::fs::write(&making, end.to_string())
                .and_then(|()| kept.keep(&making, &end_name(identity, decoding), "end"));
            match written {
                Ok(file) => {
                    lock(&self.used).insert(file);
                }
                Err(_) => {
                    let _ = std::fs::remove_file(&making);
                }
            }
        }
    }

    /// `block`, held in memory as `name`.
    fn hold(&self, name: String, block: Vec<f32>) -> Arc<Vec<f32>> {
        let block = Arc::new(block);
        let mut held = lock(&self.held);
        held.push_back((name, block.clone()));
        while held.len() > HELD {
            held.pop_front();
        }
        block
    }

    /// Whether block `index` of the file `identity` names is kept, or in the scratch file.
    fn stored(&self, identity: &str, index: i64, decoding: Decoding) -> bool {
        match &self.kept {
            Some(kept) => kept.has(&block_name(identity, index, decoding), "f32"),
            None => lock(&self.blocks)
                .as_ref()
                .is_some_and(|scratch| scratch.blocks.contains_key(&(identity.to_owned(), index))),
        }
    }

    /// Block `index` of the file `identity` names, `block`, kept where blocks are kept, and in
    /// the scratch file where they are not; unless it is already. Whether it is now: where it
    /// cannot be written (a full disk, a folder that cannot be written to), it is not, and it
    /// is decoded again if it is read again.
    fn store(&self, identity: &str, index: i64, decoding: Decoding, block: &[f32]) -> bool {
        if let Some(kept) = &self.kept {
            let name = block_name(identity, index, decoding);
            if kept.has(&name, "f32") {
                return true;
            }
            let making = kept.making("f32");
            let written = std::fs::write(&making, bytes(block))
                .and_then(|()| kept.keep(&making, &name, "f32"));
            return match written {
                Ok(file) => {
                    lock(&self.used).insert(file);
                    true
                }
                Err(_) => {
                    let _ = std::fs::remove_file(&making);
                    false
                }
            };
        }
        let mut scratch = lock(&self.blocks);
        if scratch.is_none() {
            let mut file = tempfile::Builder::new();
            file.prefix("kerf-blocks-").suffix(".f32");
            let made = match &self.scratch {
                Some(folder) => file.tempfile_in(folder),
                None => file.tempfile(),
            };
            let Ok(file) = made else {
                return false;
            };
            sections::count_scratch(1, 0);
            *scratch = Some(Scratch {
                file,
                blocks: HashMap::new(),
                end: 0,
                size: 0,
            });
        }
        let Some(scratch) = scratch.as_mut() else {
            return false;
        };
        let key = (identity.to_owned(), index);
        if scratch.blocks.contains_key(&key) {
            return true;
        }
        // At the end of what it holds; where a write failed partway, over what that left.
        let at = scratch.end;
        let mut file = scratch.file.as_file();
        let written = file
            .seek(SeekFrom::Start(at))
            .and_then(|_| file.write_all(&bytes(block)))
            .is_ok();
        if written {
            scratch.blocks.insert(key, (at, block.len()));
            scratch.end = at + block.len() as u64 * 4;
        }
        // Counted as the file grows, as the file system has it.
        let size = file.metadata().map_or(0, |file| file.len());
        sections::count_scratch(0, size.saturating_sub(scratch.size));
        scratch.size = scratch.size.max(size);
        written
    }

    /// Block `index` of the file `identity` names, where it is kept or in the scratch file.
    fn read_stored(&self, identity: &str, index: i64, decoding: Decoding) -> Option<Vec<f32>> {
        if let Some(kept) = &self.kept {
            let file = kept.find(&block_name(identity, index, decoding), "f32")?;
            let bytes = std::fs::read(&file).ok()?;
            lock(&self.used).insert(file);
            return Some(floats(&bytes));
        }
        let scratch = lock(&self.blocks);
        let scratch = scratch.as_ref()?;
        let (at, samples) = *scratch.blocks.get(&(identity.to_owned(), index))?;
        let mut bytes = vec![0u8; samples * 4];
        let mut file = scratch.file.as_file();
        file.seek(SeekFrom::Start(at)).ok()?;
        file.read_exact(&mut bytes).ok()?;
        Some(floats(&bytes))
    }

    /// Block `index` of `path` as one decode from its start has it. The decode goes on from
    /// where it was for a block at or after the next it reads, and starts again for one before.
    /// Of the blocks it passes on the way, those the program reads are kept, so a reader that
    /// reads them later, or backward, does not start it again; the block asked for is kept
    /// where blocks are kept, and otherwise only where another of the clips' reads crosses it.
    /// Once all it could still give is kept, it stops.
    fn stream(
        &self,
        path: &str,
        identity: &str,
        index: i64,
        decoding: Decoding,
    ) -> Result<Arc<Vec<f32>>> {
        let reads = self.reads_of(path);
        let mut streams = lock(&self.streams);
        if streams
            .get(identity)
            .is_none_or(|stream| stream.next > index)
        {
            // Dropped, an earlier decode is stopped.
            streams.remove(identity);
            self.make_room(&mut streams)?;
            let stream = match Stream::start(path, decoding, &self.cancellation) {
                Ok(stream) => stream,
                // Where the system has run out of what another process needs, one fewer runs,
                // and it is tried once more.
                Err(error) if exhausted(&error) => {
                    if !self.stop_one(&mut streams, true)? {
                        return Err(error);
                    }
                    Stream::start(path, decoding, &self.cancellation)?
                }
                Err(error) => return Err(error),
            };
            streams.insert(identity.to_owned(), stream);
        }
        loop {
            let stream = streams
                .get_mut(identity)
                .ok_or_else(|| EngineError::msg("the decode stopped"))?;
            let (at, block, ended) = match self.pass(stream) {
                Ok(passed) => passed,
                Err(error) => {
                    streams.remove(identity);
                    return Err(error);
                }
            };
            if ended {
                let stream = streams
                    .remove(identity)
                    .ok_or_else(|| EngineError::msg("the decode stopped"))?;
                stream.finish()?;
                self.ends_in(identity, decoding, at, &block);
            }
            if at == index {
                if self.kept.is_some() || reads.get(&at).is_some_and(|crossed| *crossed > 1) {
                    self.store(identity, at, decoding, &block);
                }
                let block = self.hold(block_name(identity, at, decoding), block);
                if !ended && !reads.is_empty() && !self.missing(identity, decoding, &reads, at + 1)
                {
                    // Nothing it could still give is missing.
                    streams.remove(identity);
                }
                return Ok(block);
            }
            if reads.contains_key(&at) {
                self.store(identity, at, decoding, &block);
            }
            if ended {
                // The file ends before the block: there is nothing there.
                return Ok(Arc::new(Vec::new()));
            }
        }
    }

    /// Stop decodes until another can start with no more than [`STREAMS`] running that no clip
    /// reads now, nor more than [`CEILING`] in all ([`Decodes::stop_one`]). A decode a clip reads
    /// now is stopped only past [`CEILING`]: each time another file is read, that would start it
    /// again from the file's start if it did not first keep what it still has to give.
    fn make_room(&self, streams: &mut HashMap<String, Stream>) -> Result<()> {
        let ceiling = CEILING_SET.load(Ordering::Relaxed);
        while streams.len() >= STREAMS.min(ceiling) {
            if !self.stop_one(streams, streams.len() >= ceiling)? {
                break;
            }
        }
        Ok(())
    }

    /// Stop one decode, if there is one to stop: of those no clip reads now, one with nothing
    /// left to give that is not kept first, then the one read least lately; and where none is
    /// and `busy`, the one clips read least lately. One with more to give that the program
    /// reads first reads on to keep it, so that it is not started again: what is read of each
    /// file is still decoded once.
    fn stop_one(&self, streams: &mut HashMap<String, Stream>, busy: bool) -> Result<bool> {
        let readers = lock(&self.readers).clone();
        let chosen = streams
            .iter()
            .filter(|(identity, _)| busy || readers.get(*identity).is_none_or(|count| *count == 0))
            .map(|(identity, stream)| {
                let read = readers.get(identity).is_some_and(|count| *count > 0);
                let reads = self.reads_of(&stream.path);
                let missing = self.missing(identity, stream.decoding, &reads, stream.next);
                (read, missing, stream.last, identity.clone())
            })
            .min();
        let Some((_, missing, _, identity)) = chosen else {
            return Ok(false);
        };
        let Some(stream) = streams.remove(&identity) else {
            return Ok(false);
        };
        if missing {
            self.drain(&identity, stream)?;
        }
        Ok(true)
    }

    /// Read `stream`, of the file `identity` names, on to the end of what the program reads of
    /// it, keeping those blocks. Where the decode fails, the block it was reading is not kept,
    /// nor where the file ends: whatever reads them decodes them again and finds what went
    /// wrong.
    fn drain(&self, identity: &str, mut stream: Stream) -> Result<()> {
        let (reads, decoding) = (self.reads_of(&stream.path), stream.decoding);
        while self.missing(identity, decoding, &reads, stream.next) {
            let (at, block, ended) = match self.pass(&mut stream) {
                Ok(passed) => passed,
                Err(EngineError::Cancelled) => return Err(EngineError::Cancelled),
                Err(_) => return Ok(()),
            };
            // A decode that stopped partway reads as one that ended: a block it ended in is
            // kept only once it is known to have ended well.
            if ended {
                if stream.finish().is_ok() {
                    self.ends_in(identity, decoding, at, &block);
                    if reads.contains_key(&at) {
                        self.store(identity, at, decoding, &block);
                    }
                }
                return Ok(());
            }
            // What cannot be kept is not read on for: the decode stops, and a block the
            // program reads that it did not keep is decoded again from the file's start when
            // it is read.
            if reads.contains_key(&at) && !self.store(identity, at, decoding, &block) {
                return Ok(());
            }
        }
        Ok(())
    }

    /// The next block of `stream`, which it is then past, and whether the file ends with it.
    fn pass(&self, stream: &mut Stream) -> Result<(i64, Vec<f32>, bool)> {
        stream.last = self.reads.fetch_add(1, Ordering::Relaxed);
        let read = stream.read();
        // A decode stopped by a cancel reads as one that ended.
        if self.cancellation.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let (block, ended) = read?;
        let at = stream.next;
        stream.next += 1;
        sections::count_streamed();
        Ok((at, block, ended))
    }

    /// Decode block `index` of `path` (shorter at the end of the file) on its own.
    fn decode(&self, path: &str, index: i64) -> Result<Vec<f32>> {
        let start = index * BLOCK;
        let seek = (start - BEFORE).max(0);
        let mut file = tempfile::Builder::new();
        file.prefix("kerf-block-").suffix(".f32");
        let scratch = match &self.scratch {
            Some(folder) => file.tempfile_in(folder),
            None => file.tempfile(),
        }
        .map_err(|error| EngineError::msg(format!("a file to decode into: {error}")))?;
        let mut command = hidden_command(resolve_ffmpeg_bin());
        command.args(["-y", "-hide_banner", "-nostats", "-v", "error"]);
        if seek > 0 {
            command.args(["-ss", &secs(kerf_audio::time_of(seek))]);
        }
        command
            .args(["-copyts", "-start_at_zero", "-i", path, "-map", "0:a:0"])
            .arg("-af")
            .arg(block_filters(start))
            .args(["-f", "f32le"])
            .arg(scratch.path());
        sections::count_sought();
        finished_well(sidecar::run(command, &self.cancellation, |_| {})?)?;
        let mut block = floats(&std::fs::read(scratch.path())?);
        block.truncate(BLOCK as usize * CHANNELS);
        Ok(block)
    }
}

impl Stream {
    /// A decode of `path` from its start, after the silence before its sound. A cancel stops
    /// it wherever it is, its pipe read or not; after one, none starts.
    fn start(path: &str, decoding: Decoding, cancellation: &CancellationToken) -> Result<Self> {
        let Decoding::Streamed { lead } = decoding else {
            return Err(EngineError::msg(
                "a sound sought is not decoded from its start",
            ));
        };
        if cancellation.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let mut command = hidden_command(resolve_ffmpeg_bin());
        command
            .args([
                "-hide_banner",
                "-nostats",
                "-v",
                "error",
                "-i",
                path,
                "-map",
                "0:a:0",
            ])
            .args(["-af", MIX_FORMAT, "-f", "f32le", "-"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut sidecar = Sidecar::start(&mut command)?;
        let out = sidecar
            .stdout
            .take()
            .ok_or_else(|| EngineError::msg("FFmpeg's sound cannot be read"))?;
        let stderr = Some(sidecar::drain_stderr(sidecar.stderr.take()));
        let gone = Arc::new(AtomicBool::new(false));
        let (stopper, watching, cancellation) =
            (sidecar.stopper(), gone.clone(), cancellation.clone());
        std::thread::spawn(move || {
            while !watching.load(Ordering::Relaxed) {
                if cancellation.is_cancelled() {
                    stopper.stop(sidecar::GRACE);
                    return;
                }
                std::thread::sleep(WATCH);
            }
        });
        sections::count_stream_opened();
        Ok(Self {
            path: path.to_owned(),
            decoding,
            sidecar,
            out: std::io::BufReader::with_capacity(1 << 20, out),
            stderr,
            next: 0,
            lead,
            last: 0,
            gone,
        })
    }

    /// The next block, and whether the file ends with it.
    fn read(&mut self) -> Result<(Vec<f32>, bool)> {
        let mut block = vec![0.0f32; BLOCK as usize * CHANNELS];
        let silent = self.lead.min(BLOCK);
        self.lead -= silent;
        let mut bytes = vec![0u8; (BLOCK - silent) as usize * CHANNELS * 4];
        let mut filled = 0;
        while filled < bytes.len() {
            match self.out.read(&mut bytes[filled..])? {
                0 => break,
                read => filled += read,
            }
        }
        let decoded = floats(&bytes[..filled]);
        let from = silent as usize * CHANNELS;
        block[from..from + decoded.len()].copy_from_slice(&decoded);
        let ended = filled < bytes.len();
        if ended {
            block.truncate(from + decoded.len());
        }
        Ok((block, ended))
    }

    /// Wait for the decode, which has ended, and fail if it did.
    fn finish(mut self) -> Result<()> {
        let status = self.sidecar.wait()?;
        let said = self
            .stderr
            .take()
            .and_then(|stderr| stderr.join().ok())
            .unwrap_or_default();
        if status.success() {
            Ok(())
        } else {
            Err(EngineError::Ffmpeg {
                code: status.code().unwrap_or(-1),
                stderr: said,
            })
        }
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        self.gone.store(true, Ordering::Relaxed);
        sections::count_stream_closed();
    }
}

/// Whether starting a process failed because the system has run out of what one needs: too
/// many open files in the process (EMFILE) or the system (ENFILE), or processes or memory
/// (EAGAIN, ENOMEM), and on Windows too many open files or not enough memory or resources.
/// Rust has no kind for the first two, so they are told by their numbers, which are the same
/// on Linux, macOS and the BSDs.
fn exhausted(error: &EngineError) -> bool {
    let EngineError::Io(error) = error else {
        return false;
    };
    if matches!(
        error.kind(),
        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::OutOfMemory
    ) {
        return true;
    }
    let codes: &[i32] = if cfg!(windows) {
        // ERROR_TOO_MANY_OPEN_FILES, ERROR_NOT_ENOUGH_MEMORY, ERROR_NO_SYSTEM_RESOURCES,
        // ERROR_COMMITMENT_LIMIT.
        &[4, 8, 1450, 1455]
    } else {
        // ENFILE, EMFILE.
        &[23, 24]
    };
    error
        .raw_os_error()
        .is_some_and(|code| codes.contains(&code))
}

/// How `path`'s first sound is decoded, from what FFprobe says of it. It fails where FFprobe
/// cannot say, or has not within [`MEDIA_PROBE`], and for a file with no sound.
fn probe(path: &str, cancellation: &CancellationToken) -> Result<Decoding> {
    let mut command = hidden_command(resolve_ffprobe_bin());
    command.args([
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=start_time,time_base,sample_rate:format=start_time",
        path,
    ]);
    let timeout = std::env::var("KERF_MEDIA_PROBE_TIMEOUT_MS")
        .ok()
        .and_then(|ms| ms.trim().parse().ok())
        .map_or(MEDIA_PROBE, Duration::from_millis);
    let output = output_within(&mut command, cancellation, timeout)?;
    if !output.status.success() {
        let said = String::from_utf8_lossy(&output.stderr);
        return Err(EngineError::msg(format!(
            "FFprobe cannot read it: {}",
            said.trim()
        )));
    }
    decoding_of(&String::from_utf8_lossy(&output.stdout))
        .ok_or_else(|| EngineError::msg("FFprobe finds no sound in it"))
}

/// What `command` printed, run to its end; stopped by `cancellation`, or once it has run for
/// `timeout`, which fails.
fn output_within(
    command: &mut Command,
    cancellation: &CancellationToken,
    timeout: Duration,
) -> Result<std::process::Output> {
    fn reading<R: Read + Send + 'static>(pipe: Option<R>) -> std::thread::JoinHandle<Vec<u8>> {
        std::thread::spawn(move || {
            let mut bytes = Vec::new();
            if let Some(mut pipe) = pipe {
                // What was read before an error is what there is.
                let _ = pipe.read_to_end(&mut bytes);
            }
            bytes
        })
    }
    if cancellation.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    let mut sidecar = Sidecar::start(
        command
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped()),
    )?;
    let stdout = reading(sidecar.stdout.take());
    let stderr = reading(sidecar.stderr.take());
    let started = Instant::now();
    loop {
        if let Some(status) = sidecar.try_wait()? {
            return Ok(std::process::Output {
                status,
                stdout: stdout.join().unwrap_or_default(),
                stderr: stderr.join().unwrap_or_default(),
            });
        }
        if cancellation.is_cancelled() {
            sidecar.stopper().stop(sidecar::GRACE);
            sidecar.kill();
            return Err(EngineError::Cancelled);
        }
        if started.elapsed() > timeout {
            sidecar.kill();
            return Err(EngineError::msg(format!(
                "FFprobe did not say what it holds within {} ms (KERF_MEDIA_PROBE_TIMEOUT_MS)",
                timeout.as_millis()
            )));
        }
        std::thread::sleep(WATCH);
    }
}

/// [`probe`], from what FFprobe printed: a `[STREAM]` section of `key=value` for the first sound
/// and a `[FORMAT]` one; what a `[PROGRAM]` repeats of the streams is passed over. `None` where
/// there is no sound.
fn decoding_of(said: &str) -> Option<Decoding> {
    let (mut stream, mut format) = (None::<HashMap<&str, &str>>, HashMap::new());
    let (mut section, mut program) = ("", false);
    for line in said.lines().map(str::trim) {
        match line {
            "[PROGRAM]" => program = true,
            "[/PROGRAM]" => program = false,
            _ if program => {}
            "[STREAM]" => section = "stream",
            "[FORMAT]" => section = "format",
            _ => {
                if let Some((key, value)) = line.split_once('=') {
                    match section {
                        "stream" => {
                            stream.get_or_insert_default().insert(key, value);
                        }
                        "format" => {
                            format.insert(key, value);
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    let stream = stream?;
    let number = |fields: &HashMap<&str, &str>, key: &str| -> Option<f64> {
        fields.get(key).and_then(|value| value.parse().ok())
    };
    let late =
        number(&stream, "start_time").unwrap_or(0.0) - number(&format, "start_time").unwrap_or(0.0);
    let lead = (late * f64::from(RATE)).round().max(0.0) as i64;
    let rate: u32 = stream
        .get("sample_rate")
        .and_then(|rate| rate.parse().ok())
        .unwrap_or(0);
    let on_samples = stream
        .get("time_base")
        .and_then(|base| base.split_once('/'))
        .is_some_and(|(num, den)| {
            num == "1"
                && den
                    .parse::<u32>()
                    .is_ok_and(|den| rate > 0 && den.is_multiple_of(rate))
        });
    if rate > 0 && late.abs() < 0.5 / f64::from(RATE) && on_samples && rate.is_multiple_of(25) {
        Some(Decoding::Sought)
    } else {
        Some(Decoding::Streamed { lead })
    }
}

/// The name block `index` of the file `identity` names is kept by, decoded as `decoding` says.
fn block_name(identity: &str, index: i64, decoding: Decoding) -> String {
    let how = match decoding {
        Decoding::Sought => format!("sought {BEFORE}\n{}", block_filters(index * BLOCK)),
        Decoding::Streamed { lead } => format!("streamed {lead}\n{MIX_FORMAT}"),
    };
    let mut hash = Sha256::new();
    hash.update(format!(
        "block\n{DECODE}\n{identity}\n{index} {BLOCK}\n{how}"
    ));
    hex::encode(&hash.finalize()[..16])
}

/// The name where the file `identity` names ends is kept by.
fn end_name(identity: &str, decoding: Decoding) -> String {
    let mut hash = Sha256::new();
    hash.update(format!("end\n{DECODE}\n{identity}\n{decoding:?} {BLOCK}"));
    hex::encode(&hash.finalize()[..16])
}

/// FFmpeg's filters for the block starting `start` frames into a file whose times are kept.
///
/// A resampler's output falls a whole number of its samples from where its input starts, so a
/// file decoded from wherever the seek landed would be resampled between the samples a whole
/// decode has, a fraction of a sample off. So the file is first cut on a [`GRID`] step, a time
/// on both its own samples and the mix's at any common rate, then resampled, and then cut on
/// the mix's own samples, after the resampler has settled.
fn block_filters(start: i64) -> String {
    let settled = (start - BEFORE / 2).max(0) / GRID * GRID;
    format!(
        "atrim=start={},aresample={RATE},atrim=start={}:end={},asetpts=PTS-STARTPTS,\
         aformat=sample_fmts=flt:sample_rates={RATE}:channel_layouts=stereo",
        secs(kerf_audio::time_of(settled)),
        secs(kerf_audio::time_of(start)),
        secs(kerf_audio::time_of(start + BLOCK)),
    )
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect()
}

fn bytes(samples: &[f32]) -> Vec<u8> {
    samples
        .iter()
        .flat_map(|sample| sample.to_le_bytes())
        .collect()
}

/// The first line of what FFprobe says of its version, asked until it answers, and then not
/// again. `None` while it does not.
fn ffprobe_version() -> Option<&'static str> {
    static VERSION: OnceLock<String> = OnceLock::new();
    if let Some(version) = VERSION.get() {
        return Some(version);
    }
    let said = run_allow_failure_timeout(
        resolve_ffprobe_bin(),
        &["-version".to_owned()],
        probe_timeout(),
    )
    .ok()
    .flatten()
    .filter(|output| output.code == 0)?;
    let version = said.stdout.lines().next().unwrap_or_default().trim();
    if version.is_empty() {
        return None;
    }
    Some(VERSION.get_or_init(|| version.to_owned()))
}

/// The name a file's decoded sound is kept by, for as long as it is the same file decoded by the
/// same FFmpeg and probed by the same FFprobe, which says how it is decoded. It fails, naming the
/// file, for one that cannot be read, and while FFprobe cannot say which it is, as a file FFprobe
/// cannot read does.
fn identity(path: &str) -> std::result::Result<String, String> {
    let failed = |why: &str| format!("decoding the sound of {path}: {why}");
    let Some(version) = ffprobe_version() else {
        return Err(failed(
            "FFprobe, which says how it is decoded, does not answer",
        ));
    };
    let read = || {
        let file = std::fs::metadata(path).ok()?;
        let changed = file
            .modified()
            .ok()?
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?;
        Some((file.len(), changed.as_nanos()))
    };
    let Some((len, changed)) = read() else {
        return Err(failed("it cannot be read"));
    };
    Ok(format!(
        "{}\n{}\n{}\n{version}\n{path}\n{len} {changed}",
        resolve_ffmpeg_bin(),
        ffmpeg_version(),
        resolve_ffprobe_bin(),
    ))
}

/// The [`Library`] of a render's media.
pub(crate) struct Media(pub(crate) Arc<Decodes>);

impl Library for Media {
    fn open(&self, path: &str) -> Option<Box<dyn Reader>> {
        let identity = match identity(path) {
            Ok(identity) => identity,
            Err(why) => {
                self.0.fail(why);
                return None;
            }
        };
        self.0.opened(&identity);
        Some(Box::new(Blocks {
            decodes: self.0.clone(),
            path: path.to_owned(),
            identity,
            held: VecDeque::new(),
        }))
    }
}

/// A file's sound, read a block at a time.
struct Blocks {
    decodes: Arc<Decodes>,
    path: String,
    identity: String,
    /// The block read last, first, and the one after it where that was read just before: a clip
    /// played backward reads across a block's start in one read, from the block before it up
    /// to it, and so asks for the block it is in again after the one before.
    held: VecDeque<(i64, Arc<Vec<f32>>)>,
}

impl Blocks {
    /// Block `index`, or `None` where it cannot be decoded.
    fn block(&mut self, index: i64) -> Option<Arc<Vec<f32>>> {
        if let Some(at) = self.held.iter().position(|(held, _)| *held == index) {
            let found = self.held.remove(at)?;
            self.held.push_front(found);
        } else {
            let block = self.decodes.block(&self.path, &self.identity, index)?;
            self.held.push_front((index, block));
        }
        // Read forward, one block is held: the one before it is not read again.
        self.held.truncate(2);
        if self.held.get(1).is_some_and(|(held, _)| *held != index + 1) {
            self.held.truncate(1);
        }
        self.held.front().map(|(_, block)| block.clone())
    }
}

impl Reader for Blocks {
    fn read(&mut self, first: i64, out: &mut [f32]) {
        out.fill(0.0);
        let frames = (out.len() / CHANNELS) as i64;
        let mut at = first.max(0);
        while at < first + frames {
            let index = at.div_euclid(BLOCK);
            let end = ((index + 1) * BLOCK).min(first + frames);
            if let Some(block) = self.block(index) {
                let from = ((at - index * BLOCK) as usize * CHANNELS).min(block.len());
                let to = ((end - index * BLOCK) as usize * CHANNELS).min(block.len());
                let into = (at - first) as usize * CHANNELS;
                out[into..into + (to - from)].copy_from_slice(&block[from..to]);
            }
            at = end;
        }
    }
}

impl Drop for Blocks {
    fn drop(&mut self) {
        self.decodes.closed(&self.path, &self.identity);
    }
}

/// Mix `frames` of `program` from sample `from` of its sequence into `file`, as stereo floats.
pub(crate) fn write(
    program: &Program,
    decodes: &Arc<Decodes>,
    from: i64,
    frames: u64,
    file: &Path,
    cancellation: &CancellationToken,
) -> Result<()> {
    decodes.need(program, from, frames);
    let end_sample = from.saturating_add(frames as i64);
    let total_samples = kerf_audio::sample_of(program.duration());
    let lookahead = kerf_audio::RATE as i64;
    let windowed;
    let active_program = if end_sample.saturating_add(lookahead) < total_samples {
        windowed = program
            .window(
                kerf_model::Time::ZERO,
                kerf_audio::time_of(end_sample),
                lookahead,
            )
            .0;
        &windowed
    } else {
        program
    };
    let mut mixer = Mixer::new(active_program, Arc::new(Media(decodes.clone())), from);
    let mut out = std::io::BufWriter::new(std::fs::File::create(file)?);
    let mut block = vec![0.0f32; CHUNK * CHANNELS];
    let mut left = frames as usize;
    while left > 0 {
        if cancellation.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let count = left.min(CHUNK);
        let block = &mut block[..count * CHANNELS];
        mixer.pull(block);
        // A file that cannot be decoded fails the mix as soon as it is read.
        decodes.check()?;
        out.write_all(&bytes(block))?;
        left -= count;
    }
    out.flush()?;
    decodes.check()
}

/// The name a render's mixed sound is kept by: the program's plan (every clip's sound, effect,
/// bus, crossfade and speed, nested sequences included), each file it reads as it is now and the
/// FFmpeg and FFprobe that decode it and say how, the mixer, the part of the sequence mixed,
/// and how it is encoded. It fails as a file it reads fails to open ([`identity`]).
pub(crate) fn name(
    program: &Program,
    from: i64,
    frames: u64,
    encoded: &[String],
) -> std::result::Result<String, String> {
    let mut hash = Sha256::new();
    let oracle_digest = kerf_oracle::global_oracle_registry().manifest_digest();
    hash.update(format!(
        "mixed\n{MIXER}\n{DECODE}\n{program:?}\nscene={:?}\noracle={oracle_digest:016x}\n{from} {frames}\n{encoded:?}\n{BLOCK} {BEFORE} {}\n",
        program.scene_digest(),
        block_filters(0)
    ));
    for path in program.media() {
        hash.update(identity(path)?);
        hash.update("\n");
    }
    for path in program.external_files() {
        hash.update("sidecar:");
        hash.update(path.to_string_lossy().as_bytes());
        match std::fs::metadata(&path) {
            Ok(meta) => {
                let mtime = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map_or(0u128, |d| d.as_nanos());
                hash.update(format!(":1:{}:{mtime}\n", meta.len()));
            }
            Err(_) => {
                hash.update(":0\n");
            }
        }
    }
    Ok(hex::encode(&hash.finalize()[..16]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[expect(
        clippy::disallowed_methods,
        reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
    )]
    fn ffmpeg(args: &[&str]) -> Vec<u8> {
        let output = Command::new(resolve_ffmpeg_bin())
            .args(["-hide_banner", "-loglevel", "error", "-y"])
            .args(args)
            .output()
            .expect("run ffmpeg");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        output.stdout
    }

    #[test]
    fn a_decode_from_the_start_read_backward_starts_again_and_reads_the_same() {
        #[expect(
            clippy::disallowed_methods,
            reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
        )]
        let missing = Command::new(resolve_ffmpeg_bin())
            .arg("-version")
            .output()
            .is_err();
        if missing {
            eprintln!("skipping: FFmpeg is unavailable");
            return;
        }
        let directory = tempfile::tempdir().expect("a folder");
        // Matroska keeps milliseconds, so its sound is decoded from its start.
        let path = directory.path().join("noise.mkv");
        let path = path.to_str().expect("UTF-8");
        ffmpeg(&[
            "-f",
            "lavfi",
            "-i",
            "anoisesrc=color=pink:sample_rate=48000:seed=3:amplitude=0.3:d=25",
            "-ac",
            "2",
            "-c:a",
            "flac",
            path,
        ]);
        let whole = floats(&ffmpeg(&[
            "-i", path, "-af", MIX_FORMAT, "-f", "f32le", "-",
        ]));
        let decodes = Decodes::new(None, None, &CancellationToken::new());
        let identity = identity(path).expect("the file");
        let decoding = decodes.decoding(path, &identity).expect("probed");
        assert_eq!(decoding, Decoding::Streamed { lead: 0 });
        // Nothing says what is read, so the decode keeps nothing it passes: block 0, read after
        // block 2, is decoded again from the start.
        let block = |index: i64| decodes.block(path, &identity, index).expect("decoded");
        let span = |index: usize| {
            let size = BLOCK as usize * CHANNELS;
            &whole[(index * size).min(whole.len())..((index + 1) * size).min(whole.len())]
        };
        assert_eq!(block(2).as_slice(), span(2));
        assert_eq!(block(0).as_slice(), span(0));
        assert_eq!(block(1).as_slice(), span(1));
        // Past the file's end there is nothing.
        assert!(block(3).is_empty());
        decodes.check().expect("no failure");
    }

    #[test]
    fn a_decode_that_dies_while_it_is_read_on_keeps_nothing_of_where_it_died() {
        #[expect(
            clippy::disallowed_methods,
            reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
        )]
        let missing = Command::new(resolve_ffmpeg_bin())
            .arg("-version")
            .output()
            .is_err();
        if missing {
            eprintln!("skipping: FFmpeg is unavailable");
            return;
        }
        let directory = tempfile::tempdir().expect("a folder");
        let path = directory.path().join("noise.mkv");
        let path = path.to_str().expect("UTF-8");
        ffmpeg(&[
            "-f",
            "lavfi",
            "-i",
            "anoisesrc=color=pink:sample_rate=48000:seed=5:amplitude=0.3:d=35",
            "-ac",
            "2",
            "-c:a",
            "flac",
            path,
        ]);
        let kept =
            Kept::open(&crate::CacheFolder::At(directory.path().join("kept"))).expect("a cache");
        let decodes = Decodes::new(Some(kept.clone()), None, &CancellationToken::new());
        let identity = identity(path).expect("the file");
        let decoding = decodes.decoding(path, &identity).expect("probed");
        // The program reads blocks 0 and 1, so the decode that gives block 0 goes on for 1.
        lock(&decodes.needs).insert(path.to_owned(), BTreeMap::from([(0, 1), (1, 1)]));
        assert!(decodes.block(path, &identity, 0).is_some());
        let mut stream = lock(&decodes.streams)
            .remove(&identity)
            .expect("the decode goes on");
        // Its FFmpeg dies, and it is read on, as it is before another starts in its place:
        // block 1 is cut short where FFmpeg had got to.
        stream.sidecar.kill();
        decodes.drain(&identity, stream).expect("not cancelled");
        assert!(!kept.has(&block_name(&identity, 1, decoding), "f32"));
        assert!(!kept.has(&end_name(&identity, decoding), "end"));
        assert_eq!(decodes.end(&identity, decoding), None);
        // Read, block 1 is decoded again, and where that fails too, it fails the mix, and is
        // not heard as silence.
        std::fs::write(path, b"no longer sound").expect("the file spoilt");
        assert!(decodes.block(path, &identity, 1).is_none());
        let failed = decodes.check().expect_err("the decode fails").to_string();
        assert!(failed.contains("decoding the sound of"), "{failed}");
    }

    #[test]
    fn a_decode_read_on_to_keep_blocks_stops_at_one_it_cannot_keep() {
        #[expect(
            clippy::disallowed_methods,
            reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
        )]
        let missing = Command::new(resolve_ffmpeg_bin())
            .arg("-version")
            .output()
            .is_err();
        if missing {
            eprintln!("skipping: FFmpeg is unavailable");
            return;
        }
        let directory = tempfile::tempdir().expect("a folder");
        let path = directory.path().join("noise.mkv");
        let path = path.to_str().expect("UTF-8");
        ffmpeg(&[
            "-f",
            "lavfi",
            "-i",
            "anoisesrc=color=pink:sample_rate=48000:seed=9:amplitude=0.3:d=45",
            "-ac",
            "2",
            "-c:a",
            "flac",
            path,
        ]);
        // Scratch files go in a folder that is not there, so nothing can be kept.
        let nowhere = directory.path().join("nowhere");
        let decodes = Decodes::new(None, Some(nowhere), &CancellationToken::new());
        let identity = identity(path).expect("the file");
        decodes.decoding(path, &identity).expect("probed");
        lock(&decodes.needs).insert(
            path.to_owned(),
            BTreeMap::from([(0, 1), (1, 1), (2, 1), (3, 1)]),
        );
        assert!(decodes.block(path, &identity, 0).is_some());
        let stream = lock(&decodes.streams)
            .remove(&identity)
            .expect("the decode goes on");
        // Read on to keep blocks 1 to 3, it stops at block 1, which it cannot keep, and does
        // not decode the two after it for nothing.
        decodes.drain(&identity, stream).expect("not cancelled");
        assert_eq!(decodes.reads.load(Ordering::Relaxed), 2);
        // Read, block 3 is decoded from the start, and is the file's.
        let block = decodes.block(path, &identity, 3).expect("decoded");
        assert_eq!(block.len(), BLOCK as usize * CHANNELS);
        decodes.check().expect("no failure");
    }

    #[test]
    fn mixed_cache_name_invalidates_on_scene_digest_and_kerfpatch_edit() {
        let dir = tempfile::tempdir().expect("tempdir");
        let patch_path = dir.path().join("tone.kerfpatch");
        std::fs::write(&patch_path, b"{\"version\":1,\"params\":[0.2]}").expect("write v1");

        let doc = format!(
            concat!(
                "kerf 1\n",
                "project name=\"cache_key_check\"\n",
                "sequence s1 rate=24 size=640x360 audio=48000\n",
                "  track A1 audio\n",
                "    fx audio.plugin@1 plugin=\"builtin.tape_channel\" patch=\"{}\" mix=1\n",
                "    clip c1 gen=audio.sfx@1 at=0f dur=24f\n",
                "      set kind=impact intensity=0.8\n"
            ),
            patch_path.display()
        );
        let parsed = kerf_lang::parse_document(&doc, kerf_model::Catalog::builtin()).unwrap();
        let base_prog = kerf_audio::Program::new_in_dir(
            &parsed.project,
            kerf_model::Catalog::builtin(),
            Some("s1"),
            Some(dir.path()),
        )
        .unwrap();

        let key_v1 = name(&base_prog, 0, 24_000, &[]).unwrap();
        let key_scene_a = name(
            &base_prog.clone().with_scene_digest(Some(0x1111)),
            0,
            24_000,
            &[],
        )
        .unwrap();
        let key_scene_b = name(
            &base_prog.clone().with_scene_digest(Some(0x2222)),
            0,
            24_000,
            &[],
        )
        .unwrap();
        assert_ne!(
            key_scene_a, key_scene_b,
            "moving a 3D wall / changing scene_digest must invalidate mixed audio cache key"
        );

        // Mutate the `.kerfpatch` file length in-place: mixed::name must invalidate immediately.
        std::fs::write(
            &patch_path,
            b"{\"version\":1,\"params\":[0.85, 0.42],\"edited\":true}",
        )
        .expect("write v2");
        let key_v2 = name(&base_prog, 0, 24_000, &[]).unwrap();
        assert_ne!(
            key_v1, key_v2,
            "in-place .kerfpatch edit must invalidate mixed audio cache key"
        );
    }
}
