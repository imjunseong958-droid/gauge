//! Footage a render model made: the frames of a Posterior v2 answer (`.gpb2`), read as the
//! floats they are.
//!
//! Frame `n` of such a file is slice `n` of its `hdr_linear_rgb`: linear Rec.709 radiance,
//! scene-referred, 1.0 a diffuse white, three `f16`s a pixel. No libav decoder reads it and
//! nothing here rounds it: each `f16` becomes the `f32` of the same value, so light above 1.0
//! and below 0 reaches the compositor's working picture as the model made it, and a pixel the
//! model was held to (`preserve`) is in the picture bit for bit what the footage was. Its
//! `confidence` is how far the model believes a pixel, not how much of the pixel is there, so
//! it is no transparency: the picture is opaque.
//!
//! A file is checked once, when it is first read: its header and manifest as a container is
//! parsed, and every tensor against its SHA-256, read through and never held. After that a
//! frame is one read of its own bytes.

use gauge_generate_api::gpb2::{FileIndex, Footage, Gpb2Error};
use gauge_generate_api::posterior::f32_from_f16;
use gauge_model::time::FLICKS_PER_SECOND;
use gauge_model::Rate;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

/// Files remembered as checked at once.
const MAX_KNOWN: usize = 16;

/// Whether `path` is named as Posterior v2 packets are (`.gpb2`), which is what says how a
/// media's file is read.
pub fn names_packets(path: &str) -> bool {
    gauge_model::making::names_packets(path)
}

/// An answer file, checked: where its frames are. The file itself is opened for each frame
/// read and not held, so one being played can still be replaced by another take.
pub struct PacketFootage {
    path: String,
    footage: Footage,
}

/// A file's length and when it was last written: what says it is the file checked before.
type Identity = (u64, Option<SystemTime>);

type Opened = Result<Arc<PacketFootage>, String>;

fn said(path: &str, error: &std::io::Error) -> String {
    match error
        .get_ref()
        .and_then(|inner| inner.downcast_ref::<Gpb2Error>())
    {
        Some(why) => format!("{path}: {why}"),
        None => format!("{path}: {error}"),
    }
}

impl PacketFootage {
    /// The answer file at `path`, checked whole: refused where it is no `.gpb2` file, holds no
    /// frames a model made, or any tensor is not the bytes its SHA-256 names.
    pub fn open(path: &str) -> Result<Self, String> {
        let mut file = File::open(path).map_err(|error| said(path, &error))?;
        let have = file.metadata().map_err(|error| said(path, &error))?.len();
        let index = FileIndex::read(&mut file, have).map_err(|error| said(path, &error))?;
        let footage = index.footage().map_err(|why| format!("{path}: {why}"))?;
        index
            .verify_hashes(&mut file)
            .map_err(|error| said(path, &error))?;
        Ok(Self {
            path: path.to_owned(),
            footage,
        })
    }

    /// [`Self::open`], once for a file: one read before and not written since is the one
    /// checked then, and one refused is refused in the same words without being read again.
    pub fn shared(path: &str) -> Opened {
        static OPEN: Mutex<Option<HashMap<String, (Identity, Opened)>>> = Mutex::new(None);
        let identity = std::fs::metadata(path)
            .map(|file| (file.len(), file.modified().ok()))
            .map_err(|error| said(path, &error))?;
        if let Some((kept, opened)) = lock(&OPEN).get_or_insert_default().get(path)
            && *kept == identity
        {
            return opened.clone();
        }
        // Not held while the file is read through: other files go on.
        let opened = Self::open(path).map(Arc::new);
        let mut open = lock(&OPEN);
        let open = open.get_or_insert_default();
        if open.len() >= MAX_KNOWN {
            open.clear();
        }
        open.insert(path.to_owned(), (identity, opened.clone()));
        opened
    }

    /// How many frames it holds.
    pub fn frames(&self) -> i64 {
        i64::from(self.footage.frames)
    }

    /// Its frames' width and height.
    pub fn size(&self) -> (u32, u32) {
        (self.footage.size[0], self.footage.size[1])
    }

    /// Its frame rate: what the time from its first frame to the next says.
    pub fn rate(&self) -> Option<Rate> {
        rate_of(self.footage.dt_flicks)
    }

    /// Frame `frame` as the file holds it: three little-endian `f16`s a pixel, red, green and
    /// blue, rows from the top.
    pub fn frame_bytes(&self, frame: i64) -> Result<Vec<u8>, String> {
        let at = u32::try_from(frame)
            .ok()
            .and_then(|frame| self.footage.frame_offset(frame))
            .ok_or_else(|| {
                format!(
                    "{}: it has {} frames, and frame {frame} was asked for",
                    self.path, self.footage.frames
                )
            })?;
        let mut bytes = vec![0u8; self.footage.frame_bytes as usize];
        File::open(&self.path)
            .and_then(|mut file| {
                file.seek(SeekFrom::Start(at))?;
                file.read_exact(&mut bytes)
            })
            .map_err(|error| said(&self.path, &error))?;
        Ok(bytes)
    }

    /// Frame `frame` as linear Rec.709 light, four `f32`s a pixel: each of red, green and blue
    /// the value its `f16` holds, unrounded and unclamped, and an alpha of 1.
    pub fn rgba(&self, frame: i64) -> Result<Vec<f32>, String> {
        let bytes = self.frame_bytes(frame)?;
        let mut rgba = vec![1.0f32; bytes.len() / 6 * 4];
        for (pixel, halves) in rgba
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(bytes.as_chunks::<6>().0)
        {
            for channel in 0..3 {
                pixel[channel] = f32_from_f16(u16::from_le_bytes([
                    halves[channel * 2],
                    halves[channel * 2 + 1],
                ]));
            }
        }
        Ok(rgba)
    }
}

/// The frame rate of frames `dt_flicks` apart, where a rate says it.
pub fn rate_of(dt_flicks: i64) -> Option<Rate> {
    if dt_flicks <= 0 {
        return None;
    }
    let gcd = {
        let (mut a, mut b) = (FLICKS_PER_SECOND, dt_flicks);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let num = u32::try_from(FLICKS_PER_SECOND / gcd).ok()?;
    let den = u32::try_from(dt_flicks / gcd).ok()?;
    Rate::new(num, den).ok()
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}
