//! Footage for the renderer: the frames each media clip shows, decoded by
//! libav.
//!
//! Every media clip is a footage item of its own, and its layer's time is
//! clip time, so the frame a clip shows is the one its time map names
//! (`gauge_model::TimeMap::frame`): the one whose display starts at or
//! before that source time, as a cut shows it. Decoders keep their
//! place in a file and read on to the next frame; they seek only to go
//! back further than the frames they keep, or far ahead. A frame just after
//! or just before one being read waits for that decoder rather than opening
//! another, so frames drawn on several threads, which finish in any order,
//! still decode each file once. Frames are converted to RGBA by
//! libavfilter, as the graph converts them, and kept in a bounded cache;
//! a frame for the GPU at its full size stays in its planes for the GPU to
//! convert, at less than half the bytes ([`yuv_of`]).
//! A clip never shown at its full size is converted at the size it is
//! shown, as the graph scales it. [`Pictures`] gives them to the compositor
//! in linear light.

use ffmpeg_next as ffmpeg;
use ffmpeg_next::format::context::Input;
use ffmpeg_next::{decoder, filter, frame, media};
use gauge_color::{ColorPipeline, ColorSpace, InputTransform, Range};
use gauge_draw::Image as Picture;
use gauge_model::time::FLICKS_PER_SECOND;
use gauge_model::{PastEnd, Rate, Retime, Time, TimeMap};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Decoders kept open across reads.
const MAX_DECODERS: usize = 8;

/// How long a decoder is kept with nothing reading from it. Each holds the frames of its threads, about
/// 300 MB at 4K, and one left behind by a seek would otherwise hold them for good.
const DECODER_IDLE: Duration = Duration::from_secs(5);

/// How many bytes of frames as they decoded are kept, for a frame drawn again, as after an edit. A
/// dozen frames at 4K, sixty at 1000x562. Going forward they are not asked for twice.
const DECODED_BUDGET: usize = 128 << 20;

/// The frames a decoder keeps behind the one it last read. Frames drawn on several threads ask a
/// little out of order, by about how many are drawn at once, and with nothing kept each of those
/// sent another decoder through every frame of the file.
const KEPT_BEHIND: usize = 6;

/// How far ahead a decoder reads on instead of seeking.
const READ_AHEAD_SECONDS: i64 = 2;

/// Decoded frames kept by default.
const CACHE_BUDGET: usize = 512 << 20;

/// How footage in `space` becomes working light. Made once each: each holds tables.
pub fn input_transform(space: ColorSpace, hdr: bool) -> &'static InputTransform {
    static MADE: Mutex<BTreeMap<(&'static str, bool), &'static InputTransform>> =
        Mutex::new(BTreeMap::new());
    lock(&MADE).entry((space.id(), hdr)).or_insert_with(|| {
        // Cameras record in video range, and the file's own range is taken out in decoding.
        Box::leak(Box::new(if hdr {
            InputTransform::extended(space, Range::Limited)
        } else {
            InputTransform::new(space, Range::Limited, &ColorPipeline::REC709, None)
        }))
    })
}

/// What a media clip shows: its media's frames, where its time map says.
#[derive(Clone, Debug)]
pub struct ClipSource {
    pub path: String,
    /// The media's picture rate and length in frames.
    pub rate: Rate,
    pub frames: i64,
    pub width: u32,
    pub height: u32,
    /// The picture's transparency counts; otherwise it is opaque.
    pub alpha: bool,
    /// How its 16-bit code values become light, for footage worth more than 8 bits.
    pub deep: Option<&'static InputTransform>,
    pub retime: Retime,
    /// How the clip's own time maps onto the media's.
    pub map: TimeMap<'static>,
}

/// What of its media a clip shows at a moment: a frame of it, or a moment between two of them,
/// which a clip that makes frames between frames shows as one made of the two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Showing {
    Frame(i64),
    /// After this frame, on toward the next by this many 64ths.
    Between(i64, u16),
}

impl ClipSource {
    /// What of its media the clip shows at clip time `at`: the frame its map names, or, where
    /// it makes frames between frames and its map lands between two, how far from the one to
    /// the next. Whoever draws the clip asks here, so they show the same.
    pub fn showing(&self, at: Time) -> Showing {
        match self.between_at(at) {
            Some((first, between)) if self.retime != Retime::Frames => {
                Showing::Between(first, between)
            }
            _ => Showing::Frame(self.frame_at_time(at)),
        }
    }

    /// The media frame shown at clip time `at`: the one the clip's map names, and past either
    /// end of the media the frame at that end ([`PastEnd::Held`]).
    pub fn frame_at_time(&self, at: Time) -> i64 {
        PastEnd::Held.frame(self.map.frame(at, self.rate), self.frames)
    }

    /// The media frame clip time `at` lies after and how far on toward the next, in 64ths, when
    /// it lies between two frames.
    fn between_at(&self, at: Time) -> Option<(i64, u16)> {
        let per_second = f64::from(self.rate.num()) / f64::from(self.rate.den());
        let source = self.map.source_seconds(at.seconds()) * per_second;
        // Played backwards, it lies after the frame showing just before the source position.
        let position = if self.map.is_reverse() {
            source - 1.0
        } else {
            source
        };
        let first = position.floor();
        let between = ((position - first) * 64.0).round() as u16;
        let first = first as i64;
        if between == 0 || between == 64 || first < 0 || first + 1 >= self.frames {
            return None;
        }
        Some((first, between))
    }
}

/// The frames in a media of `duration` at `rate`, counting a last partial
/// frame.
pub fn frame_count(rate: Rate, duration: Time) -> i64 {
    let per = i128::from(FLICKS_PER_SECOND) * i128::from(rate.den());
    let span = i128::from(duration.flicks()) * i128::from(rate.num());
    (-(-span).div_euclid(per)) as i64
}

/// File length and last-modified timestamp (nanoseconds since UNIX_EPOCH) used to invalidate
/// process-shared decoders and cached frames whenever a file on disk is replaced or rewritten.
type FileStamp = (u64, u128);

fn file_stamp(path: &str) -> FileStamp {
    std::fs::metadata(path)
        .map(|meta| {
            let mtime = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos());
            (meta.len(), mtime)
        })
        .unwrap_or((0, 0))
}

fn deep_key(deep: Option<&'static InputTransform>) -> usize {
    deep.map_or(0, |transform| (transform as *const InputTransform) as usize)
}

/// Process-wide shared decoder pool and decoded frame caches so short-lived compositors
/// (such as `tx(stage)` before/after preview sheets) reuse warm libav decoders and frames.
struct SharedFootage {
    pool: DecoderPool,
    cache: Mutex<FrameCache<Picture>>,
    decoded: Mutex<FrameCache<frame::Video>>,
}

fn shared_footage() -> &'static SharedFootage {
    static SHARED: OnceLock<SharedFootage> = OnceLock::new();
    SHARED.get_or_init(|| SharedFootage {
        pool: DecoderPool::new(),
        cache: Mutex::new(FrameCache::new(CACHE_BUDGET, picture_bytes)),
        decoded: Mutex::new(FrameCache::new(DECODED_BUDGET, decoded_bytes)),
    })
}

/// Decode frame `index` of video `path` (at `rate`, scaled to at most `max_width` wide with even
/// height) into packed RGB8 bytes via the process-wide shared libav [`DecoderPool`] (zero
/// external `ffmpeg` subprocesses).
pub fn decode_video_frame_rgb8(
    path: &str,
    rate: Rate,
    index: i64,
    max_width: u32,
) -> Result<(u32, u32, Vec<u8>), String> {
    if crate::packets::names_packets(path) {
        return Err(format!("{path}: packet footage uses compositor decode"));
    }
    let stamp = file_stamp(path);
    shared_footage()
        .pool
        .decode_rgb8(path, rate, stamp, index, max_width)
}

/// Open decoders, shared by reads on several threads.
pub struct DecoderPool {
    decoders: Mutex<Decoders>,
    /// Signalled when a decoder comes back.
    returned: Condvar,
}

/// Open decoders: those free, and those being read with the frame each
/// reads to.
#[derive(Default)]
struct Decoders {
    idle: Vec<Decoder>,
    busy: Vec<(u64, String, FileStamp, Rate, i64)>,
    lent: u64,
}

impl Decoders {
    fn lend(&mut self, path: &str, stamp: FileStamp, rate: Rate, index: i64) -> u64 {
        self.lent += 1;
        self.busy
            .push((self.lent, path.to_owned(), stamp, rate, index));
        self.lent
    }
}

impl DecoderPool {
    fn new() -> Self {
        Self {
            decoders: Mutex::new(Decoders::default()),
            returned: Condvar::new(),
        }
    }

    /// Frame `index` of `clip`'s file as straight RGBA at `size`, 16 bits a component for deep
    /// footage.
    fn picture(
        &self,
        clip: &ClipSource,
        stamp: FileStamp,
        index: i64,
        size: (u32, u32),
    ) -> Result<frame::Video, String> {
        let (loan, mut decoder) = self.checkout(clip, stamp, index)?;
        let read = decoder.picture(index, size, clip.deep.is_some());
        self.give_back(loan, decoder);
        read
    }

    /// Frame `index` of `clip`'s file for the GPU at `size`: as it decoded if the GPU can take it so,
    /// or else as [`Self::picture`] makes it.
    fn for_gpu(
        &self,
        clip: &ClipSource,
        stamp: FileStamp,
        index: i64,
        size: (u32, u32),
    ) -> Result<Arc<frame::Video>, String> {
        let (loan, mut decoder) = self.checkout(clip, stamp, index)?;
        let read = decoder.shown(index).cloned().and_then(|shown| {
            if !clip.alpha && (shown.width(), shown.height()) == size && yuv_of(&shown).is_some() {
                Ok(shown)
            } else {
                decoder
                    .picture(index, size, clip.deep.is_some())
                    .map(Arc::new)
            }
        });
        self.give_back(loan, decoder);
        read
    }

    /// Frame `index` of a clip at `size`: raw 10/12-bit planar YUV when `yuv_of` supports it
    /// natively at `size` (bypassing `libswscale`'s 10-bit scaling/dither bias so CPU matches
    /// `planes.wgsl`), or else straight RGBA (16-bit when `clip.deep`, else 8-bit) via
    /// [`Decoder::picture`].
    fn picture_or_yuv16(
        &self,
        clip: &ClipSource,
        stamp: FileStamp,
        index: i64,
        size: (u32, u32),
    ) -> Result<Arc<frame::Video>, String> {
        let (loan, mut decoder) = self.checkout(clip, stamp, index)?;
        let read = decoder.shown(index).cloned().and_then(|shown| {
            if !clip.alpha
                && (shown.width(), shown.height()) == size
                && yuv_of(&shown).is_some_and(|yuv| yuv.bits > 8)
            {
                Ok(shown)
            } else {
                decoder
                    .picture(index, size, clip.deep.is_some())
                    .map(Arc::new)
            }
        });
        self.give_back(loan, decoder);
        read
    }

    /// A decoder for `clip`'s file, lent with a token to give it back by:
    /// the free one that reads on to `index` soonest; else, after it, one
    /// being read to just before `index`; else one that seeks, or a new
    /// one.
    fn checkout(
        &self,
        clip: &ClipSource,
        stamp: FileStamp,
        index: i64,
    ) -> Result<(u64, Decoder), String> {
        self.checkout_path(&clip.path, clip.rate, stamp, index)
    }

    fn checkout_path(
        &self,
        path: &str,
        rate: Rate,
        stamp: FileStamp,
        index: i64,
    ) -> Result<(u64, Decoder), String> {
        let ahead = i64::from(rate.num()) * READ_AHEAD_SECONDS / i64::from(rate.den());
        let reads_on = |at: i64| at <= index && index - at <= ahead.max(1);
        let mut decoders = lock(&self.decoders);
        // Drop any stale idle decoders for this path if the underlying file changed on disk.
        decoders
            .idle
            .retain(|decoder| decoder.path != path || decoder.stamp == stamp);
        loop {
            let free = decoders
                .idle
                .iter()
                .enumerate()
                .filter(|(_, decoder)| {
                    decoder.path == path && decoder.stamp == stamp && decoder.rate == rate
                })
                .filter_map(|(at, decoder)| {
                    decoder
                        .position()
                        .filter(|position| reads_on(*position) || decoder.keeps(index))
                        .map(|position| (at, position))
                })
                .max_by_key(|(_, position)| *position)
                .map(|(at, _)| at);
            if let Some(at) = free {
                let decoder = decoders.idle.remove(at);
                return Ok((decoders.lend(path, stamp, rate, index), decoder));
            }
            // One being read to around it has it or soon will, whichever finishes first.
            let coming = decoders
                .busy
                .iter()
                .any(|(_, busy_path, busy_stamp, busy_rate, to)| {
                    busy_path == path
                        && *busy_stamp == stamp
                        && *busy_rate == rate
                        && (reads_on(*to) || (index..=index + KEPT_BEHIND as i64).contains(to))
                });
            if !coming {
                break;
            }
            decoders = self
                .returned
                .wait(decoders)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        let loan = decoders.lend(path, stamp, rate, index);
        if let Some(at) = decoders.idle.iter().rposition(|decoder| {
            decoder.path == path && decoder.stamp == stamp && decoder.rate == rate
        }) {
            return Ok((loan, decoders.idle.remove(at)));
        }
        drop(decoders);
        Decoder::open(path, stamp, rate)
            .map(|decoder| (loan, decoder))
            .inspect_err(|_| {
                lock(&self.decoders).busy.retain(|(lent, ..)| *lent != loan);
                self.returned.notify_all();
            })
    }

    /// Decode frame `index` of `path` at `rate`, scaled down to at most `max_width` wide
    /// (preserving aspect ratio with even height), returning packed `(width, height, rgb8)`.
    fn decode_rgb8(
        &self,
        path: &str,
        rate: Rate,
        stamp: FileStamp,
        index: i64,
        max_width: u32,
    ) -> Result<(u32, u32, Vec<u8>), String> {
        let (loan, mut decoder) = self.checkout_path(path, rate, stamp, index)?;
        let read = (|| {
            let shown = decoder.shown(index)?.clone();
            let (src_w, src_h) = (shown.width(), shown.height());
            if src_w == 0 || src_h == 0 {
                return Err(format!("{path}: decoded frame has empty dimensions"));
            }
            let target_w = if max_width > 0 && src_w > max_width {
                max_width
            } else {
                src_w
            }
            .max(2);
            let target_h = if target_w == src_w && src_h.is_multiple_of(2) {
                src_h.max(2)
            } else {
                let scaled = ((u64::from(src_h) * u64::from(target_w) + u64::from(src_w) / 2)
                    / u64::from(src_w)) as u32;
                ((scaled + 1) & !1).max(2)
            };
            let rgba = decoder.picture(index, (target_w, target_h), false)?;
            let w = rgba.width() as usize;
            let h = rgba.height() as usize;
            let stride = rgba.stride(0);
            let data = rgba.data(0);
            let mut rgb = Vec::with_capacity(w * h * 3);
            for y in 0..h {
                let row = &data[y * stride..y * stride + w * 4];
                for px in row.as_chunks::<4>().0 {
                    rgb.push(px[0]);
                    rgb.push(px[1]);
                    rgb.push(px[2]);
                }
            }
            Ok((rgba.width(), rgba.height(), rgb))
        })();
        self.give_back(loan, decoder);
        read
    }

    fn give_back(&self, loan: u64, decoder: Decoder) {
        let mut decoders = lock(&self.decoders);
        decoders.busy.retain(|(lent, ..)| *lent != loan);
        decoders.idle.push(Decoder {
            returned: Instant::now(),
            ..decoder
        });
        if decoders.idle.len() > MAX_DECODERS {
            decoders.idle.remove(0);
        }
        decoders
            .idle
            .retain(|decoder| decoder.returned.elapsed() < DECODER_IDLE);
        drop(decoders);
        self.returned.notify_all();
    }
}

/// The frames the compositor reads: each media clip's, in linear light, by
/// the clip's place in the scene. Backed by the process-shared decoder pool and
/// file-fingerprint-validated frame caches, with isolated per-instance errors.
pub struct Pictures {
    clips: Vec<ClipSource>,
    shared: &'static SharedFootage,
    problems: Mutex<BTreeMap<String, String>>,
}

impl Pictures {
    pub fn new(clips: Vec<ClipSource>) -> Self {
        Self {
            clips,
            shared: shared_footage(),
            problems: Mutex::new(BTreeMap::new()),
        }
    }

    /// Files that could not be read, with why.
    pub fn problems(&self) -> Vec<(String, String)> {
        lock(&self.problems)
            .iter()
            .map(|(path, problem)| (path.clone(), problem.clone()))
            .collect()
    }

    fn record_problem(&self, path: &str, problem: String) {
        lock(&self.problems).insert(path.to_owned(), problem);
    }

    /// Which frame of its media clip `index` shows at clip time `at`, counted from 0. No
    /// file is read to say it.
    pub fn frame_shown(&self, index: usize, at: Time) -> Option<i64> {
        Some(self.clips.get(index)?.frame_at_time(at))
    }

    /// The frame clip `index` shows at clip time `at`, decoded at `size`.
    pub fn picture(&self, index: usize, at: Time, size: (u32, u32)) -> Option<Arc<Picture>> {
        let clip = self.clips.get(index)?;
        let size = (size.0.max(1), size.1.max(1));
        match clip.showing(at) {
            Showing::Between(first, between) => self.between(clip, first, between, size),
            Showing::Frame(frame) => self.whole(clip, frame, size),
        }
    }

    /// The picture a fraction of the way from one frame of the file to the next.
    fn between(
        &self,
        clip: &ClipSource,
        first: i64,
        between: u16,
        size: (u32, u32),
    ) -> Option<Arc<Picture>> {
        let stamp = file_stamp(&clip.path);
        let key = (
            clip.path.clone(),
            stamp,
            (clip.rate.num(), clip.rate.den()),
            clip.retime.id(),
            first,
            size,
            between,
            clip.alpha,
            deep_key(clip.deep),
        );
        if let Some(picture) = lock(&self.shared.cache).get(&key) {
            return Some(picture);
        }
        let from_pic = self.whole(clip, first, size)?;
        let to_pic = self.whole(clip, first + 1, size)?;
        let along = f32::from(between) / 64.0;
        let picture = match clip.retime {
            Retime::Flow => Arc::new(gauge_raster::flow::interpolate(&from_pic, &to_pic, along)),
            _ => {
                if from_pic.w != to_pic.w || from_pic.h != to_pic.h {
                    if along < 0.5 {
                        from_pic.clone()
                    } else {
                        to_pic.clone()
                    }
                } else {
                    Arc::new(Picture::from_px(
                        from_pic.w,
                        from_pic.h,
                        gauge_raster::flow::mix_rgba_slices(&from_pic.px, &to_pic.px, along),
                    ))
                }
            }
        };
        lock(&self.shared.cache).insert(key, picture.clone());
        Some(picture)
    }

    /// Whether clip `index` plays frames a render model made (a `.gpb2` answer), which are
    /// float linear light already: [`Self::picture`] gives them, and there is nothing as it
    /// decoded for [`Self::decoded`] or [`Self::rgba`] to give.
    pub fn made_by_a_model(&self, index: usize) -> bool {
        self.clips
            .get(index)
            .is_some_and(|clip| crate::packets::names_packets(&clip.path))
    }

    /// Frame `frame` of a clip whose file is a render model's answer, at `size`: the floats
    /// the file holds through the clip's way into working light, with no table to clamp
    /// them, so light above 1.0 and below 0 is kept. At the file's own size no pixel is
    /// resampled, and each is the value its `f16` holds. None for a file that could not be
    /// read, whose problem is kept.
    fn made(&self, clip: &ClipSource, frame: i64, size: (u32, u32)) -> Option<Picture> {
        let read = crate::packets::PacketFootage::shared(&clip.path).and_then(|file| {
            let (w, h) = file.size();
            Ok((w as usize, h as usize, file.rgba(frame)?))
        });
        let (w, h, mut px) = read
            .inspect_err(|problem| self.record_problem(&clip.path, problem.clone()))
            .ok()?;
        if let Some(input) = clip.deep {
            for pixel in px.as_chunks_mut::<4>().0 {
                let [r, g, b] = input.apply([pixel[0], pixel[1], pixel[2]]);
                pixel[..3].copy_from_slice(&[r, g, b]);
            }
        }
        let picture = Picture::from_px(w, h, px);
        let (to_w, to_h) = (size.0 as usize, size.1 as usize);
        if (w, h) == (to_w, to_h) {
            return Some(picture);
        }
        let fit = gauge_draw::Affine::scale(to_w as f64 / w as f64, to_h as f64 / h as f64);
        Some(picture.transformed(to_w, to_h, &fit))
    }

    fn whole(&self, clip: &ClipSource, frame: i64, size: (u32, u32)) -> Option<Arc<Picture>> {
        let stamp = file_stamp(&clip.path);
        let key = (
            clip.path.clone(),
            stamp,
            (clip.rate.num(), clip.rate.den()),
            clip.retime.id(),
            frame,
            size,
            0,
            clip.alpha,
            deep_key(clip.deep),
        );
        if let Some(picture) = lock(&self.shared.cache).get(&key) {
            return Some(picture);
        }
        if crate::packets::names_packets(&clip.path) {
            let picture = Arc::new(self.made(clip, frame, size)?);
            lock(&self.shared.cache).insert(key, picture.clone());
            return Some(picture);
        }
        let decoded = match self.shared.pool.picture_or_yuv16(clip, stamp, frame, size) {
            Ok(decoded) => decoded,
            Err(problem) => {
                self.record_problem(&clip.path, problem);
                return None;
            }
        };
        let picture = Arc::new(
            if let Some(yuv) = yuv_of(&decoded).filter(|yuv| yuv.bits > 8) {
                let planes = gauge_raster::Yuv16Planes {
                    planes: yuv.planes,
                    strides: [
                        yuv.strides[0] as usize,
                        yuv.strides[1] as usize,
                        yuv.strides[2] as usize,
                    ],
                    size: (yuv.size.0 as usize, yuv.size.1 as usize),
                    chroma_shift: yuv.chroma_shift,
                    bits: yuv.bits as u8,
                    matrix: yuv.matrix,
                    full_range: yuv.full_range,
                };
                match clip.deep {
                    Some(input) => Picture::from_yuv16(planes, |code| input.convert(code)),
                    None => {
                        let decode = gauge_raster::transfer::decode_table();
                        Picture::from_yuv16(planes, |code| {
                            [
                                decode[((code[0] * 255.0).round() as usize).min(255)],
                                decode[((code[1] * 255.0).round() as usize).min(255)],
                                decode[((code[2] * 255.0).round() as usize).min(255)],
                            ]
                        })
                    }
                }
            } else {
                let (w, h) = (decoded.width() as usize, decoded.height() as usize);
                match clip.deep {
                    Some(input) => Picture::from_rgba16(
                        decoded.data(0),
                        (w, h),
                        decoded.stride(0),
                        clip.alpha,
                        |code| input.convert(code),
                    ),
                    None => {
                        Picture::from_rgba8(decoded.data(0), w, h, decoded.stride(0), clip.alpha)
                    }
                }
            },
        );
        lock(&self.shared.cache).insert(key, picture.clone());
        Some(picture)
    }

    /// The frame clip `index` shows at clip time `at`, decoded at `size`, in its planes if the GPU can
    /// take it so ([`yuv_of`]) or else as the straight RGBA it decodes to, for the GPU to take into
    /// linear light. At a moment between two frames of a clip that makes frames between frames,
    /// both of them, for the GPU to cross-fade once each is in linear light, as
    /// [`Self::picture`] does for a clip that cross-fades them. One that moves each along the
    /// motion between them is the CPU's to draw, and is not asked for here.
    pub fn decoded(&self, index: usize, at: Time, size: (u32, u32)) -> Option<Decoded> {
        let clip = self.clips.get(index)?;
        if crate::packets::names_packets(&clip.path) {
            return None;
        }
        let stamp = file_stamp(&clip.path);
        let size = (size.0.max(1), size.1.max(1));
        let frame = |frame: i64| {
            let key = (
                clip.path.clone(),
                stamp,
                (clip.rate.num(), clip.rate.den()),
                clip.retime.id(),
                frame,
                size,
                0,
                clip.alpha,
                deep_key(clip.deep),
            );
            // Not held while decoding: other frames go on.
            let kept = lock(&self.shared.decoded).get(&key);
            match kept {
                Some(picture) => Some(picture),
                None => match self.shared.pool.for_gpu(clip, stamp, frame, size) {
                    Ok(picture) => {
                        lock(&self.shared.decoded).insert(key, picture.clone());
                        Some(picture)
                    }
                    Err(problem) => {
                        self.record_problem(&clip.path, problem);
                        None
                    }
                },
            }
        };
        let (picture, toward) = match clip.showing(at) {
            Showing::Frame(shown) => (frame(shown)?, None),
            Showing::Between(first, between) => (
                frame(first)?,
                Some((frame(first + 1)?, f32::from(between) / 64.0)),
            ),
        };
        Some(Decoded {
            picture,
            toward,
            alpha: clip.alpha,
            deep: clip.deep,
        })
    }

    /// The frame clip `index` shows at clip time `at`, opaque RGBA at its
    /// own size as it is decoded: for a frame that is nothing but that
    /// clip.
    pub fn rgba(&self, index: usize, at: Time) -> Option<Vec<u8>> {
        let clip = self.clips.get(index)?;
        if crate::packets::names_packets(&clip.path) {
            return None;
        }
        let stamp = file_stamp(&clip.path);
        match self.shared.pool.picture(
            clip,
            stamp,
            clip.frame_at_time(at),
            (clip.width, clip.height),
        ) {
            Ok(picture) => Some(packed(&picture)),
            Err(problem) => {
                self.record_problem(&clip.path, problem);
                None
            }
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// A frame as it decoded, and how to read it.
pub struct Decoded {
    pub picture: Arc<frame::Video>,
    /// The frame after it and how far on toward that one the moment is, where the clip shows
    /// the two cross-faded.
    pub toward: Option<(Arc<frame::Video>, f32)>,
    pub alpha: bool,
    pub deep: Option<&'static InputTransform>,
}

/// A file, its `(len, mtime)` stamp, frame rate, retime mode, frame index, size, sub-frame fraction, alpha flag, and input transform.
type FrameKey = (
    String,
    FileStamp,
    (u32, u32),
    &'static str,
    i64,
    (u32, u32),
    u16,
    bool,
    usize,
);

/// Decoded frames, the least recently used dropped first past the budget.
struct FrameCache<T> {
    frames: HashMap<FrameKey, (Arc<T>, u64)>,
    bytes: usize,
    budget: usize,
    clock: u64,
    weigh: fn(&T) -> usize,
}

impl<T> FrameCache<T> {
    fn new(budget: usize, weigh: fn(&T) -> usize) -> Self {
        Self {
            frames: HashMap::new(),
            bytes: 0,
            budget,
            clock: 0,
            weigh,
        }
    }

    fn get(&mut self, key: &FrameKey) -> Option<Arc<T>> {
        self.clock += 1;
        let clock = self.clock;
        self.frames.get_mut(key).map(|(image, used)| {
            *used = clock;
            image.clone()
        })
    }

    fn insert(&mut self, key: FrameKey, image: Arc<T>) {
        let bytes = (self.weigh)(&image);
        if bytes > self.budget {
            return;
        }
        self.clock += 1;
        if let Some((old, _)) = self.frames.insert(key, (image, self.clock)) {
            self.bytes -= (self.weigh)(&old);
        }
        self.bytes += bytes;
        while self.bytes > self.budget {
            let Some(oldest) = self
                .frames
                .iter()
                .min_by_key(|(_, (_, used))| *used)
                .map(|(key, _)| key.clone())
            else {
                break;
            };
            if let Some((image, _)) = self.frames.remove(&oldest) {
                self.bytes -= (self.weigh)(&image);
            }
        }
    }
}

fn decoded_bytes(decoded: &frame::Video) -> usize {
    (0..decoded.planes())
        .map(|plane| decoded.stride(plane) * decoded.plane_height(plane) as usize)
        .sum()
}

/// A libav video frame owned by the decoder cache.
pub type VideoFrame = frame::Video;

/// Decoded planar YUV frame slices and color metadata, independent of GPU crate types.
pub struct YuvPlanes<'a> {
    pub planes: [&'a [u8]; 3],
    pub strides: [u32; 3],
    pub size: (u32, u32),
    pub chroma_shift: (u32, u32),
    pub bits: u32,
    pub matrix: gauge_color::Matrix,
    pub full_range: bool,
    pub chroma_smooth: bool,
}

/// `frame` as the GPU can take it in its planes, for a format and a color it knows how to make into
/// what libavfilter would. `None` for any other, which goes up as RGBA.
///
/// At 8 bits that is what comes out to the same bytes: a frame on the GPU is the same as the frame
/// with no effects that skips it, and a grade at 0 is not there. libswscale has a fast path for that
/// only on 64-bit ARM, for 4:2:0 and 4:2:2, at widths of 16 and even heights. Elsewhere it has other
/// ways, which the kernel does not go by. Deeper footage has no such frame to match, and comes within
/// 3 of 255.
pub fn yuv_of(frame: &VideoFrame) -> Option<YuvPlanes<'_>> {
    use ffmpeg::color::{Range as Levels, Space};
    use ffmpeg::format::Pixel;
    let ((across, down), bits, jpeg) = match frame.format() {
        Pixel::YUV420P => ((1, 1), 8, false),
        Pixel::YUV422P => ((1, 0), 8, false),
        Pixel::YUV444P => ((0, 0), 8, false),
        Pixel::YUVJ420P => ((1, 1), 8, true),
        Pixel::YUVJ422P => ((1, 0), 8, true),
        Pixel::YUVJ444P => ((0, 0), 8, true),
        Pixel::YUV420P10LE => ((1, 1), 10, false),
        Pixel::YUV422P10LE => ((1, 0), 10, false),
        Pixel::YUV444P10LE => ((0, 0), 10, false),
        Pixel::YUV420P12LE => ((1, 1), 12, false),
        Pixel::YUV422P12LE => ((1, 0), 12, false),
        Pixel::YUV444P12LE => ((0, 0), 12, false),
        _ => return None,
    };
    if bits == 8 {
        let fast_path = cfg!(target_arch = "aarch64")
            && across == 1
            && frame.width().is_multiple_of(16)
            && frame.height().is_multiple_of(1 << down);
        if !fast_path {
            return None;
        }
    }
    // As libswscale goes by a frame's tags: with none it takes BT.601.
    let matrix = match frame.color_space() {
        Space::BT709 => gauge_color::Matrix::Bt709,
        Space::BT2020NCL => gauge_color::Matrix::Bt2020Ncl,
        Space::Unspecified | Space::SMPTE170M | Space::BT470BG => gauge_color::Matrix::Bt601,
        _ => return None,
    };
    let stride = |plane: usize| u32::try_from(frame.stride(plane)).ok();
    Some(YuvPlanes {
        planes: [frame.data(0), frame.data(1), frame.data(2)],
        strides: [stride(0)?, stride(1)?, stride(2)?],
        size: (frame.width(), frame.height()),
        chroma_shift: (across, down),
        bits,
        matrix,
        full_range: jpeg || frame.color_range() == Levels::JPEG,
        // Pin 10/12-bit CPU `Convert::new` to `scale=flags=neighbor` so both CPU and GPU repeat
        // chroma consistently across FFmpeg 9.0 and 9.1+ (where libswscale changed default 10-bit
        // horizontal chroma upsampling).
        chroma_smooth: false,
    })
}

fn picture_bytes(picture: &Picture) -> usize {
    picture.px.len() * std::mem::size_of::<f32>()
}

pub fn init() -> Result<(), String> {
    static INIT: OnceLock<Result<(), String>> = OnceLock::new();
    INIT.get_or_init(|| {
        ffmpeg::init()
            .map(|()| ffmpeg::log::set_level(ffmpeg::log::Level::Error))
            .map_err(|error| error.to_string())
    })
    .clone()
}

/// One open file, read forward frame by frame.
struct Decoder {
    path: String,
    stamp: FileStamp,
    input: Input,
    decoder: decoder::Video,
    stream: usize,
    time_base: (i64, i64),
    /// The timestamp of the media's first frame.
    first: i64,
    rate: Rate,
    /// The last frame read and the one after it, read ahead to see where
    /// the last one ends.
    current: Option<(i64, Arc<frame::Video>)>,
    ahead: Option<(i64, Arc<frame::Video>)>,
    /// The frames read before `current`, oldest first, one after the other.
    behind: VecDeque<(i64, Arc<frame::Video>)>,
    /// Frames this decoder has been given by libav, to say what reading costs.
    read: u64,
    /// When it was last given back.
    returned: Instant,
    eof: bool,
    convert: Option<Convert>,
}

impl Decoder {
    fn open(path: &str, stamp: FileStamp, rate: Rate) -> Result<Self, String> {
        init()?;
        let failed = |error: ffmpeg::Error| format!("{path}: {error}");
        let input = ffmpeg::format::input(&path).map_err(failed)?;
        let (stream, time_base, first, parameters) = {
            let stream = input
                .streams()
                .best(media::Type::Video)
                .ok_or_else(|| format!("{path}: no picture"))?;
            let time_base = stream.time_base();
            let start = stream.start_time();
            (
                stream.index(),
                (
                    i64::from(time_base.numerator()),
                    i64::from(time_base.denominator()).max(1),
                ),
                if start == ffmpeg::ffi::AV_NOPTS_VALUE {
                    0
                } else {
                    start
                },
                stream.parameters(),
            )
        };
        let decoder = ffmpeg::codec::context::Context::from_parameters(parameters)
            .and_then(|mut context| {
                // Decode on every core, as FFmpeg's command line does.
                context.set_threading(ffmpeg::codec::threading::Config::kind(
                    ffmpeg::codec::threading::Type::Frame,
                ));
                context.decoder().video()
            })
            .map_err(failed)?;
        Ok(Self {
            path: path.to_owned(),
            stamp,
            input,
            decoder,
            stream,
            time_base,
            first,
            rate,
            current: None,
            ahead: None,
            behind: VecDeque::new(),
            read: 0,
            returned: Instant::now(),
            eof: false,
            convert: None,
        })
    }

    /// The index of the last frame read, by the media's rate.
    fn position(&self) -> Option<i64> {
        self.current.as_ref().map(|(pts, _)| self.index_of(*pts))
    }

    /// Whether frame `index` is among those kept behind the last one read.
    fn keeps(&self, index: i64) -> bool {
        self.kept(index).is_some()
    }

    /// The frame kept behind the last one read that frame `index` shows: the last starting by its
    /// start, give or take half a frame, as [`Self::shown`] takes it, with a later one kept to
    /// show where it ends.
    fn kept(&self, index: i64) -> Option<&Arc<frame::Video>> {
        let limit = (self.pts_of(index) + self.pts_of(index + 1)) / 2;
        // Only behind: at the last one read or past it, reading goes on as ever.
        if self.current.as_ref().is_none_or(|(pts, _)| *pts <= limit) {
            return None;
        }
        self.behind
            .iter()
            .rev()
            .find(|(pts, _)| *pts <= limit)
            .map(|(_, frame)| frame)
    }

    /// Where frame `index` starts, in the stream's time base.
    fn pts_of(&self, index: i64) -> i64 {
        let (num, den) = self.time_base;
        let ticks = i128::from(index) * i128::from(self.rate.den()) * i128::from(den);
        let per = i128::from(self.rate.num()) * i128::from(num.max(1));
        self.first + (ticks + per / 2).div_euclid(per) as i64
    }

    fn index_of(&self, pts: i64) -> i64 {
        let (num, den) = self.time_base;
        let ticks = i128::from(pts - self.first) * i128::from(num) * i128::from(self.rate.num());
        let per = i128::from(den) * i128::from(self.rate.den());
        // Rounded, as `pts_of` rounds.
        (ticks + per / 2).div_euclid(per) as i64
    }

    /// Frame `index` as straight RGBA at `size`, 16 bits a component when `deep`: the last frame
    /// starting by its start, give or take half a frame for timestamps that round.
    fn picture(
        &mut self,
        index: i64,
        size: (u32, u32),
        deep: bool,
    ) -> Result<frame::Video, String> {
        let shown = self.shown(index)?.clone();
        let mut convert = match self.convert.take() {
            Some(convert) if convert.fits(&shown, size, deep) => convert,
            _ => Convert::new(&shown, size, deep)
                .map_err(|error| format!("{}: {error}", self.path))?,
        };
        // The filter takes the frame it is given and leaves it empty, so it
        // gets a copy: the frame read stays to be drawn again, at another
        // size or for another layer.
        let picture = convert
            .run(&shown.as_ref().clone())
            .map_err(|error| format!("{}: {error}", self.path));
        self.convert = Some(convert);
        picture
    }

    /// Frame `index` as it decoded: the last frame starting by its start, give or take half a frame
    /// for timestamps that round.
    fn shown(&mut self, index: i64) -> Result<&Arc<frame::Video>, String> {
        if self.keeps(index) {
            return self
                .kept(index)
                .ok_or_else(|| format!("{}: frame {index} could not be read", self.path));
        }
        let target = self.pts_of(index);
        let limit = (target + self.pts_of(index + 1)) / 2;
        let ahead = i64::from(self.rate.num()) * READ_AHEAD_SECONDS / i64::from(self.rate.den());
        let far = self.pts_of(index - ahead.max(1));
        let reads_on = self
            .current
            .as_ref()
            .is_some_and(|(pts, _)| (far..=limit).contains(pts));
        if !reads_on {
            self.seek(target)?;
        }
        loop {
            if self.ahead.is_none() {
                self.ahead = self.next()?;
            }
            match &self.ahead {
                Some((pts, _)) if *pts <= limit => {
                    if let Some(passed) = self.current.take() {
                        if self.behind.len() == KEPT_BEHIND {
                            self.behind.pop_front();
                        }
                        self.behind.push_back(passed);
                    }
                    self.current = self.ahead.take();
                }
                _ => break,
            }
        }
        // Before the first frame, the first frame shows.
        self.current
            .as_ref()
            .or(self.ahead.as_ref())
            .map(|(_, frame)| frame)
            .ok_or_else(|| format!("{}: frame {index} could not be read", self.path))
    }

    fn seek(&mut self, pts: i64) -> Result<(), String> {
        let (num, den) = self.time_base;
        let micros = (i128::from(pts) * i128::from(num) * 1_000_000).div_euclid(i128::from(den));
        let micros = micros as i64;
        if self.input.seek(micros, ..micros).is_err() {
            // Some files cannot seek; read them again from the top.
            *self = Self::open(&self.path, self.stamp, self.rate)?;
            return Ok(());
        }
        self.decoder.flush();
        self.current = None;
        self.ahead = None;
        self.behind.clear();
        self.eof = false;
        Ok(())
    }

    /// The next frame in decode order with its timestamp, or `None` at the
    /// end.
    fn next(&mut self) -> Result<Option<(i64, Arc<frame::Video>)>, String> {
        loop {
            let mut decoded = frame::Video::empty();
            match self.decoder.receive_frame(&mut decoded) {
                Ok(()) => {
                    let pts = decoded.timestamp().unwrap_or_else(|| {
                        self.ahead
                            .as_ref()
                            .or(self.current.as_ref())
                            .map_or(self.first, |(pts, _)| pts + self.pts_of(1) - self.first)
                    });
                    self.read += 1;
                    return Ok(Some((pts, Arc::new(decoded))));
                }
                Err(ffmpeg::Error::Eof) => return Ok(None),
                Err(error) if is_again(&error) => {}
                Err(error) => return Err(format!("{}: {error}", self.path)),
            }
            if self.eof {
                return Ok(None);
            }
            match self.input.packets().next() {
                Some((stream, packet)) if stream.index() == self.stream => {
                    match self.decoder.send_packet(&packet) {
                        Ok(()) => {}
                        Err(error) if is_again(&error) => {}
                        Err(ffmpeg::Error::Eof) => self.eof = true,
                        // A damaged packet: read on.
                        Err(_) => {}
                    }
                }
                Some(_) => {}
                None => {
                    self.eof = true;
                    // Untold, a decoder keeps the frames it holds, and the footage ends early.
                    if let Err(error) = self.decoder.send_eof() {
                        log::warn!("{}: the decoder was not told the end: {error}", self.path);
                    }
                }
            }
        }
    }
}

fn is_again(error: &ffmpeg::Error) -> bool {
    matches!(error, ffmpeg::Error::Other { errno } if *errno == ffmpeg::util::error::EAGAIN)
}

/// A filter graph turning decoded frames of one format and size into RGBA
/// of another size.
struct Convert {
    graph: filter::Graph,
    input: (ffmpeg::format::Pixel, u32, u32),
    size: (u32, u32),
    deep: bool,
}

impl Convert {
    fn new(frame: &frame::Video, size: (u32, u32), deep: bool) -> Result<Self, ffmpeg::Error> {
        let (width, height) = (frame.width(), frame.height());
        let format = frame.format();
        let name = format
            .descriptor()
            .map(|descriptor| descriptor.name().to_owned())
            .filter(|name| !name.is_empty() && name != "none")
            .unwrap_or_else(|| "yuv420p".to_owned());
        let aspect = frame.aspect_ratio();
        let aspect = if aspect.numerator() <= 0 || aspect.denominator() <= 0 {
            (1, 1)
        } else {
            (aspect.numerator(), aspect.denominator())
        };
        let args = format!(
            "video_size={width}x{height}:pix_fmt={name}:time_base=1/1:pixel_aspect={}/{}",
            aspect.0, aspect.1
        );
        let out = if deep { "rgba64le" } else { "rgba" };
        let spec = if (width, height) == size {
            if deep {
                format!("scale=flags=neighbor,format={out}")
            } else {
                format!("format={out}")
            }
        } else {
            format!("scale=w={}:h={}:flags=bicubic,format={out}", size.0, size.1)
        };
        let mut graph = filter::Graph::new();
        let buffer = filter::find("buffer").ok_or(ffmpeg::Error::FilterNotFound)?;
        let sink = filter::find("buffersink").ok_or(ffmpeg::Error::FilterNotFound)?;
        graph.add(&buffer, "in", &args)?;
        graph.add(&sink, "out", "")?;
        graph.output("in", 0)?.input("out", 0)?.parse(&spec)?;
        graph.validate()?;
        Ok(Self {
            graph,
            input: (format, width, height),
            size,
            deep,
        })
    }

    fn fits(&self, frame: &frame::Video, size: (u32, u32), deep: bool) -> bool {
        self.input == (frame.format(), frame.width(), frame.height())
            && self.size == size
            && self.deep == deep
    }

    fn run(&mut self, frame: &frame::Video) -> Result<frame::Video, String> {
        let mut source = self
            .graph
            .get("in")
            .ok_or("the filter graph has no source")?;
        source
            .source()
            .add(frame)
            .map_err(|error| error.to_string())?;
        let mut sink = self
            .graph
            .get("out")
            .ok_or("the filter graph has no sink")?;
        let mut rgba = frame::Video::empty();
        sink.sink()
            .frame(&mut rgba)
            .map_err(|error| error.to_string())?;
        Ok(rgba)
    }
}

/// RGBA rows packed together, opaque.
fn packed(rgba: &frame::Video) -> Vec<u8> {
    let (width, height) = (rgba.width() as usize, rgba.height() as usize);
    let (stride, data) = (rgba.stride(0), rgba.data(0));
    let mut out = Vec::with_capacity(width * height * 4);
    for y in 0..height {
        out.extend_from_slice(&data[y * stride..y * stride + width * 4]);
    }
    for pixel in out.as_chunks_mut::<4>().0 {
        pixel[3] = 255;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clip(source_in: i64, speed: &str, duration: i64) -> ClipSource {
        ClipSource {
            path: String::new(),
            rate: Rate::FPS_24,
            frames: 240,
            width: 16,
            height: 9,
            alpha: false,
            deep: None,
            retime: Retime::Frames,
            map: TimeMap::new(
                Time::ZERO,
                Rate::FPS_24.time_of(duration),
                Rate::FPS_24.time_of(source_in),
                &gauge_model::Ratio::parse(speed).unwrap().into(),
            )
            .into_owned(),
        }
    }

    /// A small H.264 file with a keyframe every half second, or none where FFmpeg is not installed.
    #[expect(
        clippy::disallowed_methods,
        reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
    )]
    fn encoded(directory: &std::path::Path) -> Option<String> {
        let path = directory.join("clip.mp4");
        let program = std::env::var("GAUGE_FFMPEG").unwrap_or_else(|_| "ffmpeg".to_owned());
        let made = std::process::Command::new(program)
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
            ])
            .args([
                "testsrc2=s=64x64:r=24:d=4",
                "-pix_fmt",
                "yuv420p",
                "-g",
                "12",
            ])
            .arg(&path)
            .status();
        if !made.is_ok_and(|status| status.success()) {
            eprintln!("skipped: no ffmpeg to make a file with");
            return None;
        }
        Some(path.to_string_lossy().into_owned())
    }

    fn file_clip(path: &str) -> ClipSource {
        ClipSource {
            path: path.to_owned(),
            frames: 96,
            width: 64,
            height: 64,
            ..clip(0, "1", 96)
        }
    }

    /// The order three drawers finish three frames at a time in, when the second is the quickest.
    fn drawers_order(frames: i64) -> impl Iterator<Item = i64> {
        (0..frames / 3).flat_map(|at| [3 * at + 1, 3 * at, 3 * at + 2])
    }

    #[test]
    fn frames_drawn_out_of_order_on_one_decoder_do_not_open_more() {
        let directory = tempfile::tempdir().unwrap();
        let Some(path) = encoded(directory.path()) else {
            return;
        };
        let clip = file_clip(&path);
        let stamp = file_stamp(&clip.path);
        let pool = DecoderPool::new();
        for index in drawers_order(90) {
            assert!(
                pool.picture(&clip, stamp, index, (64, 64)).is_ok(),
                "frame {index}"
            );
        }
        let decoders = lock(&pool.decoders);
        assert_eq!(decoders.idle.len(), 1, "one decoder is enough");
        assert!(
            decoders.idle[0].read <= 92,
            "read {} frames for 90",
            decoders.idle[0].read
        );
    }
}
