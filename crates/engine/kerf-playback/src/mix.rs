//! The program's sound, mixed live by the mixer a render and the compositor hear it through
//! (`kerf_audio`), with each media file's sound decoded by libav as it plays.

use crate::libav;
use crate::PlaybackError;
use ffmpeg_next as ffmpeg;
use ffmpeg_next::format::context::Input;
use ffmpeg_next::util::format::Sample;
use ffmpeg_next::{decoder, filter, media, ChannelLayout, Rescale};
use kerf_audio::Program;
use kerf_audio::RATE as SAMPLE_RATE;
use kerf_compose::CompiledWorldsheet;
use kerf_model::{Id, Time, TrackKind};
use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};

/// The mix is stereo, as a render's is.
pub(crate) const CHANNELS: usize = 2;
/// How far before where it is read a file's decoding starts after a seek, as FFmpeg's command
/// line seeks an input with reordered pictures (`3 * AV_TIME_BASE / 23`): the first samples heard
/// come out of a decoder that has warmed up.
const PREROLL_MICROS: i64 = 3_000_000 / 23;
/// How much of a file is decoded at once for a read before what is decoded: a clip played
/// backward reads its media backward.
const BACKWARD: i64 = 4 * SAMPLE_RATE as i64;
/// How far past what is decoded a read decodes on to, rather than seeking.
const AHEAD: i64 = 2 * SAMPLE_RATE as i64;

/// The program's sound from some time on, stereo at [`SAMPLE_RATE`].
pub(crate) struct Mixer {
    /// `None` for a program that cannot be mixed, which plays silence.
    mixer: Option<kerf_audio::Mixer>,
    /// The program sample the next frame mixed plays at.
    cursor: i64,
}

/// Tail margin (10 s) retained before seek position when windowing playback audio.
const PLAYBACK_WINDOW_MARGIN: i64 = 10 * SAMPLE_RATE as i64;

impl Mixer {
    /// Mix `program` from `at` seconds of it on.
    pub fn new(program: Option<&Program>, at: f64) -> Self {
        let clamped_at = at.max(0.0);
        let at_time = Time::from_seconds(clamped_at).unwrap_or(Time::ZERO);
        let cursor = kerf_audio::sample_of(at_time);
        Self {
            mixer: program.map(|program| {
                if cursor > PLAYBACK_WINDOW_MARGIN {
                    let (windowed, _, _) =
                        program.window(at_time, program.duration(), PLAYBACK_WINDOW_MARGIN);
                    kerf_audio::Mixer::new(&windowed, media(), cursor)
                } else {
                    kerf_audio::Mixer::new(program, media(), cursor)
                }
            }),
            cursor,
        }
    }

    /// The next `frames` frames of the mix, interleaved.
    pub fn mix(&mut self, frames: usize) -> Vec<f32> {
        let mut mixed = vec![0.0; frames * CHANNELS];
        if let Some(mixer) = &mut self.mixer {
            mixer.pull(&mut mixed);
        }
        self.cursor += frames as i64;
        mixed
    }

    /// The program time, in seconds, the next frame mixed plays at.
    pub fn position(&self) -> f64 {
        self.cursor as f64 / f64::from(SAMPLE_RATE)
    }
}

/// The sound of the program `plan` is of with only the audio tracks `solo` of
/// its program sequence heard, for monitoring: the others are muted in a
/// copy, so a solo mixes exactly as a render of those tracks would, nested
/// sequences, live foley, 4D BVH acoustics, and `TimeWarp` included, and the
/// project itself never changes. A track muted in the project stays muted.
/// `None` when no id in `solo` names an audio track of the program sequence,
/// and the whole mix plays.
pub(crate) fn soloed_sounds(plan: &CompiledWorldsheet, solo: &[Id]) -> Option<Option<Program>> {
    let project = plan.project();
    let sequence = plan.sequence();
    let seq_idx = project
        .sequences
        .iter()
        .position(|other| other.id == sequence.id)?;
    let heard = |kind: TrackKind, id: &Id| kind == TrackKind::Audio && solo.contains(id);
    if !sequence
        .tracks
        .iter()
        .any(|track| heard(track.kind, &track.id))
    {
        return None;
    }
    let mut soloed = kerf_model::Project::clone(project);
    for track in &mut soloed.sequences[seq_idx].tracks {
        if track.kind == TrackKind::Audio && !heard(track.kind, &track.id) {
            track.muted = true;
        }
    }
    let compiled = CompiledWorldsheet::compile_in_dir(
        &soloed,
        plan.catalog(),
        Some(sequence.id.as_str()),
        plan.base_dir(),
    )
    .inspect_err(|error| log::warn!("the solo plays no sound: {error}"))
    .ok();
    Some(compiled.and_then(|ws| {
        ws.sound()
            .inspect_err(|error| log::warn!("the solo plays no sound: {error}"))
            .ok()
            .cloned()
    }))
}

/// Media files' sound, as the mixer reads it while it plays: each read as it is needed.
fn media() -> Arc<dyn kerf_audio::Library> {
    static MEDIA: OnceLock<Arc<dyn kerf_audio::Library>> = OnceLock::new();
    MEDIA.get_or_init(|| Arc::new(Media)).clone()
}

struct Media;

impl kerf_audio::Library for Media {
    fn open(&self, path: &str) -> Option<Box<dyn kerf_audio::Reader>> {
        // A file that cannot be read is silent, as a clip whose media is missing is.
        Streamed::open(path)
            .inspect_err(|error| log::warn!("{path} plays no sound: {error}"))
            .ok()
            .map(|streamed| Box::new(streamed) as Box<dyn kerf_audio::Reader>)
    }
}

/// A media file's sound, decoded by libav into stereo floats at [`SAMPLE_RATE`] around where it
/// is read: on from there as it plays, a few seconds at a time behind it as it is read
/// backward, and from anywhere after a seek. Its samples are timed from the file's start as
/// FFmpeg's command line times them, past the samples a codec primes with.
struct Streamed {
    input: Input,
    decoder: decoder::Audio,
    graph: filter::Graph,
    stream: usize,
    time_base: ffmpeg::Rational,
    rate: i32,
    /// The file's own start, in microseconds.
    first: i64,
    /// Where the next frame starts, in samples at `rate` from the file's start, for a frame
    /// without a timestamp.
    expected: Option<i64>,
    /// No more packets are read; `flushed` once the filters know it.
    eof: bool,
    flushed: bool,
    /// The samples decoded, interleaved, from file sample `base` on; `None` until the first
    /// frame since the file was opened or sought in says where they start.
    decoded: VecDeque<f32>,
    base: Option<i64>,
    /// The file sample decoding was last started for: nothing before `base` from here on is
    /// in the file.
    from: i64,
}

impl Streamed {
    fn open(path: &str) -> Result<Self, PlaybackError> {
        libav::ensure_init().map_err(audio_error)?;
        let input = ffmpeg::format::input(&path).map_err(ffmpeg_error)?;
        // The first sound, as a render mixes it: not libav's best, which ranks by flags,
        // bit rate and what it read while probing.
        let (stream, time_base, parameters) = {
            let stream = input
                .streams()
                .find(|stream| stream.parameters().medium() == media::Type::Audio)
                .ok_or_else(|| PlaybackError::Audio(format!("{path}: no audio stream")))?;
            (stream.index(), stream.time_base(), stream.parameters())
        };
        let decoder = ffmpeg::codec::context::Context::from_parameters(parameters)
            .and_then(|context| {
                let mut decoder = context.decoder();
                decoder.set_packet_time_base(time_base);
                decoder.audio()
            })
            .map_err(ffmpeg_error)?;
        let rate = decoder.rate().max(1) as i32;
        // SAFETY: `input` owns a valid, opened format context.
        #[expect(
            unsafe_code,
            reason = "ffmpeg-next has no accessor for the format context's start_time"
        )]
        let first = unsafe { (*input.as_ptr()).start_time };
        let first = if first == ffmpeg::ffi::AV_NOPTS_VALUE {
            0
        } else {
            first
        };
        let graph = clip_graph(&decoder, rate, "anull")?;
        Ok(Self {
            input,
            decoder,
            graph,
            stream,
            time_base,
            rate,
            first,
            expected: None,
            eof: false,
            flushed: false,
            decoded: VecDeque::new(),
            base: None,
            from: 0,
        })
    }

    /// Decode again from a little before file sample `at`.
    fn seek(&mut self, at: i64) -> Result<(), PlaybackError> {
        let micros = at * 1_000_000 / i64::from(SAMPLE_RATE) + self.first - PREROLL_MICROS;
        // A seek that fails reads from where the file is, which is timed just the same.
        let _ = self.input.seek(micros, ..micros);
        self.decoder.flush();
        self.graph = clip_graph(&self.decoder, self.rate, "anull")?;
        self.expected = None;
        self.eof = false;
        self.flushed = false;
        self.decoded.clear();
        self.base = None;
        self.from = at;
        Ok(())
    }

    /// The file sample after the last decoded.
    fn end(&self) -> Option<i64> {
        self.base
            .map(|base| base + (self.decoded.len() / CHANNELS) as i64)
    }

    /// Decode some more; false once the file has no more.
    fn more(&mut self) -> Result<bool, PlaybackError> {
        loop {
            let mut filtered = ffmpeg::frame::Audio::empty();
            let pulled = self
                .graph
                .get("out")
                .ok_or_else(|| PlaybackError::Audio("missing abuffersink".into()))?
                .sink()
                .frame(&mut filtered);
            match pulled {
                Ok(()) => {
                    let samples = libav::packed_f32(&filtered).map_err(audio_error)?;
                    if !samples.is_empty() {
                        self.decoded.extend(samples);
                        return Ok(true);
                    }
                }
                Err(error) if libav::is_eof(&error) => return Ok(false),
                Err(error) if libav::is_again(&error) => {
                    if self.flushed {
                        return Ok(false);
                    }
                    self.pump()?;
                }
                Err(error) => return Err(ffmpeg_error(error)),
            }
        }
    }

    fn pump(&mut self) -> Result<(), PlaybackError> {
        if self.eof {
            self.flushed = true;
            if let Some(mut source) = self.graph.get("in")
                && let Err(error) = source.source().flush()
            {
                log::warn!(
                    "the filters were not told the sound ended, so they may hold back its last: {error}"
                );
            }
            return Ok(());
        }
        let packet = self
            .input
            .packets()
            .next()
            .map(|(stream, packet)| (stream.index(), packet));
        match packet {
            Some((index, packet)) if index == self.stream => {
                loop {
                    match self.decoder.send_packet(&packet) {
                        Ok(()) => break,
                        Err(error) if libav::is_again(&error) => self.drain()?,
                        Err(error) if libav::is_eof(&error) => {
                            self.eof = true;
                            break;
                        }
                        Err(error) => return Err(ffmpeg_error(error)),
                    }
                }
                self.drain()
            }
            Some(_) => Ok(()),
            None => {
                self.eof = true;
                if let Err(error) = self.decoder.send_eof() {
                    log::warn!(
                        "the decoder was not told its input ended, so it may hold back its last sound: {error}"
                    );
                }
                self.drain()
            }
        }
    }

    /// Hand the decoded frames to the filters, timed from the file's start in samples, as
    /// FFmpeg's command line times them.
    fn drain(&mut self) -> Result<(), PlaybackError> {
        let zero = self
            .first
            .rescale(ffmpeg::rescale::TIME_BASE, self.time_base);
        let mut decoded = ffmpeg::frame::Audio::empty();
        loop {
            match self.decoder.receive_frame(&mut decoded) {
                Ok(()) => {}
                Err(error) if libav::is_again(&error) || libav::is_eof(&error) => return Ok(()),
                Err(error) => return Err(ffmpeg_error(error)),
            }
            let Some(at) = decoded
                .timestamp()
                .map(|at| (at - zero).rescale(self.time_base, (1, self.rate)))
                .or(self.expected)
            else {
                continue;
            };
            self.expected = Some(at + decoded.samples() as i64);
            if self.base.is_none() {
                // What comes out of the filters starts where this does.
                self.base =
                    Some((i128::from(at) * i128::from(SAMPLE_RATE) / i128::from(self.rate)) as i64);
            }
            decoded.set_pts(Some(at));
            self.graph
                .get("in")
                .ok_or_else(|| PlaybackError::Audio("missing abuffer source".into()))?
                .source()
                .add(&decoded)
                .map_err(ffmpeg_error)?;
        }
    }
}

impl kerf_audio::Reader for Streamed {
    fn read(&mut self, first: i64, out: &mut [f32]) {
        out.fill(0.0);
        let end = first + (out.len() / CHANNELS) as i64;
        let back = (end - BACKWARD).max(0);
        let behind = back < self.from && self.base.is_some_and(|base| first < base);
        let far = self.end().is_some_and(|decoded| first > decoded + AHEAD);
        let sought = if behind {
            self.seek(back)
        } else if far {
            self.seek(first)
        } else {
            Ok(())
        };
        if sought.is_err() {
            return;
        }
        while self.end().is_none_or(|decoded| decoded < end) {
            match self.more() {
                Ok(true) => {}
                Ok(false) | Err(_) => break,
            }
        }
        let Some(base) = self.base else {
            return;
        };
        // What a backward read reaches back to is kept; what is further behind is let go.
        let keep = (first - BACKWARD - base).clamp(0, (self.decoded.len() / CHANNELS) as i64);
        self.decoded.drain(..keep as usize * CHANNELS);
        let base = base + keep;
        self.base = Some(base);
        let (from, to) = (first.max(base), end.min(self.end().unwrap_or(base)));
        for at in from..to {
            let (into, held) = (
                (at - first) as usize * CHANNELS,
                (at - base) as usize * CHANNELS,
            );
            out[into] = self.decoded[held];
            out[into + 1] = self.decoded[held + 1];
        }
    }
}

/// The graph that runs a clip's `chain` on what `decoder` decodes, into
/// packed stereo floats at [`SAMPLE_RATE`].
fn clip_graph(
    decoder: &decoder::Audio,
    rate: i32,
    chain: &str,
) -> Result<filter::Graph, PlaybackError> {
    let layout = decoder.channel_layout();
    let layout = if layout.is_empty() {
        ChannelLayout::default(i32::from(decoder.channels()))
    } else {
        layout
    };
    let args = format!(
        "time_base=1/{rate}:sample_rate={rate}:sample_fmt={}:channel_layout=0x{:x}",
        decoder.format().name(),
        layout.bits()
    );
    graph(&args, chain, SAMPLE_RATE, ChannelLayout::STEREO)
}

/// `chain` from an `abuffer` taking `args`, into packed floats at `rate`
/// in `layout`.
fn graph(
    args: &str,
    chain: &str,
    rate: u32,
    layout: ChannelLayout,
) -> Result<filter::Graph, PlaybackError> {
    let mut graph = filter::Graph::new();
    let buffer = filter::find("abuffer")
        .ok_or_else(|| PlaybackError::Audio("libavfilter abuffer is unavailable".into()))?;
    let sink = filter::find("abuffersink")
        .ok_or_else(|| PlaybackError::Audio("libavfilter abuffersink is unavailable".into()))?;
    graph.add(&buffer, "in", args).map_err(ffmpeg_error)?;
    graph.add(&sink, "out", "").map_err(ffmpeg_error)?;
    let chain = format!(
        "{chain},aformat=sample_fmts=flt:sample_rates={rate}:channel_layouts=0x{:x}",
        layout.bits()
    );
    graph
        .output("in", 0)
        .map_err(ffmpeg_error)?
        .input("out", 0)
        .map_err(ffmpeg_error)?
        .parse(&chain)
        .map_err(ffmpeg_error)?;
    graph.validate().map_err(ffmpeg_error)?;
    Ok(graph)
}

/// The mix resampled for an output device that takes another rate or
/// other channels.
pub(crate) struct Resampler {
    graph: filter::Graph,
    pts: i64,
}

impl Resampler {
    /// `None` when the device takes the mix as it is.
    pub fn new(rate: u32, channels: usize) -> Result<Option<Self>, PlaybackError> {
        if rate == SAMPLE_RATE && channels == CHANNELS {
            return Ok(None);
        }
        let args = format!(
            "time_base=1/{SAMPLE_RATE}:sample_rate={SAMPLE_RATE}:sample_fmt=flt:channel_layout=stereo"
        );
        let layout = ChannelLayout::default(channels.max(1) as i32);
        let graph = graph(&args, &format!("aresample={}", rate.max(1)), rate, layout)?;
        Ok(Some(Self { graph, pts: 0 }))
    }

    /// The device's samples for `mixed`, interleaved; the resampler keeps
    /// back the few it needs to filter on.
    pub fn convert(&mut self, mixed: &[f32]) -> Result<Vec<f32>, PlaybackError> {
        let frames = mixed.len() / CHANNELS;
        let mut frame = ffmpeg::frame::Audio::new(
            Sample::F32(ffmpeg::format::sample::Type::Packed),
            frames,
            ChannelLayout::STEREO,
        );
        frame.set_rate(SAMPLE_RATE);
        frame.set_pts(Some(self.pts));
        self.pts += frames as i64;
        for (bytes, sample) in frame
            .data_mut(0)
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(mixed)
        {
            bytes.copy_from_slice(&sample.to_ne_bytes());
        }
        self.graph
            .get("in")
            .ok_or_else(|| PlaybackError::Audio("missing abuffer source".into()))?
            .source()
            .add(&frame)
            .map_err(ffmpeg_error)?;
        let mut converted = Vec::new();
        loop {
            let mut out = ffmpeg::frame::Audio::empty();
            let pulled = self
                .graph
                .get("out")
                .ok_or_else(|| PlaybackError::Audio("missing abuffersink".into()))?
                .sink()
                .frame(&mut out);
            match pulled {
                Ok(()) => converted.extend(libav::packed_f32(&out).map_err(audio_error)?),
                Err(error) if libav::is_again(&error) || libav::is_eof(&error) => {
                    return Ok(converted)
                }
                Err(error) => return Err(ffmpeg_error(error)),
            }
        }
    }
}

fn ffmpeg_error(error: ffmpeg::Error) -> PlaybackError {
    audio_error(libav::map_error(error))
}

fn audio_error(error: PlaybackError) -> PlaybackError {
    match error {
        PlaybackError::Ffmpeg(message) => PlaybackError::Audio(message),
        other => other,
    }
}

/// The sound playback plays of `project`'s first sequence from `at` seconds on: `frames` stereo
/// frames at 48 kHz, interleaved, mixed and read from the media as the live mix is, but at once,
/// with no device. What holds playback to a render's sound, which is the same mixer.
pub fn live_mix(
    project: &kerf_model::Project,
    at: f64,
    frames: usize,
) -> Result<Vec<f32>, PlaybackError> {
    let timeline = crate::timeline::PlaybackTimeline::from_project(project)?;
    let mut mixer = Mixer::new(timeline.sounds().as_ref(), at);
    let mut mixed = Vec::with_capacity(frames * CHANNELS);
    while mixed.len() < frames * CHANNELS {
        mixed.extend(mixer.mix(1024));
    }
    mixed.truncate(frames * CHANNELS);
    Ok(mixed)
}
