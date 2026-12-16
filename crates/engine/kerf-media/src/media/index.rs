//! A media file's index: where its picture cuts, where its sound pauses,
//! its loudest moments, the onsets of its sound (hits, beats, the starts of
//! words), and its tempo when it has a steady one.
//!
//! One FFmpeg pass reads the file: scene detection on a small copy of the
//! picture, and a loudness envelope on a mono copy of the sound at the rate
//! speech is read at. The rest is computed from the envelope, which is kept
//! beside the index ([`cached_media_sound`]): a cut is placed and judged by
//! it, a hundredth of a second at a time.
//! Indexes are cached with the media's other derivatives.

use crate::error::{EngineError, Result};
use crate::media::derivatives::DerivativeCache;
use crate::media::probe::{info, parse_scene_times};
use crate::process::ffmpeg::{resolve_ffmpeg_bin, video_decode_prefix};
use crate::process::sidecar::{self, CancellationToken};
use kerf_lang::Sound;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::fs;
use std::path::Path;

const SCENES: &str = "scenes.txt";
/// Raw 16 kHz mono 32-bit float PCM written in the same FFmpeg pass as scene detection and
/// deleted immediately after computing the loudness envelope, multi-band spectral flux,
/// drum transients, tempo, and DP beat grid.
const AUDIO_PCM: &str = "audio.f32";
/// The envelope as it is kept: a byte for each hop, the level in half
/// decibels under full scale.
const LEVELS: &str = "levels.u8";
const SCENE_THRESHOLD: f64 = 0.35;
const SCENE_WIDTH: u32 = 160;
/// A pause is this long or longer and quiet throughout, by the recording's
/// own room tone and speech level (`kerf_lang::Sound`).
const PAUSE_SECONDS: f64 = 0.35;
/// What a transcriber reads at, so that an `s` or a breath, which sound
/// above 4 kHz, is in the levels.
const SAMPLE_RATE: u32 = 16_000;
/// The loudness envelope has one value per hop.
const HOP_SECONDS: f64 = 0.01;
/// Quieter than this counts as silence.
const FLOOR_DB: f64 = -80.0;
/// Loudest moments: at most this many, this far apart, this far above the
/// median loudness.
const MAX_PEAKS: usize = 16;
const PEAK_SPACING_SECONDS: f64 = 3.0;
const PEAK_OVER_MEDIAN_DB: f64 = 6.0;
const PEAK_SMOOTHING_SECONDS: f64 = 1.0;
/// An onset is a rise of at least this much over two hops, louder than
/// `ONSET_FLOOR_DB`, and at least `ONSET_SPACING_SECONDS` after the last.
const ONSET_RISE_DB: f64 = 6.0;
const ONSET_FLOOR_DB: f64 = -50.0;
const ONSET_SPACING_SECONDS: f64 = 0.1;
/// Tempos from 60 to 200 beats a minute are looked for; one is reported
/// when the onsets repeat at least this regularly.
const MIN_BPM: f64 = 60.0;
const MAX_BPM: f64 = 200.0;
const MIN_TEMPO_CONFIDENCE: f64 = 0.2;
const MIN_TEMPO_ONSETS: usize = 8;

/// One of the loudest moments, in seconds, and its loudness in dBFS.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Peak {
    pub at: f64,
    pub level: f64,
}

/// A steady beat: beats a minute, the first beat in seconds, and how
/// regular the onsets are (0 to 1).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tempo {
    pub bpm: f64,
    pub first: f64,
    pub confidence: f64,
}

/// What [`media_index`] finds, in seconds from the media's first frame.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MediaIndex {
    pub cuts: Vec<f64>,
    pub pauses: Vec<(f64, f64)>,
    pub peaks: Vec<Peak>,
    pub onsets: Vec<f64>,
    pub tempo: Option<Tempo>,
    /// Beat grid tracked via Bellman-Viterbi dynamic programming over the multi-band SuperFlux
    /// novelty curve (non-drifting on fractional-hop tempos such as 128 BPM).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub beats: Vec<f64>,
    /// Low-band (30–160 Hz) kick/bass drum transient times in seconds.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kicks: Vec<f64>,
    /// Mid-band (180–2500 Hz) snare/clap percussive transient times in seconds.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub snares: Vec<f64>,
}

fn index_entry(
    src: &Path,
    cache: &DerivativeCache,
) -> Result<crate::media::derivatives::CacheEntry> {
    cache.source_entry(
        src,
        "media-index",
        &json!({
            "version": 4,
            "sceneThreshold": SCENE_THRESHOLD,
            "sceneWidth": SCENE_WIDTH,
            "pauseSeconds": PAUSE_SECONDS,
            "sampleRate": SAMPLE_RATE,
            "hopSeconds": HOP_SECONDS,
        }),
    )
}

/// The index of `src` when the cache already has it; nothing is made. Its
/// pauses are read again from the levels it kept, so that an index made by
/// a Kerf that read quiet another way has the pauses this one finds.
pub fn cached_media_index(src: &Path, cache: &DerivativeCache) -> Option<MediaIndex> {
    let entry = index_entry(src, cache).ok()?;
    if !entry.is_complete(&["index.json"]) {
        return None;
    }
    let mut index: MediaIndex = entry.read_json("index.json").ok()?;
    if let Some(levels) = fs::read(entry.path(LEVELS))
        .ok()
        .filter(|levels| !levels.is_empty())
    {
        index.pauses = sound(&levels).quiet(PAUSE_SECONDS);
    }
    Some(index)
}

/// How loud the sound of `src` is, a hundredth of a second at a time, when
/// the cache already has its index; nothing is made. A media with no sound
/// has none.
pub fn cached_media_sound(src: &Path, cache: &DerivativeCache) -> Option<Sound> {
    let entry = index_entry(src, cache).ok()?;
    if !entry.is_complete(&["index.json"]) {
        return None;
    }
    let levels = fs::read(entry.path(LEVELS)).ok()?;
    (!levels.is_empty()).then(|| sound(&levels))
}

/// A level as it is kept: half decibels under full scale.
fn kept(level: f64) -> u8 {
    (-level * 2.0).round().clamp(0.0, 255.0) as u8
}

fn sound(levels: &[u8]) -> Sound {
    Sound::new(
        HOP_SECONDS,
        levels
            .iter()
            .map(|level| -f32::from(*level) / 2.0)
            .collect(),
    )
}

/// The index of `src`, from the cache or made now.
pub fn media_index(
    src: &Path,
    cache: &DerivativeCache,
    cancellation: &CancellationToken,
) -> Result<MediaIndex> {
    if let Some(cached) = cached_media_index(src, cache) {
        return Ok(cached);
    }
    let entry = index_entry(src, cache)?;
    let source = src.to_string_lossy();
    let probe = info(&source)?;
    let has_video = probe.width.is_some();
    let has_audio = probe.has_audio == Some(true);
    let scenes = entry.path(SCENES);
    let audio_pcm = entry.path(AUDIO_PCM);
    let mut graph = Vec::new();
    let mut outputs = Vec::new();
    if has_video {
        // The first frame always passes, so a single shot still gives the
        // output a frame; a cut at 0 is not reported.
        graph.push(format!(
            "[0:v:0]scale={SCENE_WIDTH}:-2,select='eq(n,0)+gt(scene,{SCENE_THRESHOLD})',metadata=mode=print:file={SCENES}[v]"
        ));
        outputs.extend(["-map", "[v]", "-f", "null", "-"]);
    }
    if has_audio {
        graph.push(format!(
            "[0:a:0]aresample={SAMPLE_RATE},aformat=sample_fmts=flt:channel_layouts=mono[a]"
        ));
        outputs.extend(["-map", "[a]", "-f", "f32le", "-c:a", "pcm_f32le", AUDIO_PCM]);
    }
    let mut index = MediaIndex::default();
    if !graph.is_empty() {
        // FFmpeg writes the scratch files into the entry, named plainly so
        // no path needs escaping inside the filter graph. It opens them by name, through a
        // link there: one left at either name goes first.
        let _ = fs::remove_file(&scenes);
        let _ = fs::remove_file(&audio_pcm);
        let mut command = crate::process::ffmpeg::hidden_command(resolve_ffmpeg_bin());
        command
            .current_dir(&entry.directory)
            .args(video_decode_prefix())
            .args(["-hide_banner", "-nostats", "-i"])
            .arg(kerf_paths::canonicalize(src)?)
            .args(["-filter_complex", &graph.join(";")])
            .args(outputs);
        let finished = sidecar::run(command, cancellation, |_| {})?;
        if !finished.status.success() {
            return Err(EngineError::msg(format!(
                "media analysis failed: {}",
                finished.stderr.trim()
            )));
        }
        if has_video {
            index.cuts = parse_scene_times(&fs::read_to_string(&scenes)?)
                .into_iter()
                .map(|scene| scene.start)
                .filter(|start| *start > 0.0)
                .collect();
        }
        if has_audio {
            let raw = fs::read(&audio_pcm)?;
            let samples: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            let analysis = analyze_pcm(&samples, SAMPLE_RATE);
            // Pauses are read from the levels as they are kept, so that
            // whoever reads them later finds the same ones.
            let stored: Vec<u8> = analysis.levels.iter().copied().map(kept).collect();
            index.pauses = sound(&stored).quiet(PAUSE_SECONDS);
            entry.write(LEVELS, &stored)?;
            index.peaks = peaks(&analysis.levels);
            index.onsets = analysis.onsets;
            index.tempo = analysis.tempo;
            index.beats = analysis.beats;
            index.kicks = analysis.kicks;
            index.snares = analysis.snares;
        }
        // FFmpeg's scratch, read above: one left only takes room in the entry.
        let _ = fs::remove_file(&scenes);
        let _ = fs::remove_file(&audio_pcm);
    }
    entry.write_json("index.json", &index)?;
    entry.mark_complete(&["index.json"])?;
    Ok(index)
}

/// Every frame of `rate` a second of the picture of `src` from its start, as `width` by `height` bytes
/// of grey, going to `each` with how far in it is in seconds. One FFmpeg pass decodes it as it goes, so
/// that a long file takes no more memory than a short one.
pub fn small_grey_frames(
    src: &Path,
    rate: u32,
    size: (u32, u32),
    each: impl FnMut(f64, &[u8]),
) -> Result<()> {
    frames_with(
        resolve_ffmpeg_bin(),
        src,
        Some(rate),
        size,
        ("gray", 1),
        each,
    )
}

/// The size the picture is read at to find its bright frames: the mean of a frame is what
/// is asked, and it is the same at any size.
const BRIGHT_SIZE: (u32, u32) = (64, 36);

/// When the picture of `src` is bright all over: the seconds of each of its frames whose
/// mean grey is `luma` (of 255) or more, a frame being `1 / rate` seconds after the one
/// before it. A white flash, a fade to white. Every frame of the file is read once, as it
/// was decoded, so a flash of one frame is one time.
pub fn bright_frames(src: &Path, rate: f64, luma: f64) -> Result<Vec<f64>> {
    let mut bright = Vec::new();
    let read = |frame: f64, grey: &[u8]| {
        let sum: u64 = grey.iter().map(|level| u64::from(*level)).sum();
        if sum as f64 / grey.len() as f64 >= luma {
            bright.push(frame / rate);
        }
    };
    frames_with(
        resolve_ffmpeg_bin(),
        src,
        None,
        BRIGHT_SIZE,
        ("gray", 1),
        read,
    )?;
    Ok(bright)
}

/// As [`small_grey_frames`], in color: four bytes a pixel, red, green, blue, and alpha.
pub fn small_color_frames(
    src: &Path,
    rate: u32,
    size: (u32, u32),
    each: impl FnMut(f64, &[u8]),
) -> Result<()> {
    frames_with(
        resolve_ffmpeg_bin(),
        src,
        Some(rate),
        size,
        ("rgba", 4),
        each,
    )
}

/// One frame of the picture of `src`, the first at or after `seconds` in, as `width` by `height`
/// pixels of four bytes, as [`small_color_frames`] gives each. FFmpeg goes to half a second before
/// it in the file and decodes from there, so a frame far into a long file costs what one near its
/// start does.
pub fn small_color_frame(src: &Path, seconds: f64, (width, height): (u32, u32)) -> Result<Vec<u8>> {
    let seconds = seconds.max(0.0);
    let lead = seconds.min(0.5);
    #[expect(
        clippy::disallowed_methods,
        reason = "short-lived and waited on: FFmpeg decodes one frame, from just before it"
    )]
    let read = crate::process::ffmpeg::hidden_command(resolve_ffmpeg_bin())
        .args(video_decode_prefix())
        .args(["-hide_banner", "-loglevel", "error", "-ss"])
        .arg((seconds - lead).to_string())
        .arg("-i")
        .arg(src)
        .arg("-ss")
        .arg(lead.to_string())
        .args(["-map", "0:v:0", "-frames:v", "1", "-vf"])
        .arg(format!("scale={width}:{height},format=rgba"))
        .args(["-f", "rawvideo", "-"])
        .stdin(std::process::Stdio::null())
        .output()?;
    if !read.status.success() || read.stdout.len() != (width * height) as usize * 4 {
        let said = String::from_utf8_lossy(&read.stderr);
        return Err(EngineError::msg(if said.trim().is_empty() {
            format!("`{}` has no frame {seconds} s in", src.display())
        } else {
            format!("the picture could not be read: {}", said.trim())
        }));
    }
    Ok(read.stdout)
}

/// [`small_grey_frames`] with the FFmpeg at `ffmpeg`, in the pixel format `format`, which is
/// `bytes` a pixel.
fn frames_with(
    ffmpeg: &str,
    src: &Path,
    rate: Option<u32>,
    (width, height): (u32, u32),
    (format, bytes): (&str, usize),
    mut each: impl FnMut(f64, &[u8]),
) -> Result<()> {
    // At a rate, FFmpeg makes that many frames a second of the file's own; at none, each of
    // the file's own frames comes once, as it was decoded.
    let (resampled, as_decoded): (String, &[&str]) = match rate {
        Some(rate) => (format!("fps={rate},"), &[]),
        None => (String::new(), &["-fps_mode", "passthrough"]),
    };
    // It decodes the whole of the file: a sidecar, ended with the work whichever way that ends.
    // No token reaches it, so a held Ctrl-C reaches it instead.
    let mut child = sidecar::Sidecar::start_uncancellable(
        crate::process::ffmpeg::hidden_command(ffmpeg)
            .args(video_decode_prefix())
            .args(["-hide_banner", "-loglevel", "error", "-i"])
            .arg(src)
            .args(["-map", "0:v:0", "-vf"])
            .arg(format!("{resampled}scale={width}:{height},format={format}"))
            .args(as_decoded)
            .args(["-f", "rawvideo", "-"])
            // Not this process's own: in a process group of its own, FFmpeg reading a terminal
            // there would be stopped.
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped()),
    )?;
    // Read as it writes: an FFmpeg that says more than a pipe holds (a decoder failing on every
    // frame, as VideoToolbox does on 4:4:4) would otherwise wait on its stderr while this waits on
    // its stdout, and neither would end.
    let errors = sidecar::drain_stderr(child.stderr.take());
    let mut stdout = child.stdout.take().expect("stdout is piped");
    let mut grey = vec![0u8; (width * height) as usize * bytes];
    let mut frame = 0u64;
    while std::io::Read::read_exact(&mut stdout, &mut grey).is_ok() {
        // With no rate asked for, which frame it is, counted from 0.
        each(frame as f64 / rate.map_or(1.0, f64::from), &grey);
        frame += 1;
    }
    drop(stdout);
    let status = child.wait()?;
    let errors = errors.join().unwrap_or_default();
    if !status.success() {
        return Err(EngineError::msg(format!(
            "the picture could not be read: {}",
            errors.trim()
        )));
    }
    Ok(())
}

/// Decode up to `max_frames` frames from `src` in one aspect-preserving cover-crop pass
/// (`scale=w:h:force_original_aspect_ratio=increase,crop=w:h`), returning packed `rgb24`
/// (`grey = false`) or `gray` (`grey = true`) bytes and the decoded frame count.
///
/// Uses `-frames:v` so FFmpeg exits immediately after `max_frames` without decoding the whole
/// file, handles display-matrix rotation and non-square SAR natively, and when `still_at` is
/// `Some(secs)` seeks to that timestamp (falling back to `0.0` if past the final frame).
pub fn cover_frames(
    src: &Path,
    rate: u32,
    (width, height): (u32, u32),
    max_frames: usize,
    still_at: Option<f64>,
    grey: bool,
) -> Result<(Vec<u8>, usize)> {
    let want = max_frames.max(1);
    let channels: usize = if grey { 1 } else { 3 };
    let frame_bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|v| v.checked_mul(channels))
        .ok_or_else(|| EngineError::msg("cover_frames dimensions overflow"))?;
    let total_cap = frame_bytes
        .checked_mul(want)
        .ok_or_else(|| EngineError::msg("cover_frames buffer size overflow"))?;
    let pix_fmt = if grey { "gray" } else { "rgb24" };
    let cover_vf = format!(
        "scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},format={pix_fmt}"
    );
    let ffmpeg = resolve_ffmpeg_bin();

    let decode_once = |seek: Option<f64>| -> Result<(Vec<u8>, usize)> {
        let mut cmd = crate::process::ffmpeg::hidden_command(ffmpeg);
        cmd.args(video_decode_prefix())
            .args(["-hide_banner", "-loglevel", "error"]);
        if let Some(secs) = seek {
            let s = secs.max(0.0);
            let lead = s.min(0.5);
            cmd.arg("-ss").arg((s - lead).to_string());
            cmd.arg("-i").arg(src);
            cmd.arg("-ss").arg(lead.to_string());
            cmd.args(["-map", "0:v:0", "-frames:v", "1", "-vf"])
                .arg(&cover_vf);
        } else {
            cmd.arg("-i").arg(src);
            cmd.args(["-map", "0:v:0", "-frames:v"])
                .arg(want.to_string())
                .arg("-vf")
                .arg(format!("fps={},{}", rate.max(1), cover_vf));
        }
        let mut child = sidecar::Sidecar::start_uncancellable(
            cmd.args(["-f", "rawvideo", "-"])
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped()),
        )?;
        let errors = sidecar::drain_stderr(child.stderr.take());
        let mut stdout = child.stdout.take().expect("stdout is piped");
        let mut out = Vec::with_capacity(total_cap.min(64 * 1024 * 1024));
        let mut frame = vec![0u8; frame_bytes];
        let mut decoded = 0usize;
        while decoded < want && std::io::Read::read_exact(&mut stdout, &mut frame).is_ok() {
            out.extend_from_slice(&frame);
            decoded += 1;
        }
        drop(stdout);
        let status = child.wait()?;
        let errors = errors.join().unwrap_or_default();
        if !status.success() && decoded == 0 {
            return Err(EngineError::msg(format!(
                "the picture could not be read: {}",
                errors.trim()
            )));
        }
        Ok((out, decoded))
    };

    if let Some(secs) = still_at {
        let (out, n) = decode_once(Some(secs))?;
        if n > 0 {
            return Ok((out, n));
        }
        if secs > 0.0 {
            let (fallback, n2) = decode_once(Some(0.0))?;
            if n2 > 0 {
                return Ok((fallback, n2));
            }
        }
        return Err(EngineError::msg(format!(
            "`{}` has no decodable frame at {secs}s",
            src.display()
        )));
    }

    let (out, n) = decode_once(None)?;
    if n == 0 {
        return Err(EngineError::msg(format!(
            "`{}` decoded 0 video frames",
            src.display()
        )));
    }
    Ok((out, n))
}

/// Spectral + broadband audio rhythm analysis extracted from mono PCM.
#[derive(Clone, Debug, Default)]
pub struct PcmAnalysis {
    pub levels: Vec<f64>,
    pub onsets: Vec<f64>,
    pub beats: Vec<f64>,
    pub kicks: Vec<f64>,
    pub snares: Vec<f64>,
    pub tempo: Option<Tempo>,
}

/// Analyze mono PCM at `sample_rate` Hz (typically 16 kHz) in one pass:
/// 1. Exact 10ms RMS loudness envelope (for speech pauses & peaks).
/// 2. 512-point Hann STFT with log-magnitude compression `ln(1 + gamma * |X|)` (invariant to
///    broadband mastering compression/limiting) and Böck & Widmer SuperFlux maximum-filtered
///    spectral novelty split across 3 drum bands: kick (31–156 Hz), snare (187–2500 Hz), and
///    hi-hat (3500–8000 Hz).
/// 3. Continuous-period tempogram with octave prior + Ellis (2007) Bellman-Viterbi DP beat tracker
///    (eliminating integer-hop comb phase drift on fractional-hop BPMs such as 128 BPM).
pub fn analyze_pcm(samples: &[f32], sample_rate: u32) -> PcmAnalysis {
    let hop = ((f64::from(sample_rate) * HOP_SECONDS).round() as usize).max(1);
    let n_hops = samples.len() / hop;
    if n_hops == 0 {
        return PcmAnalysis::default();
    }

    // 1) Exact 10ms RMS envelope in dBFS.
    let mut levels = Vec::with_capacity(n_hops);
    for h in 0..n_hops {
        let slice = &samples[h * hop..(h + 1) * hop];
        let sq: f64 = slice
            .iter()
            .map(|&s| {
                let v = f64::from(s);
                v * v
            })
            .sum();
        let rms = (sq / slice.len() as f64).sqrt();
        let db = if rms > 1e-10 {
            (20.0 * rms.log10()).max(FLOOR_DB)
        } else {
            FLOOR_DB
        };
        levels.push(db);
    }

    // 2) 512-pt Hann STFT -> log-compressed magnitude -> 3-band SuperFlux.
    const FFT_N: usize = 512;
    const BINS: usize = FFT_N / 2 + 1;
    const LOG_GAMMA: f64 = 100.0;
    let hann: [f64; FFT_N] = std::array::from_fn(|i| {
        0.5 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / (FFT_N - 1) as f64).cos())
    });
    let mut prev2 = vec![0.0f64; BINS];
    let mut prev1 = vec![0.0f64; BINS];
    let mut cur_mag = vec![0.0f64; BINS];
    let mut re = [0.0f64; FFT_N];
    let mut im = [0.0f64; FFT_N];

    let bin_hz = f64::from(sample_rate) / FFT_N as f64;
    let bin_of = |hz: f64| ((hz / bin_hz).round() as usize).clamp(1, BINS - 1);
    let (kick_lo, kick_hi) = (bin_of(30.0), bin_of(160.0));
    let (snare_lo, snare_hi) = (bin_of(180.0), bin_of(2500.0));
    let (hat_lo, hat_hi) = (bin_of(3500.0), bin_of(7900.0));

    let mut kick_flux = vec![0.0f64; n_hops];
    let mut snare_flux = vec![0.0f64; n_hops];
    let mut hat_flux = vec![0.0f64; n_hops];
    let mut combined_flux = vec![0.0f64; n_hops];
    let mut beat_osf = vec![0.0f64; n_hops];

    for h in 0..n_hops {
        let center = h * hop + hop / 2;
        let half = FFT_N / 2;
        for i in 0..FFT_N {
            let s = if center + i >= half && center + i - half < samples.len() {
                f64::from(samples[center + i - half])
            } else {
                0.0
            };
            re[i] = s * hann[i];
            im[i] = 0.0;
        }
        kerf_geom::fft::transform(&mut re, &mut im, false);
        for k in 0..BINS {
            let mag = (re[k] * re[k] + im[k] * im[k]).sqrt() / (FFT_N as f64 * 0.5);
            cur_mag[k] = (1.0 + LOG_GAMMA * mag).ln();
        }
        // SuperFlux lag mu = 2 hops (20 ms) with 3-bin spectral max filter (vibrato immune).
        // At h < 2, compare against silence (0.0) so an immediate beat at t = 0 registers cleanly.
        let mut kf = 0.0;
        let mut sf = 0.0;
        let mut hf = 0.0;
        for k in 1..BINS {
            let ref_max = if h < 2 {
                0.0
            } else {
                let km = k.saturating_sub(1);
                let kp = (k + 1).min(BINS - 1);
                prev2[km].max(prev2[k]).max(prev2[kp])
            };
            let diff = (cur_mag[k] - ref_max).max(0.0);
            if (kick_lo..=kick_hi).contains(&k) {
                kf += diff;
            } else if (snare_lo..=snare_hi).contains(&k) {
                sf += diff;
            } else if (hat_lo..=hat_hi).contains(&k) {
                hf += diff;
            }
        }
        let kf_n = kf / (kick_hi - kick_lo + 1) as f64;
        let sf_n = sf / (snare_hi - snare_lo + 1) as f64;
        let hf_n = hf / (hat_hi - hat_lo + 1) as f64;
        kick_flux[h] = kf_n;
        snare_flux[h] = sf_n;
        hat_flux[h] = hf_n;
        combined_flux[h] = 1.6 * kf_n + 1.0 * sf_n + 0.5 * hf_n;
        beat_osf[h] = 1.9 * kf_n + 1.0 * sf_n + 0.25 * hf_n;

        std::mem::swap(&mut prev2, &mut prev1);
        prev1.copy_from_slice(&cur_mag);
    }

    let kicks = pick_flux_peaks(&kick_flux, &levels, 0.18, 0.12, 1.35);
    let snares = pick_flux_peaks(&snare_flux, &levels, 0.18, 0.08, 1.40);
    let mut spectral_onsets =
        pick_flux_peaks(&combined_flux, &levels, ONSET_SPACING_SECONDS, 0.12, 1.30);

    // Merge broadband RMS onsets when spectral flux is sparse (e.g. pure DC/click test signals).
    if spectral_onsets.len() < 2 {
        let rms_onsets = onsets(&levels);
        if rms_onsets.len() > spectral_onsets.len() {
            spectral_onsets = rms_onsets;
        }
    }

    // 3) Continuous-period tempogram + Ellis Bellman-Viterbi DP beat tracking, with broadband
    //    envelope fallback for simple impulsive click tracks.
    let (mut tempo_est, beats) = track_beats_dp(&beat_osf, spectral_onsets.len());
    if tempo_est.is_none() {
        tempo_est = tempo(&levels, spectral_onsets.len());
    }

    PcmAnalysis {
        levels,
        onsets: spectral_onsets,
        beats,
        kicks,
        snares,
        tempo: tempo_est,
    }
}

/// Adaptive local-mean + median peak picker on a spectral flux curve.
fn pick_flux_peaks(
    flux: &[f64],
    levels: &[f64],
    min_spacing_s: f64,
    abs_floor: f64,
    local_ratio: f64,
) -> Vec<f64> {
    if flux.is_empty() {
        return Vec::new();
    }
    let spacing = hops(min_spacing_s);
    let win = hops(0.25).max(5);
    let mut out: Vec<usize> = Vec::new();
    let mut window = Vec::with_capacity(2 * win + 1);
    for i in 0..flux.len() {
        let v = flux[i];
        if v < abs_floor || levels[i] < ONSET_FLOOR_DB {
            continue;
        }
        // Reject sharp note/tone offsets (e.g. a steady tone cutting off into silence):
        // rectangular truncation creates spectral splatter in quiet bands even though the
        // broadband level did not rise and is dropping sharply right after `i`.
        if i >= 1 && i + 1 < levels.len() {
            let pre_rms = levels[i.saturating_sub(3)..i]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let post_rms = levels[i + 1..(i + 4).min(levels.len())]
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            if levels[i] <= pre_rms + 1.0 && post_rms <= pre_rms - 6.0 {
                continue;
            }
        }
        let local_max = flux[i.saturating_sub(2)..(i + 3).min(flux.len())]
            .iter()
            .all(|&x| x <= v);
        if !local_max {
            continue;
        }
        let lo = i.saturating_sub(win);
        let hi = (i + win + 1).min(flux.len());
        window.clear();
        window.extend_from_slice(&flux[lo..hi]);
        window.sort_by(f64::total_cmp);
        let median = window[window.len() / 2];
        let mean = window.iter().sum::<f64>() / window.len() as f64;
        let thresh = (median * local_ratio + abs_floor * 0.5).max(mean * 1.15);
        if v >= thresh && out.last().is_none_or(|&last| i - last >= spacing) {
            out.push(i);
        }
    }
    out.into_iter().map(at).collect()
}

/// Estimate continuous beat period (60..=200 BPM) via weighted autocorrelation with perceptual
/// octave prior, then recover exact non-drifting beat times using Ellis (2007) Bellman-Viterbi DP.
fn track_beats_dp(osf: &[f64], onset_count: usize) -> (Option<Tempo>, Vec<f64>) {
    let (shortest, longest) = (hops(60.0 / MAX_BPM), hops(60.0 / MIN_BPM));
    if onset_count < MIN_TEMPO_ONSETS || osf.len() <= longest + 2 {
        return (None, Vec::new());
    }
    let mean = osf.iter().sum::<f64>() / osf.len() as f64;
    let centered: Vec<f64> = osf.iter().map(|&v| v - mean).collect();
    let corr = |lag: usize| -> f64 {
        if lag >= centered.len() {
            return 0.0;
        }
        let n = (centered.len() - lag) as f64;
        centered
            .iter()
            .zip(&centered[lag..])
            .map(|(a, b)| a * b)
            .sum::<f64>()
            / n
    };
    let energy = corr(0);
    if energy <= 1e-12 {
        return (None, Vec::new());
    }

    // Raw autocorrelation and octave-disambiguated comb score (gentle perceptual prior at 120 BPM).
    let raw: Vec<f64> = (shortest - 1..=longest + 1)
        .map(|l| corr(l) / energy)
        .collect();
    let comb: Vec<f64> = (shortest - 1..=longest + 1)
        .enumerate()
        .map(|(idx, lag)| {
            let bpm = 60.0 / (lag as f64 * HOP_SECONDS);
            let prior = (-0.5 * ((bpm / 120.0).log2() / 0.75).powi(2)).exp();
            let r1 = raw[idx].max(0.0);
            let r2 = (corr(lag * 2) / energy).max(0.0);
            (r1 + 0.45 * r2) * (0.75 + 0.25 * prior)
        })
        .collect();

    let Some(best) = (1..comb.len() - 1).max_by(|a, b| comb[*a].total_cmp(&comb[*b])) else {
        return (None, Vec::new());
    };
    let confidence = raw[best].clamp(0.0, 1.0);
    if confidence < MIN_TEMPO_CONFIDENCE {
        return (None, Vec::new());
    }

    // Sub-hop parabolic refinement on raw autocorrelation around `best`.
    let (before, here, after) = (raw[best - 1], raw[best], raw[best + 1]);
    let curvature = before - 2.0 * here + after;
    let shift = if curvature < -1e-12 {
        (0.5 * (before - after) / curvature).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let period = (best + shortest - 1) as f64 + shift;
    let bpm = (60.0 / (period * HOP_SECONDS) * 10.0).round() / 10.0;

    // Normalize OSF to [0, ~1] for Ellis DP transition penalty balance.
    let max_osf = osf.iter().copied().fold(0.0f64, f64::max).max(1e-9);
    let norm_osf: Vec<f64> = osf.iter().map(|&v| v / max_osf).collect();

    // Bellman-Viterbi DP beat tracking:
    //   C*(t) = norm_osf[t] + max_{tau in [0.5*T, 2.0*T]} [ C*(t - tau) - lambda * (ln(tau / T))^2 ]
    let n = norm_osf.len();
    let tau_min = (period * 0.5).floor().max(1.0) as usize;
    let tau_max = (period * 2.0).ceil().min((n - 1) as f64) as usize;
    let lambda = 6.0;
    let mut score = vec![0.0f64; n];
    let mut prev = vec![usize::MAX; n];

    for t in 0..n {
        let mut best_prev_score = 0.0f64;
        let mut best_prev = usize::MAX;
        if t >= tau_min {
            let max_tau = tau_max.min(t);
            for tau in tau_min..=max_tau {
                let ratio = (tau as f64 / period).ln();
                let cand = score[t - tau] - lambda * ratio * ratio;
                if best_prev == usize::MAX || cand > best_prev_score {
                    best_prev_score = cand;
                    best_prev = t - tau;
                }
            }
        }
        score[t] = norm_osf[t] + best_prev_score.max(0.0);
        if best_prev_score > 0.0 {
            prev[t] = best_prev;
        }
    }

    // Backtrack from best beat within the last `1.5 * period` hops.
    let tail_start = n.saturating_sub((period * 1.5).ceil() as usize);
    let mut cur = (tail_start..n)
        .max_by(|a, b| score[*a].total_cmp(&score[*b]))
        .unwrap_or(n - 1);
    let mut beat_hops = Vec::new();
    while cur != usize::MAX {
        beat_hops.push(cur);
        cur = prev[cur];
    }
    beat_hops.reverse();
    let beats: Vec<f64> = beat_hops.into_iter().map(at).collect();
    let first = beats
        .first()
        .copied()
        .unwrap_or_else(|| continuous_phase_first(osf, period));

    (
        Some(Tempo {
            bpm,
            first,
            confidence: (confidence * 100.0).round() / 100.0,
        }),
        beats,
    )
}

/// Exact continuous-phase first beat (summing `curve[round(phi + k * period)]` so non-integer-hop
/// tempos like 128 BPM = 46.875 hops never drift out of phase).
fn continuous_phase_first(curve: &[f64], period: f64) -> f64 {
    let steps = (period.ceil() as usize).max(1);
    let mut best_phi = 0.0;
    let mut best_sum = -1.0;
    for s in 0..steps {
        let phi = s as f64;
        let mut sum = 0.0;
        let mut k = 0usize;
        loop {
            let idx = (phi + k as f64 * period).round() as usize;
            if idx >= curve.len() {
                break;
            }
            sum += curve[idx];
            k += 1;
        }
        if sum > best_sum {
            best_sum = sum;
            best_phi = phi;
        }
    }
    (best_phi * HOP_SECONDS * 1000.0).round() / 1000.0
}

fn hops(seconds: f64) -> usize {
    (seconds / HOP_SECONDS).round() as usize
}

fn at(hop: usize) -> f64 {
    (hop as f64 * HOP_SECONDS * 1000.0).round() / 1000.0
}

/// The loudest moments of a smoothed envelope, in time order.
fn peaks(levels: &[f64]) -> Vec<Peak> {
    if levels.is_empty() {
        return Vec::new();
    }
    let power: Vec<f64> = levels.iter().map(|db| 10f64.powf(db / 10.0)).collect();
    let half = hops(PEAK_SMOOTHING_SECONDS) / 2;
    let mut prefix = vec![0.0];
    for value in &power {
        prefix.push(prefix.last().expect("it starts with 0.0 and only grows") + value);
    }
    let smooth: Vec<f64> = (0..power.len())
        .map(|i| {
            let (from, to) = (i.saturating_sub(half), (i + half + 1).min(power.len()));
            let mean = (prefix[to] - prefix[from]) / (to - from) as f64;
            (10.0 * mean.log10()).max(FLOOR_DB)
        })
        .collect();
    let mut sorted = smooth.clone();
    sorted.sort_by(f64::total_cmp);
    let floor = sorted[sorted.len() / 2] + PEAK_OVER_MEDIAN_DB;
    let mut candidates: Vec<usize> = (0..smooth.len())
        .filter(|&i| smooth[i] >= floor)
        .filter(|&i| {
            (i == 0 || smooth[i] >= smooth[i - 1])
                && (i + 1 == smooth.len() || smooth[i] > smooth[i + 1])
        })
        .collect();
    candidates.sort_by(|a, b| smooth[*b].total_cmp(&smooth[*a]));
    let spacing = hops(PEAK_SPACING_SECONDS);
    let mut chosen: Vec<usize> = Vec::new();
    for candidate in candidates {
        if chosen.len() == MAX_PEAKS {
            break;
        }
        if chosen.iter().all(|&c| c.abs_diff(candidate) >= spacing) {
            chosen.push(candidate);
        }
    }
    chosen.sort_unstable();
    chosen
        .into_iter()
        .map(|i| Peak {
            at: at(i),
            level: (smooth[i] * 10.0).round() / 10.0,
        })
        .collect()
}

/// How much louder each hop is than two hops before; before the start is
/// silence.
fn rises(levels: &[f64]) -> Vec<f64> {
    (0..levels.len())
        .map(|i| {
            let before = if i < 2 { FLOOR_DB } else { levels[i - 2] };
            (levels[i] - before).max(0.0)
        })
        .collect()
}

fn onsets(levels: &[f64]) -> Vec<f64> {
    let rise = rises(levels);
    let spacing = hops(ONSET_SPACING_SECONDS);
    let mut onsets: Vec<usize> = Vec::new();
    for i in 0..rise.len() {
        let local = rise[i.saturating_sub(2)..(i + 3).min(rise.len())]
            .iter()
            .all(|value| *value <= rise[i]);
        if rise[i] >= ONSET_RISE_DB
            && levels[i] >= ONSET_FLOOR_DB
            && local
            && onsets.last().is_none_or(|last| i - last >= spacing)
        {
            onsets.push(i);
        }
    }
    onsets.into_iter().map(at).collect()
}

/// The beat period that the rises repeat at most strongly, when they
/// repeat strongly enough.
fn tempo(levels: &[f64], onsets: usize) -> Option<Tempo> {
    if onsets < MIN_TEMPO_ONSETS {
        return None;
    }
    let rise = rises(levels);
    let mean = rise.iter().sum::<f64>() / rise.len() as f64;
    let centered: Vec<f64> = rise.iter().map(|value| value - mean).collect();
    let correlation = |lag: usize| -> f64 {
        centered
            .iter()
            .zip(&centered[lag..])
            .map(|(a, b)| a * b)
            .sum()
    };
    let energy = correlation(0);
    let (shortest, longest) = (hops(60.0 / MAX_BPM), hops(60.0 / MIN_BPM));
    if energy <= 0.0 || centered.len() <= longest + 1 {
        return None;
    }
    let scores: Vec<f64> = (shortest - 1..=longest + 1).map(correlation).collect();
    let best = (1..scores.len() - 1).max_by(|a, b| scores[*a].total_cmp(&scores[*b]))?;
    let confidence = scores[best] / energy;
    if confidence < MIN_TEMPO_CONFIDENCE {
        return None;
    }
    // Refine the period between hops with a parabola through the peak.
    let (before, here, after) = (scores[best - 1], scores[best], scores[best + 1]);
    let curvature = before - 2.0 * here + after;
    let shift = if curvature < 0.0 {
        0.5 * (before - after) / curvature
    } else {
        0.0
    };
    let period = (best + shortest - 1) as f64 + shift;
    let first = continuous_phase_first(&rise, period);
    Some(Tempo {
        bpm: (60.0 / (period * HOP_SECONDS) * 10.0).round() / 10.0,
        first,
        confidence: (confidence * 100.0).round() / 100.0,
    })
}

#[cfg(test)]
mod tests {

    /// An FFmpeg that fills its stderr before the frames it is read for: it must still be read to
    /// its end, where it once left both waiting for ever.
    #[cfg(unix)]
    #[test]
    fn frames_are_read_from_an_ffmpeg_that_fills_its_stderr() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().expect("a folder");
        let fake = dir.path().join("ffmpeg");
        // 4000 lines of errors, far more than a pipe holds, then two 4x2 grey frames.
        std::fs::write(
            &fake,
            "#!/bin/sh\ni=0\nwhile [ $i -lt 4000 ]; do echo \"hardware accelerator failed to decode picture $i\" >&2; i=$((i+1)); done\nprintf '0123456789abcdef'\n",
        )
        .expect("the fake");
        std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755))
            .expect("executable");
        let (send, receive) = std::sync::mpsc::channel();
        let ffmpeg = fake.to_string_lossy().into_owned();
        std::thread::spawn(move || {
            let mut frames = 0;
            let result = frames_with(
                &ffmpeg,
                Path::new("in.mp4"),
                Some(2),
                (4, 2),
                ("gray", 1),
                |_, _| frames += 1,
            );
            let _ = send.send((result.is_ok(), frames));
        });
        let finished = receive.recv_timeout(std::time::Duration::from_secs(20));
        assert_eq!(
            finished,
            Ok((true, 2)),
            "the read never finished, or lost frames"
        );
    }
    use super::*;

    /// An envelope of clicks every `period` seconds over quiet.
    fn clicks(period: f64, seconds: f64) -> Vec<f64> {
        let every = hops(period);
        (0..hops(seconds))
            .map(|i| if i % every < 3 { -12.0 } else { -60.0 })
            .collect()
    }

    #[test]
    fn clicks_have_onsets_and_a_tempo() {
        let levels = clicks(0.5, 10.0);
        let found = onsets(&levels);
        assert_eq!(found.len(), 20, "{found:?}");
        assert_eq!(found[..2], [0.0, 0.5]);
        let tempo = tempo(&levels, found.len()).unwrap();
        assert!((tempo.bpm - 120.0).abs() < 1.0, "{tempo:?}");
        assert!(tempo.first < 0.02, "{tempo:?}");
    }

    #[test]
    fn spectral_flux_and_dp_tracker_detect_128bpm_beats_under_loud_compression() {
        // Synthesize 4 seconds of 16 kHz loudly compressed EDM: constant loud synth chord bed
        // (zero quiet pauses, broadband RMS variance < 2 dB) + 128 BPM kick/snare/hi-hat + tanh limiter.
        let sr_u32 = 16_000u32;
        let sr = sr_u32 as f64;
        let duration = 4.0f64;
        let n = (sr * duration) as usize;
        let beat_period = 60.0 / 128.0;
        let mut samples = Vec::with_capacity(n);
        let mut lcg = 0x1234_5678_9abc_def0u64;
        for i in 0..n {
            let t = i as f64 / sr;
            // Constant loud supersaw-like chord bed (220, 277.18, 329.63, 440 Hz).
            let pad = 0.24 * (std::f64::consts::TAU * 220.0 * t).sin()
                + 0.22 * (std::f64::consts::TAU * 277.18 * t).sin()
                + 0.20 * (std::f64::consts::TAU * 329.63 * t).sin()
                + 0.16 * (std::f64::consts::TAU * 440.0 * t).sin();

            // Kick on every beat (pitch-swept 130 Hz -> 48 Hz sine burst).
            let bt = t % beat_period;
            let kick = if bt < 0.14 {
                let env = (-bt * 24.0).exp();
                let phase = std::f64::consts::TAU
                    * (48.0 * bt + (82.0 / 35.0) * (1.0 - (-35.0 * bt).exp()));
                1.1 * env * phase.sin()
            } else {
                0.0
            };

            // Snare on beats 2 & 4 (band-limited deterministic noise + 220 Hz body).
            let beat_idx = (t / beat_period).floor() as usize;
            let snare = if beat_idx % 2 == 1 && bt < 0.10 {
                lcg = lcg
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let white = ((lcg >> 33) as f64 / (1u64 << 31) as f64) * 2.0 - 1.0;
                0.85 * (-bt * 32.0).exp() * white
            } else {
                0.0
            };

            // Soft-clip / brickwall limiter mimicking mastered TikTok/EDM loudness.
            let mixed = ((pad + kick + snare) * 2.4).tanh();
            samples.push(mixed as f32);
        }

        let res = analyze_pcm(&samples, sr_u32);
        // Old RMS-only detector fails completely here (finds <= 1 onset and tempo == None).
        assert!(
            onsets(&res.levels).len() <= 2,
            "fixture must defeat legacy RMS-only onset detector, got {:?}",
            onsets(&res.levels)
        );
        let tempo = res
            .tempo
            .expect("spectral flux + DP must lock 128 BPM under compression");
        assert!(
            (tempo.bpm - 128.0).abs() <= 1.5,
            "expected ~128 BPM, got {tempo:?}"
        );
        assert!(
            res.beats.len() >= 7 && res.beats.len() <= 10,
            "expected ~8-9 beats in 4s at 128 BPM, got {:?}",
            res.beats
        );
        assert!(
            res.kicks.len() >= 7,
            "expected low-band kicks detected, got {:?}",
            res.kicks
        );
        assert!(
            res.snares.len() >= 3,
            "expected mid-band snares detected, got {:?}",
            res.snares
        );
        // Verify beat phase does not drift cumulatively over the 4s window.
        for &b in &res.beats {
            let nearest = (b / beat_period).round() * beat_period;
            assert!(
                (b - nearest).abs() <= 0.04,
                "beat {b:.3}s drifted from 128 BPM grid (nearest {nearest:.3}s)"
            );
        }
    }

    #[test]
    fn abrupt_tone_offset_into_silence_is_not_flagged_as_an_onset() {
        let sr = 16_000u32;
        let n = (sr * 4) as usize;
        let cut = (sr * 3) as usize;
        // Abrupt rectangular shutoff of a 440 Hz tone at t = 3.0s into silence.
        let samples: Vec<f32> = (0..n)
            .map(|i| {
                if i < cut {
                    (0.5 * (std::f64::consts::TAU * 440.0 * i as f64 / sr as f64).sin()) as f32
                } else {
                    0.0
                }
            })
            .collect();
        let res = analyze_pcm(&samples, sr);
        assert!(
            res.onsets.iter().all(|&t| t < 0.2),
            "tone shutoff at 3.0s produced spurious onset: {:?}",
            res.onsets
        );
        assert!(
            res.kicks.iter().all(|&t| t < 0.2),
            "tone shutoff at 3.0s produced spurious kick: {:?}",
            res.kicks
        );
    }
}
