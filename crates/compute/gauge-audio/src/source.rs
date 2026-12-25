//! Where a mixer reads the sound of media files: stereo at [`RATE`](crate::RATE), from any
//! frame, plus Layer-E 16-bit PCM WAV decoding and 48 kHz stereo resampling.

use crate::{CHANNELS, RATE};
use std::path::Path;
use std::sync::Arc;

/// A file's sound, stereo at [`RATE`](crate::RATE), counted in frames from its start.
pub trait Reader: Send {
    /// Frames `[first, first + out.len() / 2)`, interleaved, into `out`; silence where the file
    /// has none, before its start and past its end. A reader that streams is read forward most
    /// of the time and may be slower when asked for what it passed.
    fn read(&mut self, first: i64, out: &mut [f32]);
}

/// Opens the sound of media files by path.
pub trait Library: Send + Sync {
    /// A reader of `path`'s sound; `None` for a file with none, or one that cannot be read, which
    /// is then silent.
    fn open(&self, path: &str) -> Option<Box<dyn Reader>>;
}

/// A sound decoded whole: interleaved stereo frames from the file's start.
#[derive(Clone, Debug)]
pub struct Decoded(pub Arc<Vec<f32>>);

impl Reader for Decoded {
    fn read(&mut self, first: i64, out: &mut [f32]) {
        copy_from(&self.0, first, out);
    }
}

/// Frames of `sound` from `first` into `out`, silence outside it.
pub(crate) fn copy_from(sound: &[f32], first: i64, out: &mut [f32]) {
    let frames = (sound.len() / 2) as i64;
    let wanted = (out.len() / 2) as i64;
    let (lo, hi) = (first.clamp(0, frames), (first + wanted).clamp(0, frames));
    out.fill(0.0);
    if lo < hi {
        let into = ((lo - first) * 2) as usize;
        let count = ((hi - lo) * 2) as usize;
        let from = (lo * 2) as usize;
        out[into..into + count].copy_from_slice(&sound[from..from + count]);
    }
}

/// Decode a standard 16-bit PCM WAV file (mono or stereo) into interleaved stereo `f32` samples.
///
/// Used by Sound Atlas, Audio Contact Sheets, and Layer-E PCM I/O to read local WAV samples and
/// backing mixes without requiring external codec binaries.
pub fn decode_wav_pcm16_stereo(bytes: &[u8]) -> Result<(u32, Vec<f32>), String> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE file".to_owned());
    }
    let mut pos = 12usize;
    let mut sample_rate = 0u32;
    let mut channels = 0u16;
    let mut bits_per_sample = 0u16;
    let mut audio_format = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        if pos + size > bytes.len() {
            return Err("truncated WAV chunk".to_owned());
        }
        if id == b"fmt " && size >= 16 {
            audio_format = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
            channels = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]);
            sample_rate = u32::from_le_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]);
            bits_per_sample = u16::from_le_bytes([bytes[pos + 14], bytes[pos + 15]]);
        } else if id == b"data" {
            data_slice = Some(&bytes[pos..pos + size]);
        }
        pos += size + (size & 1);
    }

    if audio_format != 1 || bits_per_sample != 16 || sample_rate == 0 {
        return Err(format!(
            "unsupported WAV format (fmt={audio_format}, bits={bits_per_sample}, sr={sample_rate}); expected 16-bit PCM"
        ));
    }
    if channels != 1 && channels != 2 {
        return Err(format!(
            "unsupported channel count {channels}; expected 1 or 2"
        ));
    }
    let data = data_slice.ok_or_else(|| "WAV missing data chunk".to_owned())?;
    let inv = 1.0f32 / 32768.0;
    let mut out = Vec::with_capacity((data.len() / 2) * if channels == 1 { 2 } else { 1 });
    if channels == 1 {
        for chunk in data.as_chunks::<2>().0 {
            let v = f32::from(i16::from_le_bytes([chunk[0], chunk[1]])) * inv;
            out.push(v);
            out.push(v);
        }
    } else {
        for chunk in data.as_chunks::<2>().0 {
            out.push(f32::from(i16::from_le_bytes([chunk[0], chunk[1]])) * inv);
        }
    }
    Ok((sample_rate, out))
}

/// Resample interleaved stereo PCM from `src_rate` to `RATE` (48 kHz) via Catmull–Rom cubic
/// interpolation. Returns the buffer unchanged when `src_rate == RATE`.
pub fn resample_stereo_to_48k(src_rate: u32, pcm: Vec<f32>) -> Vec<f32> {
    if src_rate == 0 || src_rate == RATE || pcm.len() < 4 {
        return pcm;
    }
    let src_frames = pcm.len() / CHANNELS;
    let dst_frames = ((src_frames as f64) * f64::from(RATE) / f64::from(src_rate))
        .round()
        .max(1.0) as usize;
    let ratio = f64::from(src_rate) / f64::from(RATE);
    let mut out = Vec::with_capacity(dst_frames * CHANNELS);
    let sample_at = |frame: isize, ch: usize| -> f64 {
        let clamped = frame.clamp(0, (src_frames - 1) as isize) as usize;
        f64::from(pcm[clamped * CHANNELS + ch])
    };
    for i in 0..dst_frames {
        let pos = i as f64 * ratio;
        let idx = pos.floor() as isize;
        let frac = pos - (idx as f64);
        for ch in 0..CHANNELS {
            let ym1 = sample_at(idx - 1, ch);
            let y0 = sample_at(idx, ch);
            let y1 = sample_at(idx + 1, ch);
            let y2 = sample_at(idx + 2, ch);
            let c0 = y0;
            let c1 = 0.5 * (y1 - ym1);
            let c2 = ym1 - 2.5 * y0 + 2.0 * y1 - 0.5 * y2;
            let c3 = 0.5 * (y2 - ym1) + 1.5 * (y0 - y1);
            let v = ((c3 * frac + c2) * frac + c1) * frac + c0;
            out.push(v.clamp(-1.0, 1.0) as f32);
        }
    }
    out
}

/// Decode a 16-bit PCM WAV file into interleaved stereo f32 resampled to Gauge's 48 kHz [`RATE`].
pub fn decode_wav_pcm16_stereo_48k(bytes: &[u8]) -> Result<Vec<f32>, String> {
    let (sr, pcm) = decode_wav_pcm16_stereo(bytes)?;
    Ok(resample_stereo_to_48k(sr, pcm))
}

/// Read the 16-bit PCM WAV file at `path` as [`decode_wav_pcm16_stereo_48k`] decodes it.
pub fn read_wav_pcm16_stereo_48k(path: &Path) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("reading WAV {}: {e}", path.display()))?;
    decode_wav_pcm16_stereo_48k(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::foley::encode_wav_stereo_48k;
    use std::f64::consts::TAU;

    fn make_mono_pcm16_wav(sample_rate: u32, samples: &[i16]) -> Vec<u8> {
        let data_bytes = (samples.len() * 2) as u32;
        let byte_rate = sample_rate * 2;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&sample_rate.to_le_bytes());
        wav.extend_from_slice(&byte_rate.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes()); // block align
        wav.extend_from_slice(&16u16.to_le_bytes()); // bits
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in samples {
            wav.extend_from_slice(&s.to_le_bytes());
        }
        wav
    }

    #[test]
    fn wav_pcm16_roundtrip_and_48k_resampling() {
        let frames = 480usize;
        let mut src = Vec::with_capacity(frames * CHANNELS);
        for i in 0..frames {
            let t = i as f64 / f64::from(RATE);
            src.push((TAU * 440.0 * t).sin() as f32 * 0.5);
            src.push((TAU * 660.0 * t).cos() as f32 * 0.25);
        }
        let wav = encode_wav_stereo_48k(&src);
        let (sr, decoded) = decode_wav_pcm16_stereo(&wav).expect("valid 48k stereo wav");
        assert_eq!(sr, RATE);
        assert_eq!(decoded.len(), src.len());
        for (a, b) in src.iter().zip(&decoded) {
            assert!(
                (a - b).abs() < 1e-3,
                "quantization error too large: {a} vs {b}"
            );
        }
        assert_eq!(
            decode_wav_pcm16_stereo_48k(&wav).expect("48k passthrough"),
            decoded
        );

        // Mono 24 kHz -> stereo 48 kHz resamples 2x frames and duplicates L==R.
        let mono_24k: Vec<i16> = (0..240)
            .map(|i| ((TAU * 400.0 * i as f64 / 24_000.0).sin() * 16_000.0) as i16)
            .collect();
        let wav_mono = make_mono_pcm16_wav(24_000, &mono_24k);
        let up = decode_wav_pcm16_stereo_48k(&wav_mono).expect("mono 24k -> stereo 48k");
        assert_eq!(up.len(), 480 * CHANNELS);
        for pair in up.as_chunks::<2>().0 {
            assert_eq!(pair[0], pair[1]);
        }

        // Disk read round-trip.
        let path =
            std::env::temp_dir().join(format!("gauge_source_wav_{}.wav", std::process::id()));
        std::fs::write(&path, &wav).expect("write temp wav");
        let from_disk = read_wav_pcm16_stereo_48k(&path).expect("read wav from disk");
        let _ = std::fs::remove_file(&path);
        assert_eq!(from_disk, decoded);
    }
}
