//! FFmpeg encoder probing, progress reporting, and cancellation helpers shared by
//! `gauge-media::media::proxy` and `gauge-render`.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Mutex, PoisonError};
use std::thread;
use std::time::Duration;

use crate::encoder::{
    encode_output_args, keep_encoders_that_open_with_outcome, parse_encoder_capabilities,
    select_software_encoder, select_video_encoder, with_available_software_encoder,
    EncoderCapabilities, EncoderProbeOutcome, EncoderSelection, HardwareEncoderFamily,
    SelectEncoderOptions, VideoCodec, SOFTWARE_H264, SOFTWARE_HEVC,
};
use crate::error::{EngineError, Result};
use crate::process::ffmpeg::{
    cached_encoder_listing, hidden_command, parse_time_seconds, probe_timeout, resolve_ffmpeg_bin,
    run_allow_failure_timeout, tail,
};
use crate::process::resources::budget;
use crate::process::sidecar::{self, CancellationToken};

const CANCEL_FILE_POLL_INTERVAL: Duration = Duration::from_millis(20);

pub fn resolved_software_encoder(codec: VideoCodec) -> &'static str {
    cached_encoder_listing()
        .map(|listing| select_software_encoder(listing, codec))
        .unwrap_or(match codec {
            VideoCodec::H264 => SOFTWARE_H264,
            VideoCodec::Hevc => SOFTWARE_HEVC,
        })
}

pub fn detect_and_select_encoder(options: &SelectEncoderOptions) -> Result<EncoderSelection> {
    let ffmpeg = resolve_ffmpeg_bin();
    let listing = cached_encoder_listing()?;
    let resolved = with_available_software_encoder(listing, options);
    let mut capabilities = parse_encoder_capabilities(listing, ffmpeg);
    keep_encoders_that_open_with_outcome(&mut capabilities.encoders, &resolved, |family| {
        hardware_encoder_probe(family, resolved.codec)
    });
    Ok(select_video_encoder(&capabilities.encoders, &resolved))
}

/// Try encoding a single black frame with `family`'s encoder for `codec`, bounded by `timeout`.
/// Kills the FFmpeg process group and returns [`EncoderProbeOutcome::TimedOut`] if driver or
/// VAAPI/DRM/X11 initialization hangs.
pub fn probe_hardware_encoder(
    ffmpeg_bin: &str,
    family: HardwareEncoderFamily,
    codec: VideoCodec,
    timeout: Duration,
) -> EncoderProbeOutcome {
    let encoder = family.encoder_name(codec);
    let selection = EncoderSelection {
        encoder: encoder.to_owned(),
        hardware: true,
        family: Some(family),
        reason: String::new(),
    };
    let budget = budget();
    let mut args: Vec<String> = [
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=black:s=256x256:r=30",
        "-frames:v",
        "1",
    ]
    .map(String::from)
    .into();
    args.extend(encode_output_args(
        &selection,
        budget.software_crf,
        budget.software_preset,
    ));
    args.extend(["-pix_fmt", "yuv420p", "-f", "null", "-"].map(String::from));
    match run_allow_failure_timeout(ffmpeg_bin, &args, timeout) {
        Ok(Some(output)) if output.code == 0 => EncoderProbeOutcome::Opens,
        Ok(Some(_)) | Err(_) => EncoderProbeOutcome::Failed,
        Ok(None) => {
            log::warn!(
                "hardware encoder probe `{encoder}` timed out after {} ms; falling back",
                timeout.as_millis()
            );
            EncoderProbeOutcome::TimedOut
        }
    }
}

/// Probe every listed hardware encoder in `capabilities` in parallel, each bounded by `timeout`,
/// marking entries that fail to open or time out as unavailable with an explicit reason.
pub fn probe_listed_encoders(capabilities: &mut EncoderCapabilities, timeout: Duration) {
    let ffmpeg_bin = capabilities.ffmpeg_bin.clone();
    let targets: Vec<(usize, HardwareEncoderFamily, VideoCodec)> = capabilities
        .encoders
        .iter()
        .enumerate()
        .filter(|(_, entry)| entry.available)
        .filter_map(|(idx, entry)| {
            let codec = if entry.encoder == entry.family.encoder_name(VideoCodec::H264) {
                VideoCodec::H264
            } else if entry.encoder == entry.family.encoder_name(VideoCodec::Hevc) {
                VideoCodec::Hevc
            } else {
                return None;
            };
            Some((idx, entry.family, codec))
        })
        .collect();
    if targets.is_empty() {
        return;
    }
    let outcomes: Vec<(usize, EncoderProbeOutcome)> = thread::scope(|scope| {
        let handles: Vec<_> = targets
            .into_iter()
            .map(|(idx, family, codec)| {
                let ffmpeg = ffmpeg_bin.as_str();
                scope.spawn(move || (idx, probe_hardware_encoder(ffmpeg, family, codec, timeout)))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or((usize::MAX, EncoderProbeOutcome::Failed))
            })
            .collect()
    });
    for (idx, outcome) in outcomes {
        let Some(entry) = capabilities.encoders.get_mut(idx) else {
            continue;
        };
        match outcome {
            EncoderProbeOutcome::Opens => {}
            EncoderProbeOutcome::Failed => {
                entry.available = false;
                entry.reason = Some("Encoder is listed but does not open on this machine".into());
            }
            EncoderProbeOutcome::TimedOut => {
                entry.available = false;
                entry.reason = Some(format!(
                    "Encoder probe timed out after {} ms",
                    timeout.as_millis()
                ));
            }
        }
    }
}

/// Whether `family`'s encoder for `codec` encodes a frame with the
/// arguments and pixel format a render gives it. Tried once per process
/// (negative-cached latch on failure or timeout).
fn hardware_encoder_probe(family: HardwareEncoderFamily, codec: VideoCodec) -> EncoderProbeOutcome {
    static OPENS: Mutex<BTreeMap<&'static str, EncoderProbeOutcome>> = Mutex::new(BTreeMap::new());
    let encoder = family.encoder_name(codec);
    {
        let opens = OPENS.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(&outcome) = opens.get(encoder) {
            return outcome;
        }
    }
    let outcome = probe_hardware_encoder(resolve_ffmpeg_bin(), family, codec, probe_timeout());
    let mut opens = OPENS.lock().unwrap_or_else(PoisonError::into_inner);
    *opens.entry(encoder).or_insert(outcome)
}

/// Whether the encoder `name` is in this FFmpeg's `-encoders` listing.
pub fn encoder_available(name: &str) -> bool {
    cached_encoder_listing().is_ok_and(|listing| {
        listing
            .lines()
            .any(|line| line.split_whitespace().any(|token| token == name))
    })
}

/// An FFmpeg that ended, as an error unless it ended well.
pub fn finished_well(finished: sidecar::Finished) -> Result<()> {
    if finished.status.success() {
        return Ok(());
    }
    Err(EngineError::Ffmpeg {
        code: finished.status.code().unwrap_or(-1),
        stderr: tail(finished.stderr.trim(), 2000).to_owned(),
    })
}

/// What FFmpeg says it is, once: a stretch another FFmpeg encoded is not joined to this one's.
pub fn ffmpeg_version() -> &'static str {
    static VERSION: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    VERSION.get_or_init(|| {
        run_allow_failure_timeout(
            resolve_ffmpeg_bin(),
            &["-version".to_owned()],
            probe_timeout(),
        )
        .ok()
        .flatten()
        .map(|output| output.stdout.lines().next().unwrap_or_default().to_owned())
        .unwrap_or_default()
    })
}

fn extract_time(line: &str) -> Option<&str> {
    let index = line.find("time=")?;
    let rest = &line[index + 5..];
    let end = rest.find(' ').unwrap_or(rest.len());
    Some(&rest[..end])
}

/// Run ffmpeg to completion, reporting progress through `duration` seconds
/// of output when it is positive.
pub fn run_ffmpeg_with_progress<F>(
    args: &[String],
    duration: f64,
    cancellation: &CancellationToken,
    mut on_progress: Option<F>,
) -> Result<()>
where
    F: FnMut(f64),
{
    let mut command = hidden_command(resolve_ffmpeg_bin());
    command.args(args);
    let finished = sidecar::run(command, cancellation, |line| {
        let Some(seconds) = extract_time(line).and_then(parse_time_seconds) else {
            return;
        };
        if let (Some(callback), true) = (on_progress.as_mut(), duration > 0.0) {
            callback((seconds / duration).clamp(0.0, 1.0));
        }
    })?;
    if finished.status.success() {
        return Ok(());
    }
    let detail = finished.stderr.trim();
    Err(EngineError::Ffmpeg {
        code: finished.status.code().unwrap_or(-1),
        stderr: if detail.is_empty() {
            "ffmpeg failed".into()
        } else {
            tail(detail, 2000).to_owned()
        },
    })
}

/// Watch a project-local cancellation marker for one render invocation.
pub fn spawn_cancel_file_watcher(
    path: PathBuf,
    cancellation: CancellationToken,
) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        while !cancellation.is_cancelled() {
            if path.is_file() {
                cancellation.cancel();
                break;
            }
            thread::sleep(CANCEL_FILE_POLL_INTERVAL);
        }
    })
}

/// Progress callback that writes `{"progress":n}` JSON lines to stderr.
pub fn stderr_progress_callback() -> impl FnMut(f64) {
    let mut last = -1.0_f64;
    move |ratio: f64| {
        let rounded = (ratio * 10_000.0).round() / 10_000.0;
        if (rounded - last).abs() < 0.0001 {
            return;
        }
        last = rounded;
        // Progress is only told: a closed stderr must not stop the render.
        let _ = writeln!(std::io::stderr(), r#"{{"progress":{rounded}}}"#);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn cancellation_marker_only_cancels_its_own_render_token() {
        let directory = tempfile::tempdir().expect("temp directory");
        let first_path = directory.path().join("first.cancel");
        let second_path = directory.path().join("second.cancel");
        let first = CancellationToken::new();
        let second = CancellationToken::new();
        let first_watcher = spawn_cancel_file_watcher(first_path.clone(), first.clone());
        let second_watcher = spawn_cancel_file_watcher(second_path, second.clone());
        fs::write(&first_path, b"cancelled\n").expect("cancel marker");
        for _ in 0..100 {
            if first.is_cancelled() {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert!(first.is_cancelled());
        assert!(!second.is_cancelled());
        second.cancel();
        first_watcher.join().expect("first watcher");
        second_watcher.join().expect("second watcher");
    }
}
