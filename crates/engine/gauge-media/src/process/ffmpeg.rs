//! ffmpeg/ffprobe process helpers. Array-arg spawns only (no shell).
//!
//! Binary paths, hardware-decode args, and encoder listings are resolved once
//! per process. Re-running `ffmpeg -version` / `-encoders` on every probe or
//! render was the dominant engine-side overhead outside ffmpeg itself.

use std::io;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::Duration;

use crate::error::{EngineError, Result};
use crate::process::resources::ffmpeg_thread_count;

/// Default wall-clock budget for short-lived FFmpeg capability and hardware probes
/// (`-version`, `-encoders`, `-hwaccels`, `-init_hw_device`, and single-frame encoder open checks).
pub const DEFAULT_PROBE_TIMEOUT: Duration = Duration::from_secs(5);
const MIN_PROBE_TIMEOUT_MS: u64 = 50;
const MAX_PROBE_TIMEOUT_MS: u64 = 60_000;

/// Timeout applied to FFmpeg capability and hardware probes; overridden by `GAUGE_PROBE_TIMEOUT_MS`.
pub fn probe_timeout() -> Duration {
    std::env::var("GAUGE_PROBE_TIMEOUT_MS")
        .ok()
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .map(|ms| Duration::from_millis(ms.clamp(MIN_PROBE_TIMEOUT_MS, MAX_PROBE_TIMEOUT_MS)))
        .unwrap_or(DEFAULT_PROBE_TIMEOUT)
}

#[derive(Debug, Clone)]
pub struct CommandOutput {
    pub code: i32,
    pub stdout: String,
    pub stderr: String,
}

/// A command for a console tool, for what runs inside the editor as well as
/// gauged. The editor has no console, so on Windows each such tool it starts
/// would otherwise open a window of its own.
#[cfg(windows)]
pub fn hidden_command(program: impl AsRef<std::ffi::OsStr>) -> Command {
    use std::os::windows::process::CommandExt;
    let mut command = Command::new(program);
    command.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    command
}

#[cfg(not(windows))]
pub fn hidden_command(program: impl AsRef<std::ffi::OsStr>) -> Command {
    Command::new(program)
}

fn bin_exists(candidate: &str) -> bool {
    crate::process::sidecar::output_with_timeout(
        hidden_command(candidate).arg("-version"),
        probe_timeout(),
    )
    .ok()
    .flatten()
    .is_some_and(|output| output.status.success())
}

pub fn resolve_ffmpeg_bin() -> &'static str {
    static BIN: OnceLock<String> = OnceLock::new();
    BIN.get_or_init(|| {
        let program = std::env::current_exe().ok();
        let beside = program.as_deref().and_then(Path::parent);
        ffmpeg_candidates(std::env::var("GAUGE_FFMPEG").ok(), beside)
            .into_iter()
            .find(|candidate| bin_exists(candidate))
            .unwrap_or_else(|| "ffmpeg".into())
    })
    .as_str()
}

/// Where to look for ffmpeg, in order: `GAUGE_FFMPEG`; beside the program that is running, as
/// each package carries it (gauged, gauge and the editor sit beside it); Homebrew's
/// `ffmpeg-full`; and then `PATH`. Windows looks beside the program by itself, but macOS and
/// Linux would not, and a Mac without Homebrew has no ffmpeg on `PATH`: there gauged imported
/// media with no probe, at a made-up size, rate and length.
fn ffmpeg_candidates(configured: Option<String>, beside: Option<&Path>) -> Vec<String> {
    let mut candidates: Vec<String> = Vec::new();
    candidates.extend(configured.filter(|value| !value.is_empty()));
    if let Some(folder) = beside {
        let bundled = folder.join(format!("ffmpeg{}", std::env::consts::EXE_SUFFIX));
        candidates.push(bundled.to_string_lossy().into_owned());
    }
    candidates.push("/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg".into());
    candidates.push("ffmpeg".into());
    candidates
}

pub fn resolve_ffprobe_bin() -> &'static str {
    static BIN: OnceLock<String> = OnceLock::new();
    BIN.get_or_init(|| {
        let sibling = ffprobe_beside(resolve_ffmpeg_bin());
        match sibling {
            Some(sibling) if bin_exists(&sibling) => sibling,
            _ => "ffprobe".into(),
        }
    })
    .as_str()
}

/// The ffprobe that comes with the ffmpeg at `ffmpeg`, when that is a path.
fn ffprobe_beside(ffmpeg: &str) -> Option<String> {
    let path = Path::new(ffmpeg);
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())?;
    (path.file_stem()? == "ffmpeg").then(|| {
        parent
            .join(format!("ffprobe{}", std::env::consts::EXE_SUFFIX))
            .to_string_lossy()
            .into_owned()
    })
}

/// Cached `-hwaccel <name>` pair for video decode, or empty when none exist.
/// Encode output is unchanged; this only accelerates decode into software filters.
///
/// Auto-selects VideoToolbox on macOS, but not in a virtual machine (see
/// [`runs_in_a_guest`]), and D3D11VA on Windows, but only where a D3D11
/// video device opens (see [`hw_device_opens`]): ffmpeg stops rather than
/// decode in software when the device a named hwaccel needs cannot be made.
/// Other GPUs (`cuda`, `qsv`, `vaapi`, …) must be opted in with
/// `GAUGE_HWACCEL=<name>`, which is passed on as asked, with nothing tried
/// first, and so also asks for VideoToolbox in a guest or D3D11VA where no
/// device opened. `GAUGE_HWACCEL=none` disables it.
pub fn hwaccel_decode_args() -> &'static [String] {
    static ARGS: OnceLock<Vec<String>> = OnceLock::new();
    ARGS.get_or_init(|| {
        let asked = std::env::var("GAUGE_HWACCEL").ok();
        let chosen = chosen_hwaccel(
            asked.as_deref(),
            std::env::consts::OS,
            hwaccel_listed,
            runs_in_a_guest,
            hw_device_opens,
        );
        match chosen {
            Some(name) => vec!["-hwaccel".into(), name],
            None => Vec::new(),
        }
    })
}

/// The hwaccel to decode with on `os` (as `std::env::consts::OS` names it),
/// given what `GAUGE_HWACCEL` asked for.
///
/// A name asked for is the answer, and nothing is looked at for it. Left to
/// Gauge (unset, or `auto`), the system's own decoder is the answer when this
/// ffmpeg lists it and it can be used here: `listed` says whether `ffmpeg
/// -hwaccels` names an hwaccel, `in_a_guest` whether this is a virtual
/// machine, and `opens` whether a device of a type can be made. Each is asked
/// only when the answer turns on it, as each starts a process.
///
/// Not ffmpeg's own `-hwaccel auto`: that does go on in software when no
/// device opens, but it takes the first device type of the codec's list that
/// does, which on Windows puts DXVA2 before D3D11VA and can end on CUDA or
/// Vulkan.
fn chosen_hwaccel(
    asked: Option<&str>,
    os: &str,
    listed: impl Fn(&str) -> bool,
    in_a_guest: impl Fn() -> bool,
    opens: impl Fn(&str) -> bool,
) -> Option<String> {
    if let Some(asked) = asked.map(str::trim) {
        if asked.is_empty() || asked.eq_ignore_ascii_case("none") {
            return None;
        }
        if !asked.eq_ignore_ascii_case("auto") {
            return Some(asked.to_ascii_lowercase());
        }
    }
    let name = match os {
        "macos" if listed("videotoolbox") && !in_a_guest() => "videotoolbox",
        "windows" if listed("d3d11va") && opens("d3d11va") => "d3d11va",
        _ => return None,
    };
    Some(name.into())
}

/// Whether `ffmpeg -hwaccels` lists `name`: that the build has it, not that
/// this machine can use it.
fn hwaccel_listed(name: &str) -> bool {
    let timeout = probe_timeout();
    match run_allow_failure_timeout(
        resolve_ffmpeg_bin(),
        &["-nostdin".into(), "-hide_banner".into(), "-hwaccels".into()],
        timeout,
    ) {
        Ok(Some(output)) => output
            .stdout
            .lines()
            .chain(output.stderr.lines())
            .any(|line| line.trim() == name),
        Ok(None) => {
            log::warn!(
                "ffmpeg -hwaccels probe timed out after {} ms",
                timeout.as_millis()
            );
            false
        }
        Err(_) => false,
    }
}

/// Whether ffmpeg can make a hardware device of type `kind` on this machine,
/// by having it make one with nothing else to do.
///
/// `-hwaccel <kind>` makes its device the same way (`av_hwdevice_ctx_create`
/// with no device named), and when that fails ffmpeg decodes nothing: "No
/// device available for decoder: device type d3d11va needed for codec h264".
/// So it went on a GitHub hosted Windows runner, which has no GPU: its
/// ffmpeg lists d3d11va, and "Device creation failed" there.
fn hw_device_opens(kind: &str) -> bool {
    let timeout = probe_timeout();
    match run_allow_failure_timeout(
        resolve_ffmpeg_bin(),
        &[
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-init_hw_device",
            kind,
            "-f",
            "lavfi",
            "-i",
            "color=black:s=16x16",
            "-frames:v",
            "1",
            "-f",
            "null",
            "-",
        ]
        .map(String::from),
        timeout,
    ) {
        Ok(Some(output)) => output.code == 0,
        Ok(None) => {
            log::warn!(
                "ffmpeg hwaccel device probe `{kind}` timed out after {} ms",
                timeout.as_millis()
            );
            false
        }
        Err(_) => false,
    }
}

/// Whether this Mac runs under a hypervisor, by `kern.hv_vmm_present`.
///
/// VideoToolbox in a guest sets up paravirtualized decoding when a session
/// is first made. On GitHub's macOS runners that set-up stops answering
/// after some sessions, and from then on every ffmpeg asked for
/// VideoToolbox waits in it for ever
/// (`VTDecompressionSessionCreateWithOptions`, in
/// `VTParavirtualizationGuestSupportSetUpWithHandlers`) and stays behind
/// when killed, so whatever reads its frames waits too. A guest has no
/// decoder of its own to gain from: it decodes in software. Its encoders
/// are VideoToolbox's too, and wait the same way, with the render that
/// feeds them: it encodes in software as well.
#[expect(
    clippy::disallowed_methods,
    reason = "short-lived and waited on: sysctl reads one value"
)]
pub fn runs_in_a_guest() -> bool {
    static GUEST: OnceLock<bool> = OnceLock::new();
    *GUEST.get_or_init(|| {
        cfg!(target_os = "macos")
            && Command::new("/usr/sbin/sysctl")
                .args(["-n", "kern.hv_vmm_present"])
                .stdin(Stdio::null())
                .output()
                .is_ok_and(|output| String::from_utf8_lossy(&output.stdout).trim() == "1")
    })
}

/// Cached `ffmpeg -encoders` listing used by hardware encoder selection.
pub fn cached_encoder_listing() -> Result<&'static str> {
    static LISTING: OnceLock<String> = OnceLock::new();
    if let Some(listing) = LISTING.get() {
        return Ok(listing.as_str());
    }
    let ffmpeg = resolve_ffmpeg_bin();
    let timeout = probe_timeout();
    let Some(output) = run_allow_failure_timeout(
        ffmpeg,
        &["-nostdin".into(), "-hide_banner".into(), "-encoders".into()],
        timeout,
    )?
    else {
        return Err(EngineError::msg(format!(
            "{ffmpeg} -encoders timed out after {} ms",
            timeout.as_millis()
        )));
    };
    let listing = format!("{}\n{}", output.stdout, output.stderr);
    Ok(LISTING.get_or_init(|| listing).as_str())
}

pub fn run(bin: &str, args: &[String]) -> Result<CommandOutput> {
    run_in(bin, args, None)
}

/// [`run`] from the folder `dir`, for an argument that names a file by its place there.
pub fn run_in(bin: &str, args: &[String], dir: Option<&Path>) -> Result<CommandOutput> {
    let mut command = hidden_command(bin);
    if let Some(dir) = dir {
        command.current_dir(dir);
    }
    // A sidecar: what it is asked for can take as long as the media it reads.
    let output = crate::process::sidecar::output(command.args(args)).map_err(|error| {
        if error.kind() == io::ErrorKind::NotFound {
            EngineError::msg(format!("{bin} not found on PATH"))
        } else {
            EngineError::from(error)
        }
    })?;
    let code = output.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    if code == 0 {
        Ok(CommandOutput {
            code,
            stdout,
            stderr,
        })
    } else {
        Err(EngineError::Ffmpeg {
            code,
            stderr: format!(
                "{bin} exited with code {code}\nargs: {}\nstderr: {}",
                args.join(" "),
                tail(&stderr, 2000)
            ),
        })
    }
}

pub fn run_allow_failure(bin: &str, args: &[String]) -> Result<CommandOutput> {
    let output = crate::process::sidecar::output(hidden_command(bin).args(args))?;
    Ok(CommandOutput {
        code: output.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    })
}

/// Like [`run_allow_failure`], returning `Ok(None)` and killing the child process group
/// when `bin` does not finish within `timeout`.
pub fn run_allow_failure_timeout(
    bin: &str,
    args: &[String],
    timeout: Duration,
) -> Result<Option<CommandOutput>> {
    let Some(output) =
        crate::process::sidecar::output_with_timeout(hidden_command(bin).args(args), timeout)?
    else {
        return Ok(None);
    };
    Ok(Some(CommandOutput {
        code: output.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    }))
}

/// Parse ffmpeg's `time=HH:MM:SS.xx` (or `time=N.NN`) into seconds.
pub fn parse_time_seconds(time_str: &str) -> Option<f64> {
    let mut parts = time_str.split(':');
    let first = parts.next()?;
    if let (Some(minutes), Some(seconds)) = (parts.next(), parts.next()) {
        if parts.next().is_some() {
            return None;
        }
        let hours: f64 = first.parse().ok()?;
        let minutes: f64 = minutes.parse().ok()?;
        let seconds: f64 = seconds.parse().ok()?;
        return Some(hours * 3600.0 + minutes * 60.0 + seconds);
    }
    time_str
        .parse::<f64>()
        .ok()
        .filter(|value| value.is_finite())
}

/// A time as FFmpeg reads one: exact seconds with nine decimals and no trailing zeros.
pub fn secs(time: gauge_model::Time) -> String {
    let flicks = i128::from(time.flicks());
    let per = i128::from(gauge_model::time::FLICKS_PER_SECOND);
    let nanos = (flicks.abs() * 1_000_000_000 + per / 2) / per;
    let sign = if flicks < 0 && nanos != 0 { "-" } else { "" };
    let text = format!(
        "{sign}{}.{:09}",
        nanos / 1_000_000_000,
        nanos % 1_000_000_000
    );
    text.trim_end_matches('0').trim_end_matches('.').to_owned()
}

/// A frame rate as FFmpeg reads one, `num/den`.
pub fn rate_arg(rate: gauge_model::Rate) -> String {
    format!("{}/{}", rate.num(), rate.den())
}

/// The last `max` bytes of `value`, starting at a character boundary.
pub fn tail(value: &str, max: usize) -> &str {
    let mut start = value.len().saturating_sub(max);
    while !value.is_char_boundary(start) {
        start += 1;
    }
    &value[start..]
}

/// Prefix used on video decode/encode jobs: hwaccel (if any) plus a laptop-capped thread count.
pub fn video_decode_prefix() -> &'static [String] {
    static PREFIX: OnceLock<Vec<String>> = OnceLock::new();
    PREFIX.get_or_init(|| decode_prefix_with_threads(ffmpeg_thread_count()))
}

fn decode_prefix_with_threads(threads: usize) -> Vec<String> {
    let mut args = hwaccel_decode_args().to_vec();
    args.extend(["-threads".into(), threads.max(1).to_string()]);
    args
}

#[cfg(test)]
mod tests {
    use super::chosen_hwaccel;

    #[test]
    fn seconds_are_exact() {
        use super::secs;
        use gauge_model::{Rate, Time};
        let ntsc = Rate::FPS_23_976;
        assert_eq!(secs(ntsc.time_of(1)), "0.041708333");
        assert_eq!(secs(ntsc.time_of(24_000)), "1001");
        assert_eq!(secs(Time::ZERO), "0");
        assert_eq!(secs(-Rate::FPS_24.time_of(12)), "-0.5");
    }

    /// What Gauge picks by itself on `os`, with every hwaccel listed.
    fn chosen_by_itself(os: &str, in_a_guest: bool, opens: bool) -> Option<String> {
        chosen_hwaccel(None, os, |_| true, || in_a_guest, |_| opens)
    }

    // A listed d3d11va says the build has it. On a Windows machine with no
    // D3D11 video device (a GitHub hosted runner), asking for it stopped
    // every decode, so it is asked for only where a device opened.
    #[test]
    fn d3d11va_is_chosen_only_where_a_device_opens() {
        assert_eq!(
            chosen_by_itself("windows", false, true).as_deref(),
            Some("d3d11va")
        );
        assert_eq!(chosen_by_itself("windows", false, false), None);

        let tried = std::cell::RefCell::new(Vec::new());
        let opens = |kind: &str| {
            tried.borrow_mut().push(kind.to_owned());
            true
        };
        // The device type tried is the one that would be asked for.
        assert_eq!(
            chosen_hwaccel(None, "windows", |name| name == "d3d11va", || false, opens).as_deref(),
            Some("d3d11va")
        );
        assert_eq!(*tried.borrow(), ["d3d11va"]);
        // A build without it has nothing to try.
        tried.borrow_mut().clear();
        assert_eq!(
            chosen_hwaccel(None, "windows", |_| false, || false, opens),
            None
        );
        assert!(tried.borrow().is_empty());
    }

    #[test]
    fn videotoolbox_is_chosen_on_a_mac_that_is_not_a_guest() {
        let never_tried = |_: &str| -> bool { panic!("no device is tried on macOS") };
        assert_eq!(
            chosen_hwaccel(
                None,
                "macos",
                |name| name == "videotoolbox",
                || false,
                never_tried
            )
            .as_deref(),
            Some("videotoolbox")
        );
        assert_eq!(chosen_by_itself("macos", true, true), None);
        assert_eq!(
            chosen_hwaccel(None, "macos", |_| false, || false, never_tried),
            None
        );
    }
}
