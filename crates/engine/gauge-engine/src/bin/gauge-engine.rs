use std::io::{self, IsTerminal, Read};
use std::path::PathBuf;
use std::time::Duration;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use gauge_engine::media::derivatives::DerivativeCache;
use gauge_engine::media::probe::{
    detect_scenes, extract_exact_frames, extract_frames, info, parse_scene_times,
    parse_silencedetect, silence_detect,
};
use gauge_engine::media::proxy::{
    create_proxy_cache_key, proxy_ffmpeg_args, proxy_run, proxy_settings_from_value, ProxySettings,
    ProxySourceStat,
};
use gauge_engine::process::ffmpeg::{probe_timeout, resolve_ffmpeg_bin, run_allow_failure_timeout};
use gauge_engine::process::resources::budget;
use gauge_engine::render::encoder::{
    encoder_args, parse_encoder_capabilities, select_video_encoder, SelectEncoderOptions,
    VideoCodec,
};
use gauge_engine::{
    CancellationToken, TimeRange, TranscriptionBackend, TranscriptionOptions,
    TranscriptionProgress, TranscriptionStage,
};
use serde_json::{json, Value};

#[derive(Parser)]
#[command(name = "gauge-engine", about = "Gauge native media engine")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    Probe {
        #[command(subcommand)]
        action: ProbeAction,
    },
    Encoders {
        #[arg(long)]
        text: Option<String>,
        #[arg(long)]
        detect: bool,
        /// Probe each listed hardware encoder with a bounded timeout to check whether it opens on this machine.
        #[arg(long)]
        probe: bool,
        /// Timeout in milliseconds for FFmpeg capability listing and hardware probes (defaults to GAUGE_PROBE_TIMEOUT_MS or 5000).
        #[arg(long)]
        timeout_ms: Option<u64>,
    },
    Resources,
    SelectEncoder {
        #[arg(long)]
        prefer_hardware: bool,
        #[arg(long, default_value = "h264")]
        codec: CliCodec,
        #[arg(long)]
        software: Option<String>,
    },
    ProxyKey {
        #[arg(long)]
        source: String,
        #[arg(long)]
        size: u64,
        #[arg(long)]
        mtime_ms: f64,
        #[arg(long)]
        id: Option<String>,
    },
    ProxyArgs {
        #[arg(long)]
        input: String,
        #[arg(long)]
        output: String,
        #[arg(long)]
        width: Option<f64>,
        #[arg(long)]
        height: Option<f64>,
        #[arg(long)]
        video_codec: Option<String>,
    },
    ProxyRun {
        #[arg(long)]
        input: String,
        #[arg(long)]
        output: String,
    },
    /// Draw a frame of a project through the compositor, as a PNG.
    Frame {
        #[command(flatten)]
        options: FrameArgs,
    },
    /// Render a project's sequence to a file, as an export does.
    Render {
        /// The `.gauge` document.
        project: PathBuf,
        #[arg(long)]
        sequence: Option<String>,
        /// 360p at 15 fps, encoded fast.
        #[arg(long)]
        draft: bool,
        /// `standard`, `review` (H.264 12 Mb/s) or `prores_hq` (the
        /// ProRes 422 HQ master in QuickTime with 24-bit PCM).
        #[arg(long, default_value = "standard")]
        preset: String,
        /// Render pass: `picture`, `clay`, `depth`, `relative`, `normals`, `ids`, or `motion`.
        #[arg(long, default_value = "picture")]
        pass: String,
        /// Render only these clip ids as a white-on-black matte.
        #[arg(long)]
        matte: Vec<String>,
        /// Omit audio from the rendered output.
        #[arg(long)]
        no_sound: bool,
        #[arg(long)]
        out: PathBuf,
    },
    /// Measure a sequence's EBU R128 loudness: integrated, range, true
    /// peak and the momentary and short-term series.
    Loudness {
        /// The `.gauge` document.
        project: PathBuf,
        #[arg(long)]
        sequence: Option<String>,
    },
    /// Run the picture QC pass over a sequence: gamut, luma levels,
    /// flashing and black.
    Qc {
        /// The `.gauge` document.
        project: PathBuf,
        #[arg(long)]
        sequence: Option<String>,
    },
}

#[derive(clap::Args)]
struct FrameArgs {
    /// The `.gauge` document.
    project: PathBuf,
    /// Where in the sequence: seconds, or frames with `f` (`48f`).
    #[arg(long)]
    at: String,
    #[arg(long)]
    sequence: Option<String>,
    /// Render pass: `picture`, `clay`, `depth`, `relative`, `normals`, `ids`, or `motion`.
    #[arg(long, default_value = "picture")]
    pass: String,
    /// Render only these clip ids as a white-on-black matte.
    #[arg(long)]
    matte: Vec<String>,
    /// The size drawn, as a fraction of the canvas.
    #[arg(long, default_value_t = 1.0)]
    scale: f64,
    /// Burn captions in, as a render does.
    #[arg(long)]
    captions: bool,
    /// Draw this many frames on from `--at`, as playback does, and time
    /// them; the last is written.
    #[arg(long, default_value_t = 1)]
    frames: u32,
    /// Enable GPU acceleration even when drawing a single frame.
    #[arg(long)]
    gpu: bool,
    #[arg(long)]
    out: PathBuf,
}

#[derive(Subcommand)]
enum ProbeAction {
    Info {
        src: String,
    },
    /// Codecs, pixel format, bit depth, colour tags and the camera, lens,
    /// reel and timecode tags of a file.
    MediaInfo {
        src: String,
    },
    Silence {
        src: String,
        #[arg(long, default_value_t = -35.0, allow_hyphen_values = true)]
        threshold_db: f64,
        #[arg(long, default_value_t = 0.5)]
        min_duration: f64,
        #[arg(long)]
        parse: Option<String>,
    },
    Scenes {
        src: String,
        #[arg(long, default_value_t = 0.4)]
        threshold: f64,
        #[arg(long)]
        parse: Option<String>,
    },
    Frames {
        src: String,
        #[arg(long)]
        times: String,
        #[arg(long)]
        out_dir: String,
        #[arg(long, default_value_t = 1280)]
        max_width: u32,
    },
    Frame {
        src: String,
        #[arg(long)]
        time: f64,
        #[arg(long)]
        out_dir: String,
        #[arg(long, default_value_t = 1280)]
        max_width: u32,
    },
    Transcribe {
        #[command(flatten)]
        options: TranscriptionArgs,
    },
    Listen {
        #[command(flatten)]
        options: TranscriptionArgs,
    },
}

#[derive(clap::Args)]
struct TranscriptionArgs {
    src: String,
    #[arg(long)]
    start: Option<f64>,
    #[arg(long)]
    end: Option<f64>,
    #[arg(long)]
    duration: Option<f64>,
    #[arg(long, default_value = ".")]
    project_dir: PathBuf,
    #[arg(long)]
    model: Option<PathBuf>,
    #[arg(long)]
    model_version: Option<String>,
    #[arg(long)]
    backend_version: Option<String>,
    #[arg(long)]
    language: Option<String>,
    #[arg(long, default_value = "local")]
    backend: String,
}

#[derive(Clone, ValueEnum)]
enum CliCodec {
    H264,
    Hevc,
}

fn main() -> Result<()> {
    gauge_engine::process::sidecar::forward_termination_signals();
    gauge_engine::init_unified_backends();
    let done = run(Cli::parse());
    // A command that drew frames may have had the GPU brought up on a thread of its own.
    gauge_engine::render::settle_gpu("gauge-engine");
    done
}

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Commands::Probe { action } => match action {
            ProbeAction::Info { src } => print_json(&info(&src)?)?,
            ProbeAction::MediaInfo { src } => print_json(&gauge_engine::media_info(&src)?)?,
            ProbeAction::Silence {
                src,
                threshold_db,
                min_duration,
                parse,
            } => {
                let ranges = if let Some(text) = parse {
                    parse_silencedetect(&text)
                } else {
                    silence_detect(&src, threshold_db, min_duration)?
                };
                print_json(&ranges)?;
            }
            ProbeAction::Scenes {
                src,
                threshold,
                parse,
            } => {
                let ranges = if let Some(text) = parse {
                    parse_scene_times(&text)
                } else {
                    detect_scenes(&src, threshold)?
                };
                print_json(&ranges)?;
            }
            ProbeAction::Frames {
                src,
                times,
                out_dir,
                max_width,
            } => {
                let parsed: Vec<f64> = times
                    .split(',')
                    .filter(|part| !part.is_empty())
                    .map(|part| part.parse::<f64>())
                    .collect::<std::result::Result<_, _>>()
                    .context("times must be comma-separated numbers")?;
                print_json(&extract_frames(&src, &parsed, &out_dir, max_width)?)?;
            }
            ProbeAction::Frame {
                src,
                time,
                out_dir,
                max_width,
            } => {
                print_json(&extract_exact_frames(
                    &src,
                    &[time],
                    std::path::Path::new(&out_dir),
                    max_width,
                )?)?;
            }
            ProbeAction::Transcribe { options } => {
                print_json(&run_transcription(&options, false)?)?;
            }
            ProbeAction::Listen { options } => {
                print_json(&run_transcription(&options, true)?)?;
            }
        },
        Commands::Encoders {
            text,
            detect,
            probe,
            timeout_ms,
        } => {
            let timeout = timeout_ms
                .map(|ms| Duration::from_millis(ms.clamp(50, 60_000)))
                .unwrap_or_else(probe_timeout);
            let detect_listing = || -> Result<String> {
                let ffmpeg = resolve_ffmpeg_bin();
                let Some(output) = run_allow_failure_timeout(
                    ffmpeg,
                    &["-nostdin".into(), "-hide_banner".into(), "-encoders".into()],
                    timeout,
                )?
                else {
                    bail!(
                        "{ffmpeg} -encoders timed out after {} ms",
                        timeout.as_millis()
                    );
                };
                Ok(format!("{}\n{}", output.stdout, output.stderr))
            };
            let listing = if let Some(text) = text {
                text
            } else if detect || probe || io::stdin().is_terminal() {
                detect_listing()?
            } else {
                let stdin = read_stdin()?;
                if stdin.trim().is_empty() {
                    detect_listing()?
                } else {
                    stdin
                }
            };
            let mut capabilities = parse_encoder_capabilities(&listing, resolve_ffmpeg_bin());
            if probe {
                gauge_engine::render::probe_listed_encoders(&mut capabilities, timeout);
            }
            print_json(&capabilities)?;
        }
        Commands::Resources => {
            let budget = budget();
            print_json(&json!({
                "logicalCpus": budget.logical_cpus,
                "ffmpegThreads": budget.ffmpeg_threads,
                "whisperThreads": budget.whisper_threads,
                "extractParallelism": budget.extract_parallelism,
                "softwarePreset": budget.software_preset,
                "softwareCrf": budget.software_crf,
                "hardwareEncode": match budget.hardware_encode {
                    gauge_engine::HardwareEncodePolicy::Auto => "auto",
                    gauge_engine::HardwareEncodePolicy::Always => "hardware",
                    gauge_engine::HardwareEncodePolicy::Never => "software",
                },
            }))?;
        }
        Commands::SelectEncoder {
            prefer_hardware,
            codec,
            software,
        } => {
            let raw: Value = serde_json::from_str(&read_stdin()?)?;
            let capabilities: Vec<gauge_engine::EncoderCapability> =
                if let Some(encoders) = raw.get("encoders") {
                    serde_json::from_value(encoders.clone())?
                } else {
                    serde_json::from_value(raw)?
                };
            let mut options = SelectEncoderOptions {
                prefer_hardware,
                codec: match codec {
                    CliCodec::H264 => VideoCodec::H264,
                    CliCodec::Hevc => VideoCodec::Hevc,
                },
                ..Default::default()
            };
            if let Some(software) = software {
                options.software_encoder = software;
            }
            let selection = select_video_encoder(&capabilities, &options);
            let mut payload = serde_json::to_value(&selection)?;
            payload["args"] = json!(encoder_args(&selection));
            print_json(&payload)?;
        }
        Commands::ProxyKey {
            source,
            size,
            mtime_ms,
            id,
        } => {
            let settings: Value =
                serde_json::from_str(&read_stdin()?).unwrap_or_else(|_| json!({}));
            let key = create_proxy_cache_key(
                &source,
                id.as_deref(),
                &ProxySourceStat {
                    size,
                    mtime_ms,
                    ..ProxySourceStat::default()
                },
                &settings,
            )?;
            print_json(&json!({ "key": key }))?;
        }
        Commands::ProxyArgs {
            input,
            output,
            width,
            height,
            video_codec,
        } => {
            let stdin = read_stdin().unwrap_or_default();
            let mut settings = if stdin.trim().is_empty() {
                ProxySettings::default()
            } else {
                let parsed: Value = serde_json::from_str(&stdin).unwrap_or_else(|_| json!({}));
                proxy_settings_from_value(&parsed)
            };
            if width.is_some() {
                settings.width = width;
            }
            if height.is_some() {
                settings.height = height;
            }
            if video_codec.is_some() {
                settings.video_codec = video_codec;
            }
            print_json(&proxy_ffmpeg_args(&input, &output, &settings)?)?;
        }
        Commands::ProxyRun { input, output } => {
            let stdin = read_stdin().unwrap_or_default();
            let settings = if stdin.trim().is_empty() {
                ProxySettings::default()
            } else {
                let parsed: Value = serde_json::from_str(&stdin).unwrap_or_else(|_| json!({}));
                proxy_settings_from_value(&parsed)
            };
            let duration = settings.duration;
            proxy_run(&input, &output, &settings, duration)?;
            print_json(&json!({ "ok": true, "output": output }))?;
        }
        Commands::Frame { options } => print_json(&draw_frame(&options)?)?,
        Commands::Render {
            project,
            sequence,
            draft,
            preset,
            pass,
            matte,
            no_sound,
            out,
        } => {
            let Some(preset) = gauge_engine::render::RenderPreset::parse(&preset) else {
                bail!("unknown preset `{preset}`: use standard, review, prores_hq or hevc_hdr");
            };
            let pass = gauge_engine::render::still::parse_pass(&pass)?;
            let (document, catalog) = read_project(&project)?;
            let started = std::time::Instant::now();
            let sound = !no_sound && pass == gauge_model::Pass::Picture && matte.is_empty();
            gauge_engine::render::render_program::<fn(f64)>(
                &document,
                sequence.as_deref(),
                None,
                &gauge_engine::render::RenderOptions {
                    output: out.to_string_lossy().into_owned(),
                    draft,
                    preset,
                    pass,
                    matte,
                    sound,
                    project_dir: Some(project_dir(&project).to_path_buf()),
                    catalog: Some(catalog),
                    ..gauge_engine::render::RenderOptions::default()
                },
                None,
            )?;
            print_json(&json!({
                "out": out,
                "pass": pass.name(),
                "seconds": (started.elapsed().as_secs_f64() * 100.0).round() / 100.0,
            }))?;
        }
        Commands::Loudness { project, sequence } => {
            let (document, _) = read_project(&project)?;
            let loudness = gauge_engine::analysis::loudness::measure_program(
                &document,
                sequence.as_deref(),
                project_dir(&project),
                &CancellationToken::new(),
            )?;
            print_json(&loudness.to_json())?;
        }
        Commands::Qc { project, sequence } => {
            let (document, _) = read_project(&project)?;
            let qc = gauge_engine::analysis::qc::picture_qc(
                &document,
                sequence.as_deref(),
                project_dir(&project),
                &CancellationToken::new(),
            )?;
            print_json(&qc)?;
        }
    }
    Ok(())
}

fn run_transcription(
    args: &TranscriptionArgs,
    listen: bool,
) -> Result<gauge_engine::TranscriptionResult> {
    if listen && args.start.is_none() {
        bail!("listen requires --start");
    }
    if listen && args.end.is_none() && args.duration.is_none() {
        bail!("listen requires --end or --duration");
    }
    if args.end.is_some() && args.duration.is_some() {
        bail!("use either --end or --duration, not both");
    }
    let metadata = info(&args.src)?;
    let start = args.start.unwrap_or(0.0);
    let end = if let Some(end) = args.end {
        end
    } else if let Some(duration) = args.duration {
        if !duration.is_finite() || duration <= 0.0 {
            bail!("--duration must be finite and positive");
        }
        start + duration
    } else {
        metadata
            .duration
            .context("source duration is unavailable; pass --end or --duration")?
    };
    let range = TimeRange::new(start, end).context("invalid transcription range")?;
    let limit = if listen {
        gauge_engine::MAX_LISTEN_RANGE_SECONDS
    } else {
        gauge_engine::MAX_TRANSCRIPTION_RANGE_SECONDS
    };
    if range.duration() > limit + 1e-9 {
        bail!("selected range exceeds the {limit:.0}s limit");
    }
    if let Some(duration) = metadata.duration
        && (!duration.is_finite() || duration <= 0.0 || range.end > duration + 1e-6)
    {
        bail!("selected range must be inside source duration {duration:.3}s");
    }

    let backend = match args.backend.as_str() {
        "local" | "whisper.cpp" | "whisper_cpp" => TranscriptionBackend::LocalWhisperCpp,
        "provider" => TranscriptionBackend::ExplicitProvider {
            name: "provider".into(),
        },
        other => bail!("unknown transcription backend {other:?}; expected local or provider"),
    };
    let mut options = TranscriptionOptions::new(range);
    options.backend = backend;
    options.model = args.model.clone();
    options.model_version = args.model_version.clone();
    options.backend_version = args.backend_version.clone();
    options.language = args.language.clone();

    let cancellation = CancellationToken::new();
    let mut last_stage: Option<TranscriptionStage> = None;
    let mut last_percent = -1;
    let mut on_progress = |progress: TranscriptionProgress| {
        let percent = (progress.progress * 100.0).round() as i32;
        if last_stage != Some(progress.stage) || percent == 100 || percent >= last_percent + 5 {
            eprintln!("transcription {:?}: {percent}%", progress.stage);
            last_stage = Some(progress.stage);
            last_percent = percent;
        }
    };
    if listen {
        Ok(gauge_engine::listen_cached(
            &args.src,
            &DerivativeCache::new(&args.project_dir),
            &options,
            &cancellation,
            &mut on_progress,
        )?)
    } else {
        Ok(gauge_engine::transcribe_cached(
            &args.src,
            &DerivativeCache::new(&args.project_dir),
            &options,
            &cancellation,
            &mut on_progress,
        )?)
    }
}

/// A `.gauge` document's project, its media paths resolved against it.
/// The directory a `.gauge` document's relative paths resolve against.
fn project_dir(document: &std::path::Path) -> &std::path::Path {
    document
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(std::path::Path::new("."))
}

fn read_project(
    path: &std::path::Path,
) -> Result<(gauge_model::Project, std::sync::Arc<gauge_model::Catalog>)> {
    let (project, catalog, _) =
        gauge_engine::render::still::load_project_document_with_catalog(path)?;
    Ok((project, catalog))
}

/// Draw frames of a project with the compositor and write the last.
fn draw_frame(args: &FrameArgs) -> Result<Value> {
    let pass = gauge_engine::render::still::parse_pass(&args.pass)?;
    let (project, catalog) = read_project(&args.project)?;
    let value = gauge_engine::render::still::render_frame_png_with_catalog(
        &project,
        &catalog,
        &gauge_engine::render::still::FrameOptions {
            sequence: args.sequence.clone(),
            at: args.at.clone(),
            scale: args.scale,
            captions: args.captions,
            frames: args.frames,
            sheet: None,
            pass,
            matte: args.matte.clone(),
            gpu: args.gpu,
            out: args.out.clone(),
            ..Default::default()
        },
    )?;
    Ok(value)
}

fn read_stdin() -> Result<String> {
    let mut buf = String::new();
    io::stdin().read_to_string(&mut buf)?;
    Ok(buf)
}

fn print_json<T: serde::Serialize>(value: &T) -> Result<()> {
    println!("{}", serde_json::to_string(value)?);
    Ok(())
}
