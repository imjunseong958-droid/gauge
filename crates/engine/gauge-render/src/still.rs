//! Frames drawn by the compositor, written as images.

use gauge_compose::ComposeOptions;
pub use gauge_compose::{decode_video_frame_rgb8, Compositor, Frame};
use gauge_media::error::{EngineError, Result};
use gauge_media::process::ffmpeg::resolve_ffmpeg_bin;
use gauge_model::{Catalog, Project, Time};
use std::io::Write;
use std::path::Path;
use std::process::Stdio;
use std::sync::Arc;

/// Render `frame_count` frames of `sequence` in `pass` at `(width, height)` and `fps` to an
/// ultrafast preview MP4 (`out_path`) using a single FFmpeg sidecar (for low-latency live neural
/// previews).
pub fn write_guide_mp4(
    project: &Project,
    sequence: Option<&str>,
    pass: gauge_compose::Pass,
    size: (u32, u32),
    fps: u32,
    frame_count: usize,
    out_path: &Path,
) -> Result<()> {
    write_guide_mp4_with_catalog(
        project,
        Catalog::bundled(),
        sequence,
        pass,
        size,
        fps,
        frame_count,
        out_path,
    )
}

/// [`write_guide_mp4`] using an explicit project-scoped `catalog`.
#[expect(
    clippy::too_many_arguments,
    reason = "matches write_guide_mp4 with an explicit project-scoped catalog"
)]
pub fn write_guide_mp4_with_catalog(
    project: &Project,
    catalog: &Catalog,
    sequence: Option<&str>,
    pass: gauge_compose::Pass,
    size: (u32, u32),
    fps: u32,
    frame_count: usize,
    out_path: &Path,
) -> Result<()> {
    let seq = gauge_model::program::program_sequence(project, sequence)?;
    let count = frame_count.max(1);
    let target_w = size.0.max(16) & !1;
    let target_h = size.1.max(16) & !1;
    let scale = (f64::from(target_w) / f64::from(seq.width.max(1)))
        .max(f64::from(target_h) / f64::from(seq.height.max(1)))
        .min(1.0);
    let comp = Compositor::new(
        project,
        catalog,
        &ComposeOptions {
            sequence: Some(seq.id.to_string()),
            pass,
            captions: false,
            ..ComposeOptions::default()
        },
    )?;
    let first_frame = comp.frame(Time::ZERO, scale);
    let (fw, fh) = (first_frame.width.max(2), first_frame.height.max(2));
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let filter = format!(
        "scale={target_w}:{target_h}:force_original_aspect_ratio=increase,crop={target_w}:{target_h}"
    );
    let video_args = crate::encoder::software_encode_args(
        crate::resolved_software_encoder(crate::encoder::VideoCodec::H264),
        20,
        "ultrafast",
    );
    let mut cmd = gauge_media::process::ffmpeg::hidden_command(resolve_ffmpeg_bin());
    cmd.args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "rawvideo", "-pix_fmt", "rgba", "-s"])
        .arg(format!("{fw}x{fh}"))
        .args(["-r", &fps.max(1).to_string(), "-i", "-", "-vf", &filter])
        .args(&video_args)
        .args(["-pix_fmt", "yuv420p"])
        .arg(out_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    let mut child = gauge_sidecar::Sidecar::start_uncancellable(&mut cmd)?;
    let errors = gauge_media::process::sidecar::drain_stderr(child.stderr.take());
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| EngineError::msg("ffmpeg stdin unavailable for guide preview"))?;
    let dur_secs = seq.duration().seconds().max(0.0);
    let seq_frame = 1.0 / seq.rate.fps().max(1.0);
    let max_at = (dur_secs - seq_frame).max(0.0);
    let step_secs = 1.0 / f64::from(fps.max(1));
    stdin.write_all(&first_frame.rgba)?;
    for idx in 1..count {
        let t_secs = (idx as f64 * step_secs).min(max_at);
        let at = Time::from_seconds(t_secs).unwrap_or(Time::ZERO);
        let fr = comp.frame(at, scale);
        stdin.write_all(&fr.rgba)?;
    }
    drop(stdin);
    let status = child.wait()?;
    let errors = errors.join().unwrap_or_default();
    if !status.success() {
        return Err(EngineError::msg(format!(
            "ffmpeg could not write preview guide {}: {}",
            out_path.display(),
            errors.trim()
        )));
    }
    Ok(())
}

/// Extract a single anchored frame (`@first`, `@last`, `@Nf`, `@Ss`) from `video` to `out_png`.
pub fn extract_anchor_frame(
    video: &Path,
    anchor: gauge_model::making::FrameAnchor,
    out_png: &Path,
) -> Result<()> {
    use gauge_model::making::FrameAnchor;

    let mut cmd = gauge_media::process::ffmpeg::hidden_command(resolve_ffmpeg_bin());
    cmd.args(["-hide_banner", "-loglevel", "error", "-y"]);
    match anchor {
        FrameAnchor::First | FrameAnchor::Frame(0) => {
            cmd.arg("-i").arg(video).args(["-frames:v", "1"]);
        }
        FrameAnchor::Last => {
            cmd.args(["-sseof", "-0.25", "-i"])
                .arg(video)
                .args(["-update", "1", "-frames:v", "1"]);
        }
        FrameAnchor::Frame(n) => {
            cmd.arg("-i").arg(video).args([
                "-vf",
                &format!("select=eq(n\\,{n})"),
                "-fps_mode",
                "vfr",
                "-frames:v",
                "1",
            ]);
        }
        FrameAnchor::Time(t) => {
            cmd.args(["-ss", &format!("{:.6}", t.seconds().max(0.0)), "-i"])
                .arg(video)
                .args(["-frames:v", "1"]);
        }
    }
    cmd.arg(out_png);
    let output = gauge_sidecar::output(&mut cmd)?;
    if !output.status.success() || !out_png.is_file() {
        return Err(EngineError::msg(format!(
            "ffmpeg could not extract frame from {}: {}",
            video.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    Ok(())
}

/// Parse a render pass name (`picture`, `ids`, `depth`, `relative`, `normals`, `motion`, `clay`).
pub fn parse_pass(name: &str) -> Result<gauge_model::Pass> {
    gauge_model::Pass::parse(&name.trim().to_ascii_lowercase()).ok_or_else(|| {
        EngineError::msg(format!(
            "unknown pass `{name}`: expected picture, clay, depth, relative, normals, ids, or motion"
        ))
    })
}

/// Register project-local fonts from `<directory>/.gauge/fonts` and `<directory>/fonts`.
pub fn install_project_fonts(directory: &Path) -> usize {
    gauge_text::fonts::register_project_fonts(directory)
}

/// Inspect static title and caption clips in `project` for characters that no bundled,
/// project-local, or installed font covers (which would otherwise render as tofu boxes).
pub fn missing_glyph_warnings(project: &Project) -> Vec<String> {
    let mut warnings = Vec::new();
    for seq in &project.sequences {
        let mut push_missing = |label: String, kind: &str, text: &str, font: &str, style: &str| {
            if text.is_empty() {
                return;
            }
            let missing = gauge_text::fonts::missing_glyphs(text, font, style);
            if !missing.is_empty() {
                let preview: Vec<String> = missing
                    .iter()
                    .take(8)
                    .map(|c| format!("'{c}' (U+{:04X})", *c as u32))
                    .collect();
                let extra = if missing.len() > 8 {
                    format!(" (+{} more)", missing.len() - 8)
                } else {
                    String::new()
                };
                let font_note = if font.is_empty() {
                    String::new()
                } else {
                    format!(" for font `{font}`")
                };
                warnings.push(format!(
                    "{label} ({kind} in `{}`): missing glyphs {}{extra}{font_note} — no bundled, project, or system font covers them; place a matching .ttf/.otf in `.gauge/fonts/` or `fonts/`",
                    seq.id,
                    preview.join(", ")
                ));
            }
        };
        for track in &seq.tracks {
            for clip in &track.clips {
                let (kind, text, font, style) = match &clip.content {
                    gauge_model::Content::Generator { fx, params, .. } if fx == "title" => {
                        let read_text = |key: &str| -> String {
                            match params.get(key).map(|p| p.value_at(Time::ZERO)) {
                                Some(gauge_model::Value::Text(s) | gauge_model::Value::Enum(s)) => {
                                    s
                                }
                                _ => String::new(),
                            }
                        };
                        (
                            "title",
                            read_text("text"),
                            read_text("font"),
                            read_text("style"),
                        )
                    }
                    gauge_model::Content::Caption { text } => {
                        ("caption", text.clone(), String::new(), String::new())
                    }
                    _ => continue,
                };
                push_missing(format!("clip `{}`", clip.id), kind, &text, &font, &style);
            }
        }
        if let Some(output) = seq.world.as_ref().and_then(|world| world.output.as_deref()) {
            for ov in &output.overlays {
                if !ov.enabled
                    || !matches!(
                        ov.kind,
                        gauge_model::world::OverlayKind::Title
                            | gauge_model::world::OverlayKind::Subtitle
                            | gauge_model::world::OverlayKind::Hud
                    )
                {
                    continue;
                }
                let text = ov.text.as_deref().map(str::trim).unwrap_or("");
                if text.is_empty() {
                    continue;
                }
                let read_field = |key: &str, default: &str| -> String {
                    ov.params
                        .get(key)
                        .and_then(|p| match p.value_at(Time::ZERO) {
                            gauge_model::Value::Text(s) | gauge_model::Value::Enum(s)
                                if !s.trim().is_empty() =>
                            {
                                Some(s)
                            }
                            _ => None,
                        })
                        .or_else(|| ov.style.get(key).filter(|s| !s.trim().is_empty()).cloned())
                        .unwrap_or_else(|| default.to_owned())
                };
                let default_font = if ov.kind == gauge_model::world::OverlayKind::Hud {
                    "monospace"
                } else {
                    ""
                };
                let font = read_field("font", default_font);
                let style = read_field("style", "");
                push_missing(
                    format!("overlay `{}`", ov.id),
                    ov.kind.id(),
                    text,
                    &font,
                    &style,
                );
            }
        }
    }
    warnings
}

/// Parse a `.gauge` document from disk with the built-in catalog, register project fonts,
/// and resolve relative media and effect file paths against the document's absolute folder.
pub fn load_project_document_with_catalog(
    path: &Path,
) -> Result<(Project, Arc<Catalog>, Vec<gauge_model::Diagnostic>)> {
    let abs_path = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let text = std::fs::read_to_string(&abs_path)
        .map_err(|error| EngineError::msg(format!("reading {}: {error}", path.display())))?;
    let folder = abs_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let catalog = Catalog::builtin_arc();
    install_project_fonts(folder);
    let mut document = gauge_lang::parse_document(&text, &catalog).map_err(|errors| {
        let lines: Vec<String> = errors.iter().map(ToString::to_string).collect();
        EngineError::msg(format!("{}: {}", path.display(), lines.join("; ")))
    })?;
    document.project.resolve_paths(&catalog, folder);
    Ok((document.project, catalog, document.warnings))
}

/// [`load_project_document_with_catalog`], discarding the scoped catalog.
pub fn load_project_document(path: &Path) -> Result<(Project, Vec<gauge_model::Diagnostic>)> {
    let (project, _, warnings) = load_project_document_with_catalog(path)?;
    Ok((project, warnings))
}

/// Options for drawing one or more composited frames of a `.gauge` document and saving the last as PNG.
#[derive(Clone, Debug, Default)]
pub struct FrameOptions {
    pub sequence: Option<String>,
    /// Single timestamp (`48f` or `1.5`) or comma-separated list (`18f,70f,112f`) to tile into a contact sheet.
    pub at: String,
    pub scale: f64,
    pub captions: bool,
    pub frames: u32,
    /// When set (`>= 1`), render `N` evenly spaced frames across the sequence into one contact sheet PNG.
    pub sheet: Option<u32>,
    pub pass: gauge_model::Pass,
    pub matte: Vec<String>,
    pub gpu: bool,
    pub out: std::path::PathBuf,
    /// Tier-2 optical residual oracle mode (`Auto`, `Off`, or explicit `.gmdl` capsule path).
    pub glint: gauge_compose::OpticalMode,
    /// Optional GLINT ODE step count override (`1..=4`; `None` uses capsule default).
    pub glint_nfe: Option<u32>,
}

pub fn parse_at_token(token: &str, rate: gauge_model::Rate) -> Result<i64> {
    let trimmed = token.trim();
    if let Some(frames) = trimmed.strip_suffix('f') {
        return frames
            .trim()
            .parse::<i64>()
            .map_err(|_| EngineError::msg(format!("invalid --at frames `{trimmed}`")));
    }
    let secs_str = trimmed.strip_suffix('s').unwrap_or(trimmed).trim();
    let seconds: f64 = secs_str.parse().map_err(|_| {
        EngineError::msg(format!(
            "--at must be seconds (`1.5` or `1.5s`) or `<n>f`, got `{trimmed}`"
        ))
    })?;
    let time = Time::from_seconds(seconds)
        .ok_or_else(|| EngineError::msg(format!("--at `{trimmed}` is out of range")))?;
    Ok(rate.frames_floor(time))
}

/// Pack `tiles` (same dimensions) into a grid contact sheet RGBA frame with a thin dark gutter.
fn tile_contact_sheet(tiles: &[Frame]) -> (Frame, u32, u32) {
    let n = tiles.len().max(1);
    let cols = (n as f64).sqrt().ceil() as u32;
    let rows = (n as u32).div_ceil(cols);
    let tw = tiles[0].width;
    let th = tiles[0].height;
    let pad: u32 = if n > 1 { 4 } else { 0 };
    let out_w = cols * tw + cols.saturating_sub(1) * pad;
    let out_h = rows * th + rows.saturating_sub(1) * pad;
    let mut rgba = vec![0u8; (out_w as usize) * (out_h as usize) * 4];
    for px in rgba.as_chunks_mut::<4>().0 {
        px[0] = 18;
        px[1] = 18;
        px[2] = 22;
        px[3] = 255;
    }
    for (idx, tile) in tiles.iter().enumerate() {
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let ox = (col * (tw + pad)) as usize;
        let oy = (row * (th + pad)) as usize;
        let copy_w = tile.width.min(tw) as usize;
        let copy_h = tile.height.min(th) as usize;
        for y in 0..copy_h {
            let src_off = y * (tile.width as usize) * 4;
            let dst_off = ((oy + y) * (out_w as usize) + ox) * 4;
            let len = copy_w * 4;
            rgba[dst_off..dst_off + len].copy_from_slice(&tile.rgba[src_off..src_off + len]);
        }
    }
    (
        Frame {
            width: out_w,
            height: out_h,
            rgba,
        },
        cols,
        rows,
    )
}

fn frame_accel(options: &FrameOptions, multi_sheet: bool) -> gauge_compose::Accel {
    if options.gpu {
        // Explicit `--gpu` settles GPU initialization synchronously so a single-frame invocation
        // actually draws on the GPU rather than falling back to the CPU during `Accel::Auto`
        // background warmup.
        gauge_compose::Accel::Settled
    } else if options.frames > 1 || multi_sheet {
        gauge_compose::Accel::Auto
    } else {
        gauge_compose::Accel::Never
    }
}

/// Draw `options.frames` frames starting at `options.at` (seconds or `<n>f`), or tile multiple
/// frames into a contact sheet when `--at` is comma-separated or `options.sheet` is set, write
/// the output PNG to `options.out`, and return timing and diagnostic metrics as JSON.
pub fn render_frame_png(project: &Project, options: &FrameOptions) -> Result<serde_json::Value> {
    render_frame_png_with_catalog(project, Catalog::bundled(), options)
}

/// [`render_frame_png`] using an explicit project-scoped `catalog`.
pub fn render_frame_png_with_catalog(
    project: &Project,
    catalog: &Catalog,
    options: &FrameOptions,
) -> Result<serde_json::Value> {
    let hard_edges = options.pass == gauge_model::Pass::Ids || !options.matte.is_empty();
    let tokens: Vec<&str> = options
        .at
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if tokens.is_empty() {
        return Err(EngineError::msg("--at cannot be empty"));
    }
    let multi_sheet = options.sheet.is_some() || tokens.len() > 1;
    let plan = gauge_compose::CompiledWorldsheet::compile_cached(
        project,
        catalog,
        options.sequence.as_deref(),
    )
    .map_err(|error| gauge_compose::ComposeError::Invalid(error.to_string()))?;
    let compositor = Compositor::from_worldsheet(
        &plan,
        &ComposeOptions {
            sequence: options.sequence.clone(),
            captions: options.captions
                && options.pass == gauge_model::Pass::Picture
                && options.matte.is_empty(),
            pass: options.pass,
            matte: options.matte.clone(),
            hard_edges,
            accel: frame_accel(options, multi_sheet),
            glint: options.glint.clone(),
            glint_nfe: options.glint_nfe,
            ..Default::default()
        },
    )?;
    let rate = compositor.rate();
    let ms = |value: f64| (value * 10.0).round() / 10.0;
    const GPU_MIN_PIXELS: u64 = 640 * 360;

    if multi_sheet {
        let sample_frames: Vec<i64> = if tokens.len() > 1 {
            tokens
                .iter()
                .map(|tok| parse_at_token(tok, rate))
                .collect::<Result<Vec<_>>>()?
        } else {
            let count = options.sheet.unwrap_or(1).max(1);
            let seq = gauge_model::program::program_sequence(project, options.sequence.as_deref())?;
            let total_frames = rate.frames_floor(seq.duration()).max(1);
            (0..count)
                .map(|i| {
                    let frac = (f64::from(i) + 0.5) / f64::from(count);
                    ((frac * total_frames as f64).floor() as i64).clamp(0, total_frames - 1)
                })
                .collect()
        };
        let started_all = std::time::Instant::now();
        let mut tiles = Vec::with_capacity(sample_frames.len());
        let mut times = Vec::with_capacity(sample_frames.len());
        let mut any_on_gpu = false;
        for &idx in &sample_frames {
            let at = rate.time_of(idx);
            let on_gpu = compositor.draws_on_gpu(at, options.scale);
            let started = std::time::Instant::now();
            let tile = compositor.frame(at, options.scale);
            times.push(started.elapsed().as_secs_f64() * 1000.0);
            if on_gpu && u64::from(tile.width) * u64::from(tile.height) >= GPU_MIN_PIXELS {
                any_on_gpu = true;
            }
            tiles.push(tile);
        }
        let used_gpu = any_on_gpu;
        let (sheet, cols, rows) = tile_contact_sheet(&tiles);
        if let Some(parent) = options.out.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        write_png(&sheet, &options.out)?;
        let steady = &times[1.min(times.len() - 1)..];
        return Ok(serde_json::json!({
            "out": options.out,
            "pass": options.pass.name(),
            "gpu": used_gpu,
            "sheet_count": sample_frames.len(),
            "frames": sample_frames,
            "cols": cols,
            "rows": rows,
            "width": sheet.width,
            "height": sheet.height,
            "ms": ms(times[0]),
            "steady_ms": ms(steady.iter().sum::<f64>() / steady.len() as f64),
            "total_ms": ms(started_all.elapsed().as_secs_f64() * 1000.0),
            "problems": compositor.problems(),
        }));
    }

    let first = parse_at_token(tokens[0], rate)?;
    let mut times = Vec::new();
    let mut frame = None;
    let mut any_on_gpu = false;
    for index in first..first + i64::from(options.frames.max(1)) {
        let at = rate.time_of(index);
        let on_gpu = compositor.draws_on_gpu(at, options.scale);
        let started = std::time::Instant::now();
        let drawn = compositor.frame(at, options.scale);
        times.push(started.elapsed().as_secs_f64() * 1000.0);
        if on_gpu && u64::from(drawn.width) * u64::from(drawn.height) >= GPU_MIN_PIXELS {
            any_on_gpu = true;
        }
        frame = Some(drawn);
    }
    let frame = frame.expect("the loop draws `options.frames.max(1)` frames, so at least one");
    let used_gpu = any_on_gpu;
    if let Some(parent) = options.out.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    write_png(&frame, &options.out)?;
    let steady = &times[1.min(times.len() - 1)..];
    Ok(serde_json::json!({
        "out": options.out,
        "pass": options.pass.name(),
        "gpu": used_gpu,
        "frame": first + times.len() as i64 - 1,
        "width": frame.width,
        "height": frame.height,
        "ms": ms(times[0]),
        "steady_ms": ms(steady.iter().sum::<f64>() / steady.len() as f64),
        "slowest_ms": ms(steady.iter().copied().fold(0.0, f64::max)),
        "problems": compositor.problems(),
    }))
}

/// Cached 256-entry IEC 61966-2-1 sRGB byte -> linear Rec. 709 lookup table (~15x faster than
/// calling `powf(2.4)` per pixel across high-res EXR frames).
fn srgb_u8_lut() -> &'static [f64; 256] {
    static LUT: std::sync::OnceLock<[f64; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        std::array::from_fn(|i| {
            let s = i as f64 / 255.0;
            if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            }
        })
    })
}

/// Encode `frame`'s `R, G, B, A` pixels in linear scene-referred `gamut` (e.g.
/// [`gauge_color::Gamut::AcesCg`]) as a 32-bit float OpenEXR 2.0 file with `chromaticities`.
pub fn write_exr_frame(frame: &Frame, path: &Path, gamut: gauge_color::Gamut) -> Result<()> {
    let n = (frame.width as usize).saturating_mul(frame.height as usize);
    let lut = srgb_u8_lut();
    let m = gauge_color::spaces::gamut_matrix(gauge_color::Gamut::Bt709, gamut);
    let mut r_ch = Vec::with_capacity(n);
    let mut g_ch = Vec::with_capacity(n);
    let mut b_ch = Vec::with_capacity(n);
    let mut a_ch = Vec::with_capacity(n);
    for px in frame.rgba.as_chunks::<4>().0 {
        let lin = [
            lut[usize::from(px[0])],
            lut[usize::from(px[1])],
            lut[usize::from(px[2])],
        ];
        let dst = gauge_color::spaces::mul_vec(&m, lin);
        r_ch.push(dst[0] as f32);
        g_ch.push(dst[1] as f32);
        b_ch.push(dst[2] as f32);
        a_ch.push(f32::from(px[3]) / 255.0);
    }
    let mut img = gauge_interchange::exr::ExrImage::new(frame.width, frame.height, Some(gamut));
    img.string_attrs
        .insert("software".to_owned(), "Gauge".to_owned());
    img.insert_channel("R", r_ch)
        .map_err(|e| EngineError::msg(e.to_string()))?;
    img.insert_channel("G", g_ch)
        .map_err(|e| EngineError::msg(e.to_string()))?;
    img.insert_channel("B", b_ch)
        .map_err(|e| EngineError::msg(e.to_string()))?;
    img.insert_channel("A", a_ch)
        .map_err(|e| EngineError::msg(e.to_string()))?;
    let bytes = gauge_interchange::exr::write_exr(&img)
        .map_err(|e| EngineError::msg(format!("encoding EXR {}: {e}", path.display())))?;
    std::fs::write(path, bytes)?;
    Ok(())
}

/// Convenience wrapper around [`render_exr_aov`] targeting Academy ACEScg (`AP1` primaries)
/// directly, accepting a Gauge time string (`"0f"`, `"1.5s"`, etc.).
pub fn render_exr_aov_acescg(
    project: &Project,
    sequence: Option<&str>,
    at: &str,
    scale: f64,
    out_path: &Path,
) -> Result<serde_json::Value> {
    let seq = gauge_model::program::program_sequence(project, sequence)?;
    let frame_idx = parse_at_token(at, seq.rate)?;
    let time = seq.rate.time_of(frame_idx);
    render_exr_aov(
        project,
        sequence,
        time,
        scale,
        out_path,
        gauge_color::Gamut::AcesCg,
    )
}

/// Render a multi-channel 32-bit float film AOV OpenEXR plate (`R, G, B, A` in linear `gamut` +
/// `depth.Z` + `normal.X/Y/Z` + `id.R/G/B` + `velocity.X/Y`) at `at` directly in Rust, drawing
/// all five passes concurrently across cores while sharing one compiled worldsheet.
pub fn render_exr_aov(
    project: &Project,
    sequence: Option<&str>,
    at: Time,
    scale: f64,
    out_path: &Path,
    gamut: gauge_color::Gamut,
) -> Result<serde_json::Value> {
    let plan =
        gauge_compose::CompiledWorldsheet::compile_cached(project, Catalog::bundled(), sequence)
            .map_err(|error| gauge_compose::ComposeError::Invalid(error.to_string()))?;
    let make_comp = |pass: gauge_model::Pass| -> Result<Compositor> {
        let opts = ComposeOptions {
            sequence: sequence.map(str::to_owned),
            pass,
            hard_edges: pass == gauge_model::Pass::Ids,
            accel: gauge_compose::Accel::Auto,
            ..ComposeOptions::default()
        };
        Compositor::from_worldsheet(&plan, &opts)
            .map_err(|e| EngineError::msg(format!("compositor ({}): {e}", pass.name())))
    };

    let ((beauty, depth), ((normals, ids_pair), motion)) = rayon::join(
        || {
            rayon::join(
                || make_comp(gauge_model::Pass::Picture).map(|c| c.frame(at, scale)),
                || make_comp(gauge_model::Pass::Depth).map(|c| c.frame(at, scale)),
            )
        },
        || {
            rayon::join(
                || {
                    rayon::join(
                        || make_comp(gauge_model::Pass::Normals).map(|c| c.frame(at, scale)),
                        || {
                            make_comp(gauge_model::Pass::Ids).map(|c| {
                                let f = c.frame(at, scale);
                                (c, f)
                            })
                        },
                    )
                },
                || make_comp(gauge_model::Pass::Motion).map(|c| c.frame(at, scale)),
            )
        },
    );
    let beauty = beauty?;
    let depth = depth?;
    let normals = normals?;
    let (ids_comp, ids_frame) = ids_pair?;
    let motion = motion?;

    let w = beauty.width;
    let h = beauty.height;
    let n = (w as usize).saturating_mul(h as usize);
    let lut = srgb_u8_lut();
    let m = gauge_color::spaces::gamut_matrix(gauge_color::Gamut::Bt709, gamut);

    let mut r_ch = Vec::with_capacity(n);
    let mut g_ch = Vec::with_capacity(n);
    let mut b_ch = Vec::with_capacity(n);
    let mut a_ch = Vec::with_capacity(n);
    for px in beauty.rgba.as_chunks::<4>().0 {
        let lin = [
            lut[usize::from(px[0])],
            lut[usize::from(px[1])],
            lut[usize::from(px[2])],
        ];
        let dst = gauge_color::spaces::mul_vec(&m, lin);
        r_ch.push(dst[0] as f32);
        g_ch.push(dst[1] as f32);
        b_ch.push(dst[2] as f32);
        a_ch.push(f32::from(px[3]) / 255.0);
    }

    let depth_z: Vec<f32> = depth
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .map(|px| f32::from(px[0]) / 255.0)
        .collect();

    let mut nx = Vec::with_capacity(n);
    let mut ny = Vec::with_capacity(n);
    let mut nz = Vec::with_capacity(n);
    for px in normals.rgba.as_chunks::<4>().0 {
        if px[0] == 0 && px[1] == 0 && px[2] == 0 {
            nx.push(0.0);
            ny.push(0.0);
            nz.push(0.0);
        } else {
            nx.push((f32::from(px[0]) / 255.0) * 2.0 - 1.0);
            ny.push((f32::from(px[1]) / 255.0) * 2.0 - 1.0);
            nz.push((f32::from(px[2]) / 255.0) * 2.0 - 1.0);
        }
    }

    let mut id_r = Vec::with_capacity(n);
    let mut id_g = Vec::with_capacity(n);
    let mut id_b = Vec::with_capacity(n);
    for px in ids_frame.rgba.as_chunks::<4>().0 {
        id_r.push(f32::from(px[0]) / 255.0);
        id_g.push(f32::from(px[1]) / 255.0);
        id_b.push(f32::from(px[2]) / 255.0);
    }

    let mut vx = Vec::with_capacity(n);
    let mut vy = Vec::with_capacity(n);
    for px in motion.rgba.as_chunks::<4>().0 {
        if px[2] == 0 {
            vx.push(0.0);
            vy.push(0.0);
        } else {
            vx.push((f32::from(px[0]) / 255.0) * 2.0 - 1.0);
            vy.push((f32::from(px[1]) / 255.0) * 2.0 - 1.0);
        }
    }

    let mut img = gauge_interchange::exr::ExrImage::new(w, h, Some(gamut));
    img.string_attrs
        .insert("software".to_owned(), "Gauge".to_owned());
    for (name, data) in [
        ("R", r_ch),
        ("G", g_ch),
        ("B", b_ch),
        ("A", a_ch),
        ("depth.Z", depth_z),
        ("normal.X", nx),
        ("normal.Y", ny),
        ("normal.Z", nz),
        ("id.R", id_r),
        ("id.G", id_g),
        ("id.B", id_b),
        ("velocity.X", vx),
        ("velocity.Y", vy),
    ] {
        img.insert_channel(name, data)
            .map_err(|e| EngineError::msg(e.to_string()))?;
    }

    let channels: Vec<String> = img.channels.keys().cloned().collect();
    let encoded = gauge_interchange::exr::write_exr(&img)
        .map_err(|e| EngineError::msg(format!("encoding multi-AOV EXR: {e}")))?;
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let byte_len = encoded.len();
    std::fs::write(out_path, encoded)?;

    let id_legend: serde_json::Map<String, serde_json::Value> = ids_comp
        .ids()
        .into_iter()
        .map(|(clip_id, rgb)| (clip_id, serde_json::json!(rgb)))
        .collect();

    Ok(serde_json::json!({
        "out": out_path,
        "width": w,
        "height": h,
        "bytes": byte_len,
        "channels": channels,
        "color_space": img.string_attrs.get("colorSpace"),
        "ids": id_legend,
    }))
}

/// Write `frame` to `path` as a PNG or 32-bit float linear ACEScg OpenEXR (in-process for `.png`
/// and `.exr` paths with zero subprocess overhead, falling back to FFmpeg only for other image
/// formats).
pub fn write_png(frame: &Frame, path: &Path) -> Result<()> {
    let ext = path.extension().and_then(|e| e.to_str());
    if ext.is_some_and(|e| e.eq_ignore_ascii_case("exr")) {
        return write_exr_frame(frame, path, gauge_color::Gamut::AcesCg);
    }
    let is_png = ext.is_none_or(|e| e.eq_ignore_ascii_case("png"));
    if is_png {
        use image::codecs::png::{CompressionType, FilterType, PngEncoder};
        use image::{ExtendedColorType, ImageEncoder};
        let file = std::fs::File::create(path)?;
        let encoder = PngEncoder::new_with_quality(
            std::io::BufWriter::new(file),
            CompressionType::Fast,
            FilterType::Sub,
        );
        encoder
            .write_image(
                &frame.rgba,
                frame.width,
                frame.height,
                ExtendedColorType::Rgba8,
            )
            .map_err(|error| {
                EngineError::msg(format!("could not write PNG {}: {error}", path.display()))
            })?;
        return Ok(());
    }
    #[expect(
        clippy::disallowed_methods,
        reason = "short-lived and waited on: FFmpeg writes non-PNG still formats"
    )]
    let mut child = gauge_media::process::ffmpeg::hidden_command(resolve_ffmpeg_bin())
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "rawvideo", "-pix_fmt", "rgba", "-s"])
        .arg(format!("{}x{}", frame.width, frame.height))
        .args(["-i", "-", "-frames:v", "1", "-update", "1"])
        .arg(path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()?;
    // Read as it writes, so a full stderr cannot stop it taking the frame.
    let errors = gauge_media::process::sidecar::drain_stderr(child.stderr.take());
    child
        .stdin
        .take()
        .expect("stdin is piped")
        .write_all(&frame.rgba)?;
    let status = child.wait()?;
    let errors = errors.join().unwrap_or_default();
    if !status.success() {
        return Err(EngineError::msg(format!(
            "ffmpeg could not write {}: {}",
            path.display(),
            errors.trim()
        )));
    }
    Ok(())
}

/// Write a sequence of same-sized RGBA frames produced by `produce` as scaled JPEGs
/// (`frame-000.jpg`, `frame-001.jpg`, ...) in `out_dir` through a single FFmpeg process.
/// Streams frames one at a time so GPU/compositor drawing of frame `i+1` overlaps JPEG encoding
/// of frame `i` with O(1) peak memory and zero intermediate MP4 encode/decode round-trips.
pub fn write_jpegs_from(
    size: (u32, u32),
    out_dir: &Path,
    max_width: u32,
    produce: impl FnOnce(&mut dyn FnMut(&Frame) -> Result<()>) -> Result<()>,
) -> Result<()> {
    std::fs::create_dir_all(out_dir)?;
    let pattern = out_dir.join("frame-%03d.jpg");
    let scale = format!("scale=w='min(iw,{max_width})':h=-2");
    #[expect(
        clippy::disallowed_methods,
        reason = "short-lived and waited on: one FFmpeg process scales and encodes streamed RGBA frames to JPEGs"
    )]
    let mut child = gauge_media::process::ffmpeg::hidden_command(resolve_ffmpeg_bin())
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "rawvideo", "-pix_fmt", "rgba", "-s"])
        .arg(format!("{}x{}", size.0, size.1))
        .args(["-i", "-", "-vf"])
        .arg(&scale)
        .args(["-q:v", "3", "-start_number", "0", "-f", "image2"])
        .arg(&pattern)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()?;
    let errors = gauge_media::process::sidecar::drain_stderr(child.stderr.take());
    let mut stdin = child.stdin.take().expect("stdin is piped");
    let expected = size.0 as usize * size.1 as usize * 4;
    let produced = {
        let mut emit = |frame: &Frame| -> Result<()> {
            if (frame.width, frame.height) != size || frame.rgba.len() != expected {
                return Err(EngineError::msg(format!(
                    "frame size {}x{} ({} bytes) does not match expected {}x{}",
                    frame.width,
                    frame.height,
                    frame.rgba.len(),
                    size.0,
                    size.1
                )));
            }
            stdin.write_all(&frame.rgba)?;
            Ok(())
        };
        produce(&mut emit)
    };
    drop(stdin);
    let status = child.wait()?;
    let errors = errors.join().unwrap_or_default();
    produced?;
    if !status.success() {
        return Err(EngineError::msg(format!(
            "ffmpeg could not write JPEGs into {}: {}",
            out_dir.display(),
            errors.trim()
        )));
    }
    Ok(())
}

/// What draws the frames of `sequence` (the first when `None`) as a render draws them (captions
/// burned in, hard edges, settled GPU acceleration, shared open decoders and frame cache).
pub fn drawer_settled(project: &Project, sequence: Option<&str>) -> Result<Compositor> {
    drawer_settled_with_catalog(project, Catalog::bundled(), sequence)
}

/// [`drawer_settled`] using an explicit project-scoped `catalog`.
pub fn drawer_settled_with_catalog(
    project: &Project,
    catalog: &Catalog,
    sequence: Option<&str>,
) -> Result<Compositor> {
    let plan = gauge_compose::CompiledWorldsheet::compile_cached(project, catalog, sequence)
        .map_err(|error| gauge_compose::ComposeError::Invalid(error.to_string()))?;
    Ok(Compositor::from_worldsheet(
        &plan,
        &ComposeOptions {
            sequence: sequence.map(str::to_owned),
            captions: true,
            hard_edges: true,
            keep_frames: true,
            frame_folder: gauge_compose::default_frame_folder(),
            accel: gauge_compose::Accel::Settled,
            ..Default::default()
        },
    )?)
}

/// What draws the frames of `sequence` (the first when `None`) as [`draw_frame`] draws one,
/// for a run of them. Frames asked of it in order are decoded once through. Asked of
/// [`draw_frame`] one by one, each is decoded again from its media's last keyframe, so that a
/// run of them costs the more the further it is from one: thirty frames four seconds into a
/// clip with one keyframe took 22 s that way, and 2.6 s where every frame was one.
pub fn drawer(project: &Project, sequence: Option<&str>) -> Result<Compositor> {
    drawer_with_catalog(project, Catalog::bundled(), sequence)
}

/// [`drawer`] using an explicit project-scoped `catalog`.
pub fn drawer_with_catalog(
    project: &Project,
    catalog: &Catalog,
    sequence: Option<&str>,
) -> Result<Compositor> {
    let plan = gauge_compose::CompiledWorldsheet::compile_cached(project, catalog, sequence)
        .map_err(|error| gauge_compose::ComposeError::Invalid(error.to_string()))?;
    Ok(Compositor::from_worldsheet(
        &plan,
        &ComposeOptions {
            sequence: sequence.map(str::to_owned),
            captions: true,
            keep_frames: true,
            frame_folder: gauge_compose::default_frame_folder(),
            ..Default::default()
        },
    )?)
}

/// The picture of `sequence` (the first when `None`) at sequence time `at`
/// as a render draws it, captions burned in, at `scale` of its canvas (1
/// is full size). Generators, titles among them, draw on their own; clips
/// whose media cannot be read draw nothing.
pub fn draw_frame(
    project: &Project,
    sequence: Option<&str>,
    at: Time,
    scale: f64,
) -> Result<Frame> {
    draw_frame_with_catalog(project, Catalog::bundled(), sequence, at, scale)
}

/// [`draw_frame`] using an explicit project-scoped `catalog`.
pub fn draw_frame_with_catalog(
    project: &Project,
    catalog: &Catalog,
    sequence: Option<&str>,
    at: Time,
    scale: f64,
) -> Result<Frame> {
    Ok(drawer_with_catalog(project, catalog, sequence)?.frame(at, scale))
}

/// [`draw_frame`], of an HDR sequence, as the 16-bit signal its master gets rather than what a monitor
/// shows of it. For an SDR sequence, its 16-bit picture.
pub fn draw_signal(
    project: &Project,
    sequence: Option<&str>,
    at: Time,
    scale: f64,
) -> Result<Frame> {
    draw_signal_with_catalog(project, Catalog::bundled(), sequence, at, scale)
}

/// [`draw_signal`] using an explicit project-scoped `catalog`.
pub fn draw_signal_with_catalog(
    project: &Project,
    catalog: &Catalog,
    sequence: Option<&str>,
    at: Time,
    scale: f64,
) -> Result<Frame> {
    Ok(drawer_with_catalog(project, catalog, sequence)?.frame16(at, scale))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_frame(w: u32, h: u32, rgba: [u8; 4]) -> Frame {
        let mut buf = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            buf.extend_from_slice(&rgba);
        }
        Frame {
            width: w,
            height: h,
            rgba: buf,
        }
    }

    #[test]
    fn write_jpegs_from_streams_exact_count_and_rejects_mismatched_size() {
        let dir = tempfile::tempdir().expect("tempdir");
        let frames = [
            solid_frame(64, 36, [240, 20, 20, 255]),
            solid_frame(64, 36, [20, 240, 20, 255]),
            solid_frame(64, 36, [20, 20, 240, 255]),
        ];
        write_jpegs_from((64, 36), dir.path(), 32, |emit| {
            for f in &frames {
                emit(f)?;
            }
            Ok(())
        })
        .expect("streamed JPEGs write");

        for i in 0..3 {
            let p = dir.path().join(format!("frame-{i:03}.jpg"));
            let bytes =
                std::fs::read(&p).unwrap_or_else(|e| panic!("missing {}: {e}", p.display()));
            assert!(
                bytes.len() > 2 && bytes[0] == 0xFF && bytes[1] == 0xD8,
                "{} is not a JPEG",
                p.display()
            );
        }
        assert!(!dir.path().join("frame-003.jpg").exists());

        // Same byte length (36*64*4 == 64*36*4) but transposed dimensions: only our
        // explicit dimension guard catches this before FFmpeg encodes a garbled frame.
        let err = write_jpegs_from((64, 36), dir.path(), 32, |emit| {
            emit(&solid_frame(36, 64, [0, 0, 0, 255]))
        });
        assert!(
            err.is_err(),
            "mismatched frame dimensions must return an error"
        );
    }

    #[test]
    fn frame_accel_selects_settled_for_explicit_gpu_across_all_modes() {
        for gpu in [false, true] {
            for frames in [1u32, 4] {
                for multi_sheet in [false, true] {
                    let opts = FrameOptions {
                        sequence: None,
                        at: "0f".to_owned(),
                        scale: 1.0,
                        captions: false,
                        frames,
                        sheet: multi_sheet.then_some(4),
                        pass: gauge_model::Pass::Picture,
                        matte: Vec::new(),
                        gpu,
                        out: std::path::PathBuf::from("out.png"),
                        ..Default::default()
                    };
                    let expected = if gpu {
                        gauge_compose::Accel::Settled
                    } else if frames > 1 || multi_sheet {
                        gauge_compose::Accel::Auto
                    } else {
                        gauge_compose::Accel::Never
                    };
                    assert_eq!(
                        frame_accel(&opts, multi_sheet),
                        expected,
                        "gpu={gpu} frames={frames} multi_sheet={multi_sheet}"
                    );
                }
            }
        }
    }

    #[test]
    fn render_frame_png_explicit_gpu_settles_first_frame_on_gpu() {
        let doc = concat!(
            "gauge 1\n",
            "project name=\"frame_gpu\"\n",
            "sequence s1 rate=24 size=640x360 audio=48000\n",
            "  track V1 video\n",
            "    clip c1 gen=solid@1 at=0f dur=24f\n",
            "      set color=#336699\n",
        );
        let project = gauge_lang::parse_document(doc, Catalog::builtin())
            .expect("valid doc")
            .project;
        let dir = tempfile::tempdir().expect("tempdir");

        let cpu_report = render_frame_png(
            &project,
            &FrameOptions {
                sequence: None,
                at: "0f".to_owned(),
                scale: 1.0,
                captions: false,
                frames: 1,
                sheet: None,
                pass: gauge_model::Pass::Picture,
                matte: Vec::new(),
                gpu: false,
                out: dir.path().join("cpu.png"),
                ..Default::default()
            },
        )
        .expect("cpu frame");
        assert_eq!(cpu_report["gpu"], false);

        let gpu_report = render_frame_png(
            &project,
            &FrameOptions {
                sequence: None,
                at: "0f".to_owned(),
                scale: 1.0,
                captions: false,
                frames: 1,
                sheet: None,
                pass: gauge_model::Pass::Picture,
                matte: Vec::new(),
                gpu: true,
                out: dir.path().join("gpu.png"),
                ..Default::default()
            },
        )
        .expect("gpu frame");
        let settled = drawer_settled(&project, None).expect("settled");
        let has_gpu = settled.draws_on_gpu(settled.rate().time_of(0), 1.0);
        assert_eq!(
            gpu_report["gpu"], has_gpu,
            "explicit --gpu single frame must run on GPU when a GPU is available"
        );
    }

    #[test]
    fn render_exr_aov_and_exr_still_produce_acescg_multichannel_exr() {
        let dir = tempfile::tempdir().expect("tempdir");
        let usda_path = dir.path().join("hero.usda");
        let geo = gauge_geom::sop::seed_sphere(0.8, 2).expect("sphere");
        let mut stage = gauge_interchange::usd::UsdStage::new("World");
        stage.children.push(gauge_interchange::usd::UsdPrim::Mesh(
            gauge_interchange::usd::UsdMesh::from_geo("Orb", geo),
        ));
        std::fs::write(&usda_path, gauge_interchange::usd::write_usda(&stage)).expect("write usda");

        let source = format!(
            "gauge 1\n\
             project name=\"film_aov\"\n\
             sequence s1 rate=24 size=160x90 audio=48000\n  \
               track V1 video\n    \
                 clip hero gen=mesh@1 at=0f dur=24f\n      \
                   set file=\"{}\" height=0.8 color=#e06040 z=1.8\n",
            usda_path.display().to_string().replace('\\', "/")
        );
        let project = gauge_lang::parse_document(&source, Catalog::builtin())
            .expect("parse")
            .project;

        // 1. Multi-channel 13-AOV ACEScg EXR plate.
        let aov_path = dir.path().join("plate.exr");
        let report = render_exr_aov(
            &project,
            None,
            Time::ZERO,
            1.0,
            &aov_path,
            gauge_color::Gamut::AcesCg,
        )
        .expect("render_exr_aov");
        assert_eq!(report["color_space"], "ACEScg");
        assert_eq!(report["channels"].as_array().unwrap().len(), 13);

        let decoded = gauge_interchange::exr::read_exr(&std::fs::read(&aov_path).unwrap()).unwrap();
        assert_eq!(decoded.width, 160);
        assert_eq!(decoded.height, 90);
        assert_eq!(
            decoded.chromaticities,
            Some(gauge_interchange::exr::ExrChromaticities::from_gamut(
                gauge_color::Gamut::AcesCg
            ))
        );
        assert!(decoded.channels["depth.Z"].iter().any(|&d| d > 0.05));
        assert!(decoded.channels["normal.Z"]
            .iter()
            .any(|&nz| nz.abs() > 0.1));
        assert!(decoded.channels["R"].iter().any(|&r| r > 0.05));

        // 2. Standard `render_frame_png` with `.exr` extension writes native ACEScg EXR in-process.
        let still_exr = dir.path().join("still.exr");
        render_frame_png(
            &project,
            &FrameOptions {
                sequence: None,
                at: "0f".to_owned(),
                scale: 1.0,
                captions: false,
                frames: 1,
                sheet: None,
                pass: gauge_model::Pass::Picture,
                matte: Vec::new(),
                gpu: false,
                out: still_exr.clone(),
                ..Default::default()
            },
        )
        .expect("still exr");
        let still_decoded =
            gauge_interchange::exr::read_exr(&std::fs::read(&still_exr).unwrap()).unwrap();
        assert_eq!(still_decoded.channels.len(), 4);
        assert_eq!(
            still_decoded
                .string_attrs
                .get("colorSpace")
                .map(String::as_str),
            Some("ACEScg")
        );
    }

    #[test]
    fn missing_glyph_warnings_checks_output_overlays() {
        use gauge_model::time::FLICKS_PER_SECOND;
        use gauge_model::world::{OutputGraph, OutputOverlay, OverlayKind, OverlayStage, World};

        let mut world = World::metric_y_up();
        world.output = Some(Box::new(OutputGraph {
            overlays: vec![
                OutputOverlay {
                    id: "bad_title".into(),
                    kind: OverlayKind::Title,
                    stage: OverlayStage::PostGrade,
                    start_flicks: 0,
                    duration_flicks: FLICKS_PER_SECOND,
                    // Plane 16 Unicode noncharacter guaranteed uncovered even when GNU Unifont is installed.
                    text: Some("\u{10FFFE}".into()),
                    ..OutputOverlay::default()
                },
                OutputOverlay {
                    id: "disabled_sub".into(),
                    kind: OverlayKind::Subtitle,
                    stage: OverlayStage::BurnIn,
                    start_flicks: 0,
                    duration_flicks: FLICKS_PER_SECOND,
                    text: Some("\u{10FFFF}".into()),
                    enabled: false,
                    ..OutputOverlay::default()
                },
            ],
            ..OutputGraph::default()
        }));
        let seq = gauge_model::Sequence {
            id: gauge_model::Id::new("main").unwrap(),
            name: "Main".into(),
            rate: gauge_model::Rate::FPS_24,
            drop_frame: false,
            width: 160,
            height: 90,
            sample_rate: 48_000,
            color: gauge_model::ColorSpace::Rec709,
            start: Time::ZERO,
            metres: None,
            tracks: Vec::new(),
            markers: Vec::new(),
            world: Some(world),
            warp: None,
        };
        let mut project = Project::new("OverlayGlyphs");
        project.sequences.push(seq);

        let warnings = missing_glyph_warnings(&project);
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("overlay `bad_title` (title in `main`)"));
        assert!(warnings[0].contains("U+10FFFE"));
    }
}
