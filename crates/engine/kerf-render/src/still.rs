//! Frames drawn by the compositor, written as images.

use kerf_compose::ComposeOptions;
pub use kerf_compose::{decode_video_frame_rgb8, Compositor, Frame};
use kerf_media::error::{EngineError, Result};
use kerf_media::process::ffmpeg::resolve_ffmpeg_bin;
use kerf_model::{Catalog, Project, Time};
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
    pass: kerf_compose::Pass,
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
    pass: kerf_compose::Pass,
    size: (u32, u32),
    fps: u32,
    frame_count: usize,
    out_path: &Path,
) -> Result<()> {
    let seq = kerf_model::program::program_sequence(project, sequence)?;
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
    let mut cmd = kerf_media::process::ffmpeg::hidden_command(resolve_ffmpeg_bin());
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
    let mut child = kerf_sidecar::Sidecar::start_uncancellable(&mut cmd)?;
    let errors = kerf_media::process::sidecar::drain_stderr(child.stderr.take());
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
    anchor: kerf_model::making::FrameAnchor,
    out_png: &Path,
) -> Result<()> {
    use kerf_model::making::FrameAnchor;

    let mut cmd = kerf_media::process::ffmpeg::hidden_command(resolve_ffmpeg_bin());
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
    let output = kerf_sidecar::output(&mut cmd)?;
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
pub fn parse_pass(name: &str) -> Result<kerf_model::Pass> {
    kerf_model::Pass::parse(&name.trim().to_ascii_lowercase()).ok_or_else(|| {
        EngineError::msg(format!(
            "unknown pass `{name}`: expected picture, clay, depth, relative, normals, ids, or motion"
        ))
    })
}

/// Register project-local fonts from `<directory>/.kerf/fonts` and `<directory>/fonts`.
pub fn install_project_fonts(directory: &Path) -> usize {
    kerf_text::fonts::register_project_fonts(directory)
}

/// Inspect static title and caption clips in `project` for characters that no bundled,
/// project-local, or installed font covers (which would otherwise render as tofu boxes).
pub fn missing_glyph_warnings(project: &Project) -> Vec<String> {
    let mut warnings = Vec::new();
    for seq in &project.sequences {
        for track in &seq.tracks {
            for clip in &track.clips {
                let (kind, text, font, style) = match &clip.content {
                    kerf_model::Content::Generator { fx, params, .. } if fx == "title" => {
                        let read_text = |key: &str| -> String {
                            match params.get(key).map(|p| p.value_at(Time::ZERO)) {
                                Some(kerf_model::Value::Text(s) | kerf_model::Value::Enum(s)) => s,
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
                    kerf_model::Content::Caption { text } => {
                        ("caption", text.clone(), String::new(), String::new())
                    }
                    _ => continue,
                };
                if text.is_empty() {
                    continue;
                }
                let missing = kerf_text::fonts::missing_glyphs(&text, &font, &style);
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
                        "clip `{}` ({kind} in `{}`): missing glyphs {}{extra}{font_note} — no bundled, project, or system font covers them; place a matching .ttf/.otf in `.kerf/fonts/` or `fonts/`",
                        clip.id,
                        seq.id,
                        preview.join(", ")
                    ));
                }
            }
        }
    }
    warnings
}

/// Parse a `.kerf` document from disk with the built-in catalog, register project fonts,
/// and resolve relative media and effect file paths against the document's absolute folder.
pub fn load_project_document_with_catalog(
    path: &Path,
) -> Result<(Project, Arc<Catalog>, Vec<kerf_model::Diagnostic>)> {
    let abs_path = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let text = std::fs::read_to_string(&abs_path)
        .map_err(|error| EngineError::msg(format!("reading {}: {error}", path.display())))?;
    let folder = abs_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let catalog = Catalog::builtin_arc();
    install_project_fonts(folder);
    let mut document = kerf_lang::parse_document(&text, &catalog).map_err(|errors| {
        let lines: Vec<String> = errors.iter().map(ToString::to_string).collect();
        EngineError::msg(format!("{}: {}", path.display(), lines.join("; ")))
    })?;
    document.project.resolve_paths(&catalog, folder);
    Ok((document.project, catalog, document.warnings))
}

/// [`load_project_document_with_catalog`], discarding the scoped catalog.
pub fn load_project_document(path: &Path) -> Result<(Project, Vec<kerf_model::Diagnostic>)> {
    let (project, _, warnings) = load_project_document_with_catalog(path)?;
    Ok((project, warnings))
}

/// Options for drawing one or more composited frames of a `.kerf` document and saving the last as PNG.
#[derive(Clone, Debug)]
pub struct FrameOptions {
    pub sequence: Option<String>,
    /// Single timestamp (`48f` or `1.5`) or comma-separated list (`18f,70f,112f`) to tile into a contact sheet.
    pub at: String,
    pub scale: f64,
    pub captions: bool,
    pub frames: u32,
    /// When set (`>= 1`), render `N` evenly spaced frames across the sequence into one contact sheet PNG.
    pub sheet: Option<u32>,
    pub pass: kerf_model::Pass,
    pub matte: Vec<String>,
    pub gpu: bool,
    pub out: std::path::PathBuf,
}

pub fn parse_at_token(token: &str, rate: kerf_model::Rate) -> Result<i64> {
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

fn frame_accel(options: &FrameOptions, multi_sheet: bool) -> kerf_compose::Accel {
    if options.gpu {
        // Explicit `--gpu` settles GPU initialization synchronously so a single-frame invocation
        // actually draws on the GPU rather than falling back to the CPU during `Accel::Auto`
        // background warmup.
        kerf_compose::Accel::Settled
    } else if options.frames > 1 || multi_sheet {
        kerf_compose::Accel::Auto
    } else {
        kerf_compose::Accel::Never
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
    let hard_edges = options.pass == kerf_model::Pass::Ids || !options.matte.is_empty();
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
    let plan = kerf_compose::CompiledWorldsheet::compile_cached(
        project,
        catalog,
        options.sequence.as_deref(),
    )
    .map_err(|error| kerf_compose::ComposeError::Invalid(error.to_string()))?;
    let compositor = Compositor::from_worldsheet(
        &plan,
        &ComposeOptions {
            sequence: options.sequence.clone(),
            captions: options.captions
                && options.pass == kerf_model::Pass::Picture
                && options.matte.is_empty(),
            pass: options.pass,
            matte: options.matte.clone(),
            hard_edges,
            accel: frame_accel(options, multi_sheet),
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
            let seq = kerf_model::program::program_sequence(project, options.sequence.as_deref())?;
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
/// [`kerf_color::Gamut::AcesCg`]) as a 32-bit float OpenEXR 2.0 file with `chromaticities`.
pub fn write_exr_frame(frame: &Frame, path: &Path, gamut: kerf_color::Gamut) -> Result<()> {
    let n = (frame.width as usize).saturating_mul(frame.height as usize);
    let lut = srgb_u8_lut();
    let m = kerf_color::spaces::gamut_matrix(kerf_color::Gamut::Bt709, gamut);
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
        let dst = kerf_color::spaces::mul_vec(&m, lin);
        r_ch.push(dst[0] as f32);
        g_ch.push(dst[1] as f32);
        b_ch.push(dst[2] as f32);
        a_ch.push(f32::from(px[3]) / 255.0);
    }
    let mut img = kerf_interchange::exr::ExrImage::new(frame.width, frame.height, Some(gamut));
    img.string_attrs
        .insert("software".to_owned(), "Kerf".to_owned());
    img.insert_channel("R", r_ch)
        .map_err(|e| EngineError::msg(e.to_string()))?;
    img.insert_channel("G", g_ch)
        .map_err(|e| EngineError::msg(e.to_string()))?;
    img.insert_channel("B", b_ch)
        .map_err(|e| EngineError::msg(e.to_string()))?;
    img.insert_channel("A", a_ch)
        .map_err(|e| EngineError::msg(e.to_string()))?;
    let bytes = kerf_interchange::exr::write_exr(&img)
        .map_err(|e| EngineError::msg(format!("encoding EXR {}: {e}", path.display())))?;
    std::fs::write(path, bytes)?;
    Ok(())
}

/// Convenience wrapper around [`render_exr_aov`] targeting Academy ACEScg (`AP1` primaries)
/// directly, accepting a Kerf time string (`"0f"`, `"1.5s"`, etc.).
pub fn render_exr_aov_acescg(
    project: &Project,
    sequence: Option<&str>,
    at: &str,
    scale: f64,
    out_path: &Path,
) -> Result<serde_json::Value> {
    let seq = kerf_model::program::program_sequence(project, sequence)?;
    let frame_idx = parse_at_token(at, seq.rate)?;
    let time = seq.rate.time_of(frame_idx);
    render_exr_aov(
        project,
        sequence,
        time,
        scale,
        out_path,
        kerf_color::Gamut::AcesCg,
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
    gamut: kerf_color::Gamut,
) -> Result<serde_json::Value> {
    let plan =
        kerf_compose::CompiledWorldsheet::compile_cached(project, Catalog::bundled(), sequence)
            .map_err(|error| kerf_compose::ComposeError::Invalid(error.to_string()))?;
    let make_comp = |pass: kerf_model::Pass| -> Result<Compositor> {
        let opts = ComposeOptions {
            sequence: sequence.map(str::to_owned),
            pass,
            hard_edges: pass == kerf_model::Pass::Ids,
            accel: kerf_compose::Accel::Auto,
            ..ComposeOptions::default()
        };
        Compositor::from_worldsheet(&plan, &opts)
            .map_err(|e| EngineError::msg(format!("compositor ({}): {e}", pass.name())))
    };

    let ((beauty, depth), ((normals, ids_pair), motion)) = rayon::join(
        || {
            rayon::join(
                || make_comp(kerf_model::Pass::Picture).map(|c| c.frame(at, scale)),
                || make_comp(kerf_model::Pass::Depth).map(|c| c.frame(at, scale)),
            )
        },
        || {
            rayon::join(
                || {
                    rayon::join(
                        || make_comp(kerf_model::Pass::Normals).map(|c| c.frame(at, scale)),
                        || {
                            make_comp(kerf_model::Pass::Ids).map(|c| {
                                let f = c.frame(at, scale);
                                (c, f)
                            })
                        },
                    )
                },
                || make_comp(kerf_model::Pass::Motion).map(|c| c.frame(at, scale)),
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
    let m = kerf_color::spaces::gamut_matrix(kerf_color::Gamut::Bt709, gamut);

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
        let dst = kerf_color::spaces::mul_vec(&m, lin);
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

    let mut img = kerf_interchange::exr::ExrImage::new(w, h, Some(gamut));
    img.string_attrs
        .insert("software".to_owned(), "Kerf".to_owned());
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
    let encoded = kerf_interchange::exr::write_exr(&img)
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
        return write_exr_frame(frame, path, kerf_color::Gamut::AcesCg);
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
    let mut child = kerf_media::process::ffmpeg::hidden_command(resolve_ffmpeg_bin())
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
    let errors = kerf_media::process::sidecar::drain_stderr(child.stderr.take());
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
    let mut child = kerf_media::process::ffmpeg::hidden_command(resolve_ffmpeg_bin())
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
    let errors = kerf_media::process::sidecar::drain_stderr(child.stderr.take());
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
    let plan = kerf_compose::CompiledWorldsheet::compile_cached(project, catalog, sequence)
        .map_err(|error| kerf_compose::ComposeError::Invalid(error.to_string()))?;
    Ok(Compositor::from_worldsheet(
        &plan,
        &ComposeOptions {
            sequence: sequence.map(str::to_owned),
            captions: true,
            hard_edges: true,
            keep_frames: true,
            frame_folder: kerf_compose::default_frame_folder(),
            accel: kerf_compose::Accel::Settled,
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
    let plan = kerf_compose::CompiledWorldsheet::compile_cached(project, catalog, sequence)
        .map_err(|error| kerf_compose::ComposeError::Invalid(error.to_string()))?;
    Ok(Compositor::from_worldsheet(
        &plan,
        &ComposeOptions {
            sequence: sequence.map(str::to_owned),
            captions: true,
            keep_frames: true,
            frame_folder: kerf_compose::default_frame_folder(),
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

/// Magic header for lossless Kerf Pass Bundle v1 (`.kpb`) files carrying aligned multi-pass 3D
/// G-buffers (RGB8 `clay`/`normals`/`ids`/`motion` + full 16-bit little-endian `depth`) in one
/// zero-FFmpeg binary payload.
pub const KPB_MAGIC: &[u8; 4] = b"KPB1";

/// One pass inside a decoded [`KpbBundle`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KpbPass {
    pub name: String,
    pub channels: u8,
    pub bytes_per_channel: u8,
    /// Contiguous row-major frame buffer: `frames * height * width * channels * bytes_per_channel`.
    pub data: Vec<u8>,
}

/// Decoded lossless multi-pass Kerf Pass Bundle (`.kpb`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KpbBundle {
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps: u32,
    pub passes: Vec<KpbPass>,
}

/// Summary returned by [`write_multipass_bundle`].
#[derive(Clone, Debug)]
pub struct KpbReport {
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps: u32,
    pub passes: Vec<String>,
    pub bytes: u64,
    pub elapsed_ms: u64,
    pub clean_plate_ghost_reduction: Option<f64>,
    pub clean_plate_inpainted_fraction: Option<f64>,
}

/// Caller-supplied additional pass (such as `"projected"` RGB8 or `"trust"` L8 from
/// `kerf-world::projection`) packed alongside compositor-rendered passes into a lossless `KPB1`
/// bundle.
#[derive(Clone, Copy, Debug)]
pub struct KpbExtraPass<'a> {
    pub name: &'a str,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    /// Source channel count: `1` (greyscale `L8`), `3` (`RGB8`), or `4` (`RGBA8`, alpha dropped to
    /// `RGB8` on pack).
    pub channels: u8,
    /// Contiguous row-major frame data (`frames * height * width * channels` bytes).
    pub data: &'a [u8],
    /// Use nearest-neighbor sampling when resizing (`true` for discrete masks, `false` for
    /// continuous radiance/trust fields).
    pub nearest: bool,
}

/// Specification for single-batch multi-pass G-buffer rendering to a lossless `.kpb` bundle.
pub struct MultipassBundleSpec<'a> {
    pub sequence: Option<&'a str>,
    pub passes: &'a [(&'a str, kerf_compose::Pass)],
    pub size: (u32, u32),
    pub fps: u32,
    pub frame_count: usize,
    /// When `Some(at)`, renders a 1-frame still bundle at `at`; otherwise renders `frame_count`
    /// frames starting at `Time::ZERO` spaced by `1 / fps`.
    pub still_at: Option<Time>,
    /// When `true` and the sequence contains 2D/media footage alongside 3D `gen=mesh` clips,
    /// also packs a `"bg"` pass rendered with `gen=mesh` clips stripped so `wan-vace` can run
    /// RG-decoupled 3D-masked background-preserving editing directly from one `.kpb` bundle.
    pub include_clean_bg: bool,
    /// When `true` and `frame_count >= 3`, runs zero-model $\mathrm{PGL}(3)$ clean-plate
    /// reconstruction + anisotropic harmonic PDE fill on the background frames (guided by the
    /// rendered `ids` pass if present), packing the ghost-free clean plate as `"bg"` and the
    /// per-frame original-subject erasure mask (`0`/`255`) as `"mask"`.
    pub clean_plate: bool,
    /// Optional caller-supplied extra passes (e.g. `"projected"` RGB8 and `"trust"` L8) resampled
    /// via aspect-preserving cover-crop and appended to the `KPB1` bundle.
    pub extra_passes: &'a [KpbExtraPass<'a>],
}

fn resample_cover_u8_planes(
    src: &[u8],
    (sw, sh, src_ch): (usize, usize, usize),
    (dw, dh, dst_ch): (usize, usize, usize),
    nearest: bool,
    out: &mut Vec<u8>,
) {
    use rayon::prelude::*;

    let dst_len = dw * dh * dst_ch;
    let base_off = out.len();
    out.resize(base_off + dst_len, 0);
    let dst = &mut out[base_off..base_off + dst_len];

    if sw == dw && sh == dh && src.len() >= sw * sh * src_ch {
        if src_ch == dst_ch {
            dst.copy_from_slice(&src[..dst_len]);
            return;
        }
        dst.par_chunks_mut(dw * dst_ch)
            .enumerate()
            .for_each(|(y, row)| {
                let srow = &src[y * sw * src_ch..(y + 1) * sw * src_ch];
                for x in 0..dw {
                    let s = x * src_ch;
                    let d = x * dst_ch;
                    for c in 0..dst_ch {
                        row[d + c] = srow[s + c.min(src_ch - 1)];
                    }
                }
            });
        return;
    }

    let scale = (dw as f64 / sw.max(1) as f64).max(dh as f64 / sh.max(1) as f64);
    let scaled_w = sw as f64 * scale;
    let scaled_h = sh as f64 * scale;
    let ox = (scaled_w - dw as f64) * 0.5;
    let oy = (scaled_h - dh as f64) * 0.5;
    let inv = 1.0 / scale.max(1e-9);
    let max_x = sw.saturating_sub(1);
    let max_y = sh.saturating_sub(1);

    dst.par_chunks_mut(dw * dst_ch)
        .enumerate()
        .for_each(|(dy, row)| {
            let sy = ((dy as f64 + 0.5 + oy) * inv - 0.5).clamp(0.0, max_y as f64);
            if nearest {
                let iy = sy.round() as usize;
                for dx in 0..dw {
                    let sx = ((dx as f64 + 0.5 + ox) * inv - 0.5).clamp(0.0, max_x as f64);
                    let ix = sx.round() as usize;
                    let base = (iy * sw + ix) * src_ch;
                    let d = dx * dst_ch;
                    if base + src_ch <= src.len() {
                        for c in 0..dst_ch {
                            row[d + c] = src[base + c.min(src_ch - 1)];
                        }
                    }
                }
            } else {
                let y0 = (sy.floor() as usize).min(max_y);
                let y1 = (y0 + 1).min(max_y);
                let fy = sy - y0 as f64;
                for dx in 0..dw {
                    let sx = ((dx as f64 + 0.5 + ox) * inv - 0.5).clamp(0.0, max_x as f64);
                    let x0 = (sx.floor() as usize).min(max_x);
                    let x1 = (x0 + 1).min(max_x);
                    let fx = sx - x0 as f64;
                    let w00 = (1.0 - fx) * (1.0 - fy);
                    let w10 = fx * (1.0 - fy);
                    let w01 = (1.0 - fx) * fy;
                    let w11 = fx * fy;
                    let i00 = (y0 * sw + x0) * src_ch;
                    let i10 = (y0 * sw + x1) * src_ch;
                    let i01 = (y1 * sw + x0) * src_ch;
                    let i11 = (y1 * sw + x1) * src_ch;
                    let d = dx * dst_ch;
                    for c in 0..dst_ch {
                        let sc = c.min(src_ch - 1);
                        let v = w00 * f64::from(src[i00 + sc])
                            + w10 * f64::from(src[i10 + sc])
                            + w01 * f64::from(src[i01 + sc])
                            + w11 * f64::from(src[i11 + sc]);
                        row[d + c] = v.round().clamp(0.0, 255.0) as u8;
                    }
                }
            }
        });
}

fn resample_cover_rgb8(
    rgba: &[u8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    nearest: bool,
    out: &mut Vec<u8>,
) {
    use rayon::prelude::*;

    let dst_len = dw * dh * 3;
    let base_off = out.len();
    out.resize(base_off + dst_len, 0);
    let dst = &mut out[base_off..base_off + dst_len];

    // Exact-size fast path: drop alpha directly with zero resampling math.
    if sw == dw && sh == dh && rgba.len() >= sw * sh * 4 {
        dst.par_chunks_mut(dw * 3).enumerate().for_each(|(y, row)| {
            let src_row = &rgba[y * sw * 4..(y + 1) * sw * 4];
            for (d_px, s_px) in row
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(src_row.as_chunks::<4>().0.iter())
            {
                d_px[0] = s_px[0];
                d_px[1] = s_px[1];
                d_px[2] = s_px[2];
            }
        });
        return;
    }

    let scale = (dw as f64 / sw.max(1) as f64).max(dh as f64 / sh.max(1) as f64);
    let scaled_w = sw as f64 * scale;
    let scaled_h = sh as f64 * scale;
    let ox = (scaled_w - dw as f64) * 0.5;
    let oy = (scaled_h - dh as f64) * 0.5;
    let inv = 1.0 / scale.max(1e-9);
    let max_x = sw.saturating_sub(1);
    let max_y = sh.saturating_sub(1);

    dst.par_chunks_mut(dw * 3)
        .enumerate()
        .for_each(|(dy, row)| {
            let sy = ((dy as f64 + 0.5 + oy) * inv - 0.5).clamp(0.0, max_y as f64);
            if nearest {
                let iy = sy.round() as usize;
                for (dx, px) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    let sx = ((dx as f64 + 0.5 + ox) * inv - 0.5).clamp(0.0, max_x as f64);
                    let ix = sx.round() as usize;
                    let base = (iy * sw + ix) * 4;
                    if base + 2 < rgba.len() {
                        px[0] = rgba[base];
                        px[1] = rgba[base + 1];
                        px[2] = rgba[base + 2];
                    }
                }
            } else {
                let y0 = (sy.floor() as usize).min(max_y);
                let y1 = (y0 + 1).min(max_y);
                let fy = sy - y0 as f64;
                for (dx, px) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    let sx = ((dx as f64 + 0.5 + ox) * inv - 0.5).clamp(0.0, max_x as f64);
                    let x0 = (sx.floor() as usize).min(max_x);
                    let x1 = (x0 + 1).min(max_x);
                    let fx = sx - x0 as f64;
                    let w00 = (1.0 - fx) * (1.0 - fy);
                    let w10 = fx * (1.0 - fy);
                    let w01 = (1.0 - fx) * fy;
                    let w11 = fx * fy;
                    let i00 = (y0 * sw + x0) * 4;
                    let i10 = (y0 * sw + x1) * 4;
                    let i01 = (y1 * sw + x0) * 4;
                    let i11 = (y1 * sw + x1) * 4;
                    for c in 0..3 {
                        let v = w00 * f64::from(rgba[i00 + c])
                            + w10 * f64::from(rgba[i10 + c])
                            + w01 * f64::from(rgba[i01 + c])
                            + w11 * f64::from(rgba[i11 + c]);
                        px[c] = v.round().clamp(0.0, 255.0) as u8;
                    }
                }
            }
        });
}

fn resample_cover_grey16(
    grey16_le: &[u8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    out: &mut Vec<u8>,
) {
    use rayon::prelude::*;

    let dst_len = dw * dh * 2;
    let base_off = out.len();
    out.resize(base_off + dst_len, 0);
    let dst = &mut out[base_off..base_off + dst_len];

    // Exact-size fast path: direct memcpy of 16-bit LE depth frame.
    if sw == dw && sh == dh && grey16_le.len() >= dst_len {
        dst.copy_from_slice(&grey16_le[..dst_len]);
        return;
    }

    let scale = (dw as f64 / sw.max(1) as f64).max(dh as f64 / sh.max(1) as f64);
    let scaled_w = sw as f64 * scale;
    let scaled_h = sh as f64 * scale;
    let ox = (scaled_w - dw as f64) * 0.5;
    let oy = (scaled_h - dh as f64) * 0.5;
    let inv = 1.0 / scale.max(1e-9);
    let max_x = sw.saturating_sub(1);
    let max_y = sh.saturating_sub(1);
    let sample = |x: usize, y: usize| -> f64 {
        let idx = (y * sw + x) * 2;
        if idx + 1 < grey16_le.len() {
            f64::from(u16::from_le_bytes([grey16_le[idx], grey16_le[idx + 1]]))
        } else {
            0.0
        }
    };
    dst.par_chunks_mut(dw * 2)
        .enumerate()
        .for_each(|(dy, row)| {
            let sy = ((dy as f64 + 0.5 + oy) * inv - 0.5).clamp(0.0, max_y as f64);
            let y0 = (sy.floor() as usize).min(max_y);
            let y1 = (y0 + 1).min(max_y);
            let fy = sy - y0 as f64;
            for (dx, slot) in row.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let sx = ((dx as f64 + 0.5 + ox) * inv - 0.5).clamp(0.0, max_x as f64);
                let x0 = (sx.floor() as usize).min(max_x);
                let x1 = (x0 + 1).min(max_x);
                let fx = sx - x0 as f64;
                let v = (1.0 - fx) * (1.0 - fy) * sample(x0, y0)
                    + fx * (1.0 - fy) * sample(x1, y0)
                    + (1.0 - fx) * fy * sample(x0, y1)
                    + fx * fy * sample(x1, y1);
                let u = v.round().clamp(0.0, 65535.0) as u16;
                slot.copy_from_slice(&u.to_le_bytes());
            }
        });
}

/// Build a lightweight 3D-only projection of `project` for sequence `seq_id` by replacing
/// `Content::Media` clips with a zero-decode neutral solid clip of identical span. This avoids
/// opening & decoding 1080p/4K H.264 background video when rendering pure-3D passes (`clay`,
/// `depth`, `normals`, `ids`, `motion`) while keeping `Pass::Clay` gray backing identical.
fn project_zero_decode_for_3d(project: &Project, seq_id: &str) -> Project {
    let mut clone = project.clone();
    if let Some(seq) = clone.sequences.iter_mut().find(|s| s.id.as_str() == seq_id) {
        for track in &mut seq.tracks {
            for clip in &mut track.clips {
                if matches!(clip.content, kerf_model::Content::Media { .. }) {
                    let mut params = std::collections::BTreeMap::new();
                    params.insert(
                        "color".to_owned(),
                        kerf_model::Param::Static(kerf_model::Value::Color(kerf_model::Rgba::rgb(
                            68, 68, 68,
                        ))),
                    );
                    clip.content = kerf_model::Content::Generator {
                        fx: kerf_model::Id::new("solid").expect("valid solid id"),
                        version: 1,
                        params,
                    };
                }
            }
        }
    }
    clone
}

/// Whether `clip` is a mesh the world has as its background: an environment shell or a backdrop
/// plate (`role=shell|plate`; a document from before roles names a shell `bg_shell…`, which
/// reads as one).
fn is_background_mesh(clip: &kerf_model::Clip) -> bool {
    matches!(&clip.content, kerf_model::Content::Generator { fx, .. } if fx == "mesh")
        && clip.role.is_background()
}

/// Build a clean-background projection of `project` by stripping foreground `gen=mesh` clips on
/// `seq_id` (while retaining background meshes, [`is_background_mesh`]) so `"bg"`
/// (`Pass::Picture`) renders untouched original footage or environment geometry without
/// foreground 3D proxies drawn on top.
///
/// It is a whole project because a [`Compositor`] draws one: it has no way to leave clips out.
fn project_clean_bg_without_3d(project: &Project, seq_id: &str) -> Option<Project> {
    let seq = project.sequences.iter().find(|s| s.id.as_str() == seq_id)?;
    let has_bg_layer = seq.tracks.iter().filter(|t| t.enabled).any(|t| {
        t.clips
            .iter()
            .filter(|c| c.enabled)
            .any(|c| match &c.content {
                kerf_model::Content::Media { .. } => true,
                kerf_model::Content::Generator { fx, .. } => {
                    is_background_mesh(c)
                        || !matches!(fx.as_str(), "mesh" | "camera" | "light" | "null" | "signal")
                }
                _ => false,
            })
    });
    if !has_bg_layer {
        return None;
    }
    let mut clone = project.clone();
    if let Some(s) = clone.sequences.iter_mut().find(|s| s.id.as_str() == seq_id) {
        for track in &mut s.tracks {
            track.clips.retain(|c| {
                is_background_mesh(c)
                    || !matches!(&c.content, kerf_model::Content::Generator { fx, .. } if fx == "mesh")
            });
        }
    }
    Some(clone)
}

/// Render all requested passes (`clay`, `depth`, `normals`, `ids`, `motion`, ...) in ONE shared
/// multi-pass GPU batch (`Compositor::passes` + `Compositor::draw_passes_as`) and write a lossless
/// zero-FFmpeg Kerf Pass Bundle (`.kpb`) with full 16-bit depth and exact nearest-neighbor IDs.
pub fn write_multipass_bundle(
    project: &Project,
    spec: &MultipassBundleSpec<'_>,
    out_path: &Path,
) -> Result<KpbReport> {
    write_multipass_bundle_with_catalog(project, Catalog::bundled(), spec, out_path)
}

/// [`write_multipass_bundle`] using an explicit project-scoped `catalog`.
pub fn write_multipass_bundle_with_catalog(
    project: &Project,
    catalog: &Catalog,
    spec: &MultipassBundleSpec<'_>,
    out_path: &Path,
) -> Result<KpbReport> {
    write_multipass_bundle_from_with_catalog(project, catalog, spec, Time::ZERO, out_path)
}

/// Internal range-aware entry point for [`write_multipass_bundle_with_catalog`], starting frame
/// sampling at `start_at` when `spec.still_at` is `None`.
pub fn write_multipass_bundle_from_with_catalog(
    project: &Project,
    catalog: &Catalog,
    spec: &MultipassBundleSpec<'_>,
    start_at: Time,
    out_path: &Path,
) -> Result<KpbReport> {
    use kerf_compose::{Pass, PassOutput};
    use std::io::BufWriter;
    use std::time::Instant;

    const MAX_BUNDLE_SIDE: u32 = 8192;
    const MAX_BUNDLE_FRAMES: usize = 4096;
    const MAX_BUNDLE_PASSES: usize = 256;
    const MAX_BUNDLE_TOTAL_BYTES: usize = 2 * 1024 * 1024 * 1024;

    if spec.passes.is_empty() {
        return Err(EngineError::msg(
            "write_multipass_bundle requires at least one pass",
        ));
    }
    if spec.size.0 == 0
        || spec.size.1 == 0
        || spec.size.0 > MAX_BUNDLE_SIDE
        || spec.size.1 > MAX_BUNDLE_SIDE
    {
        return Err(EngineError::msg(format!(
            "KPB1 size {}x{} must be within 1..={MAX_BUNDLE_SIDE}",
            spec.size.0, spec.size.1
        )));
    }
    if spec.still_at.is_none() && (spec.frame_count == 0 || spec.frame_count > MAX_BUNDLE_FRAMES) {
        return Err(EngineError::msg(format!(
            "KPB1 frame_count {} must be within 1..={MAX_BUNDLE_FRAMES}",
            spec.frame_count
        )));
    }
    if spec.passes.len().saturating_add(spec.extra_passes.len()) > MAX_BUNDLE_PASSES {
        return Err(EngineError::msg(format!(
            "KPB1 pass count exceeds limit of {MAX_BUNDLE_PASSES}"
        )));
    }
    {
        let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();
        for &(name, _) in spec.passes {
            if name.is_empty() || name.len() > 255 {
                return Err(EngineError::msg(format!(
                    "invalid KPB1 pass name `{name}` (must be 1..=255 bytes)"
                )));
            }
            if !seen.insert(name) {
                return Err(EngineError::msg(format!(
                    "duplicate KPB1 pass name `{name}`"
                )));
            }
        }
        for extra in spec.extra_passes {
            if extra.name.is_empty() || extra.name.len() > 255 {
                return Err(EngineError::msg(format!(
                    "invalid KPB1 extra pass name `{}` (must be 1..=255 bytes)",
                    extra.name
                )));
            }
            if !seen.insert(extra.name) {
                return Err(EngineError::msg(format!(
                    "duplicate KPB1 pass name `{}`",
                    extra.name
                )));
            }
            if extra.width == 0 || extra.height == 0 || extra.frames == 0 {
                return Err(EngineError::msg(format!(
                    "KPB1 extra pass `{}` must have non-zero dimensions ({}x{}x{})",
                    extra.name, extra.width, extra.height, extra.frames
                )));
            }
            if !matches!(extra.channels, 1 | 3 | 4) {
                return Err(EngineError::msg(format!(
                    "KPB1 extra pass `{}` has unsupported channel count {} (expected 1, 3, or 4)",
                    extra.name, extra.channels
                )));
            }
            let expected = (extra.frames as usize)
                .checked_mul(extra.height as usize)
                .and_then(|v| v.checked_mul(extra.width as usize))
                .and_then(|v| v.checked_mul(extra.channels as usize));
            if expected != Some(extra.data.len()) {
                return Err(EngineError::msg(format!(
                    "KPB1 extra pass `{}` buffer length {} != expected {:?}",
                    extra.name,
                    extra.data.len(),
                    expected
                )));
            }
        }
    }
    let started = Instant::now();
    let seq = kerf_model::program::program_sequence(project, spec.sequence)?;
    let seq_id = seq.id.as_str();
    let target_w = spec.size.0.max(16) & !1;
    let target_h = spec.size.1.max(16) & !1;
    let fps = spec.fps.max(1);
    let count = if spec.still_at.is_some() {
        1
    } else {
        spec.frame_count.max(1)
    };
    let dw = target_w as usize;
    let dh = target_h as usize;
    let frame_pixels = dw
        .checked_mul(dh)
        .ok_or_else(|| EngineError::msg("KPB1 frame dimensions overflow"))?;
    let total_pixels = frame_pixels
        .checked_mul(count)
        .ok_or_else(|| EngineError::msg("KPB1 total pixel count overflow"))?;
    let total_bpp: usize = spec
        .passes
        .iter()
        .map(|&(_, pass)| match pass {
            Pass::Depth | Pass::Relative => 2usize,
            _ => 3usize,
        })
        .sum::<usize>()
        .saturating_add(
            spec.extra_passes
                .iter()
                .map(|e| if e.channels == 1 { 1usize } else { 3usize })
                .sum::<usize>(),
        )
        .saturating_add(if spec.include_clean_bg || spec.clean_plate {
            4
        } else {
            0
        });
    let est_bytes = total_pixels.saturating_mul(total_bpp);
    if est_bytes > MAX_BUNDLE_TOTAL_BYTES {
        return Err(EngineError::msg(format!(
            "KPB1 bundle size ({est_bytes} bytes) exceeds {} MiB limit",
            MAX_BUNDLE_TOTAL_BYTES / (1024 * 1024)
        )));
    }
    let scale = (f64::from(target_w) / f64::from(seq.width.max(1)))
        .max(f64::from(target_h) / f64::from(seq.height.max(1)))
        .min(1.0);

    let wants_picture = spec.passes.iter().any(|&(_, p)| p == Pass::Picture);
    let zero_decode_proj = (!wants_picture).then(|| project_zero_decode_for_3d(project, seq_id));
    let render_proj = zero_decode_proj.as_ref().unwrap_or(project);

    let options: Vec<ComposeOptions> = spec
        .passes
        .iter()
        .map(|&(_, pass)| ComposeOptions {
            sequence: Some(seq_id.to_owned()),
            pass,
            hard_edges: pass == Pass::Ids,
            captions: false,
            ..ComposeOptions::default()
        })
        .collect();
    let outputs: Vec<PassOutput> = spec
        .passes
        .iter()
        .map(|&(_, pass)| match pass {
            Pass::Depth | Pass::Relative => PassOutput::Grey16,
            _ => PassOutput::Rgba8,
        })
        .collect();
    let compositors = Compositor::passes(render_proj, catalog, &options)?;
    let comp_refs: Vec<&Compositor> = compositors.iter().collect();

    let mut buffers: Vec<Vec<u8>> = spec
        .passes
        .iter()
        .zip(&outputs)
        .map(|(_, out_fmt)| {
            let bpp = match out_fmt {
                PassOutput::Grey16 => 2usize,
                _ => 3usize,
            };
            Vec::with_capacity(total_pixels * bpp)
        })
        .collect();

    let want_bg = spec.include_clean_bg || spec.clean_plate;
    let has_explicit_bg = spec.passes.iter().any(|&(name, _)| name == "bg")
        || spec.extra_passes.iter().any(|e| e.name == "bg");
    let bg_comp = if want_bg
        && !has_explicit_bg
        && let Some(bg_proj) = project_clean_bg_without_3d(project, seq_id)
    {
        Compositor::new(
            &bg_proj,
            catalog,
            &ComposeOptions {
                sequence: Some(seq_id.to_owned()),
                pass: Pass::Picture,
                captions: false,
                ..ComposeOptions::default()
            },
        )
        .ok()
    } else {
        None
    };
    let mut bg_buf: Option<Vec<u8>> = bg_comp
        .as_ref()
        .map(|_| Vec::with_capacity(count * dw * dh * 3));

    // When `clean_plate` is active without an explicit `Pass::Ids` in `spec.passes`, render an
    // internal IDs pass so `reconstruct_clean_plate_rgb` still gets foreground occupancy hints.
    let need_internal_ids = spec.clean_plate
        && count >= 3
        && bg_comp.is_some()
        && !spec.passes.iter().any(|&(_, pass)| pass == Pass::Ids);
    let internal_ids_comp = if need_internal_ids {
        Compositor::new(
            zero_decode_proj.as_ref().unwrap_or(project),
            catalog,
            &ComposeOptions {
                sequence: Some(seq_id.to_owned()),
                pass: Pass::Ids,
                captions: false,
                ..ComposeOptions::default()
            },
        )
        .ok()
    } else {
        None
    };
    let mut internal_ids_buf: Option<Vec<u8>> = internal_ids_comp
        .as_ref()
        .map(|_| Vec::with_capacity(count * dw * dh * 3));

    let start_secs = start_at.seconds().max(0.0);
    let dur_secs = seq.duration().seconds().max(0.0);
    let seq_frame = 1.0 / seq.rate.fps().max(1.0);
    let max_at = (dur_secs - seq_frame).max(0.0);
    let step_secs = 1.0 / f64::from(fps);
    for idx in 0..count {
        let at = match spec.still_at {
            Some(t) => t,
            None => Time::from_seconds((start_secs + idx as f64 * step_secs).min(max_at))
                .unwrap_or(start_at),
        };
        let frames = Compositor::draw_passes_as(&comp_refs, &outputs, at, scale);
        for ((fr, &(_, pass)), (out_fmt, dst)) in frames
            .iter()
            .zip(spec.passes.iter())
            .zip(outputs.iter().zip(buffers.iter_mut()))
        {
            let sw = fr.width.max(1) as usize;
            let sh = fr.height.max(1) as usize;
            match out_fmt {
                PassOutput::Grey16 => resample_cover_grey16(&fr.rgba, sw, sh, dw, dh, dst),
                _ => resample_cover_rgb8(&fr.rgba, sw, sh, dw, dh, pass == Pass::Ids, dst),
            }
        }
        if let (Some(bgc), Some(dst)) = (&bg_comp, &mut bg_buf) {
            let fr = bgc.frame(at, scale);
            resample_cover_rgb8(
                &fr.rgba,
                fr.width.max(1) as usize,
                fr.height.max(1) as usize,
                dw,
                dh,
                false,
                dst,
            );
        }
        if let (Some(idc), Some(dst)) = (&internal_ids_comp, &mut internal_ids_buf) {
            let fr = idc.frame(at, scale);
            resample_cover_rgb8(
                &fr.rgba,
                fr.width.max(1) as usize,
                fr.height.max(1) as usize,
                dw,
                dh,
                true,
                dst,
            );
        }
    }

    let mut clean_plate_ghost_reduction = None;
    let mut clean_plate_inpainted_fraction = None;
    let mut mask_buf: Option<Vec<u8>> = None;
    if spec.clean_plate
        && count >= 3
        && let Some(raw_bg) = bg_buf.as_mut()
    {
        let frame_bytes = dw * dh * 3;
        if raw_bg.len() == count * frame_bytes {
            let bg_frames: Vec<Vec<u8>> = raw_bg
                .chunks_exact(frame_bytes)
                .map(|c| c.to_vec())
                .collect();
            let ids_source: Option<(&[u8], &Compositor)> = spec
                .passes
                .iter()
                .position(|&(_, pass)| pass == Pass::Ids)
                .map(|idx| (buffers[idx].as_slice(), &compositors[idx]))
                .or_else(|| internal_ids_buf.as_deref().zip(internal_ids_comp.as_ref()));
            let occ_hints: Option<Vec<Vec<bool>>> = ids_source.and_then(|(ids_buf, ids_comp)| {
                if ids_buf.len() != count * frame_bytes {
                    return None;
                }
                let mesh_ids: std::collections::HashSet<&str> = seq
                    .tracks
                    .iter()
                    .flat_map(|t| &t.clips)
                    .filter(|c| {
                        matches!(
                            &c.content,
                            kerf_model::Content::Generator { fx, .. }
                                if fx == "mesh"
                                    && !is_background_mesh(c)
                                    && c.id.as_str() != "room"
                        )
                    })
                    .map(|c| c.id.as_str())
                    .collect();
                let mesh_rgbs: Vec<[u8; 3]> = ids_comp
                    .ids()
                    .into_iter()
                    .filter(|(id, _)| mesh_ids.contains(id.as_str()))
                    .map(|(_, rgb)| rgb)
                    .collect();
                if mesh_rgbs.is_empty() {
                    return None;
                }
                Some(
                    ids_buf
                        .chunks_exact(frame_bytes)
                        .map(|fr| {
                            fr.as_chunks::<3>()
                                .0
                                .iter()
                                .map(|px| {
                                    mesh_rgbs.iter().any(|c| {
                                        (i32::from(px[0]) - i32::from(c[0])).abs()
                                            + (i32::from(px[1]) - i32::from(c[1])).abs()
                                            + (i32::from(px[2]) - i32::from(c[2])).abs()
                                            <= 6
                                    })
                                })
                                .collect()
                        })
                        .collect(),
                )
            });
            if let Some(cp) = kerf_track::homography_motion::reconstruct_clean_plate_rgb(
                &bg_frames,
                dw,
                dh,
                occ_hints.as_deref(),
            ) {
                raw_bg.clear();
                for f in cp.clean_frames {
                    raw_bg.extend_from_slice(&f);
                }
                let mut mflat = Vec::with_capacity(count * dw * dh);
                for m in cp.orig_masks {
                    mflat.extend_from_slice(&m);
                }
                mask_buf = Some(mflat);
                clean_plate_ghost_reduction = Some(cp.ghost_reduction_ratio);
                clean_plate_inpainted_fraction = Some(cp.inpainted_fraction);
            }
        }
    }

    let mut final_entries: Vec<(String, u8, u8, Vec<u8>)> =
        Vec::with_capacity(spec.passes.len() + spec.extra_passes.len() + 2);
    for ((&(name, _), out_fmt), buf) in spec.passes.iter().zip(&outputs).zip(buffers) {
        let (channels, bpc): (u8, u8) = match out_fmt {
            PassOutput::Grey16 => (1, 2),
            _ => (3, 1),
        };
        final_entries.push((name.to_owned(), channels, bpc, buf));
    }
    if let Some(bg) = bg_buf {
        final_entries.push(("bg".to_owned(), 3, 1, bg));
    }
    if let Some(mask) = mask_buf
        && !final_entries.iter().any(|(n, _, _, _)| n == "mask")
        && !spec.extra_passes.iter().any(|e| e.name == "mask")
    {
        final_entries.push(("mask".to_owned(), 1, 1, mask));
    }
    for extra in spec.extra_passes {
        let dst_ch: usize = if extra.channels == 1 { 1 } else { 3 };
        let sw = extra.width as usize;
        let sh = extra.height as usize;
        let src_ch = extra.channels as usize;
        let frame_stride = sw * sh * src_ch;
        let mut buf = Vec::with_capacity(total_pixels * dst_ch);
        if extra.frames == 1 {
            let slice = &extra.data[..frame_stride];
            resample_cover_u8_planes(
                slice,
                (sw, sh, src_ch),
                (dw, dh, dst_ch),
                extra.nearest,
                &mut buf,
            );
            let single_len = buf.len();
            for _ in 1..count {
                buf.extend_from_within(..single_len);
            }
        } else {
            for idx in 0..count {
                let src_idx = idx.min(extra.frames as usize - 1);
                let slice = &extra.data[src_idx * frame_stride..(src_idx + 1) * frame_stride];
                resample_cover_u8_planes(
                    slice,
                    (sw, sh, src_ch),
                    (dw, dh, dst_ch),
                    extra.nearest,
                    &mut buf,
                );
            }
        }
        final_entries.push((extra.name.to_owned(), dst_ch as u8, 1, buf));
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let file = std::fs::File::create(out_path)?;
    let mut w = BufWriter::new(file);
    w.write_all(KPB_MAGIC)?;
    w.write_all(&target_w.to_le_bytes())?;
    w.write_all(&target_h.to_le_bytes())?;
    w.write_all(&(count as u32).to_le_bytes())?;
    w.write_all(&fps.to_le_bytes())?;
    w.write_all(&(final_entries.len() as u32).to_le_bytes())?;
    for (name, channels, bpc, buf) in &final_entries {
        let nb = name.as_bytes();
        let nlen = nb.len().min(255) as u8;
        w.write_all(&[nlen])?;
        w.write_all(&nb[..nlen as usize])?;
        w.write_all(&[*channels, *bpc])?;
        w.write_all(&(buf.len() as u64).to_le_bytes())?;
    }
    for (_, _, _, buf) in &final_entries {
        w.write_all(buf)?;
    }
    w.flush()?;
    let bytes = std::fs::metadata(out_path).map_or(0, |m| m.len());
    Ok(KpbReport {
        width: target_w,
        height: target_h,
        frames: count as u32,
        fps,
        passes: final_entries.into_iter().map(|(n, _, _, _)| n).collect(),
        bytes,
        elapsed_ms: started.elapsed().as_millis() as u64,
        clean_plate_ghost_reduction,
        clean_plate_inpainted_fraction,
    })
}

/// Read back a lossless Kerf Pass Bundle (`.kpb`) written by [`write_multipass_bundle`].
pub fn read_multipass_bundle(path: &Path) -> Result<KpbBundle> {
    let raw = std::fs::read(path)?;
    if raw.len() < 24 || &raw[..4] != KPB_MAGIC {
        return Err(EngineError::msg("invalid KPB1 header"));
    }
    let u32_at = |off: usize| -> Result<u32> {
        let b: [u8; 4] = raw
            .get(off..off + 4)
            .ok_or_else(|| EngineError::msg("truncated KPB1 header"))?
            .try_into()
            .map_err(|_| EngineError::msg("truncated KPB1 u32"))?;
        Ok(u32::from_le_bytes(b))
    };
    let width = u32_at(4)?;
    let height = u32_at(8)?;
    let frames = u32_at(12)?;
    let fps = u32_at(16)?;
    let num_passes = u32_at(20)? as usize;
    if num_passes > 256 {
        return Err(EngineError::msg(format!(
            "KPB1 pass count {num_passes} exceeds safe limit of 256"
        )));
    }

    let mut pos = 24usize;
    let mut meta: Vec<(String, u8, u8, usize)> = Vec::with_capacity(num_passes);
    for _ in 0..num_passes {
        let nlen =
            *raw.get(pos)
                .ok_or_else(|| EngineError::msg("truncated KPB1 pass entry"))? as usize;
        pos += 1;
        let name_end = pos
            .checked_add(nlen)
            .ok_or_else(|| EngineError::msg("KPB1 pass name offset overflow"))?;
        let name_bytes = raw
            .get(pos..name_end)
            .ok_or_else(|| EngineError::msg("truncated KPB1 pass name"))?;
        let name = String::from_utf8_lossy(name_bytes).into_owned();
        pos = name_end;
        let channels = *raw
            .get(pos)
            .ok_or_else(|| EngineError::msg("truncated KPB1 channels"))?;
        let bpc = *raw
            .get(pos + 1)
            .ok_or_else(|| EngineError::msg("truncated KPB1 bpc"))?;
        pos += 2;
        let len_end = pos
            .checked_add(8)
            .ok_or_else(|| EngineError::msg("KPB1 byte_len offset overflow"))?;
        let len_bytes: [u8; 8] = raw
            .get(pos..len_end)
            .ok_or_else(|| EngineError::msg("truncated KPB1 byte_len"))?
            .try_into()
            .map_err(|_| EngineError::msg("truncated KPB1 u64"))?;
        let byte_len = usize::try_from(u64::from_le_bytes(len_bytes))
            .map_err(|_| EngineError::msg("KPB1 byte_len exceeds usize"))?;
        pos = len_end;
        let expected = (frames as usize)
            .checked_mul(height as usize)
            .and_then(|v| v.checked_mul(width as usize))
            .and_then(|v| v.checked_mul(channels as usize))
            .and_then(|v| v.checked_mul(bpc as usize))
            .ok_or_else(|| EngineError::msg(format!("KPB1 pass `{name}` size overflow")))?;
        if byte_len != expected {
            return Err(EngineError::msg(format!(
                "KPB1 pass `{name}` byte_len {byte_len} != expected {expected}"
            )));
        }
        meta.push((name, channels, bpc, byte_len));
    }

    let mut passes = Vec::with_capacity(num_passes);
    for (name, channels, bpc, byte_len) in meta {
        let end = pos.checked_add(byte_len).ok_or_else(|| {
            EngineError::msg(format!("KPB1 payload offset overflow for `{name}`"))
        })?;
        let slice = raw
            .get(pos..end)
            .ok_or_else(|| EngineError::msg(format!("truncated KPB1 payload for `{name}`")))?;
        pos = end;
        passes.push(KpbPass {
            name,
            channels,
            bytes_per_channel: bpc,
            data: slice.to_vec(),
        });
    }
    Ok(KpbBundle {
        width,
        height,
        frames,
        fps,
        passes,
    })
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
    fn multipass_bundle_kpb1_round_trips_16bit_depth_and_nearest_ids() {
        let dir = tempfile::tempdir().expect("tempdir");
        let doc = concat!(
            "kerf 1\n",
            "project name=\"kpb_test\"\n",
            "sequence s1 rate=16 size=320x192\n",
            "  track V1 video\n",
            "    clip c1 gen=mesh@1 at=0f dur=8f\n",
            "      set kind=box height=0.6 x={0f:-0.15 7f:0.15} y=0 z=2.0 rotate_y=25\n",
        );
        let project = kerf_lang::parse_document(doc, Catalog::builtin())
            .expect("valid kerf doc")
            .project;
        let out_kpb = dir.path().join("passes.kpb");
        let rep = write_multipass_bundle(
            &project,
            &MultipassBundleSpec {
                sequence: Some("s1"),
                passes: &[
                    ("clay", kerf_compose::Pass::Clay),
                    ("depth", kerf_compose::Pass::Depth),
                    ("normals", kerf_compose::Pass::Normals),
                    ("ids", kerf_compose::Pass::Ids),
                    ("motion", kerf_compose::Pass::Motion),
                ],
                size: (160, 96),
                fps: 16,
                frame_count: 5,
                still_at: None,
                include_clean_bg: false,
                clean_plate: false,
                extra_passes: &[],
            },
            &out_kpb,
        )
        .expect("write_multipass_bundle succeeds");
        assert_eq!((rep.width, rep.height, rep.frames), (160, 96, 5));
        assert_eq!(
            rep.passes,
            vec!["clay", "depth", "normals", "ids", "motion"]
        );

        let decoded = read_multipass_bundle(&out_kpb).expect("read_multipass_bundle round-trips");
        assert_eq!(
            (decoded.width, decoded.height, decoded.frames, decoded.fps),
            (160, 96, 5, 16)
        );
        assert_eq!(decoded.passes.len(), 5);
        let depth = decoded.passes.iter().find(|p| p.name == "depth").unwrap();
        assert_eq!((depth.channels, depth.bytes_per_channel), (1, 2));
        assert_eq!(depth.data.len(), 5 * 160 * 96 * 2);
        // Verify full 16-bit depth carries non-trivial geometry values (non-zero & varying).
        let u16s: Vec<u16> = depth
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();
        let max_d = *u16s.iter().max().unwrap_or(&0);
        let min_nonzero = u16s.iter().copied().filter(|&v| v > 0).min().unwrap_or(0);
        assert!(
            max_d > min_nonzero && max_d > 500,
            "16-bit depth must carry real varying 3D geometry depth (min_nz={min_nonzero}, max={max_d})"
        );

        // Verify zero-decode 3D projection replaces `Content::Media` with neutral solid without
        // touching `gen=mesh@1`, while `project_clean_bg_without_3d` strips `gen=mesh@1` clips.
        let doc_with_media = concat!(
            "kerf 1\n",
            "project name=\"kpb_bg_proj\"\n",
            "media m1 path=\"clip.mp4\" rate=16 dur=8f video=320x192\n",
            "sequence s1 rate=16 size=320x192\n",
            "  track V1 video\n",
            "    clip bg media=m1 src=0f at=0f dur=8f\n",
            "  track V2 video\n",
            "    clip c1 gen=mesh@1 at=0f dur=8f\n",
            "      set kind=box height=0.6 z=2.0\n",
        );
        let proj_m = kerf_lang::parse_document(doc_with_media, Catalog::builtin())
            .expect("valid media+mesh doc")
            .project;
        let zero_dec = project_zero_decode_for_3d(&proj_m, "s1");
        assert!(
            zero_dec.sequences[0].tracks[0]
                .clips
                .iter()
                .all(|c| !matches!(c.content, kerf_model::Content::Media { .. })),
            "zero-decode 3D projection must replace Media clips with zero-decode solids"
        );
        assert_eq!(zero_dec.sequences[0].tracks[1].clips.len(), 1);

        let clean_bg = project_clean_bg_without_3d(&proj_m, "s1").expect("has media");
        assert_eq!(clean_bg.sequences[0].tracks[0].clips.len(), 1);
        assert!(
            clean_bg.sequences[0].tracks[1].clips.is_empty(),
            "clean BG projection must strip gen=mesh clips so untouched background renders cleanly"
        );
        // Synthetic mesh-only project without media yields None for clean BG projection.
        assert!(project_clean_bg_without_3d(&project, "s1").is_none());
    }

    #[test]
    fn multipass_bundle_kpb1_packs_projected_and_trust_extra_passes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let doc = concat!(
            "kerf 1\n",
            "project name=\"kpb_extra\"\n",
            "sequence s1 rate=16 size=160x96\n",
            "  track V1 video\n",
            "    clip c1 gen=mesh@1 at=0f dur=4f\n",
            "      set kind=box height=0.6 z=2.0\n",
        );
        let project = kerf_lang::parse_document(doc, Catalog::builtin())
            .expect("valid doc")
            .project;
        // 1-frame 40x24 RGB projected plate (broadcast to 3 frames + resized 4x to 160x96).
        let mut projected_rgb = Vec::with_capacity(40 * 24 * 3);
        for _ in 0..(40 * 24) {
            projected_rgb.extend_from_slice(&[210, 70, 35]);
        }
        // 3-frame 160x96 L8 epistemic trust pass with distinct per-frame values.
        let mut trust_l8 = Vec::with_capacity(3 * 160 * 96);
        trust_l8.extend(std::iter::repeat_n(40u8, 160 * 96));
        trust_l8.extend(std::iter::repeat_n(128u8, 160 * 96));
        trust_l8.extend(std::iter::repeat_n(240u8, 160 * 96));

        let out_kpb = dir.path().join("with_projected.kpb");
        let rep = write_multipass_bundle(
            &project,
            &MultipassBundleSpec {
                sequence: Some("s1"),
                passes: &[
                    ("clay", kerf_compose::Pass::Clay),
                    ("depth", kerf_compose::Pass::Depth),
                ],
                size: (160, 96),
                fps: 16,
                frame_count: 3,
                still_at: None,
                include_clean_bg: false,
                clean_plate: false,
                extra_passes: &[
                    KpbExtraPass {
                        name: "projected",
                        width: 40,
                        height: 24,
                        frames: 1,
                        channels: 3,
                        data: &projected_rgb,
                        nearest: false,
                    },
                    KpbExtraPass {
                        name: "trust",
                        width: 160,
                        height: 96,
                        frames: 3,
                        channels: 1,
                        data: &trust_l8,
                        nearest: false,
                    },
                ],
            },
            &out_kpb,
        )
        .expect("bundle with projected + trust succeeds");
        assert_eq!(rep.passes, vec!["clay", "depth", "projected", "trust"]);

        let decoded = read_multipass_bundle(&out_kpb).expect("bundle round-trips");
        let proj = decoded
            .passes
            .iter()
            .find(|p| p.name == "projected")
            .unwrap();
        assert_eq!((proj.channels, proj.bytes_per_channel), (3, 1));
        assert_eq!(proj.data.len(), 3 * 160 * 96 * 3);
        assert_eq!(&proj.data[..3], &[210, 70, 35]);
        assert_eq!(
            &proj.data[2 * 160 * 96 * 3..2 * 160 * 96 * 3 + 3],
            &[210, 70, 35]
        );

        let trust = decoded.passes.iter().find(|p| p.name == "trust").unwrap();
        assert_eq!((trust.channels, trust.bytes_per_channel), (1, 1));
        assert_eq!(trust.data.len(), 3 * 160 * 96);
        assert_eq!(trust.data[0], 40);
        assert_eq!(trust.data[160 * 96], 128);
        assert_eq!(trust.data[2 * 160 * 96], 240);

        // Validation guards: duplicate pass name, invalid channel count, and bad byte length.
        for bad in [
            KpbExtraPass {
                name: "clay",
                width: 40,
                height: 24,
                frames: 1,
                channels: 3,
                data: &projected_rgb,
                nearest: false,
            },
            KpbExtraPass {
                name: "projected",
                width: 40,
                height: 24,
                frames: 1,
                channels: 2,
                data: &projected_rgb[..40 * 24 * 2],
                nearest: false,
            },
            KpbExtraPass {
                name: "projected",
                width: 40,
                height: 24,
                frames: 1,
                channels: 3,
                data: &projected_rgb[..12],
                nearest: false,
            },
        ] {
            let err = write_multipass_bundle(
                &project,
                &MultipassBundleSpec {
                    sequence: Some("s1"),
                    passes: &[("clay", kerf_compose::Pass::Clay)],
                    size: (160, 96),
                    fps: 16,
                    frame_count: 1,
                    still_at: Some(Time::ZERO),
                    include_clean_bg: false,
                    clean_plate: false,
                    extra_passes: &[bad],
                },
                &dir.path().join("bad.kpb"),
            );
            assert!(
                err.is_err(),
                "invalid extra pass `{}` must be rejected",
                bad.name
            );
        }
    }

    #[test]
    fn clean_bg_without_3d_retains_background_meshes_and_rejects_light_only_foreground_scene() {
        // Pure 3D World project with a shell and a plate by role, a shell named as before roles
        // (`bg_shell_old`), a mesh named so whose document says it is in front (`bg_shell_fg`),
        // `fg_0`, and a light: must detect a real background layer, retain the background
        // meshes and the light, and strip the foreground meshes.
        let world_doc = concat!(
            "kerf 1\n",
            "project name=\"pure_world\"\n",
            "sequence s1 rate=16 size=320x192\n",
            "  track V1 video\n",
            "    clip sky gen=mesh@1 at=0f dur=8f role=shell\n",
            "      set kind=box height=4.0 z=2.0\n",
            "  track V1b video\n",
            "    clip far gen=mesh@1 at=0f dur=8f role=plate\n",
            "      set kind=box height=2.0 z=6.0\n",
            "  track V1c video\n",
            "    clip bg_shell_old gen=mesh@1 at=0f dur=8f\n",
            "      set kind=box height=2.0 z=7.0\n",
            "  track V1d video\n",
            "    clip bg_shell_fg gen=mesh@1 at=0f dur=8f role=foreground\n",
            "      set kind=box height=0.5 z=3.0\n",
            "  track V2 video\n",
            "    clip fg_0 gen=mesh@1 at=0f dur=8f\n",
            "      set kind=box height=0.6 z=2.0\n",
            "  track V_light video\n",
            "    clip key_light gen=light@1 at=0f dur=8f\n",
            "      set intensity=1.2\n",
        );
        let world_proj = kerf_lang::parse_document(world_doc, Catalog::builtin())
            .expect("valid pure world doc")
            .project;
        let clean = project_clean_bg_without_3d(&world_proj, "s1")
            .expect("pure world project with a shell must have a clean background layer");
        let kept_ids: Vec<&str> = clean.sequences[0]
            .tracks
            .iter()
            .flat_map(|t| &t.clips)
            .map(|c| c.id.as_str())
            .collect();
        assert_eq!(
            kept_ids,
            ["sky", "far", "bg_shell_old", "key_light"],
            "background meshes and the light that lights them are kept, foreground meshes not"
        );

        // Foreground-mesh + light + camera + null + signal ONLY (no media, no shell, no
        // visual generator) must return None instead of rendering a fake black background.
        let no_bg_doc = concat!(
            "kerf 1\n",
            "project name=\"light_only_fg\"\n",
            "sequence s1 rate=16 size=320x192\n",
            "  track V1 video\n",
            "    clip fg_0 gen=mesh@1 at=0f dur=8f\n",
            "      set kind=box height=0.6 z=2.0\n",
            "  track V_light video\n",
            "    clip key_light gen=light@1 at=0f dur=8f\n",
            "      set intensity=1.0\n",
            "  track V_cam video\n",
            "    clip cam1 gen=camera@1 at=0f dur=8f\n",
            "  track V_null video\n",
            "    clip rig1 gen=null@1 at=0f dur=8f\n",
            "  track V_sig video\n",
            "    clip sig1 gen=signal@1 at=0f dur=8f\n",
        );
        let no_bg_proj = kerf_lang::parse_document(no_bg_doc, Catalog::builtin())
            .expect("valid light-only fg doc")
            .project;
        assert!(
            project_clean_bg_without_3d(&no_bg_proj, "s1").is_none(),
            "light/camera/null/signal + foreground mesh only must return None (no fake black bg)"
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
                        pass: kerf_model::Pass::Picture,
                        matte: Vec::new(),
                        gpu,
                        out: std::path::PathBuf::from("out.png"),
                    };
                    let expected = if gpu {
                        kerf_compose::Accel::Settled
                    } else if frames > 1 || multi_sheet {
                        kerf_compose::Accel::Auto
                    } else {
                        kerf_compose::Accel::Never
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
            "kerf 1\n",
            "project name=\"frame_gpu\"\n",
            "sequence s1 rate=24 size=640x360 audio=48000\n",
            "  track V1 video\n",
            "    clip c1 gen=solid@1 at=0f dur=24f\n",
            "      set color=#336699\n",
        );
        let project = kerf_lang::parse_document(doc, Catalog::builtin())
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
                pass: kerf_model::Pass::Picture,
                matte: Vec::new(),
                gpu: false,
                out: dir.path().join("cpu.png"),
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
                pass: kerf_model::Pass::Picture,
                matte: Vec::new(),
                gpu: true,
                out: dir.path().join("gpu.png"),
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
        let geo = kerf_geom::sop::seed_icosphere(0.8, 2).expect("icosphere");
        let mut stage = kerf_interchange::usd::UsdStage::new("World");
        stage.children.push(kerf_interchange::usd::UsdPrim::Mesh(
            kerf_interchange::usd::UsdMesh::from_geo("Orb", geo),
        ));
        std::fs::write(&usda_path, kerf_interchange::usd::write_usda(&stage)).expect("write usda");

        let source = format!(
            "kerf 1\n\
             project name=\"film_aov\"\n\
             sequence s1 rate=24 size=160x90 audio=48000\n  \
               track V1 video\n    \
                 clip hero gen=mesh@1 at=0f dur=24f\n      \
                   set file=\"{}\" height=0.8 color=#e06040 z=1.8\n",
            usda_path.display().to_string().replace('\\', "/")
        );
        let project = kerf_lang::parse_document(&source, Catalog::builtin())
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
            kerf_color::Gamut::AcesCg,
        )
        .expect("render_exr_aov");
        assert_eq!(report["color_space"], "ACEScg");
        assert_eq!(report["channels"].as_array().unwrap().len(), 13);

        let decoded = kerf_interchange::exr::read_exr(&std::fs::read(&aov_path).unwrap()).unwrap();
        assert_eq!(decoded.width, 160);
        assert_eq!(decoded.height, 90);
        assert_eq!(
            decoded.chromaticities,
            Some(kerf_interchange::exr::ExrChromaticities::from_gamut(
                kerf_color::Gamut::AcesCg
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
                pass: kerf_model::Pass::Picture,
                matte: Vec::new(),
                gpu: false,
                out: still_exr.clone(),
            },
        )
        .expect("still exr");
        let still_decoded =
            kerf_interchange::exr::read_exr(&std::fs::read(&still_exr).unwrap()).unwrap();
        assert_eq!(still_decoded.channels.len(), 4);
        assert_eq!(
            still_decoded
                .string_attrs
                .get("colorSpace")
                .map(String::as_str),
            Some("ACEScg")
        );
    }
}
