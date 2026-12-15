//! Textures made from a few numbers — wood, concrete, a checkerboard, stripes, water, a
//! gradient — each a PNG: what `kerf scene texture` does.
//!
//! A texture is a pure function of its spec: the grain of wood, concrete and water comes
//! from a generator seeded by the spec's `seed`, the same on every machine.

use std::f32::consts::PI;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use kerf_kernel::program::{CompiledProgram, EvalContext, ImageView, ProgramUniforms, StageParams};
use kerf_media::error::{EngineError, Result};

type Rgb = [u8; 3];

/// The largest side of a texture, in pixels.
const MOST_PIXELS_A_SIDE: u32 = 16384;

/// Which texture, and what it is made with.
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Texture {
    /// Planks side by side with grain along them.
    Wood {
        base: Rgb,
        grain: Rgb,
        planks: i64,
        seed: u64,
    },
    /// Grain at two scales, with joints where `tiles` is more than none.
    Concrete {
        base: Rgb,
        speck: f64,
        tiles: i64,
        seed: u64,
    },
    Checker {
        a: Rgb,
        b: Rgb,
        cells: i64,
    },
    Stripes {
        a: Rgb,
        b: Rgb,
        bands: i64,
        vertical: bool,
    },
    Water {
        deep: Rgb,
        highlight: Rgb,
        seed: u64,
    },
    /// From `top` down to `bottom`, through `horizon` halfway where there is one.
    Gradient {
        top: Rgb,
        bottom: Rgb,
        #[serde(default)]
        horizon: Option<Rgb>,
    },
    /// General procedural texture synthesized directly by `kerf-kernel` DSL.
    Kernel {
        code: String,
        #[serde(default)]
        params: [f32; 8],
        #[serde(default = "default_white_f32")]
        c0: [f32; 4],
        #[serde(default)]
        c1: [f32; 4],
    },
}

fn default_white_f32() -> [f32; 4] {
    [1.0, 1.0, 1.0, 1.0]
}

/// What `kerf scene texture` reads.
#[derive(Clone, Debug, Deserialize)]
pub struct TextureSpec {
    #[serde(flatten)]
    pub texture: Texture,
    pub width: u32,
    pub height: u32,
    /// The PNG to write.
    pub out: PathBuf,
}

/// What `kerf scene texture` answers.
#[derive(Clone, Debug, Serialize)]
pub struct TextureReport {
    pub out: PathBuf,
    pub width: u32,
    pub height: u32,
    pub bytes: usize,
}

/// Numbers that look random and are the same for a seed everywhere (SplitMix64).
struct Seeded(u64);

impl Seeded {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// From 0 up to, not reaching, 1.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn between(&mut self, low: f64, high: f64) -> f32 {
        (low + (high - low) * self.unit()) as f32
    }

    /// Of a normal spread about zero, `spread` wide.
    fn normal(&mut self, spread: f64) -> f32 {
        let (u, v) = (1.0 - self.unit(), self.unit());
        (spread * (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
    }
}

/// `count` numbers from `start` to `stop`, evenly, the last of them `stop` itself.
fn linspace(start: f64, stop: f64, count: usize) -> Vec<f32> {
    let step = if count > 1 {
        (stop - start) / (count - 1) as f64
    } else {
        0.0
    };
    (0..count)
        .map(|i| {
            if count > 1 && i == count - 1 {
                stop as f32
            } else {
                (i as f64 * step + start) as f32
            }
        })
        .collect()
}

fn as_f32(c: Rgb) -> [f32; 3] {
    c.map(f32::from)
}

fn as_unit_rgba(c: Rgb) -> [f32; 4] {
    [
        f32::from(c[0]) / 255.0,
        f32::from(c[1]) / 255.0,
        f32::from(c[2]) / 255.0,
        1.0,
    ]
}

/// Evaluate a procedural texture expression via the unified `kerf-kernel` image engine.
fn eval_kernel_rgb(
    code: &str,
    w: usize,
    h: usize,
    p: [f32; 8],
    c0: [f32; 4],
    c1: [f32; 4],
) -> Option<Vec<u8>> {
    let prog = CompiledProgram::compile(code).ok()?;
    let dummy = vec![0.0f32; w * h * 4];
    let uniforms = ProgramUniforms {
        time: 0.0,
        progress: 0.0,
        mix: 1.0,
        stages: vec![StageParams { p, c0, c1 }],
        ..Default::default()
    };
    let ctx = EvalContext {
        color: ImageView { px: &dummy, w, h },
        aux: None,
        depth: None,
        normal: None,
        velocity: None,
        ids: None,
        uniforms: &uniforms,
    };
    let rgba = prog.eval_image(&ctx);
    let mut rgb = Vec::with_capacity(w * h * 3);
    for px in rgba.as_chunks::<4>().0 {
        rgb.push(byte((px[0] * 255.0).round()));
        rgb.push(byte((px[1] * 255.0).round()));
        rgb.push(byte((px[2] * 255.0).round()));
    }
    Some(rgb)
}

/// What is left of `v` after its whole part, never negative.
fn fract(v: f32) -> f32 {
    v - v.floor()
}

fn byte(v: f32) -> u8 {
    v.clamp(0.0, 255.0) as u8
}

fn mixed(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    std::array::from_fn(|c| a[c] * (1.0 - t) + b[c] * t)
}

/// A grey picture of `sw` by `sh` at `w` by `h`, each new pixel between the four nearest.
fn enlarged(src: &[f32], (sw, sh): (usize, usize), (w, h): (usize, usize)) -> Vec<f32> {
    let place = |at: usize, new: usize, old: usize| {
        let p = ((at as f32 + 0.5) * old as f32 / new as f32 - 0.5).clamp(0.0, (old - 1) as f32);
        let low = p.floor() as usize;
        (low, (low + 1).min(old - 1), p - low as f32)
    };
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        let (y0, y1, fy) = place(y, h, sh);
        for x in 0..w {
            let (x0, x1, fx) = place(x, w, sw);
            let top = src[y0 * sw + x0] * (1.0 - fx) + src[y0 * sw + x1] * fx;
            let bottom = src[y1 * sw + x0] * (1.0 - fx) + src[y1 * sw + x1] * fx;
            out.push(top * (1.0 - fy) + bottom * fy);
        }
    }
    out
}

impl Texture {
    /// The pixels of this texture at `w` by `h`: red, green and blue, a row after a row.
    pub fn pixels(&self, w: usize, h: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(w * h * 3);
        match self {
            Self::Kernel {
                code,
                params,
                c0,
                c1,
            } => {
                if let Some(rgb) = eval_kernel_rgb(code, w, h, *params, *c0, *c1) {
                    return rgb;
                }
                out.resize(w * h * 3, 0);
            }
            Self::Checker { a, b, cells } => {
                let code = "let s = floor(uv.x * p0) + floor(uv.y * p0); let odd = step(0.5, fract(s * 0.5)); vec4(mix(c0.rgb, c1.rgb, odd), 1.0)";
                if let Some(rgb) = eval_kernel_rgb(
                    code,
                    w,
                    h,
                    [*cells as f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    as_unit_rgba(*a),
                    as_unit_rgba(*b),
                ) {
                    return rgb;
                }
            }
            Self::Stripes {
                a,
                b,
                bands,
                vertical,
            } => {
                let axis = if *vertical { "uv.x" } else { "uv.y" };
                let code = format!(
                    "let odd = step(0.5, fract(floor({axis} * p0) * 0.5)); vec4(mix(c0.rgb, c1.rgb, odd), 1.0)"
                );
                if let Some(rgb) = eval_kernel_rgb(
                    &code,
                    w,
                    h,
                    [*bands as f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    as_unit_rgba(*a),
                    as_unit_rgba(*b),
                ) {
                    return rgb;
                }
            }
            Self::Gradient {
                top,
                bottom,
                horizon,
            } => {
                let (code, p) = match horizon {
                    None => (
                        "vec4(mix(c0.rgb, c1.rgb, uv.y), 1.0)",
                        [0.0f32; 8],
                    ),
                    Some(h_col) => (
                        "let hcol = vec3(p0, p1, p2); let lo = mix(c0.rgb, hcol, clamp(uv.y * 2.0, 0.0, 1.0)); let hi = mix(hcol, c1.rgb, clamp((uv.y - 0.5) * 2.0, 0.0, 1.0)); vec4(mix(lo, hi, step(0.5, uv.y)), 1.0)",
                        [
                            f32::from(h_col[0]) / 255.0,
                            f32::from(h_col[1]) / 255.0,
                            f32::from(h_col[2]) / 255.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                        ],
                    ),
                };
                if let Some(rgb) =
                    eval_kernel_rgb(code, w, h, p, as_unit_rgba(*top), as_unit_rgba(*bottom))
                {
                    return rgb;
                }
            }
            Self::Wood {
                base,
                grain,
                planks,
                seed,
            } => {
                let mut rng = Seeded(*seed);
                let planks = (*planks).max(1) as usize;
                let tone: Vec<f32> = (0..planks).map(|_| rng.between(0.86, 1.12)).collect();
                let phase: Vec<f32> = (0..planks)
                    .map(|_| rng.between(0.0, std::f64::consts::TAU))
                    .collect();
                let (xs, ys) = (linspace(0.0, 1.0, w), linspace(0.0, 1.0, h));
                let (base, grain) = (as_f32(*base), as_f32(*grain));
                let across = planks as f32;
                for y in &ys {
                    for x in &xs {
                        let plank = (x * across).floor() as usize % planks;
                        let ring =
                            ((x * across * 9.0 + (y * 7.5 + phase[plank]).sin() * 0.55) * PI).sin();
                        let fine = ((x * across * 34.0 + y * 2.0 + phase[plank]) * PI).sin() * 0.25;
                        let t = (0.5 + 0.35 * ring + fine).clamp(0.0, 1.0);
                        let mut colour = mixed(base, grain, t).map(|c| c * tone[plank]);
                        // A dark seam between planks, and joints across them, every other
                        // plank's half a length along.
                        let seam = fract(x * across);
                        if !(0.025..=0.975).contains(&seam) {
                            colour = colour.map(|c| c * 0.42);
                        }
                        if fract(y * 2.0 + (plank % 2) as f32 * 0.5) < 0.012 {
                            colour = colour.map(|c| c * 0.50);
                        }
                        out.extend(colour.map(byte));
                    }
                }
            }
            Self::Concrete {
                base,
                speck,
                tiles,
                seed,
            } => {
                let mut rng = Seeded(*seed);
                let fine: Vec<f32> = (0..w * h).map(|_| rng.normal(*speck)).collect();
                let (sw, sh) = ((w / 8).max(4), (h / 8).max(4));
                // Kept as the bytes of a grey picture, as coarse as one is.
                let small: Vec<f32> = (0..sw * sh)
                    .map(|_| f32::from(byte((rng.normal(speck * 0.7) + 0.5) * 255.0)))
                    .collect();
                let coarse = enlarged(&small, (sw, sh), (w, h));
                let (xs, ys) = (linspace(0.0, 1.0, w), linspace(0.0, 1.0, h));
                let base = as_f32(*base);
                for (row, y) in ys.iter().enumerate() {
                    for (column, x) in xs.iter().enumerate() {
                        let at = row * w + column;
                        let grain = 1.0 + fine[at] + (coarse[at].floor() / 255.0 - 0.5);
                        let mut colour = base.map(|c| c * grain);
                        let tiles = *tiles as f32;
                        if tiles > 0.0 && (fract(x * tiles) < 0.02 || fract(y * tiles) < 0.02) {
                            colour = colour.map(|c| c * 0.65);
                        }
                        out.extend(colour.map(byte));
                    }
                }
            }
            Self::Water {
                deep,
                highlight,
                seed,
            } => {
                let mut rng = Seeded(*seed);
                let turn = f64::from(PI) * 2.0;
                let (xs, ys) = (linspace(0.0, turn, w), linspace(0.0, turn, h));
                let (deep, highlight) = (as_f32(*deep), as_f32(*highlight));
                for y in &ys {
                    for x in &xs {
                        let wave = 0.45 * (y * 14.0 + (x * 3.0).sin() * 1.4).sin()
                            + 0.30 * (y * 23.0 - x * 4.0 + 1.1).sin()
                            + 0.25 * (y * 37.0 + x * 7.0 + 2.3).sin();
                        let shimmer = (0.45 + 0.45 * wave + rng.normal(0.04)).clamp(0.0, 1.0);
                        out.extend(mixed(deep, highlight, shimmer).map(byte));
                    }
                }
            }
        }
        out
    }
}

/// RGB bytes, a row after a row, as a PNG.
pub fn png_of(rgb: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, width, height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let failed = |e: png::EncodingError| EngineError::msg(format!("writing a PNG: {e}"));
    let mut writer = encoder.write_header().map_err(failed)?;
    writer.write_image_data(rgb).map_err(failed)?;
    writer.finish().map_err(failed)?;
    Ok(out)
}

/// Greyscale bytes (`width * height`), a row after a row, as an 8-bit PNG.
pub fn png_grey_of(grey: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, width, height);
    encoder.set_color(png::ColorType::Grayscale);
    encoder.set_depth(png::BitDepth::Eight);
    let failed = |e: png::EncodingError| EngineError::msg(format!("writing a PNG: {e}"));
    let mut writer = encoder.write_header().map_err(failed)?;
    writer.write_image_data(grey).map_err(failed)?;
    writer.finish().map_err(failed)?;
    Ok(out)
}

/// What `kerf scene` reads with `op: "png"`: a picture's raw bytes to write as a PNG.
#[derive(Clone, Debug, Deserialize)]
pub struct PngSpec {
    /// Raw `u8` RGB bytes, a row after a row: `width * height * 3`.
    pub rgb_path: PathBuf,
    pub width: u32,
    pub height: u32,
    /// Where the PNG is written.
    pub out: PathBuf,
}

/// Run a [`PngSpec`] whose paths are from `base_dir`, and write its PNG.
pub fn run_png_spec(spec: &PngSpec, base_dir: &Path) -> Result<TextureReport> {
    let side = 1..=MOST_PIXELS_A_SIDE;
    if !side.contains(&spec.width) || !side.contains(&spec.height) {
        return Err(EngineError::msg(format!(
            "a picture of {} by {} is not from 1 to {MOST_PIXELS_A_SIDE} pixels a side",
            spec.width, spec.height
        )));
    }
    let from = base_dir.join(&spec.rgb_path);
    let reading = |e: std::io::Error| EngineError::msg(format!("reading {}: {e}", from.display()));
    let wants = u64::from(spec.width) * u64::from(spec.height) * 3;
    // Asked of the file before it is read: one that is no picture may have no end.
    let has = std::fs::metadata(&from).map_err(reading)?.len();
    if has != wants {
        return Err(EngineError::msg(format!(
            "{} is {has} bytes, not the {wants} a picture of {} by {} has",
            from.display(),
            spec.width,
            spec.height
        )));
    }
    let rgb = std::fs::read(&from).map_err(reading)?;
    if rgb.len() as u64 != wants {
        return Err(EngineError::msg(format!(
            "{} changed while it was read",
            from.display()
        )));
    }
    let png = png_of(&rgb, spec.width, spec.height)?;
    let out = base_dir.join(&spec.out);
    std::fs::write(&out, &png)
        .map_err(|e| EngineError::msg(format!("writing {}: {e}", out.display())))?;
    Ok(TextureReport {
        out,
        width: spec.width,
        height: spec.height,
        bytes: png.len(),
    })
}

/// Run a [`TextureSpec`] whose `out` is from `base_dir`, and write its PNG.
pub fn run_texture_spec(spec: &TextureSpec, base_dir: &Path) -> Result<TextureReport> {
    let side = 1..=MOST_PIXELS_A_SIDE;
    if !side.contains(&spec.width) || !side.contains(&spec.height) {
        return Err(EngineError::msg(format!(
            "a texture of {} by {} is not from 1 to {MOST_PIXELS_A_SIDE} pixels a side",
            spec.width, spec.height
        )));
    }
    if let Texture::Concrete { speck, .. } = &spec.texture
        && !speck.is_finite()
    {
        return Err(EngineError::msg("speck is not finite".to_owned()));
    }
    let (what, count) = match &spec.texture {
        Texture::Wood { planks, .. } => ("planks", *planks),
        Texture::Concrete { tiles, .. } => ("tiles", *tiles),
        Texture::Checker { cells, .. } => ("cells", *cells),
        Texture::Stripes { bands, .. } => ("bands", *bands),
        Texture::Water { .. } | Texture::Gradient { .. } | Texture::Kernel { .. } => ("", 0),
    };
    if count.unsigned_abs() > u64::from(MOST_PIXELS_A_SIDE) {
        return Err(EngineError::msg(format!(
            "a texture of {count} {what} has more of them than the {MOST_PIXELS_A_SIDE} pixels a side can be"
        )));
    }
    let pixels = spec
        .texture
        .pixels(spec.width as usize, spec.height as usize);
    let png = png_of(&pixels, spec.width, spec.height)?;
    let out = base_dir.join(&spec.out);
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| EngineError::msg(format!("making {}: {e}", parent.display())))?;
    }
    std::fs::write(&out, &png)
        .map_err(|e| EngineError::msg(format!("writing {}: {e}", out.display())))?;
    Ok(TextureReport {
        out,
        width: spec.width,
        height: spec.height,
        bytes: png.len(),
    })
}
