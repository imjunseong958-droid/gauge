//! The 27 layer blend modes of a video editor, drawn on premultiplied linear-light pictures.
//!
//! Normal and Dissolve mix in linear light. Every other mode is defined on display-encoded
//! values, which is what people mean by them in any editor, so its arithmetic sees straight
//! (unpremultiplied) sRGB-encoded colour and its result is decoded back to linear light. The
//! separable modes and Hue, Saturation, Color and Luminosity are those of W3C *Compositing and
//! Blending Level 1*; Linear Burn, Linear Dodge (Add), Vivid, Linear and Pin Light, Hard Mix,
//! Subtract, Divide, and Darker and Lighter Color are the common editor modes outside it.
//! Results are composited with the spec's general formula,
//! `co = cs (1 − αb) + cb (1 − αs) + αs αb B(Cb, Cs)`.

use gauge_color::{linear_to_srgb, srgb_to_linear};
use rayon::prelude::*;

use crate::image::Image;
use gauge_geom::{Affine, Rect};
use std::str::FromStr;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blend {
    Normal,
    Dissolve,
    Darken,
    Multiply,
    ColorBurn,
    LinearBurn,
    DarkerColor,
    Lighten,
    Screen,
    ColorDodge,
    LinearDodge,
    LighterColor,
    Overlay,
    SoftLight,
    HardLight,
    VividLight,
    LinearLight,
    PinLight,
    HardMix,
    Difference,
    Exclusion,
    Subtract,
    Divide,
    Hue,
    Saturation,
    Color,
    Luminosity,
}

impl Blend {
    pub const ALL: [Blend; 27] = [
        Blend::Normal,
        Blend::Dissolve,
        Blend::Darken,
        Blend::Multiply,
        Blend::ColorBurn,
        Blend::LinearBurn,
        Blend::DarkerColor,
        Blend::Lighten,
        Blend::Screen,
        Blend::ColorDodge,
        Blend::LinearDodge,
        Blend::LighterColor,
        Blend::Overlay,
        Blend::SoftLight,
        Blend::HardLight,
        Blend::VividLight,
        Blend::LinearLight,
        Blend::PinLight,
        Blend::HardMix,
        Blend::Difference,
        Blend::Exclusion,
        Blend::Subtract,
        Blend::Divide,
        Blend::Hue,
        Blend::Saturation,
        Blend::Color,
        Blend::Luminosity,
    ];

    /// The name a clip's `blend` property gives the mode.
    pub fn name(self) -> &'static str {
        match self {
            Blend::Normal => "normal",
            Blend::Dissolve => "dissolve",
            Blend::Darken => "darken",
            Blend::Multiply => "multiply",
            Blend::ColorBurn => "color-burn",
            Blend::LinearBurn => "linear-burn",
            Blend::DarkerColor => "darker-color",
            Blend::Lighten => "lighten",
            Blend::Screen => "screen",
            Blend::ColorDodge => "color-dodge",
            Blend::LinearDodge => "add",
            Blend::LighterColor => "lighter-color",
            Blend::Overlay => "overlay",
            Blend::SoftLight => "soft-light",
            Blend::HardLight => "hard-light",
            Blend::VividLight => "vivid-light",
            Blend::LinearLight => "linear-light",
            Blend::PinLight => "pin-light",
            Blend::HardMix => "hard-mix",
            Blend::Difference => "difference",
            Blend::Exclusion => "exclusion",
            Blend::Subtract => "subtract",
            Blend::Divide => "divide",
            Blend::Hue => "hue",
            Blend::Saturation => "saturation",
            Blend::Color => "color",
            Blend::Luminosity => "luminosity",
        }
    }
}

impl FromStr for Blend {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, String> {
        Self::ALL
            .into_iter()
            .find(|mode| mode.name() == name)
            .ok_or_else(|| format!("no blend mode `{name}`"))
    }
}

/// One channel of a separable mode, from the backdrop's value `b` and the source's `s`, both
/// straight and display-encoded. Normal and Dissolve, and the modes that are not separable,
/// give the source.
#[inline]
fn channel(mode: Blend, b: f32, s: f32) -> f32 {
    use Blend as B;
    match mode {
        B::Darken => b.min(s),
        B::Lighten => b.max(s),
        B::Multiply => b * s,
        B::Screen => screen(b, s),
        B::ColorBurn => burn(b, s),
        B::ColorDodge => dodge(b, s),
        B::LinearBurn => (b + s - 1.0).max(0.0),
        B::LinearDodge => (b + s).min(1.0),
        B::Overlay => hard_light(s, b),
        B::HardLight => hard_light(b, s),
        B::SoftLight => soft_light(b, s),
        B::VividLight => vivid_light(b, s),
        B::LinearLight => (b + 2.0 * s - 1.0).clamp(0.0, 1.0),
        B::PinLight => pin_light(b, s),
        B::HardMix => {
            if vivid_light(b, s) >= 0.5 {
                1.0
            } else {
                0.0
            }
        }
        B::Difference => f32::abs(b - s),
        B::Exclusion => {
            let twice_product = 2.0 * b * s;
            b + s - twice_product
        }
        B::Subtract => f32::max(b - s, 0.0),
        B::Divide => divide(b, s),
        _ => s,
    }
}

/// `1 − (1 − b)(1 − s)`, as `b + s − b s`.
#[inline]
fn screen(b: f32, s: f32) -> f32 {
    b + s - b * s
}

/// Darkens `b` by `s`: `1 − (1 − b) / s`, at least 0, with white backdrops kept and black
/// sources black.
#[inline]
fn burn(b: f32, s: f32) -> f32 {
    if b >= 1.0 {
        return 1.0;
    }
    if s <= 0.0 {
        return 0.0;
    }
    1.0 - f32::min((1.0 - b) / s, 1.0)
}

/// Brightens `b` by `s`: `b / (1 − s)`, at most 1, with black backdrops kept and white
/// sources white.
#[inline]
fn dodge(b: f32, s: f32) -> f32 {
    if b <= 0.0 {
        return 0.0;
    }
    if s >= 1.0 {
        return 1.0;
    }
    f32::min(b / (1.0 - s), 1.0)
}

/// Multiply by twice a dark source, screen with twice a light one less one. Overlay is this
/// with backdrop and source swapped.
#[inline]
fn hard_light(b: f32, s: f32) -> f32 {
    let twice = 2.0 * s;
    if s <= 0.5 {
        b * 2.0 * s
    } else {
        screen(b, twice - 1.0)
    }
}

/// The spec's soft light: a dark source pulls `b` toward 0 by `(1 − 2s) b (1 − b)`, a light one
/// toward `D(b)`, a cubic below a quarter and the square root above it.
#[inline]
fn soft_light(b: f32, s: f32) -> f32 {
    let twice = 2.0 * s;
    if s <= 0.5 {
        let pull = (1.0 - twice) * b;
        return b - pull * (1.0 - b);
    }
    let toward = if b <= 0.25 {
        // 16b³ − 12b² + 4b, by Horner.
        ((16.0 * b - 12.0) * b + 4.0) * b
    } else {
        b.sqrt()
    };
    b + (twice - 1.0) * (toward - b)
}

/// Burn by twice a dark source, dodge by twice a light one less one.
#[inline]
fn vivid_light(b: f32, s: f32) -> f32 {
    let twice = 2.0 * s;
    if s <= 0.5 {
        burn(b, twice)
    } else {
        dodge(b, twice - 1.0)
    }
}

/// Darken with twice a dark source, lighten with twice a light one less one.
#[inline]
fn pin_light(b: f32, s: f32) -> f32 {
    let twice = 2.0 * s;
    if s <= 0.5 {
        b.min(twice)
    } else {
        b.max(twice - 1.0)
    }
}

/// `b / s`, at most 1, and white where the source is black.
#[inline]
fn divide(b: f32, s: f32) -> f32 {
    if s <= 0.0 {
        1.0
    } else {
        (b / s).min(1.0)
    }
}

/// The weights of the spec's luminosity (Rec. 601 luma).
const LUMA: [f32; 3] = [0.3, 0.59, 0.11];

#[inline]
fn luma([r, g, b]: [f32; 3]) -> f32 {
    LUMA[0] * r + LUMA[1] * g + LUMA[2] * b
}

fn lowest([r, g, b]: [f32; 3]) -> f32 {
    r.min(g).min(b)
}

fn highest([r, g, b]: [f32; 3]) -> f32 {
    r.max(g).max(b)
}

/// How far apart its channels spread: the spec's saturation.
fn chroma(c: [f32; 3]) -> f32 {
    highest(c) - lowest(c)
}

/// Brings a colour whose channels left [0, 1] back in toward its own luma, keeping the luma
/// (the spec's ClipColor), with the divisions kept off zero.
fn into_gamut(c: [f32; 3]) -> [f32; 3] {
    let l = luma(c);
    let (below, above) = (lowest(c), highest(c));
    let mut out = c;
    if below < 0.0 {
        let reach = (l - below).max(1e-6);
        out = out.map(|v| l + (v - l) * l / reach);
    }
    if above > 1.0 {
        let reach = (above - l).max(1e-6);
        out = out.map(|v| l + (v - l) * (1.0 - l) / reach);
    }
    out
}

/// `c` shifted to luma `l`, then brought into gamut (the spec's SetLum).
fn with_luma(c: [f32; 3], l: f32) -> [f32; 3] {
    let shift = l - luma(c);
    into_gamut(c.map(|v| v + shift))
}

/// `c` with its spread set to `spread`, its lowest channel at 0 and the others in proportion
/// (the spec's SetSat); grey stays black.
fn with_chroma(c: [f32; 3], spread: f32) -> [f32; 3] {
    let (floor, range) = (lowest(c), chroma(c));
    if range <= 1e-6 {
        return [0.0; 3];
    }
    c.map(|v| (v - floor) * spread / range)
}

/// The mode's B(Cb, Cs) on straight, display-encoded colour: `b` the backdrop, `s` the source.
pub fn blend_rgb(mode: Blend, b: [f32; 3], s: [f32; 3]) -> [f32; 3] {
    match mode {
        Blend::Hue => with_luma(with_chroma(s, chroma(b)), luma(b)),
        Blend::Saturation => with_luma(with_chroma(b, chroma(s)), luma(b)),
        Blend::Color => with_luma(s, luma(b)),
        Blend::Luminosity => with_luma(b, luma(s)),
        Blend::DarkerColor if luma(b) > luma(s) => s,
        Blend::LighterColor if luma(b) < luma(s) => s,
        Blend::DarkerColor | Blend::LighterColor => b,
        _ => std::array::from_fn(|k| channel(mode, b[k], s[k])),
    }
}

/// Dissolve's threshold at pixel (`x`, `y`): a fixed hash of the place, in [0, 1) in steps of
/// 2⁻²⁴. Where a layer's alpha is above it the pixel shows, opaque.
fn dissolve_threshold(x: usize, y: usize) -> f32 {
    // Odd 64-bit multipliers: 2⁶⁴ over the golden ratio across, and two of the well-known
    // 64-bit mixing constants down and to stir.
    const ACROSS: u64 = 0x9E37_79B9_7F4A_7C15;
    const DOWN: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const STIR: u64 = 0xBF58_476D_1CE4_E5B9;
    const STEP: f32 = 1.0 / 16_777_216.0;
    let seed = (x as u64).wrapping_mul(ACROSS) ^ (y as u64).wrapping_mul(DOWN);
    let stirred = (seed ^ (seed >> 31)).wrapping_mul(STIR);
    let mixed = stirred ^ (stirred >> 29);
    // The top 24 bits, which an f32 holds exactly.
    (mixed >> 40) as f32 * STEP
}

/// Composite `src` over `dst`, the two the same size, with `opacity` and `mode`.
pub fn composite(dst: &mut Image, src: &Image, opacity: f32, mode: Blend) {
    debug_assert!(
        dst.w == src.w && dst.h == src.h,
        "composite takes two pictures of one size"
    );
    composite_at(dst, src, 0, 0, opacity, mode);
}

/// [`composite`] for a `src` that is only a rectangle of its layer, with its top-left corner at
/// (`x0`, `y0`) of `dst`. The rest of the layer is transparent, which leaves `dst` as it is, so only
/// the rectangle is visited; its pixels are mixed exactly as [`composite`] mixes them (the dissolve
/// pattern follows the pixel's place in `dst`). The part of the rectangle outside `dst` is ignored.
pub fn composite_at(dst: &mut Image, src: &Image, x0: usize, y0: usize, opacity: f32, mode: Blend) {
    let columns = src.w.min(dst.w.saturating_sub(x0));
    let rows = src.h.min(dst.h.saturating_sub(y0));
    let src_whole = src.px.len() == src.w * src.h * 4;
    if columns == 0 || rows == 0 || !src_whole {
        return;
    }
    let dst_row = dst.w * 4;
    let src_row = src.w * 4;
    dst.px
        .par_chunks_mut(dst_row)
        .skip(y0)
        .take(rows)
        .zip(src.px.par_chunks(src_row))
        .enumerate()
        .for_each(|(dy, (into, from))| {
            let pixels = into[x0 * 4..].as_chunks_mut::<4>().0;
            let samples = from.as_chunks::<4>().0;
            for (dx, (pixel, sample)) in pixels.iter_mut().zip(samples).take(columns).enumerate() {
                mix(pixel, sample.map(|v| v * opacity), x0 + dx, y0 + dy, mode);
            }
        });
}

/// `src` placed through `m` (its pixels to `dst`'s), cropped to `rect` of it, composited over `dst`
/// with `opacity` and `mode` in one pass: [`Image::transformed_within`] then [`composite`], without
/// the picture between them.
pub fn composite_placed(
    dst: &mut Image,
    src: &Image,
    m: &Affine,
    rect: Rect,
    opacity: f32,
    mode: Blend,
) {
    let (w, h) = (dst.w, dst.h);
    let Some(placement) = src.placement(w, h, m, rect) else {
        return;
    };
    dst.px
        .par_chunks_mut(w * 4)
        .enumerate()
        .skip(placement.at.rows.start)
        .take(placement.at.rows.len())
        .for_each(|(y, row)| {
            for x in placement.at.columns.clone() {
                if let Some(sample) = placement.sample(x, y) {
                    mix(
                        &mut row[x * 4..x * 4 + 4],
                        sample.map(|value| value * opacity),
                        x,
                        y,
                        mode,
                    );
                }
            }
        });
}

/// `src` placed through `m` using mip-assisted anisotropic Heckbert EWA (`G = J^T J`), matching
/// `gauge_gpu::Frame::composite_ewa` bit-for-bit at unit/magnifying scale and eliminating moiré
/// under anisotropic or multi-level minification.
pub fn composite_placed_ewa(
    dst: &mut Image,
    src: &Image,
    m: &Affine,
    rect: Rect,
    opacity: f32,
    mode: Blend,
) {
    let (w, h) = (dst.w, dst.h);
    let Some(placement) = src.placement_ewa(w, h, m, rect) else {
        return;
    };
    let ewa = placement.ewa_params();
    dst.px
        .par_chunks_mut(w * 4)
        .enumerate()
        .skip(placement.at.rows.start)
        .take(placement.at.rows.len())
        .for_each(|(y, row)| {
            for x in placement.at.columns.clone() {
                if let Some(sample) = placement.sample_ewa(x, y, &ewa) {
                    mix(
                        &mut row[x * 4..x * 4 + 4],
                        sample.map(|value| value * opacity),
                        x,
                        y,
                        mode,
                    );
                }
            }
        });
}

/// `src` placed through each of `places`, cropped to `rect` of it, and the pictures that makes
/// averaged, as a picture moving while a shutter is open is seen, composited over `dst` with
/// `opacity` and `mode`.
pub fn composite_smeared(
    dst: &mut Image,
    src: &Image,
    places: &[Affine],
    rect: Rect,
    opacity: f32,
    mode: Blend,
) {
    let (w, h) = (dst.w, dst.h);
    let mut smeared = Image::new(w, h);
    let share = 1.0 / places.len().max(1) as f32;
    for m in places {
        let Some(placement) = src.placement(w, h, m, rect) else {
            continue;
        };
        smeared
            .px
            .par_chunks_mut(w * 4)
            .enumerate()
            .skip(placement.at.rows.start)
            .take(placement.at.rows.len())
            .for_each(|(y, row)| {
                for x in placement.at.columns.clone() {
                    if let Some(sample) = placement.sample(x, y) {
                        for (value, sample) in row[x * 4..x * 4 + 4].iter_mut().zip(sample) {
                            *value += sample * share;
                        }
                    }
                }
            });
    }
    composite(dst, &smeared, opacity, mode);
}

/// Mix the premultiplied colour `sp`, its opacity already applied, into the pixel `d` at
/// (`x`, `y`).
///
/// Normal, Dissolve (once the pixel is let through, opaque), and any mode over a transparent
/// backdrop are plain source-over. The other modes unpremultiply both sides, blend them
/// display-encoded, and composite the decoded result by the general formula.
#[inline]
pub fn mix(d: &mut [f32], mut sp: [f32; 4], x: usize, y: usize, mode: Blend) {
    let alpha = sp[3];
    if alpha <= 0.0 {
        return;
    }
    let source_over = match mode {
        Blend::Normal => true,
        Blend::Dissolve => {
            if dissolve_threshold(x, y) >= alpha {
                return;
            }
            sp = sp.map(|v| v / alpha);
            sp[3] = 1.0;
            true
        }
        _ => false,
    };
    let backdrop = d[3];
    if source_over || backdrop <= 0.0 {
        let shows_through = 1.0 - sp[3];
        for (out, add) in d[..4].iter_mut().zip(sp) {
            *out = add + *out * shows_through;
        }
        return;
    }
    let encoded = |px: &[f32], a: f32| [px[0] / a, px[1] / a, px[2] / a].map(linear_to_srgb);
    let blended = blend_rgb(mode, encoded(d, backdrop), encoded(&sp, alpha));
    let (source_alone, backdrop_alone) = (1.0 - backdrop, 1.0 - alpha);
    let overlap = alpha * backdrop;
    for k in 0..3 {
        let decoded = srgb_to_linear(blended[k].clamp(0.0, 1.0));
        d[k] = sp[k] * source_alone + d[k] * backdrop_alone + overlap * decoded;
    }
    d[3] = alpha + backdrop - overlap;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placed_composites_match_transforming_first() {
        let mut src = Image::new(6, 4);
        for (i, v) in src.px.iter_mut().enumerate() {
            *v = (i % 7) as f32 / 8.0;
        }
        let m = Affine::motion(
            gauge_geom::Vec2::new(5.0, 4.0),
            gauge_geom::Vec2::new(1.3, 0.9),
            17.0,
            gauge_geom::Vec2::new(3.0, 2.0),
        );
        let rect = Rect::new(0.5, 0.0, 5.0, 4.0);
        for mode in [Blend::Normal, Blend::Screen] {
            let mut a = Image::filled(10, 8, [0.2, 0.1, 0.4, 1.0]);
            let mut b = a.clone();
            composite(&mut a, &src.transformed_within(10, 8, &m, rect), 0.7, mode);
            composite_placed(&mut b, &src, &m, rect, 0.7, mode);
            for (x, y) in a.px.iter().zip(&b.px) {
                assert!((x - y).abs() < 1e-6, "{mode:?}");
            }
        }
    }

    #[test]
    fn names_read_back() {
        for mode in Blend::ALL {
            assert_eq!(mode.name().parse::<Blend>(), Ok(mode));
        }
    }

    #[test]
    fn all_modes_stay_in_range() {
        let backdrop = [0.3, 0.1, 0.7, 1.0];
        let layer = Image::filled(4, 4, [0.4, 0.4, 0.1, 0.8]);
        for mode in Blend::ALL {
            let mut out = Image::filled(4, 4, backdrop);
            composite(&mut out, &layer, 0.9, mode);
            let stray = out
                .px
                .iter()
                .find(|v| !(v.is_finite() && (-1e-5..=1.0001).contains(*v)));
            assert!(stray.is_none(), "{mode:?} gave {stray:?}");
        }
    }

    #[test]
    fn placed_ewa_matches_unit_scale_and_suppresses_anisotropic_moire() {
        // 1. At unit/magnifying scale, `composite_placed_ewa` matches `composite_placed` bit-identically.
        let mut src = Image::new(24, 16);
        for y in 0..src.h {
            for x in 0..src.w {
                let r = x as f32 / src.w as f32;
                let g = y as f32 / src.h as f32;
                let i = (y * src.w + x) * 4;
                src.px[i..i + 4].copy_from_slice(&[r * 0.8, g * 0.8, 0.25, 0.8]);
            }
        }
        let rect = Rect::new(0.0, 0.0, src.w as f64, src.h as f64);
        let m_unit = Affine::motion(
            gauge_geom::Vec2::new(12.5, 9.25),
            gauge_geom::Vec2::new(1.0, 1.0),
            20.0,
            gauge_geom::Vec2::new(0.0, 0.0),
        );
        let mut a = Image::filled(40, 30, [0.1, 0.2, 0.3, 1.0]);
        let mut b = a.clone();
        composite_placed(&mut a, &src, &m_unit, rect, 0.75, Blend::Normal);
        composite_placed_ewa(&mut b, &src, &m_unit, rect, 0.75, Blend::Normal);
        assert_eq!(a.px, b.px, "unit-scale EWA must match composite_placed");

        // 2. Under 4.37x horizontal minification (scale_x = 1/4.37, scale_y = 1.0):
        //    (a) Vertical 1-px stripes (aliased axis) are filtered cleanly to DC 0.5 with tiny variance.
        //    (b) Horizontal 1-px stripes (unscaled Y axis) stay razor-sharp under EWA (contrast > 0.95),
        //        whereas isotropic mipmapping in `composite_placed` blurs them out (contrast < 0.1).
        let (sw, sh) = (128, 32);
        let mut v_stripes = Image::new(sw, sh);
        let mut h_stripes = Image::new(sw, sh);
        for y in 0..sh {
            for x in 0..sw {
                let i = (y * sw + x) * 4;
                let vv = if x % 2 == 0 { 1.0 } else { 0.0 };
                let hv = if y % 2 == 0 { 1.0 } else { 0.0 };
                v_stripes.px[i..i + 4].copy_from_slice(&[vv, vv, vv, 1.0]);
                h_stripes.px[i..i + 4].copy_from_slice(&[hv, hv, hv, 1.0]);
            }
        }
        let m_min = Affine::scale(1.0 / 4.37, 1.0);
        let full = Rect::new(0.0, 0.0, sw as f64, sh as f64);
        let mut ewa_v = Image::new(32, sh);
        composite_placed_ewa(&mut ewa_v, &v_stripes, &m_min, full, 1.0, Blend::Normal);
        let mut vals = Vec::new();
        for y in 4..(sh - 4) {
            for x in 3..24 {
                vals.push(ewa_v.px[(y * ewa_v.w + x) * 4]);
            }
        }
        let ewa_mean = vals.iter().sum::<f32>() / vals.len() as f32;
        let ewa_var = vals.iter().map(|v| (v - ewa_mean).powi(2)).sum::<f32>() / vals.len() as f32;
        assert!(
            (ewa_mean - 0.5).abs() < 0.03 && ewa_var < 2e-3,
            "EWA failed to suppress horizontal moiré: mean={ewa_mean} var={ewa_var:.5}"
        );

        let mut iso_h = Image::new(32, sh);
        let mut ewa_h = Image::new(32, sh);
        composite_placed(&mut iso_h, &h_stripes, &m_min, full, 1.0, Blend::Normal);
        composite_placed_ewa(&mut ewa_h, &h_stripes, &m_min, full, 1.0, Blend::Normal);
        let y_contrast = |img: &Image| {
            let even = img.px[(8 * img.w + 10) * 4];
            let odd = img.px[(9 * img.w + 10) * 4];
            (even - odd).abs()
        };
        assert!(
            y_contrast(&ewa_h) > 0.95 && y_contrast(&iso_h) < 0.1,
            "expected EWA to preserve unscaled Y sharpness vs isotropic mip blur: ewa={} iso={}",
            y_contrast(&ewa_h),
            y_contrast(&iso_h)
        );
    }
}
