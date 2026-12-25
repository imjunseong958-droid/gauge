//! Gauge's colour science.
//!
//! Pictures are composited as premultiplied, linear-light `f32` RGBA in the sequence's working
//! space (BT.709 primaries unless the sequence says otherwise), and every decoded frame says how
//! its signal is encoded, so each conversion is spelled out rather than implied. This crate holds
//! the pieces for that: Y'CbCr coefficients and the SDR/HDR transfer functions (here), camera log
//! curves ([`log`]), primaries and source colour spaces ([`spaces`]), colour-managed input and
//! output with tone and gamut mapping ([`transform`]), the signal colour correctors grade in
//! ([`grade`]), and LUT files ([`lut`]).

#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::unimplemented,
        clippy::todo,
        clippy::unreachable
    )
)]

use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

pub mod grade;
pub mod log;
pub mod lut;
pub mod spaces;
pub mod transform;

pub use crate::{
    grade::GradeSpace,
    lut::{Lut, Lut1d, Lut3d, LutFormat},
    spaces::{ColorPipeline, ColorSpace, Curve, Gamut, WorkingSpace},
    transform::{
        DecodeTable, HdrOutput, InputStages, InputTransform, ToneMap, REFERENCE_WHITE_NITS,
    },
};

/// Which standard's luma coefficients turn R'G'B' into Y'CbCr and back.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Matrix {
    Bt601,
    #[default]
    Bt709,
    Bt2020Ncl,
}

impl Matrix {
    /// The red and blue luma weights `(Kr, Kb)`; green's is whatever is left of 1.
    pub fn kr_kb(self) -> (f32, f32) {
        // BT.601-7, BT.709-6 and BT.2020-2 (non-constant luminance) respectively.
        match self {
            Self::Bt601 => (0.299, 0.114),
            Self::Bt709 => (0.2126, 0.0722),
            Self::Bt2020Ncl => (0.2627, 0.0593),
        }
    }
}

/// Whether integer code values span the whole word or the "video" footroom/headroom range.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Range {
    /// Video range: 16–235 for 8-bit luma.
    #[default]
    Limited,
    Full,
}

/// R'G'B' (non-linear) to Y'CbCr with Y' in 0..1 and the chroma pair centred on 0.
#[inline]
pub fn rgb_to_ycbcr(red: f32, green: f32, blue: f32, coefficients: Matrix) -> [f32; 3] {
    let (wr, wb) = coefficients.kr_kb();
    let wg = 1.0 - wr - wb;
    let luma = wr * red + wg * green + wb * blue;
    let cb_scale = 2.0 * (1.0 - wb);
    let cr_scale = 2.0 * (1.0 - wr);
    [luma, (blue - luma) / cb_scale, (red - luma) / cr_scale]
}

/// IEC 61966-2-1 sRGB decoding: an encoded value to linear light.
#[inline]
pub fn srgb_to_linear(encoded: f32) -> f32 {
    let on_toe = encoded <= 0.04045;
    if on_toe {
        return encoded / 12.92;
    }
    let shifted = (encoded + 0.055) / 1.055;
    shifted.powf(2.4)
}

/// IEC 61966-2-1 sRGB encoding: linear light to an encoded value.
#[inline]
pub fn linear_to_srgb(light: f32) -> f32 {
    let on_toe = light <= 0.003_130_8;
    if on_toe {
        return light * 12.92;
    }
    let curved = light.powf(1.0 / 2.4);
    1.055 * curved - 0.055
}

// SMPTE ST 2084 constants, as published (m1 = 2610/16384, m2 = 2523/4096·128, c1 = 3424/4096,
// c2 = 2413/4096·32, c3 = 2392/4096·32).
const ST2084_M1: f32 = 0.159_301_76;
const ST2084_M2: f32 = 78.84375;
const ST2084_C1: f32 = 0.835_937_5;
const ST2084_C2: f32 = 18.851_563;
const ST2084_C3: f32 = 18.6875;

/// SMPTE ST 2084 (PQ) EOTF. The result is display light relative to 10 000 cd/m² (= 1.0).
pub fn pq_eotf(signal: f32) -> f32 {
    let root = signal.max(0.0).powf(1.0 / ST2084_M2);
    let numerator = (root - ST2084_C1).max(0.0);
    let denominator = ST2084_C2 - ST2084_C3 * root;
    (numerator / denominator).powf(1.0 / ST2084_M1)
}

/// The inverse of [`pq_eotf`]: light relative to 10 000 cd/m² back to the PQ signal.
pub fn pq_inverse_eotf(light: f32) -> f32 {
    let lp = light.max(0.0).powf(ST2084_M1);
    let ratio = (ST2084_C1 + ST2084_C2 * lp) / (1.0 + ST2084_C3 * lp);
    ratio.powf(ST2084_M2)
}

// ARIB STD-B67 / ITU-R BT.2100 HLG constants a, b, c.
const ARIB_A: f32 = 0.178_832_77;
const ARIB_B: f32 = 0.284_668_92;
const ARIB_C: f32 = 0.559_910_7;

/// HLG OETF (BT.2100): normalised scene light to signal; square root below 1/12, log above.
pub fn hlg_oetf(scene: f32) -> f32 {
    if scene > 1.0 / 12.0 || scene.is_nan() {
        let scaled = 12.0 * scene - ARIB_B;
        return ARIB_A * scaled.ln() + ARIB_C;
    }
    (3.0 * scene.max(0.0)).sqrt()
}

/// The inverse of [`hlg_oetf`]: signal back to normalised scene light.
pub fn hlg_inverse_oetf(signal: f32) -> f32 {
    if signal > 0.5 || signal.is_nan() {
        let grown = ((signal - ARIB_C) / ARIB_A).exp();
        return (grown + ARIB_B) / 12.0;
    }
    signal * signal / 3.0
}

/// Linear light for each of the 256 sRGB-encoded 8-bit codes, built on first use.
pub fn srgb_u8_to_linear_table() -> &'static [f32; 256] {
    static CODES_TO_LIGHT: OnceLock<[f32; 256]> = OnceLock::new();
    CODES_TO_LIGHT.get_or_init(|| {
        let mut out = [0.0f32; 256];
        for (code, slot) in out.iter_mut().enumerate() {
            *slot = srgb_to_linear(code as f32 / 255.0);
        }
        out
    })
}

/// BT.709 luma weights, red, green, blue.
const WEIGHTS_709: [f32; 3] = [0.2126, 0.7152, 0.0722];

/// Weighted BT.709 sum of an RGB triple (luminance if linear, luma if encoded).
#[inline]
pub fn luma709(red: f32, green: f32, blue: f32) -> f32 {
    let [wr, wg, wb] = WEIGHTS_709;
    wr * red + wg * green + wb * blue
}

/// RGB in 0..1 to hue, saturation, lightness, all in 0..1.
pub fn rgb_to_hsl(red: f32, green: f32, blue: f32) -> [f32; 3] {
    let hi = red.max(green).max(blue);
    let lo = red.min(green).min(blue);
    let lightness = (hi + lo) / 2.0;
    let chroma = hi - lo;
    if chroma.abs() < 1e-7 {
        // grey: hue and saturation are meaningless, report them as 0
        return [0.0, 0.0, lightness];
    }
    let saturation = if lightness > 0.5 {
        chroma / (2.0 - hi - lo)
    } else {
        chroma / (hi + lo)
    };
    // the hue sextant, measured from whichever primary is largest
    let sextant = if hi == red {
        let wrap = if green < blue { 6.0 } else { 0.0 };
        (green - blue) / chroma + wrap
    } else if hi == green {
        (blue - red) / chroma + 2.0
    } else {
        (red - green) / chroma + 4.0
    };
    [sextant / 6.0, saturation, lightness]
}

/// Hue, saturation, lightness (0..1 each) back to RGB.
pub fn hsl_to_rgb(hue: f32, saturation: f32, lightness: f32) -> [f32; 3] {
    if saturation <= 0.0 {
        return [lightness; 3];
    }
    let upper = if lightness < 0.5 {
        lightness * (1.0 + saturation)
    } else {
        lightness + saturation - lightness * saturation
    };
    let lower = 2.0 * lightness - upper;
    let third = 1.0 / 3.0;
    [
        hue_ramp(lower, upper, hue + third),
        hue_ramp(lower, upper, hue),
        hue_ramp(lower, upper, hue - third),
    ]
}

/// One channel of [`hsl_to_rgb`]: a trapezoid over the hue circle that rises during the first
/// sixth, stays at `upper` until one half, falls until two thirds and stays at `lower` after.
fn hue_ramp(lower: f32, upper: f32, hue: f32) -> f32 {
    let t = hue.rem_euclid(1.0);
    let span = upper - lower;
    const TWO_THIRDS: f32 = 2.0 / 3.0;
    if t < 1.0 / 6.0 {
        lower + span * 6.0 * t
    } else if t < 0.5 {
        upper
    } else if t < TWO_THIRDS {
        lower + span * (TWO_THIRDS - t) * 6.0
    } else {
        lower
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hsl_roundtrip() {
        let rgb = [0.2f32, 0.6, 0.9];
        let [h, s, l] = rgb_to_hsl(rgb[0], rgb[1], rgb[2]);
        let again = hsl_to_rgb(h, s, l);
        for (want, got) in rgb.into_iter().zip(again) {
            assert!((want - got).abs() < 1e-5);
        }
    }
}
