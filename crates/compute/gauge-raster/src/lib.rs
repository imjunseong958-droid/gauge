//! Unified raster pixel buffers ([`FrameBuffer`]) and raster operations for Gauge's compute
//! and engine crates.
//!
//! [`FrameBuffer`] (aliased as [`Image`]) stores premultiplied RGBA in `f32` tightly packed in
//! row-major order (`w * h * 4` floats, matching `Rgba32Float`), tagged with its transfer gauge
//! ([`ColorEncoding::Linear`], [`ColorEncoding::SrgbEncoded`], or [`ColorEncoding::RawData`]). Every heavy operation is
//! row-parallel with rayon.

#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]

pub mod blur;
pub mod buffer;
pub mod ewa;
pub mod flow;
pub mod klt;
pub mod plane;
pub mod pyramid;
pub mod transfer;
pub mod volume;
pub mod zbuf;

pub use blur::{box_blur, directional_blur, gaussian_blur, radial_blur};
pub use buffer::{
    ColorEncoding, EwaFootprint, EwaParams, FrameBuffer, Landing, Placement, Yuv16Planes,
};

pub type Px = [f32; 4];

/// Unified premultiplied RGBA `f32` image buffer (alias for [`FrameBuffer`]).
pub type Image = FrameBuffer;

/// Deterministic per-pixel noise in 0..1: the coordinates and seed, each multiplied by its own
/// odd constant, folded together and run through a multiply–xorshift finaliser; the low 24 bits
/// become the fraction.
#[inline]
pub fn hash_noise(x: u32, y: u32, seed: u32) -> f32 {
    const KEYS: [u32; 3] = [0x8da6_b343, 0xd816_3841, 0xcb1a_b31f];
    const SCRAMBLE: u32 = 0x5bd1_e995;
    let folded = [x, y, seed]
        .into_iter()
        .zip(KEYS)
        .fold(0u32, |acc, (v, key)| acc ^ v.wrapping_mul(key));
    let spread = (folded ^ (folded >> 13)).wrapping_mul(SCRAMBLE);
    let low = (spread ^ (spread >> 15)) & 0x00ff_ffff;
    low as f32 * (1.0 / 16_777_216.0)
}
