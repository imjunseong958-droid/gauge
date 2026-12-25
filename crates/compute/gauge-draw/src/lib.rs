//! Gauge's drawing.
//!
//! Pictures are worked on as premultiplied RGBA in linear light, in
//! floating point ([`Image`]): media decode to sRGB-encoded bytes, which
//! [`Image::from_rgba8`] takes into linear light, and a finished frame goes
//! back to bytes with [`Image::to_rgba8_over_black`]. A dissolve or a blur in linear light
//! mixes light as a camera would; the blend modes other than normal, and
//! color corrections written for encoded values, convert around their
//! arithmetic.
//!
//! - [`Image`]: sampling, resampling through an [`Affine`], mixing.
//! - [`blend`]: the 27 layer blend modes of a video editor.
//! - [`effect`]: how an area's effect runs on a clip's picture.
//! - [`mask`]: a clip's masks as coverage, from the distance to each
//!   outline.
//! - `text` (feature `text`): titles and captions, laid out and drawn by
//!   `gauge-text`.

pub mod blend;
pub mod color;
pub mod effect;
pub mod image;
pub mod mask;
pub mod source;
#[cfg(feature = "text")]
pub mod text;

pub use blend::Blend;
pub use gauge_geom::{Affine, Affine3, Rect, Vec2};
pub use image::{ColorEncoding, FrameBuffer, Image, Landing};
