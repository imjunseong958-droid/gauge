//! Gauge's text engine (layer L1): from a string and its styles to positioned glyphs and coverage.
//!
//! - [`fonts`]: the font database. The bundled OFL fonts (Inter, JetBrains Mono, Noto Serif) and
//!   whatever [`fonts::FontSource`]s find (the system font folders on
//!   native platforms; on the web, only font data the host registers). Families and styles are
//!   resolved by family, face name or weight, with synthetic bold and italic where a face is
//!   missing, and each cluster falls back to bundled and installed faces in turn,
//!   colour emoji faces first for emoji.
//! - [`mod@layout`]: shaping with harfrust (kerning, ligatures, complex scripts), bidirectional
//!   text, line breaking, paragraph layout, per-character style runs, carets and hit testing;
//!   results are cached.
//! - [`raster`]: Gauge's own anti-aliased path filler, whose coverage is linear so that it blends
//!   correctly in linear light, and vector shapes.
//! - [`render`]: glyph outlines and a cache of glyph masks at sub-pixel positions, used to draw a
//!   layout under any affine transform.
//! - [`mask`]: strokes outside, across or inside the edge, from a Euclidean distance transform.
//! - [`color`]: colour glyphs (emoji): `COLR` v0/v1 layers and `CBDT` / `sbix` PNG bitmaps.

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

pub mod color;
pub mod fonts;
pub mod layout;
pub mod mask;
pub mod raster;
pub mod render;
pub mod sfnt;

pub use fonts::{families, resolve, FaceId, Resolved};
pub use layout::{
    layout, layout_rich, measure, Align, Caps, Glyph, Layout, Line, ParagraphStyle, StyleRun,
    TextStyle,
};
pub use raster::{Mask, Path, Xform};
