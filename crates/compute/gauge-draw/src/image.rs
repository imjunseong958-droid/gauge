//! The working picture: premultiplied linear-light RGBA in floating point,
//! row by row, backed by the unified [`gauge_raster::FrameBuffer`].

pub use gauge_raster::{ColorEncoding, EwaParams, FrameBuffer, Image, Landing, Placement};
