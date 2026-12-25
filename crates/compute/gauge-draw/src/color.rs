//! Transfer between the sRGB-encoded bytes media decode to and the linear
//! light pictures are worked on in.
//!
//! Re-exported from [`gauge_raster::transfer`] so every crate shares the exact
//! same lookup tables.

pub use gauge_raster::transfer::{
    decode_table, encode, linear_to_srgb, srgb_to_linear, to_encoded, to_linear,
};
