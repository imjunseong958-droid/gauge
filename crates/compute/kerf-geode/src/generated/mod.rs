//! Code-generated GEODE 0003 schema and WGSL MLP kernels exported from `geode/spec.py`.
//!
//! Regenerate after changing `geode/spec.py` with:
//! `python3 -m geode.export_rust_mirror --out-dir ../industrial-kerf/crates/compute/kerf-geode/src/generated`

mod schema;

pub use schema::*;

/// Generated GEODE 0003 WGSL compute kernels (6 Level-0 residual-free MLP passes + Stage-1
/// momentum/GRU pass + Track 10/19 WKB-aligned Metriplectic SGS + Optical Clumping head).
pub const GEODE_MLP_WGSL: &str = include_str!("geode_mlp.wgsl");
