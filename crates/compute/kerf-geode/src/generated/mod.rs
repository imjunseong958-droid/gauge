//! Code-generated GEODE 3.0 schema and WGSL MLP kernels exported from `geode/spec.py`.
//!
//! Regenerate after changing `geode/spec.py` with:
//! `python3 -m geode.export_rust_mirror --out-dir ../industrial-kerf/crates/compute/kerf-geode/src/generated`

mod schema;

pub use schema::*;

/// Generated GEODE 3.0 WGSL compute kernels (6 Level-0 MLP passes + Track 10 Metriplectic SGS head).
pub const GEODE_MLP_WGSL: &str = include_str!("geode_mlp.wgsl");
