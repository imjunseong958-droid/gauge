//! gauge-compose's integration tests, one test binary: each former test file is a module, so the compositor and wgpu link once.

mod bounce;
mod catalog_cost;
mod depth_gpu;
mod frame_cache;
mod frame_key;
mod gpu;
mod hdr;
mod kernel;
mod passes;
