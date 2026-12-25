//! FFmpeg process supervision, hardware encoder probing, media indexing, and proxy generation.

pub mod encoder;
pub mod error;
pub mod ffmpeg_encode;
pub mod media;
pub mod process;
pub mod said;

pub use error::{EngineError, Result};
