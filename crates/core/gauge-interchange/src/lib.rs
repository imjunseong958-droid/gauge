//! Layer-P 3D, physics, volumetric, and HDR film-pipeline interchange for GAUGE:
//! OpenUSD (`.usda`), URDF, MuJoCo MJCF, OpenEXR (`.exr`), and GVDB sparse volumes (`.gvdb`).
//!
//! Legacy NLE timeline interchange formats (OpenTimelineIO `.otio`, Final Cut Pro XML `.fcpxml`)
//! have been retired in favor of the unified `World + ControlAnnotation + Flicks` model.

pub mod exr;
pub mod gvdb;
mod mjcf;
pub mod urdf;
pub mod usd;
mod usd_physics;

pub use mjcf::{
    read_mjcf, read_mjcf_file, MjcfActuator, MjcfActuatorKind, MjcfModel, MjcfPlane,
    MjcfSpatialTendon,
};

use std::fmt;
use std::path::Path;

#[derive(Debug)]
pub struct InterchangeError {
    pub code: InterchangeCode,
    pub message: String,
}

impl InterchangeError {
    pub(crate) fn new(code: InterchangeCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

/// Which failure an [`InterchangeError`] is. Its name ([`InterchangeCode::as_str`]) is what
/// the error prints before its message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InterchangeCode {
    InputInvalid,
    IoFailed,
    OutputInvalid,
    PathInvalid,
    ProjectInvalid,
}

impl InterchangeCode {
    // Two codes with one name would be two arms the same.
    #[deny(clippy::match_same_arms)]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::InputInvalid => "INTERCHANGE_INPUT_INVALID",
            Self::IoFailed => "INTERCHANGE_IO_FAILED",
            Self::OutputInvalid => "INTERCHANGE_OUTPUT_INVALID",
            Self::PathInvalid => "INTERCHANGE_PATH_INVALID",
            Self::ProjectInvalid => "INTERCHANGE_PROJECT_INVALID",
        }
    }
}

impl fmt::Display for InterchangeCode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl fmt::Display for InterchangeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for InterchangeError {}

pub fn validate_path(path: &Path, field: &str) -> Result<(), InterchangeError> {
    if path.as_os_str().is_empty() || path.as_os_str().as_encoded_bytes().contains(&0) {
        return Err(InterchangeError::new(
            InterchangeCode::PathInvalid,
            format!("{field} must be a non-empty path without NUL bytes"),
        ));
    }
    Ok(())
}
