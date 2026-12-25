//! What every reader of a program shares before it draws or mixes anything: which sequence it
//! reads, the frame it draws it in, the seed a clip's effects draw their chance from, and how it
//! says what it cannot render or draw.

use crate::{Project, Sequence};
use std::fmt;

/// Why a sequence cannot be rendered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProgramError {
    Invalid(String),
    Unsupported { entity: String, what: String },
}

impl ProgramError {
    /// The clip, transition, or sequence the error is about.
    pub fn entity(&self) -> Option<&str> {
        match self {
            Self::Unsupported { entity, .. } => Some(entity),
            Self::Invalid(_) => None,
        }
    }
}

impl fmt::Display for ProgramError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(what) => f.write_str(what),
            Self::Unsupported { entity, what } => {
                write!(f, "{entity}: {what} cannot be rendered yet")
            }
        }
    }
}

impl std::error::Error for ProgramError {}

/// Why a sequence or clip cannot be composed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ComposeError {
    Invalid(String),
    Unsupported { entity: String, what: String },
}

impl ComposeError {
    /// The clip, transition, or sequence the error is about.
    pub fn entity(&self) -> Option<&str> {
        match self {
            Self::Unsupported { entity, .. } => Some(entity),
            Self::Invalid(_) => None,
        }
    }
}

impl fmt::Display for ComposeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(what) => f.write_str(what),
            Self::Unsupported { entity, what } => write!(f, "{entity}: {what} cannot be drawn yet"),
        }
    }
}

impl std::error::Error for ComposeError {}

/// The sequence a render reads: `id`, or the first.
pub fn program_sequence<'a>(
    project: &'a Project,
    id: Option<&str>,
) -> Result<&'a Sequence, ProgramError> {
    match id {
        Some(id) => project
            .sequence(id)
            .ok_or_else(|| ProgramError::Invalid(format!("no sequence `{id}`"))),
        None => project
            .sequences
            .first()
            .ok_or_else(|| ProgramError::Invalid("the project has no sequence".into())),
    }
}

/// The sequence frame size, made even for 4:2:0 output.
pub fn canvas(sequence: &Sequence) -> (u32, u32) {
    let even = |value: u32| (value.max(2) / 2) * 2;
    (even(sequence.width), even(sequence.height))
}

/// The seed of a clip's effects: FNV-1a of its id, so random effects differ
/// between clips and are the same in a render, in playback, and in a
/// preview.
pub fn seed(id: &str) -> u32 {
    id.bytes().fold(0x811c_9dc5_u32, |hash, byte| {
        (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193)
    })
}
