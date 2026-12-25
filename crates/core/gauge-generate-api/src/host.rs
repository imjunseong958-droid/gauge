//! Engine-independent host interface for generation model providers.
//!
//! Keeping [`Generator`], [`Generation`], [`Catalog`], and [`GenerateError`] in
//! `gauge-generate-api` lets concrete provider crates (`gauge-generate`) stay free of
//! `gauge-engine` (FFmpeg, wgpu, text shaping) while the engine consumes any provider
//! through this trait alone.

use crate::{GenerateRequest, ModelSpec};
use gauge_sidecar::CancellationToken;
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Failure returned by a [`Generator`] or [`Catalog`] lookup.
#[derive(Debug, Error)]
pub enum GenerateError {
    #[error("{0}")]
    Message(String),
    #[error("operation cancelled")]
    Cancelled,
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// No model by this name is set up in the person's providers file.
    #[error(
        "no model `{name}` is set up: {} {}. A model is reached by a local command provider named there under \"providers\", `{{\"{}\": {{\"run\": [\"<program>\", \"{{request}}\"]}}}}` (embedded render and physics models run locally from `.gmdl` capsules under `~/.gauge/models/`){}",
        .file.display(),
        names_said(.have),
        .name.rsplit('/').next().unwrap_or_default(),
        .note.as_ref().map(|note| format!(". {note}")).unwrap_or_default()
    )]
    NoModel {
        name: String,
        file: PathBuf,
        have: Vec<String>,
        note: Option<String>,
    },
}

fn names_said(have: &[String]) -> String {
    if have.is_empty() {
        "sets up none".to_owned()
    } else {
        format!("sets up {}", have.join(", "))
    }
}

impl GenerateError {
    pub fn msg(message: impl Into<String>) -> Self {
        Self::Message(message.into())
    }
}

impl From<gauge_sidecar::RunError> for GenerateError {
    fn from(error: gauge_sidecar::RunError) -> Self {
        match error {
            gauge_sidecar::RunError::Cancelled => Self::Cancelled,
            gauge_sidecar::RunError::Io(io) => Self::Io(io),
            gauge_sidecar::RunError::Message(msg) => Self::Message(msg),
        }
    }
}

pub type HostResult<T> = std::result::Result<T, GenerateError>;

/// What a making hands a [`Generator`] for one `generate` step.
pub struct Generation<'a> {
    /// What is asked, with each file where it is on this computer, as [`Generation::file`]
    /// holds it.
    pub request: &'a GenerateRequest,
    /// The request's file, written before the generator is asked: a program written for Gauge
    /// is handed it.
    pub file: &'a Path,
    /// The project's folder, which a program a model runs runs in.
    pub directory: &'a Path,
    /// Asked to stop: the generator stops what it started and answers
    /// [`GenerateError::Cancelled`].
    pub cancellation: &'a CancellationToken,
}

/// What reaches the models a person has set up: a local program on their computer (`run`) or
/// local `.gmdl` capsules. The engine asks it which models there are and asks it for a step's
/// file, and knows nothing of how either is done.
pub trait Generator {
    /// The models it reaches, each with what it takes, as they are known now.
    fn catalog(&self) -> &Catalog;

    /// Ask for what `generation` asks, writing the file at its request's `out`. What it says
    /// on the way goes to `on_line`, a line at a time. It ends well only once the file is
    /// written.
    fn generate(&self, generation: &Generation, on_line: &mut dyn FnMut(&str)) -> HostResult<()>;
}

/// The models a [`Generator`] reaches.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Catalog {
    /// The file the person sets models up in, there or not.
    pub file: PathBuf,
    pub models: Vec<CatalogModel>,
    /// What to tell a person whose model is not found, beside which there are: that the file
    /// they set models up in has moved, say.
    pub note: Option<String>,
}

/// A model a [`Generator`] reaches.
#[derive(Clone, Debug, PartialEq)]
pub struct CatalogModel {
    /// What reaches it, by the name the person gave it.
    pub provider: String,
    /// Its own name.
    pub name: String,
    /// What it takes, where that is said.
    pub spec: Option<ModelSpec>,
    /// What reaches it, as a plan says it: a local program and its arguments (`run`).
    pub by: String,
}

impl Catalog {
    /// The model `name` names: one by that name, where only one provider has one, or the one
    /// `<provider>/<name>` names. Said, where there is none, with the ones there are, and where
    /// providers share the name, with how each is named.
    pub fn find(&self, name: &str) -> HostResult<&CatalogModel> {
        if let Some((provider, own)) = name.split_once('/')
            && let Some(model) = self
                .models
                .iter()
                .find(|model| model.provider == provider && model.name == own)
        {
            return Ok(model);
        }
        let mut named = self.models.iter().filter(|model| model.name == name);
        match (named.next(), named.next()) {
            (Some(model), None) => Ok(model),
            (None, _) => Err(GenerateError::NoModel {
                name: name.to_owned(),
                file: self.file.clone(),
                have: self.names(),
                note: self.note.clone(),
            }),
            (Some(_), Some(_)) => Err(GenerateError::msg(format!(
                "model `{name}` is set up by more than one provider: name it as {}",
                self.models
                    .iter()
                    .filter(|model| model.name == name)
                    .map(|model| format!("`{}/{name}`", model.provider))
                    .collect::<Vec<_>>()
                    .join(" or ")
            ))),
        }
    }

    /// What model `name` takes, where it is set up and says.
    pub fn spec(&self, name: &str) -> Option<&ModelSpec> {
        self.find(name).ok()?.spec.as_ref()
    }

    /// Each model by the name a line gives it: its own, or with its provider's
    /// (`<provider>/<name>`) where another provider has one by the same name.
    pub fn names(&self) -> Vec<String> {
        self.models
            .iter()
            .map(|model| self.name_of(model))
            .collect()
    }

    /// The name a line gives `model`.
    pub fn name_of(&self, model: &CatalogModel) -> String {
        let shared = self
            .models
            .iter()
            .filter(|other| other.name == model.name)
            .count()
            > 1;
        if shared {
            format!("{}/{}", model.provider, model.name)
        } else {
            model.name.clone()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_model_error_guides_local_run_and_gmdl_without_http_url_advice() {
        let err = GenerateError::NoModel {
            name: "previs".to_owned(),
            file: PathBuf::from("/tmp/generation.json"),
            have: Vec::new(),
            note: None,
        };
        let msg = err.to_string();
        assert!(msg.contains("\"run\""), "expected local run hint: {msg}");
        assert!(msg.contains(".gmdl"), "expected local .gmdl hint: {msg}");
        assert!(
            !msg.contains("\"url\"") && !msg.contains("https://"),
            "legacy HTTP server url advice must be removed: {msg}"
        );
    }
}
