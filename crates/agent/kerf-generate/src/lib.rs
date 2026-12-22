//! Where Kerf asks a model for a file, or for the frames a playhead shows.
//!
//! A person sets up what reaches their models in `~/.kerf/generation.json` ([`settings`]), as
//! a chat's provider is set up. A program on their own computer ([`command`]) makes the files of
//! `generate` steps: a [`Generator`] is that file read, with each program as a model, and the
//! engine is handed it as its [`kerf_generate_api::Generator`]. A render model's server makes
//! frames as the engine draws them: it is spoken to in Posterior v2 ([`posterior`]) with an API
//! key ([`endpoint`]), and a playhead drives it live, frame by frame ([`live`]).

pub mod command;
pub mod endpoint;
pub mod live;
pub mod posterior;
pub mod settings;

use kerf_generate_api::{Catalog, CatalogModel, GenerateError, Generation, HostResult as Result};
use settings::{ProviderSettings, Settings};
use std::path::{Path, PathBuf};
use std::sync::{PoisonError, RwLock};

pub use endpoint::{give_key, key, secret_name, KEY_ENV};
pub use kerf_generate_api as api;

/// The file this process reads in place of the one the environment names, set by
/// [`Generator::use_file`].
static FILE: RwLock<Option<PathBuf>> = RwLock::new(None);

/// What reaches a person's models: their providers, and the models that make files.
#[derive(Clone, Debug, Default)]
pub struct Generator {
    settings: Settings,
    catalog: Catalog,
}

impl Generator {
    /// The person's providers: the file [`Generator::default_file`] says. No file is no models.
    pub fn load() -> Result<Self> {
        Self::read(&Self::default_file())
    }

    /// Read the person's providers from `file` from here on, in place of the file
    /// `KERF_GENERATION` names or `~/.kerf/generation.json`, leaving this process's environment
    /// as it is: for a host that keeps them apart, as a test does.
    pub fn use_file(file: impl Into<PathBuf>) {
        *FILE.write().unwrap_or_else(PoisonError::into_inner) = Some(file.into());
    }

    /// Where [`Generator::load`] reads: the file [`Generator::use_file`] named, else the file
    /// `KERF_GENERATION` names, or `~/.kerf/generation.json`.
    pub fn default_file() -> PathBuf {
        if let Some(file) = FILE.read().unwrap_or_else(PoisonError::into_inner).clone() {
            return file;
        }
        std::env::var_os("KERF_GENERATION")
            .filter(|path| !path.is_empty())
            .map(PathBuf::from)
            .or_else(|| kerf_paths::user_dir().map(|folder| folder.join("generation.json")))
            .unwrap_or_else(|| PathBuf::from("generation.json"))
    }

    /// The providers `file` sets up, each program a model. What is wrong in it is said with the
    /// provider.
    pub fn read(file: &Path) -> Result<Self> {
        let settings = Settings::read(file).map_err(GenerateError::msg)?;
        let models = settings
            .providers()
            .filter_map(|(provider, said)| match said {
                ProviderSettings::Command { run, takes } => Some(CatalogModel {
                    provider: provider.to_owned(),
                    name: provider.to_owned(),
                    spec: takes.as_deref().cloned(),
                    by: command::shown(run),
                }),
                ProviderSettings::Endpoint { .. } => None,
            })
            .collect();
        let note = note(file, &settings);
        Ok(Self {
            settings,
            catalog: Catalog {
                file: file.to_path_buf(),
                models,
                note,
            },
        })
    }

    /// The file that sets them up, there or not.
    pub fn file(&self) -> &Path {
        &self.catalog.file
    }

    /// The providers, as the file says them.
    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    /// Return the declared `reads` list for `model` (e.g. `["guide", "guide_depth", ...]`), or empty
    /// when unknown.
    pub fn model_reads(&self, model: &str) -> Vec<String> {
        self.catalog
            .spec(model)
            .and_then(|s| s.reads.clone())
            .unwrap_or_default()
    }

    /// The names `model` says a line can set for it (`takes.more`), and for a program on this
    /// computer the blanks its command names too (`{steps}`), or none when unknown.
    pub fn model_more(&self, model: &str) -> Vec<String> {
        let Ok(found) = self.catalog.find(model) else {
            return Vec::new();
        };
        let mut names: Vec<String> = found
            .spec
            .iter()
            .flat_map(|spec| spec.more.keys().cloned())
            .collect();
        if let Some((_, ProviderSettings::Command { run, .. })) = self
            .settings
            .providers()
            .find(|(name, _)| *name == found.provider)
        {
            names.extend(command::blanks(run));
        }
        names
    }

    /// The first model that follows a guide, for a look of a shot where none is named.
    pub fn preview_model(&self) -> Option<&str> {
        self.catalog
            .models
            .iter()
            .find(|model| {
                model
                    .spec
                    .as_ref()
                    .and_then(|spec| spec.follows_a_guide())
                    .unwrap_or(false)
            })
            .map(|model| model.name.as_str())
    }
}

/// What a person whose model is not found is told beside which models there are: that the
/// models file of an older Kerf is read no more, where theirs is still there; that a server
/// makes no files.
fn note(file: &Path, settings: &Settings) -> Option<String> {
    let mut said = Vec::new();
    let old = file.with_file_name("models.json");
    if old.is_file() && !file.is_file() {
        said.push(format!(
            "{} is read no more: its models are set up in {}, under \"providers\"",
            old.display(),
            file.display()
        ));
    }
    let servers: Vec<String> = settings
        .posterior_providers()
        .map(|(name, _)| format!("`{name}`"))
        .collect();
    if !servers.is_empty() {
        said.push(format!(
            "a render model's server ({}) draws frames live and makes no file for a `generate` step: a program does (`run`)",
            servers.join(", ")
        ));
    }
    (!said.is_empty()).then(|| said.join("; "))
}

impl kerf_generate_api::Generator for Generator {
    fn catalog(&self) -> &Catalog {
        &self.catalog
    }

    fn generate(&self, generation: &Generation, on_line: &mut dyn FnMut(&str)) -> Result<()> {
        let model = self.catalog.find(&generation.request.model)?;
        let provider = self
            .settings
            .providers()
            .find(|(name, _)| *name == model.provider)
            .map(|(_, said)| said)
            .expect("every model of the catalog is a provider's");
        match provider {
            ProviderSettings::Command { run, takes } => command::generate(
                &generation.request.model,
                run,
                takes.as_deref(),
                generation,
                on_line,
            ),
            ProviderSettings::Endpoint { .. } => {
                unreachable!("a server is no model of the catalog")
            }
        }
    }
}
