//! The file a person sets up local command providers and embedded `.gmdl` model overrides in,
//! `~/.gauge/generation.json`:
//!
//! ```json
//! {
//!   "providers": {
//!     "previs": {
//!       "run": ["vork", "render", "{ref}", "--out", "{out}"],
//!       "takes": { "reads": ["ref"] }
//!     }
//!   },
//!   "models": {
//!     "geode": null,
//!     "glint": null,
//!     "zero_model": false
//!   }
//! }
//! ```
//!
//! A provider with a `run` is a program on the person's computer, which makes the files of
//! `generate` steps and is one model by the provider's name ([`crate::command`]).

use gauge_generate_api::{reads, ModelSpec};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::path::Path;

use crate::command::{OUT, REQUEST};

/// Local embedded `.gmdl` model preferences kept in `~/.gauge/generation.json`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalModelsSettings {
    /// Optional custom path override to a local GEODE `.gmdl` physics accelerator capsule.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geode: Option<String>,
    /// Optional custom path override to a local GLINT `.gmdl` optical residual capsule.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub glint: Option<String>,
    /// When true, prefer pure analytical ZeroModel (bypassing local learned `.gmdl` capsules).
    #[serde(default)]
    pub zero_model: bool,
}

/// What reaches a person's models, as the file says it.
#[derive(Clone, Debug, PartialEq)]
pub enum ProviderSettings {
    /// A program on the person's computer, and what it takes where that is said.
    Command {
        run: Vec<String>,
        takes: Option<Box<ModelSpec>>,
    },
}

/// The file, read: each provider by its name, optional local `.gmdl` overrides, and the file as
/// written, which a change keeps.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Settings {
    providers: Vec<(String, ProviderSettings)>,
    models: LocalModelsSettings,
    written: Map<String, Value>,
}

/// Whether `name` can name a provider: letters, digits, `.`, `-` and `_`. Not `/`, which a line
/// puts between a provider's name and its model's.
pub fn names_a_provider(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|letter| letter.is_ascii_alphanumeric() || "._-".contains(letter))
}

impl Settings {
    /// The file at `file`: none is no providers. What is wrong in it is said with the provider.
    pub fn read(file: &Path) -> Result<Self, String> {
        match std::fs::read_to_string(file) {
            Ok(text) => Self::parse(&text).map_err(|what| format!("{}: {what}", file.display())),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(error) => Err(format!("cannot read {}: {error}", file.display())),
        }
    }

    /// The file's text, read. What is wrong is said in words a person who wrote it follows.
    pub fn parse(text: &str) -> Result<Self, String> {
        let written: Map<String, Value> = serde_json::from_str(text)
            .map_err(|error| format!("it is not a JSON object: {error}"))?;
        let mut providers = Vec::new();
        match written.get("providers") {
            None | Some(Value::Null) => {}
            Some(Value::Object(named)) => {
                for (name, said) in named {
                    providers.push((name.clone(), provider(name, said)?));
                }
            }
            Some(_) => {
                return Err(
                    "`providers` is not an object of providers by their names, such as {\"previs\": {\"run\": [\"<program>\", \"{request}\"]}}".to_owned(),
                );
            }
        }
        let models = match written.get("models") {
            None | Some(Value::Null) => LocalModelsSettings::default(),
            Some(said) => serde_json::from_value::<LocalModelsSettings>(said.clone())
                .map_err(|error| format!("`models` is invalid: {error}"))?,
        };
        Ok(Self {
            providers,
            models,
            written,
        })
    }

    /// Each provider by its name, in the order the file names them.
    pub fn providers(&self) -> impl Iterator<Item = (&str, &ProviderSettings)> {
        self.providers
            .iter()
            .map(|(name, provider)| (name.as_str(), provider))
    }

    /// Local `.gmdl` model overrides and ZeroModel toggle.
    pub fn local_models(&self) -> &LocalModelsSettings {
        &self.models
    }

    /// Update local `.gmdl` model overrides and ZeroModel toggle, preserving all other keys.
    pub fn set_local_models(&mut self, models: LocalModelsSettings) {
        self.models = LocalModelsSettings {
            geode: models
                .geode
                .map(|path| path.trim().to_owned())
                .filter(|path| !path.is_empty()),
            glint: models
                .glint
                .map(|path| path.trim().to_owned())
                .filter(|path| !path.is_empty()),
            zero_model: models.zero_model,
        };
        if self.models == LocalModelsSettings::default() {
            self.written.remove("models");
        } else {
            self.written.insert(
                "models".to_owned(),
                serde_json::to_value(&self.models).expect("local models serialize"),
            );
        }
    }

    /// Provider `name` taken away; taking one that is not there leaves the file as it is.
    pub fn remove(&mut self, name: &str) {
        if let Some(Value::Object(named)) = self.written.get_mut("providers") {
            named.remove(name);
        }
        self.providers.retain(|(said, _)| said != name);
    }

    /// The file's text: what was written, with any change.
    pub fn text(&self) -> String {
        let mut text = serde_json::to_string_pretty(&Value::Object(self.written.clone()))
            .expect("JSON values serialize");
        text.push('\n');
        text
    }

    /// Write it to `file`, making its folder where there is none.
    pub fn write(&self, file: &Path) -> std::io::Result<()> {
        if let Some(folder) = file.parent() {
            std::fs::create_dir_all(folder)?;
        }
        std::fs::write(file, self.text())
    }
}

/// Provider `name` as the file says it in `said`.
fn provider(name: &str, said: &Value) -> Result<ProviderSettings, String> {
    let wrong = |what: String| format!("provider `{name}`: {what}");
    if !names_a_provider(name) {
        return Err(wrong(
            "a provider is named by letters, digits, `.`, `-` and `_`".to_owned(),
        ));
    }
    let fields = said.as_object().ok_or_else(|| {
        wrong("it is not an object, such as {\"run\": [\"<program>\", \"{request}\"]}".to_owned())
    })?;
    if fields.contains_key("url") {
        return Err(wrong(
            "remote HTTP `url` providers are no longer supported: render models run locally from `.gmdl` capsules (`~/.gauge/models/`), and `generate` steps use a local program (`run`)"
                .to_owned(),
        ));
    }
    let Some(run) = fields.get("run") else {
        return Err(wrong(
            "it has no `run`, a program and its arguments".to_owned(),
        ));
    };
    if fields.get("protocol").is_some_and(|said| !said.is_null()) {
        return Err(wrong(
            "a `protocol` is not used by a local program (`run`)".to_owned(),
        ));
    }
    let run: Vec<String> = serde_json::from_value(run.clone())
        .ok()
        .filter(|run: &Vec<String>| !run.is_empty())
        .ok_or_else(|| {
            wrong("`run` is not a program and its arguments, as a list of words".to_owned())
        })?;
    if !run
        .iter()
        .any(|word| word.contains(REQUEST) || word.contains(OUT))
    {
        return Err(wrong(format!(
            "`run` names neither `{REQUEST}` nor `{OUT}`, so its program is never told what is asked or where its file goes"
        )));
    }
    let takes = match fields.get("takes") {
        None | Some(Value::Null) => None,
        Some(takes) => {
            let takes = ModelSpec::parse(takes).map_err(wrong)?;
            if let Some(unknown) = takes.unknown_reads().first() {
                return Err(wrong(format!(
                    "`reads` in `takes` names `{unknown}`, which a `generate` line never hands a model: it hands {}, {}, and a guide by what it is of, as `guide_depth`",
                    reads::FILES.join(", "),
                    reads::OTHERS.join(", "),
                )));
            }
            Some(Box::new(takes))
        }
    };
    Ok(ProviderSettings::Command { run, takes })
}
