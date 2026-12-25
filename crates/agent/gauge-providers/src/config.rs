//! Unified LLM provider configuration resolution shared by the CLI and bridge.

use crate::{OpenAiApiMode, ProviderName, ReasoningEffort};
use serde_json::{json, Value};
use std::env;
use std::fs;

/// Resolved LLM settings for a native API session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LlmConfig {
    pub provider: ProviderName,
    pub api_key: Option<String>,
    pub model: Option<String>,
    pub api_mode: OpenAiApiMode,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub base_url: Option<String>,
}

impl LlmConfig {
    /// Environment variable name holding the API key for [`Self::provider`].
    pub const fn key_env(&self) -> &'static str {
        match self.provider {
            ProviderName::Anthropic => "ANTHROPIC_API_KEY",
            ProviderName::Openai => "OPENAI_API_KEY",
        }
    }
}

/// Caller-supplied overrides passed into [`resolve_llm`].
#[derive(Clone, Debug, Default)]
pub struct LlmOverrides {
    pub provider: Option<String>,
    pub api_mode: Option<String>,
    pub reasoning_effort: Option<String>,
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub model: Option<String>,
    /// When `true`, fall back to `~/.gauge/config.json` after explicit overrides and env vars.
    pub read_user_config: bool,
    /// When `true`, an explicit non-empty `api_key` without an explicit provider defaults to OpenAI.
    pub explicit_key_defaults_to_openai: bool,
}

/// Resolve LLM settings from explicit overrides, environment variables, and (optionally)
/// `~/.gauge/config.json`.
pub fn resolve_llm(overrides: &LlmOverrides) -> Result<LlmConfig, String> {
    let file_config = if overrides.read_user_config {
        read_user_config()
    } else {
        json!({})
    };
    resolve_llm_from(overrides, |name| env::var(name).ok(), &file_config)
}

fn non_empty(value: Option<String>) -> Option<String> {
    value
        .map(|text| text.trim().to_owned())
        .filter(|text| !text.is_empty())
}

fn file_str(file_config: &Value, key: &str) -> Option<String> {
    non_empty(
        file_config
            .get(key)
            .and_then(Value::as_str)
            .map(str::to_owned),
    )
}

/// Whether `value` names a GUI-editor CLI chat provider (`claude-code`, `codex`)
/// rather than a direct native API provider (`anthropic`, `openai`).
pub fn is_editor_only_provider(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "claude-code" | "claudecode" | "codex"
    )
}

fn resolve_llm_from(
    overrides: &LlmOverrides,
    env_var: impl Fn(&str) -> Option<String>,
    file_config: &Value,
) -> Result<LlmConfig, String> {
    let env_non_empty = |name: &str| non_empty(env_var(name));
    let explicit_key = non_empty(overrides.api_key.clone());
    let env_provider =
        env_non_empty("GAUGE_PROVIDER").filter(|value| !is_editor_only_provider(value));
    let file_provider = file_str(file_config, "provider");

    let provider_name = non_empty(overrides.provider.clone())
        .or(env_provider)
        .or_else(|| file_provider.clone())
        .or_else(|| {
            if overrides.explicit_key_defaults_to_openai && explicit_key.is_some() {
                Some("openai".to_owned())
            } else if env_non_empty("ANTHROPIC_API_KEY").is_some() {
                Some("anthropic".to_owned())
            } else if env_non_empty("OPENAI_API_KEY").is_some() {
                Some("openai".to_owned())
            } else {
                None
            }
        })
        .unwrap_or_else(|| "anthropic".to_owned());
    let provider_lower = provider_name.to_ascii_lowercase();
    let Some(provider) = ProviderName::parse(&provider_lower) else {
        return Err(format!(
            "unknown provider {provider_name:?}; expected anthropic or openai"
        ));
    };

    let api_mode_raw = non_empty(overrides.api_mode.clone())
        .or_else(|| env_non_empty("OPENAI_API_MODE"))
        .or_else(|| file_str(file_config, "apiMode"))
        .unwrap_or_else(|| "chat".to_owned());
    let api_mode_lower = api_mode_raw.to_ascii_lowercase();
    let Some(api_mode) = OpenAiApiMode::parse(&api_mode_lower) else {
        return Err(format!(
            "unknown OpenAI API mode {api_mode_raw:?}; expected chat or responses"
        ));
    };

    let reasoning_effort = non_empty(overrides.reasoning_effort.clone())
        .or_else(|| env_non_empty("OPENAI_REASONING_EFFORT"))
        .or_else(|| file_str(file_config, "reasoningEffort"))
        .map(|value| {
            ReasoningEffort::parse(&value.to_ascii_lowercase())
                .ok_or_else(|| format!("unknown reasoning effort {value:?}"))
        })
        .transpose()?;

    let api_key = explicit_key
        .or_else(|| {
            env_non_empty(match provider {
                ProviderName::Anthropic => "ANTHROPIC_API_KEY",
                ProviderName::Openai => "OPENAI_API_KEY",
            })
        })
        .or_else(|| file_str(file_config, "apiKey"));

    let file_provider_matches = file_provider
        .as_deref()
        .and_then(|name| ProviderName::parse(&name.to_ascii_lowercase()))
        == Some(provider);
    let base_url = non_empty(overrides.base_url.clone())
        .or_else(|| {
            env_non_empty(match provider {
                ProviderName::Anthropic => "ANTHROPIC_BASE_URL",
                ProviderName::Openai => "OPENAI_BASE_URL",
            })
        })
        .or_else(|| {
            (provider == ProviderName::Openai || file_provider_matches).then(|| {
                file_str(file_config, "baseUrl").or_else(|| file_str(file_config, "baseURL"))
            })?
        });

    let model = non_empty(overrides.model.clone())
        .or_else(|| env_non_empty("GAUGE_MODEL"))
        .or_else(|| file_str(file_config, "model"));

    Ok(LlmConfig {
        provider,
        api_key,
        model,
        api_mode,
        reasoning_effort,
        base_url,
    })
}

fn read_user_config() -> Value {
    let Some(folder) = gauge_paths::user_dir() else {
        return json!({});
    };
    fs::read_to_string(folder.join("config.json"))
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_else(|| json!({}))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env_map(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        move |key| {
            pairs
                .iter()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| (*v).to_owned())
        }
    }

    #[test]
    fn explicit_overrides_beat_env_and_file_config() {
        let overrides = LlmOverrides {
            provider: Some("openai".into()),
            api_mode: Some("responses".into()),
            reasoning_effort: Some("high".into()),
            api_key: Some("sk-override".into()),
            base_url: Some("https://override.example/v1".into()),
            model: Some("gpt-5".into()),
            read_user_config: true,
            explicit_key_defaults_to_openai: false,
        };
        let file = json!({
            "provider": "anthropic",
            "apiKey": "sk-file",
            "model": "claude-file",
            "apiMode": "chat",
            "reasoningEffort": "low",
            "baseUrl": "https://file.example"
        });
        let cfg = resolve_llm_from(
            &overrides,
            env_map(&[
                ("GAUGE_PROVIDER", "anthropic"),
                ("OPENAI_API_KEY", "sk-env"),
                ("OPENAI_API_MODE", "chat"),
                ("OPENAI_REASONING_EFFORT", "minimal"),
                ("OPENAI_BASE_URL", "https://env.example"),
                ("GAUGE_MODEL", "env-model"),
            ]),
            &file,
        )
        .expect("config resolves");
        assert_eq!(cfg.provider, ProviderName::Openai);
        assert_eq!(cfg.api_mode, OpenAiApiMode::Responses);
        assert_eq!(cfg.reasoning_effort, Some(ReasoningEffort::High));
        assert_eq!(cfg.api_key.as_deref(), Some("sk-override"));
        assert_eq!(cfg.base_url.as_deref(), Some("https://override.example/v1"));
        assert_eq!(cfg.model.as_deref(), Some("gpt-5"));
    }

    #[test]
    fn resolves_anthropic_base_url_and_provider_from_env() {
        let overrides = LlmOverrides::default();
        let cfg = resolve_llm_from(
            &overrides,
            env_map(&[
                ("ANTHROPIC_API_KEY", "sk-ant"),
                ("ANTHROPIC_BASE_URL", "https://ant.proxy"),
                ("GAUGE_MODEL", "claude-sonnet"),
            ]),
            &json!({}),
        )
        .expect("config resolves");
        assert_eq!(cfg.provider, ProviderName::Anthropic);
        assert_eq!(cfg.api_key.as_deref(), Some("sk-ant"));
        assert_eq!(cfg.base_url.as_deref(), Some("https://ant.proxy"));
        assert_eq!(cfg.model.as_deref(), Some("claude-sonnet"));
        assert_eq!(cfg.key_env(), "ANTHROPIC_API_KEY");
    }

    #[test]
    fn explicit_key_defaults_to_openai_when_requested() {
        let overrides = LlmOverrides {
            api_key: Some("sk-explicit".into()),
            explicit_key_defaults_to_openai: true,
            ..LlmOverrides::default()
        };
        let cfg = resolve_llm_from(
            &overrides,
            env_map(&[("ANTHROPIC_API_KEY", "sk-ant")]),
            &json!({}),
        )
        .expect("config resolves");
        assert_eq!(cfg.provider, ProviderName::Openai);
        assert_eq!(cfg.api_key.as_deref(), Some("sk-explicit"));
    }

    #[test]
    fn rejects_invalid_provider_or_mode() {
        let bad_provider = LlmOverrides {
            provider: Some("unknown".into()),
            ..LlmOverrides::default()
        };
        assert!(resolve_llm_from(&bad_provider, |_| None, &json!({})).is_err());

        let bad_mode = LlmOverrides {
            api_mode: Some("bogus".into()),
            ..LlmOverrides::default()
        };
        assert!(resolve_llm_from(&bad_mode, |_| None, &json!({})).is_err());
    }

    #[test]
    fn ignores_editor_only_gauge_provider_and_scopes_legacy_file_base_url() {
        let cfg = resolve_llm_from(
            &LlmOverrides::default(),
            env_map(&[
                ("GAUGE_PROVIDER", "claude-code"),
                ("ANTHROPIC_API_KEY", "sk-ant"),
            ]),
            &json!({"baseUrl": "https://legacy-openai.example/v1"}),
        )
        .expect("editor-only GAUGE_PROVIDER should not abort native config resolution");
        assert_eq!(cfg.provider, ProviderName::Anthropic);
        assert_eq!(
            cfg.base_url, None,
            "untagged legacy config.json baseUrl must not hijack Anthropic"
        );

        let upper = resolve_llm_from(
            &LlmOverrides::default(),
            env_map(&[("GAUGE_PROVIDER", "OPENAI")]),
            &json!({"baseUrl": "https://legacy-openai.example/v1"}),
        )
        .expect("case-insensitive GAUGE_PROVIDER");
        assert_eq!(upper.provider, ProviderName::Openai);
        assert_eq!(
            upper.base_url.as_deref(),
            Some("https://legacy-openai.example/v1")
        );
    }
}
