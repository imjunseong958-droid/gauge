//! The model an agent runs on, as the arguments, the environment and the person's own file say:
//! for the terminal agent, and for the editor `gauge` starts.

use crate::Args;
use anyhow::{anyhow, Result};
pub(crate) use gauge_providers::config::LlmConfig;
use gauge_providers::config::LlmOverrides;

pub(crate) fn resolve_llm(args: &Args) -> Result<LlmConfig> {
    gauge_providers::config::resolve_llm(&LlmOverrides {
        provider: args.provider.clone(),
        api_mode: args.api_mode.clone(),
        reasoning_effort: args.reasoning_effort.clone(),
        api_key: args.key.clone(),
        base_url: args.base_url.clone(),
        model: args.model.clone(),
        read_user_config: true,
        explicit_key_defaults_to_openai: false,
    })
    .map_err(|error| anyhow!(error))
}
