//! Who chat runs on, as the app's menu is headed: Claude Code, Codex, or
//! your own key and its model.

use editor_session::session::Session;
use editor_state::prefs::Provider;

/// Who chat runs on, in two lines: Claude Code on
/// "Your Claude plan", Codex on "Your ChatGPT plan", or "My own API key"
/// with its model, "Set up in Settings" while there is no key.
pub fn account_line(provider: Provider, has_key: bool, model: &str) -> (String, String) {
    match provider {
        Provider::ClaudeCode => ("Claude Code".into(), "Your Claude plan".into()),
        Provider::Codex => ("Codex".into(), "Your ChatGPT plan".into()),
        Provider::Anthropic | Provider::Openai => {
            let model = model.trim();
            let below = if !has_key {
                "Set up in Settings".to_owned()
            } else if model.is_empty() {
                provider.label().to_owned()
            } else {
                editor_state::prefs::model_label(model)
            };
            ("My own API key".into(), below)
        }
    }
}

/// Who chat runs on in `session`'s window ([`account_line`]).
pub fn account_of(session: &Session) -> (String, String) {
    let has_key = session.ai_access().as_deref() != Some("noKey");
    account_line(session.prefs.provider, has_key, session.prefs.model())
}
