//! What a provider's server is reached with: its key, and an agent that hands back what it
//! answers, refusals included.

use kerf_generate_api::ApiError;
use std::collections::BTreeMap;
use std::sync::{PoisonError, RwLock};
use std::time::Duration;

/// The environment variable a key is read from where the keychain has none for a provider.
pub const KEY_ENV: &str = "KERF_GENERATION_KEY";

/// Keys a host gives this process for providers, by the provider's name: where the keychain
/// cannot keep one, the editor keeps it in its own settings and hands it here.
static GIVEN: RwLock<BTreeMap<String, String>> = RwLock::new(BTreeMap::new());

/// The name a provider's key is kept under in the system's keychain.
pub fn secret_name(provider: &str) -> String {
    format!("generation/{provider}")
}

/// Use `key` for provider `provider` from here on where the keychain has none, or forget the
/// one given (`None`): for a host that keeps keys where the keychain cannot.
pub fn give_key(provider: &str, key: Option<&str>) {
    let mut given = GIVEN.write().unwrap_or_else(PoisonError::into_inner);
    match key.map(str::trim).filter(|key| !key.is_empty()) {
        Some(key) => given.insert(provider.to_owned(), key.to_owned()),
        None => given.remove(provider),
    };
}

/// The key for provider `provider`: the system keychain's, else one the host gave, else
/// [`KEY_ENV`]'s.
pub fn key(provider: &str) -> Option<String> {
    use kerf_secrets::Keychain;
    let kept = kerf_secrets::SystemKeychain::new()
        .get(&secret_name(provider))
        .ok()
        .flatten();
    kept.or_else(|| {
        GIVEN
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(provider)
            .cloned()
    })
    .or_else(|| std::env::var(KEY_ENV).ok())
    .map(|key| key.trim().to_owned())
    .filter(|key| !key.is_empty())
}

/// An agent that hands back every answer, refusals included, and gives up on a server that
/// does not answer within `within` (none for a file of any size).
pub(crate) fn agent(within: Option<Duration>) -> ureq::Agent {
    ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_connect(Some(Duration::from_secs(10)))
        .timeout_global(within)
        .build()
        .new_agent()
}

/// Why a server refused, from its answer: what its [`ApiError`] says, or its status.
pub(crate) fn refused(url: &str, response: &mut ureq::http::Response<ureq::Body>) -> String {
    let status = response.status().as_u16();
    if matches!(status, 401 | 403) {
        return format!(
            "{url} did not take the key: set it in Settings ▸ Generation, or in {KEY_ENV}"
        );
    }
    let said = response
        .body_mut()
        .read_json::<ApiError>()
        .map(|error| error.error)
        .unwrap_or_else(|_| "no reason given".to_owned());
    format!("{url} answered {status}: {said}")
}
