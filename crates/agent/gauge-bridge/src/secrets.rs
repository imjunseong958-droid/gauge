//! API keys kept in the operating system's own store (`gauge-secrets`),
//! rather than in the editor's plain settings.
//!
//! `GAUGE_SECRETS=off` turns the store off, so a test never reads or writes a developer's real
//! keychain, and so does [`turn_off`] (the editor's `--settings-dir`); the editor then keeps keys
//! in its settings, as it does wherever the store cannot be reached.

pub(crate) use gauge_secrets::{turn_off, Keychain, SystemKeychain};
use serde_json::{json, Value};

/// `{op: get|set|delete, name, value?}` -> `{ok: true, value?}` (value null when get finds none),
/// or `{error}` when the store cannot be used.
pub(crate) fn request(request: &Value) -> Value {
    request_with(request, !gauge_secrets::off())
}

pub(crate) fn get(name: &str) -> Result<Option<String>, String> {
    SystemKeychain::enabled(!gauge_secrets::off()).get(name)
}

pub(crate) fn set(name: &str, value: &str) -> Result<(), String> {
    SystemKeychain::enabled(!gauge_secrets::off()).set(name, value)
}

pub(crate) fn delete(name: &str) -> Result<(), String> {
    SystemKeychain::enabled(!gauge_secrets::off()).delete(name)
}

fn request_with(request: &Value, enabled: bool) -> Value {
    let name = request["name"].as_str().unwrap_or_default();
    let keychain = SystemKeychain::enabled(enabled);
    let result = match request["op"].as_str() {
        Some("get") => keychain
            .get(name)
            .map(|value| json!({"ok": true, "value": value})),
        Some("set") => match request["value"].as_str() {
            Some(value) => keychain.set(name, value).map(|()| json!({"ok": true})),
            None => Err("set needs a value".into()),
        },
        Some("delete") => keychain.delete(name).map(|()| json!({"ok": true})),
        _ => Err("op is get, set, or delete".into()),
    };
    result.unwrap_or_else(|error| json!({"error": error}))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Only with the store off: a test must not touch a real keychain.
    #[test]
    fn requests_are_checked_and_the_store_can_be_turned_off() {
        assert_eq!(
            request_with(&json!({"op": "list"}), false),
            json!({"error": "op is get, set, or delete"})
        );
        let refused = request_with(
            &json!({"op": "get", "name": "agent/anthropic/apiKey"}),
            false,
        );
        assert!(
            refused["error"]
                .as_str()
                .is_some_and(|error| error.contains("GAUGE_SECRETS=off")),
            "{refused}"
        );
        assert!(request_with(&json!({"op": "set", "name": "x"}), false)["error"].is_string());
        assert!(request_with(&json!({"op": "get", "name": ""}), true)["error"].is_string());
    }

    /// The real store: a key kept, read back, changed, and forgotten, under a name shaped as the
    /// editor's are. It writes to this machine's keychain, so it is left out of a plain
    /// `cargo test`; CI runs it on each system's runner (`rust-runtime.yml`), and by hand:
    /// `cargo test -p gauge-bridge --lib real_keychain -- --ignored`.
    #[test]
    #[ignore = "writes to this machine's keychain"]
    fn a_key_round_trips_through_the_real_keychain() {
        let name = format!("gauge-test/{}/apiKey", std::process::id());
        let get = || request_with(&json!({"op": "get", "name": name}), true);
        let set =
            |value: &str| request_with(&json!({"op": "set", "name": name, "value": value}), true);
        assert_eq!(set("sk-test"), json!({"ok": true}));
        assert_eq!(get(), json!({"ok": true, "value": "sk-test"}));
        // A key changed in Settings replaces the one kept.
        assert_eq!(set("sk-test-2"), json!({"ok": true}));
        assert_eq!(get(), json!({"ok": true, "value": "sk-test-2"}));

        // Credential Manager holds at most 2560 bytes, 1280 UTF-16 units, so Windows refuses a
        // longer value, and the editor keeps it where it would without a keychain. No store may
        // keep it cut short.
        let long = "k".repeat(3000);
        let kept = set(&long);
        if cfg!(windows) {
            assert!(kept["error"].is_string(), "{kept}");
            assert_eq!(get(), json!({"ok": true, "value": "sk-test-2"}));
        } else {
            assert_eq!(kept, json!({"ok": true}));
            assert_eq!(get(), json!({"ok": true, "value": long}));
        }

        assert_eq!(
            request_with(&json!({"op": "delete", "name": name}), true),
            json!({"ok": true})
        );
        assert_eq!(get(), json!({"ok": true, "value": null}));
        // Forgetting what is not there succeeds, as a sign-out twice does.
        assert_eq!(
            request_with(&json!({"op": "delete", "name": name}), true),
            json!({"ok": true})
        );
    }
}
