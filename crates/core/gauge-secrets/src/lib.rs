//! API keys and the Gauge Cloud token kept in the operating system's own store, the macOS Keychain,
//! Windows Credential Manager, or the Secret Service on Linux, rather than in a plain settings
//! file. The editor, `gauge` and `gauge-mcp` reach it here, so a key kept in one is the key the
//! others read.
//!
//! `GAUGE_SECRETS=off` turns the store off, so a test never reads or writes a developer's real
//! keychain, and so does [`turn_off`] (the editor's `--settings-dir`); the editor then keeps keys
//! in its settings, and the token in its file, as it does wherever the store cannot be reached.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// The service every key is kept under.
const SERVICE: &str = "GAUGE";

/// The store is off for this process: [`turn_off`] said so.
static OFF: AtomicBool = AtomicBool::new(false);

/// Turn the store off for this process from here on, as `GAUGE_SECRETS=off` does, leaving its
/// environment as it is.
pub fn turn_off() {
    OFF.store(true, Ordering::SeqCst);
}

/// Whether the store is off for this process: [`turn_off`], or `GAUGE_SECRETS=off` (or `0`).
pub fn off() -> bool {
    OFF.load(Ordering::SeqCst)
        || std::env::var_os("GAUGE_SECRETS").is_some_and(|value| value == "off" || value == "0")
}

/// A store of named secrets: the system's keychain, or, in a test, one in memory.
pub trait Keychain {
    /// The secret kept as `name`, `None` when there is none; an error when the store cannot be
    /// reached.
    fn get(&self, name: &str) -> Result<Option<String>, String>;
    fn set(&self, name: &str, value: &str) -> Result<(), String>;
    /// Forgetting what is not there succeeds.
    fn delete(&self, name: &str) -> Result<(), String>;
}

/// The operating system's keychain, unless `GAUGE_SECRETS=off` or [`turn_off`].
pub struct SystemKeychain {
    enabled: bool,
}

impl SystemKeychain {
    /// The keychain, off where [`off`] says.
    pub fn new() -> Self {
        Self { enabled: !off() }
    }

    /// The keychain on or off as `enabled` says, whatever the environment: off for a test that
    /// must not touch a real one, on for the one that tests it.
    pub fn enabled(enabled: bool) -> Self {
        Self { enabled }
    }

    fn entry(&self, name: &str) -> Result<keyring_core::Entry, String> {
        if !self.enabled {
            return Err("the system keychain is off (GAUGE_SECRETS=off)".into());
        }
        if name.is_empty() {
            return Err("a secret needs a name".into());
        }
        let store = platform_store()?;
        keyring_core::Entry::new_in_store(&store, SERVICE, name).map_err(|error| error.to_string())
    }
}

fn platform_store() -> Result<Arc<keyring_core::CredentialStore>, String> {
    #[cfg(target_os = "macos")]
    {
        let store: Arc<keyring_core::CredentialStore> =
            apple_native_keyring_store::keychain::Store::new()
                .map_err(|error| error.to_string())?;
        Ok(store)
    }
    #[cfg(target_os = "windows")]
    {
        let store: Arc<keyring_core::CredentialStore> =
            windows_native_keyring_store::Store::new().map_err(|error| error.to_string())?;
        Ok(store)
    }
    #[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "openbsd"))]
    {
        let store: Arc<keyring_core::CredentialStore> =
            zbus_secret_service_keyring_store::Store::new().map_err(|error| error.to_string())?;
        Ok(store)
    }
    #[cfg(not(any(
        target_os = "macos",
        target_os = "windows",
        target_os = "linux",
        target_os = "freebsd",
        target_os = "openbsd"
    )))]
    {
        Err("no system keychain on this platform".into())
    }
}

impl Default for SystemKeychain {
    fn default() -> Self {
        Self::new()
    }
}

impl Keychain for SystemKeychain {
    fn get(&self, name: &str) -> Result<Option<String>, String> {
        match self.entry(name)?.get_password() {
            Ok(value) => Ok(Some(value)),
            Err(keyring_core::Error::NoEntry) => Ok(None),
            Err(error) => Err(error.to_string()),
        }
    }

    fn set(&self, name: &str, value: &str) -> Result<(), String> {
        self.entry(name)?
            .set_password(value)
            .map_err(|error| error.to_string())
    }

    fn delete(&self, name: &str) -> Result<(), String> {
        match self.entry(name)?.delete_credential() {
            Ok(()) | Err(keyring_core::Error::NoEntry) => Ok(()),
            Err(error) => Err(error.to_string()),
        }
    }
}
