//! Checking for, downloading, verifying, and installing newer releases of GAUGE from
//! GitHub Releases.
//!
//! 0.x releases are pre-releases, which GitHub's "latest release" endpoint leaves out, so the
//! newest published release is found among the recent ones. `GAUGE_UPDATE_CHECK=off` asks nothing,
//! as the tests run. Conditional requests (`If-None-Match`) avoid spending GitHub's unauthenticated
//! rate limit while polling in the background.

use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Gauge's releases, newest first.
const RELEASES: &str =
    "https://api.github.com/repos/imjunseong958-droid/gauge/releases?per_page=20";

/// Monotonic nonce for temporary probe and partial-download filenames within this process.
static TEMP_NONCE: AtomicU64 = AtomicU64::new(1);

/// One downloadable file attached to a GitHub release.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReleaseAsset {
    pub name: String,
    pub download_url: String,
    pub size: u64,
}

/// What GitHub says of Gauge's releases against this one (`current`): the newest release's
/// version and page where there is one, and whether it is newer.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UpdateCheck {
    pub current: String,
    pub latest: Option<String>,
    pub newer: bool,
    pub url: Option<String>,
}

/// A release check together with the downloadable assets on the newest release.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UpdateRelease {
    pub check: UpdateCheck,
    pub assets: Vec<ReleaseAsset>,
}

/// The result of a conditional release check against GitHub.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CheckOutcome {
    /// GitHub answered 304 Not Modified for the supplied ETag.
    NotModified,
    /// GitHub returned the current release list.
    Checked {
        release: UpdateRelease,
        etag: Option<String>,
    },
}

/// Which Linux distribution package format matches a `/opt/gauge` system install.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinuxPackageFormat {
    Deb,
    Rpm,
}

/// How this running copy of `gauge-editor` is installed, which decides which release asset it
/// downloads and how it replaces itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InstallKind {
    /// Installed via the Windows per-user Inno Setup installer (`unins000.exe` beside the exe).
    WindowsInstaller { dir: PathBuf },
    /// Unpacked Windows portable zip folder.
    WindowsPortable { dir: PathBuf },
    /// macOS `GAUGE.app` bundle.
    MacOsBundle { app_bundle: PathBuf, writable: bool },
    /// Unpacked Linux portable `tar.xz` folder (`<dir>/bin/gauge-editor`, `<dir>/lib`).
    LinuxPortable { dir: PathBuf },
    /// System-installed Linux `.deb` or `.rpm` package under `/opt/gauge`.
    LinuxSystemPackage {
        dir: PathBuf,
        format: LinuxPackageFormat,
    },
    /// Local cargo build (`target/debug`, `target/release`, etc.) or non-self-updatable layout.
    Development,
}

/// The release asset pair needed for a verified self-update: the package and its `.sha256` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PickedAsset {
    pub package: ReleaseAsset,
    pub sha256: ReleaseAsset,
}

/// Byte progress reported while downloading a release package.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DownloadProgress {
    pub downloaded: u64,
    pub total: Option<u64>,
}

/// A downloaded and SHA-256-verified release package ready to stage and install.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DownloadedUpdate {
    pub version: String,
    pub install: InstallKind,
    pub archive_path: PathBuf,
    pub asset_name: String,
    /// Expected lowercase hex SHA-256 digest, re-verified again right before staging/install.
    pub sha256: String,
}

/// What GitHub says of the releases, or why it could not be asked.
pub fn check() -> Result<UpdateCheck, String> {
    match check_with_etag(None)? {
        CheckOutcome::Checked { release, .. } => Ok(release.check),
        CheckOutcome::NotModified => Err("unexpected 304 without an ETag".into()),
    }
}

/// What GitHub says of the releases (including their downloadable assets), using `etag` for a
/// conditional request when provided.
pub fn check_with_etag(etag: Option<&str>) -> Result<CheckOutcome, String> {
    if update_check_disabled() {
        return Err("the update check is off (GAUGE_UPDATE_CHECK=off)".into());
    }
    let endpoint = releases_endpoint();
    let allow_loopback = std::env::var_os("GAUGE_UPDATE_RELEASES_URL").is_some();
    check_endpoint_with_policy(&endpoint, env!("CARGO_PKG_VERSION"), etag, allow_loopback)
}

fn update_check_disabled() -> bool {
    std::env::var_os("GAUGE_UPDATE_CHECK").is_some_and(|value| value == "off" || value == "0")
}

fn releases_endpoint() -> String {
    std::env::var("GAUGE_UPDATE_RELEASES_URL")
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| RELEASES.to_owned())
}

fn api_agent(timeout: Duration, allow_loopback: bool) -> ureq::Agent {
    let tls = ureq::tls::TlsConfig::builder()
        .root_certs(ureq::tls::RootCerts::PlatformVerifier)
        .build();
    ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
        .https_only(!allow_loopback)
        .http_status_as_error(false)
        .tls_config(tls)
        .build()
        .new_agent()
}

fn download_agent(allow_loopback: bool) -> ureq::Agent {
    let tls = ureq::tls::TlsConfig::builder()
        .root_certs(ureq::tls::RootCerts::PlatformVerifier)
        .build();
    ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_recv_response(Some(Duration::from_secs(30)))
        .timeout_recv_body(Some(Duration::from_secs(600)))
        .https_only(!allow_loopback)
        .http_status_as_error(false)
        .tls_config(tls)
        .build()
        .new_agent()
}

/// Check `endpoint` against `current`, optionally sending `If-None-Match`.
pub fn check_endpoint(
    endpoint: &str,
    current: &str,
    etag: Option<&str>,
) -> Result<CheckOutcome, String> {
    check_endpoint_with_policy(endpoint, current, etag, false)
}

fn check_endpoint_with_policy(
    endpoint: &str,
    current: &str,
    etag: Option<&str>,
    allow_loopback: bool,
) -> Result<CheckOutcome, String> {
    validate_download_url(endpoint, allow_loopback)?;
    let agent = api_agent(Duration::from_secs(10), allow_loopback);
    let mut request = agent
        .get(endpoint)
        .header("Accept", "application/vnd.github+json")
        .header("User-Agent", concat!("gauge/", env!("CARGO_PKG_VERSION")));
    if let Some(etag) = etag.filter(|etag| !etag.trim().is_empty()) {
        request = request.header("If-None-Match", etag);
    }
    let mut response = request
        .call()
        .map_err(|error| format!("could not ask GitHub for releases: {error}"))?;
    let status = response.status().as_u16();
    if status == 304 {
        return Ok(CheckOutcome::NotModified);
    }
    if !(200..300).contains(&status) {
        return Err(format!("GitHub returned HTTP {status} for releases"));
    }
    let new_etag = response
        .headers()
        .get("etag")
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    let releases = response
        .body_mut()
        .read_json::<Value>()
        .map_err(|error| format!("GitHub's answer could not be read: {error}"))?;
    Ok(CheckOutcome::Checked {
        release: newest_release(&releases, current),
        etag: new_etag,
    })
}

/// `1.2.3` from `v1.2.3` or `1.2.3`; anything after a `-` or `+` is dropped, so a release
/// candidate counts as its release.
fn version(text: &str) -> Option<(u64, u64, u64)> {
    let core = text
        .trim()
        .trim_start_matches('v')
        .split(['-', '+'])
        .next()?;
    let mut parts = core.split('.').map(|part| part.parse::<u64>().ok());
    let version = (
        parts.next()??,
        parts.next().unwrap_or(Some(0))?,
        parts.next().unwrap_or(Some(0))?,
    );
    parts.next().is_none().then_some(version)
}

/// The newest published release in `releases` (GitHub's list), against `current`.
pub fn newest(releases: &Value, current: &str) -> UpdateCheck {
    newest_release(releases, current).check
}

/// The newest published release in `releases`, with its attached assets.
pub fn newest_release(releases: &Value, current: &str) -> UpdateRelease {
    let found = releases
        .as_array()
        .into_iter()
        .flatten()
        .filter(|release| !release["draft"].as_bool().unwrap_or(false))
        .filter_map(|release| {
            let tag = release["tag_name"].as_str()?;
            Some((version(tag)?, tag, release))
        })
        .max_by_key(|(version, _, _)| *version);
    let Some((latest, tag, release)) = found else {
        return UpdateRelease {
            check: UpdateCheck {
                current: current.to_owned(),
                ..UpdateCheck::default()
            },
            assets: Vec::new(),
        };
    };
    let url = release["html_url"].as_str().unwrap_or_default().to_owned();
    let assets = release["assets"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|asset| {
            let name = asset["name"].as_str()?.trim();
            let download_url = asset["browser_download_url"].as_str()?.trim();
            if name.is_empty() || download_url.is_empty() {
                return None;
            }
            Some(ReleaseAsset {
                name: name.to_owned(),
                download_url: download_url.to_owned(),
                size: asset["size"].as_u64().unwrap_or(0),
            })
        })
        .collect();
    UpdateRelease {
        check: UpdateCheck {
            current: current.to_owned(),
            latest: Some(tag.trim_start_matches('v').to_owned()),
            newer: version(current).is_some_and(|current| latest > current),
            url: Some(url),
        },
        assets,
    }
}

/// Detect how the currently running `gauge-editor` executable is installed.
pub fn detect_install_kind() -> InstallKind {
    let Ok(exe) = std::env::current_exe() else {
        return InstallKind::Development;
    };
    let exe = gauge_paths::canonicalize(&exe).unwrap_or(exe);
    detect_install_kind_for(&exe, TargetOs::current(), &RealFsProbe)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TargetOs {
    Windows,
    MacOs,
    Linux,
}

impl TargetOs {
    fn current() -> Self {
        if cfg!(target_os = "windows") {
            Self::Windows
        } else if cfg!(target_os = "macos") {
            Self::MacOs
        } else {
            Self::Linux
        }
    }
}

trait FsProbe {
    fn is_file(&self, path: &Path) -> bool;
    fn is_dir(&self, path: &Path) -> bool;
    fn is_writable_dir(&self, dir: &Path) -> bool;
    fn linux_system_format(&self) -> Option<LinuxPackageFormat>;
}

struct RealFsProbe;

impl FsProbe for RealFsProbe {
    fn is_file(&self, path: &Path) -> bool {
        path.is_file()
    }

    fn is_dir(&self, path: &Path) -> bool {
        path.is_dir()
    }

    fn is_writable_dir(&self, dir: &Path) -> bool {
        dir_is_writable(dir)
    }

    fn linux_system_format(&self) -> Option<LinuxPackageFormat> {
        detect_linux_system_format()
    }
}

fn dir_is_writable(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let nonce = TEMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let probe = dir.join(format!(".gauge-write-probe-{}-{nonce}", std::process::id()));
    match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)
    {
        Ok(_) => {
            let _ = fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

fn has_command_on_path(name: &str) -> bool {
    let path_env = std::env::var_os("PATH");
    gauge_paths::program_path(Path::new(name), path_env.as_deref()).is_some()
}

fn detect_linux_system_format() -> Option<LinuxPackageFormat> {
    if has_command_on_path("apt-get") {
        #[expect(
            clippy::disallowed_methods,
            reason = "short-lived dpkg-query probe waited on immediately"
        )]
        let has_deb = Command::new("dpkg-query")
            .args(["-W", "-f=${Status}", "gauge"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .output()
            .is_ok_and(|out| {
                out.status.success()
                    && String::from_utf8_lossy(&out.stdout).contains("install ok installed")
            });
        if has_deb {
            return Some(LinuxPackageFormat::Deb);
        }
    }
    if has_command_on_path("dnf") {
        #[expect(
            clippy::disallowed_methods,
            reason = "short-lived rpm probe waited on immediately"
        )]
        let has_rpm = Command::new("rpm")
            .args(["-q", "gauge"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success());
        if has_rpm {
            return Some(LinuxPackageFormat::Rpm);
        }
    }
    if Path::new("/etc/debian_version").is_file() && has_command_on_path("apt-get") {
        Some(LinuxPackageFormat::Deb)
    } else if (Path::new("/etc/fedora-release").is_file()
        || Path::new("/etc/redhat-release").is_file())
        && has_command_on_path("dnf")
    {
        Some(LinuxPackageFormat::Rpm)
    } else {
        None
    }
}

fn is_cargo_target_build(exe: &Path) -> bool {
    let parts: Vec<String> = exe
        .components()
        .filter_map(|c| match c {
            Component::Normal(name) => Some(name.to_string_lossy().to_ascii_lowercase()),
            _ => None,
        })
        .collect();
    parts.windows(2).any(|pair| {
        pair[0] == "target" && matches!(pair[1].as_str(), "debug" | "release" | "maxperf")
    })
}

fn detect_install_kind_for(exe: &Path, os: TargetOs, probe: &dyn FsProbe) -> InstallKind {
    if is_cargo_target_build(exe) {
        return InstallKind::Development;
    }
    match os {
        TargetOs::Windows => {
            let Some(dir) = exe.parent() else {
                return InstallKind::Development;
            };
            if probe.is_file(&dir.join("unins000.exe")) {
                return InstallKind::WindowsInstaller {
                    dir: dir.to_path_buf(),
                };
            }
            if (probe.is_file(&dir.join("gauged.exe"))
                || probe.is_file(&dir.join("THIRD-PARTY.txt")))
                && probe.is_writable_dir(dir)
                && dir.parent().is_some_and(|p| probe.is_writable_dir(p))
            {
                return InstallKind::WindowsPortable {
                    dir: dir.to_path_buf(),
                };
            }
            InstallKind::Development
        }
        TargetOs::MacOs => {
            // Expect `<...>/<Name>.app/Contents/MacOS/gauge-editor`.
            let Some(macos_dir) = exe.parent() else {
                return InstallKind::Development;
            };
            let Some(contents_dir) = macos_dir.parent() else {
                return InstallKind::Development;
            };
            let Some(app_bundle) = contents_dir.parent() else {
                return InstallKind::Development;
            };
            let is_bundle = macos_dir.file_name().is_some_and(|n| n == "MacOS")
                && contents_dir.file_name().is_some_and(|n| n == "Contents")
                && app_bundle
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("app"));
            if !is_bundle {
                return InstallKind::Development;
            }
            let writable = probe.is_writable_dir(app_bundle)
                && app_bundle
                    .parent()
                    .is_some_and(|p| probe.is_writable_dir(p));
            InstallKind::MacOsBundle {
                app_bundle: app_bundle.to_path_buf(),
                writable,
            }
        }
        TargetOs::Linux => {
            // Expect `<dir>/bin/gauge-editor` with `<dir>/lib`.
            let Some(bin_dir) = exe.parent() else {
                return InstallKind::Development;
            };
            let Some(root_dir) = bin_dir.parent() else {
                return InstallKind::Development;
            };
            if bin_dir.file_name().is_none_or(|n| n != "bin")
                || !probe.is_dir(&root_dir.join("lib"))
            {
                return InstallKind::Development;
            }
            // Only `/opt/gauge` is managed by our `.deb` / `.rpm` packages.
            if root_dir == Path::new("/opt/gauge") {
                return match probe.linux_system_format() {
                    Some(format) => InstallKind::LinuxSystemPackage {
                        dir: root_dir.to_path_buf(),
                        format,
                    },
                    None => InstallKind::Development,
                };
            }
            if probe.is_writable_dir(root_dir)
                && root_dir.parent().is_some_and(|p| probe.is_writable_dir(p))
            {
                return InstallKind::LinuxPortable {
                    dir: root_dir.to_path_buf(),
                };
            }
            InstallKind::Development
        }
    }
}

/// Which architecture suffix release assets use on this machine.
/// `scripts/package-gauge-macos.sh` uses `uname -m` (`arm64` / `x86_64`), while Windows and Linux
/// packaging scripts use `x64`.
fn current_arch_tag() -> &'static str {
    if cfg!(target_arch = "aarch64") {
        "arm64"
    } else if cfg!(all(target_os = "macos", target_arch = "x86_64")) {
        "x86_64"
    } else if cfg!(target_arch = "x86_64") {
        "x64"
    } else {
        std::env::consts::ARCH
    }
}

/// Pick the release package and its matching `.sha256` file for `install` and `arch_tag`.
pub fn pick_asset_for(
    assets: &[ReleaseAsset],
    install: &InstallKind,
    arch_tag: &str,
) -> Option<PickedAsset> {
    let suffix = match install {
        InstallKind::WindowsInstaller { .. } => format!("-windows-{arch_tag}-setup.exe"),
        InstallKind::WindowsPortable { .. } => format!("-windows-{arch_tag}.zip"),
        InstallKind::MacOsBundle { writable: true, .. } => {
            let mac_arch = if arch_tag == "x64" {
                "x86_64"
            } else {
                arch_tag
            };
            format!("-macos-{mac_arch}.zip")
        }
        InstallKind::MacOsBundle {
            writable: false, ..
        } => return None,
        InstallKind::LinuxPortable { .. } => format!("-linux-{arch_tag}.tar.xz"),
        InstallKind::LinuxSystemPackage {
            format: LinuxPackageFormat::Deb,
            ..
        } => format!("-linux-{arch_tag}.deb"),
        InstallKind::LinuxSystemPackage {
            format: LinuxPackageFormat::Rpm,
            ..
        } => format!("-linux-{arch_tag}.rpm"),
        InstallKind::Development => return None,
    };
    let package = assets
        .iter()
        .find(|asset| {
            asset.name.starts_with("Industrial-Gauge-")
                && !asset.name.contains("-source.")
                && asset.name.ends_with(&suffix)
        })?
        .clone();
    let sha_name = format!("{}.sha256", package.name);
    let sha256 = assets.iter().find(|asset| asset.name == sha_name)?.clone();
    Some(PickedAsset { package, sha256 })
}

/// Pick the release package and its `.sha256` companion for the current machine's architecture.
pub fn pick_asset(assets: &[ReleaseAsset], install: &InstallKind) -> Option<PickedAsset> {
    pick_asset_for(assets, install, current_arch_tag())
}

/// Whether this release can be downloaded, verified, and installed in-app for `install`.
pub fn can_self_update(release: &UpdateRelease, install: &InstallKind) -> bool {
    release.check.newer && pick_asset(&release.assets, install).is_some()
}

/// Parse the 64-character hex SHA-256 digest from a `.sha256` checksum file (`<hash>  <name>`).
pub fn parse_sha256(text: &str) -> Option<String> {
    let token = text
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())?
        .split_whitespace()
        .next()?;
    let hex_str = token.trim().to_ascii_lowercase();
    (hex_str.len() == 64 && hex_str.bytes().all(|b| b.is_ascii_hexdigit())).then_some(hex_str)
}

fn validate_safe_segment(value: &str, kind: &str) -> Result<(), String> {
    let trimmed = value.trim();
    if trimmed.is_empty()
        || trimmed == "."
        || trimmed == ".."
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains('\0')
    {
        return Err(format!("unsafe {kind} name: {value:?}"));
    }
    Ok(())
}

fn validate_download_url(url: &str, allow_loopback: bool) -> Result<(), String> {
    if url.starts_with("https://") {
        return Ok(());
    }
    if allow_loopback && let Some(rest) = url.strip_prefix("http://") {
        let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
        if !authority.contains('@')
            && let Some((host, port)) = authority.split_once(':')
            && matches!(host, "127.0.0.1" | "localhost")
            && !port.is_empty()
            && port.bytes().all(|b| b.is_ascii_digit())
        {
            return Ok(());
        }
    }
    Err(format!("refusing non-HTTPS update URL: {url}"))
}

fn updates_cache_root() -> Result<PathBuf, String> {
    gauge_paths::cache_dir()
        .map(|dir| dir.join("updates"))
        .ok_or_else(|| "no user cache folder is available for updates".to_owned())
}

/// Download the matching package for `install` into Gauge's user cache directory and verify its
/// SHA-256 against the release's `.sha256` checksum asset.
pub fn download_and_verify(
    release: &UpdateRelease,
    install: &InstallKind,
    on_progress: impl FnMut(DownloadProgress),
) -> Result<DownloadedUpdate, String> {
    let cache_root = updates_cache_root()?;
    download_and_verify_into(release, install, &cache_root, on_progress)
}

/// Download and verify into an explicit `cache_root`.
pub fn download_and_verify_into(
    release: &UpdateRelease,
    install: &InstallKind,
    cache_root: &Path,
    on_progress: impl FnMut(DownloadProgress),
) -> Result<DownloadedUpdate, String> {
    let allow_loopback = std::env::var_os("GAUGE_UPDATE_RELEASES_URL").is_some();
    download_and_verify_with_url_policy(release, install, cache_root, allow_loopback, on_progress)
}

fn download_and_verify_with_url_policy(
    release: &UpdateRelease,
    install: &InstallKind,
    cache_root: &Path,
    allow_loopback: bool,
    mut on_progress: impl FnMut(DownloadProgress),
) -> Result<DownloadedUpdate, String> {
    let version = release
        .check
        .latest
        .as_deref()
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .ok_or_else(|| "release has no version".to_owned())?;
    validate_safe_segment(version, "version")?;
    let picked = pick_asset(&release.assets, install)
        .ok_or_else(|| "no verified package for this platform on the release".to_owned())?;
    validate_safe_segment(&picked.package.name, "asset")?;
    validate_download_url(&picked.package.download_url, allow_loopback)?;
    validate_download_url(&picked.sha256.download_url, allow_loopback)?;

    let version_dir = cache_root.join(version);
    fs::create_dir_all(&version_dir)
        .map_err(|error| format!("could not create update folder: {error}"))?;

    // 1. Fetch and parse the companion `.sha256` file first so we fail fast if missing/malformed.
    let agent = download_agent(allow_loopback);
    let mut sha_response = agent
        .get(&picked.sha256.download_url)
        .header("User-Agent", concat!("gauge/", env!("CARGO_PKG_VERSION")))
        .call()
        .map_err(|error| format!("could not download checksum: {error}"))?;
    let sha_status = sha_response.status().as_u16();
    if !(200..300).contains(&sha_status) {
        return Err(format!("checksum download returned HTTP {sha_status}"));
    }
    let sha_text = sha_response
        .body_mut()
        .read_to_string()
        .map_err(|error| format!("could not read checksum: {error}"))?;
    let expected_sha = parse_sha256(&sha_text)
        .ok_or_else(|| "checksum file did not contain a SHA-256 hash".to_owned())?;

    let final_path = version_dir.join(&picked.package.name);
    // If an already-verified copy is sitting in the cache from a previous attempt, reuse it.
    if final_path.is_file() && file_matches_sha256(&final_path, &expected_sha).unwrap_or(false) {
        let size = fs::metadata(&final_path)
            .map(|m| m.len())
            .unwrap_or(picked.package.size);
        on_progress(DownloadProgress {
            downloaded: size,
            total: Some(size),
        });
        return Ok(DownloadedUpdate {
            version: version.to_owned(),
            install: install.clone(),
            archive_path: final_path,
            asset_name: picked.package.name,
            sha256: expected_sha,
        });
    }

    // 2. Stream the package archive to a unique `.part` file while hashing.
    let nonce = TEMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let part_path = version_dir.join(format!(
        "{}.part.{}.{nonce}",
        picked.package.name,
        std::process::id()
    ));
    let _ = fs::remove_file(&part_path);

    let mut response = agent
        .get(&picked.package.download_url)
        .header("User-Agent", concat!("gauge/", env!("CARGO_PKG_VERSION")))
        .call()
        .map_err(|error| format!("could not download update: {error}"))?;
    let status = response.status().as_u16();
    if !(200..300).contains(&status) {
        return Err(format!("update download returned HTTP {status}"));
    }
    let header_len = response
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&n| n > 0);
    let total = header_len.or_else(|| (picked.package.size > 0).then_some(picked.package.size));

    let mut file = File::create(&part_path)
        .map_err(|error| format!("could not write update file: {error}"))?;
    let mut reader = response.body_mut().as_reader();
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut downloaded: u64 = 0;
    let mut last_reported: u64 = 0;
    on_progress(DownloadProgress {
        downloaded: 0,
        total,
    });

    loop {
        let n = match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(error) => {
                drop(file);
                let _ = fs::remove_file(&part_path);
                return Err(format!("download interrupted: {error}"));
            }
        };
        if let Err(error) = file.write_all(&buf[..n]) {
            drop(file);
            let _ = fs::remove_file(&part_path);
            return Err(format!("could not save update: {error}"));
        }
        hasher.update(&buf[..n]);
        downloaded += n as u64;
        if downloaded.saturating_sub(last_reported) >= 128 * 1024 {
            last_reported = downloaded;
            on_progress(DownloadProgress { downloaded, total });
        }
    }
    if let Err(error) = file.flush() {
        drop(file);
        let _ = fs::remove_file(&part_path);
        return Err(format!("could not finish writing update: {error}"));
    }
    drop(file);
    on_progress(DownloadProgress { downloaded, total });

    let actual_sha = hex::encode(hasher.finalize());
    if actual_sha != expected_sha {
        let _ = fs::remove_file(&part_path);
        return Err(format!(
            "checksum mismatch for {} (expected {}, got {})",
            picked.package.name, expected_sha, actual_sha
        ));
    }

    if final_path.exists() {
        let _ = fs::remove_file(&final_path);
    }
    fs::rename(&part_path, &final_path)
        .map_err(|error| format!("could not finalize update file: {error}"))?;

    Ok(DownloadedUpdate {
        version: version.to_owned(),
        install: install.clone(),
        archive_path: final_path,
        asset_name: picked.package.name,
        sha256: expected_sha,
    })
}

fn file_matches_sha256(path: &Path, expected: &str) -> std::io::Result<bool> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()) == expected)
}

/// Re-verify the downloaded archive's SHA-256, pre-unpack/validate it, and launch the platform
/// updater to swap and relaunch once this process exits.
pub fn stage_and_install(
    downloaded: &DownloadedUpdate,
    relaunch_project: Option<&Path>,
) -> Result<(), String> {
    stage_and_install_for_pid(downloaded, relaunch_project, std::process::id())
}

fn stage_and_install_for_pid(
    downloaded: &DownloadedUpdate,
    relaunch_project: Option<&Path>,
    pid: u32,
) -> Result<(), String> {
    // Re-verify right before extraction/execution because background prefetch may have happened
    // hours earlier.
    let expected_sha = parse_sha256(&downloaded.sha256)
        .ok_or_else(|| "missing SHA-256 digest for downloaded update".to_owned())?;
    let verified = file_matches_sha256(&downloaded.archive_path, &expected_sha)
        .map_err(|error| format!("could not verify downloaded update: {error}"))?;
    if !verified {
        let _ = fs::remove_file(&downloaded.archive_path);
        return Err(format!(
            "downloaded update {} no longer matches its SHA-256 checksum",
            downloaded.asset_name
        ));
    }

    let stage_root = downloaded
        .archive_path
        .parent()
        .ok_or_else(|| "downloaded update has no parent folder".to_owned())?
        .join(format!("stage-{pid}"));
    let _ = fs::remove_dir_all(&stage_root);
    let unpacked_dir = stage_root.join("unpacked");

    match &downloaded.install {
        InstallKind::Development => {
            Err("in-app self-update is disabled for local development builds".into())
        }
        InstallKind::MacOsBundle {
            writable: false, ..
        } => Err("the app bundle folder is not writable by this user".into()),
        InstallKind::LinuxPortable { dir } => {
            fs::create_dir_all(&unpacked_dir)
                .map_err(|error| format!("could not create staging folder: {error}"))?;
            extract_tar_xz(&downloaded.archive_path, &unpacked_dir)?;
            let staged_dir = find_linux_portable_root(&unpacked_dir)?;
            spawn_unix_swap_helper(
                pid,
                dir,
                &staged_dir,
                &stage_root,
                &dir.join("bin").join("gauged"),
                "linux",
                relaunch_project,
            )?;
            Ok(())
        }
        InstallKind::MacOsBundle {
            app_bundle,
            writable: true,
        } => {
            fs::create_dir_all(&unpacked_dir)
                .map_err(|error| format!("could not create staging folder: {error}"))?;
            extract_macos_zip(&downloaded.archive_path, &unpacked_dir)?;
            let staged_app = find_macos_app_bundle(&unpacked_dir)?;
            // Best-effort clear quarantine so macOS does not block relaunching the updated app.
            #[expect(
                clippy::disallowed_methods,
                reason = "short-lived xattr call waited on immediately before swap"
            )]
            let _ = Command::new("xattr")
                .args(["-dr", "com.apple.quarantine"])
                .arg(&staged_app)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            spawn_unix_swap_helper(
                pid,
                app_bundle,
                &staged_app,
                &stage_root,
                &app_bundle.join("Contents/MacOS/gauged"),
                "macos",
                relaunch_project,
            )?;
            Ok(())
        }
        InstallKind::WindowsInstaller { dir } => {
            fs::create_dir_all(&stage_root)
                .map_err(|error| format!("could not create staging folder: {error}"))?;
            spawn_windows_installer_helper(
                pid,
                dir,
                &downloaded.archive_path,
                &stage_root,
                relaunch_project,
            )?;
            Ok(())
        }
        InstallKind::WindowsPortable { dir } => {
            fs::create_dir_all(&unpacked_dir)
                .map_err(|error| format!("could not create staging folder: {error}"))?;
            extract_windows_zip(&downloaded.archive_path, &unpacked_dir)?;
            let staged_dir = find_windows_portable_root(&unpacked_dir)?;
            spawn_windows_portable_helper(pid, dir, &staged_dir, &stage_root, relaunch_project)?;
            Ok(())
        }
        InstallKind::LinuxSystemPackage { dir, format } => install_linux_system_package(
            pid,
            dir,
            *format,
            &downloaded.archive_path,
            &stage_root,
            relaunch_project,
        ),
    }
}

fn extract_tar_xz(archive: &Path, into: &Path) -> Result<(), String> {
    #[expect(
        clippy::disallowed_methods,
        reason = "short-lived tar extraction waited on immediately before swap"
    )]
    let output = Command::new("tar")
        .arg("-xJf")
        .arg(archive)
        .arg("-C")
        .arg(into)
        .output()
        .map_err(|error| format!("could not run tar: {error}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "could not unpack update archive: {}",
            stderr.trim()
        ));
    }
    Ok(())
}

fn extract_macos_zip(archive: &Path, into: &Path) -> Result<(), String> {
    #[expect(
        clippy::disallowed_methods,
        reason = "short-lived ditto extraction waited on immediately before swap"
    )]
    let output = Command::new("ditto")
        .args(["-xk"])
        .arg(archive)
        .arg(into)
        .output()
        .map_err(|error| format!("could not run ditto: {error}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("could not unpack macOS update: {}", stderr.trim()));
    }
    Ok(())
}

fn extract_windows_zip(archive: &Path, into: &Path) -> Result<(), String> {
    // Windows 10 1803+ / 11 ships bsdtar (`tar.exe`), which handles zip fast and reliably.
    #[expect(
        clippy::disallowed_methods,
        reason = "short-lived bsdtar extraction waited on immediately before swap"
    )]
    let tar_ok = Command::new("tar")
        .arg("-xf")
        .arg(archive)
        .arg("-C")
        .arg(into)
        .output();
    if let Ok(output) = tar_ok
        && output.status.success()
    {
        return Ok(());
    }
    // Pass paths via environment variables (PowerShell `-Command` string mode does not bind `$args`).
    #[expect(
        clippy::disallowed_methods,
        reason = "short-lived Expand-Archive extraction waited on immediately before swap"
    )]
    let output = Command::new("powershell")
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Expand-Archive -LiteralPath $env:GAUGE_ZIP_SRC -DestinationPath $env:GAUGE_ZIP_DST -Force",
        ])
        .env("GAUGE_ZIP_SRC", archive)
        .env("GAUGE_ZIP_DST", into)
        .output()
        .map_err(|error| format!("could not unpack Windows zip: {error}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("could not unpack Windows zip: {}", stderr.trim()));
    }
    Ok(())
}

fn find_linux_portable_root(unpacked_dir: &Path) -> Result<PathBuf, String> {
    if unpacked_dir.join("bin/gauge-editor").is_file() {
        return Ok(unpacked_dir.to_path_buf());
    }
    for entry in fs::read_dir(unpacked_dir)
        .map_err(|error| format!("could not inspect unpacked update: {error}"))?
    {
        let path = entry
            .map_err(|error| format!("could not read unpacked entry: {error}"))?
            .path();
        if path.is_dir() && path.join("bin/gauge-editor").is_file() {
            return Ok(path);
        }
    }
    Err("unpacked Linux update did not contain bin/gauge-editor".into())
}

fn find_macos_app_bundle(unpacked_dir: &Path) -> Result<PathBuf, String> {
    for entry in fs::read_dir(unpacked_dir)
        .map_err(|error| format!("could not inspect unpacked macOS update: {error}"))?
    {
        let path = entry
            .map_err(|error| format!("could not read unpacked entry: {error}"))?
            .path();
        if path.is_dir()
            && path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("app"))
            && path.join("Contents/MacOS/gauge-editor").is_file()
        {
            return Ok(path);
        }
    }
    Err("unpacked macOS update did not contain GAUGE.app".into())
}

fn find_windows_portable_root(unpacked_dir: &Path) -> Result<PathBuf, String> {
    if unpacked_dir.join("gauge-editor.exe").is_file() {
        return Ok(unpacked_dir.to_path_buf());
    }
    for entry in fs::read_dir(unpacked_dir)
        .map_err(|error| format!("could not inspect unpacked Windows update: {error}"))?
    {
        let path = entry
            .map_err(|error| format!("could not read unpacked entry: {error}"))?
            .path();
        if path.is_dir() && path.join("gauge-editor.exe").is_file() {
            return Ok(path);
        }
    }
    Err("unpacked Windows update did not contain gauge-editor.exe".into())
}

/// POSIX shell helper: waits for the old editor PID to exit (aborting if it never exits), stops
/// any lingering `gauged` whose executable starts with `$GAUGED`, stages onto the target's
/// filesystem so the final swap is an atomic rename (with rollback on failure), relaunches the new
/// editor, and cleans up.
const UNIX_SWAP_SCRIPT: &str = r#"#!/bin/sh
set -u
PID="$1"
TARGET="$2"
STAGED="$3"
GAUGED="$4"
MODE="$5"
PROJECT="$6"
STAGE_ROOT="$7"

PARENT="$(dirname "$TARGET")"
BACKUP="$PARENT/.gauge-update-backup-$PID"
LOCAL_STAGED="$PARENT/.gauge-update-new-$PID"

# Wait up to 30 seconds for the editor process to exit cleanly.
i=0
while [ "$i" -lt 300 ]; do
    if ! kill -0 "$PID" 2>/dev/null; then
        break
    fi
    sleep 0.1
    i=$((i + 1))
done

# Abort without modifying TARGET if the editor is still running.
if kill -0 "$PID" 2>/dev/null; then
    rm -rf "$STAGE_ROOT"
    exit 1
fi

# Stop any gauged process whose argv[0] matches $GAUGED exactly (never matching this shell).
if [ -n "$GAUGED" ]; then
    KPIDS="$(GAUGED_BIN="$GAUGED" ps -eo pid=,args= 2>/dev/null | awk '
        BEGIN { bin = ENVIRON["GAUGED_BIN"]; len = length(bin) }
        {
            sub(/^[[:space:]]+/, "")
            sp = index($0, " ")
            if (sp == 0) next
            p = substr($0, 1, sp - 1)
            cmd = substr($0, sp + 1)
            sub(/^[[:space:]]+/, "", cmd)
            if (substr(cmd, 1, len) == bin && (length(cmd) == len || substr(cmd, len + 1, 1) == " ")) {
                print p
            }
        }
    ')"
    for kpid in $KPIDS; do
        [ -n "$kpid" ] && kill -TERM "$kpid" 2>/dev/null || true
    done
    sleep 0.2
fi

rm -rf "$BACKUP" "$LOCAL_STAGED"

# Move or copy staged payload onto the same filesystem as TARGET so the swap is atomic.
if ! mv "$STAGED" "$LOCAL_STAGED" 2>/dev/null; then
    rm -rf "$LOCAL_STAGED"
    if [ "$MODE" = "macos" ] && command -v ditto >/dev/null 2>&1; then
        ditto "$STAGED" "$LOCAL_STAGED" || { rm -rf "$LOCAL_STAGED" "$STAGE_ROOT"; exit 1; }
    else
        cp -a "$STAGED" "$LOCAL_STAGED" || { rm -rf "$LOCAL_STAGED" "$STAGE_ROOT"; exit 1; }
    fi
fi

# Atomic same-filesystem swap with rollback on failure.
if ! mv "$TARGET" "$BACKUP"; then
    rm -rf "$LOCAL_STAGED" "$STAGE_ROOT"
    exit 1
fi
if ! mv "$LOCAL_STAGED" "$TARGET"; then
    mv "$BACKUP" "$TARGET" 2>/dev/null || true
    rm -rf "$LOCAL_STAGED" "$STAGE_ROOT"
    exit 1
fi

# Relaunch the updated editor.
if [ "$MODE" = "macos" ]; then
    if [ -n "$PROJECT" ]; then
        open -n "$TARGET" --args "$PROJECT" >/dev/null 2>&1 &
    else
        open -n "$TARGET" >/dev/null 2>&1 &
    fi
else
    if [ -n "$PROJECT" ]; then
        nohup "$TARGET/bin/gauge-editor" "$PROJECT" >/dev/null 2>&1 &
    else
        nohup "$TARGET/bin/gauge-editor" >/dev/null 2>&1 &
    fi
fi

rm -rf "$BACKUP" "$STAGE_ROOT"
"#;

/// POSIX helper spawned after `pkexec apt-get/dnf install` finishes: waits for the old editor to
/// exit cleanly, stops the old `gauged`, and launches the newly installed `/opt/gauge`
/// editor so the link inbox socket and daemon hand off cleanly.
const LINUX_SYSTEM_RELAUNCH_SCRIPT: &str = r#"#!/bin/sh
set -u
PID="$1"
EDITOR_BIN="$2"
GAUGED="$3"
PROJECT="$4"
STAGE_ROOT="$5"

i=0
while [ "$i" -lt 300 ]; do
    if ! kill -0 "$PID" 2>/dev/null; then
        break
    fi
    sleep 0.1
    i=$((i + 1))
done

if kill -0 "$PID" 2>/dev/null; then
    rm -rf "$STAGE_ROOT"
    exit 1
fi

if [ -n "$GAUGED" ]; then
    KPIDS="$(GAUGED_BIN="$GAUGED" ps -eo pid=,args= 2>/dev/null | awk '
        BEGIN { bin = ENVIRON["GAUGED_BIN"]; len = length(bin) }
        {
            sub(/^[[:space:]]+/, "")
            sp = index($0, " ")
            if (sp == 0) next
            p = substr($0, 1, sp - 1)
            cmd = substr($0, sp + 1)
            sub(/^[[:space:]]+/, "", cmd)
            if (substr(cmd, 1, len) == bin && (length(cmd) == len || substr(cmd, len + 1, 1) == " ")) {
                print p
            }
        }
    ')"
    for kpid in $KPIDS; do
        [ -n "$kpid" ] && kill -TERM "$kpid" 2>/dev/null || true
    done
    sleep 0.2
fi

if [ -n "$PROJECT" ]; then
    nohup "$EDITOR_BIN" "$PROJECT" >/dev/null 2>&1 &
else
    nohup "$EDITOR_BIN" >/dev/null 2>&1 &
fi

rm -rf "$STAGE_ROOT"
"#;

fn spawn_unix_swap_helper(
    pid: u32,
    target: &Path,
    staged: &Path,
    stage_root: &Path,
    gauged: &Path,
    mode: &str,
    project: Option<&Path>,
) -> Result<(), String> {
    let script_path = stage_root.join("apply-update.sh");
    fs::write(&script_path, UNIX_SWAP_SCRIPT)
        .map_err(|error| format!("could not write updater script: {error}"))?;
    let mut cmd = Command::new("/bin/sh");
    cmd.arg(&script_path)
        .arg(pid.to_string())
        .arg(target)
        .arg(staged)
        .arg(gauged)
        .arg(mode)
        .arg(project.map_or_else(|| PathBuf::from(""), Path::to_path_buf))
        .arg(stage_root)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    detach_child(&mut cmd);
    #[expect(
        clippy::disallowed_methods,
        reason = "updater helper must outlive the exiting editor to swap binaries and relaunch"
    )]
    cmd.spawn()
        .map_err(|error| format!("could not start updater helper: {error}"))?;
    Ok(())
}

/// PowerShell helper for Inno Setup per-user updates on Windows.
const WINDOWS_INSTALLER_SCRIPT: &str = r#"param(
    [Parameter(Mandatory=$true)][int]$EditorPid,
    [Parameter(Mandatory=$true)][string]$TargetDir,
    [Parameter(Mandatory=$true)][string]$InstallerPath,
    [string]$ProjectPath = '',
    [Parameter(Mandatory=$true)][string]$StageRoot
)
$ErrorActionPreference = 'Stop'
function Quote-Win32Arg([string]$s) {
    $escaped = [regex]::Replace($s, '(\\*)"', '$1$1\"')
    $escaped = [regex]::Replace($escaped, '(\\+)$', '$1$1')
    return '"' + $escaped + '"'
}

for ($i = 0; $i -lt 300; $i++) {
    if (-not (Get-Process -Id $EditorPid -ErrorAction SilentlyContinue)) { break }
    Start-Sleep -Milliseconds 100
}
if (Get-Process -Id $EditorPid -ErrorAction SilentlyContinue) {
    Remove-Item -LiteralPath $StageRoot -Recurse -Force -ErrorAction SilentlyContinue
    exit 1
}

$targetPrefix = $TargetDir.TrimEnd('\') + '\'
Get-Process -ErrorAction SilentlyContinue | Where-Object {
    $_.Path -and $_.Path.StartsWith($targetPrefix, [System.StringComparison]::OrdinalIgnoreCase)
} | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 250

$dirArg = '/DIR=' + (Quote-Win32Arg $TargetDir)
$installerArgs = "/SILENT /SUPPRESSMSGBOXES /CLOSEAPPLICATIONS /NORESTART /SP- $dirArg"
$proc = Start-Process -FilePath $InstallerPath -ArgumentList $installerArgs -Wait -PassThru
$editor = Join-Path $TargetDir 'gauge-editor.exe'
if ($proc.ExitCode -eq 0 -and (Test-Path $editor)) {
    if ($ProjectPath) {
        Start-Process -FilePath $editor -ArgumentList (Quote-Win32Arg $ProjectPath)
    } else {
        Start-Process -FilePath $editor
    }
}
Remove-Item -LiteralPath $StageRoot -Recurse -Force -ErrorAction SilentlyContinue
"#;

/// PowerShell helper for portable zip updates on Windows.
const WINDOWS_PORTABLE_SCRIPT: &str = r#"param(
    [Parameter(Mandatory=$true)][int]$EditorPid,
    [Parameter(Mandatory=$true)][string]$TargetDir,
    [Parameter(Mandatory=$true)][string]$StagedDir,
    [string]$ProjectPath = '',
    [Parameter(Mandatory=$true)][string]$StageRoot
)
$ErrorActionPreference = 'Stop'
function Quote-Win32Arg([string]$s) {
    $escaped = [regex]::Replace($s, '(\\*)"', '$1$1\"')
    $escaped = [regex]::Replace($escaped, '(\\+)$', '$1$1')
    return '"' + $escaped + '"'
}
function Relaunch-Editor([string]$dir, [string]$proj) {
    $editor = Join-Path $dir 'gauge-editor.exe'
    if (Test-Path $editor) {
        if ($proj) {
            Start-Process -FilePath $editor -ArgumentList (Quote-Win32Arg $proj)
        } else {
            Start-Process -FilePath $editor
        }
    }
}

for ($i = 0; $i -lt 300; $i++) {
    if (-not (Get-Process -Id $EditorPid -ErrorAction SilentlyContinue)) { break }
    Start-Sleep -Milliseconds 100
}
if (Get-Process -Id $EditorPid -ErrorAction SilentlyContinue) {
    Remove-Item -LiteralPath $StageRoot -Recurse -Force -ErrorAction SilentlyContinue
    exit 1
}

$targetPrefix = $TargetDir.TrimEnd('\') + '\'
Get-Process -ErrorAction SilentlyContinue | Where-Object {
    $_.Path -and $_.Path.StartsWith($targetPrefix, [System.StringComparison]::OrdinalIgnoreCase)
} | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 250

$parent = Split-Path -Parent $TargetDir
$backup = Join-Path $parent ".gauge-update-backup-$EditorPid"
$localStaged = Join-Path $parent ".gauge-update-new-$EditorPid"
if (Test-Path $backup) { Remove-Item -LiteralPath $backup -Recurse -Force }
if (Test-Path $localStaged) { Remove-Item -LiteralPath $localStaged -Recurse -Force }

try {
    Move-Item -LiteralPath $StagedDir -Destination $localStaged
} catch {
    Remove-Item -LiteralPath $localStaged -Recurse -Force -ErrorAction SilentlyContinue
    Copy-Item -LiteralPath $StagedDir -Destination $localStaged -Recurse -Force
}

$movedTarget = $false
for ($attempt = 0; $attempt -lt 20; $attempt++) {
    try {
        Move-Item -LiteralPath $TargetDir -Destination $backup
        $movedTarget = $true
        break
    } catch {
        Start-Sleep -Milliseconds 200
    }
}
if (-not $movedTarget) {
    Remove-Item -LiteralPath $localStaged -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $StageRoot -Recurse -Force -ErrorAction SilentlyContinue
    Relaunch-Editor $TargetDir $ProjectPath
    exit 1
}

try {
    Move-Item -LiteralPath $localStaged -Destination $TargetDir
} catch {
    Move-Item -LiteralPath $backup -Destination $TargetDir -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $localStaged -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $StageRoot -Recurse -Force -ErrorAction SilentlyContinue
    Relaunch-Editor $TargetDir $ProjectPath
    exit 1
}

Relaunch-Editor $TargetDir $ProjectPath
Remove-Item -LiteralPath $backup -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath $StageRoot -Recurse -Force -ErrorAction SilentlyContinue
"#;

fn spawn_windows_installer_helper(
    pid: u32,
    target_dir: &Path,
    installer_path: &Path,
    stage_root: &Path,
    project: Option<&Path>,
) -> Result<(), String> {
    let script_path = stage_root.join("apply-installer.ps1");
    fs::write(&script_path, WINDOWS_INSTALLER_SCRIPT)
        .map_err(|error| format!("could not write Windows updater script: {error}"))?;
    let mut cmd = Command::new("powershell");
    cmd.args([
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
    ])
    .arg(&script_path)
    .arg("-EditorPid")
    .arg(pid.to_string())
    .arg("-TargetDir")
    .arg(target_dir)
    .arg("-InstallerPath")
    .arg(installer_path)
    .arg("-StageRoot")
    .arg(stage_root);
    // Omit -ProjectPath when empty: PowerShell 5.1's -File parser drops empty "" args.
    if let Some(project) = project.filter(|p| !p.as_os_str().is_empty()) {
        cmd.arg("-ProjectPath").arg(project);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    detach_child(&mut cmd);
    #[expect(
        clippy::disallowed_methods,
        reason = "updater helper must outlive the exiting editor to run setup.exe and relaunch"
    )]
    cmd.spawn()
        .map_err(|error| format!("could not launch Windows installer helper: {error}"))?;
    Ok(())
}

fn spawn_windows_portable_helper(
    pid: u32,
    target_dir: &Path,
    staged_dir: &Path,
    stage_root: &Path,
    project: Option<&Path>,
) -> Result<(), String> {
    let script_path = stage_root.join("apply-portable.ps1");
    fs::write(&script_path, WINDOWS_PORTABLE_SCRIPT)
        .map_err(|error| format!("could not write Windows updater script: {error}"))?;
    let mut cmd = Command::new("powershell");
    cmd.args([
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
    ])
    .arg(&script_path)
    .arg("-EditorPid")
    .arg(pid.to_string())
    .arg("-TargetDir")
    .arg(target_dir)
    .arg("-StagedDir")
    .arg(staged_dir)
    .arg("-StageRoot")
    .arg(stage_root);
    if let Some(project) = project.filter(|p| !p.as_os_str().is_empty()) {
        cmd.arg("-ProjectPath").arg(project);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    detach_child(&mut cmd);
    #[expect(
        clippy::disallowed_methods,
        reason = "updater helper must outlive the exiting editor to swap binaries and relaunch"
    )]
    cmd.spawn()
        .map_err(|error| format!("could not launch Windows updater helper: {error}"))?;
    Ok(())
}

fn install_linux_system_package(
    pid: u32,
    install_dir: &Path,
    format: LinuxPackageFormat,
    package_path: &Path,
    stage_root: &Path,
    project: Option<&Path>,
) -> Result<(), String> {
    let mut pkexec = Command::new("pkexec");
    let tool = match format {
        LinuxPackageFormat::Deb => {
            pkexec.args([
                "env",
                "DEBIAN_FRONTEND=noninteractive",
                "apt-get",
                "install",
                "-y",
            ]);
            "apt-get"
        }
        LinuxPackageFormat::Rpm => {
            pkexec.args(["dnf", "install", "-y"]);
            "dnf"
        }
    };
    #[expect(
        clippy::disallowed_methods,
        reason = "pkexec package install is waited on directly so cancellation keeps the editor open"
    )]
    let output = pkexec.arg(package_path).output().map_err(|error| {
        format!(
            "Verified update saved to {}. Install with: sudo {tool} install {} ({error})",
            package_path.display(),
            package_path.display()
        )
    })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let detail = stderr.trim();
        return Err(if detail.is_empty() {
            format!(
                "system package install was cancelled (package kept at {})",
                package_path.display()
            )
        } else {
            format!("system package install failed: {detail}")
        });
    }

    fs::create_dir_all(stage_root)
        .map_err(|error| format!("could not create relaunch folder: {error}"))?;
    let script_path = stage_root.join("relaunch.sh");
    fs::write(&script_path, LINUX_SYSTEM_RELAUNCH_SCRIPT)
        .map_err(|error| format!("could not write relaunch script: {error}"))?;
    let mut relaunch = Command::new("/bin/sh");
    relaunch
        .arg(&script_path)
        .arg(pid.to_string())
        .arg(install_dir.join("bin/gauge-editor"))
        .arg(install_dir.join("bin/gauged"))
        .arg(project.map_or_else(|| PathBuf::from(""), Path::to_path_buf))
        .arg(stage_root)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    detach_child(&mut relaunch);
    #[expect(
        clippy::disallowed_methods,
        reason = "relaunch helper must outlive the exiting editor to hand off socket and gauged cleanly"
    )]
    relaunch
        .spawn()
        .map_err(|error| format!("updated package installed, but could not relaunch: {error}"))?;
    Ok(())
}

#[cfg(windows)]
fn detach_child(cmd: &mut Command) {
    use std::os::windows::process::CommandExt;
    const DETACHED_PROCESS: u32 = 0x0000_0008;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    cmd.creation_flags(DETACHED_PROCESS | CREATE_NO_WINDOW);
}

#[cfg(unix)]
fn detach_child(cmd: &mut Command) {
    use std::os::unix::process::CommandExt;
    cmd.process_group(0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::HashSet;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;
    use std::thread;

    struct FakeProbe {
        files: HashSet<PathBuf>,
        dirs: HashSet<PathBuf>,
        writable: HashSet<PathBuf>,
        linux_format: Option<LinuxPackageFormat>,
    }

    impl FsProbe for FakeProbe {
        fn is_file(&self, path: &Path) -> bool {
            self.files.contains(path)
        }
        fn is_dir(&self, path: &Path) -> bool {
            self.dirs.contains(path)
        }
        fn is_writable_dir(&self, dir: &Path) -> bool {
            self.writable.contains(dir)
        }
        fn linux_system_format(&self) -> Option<LinuxPackageFormat> {
            self.linux_format
        }
    }

    #[test]
    fn versions_read_as_numbers() {
        assert_eq!(version("v1.2.3"), Some((1, 2, 3)));
        assert_eq!(version("0.1"), Some((0, 1, 0)));
        assert_eq!(version("v2.0.0-rc.1"), Some((2, 0, 0)));
        assert_eq!(version("1.2.3.4"), None);
        assert_eq!(version("nightly"), None);
    }

    #[test]
    fn url_validation_enforces_https_and_rejects_userinfo_bypass() {
        assert!(validate_download_url("https://github.com/a/b", false).is_ok());
        assert!(validate_download_url("http://127.0.0.1:8080/pkg", false).is_err());
        assert!(validate_download_url("http://127.0.0.1:8080/pkg", true).is_ok());
        assert!(validate_download_url("http://localhost:8080/pkg", true).is_ok());
        assert!(validate_download_url("http://localhost:80@evil.com/pkg", true).is_err());
        assert!(validate_download_url("http://127.0.0.1:80@evil.com/pkg", true).is_err());
    }

    #[test]
    fn parses_release_assets_and_picks_per_platform() {
        let releases = json!([
            {
                "tag_name": "v0.2.0",
                "draft": false,
                "html_url": "https://github.com/imjunseong958-droid/gauge/releases/tag/v0.2.0",
                "assets": [
                    { "name": "Industrial-Gauge-0.2.0-windows-x64-setup.exe", "browser_download_url": "https://example.com/setup.exe", "size": 100 },
                    { "name": "Industrial-Gauge-0.2.0-windows-x64-setup.exe.sha256", "browser_download_url": "https://example.com/setup.exe.sha256", "size": 90 },
                    { "name": "Industrial-Gauge-0.2.0-windows-x64.zip", "browser_download_url": "https://example.com/win.zip", "size": 120 },
                    { "name": "Industrial-Gauge-0.2.0-windows-x64.zip.sha256", "browser_download_url": "https://example.com/win.zip.sha256", "size": 90 },
                    { "name": "Industrial-Gauge-0.2.0-macos-arm64.zip", "browser_download_url": "https://example.com/mac-arm.zip", "size": 80 },
                    { "name": "Industrial-Gauge-0.2.0-macos-arm64.zip.sha256", "browser_download_url": "https://example.com/mac-arm.zip.sha256", "size": 90 },
                    { "name": "Industrial-Gauge-0.2.0-macos-x86_64.zip", "browser_download_url": "https://example.com/mac-x86.zip", "size": 80 },
                    { "name": "Industrial-Gauge-0.2.0-macos-x86_64.zip.sha256", "browser_download_url": "https://example.com/mac-x86.zip.sha256", "size": 90 },
                    { "name": "Industrial-Gauge-0.2.0-linux-x64.tar.xz", "browser_download_url": "https://example.com/lin.tar.xz", "size": 95 },
                    { "name": "Industrial-Gauge-0.2.0-linux-x64.tar.xz.sha256", "browser_download_url": "https://example.com/lin.tar.xz.sha256", "size": 90 },
                    { "name": "Industrial-Gauge-0.2.0-linux-x64.deb", "browser_download_url": "https://example.com/lin.deb", "size": 96 },
                    { "name": "Industrial-Gauge-0.2.0-linux-x64.deb.sha256", "browser_download_url": "https://example.com/lin.deb.sha256", "size": 90 },
                    { "name": "Industrial-Gauge-0.2.0-linux-x64-source.tar.part-00", "browser_download_url": "https://example.com/src.tar", "size": 999 }
                ]
            }
        ]);
        let found = newest_release(&releases, "0.1.7");
        assert!(found.check.newer);
        assert_eq!(found.check.latest.as_deref(), Some("0.2.0"));

        let win_inst = pick_asset_for(
            &found.assets,
            &InstallKind::WindowsInstaller {
                dir: PathBuf::from("C:/Users/me/AppData/Local/Programs/GAUGE"),
            },
            "x64",
        )
        .unwrap();
        assert_eq!(
            win_inst.package.name,
            "Industrial-Gauge-0.2.0-windows-x64-setup.exe"
        );
        assert_eq!(
            win_inst.sha256.name,
            "Industrial-Gauge-0.2.0-windows-x64-setup.exe.sha256"
        );

        let mac_arm = pick_asset_for(
            &found.assets,
            &InstallKind::MacOsBundle {
                app_bundle: PathBuf::from("/Applications/GAUGE.app"),
                writable: true,
            },
            "arm64",
        )
        .unwrap();
        assert_eq!(
            mac_arm.package.name,
            "Industrial-Gauge-0.2.0-macos-arm64.zip"
        );

        let mac_intel = pick_asset_for(
            &found.assets,
            &InstallKind::MacOsBundle {
                app_bundle: PathBuf::from("/Applications/GAUGE.app"),
                writable: true,
            },
            "x86_64",
        )
        .unwrap();
        assert_eq!(
            mac_intel.package.name,
            "Industrial-Gauge-0.2.0-macos-x86_64.zip"
        );

        let linux_portable = pick_asset_for(
            &found.assets,
            &InstallKind::LinuxPortable {
                dir: PathBuf::from("/home/me/Industrial-Gauge"),
            },
            "x64",
        )
        .unwrap();
        assert_eq!(
            linux_portable.package.name,
            "Industrial-Gauge-0.2.0-linux-x64.tar.xz"
        );

        let linux_deb = pick_asset_for(
            &found.assets,
            &InstallKind::LinuxSystemPackage {
                dir: PathBuf::from("/opt/gauge"),
                format: LinuxPackageFormat::Deb,
            },
            "x64",
        )
        .unwrap();
        assert_eq!(
            linux_deb.package.name,
            "Industrial-Gauge-0.2.0-linux-x64.deb"
        );

        assert!(pick_asset_for(&found.assets, &InstallKind::Development, "x64").is_none());
    }

    #[test]
    fn detects_install_kinds_across_platforms() {
        let empty = FakeProbe {
            files: HashSet::new(),
            dirs: HashSet::new(),
            writable: HashSet::new(),
            linux_format: Some(LinuxPackageFormat::Deb),
        };
        assert_eq!(
            detect_install_kind_for(
                Path::new("/repo/target/debug/gauge-editor"),
                TargetOs::Linux,
                &empty
            ),
            InstallKind::Development
        );

        let win_inst_probe = FakeProbe {
            files: HashSet::from([PathBuf::from("/app/unins000.exe")]),
            dirs: HashSet::new(),
            writable: HashSet::new(),
            linux_format: Some(LinuxPackageFormat::Deb),
        };
        assert_eq!(
            detect_install_kind_for(
                Path::new("/app/gauge-editor.exe"),
                TargetOs::Windows,
                &win_inst_probe
            ),
            InstallKind::WindowsInstaller {
                dir: PathBuf::from("/app")
            }
        );

        let mac_probe = FakeProbe {
            files: HashSet::new(),
            dirs: HashSet::new(),
            writable: HashSet::from([
                PathBuf::from("/Applications"),
                PathBuf::from("/Applications/GAUGE.app"),
            ]),
            linux_format: Some(LinuxPackageFormat::Deb),
        };
        assert_eq!(
            detect_install_kind_for(
                Path::new("/Applications/GAUGE.app/Contents/MacOS/gauge-editor"),
                TargetOs::MacOs,
                &mac_probe
            ),
            InstallKind::MacOsBundle {
                app_bundle: PathBuf::from("/Applications/GAUGE.app"),
                writable: true,
            }
        );

        let linux_portable_probe = FakeProbe {
            files: HashSet::new(),
            dirs: HashSet::from([PathBuf::from("/home/me/gauge/lib")]),
            writable: HashSet::from([PathBuf::from("/home/me"), PathBuf::from("/home/me/gauge")]),
            linux_format: Some(LinuxPackageFormat::Deb),
        };
        assert_eq!(
            detect_install_kind_for(
                Path::new("/home/me/gauge/bin/gauge-editor"),
                TargetOs::Linux,
                &linux_portable_probe
            ),
            InstallKind::LinuxPortable {
                dir: PathBuf::from("/home/me/gauge")
            }
        );

        // Non-writable portable install outside /opt/gauge must NOT become LinuxSystemPackage.
        let readonly_portable_probe = FakeProbe {
            files: HashSet::new(),
            dirs: HashSet::from([PathBuf::from("/usr/local/gauge/lib")]),
            writable: HashSet::new(),
            linux_format: Some(LinuxPackageFormat::Deb),
        };
        assert_eq!(
            detect_install_kind_for(
                Path::new("/usr/local/gauge/bin/gauge-editor"),
                TargetOs::Linux,
                &readonly_portable_probe
            ),
            InstallKind::Development
        );

        let linux_sys_probe = FakeProbe {
            files: HashSet::new(),
            dirs: HashSet::from([PathBuf::from("/opt/gauge/lib")]),
            writable: HashSet::new(),
            linux_format: Some(LinuxPackageFormat::Rpm),
        };
        assert_eq!(
            detect_install_kind_for(
                Path::new("/opt/gauge/bin/gauge-editor"),
                TargetOs::Linux,
                &linux_sys_probe
            ),
            InstallKind::LinuxSystemPackage {
                dir: PathBuf::from("/opt/gauge"),
                format: LinuxPackageFormat::Rpm,
            }
        );
    }

    #[test]
    fn parses_sha256_formats_and_rejects_bad_ones() {
        let valid = "7157177b8a6cb2174c1650ba8c71b363f2c78cba5330f88c4c02cf5b2b880646";
        assert_eq!(
            parse_sha256(&format!(
                "{}  Industrial-Gauge-0.2.0.tar.xz\n",
                valid.to_uppercase()
            )),
            Some(valid.to_owned())
        );
        assert_eq!(parse_sha256("not-a-hash  file"), None);
        assert_eq!(parse_sha256(""), None);
    }

    #[test]
    fn conditional_check_handles_etag_304_and_download_verifies_sha256() {
        let payload = b"fake-gauge-release-archive-bytes-for-verification";
        let good_sha = hex::encode(Sha256::digest(payload));
        let bad_sha = "0".repeat(64);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");

        let asset_name = format!("Industrial-Gauge-9.9.9-linux-{}.tar.xz", current_arch_tag());
        let sha_name = format!("{asset_name}.sha256");
        let releases_json = json!([{
            "tag_name": "v9.9.9",
            "draft": false,
            "html_url": format!("{base}/releases/v9.9.9"),
            "assets": [
                {
                    "name": asset_name,
                    "browser_download_url": format!("{base}/pkg"),
                    "size": payload.len() as u64
                },
                {
                    "name": sha_name,
                    "browser_download_url": format!("{base}/sha"),
                    "size": good_sha.len() as u64
                }
            ]
        }])
        .to_string();

        let bad_releases_json = json!([{
            "tag_name": "v9.9.9",
            "draft": false,
            "html_url": format!("{base}/releases/v9.9.9"),
            "assets": [
                {
                    "name": asset_name,
                    "browser_download_url": format!("{base}/pkg"),
                    "size": payload.len() as u64
                },
                {
                    "name": sha_name,
                    "browser_download_url": format!("{base}/bad-sha"),
                    "size": bad_sha.len() as u64
                }
            ]
        }])
        .to_string();

        let server_asset_name = asset_name.clone();
        let server_good_sha = good_sha.clone();
        let server = thread::spawn(move || {
            for _ in 0..6 {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut first_line = String::new();
                reader.read_line(&mut first_line).unwrap();
                let path = first_line.split_whitespace().nth(1).unwrap_or("/");
                let mut if_none_match = None;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        break;
                    }
                    if let Some((k, v)) = trimmed.split_once(':')
                        && k.eq_ignore_ascii_case("if-none-match")
                    {
                        if_none_match = Some(v.trim().to_owned());
                    }
                }
                match path {
                    "/releases" if if_none_match.as_deref() == Some("\"v9\"") => {
                        let resp = "HTTP/1.1 304 Not Modified\r\nConnection: close\r\nContent-Length: 0\r\n\r\n";
                        stream.write_all(resp.as_bytes()).unwrap();
                    }
                    "/releases" => {
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nConnection: close\r\nETag: \"v9\"\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                            releases_json.len(),
                            releases_json
                        );
                        stream.write_all(resp.as_bytes()).unwrap();
                    }
                    "/pkg" => {
                        let header = format!(
                            "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
                            payload.len()
                        );
                        stream.write_all(header.as_bytes()).unwrap();
                        stream.write_all(payload).unwrap();
                    }
                    "/sha" => {
                        let body = format!("{server_good_sha}  {server_asset_name}\n");
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
                            body.len()
                        );
                        stream.write_all(resp.as_bytes()).unwrap();
                    }
                    "/bad-sha" => {
                        let body = format!("{bad_sha}  {server_asset_name}\n");
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
                            body.len()
                        );
                        stream.write_all(resp.as_bytes()).unwrap();
                    }
                    _ => {}
                }
            }
        });

        let CheckOutcome::Checked { release, etag } =
            check_endpoint_with_policy(&format!("{base}/releases"), "0.1.7", None, true).unwrap()
        else {
            panic!("expected Checked");
        };
        assert_eq!(etag.as_deref(), Some("\"v9\""));
        assert!(release.check.newer);

        assert_eq!(
            check_endpoint_with_policy(&format!("{base}/releases"), "0.1.7", etag.as_deref(), true)
                .unwrap(),
            CheckOutcome::NotModified
        );

        let scratch =
            std::env::temp_dir().join(format!("gauge-update-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&scratch);
        let install = InstallKind::LinuxPortable {
            dir: scratch.join("install"),
        };

        let mut saw_progress = Vec::new();
        let downloaded = download_and_verify_with_url_policy(
            &release,
            &install,
            &scratch.join("cache"),
            true,
            |p| saw_progress.push(p),
        )
        .unwrap();
        assert!(downloaded.archive_path.is_file());
        assert_eq!(downloaded.sha256, good_sha);
        assert_eq!(fs::read(&downloaded.archive_path).unwrap(), payload);
        assert!(saw_progress
            .last()
            .is_some_and(|p| p.downloaded == payload.len() as u64));

        // Tampering with the cached file before install must be rejected by stage_and_install.
        fs::write(&downloaded.archive_path, b"tampered").unwrap();
        let tamper_err = stage_and_install_for_pid(&downloaded, None, 999_999).unwrap_err();
        assert!(tamper_err.contains("SHA-256"), "{tamper_err}");
        assert!(!downloaded.archive_path.exists());

        // Tampered checksum on download is rejected and leaves no archive behind.
        let bad_release =
            newest_release(&serde_json::from_str(&bad_releases_json).unwrap(), "0.1.7");
        let err = download_and_verify_with_url_policy(
            &bad_release,
            &install,
            &scratch.join("cache-bad"),
            true,
            |_| {},
        )
        .unwrap_err();
        assert!(err.contains("checksum mismatch"), "{err}");
        assert!(!scratch.join("cache-bad/9.9.9").join(&asset_name).exists());

        let _ = fs::remove_dir_all(&scratch);
        let _ = server.join();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_portable_swap_replaces_install_and_relaunches_with_project() {
        use std::os::unix::fs::PermissionsExt;

        let scratch = std::env::temp_dir().join(format!("gauge-swap-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&scratch);
        let target = scratch.join("GAUGE old");
        let new_src = scratch.join("build/Industrial-Gauge-9.9.9-linux-x64");
        let cache_dir = scratch.join("cache/9.9.9");
        let marker = scratch.join("relaunched.txt");
        let project = scratch.join("my film project");

        fs::create_dir_all(target.join("bin")).unwrap();
        fs::create_dir_all(target.join("lib")).unwrap();
        fs::write(target.join("VERSION"), "old\n").unwrap();

        fs::create_dir_all(new_src.join("bin")).unwrap();
        fs::create_dir_all(new_src.join("lib")).unwrap();
        fs::write(new_src.join("VERSION"), "9.9.9\n").unwrap();
        let new_editor = new_src.join("bin/gauge-editor");
        fs::write(
            &new_editor,
            format!("#!/bin/sh\nprintf '%s' \"$1\" > \"{}\"\n", marker.display()),
        )
        .unwrap();
        fs::set_permissions(&new_editor, fs::Permissions::from_mode(0o755)).unwrap();

        fs::create_dir_all(&cache_dir).unwrap();
        let archive = cache_dir.join("Industrial-Gauge-9.9.9-linux-x64.tar.xz");
        #[expect(
            clippy::disallowed_methods,
            reason = "test fixture builds a temporary tar.xz archive and waits on it"
        )]
        let tar_status = Command::new("tar")
            .arg("-cJf")
            .arg(&archive)
            .arg("-C")
            .arg(scratch.join("build"))
            .arg("Industrial-Gauge-9.9.9-linux-x64")
            .status()
            .unwrap();
        assert!(tar_status.success());
        let sha256 = hex::encode(Sha256::digest(fs::read(&archive).unwrap()));

        // Spawn a dummy process standing in for the exiting editor PID.
        #[expect(
            clippy::disallowed_methods,
            reason = "test spawns a short sleep process and kills/waits on it immediately"
        )]
        let mut child = Command::new("sleep").arg("10").spawn().unwrap();
        let fake_pid = child.id();

        let downloaded = DownloadedUpdate {
            version: "9.9.9".into(),
            install: InstallKind::LinuxPortable {
                dir: target.clone(),
            },
            archive_path: archive,
            asset_name: "Industrial-Gauge-9.9.9-linux-x64.tar.xz".into(),
            sha256,
        };

        stage_and_install_for_pid(&downloaded, Some(&project), fake_pid).unwrap();

        // Exit the dummy "editor" process so the detached swap helper proceeds.
        let _ = child.kill();
        let _ = child.wait();

        // Wait up to 5 seconds for swap + relaunch marker.
        for _ in 0..50 {
            if marker.is_file() {
                break;
            }
            thread::sleep(Duration::from_millis(100));
        }

        assert_eq!(
            fs::read_to_string(target.join("VERSION")).unwrap(),
            "9.9.9\n"
        );
        assert_eq!(
            fs::read_to_string(&marker).unwrap(),
            project.to_string_lossy()
        );
        // Ensure helper script was never left inside the swapped installation.
        assert!(!target.join("apply-update.sh").exists());
        // Wait briefly for trailing rm -rf cleanup in helper.
        for _ in 0..20 {
            if !scratch
                .join(format!(".gauge-update-backup-{fake_pid}"))
                .exists()
            {
                break;
            }
            thread::sleep(Duration::from_millis(50));
        }
        assert!(!scratch
            .join(format!(".gauge-update-backup-{fake_pid}"))
            .exists());
        let _ = fs::remove_dir_all(&scratch);
    }
}
