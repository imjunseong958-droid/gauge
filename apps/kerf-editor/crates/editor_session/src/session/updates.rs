//! Shared app-wide update state for the bottom UI button, the launcher, and
//! Settings ▸ About.
//!
//! Follows the standard desktop auto-update flow: checks GitHub Releases at
//! launch and periodically with `If-None-Match` ETags, silently downloads and
//! SHA-256-verifies the matching package in the background, and surfaces a
//! single "Restart to update" button at the bottom of the UI once ready.

use editor_state::prefs::Prefs;
use gpui::{App, Global};
use kerf_bridge::{CheckOutcome, DownloadProgress, DownloadedUpdate, InstallKind, UpdateRelease};
use std::path::PathBuf;
use std::time::Duration;

/// How often the running editor re-checks GitHub Releases in the background.
/// Conditional requests (`If-None-Match`) return 304 without counting against
/// GitHub's unauthenticated rate limit.
const POLL_EVERY: Duration = Duration::from_secs(15 * 60);

/// Current state of the in-app updater, shared across every open window.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum UpdateStatus {
    #[default]
    Idle,
    Checking,
    UpToDate {
        current: String,
    },
    /// A newer release is known and waiting to be downloaded (for example after
    /// an offline background download attempt, or on a non-packaged dev build).
    Available {
        release: UpdateRelease,
        version: String,
        can_self_update: bool,
        dismissed: bool,
    },
    /// Downloading and verifying the package in the background.
    Downloading {
        release: UpdateRelease,
        version: String,
        downloaded: u64,
        total: Option<u64>,
        /// Automatic background prefetch stays quiet in the bottom UI until
        /// [`Self::Ready`]; an explicit click shows progress immediately.
        user_initiated: bool,
    },
    /// Downloaded and SHA-256 verified on disk: ready to install and restart
    /// on a single click.
    Ready {
        downloaded: DownloadedUpdate,
        release: UpdateRelease,
        version: String,
        dismissed: bool,
    },
    /// Staging the verified update and quitting to relaunch.
    Installing {
        downloaded: DownloadedUpdate,
        release: UpdateRelease,
        version: String,
    },
    Failed {
        version: Option<String>,
        message: String,
        release: Option<UpdateRelease>,
        downloaded: Option<DownloadedUpdate>,
        can_self_update: bool,
        /// Only user-triggered install/download failures surface on the bottom
        /// button; background check errors stay quiet (Settings ▸ About still
        /// shows manual check failures).
        from_install: bool,
    },
}

/// Projection of [`UpdateStatus`] for the bottom UI update button.
#[derive(Clone, Debug, PartialEq)]
pub struct UpdateBanner {
    pub label: String,
    pub tooltip: String,
    pub progress: Option<f32>,
    pub busy: bool,
    pub ready: bool,
    pub error: bool,
    pub can_dismiss: bool,
    pub version: Option<String>,
}

/// What the bottom UI button should display for `status`, or `None` when it
/// should stay hidden.
pub fn update_banner(status: &UpdateStatus) -> Option<UpdateBanner> {
    match status {
        UpdateStatus::Idle | UpdateStatus::Checking | UpdateStatus::UpToDate { .. } => None,
        UpdateStatus::Ready {
            version, dismissed, ..
        } => (!dismissed).then(|| UpdateBanner {
            label: format!("Restart to update {version}"),
            tooltip: format!("Industrial Kerf {version} is ready. Click to install and restart."),
            progress: None,
            busy: false,
            ready: true,
            error: false,
            can_dismiss: true,
            version: Some(version.clone()),
        }),
        UpdateStatus::Available {
            version,
            can_self_update: true,
            dismissed: false,
            ..
        } => Some(UpdateBanner {
            label: format!("Update to {version}"),
            tooltip: format!("Download and install Industrial Kerf {version}"),
            progress: None,
            busy: false,
            ready: false,
            error: false,
            can_dismiss: true,
            version: Some(version.clone()),
        }),
        // Dev builds or dismissed offers never show a bottom button or open web pages.
        UpdateStatus::Available { .. } => None,
        UpdateStatus::Downloading {
            version,
            downloaded,
            total,
            user_initiated: true,
            ..
        } => {
            let (label, progress) = download_progress_label(version, *downloaded, *total);
            Some(UpdateBanner {
                label,
                tooltip: format!("Downloading and verifying Industrial Kerf {version}…"),
                progress,
                busy: true,
                ready: false,
                error: false,
                can_dismiss: false,
                version: Some(version.clone()),
            })
        }
        // Silent background prefetch stays out of the way until Ready.
        UpdateStatus::Downloading {
            user_initiated: false,
            ..
        } => None,
        UpdateStatus::Installing { version, .. } => Some(UpdateBanner {
            label: format!("Restarting to {version}…"),
            tooltip: format!("Installing Industrial Kerf {version} and restarting…"),
            progress: Some(1.0),
            busy: true,
            ready: false,
            error: false,
            can_dismiss: false,
            version: Some(version.clone()),
        }),
        UpdateStatus::Failed {
            version,
            message,
            from_install: true,
            ..
        } => Some(UpdateBanner {
            label: "Update failed · Retry".to_owned(),
            tooltip: message.clone(),
            progress: None,
            busy: false,
            ready: false,
            error: true,
            can_dismiss: true,
            version: version.clone(),
        }),
        UpdateStatus::Failed {
            from_install: false,
            ..
        } => None,
    }
}

/// Format download progress for both the bottom UI button and Settings ▸ About.
pub fn download_progress_label(
    version: &str,
    downloaded: u64,
    total: Option<u64>,
) -> (String, Option<f32>) {
    match total.filter(|&t| t > 0) {
        Some(total) => {
            let frac = (downloaded as f32 / total as f32).clamp(0.0, 1.0);
            let pct = (frac * 100.0).round() as u32;
            (format!("Downloading {version} · {pct}%"), Some(frac))
        }
        None if downloaded > 0 => {
            let mb = downloaded as f64 / (1024.0 * 1024.0);
            (format!("Downloading {version} · {mb:.1} MB"), None)
        }
        None => (format!("Downloading {version}…"), None),
    }
}

/// Global holder observed by All work, workspace, launcher, and settings.
#[derive(Clone, Debug, Default)]
pub struct UpdateGlobal {
    pub status: UpdateStatus,
    etag: Option<String>,
    /// Monotonic sequence number so stale checks or prefetches never overwrite
    /// a newer manual check or a disable toggle.
    check_seq: u64,
    watcher_started: bool,
}

impl Global for UpdateGlobal {}

/// Read the current shared update status.
pub fn update_status(cx: &App) -> UpdateStatus {
    cx.try_global::<UpdateGlobal>()
        .map(|g| g.status.clone())
        .unwrap_or_default()
}

fn set_global(update: UpdateGlobal, cx: &mut App) {
    cx.set_global(update);
}

fn current_global(cx: &App) -> UpdateGlobal {
    cx.try_global::<UpdateGlobal>().cloned().unwrap_or_default()
}

fn is_busy(status: &UpdateStatus) -> bool {
    matches!(
        status,
        UpdateStatus::Downloading { .. } | UpdateStatus::Installing { .. }
    )
}

fn is_checking_or_busy(status: &UpdateStatus) -> bool {
    matches!(status, UpdateStatus::Checking) || is_busy(status)
}

/// Start the background release watcher once per process: checks immediately at
/// launch when automatic updates are enabled, silently prefetches verified
/// packages in the background, and re-checks periodically with ETags.
pub fn start_update_watcher(cx: &mut App) {
    let mut state = current_global(cx);
    if state.watcher_started {
        return;
    }
    state.watcher_started = true;
    set_global(state, cx);

    cx.spawn(async move |cx| loop {
        let start_params = cx.update(|cx| {
            let prefs = Prefs::load();
            let mut state = current_global(cx);
            if !prefs.check_updates || is_checking_or_busy(&state.status) {
                return None;
            }
            state.check_seq = state.check_seq.wrapping_add(1);
            let seq = state.check_seq;
            let etag = state.etag.clone();
            set_global(state, cx);
            Some((seq, etag))
        });

        if let Some((seq, etag)) = start_params {
            let outcome = cx
                .background_executor()
                .spawn(async move {
                    let install = kerf_bridge::update_install_kind();
                    kerf_bridge::update_check_with_etag(etag.as_deref())
                        .map(|outcome| (outcome, install))
                })
                .await;
            cx.update(|cx| {
                apply_check_result(seq, outcome, false, cx);
            });
        }

        cx.background_executor().timer(POLL_EVERY).await;
    })
    .detach();
}

/// Run an immediate, non-cached check against GitHub Releases (Settings ▸ About).
pub fn check_updates_now(cx: &mut App) {
    let mut state = current_global(cx);
    if is_checking_or_busy(&state.status) {
        return;
    }
    let previous_ready = match &state.status {
        UpdateStatus::Ready {
            downloaded,
            version,
            ..
        } if downloaded.archive_path.is_file() => Some((version.clone(), downloaded.clone())),
        _ => None,
    };
    state.check_seq = state.check_seq.wrapping_add(1);
    let seq = state.check_seq;
    state.status = UpdateStatus::Checking;
    set_global(state, cx);

    cx.spawn(async move |cx| {
        let outcome = cx
            .background_executor()
            .spawn(async move {
                let install = kerf_bridge::update_install_kind();
                kerf_bridge::update_check_with_etag(None).map(|outcome| (outcome, install))
            })
            .await;
        cx.update(|cx| {
            apply_check_result_with_ready(seq, outcome, true, previous_ready, cx);
        });
    })
    .detach();
}

/// React to toggling automatic updates in Settings ▸ About.
pub fn set_update_notices_enabled(enabled: bool, cx: &mut App) {
    if !enabled {
        let mut state = current_global(cx);
        state.check_seq = state.check_seq.wrapping_add(1);
        state.etag = None;
        if !is_busy(&state.status) {
            state.status = UpdateStatus::Idle;
        }
        set_global(state, cx);
    } else {
        let mut state = current_global(cx);
        if is_checking_or_busy(&state.status) {
            return;
        }
        state.check_seq = state.check_seq.wrapping_add(1);
        state.etag = None;
        let seq = state.check_seq;
        set_global(state, cx);

        cx.spawn(async move |cx| {
            let outcome = cx
                .background_executor()
                .spawn(async move {
                    let install = kerf_bridge::update_install_kind();
                    kerf_bridge::update_check_with_etag(None).map(|outcome| (outcome, install))
                })
                .await;
            cx.update(|cx| {
                apply_check_result(seq, outcome, false, cx);
            });
        })
        .detach();
    }
}

/// Hide the bottom UI update button for the current offered version (or clear a
/// failed install banner).
pub fn dismiss_update(cx: &mut App) {
    let mut state = current_global(cx);
    match &mut state.status {
        UpdateStatus::Ready {
            version, dismissed, ..
        }
        | UpdateStatus::Available {
            version, dismissed, ..
        } => {
            *dismissed = true;
            let mut prefs = Prefs::load();
            prefs.update_skipped = version.clone();
            prefs.save();
            set_global(state, cx);
        }
        UpdateStatus::Failed {
            version,
            release,
            downloaded,
            can_self_update,
            ..
        } => {
            if let (Some(downloaded), Some(release), Some(version)) =
                (downloaded.clone(), release.clone(), version.clone())
            {
                state.status = UpdateStatus::Ready {
                    downloaded,
                    release,
                    version,
                    dismissed: true,
                };
            } else if let (Some(version), Some(release)) = (version.clone(), release.clone()) {
                state.status = UpdateStatus::Available {
                    release,
                    version,
                    can_self_update: *can_self_update,
                    dismissed: true,
                };
            } else {
                state.status = UpdateStatus::Idle;
            }
            set_global(state, cx);
        }
        _ => {}
    }
}

/// Apply a ready update immediately (re-downloading if the cached file was
/// removed), or download and apply if not yet fetched.
pub fn start_update(project: Option<PathBuf>, cx: &mut App) {
    let state = current_global(cx);
    match state.status {
        UpdateStatus::Ready {
            downloaded,
            release,
            version,
            ..
        } => {
            if downloaded.archive_path.is_file() {
                apply_ready_update(downloaded, release, version, project, cx);
            } else {
                begin_download(release, version, true, false, Some(project), cx);
            }
        }
        UpdateStatus::Failed {
            downloaded: Some(downloaded),
            release: Some(release),
            version: Some(version),
            ..
        } => {
            if downloaded.archive_path.is_file() {
                apply_ready_update(downloaded, release, version, project, cx);
            } else {
                begin_download(release, version, true, false, Some(project), cx);
            }
        }
        UpdateStatus::Available {
            release,
            version,
            can_self_update: true,
            ..
        } => {
            begin_download(release, version, true, false, Some(project), cx);
        }
        UpdateStatus::Failed {
            release: Some(release),
            version: Some(version),
            can_self_update: true,
            ..
        } => {
            begin_download(release, version, true, false, Some(project), cx);
        }
        _ => {}
    }
}

/// Download & verify in the background. When `auto_install_project` is `Some`,
/// immediately stages and restarts as soon as verification finishes; when
/// `None` (automatic background prefetch or manual check prefetch), transitions
/// to [`UpdateStatus::Ready`] so the "Restart to update" button appears.
fn begin_download(
    release: UpdateRelease,
    version: String,
    user_initiated: bool,
    from_manual_check: bool,
    auto_install_project: Option<Option<PathBuf>>,
    cx: &mut App,
) {
    let mut next = current_global(cx);
    if is_busy(&next.status) {
        return;
    }
    let seq = next.check_seq;
    next.status = UpdateStatus::Downloading {
        release: release.clone(),
        version: version.clone(),
        downloaded: 0,
        total: None,
        user_initiated,
    };
    set_global(next, cx);

    enum DownloadMsg {
        Progress(DownloadProgress),
        Done(Result<DownloadedUpdate, String>),
    }

    let (tx, rx) = async_channel::unbounded::<DownloadMsg>();
    let release_for_worker = release.clone();
    cx.background_executor()
        .spawn(async move {
            let install = kerf_bridge::update_install_kind();
            let result = kerf_bridge::update_download_and_verify(
                &release_for_worker,
                &install,
                |progress| {
                    let _ = tx.send_blocking(DownloadMsg::Progress(progress));
                },
            );
            let _ = tx.send_blocking(DownloadMsg::Done(result));
        })
        .detach();

    cx.spawn(async move |cx| {
        while let Ok(msg) = rx.recv().await {
            let keep_going = cx.update(|cx| match msg {
                DownloadMsg::Progress(progress) => {
                    let mut state = current_global(cx);
                    if !user_initiated && !from_manual_check && !Prefs::load().check_updates {
                        return true;
                    }
                    state.status = UpdateStatus::Downloading {
                        release: release.clone(),
                        version: version.clone(),
                        downloaded: progress.downloaded,
                        total: progress.total,
                        user_initiated,
                    };
                    set_global(state, cx);
                    true
                }
                DownloadMsg::Done(Ok(downloaded)) => {
                    // If automatic updates were turned off mid-prefetch, stay quiet.
                    let mut state = current_global(cx);
                    if !user_initiated
                        && !from_manual_check
                        && (!Prefs::load().check_updates || state.check_seq != seq)
                    {
                        state.status = UpdateStatus::Idle;
                        set_global(state, cx);
                        return false;
                    }
                    if let Some(project) = auto_install_project.clone() {
                        apply_ready_update(
                            downloaded,
                            release.clone(),
                            version.clone(),
                            project,
                            cx,
                        );
                    } else {
                        state.status = UpdateStatus::Ready {
                            downloaded,
                            release: release.clone(),
                            version: version.clone(),
                            dismissed: false,
                        };
                        set_global(state, cx);
                    }
                    false
                }
                DownloadMsg::Done(Err(message)) => {
                    log::warn!("update download for {version} failed: {message}");
                    let mut state = current_global(cx);
                    // Clear ETag so the next background poll can retry the prefetch.
                    state.etag = None;
                    if user_initiated {
                        state.status = UpdateStatus::Failed {
                            version: Some(version.clone()),
                            message,
                            release: Some(release.clone()),
                            downloaded: None,
                            can_self_update: true,
                            from_install: true,
                        };
                    } else if from_manual_check {
                        state.status = UpdateStatus::Failed {
                            version: Some(version.clone()),
                            message,
                            release: Some(release.clone()),
                            downloaded: None,
                            can_self_update: true,
                            from_install: false,
                        };
                    } else if !Prefs::load().check_updates || state.check_seq != seq {
                        state.status = UpdateStatus::Idle;
                    } else {
                        state.status = UpdateStatus::Available {
                            release: release.clone(),
                            version: version.clone(),
                            can_self_update: true,
                            dismissed: false,
                        };
                    }
                    set_global(state, cx);
                    false
                }
            });
            if !keep_going {
                break;
            }
        }
    })
    .detach();
}

fn apply_ready_update(
    downloaded: DownloadedUpdate,
    release: UpdateRelease,
    version: String,
    project: Option<PathBuf>,
    cx: &mut App,
) {
    let mut next = current_global(cx);
    next.status = UpdateStatus::Installing {
        downloaded: downloaded.clone(),
        release: release.clone(),
        version: version.clone(),
    };
    set_global(next, cx);

    let downloaded_for_worker = downloaded.clone();
    let task = cx.background_executor().spawn(async move {
        kerf_bridge::update_stage_and_install(&downloaded_for_worker, project.as_deref())
    });

    cx.spawn(async move |cx| {
        let result = task.await;
        cx.update(|cx| match result {
            Ok(()) => {
                cx.quit();
            }
            Err(message) => {
                log::warn!("in-app update install for {version} failed: {message}");
                let mut state = current_global(cx);
                let kept_download = downloaded.archive_path.is_file().then_some(downloaded);
                state.status = UpdateStatus::Failed {
                    version: Some(version),
                    message,
                    release: Some(release),
                    downloaded: kept_download,
                    can_self_update: true,
                    from_install: true,
                };
                set_global(state, cx);
            }
        });
    })
    .detach();
}

fn apply_check_result(
    seq: u64,
    result: Result<(CheckOutcome, InstallKind), String>,
    manual: bool,
    cx: &mut App,
) {
    apply_check_result_with_ready(seq, result, manual, None, cx);
}

fn apply_check_result_with_ready(
    seq: u64,
    result: Result<(CheckOutcome, InstallKind), String>,
    manual: bool,
    previous_ready: Option<(String, DownloadedUpdate)>,
    cx: &mut App,
) {
    let mut state = current_global(cx);
    if is_busy(&state.status) || state.check_seq != seq {
        return;
    }
    if !manual && !Prefs::load().check_updates {
        state.status = UpdateStatus::Idle;
        set_global(state, cx);
        return;
    }
    match result {
        Ok((CheckOutcome::NotModified, _)) => {}
        Ok((CheckOutcome::Checked { release, etag }, install)) => {
            if let Some(etag) = etag {
                state.etag = Some(etag);
            }
            let mut prefs = Prefs::load();
            if release.check.newer
                && let Some(version) = release
                    .check
                    .latest
                    .as_deref()
                    .map(str::trim)
                    .filter(|v| !v.is_empty())
                    .map(str::to_owned)
            {
                if manual && prefs.update_skipped.trim() == version {
                    prefs.update_skipped.clear();
                    prefs.save();
                }

                // Preserve an already-verified Ready download for this exact version.
                if let Some((ready_ver, downloaded)) = previous_ready
                    && ready_ver == version
                    && downloaded.archive_path.is_file()
                {
                    state.status = UpdateStatus::Ready {
                        downloaded,
                        release,
                        version,
                        dismissed: false,
                    };
                    set_global(state, cx);
                    return;
                }
                if let UpdateStatus::Ready {
                    version: ready_ver,
                    downloaded,
                    dismissed,
                    ..
                } = &mut state.status
                    && *ready_ver == version
                    && downloaded.archive_path.is_file()
                {
                    if manual {
                        *dismissed = false;
                    }
                    set_global(state, cx);
                    return;
                }

                let can_self_update = kerf_bridge::update_can_self_update(&release, &install);
                let skipped = !manual && prefs.update_skipped.trim() == version;

                if can_self_update && !skipped {
                    set_global(state, cx);
                    begin_download(release, version, false, manual, None, cx);
                    return;
                }

                state.status = UpdateStatus::Available {
                    release,
                    version,
                    can_self_update,
                    dismissed: skipped,
                };
            } else {
                state.status = UpdateStatus::UpToDate {
                    current: release.check.current,
                };
            }
            set_global(state, cx);
        }
        Err(message) => {
            if manual {
                state.status = UpdateStatus::Failed {
                    version: None,
                    message,
                    release: None,
                    downloaded: None,
                    can_self_update: false,
                    from_install: false,
                };
                set_global(state, cx);
            } else {
                log::debug!("background update check skipped: {message}");
            }
        }
    }
}
