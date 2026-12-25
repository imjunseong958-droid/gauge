//! What the bridge's unit tests share: git kept away from the person's own
//! configuration, and waiting on work done by other threads.

use crate::Shared;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// The state the bridge's workers share, for the project in `directory`.
pub(crate) fn shared(directory: &Path) -> Shared {
    Shared {
        closed: AtomicBool::new(false),
        revision: AtomicU64::new(0),
        directory: directory.to_owned(),
        model: Mutex::new(None),
        agent: Default::default(),
        viewer: Default::default(),
        preview: Default::default(),
        effect_previews: AtomicU64::new(0),
        media: Default::default(),
        makings: Default::default(),
        renders: Default::default(),
        tool_renders: Default::default(),
        workers: crate::Workers::new(),
        drawers: Default::default(),
    }
}

/// Ask `check` until it answers or `timeout` passes.
pub(crate) fn wait<T>(timeout: Duration, mut check: impl FnMut() -> Option<T>) -> Option<T> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(value) = check() {
            return Some(value);
        }
        if Instant::now() >= deadline {
            return None;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}
