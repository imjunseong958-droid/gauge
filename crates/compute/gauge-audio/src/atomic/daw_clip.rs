//! Layer-E timeline clip adapter for `audio.atomic` clips backed by `gauge-sim::acoustics`.

use gauge_sim::acoustics::AtomicGraphSpec;

/// Planned 5-Atom declarative physical sound graph (`audio.atomic`), streamed by `AtomicReader`.
#[derive(Clone, Debug)]
pub(crate) struct AtomicVoicePlan {
    pub graph: AtomicGraphSpec,
    pub external_files: Vec<std::path::PathBuf>,
}

/// Parse an `audio.atomic` generator clip's `graph` JSON or `file` sidecar into an [`AtomicGraphSpec`].
pub(crate) fn parse_atomic_clip_spec(
    clip_id: &str,
    graph_json: Option<String>,
    file_path: Option<std::path::PathBuf>,
) -> Result<AtomicGraphSpec, String> {
    let raw = if let Some(js) = graph_json {
        js
    } else if let Some(path) = file_path {
        std::fs::read_to_string(&path)
            .map_err(|e| format!("clip `{clip_id}` audio.atomic file: {e}"))?
    } else {
        return Err(format!(
            "clip `{clip_id}` audio.atomic needs `graph` or `file`"
        ));
    };
    serde_json::from_str(&raw).map_err(|e| format!("clip `{clip_id}` audio.atomic JSON: {e}"))
}
