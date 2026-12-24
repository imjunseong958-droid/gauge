//! DAW / timeline clip adapter for `audio.atomic` clips backed by `kerf-sim::acoustics`.

use kerf_sim::acoustics::AtomicGraphSpec;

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

/// Lower a `DawTrackSource::AtomicGraph` into a native `audio.atomic` [`kerf_model::Clip`].
pub(crate) fn build_atomic_daw_clip(
    cid: kerf_model::Id,
    graph: &AtomicGraphSpec,
    start: kerf_model::Time,
    dur: kerf_model::Time,
) -> Result<kerf_model::Clip, String> {
    let graph_json =
        serde_json::to_string(graph).map_err(|e| format!("serializing atomic graph: {e}"))?;
    let mut params = kerf_model::Params::new();
    params.insert(
        "graph".into(),
        kerf_model::Param::Static(kerf_model::Value::Text(graph_json)),
    );
    Ok(kerf_model::Clip::new(
        cid,
        kerf_model::Content::Generator {
            fx: kerf_model::Id::new("audio.atomic").unwrap(),
            version: 1,
            params,
        },
        start,
        dur,
    ))
}
