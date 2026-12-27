//! What a Layer-P/E sequence is planned into before frames are drawn ([`super::builder`] plans it).

use super::*;

#[derive(Clone)]
pub(super) struct SequencePlan {
    pub(super) id: Id,
    pub(super) name: String,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) rate: Rate,
    pub(super) drop_frame: bool,
    pub(super) duration: Time,
    /// Sound stems (e.g. `__world_mix`), for Layer-E `SoundViz` and audio-reactive kernels.
    pub(super) sounds: Vec<SoundPlan>,
    /// Shared Flicks-checkpointed [`SimEnvTimelineCache`] lowered from Layer-1 `World::physics`.
    pub(super) env_cache:
        Option<Arc<std::sync::Mutex<three_d::physics::env_cache::SimEnvTimelineCache>>>,
    /// Spatial frame declared on the sequence's Layer-1 [`gauge_model::World`].
    pub(super) frame: gauge_model::world::SpatialFrame,
    /// Metric scale (`metres_per_frame_height`) for bridging frame-height units to SI meters.
    pub(super) metres_per_frame_height: f64,
    pub(super) physics_digest: Option<u64>,
    /// Content digest of precomputed audio-reactive feature curves referenced by expressions.
    pub(super) audio_digest: Option<u64>,
    /// Precomputed sequence audio feature table for audio-reactive programmable kernels.
    pub(super) audio_table: Option<Arc<gauge_model::AudioTable>>,
    /// Optional non-monotone observer-to-world time warp applied when sampling physics.
    pub(super) warp: Option<gauge_model::TimeWarp>,
    /// Thin Layer-E post-observer view and finishing DAG attached to `sequence.world`.
    pub(super) output: Option<gauge_model::world::OutputGraph>,
    /// Content digest of Layer-E `World::output` for frame-cache invalidation (strictly
    /// decoupled from `physics_digest` so editing Layer E never invalidates Layer P).
    pub(super) output_digest: Option<[u8; 32]>,
    /// Pre-registered `ClipSource` indices for `OutputOverlay { kind: Graphic | Vector }` assets.
    pub(super) overlay_pictures: HashMap<String, usize>,
    /// Pre-resolved procedural generators (`Shape` / `Particles`) for `OutputOverlay` rendering.
    pub(super) overlay_sources: HashMap<String, &'static dyn PictureSource>,
    /// Planned Layer-P `PhysicsDomainSpec::VisualMesh` domains (poses lifted to Metric Y-Up SI m).
    pub(super) visual_meshes: Vec<VisualMeshPlan>,
    /// Planned Layer-P `PhysicsDomainSpec::VisualText` 3D cards (poses lifted to Metric Y-Up SI m).
    pub(super) visual_texts: Vec<VisualTextPlan>,
    /// Planned Layer-P `LightDecl`s (poses lifted to Metric Y-Up SI m).
    pub(super) world_lights: Vec<gauge_model::world::LightDecl>,
    /// Planned Layer-P `SensorDecl`s (poses lifted to Metric Y-Up SI m).
    pub(super) world_sensors: Vec<gauge_model::world::SensorDecl>,
    /// Planned Layer-P `ControlAnnotation`s (SE(3) splines lifted to Metric Y-Up SI m).
    pub(super) world_annotations: Vec<gauge_model::world::ControlAnnotation>,
    /// True when any `VisualMesh` declares `is_environment_shell: true` (suppresses procedural sky).
    pub(super) has_environment_shell: bool,
    /// Planned Layer-P `MediaSourceDecl`s (`VideoScreen` and `BackdropPlate`, poses in Metric Y-Up SI m).
    pub(super) world_media: Vec<WorldMediaPlan>,
}

/// Planned Layer-P `PhysicsDomainSpec::VisualMesh` ready for direct metric 3D rendering.
#[derive(Clone)]
pub(super) struct VisualMeshPlan {
    pub(super) id: Id,
    pub(super) raw_id: String,
    pub(super) asset_path: Option<String>,
    pub(super) geo_graph: Option<gauge_geom::graph::GeoGraphSpec>,
    /// Pose in canonical Metric Y-Up SI meters (already lifted if sequence frame != MetricYUp).
    pub(super) pose_metric: gauge_geom::lie::Se3,
    pub(super) scale: [f64; 3],
    pub(super) is_environment_shell: bool,
    pub(super) material_override: Option<String>,
    pub(super) props: Option<gauge_model::world::VisualMeshProps>,
    pub(super) fps: f64,
}

/// Planned Layer-P `PhysicsDomainSpec::VisualText` 3D text card (pose/size in Metric Y-Up SI m).
#[derive(Clone)]
pub(super) struct VisualTextPlan {
    pub(super) id: Id,
    pub(super) raw_id: String,
    pub(super) text: String,
    pub(super) pose_metric: gauge_geom::lie::Se3,
    pub(super) scale: [f64; 3],
    pub(super) parent: Option<String>,
    pub(super) font: Option<String>,
    pub(super) size_m: f64,
    pub(super) color_rgb: [f64; 3],
    pub(super) opacity: f64,
    pub(super) enabled: bool,
}

/// Planned Layer-P `MediaSourceDecl` (`VideoScreen` or `BackdropPlate`) backed by `Pictures`.
#[derive(Clone)]
pub(super) struct WorldMediaPlan {
    pub(super) id: Id,
    pub(super) kind: gauge_model::world::MediaSourceKind,
    /// Index into `Drawing.pictures` (`ClipSource` table).
    pub(super) clip_source_idx: usize,
    pub(super) src_size: (u32, u32),
    /// Pose in canonical Metric Y-Up SI meters (already lifted if sequence frame != MetricYUp).
    pub(super) pose_metric: gauge_geom::lie::Se3,
    /// Physical `[width_m, height_m]` in SI meters for `VideoScreen`.
    pub(super) size_m: [f64; 2],
    pub(super) start_flicks: i64,
    pub(super) source_in_flicks: i64,
    pub(super) duration_flicks: Option<i64>,
    pub(super) media_duration_flicks: Option<i64>,
    pub(super) rate_scale: f64,
    pub(super) loop_media: bool,
    pub(super) file_stamp: Option<(u64, std::time::SystemTime)>,
    pub(super) src_path: String,
    pub(super) color_depth: (gauge_model::ColorSpace, u8, bool),
}

impl WorldMediaPlan {
    /// Evaluate the decoded media timestamp for `world_at`, returning `None` outside the active
    /// playback window `[start_flicks, start_flicks + duration_flicks)`.
    pub(super) fn source_time_at(&self, world_at: Time) -> Option<Time> {
        let rel_flicks = world_at.flicks() - self.start_flicks;
        if rel_flicks < 0 {
            return None;
        }
        if let Some(dur) = self.duration_flicks
            && (dur <= 0 || rel_flicks >= dur)
        {
            return None;
        }
        let rate = if self.rate_scale.is_finite() && self.rate_scale > 0.0 {
            self.rate_scale
        } else {
            1.0
        };
        let scaled = (rel_flicks as f64 * rate).round() as i64;
        let offset = if self.loop_media {
            let period = self
                .media_duration_flicks
                .filter(|&d| d > 0)
                .or_else(|| self.duration_flicks.filter(|&d| d > 0));
            match period {
                Some(p) => scaled.rem_euclid(p),
                None => scaled,
            }
        } else {
            scaled
        };
        Some(Time::from_flicks(
            self.source_in_flicks.saturating_add(offset).max(0),
        ))
    }
}

/// A sound stem (e.g. `__world_mix`), for Layer-E visualizers and audio-reactive kernels.
#[derive(Clone)]
pub(super) struct SoundPlan {
    pub(super) id: String,
    pub(super) stem: Option<gauge_audio::Program>,
}

/// Filter `sequence` down to only Layer-P domains marked `filmed=true` (via `VisualMeshProps.filmed`
/// or a `ControlAnnotation` tag `"filmed"="true"`). Refused when no filmed domain exists.
pub(super) fn only_filmed(sequence: &mut SequencePlan, id: &Id) -> Result<()> {
    let tagged_filmed: std::collections::HashSet<String> = sequence
        .world_annotations
        .iter()
        .filter(|a| a.tags.get("filmed").is_some_and(|v| v == "true"))
        .map(|a| a.domain.clone())
        .collect();
    let mut kept_ids: std::collections::HashSet<String> = std::collections::HashSet::new();
    for vm in &sequence.visual_meshes {
        let enabled = vm.props.as_ref().and_then(|p| p.enabled).unwrap_or(true);
        let filmed = vm.props.as_ref().and_then(|p| p.filmed).unwrap_or(false)
            || tagged_filmed.contains(&vm.raw_id);
        if enabled && filmed {
            kept_ids.insert(vm.raw_id.clone());
        }
    }
    for vt in &sequence.visual_texts {
        if vt.enabled && tagged_filmed.contains(&vt.raw_id) {
            kept_ids.insert(vt.raw_id.clone());
        }
    }
    for wm in &sequence.world_media {
        if tagged_filmed.contains(wm.id.as_str()) {
            kept_ids.insert(wm.id.to_string());
        }
    }
    if kept_ids.is_empty() {
        return Err(ComposeError::Invalid(format!(
            "only the elements a model films are to be drawn, and sequence `{id}` has none: mark a VisualMesh with `filmed=true`"
        )));
    }
    // Keep parent transforms of filmed domains intact.
    let mut closure = kept_ids.clone();
    loop {
        let before = closure.len();
        for vm in &sequence.visual_meshes {
            if closure.contains(&vm.raw_id)
                && let Some(parent) = vm.props.as_ref().and_then(|p| p.parent.as_ref())
            {
                closure.insert(parent.clone());
            }
        }
        for vt in &sequence.visual_texts {
            if closure.contains(&vt.raw_id)
                && let Some(parent) = vt.parent.as_ref()
            {
                closure.insert(parent.clone());
            }
        }
        if closure.len() == before {
            break;
        }
    }
    sequence
        .visual_meshes
        .retain(|vm| closure.contains(&vm.raw_id));
    sequence
        .visual_texts
        .retain(|vt| closure.contains(&vt.raw_id));
    sequence
        .world_media
        .retain(|wm| closure.contains(wm.id.as_str()));
    if let Some(graph) = sequence.output.as_mut() {
        graph.overlays.clear();
    }
    Ok(())
}
