//! Unified JSON-serializable studio request/response runner for `kerf audio`, `kerf worker`,
//! and `kpy.sfx` / `kpy.music`.
//!
//! Keeps a clean separation between:
//! - Always-on procedural SFX (`op: "sfx_render"`) with zero external plugin exposure.
//! - On-demand DAW/music operations (`scan_plugins`, `render_midi`, `extract_macros`,
//!   `probe_fx`, `snap_patch`, `audio_contact_sheet`, `search_atlas`, `refine_search`,
//!   `index_atlas`, `list_archetypes`, `search_indexed_atlas`, `render_arrangement`).

use crate::atlas::{
    apply_stiff_macros, build_audio_contact_sheet, canonical_probe_midi, extract_fingerprint,
    extract_stiff_macros, probe_fx_operator, refine_query_by_choice, refine_query_cutting_plane,
    search_atlas, AcousticFingerprint, AtlasSearchQuery, AuditionCandidate, PreferencePolytope,
    SoundAtlasEntry,
};
use crate::atlas_db::SoundAtlasIndex;
use crate::daw::{daw_project_to_kerf_project, render_daw_project, DawProject};
use crate::foley::{encode_wav_stereo_48k, FoleyListener};
use crate::midi::MidiClip;
use crate::plugin::{
    process_fx_chunked, render_midi_clip, scan_plugin_ecosystem, KerfPatch, PluginInstance,
    PluginKind, DEFAULT_PLUGIN_BLOCK_FRAMES,
};
use crate::sfx::{decode_wav_pcm16_stereo_48k, synthesize_sfx, SfxEvent};
use crate::{CHANNELS, RATE};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

/// One audio effect stage applied after instrument rendering.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FxStageSpec {
    pub plugin_id: String,
    #[serde(default)]
    pub plugin_path: Option<String>,
    #[serde(default)]
    pub patch_path: Option<String>,
    #[serde(default)]
    pub params: Option<Vec<f32>>,
}

/// Candidate entry for an 8-slot [`AudioStudioRequest::AudioContactSheet`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContactSheetCandidateSpec {
    pub id: String,
    pub name: String,
    /// Built-in or hosted plugin id (e.g. `"builtin.analog_poly"`).
    #[serde(default)]
    pub plugin_id: Option<String>,
    /// Optional explicit CLAP/external plugin file path.
    #[serde(default)]
    pub plugin_path: Option<String>,
    /// Optional `.kerfpatch` file path.
    #[serde(default)]
    pub patch_path: Option<String>,
    /// Optional raw `.wav` sample file path (16-bit PCM).
    #[serde(default)]
    pub wav_path: Option<String>,
    /// Optional raw normalized parameter overrides.
    #[serde(default)]
    pub params: Option<Vec<f32>>,
}

/// Axis-aligned acoustic wall/obstacle slab used by [`AudioStudioRequest::SpatialRender`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AcousticWallSpec {
    pub center: [f64; 3],
    pub half_extents: [f64; 3],
    #[serde(default = "default_concrete_mat")]
    pub material: String,
}

fn default_concrete_mat() -> String {
    "concrete".to_owned()
}

/// Unified studio request executed by [`run_studio_request`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum AudioStudioRequest {
    /// Always-on procedural SFX & transition synthesis (fire, wind, riser, impact, whoosh).
    /// Non-spatial bypass ($\mathcal{P}=I$, zero 3D overhead).
    SfxRender {
        events: Vec<SfxEvent>,
        duration_sec: f64,
        #[serde(alias = "output_wav")]
        out: String,
    },
    /// Render Layer-1 procedural SFX bound to a 3D [`kerf_geom::acoustics::AcousticEmitter`]
    /// through the 4D BVH acoustic transfer operator ($\mathcal{P}_{4\text{D}}$) with optional
    /// walls, room enclosure, occlusion low-pass, early reflections, and Eyring reverb.
    SpatialRender {
        events: Vec<SfxEvent>,
        emitter: kerf_geom::acoustics::AcousticEmitter,
        #[serde(default)]
        listener: kerf_geom::acoustics::AcousticListener,
        #[serde(default)]
        walls: Vec<AcousticWallSpec>,
        #[serde(default)]
        room_size: Option<[f64; 3]>,
        #[serde(default = "default_concrete_mat")]
        room_material: String,
        duration_sec: f64,
        #[serde(alias = "output_wav")]
        out: String,
    },
    /// Scan plugin directories, `.kerfpatch` vaults, NKS previews, and local WAV sample folders.
    ScanPlugins {
        #[serde(default)]
        dirs: Vec<String>,
        #[serde(default = "default_true")]
        include_builtins: bool,
    },
    /// Render a [`MidiClip`] through an instrument (optionally from a `.kerfpatch` + Stiff Macro
    /// deltas + post-FX chain) to a 48 kHz stereo WAV file.
    RenderMidi {
        plugin_id: String,
        #[serde(default)]
        plugin_path: Option<String>,
        #[serde(default)]
        patch_path: Option<String>,
        clip: MidiClip,
        #[serde(default)]
        params: Option<Vec<f32>>,
        #[serde(default)]
        macro_deltas: Vec<f32>,
        #[serde(default)]
        fx_chain: Vec<FxStageSpec>,
        #[serde(default = "default_tail_sec")]
        tail_sec: f64,
        #[serde(alias = "output_wav")]
        out: String,
    },
    /// Extract Sloppy-Model Pullback Fisher Stiff Macros around a plugin's preset.
    ExtractMacros {
        plugin_id: String,
        #[serde(default)]
        plugin_path: Option<String>,
        #[serde(default)]
        patch_path: Option<String>,
        #[serde(default)]
        params: Option<Vec<f32>>,
        #[serde(default = "default_max_macros")]
        max_macros: usize,
        #[serde(default = "default_step_eps")]
        step_eps: f32,
    },
    /// Probe a black-box effect plugin via Farina Exponential Sine Sweep + dynamic step.
    ProbeFx {
        plugin_id: String,
        #[serde(default)]
        plugin_path: Option<String>,
        #[serde(default)]
        patch_path: Option<String>,
        #[serde(default)]
        params: Option<Vec<f32>>,
    },
    /// Snapshot a plugin state + acoustic fingerprint (+ optional Stiff Macros / FX Card) into
    /// a portable `.kerfpatch` file.
    SnapPatch {
        plugin_id: String,
        #[serde(default)]
        plugin_path: Option<String>,
        patch_id: String,
        name: String,
        #[serde(default)]
        tags: Vec<String>,
        #[serde(default)]
        params: Option<Vec<f32>>,
        #[serde(default)]
        extract_macros: bool,
        #[serde(alias = "output_patch")]
        out: String,
    },
    /// Render up to 8 candidates into ONE 48 kHz stereo Audio Contact Sheet (dry or in-context
    /// over `backing_wav`) for single-turn listening by Gemini / Astra.
    AudioContactSheet {
        candidates: Vec<ContactSheetCandidateSpec>,
        #[serde(default)]
        backing_wav: Option<String>,
        #[serde(default)]
        clip: Option<MidiClip>,
        #[serde(default = "default_slot_sec")]
        slot_duration_sec: f64,
        #[serde(default = "default_gap_sec")]
        gap_sec: f64,
        #[serde(alias = "output_wav")]
        out: String,
    },
    /// Search a Sound Atlas catalog using ERB orthogonal complement masking + MMR diversity
    /// (with optional `target_wav` from MusicSketchOracle or `backing_wav` for live mix mask).
    SearchAtlas {
        entries: Vec<SoundAtlasEntry>,
        #[serde(default)]
        query: AtlasSearchQuery,
        #[serde(default)]
        backing_wav: Option<String>,
        #[serde(default)]
        target_wav: Option<String>,
    },
    /// Cutting-plane preference refinement after listening to an Audio Contact Sheet.
    /// When `polytope` is provided, uses persistent ACCPM analytic-center refinement across turns.
    RefineSearch {
        #[serde(default)]
        current_target: Option<AcousticFingerprint>,
        #[serde(default)]
        polytope: Option<PreferencePolytope>,
        entries: Vec<SoundAtlasEntry>,
        winner_id: String,
        #[serde(default)]
        rejected_ids: Vec<String>,
        #[serde(default = "default_alpha")]
        alpha: f64,
        #[serde(default = "default_beta")]
        beta: f64,
        #[serde(default)]
        query: AtlasSearchQuery,
    },
    /// Incrementally scan directories into a persistent on-disk Sound Atlas index and return
    /// Level-0 $\varepsilon$-net Archetype clusters.
    IndexAtlas {
        #[serde(alias = "index_path")]
        out: String,
        #[serde(default)]
        dirs: Vec<String>,
        #[serde(default = "default_true")]
        include_builtins: bool,
        #[serde(default = "default_max_clusters")]
        max_clusters: usize,
        #[serde(default = "default_min_radius_eps")]
        min_radius_eps: f64,
    },
    /// List Level-0 $\varepsilon$-net Archetype cards from a persistent Sound Atlas index
    /// (compact Progressive Disclosure view).
    ListArchetypes {
        index_path: String,
        #[serde(default = "default_max_clusters")]
        max_clusters: usize,
        #[serde(default = "default_min_radius_eps")]
        min_radius_eps: f64,
    },
    /// Search a persistent Sound Atlas index (optionally scoped to a single `cluster_id`)
    /// with optional live `backing_wav` masking and `target_wav` query.
    SearchIndexedAtlas {
        index_path: String,
        #[serde(default)]
        cluster_id: Option<String>,
        #[serde(default = "default_max_clusters")]
        max_clusters: usize,
        #[serde(default = "default_min_radius_eps")]
        min_radius_eps: f64,
        #[serde(default)]
        query: AtlasSearchQuery,
        #[serde(default)]
        backing_wav: Option<String>,
        #[serde(default)]
        target_wav: Option<String>,
    },
    /// Render a full multi-track [`DawProject`] with buses, aux sends, sample-accurate PDC,
    /// optional stem export (`stems_out`), and master LUFS/true-peak/ERB diagnostics.
    RenderArrangement {
        project: DawProject,
        #[serde(alias = "output_wav")]
        out: String,
        #[serde(default)]
        stems_out: Option<String>,
    },
    /// Compile a [`DawProject`] directly into Kerf's unified `.kerf` timeline document (with
    /// `tempo`, `bus`, `send`, `audio.midi`, `audio.sfx`, and `audio.plugin`), optionally writing
    /// it to `out`.
    ExportKerfProject {
        project: DawProject,
        #[serde(default, alias = "output_kerf")]
        out: Option<String>,
    },
}

fn default_true() -> bool {
    true
}
fn default_tail_sec() -> f64 {
    0.45
}
fn default_max_macros() -> usize {
    6
}
fn default_step_eps() -> f32 {
    0.08
}
fn default_slot_sec() -> f64 {
    1.5
}
fn default_gap_sec() -> f64 {
    0.15
}
fn default_alpha() -> f64 {
    0.7
}
fn default_beta() -> f64 {
    0.3
}
fn default_max_clusters() -> usize {
    16
}
fn default_min_radius_eps() -> f64 {
    0.12
}

impl AudioStudioRequest {
    /// Every filesystem output path this request will write to, resolved against `base_dir`.
    /// Exhaustively covers all variants so CLI/worker sandboxes share ONE single source of truth.
    pub fn output_paths(&self, base_dir: &Path) -> Vec<PathBuf> {
        match self {
            Self::SfxRender { out, .. }
            | Self::SpatialRender { out, .. }
            | Self::RenderMidi { out, .. }
            | Self::SnapPatch { out, .. }
            | Self::AudioContactSheet { out, .. }
            | Self::IndexAtlas { out, .. } => vec![resolve_path(base_dir, out)],
            Self::RenderArrangement { out, stems_out, .. } => {
                let mut paths = vec![resolve_path(base_dir, out)];
                if let Some(stems) = stems_out {
                    paths.push(resolve_path(base_dir, stems));
                }
                paths
            }
            Self::ExportKerfProject { out, .. } => out
                .as_deref()
                .map(|p| vec![resolve_path(base_dir, p)])
                .unwrap_or_default(),
            Self::ScanPlugins { .. }
            | Self::ExtractMacros { .. }
            | Self::ProbeFx { .. }
            | Self::SearchAtlas { .. }
            | Self::RefineSearch { .. }
            | Self::ListArchetypes { .. }
            | Self::SearchIndexedAtlas { .. } => Vec::new(),
        }
    }
}

/// Strip 3D source positions from Layer-1 [`SfxEvent`]s so [`AcousticTransferNode`] ($\mathcal{P}_{4\text{D}}$)
/// owns 100% of geometric attenuation, ITD, and occlusion without double-attenuating Fire/Wind.
fn dry_centered_sfx_events(events: &[SfxEvent]) -> Vec<SfxEvent> {
    events
        .iter()
        .cloned()
        .map(|mut ev| {
            match &mut ev {
                SfxEvent::Fire { position, .. } | SfxEvent::Wind { position, .. } => {
                    *position = [0.0; 3];
                }
                _ => {}
            }
            ev
        })
        .collect()
}

/// Execute an [`AudioStudioRequest`] resolving relative paths against `base_dir`.
pub fn run_studio_request(req: &AudioStudioRequest, base_dir: &Path) -> Result<Value, String> {
    match req {
        AudioStudioRequest::SfxRender {
            events,
            duration_sec,
            out,
        } => {
            if !duration_sec.is_finite() || *duration_sec <= 0.0 || *duration_sec > 600.0 {
                return Err("duration_sec must be finite and in (0, 600]".to_owned());
            }
            let pcm = synthesize_sfx(events, *duration_sec, FoleyListener::default());
            let out_path = resolve_path(base_dir, out);
            write_wav(&out_path, &pcm)?;
            let fp = extract_fingerprint(&pcm);
            Ok(json!({
                "op": "sfx_render",
                "output_wav": out_path.to_string_lossy(),
                "sample_rate": RATE,
                "channels": CHANNELS,
                "frames": pcm.len() / CHANNELS,
                "duration_sec": (pcm.len() / CHANNELS) as f64 / f64::from(RATE),
                "rms_db": fp.rms_db,
                "fingerprint": fp,
            }))
        }
        AudioStudioRequest::SpatialRender {
            events,
            emitter,
            listener,
            walls,
            room_size,
            room_material,
            duration_sec,
            out,
        } => {
            if !duration_sec.is_finite() || *duration_sec <= 0.0 || *duration_sec > 600.0 {
                return Err("duration_sec must be finite and in (0, 600]".to_owned());
            }
            let mesh = build_studio_acoustic_mesh(walls, *room_size, room_material);
            let bvh = kerf_geom::bvh::TriangleBvh::build(&mesh.positions, &mesh.triangles);
            let mut scene = kerf_geom::acoustics::AcousticScene::new(&bvh, &mesh.normals);
            if !mesh.materials.is_empty() {
                scene.tri_materials = Some(&mesh.materials);
            }
            let transfer = kerf_geom::acoustics::solve_acoustic_transfer(&scene, emitter, listener);

            // Synthesize dry Layer-1 SFX centered at origin (stripping per-event 3D positions
            // so AcousticTransferNode owns 100% of geometric attenuation/ITD/occlusion).
            let dry_listener = FoleyListener {
                position: [0.0; 3],
                right: [1.0, 0.0, 0.0],
                ..FoleyListener::default()
            };
            let centered_events = dry_centered_sfx_events(events);
            let dry_stereo = synthesize_sfx(&centered_events, *duration_sec, dry_listener);
            let dry_frames = dry_stereo.len() / CHANNELS;
            let extra_tail = ((transfer.direct.delay_sec + transfer.late_reverb.rt60_sec.min(1.5))
                * f64::from(RATE))
            .ceil() as usize;
            let total_frames = dry_frames + extra_tail;
            let mut mono = vec![0.0f32; total_frames];
            for i in 0..dry_frames {
                mono[i] = 0.5 * (dry_stereo[2 * i] + dry_stereo[2 * i + 1]);
            }
            let mut node =
                crate::spatial::AcousticTransferNode::new(crate::spatial::SpatialTransferConfig {
                    sample_rate: RATE,
                    max_delay_sec: (transfer.direct.delay_sec + 0.35).clamp(0.5, 2.0),
                    ..crate::spatial::SpatialTransferConfig::default()
                });
            node.set_transfer(&transfer);
            let mut pcm = vec![0.0f32; total_frames * CHANNELS];
            node.process_mono(&mono, &mut pcm);
            for s in &mut pcm {
                *s = s.tanh();
            }
            let out_path = resolve_path(base_dir, out);
            write_wav(&out_path, &pcm)?;
            let fp = extract_fingerprint(&pcm);
            Ok(json!({
                "op": "spatial_render",
                "output_wav": out_path.to_string_lossy(),
                "sample_rate": RATE,
                "channels": CHANNELS,
                "frames": total_frames,
                "duration_sec": total_frames as f64 / f64::from(RATE),
                "rms_db": fp.rms_db,
                "fingerprint": fp,
                "transfer": transfer,
            }))
        }
        AudioStudioRequest::ScanPlugins {
            dirs,
            include_builtins,
        } => {
            let paths: Vec<PathBuf> = dirs.iter().map(|d| resolve_path(base_dir, d)).collect();
            let report = scan_plugin_ecosystem(&paths, *include_builtins);
            serde_json::to_value(report).map_err(|e| format!("serializing scan report: {e}"))
        }
        AudioStudioRequest::RenderMidi {
            plugin_id,
            plugin_path,
            patch_path,
            clip,
            params,
            macro_deltas,
            fx_chain,
            tail_sec,
            out,
        } => {
            let cached_patch = patch_path
                .as_deref()
                .map(|p| read_kerfpatch(&resolve_path(base_dir, p)))
                .transpose()?;
            let mut inst = load_plugin_instance(
                plugin_id,
                plugin_path.as_deref(),
                patch_path.as_deref(),
                params.as_deref(),
                base_dir,
            )?;
            if !macro_deltas.is_empty() {
                if let Some(basis) = cached_patch.as_ref().and_then(|p| p.stiff_macros.as_ref())
                    && params.is_none()
                    && basis.total_params == inst.param_count()
                {
                    apply_stiff_macros(inst.as_mut(), basis, macro_deltas);
                } else {
                    let basis = extract_stiff_macros(inst.as_mut(), macro_deltas.len(), 0.08);
                    apply_stiff_macros(inst.as_mut(), &basis, macro_deltas);
                }
            }
            let mut pcm = render_midi_clip(inst.as_mut(), clip, *tail_sec);
            for stage in fx_chain {
                let mut fx = load_plugin_instance(
                    &stage.plugin_id,
                    stage.plugin_path.as_deref(),
                    stage.patch_path.as_deref(),
                    stage.params.as_deref(),
                    base_dir,
                )?;
                fx.reset();
                process_fx_chunked(fx.as_mut(), &mut pcm, DEFAULT_PLUGIN_BLOCK_FRAMES);
            }
            let out_path = resolve_path(base_dir, out);
            write_wav(&out_path, &pcm)?;
            let fp = extract_fingerprint(&pcm);
            Ok(json!({
                "op": "render_midi",
                "plugin_id": plugin_id,
                "output_wav": out_path.to_string_lossy(),
                "sample_rate": RATE,
                "channels": CHANNELS,
                "frames": pcm.len() / CHANNELS,
                "duration_sec": (pcm.len() / CHANNELS) as f64 / f64::from(RATE),
                "fingerprint": fp,
            }))
        }
        AudioStudioRequest::ExtractMacros {
            plugin_id,
            plugin_path,
            patch_path,
            params,
            max_macros,
            step_eps,
        } => {
            let mut inst = load_plugin_instance(
                plugin_id,
                plugin_path.as_deref(),
                patch_path.as_deref(),
                params.as_deref(),
                base_dir,
            )?;
            let basis = extract_stiff_macros(inst.as_mut(), *max_macros, *step_eps);
            serde_json::to_value(basis).map_err(|e| format!("serializing stiff macros: {e}"))
        }
        AudioStudioRequest::ProbeFx {
            plugin_id,
            plugin_path,
            patch_path,
            params,
        } => {
            let mut inst = load_plugin_instance(
                plugin_id,
                plugin_path.as_deref(),
                patch_path.as_deref(),
                params.as_deref(),
                base_dir,
            )?;
            let card = probe_fx_operator(inst.as_mut());
            serde_json::to_value(card).map_err(|e| format!("serializing fx card: {e}"))
        }
        AudioStudioRequest::SnapPatch {
            plugin_id,
            plugin_path,
            patch_id,
            name,
            tags,
            params,
            extract_macros,
            out,
        } => {
            let mut inst = load_plugin_instance(
                plugin_id,
                plugin_path.as_deref(),
                None,
                params.as_deref(),
                base_dir,
            )?;
            let mut patch = KerfPatch::snap_live(inst.as_mut(), patch_id, name, tags.clone())?;
            if let Some(p) = plugin_path {
                patch.plugin_path = Some(resolve_path(base_dir, p).to_string_lossy().into_owned());
            }
            if inst.descriptor().kind == PluginKind::Instrument {
                let probe_pcm = render_midi_clip(inst.as_mut(), &canonical_probe_midi(), 0.2);
                patch.fingerprint = Some(extract_fingerprint(&probe_pcm));
            } else {
                patch.fx_card = Some(probe_fx_operator(inst.as_mut()));
            }
            if *extract_macros {
                patch.stiff_macros = Some(extract_stiff_macros(inst.as_mut(), 6, 0.08));
            }
            let out_path = resolve_path(base_dir, out);
            if let Some(parent) = out_path.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("creating patch directory {}: {e}", parent.display()))?;
            }
            let json_bytes = serde_json::to_vec_pretty(&patch)
                .map_err(|e| format!("serializing .kerfpatch: {e}"))?;
            fs::write(&out_path, json_bytes)
                .map_err(|e| format!("writing {}: {e}", out_path.display()))?;
            Ok(json!({
                "op": "snap_patch",
                "output_patch": out_path.to_string_lossy(),
                "patch": patch,
            }))
        }
        AudioStudioRequest::AudioContactSheet {
            candidates,
            backing_wav,
            clip,
            slot_duration_sec,
            gap_sec,
            out,
        } => {
            let probe_clip = clip.clone().unwrap_or_else(canonical_probe_midi);
            let backing_pcm = if let Some(b_path) = backing_wav {
                Some(read_wav(&resolve_path(base_dir, b_path))?)
            } else {
                None
            };

            let slice = &candidates[..candidates.len().min(8)];
            let rendered: Vec<(String, String, Vec<f32>)> = slice
                .par_iter()
                .map(|cand| -> Result<(String, String, Vec<f32>), String> {
                    let pcm = if let Some(wav) = &cand.wav_path {
                        read_wav(&resolve_path(base_dir, wav))?
                    } else if let Some(pid) = &cand.plugin_id {
                        let mut inst = load_plugin_instance(
                            pid,
                            cand.plugin_path.as_deref(),
                            cand.patch_path.as_deref(),
                            cand.params.as_deref(),
                            base_dir,
                        )?;
                        render_midi_clip(inst.as_mut(), &probe_clip, 0.25)
                    } else if let Some(ppath) = &cand.patch_path {
                        let patch = read_kerfpatch(&resolve_path(base_dir, ppath))?;
                        let mut inst = load_plugin_instance(
                            &patch.plugin_id,
                            cand.plugin_path.as_deref(),
                            Some(ppath),
                            cand.params.as_deref(),
                            base_dir,
                        )?;
                        render_midi_clip(inst.as_mut(), &probe_clip, 0.25)
                    } else {
                        return Err(format!(
                            "candidate `{}` must specify `plugin_id`, `patch_path`, or `wav_path`",
                            cand.id
                        ));
                    };
                    Ok((cand.id.clone(), cand.name.clone(), pcm))
                })
                .collect::<Result<Vec<_>, _>>()?;

            let refs: Vec<AuditionCandidate<'_>> = rendered
                .iter()
                .map(|(id, name, pcm)| AuditionCandidate {
                    id: id.clone(),
                    name: name.clone(),
                    pcm_stereo_48k: pcm.as_slice(),
                })
                .collect();
            let sheet = build_audio_contact_sheet(
                &refs,
                backing_pcm.as_deref(),
                *slot_duration_sec,
                *gap_sec,
            );
            let out_path = resolve_path(base_dir, out);
            write_wav(&out_path, &sheet.pcm_stereo_48k)?;
            Ok(json!({
                "op": "audio_contact_sheet",
                "output_wav": out_path.to_string_lossy(),
                "sample_rate": RATE,
                "channels": CHANNELS,
                "duration_sec": sheet.duration_sec,
                "in_context": sheet.in_context,
                "slots": sheet.slots,
            }))
        }
        AudioStudioRequest::SearchAtlas {
            entries,
            query,
            backing_wav,
            target_wav,
        } => {
            let mut q = query.clone();
            if q.mix_erb_mask.is_none()
                && let Some(b_path) = backing_wav
            {
                let pcm = read_wav(&resolve_path(base_dir, b_path))?;
                q.mix_erb_mask = Some(extract_fingerprint(&pcm).erb_spectrum);
            }
            if q.target_fingerprint.is_none()
                && let Some(t_path) = target_wav
            {
                let pcm = read_wav(&resolve_path(base_dir, t_path))?;
                q.target_fingerprint = Some(extract_fingerprint(&pcm));
            }
            let hits = search_atlas(entries, &q);
            Ok(json!({
                "op": "search_atlas",
                "hits": hits,
            }))
        }
        AudioStudioRequest::RefineSearch {
            current_target,
            polytope,
            entries,
            winner_id,
            rejected_ids,
            alpha,
            beta,
            query,
        } => {
            let mut updated_polytope = polytope.clone();
            let refined = if let Some(ref mut poly) = updated_polytope {
                refine_query_cutting_plane(poly, entries, winner_id, rejected_ids)
            } else {
                refine_query_by_choice(
                    current_target.as_ref(),
                    entries,
                    winner_id,
                    rejected_ids,
                    *alpha,
                    *beta,
                )
            }
            .ok_or_else(|| format!("winner_id `{winner_id}` not found in entries"))?;
            let mut next_q = query.clone();
            next_q.target_fingerprint = Some(refined.clone());
            let hits = search_atlas(entries, &next_q);
            Ok(json!({
                "op": "refine_search",
                "refined_target": refined,
                "polytope": updated_polytope,
                "hits": hits,
            }))
        }
        AudioStudioRequest::IndexAtlas {
            out,
            dirs,
            include_builtins,
            max_clusters,
            min_radius_eps,
        } => {
            let index_path = resolve_path(base_dir, out);
            let mut idx = SoundAtlasIndex::load_or_empty(&index_path)?;
            let search_dirs: Vec<PathBuf> =
                dirs.iter().map(|d| resolve_path(base_dir, d)).collect();
            let stats = idx.sync_dirs(&search_dirs, *include_builtins);
            let archetypes = idx
                .refresh_archetypes(*max_clusters, *min_radius_eps)
                .to_vec();
            idx.save(&index_path)?;
            Ok(json!({
                "op": "index_atlas",
                "index_path": index_path.to_string_lossy(),
                "stats": stats,
                "archetypes": archetypes,
            }))
        }
        AudioStudioRequest::ListArchetypes {
            index_path,
            max_clusters,
            min_radius_eps,
        } => {
            let path = resolve_path(base_dir, index_path);
            let idx = SoundAtlasIndex::load_or_empty(&path)?;
            let archetypes = idx.cached_or_compute_archetypes(*max_clusters, *min_radius_eps);
            Ok(json!({
                "op": "list_archetypes",
                "index_path": path.to_string_lossy(),
                "total_entries": idx.records.len(),
                "archetypes": archetypes,
            }))
        }
        AudioStudioRequest::SearchIndexedAtlas {
            index_path,
            cluster_id,
            max_clusters,
            min_radius_eps,
            query,
            backing_wav,
            target_wav,
        } => {
            let path = resolve_path(base_dir, index_path);
            let idx = SoundAtlasIndex::load_or_empty(&path)?;
            let scoped_entries = if let Some(cid) = cluster_id {
                idx.cluster_entries(*max_clusters, *min_radius_eps, cid)
            } else {
                idx.entries()
            };
            let mut q = query.clone();
            if q.mix_erb_mask.is_none()
                && let Some(b_path) = backing_wav
            {
                let pcm = read_wav(&resolve_path(base_dir, b_path))?;
                q.mix_erb_mask = Some(extract_fingerprint(&pcm).erb_spectrum);
            }
            if q.target_fingerprint.is_none()
                && let Some(t_path) = target_wav
            {
                let pcm = read_wav(&resolve_path(base_dir, t_path))?;
                q.target_fingerprint = Some(extract_fingerprint(&pcm));
            }
            let hits = search_atlas(&scoped_entries, &q);
            Ok(json!({
                "op": "search_indexed_atlas",
                "index_path": path.to_string_lossy(),
                "cluster_id": cluster_id,
                "candidate_pool_size": scoped_entries.len(),
                "hits": hits,
            }))
        }
        AudioStudioRequest::RenderArrangement {
            project,
            out,
            stems_out,
        } => {
            let stems_dir = stems_out.as_deref().map(|s| resolve_path(base_dir, s));
            let mix = render_daw_project(project, base_dir, stems_dir.as_deref())?;
            let out_path = resolve_path(base_dir, out);
            write_wav(&out_path, &mix.master_pcm)?;
            Ok(json!({
                "op": "render_arrangement",
                "output_wav": out_path.to_string_lossy(),
                "sample_rate": RATE,
                "channels": CHANNELS,
                "frames": mix.master_pcm.len() / CHANNELS,
                "duration_sec": mix.duration_sec,
                "rms_db": mix.rms_db,
                "true_peak_db": mix.true_peak_db,
                "lufs_est": mix.lufs_est,
                "max_pdc_latency_samples": mix.max_pdc_latency_samples,
                "mix_fingerprint": mix.mix_fingerprint,
                "tracks": mix.tracks,
            }))
        }
        AudioStudioRequest::ExportKerfProject { project, out } => {
            let (kerf_project, duration_sec) = daw_project_to_kerf_project(project, base_dir)?;
            let doc = kerf_lang::print_document(
                &kerf_project,
                kerf_model::Catalog::builtin(),
                kerf_lang::PrintOptions::default(),
            );
            let output_kerf = if let Some(raw_out) = out {
                let out_path = resolve_path(base_dir, raw_out);
                if let Some(parent) = out_path.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)
                        .map_err(|e| format!("creating directory {}: {e}", parent.display()))?;
                }
                fs::write(&out_path, &doc)
                    .map_err(|e| format!("writing {}: {e}", out_path.display()))?;
                Some(out_path.to_string_lossy().into_owned())
            } else {
                None
            };
            Ok(json!({
                "op": "export_kerf_project",
                "output_kerf": output_kerf,
                "duration_sec": duration_sec,
                "kerf_doc": doc,
            }))
        }
    }
}

fn resolve_path(base_dir: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base_dir.join(p)
    }
}

fn write_wav(path: &Path, pcm: &[f32]) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("creating directory {}: {e}", parent.display()))?;
    }
    let wav = encode_wav_stereo_48k(pcm);
    fs::write(path, wav).map_err(|e| format!("writing {}: {e}", path.display()))
}

fn read_wav(path: &Path) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("reading WAV {}: {e}", path.display()))?;
    decode_wav_pcm16_stereo_48k(&bytes)
}

fn read_kerfpatch(path: &Path) -> Result<KerfPatch, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("reading .kerfpatch {}: {e}", path.display()))?;
    serde_json::from_str(&raw).map_err(|e| format!("parsing .kerfpatch {}: {e}", path.display()))
}

fn load_plugin_instance(
    plugin_id: &str,
    plugin_path: Option<&str>,
    patch_path: Option<&str>,
    params: Option<&[f32]>,
    base_dir: &Path,
) -> Result<Box<dyn PluginInstance>, String> {
    let inst = crate::daw::PreparedPluginPool::global().checkout_with_path(
        plugin_id,
        plugin_path,
        patch_path,
        params,
        &[],
        None,
        base_dir,
    )?;
    Ok(Box::new(inst))
}

#[derive(Default)]
struct StudioAcousticMesh {
    positions: Vec<[f64; 3]>,
    triangles: Vec<[u32; 3]>,
    normals: Vec<[f64; 3]>,
    materials: Vec<kerf_geom::acoustics::AcousticMaterial>,
}

impl StudioAcousticMesh {
    fn append_aabb_box(
        &mut self,
        center: [f64; 3],
        half: [f64; 3],
        inward: bool,
        mat: kerf_geom::acoustics::AcousticMaterial,
    ) {
        let base = self.positions.len() as u32;
        let [cx, cy, cz] = center;
        let [hx, hy, hz] = [
            half[0].abs().max(1e-3),
            half[1].abs().max(1e-3),
            half[2].abs().max(1e-3),
        ];
        self.positions.extend_from_slice(&[
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
        ]);
        let s = if inward { -1.0 } else { 1.0 };
        let faces: [([u32; 3], [u32; 3], [f64; 3]); 6] = [
            ([0, 1, 2], [0, 2, 3], [0.0, 0.0, -s]),
            ([4, 6, 5], [4, 7, 6], [0.0, 0.0, s]),
            ([0, 3, 7], [0, 7, 4], [-s, 0.0, 0.0]),
            ([1, 5, 6], [1, 6, 2], [s, 0.0, 0.0]),
            ([0, 4, 5], [0, 5, 1], [0.0, -s, 0.0]),
            ([3, 2, 6], [3, 6, 7], [0.0, s, 0.0]),
        ];
        for (t0, t1, n) in faces {
            self.triangles
                .push([base + t0[0], base + t0[1], base + t0[2]]);
            self.triangles
                .push([base + t1[0], base + t1[1], base + t1[2]]);
            self.normals.push(n);
            self.normals.push(n);
            self.materials.push(mat);
            self.materials.push(mat);
        }
    }
}

fn build_studio_acoustic_mesh(
    walls: &[AcousticWallSpec],
    room_size: Option<[f64; 3]>,
    room_material: &str,
) -> StudioAcousticMesh {
    let mut mesh = StudioAcousticMesh::default();
    if let Some([sx, sy, sz]) = room_size
        && sx > 0.1
        && sy > 0.1
        && sz > 0.1
    {
        let mat = kerf_geom::acoustics::AcousticMaterial::from_name(room_material);
        mesh.append_aabb_box([0.0, 0.0, 0.0], [sx * 0.5, sy * 0.5, sz * 0.5], true, mat);
    }
    for w in walls {
        let mat = kerf_geom::acoustics::AcousticMaterial::from_name(&w.material);
        mesh.append_aabb_box(w.center, w.half_extents, false, mat);
    }
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::midi::{MidiNote, TempoMap};
    use kerf_model::Time;

    #[test]
    fn studio_json_pipeline_runs_sfx_patch_vault_midi_atlas_and_contact_sheet() {
        let dir =
            std::env::temp_dir().join(format!("kerf_audio_studio_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");

        // 1. Always-on procedural SFX render (riser + impact).
        let sfx_res = run_studio_request(
            &AudioStudioRequest::SfxRender {
                events: vec![
                    SfxEvent::Riser {
                        time: Time::ZERO,
                        duration_sec: 0.4,
                        start_hz: 120.0,
                        end_hz: 2200.0,
                        curve: 2.0,
                        noise_mix: 0.4,
                        stereo_spread: 0.5,
                        gain: 0.85,
                    },
                    SfxEvent::Impact {
                        time: Time::from_seconds(0.4).unwrap(),
                        sub_hz: 100.0,
                        sub_end_hz: 36.0,
                        decay_sec: 0.35,
                        punch: 0.7,
                        brightness: 0.5,
                        gain: 0.9,
                    },
                ],
                duration_sec: 0.8,
                out: "sfx.wav".to_owned(),
            },
            &dir,
        )
        .expect("sfx_render succeeds");
        assert_eq!(sfx_res["op"], "sfx_render");
        assert!(dir.join("sfx.wav").is_file());

        // 2. Snap a vintage-style Analog Poly patch into a portable .kerfpatch file.
        let snap_res = run_studio_request(
            &AudioStudioRequest::SnapPatch {
                plugin_id: "builtin.analog_poly".to_owned(),
                plugin_path: None,
                patch_id: "patch.warm_pad".to_owned(),
                name: "Warm 80s Pad".to_owned(),
                tags: vec!["vintage".to_owned(), "pad".to_owned(), "warm".to_owned()],
                params: None,
                extract_macros: false,
                out: "vault/warm_pad.kerfpatch".to_owned(),
            },
            &dir,
        )
        .expect("snap_patch succeeds");
        assert!(dir.join("vault/warm_pad.kerfpatch").is_file());
        assert!(snap_res["patch"]["fingerprint"].is_object());

        // 3. Scan directory discovers the .kerfpatch and WAV alongside built-ins.
        let scan_res = run_studio_request(
            &AudioStudioRequest::ScanPlugins {
                dirs: vec![".".to_owned()],
                include_builtins: true,
            },
            &dir,
        )
        .expect("scan_plugins succeeds");
        let assets = scan_res["assets"].as_array().expect("assets array");
        assert!(assets.iter().any(|a| a["asset_kind"] == "kerfpatch"));
        assert!(assets.iter().any(|a| a["asset_kind"] == "sample_wav"));

        // 4. Render MIDI through snapped patch + TapeChannelFx post-effect.
        let clip = MidiClip {
            name: "chords".to_owned(),
            tempo_map: TempoMap::constant(120.0),
            notes: vec![
                MidiNote {
                    beat: 0.0,
                    duration_beats: 1.0,
                    pitch: 53,
                    velocity: 96,
                    channel: 0,
                },
                MidiNote {
                    beat: 0.0,
                    duration_beats: 1.0,
                    pitch: 60,
                    velocity: 92,
                    channel: 0,
                },
            ],
            ..MidiClip::default()
        };
        let midi_res = run_studio_request(
            &AudioStudioRequest::RenderMidi {
                plugin_id: "builtin.analog_poly".to_owned(),
                plugin_path: None,
                patch_path: Some("vault/warm_pad.kerfpatch".to_owned()),
                clip: clip.clone(),
                params: None,
                macro_deltas: Vec::new(),
                fx_chain: vec![FxStageSpec {
                    plugin_id: "builtin.tape_channel".to_owned(),
                    plugin_path: None,
                    patch_path: None,
                    params: Some(vec![0.4, 0.3, 0.55, 0.25, 0.15, 0.6]),
                }],
                tail_sec: 0.25,
                out: "backing.wav".to_owned(),
            },
            &dir,
        )
        .expect("render_midi succeeds");
        assert!(midi_res["frames"].as_u64().unwrap() > 24_000);

        // 5. Build in-context Audio Contact Sheet layering 2 candidate instruments over backing.wav.
        let sheet_res = run_studio_request(
            &AudioStudioRequest::AudioContactSheet {
                candidates: vec![
                    ContactSheetCandidateSpec {
                        id: "felt".to_owned(),
                        name: "Felt Piano".to_owned(),
                        plugin_id: Some("builtin.felt_piano".to_owned()),
                        plugin_path: None,
                        patch_path: None,
                        wav_path: None,
                        params: None,
                    },
                    ContactSheetCandidateSpec {
                        id: "sub".to_owned(),
                        name: "Vintage Sub".to_owned(),
                        plugin_id: Some("builtin.vintage_sub".to_owned()),
                        plugin_path: None,
                        patch_path: None,
                        wav_path: None,
                        params: None,
                    },
                ],
                backing_wav: Some("backing.wav".to_owned()),
                clip: Some(clip),
                slot_duration_sec: 0.45,
                gap_sec: 0.1,
                out: "audition_sheet.wav".to_owned(),
            },
            &dir,
        )
        .expect("audio_contact_sheet succeeds");
        assert_eq!(sheet_res["in_context"], true);
        assert_eq!(sheet_res["slots"].as_array().unwrap().len(), 2);
        assert!(dir.join("audition_sheet.wav").is_file());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn studio_phase2_indexed_atlas_and_arrangement_pipeline() {
        use crate::daw::{BusSend, DawBus, DawTrack, DawTrackSource, PlacedMidiClip};

        let dir = std::env::temp_dir().join(format!(
            "kerf_audio_studio_phase2_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");

        // 1. Index built-in instruments into a persistent Sound Atlas file.
        let idx_res = run_studio_request(
            &AudioStudioRequest::IndexAtlas {
                out: "atlas/sound_atlas.json".to_owned(),
                dirs: Vec::new(),
                include_builtins: true,
                max_clusters: 8,
                min_radius_eps: 0.05,
            },
            &dir,
        )
        .expect("index_atlas succeeds");
        assert_eq!(idx_res["op"], "index_atlas");
        assert!(dir.join("atlas/sound_atlas.json").is_file());
        let archetypes = idx_res["archetypes"].as_array().expect("archetypes array");
        assert!(!archetypes.is_empty());
        let first_cluster_id = archetypes[0]["cluster_id"].as_str().unwrap().to_owned();

        // 2. List archetypes from disk without re-scanning.
        let list_res = run_studio_request(
            &AudioStudioRequest::ListArchetypes {
                index_path: "atlas/sound_atlas.json".to_owned(),
                max_clusters: 8,
                min_radius_eps: 0.05,
            },
            &dir,
        )
        .expect("list_archetypes succeeds");
        assert_eq!(list_res["op"], "list_archetypes");
        assert!(list_res["total_entries"].as_u64().unwrap() >= 3);

        // 3. Render a multi-track DAW arrangement with instrument + SFX + aux tape bus + stems.
        let chords = MidiClip {
            name: "chords".to_owned(),
            tempo_map: TempoMap::constant(120.0),
            notes: vec![
                MidiNote {
                    beat: 0.0,
                    duration_beats: 1.5,
                    pitch: 53,
                    velocity: 92,
                    channel: 0,
                },
                MidiNote {
                    beat: 0.0,
                    duration_beats: 1.5,
                    pitch: 60,
                    velocity: 88,
                    channel: 0,
                },
            ],
            ..MidiClip::default()
        };
        let project = DawProject {
            name: "phase2_demo".to_owned(),
            tempo_map: TempoMap::constant(120.0),
            duration_beats: Some(2.0),
            tail_sec: 0.25,
            tracks: vec![
                DawTrack {
                    id: "keys".to_owned(),
                    name: "Felt Keys".to_owned(),
                    source: DawTrackSource::Instrument {
                        plugin_id: "builtin.felt_piano".to_owned(),
                        patch_path: None,
                        params: None,
                        macro_deltas: Vec::new(),
                        clips: vec![PlacedMidiClip {
                            start_beat: 0.0,
                            clip: chords,
                        }],
                        host_cmd: None,
                    },
                    gain_db: -2.0,
                    pan: -0.15,
                    mute: false,
                    solo: false,
                    fx_chain: Vec::new(),
                    bus: None,
                    sends: vec![BusSend {
                        bus_id: "tape_aux".to_owned(),
                        level_db: -10.0,
                        pre_fader: false,
                    }],
                },
                DawTrack {
                    id: "riser".to_owned(),
                    name: "Pre-Chorus Riser".to_owned(),
                    source: DawTrackSource::Sfx {
                        events: vec![SfxEvent::Riser {
                            time: Time::ZERO,
                            duration_sec: 0.6,
                            start_hz: 150.0,
                            end_hz: 1800.0,
                            curve: 2.0,
                            noise_mix: 0.35,
                            stereo_spread: 0.4,
                            gain: 0.65,
                        }],
                    },
                    gain_db: -4.0,
                    pan: 0.15,
                    mute: false,
                    solo: false,
                    fx_chain: Vec::new(),
                    bus: None,
                    sends: Vec::new(),
                },
            ],
            buses: vec![DawBus {
                id: "tape_aux".to_owned(),
                name: "Tape Return".to_owned(),
                gain_db: -3.0,
                pan: 0.0,
                fx_chain: vec![FxStageSpec {
                    plugin_id: "builtin.tape_channel".to_owned(),
                    plugin_path: None,
                    patch_path: None,
                    params: Some(vec![0.45, 0.3, 0.55, 0.2, 0.15, 0.6]),
                }],
            }],
            master_fx: Vec::new(),
            master_gain_db: 0.0,
        };

        let mix_res = run_studio_request(
            &AudioStudioRequest::RenderArrangement {
                project,
                out: "mix/master.wav".to_owned(),
                stems_out: Some("mix/stems".to_owned()),
            },
            &dir,
        )
        .expect("render_arrangement succeeds");
        assert_eq!(mix_res["op"], "render_arrangement");
        assert!(dir.join("mix/master.wav").is_file());
        assert!(dir.join("mix/stems/keys.wav").is_file());
        assert!(dir.join("mix/stems/riser.wav").is_file());
        assert!(mix_res["lufs_est"].as_f64().unwrap().is_finite());

        // 4. Drill into a Level-0 archetype using the rendered mixdown as live backing ERB mask.
        let search_res = run_studio_request(
            &AudioStudioRequest::SearchIndexedAtlas {
                index_path: "atlas/sound_atlas.json".to_owned(),
                cluster_id: Some(first_cluster_id),
                max_clusters: 8,
                min_radius_eps: 0.05,
                query: AtlasSearchQuery::default(),
                backing_wav: Some("mix/master.wav".to_owned()),
                target_wav: None,
            },
            &dir,
        )
        .expect("search_indexed_atlas succeeds");
        assert_eq!(search_res["op"], "search_indexed_atlas");
        assert!(search_res["candidate_pool_size"].as_u64().unwrap() >= 1);
        assert!(!search_res["hits"].as_array().unwrap().is_empty());

        let _ = fs::remove_dir_all(&dir);
    }
}
