//! Unified JSON-serializable studio request/response runner for `kerf audio`, `kerf worker`,
//! `kpy.sfx`, and `kpy.music` — 100% pure-code Sound Physics, procedural SFX, 4D BVH spatial
//! acoustics, perceptual ERB analysis, and multi-track DAW arrangement.

use crate::atlas::{build_audio_contact_sheet, extract_fingerprint, AuditionCandidate};
use crate::atomic::{AtomicGraphSpec, CompiledAtomicGraph};
use crate::daw::{
    daw_project_to_kerf_project, measure_k_weighted_lufs, measure_peak_db, render_daw_project,
    DawProject,
};
use crate::foley::{encode_wav_stereo_48k, FoleyListener};
use crate::sfx::{read_wav_pcm16_stereo_48k, synthesize_sfx, SfxEvent};
use crate::spatial::solve_room_transfer;
use crate::synth::{
    note_hz, recipes, render_patch_score, spatialize_in_room, Score, ScoreNote, SynthPatch,
};
use crate::{CHANNELS, RATE};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

/// Axis-aligned acoustic wall/obstacle slab used by [`AudioStudioRequest::SpatialRender`] and
/// [`SpatialRoomSpec`].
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

/// Optional 3D BVH/ARC room spatialization stage bound directly to a synth render.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpatialRoomSpec {
    pub emitter: kerf_geom::acoustics::AcousticEmitter,
    #[serde(default)]
    pub listener: kerf_geom::acoustics::AcousticListener,
    #[serde(default)]
    pub walls: Vec<AcousticWallSpec>,
    #[serde(default)]
    pub room_size: Option<[f64; 3]>,
    #[serde(default = "default_concrete_mat")]
    pub room_material: String,
}

/// Candidate entry for an 8-slot pure-code [`AudioStudioRequest::AuditionSheet`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AuditionCandidateSpec {
    pub id: String,
    pub name: String,
    /// Optional open recipe name (`sav_felt_piano`, `vintage_analog_pad`, etc.).
    #[serde(default)]
    pub recipe: Option<String>,
    /// Optional custom declarative [`SynthPatch`] (overrides `recipe`).
    #[serde(default)]
    pub patch: Option<SynthPatch>,
    /// Optional deterministic seed when resolving `recipe`.
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// Optional raw `.wav` recording/stem path (16-bit PCM).
    #[serde(default)]
    pub wav_path: Option<String>,
}

/// Unified studio request executed by [`run_studio_request`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum AudioStudioRequest {
    /// Always-on procedural SFX & transition synthesis (fire, wind, riser, impact, whoosh).
    SfxRender {
        events: Vec<SfxEvent>,
        duration_sec: f64,
        #[serde(alias = "output_wav")]
        out: String,
    },
    /// Render Layer-1 procedural SFX bound to a 3D [`kerf_geom::acoustics::AcousticEmitter`]
    /// through the 4D BVH acoustic transfer operator ($\mathcal{P}_{4\text{D}}$).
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
    /// List all open-source Sound Physics recipes with their complete inspectable JSON parameters.
    ListRecipes {
        #[serde(default = "default_seed")]
        seed: u64,
    },
    /// Render a pure-code [`SynthPatch`] (or named `recipe`) + continuous-gesture [`Score`]
    /// (optionally through a 3D BVH/ARC room) directly to a 48 kHz stereo WAV.
    RenderSynth {
        #[serde(default)]
        recipe: Option<String>,
        #[serde(default)]
        patch: Option<Box<SynthPatch>>,
        #[serde(default = "default_seed")]
        seed: u64,
        score: Score,
        #[serde(default = "default_tail_sec")]
        tail_sec: f64,
        #[serde(default)]
        spatial: Option<Box<SpatialRoomSpec>>,
        #[serde(alias = "output_wav")]
        out: String,
    },
    /// Render up to 8 pure-code sound design variations (or WAVs) into ONE 48 kHz stereo
    /// Audio Contact Sheet (dry or in-context over `backing_wav`) for single-turn listening.
    AuditionSheet {
        candidates: Vec<AuditionCandidateSpec>,
        #[serde(default)]
        backing_wav: Option<String>,
        #[serde(default)]
        score: Option<Score>,
        #[serde(default = "default_slot_sec")]
        slot_duration_sec: f64,
        #[serde(default = "default_gap_sec")]
        gap_sec: f64,
        #[serde(alias = "output_wav")]
        out: String,
    },
    /// Extract 24-band ERB perceptual fingerprint, loudness, and optional mix masking overlap
    /// from any rendered or recorded `.wav` file.
    AnalyzeWav {
        wav_path: String,
        #[serde(default)]
        backing_wav: Option<String>,
    },
    /// Render a multi-track pure-code [`DawProject`] with buses, aux sends, and optional stems.
    RenderArrangement {
        project: DawProject,
        #[serde(alias = "output_wav")]
        out: String,
        #[serde(default)]
        stems_out: Option<String>,
    },
    /// Compile a declarative [`DawProject`] directly into an editable canonical `.kerf` timeline.
    ExportKerfProject {
        project: DawProject,
        #[serde(default, alias = "output_kerf")]
        out: Option<String>,
    },
    /// Compile and render an arbitrary 5-Atom physical sound graph ([`AtomicGraphSpec`]) with
    /// zero named instrument/plugin classes, optional 3D room spatialization, and ERB analysis.
    RenderAtomic {
        graph: Box<AtomicGraphSpec>,
        duration_sec: f64,
        #[serde(default)]
        spatial: Option<Box<SpatialRoomSpec>>,
        #[serde(default)]
        input_wav: Option<String>,
        #[serde(default)]
        input_flow_source_id: usize,
        #[serde(default = "default_reamp_gain")]
        input_gain: f64,
        #[serde(alias = "output_wav")]
        out: String,
    },
    /// Synthesize a 5-Atom Ishizaka–Flanagan 2-mass vocal fold + power-normalized Kelly–Lochbaum
    /// vocal-tract vowel phrase (`"a"|"i"|"u"|"e"|"o"` sequence) with optional 3D BTM room.
    RenderVocal {
        #[serde(default = "default_vocal_f0")]
        f0_hz: f64,
        #[serde(default = "default_vocal_p_lung")]
        p_lung: f64,
        /// Sequence of `(vowel_name, duration_sec)` segments (defaults to `/a/`).
        #[serde(default)]
        vowels: Vec<(String, f64)>,
        #[serde(default)]
        spatial: Option<Box<SpatialRoomSpec>>,
        #[serde(alias = "output_wav")]
        out: String,
    },
    /// Synthesize a closed-loop Schelleng-controlled bowed string phrase (Track 7B) with optional
    /// 3D BTM room spatialization.
    RenderBowed {
        config: crate::atomic::ClosedLoopBowedConfig,
        #[serde(default = "default_bow_duration")]
        duration_sec: f64,
        #[serde(default)]
        spatial: Option<Box<SpatialRoomSpec>>,
        #[serde(alias = "output_wav")]
        out: String,
    },
}

fn default_reamp_gain() -> f64 {
    1.0
}
fn default_vocal_f0() -> f64 {
    130.0
}
fn default_vocal_p_lung() -> f64 {
    1200.0
}
fn default_bow_duration() -> f64 {
    1.0
}

impl AudioStudioRequest {
    /// Every filesystem path this request writes, resolved relative to `base_dir` for write guards.
    pub fn output_paths(&self, base_dir: &Path) -> Vec<PathBuf> {
        match self {
            Self::SfxRender { out, .. }
            | Self::SpatialRender { out, .. }
            | Self::RenderSynth { out, .. }
            | Self::AuditionSheet { out, .. }
            | Self::RenderAtomic { out, .. }
            | Self::RenderVocal { out, .. }
            | Self::RenderBowed { out, .. } => vec![resolve_path(base_dir, out)],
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
            Self::ListRecipes { .. } | Self::AnalyzeWav { .. } => Vec::new(),
        }
    }
}

fn dry_centered_sfx_events(events: &[SfxEvent]) -> Vec<SfxEvent> {
    events
        .iter()
        .cloned()
        .map(|mut ev| {
            match &mut ev {
                SfxEvent::Fire { position, .. } | SfxEvent::Wind { position, .. } => {
                    *position = [0.0; 3];
                }
                SfxEvent::Riser { .. }
                | SfxEvent::Downlifter { .. }
                | SfxEvent::Whoosh { .. }
                | SfxEvent::Impact { .. } => {}
            }
            ev
        })
        .collect()
}

fn default_seed() -> u64 {
    1
}
fn default_tail_sec() -> f64 {
    1.5
}
fn default_slot_sec() -> f64 {
    1.8
}
fn default_gap_sec() -> f64 {
    0.15
}

/// Execute an [`AudioStudioRequest`] resolving relative paths against `base_dir`.
pub fn run_studio_request(req: &AudioStudioRequest, base_dir: &Path) -> Result<Value, String> {
    match req {
        AudioStudioRequest::SfxRender {
            events,
            duration_sec,
            out,
        } => {
            let pcm = synthesize_sfx(events, *duration_sec, FoleyListener::default());
            let out_path = resolve_path(base_dir, out);
            write_wav_file(&out_path, &pcm)?;
            let fp = extract_fingerprint(&pcm);
            Ok(json!({
                "op": "sfx_render",
                "out": out_path.to_string_lossy(),
                "duration_sec": (pcm.len() / CHANNELS) as f64 / f64::from(RATE),
                "events": events.len(),
                "rms_db": fp.rms_db,
                "brightness": fp.brightness,
                "stereo_width": fp.stereo_width,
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
            let centered = dry_centered_sfx_events(events);
            let dry = synthesize_sfx(&centered, *duration_sec, FoleyListener::default());
            let transfer =
                solve_studio_room_transfer(walls, *room_size, room_material, emitter, listener);
            let wet = spatialize_in_room(&dry, &transfer);
            let out_path = resolve_path(base_dir, out);
            write_wav_file(&out_path, &wet)?;
            let fp = extract_fingerprint(&wet);
            Ok(json!({
                "op": "spatial_render",
                "out": out_path.to_string_lossy(),
                "duration_sec": (wet.len() / CHANNELS) as f64 / f64::from(RATE),
                "events": events.len(),
                "transfer": transfer,
                "rms_db": fp.rms_db,
                "brightness": fp.brightness,
                "stereo_width": fp.stereo_width,
            }))
        }
        AudioStudioRequest::ListRecipes { seed } => {
            let list = recipes::all_recipes(*seed);
            Ok(json!({
                "op": "list_recipes",
                "count": list.len(),
                "names": recipes::RECIPE_NAMES,
                "recipes": list,
            }))
        }
        AudioStudioRequest::RenderSynth {
            recipe,
            patch,
            seed,
            score,
            tail_sec,
            spatial,
            out,
        } => {
            let resolved_patch = resolve_synth_patch(recipe.as_deref(), patch.as_deref(), *seed)?;
            let mut pcm = render_patch_score(&resolved_patch, score, *tail_sec, 256);
            if let Some(room) = spatial {
                let transfer = solve_studio_room_transfer(
                    &room.walls,
                    room.room_size,
                    &room.room_material,
                    &room.emitter,
                    &room.listener,
                );
                pcm = spatialize_in_room(&pcm, &transfer);
            }
            let out_path = resolve_path(base_dir, out);
            write_wav_file(&out_path, &pcm)?;
            let fp = extract_fingerprint(&pcm);
            let peak_db = measure_peak_db(&pcm);
            let lufs_est = measure_k_weighted_lufs(&pcm);
            Ok(json!({
                "op": "render_synth",
                "patch_name": resolved_patch.name,
                "out": out_path.to_string_lossy(),
                "duration_sec": (pcm.len() / CHANNELS) as f64 / f64::from(RATE),
                "rms_db": fp.rms_db,
                "peak_db": peak_db,
                "lufs_est": lufs_est,
                "spatialized": spatial.is_some(),
                "fingerprint": fp,
            }))
        }
        AudioStudioRequest::AuditionSheet {
            candidates,
            backing_wav,
            score,
            slot_duration_sec,
            gap_sec,
            out,
        } => {
            let backing = match backing_wav {
                Some(path) => Some(read_wav_pcm16_stereo_48k(&resolve_path(base_dir, path))?),
                None => None,
            };
            let probe_score = score.clone().unwrap_or_else(default_audition_score);
            let rendered: Result<Vec<(String, String, Vec<f32>)>, String> = candidates
                .par_iter()
                .take(8)
                .map(|c| {
                    let pcm = if let Some(wav_p) = &c.wav_path {
                        read_wav_pcm16_stereo_48k(&resolve_path(base_dir, wav_p))?
                    } else {
                        let resolved =
                            resolve_synth_patch(c.recipe.as_deref(), c.patch.as_ref(), c.seed)?;
                        render_patch_score(&resolved, &probe_score, 0.45, 256)
                    };
                    Ok((c.id.clone(), c.name.clone(), pcm))
                })
                .collect();
            let rendered = rendered?;
            let refs: Vec<AuditionCandidate<'_>> = rendered
                .iter()
                .map(|(id, name, pcm)| AuditionCandidate {
                    id: id.clone(),
                    name: name.clone(),
                    pcm_stereo_48k: pcm.as_slice(),
                })
                .collect();
            let sheet =
                build_audio_contact_sheet(&refs, backing.as_deref(), *slot_duration_sec, *gap_sec);
            let out_path = resolve_path(base_dir, out);
            write_wav_file(&out_path, &sheet.pcm_stereo_48k)?;
            Ok(json!({
                "op": "audition_sheet",
                "out": out_path.to_string_lossy(),
                "duration_sec": sheet.duration_sec,
                "in_context": sheet.in_context,
                "slots": sheet.slots,
            }))
        }
        AudioStudioRequest::AnalyzeWav {
            wav_path,
            backing_wav,
        } => {
            let path = resolve_path(base_dir, wav_path);
            let pcm = read_wav_pcm16_stereo_48k(&path)?;
            let fp = extract_fingerprint(&pcm);
            let peak_db = measure_peak_db(&pcm);
            let lufs_est = measure_k_weighted_lufs(&pcm);
            let masking_overlap = match backing_wav {
                Some(bp) => {
                    let back = read_wav_pcm16_stereo_48k(&resolve_path(base_dir, bp))?;
                    let back_fp = extract_fingerprint(&back);
                    Some(fp.erb_masking_overlap(&back_fp.erb_spectrum))
                }
                None => None,
            };
            Ok(json!({
                "op": "analyze_wav",
                "wav_path": path.to_string_lossy(),
                "duration_sec": (pcm.len() / CHANNELS) as f64 / f64::from(RATE),
                "rms_db": fp.rms_db,
                "peak_db": peak_db,
                "lufs_est": lufs_est,
                "masking_overlap": masking_overlap,
                "fingerprint": fp,
            }))
        }
        AudioStudioRequest::RenderArrangement {
            project,
            out,
            stems_out,
        } => {
            let stems_dir = stems_out.as_deref().map(|s| resolve_path(base_dir, s));
            let res = render_daw_project(project, base_dir, stems_dir.as_deref())?;
            let out_path = resolve_path(base_dir, out);
            write_wav_file(&out_path, &res.master_pcm)?;
            Ok(json!({
                "op": "render_arrangement",
                "out": out_path.to_string_lossy(),
                "duration_sec": res.duration_sec,
                "rms_db": res.rms_db,
                "true_peak_db": res.true_peak_db,
                "lufs_est": res.lufs_est,
                "mix_fingerprint": res.mix_fingerprint,
                "tracks": res.tracks,
            }))
        }
        AudioStudioRequest::ExportKerfProject { project, out } => {
            let (kerf_proj, duration_sec) = daw_project_to_kerf_project(project, base_dir)?;
            let kerf_text = kerf_lang::print_document(
                &kerf_proj,
                kerf_model::Catalog::builtin(),
                kerf_lang::PrintOptions::default(),
            );
            let written = if let Some(path_str) = out {
                let p = resolve_path(base_dir, path_str);
                if let Some(parent) = p.parent() {
                    fs::create_dir_all(parent)
                        .map_err(|e| format!("creating parent dir {}: {e}", parent.display()))?;
                }
                fs::write(&p, &kerf_text).map_err(|e| format!("writing {}: {e}", p.display()))?;
                Some(p.to_string_lossy().into_owned())
            } else {
                None
            };
            Ok(json!({
                "op": "export_kerf_project",
                "out": written,
                "duration_sec": duration_sec,
                "kerf": kerf_text,
            }))
        }
        AudioStudioRequest::RenderAtomic {
            graph,
            duration_sec,
            spatial,
            input_wav,
            input_flow_source_id,
            input_gain,
            out,
        } => {
            let mut compiled = CompiledAtomicGraph::compile(graph)?;
            let stats = compiled.compiler_stats().clone();
            let mut pcm = if let Some(in_wav) = input_wav {
                let stereo =
                    crate::sfx::read_wav_pcm16_stereo_48k(&resolve_path(base_dir, in_wav))?;
                let frames = stereo.len() / CHANNELS;
                let mono: Vec<f64> = (0..frames)
                    .map(|i| {
                        0.5 * (f64::from(stereo[i * CHANNELS])
                            + f64::from(stereo[i * CHANNELS + 1]))
                    })
                    .collect();
                let mut out_buf = vec![0.0f32; frames * CHANNELS];
                compiled.render_block_reamp(
                    &mono,
                    *input_flow_source_id,
                    *input_gain,
                    &mut out_buf,
                );
                out_buf
            } else {
                let frames = ((duration_sec.clamp(0.01, 600.0)) * f64::from(RATE)).round() as usize;
                let mut out_buf = vec![0.0f32; frames * CHANNELS];
                compiled.render_block(frames, &mut out_buf);
                out_buf
            };
            let final_pcm = if let Some(room) = spatial {
                let transfer = solve_studio_room_transfer(
                    &room.walls,
                    room.room_size,
                    &room.room_material,
                    &room.emitter,
                    &room.listener,
                );
                spatialize_in_room(&pcm, &transfer)
            } else {
                std::mem::take(&mut pcm)
            };
            let out_path = resolve_path(base_dir, out);
            write_wav_file(&out_path, &final_pcm)?;
            let fp = extract_fingerprint(&final_pcm);
            let true_peak_db = measure_peak_db(&final_pcm);
            let lufs_est = measure_k_weighted_lufs(&final_pcm);
            Ok(json!({
                "op": "render_atomic",
                "out": out_path.to_string_lossy(),
                "duration_sec": (final_pcm.len() / CHANNELS) as f64 / f64::from(RATE),
                "rms_db": fp.rms_db,
                "true_peak_db": true_peak_db,
                "lufs_est": lufs_est,
                "compiler": {
                    "islands": stats.num_islands,
                    "free_nodes": stats.total_free_nodes,
                    "eliminated_leaves": stats.eliminated_leaf_nodes,
                    "eliminated_modals": stats.eliminated_modal_nodes,
                    "max_core_dim": stats.max_core_dim,
                    "sum_core_dim": stats.sum_core_dim,
                },
                "max_nl_residual": compiled.net.max_nl_residual,
                "fingerprint": fp,
            }))
        }
        AudioStudioRequest::RenderVocal {
            f0_hz,
            p_lung,
            vowels,
            spatial,
            out,
        } => {
            use crate::atomic::{CardinalVowel, VocalTractSynthesizer};
            let parse_v = |s: &str| match s.trim().to_ascii_lowercase().as_str() {
                "i" | "/i/" => CardinalVowel::I,
                "u" | "/u/" => CardinalVowel::U,
                "e" | "/e/" => CardinalVowel::E,
                "o" | "/o/" => CardinalVowel::O,
                _ => CardinalVowel::A,
            };
            let segs: Vec<(CardinalVowel, f64)> = if vowels.is_empty() {
                vec![(CardinalVowel::A, 0.5)]
            } else {
                vowels
                    .iter()
                    .map(|(v, d)| (parse_v(v), d.clamp(0.05, 10.0)))
                    .collect()
            };
            let mut synth = VocalTractSynthesizer::new(segs[0].0, *f0_hz, *p_lung);
            let sr = f64::from(RATE);
            let dt = 1.0 / sr;
            let mut mono = Vec::new();
            for (i, &(v, dur)) in segs.iter().enumerate() {
                let n = ((dur * sr).round() as usize).max(1);
                for k in 0..n {
                    if i > 0 {
                        synth.morph_vowel(segs[i - 1].0, v, k as f64 / n as f64);
                    }
                    mono.push(synth.step_sample(dt));
                }
            }
            let peak = mono.iter().map(|s| s.abs()).fold(1e-6_f64, f64::max);
            let mut pcm = Vec::with_capacity(mono.len() * CHANNELS);
            for s in mono {
                let y = (0.65 * s / peak) as f32;
                pcm.push(y);
                pcm.push(y);
            }
            let final_pcm = if let Some(room) = spatial {
                let transfer = solve_studio_room_transfer(
                    &room.walls,
                    room.room_size,
                    &room.room_material,
                    &room.emitter,
                    &room.listener,
                );
                spatialize_in_room(&pcm, &transfer)
            } else {
                pcm
            };
            let out_path = resolve_path(base_dir, out);
            write_wav_file(&out_path, &final_pcm)?;
            let fp = extract_fingerprint(&final_pcm);
            Ok(json!({
                "op": "render_vocal",
                "out": out_path.to_string_lossy(),
                "duration_sec": (final_pcm.len() / CHANNELS) as f64 / f64::from(RATE),
                "rms_db": fp.rms_db,
                "fingerprint": fp,
            }))
        }
        AudioStudioRequest::RenderBowed {
            config,
            duration_sec,
            spatial,
            out,
        } => {
            let n_samples = ((duration_sec.clamp(0.1, 30.0)) * f64::from(RATE)).round() as usize;
            let res = crate::atomic::synthesize_closed_loop_bowed(config, n_samples);
            let peak = res.samples.iter().map(|s| s.abs()).fold(1e-6_f64, f64::max);
            let mut pcm = Vec::with_capacity(res.samples.len() * CHANNELS);
            for s in res.samples {
                let y = (0.65 * s / peak) as f32;
                pcm.push(y);
                pcm.push(y);
            }
            let final_pcm = if let Some(room) = spatial {
                let transfer = solve_studio_room_transfer(
                    &room.walls,
                    room.room_size,
                    &room.room_material,
                    &room.emitter,
                    &room.listener,
                );
                spatialize_in_room(&pcm, &transfer)
            } else {
                pcm
            };
            let out_path = resolve_path(base_dir, out);
            write_wav_file(&out_path, &final_pcm)?;
            let fp = extract_fingerprint(&final_pcm);
            Ok(json!({
                "op": "render_bowed",
                "out": out_path.to_string_lossy(),
                "duration_sec": (final_pcm.len() / CHANNELS) as f64 / f64::from(RATE),
                "final_f_normal": res.final_f_normal,
                "steady_harmonicity": res.steady_harmonicity,
                "pitch_error_cents": res.pitch_error_cents,
                "fingerprint": fp,
            }))
        }
    }
}

fn resolve_synth_patch(
    recipe: Option<&str>,
    patch: Option<&SynthPatch>,
    seed: u64,
) -> Result<SynthPatch, String> {
    if let Some(p) = patch {
        return Ok(p.clone());
    }
    let name = recipe.unwrap_or("sav_felt_piano");
    recipes::by_name(name, seed).ok_or_else(|| {
        format!(
            "unknown synth recipe `{name}`; available: {}",
            recipes::RECIPE_NAMES.join(", ")
        )
    })
}

fn default_audition_score() -> Score {
    let mut s = Score::new(112.0);
    s.add_chord(
        (0.0, 1.5),
        &["D3", "A3", "E4", "F4"],
        0.78,
        0.62,
        14.0,
        true,
    );
    s.push(ScoreNote::new(1.5, 0.5, note_hz("A4"), 0.80).with_brightness(0.7));
    s.push(ScoreNote::new(2.0, 0.8, note_hz("G4"), 0.74).with_brightness(0.6));
    s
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

fn solve_studio_room_transfer(
    walls: &[AcousticWallSpec],
    room_size: Option<[f64; 3]>,
    room_material: &str,
    emitter: &kerf_geom::acoustics::AcousticEmitter,
    listener: &kerf_geom::acoustics::AcousticListener,
) -> kerf_geom::acoustics::AcousticTransfer {
    let mesh = build_studio_acoustic_mesh(walls, room_size, room_material);
    let bvh = kerf_geom::bvh::TriangleBvh::build(&mesh.positions, &mesh.triangles);
    let edges = kerf_geom::acoustics::extract_diffracting_edges(
        &mesh.positions,
        &mesh.triangles,
        &mesh.normals,
    );
    let mut scene = kerf_geom::acoustics::AcousticScene::new(&bvh, &mesh.normals);
    if !mesh.materials.is_empty() {
        scene.tri_materials = Some(&mesh.materials);
    }
    if !edges.is_empty() {
        scene.diffracting_edges = Some(&edges);
    }
    solve_room_transfer(&scene, emitter, listener)
}

fn resolve_path(base_dir: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base_dir.join(p)
    }
}

fn write_wav_file(path: &Path, stereo_48k: &[f32]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("creating parent dir {}: {e}", parent.display()))?;
    }
    fs::write(path, encode_wav_stereo_48k(stereo_48k))
        .map_err(|e| format!("writing WAV {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::daw::{DawTrack, DawTrackSource, PlacedScore};
    use crate::synth::TempoMap;

    #[test]
    fn studio_pure_code_sound_physics_pipeline_end_to_end() {
        let dir = std::env::temp_dir().join(format!("kerf_pure_studio_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // 1. List open-source Sound Physics recipes.
        let listed = run_studio_request(&AudioStudioRequest::ListRecipes { seed: 42 }, &dir)
            .expect("list_recipes succeeds");
        assert_eq!(listed["count"], 9);

        // 2. Render pure-code synth + 3D concert hall spatialization.
        let mut score = Score::new(112.0);
        score.add_chord(
            (0.0, 1.5),
            &["D3", "A3", "E4", "F4"],
            0.80,
            0.60,
            12.0,
            true,
        );
        let synth_res = run_studio_request(
            &AudioStudioRequest::RenderSynth {
                recipe: Some("sav_felt_piano".to_owned()),
                patch: None,
                seed: 7,
                score: score.clone(),
                tail_sec: 0.5,
                spatial: Some(Box::new(SpatialRoomSpec {
                    emitter: kerf_geom::acoustics::AcousticEmitter::new(
                        "piano",
                        [0.0, 1.2, -3.0],
                        [0.0; 3],
                    ),
                    listener: kerf_geom::acoustics::AcousticListener::default(),
                    walls: Vec::new(),
                    room_size: Some([14.0, 6.0, 18.0]),
                    room_material: "wood".to_owned(),
                })),
                out: "piano_hall.wav".to_owned(),
            },
            &dir,
        )
        .expect("render_synth succeeds");
        assert!(dir.join("piano_hall.wav").is_file());
        assert!(synth_res["rms_db"].as_f64().unwrap() > -45.0);

        // 3. Audition sheet comparing two pure-code recipes over the rendered piano bed.
        let sheet_res = run_studio_request(
            &AudioStudioRequest::AuditionSheet {
                candidates: vec![
                    AuditionCandidateSpec {
                        id: "pad".to_owned(),
                        name: "Blade Pad".to_owned(),
                        recipe: Some("vintage_analog_pad".to_owned()),
                        patch: None,
                        seed: 1,
                        wav_path: None,
                    },
                    AuditionCandidateSpec {
                        id: "bell".to_owned(),
                        name: "TZFM Bell".to_owned(),
                        recipe: Some("tzfm_wavefold_bell".to_owned()),
                        patch: None,
                        seed: 2,
                        wav_path: None,
                    },
                ],
                backing_wav: Some("piano_hall.wav".to_owned()),
                score: Some(score.clone()),
                slot_duration_sec: 0.6,
                gap_sec: 0.1,
                out: "audition.wav".to_owned(),
            },
            &dir,
        )
        .expect("audition_sheet succeeds");
        assert_eq!(sheet_res["slots"].as_array().unwrap().len(), 2);

        // 4. Analyze rendered WAV with ERB masking overlap.
        let analyzed = run_studio_request(
            &AudioStudioRequest::AnalyzeWav {
                wav_path: "audition.wav".to_owned(),
                backing_wav: Some("piano_hall.wav".to_owned()),
            },
            &dir,
        )
        .expect("analyze_wav succeeds");
        assert!(analyzed["masking_overlap"].as_f64().unwrap() >= 0.0);

        // 5. Render arrangement + export .kerf timeline.
        let daw_proj = DawProject {
            name: "studio_cue".to_owned(),
            tempo_map: TempoMap::constant(112.0),
            duration_beats: Some(2.0),
            tail_sec: 0.4,
            tracks: vec![DawTrack {
                id: "keys".to_owned(),
                name: "Keys".to_owned(),
                source: DawTrackSource::Synth {
                    recipe: Some("sav_felt_piano".to_owned()),
                    patch: None,
                    seed: 3,
                    clips: vec![PlacedScore {
                        start_beat: 0.0,
                        score,
                    }],
                },
                gain_db: -1.0,
                pan: 0.0,
                mute: false,
                solo: false,
                fx_chain: Vec::new(),
                bus: None,
                sends: Vec::new(),
            }],
            buses: Vec::new(),
            master_fx: Vec::new(),
            master_gain_db: 0.0,
        };
        let arr_res = run_studio_request(
            &AudioStudioRequest::RenderArrangement {
                project: daw_proj.clone(),
                out: "mix.wav".to_owned(),
                stems_out: Some("stems".to_owned()),
            },
            &dir,
        )
        .expect("render_arrangement succeeds");
        assert!(dir.join("mix.wav").is_file());
        assert!(arr_res["lufs_est"].as_f64().unwrap() > -60.0);

        let exp = run_studio_request(
            &AudioStudioRequest::ExportKerfProject {
                project: daw_proj,
                out: Some("cue.kerf".to_owned()),
            },
            &dir,
        )
        .expect("export_kerf_project succeeds");
        assert!(dir.join("cue.kerf").is_file());
        assert!(exp["kerf"].as_str().unwrap().contains("audio.synth@1"));

        let _ = fs::remove_dir_all(&dir);
    }
}
