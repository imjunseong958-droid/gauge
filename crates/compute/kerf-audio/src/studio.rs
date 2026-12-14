//! Unified JSON-serializable studio request/response runner for `kerf audio`, `kerf worker`,
//! and `kpy.sfx` / `kpy.music`.
//!
//! Keeps a clean separation between:
//! - Always-on procedural SFX (`op: "sfx_render"`) with zero external plugin exposure.
//! - On-demand DAW/music operations (`scan_plugins`, `render_midi`, `extract_macros`,
//!   `probe_fx`, `snap_patch`, `audio_contact_sheet`, `search_atlas`, `refine_search`).

use crate::atlas::{
    apply_stiff_macros, build_audio_contact_sheet, canonical_probe_midi, extract_fingerprint,
    extract_stiff_macros, probe_fx_operator, refine_query_by_choice, search_atlas,
    AcousticFingerprint, AtlasSearchQuery, AuditionCandidate, SoundAtlasEntry,
};
use crate::foley::{encode_wav_stereo_48k, FoleyListener};
use crate::midi::MidiClip;
use crate::plugin::{
    instantiate_builtin, render_midi_clip, scan_plugin_ecosystem, KerfPatch, PluginInstance,
    PluginKind,
};
use crate::sfx::{decode_wav_pcm16_stereo, synthesize_sfx, SfxEvent};
use crate::{CHANNELS, RATE};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

/// One audio effect stage applied after instrument rendering.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FxStageSpec {
    pub plugin_id: String,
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
        patch_path: Option<String>,
        #[serde(default)]
        params: Option<Vec<f32>>,
    },
    /// Snapshot a plugin state + acoustic fingerprint (+ optional Stiff Macros / FX Card) into
    /// a portable `.kerfpatch` file.
    SnapPatch {
        plugin_id: String,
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
    /// Cutting-plane triplet preference refinement after listening to an Audio Contact Sheet.
    RefineSearch {
        #[serde(default)]
        current_target: Option<AcousticFingerprint>,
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
            patch_path,
            clip,
            params,
            macro_deltas,
            fx_chain,
            tail_sec,
            out,
        } => {
            let mut inst = load_plugin_instance(
                plugin_id,
                patch_path.as_deref(),
                params.as_deref(),
                base_dir,
            )?;
            if !macro_deltas.is_empty() {
                let basis = extract_stiff_macros(inst.as_mut(), macro_deltas.len(), 0.08);
                apply_stiff_macros(inst.as_mut(), &basis, macro_deltas);
            }
            let mut pcm = render_midi_clip(inst.as_mut(), clip, *tail_sec);
            for stage in fx_chain {
                let mut fx = load_plugin_instance(
                    &stage.plugin_id,
                    stage.patch_path.as_deref(),
                    stage.params.as_deref(),
                    base_dir,
                )?;
                fx.reset();
                fx.process(&[], &mut pcm);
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
            patch_path,
            params,
            max_macros,
            step_eps,
        } => {
            let mut inst = load_plugin_instance(
                plugin_id,
                patch_path.as_deref(),
                params.as_deref(),
                base_dir,
            )?;
            let basis = extract_stiff_macros(inst.as_mut(), *max_macros, *step_eps);
            serde_json::to_value(basis).map_err(|e| format!("serializing stiff macros: {e}"))
        }
        AudioStudioRequest::ProbeFx {
            plugin_id,
            patch_path,
            params,
        } => {
            let mut inst = load_plugin_instance(
                plugin_id,
                patch_path.as_deref(),
                params.as_deref(),
                base_dir,
            )?;
            let card = probe_fx_operator(inst.as_mut());
            serde_json::to_value(card).map_err(|e| format!("serializing fx card: {e}"))
        }
        AudioStudioRequest::SnapPatch {
            plugin_id,
            patch_id,
            name,
            tags,
            params,
            extract_macros,
            out,
        } => {
            let mut inst = load_plugin_instance(plugin_id, None, params.as_deref(), base_dir)?;
            let mut patch = KerfPatch::snap(inst.as_ref(), patch_id, name, tags.clone());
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

            let mut rendered: Vec<(String, String, Vec<f32>)> =
                Vec::with_capacity(candidates.len().min(8));
            for cand in candidates.iter().take(8) {
                let pcm = if let Some(wav) = &cand.wav_path {
                    read_wav(&resolve_path(base_dir, wav))?
                } else if let Some(pid) = &cand.plugin_id {
                    let mut inst = load_plugin_instance(
                        pid,
                        cand.patch_path.as_deref(),
                        cand.params.as_deref(),
                        base_dir,
                    )?;
                    render_midi_clip(inst.as_mut(), &probe_clip, 0.25)
                } else if let Some(ppath) = &cand.patch_path {
                    let patch = read_kerfpatch(&resolve_path(base_dir, ppath))?;
                    let mut inst = load_plugin_instance(
                        &patch.plugin_id,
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
                rendered.push((cand.id.clone(), cand.name.clone(), pcm));
            }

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
            entries,
            winner_id,
            rejected_ids,
            alpha,
            beta,
            query,
        } => {
            let refined = refine_query_by_choice(
                current_target.as_ref(),
                entries,
                winner_id,
                rejected_ids,
                *alpha,
                *beta,
            )
            .ok_or_else(|| format!("winner_id `{winner_id}` not found in entries"))?;
            let mut next_q = query.clone();
            next_q.target_fingerprint = Some(refined.clone());
            let hits = search_atlas(entries, &next_q);
            Ok(json!({
                "op": "refine_search",
                "refined_target": refined,
                "hits": hits,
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
    let (_sr, pcm) = decode_wav_pcm16_stereo(&bytes)?;
    Ok(pcm)
}

fn read_kerfpatch(path: &Path) -> Result<KerfPatch, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("reading .kerfpatch {}: {e}", path.display()))?;
    serde_json::from_str(&raw).map_err(|e| format!("parsing .kerfpatch {}: {e}", path.display()))
}

fn load_plugin_instance(
    plugin_id: &str,
    patch_path: Option<&str>,
    params: Option<&[f32]>,
    base_dir: &Path,
) -> Result<Box<dyn PluginInstance>, String> {
    let mut inst = instantiate_builtin(plugin_id).ok_or_else(|| {
        format!(
            "plugin `{plugin_id}` is not a built-in DSP module; external CLAP/VST3 binaries run via the out-of-process plugin worker"
        )
    })?;
    if let Some(ppath) = patch_path {
        let patch = read_kerfpatch(&resolve_path(base_dir, ppath))?;
        patch.restore_into(inst.as_mut())?;
    }
    if let Some(p) = params {
        inst.set_all_params(p);
    }
    Ok(inst)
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
            cc: Vec::new(),
        };
        let midi_res = run_studio_request(
            &AudioStudioRequest::RenderMidi {
                plugin_id: "builtin.analog_poly".to_owned(),
                patch_path: Some("vault/warm_pad.kerfpatch".to_owned()),
                clip: clip.clone(),
                params: None,
                macro_deltas: Vec::new(),
                fx_chain: vec![FxStageSpec {
                    plugin_id: "builtin.tape_channel".to_owned(),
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
                        patch_path: None,
                        wav_path: None,
                        params: None,
                    },
                    ContactSheetCandidateSpec {
                        id: "sub".to_owned(),
                        name: "Vintage Sub".to_owned(),
                        plugin_id: Some("builtin.vintage_sub".to_owned()),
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
}
