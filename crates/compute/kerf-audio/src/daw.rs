//! Multi-track DAW arrangement, aux sends, bus FX, sample-accurate Plugin Delay Compensation
//! (PDC), stem export, and live mix ERB/loudness diagnostics.
//!
//! Absorbs minimal-friction DAW production directly into `kerf-audio` by unifying:
//! - MIDI + External/Built-in Instrument tracks ([`DawTrackSource::Instrument`])
//! - Sample/loop/stem WAV tracks ([`DawTrackSource::AudioClip`])
//! - Always-on procedural physics/transition SFX tracks ([`DawTrackSource::Sfx`])
//!
//! Every mixdown automatically returns the master's 24-band ERB occupancy vector so an agent can
//! query [`crate::atlas::search_atlas`] in the psychoacoustic orthogonal complement of the live
//! arrangement without spectral masking.

use crate::atlas::{extract_fingerprint, AcousticFingerprint};
use crate::foley::{encode_wav_stereo_48k, FoleyListener};
use crate::midi::{sort_scheduled_events, MidiClip, ScheduledMidiEvent, TempoMap};
use crate::plugin::{
    instantiate_builtin, process_fx_chunked, render_scheduled_events, KerfPatch, PluginInstance,
    DEFAULT_PLUGIN_BLOCK_FRAMES,
};
use crate::plugin_bridge::{resolve_plugin_host_cmd, PluginWorkerPool};
use crate::sfx::{decode_wav_pcm16_stereo, synthesize_sfx, SfxEvent};
use crate::studio::FxStageSpec;
use crate::{CHANNELS, RATE};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};

/// One MIDI clip placed at `start_beat` on an instrument track.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlacedMidiClip {
    #[serde(default)]
    pub start_beat: f64,
    pub clip: MidiClip,
}

/// Auxiliary send from a track into a named [`DawBus`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BusSend {
    pub bus_id: String,
    /// Send level in dB (e.g. `-12.0` for 25% reverb send).
    #[serde(default = "default_send_db")]
    pub level_db: f64,
    #[serde(default)]
    pub pre_fader: bool,
}

fn default_send_db() -> f64 {
    -12.0
}

/// What generates audio on a [`DawTrack`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DawTrackSource {
    /// MIDI-driven virtual instrument (built-in, `.kerfpatch`, or out-of-process CLAP/VST3).
    Instrument {
        plugin_id: String,
        #[serde(default)]
        patch_path: Option<String>,
        #[serde(default)]
        params: Option<Vec<f32>>,
        #[serde(default)]
        macro_deltas: Vec<f32>,
        #[serde(default)]
        clips: Vec<PlacedMidiClip>,
        #[serde(default)]
        host_cmd: Option<Vec<String>>,
    },
    /// Pre-recorded audio sample, drum loop, or vocal stem placed at `start_beat`.
    AudioClip {
        wav_path: String,
        #[serde(default)]
        start_beat: f64,
        #[serde(default)]
        gain_db: f64,
    },
    /// Always-on procedural SFX / musical transitions (fire, wind, risers, impacts, whooshes).
    Sfx { events: Vec<SfxEvent> },
}

/// One mixer track inside a [`DawProject`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DawTrack {
    pub id: String,
    #[serde(default)]
    pub name: String,
    pub source: DawTrackSource,
    #[serde(default)]
    pub gain_db: f64,
    /// Stereo pan in `[-1.0, 1.0]` (equal-power law).
    #[serde(default)]
    pub pan: f64,
    #[serde(default)]
    pub mute: bool,
    #[serde(default)]
    pub solo: bool,
    #[serde(default)]
    pub fx_chain: Vec<FxStageSpec>,
    /// Optional target bus id (`None` feeds the master bus directly).
    #[serde(default)]
    pub bus: Option<String>,
    /// Optional auxiliary sends (e.g. parallel reverb/delay/tape bus).
    #[serde(default)]
    pub sends: Vec<BusSend>,
}

/// Submix / aux return bus inside a [`DawProject`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DawBus {
    pub id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub gain_db: f64,
    #[serde(default)]
    pub pan: f64,
    #[serde(default)]
    pub fx_chain: Vec<FxStageSpec>,
}

/// Complete declarative multi-track DAW arrangement spec.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DawProject {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub tempo_map: TempoMap,
    /// Optional explicit arrangement length in beats (auto-inferred when `None`).
    #[serde(default)]
    pub duration_beats: Option<f64>,
    #[serde(default = "default_tail_sec")]
    pub tail_sec: f64,
    #[serde(default)]
    pub tracks: Vec<DawTrack>,
    #[serde(default)]
    pub buses: Vec<DawBus>,
    #[serde(default)]
    pub master_fx: Vec<FxStageSpec>,
    #[serde(default)]
    pub master_gain_db: f64,
}

fn default_tail_sec() -> f64 {
    0.75
}

/// Per-track level & spectral summary returned alongside a DAW mixdown.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackMixSummary {
    pub id: String,
    pub name: String,
    pub audible: bool,
    pub latency_samples: usize,
    pub rms_db: f64,
    pub peak_db: f64,
    pub brightness: f64,
    pub low_end: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stem_wav: Option<String>,
}

/// Rendered multi-track DAW mixdown result with stems & mix diagnostics.
#[derive(Clone, Debug)]
pub struct DawMixResult {
    pub master_pcm: Vec<f32>,
    pub duration_sec: f64,
    pub rms_db: f64,
    pub true_peak_db: f64,
    pub lufs_est: f64,
    pub max_pdc_latency_samples: usize,
    pub mix_fingerprint: AcousticFingerprint,
    pub tracks: Vec<TrackMixSummary>,
}

/// Render a full multi-track [`DawProject`] with buses, aux sends, sample-accurate PDC, optional
/// per-track stem export, and master mix diagnostics.
pub fn render_daw_project(
    project: &DawProject,
    base_dir: &Path,
    export_stems_dir: Option<&Path>,
) -> Result<DawMixResult, String> {
    let sr = f64::from(RATE);
    let any_solo = project.tracks.iter().any(|t| t.solo);

    // 1. Determine total timeline duration in frames.
    let mut end_sec = project
        .duration_beats
        .map_or(0.0, |b| project.tempo_map.beat_to_seconds(b));
    for track in &project.tracks {
        match &track.source {
            DawTrackSource::Instrument { clips, .. } => {
                for placed in clips {
                    let clip_end = project
                        .tempo_map
                        .beat_to_seconds(placed.start_beat + placed.clip.duration_beats());
                    end_sec = end_sec.max(clip_end);
                }
            }
            DawTrackSource::AudioClip {
                wav_path,
                start_beat,
                ..
            } => {
                let start_s = project.tempo_map.beat_to_seconds(*start_beat);
                if let Ok(pcm) = read_wav_file(&resolve_path(base_dir, wav_path)) {
                    end_sec = end_sec.max(start_s + (pcm.len() / CHANNELS) as f64 / sr);
                }
            }
            DawTrackSource::Sfx { events } => {
                for ev in events {
                    end_sec = end_sec.max(sfx_event_end_sec(ev));
                }
            }
        }
    }
    let total_sec = (end_sec + project.tail_sec.max(0.1)).max(0.1);
    let total_frames = (total_sec * sr).ceil() as usize;

    // 2. Render tracks in parallel via Rayon (dry -> chunked track FX -> PDC aligned).
    struct RenderedTrack {
        id: String,
        name: String,
        audible: bool,
        bus: Option<String>,
        sends: Vec<BusSend>,
        latency: usize,
        pre_fader: Vec<f32>,
        post_fader: Vec<f32>,
    }

    let rendered_tracks: Vec<RenderedTrack> = project
        .tracks
        .par_iter()
        .map(|track| -> Result<RenderedTrack, String> {
            let audible = !track.mute && (!any_solo || track.solo);
            if !audible {
                return Ok(RenderedTrack {
                    id: track.id.clone(),
                    name: track.name.clone(),
                    audible: false,
                    bus: track.bus.clone(),
                    sends: track.sends.clone(),
                    latency: 0,
                    pre_fader: vec![0.0; total_frames * CHANNELS],
                    post_fader: vec![0.0; total_frames * CHANNELS],
                });
            }

            let (mut pcm, mut latency) =
                render_track_source(&track.source, &project.tempo_map, total_frames, base_dir)?;

            // Run track insert FX chain in series with bounded block size, accumulating PDC.
            for fx_spec in &track.fx_chain {
                let mut fx = load_daw_plugin(
                    &fx_spec.plugin_id,
                    fx_spec.patch_path.as_deref(),
                    fx_spec.params.as_deref(),
                    None,
                    base_dir,
                )?;
                latency += fx.latency_samples();
                fx.reset();
                process_fx_chunked(fx.as_mut(), &mut pcm, DEFAULT_PLUGIN_BLOCK_FRAMES);
            }

            // Pull track back by its own latency so every track aligns to sample 0.
            if latency > 0 {
                shift_left_frames(&mut pcm, latency);
            }

            let pre_fader = if track.sends.iter().any(|s| s.pre_fader) {
                pcm.clone()
            } else {
                Vec::new()
            };
            apply_gain_pan(&mut pcm, track.gain_db, track.pan);

            Ok(RenderedTrack {
                id: track.id.clone(),
                name: track.name.clone(),
                audible: true,
                bus: track.bus.clone(),
                sends: track.sends.clone(),
                latency,
                pre_fader,
                post_fader: pcm,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;

    // 3. Accumulate tracks & aux sends into named buses + master sum.
    let mut bus_buffers: BTreeMap<String, Vec<f32>> = project
        .buses
        .iter()
        .map(|b| (b.id.clone(), vec![0.0f32; total_frames * CHANNELS]))
        .collect();
    let mut master = vec![0.0f32; total_frames * CHANNELS];
    let mut max_pdc = 0usize;
    let mut track_summaries = Vec::with_capacity(rendered_tracks.len());

    if let Some(stem_dir) = export_stems_dir {
        fs::create_dir_all(stem_dir)
            .map_err(|e| format!("creating stems dir {}: {e}", stem_dir.display()))?;
    }

    for tr in &rendered_tracks {
        max_pdc = max_pdc.max(tr.latency);
        let fp = extract_fingerprint(&tr.post_fader);
        let peak = tr.post_fader.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        let peak_db = if peak > 1e-6 {
            20.0 * f64::from(peak).log10()
        } else {
            -96.0
        };

        let stem_wav = if let Some(stem_dir) = export_stems_dir {
            let p = stem_dir.join(format!("{}.wav", sanitize_filename(&tr.id)));
            fs::write(&p, encode_wav_stereo_48k(&tr.post_fader))
                .map_err(|e| format!("writing stem {}: {e}", p.display()))?;
            Some(p.to_string_lossy().into_owned())
        } else {
            None
        };

        track_summaries.push(TrackMixSummary {
            id: tr.id.clone(),
            name: tr.name.clone(),
            audible: tr.audible,
            latency_samples: tr.latency,
            rms_db: fp.rms_db,
            peak_db,
            brightness: fp.brightness,
            low_end: fp.low_end,
            stem_wav,
        });

        if !tr.audible {
            continue;
        }

        // Primary routing (bus or direct to master).
        if let Some(bus_id) = &tr.bus {
            if let Some(buf) = bus_buffers.get_mut(bus_id) {
                add_scaled(buf, &tr.post_fader, 1.0);
            }
        } else {
            add_scaled(&mut master, &tr.post_fader, 1.0);
        }

        // Aux sends into buses.
        for send in &tr.sends {
            if let Some(buf) = bus_buffers.get_mut(&send.bus_id) {
                let g = db_to_amp(send.level_db) as f32;
                let src = if send.pre_fader {
                    &tr.pre_fader
                } else {
                    &tr.post_fader
                };
                add_scaled(buf, src, g);
            }
        }
    }

    // 4. Process each bus's FX chain (chunked + PDC alignment), apply bus fader/pan, sum into master.
    for bus in &project.buses {
        let Some(mut buf) = bus_buffers.remove(&bus.id) else {
            continue;
        };
        let mut bus_lat = 0usize;
        for fx_spec in &bus.fx_chain {
            let mut fx = load_daw_plugin(
                &fx_spec.plugin_id,
                fx_spec.patch_path.as_deref(),
                fx_spec.params.as_deref(),
                None,
                base_dir,
            )?;
            bus_lat += fx.latency_samples();
            fx.reset();
            process_fx_chunked(fx.as_mut(), &mut buf, DEFAULT_PLUGIN_BLOCK_FRAMES);
        }
        if bus_lat > 0 {
            shift_left_frames(&mut buf, bus_lat);
            max_pdc = max_pdc.max(bus_lat);
        }
        apply_gain_pan(&mut buf, bus.gain_db, bus.pan);
        add_scaled(&mut master, &buf, 1.0);
    }

    // 5. Master FX chain + master gain + soft safety ceiling.
    let mut master_lat = 0usize;
    for fx_spec in &project.master_fx {
        let mut fx = load_daw_plugin(
            &fx_spec.plugin_id,
            fx_spec.patch_path.as_deref(),
            fx_spec.params.as_deref(),
            None,
            base_dir,
        )?;
        master_lat += fx.latency_samples();
        fx.reset();
        process_fx_chunked(fx.as_mut(), &mut master, DEFAULT_PLUGIN_BLOCK_FRAMES);
    }
    if master_lat > 0 {
        shift_left_frames(&mut master, master_lat);
        max_pdc = max_pdc.max(master_lat);
    }
    apply_gain_pan(&mut master, project.master_gain_db, 0.0);
    for s in &mut master {
        *s = s.tanh();
    }

    let mix_fingerprint = extract_fingerprint(&master);
    let peak = master.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
    let true_peak_db = if peak > 1e-6 {
        20.0 * f64::from(peak).log10()
    } else {
        -96.0
    };
    let lufs_est = estimate_k_weighted_lufs(&master);

    Ok(DawMixResult {
        duration_sec: total_frames as f64 / sr,
        rms_db: mix_fingerprint.rms_db,
        true_peak_db,
        lufs_est,
        max_pdc_latency_samples: max_pdc,
        mix_fingerprint,
        tracks: track_summaries,
        master_pcm: master,
    })
}

fn render_track_source(
    source: &DawTrackSource,
    project_tempo: &TempoMap,
    total_frames: usize,
    base_dir: &Path,
) -> Result<(Vec<f32>, usize), String> {
    match source {
        DawTrackSource::Instrument {
            plugin_id,
            patch_path,
            params,
            macro_deltas,
            clips,
            host_cmd,
        } => {
            let cached_patch = patch_path
                .as_deref()
                .map(|p| read_patch(&resolve_path(base_dir, p)))
                .transpose()?;
            let mut inst = load_daw_plugin(
                plugin_id,
                patch_path.as_deref(),
                params.as_deref(),
                host_cmd.as_deref(),
                base_dir,
            )?;
            if !macro_deltas.is_empty() {
                if let Some(basis) = cached_patch.as_ref().and_then(|p| p.stiff_macros.as_ref())
                    && params.is_none()
                    && basis.total_params == inst.param_count()
                {
                    crate::atlas::apply_stiff_macros(inst.as_mut(), basis, macro_deltas);
                } else {
                    let basis =
                        crate::atlas::extract_stiff_macros(inst.as_mut(), macro_deltas.len(), 0.08);
                    crate::atlas::apply_stiff_macros(inst.as_mut(), &basis, macro_deltas);
                }
            }
            let latency = inst.latency_samples();

            // Merge all placed clips into ONE continuous track event timeline so release tails,
            // legato glide, pitch bend, and automation flow uninterrupted across clip boundaries!
            let mut timeline_events: Vec<ScheduledMidiEvent> = Vec::new();
            for placed in clips {
                let start_beat = placed.start_beat.max(0.0);
                let clip_events = if placed.clip.tempo_map.changes.is_empty()
                    || placed.clip.tempo_map == *project_tempo
                {
                    placed
                        .clip
                        .scheduled_events_with_tempo(project_tempo, start_beat)
                } else {
                    let start_sample = project_tempo.beat_to_sample(start_beat).max(0);
                    placed
                        .clip
                        .scheduled_events()
                        .into_iter()
                        .map(|mut ev| {
                            ev.sample = ev.sample.saturating_add(start_sample);
                            ev
                        })
                        .collect()
                };
                for ev in clip_events {
                    if ev.sample >= 0 && (ev.sample as usize) < total_frames {
                        timeline_events.push(ev);
                    }
                }
            }
            sort_scheduled_events(&mut timeline_events);
            let out = render_scheduled_events(
                inst.as_mut(),
                &timeline_events,
                total_frames,
                DEFAULT_PLUGIN_BLOCK_FRAMES,
            );
            Ok((out, latency))
        }
        DawTrackSource::AudioClip {
            wav_path,
            start_beat,
            gain_db,
        } => {
            let mut out = vec![0.0f32; total_frames * CHANNELS];
            let pcm = read_wav_file(&resolve_path(base_dir, wav_path))?;
            let start_frame = project_tempo.beat_to_sample(start_beat.max(0.0)).max(0) as usize;
            let g = db_to_amp(*gain_db) as f32;
            let n = (pcm.len() / CHANNELS).min(total_frames.saturating_sub(start_frame));
            for f in 0..n {
                let dst = (start_frame + f) * CHANNELS;
                let src = f * CHANNELS;
                out[dst] += pcm[src] * g;
                out[dst + 1] += pcm[src + 1] * g;
            }
            Ok((out, 0))
        }
        DawTrackSource::Sfx { events } => {
            let dur = total_frames as f64 / f64::from(RATE);
            let mut sfx_pcm = synthesize_sfx(events, dur, FoleyListener::default());
            sfx_pcm.resize(total_frames * CHANNELS, 0.0);
            Ok((sfx_pcm, 0))
        }
    }
}

pub fn load_daw_plugin(
    plugin_id: &str,
    patch_path: Option<&str>,
    params: Option<&[f32]>,
    host_cmd: Option<&[String]>,
    base_dir: &Path,
) -> Result<Box<dyn PluginInstance>, String> {
    let loaded_patch = patch_path
        .map(|p| read_patch(&resolve_path(base_dir, p)))
        .transpose()?;
    let mut inst: Box<dyn PluginInstance> = if let Some(builtin) = instantiate_builtin(plugin_id) {
        builtin
    } else if let Some(cmd) = resolve_plugin_host_cmd(host_cmd) {
        let plugin_path = loaded_patch.as_ref().and_then(|p| p.plugin_path.clone());
        Box::new(PluginWorkerPool::global().checkout(cmd, plugin_id, plugin_path)?)
    } else {
        return Err(format!(
            "plugin `{plugin_id}` is not built-in and no out-of-process host (`host_cmd` or `KERF_PLUGIN_HOST`) is configured"
        ));
    };

    if let Some(patch) = loaded_patch {
        patch.restore_into(inst.as_mut())?;
    }
    if let Some(p) = params {
        inst.set_all_params(p);
    }
    Ok(inst)
}

fn sfx_event_end_sec(ev: &SfxEvent) -> f64 {
    match *ev {
        SfxEvent::Fire {
            time, duration_sec, ..
        }
        | SfxEvent::Wind {
            time, duration_sec, ..
        }
        | SfxEvent::Riser {
            time, duration_sec, ..
        }
        | SfxEvent::Downlifter {
            time, duration_sec, ..
        }
        | SfxEvent::Whoosh {
            time, duration_sec, ..
        } => time.seconds() + duration_sec.max(0.0),
        SfxEvent::Impact {
            time, decay_sec, ..
        } => time.seconds() + decay_sec.max(0.0),
    }
}

fn db_to_amp(db: f64) -> f64 {
    if !db.is_finite() || db <= -120.0 {
        0.0
    } else {
        10.0f64.powf(db / 20.0)
    }
}

fn apply_gain_pan(pcm: &mut [f32], gain_db: f64, pan: f64) {
    let g = db_to_amp(gain_db);
    let angle = 0.25 * PI * (pan.clamp(-1.0, 1.0) + 1.0);
    // Unity power at center (pan == 0 -> sqrt(2) * cos(pi/4) == 1.0).
    let gl = (g * angle.cos() * std::f64::consts::SQRT_2) as f32;
    let gr = (g * angle.sin() * std::f64::consts::SQRT_2) as f32;
    for pair in pcm.as_chunks_mut::<2>().0 {
        pair[0] *= gl;
        pair[1] *= gr;
    }
}

fn add_scaled(dst: &mut [f32], src: &[f32], scale: f32) {
    if scale == 0.0 {
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s * scale;
    }
}

fn shift_left_frames(pcm: &mut [f32], latency_frames: usize) {
    let shift = latency_frames * CHANNELS;
    if shift == 0 {
        return;
    }
    if shift >= pcm.len() {
        pcm.fill(0.0);
        return;
    }
    pcm.copy_within(shift.., 0);
    let len = pcm.len();
    pcm[len - shift..].fill(0.0);
}

/// Compact ITU-R BS.1770-inspired K-weighted integrated loudness estimate (LUFS).
fn estimate_k_weighted_lufs(pcm: &[f32]) -> f64 {
    let frames = pcm.len() / CHANNELS;
    if frames == 0 {
        return -70.0;
    }
    // Simple 1st-order high-pass (~80 Hz) pre-filter approximating RLB weighting.
    let alpha = 0.989f64;
    let (mut xl_prev, mut yl_prev) = (0.0, 0.0);
    let (mut xr_prev, mut yr_prev) = (0.0, 0.0);
    let mut mean_sq = 0.0;
    for pair in pcm.as_chunks::<2>().0 {
        let xl = f64::from(pair[0]);
        let xr = f64::from(pair[1]);
        let yl = alpha * (yl_prev + xl - xl_prev);
        let yr = alpha * (yr_prev + xr - xr_prev);
        xl_prev = xl;
        yl_prev = yl;
        xr_prev = xr;
        yr_prev = yr;
        mean_sq += yl * yl + yr * yr;
    }
    let z = mean_sq / (frames as f64);
    if z > 1e-12 {
        (-0.691 + 10.0 * z.log10()).clamp(-70.0, 0.0)
    } else {
        -70.0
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

fn read_wav_file(path: &Path) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("reading WAV {}: {e}", path.display()))?;
    let (_sr, pcm) = decode_wav_pcm16_stereo(&bytes)?;
    Ok(pcm)
}

fn read_patch(path: &Path) -> Result<KerfPatch, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("reading .kerfpatch {}: {e}", path.display()))?;
    serde_json::from_str(&raw).map_err(|e| format!("parsing .kerfpatch {}: {e}", path.display()))
}

fn sanitize_filename(id: &str) -> String {
    id.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::midi::MidiNote;
    use kerf_model::Time;

    #[test]
    fn multitrack_daw_mixes_instruments_sfx_aux_sends_and_exports_stems() {
        let dir = std::env::temp_dir().join(format!("kerf_daw_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create test dir");

        let tempo = TempoMap::constant(120.0);
        let piano_clip = MidiClip {
            name: "chords".to_owned(),
            tempo_map: tempo.clone(),
            notes: vec![
                MidiNote {
                    beat: 0.0,
                    duration_beats: 2.0,
                    pitch: 60,
                    velocity: 92,
                    channel: 0,
                },
                MidiNote {
                    beat: 0.0,
                    duration_beats: 2.0,
                    pitch: 64,
                    velocity: 88,
                    channel: 0,
                },
            ],
            ..MidiClip::default()
        };
        let bass_clip = MidiClip {
            name: "sub".to_owned(),
            tempo_map: tempo.clone(),
            notes: vec![MidiNote {
                beat: 0.0,
                duration_beats: 2.0,
                pitch: 36,
                velocity: 105,
                channel: 0,
            }],
            ..MidiClip::default()
        };

        let proj = DawProject {
            name: "night_drive".to_owned(),
            tempo_map: tempo,
            duration_beats: Some(2.0),
            tail_sec: 0.35,
            tracks: vec![
                DawTrack {
                    id: "piano".to_owned(),
                    name: "Felt Piano".to_owned(),
                    source: DawTrackSource::Instrument {
                        plugin_id: "builtin.felt_piano".to_owned(),
                        patch_path: None,
                        params: None,
                        macro_deltas: Vec::new(),
                        clips: vec![PlacedMidiClip {
                            start_beat: 0.0,
                            clip: piano_clip,
                        }],
                        host_cmd: None,
                    },
                    gain_db: -2.0,
                    pan: -0.25,
                    mute: false,
                    solo: false,
                    fx_chain: Vec::new(),
                    bus: None,
                    sends: vec![BusSend {
                        bus_id: "tape_room".to_owned(),
                        level_db: -6.0,
                        pre_fader: false,
                    }],
                },
                DawTrack {
                    id: "bass".to_owned(),
                    name: "Vintage Sub".to_owned(),
                    source: DawTrackSource::Instrument {
                        plugin_id: "builtin.vintage_sub".to_owned(),
                        patch_path: None,
                        params: None,
                        macro_deltas: Vec::new(),
                        clips: vec![PlacedMidiClip {
                            start_beat: 0.0,
                            clip: bass_clip,
                        }],
                        host_cmd: None,
                    },
                    gain_db: -3.0,
                    pan: 0.0,
                    mute: false,
                    solo: false,
                    fx_chain: Vec::new(),
                    bus: None,
                    sends: Vec::new(),
                },
                DawTrack {
                    id: "riser_sfx".to_owned(),
                    name: "Pre-Chorus Riser".to_owned(),
                    source: DawTrackSource::Sfx {
                        events: vec![SfxEvent::Riser {
                            time: Time::ZERO,
                            duration_sec: 1.0,
                            start_hz: 120.0,
                            end_hz: 2400.0,
                            curve: 2.0,
                            noise_mix: 0.5,
                            stereo_spread: 0.6,
                            gain: 0.6,
                        }],
                    },
                    gain_db: -4.0,
                    pan: 0.0,
                    mute: false,
                    solo: false,
                    fx_chain: Vec::new(),
                    bus: None,
                    sends: Vec::new(),
                },
            ],
            buses: vec![DawBus {
                id: "tape_room".to_owned(),
                name: "Analog Tape Room".to_owned(),
                gain_db: 0.0,
                pan: 0.0,
                fx_chain: vec![FxStageSpec {
                    plugin_id: "builtin.tape_channel".to_owned(),
                    patch_path: None,
                    params: Some(vec![0.4, 0.3, 0.55, 0.25, 0.45, 0.7]),
                }],
            }],
            master_fx: Vec::new(),
            master_gain_db: 0.0,
        };

        let stems_dir = dir.join("stems");
        let mix = render_daw_project(&proj, &dir, Some(&stems_dir)).expect("mixdown succeeds");
        assert_eq!(mix.tracks.len(), 3);
        assert!(mix.rms_db > -40.0, "master mix must have audible energy");
        assert!(mix.lufs_est > -45.0 && mix.lufs_est < 0.0);
        assert_eq!(mix.mix_fingerprint.erb_spectrum.len(), 24);
        assert!(stems_dir.join("piano.wav").is_file());
        assert!(stems_dir.join("bass.wav").is_file());
        assert!(stems_dir.join("riser_sfx.wav").is_file());

        // Soloing only bass must silence piano & riser_sfx tracks.
        let mut solo_proj = proj;
        solo_proj.tracks[1].solo = true;
        let solo_mix = render_daw_project(&solo_proj, &dir, None).expect("solo mixdown succeeds");
        assert!(!solo_mix.tracks[0].audible);
        assert!(solo_mix.tracks[1].audible);
        assert!(!solo_mix.tracks[2].audible);

        let _ = fs::remove_dir_all(&dir);
    }
}
