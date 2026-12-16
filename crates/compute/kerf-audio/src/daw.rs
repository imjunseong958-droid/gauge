//! Multi-track DAW arrangement compiler & renderer on top of Kerf's ONE unified audio engine
//! ([`kerf_model::Project`] + [`crate::Program`] + [`crate::Mixer`]).
//!
//! Compiles declarative musical arrangements ([`DawProject`]) directly into native
//! [`kerf_model::Project`] sequences using `tempo`, `bus`, `send`, `audio.midi`, `audio.sfx`,
//! `audio.plugin`, and media clips — then executes them through the exact same streaming DAG
//! [`crate::Mixer`] (with Leiserson–Saxe longest-path PDC retiming) used by playback, video
//! renders, and audio-reactive visuals.
//!
//! Every mixdown automatically returns the master's 24-band ERB occupancy vector so an agent can
//! query [`crate::atlas::search_atlas`] in the psychoacoustic orthogonal complement of the live
//! arrangement without spectral masking.

use crate::atlas::{extract_fingerprint, AcousticFingerprint};
use crate::foley::encode_wav_stereo_48k;
use crate::midi::{MidiClip, TempoMap};
use crate::plugin::{
    instantiate_builtin, KerfPatch, PluginDescriptor, PluginInstance, PluginMidiEvent,
    PluginParamInfo, DEFAULT_PLUGIN_BLOCK_FRAMES,
};
use crate::plugin_bridge::{resolve_plugin_host_cmd, PluginWorkerPool};
use crate::sfx::{read_wav_pcm16_stereo_48k, SfxEvent};
use crate::source::{Decoded, Library, Reader};
use crate::studio::FxStageSpec;
use crate::{KWeighting, Mixer, Program, CHANNELS, RATE};
use kerf_model::{
    AudioInfo, AudioSend, Bus, Catalog, Clip, ColorSpace, Content, Effect, Id, Media, Param,
    Params, Project, Rate, Sequence, Speed, TempoPoint, TempoSpec, Time, Track, TrackKind, Value,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::UNIX_EPOCH;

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

struct CompiledDaw {
    project: Project,
    total_sec: f64,
    track_ids: Vec<Id>,
    wav_cache: HashMap<String, Arc<Vec<f32>>>,
}

struct WavMapLibrary {
    buffers: HashMap<String, Arc<Vec<f32>>>,
}

impl Library for WavMapLibrary {
    fn open(&self, path: &str) -> Option<Box<dyn Reader>> {
        self.buffers
            .get(path)
            .map(|buf| Box::new(Decoded(buf.clone())) as Box<dyn Reader>)
    }
}

/// Compile a declarative [`DawProject`] directly into Kerf's ONE unified [`Project`] model,
/// returning `(project, total_duration_sec)`.
///
/// The resulting [`Project`] uses native `tempo`, `bus`, `send`, `audio.midi`, `audio.sfx`,
/// `audio.plugin`, and audio `Media` clips, so it can be serialized to `.kerf`, edited with
/// Kerf scripts, synced with 3D/physics sequences, or streamed through [`Program`] + [`Mixer`].
pub fn daw_project_to_kerf_project(
    project: &DawProject,
    base_dir: &Path,
) -> Result<(Project, f64), String> {
    let compiled = compile_daw_project(project, base_dir)?;
    Ok((compiled.project, compiled.total_sec))
}

fn compile_daw_project(project: &DawProject, base_dir: &Path) -> Result<CompiledDaw, String> {
    let sr = f64::from(RATE);
    let tempo_pts = project.tempo_map.normalized();
    let tempo_spec = TempoSpec {
        points: tempo_pts
            .iter()
            .map(|c| TempoPoint {
                beat: c.beat,
                bpm: c.bpm,
            })
            .collect(),
    };

    // 1. Pre-load AudioClip WAV buffers and determine total timeline duration.
    let mut wav_cache: HashMap<String, Arc<Vec<f32>>> = HashMap::new();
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
                if !wav_cache.contains_key(wav_path)
                    && let Ok(pcm) = read_wav_pcm16_stereo_48k(&resolve_path(base_dir, wav_path))
                {
                    wav_cache.insert(wav_path.clone(), Arc::new(pcm));
                }
                if let Some(pcm) = wav_cache.get(wav_path) {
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
    let tail_sec = project.tail_sec.max(0.1);
    let total_sec = (end_sec + tail_sec).max(0.1);
    let total_dur = time_from_sec(total_sec);

    let mut used_ids: HashSet<String> = HashSet::new();
    let seq_id = sanitize_id(
        if project.name.is_empty() {
            "main"
        } else {
            &project.name
        },
        "seq",
        &mut used_ids,
    );

    // 2. Build Bus DAG (optional __master bus when master FX or non-zero master gain exist).
    let needs_master = !project.master_fx.is_empty() || project.master_gain_db != 0.0;
    let master_bus_id = needs_master.then(|| sanitize_id("__master", "bus", &mut used_ids));

    let mut bus_id_map: HashMap<String, Id> = HashMap::new();
    let mut buses: Vec<Bus> = Vec::with_capacity(project.buses.len() + usize::from(needs_master));
    for db in &project.buses {
        let id = sanitize_id(&db.id, "bus", &mut used_ids);
        bus_id_map.insert(db.id.clone(), id.clone());
        let mut bus = Bus::new(id);
        if !db.name.is_empty() {
            bus.name = Some(db.name.clone());
        }
        bus.to = master_bus_id.clone();
        set_gain_pan(&mut bus.params, db.gain_db, db.pan);
        bus.effects = db.fx_chain.iter().map(fx_stage_to_effect).collect();
        buses.push(bus);
    }
    if let Some(mid) = &master_bus_id {
        let mut master = Bus::new(mid.clone());
        master.name = Some("Master".to_owned());
        set_gain_pan(&mut master.params, project.master_gain_db, 0.0);
        master.effects = project.master_fx.iter().map(fx_stage_to_effect).collect();
        buses.push(master);
    }

    // 3. Build Media + Audio Tracks.
    let mut media: Vec<Media> = Vec::new();
    let mut media_ids: HashMap<String, Id> = HashMap::new();
    let mut tracks: Vec<Track> = Vec::with_capacity(project.tracks.len());
    let mut track_ids: Vec<Id> = Vec::with_capacity(project.tracks.len());

    for tr in &project.tracks {
        let tid = sanitize_id(&tr.id, "track", &mut used_ids);
        track_ids.push(tid.clone());
        let mut track = Track::new(tid, TrackKind::Audio);
        if !tr.name.is_empty() {
            track.name = Some(tr.name.clone());
        }
        track.muted = tr.mute;
        track.solo = tr.solo;
        track.role = Some(match &tr.source {
            DawTrackSource::Sfx { .. } => "effects".to_owned(),
            _ => "music".to_owned(),
        });
        track.bus = tr
            .bus
            .as_ref()
            .and_then(|b| bus_id_map.get(b).cloned())
            .or_else(|| master_bus_id.clone());
        for send in &tr.sends {
            if let Some(target_bus) = bus_id_map.get(&send.bus_id) {
                track.sends.push(AudioSend {
                    to: target_bus.clone(),
                    level: Param::Static(Value::Number(send.level_db.clamp(-96.0, 24.0))),
                    pre_fader: send.pre_fader,
                });
            }
        }
        set_gain_pan(&mut track.params, tr.gain_db, tr.pan);
        track.effects = tr.fx_chain.iter().map(fx_stage_to_effect).collect();

        let clip_id = sanitize_id(&format!("{}_clip", tr.id), "clip", &mut used_ids);
        match &tr.source {
            DawTrackSource::Instrument {
                plugin_id,
                patch_path,
                params,
                macro_deltas,
                clips,
                host_cmd,
            } => {
                let merged = merge_placed_midi_clips(clips, &project.tempo_map, &tempo_spec);
                let notes_json = serde_json::to_string(&merged)
                    .map_err(|e| format!("serializing MIDI track `{}`: {e}", tr.id))?;
                let mut gen_params = Params::new();
                gen_params.insert(
                    "plugin".to_owned(),
                    Param::Static(Value::Text(plugin_id.clone())),
                );
                if let Some(pp) = patch_path {
                    gen_params.insert("patch".to_owned(), Param::Static(Value::Text(pp.clone())));
                }
                gen_params.insert("notes".to_owned(), Param::Static(Value::Text(notes_json)));
                if let Some(vals) = params
                    && !vals.is_empty()
                {
                    gen_params.insert(
                        "params".to_owned(),
                        Param::Static(Value::Text(join_csv_f32(vals))),
                    );
                }
                if !macro_deltas.is_empty() {
                    gen_params.insert(
                        "macros".to_owned(),
                        Param::Static(Value::Text(join_csv_f32(macro_deltas))),
                    );
                }
                if let Some(cmd) = host_cmd
                    && !cmd.is_empty()
                {
                    let cmd_json = serde_json::to_string(cmd)
                        .map_err(|e| format!("serializing host_cmd: {e}"))?;
                    gen_params.insert("host".to_owned(), Param::Static(Value::Text(cmd_json)));
                }
                gen_params.insert(
                    "tail_s".to_owned(),
                    Param::Static(Value::Number(tail_sec.min(60.0))),
                );
                let clip = Clip::new(
                    clip_id,
                    Content::Generator {
                        fx: Id::new("audio.midi").expect("valid generator id"),
                        version: 1,
                        params: gen_params,
                    },
                    Time::ZERO,
                    total_dur,
                );
                track.clips.push(clip);
            }
            DawTrackSource::AudioClip {
                wav_path,
                start_beat,
                gain_db,
            } => {
                let pcm = if let Some(cached) = wav_cache.get(wav_path) {
                    cached.clone()
                } else {
                    let loaded = Arc::new(read_wav_pcm16_stereo_48k(&resolve_path(
                        base_dir, wav_path,
                    ))?);
                    wav_cache.insert(wav_path.clone(), loaded.clone());
                    loaded
                };
                let wav_dur_sec = ((pcm.len() / CHANNELS) as f64 / sr).max(1.0 / sr);
                let wav_dur = time_from_sec(wav_dur_sec);
                let media_id = if let Some(existing) = media_ids.get(wav_path) {
                    existing.clone()
                } else {
                    let mid = sanitize_id(&format!("wav_{}", tr.id), "media", &mut used_ids);
                    media.push(Media {
                        id: mid.clone(),
                        path: wav_path.clone(),
                        rate: Rate::FPS_24,
                        drop_frame: false,
                        start: Time::ZERO,
                        duration: wav_dur,
                        video: None,
                        audio: Some(AudioInfo {
                            channels: CHANNELS as u16,
                            sample_rate: RATE,
                        }),
                        reel: None,
                        recipe: None,
                        steps: Vec::new(),
                        sync: None,
                    });
                    media_ids.insert(wav_path.clone(), mid.clone());
                    mid
                };
                let start_s = project.tempo_map.beat_to_seconds(start_beat.max(0.0));
                let mut clip = Clip::new(
                    clip_id,
                    Content::Media {
                        media: media_id,
                        source_in: Time::ZERO,
                        speed: Speed::normal().clone(),
                    },
                    time_from_sec(start_s),
                    wav_dur,
                );
                if *gain_db != 0.0 {
                    clip.props.insert(
                        "gain".to_owned(),
                        Param::Static(Value::Number(gain_db.clamp(-96.0, 24.0))),
                    );
                }
                track.clips.push(clip);
            }
            DawTrackSource::Sfx { events } => {
                let ev_json = serde_json::to_string(events)
                    .map_err(|e| format!("serializing SFX track `{}`: {e}", tr.id))?;
                let mut gen_params = Params::new();
                gen_params.insert(
                    "kind".to_owned(),
                    Param::Static(Value::Enum("custom".to_owned())),
                );
                gen_params.insert("events".to_owned(), Param::Static(Value::Text(ev_json)));
                let clip = Clip::new(
                    clip_id,
                    Content::Generator {
                        fx: Id::new("audio.sfx").expect("valid generator id"),
                        version: 1,
                        params: gen_params,
                    },
                    Time::ZERO,
                    total_dur,
                );
                track.clips.push(clip);
            }
        }
        tracks.push(track);
    }

    let sequence = Sequence {
        id: seq_id,
        name: if project.name.is_empty() {
            "Arrangement".to_owned()
        } else {
            project.name.clone()
        },
        rate: Rate::FPS_24,
        drop_frame: false,
        width: 1920,
        height: 1080,
        sample_rate: RATE,
        color: ColorSpace::Rec709,
        start: Time::ZERO,
        metres: None,
        buses,
        tracks,
        markers: Vec::new(),
        world: None,
        warp: None,
        tempo: Some(tempo_spec),
    };

    let kerf_project = Project {
        name: if project.name.is_empty() {
            "Arrangement".to_owned()
        } else {
            project.name.clone()
        },
        media,
        sequences: vec![sequence],
        retired: Default::default(),
    };

    Ok(CompiledDaw {
        project: kerf_project,
        total_sec,
        track_ids,
        wav_cache,
    })
}

/// Render a full multi-track [`DawProject`] through Kerf's ONE unified streaming [`Program`] +
/// [`Mixer`] DAG with exact longest-path PDC, optional per-track stem export, and master mix
/// diagnostics.
pub fn render_daw_project(
    project: &DawProject,
    base_dir: &Path,
    export_stems_dir: Option<&Path>,
) -> Result<DawMixResult, String> {
    let compiled = compile_daw_project(project, base_dir)?;
    let sr = f64::from(RATE);
    let total_frames = (compiled.total_sec * sr).ceil() as usize;
    let library: Arc<dyn Library> = Arc::new(WavMapLibrary {
        buffers: compiled.wav_cache,
    });
    let catalog = Catalog::builtin();
    let program = Program::new_in_dir(&compiled.project, catalog, None, Some(base_dir))
        .map_err(|e| format!("planning unified audio program: {e}"))?;

    if let Some(stem_dir) = export_stems_dir {
        fs::create_dir_all(stem_dir)
            .map_err(|e| format!("creating stems dir {}: {e}", stem_dir.display()))?;
    }

    // Stream master mixdown block-by-block through the unified topological DAG Mixer.
    let mut master_mixer = Mixer::new(&program, library.clone(), 0);
    let mut max_pdc = master_mixer.pdc_latency_samples();
    let mut master = pull_chunked(&mut master_mixer, total_frames);
    drop(master_mixer);
    for s in &mut master {
        *s = s.tanh();
    }

    // Render per-track stems & acoustic summaries in parallel using `program.track(id)`.
    let track_summaries: Vec<TrackMixSummary> = project
        .tracks
        .par_iter()
        .zip(compiled.track_ids.par_iter())
        .map(|(tr, tid)| -> Result<TrackMixSummary, String> {
            let (audible, latency, pcm) = if let Some(track_prog) = program.track(tid.as_str()) {
                let mut tm = Mixer::new(&track_prog, library.clone(), 0);
                let lat = tm.pdc_latency_samples();
                let rendered = pull_chunked(&mut tm, total_frames);
                (true, lat, rendered)
            } else {
                (false, 0, vec![0.0f32; total_frames * CHANNELS])
            };

            let fp = extract_fingerprint(&pcm);
            let peak = pcm.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
            let peak_db = if peak > 1e-6 {
                20.0 * f64::from(peak).log10()
            } else {
                -96.0
            };
            let stem_wav = if let Some(stem_dir) = export_stems_dir {
                let p = stem_dir.join(format!("{}.wav", sanitize_filename(&tr.id)));
                fs::write(&p, encode_wav_stereo_48k(&pcm))
                    .map_err(|e| format!("writing stem {}: {e}", p.display()))?;
                Some(p.to_string_lossy().into_owned())
            } else {
                None
            };

            Ok(TrackMixSummary {
                id: tr.id.clone(),
                name: tr.name.clone(),
                audible,
                latency_samples: latency,
                rms_db: fp.rms_db,
                peak_db,
                brightness: fp.brightness,
                low_end: fp.low_end,
                stem_wav,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;

    for summary in &track_summaries {
        max_pdc = max_pdc.max(summary.latency_samples);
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

fn pull_chunked(mixer: &mut Mixer, total_frames: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; total_frames * CHANNELS];
    let chunk_samples = DEFAULT_PLUGIN_BLOCK_FRAMES * CHANNELS;
    for chunk in out.chunks_mut(chunk_samples) {
        mixer.pull(chunk);
    }
    out
}

fn merge_placed_midi_clips(
    clips: &[PlacedMidiClip],
    project_tempo: &TempoMap,
    tempo_spec: &TempoSpec,
) -> MidiClip {
    let mut merged = MidiClip {
        name: "track_midi".to_owned(),
        tempo_map: project_tempo.clone(),
        ..MidiClip::default()
    };
    for placed in clips {
        let start_beat = placed.start_beat.max(0.0);
        let same_tempo =
            placed.clip.tempo_map.changes.is_empty() || placed.clip.tempo_map == *project_tempo;
        let start_sec = project_tempo.beat_to_seconds(start_beat);
        let map_beat = |local_beat: f64| -> f64 {
            if same_tempo {
                start_beat + local_beat.max(0.0)
            } else {
                let s = start_sec + placed.clip.tempo_map.beat_to_seconds(local_beat.max(0.0));
                tempo_spec.seconds_to_beat(s)
            }
        };

        for n in &placed.clip.notes {
            let mut note = *n;
            let b0 = map_beat(n.beat);
            let b1 = map_beat(n.beat + n.duration_beats.max(0.0));
            note.beat = b0;
            note.duration_beats = (b1 - b0).max(0.0);
            merged.notes.push(note);
        }
        for c in &placed.clip.cc {
            let mut item = *c;
            item.beat = map_beat(c.beat);
            merged.cc.push(item);
        }
        for pb in &placed.clip.pitch_bends {
            let mut item = *pb;
            item.beat = map_beat(pb.beat);
            merged.pitch_bends.push(item);
        }
        for at in &placed.clip.aftertouch {
            let mut item = *at;
            item.beat = map_beat(at.beat);
            merged.aftertouch.push(item);
        }
        for pc in &placed.clip.program_changes {
            let mut item = *pc;
            let mapped = map_beat(pc.beat_thousandths as f64 / 1000.0);
            item.beat_thousandths = (mapped.max(0.0) * 1000.0).round() as u64;
            merged.program_changes.push(item);
        }
        for ne in &placed.clip.note_expressions {
            let mut item = *ne;
            item.beat = map_beat(ne.beat);
            merged.note_expressions.push(item);
        }
        for pa in &placed.clip.param_automation {
            let mut item = *pa;
            item.beat = map_beat(pa.beat);
            merged.param_automation.push(item);
        }
    }
    merged
}

fn fx_stage_to_effect(stage: &FxStageSpec) -> Effect {
    let mut params = Params::new();
    params.insert(
        "plugin".to_owned(),
        Param::Static(Value::Text(stage.plugin_id.clone())),
    );
    if let Some(patch) = &stage.patch_path {
        params.insert(
            "patch".to_owned(),
            Param::Static(Value::Text(patch.clone())),
        );
    }
    if let Some(vals) = &stage.params
        && !vals.is_empty()
    {
        params.insert(
            "params".to_owned(),
            Param::Static(Value::Text(join_csv_f32(vals))),
        );
    }
    Effect {
        fx: Id::new("audio.plugin").expect("valid effect id"),
        version: 1,
        enabled: true,
        params,
    }
}

fn set_gain_pan(params: &mut Params, gain_db: f64, pan: f64) {
    if gain_db != 0.0 {
        params.insert(
            "gain".to_owned(),
            Param::Static(Value::Number(gain_db.clamp(-96.0, 24.0))),
        );
    }
    if pan != 0.0 {
        params.insert(
            "pan".to_owned(),
            Param::Static(Value::Number(pan.clamp(-1.0, 1.0))),
        );
    }
}

fn join_csv_f32(vals: &[f32]) -> String {
    vals.iter()
        .map(|v| format!("{v:.6}"))
        .collect::<Vec<_>>()
        .join(",")
}

fn time_from_sec(secs: f64) -> Time {
    Time::from_seconds(secs.max(0.0)).unwrap_or(Time::ZERO)
}

fn sanitize_id(raw: &str, prefix: &str, used: &mut HashSet<String>) -> Id {
    let mut base: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if base.is_empty()
        || !base
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
    {
        base = format!("{prefix}_{base}");
    }
    if base.len() > 54 {
        base.truncate(54);
    }
    let mut candidate = base.clone();
    let mut suffix = 2usize;
    while used.contains(&candidate) {
        candidate = format!("{base}_{suffix}");
        suffix += 1;
    }
    used.insert(candidate.clone());
    Id::new(&candidate).expect("sanitized Id is always valid")
}

pub fn load_daw_plugin(
    plugin_id: &str,
    patch_path: Option<&str>,
    params: Option<&[f32]>,
    host_cmd: Option<&[String]>,
    base_dir: &Path,
) -> Result<Box<dyn PluginInstance>, String> {
    load_daw_plugin_with_path(plugin_id, None, patch_path, params, host_cmd, base_dir)
}

/// Like [`load_daw_plugin`], with an optional explicit `plugin_path` (e.g. a `.clap` bundle)
/// for snapping or auditioning external plugins before a `.kerfpatch` exists.
pub fn load_daw_plugin_with_path(
    plugin_id: &str,
    plugin_path: Option<&str>,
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
        let resolved_plugin_path = plugin_path
            .map(|p| resolve_path(base_dir, p).to_string_lossy().into_owned())
            .or_else(|| loaded_patch.as_ref().and_then(|p| p.plugin_path.clone()));
        Box::new(PluginWorkerPool::global().checkout(cmd, plugin_id, resolved_plugin_path)?)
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

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct PreparedPluginKey {
    plugin_id: String,
    plugin_path: Option<PathBuf>,
    patch_path: Option<PathBuf>,
    /// `(file_len, modified_unix_nanos)` so edits to a `.kerfpatch` invalidate pooled instances.
    patch_stamp: Option<(u64, u128)>,
    params_bits: Option<Vec<u32>>,
    macro_deltas_bits: Vec<u32>,
    host_cmd: Option<Vec<String>>,
}

struct PreparedEntry {
    instance: Box<dyn PluginInstance>,
    base_params: Vec<f32>,
}

struct PreparedPoolInner {
    max_per_key: usize,
    idle: Mutex<HashMap<PreparedPluginKey, Vec<PreparedEntry>>>,
    hits: AtomicU64,
    misses: AtomicU64,
}

/// Process-wide (or scoped) warm pool of pre-configured [`PluginInstance`] objects.
///
/// Unlike [`PluginWorkerPool`] (which only pools raw subprocesses), [`PreparedPluginPool`] caches
/// fully prepared instances *after* `.kerfpatch` chunk restoration, static parameter overrides,
/// and expensive Stiff Macro perturbation extraction (`extract_stiff_macros`). Each entry captures
/// its prepared parameter vector (`base_params`) and restores it alongside `reset()` upon return,
/// giving $O(1)$ warm checkout across playhead scrubs and re-renders while preserving bit-exact
/// determinism even after runtime MIDI `ParamAutomation`.
#[derive(Clone)]
pub struct PreparedPluginPool {
    inner: Arc<PreparedPoolInner>,
}

impl PreparedPluginPool {
    pub fn new(max_per_key: usize) -> Self {
        Self {
            inner: Arc::new(PreparedPoolInner {
                max_per_key: max_per_key.clamp(1, 16),
                idle: Mutex::new(HashMap::new()),
                hits: AtomicU64::new(0),
                misses: AtomicU64::new(0),
            }),
        }
    }

    /// Process-wide default warm prepared-plugin pool (up to 4 warm instances per configuration).
    pub fn global() -> &'static Self {
        static GLOBAL: OnceLock<PreparedPluginPool> = OnceLock::new();
        GLOBAL.get_or_init(|| Self::new(4))
    }

    /// Cumulative `(hits, misses)` served by this pool.
    pub fn stats(&self) -> (u64, u64) {
        (
            self.inner.hits.load(Ordering::Relaxed),
            self.inner.misses.load(Ordering::Relaxed),
        )
    }

    /// Number of warm prepared instances currently idle in this pool.
    pub fn idle_count(&self) -> usize {
        let guard = self
            .inner
            .idle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.values().map(Vec::len).sum()
    }

    /// Drop all idle pooled instances.
    pub fn clear(&self) {
        let mut guard = self
            .inner
            .idle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.clear();
    }

    /// Check out a warm prepared plugin matching `(plugin_id, patch_path, params, macro_deltas,
    /// host_cmd)` or build and prepare a new one on cache miss.
    pub fn checkout(
        &self,
        plugin_id: &str,
        patch_path: Option<&str>,
        params: Option<&[f32]>,
        macro_deltas: &[f32],
        host_cmd: Option<&[String]>,
        base_dir: &Path,
    ) -> Result<PreparedPluginInstance, String> {
        self.checkout_with_path(
            plugin_id,
            None,
            patch_path,
            params,
            macro_deltas,
            host_cmd,
            base_dir,
        )
    }

    /// Check out a warm prepared plugin with an optional explicit external `plugin_path`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors checkout + optional plugin_path"
    )]
    pub fn checkout_with_path(
        &self,
        plugin_id: &str,
        plugin_path: Option<&str>,
        patch_path: Option<&str>,
        params: Option<&[f32]>,
        macro_deltas: &[f32],
        host_cmd: Option<&[String]>,
        base_dir: &Path,
    ) -> Result<PreparedPluginInstance, String> {
        let resolved_plugin = plugin_path.map(|p| resolve_path(base_dir, p));
        let resolved_patch = patch_path.map(|p| resolve_path(base_dir, p));
        let patch_stamp = resolved_patch.as_deref().and_then(file_stamp);
        let effective_host = resolve_plugin_host_cmd(host_cmd);
        let key = PreparedPluginKey {
            plugin_id: plugin_id.to_owned(),
            plugin_path: resolved_plugin,
            patch_path: resolved_patch,
            patch_stamp,
            params_bits: params.map(|vals| vals.iter().map(|v| v.to_bits()).collect()),
            macro_deltas_bits: macro_deltas.iter().map(|v| v.to_bits()).collect(),
            host_cmd: effective_host,
        };

        let maybe_warm = {
            let mut guard = self
                .inner
                .idle
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.get_mut(&key).and_then(Vec::pop)
        };

        let entry = if let Some(mut warm) = maybe_warm {
            self.inner.hits.fetch_add(1, Ordering::Relaxed);
            warm.instance.set_all_params(&warm.base_params);
            warm.instance.reset();
            warm
        } else {
            self.inner.misses.fetch_add(1, Ordering::Relaxed);
            let mut inst = load_daw_plugin_with_path(
                plugin_id,
                plugin_path,
                patch_path,
                params,
                host_cmd,
                base_dir,
            )?;
            if !macro_deltas.is_empty() {
                let basis =
                    crate::atlas::extract_stiff_macros(inst.as_mut(), macro_deltas.len(), 0.08);
                crate::atlas::apply_stiff_macros(inst.as_mut(), &basis, macro_deltas);
            }
            let base_params = inst.all_params();
            inst.reset();
            PreparedEntry {
                instance: inst,
                base_params,
            }
        };

        Ok(PreparedPluginInstance {
            pool: Arc::clone(&self.inner),
            key,
            entry: Some(entry),
            dirty_chunk: false,
        })
    }
}

/// RAII handle wrapping a prepared [`PluginInstance`] checked out from [`PreparedPluginPool`].
///
/// Restores `base_params` and calls `reset()` before returning the instance to the pool on drop
/// (or evicts it if `set_state_chunk` mutated opaque binary plugin state).
pub struct PreparedPluginInstance {
    pool: Arc<PreparedPoolInner>,
    key: PreparedPluginKey,
    entry: Option<PreparedEntry>,
    dirty_chunk: bool,
}

impl Drop for PreparedPluginInstance {
    fn drop(&mut self) {
        if self.dirty_chunk {
            return;
        }
        if let Some(mut entry) = self.entry.take() {
            entry.instance.set_all_params(&entry.base_params);
            entry.instance.reset();
            let mut guard = self
                .pool
                .idle
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let slot = guard.entry(self.key.clone()).or_default();
            if slot.len() < self.pool.max_per_key {
                slot.push(entry);
            }
        }
    }
}

impl PluginInstance for PreparedPluginInstance {
    fn descriptor(&self) -> &PluginDescriptor {
        self.entry
            .as_ref()
            .expect("active prepared plugin")
            .instance
            .descriptor()
    }

    fn param_count(&self) -> usize {
        self.entry
            .as_ref()
            .expect("active prepared plugin")
            .instance
            .param_count()
    }

    fn param_info(&self, index: usize) -> Option<&PluginParamInfo> {
        self.entry
            .as_ref()
            .expect("active prepared plugin")
            .instance
            .param_info(index)
    }

    fn get_param(&self, index: usize) -> f32 {
        self.entry
            .as_ref()
            .expect("active prepared plugin")
            .instance
            .get_param(index)
    }

    fn set_param(&mut self, index: usize, value: f32) {
        self.entry
            .as_mut()
            .expect("active prepared plugin")
            .instance
            .set_param(index, value);
    }

    fn all_params(&self) -> Vec<f32> {
        self.entry
            .as_ref()
            .expect("active prepared plugin")
            .instance
            .all_params()
    }

    fn set_all_params(&mut self, values: &[f32]) {
        self.entry
            .as_mut()
            .expect("active prepared plugin")
            .instance
            .set_all_params(values);
    }

    fn latency_samples(&self) -> usize {
        self.entry
            .as_ref()
            .expect("active prepared plugin")
            .instance
            .latency_samples()
    }

    fn reset(&mut self) {
        self.entry
            .as_mut()
            .expect("active prepared plugin")
            .instance
            .reset();
    }

    fn get_state_chunk(&self) -> Vec<u8> {
        self.entry
            .as_ref()
            .expect("active prepared plugin")
            .instance
            .get_state_chunk()
    }

    fn refresh_state_chunk(&mut self) -> Result<Vec<u8>, String> {
        self.entry
            .as_mut()
            .expect("active prepared plugin")
            .instance
            .refresh_state_chunk()
    }

    fn set_state_chunk(&mut self, chunk: &[u8]) -> Result<(), String> {
        self.dirty_chunk = true;
        self.entry
            .as_mut()
            .expect("active prepared plugin")
            .instance
            .set_state_chunk(chunk)
    }

    fn process(&mut self, events: &[PluginMidiEvent], audio_inout: &mut [f32]) {
        self.entry
            .as_mut()
            .expect("active prepared plugin")
            .instance
            .process(events, audio_inout);
    }
}

fn file_stamp(path: &Path) -> Option<(u64, u128)> {
    let meta = fs::metadata(path).ok()?;
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    Some((meta.len(), mtime))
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

/// How loud a whole mix is, in LUFS, as ITU-R BS.1770-4 measures loudness: each channel through
/// the K-weighting filter playback's meter reads through ([`KWeighting`]), the channels' mean
/// squares summed, and `-0.691 + 10 log10` of the sum, held between -70 and 0.
///
/// Not gated. BS.1770's integrated loudness leaves out the 400 ms blocks under its absolute
/// and relative gates, and this leaves out nothing: a mix with silence or quiet stretches
/// reads lower here than an integrated-loudness meter reads it.
fn estimate_k_weighted_lufs(pcm: &[f32]) -> f64 {
    let frames = pcm.len() / CHANNELS;
    if frames == 0 {
        return -70.0;
    }
    let mut filters = [KWeighting::new(RATE); CHANNELS];
    let mut squares = 0.0;
    for frame in pcm.as_chunks::<CHANNELS>().0 {
        for (filter, sample) in filters.iter_mut().zip(frame) {
            let weighted = filter.process(f64::from(*sample));
            squares += weighted * weighted;
        }
    }
    let z = squares / (frames as f64);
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
                    plugin_path: None,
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

    #[test]
    fn prepared_plugin_pool_reuses_warm_stiff_macro_instances_and_restores_params_deterministically(
    ) {
        use crate::midi::ScheduledMidiKind;

        let dir = std::env::temp_dir().join(format!("kerf_pool_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create test dir");

        let pool = PreparedPluginPool::new(2);
        let base_params = [0.45f32, 0.35, 0.6, 0.25, 0.5, 0.7];
        let macro_deltas = [0.25f32, -0.15];

        let events = vec![
            PluginMidiEvent {
                sample_offset: 0,
                kind: ScheduledMidiKind::NoteOn {
                    channel: 0,
                    pitch: 60,
                    velocity: 100,
                },
            },
            PluginMidiEvent {
                sample_offset: 256,
                kind: ScheduledMidiKind::NoteOff {
                    channel: 0,
                    pitch: 60,
                },
            },
        ];

        // 1. Cold checkout (miss): runs Stiff Macro extraction + captures base_params.
        let (pcm_first, prepared_params) = {
            let mut inst = pool
                .checkout(
                    "builtin.felt_piano",
                    None,
                    Some(&base_params),
                    &macro_deltas,
                    None,
                    &dir,
                )
                .expect("cold checkout");
            assert_eq!(pool.stats(), (0, 1));
            let captured = inst.all_params();
            let mut buf = vec![0.0f32; 512 * CHANNELS];
            inst.process(&events, &mut buf);
            // Simulate runtime MIDI ParamAutomation mutating parameters mid-render.
            inst.set_param(0, 0.99);
            if inst.param_count() > 1 {
                inst.set_param(1, 0.01);
            }
            (buf, captured)
        };
        assert_eq!(pool.idle_count(), 1);

        // 2. Warm checkout (hit): restores base_params + resets DSP state -> bit-identical PCM.
        let pcm_second = {
            let mut inst = pool
                .checkout(
                    "builtin.felt_piano",
                    None,
                    Some(&base_params),
                    &macro_deltas,
                    None,
                    &dir,
                )
                .expect("warm checkout");
            assert_eq!(pool.stats(), (1, 1));
            assert_eq!(
                inst.all_params(),
                prepared_params,
                "warm pooled plugin must restore exact pre-automation parameters"
            );
            let mut buf = vec![0.0f32; 512 * CHANNELS];
            inst.process(&events, &mut buf);
            buf
        };
        assert_eq!(
            pcm_first, pcm_second,
            "warm pooled checkout must produce bit-identical PCM"
        );
        let peak = pcm_second
            .iter()
            .copied()
            .map(f32::abs)
            .fold(0.0f32, f32::max);
        assert!(peak > 1e-4, "expected audible synth output, peak={peak}");

        // 3. Patch file edits invalidate the pool key via (len, mtime) stamp.
        let patch_path = dir.join("custom.kerfpatch");
        let mut raw_inst = instantiate_builtin("builtin.felt_piano").expect("felt_piano");
        raw_inst.set_param(0, 0.2);
        let patch_v1 = KerfPatch::snap(raw_inst.as_ref(), "test_v1", "test_patch", Vec::new());
        fs::write(&patch_path, serde_json::to_string(&patch_v1).unwrap()).expect("write patch v1");
        {
            let inst = pool
                .checkout(
                    "builtin.felt_piano",
                    Some("custom.kerfpatch"),
                    None,
                    &[],
                    None,
                    &dir,
                )
                .expect("patch v1 checkout");
            assert_eq!(pool.stats(), (1, 2));
            assert!((inst.get_param(0) - 0.2).abs() < 1e-5);
        }
        // Rewrite with different length so file_stamp changes deterministically even within 1ms.
        raw_inst.set_param(0, 0.8);
        let patch_v2 = KerfPatch::snap(
            raw_inst.as_ref(),
            "test_v2",
            "test_patch_updated_with_extra_bytes",
            Vec::new(),
        );
        fs::write(&patch_path, serde_json::to_string(&patch_v2).unwrap()).expect("write patch v2");
        {
            let inst = pool
                .checkout(
                    "builtin.felt_piano",
                    Some("custom.kerfpatch"),
                    None,
                    &[],
                    None,
                    &dir,
                )
                .expect("patch v2 checkout");
            assert_eq!(pool.stats(), (1, 3), "modified .kerfpatch must miss pool");
            assert!((inst.get_param(0) - 0.8).abs() < 1e-5);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn daw_sfx_export_parses_and_validates_as_kerf_document() {
        let dir = std::env::temp_dir().join(format!("kerf_daw_sfx_rt_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create test dir");

        let proj = DawProject {
            name: "sfx_export_check".to_owned(),
            tempo_map: TempoMap::constant(120.0),
            duration_beats: Some(2.0),
            tail_sec: 0.25,
            tracks: vec![DawTrack {
                id: "fx_hit".to_owned(),
                name: "Impact".to_owned(),
                source: DawTrackSource::Sfx {
                    events: vec![SfxEvent::Impact {
                        time: Time::from_seconds(0.25).unwrap(),
                        sub_hz: 80.0,
                        sub_end_hz: 30.0,
                        decay_sec: 0.4,
                        punch: 0.6,
                        brightness: 0.5,
                        gain: 0.8,
                    }],
                },
                gain_db: 0.0,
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

        let (kerf_proj, _dur) =
            daw_project_to_kerf_project(&proj, &dir).expect("compile daw project");
        let printed = kerf_lang::print_document(
            &kerf_proj,
            Catalog::builtin(),
            kerf_lang::PrintOptions::default(),
        );
        let parsed = kerf_lang::parse_document(&printed, Catalog::builtin()).unwrap_or_else(|e| {
            panic!("exported DAW SFX .kerf must parse & validate:\n{printed}\n{e:?}")
        });
        let issues = kerf_model::validate(&parsed.project, Catalog::builtin());
        assert!(
            issues.is_empty(),
            "exported DAW SFX .kerf must have zero validation issues: {issues:?}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_mix_reads_the_loudness_bs1770_gives_its_tones() {
        // ITU-R BS.1770: a full-scale 997 Hz sine in the left channel or the right reads
        // -3.01 LUFS. So one 23 dB under full scale reads -23.0 in both (the first test signal
        // of EBU Tech 3341, which allows a meter 0.1 LU) and 3.01 less in one alone. A tone
        // elsewhere reads what the standard's 48 kHz filters make of it: 3.35 dB over its
        // 997 Hz reading at 10 kHz, where the head's shelf is, and 4.63 dB under it at 50 Hz,
        // where the low cut is.
        let tone = |hertz: f64, [left, right]: [f64; 2]| -> Vec<f32> {
            let level = 10f64.powf(-23.0 / 20.0);
            (0..5 * RATE)
                .flat_map(|frame| {
                    let turn = std::f64::consts::TAU * hertz * f64::from(frame) / f64::from(RATE);
                    let sample = level * turn.sin();
                    [(left * sample) as f32, (right * sample) as f32]
                })
                .collect()
        };
        for (hertz, channels, lufs) in [
            (997.0, [1.0, 1.0], -23.0),
            (997.0, [1.0, 0.0], -26.01),
            (10_000.0, [1.0, 1.0], -19.65),
            (50.0, [1.0, 1.0], -27.63),
        ] {
            let read = estimate_k_weighted_lufs(&tone(hertz, channels));
            assert!(
                (read - lufs).abs() <= 0.1,
                "{hertz} Hz in {channels:?} reads {read} LUFS, not {lufs}"
            );
        }
    }
}
