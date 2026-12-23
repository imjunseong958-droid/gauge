//! Multi-track pure-code DAW arrangement compiler & renderer on top of Kerf's ONE unified audio
//! engine ([`kerf_model::Project`] + [`crate::Program`] + [`crate::Mixer`]).
//!
//! Compiles declarative musical arrangements ([`DawProject`]) directly into native
//! [`kerf_model::Project`] sequences using `tempo`, `bus`, `send`, `audio.synth`,
//! `audio.analog_fx`, `audio.sfx`, `audio.world_mic`, native EQ/dynamics/delay/reverb, and
//! recorded audio `Media` clips — then executes them through the exact same streaming DAG
//! [`crate::Mixer`] used by playback, video renders, and audio-reactive visuals.

use crate::atlas::{extract_fingerprint, AcousticFingerprint};
use crate::foley::encode_wav_stereo_48k;
use crate::sfx::{read_wav_pcm16_stereo_48k, SfxEvent};
use crate::source::{Decoded, Library, Reader};
use crate::synth::{recipes, Score, SynthPatch, TempoMap};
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
use std::sync::Arc;

/// One continuous-gesture [`Score`] clip placed at `start_beat` on a pure-code synth track.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlacedScore {
    #[serde(default)]
    pub start_beat: f64,
    pub score: Score,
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

/// Native pure-code audio FX stage applied to a track, bus, or master output.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "fx", rename_all = "snake_case")]
pub enum DawFxStage {
    /// Continuous-time analog/physical coloration (`tape`, `chorus`, `hall_reverb`,
    /// `ladder_filter`, `svf_filter`, `sallen_key`, `diode_ladder`, `body_resonator`).
    AnalogFx {
        #[serde(default = "default_analog_fx_kind")]
        kind: String,
        #[serde(default = "default_drive")]
        drive: f64,
        #[serde(default = "default_cutoff")]
        cutoff: f64,
        #[serde(default = "default_resonance")]
        resonance: f64,
        #[serde(default = "default_tone")]
        tone: f64,
        #[serde(default = "default_rate")]
        rate: f64,
        #[serde(default = "default_decay")]
        decay: f64,
        #[serde(default = "default_seed")]
        seed: u64,
        #[serde(default = "default_mix")]
        mix: f64,
    },
    /// 3-band musical shelving/peaking EQ (`dB`).
    Eq3 {
        #[serde(default)]
        low: f64,
        #[serde(default)]
        mid: f64,
        #[serde(default)]
        high: f64,
    },
    /// Channel strip compressor.
    Compressor {
        #[serde(default = "default_comp_thresh")]
        threshold_db: f64,
        #[serde(default = "default_comp_ratio")]
        ratio: f64,
        #[serde(default = "default_comp_attack")]
        attack_ms: f64,
        #[serde(default = "default_comp_release")]
        release_ms: f64,
        #[serde(default)]
        makeup_db: f64,
    },
    /// Look-ahead brickwall mastering limiter.
    Limiter {
        #[serde(default = "default_limit_db")]
        limit_db: f64,
        #[serde(default = "default_limit_release")]
        release_ms: f64,
    },
    /// Stereo delay.
    Delay {
        #[serde(default = "default_delay_ms")]
        time_ms: f64,
        #[serde(default = "default_delay_fb")]
        feedback: f64,
        #[serde(default = "default_delay_mix")]
        mix: f64,
    },
    /// Schroeder algorithmic room reverb.
    Reverb {
        #[serde(default = "default_reverb_size")]
        size: f64,
        #[serde(default = "default_delay_mix")]
        mix: f64,
    },
    /// 4D spatial acoustic emitter stage (`audio.world_mic`).
    WorldMic {
        #[serde(default)]
        emitter: String,
        #[serde(default)]
        x: f64,
        #[serde(default)]
        y: f64,
        #[serde(default)]
        z: f64,
        #[serde(default)]
        listener_x: f64,
        #[serde(default = "default_one")]
        listener_y: f64,
        #[serde(default = "default_listener_z")]
        listener_z: f64,
        #[serde(default)]
        listener_yaw: f64,
        #[serde(default)]
        directivity: f64,
        #[serde(default = "default_mix")]
        mix: f64,
    },
}

fn default_analog_fx_kind() -> String {
    "tape".to_owned()
}
fn default_seed() -> u64 {
    1
}
macro_rules! def_f64 {
    ($($name:ident => $val:expr),* $(,)?) => {
        $(fn $name() -> f64 { $val })*
    };
}
def_f64!(
    default_drive => 1.2, default_cutoff => 4000.0, default_resonance => 0.25,
    default_tone => 0.45, default_rate => 0.5, default_decay => 2.2, default_mix => 1.0,
    default_comp_thresh => -18.0, default_comp_ratio => 3.0, default_comp_attack => 10.0,
    default_comp_release => 100.0, default_limit_db => -1.0, default_limit_release => 50.0,
    default_delay_ms => 250.0, default_delay_fb => 0.35, default_delay_mix => 0.3,
    default_reverb_size => 0.55, default_one => 1.0, default_listener_z => 2.5,
);

/// What generates audio on a [`DawTrack`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DawTrackSource {
    /// Pure-code continuous-time Sound Physics instrument (`audio.synth`).
    Synth {
        /// Optional recipe name (`sav_felt_piano`, `vintage_analog_pad`, etc.) when `patch` is omitted.
        #[serde(default)]
        recipe: Option<String>,
        /// Full declarative [`SynthPatch`] (overrides `recipe` when present).
        #[serde(default)]
        patch: Option<Box<SynthPatch>>,
        /// Deterministic voice/thermal tolerance seed (used with `recipe`).
        #[serde(default = "default_seed")]
        seed: u64,
        /// Placed continuous-gesture score clips on the shared `TempoMap`.
        #[serde(default)]
        clips: Vec<PlacedScore>,
    },
    /// Pre-recorded audio sample, vocal stem, or live acoustic recording placed at `start_beat`.
    AudioClip {
        wav_path: String,
        #[serde(default)]
        start_beat: f64,
        #[serde(default)]
        gain_db: f64,
    },
    /// Always-on procedural SFX / musical transitions (fire, wind, risers, impacts, whooshes).
    Sfx { events: Vec<SfxEvent> },
    /// 5-Atom declarative physical sound graph (`audio.atomic`).
    AtomicGraph {
        graph: Box<crate::atomic::AtomicGraphSpec>,
        #[serde(default)]
        start_beat: f64,
        #[serde(default)]
        duration_sec: Option<f64>,
    },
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
    pub fx_chain: Vec<DawFxStage>,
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
    pub fx_chain: Vec<DawFxStage>,
}

/// Complete declarative multi-track pure-code DAW arrangement spec.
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
    pub master_fx: Vec<DawFxStage>,
    #[serde(default)]
    pub master_gain_db: f64,
}

fn default_tail_sec() -> f64 {
    1.5
}

/// Per-track level & spectral summary returned alongside a DAW mixdown.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackMixSummary {
    pub id: String,
    pub name: String,
    pub audible: bool,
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

    let mut wav_cache: HashMap<String, Arc<Vec<f32>>> = HashMap::new();
    let mut end_sec = project
        .duration_beats
        .map_or(0.0, |b| project.tempo_map.beat_to_seconds(b));
    for track in &project.tracks {
        match &track.source {
            DawTrackSource::Synth { clips, .. } => {
                for placed in clips {
                    let clip_end = project
                        .tempo_map
                        .beat_to_seconds(placed.start_beat + placed.score.duration_beats());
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
            DawTrackSource::AtomicGraph {
                graph,
                start_beat,
                duration_sec,
            } => {
                let s = project.tempo_map.beat_to_seconds(*start_beat);
                let ev_end = graph
                    .events
                    .iter()
                    .map(|e| e.time_sec())
                    .fold(0.5, f64::max);
                end_sec = end_sec.max(s + duration_sec.unwrap_or(ev_end + 1.0));
            }
        }
    }
    let tail_sec = project.tail_sec.clamp(0.0, 30.0);
    let total_sec = (end_sec + tail_sec).max(0.25);
    let total_time = frame_time_ceil(total_sec);

    let mut used_ids: HashSet<String> = HashSet::new();
    let master_id = unique_id("master", &mut used_ids);

    let mut bus_id_map: HashMap<String, Id> = HashMap::new();
    let mut model_buses: Vec<Bus> = Vec::new();

    for bus in &project.buses {
        let id = unique_id(&bus.id, &mut used_ids);
        bus_id_map.insert(bus.id.clone(), id.clone());
        let mut model_bus = Bus::new(id);
        model_bus.name = Some(if bus.name.is_empty() {
            bus.id.clone()
        } else {
            bus.name.clone()
        });
        model_bus.to = Some(master_id.clone());
        set_gain_pan(&mut model_bus.params, bus.gain_db, bus.pan);
        for stage in &bus.fx_chain {
            model_bus.effects.push(daw_fx_to_model_effect(stage));
        }
        model_buses.push(model_bus);
    }

    let mut master_bus = Bus::new(master_id.clone());
    master_bus.name = Some("Master".to_owned());
    set_gain_pan(&mut master_bus.params, project.master_gain_db, 0.0);
    for stage in &project.master_fx {
        master_bus.effects.push(daw_fx_to_model_effect(stage));
    }
    model_buses.push(master_bus);

    let mut model_media: Vec<Media> = Vec::new();
    let mut media_by_wav: HashMap<String, Id> = HashMap::new();
    let mut model_tracks: Vec<Track> = Vec::new();
    let mut track_ids: Vec<Id> = Vec::new();

    for (t_idx, track) in project.tracks.iter().enumerate() {
        let tid = unique_id(
            if track.id.is_empty() {
                "track"
            } else {
                &track.id
            },
            &mut used_ids,
        );
        track_ids.push(tid.clone());
        let mut model_track = Track::new(tid.clone(), TrackKind::Audio);
        model_track.name = Some(if track.name.is_empty() {
            track.id.clone()
        } else {
            track.name.clone()
        });
        model_track.muted = track.mute;
        model_track.solo = track.solo;
        model_track.role = Some(match &track.source {
            DawTrackSource::Sfx { .. } => "effects".to_owned(),
            _ => "music".to_owned(),
        });
        set_gain_pan(&mut model_track.params, track.gain_db, track.pan);
        model_track.bus = Some(
            track
                .bus
                .as_deref()
                .and_then(|b| bus_id_map.get(b).cloned())
                .unwrap_or_else(|| master_id.clone()),
        );
        for send in &track.sends {
            if let Some(target_bus) = bus_id_map.get(&send.bus_id) {
                model_track.sends.push(AudioSend {
                    to: target_bus.clone(),
                    level: Param::Static(Value::Number(send.level_db.clamp(-96.0, 24.0))),
                    pre_fader: send.pre_fader,
                });
            }
        }
        for stage in &track.fx_chain {
            model_track.effects.push(daw_fx_to_model_effect(stage));
        }

        match &track.source {
            DawTrackSource::Synth {
                recipe,
                patch,
                seed,
                clips,
            } => {
                let resolved_patch: SynthPatch = if let Some(p) = patch {
                    (**p).clone()
                } else {
                    let rname = recipe.as_deref().unwrap_or("sav_felt_piano");
                    recipes::by_name(rname, *seed)
                        .ok_or_else(|| format!("track `{}` unknown recipe `{rname}`", track.id))?
                };
                let patch_json = serde_json::to_string(&resolved_patch)
                    .map_err(|e| format!("serializing SynthPatch for track `{}`: {e}", track.id))?;
                let mut merged = Score {
                    tempo_map: project.tempo_map.clone(),
                    notes: Vec::new(),
                    macro_brightness: None,
                };
                for placed in clips {
                    for note in &placed.score.notes {
                        let mut shifted = note.clone();
                        shifted.beat += placed.start_beat;
                        merged.notes.push(shifted);
                    }
                    if merged.macro_brightness.is_none() {
                        merged.macro_brightness = placed.score.macro_brightness.clone();
                    }
                }
                if !merged.notes.is_empty() {
                    let score_json = serde_json::to_string(&merged)
                        .map_err(|e| format!("serializing Score for track `{}`: {e}", track.id))?;
                    let mut params = Params::new();
                    params.insert(
                        "recipe".into(),
                        Param::Static(Value::Text(resolved_patch.name.clone())),
                    );
                    params.insert("patch".into(), Param::Static(Value::Text(patch_json)));
                    params.insert("score".into(), Param::Static(Value::Text(score_json)));
                    params.insert("seed".into(), Param::Static(Value::Number(*seed as f64)));
                    params.insert("tail_s".into(), Param::Static(Value::Number(tail_sec)));

                    let cid = unique_id(&format!("{}_synth", tid.as_str()), &mut used_ids);
                    model_track.clips.push(Clip::new(
                        cid,
                        Content::Generator {
                            fx: Id::new("audio.synth").unwrap(),
                            version: 1,
                            params,
                        },
                        Time::ZERO,
                        total_time,
                    ));
                }
            }
            DawTrackSource::AudioClip {
                wav_path,
                start_beat,
                gain_db,
            } => {
                if let Some(pcm) = wav_cache.get(wav_path) {
                    let dur_s = ((pcm.len() / CHANNELS) as f64 / sr).max(1.0 / sr);
                    let wav_dur = frame_time_ceil(dur_s);
                    let mid = media_by_wav
                        .entry(wav_path.clone())
                        .or_insert_with(|| {
                            let id = unique_id(&format!("wav_{t_idx}"), &mut used_ids);
                            model_media.push(Media {
                                id: id.clone(),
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
                            id
                        })
                        .clone();
                    let start_s = project.tempo_map.beat_to_seconds(*start_beat);
                    let cid = unique_id(&format!("{}_wav", tid.as_str()), &mut used_ids);
                    let mut clip = Clip::new(
                        cid,
                        Content::Media {
                            media: mid,
                            source_in: Time::ZERO,
                            speed: Speed::normal().clone(),
                        },
                        frame_time_round(start_s),
                        wav_dur,
                    );
                    if gain_db.abs() > 1e-6 {
                        clip.props.insert(
                            "gain".into(),
                            Param::Static(Value::Number(gain_db.clamp(-96.0, 24.0))),
                        );
                    }
                    model_track.clips.push(clip);
                }
            }
            DawTrackSource::Sfx { events } => {
                if !events.is_empty() {
                    let ev_json = serde_json::to_string(events)
                        .map_err(|e| format!("serializing SFX events: {e}"))?;
                    let mut params = Params::new();
                    params.insert("kind".into(), Param::Static(Value::Enum("custom".into())));
                    params.insert("events".into(), Param::Static(Value::Text(ev_json)));
                    let cid = unique_id(&format!("{}_sfx", tid.as_str()), &mut used_ids);
                    model_track.clips.push(Clip::new(
                        cid,
                        Content::Generator {
                            fx: Id::new("audio.sfx").unwrap(),
                            version: 1,
                            params,
                        },
                        Time::ZERO,
                        total_time,
                    ));
                }
            }
            DawTrackSource::AtomicGraph {
                graph,
                start_beat,
                duration_sec,
            } => {
                let start_s = project.tempo_map.beat_to_seconds(*start_beat);
                let dur = duration_sec.map_or(total_time, |d| frame_time_ceil(d.max(0.05)));
                let cid = unique_id(&format!("{}_atomic", tid.as_str()), &mut used_ids);
                model_track.clips.push(crate::atomic::build_atomic_daw_clip(
                    cid,
                    graph,
                    frame_time_round(start_s),
                    dur,
                )?);
            }
        }
        model_tracks.push(model_track);
    }

    let seq = Sequence {
        id: Id::new("arrangement").unwrap(),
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
        buses: model_buses,
        tracks: model_tracks,
        markers: Vec::new(),
        world: None,
        warp: None,
        tempo: Some(tempo_spec),
    };

    let model_proj = Project {
        name: if project.name.is_empty() {
            "Arrangement".to_owned()
        } else {
            project.name.clone()
        },
        media: model_media,
        sequences: vec![seq],
        retired: Default::default(),
    };

    Ok(CompiledDaw {
        project: model_proj,
        total_sec,
        track_ids,
        wav_cache,
    })
}

fn frame_time_ceil(sec: f64) -> Time {
    let frames = (sec.max(0.0) * Rate::FPS_24.fps()).ceil().max(1.0) as i64;
    Rate::FPS_24.time_of(frames)
}

fn frame_time_round(sec: f64) -> Time {
    let frames = (sec.max(0.0) * Rate::FPS_24.fps()).round().max(0.0) as i64;
    Rate::FPS_24.time_of(frames)
}

fn set_gain_pan(params: &mut Params, gain_db: f64, pan: f64) {
    if gain_db.abs() > 1e-6 {
        params.insert(
            "gain".to_owned(),
            Param::Static(Value::Number(gain_db.clamp(-96.0, 24.0))),
        );
    }
    if pan.abs() > 1e-6 {
        params.insert(
            "pan".to_owned(),
            Param::Static(Value::Number(pan.clamp(-1.0, 1.0))),
        );
    }
}

fn sfx_event_end_sec(ev: &SfxEvent) -> f64 {
    match ev {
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

fn daw_fx_to_model_effect(stage: &DawFxStage) -> Effect {
    let mut params = Params::new();
    let fx_name = match stage {
        DawFxStage::AnalogFx {
            kind,
            drive,
            cutoff,
            resonance,
            tone,
            rate,
            decay,
            seed,
            mix,
        } => {
            params.insert("kind".into(), Param::Static(Value::Enum(kind.clone())));
            params.insert("drive".into(), Param::Static(Value::Number(*drive)));
            params.insert("cutoff".into(), Param::Static(Value::Number(*cutoff)));
            params.insert("resonance".into(), Param::Static(Value::Number(*resonance)));
            params.insert("tone".into(), Param::Static(Value::Number(*tone)));
            params.insert("rate".into(), Param::Static(Value::Number(*rate)));
            params.insert("decay".into(), Param::Static(Value::Number(*decay)));
            params.insert("seed".into(), Param::Static(Value::Number(*seed as f64)));
            params.insert("mix".into(), Param::Static(Value::Number(*mix)));
            "audio.analog_fx"
        }
        DawFxStage::Eq3 { low, mid, high } => {
            params.insert("low".into(), Param::Static(Value::Number(*low)));
            params.insert("mid".into(), Param::Static(Value::Number(*mid)));
            params.insert("high".into(), Param::Static(Value::Number(*high)));
            "audio.eq3"
        }
        DawFxStage::Compressor {
            threshold_db,
            ratio,
            attack_ms,
            release_ms,
            makeup_db,
        } => {
            params.insert(
                "threshold_db".into(),
                Param::Static(Value::Number(*threshold_db)),
            );
            params.insert("ratio".into(), Param::Static(Value::Number(*ratio)));
            params.insert("attack_ms".into(), Param::Static(Value::Number(*attack_ms)));
            params.insert(
                "release_ms".into(),
                Param::Static(Value::Number(*release_ms)),
            );
            params.insert("makeup_db".into(), Param::Static(Value::Number(*makeup_db)));
            "audio.compressor"
        }
        DawFxStage::Limiter {
            limit_db,
            release_ms,
        } => {
            params.insert("limit_db".into(), Param::Static(Value::Number(*limit_db)));
            params.insert(
                "release_ms".into(),
                Param::Static(Value::Number(*release_ms)),
            );
            "audio.limiter"
        }
        DawFxStage::Delay {
            time_ms,
            feedback,
            mix,
        } => {
            params.insert("time_ms".into(), Param::Static(Value::Number(*time_ms)));
            params.insert("feedback".into(), Param::Static(Value::Number(*feedback)));
            params.insert("mix".into(), Param::Static(Value::Number(*mix)));
            "audio.delay"
        }
        DawFxStage::Reverb { size, mix } => {
            params.insert("size".into(), Param::Static(Value::Number(*size)));
            params.insert("mix".into(), Param::Static(Value::Number(*mix)));
            "audio.reverb"
        }
        DawFxStage::WorldMic {
            emitter,
            x,
            y,
            z,
            listener_x,
            listener_y,
            listener_z,
            listener_yaw,
            directivity,
            mix,
        } => {
            params.insert(
                "emitter".into(),
                Param::Static(Value::Text(emitter.clone())),
            );
            params.insert("x".into(), Param::Static(Value::Number(*x)));
            params.insert("y".into(), Param::Static(Value::Number(*y)));
            params.insert("z".into(), Param::Static(Value::Number(*z)));
            params.insert(
                "listener_x".into(),
                Param::Static(Value::Number(*listener_x)),
            );
            params.insert(
                "listener_y".into(),
                Param::Static(Value::Number(*listener_y)),
            );
            params.insert(
                "listener_z".into(),
                Param::Static(Value::Number(*listener_z)),
            );
            params.insert(
                "listener_yaw".into(),
                Param::Static(Value::Number(*listener_yaw)),
            );
            params.insert(
                "directivity".into(),
                Param::Static(Value::Number(*directivity)),
            );
            params.insert("mix".into(), Param::Static(Value::Number(*mix)));
            "audio.world_mic"
        }
    };
    Effect {
        fx: Id::new(fx_name).unwrap(),
        version: 1,
        enabled: true,
        params,
    }
}

/// Render a complete multi-track pure-code [`DawProject`] through Kerf's unified streaming
/// [`Program`] + [`Mixer`] DAG, optionally writing per-track stereo WAV stems into `stems_dir`.
pub fn render_daw_project(
    project: &DawProject,
    base_dir: &Path,
    stems_dir: Option<&Path>,
) -> Result<DawMixResult, String> {
    let compiled = compile_daw_project(project, base_dir)?;
    let total_frames = (compiled.total_sec * f64::from(RATE)).round() as usize;
    let catalog = Catalog::builtin();
    let program = Program::new_in_dir(&compiled.project, catalog, None, Some(base_dir))
        .map_err(|e| format!("planning DAW audio program: {e}"))?;
    let lib: Arc<dyn Library> = Arc::new(WavMapLibrary {
        buffers: compiled.wav_cache,
    });

    if let Some(dir) = stems_dir {
        fs::create_dir_all(dir)
            .map_err(|e| format!("creating stems dir {}: {e}", dir.display()))?;
    }

    let any_solo = project.tracks.iter().any(|t| t.solo);
    let master_pcm = render_program_chunked(&program, &lib, total_frames);

    let track_summaries: Result<Vec<TrackMixSummary>, String> = project
        .tracks
        .par_iter()
        .enumerate()
        .map(|(idx, track)| {
            let audible = !track.mute && (!any_solo || track.solo);
            let tid = &compiled.track_ids[idx];
            let pcm = if audible && let Some(tp) = program.track(tid.as_str()) {
                render_program_chunked(&tp, &lib, total_frames)
            } else {
                vec![0.0f32; total_frames * CHANNELS]
            };
            let fp = extract_fingerprint(&pcm);
            let peak_db = measure_peak_db(&pcm);
            let stem_wav = if let Some(dir) = stems_dir {
                let fname = format!("{}.wav", sanitize_id(tid.as_str()));
                let path = dir.join(fname);
                fs::write(&path, encode_wav_stereo_48k(&pcm))
                    .map_err(|e| format!("writing stem {}: {e}", path.display()))?;
                Some(path.to_string_lossy().into_owned())
            } else {
                None
            };
            Ok(TrackMixSummary {
                id: track.id.clone(),
                name: if track.name.is_empty() {
                    track.id.clone()
                } else {
                    track.name.clone()
                },
                audible,
                rms_db: fp.rms_db,
                peak_db,
                brightness: fp.brightness,
                low_end: fp.low_end,
                stem_wav,
            })
        })
        .collect();
    let tracks = track_summaries?;

    let mix_fingerprint = extract_fingerprint(&master_pcm);
    let true_peak_db = measure_peak_db(&master_pcm);
    let lufs_est = measure_k_weighted_lufs(&master_pcm);

    Ok(DawMixResult {
        master_pcm,
        duration_sec: compiled.total_sec,
        rms_db: mix_fingerprint.rms_db,
        true_peak_db,
        lufs_est,
        mix_fingerprint,
        tracks,
    })
}

fn render_program_chunked(
    program: &Program,
    library: &Arc<dyn Library>,
    total_frames: usize,
) -> Vec<f32> {
    let mut mixer = Mixer::new(program, library.clone(), 0);
    let mut out = vec![0.0f32; total_frames * CHANNELS];
    const CHUNK_FRAMES: usize = 512;
    let mut done = 0usize;
    while done < total_frames {
        let take = CHUNK_FRAMES.min(total_frames - done);
        mixer.pull(&mut out[done * CHANNELS..(done + take) * CHANNELS]);
        done += take;
    }
    out
}

pub(crate) fn measure_peak_db(pcm: &[f32]) -> f64 {
    let peak = pcm
        .iter()
        .map(|s| f64::from(s.abs()))
        .fold(0.0f64, f64::max);
    if peak > 1e-10 {
        (20.0 * peak.log10()).clamp(-96.0, 24.0)
    } else {
        -96.0
    }
}

pub(crate) fn measure_k_weighted_lufs(pcm: &[f32]) -> f64 {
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

fn sanitize_id(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || !out.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
        out.insert(0, 't');
    }
    out
}

fn unique_id(raw: &str, used: &mut HashSet<String>) -> Id {
    let base = sanitize_id(raw);
    let mut cand = base.clone();
    let mut idx = 1usize;
    while !used.insert(cand.clone()) {
        cand = format!("{base}_{idx}");
        idx += 1;
    }
    Id::new(cand).expect("sanitized unique id is valid")
}

fn resolve_path(base_dir: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base_dir.join(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::{note_hz, ScoreNote};

    #[test]
    fn multitrack_pure_code_daw_mixes_synth_sfx_aux_sends_and_exports_kerf() {
        let mut piano_score = Score::new(120.0);
        piano_score.add_chord((0.0, 2.0), &["C3", "G3", "D4", "E4"], 0.78, 0.6, 12.0, true);
        let mut bass_score = Score::new(120.0);
        bass_score.push(ScoreNote::new(0.0, 2.0, note_hz("C2"), 0.85));

        let proj = DawProject {
            name: "pure_code_demo".to_owned(),
            tempo_map: TempoMap::constant(120.0),
            duration_beats: Some(2.5),
            tail_sec: 0.4,
            tracks: vec![
                DawTrack {
                    id: "piano".to_owned(),
                    name: "Felt Piano".to_owned(),
                    source: DawTrackSource::Synth {
                        recipe: Some("sav_felt_piano".to_owned()),
                        patch: None,
                        seed: 7,
                        clips: vec![PlacedScore {
                            start_beat: 0.0,
                            score: piano_score,
                        }],
                    },
                    gain_db: -2.0,
                    pan: -0.15,
                    mute: false,
                    solo: false,
                    fx_chain: vec![DawFxStage::Eq3 {
                        low: -1.0,
                        mid: 0.5,
                        high: 1.5,
                    }],
                    bus: None,
                    sends: vec![BusSend {
                        bus_id: "hall".to_owned(),
                        level_db: -9.0,
                        pre_fader: false,
                    }],
                },
                DawTrack {
                    id: "bass".to_owned(),
                    name: "Moog Bass".to_owned(),
                    source: DawTrackSource::Synth {
                        recipe: Some("moog_ladder_bass".to_owned()),
                        patch: None,
                        seed: 11,
                        clips: vec![PlacedScore {
                            start_beat: 0.0,
                            score: bass_score,
                        }],
                    },
                    gain_db: -3.0,
                    pan: 0.0,
                    mute: false,
                    solo: false,
                    fx_chain: Vec::new(),
                    bus: None,
                    sends: Vec::new(),
                },
            ],
            buses: vec![DawBus {
                id: "hall".to_owned(),
                name: "Concert Hall".to_owned(),
                gain_db: -3.0,
                pan: 0.0,
                fx_chain: vec![DawFxStage::AnalogFx {
                    kind: "hall_reverb".to_owned(),
                    drive: 1.0,
                    cutoff: 6000.0,
                    resonance: 0.1,
                    tone: 0.5,
                    rate: 0.25,
                    decay: 2.6,
                    seed: 1,
                    mix: 1.0,
                }],
            }],
            master_fx: vec![DawFxStage::Limiter {
                limit_db: -1.0,
                release_ms: 50.0,
            }],
            master_gain_db: 0.0,
        };

        let dir = std::env::temp_dir().join(format!("kerf_pure_daw_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let (kerf_proj, dur) = daw_project_to_kerf_project(&proj, &dir).unwrap();
        assert!(dur > 1.2);
        let printed = kerf_lang::print_document(
            &kerf_proj,
            Catalog::builtin(),
            kerf_lang::PrintOptions::default(),
        );
        kerf_lang::parse_document(&printed, Catalog::builtin())
            .expect("exported .kerf must parse cleanly");

        let res = render_daw_project(&proj, &dir, Some(&dir.join("stems"))).unwrap();
        assert!(res.rms_db > -40.0 && res.rms_db < 0.0);
        assert!(res.true_peak_db <= 0.2);
        assert_eq!(res.tracks.len(), 2);
        assert!(res.tracks.iter().all(|t| t.stem_wav.is_some()));

        let _ = fs::remove_dir_all(&dir);
    }
}
