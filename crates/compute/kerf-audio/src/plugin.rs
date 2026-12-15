//! External audio plugin hosting contract (CLAP / VST3 / AU), portable `.kerfpatch` State
//! Chunk Vault, local plugin/NKS/sample ecosystem scanner, and built-in deterministic reference
//! instruments & effects.
//!
//! Kerf's music philosophy separates:
//! 1. **Procedural SFX & transitions** ([`crate::foley`], [`crate::sfx`]) — synthesized in code.
//! 2. **Musical instruments & effects** (this module) — hosted via standard plugin formats
//!    (CLAP, VST3) and sample libraries, cleanly partitioned into [`PluginKind::Instrument`] and
//!    [`PluginKind::Effect`].
//!
//! For closed commercial plugins whose internal preset trees are proprietary (e.g. Kontakt,
//! Omnisphere, vintage modules), [`KerfPatch`] captures the plugin's opaque binary state chunk
//! (`get_state_chunk` / `set_state_chunk`) alongside its acoustic fingerprint and extracted
//! Stiff Macro basis so any patch becomes a first-class searchable, auditionable asset.

use crate::midi::{
    midi_pitch_f64_to_hz, midi_pitch_to_hz, MidiClip, ScheduledMidiEvent, ScheduledMidiKind,
};
use crate::{CHANNELS, RATE};
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, TAU};
use std::fs;
use std::path::{Path, PathBuf};

/// Supported plugin binary / hosting formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PluginFormat {
    Clap,
    Vst3,
    AudioUnit,
    Builtin,
}

/// Strict two-way split between MIDI-driven sound generators and audio-processing effects.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PluginKind {
    Instrument,
    Effect,
}

/// Metadata for a single automatable plugin parameter (normalized `[0, 1]` externally).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PluginParamInfo {
    pub id: u32,
    pub name: String,
    pub default: f32,
    #[serde(default)]
    pub min: f32,
    #[serde(default = "default_one")]
    pub max: f32,
    /// `0` for continuous parameters; `> 0` for discrete switches/selectors.
    #[serde(default)]
    pub discrete_steps: u32,
    /// Optional parameter group / VST3 `UnitID` used as structural prior for sparse group testing.
    #[serde(default)]
    pub group_id: u32,
    /// Optional CLAP `module` path (e.g. `"Osc1/Filter"`, `"ModMatrix"`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub module: String,
}

fn default_one() -> f32 {
    1.0
}

/// Author-curated parameter page (CLAP `remote-controls` / hardware macro mapping) used as a
/// high-value structural prior for Stiff Macro extraction.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteControlPage {
    pub id: u32,
    pub name: String,
    #[serde(default)]
    pub param_indices: Vec<usize>,
}

/// Self-describing metadata for an installed or built-in plugin.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PluginDescriptor {
    pub id: String,
    pub name: String,
    pub vendor: String,
    pub format: PluginFormat,
    pub kind: PluginKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub params: Vec<PluginParamInfo>,
    /// Optional author-curated macro pages (CLAP `clap.remote-controls` / VST3 unit pages).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub remote_pages: Vec<RemoteControlPage>,
}

/// Sample-offset MIDI event delivered within a single processing block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PluginMidiEvent {
    pub sample_offset: usize,
    pub kind: ScheduledMidiKind,
}

/// Uniform hosting interface for both external CLAP/VST3 plugins and built-in reference DSP.
pub trait PluginInstance: Send {
    fn descriptor(&self) -> &PluginDescriptor;

    fn param_count(&self) -> usize {
        self.descriptor().params.len()
    }

    fn param_info(&self, index: usize) -> Option<&PluginParamInfo> {
        self.descriptor().params.get(index)
    }

    /// Read normalized parameter value in `[0.0, 1.0]`.
    fn get_param(&self, index: usize) -> f32;

    /// Set normalized parameter value in `[0.0, 1.0]`.
    fn set_param(&mut self, index: usize, value: f32);

    /// Read all parameter values as a vector.
    fn all_params(&self) -> Vec<f32> {
        (0..self.param_count()).map(|i| self.get_param(i)).collect()
    }

    /// Restore all parameter values from a slice.
    fn set_all_params(&mut self, values: &[f32]) {
        for (i, &v) in values.iter().enumerate().take(self.param_count()) {
            self.set_param(i, v.clamp(0.0, 1.0));
        }
    }

    /// Lookahead / algorithmic processing latency in samples (for host PDC).
    fn latency_samples(&self) -> usize {
        0
    }

    /// Clear internal voices, filter memories, and delay lines for deterministic re-renders.
    fn reset(&mut self);

    /// Capture opaque binary state chunk (analogous to VST3 `IComponent::getState` / CLAP state).
    fn get_state_chunk(&self) -> Vec<u8>;

    /// Actively fetch a fresh opaque binary state chunk (for out-of-process plugins that require
    /// an IPC round-trip rather than a cached snapshot). Defaults to [`Self::get_state_chunk`].
    fn refresh_state_chunk(&mut self) -> Result<Vec<u8>, String> {
        Ok(self.get_state_chunk())
    }

    /// Restore opaque binary state chunk (enables snapping Kontakt/Omnisphere/vintage patches).
    fn set_state_chunk(&mut self, chunk: &[u8]) -> Result<(), String>;

    /// Process one block of interleaved stereo 48 kHz audio in place.
    ///
    /// Instruments synthesize into `audio_inout` (additive or overwrite on silent buffers) using
    /// `events`; effects transform `audio_inout` in place.
    fn process(&mut self, events: &[PluginMidiEvent], audio_inout: &mut [f32]);
}

/// Portable `.kerfpatch` State Chunk Vault entry.
///
/// Bridges closed commercial VST3/CLAP plugins (Kontakt, Omnisphere, Arturia, UAD) into Kerf's
/// searchable Sound Atlas by pairing the plugin's opaque binary state chunk with acoustic
/// metadata and optional extracted Stiff Macros / FX Operator Card.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KerfPatch {
    pub patch_id: String,
    pub name: String,
    pub plugin_id: String,
    pub plugin_name: String,
    pub format: PluginFormat,
    pub kind: PluginKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plugin_path: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    /// Base64-encoded opaque plugin state chunk (`get_state_chunk()`).
    pub state_chunk_b64: String,
    /// Optional precomputed acoustic fingerprint (populated by `kerf_audio::atlas`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fingerprint: Option<crate::atlas::AcousticFingerprint>,
    /// Optional Stiff Macro basis around this patch's state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stiff_macros: Option<crate::atlas::StiffMacroBasis>,
    /// Optional Farina ESS operator card (for [`PluginKind::Effect`] patches).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fx_card: Option<crate::atlas::FxOperatorCard>,
}

impl KerfPatch {
    /// Snapshot a live [`PluginInstance`] into a portable [`KerfPatch`].
    pub fn snap(
        instance: &dyn PluginInstance,
        patch_id: impl Into<String>,
        name: impl Into<String>,
        tags: Vec<String>,
    ) -> Self {
        let desc = instance.descriptor();
        let chunk = instance.get_state_chunk();
        let state_chunk_b64 = base64::engine::general_purpose::STANDARD.encode(chunk);
        Self {
            patch_id: patch_id.into(),
            name: name.into(),
            plugin_id: desc.id.clone(),
            plugin_name: desc.name.clone(),
            format: desc.format,
            kind: desc.kind,
            plugin_path: desc.path.clone(),
            tags,
            state_chunk_b64,
            fingerprint: None,
            stiff_macros: None,
            fx_card: None,
        }
    }

    /// Snapshot a live [`PluginInstance`] after actively fetching its latest state chunk (ensuring
    /// out-of-process CLAP/VST3 plugins serialize their live binary state rather than empty bytes).
    pub fn snap_live(
        instance: &mut dyn PluginInstance,
        patch_id: impl Into<String>,
        name: impl Into<String>,
        tags: Vec<String>,
    ) -> Result<Self, String> {
        let chunk = instance.refresh_state_chunk()?;
        let desc = instance.descriptor();
        let state_chunk_b64 = base64::engine::general_purpose::STANDARD.encode(chunk);
        Ok(Self {
            patch_id: patch_id.into(),
            name: name.into(),
            plugin_id: desc.id.clone(),
            plugin_name: desc.name.clone(),
            format: desc.format,
            kind: desc.kind,
            plugin_path: desc.path.clone(),
            tags,
            state_chunk_b64,
            fingerprint: None,
            stiff_macros: None,
            fx_card: None,
        })
    }

    /// Decode and apply this patch's binary state chunk onto a matching [`PluginInstance`].
    pub fn restore_into(&self, instance: &mut dyn PluginInstance) -> Result<(), String> {
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(&self.state_chunk_b64)
            .map_err(|e| format!("invalid state_chunk_b64: {e}"))?;
        instance.set_state_chunk(&bytes)
    }
}

/// Discovered local audio sample or NKS `.previews/*.ogg` preview file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredAsset {
    pub path: String,
    pub name: String,
    /// `"sample_wav"`, `"nks_preview"`, `"vstpreset"`, or `"kerfpatch"`.
    pub asset_kind: String,
    #[serde(default)]
    pub inferred_tags: Vec<String>,
}

/// Metadata for a discovered factory/user plugin preset (CLAP `preset-discovery`, VST3
/// `IProgramListData`/`.vstpreset`, or NKS `.nksf`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginPresetMeta {
    pub preset_id: String,
    pub name: String,
    pub plugin_id: String,
    /// `"file"`, `"plugin"`, or `"nks"`.
    #[serde(default)]
    pub location_kind: String,
    #[serde(default)]
    pub location: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_key: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub creator: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub soundpack: String,
}

/// Unified scan report of installed plugins, `.kerfpatch` vault entries, NKS previews, and
/// local samples.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EcosystemScanReport {
    pub plugins: Vec<PluginDescriptor>,
    pub assets: Vec<DiscoveredAsset>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub presets: Vec<PluginPresetMeta>,
}

/// Standard OS-level system plugin directories (never reads `HOME`; callers pass user dirs
/// resolved via `kerf_paths::home()` explicitly).
pub fn system_plugin_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    #[cfg(target_os = "macos")]
    {
        dirs.push(PathBuf::from("/Library/Audio/Plug-Ins/CLAP"));
        dirs.push(PathBuf::from("/Library/Audio/Plug-Ins/VST3"));
        dirs.push(PathBuf::from("/Library/Audio/Plug-Ins/Components"));
    }
    #[cfg(target_os = "linux")]
    {
        dirs.push(PathBuf::from("/usr/lib/clap"));
        dirs.push(PathBuf::from("/usr/local/lib/clap"));
        dirs.push(PathBuf::from("/usr/lib/vst3"));
        dirs.push(PathBuf::from("/usr/local/lib/vst3"));
    }
    #[cfg(target_os = "windows")]
    {
        dirs.push(PathBuf::from(r"C:\Program Files\Common Files\CLAP"));
        dirs.push(PathBuf::from(r"C:\Program Files\Common Files\VST3"));
    }
    dirs
}

/// Scan `search_dirs` (plus optional built-in reference plugins) for CLAP/VST3/AU plugins,
/// `.kerfpatch` snapshots, `.vstpreset` files, NKS `.previews/*.ogg` previews, and `.wav`
/// samples without instantiating heavy third-party DSP engines.
pub fn scan_plugin_ecosystem(
    search_dirs: &[PathBuf],
    include_builtins: bool,
) -> EcosystemScanReport {
    let mut report = EcosystemScanReport::default();
    if include_builtins {
        report.plugins.extend(builtin_plugin_descriptors());
    }
    for root in search_dirs {
        if root.exists() {
            walk_ecosystem_dir(root, 0, &mut report);
        }
    }
    report.plugins.sort_by(|a, b| a.id.cmp(&b.id));
    report.assets.sort_by(|a, b| a.path.cmp(&b.path));
    report
}

fn walk_ecosystem_dir(dir: &Path, depth: usize, out: &mut EcosystemScanReport) {
    if depth > 6 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase);
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_owned();

        match ext.as_deref() {
            Some("clap") => {
                let desc = inspect_clap_bundle(&path, &stem);
                out.plugins.push(desc);
                continue;
            }
            Some("vst3") => {
                let desc = inspect_vst3_bundle(&path, &stem);
                out.plugins.push(desc);
                continue;
            }
            Some("component") => {
                out.plugins.push(PluginDescriptor {
                    id: format!("au.{}", slug(&stem)),
                    name: stem,
                    vendor: "AudioUnit".to_owned(),
                    format: PluginFormat::AudioUnit,
                    kind: PluginKind::Instrument,
                    path: Some(path.to_string_lossy().into_owned()),
                    tags: vec!["au".to_owned()],
                    params: Vec::new(),
                    remote_pages: Vec::new(),
                });
                continue;
            }
            Some("kerfpatch") => {
                out.assets.push(DiscoveredAsset {
                    path: path.to_string_lossy().into_owned(),
                    name: stem.clone(),
                    asset_kind: "kerfpatch".to_owned(),
                    inferred_tags: infer_tags_from_path(&path),
                });
            }
            Some("vstpreset") => {
                out.assets.push(DiscoveredAsset {
                    path: path.to_string_lossy().into_owned(),
                    name: stem.clone(),
                    asset_kind: "vstpreset".to_owned(),
                    inferred_tags: infer_tags_from_path(&path),
                });
            }
            Some("nksf") => {
                out.assets.push(DiscoveredAsset {
                    path: path.to_string_lossy().into_owned(),
                    name: stem.clone(),
                    asset_kind: "nksf".to_owned(),
                    inferred_tags: infer_tags_from_path(&path),
                });
            }
            Some("ogg") if path.to_string_lossy().contains(".previews") => {
                out.assets.push(DiscoveredAsset {
                    path: path.to_string_lossy().into_owned(),
                    name: stem.clone(),
                    asset_kind: "nks_preview".to_owned(),
                    inferred_tags: infer_tags_from_path(&path),
                });
            }
            Some("wav") => {
                out.assets.push(DiscoveredAsset {
                    path: path.to_string_lossy().into_owned(),
                    name: stem.clone(),
                    asset_kind: "sample_wav".to_owned(),
                    inferred_tags: infer_tags_from_path(&path),
                });
            }
            _ => {
                if path.is_dir() {
                    walk_ecosystem_dir(&path, depth + 1, out);
                }
            }
        }
    }
}

/// Inspect a VST3 bundle's standardized `Contents/Resources/moduleinfo.json` (VST3.7.5+)
/// without loading native code into the host process.
fn inspect_vst3_bundle(path: &Path, stem: &str) -> PluginDescriptor {
    let moduleinfo_path = path.join("Contents/Resources/moduleinfo.json");
    let mut name = stem.to_owned();
    let mut vendor = "Unknown".to_owned();
    let mut kind = PluginKind::Effect;
    let mut tags = vec!["vst3".to_owned()];

    if let Ok(raw) = fs::read_to_string(&moduleinfo_path) {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
            if let Some(v) = val
                .pointer("/Factory Info/Vendor")
                .and_then(serde_json::Value::as_str)
            {
                vendor = v.to_owned();
            }
            if let Some(classes) = val.get("Classes").and_then(serde_json::Value::as_array) {
                for cls in classes {
                    let cat = cls
                        .get("Category")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("");
                    if cat == "Audio Module Class" {
                        if let Some(n) = cls.get("Name").and_then(serde_json::Value::as_str) {
                            name = n.to_owned();
                        }
                        if let Some(subs) = cls
                            .get("Sub Categories")
                            .and_then(serde_json::Value::as_array)
                        {
                            for s in subs.iter().filter_map(serde_json::Value::as_str) {
                                let lower = s.to_ascii_lowercase();
                                if lower.contains("instrument") || lower.contains("synth") {
                                    kind = PluginKind::Instrument;
                                }
                                tags.push(lower);
                            }
                        }
                        break;
                    }
                }
            }
        }
    } else {
        let lower = stem.to_ascii_lowercase();
        if lower.contains("synth")
            || lower.contains("piano")
            || lower.contains("kontakt")
            || lower.contains("omnisphere")
            || lower.contains("prophet")
            || lower.contains("juno")
            || lower.contains("serum")
            || lower.contains("diva")
            || lower.contains("keyscape")
        {
            kind = PluginKind::Instrument;
        }
    }

    PluginDescriptor {
        id: format!("vst3.{}", slug(&name)),
        name,
        vendor,
        format: PluginFormat::Vst3,
        kind,
        path: Some(path.to_string_lossy().into_owned()),
        tags,
        params: Vec::new(),
        remote_pages: Vec::new(),
    }
}

/// Inspect a CLAP plugin file/bundle safely without executing foreign code: verifies whether the
/// binary exports the standard `clap_entry` C ABI symbol name.
fn inspect_clap_bundle(path: &Path, stem: &str) -> PluginDescriptor {
    let mut tags = vec!["clap".to_owned()];
    if has_clap_entry_symbol(path) {
        tags.push("clap_abi_verified".to_owned());
    }
    let lower = stem.to_ascii_lowercase();
    let kind = if lower.contains("synth")
        || lower.contains("surge")
        || lower.contains("vital")
        || lower.contains("diva")
        || lower.contains("piano")
        || lower.contains("dexed")
    {
        PluginKind::Instrument
    } else {
        PluginKind::Effect
    };
    PluginDescriptor {
        id: format!("clap.{}", slug(stem)),
        name: stem.to_owned(),
        vendor: "CLAP".to_owned(),
        format: PluginFormat::Clap,
        kind,
        path: Some(path.to_string_lossy().into_owned()),
        tags,
        params: Vec::new(),
        remote_pages: Vec::new(),
    }
}

fn has_clap_entry_symbol(path: &Path) -> bool {
    let candidate = if path.is_dir() {
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        path.join("Contents/MacOS").join(stem)
    } else {
        path.to_path_buf()
    };
    if !candidate.is_file() {
        return false;
    }
    // Cap read to 32 MiB and check safely for the `clap_entry` exported C ABI symbol name.
    let Ok(meta) = fs::metadata(&candidate) else {
        return false;
    };
    if meta.len() > 32 * 1024 * 1024 {
        return false;
    }
    let Ok(bytes) = fs::read(&candidate) else {
        return false;
    };
    bytes
        .windows(b"clap_entry".len())
        .any(|w| w == b"clap_entry")
}

fn slug(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    out.trim_matches('_').to_owned()
}

fn infer_tags_from_path(path: &Path) -> Vec<String> {
    let mut tags = Vec::new();
    let keywords = [
        "kick", "snare", "hat", "hihat", "clap", "perc", "808", "sub", "bass", "pad", "lead",
        "pluck", "piano", "felt", "rhodes", "ep", "keys", "brass", "strings", "synth", "analog",
        "vintage", "warm", "dark", "bright", "reverb", "delay", "tape", "comp", "eq", "vocal",
        "drum", "loop", "riser", "fx", "fx_chain",
    ];
    let full = path.to_string_lossy().to_ascii_lowercase();
    for kw in keywords {
        if full.contains(kw) {
            tags.push(kw.to_owned());
        }
    }
    tags
}

// ============================================================================
// MIDI-to-Audio Renderer (works identically on built-in & external PluginInstance)
// ============================================================================

/// Default audio processing block size in frames used for chunked plugin rendering and IPC.
pub const DEFAULT_PLUGIN_BLOCK_FRAMES: usize = 512;

/// Render a pre-scheduled stream of [`ScheduledMidiEvent`]s through a [`PluginInstance`] for
/// `total_frames` frames at 48 kHz stereo in blocks of at most `block_frames`.
///
/// Streaming an entire track's placed clips through a single call preserves sustain tails,
/// legato glide, pitch-bend state, and parameter automation seamlessly across clip boundaries.
pub fn render_scheduled_events(
    instrument: &mut dyn PluginInstance,
    events: &[ScheduledMidiEvent],
    total_frames: usize,
    block_frames: usize,
) -> Vec<f32> {
    let total_frames = total_frames.max(1);
    let block_frames = block_frames.clamp(64, 4096);
    let mut out = vec![0.0f32; total_frames * CHANNELS];
    let mut ev_cursor = 0usize;
    let mut block_events = Vec::with_capacity(64);

    instrument.reset();

    let mut pos = 0usize;
    while pos < total_frames {
        let len = block_frames.min(total_frames - pos);
        let hi = (pos + len) as i64;
        block_events.clear();
        while ev_cursor < events.len() && events[ev_cursor].sample < hi {
            let ev = events[ev_cursor];
            let offset = (ev.sample - pos as i64).clamp(0, (len - 1) as i64) as usize;
            block_events.push(PluginMidiEvent {
                sample_offset: offset,
                kind: ev.kind,
            });
            ev_cursor += 1;
        }
        let slice = &mut out[pos * CHANNELS..(pos + len) * CHANNELS];
        instrument.process(&block_events, slice);
        pos += len;
    }
    out
}

/// Process an audio buffer through a [`PluginKind::Effect`] in bounded blocks of `block_frames`
/// frames so neither native CLAP/VST3 plugins nor out-of-process SHM bridges ever receive
/// oversized single-shot buffers.
pub fn process_fx_chunked(
    fx: &mut dyn PluginInstance,
    audio_inout: &mut [f32],
    block_frames: usize,
) {
    let block_samples = block_frames.clamp(64, 4096) * CHANNELS;
    for chunk in audio_inout.chunks_mut(block_samples) {
        fx.process(&[], chunk);
    }
}

/// Render a [`MidiClip`] through any [`PluginKind::Instrument`] [`PluginInstance`] at 48 kHz
/// stereo, including `tail_sec` of release decay after the last note-off.
pub fn render_midi_clip(
    instrument: &mut dyn PluginInstance,
    clip: &MidiClip,
    tail_sec: f64,
) -> Vec<f32> {
    let sr = f64::from(RATE);
    let total_sec = (clip.duration_seconds() + tail_sec.max(0.05)).max(0.05);
    let total_frames = (total_sec * sr).ceil() as usize;
    let events = clip.scheduled_events();
    render_scheduled_events(instrument, &events, total_frames, 256)
}

// ============================================================================
// Built-in Deterministic Reference Plugins (Zero-Plugin Baseline & Testbed)
// ============================================================================

/// List the built-in deterministic reference instruments and effects shipped inside `kerf-audio`.
pub fn builtin_plugin_descriptors() -> Vec<PluginDescriptor> {
    vec![
        AnalogPolySynth::build_descriptor(),
        FeltPiano::build_descriptor(),
        VintageSubBass::build_descriptor(),
        TapeChannelFx::build_descriptor(),
    ]
}

/// Instantiate a built-in reference plugin by its descriptor `id`.
pub fn instantiate_builtin(id: &str) -> Option<Box<dyn PluginInstance>> {
    match id {
        "builtin.analog_poly" => Some(Box::new(AnalogPolySynth::new())),
        "builtin.felt_piano" => Some(Box::new(FeltPiano::new())),
        "builtin.vintage_sub" => Some(Box::new(VintageSubBass::new())),
        "builtin.tape_channel" => Some(Box::new(TapeChannelFx::new())),
        _ => None,
    }
}

/// 64-parameter Virtual Analog Polysynth.
///
/// Deliberately mirrors real commercial VST3 synths (Diva/Prophet/Serum):
/// - Params `0..7` are **stiff** primary sound-shaping controls (`cutoff`, `resonance`, `attack`,
///   `decay`, `detune`, `drive`, `stereo_width`, `sub_level`).
/// - Params `8..64` are **sloppy** micro-trim / unused modulation-matrix slots with tiny or zero
///   acoustic sensitivity — providing an authentic real-world benchmark for Sloppy-Model
///   Pullback Fisher Metric dimensionality reduction in [`crate::atlas::extract_stiff_macros`].
pub struct AnalogPolySynth {
    desc: PluginDescriptor,
    params: [f32; 64],
    voices: Vec<PolyVoice>,
    svf_l: (f64, f64),
    svf_r: (f64, f64),
    pitch_bend_ratio: f64,
}

#[derive(Clone)]
struct PolyVoice {
    pitch: u8,
    freq: f64,
    tuning_ratio: f64,
    vel: f64,
    vol_scale: f64,
    phase_a: f64,
    phase_b: f64,
    phase_sub: f64,
    env: f64,
    held: bool,
    age_sec: f64,
}

impl AnalogPolySynth {
    pub fn build_descriptor() -> PluginDescriptor {
        let mut params = Vec::with_capacity(64);
        let primary = [
            ("cutoff", 0.58f32),
            ("resonance", 0.25),
            ("attack", 0.12),
            ("decay", 0.48),
            ("detune", 0.22),
            ("drive", 0.20),
            ("stereo_width", 0.55),
            ("sub_level", 0.30),
        ];
        for (i, &(name, def)) in primary.iter().enumerate() {
            params.push(PluginParamInfo {
                id: i as u32,
                name: name.to_owned(),
                default: def,
                min: 0.0,
                max: 1.0,
                discrete_steps: 0,
                group_id: 0,
                module: "Main".to_owned(),
            });
        }
        for i in 8..64 {
            let bank = 1 + ((i - 8) / 8) as u32;
            params.push(PluginParamInfo {
                id: i as u32,
                name: format!("mod_matrix_trim_{i:02}"),
                default: 0.5,
                min: 0.0,
                max: 1.0,
                discrete_steps: 0,
                group_id: bank,
                module: format!("ModMatrix/Bank{bank}"),
            });
        }
        PluginDescriptor {
            id: "builtin.analog_poly".to_owned(),
            name: "Kerf Analog Poly".to_owned(),
            vendor: "Kerf".to_owned(),
            format: PluginFormat::Builtin,
            kind: PluginKind::Instrument,
            path: None,
            tags: vec![
                "synth".to_owned(),
                "analog".to_owned(),
                "poly".to_owned(),
                "pad".to_owned(),
                "brass".to_owned(),
                "vintage".to_owned(),
            ],
            params,
            remote_pages: vec![RemoteControlPage {
                id: 0,
                name: "Main Controls".to_owned(),
                param_indices: (0..8).collect(),
            }],
        }
    }

    pub fn new() -> Self {
        let desc = Self::build_descriptor();
        let mut params = [0.5f32; 64];
        for (i, p) in desc.params.iter().enumerate() {
            params[i] = p.default;
        }
        Self {
            desc,
            params,
            voices: Vec::new(),
            svf_l: (0.0, 0.0),
            svf_r: (0.0, 0.0),
            pitch_bend_ratio: 1.0,
        }
    }

    fn compute_dsp_coeffs(&self, sr: f64, inv_sr: f64) -> (f64, f64, f64, f64, f64, f64, f64, f64) {
        // Sloppy parameters 8..64 contribute only negligible O(1e-4) micro-drift.
        let micro_trim: f64 = self.params[8..]
            .iter()
            .enumerate()
            .map(|(k, &v)| (f64::from(v) - 0.5) * 1e-4 * if k % 2 == 0 { 1.0 } else { -1.0 })
            .sum();

        let cutoff_hz = (180.0
            * (12_000.0 / 180.0f64).powf(f64::from(self.params[0]) + micro_trim))
        .clamp(80.0, 16_000.0);
        let q = 0.7 + 4.5 * f64::from(self.params[1]);
        let attack_sec = 0.002 + 0.45 * f64::from(self.params[2]).powi(2);
        let release_sec = 0.03 + 1.6 * f64::from(self.params[3]).powi(2);
        let detune_ratio = 1.0 + 0.025 * f64::from(self.params[4]);
        let drive = 1.0 + 4.0 * f64::from(self.params[5]);
        let width = f64::from(self.params[6]);
        let sub_lvl = f64::from(self.params[7]);

        let attack_step = inv_sr / attack_sec;
        let release_mul = (-inv_sr / (release_sec * 0.35)).exp();
        let f_svf = (2.0 * (PI * cutoff_hz / sr).sin()).min(1.25);
        let damp = (1.0 / q).clamp(0.12, 1.5);
        (
            attack_step,
            release_mul,
            detune_ratio,
            drive,
            width,
            sub_lvl,
            f_svf,
            damp,
        )
    }
}

impl Default for AnalogPolySynth {
    fn default() -> Self {
        Self::new()
    }
}

impl PluginInstance for AnalogPolySynth {
    fn descriptor(&self) -> &PluginDescriptor {
        &self.desc
    }

    fn get_param(&self, index: usize) -> f32 {
        self.params.get(index).copied().unwrap_or(0.0)
    }

    fn set_param(&mut self, index: usize, value: f32) {
        if let Some(slot) = self.params.get_mut(index) {
            *slot = value.clamp(0.0, 1.0);
        }
    }

    fn reset(&mut self) {
        self.voices.clear();
        self.svf_l = (0.0, 0.0);
        self.svf_r = (0.0, 0.0);
        self.pitch_bend_ratio = 1.0;
    }

    fn get_state_chunk(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + 64 * 4);
        out.extend_from_slice(b"KPL1");
        for &p in &self.params {
            out.extend_from_slice(&p.to_le_bytes());
        }
        out
    }

    fn set_state_chunk(&mut self, chunk: &[u8]) -> Result<(), String> {
        if chunk.len() != 4 + 64 * 4 || &chunk[0..4] != b"KPL1" {
            return Err("invalid AnalogPolySynth state chunk".to_owned());
        }
        for (i, slot) in self.params.iter_mut().enumerate() {
            let off = 4 + i * 4;
            let val =
                f32::from_le_bytes([chunk[off], chunk[off + 1], chunk[off + 2], chunk[off + 3]]);
            *slot = val.clamp(0.0, 1.0);
        }
        Ok(())
    }

    fn process(&mut self, events: &[PluginMidiEvent], audio_inout: &mut [f32]) {
        let sr = f64::from(RATE);
        let inv_sr = 1.0 / sr;
        let frames = audio_inout.len() / CHANNELS;
        let (
            mut attack_step,
            mut release_mul,
            mut detune_ratio,
            mut drive,
            mut width,
            mut sub_lvl,
            mut f_svf,
            mut damp,
        ) = self.compute_dsp_coeffs(sr, inv_sr);
        let mut inv_sqrt_drive = 1.0 / drive.sqrt();

        let mut ev_idx = 0usize;
        for s in 0..frames {
            while ev_idx < events.len() && events[ev_idx].sample_offset <= s {
                match events[ev_idx].kind {
                    ScheduledMidiKind::NoteOn {
                        pitch, velocity, ..
                    } => {
                        self.voices.push(PolyVoice {
                            pitch,
                            freq: midi_pitch_to_hz(pitch),
                            tuning_ratio: 1.0,
                            vel: f64::from(velocity) / 127.0,
                            vol_scale: 1.0,
                            phase_a: 0.0,
                            phase_b: 0.37,
                            phase_sub: 0.0,
                            env: 0.0,
                            held: true,
                            age_sec: 0.0,
                        });
                    }
                    ScheduledMidiKind::NoteOff { pitch, .. } => {
                        for v in &mut self.voices {
                            if v.pitch == pitch && v.held {
                                v.held = false;
                            }
                        }
                    }
                    ScheduledMidiKind::PitchBend { value, .. } => {
                        // Standard ±2 semitones pitch wheel range.
                        self.pitch_bend_ratio =
                            2.0f64.powf(f64::from(value.clamp(-1.0, 1.0)) * (2.0 / 12.0));
                    }
                    ScheduledMidiKind::Aftertouch {
                        pitch, pressure, ..
                    } => {
                        let boost = 1.0 + 0.25 * f64::from(pressure.clamp(0.0, 1.0));
                        for v in &mut self.voices {
                            if pitch.is_none_or(|p| p == v.pitch) {
                                v.vol_scale = boost;
                            }
                        }
                    }
                    ScheduledMidiKind::NoteExpression {
                        pitch,
                        tuning_semitones,
                        pressure,
                        ..
                    } => {
                        let ratio = 2.0f64.powf(f64::from(tuning_semitones) / 12.0);
                        let vol = 1.0 + 0.35 * f64::from(pressure.clamp(0.0, 1.0));
                        for v in &mut self.voices {
                            if v.pitch == pitch && v.held {
                                v.tuning_ratio = ratio;
                                v.vol_scale = vol;
                            }
                        }
                    }
                    ScheduledMidiKind::ParamAutomation { param_index, value } => {
                        if let Some(slot) = self.params.get_mut(param_index as usize) {
                            *slot = value.clamp(0.0, 1.0);
                            (
                                attack_step,
                                release_mul,
                                detune_ratio,
                                drive,
                                width,
                                sub_lvl,
                                f_svf,
                                damp,
                            ) = self.compute_dsp_coeffs(sr, inv_sr);
                            inv_sqrt_drive = 1.0 / drive.sqrt();
                        }
                    }
                    ScheduledMidiKind::ControlChange { .. }
                    | ScheduledMidiKind::ProgramChange { .. } => {}
                }
                ev_idx += 1;
            }

            let mut sum_l = 0.0;
            let mut sum_r = 0.0;
            for v in &mut self.voices {
                v.age_sec += inv_sr;
                if v.held {
                    v.env = (v.env + attack_step).min(1.0);
                } else {
                    v.env *= release_mul;
                }
                let eff_freq = v.freq * v.tuning_ratio * self.pitch_bend_ratio;
                v.phase_a += eff_freq * inv_sr;
                if v.phase_a >= 1.0 {
                    v.phase_a -= v.phase_a.floor();
                }
                v.phase_b += eff_freq * detune_ratio * inv_sr;
                if v.phase_b >= 1.0 {
                    v.phase_b -= v.phase_b.floor();
                }
                v.phase_sub += 0.5 * eff_freq * inv_sr;
                if v.phase_sub >= 1.0 {
                    v.phase_sub -= v.phase_sub.floor();
                }

                // Soft band-limited-ish dual saw + sub sine.
                let osc_a = (2.0 * v.phase_a - 1.0) * 0.65 + (TAU * v.phase_a).sin() * 0.35;
                let osc_b = (2.0 * v.phase_b - 1.0) * 0.65 + (TAU * v.phase_b).sin() * 0.35;
                let sub = (TAU * v.phase_sub).sin() * sub_lvl;

                let mid = 0.5 * (osc_a + osc_b) + sub;
                let side = 0.5 * (osc_a - osc_b) * width;
                let g = v.env * v.vel * v.vol_scale * 0.28;
                sum_l += (mid + side) * g;
                sum_r += (mid - side) * g;
            }
            self.voices.retain(|v| v.held || v.env > 1e-4);

            // Stereo resonant SVF lowpass + analog saturation.
            let hl = sum_l - self.svf_l.0 - damp * self.svf_l.1;
            self.svf_l.1 += f_svf * hl;
            self.svf_l.0 += f_svf * self.svf_l.1;

            let hr = sum_r - self.svf_r.0 - damp * self.svf_r.1;
            self.svf_r.1 += f_svf * hr;
            self.svf_r.0 += f_svf * self.svf_r.1;

            let out_l = (self.svf_l.0 * drive).tanh() * inv_sqrt_drive;
            let out_r = (self.svf_r.0 * drive).tanh() * inv_sqrt_drive;
            audio_inout[s * CHANNELS] += out_l as f32;
            audio_inout[s * CHANNELS + 1] += out_r as f32;
        }
    }
}

/// Warm modal upright felt piano reference instrument (`builtin.felt_piano`).
pub struct FeltPiano {
    desc: PluginDescriptor,
    params: [f32; 5], // warmth, felt_damp, decay, stereo_image, hammer_click
    voices: Vec<PianoVoice>,
    pitch_bend_ratio: f64,
}

#[derive(Clone)]
struct PianoPhasor {
    re: f64,
    im: f64,
    step_re: f64,
    step_im: f64,
}

impl PianoPhasor {
    fn new(freq_hz: f64, tau_sec: f64, inv_sr: f64) -> Self {
        let r = (-inv_sr / tau_sec.max(1e-4)).exp();
        let (s, c) = (TAU * freq_hz * inv_sr).sin_cos();
        Self {
            re: 1.0,
            im: 0.0,
            step_re: r * c,
            step_im: r * s,
        }
    }

    fn retune(&mut self, freq_hz: f64, tau_sec: f64, inv_sr: f64) {
        let r = (-inv_sr / tau_sec.max(1e-4)).exp();
        let (s, c) = (TAU * freq_hz * inv_sr).sin_cos();
        self.step_re = r * c;
        self.step_im = r * s;
    }

    #[inline]
    fn step(&mut self) -> f64 {
        let out = self.im;
        let nr = self.re * self.step_re - self.im * self.step_im;
        let ni = self.re * self.step_im + self.im * self.step_re;
        self.re = nr;
        self.im = ni;
        out
    }
}

struct PianoVoice {
    pitch: u8,
    base_freq: f64,
    tuning_ratio: f64,
    vel: f64,
    vol_scale: f64,
    t: f64,
    held: bool,
    rel_gain: f64,
    p1: PianoPhasor,
    p2: PianoPhasor,
    p3: PianoPhasor,
    thump: PianoPhasor,
    pan_l: f64,
    pan_r: f64,
}

impl FeltPiano {
    pub fn build_descriptor() -> PluginDescriptor {
        let defs = [
            ("warmth", 0.72f32),
            ("felt_damp", 0.65),
            ("decay", 0.55),
            ("stereo_image", 0.50),
            ("hammer_click", 0.22),
        ];
        PluginDescriptor {
            id: "builtin.felt_piano".to_owned(),
            name: "Kerf Felt Piano".to_owned(),
            vendor: "Kerf".to_owned(),
            format: PluginFormat::Builtin,
            kind: PluginKind::Instrument,
            path: None,
            tags: vec![
                "piano".to_owned(),
                "felt".to_owned(),
                "keys".to_owned(),
                "warm".to_owned(),
                "acoustic".to_owned(),
                "vintage".to_owned(),
            ],
            params: defs
                .iter()
                .enumerate()
                .map(|(i, &(name, default))| PluginParamInfo {
                    id: i as u32,
                    name: name.to_owned(),
                    default,
                    min: 0.0,
                    max: 1.0,
                    discrete_steps: 0,
                    group_id: 0,
                    module: "Piano".to_owned(),
                })
                .collect(),
            remote_pages: vec![RemoteControlPage {
                id: 0,
                name: "Piano".to_owned(),
                param_indices: (0..5).collect(),
            }],
        }
    }

    pub fn new() -> Self {
        let desc = Self::build_descriptor();
        Self {
            desc,
            params: [0.72, 0.65, 0.55, 0.50, 0.22],
            voices: Vec::new(),
            pitch_bend_ratio: 1.0,
        }
    }
}

impl Default for FeltPiano {
    fn default() -> Self {
        Self::new()
    }
}

impl PluginInstance for FeltPiano {
    fn descriptor(&self) -> &PluginDescriptor {
        &self.desc
    }
    fn get_param(&self, index: usize) -> f32 {
        self.params.get(index).copied().unwrap_or(0.0)
    }
    fn set_param(&mut self, index: usize, value: f32) {
        if let Some(p) = self.params.get_mut(index) {
            *p = value.clamp(0.0, 1.0);
        }
    }
    fn reset(&mut self) {
        self.voices.clear();
        self.pitch_bend_ratio = 1.0;
    }
    fn get_state_chunk(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + 20);
        out.extend_from_slice(b"KFP1");
        for &p in &self.params {
            out.extend_from_slice(&p.to_le_bytes());
        }
        out
    }
    fn set_state_chunk(&mut self, chunk: &[u8]) -> Result<(), String> {
        if chunk.len() != 24 || &chunk[0..4] != b"KFP1" {
            return Err("invalid FeltPiano state chunk".to_owned());
        }
        for (i, slot) in self.params.iter_mut().enumerate() {
            let off = 4 + i * 4;
            *slot =
                f32::from_le_bytes([chunk[off], chunk[off + 1], chunk[off + 2], chunk[off + 3]])
                    .clamp(0.0, 1.0);
        }
        Ok(())
    }
    fn process(&mut self, events: &[PluginMidiEvent], audio_inout: &mut [f32]) {
        let sr = f64::from(RATE);
        let inv_sr = 1.0 / sr;
        let frames = audio_inout.len() / CHANNELS;
        let mut warmth = f64::from(self.params[0]);
        let mut damp = f64::from(self.params[1]);
        let mut decay_s = 0.5 + 3.0 * f64::from(self.params[2]);
        let mut width = f64::from(self.params[3]);
        let mut hammer = f64::from(self.params[4]);
        let rel_mul = (-inv_sr / 0.08).exp();

        let mut g1 = 0.75 + 0.25 * warmth;
        let mut g2 = 0.38 * (1.0 - 0.45 * damp);
        let mut g3 = 0.16 * (1.0 - 0.65 * damp);

        let mut ev_idx = 0usize;
        for s in 0..frames {
            while ev_idx < events.len() && events[ev_idx].sample_offset <= s {
                match events[ev_idx].kind {
                    ScheduledMidiKind::NoteOn {
                        pitch, velocity, ..
                    } => {
                        let base_freq = midi_pitch_to_hz(pitch);
                        let eff = base_freq * self.pitch_bend_ratio;
                        let pan =
                            ((f64::from(pitch) - 60.0) / 36.0).clamp(-1.0, 1.0) * width * 0.65;
                        let angle = 0.25 * PI * (pan + 1.0);
                        let (pan_r, pan_l) = angle.sin_cos();
                        self.voices.push(PianoVoice {
                            pitch,
                            base_freq,
                            tuning_ratio: 1.0,
                            vel: f64::from(velocity) / 127.0,
                            vol_scale: 1.0,
                            t: 0.0,
                            held: true,
                            rel_gain: 1.0,
                            p1: PianoPhasor::new(eff, decay_s, inv_sr),
                            p2: PianoPhasor::new(
                                2.0 * eff * 1.0006,
                                decay_s * (0.45 - 0.25 * damp),
                                inv_sr,
                            ),
                            p3: PianoPhasor::new(
                                3.0 * eff * 1.0018,
                                decay_s * (0.18 - 0.10 * damp),
                                inv_sr,
                            ),
                            thump: PianoPhasor::new(180.0, 0.007, inv_sr),
                            pan_l,
                            pan_r,
                        });
                    }
                    ScheduledMidiKind::NoteOff { pitch, .. } => {
                        for v in &mut self.voices {
                            if v.pitch == pitch && v.held {
                                v.held = false;
                            }
                        }
                    }
                    ScheduledMidiKind::PitchBend { value, .. } => {
                        self.pitch_bend_ratio =
                            2.0f64.powf(f64::from(value.clamp(-1.0, 1.0)) * (2.0 / 12.0));
                        for v in &mut self.voices {
                            let eff = v.base_freq * v.tuning_ratio * self.pitch_bend_ratio;
                            v.p1.retune(eff, decay_s, inv_sr);
                            v.p2.retune(2.0 * eff * 1.0006, decay_s * (0.45 - 0.25 * damp), inv_sr);
                            v.p3.retune(3.0 * eff * 1.0018, decay_s * (0.18 - 0.10 * damp), inv_sr);
                        }
                    }
                    ScheduledMidiKind::NoteExpression {
                        pitch,
                        tuning_semitones,
                        pressure,
                        ..
                    } => {
                        let ratio = 2.0f64.powf(f64::from(tuning_semitones) / 12.0);
                        let vol = 1.0 + 0.35 * f64::from(pressure.clamp(0.0, 1.0));
                        for v in &mut self.voices {
                            if v.pitch == pitch && v.held {
                                v.tuning_ratio = ratio;
                                v.vol_scale = vol;
                                let eff = v.base_freq * v.tuning_ratio * self.pitch_bend_ratio;
                                v.p1.retune(eff, decay_s, inv_sr);
                                v.p2.retune(
                                    2.0 * eff * 1.0006,
                                    decay_s * (0.45 - 0.25 * damp),
                                    inv_sr,
                                );
                                v.p3.retune(
                                    3.0 * eff * 1.0018,
                                    decay_s * (0.18 - 0.10 * damp),
                                    inv_sr,
                                );
                            }
                        }
                    }
                    ScheduledMidiKind::ParamAutomation { param_index, value } => {
                        if let Some(p) = self.params.get_mut(param_index as usize) {
                            *p = value.clamp(0.0, 1.0);
                            warmth = f64::from(self.params[0]);
                            damp = f64::from(self.params[1]);
                            decay_s = 0.5 + 3.0 * f64::from(self.params[2]);
                            width = f64::from(self.params[3]);
                            hammer = f64::from(self.params[4]);
                            g1 = 0.75 + 0.25 * warmth;
                            g2 = 0.38 * (1.0 - 0.45 * damp);
                            g3 = 0.16 * (1.0 - 0.65 * damp);
                        }
                    }
                    ScheduledMidiKind::Aftertouch {
                        pitch, pressure, ..
                    } => {
                        let boost = 1.0 + 0.2 * f64::from(pressure.clamp(0.0, 1.0));
                        for v in &mut self.voices {
                            if pitch.is_none_or(|p| p == v.pitch) {
                                v.vol_scale = boost;
                            }
                        }
                    }
                    ScheduledMidiKind::ControlChange { .. }
                    | ScheduledMidiKind::ProgramChange { .. } => {}
                }
                ev_idx += 1;
            }
            let mut l = 0.0;
            let mut r = 0.0;
            for v in &mut self.voices {
                if !v.held {
                    v.rel_gain *= rel_mul;
                }
                v.t += inv_sr;
                let body = v.p1.step() * g1 + v.p2.step() * g2 + v.p3.step() * g3;
                let thump = hammer * v.thump.step() * 0.25;
                let sig = (body + thump) * v.vel * v.vol_scale * v.rel_gain * 0.35;
                l += sig * v.pan_l;
                r += sig * v.pan_r;
            }
            self.voices
                .retain(|v| v.rel_gain > 1e-4 && v.t < decay_s * 5.0);
            audio_inout[s * CHANNELS] += l as f32;
            audio_inout[s * CHANNELS + 1] += r as f32;
        }
    }
}

/// Deep vintage analog sub/808 bass instrument (`builtin.vintage_sub`).
pub struct VintageSubBass {
    desc: PluginDescriptor,
    params: [f32; 4], // saturation, glide, decay, octave_harm
    phase_re: f64,
    phase_im: f64,
    freq: f64,
    target_freq: f64,
    pitch_bend_ratio: f64,
    env: f64,
    held: bool,
    vel: f64,
    sample_count: u32,
}

impl VintageSubBass {
    pub fn build_descriptor() -> PluginDescriptor {
        let defs = [
            ("saturation", 0.35f32),
            ("glide", 0.15),
            ("decay", 0.55),
            ("octave_harm", 0.25),
        ];
        PluginDescriptor {
            id: "builtin.vintage_sub".to_owned(),
            name: "Kerf Vintage Sub".to_owned(),
            vendor: "Kerf".to_owned(),
            format: PluginFormat::Builtin,
            kind: PluginKind::Instrument,
            path: None,
            tags: vec![
                "bass".to_owned(),
                "sub".to_owned(),
                "808".to_owned(),
                "analog".to_owned(),
                "dark".to_owned(),
            ],
            params: defs
                .iter()
                .enumerate()
                .map(|(i, &(name, default))| PluginParamInfo {
                    id: i as u32,
                    name: name.to_owned(),
                    default,
                    min: 0.0,
                    max: 1.0,
                    discrete_steps: 0,
                    group_id: 0,
                    module: "Sub".to_owned(),
                })
                .collect(),
            remote_pages: vec![RemoteControlPage {
                id: 0,
                name: "Sub".to_owned(),
                param_indices: (0..4).collect(),
            }],
        }
    }

    pub fn new() -> Self {
        Self {
            desc: Self::build_descriptor(),
            params: [0.35, 0.15, 0.55, 0.25],
            phase_re: 1.0,
            phase_im: 0.0,
            freq: 55.0,
            target_freq: 55.0,
            pitch_bend_ratio: 1.0,
            env: 0.0,
            held: false,
            vel: 0.0,
            sample_count: 0,
        }
    }
}

impl Default for VintageSubBass {
    fn default() -> Self {
        Self::new()
    }
}

impl PluginInstance for VintageSubBass {
    fn descriptor(&self) -> &PluginDescriptor {
        &self.desc
    }
    fn get_param(&self, index: usize) -> f32 {
        self.params.get(index).copied().unwrap_or(0.0)
    }
    fn set_param(&mut self, index: usize, value: f32) {
        if let Some(p) = self.params.get_mut(index) {
            *p = value.clamp(0.0, 1.0);
        }
    }
    fn reset(&mut self) {
        self.phase_re = 1.0;
        self.phase_im = 0.0;
        self.pitch_bend_ratio = 1.0;
        self.env = 0.0;
        self.held = false;
        self.sample_count = 0;
    }
    fn get_state_chunk(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(20);
        out.extend_from_slice(b"KSB1");
        for &p in &self.params {
            out.extend_from_slice(&p.to_le_bytes());
        }
        out
    }
    fn set_state_chunk(&mut self, chunk: &[u8]) -> Result<(), String> {
        if chunk.len() != 20 || &chunk[0..4] != b"KSB1" {
            return Err("invalid VintageSubBass state chunk".to_owned());
        }
        for (i, slot) in self.params.iter_mut().enumerate() {
            let off = 4 + i * 4;
            *slot =
                f32::from_le_bytes([chunk[off], chunk[off + 1], chunk[off + 2], chunk[off + 3]])
                    .clamp(0.0, 1.0);
        }
        Ok(())
    }
    fn process(&mut self, events: &[PluginMidiEvent], audio_inout: &mut [f32]) {
        let sr = f64::from(RATE);
        let inv_sr = 1.0 / sr;
        let frames = audio_inout.len() / CHANNELS;
        let mut drive = 1.0 + 3.5 * f64::from(self.params[0]);
        let mut inv_sqrt_drive = 1.0 / drive.sqrt();
        let mut glide_alpha = 1.0 - (-inv_sr / (0.002 + 0.12 * f64::from(self.params[1]))).exp();
        let mut rel_mul = (-inv_sr / (0.04 + 0.55 * f64::from(self.params[2]))).exp();
        let mut harm = f64::from(self.params[3]);

        let mut ev_idx = 0usize;
        let mut step_re = 1.0;
        let mut step_im = 0.0;
        let mut freq_dirty = true;
        for s in 0..frames {
            while ev_idx < events.len() && events[ev_idx].sample_offset <= s {
                match events[ev_idx].kind {
                    ScheduledMidiKind::NoteOn {
                        pitch, velocity, ..
                    } => {
                        self.target_freq = midi_pitch_to_hz(pitch);
                        if !self.held {
                            self.freq = self.target_freq;
                        }
                        self.vel = f64::from(velocity) / 127.0;
                        self.held = true;
                        self.env = 1.0;
                        freq_dirty = true;
                    }
                    ScheduledMidiKind::NoteOff { .. } => {
                        self.held = false;
                    }
                    ScheduledMidiKind::PitchBend { value, .. } => {
                        self.pitch_bend_ratio =
                            2.0f64.powf(f64::from(value.clamp(-1.0, 1.0)) * (2.0 / 12.0));
                        freq_dirty = true;
                    }
                    ScheduledMidiKind::NoteExpression {
                        pitch,
                        tuning_semitones,
                        ..
                    } => {
                        self.target_freq =
                            midi_pitch_f64_to_hz(f64::from(pitch) + f64::from(tuning_semitones));
                        freq_dirty = true;
                    }
                    ScheduledMidiKind::ParamAutomation { param_index, value } => {
                        if let Some(p) = self.params.get_mut(param_index as usize) {
                            *p = value.clamp(0.0, 1.0);
                            drive = 1.0 + 3.5 * f64::from(self.params[0]);
                            inv_sqrt_drive = 1.0 / drive.sqrt();
                            glide_alpha =
                                1.0 - (-inv_sr / (0.002 + 0.12 * f64::from(self.params[1]))).exp();
                            rel_mul = (-inv_sr / (0.04 + 0.55 * f64::from(self.params[2]))).exp();
                            harm = f64::from(self.params[3]);
                        }
                    }
                    ScheduledMidiKind::ControlChange { .. }
                    | ScheduledMidiKind::Aftertouch { .. }
                    | ScheduledMidiKind::ProgramChange { .. } => {}
                }
                ev_idx += 1;
            }
            let diff = self.target_freq - self.freq;
            if diff.abs() > 1e-4 {
                self.freq += diff * glide_alpha;
                freq_dirty = true;
            }
            if freq_dirty {
                let (si, co) = (TAU * self.freq * self.pitch_bend_ratio * inv_sr).sin_cos();
                step_re = co;
                step_im = si;
                freq_dirty = false;
            }
            if !self.held {
                self.env *= rel_mul;
            }
            let nr = self.phase_re * step_re - self.phase_im * step_im;
            let ni = self.phase_re * step_im + self.phase_im * step_re;
            self.phase_re = nr;
            self.phase_im = ni;
            self.sample_count = self.sample_count.wrapping_add(1);
            if self.sample_count & 63 == 0 {
                let inv_mag = (self.phase_re * self.phase_re + self.phase_im * self.phase_im)
                    .sqrt()
                    .recip();
                self.phase_re *= inv_mag;
                self.phase_im *= inv_mag;
            }
            // Exact sin(theta) + harm * sin(2*theta) = im + harm * 2*im*re.
            let raw = self.phase_im + harm * (2.0 * self.phase_im * self.phase_re);
            let sig = ((raw * drive).tanh() * inv_sqrt_drive * self.env * self.vel * 0.55) as f32;
            audio_inout[s * CHANNELS] += sig;
            audio_inout[s * CHANNELS + 1] += sig;
        }
    }
}

/// Nonlinear Analog Tape Channel FX (`builtin.tape_channel`):
/// asymmetric even+odd harmonic tape saturation, low/high tilt EQ, optical compressor, stereo
/// width control, and short Schroeder-style room tail. Ideal testbed for Farina ESS operator
/// identification ([`crate::atlas::probe_fx_operator`]).
pub struct TapeChannelFx {
    desc: PluginDescriptor,
    params: [f32; 6], // drive, asymmetry, tone_tilt, comp_amount, room_mix, stereo_width
    lp_l: f64,
    lp_r: f64,
    env_det: f64,
    comb_l: Vec<f64>,
    comb_r: Vec<f64>,
    comb_pos_l: usize,
    comb_pos_r: usize,
}

impl TapeChannelFx {
    pub fn build_descriptor() -> PluginDescriptor {
        let defs = [
            ("drive", 0.35f32),
            ("asymmetry", 0.25),
            ("tone_tilt", 0.50),
            ("comp_amount", 0.30),
            ("room_mix", 0.15),
            ("stereo_width", 0.50),
        ];
        PluginDescriptor {
            id: "builtin.tape_channel".to_owned(),
            name: "Kerf Tape Channel".to_owned(),
            vendor: "Kerf".to_owned(),
            format: PluginFormat::Builtin,
            kind: PluginKind::Effect,
            path: None,
            tags: vec![
                "tape".to_owned(),
                "saturation".to_owned(),
                "warm".to_owned(),
                "vintage".to_owned(),
                "comp".to_owned(),
                "reverb".to_owned(),
            ],
            params: defs
                .iter()
                .enumerate()
                .map(|(i, &(name, default))| PluginParamInfo {
                    id: i as u32,
                    name: name.to_owned(),
                    default,
                    min: 0.0,
                    max: 1.0,
                    discrete_steps: 0,
                    group_id: 0,
                    module: "Tape".to_owned(),
                })
                .collect(),
            remote_pages: vec![RemoteControlPage {
                id: 0,
                name: "Tape Channel".to_owned(),
                param_indices: (0..6).collect(),
            }],
        }
    }

    pub fn new() -> Self {
        Self {
            desc: Self::build_descriptor(),
            params: [0.35, 0.25, 0.50, 0.30, 0.15, 0.50],
            lp_l: 0.0,
            lp_r: 0.0,
            env_det: 0.0,
            comb_l: vec![0.0; 1487],
            comb_r: vec![0.0; 1621],
            comb_pos_l: 0,
            comb_pos_r: 0,
        }
    }
}

impl Default for TapeChannelFx {
    fn default() -> Self {
        Self::new()
    }
}

impl PluginInstance for TapeChannelFx {
    fn descriptor(&self) -> &PluginDescriptor {
        &self.desc
    }
    fn get_param(&self, index: usize) -> f32 {
        self.params.get(index).copied().unwrap_or(0.0)
    }
    fn set_param(&mut self, index: usize, value: f32) {
        if let Some(p) = self.params.get_mut(index) {
            *p = value.clamp(0.0, 1.0);
        }
    }
    fn reset(&mut self) {
        self.lp_l = 0.0;
        self.lp_r = 0.0;
        self.env_det = 0.0;
        self.comb_l.fill(0.0);
        self.comb_r.fill(0.0);
        self.comb_pos_l = 0;
        self.comb_pos_r = 0;
    }
    fn get_state_chunk(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(28);
        out.extend_from_slice(b"KTC1");
        for &p in &self.params {
            out.extend_from_slice(&p.to_le_bytes());
        }
        out
    }
    fn set_state_chunk(&mut self, chunk: &[u8]) -> Result<(), String> {
        if chunk.len() != 28 || &chunk[0..4] != b"KTC1" {
            return Err("invalid TapeChannelFx state chunk".to_owned());
        }
        for (i, slot) in self.params.iter_mut().enumerate() {
            let off = 4 + i * 4;
            *slot =
                f32::from_le_bytes([chunk[off], chunk[off + 1], chunk[off + 2], chunk[off + 3]])
                    .clamp(0.0, 1.0);
        }
        Ok(())
    }
    fn process(&mut self, events: &[PluginMidiEvent], audio_inout: &mut [f32]) {
        let frames = audio_inout.len() / CHANNELS;
        let mut drive = 1.0 + 4.0 * f64::from(self.params[0]);
        let mut inv_drive_norm = 1.0 / drive.powf(0.72);
        let mut asym = 0.35 * f64::from(self.params[1]);
        let mut tilt = (f64::from(self.params[2]) - 0.5) * 2.0; // -1 dark .. +1 bright
        let mut low_g = 1.0 - 0.45 * tilt;
        let mut hi_g = 1.0 + 0.65 * tilt;
        let mut comp = f64::from(self.params[3]);
        let mut comp_exp = 1.0 / (1.0 + 7.0 * comp) - 1.0;
        let mut room = f64::from(self.params[4]);
        let mut width = 2.0 * f64::from(self.params[5]); // 0 mono .. 1 neutral .. 2 wide

        let alpha_lp = 0.14;
        let thresh = 0.25;
        let inv_thresh = 1.0 / thresh;
        let mut ev_idx = 0usize;

        for s in 0..frames {
            while ev_idx < events.len() && events[ev_idx].sample_offset <= s {
                if let ScheduledMidiKind::ParamAutomation { param_index, value } =
                    events[ev_idx].kind
                    && let Some(slot) = self.params.get_mut(param_index as usize)
                {
                    *slot = value.clamp(0.0, 1.0);
                    drive = 1.0 + 4.0 * f64::from(self.params[0]);
                    inv_drive_norm = 1.0 / drive.powf(0.72);
                    asym = 0.35 * f64::from(self.params[1]);
                    tilt = (f64::from(self.params[2]) - 0.5) * 2.0;
                    low_g = 1.0 - 0.45 * tilt;
                    hi_g = 1.0 + 0.65 * tilt;
                    comp = f64::from(self.params[3]);
                    comp_exp = 1.0 / (1.0 + 7.0 * comp) - 1.0;
                    room = f64::from(self.params[4]);
                    width = 2.0 * f64::from(self.params[5]);
                }
                ev_idx += 1;
            }

            let mut l = f64::from(audio_inout[s * CHANNELS]);
            let mut r = f64::from(audio_inout[s * CHANNELS + 1]);

            // 1. Optical envelope follower & smooth compression.
            let peak = l.abs().max(r.abs());
            let coeff = if peak > self.env_det { 0.015 } else { 0.0008 };
            self.env_det += (peak - self.env_det) * coeff;
            let gain_red = if comp > 1e-4 && self.env_det > thresh {
                (self.env_det * inv_thresh).powf(comp_exp)
            } else {
                1.0
            };
            l *= gain_red;
            r *= gain_red;

            // 2. Asymmetric tape saturation (produces measurable 2nd even + 3rd odd harmonics).
            if drive > 1.001 || asym > 1e-4 {
                let dl = l * drive;
                let dr = r * drive;
                l = (dl + asym * dl * dl).tanh() * inv_drive_norm;
                r = (dr + asym * dr * dr).tanh() * inv_drive_norm;
            }

            // 3. Tone tilt shelf (splits low vs high around ~1.1 kHz).
            self.lp_l += (l - self.lp_l) * alpha_lp;
            self.lp_r += (r - self.lp_r) * alpha_lp;
            let hi_l = l - self.lp_l;
            let hi_r = r - self.lp_r;
            l = self.lp_l * low_g + hi_l * hi_g;
            r = self.lp_r * low_g + hi_r * hi_g;

            // 4. Mid-Side stereo width.
            let mid = 0.5 * (l + r);
            let side = 0.5 * (l - r) * width;
            l = mid + side;
            r = mid - side;

            // 5. Short stereo comb room tail.
            if room > 1e-4 {
                let dl = self.comb_l[self.comb_pos_l];
                let dr = self.comb_r[self.comb_pos_r];
                self.comb_l[self.comb_pos_l] = l + 0.72 * dl;
                self.comb_r[self.comb_pos_r] = r + 0.74 * dr;
                self.comb_pos_l += 1;
                if self.comb_pos_l == self.comb_l.len() {
                    self.comb_pos_l = 0;
                }
                self.comb_pos_r += 1;
                if self.comb_pos_r == self.comb_r.len() {
                    self.comb_pos_r = 0;
                }
                l = (1.0 - room) * l + room * dl;
                r = (1.0 - room) * r + room * dr;
            }

            audio_inout[s * CHANNELS] = l as f32;
            audio_inout[s * CHANNELS + 1] = r as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::midi::{MidiNote, MidiParamAutomation, MidiPitchBend, TempoMap};

    #[test]
    fn kerfpatch_state_chunk_round_trips_exact_audio_output() {
        let mut synth = AnalogPolySynth::new();
        synth.set_param(0, 0.85); // bright cutoff
        synth.set_param(5, 0.70); // warm drive
        let patch = KerfPatch::snap(
            &synth,
            "patch.juno_lead",
            "Warm Juno Lead",
            vec!["analog".to_owned(), "lead".to_owned()],
        );

        let clip = MidiClip {
            name: "probe".to_owned(),
            tempo_map: TempoMap::constant(120.0),
            notes: vec![MidiNote {
                beat: 0.0,
                duration_beats: 0.5,
                pitch: 60,
                velocity: 100,
                channel: 0,
            }],
            ..MidiClip::default()
        };
        let expected = render_midi_clip(&mut synth, &clip, 0.25);

        let mut fresh = AnalogPolySynth::new();
        patch.restore_into(&mut fresh).expect("restore state chunk");
        let restored = render_midi_clip(&mut fresh, &clip, 0.25);
        assert_eq!(
            expected, restored,
            "restored patch must render bit-identical audio"
        );
    }

    #[test]
    fn expressive_pitch_bend_and_param_automation_change_rendered_audio() {
        let base_clip = MidiClip {
            name: "base".to_owned(),
            tempo_map: TempoMap::constant(120.0),
            notes: vec![MidiNote {
                beat: 0.0,
                duration_beats: 0.5,
                pitch: 60,
                velocity: 100,
                channel: 0,
            }],
            ..MidiClip::default()
        };
        let mut expressive_clip = base_clip.clone();
        expressive_clip.pitch_bends.push(MidiPitchBend {
            beat: 0.1,
            value: 0.8,
            channel: 0,
        });
        expressive_clip.param_automation.push(MidiParamAutomation {
            beat: 0.1,
            param_index: 0,
            value: 0.95,
        });

        let mut s1 = AnalogPolySynth::new();
        let pcm_base = render_midi_clip(&mut s1, &base_clip, 0.15);
        let mut s2 = AnalogPolySynth::new();
        let pcm_expr = render_midi_clip(&mut s2, &expressive_clip, 0.15);
        let diff: f32 = pcm_base
            .iter()
            .zip(pcm_expr.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(
            diff > 50.0,
            "pitch bend + cutoff automation must audibly alter synth output (diff={diff})"
        );
    }
}
