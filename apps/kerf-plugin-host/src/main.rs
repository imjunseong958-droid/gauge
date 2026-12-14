//! Crash-isolated native CLAP 1.2 / VST3 / NKS out-of-process audio plugin host binary
//! (`kerf-plugin-host`).
//!
//! Speaks BOTH:
//! - `kerf-plugin-host-shm-v2`: zero-copy `mmap` binary shared-memory ring + 1-byte stdin/stdout
//!   doorbell (`b'!'` -> `b'!'`) for real-time audio blocks, MIDI/MPE events, and parameters.
//! - `kerf-plugin-host-v1`: newline-delimited JSON control & fallback wire protocol.

mod clap_abi;
mod dynlib;
mod nks;
mod shm;
mod vst3_abi;

use base64::Engine as _;
use clap_abi::{discover_clap_presets, ClapPluginHost};
use kerf_audio::midi::ScheduledMidiKind;
use kerf_audio::plugin::{instantiate_builtin, PluginInstance, PluginMidiEvent, PluginPresetMeta};
use kerf_audio::plugin_bridge::shm_layout;
use kerf_audio::{CHANNELS, RATE};
use serde_json::{json, Value};
use shm::ShmWorkerView;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::Path;
use vst3_abi::Vst3PluginHost;

enum LoadedPlugin {
    Clap(ClapPluginHost),
    Vst3(Vst3PluginHost),
    Builtin(Box<dyn PluginInstance>),
}

impl LoadedPlugin {
    fn as_instance(&self) -> &dyn PluginInstance {
        match self {
            Self::Clap(p) => p,
            Self::Vst3(p) => p,
            Self::Builtin(p) => p.as_ref(),
        }
    }

    fn as_instance_mut(&mut self) -> &mut dyn PluginInstance {
        match self {
            Self::Clap(p) => p,
            Self::Vst3(p) => p,
            Self::Builtin(p) => p.as_mut(),
        }
    }
}

fn main() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();

    let mut active: Option<LoadedPlugin> = None;
    let mut shm_view: Option<ShmWorkerView> = None;
    let mut events_buf: Vec<PluginMidiEvent> = Vec::with_capacity(256);
    let mut params_buf: Vec<f32> = Vec::with_capacity(256);
    let mut audio_buf: Vec<f32> = Vec::with_capacity(4096);

    loop {
        let mut first = [0u8; 1];
        match reader.read_exact(&mut first) {
            Ok(()) => {}
            Err(_) => break, // Parent closed stdin -> exit cleanly.
        }

        // Fast zero-copy SHM-v2 binary doorbell (`b'!'`).
        if first[0] == shm_layout::DOORBELL_BYTE {
            let ok = handle_shm_command(
                &mut active,
                &mut shm_view,
                &mut events_buf,
                &mut params_buf,
                &mut audio_buf,
            );
            let reply = if ok {
                shm_layout::DOORBELL_BYTE
            } else {
                shm_layout::DOORBELL_ERR
            };
            if writer.write_all(&[reply]).is_err() || writer.flush().is_err() {
                break;
            }
            continue;
        }

        // Skip stray whitespace / newlines between JSON frames.
        if first[0].is_ascii_whitespace() {
            continue;
        }

        // JSON control frame starting with `first[0]`.
        let mut line_bytes = vec![first[0]];
        if reader.read_until(b'\n', &mut line_bytes).is_err() {
            break;
        }
        let line = String::from_utf8_lossy(&line_bytes);
        let req: Value = match serde_json::from_str(line.trim()) {
            Ok(v) => v,
            Err(e) => {
                let _ = write_json(
                    &mut writer,
                    &json!({ "ok": false, "error": format!("invalid JSON: {e}") }),
                );
                continue;
            }
        };

        let cmd = req.get("cmd").and_then(Value::as_str).unwrap_or("");
        if cmd == "shutdown" {
            let _ = write_json(&mut writer, &json!({ "ok": true }));
            break;
        }

        let resp = handle_json_command(&req, cmd, &mut active, &mut shm_view);
        if write_json(&mut writer, &resp).is_err() {
            break;
        }
    }
}

fn handle_shm_command(
    active: &mut Option<LoadedPlugin>,
    shm_view: &mut Option<ShmWorkerView>,
    events_buf: &mut Vec<PluginMidiEvent>,
    params_buf: &mut Vec<f32>,
    audio_buf: &mut Vec<f32>,
) -> bool {
    let (Some(plugin), Some(shm)) = (active.as_mut(), shm_view.as_mut()) else {
        return false;
    };
    let Ok(hdr) = shm.read_header() else {
        return false;
    };
    match hdr.cmd {
        shm_layout::CMD_PROCESS => {
            if shm.read_events(hdr.event_count, events_buf).is_err() {
                return false;
            }
            if shm.read_audio(hdr.frames, audio_buf).is_err() {
                return false;
            }
            plugin.as_instance_mut().process(events_buf, audio_buf);
            shm.write_audio(audio_buf).is_ok()
        }
        shm_layout::CMD_SET_PARAM => {
            plugin
                .as_instance_mut()
                .set_param(hdr.param_index, hdr.param_value);
            true
        }
        shm_layout::CMD_SET_ALL_PARAMS => {
            if shm.read_params(hdr.param_count, params_buf).is_err() {
                return false;
            }
            plugin.as_instance_mut().set_all_params(params_buf);
            true
        }
        shm_layout::CMD_RESET => {
            plugin.as_instance_mut().reset();
            true
        }
        _ => false,
    }
}

fn handle_json_command(
    req: &Value,
    cmd: &str,
    active: &mut Option<LoadedPlugin>,
    shm_view: &mut Option<ShmWorkerView>,
) -> Value {
    match cmd {
        "load" => {
            let plugin_id = req.get("plugin_id").and_then(Value::as_str).unwrap_or("");
            let plugin_path = req.get("plugin_path").and_then(Value::as_str);
            let sample_rate = req
                .get("sample_rate")
                .and_then(Value::as_u64)
                .unwrap_or(u64::from(RATE)) as u32;

            let loaded = match load_plugin(plugin_id, plugin_path, sample_rate) {
                Ok(p) => p,
                Err(e) => return json!({ "ok": false, "error": e }),
            };

            let mut shm_ok = false;
            if let (Some(shm_path), Some(shm_bytes)) = (
                req.get("shm_path").and_then(Value::as_str),
                req.get("shm_bytes").and_then(Value::as_u64),
            ) && let Ok(view) = ShmWorkerView::open(Path::new(shm_path), shm_bytes as usize)
            {
                *shm_view = Some(view);
                shm_ok = true;
            }

            let inst = loaded.as_instance();
            let desc = inst.descriptor().clone();
            let latency = inst.latency_samples();
            let params = inst.all_params();
            *active = Some(loaded);
            json!({
                "ok": true,
                "shm": shm_ok,
                "descriptor": desc,
                "latency": latency,
                "params": params,
            })
        }
        "discover_presets" => {
            let Some(path_str) = req.get("plugin_path").and_then(Value::as_str) else {
                return json!({ "ok": false, "error": "missing `plugin_path`" });
            };
            match discover_presets_for_path(Path::new(path_str)) {
                Ok(presets) => json!({ "ok": true, "presets": presets }),
                Err(e) => json!({ "ok": false, "error": e }),
            }
        }
        "load_preset" => {
            let Some(plugin) = active.as_mut() else {
                return json!({ "ok": false, "error": "no plugin loaded" });
            };
            let loc_kind = req
                .get("location_kind")
                .and_then(Value::as_str)
                .unwrap_or("file");
            let location = req.get("location").and_then(Value::as_str).unwrap_or("");
            let load_key = req.get("load_key").and_then(Value::as_str);
            match plugin {
                LoadedPlugin::Clap(c) => match c.load_preset(loc_kind, location, load_key) {
                    Ok(params) => json!({ "ok": true, "params": params }),
                    Err(e) => json!({ "ok": false, "error": e }),
                },
                LoadedPlugin::Vst3(v) => match v.load_vstpreset_file(Path::new(location)) {
                    Ok(()) => json!({ "ok": true, "params": v.all_params() }),
                    Err(e) => json!({ "ok": false, "error": e }),
                },
                LoadedPlugin::Builtin(_) => {
                    json!({ "ok": false, "error": "builtin plugins do not use external presets" })
                }
            }
        }
        "set_param" => {
            let Some(plugin) = active.as_mut() else {
                return json!({ "ok": false, "error": "no plugin loaded" });
            };
            let idx = req.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
            let val = req.get("value").and_then(Value::as_f64).unwrap_or(0.0) as f32;
            plugin.as_instance_mut().set_param(idx, val);
            json!({ "ok": true })
        }
        "set_all_params" => {
            let Some(plugin) = active.as_mut() else {
                return json!({ "ok": false, "error": "no plugin loaded" });
            };
            let vals: Vec<f32> = req
                .get("values")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .map(|v| v.as_f64().unwrap_or(0.0) as f32)
                        .collect()
                })
                .unwrap_or_default();
            plugin.as_instance_mut().set_all_params(&vals);
            json!({ "ok": true })
        }
        "reset" => {
            let Some(plugin) = active.as_mut() else {
                return json!({ "ok": false, "error": "no plugin loaded" });
            };
            plugin.as_instance_mut().reset();
            json!({ "ok": true })
        }
        "get_state" => {
            let Some(plugin) = active.as_ref() else {
                return json!({ "ok": false, "error": "no plugin loaded" });
            };
            let bytes = plugin.as_instance().get_state_chunk();
            let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
            json!({ "ok": true, "chunk_b64": b64 })
        }
        "set_state" => {
            let Some(plugin) = active.as_mut() else {
                return json!({ "ok": false, "error": "no plugin loaded" });
            };
            let Some(b64) = req.get("chunk_b64").and_then(Value::as_str) else {
                return json!({ "ok": false, "error": "missing `chunk_b64`" });
            };
            let bytes = match base64::engine::general_purpose::STANDARD.decode(b64) {
                Ok(b) => b,
                Err(e) => return json!({ "ok": false, "error": format!("bad base64: {e}") }),
            };
            match plugin.as_instance_mut().set_state_chunk(&bytes) {
                Ok(()) => json!({ "ok": true }),
                Err(e) => json!({ "ok": false, "error": e }),
            }
        }
        "process" => {
            let Some(plugin) = active.as_mut() else {
                return json!({ "ok": false, "error": "no plugin loaded" });
            };
            let frames = req.get("frames").and_then(Value::as_u64).unwrap_or(0) as usize;
            let mut audio = vec![0.0f32; frames * CHANNELS];
            if let Some(in_b64) = req.get("audio_f32_b64").and_then(Value::as_str)
                && let Ok(raw) = base64::engine::general_purpose::STANDARD.decode(in_b64)
                && raw.len() == audio.len() * 4
            {
                for (dst, chunk) in audio.iter_mut().zip(raw.as_chunks::<4>().0) {
                    *dst = f32::from_le_bytes(*chunk);
                }
            }
            let events: Vec<PluginMidiEvent> = req
                .get("events")
                .and_then(Value::as_array)
                .map(|arr| arr.iter().filter_map(parse_json_event).collect())
                .unwrap_or_default();
            plugin.as_instance_mut().process(&events, &mut audio);
            let mut out_bytes = Vec::with_capacity(audio.len() * 4);
            for &s in &audio {
                out_bytes.extend_from_slice(&s.to_le_bytes());
            }
            let out_b64 = base64::engine::general_purpose::STANDARD.encode(out_bytes);
            json!({ "ok": true, "audio_f32_b64": out_b64 })
        }
        other => json!({ "ok": false, "error": format!("unknown command `{other}`") }),
    }
}

fn load_plugin(
    plugin_id: &str,
    plugin_path: Option<&str>,
    sample_rate: u32,
) -> Result<LoadedPlugin, String> {
    if let Some(builtin) = instantiate_builtin(plugin_id) {
        return Ok(LoadedPlugin::Builtin(builtin));
    }
    let path_str = plugin_path.ok_or_else(|| {
        format!("external plugin `{plugin_id}` requires `plugin_path` to load native binary")
    })?;
    let path = Path::new(path_str);
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase);
    match ext.as_deref() {
        Some("clap") | Some("so") | Some("dylib") | Some("dll") => {
            if let Ok(clap) = ClapPluginHost::load(path, plugin_id, sample_rate) {
                return Ok(LoadedPlugin::Clap(clap));
            }
            let vst3 = Vst3PluginHost::load(path, plugin_id)?;
            Ok(LoadedPlugin::Vst3(vst3))
        }
        Some("vst3") => {
            let vst3 = Vst3PluginHost::load(path, plugin_id)?;
            Ok(LoadedPlugin::Vst3(vst3))
        }
        _ => Err(format!(
            "unsupported plugin format for `{}`",
            path.display()
        )),
    }
}

fn discover_presets_for_path(path: &Path) -> Result<Vec<PluginPresetMeta>, String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase);
    match ext.as_deref() {
        Some("clap") | Some("so") | Some("dylib") => discover_clap_presets(path),
        Some("vstpreset") => Ok(vec![vst3_abi::inspect_vstpreset_file(path)?]),
        Some("nksf") | Some("nksfx") => Ok(vec![nks::inspect_nksf_file(path)?]),
        _ => Err(format!(
            "preset discovery unsupported for `{}`",
            path.display()
        )),
    }
}

fn parse_json_event(v: &Value) -> Option<PluginMidiEvent> {
    let offset = v.get("offset").and_then(Value::as_u64).unwrap_or(0) as usize;
    let kind_str = v.get("kind").and_then(Value::as_str)?;
    let ch = v.get("channel").and_then(Value::as_u64).unwrap_or(0) as u8;
    let kind = match kind_str {
        "note_on" => ScheduledMidiKind::NoteOn {
            channel: ch,
            pitch: v.get("pitch")?.as_u64()? as u8,
            velocity: v.get("velocity").and_then(Value::as_u64).unwrap_or(100) as u8,
        },
        "note_off" => ScheduledMidiKind::NoteOff {
            channel: ch,
            pitch: v.get("pitch")?.as_u64()? as u8,
        },
        "cc" => ScheduledMidiKind::ControlChange {
            channel: ch,
            controller: v.get("controller")?.as_u64()? as u8,
            value: v.get("value")?.as_f64()? as f32,
        },
        "pitch_bend" => ScheduledMidiKind::PitchBend {
            channel: ch,
            value: v.get("value")?.as_f64()? as f32,
        },
        "aftertouch" => ScheduledMidiKind::Aftertouch {
            channel: ch,
            pitch: v.get("pitch").and_then(Value::as_u64).map(|p| p as u8),
            pressure: v.get("pressure")?.as_f64()? as f32,
        },
        "program_change" => ScheduledMidiKind::ProgramChange {
            channel: ch,
            program: v.get("program")?.as_u64()? as u8,
            bank_msb: v.get("bank_msb").and_then(Value::as_u64).map(|b| b as u8),
            bank_lsb: v.get("bank_lsb").and_then(Value::as_u64).map(|b| b as u8),
        },
        "note_expression" => ScheduledMidiKind::NoteExpression {
            channel: ch,
            pitch: v.get("pitch")?.as_u64()? as u8,
            tuning_semitones: v
                .get("tuning_semitones")
                .and_then(Value::as_f64)
                .unwrap_or(0.0) as f32,
            brightness: v.get("brightness").and_then(Value::as_f64).unwrap_or(0.5) as f32,
            pressure: v.get("pressure").and_then(Value::as_f64).unwrap_or(0.0) as f32,
        },
        "param_automation" => ScheduledMidiKind::ParamAutomation {
            param_index: v.get("param_index")?.as_u64()? as u32,
            value: v.get("value")?.as_f64()? as f32,
        },
        _ => return None,
    };
    Some(PluginMidiEvent {
        sample_offset: offset,
        kind,
    })
}

fn write_json<W: Write>(w: &mut W, v: &Value) -> io::Result<()> {
    let s = serde_json::to_string(v).unwrap_or_else(|_| "{\"ok\":false}".to_owned());
    writeln!(w, "{s}")?;
    w.flush()
}
