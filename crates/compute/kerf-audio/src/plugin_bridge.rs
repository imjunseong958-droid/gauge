//! Crash-isolated out-of-process CLAP/VST3 plugin worker bridge (`kerf-plugin-host-v1`).
//!
//! Commercial audio plugins (Kontakt, Omnisphere, Arturia, UAD, FabFilter) frequently require
//! OS/GUI threads, leak memory, or segfault on malformed inputs. Hosting them through a
//! dedicated child process keeps `kerf-audio` 100% pure safe Rust (`-D unsafe-code`) and ensures
//! a crashing third-party plugin can never take down Kerf's compositor, daemon, or editor.
//!
//! ## Wire Protocol (`kerf-plugin-host-v1`, NDJSON over stdin/stdout)
//! - `{"cmd":"load","plugin_id":"...","plugin_path":"...","sample_rate":48000}`
//!   -> `{"ok":true,"descriptor":{...},"latency":0,"params":[0.5,...]}`
//! - `{"cmd":"set_param","index":0,"value":0.5}` -> `{"ok":true}`
//! - `{"cmd":"set_all_params","values":[...]}` -> `{"ok":true}`
//! - `{"cmd":"reset"}` -> `{"ok":true}`
//! - `{"cmd":"get_state"}` -> `{"ok":true,"chunk_b64":"..."}`
//! - `{"cmd":"set_state","chunk_b64":"..."}` -> `{"ok":true}`
//! - `{"cmd":"process","frames":256,"events":[...],"audio_f32_b64":"..."}`
//!   -> `{"ok":true,"audio_f32_b64":"..."}`
//! - `{"cmd":"shutdown"}` -> `{"ok":true}`

use crate::midi::ScheduledMidiKind;
use crate::plugin::{PluginDescriptor, PluginInstance, PluginMidiEvent};
use crate::{CHANNELS, RATE};
use base64::Engine as _;
use kerf_sidecar::Sidecar;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::process::{ChildStdin, ChildStdout, Command, Stdio};

/// Environment variable naming a default out-of-process CLAP/VST3 host runner command
/// (whitespace-separated executable + optional args, e.g. `"kerf-vst-worker"` or
/// `"python3 /path/to/host_bridge.py"`).
pub const PLUGIN_HOST_ENV: &str = "KERF_PLUGIN_HOST";

/// Crash-isolated [`PluginInstance`] backed by a supervised [`Sidecar`] child worker process
/// speaking `kerf-plugin-host-v1` over stdin/stdout NDJSON.
pub struct SubprocessPluginBridge {
    host_cmd: Vec<String>,
    plugin_id: String,
    plugin_path: Option<String>,
    desc: PluginDescriptor,
    params_cache: Vec<f32>,
    latency: usize,
    last_state_chunk: Option<Vec<u8>>,
    crashed: bool,
    child: Option<Sidecar>,
    stdin: Option<ChildStdin>,
    stdout: Option<BufReader<ChildStdout>>,
}

impl SubprocessPluginBridge {
    /// Spawn an external plugin host process and load `plugin_id` / `plugin_path`.
    pub fn spawn(
        host_cmd: Vec<String>,
        plugin_id: impl Into<String>,
        plugin_path: Option<String>,
    ) -> Result<Self, String> {
        let plugin_id = plugin_id.into();
        let (mut child, mut stdin, mut stdout) = spawn_child(&host_cmd)?;

        let load_req = json!({
            "protocol": "kerf-plugin-host-v1",
            "cmd": "load",
            "plugin_id": plugin_id,
            "plugin_path": plugin_path,
            "sample_rate": RATE,
        });
        let resp = match roundtrip_io(&mut stdin, &mut stdout, &load_req) {
            Ok(v) => v,
            Err(e) => {
                child.kill();
                return Err(format!("plugin host load failed: {e}"));
            }
        };
        if resp.get("ok").and_then(Value::as_bool) != Some(true) {
            child.kill();
            let msg = resp
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("unknown load error");
            return Err(format!("plugin host refused `{plugin_id}`: {msg}"));
        }

        let desc: PluginDescriptor = serde_json::from_value(
            resp.get("descriptor")
                .cloned()
                .ok_or_else(|| "plugin host load response missing `descriptor`".to_owned())?,
        )
        .map_err(|e| format!("parsing plugin descriptor: {e}"))?;

        let latency = resp.get("latency").and_then(Value::as_u64).unwrap_or(0) as usize;
        let params_cache: Vec<f32> = resp
            .get("params")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .map(|v| v.as_f64().unwrap_or(0.0).clamp(0.0, 1.0) as f32)
                    .collect()
            })
            .unwrap_or_else(|| desc.params.iter().map(|p| p.default).collect());

        Ok(Self {
            host_cmd,
            plugin_id,
            plugin_path,
            desc,
            params_cache,
            latency,
            last_state_chunk: None,
            crashed: false,
            child: Some(child),
            stdin: Some(stdin),
            stdout: Some(stdout),
        })
    }

    /// Whether the isolated plugin worker has crashed or exited unexpectedly.
    pub fn has_crashed(&self) -> bool {
        self.crashed
    }

    /// Respawn the crashed child worker and restore the last known state chunk & parameters.
    pub fn respawn_with_state(&mut self) -> Result<(), String> {
        self.teardown_child();
        let mut fresh = Self::spawn(
            self.host_cmd.clone(),
            self.plugin_id.clone(),
            self.plugin_path.clone(),
        )?;
        self.child = fresh.child.take();
        self.stdin = fresh.stdin.take();
        self.stdout = fresh.stdout.take();
        self.crashed = false;
        if let Some(chunk) = self.last_state_chunk.clone() {
            self.set_state_chunk(&chunk)?;
        } else if !self.params_cache.is_empty() {
            let cached = self.params_cache.clone();
            self.set_all_params(&cached);
        }
        Ok(())
    }

    fn send(&mut self, req: &Value) -> Result<Value, String> {
        if self.crashed {
            return Err("plugin host process crashed".to_owned());
        }
        let (Some(stdin), Some(stdout)) = (self.stdin.as_mut(), self.stdout.as_mut()) else {
            self.crashed = true;
            return Err("plugin host I/O closed".to_owned());
        };
        match roundtrip_io(stdin, stdout, req) {
            Ok(v) if v.get("ok").and_then(Value::as_bool) == Some(true) => Ok(v),
            Ok(v) => Err(v
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("plugin host error")
                .to_owned()),
            Err(e) => {
                self.crashed = true;
                self.teardown_child();
                Err(e)
            }
        }
    }

    fn teardown_child(&mut self) {
        self.stdin = None;
        self.stdout = None;
        if let Some(mut c) = self.child.take() {
            c.kill();
        }
    }
}

impl Drop for SubprocessPluginBridge {
    fn drop(&mut self) {
        if !self.crashed
            && let (Some(stdin), Some(stdout)) = (self.stdin.as_mut(), self.stdout.as_mut())
        {
            let _ = roundtrip_io(stdin, stdout, &json!({ "cmd": "shutdown" }));
        }
        self.teardown_child();
    }
}

impl PluginInstance for SubprocessPluginBridge {
    fn descriptor(&self) -> &PluginDescriptor {
        &self.desc
    }

    fn param_count(&self) -> usize {
        self.params_cache.len()
    }

    fn get_param(&self, index: usize) -> f32 {
        self.params_cache.get(index).copied().unwrap_or(0.0)
    }

    fn set_param(&mut self, index: usize, value: f32) {
        let clamped = value.clamp(0.0, 1.0);
        if let Some(slot) = self.params_cache.get_mut(index) {
            *slot = clamped;
        }
        let _ = self.send(&json!({
            "cmd": "set_param",
            "index": index,
            "value": clamped,
        }));
    }

    fn set_all_params(&mut self, values: &[f32]) {
        for (dst, &src) in self.params_cache.iter_mut().zip(values.iter()) {
            *dst = src.clamp(0.0, 1.0);
        }
        let payload: Vec<f32> = self.params_cache.clone();
        let _ = self.send(&json!({
            "cmd": "set_all_params",
            "values": payload,
        }));
    }

    fn latency_samples(&self) -> usize {
        self.latency
    }

    fn reset(&mut self) {
        let _ = self.send(&json!({ "cmd": "reset" }));
    }

    fn get_state_chunk(&self) -> Vec<u8> {
        self.last_state_chunk.clone().unwrap_or_default()
    }

    fn set_state_chunk(&mut self, chunk: &[u8]) -> Result<(), String> {
        let b64 = base64::engine::general_purpose::STANDARD.encode(chunk);
        self.send(&json!({
            "cmd": "set_state",
            "chunk_b64": b64,
        }))?;
        self.last_state_chunk = Some(chunk.to_vec());
        Ok(())
    }

    fn process(&mut self, events: &[PluginMidiEvent], audio_inout: &mut [f32]) {
        if self.crashed || audio_inout.is_empty() {
            audio_inout.fill(0.0);
            return;
        }
        let frames = audio_inout.len() / CHANNELS;
        let ev_json: Vec<Value> = events
            .iter()
            .map(|ev| match ev.kind {
                ScheduledMidiKind::NoteOn {
                    channel,
                    pitch,
                    velocity,
                } => json!({
                    "offset": ev.sample_offset,
                    "kind": "note_on",
                    "channel": channel,
                    "pitch": pitch,
                    "velocity": velocity,
                }),
                ScheduledMidiKind::NoteOff { channel, pitch } => json!({
                    "offset": ev.sample_offset,
                    "kind": "note_off",
                    "channel": channel,
                    "pitch": pitch,
                }),
                ScheduledMidiKind::ControlChange {
                    channel,
                    controller,
                    value,
                } => json!({
                    "offset": ev.sample_offset,
                    "kind": "cc",
                    "channel": channel,
                    "controller": controller,
                    "value": value,
                }),
            })
            .collect();

        let mut raw_bytes = Vec::with_capacity(audio_inout.len() * 4);
        for &s in audio_inout.iter() {
            raw_bytes.extend_from_slice(&s.to_le_bytes());
        }
        let in_b64 = base64::engine::general_purpose::STANDARD.encode(&raw_bytes);
        let req = json!({
            "cmd": "process",
            "frames": frames,
            "events": ev_json,
            "audio_f32_b64": in_b64,
        });
        match self.send(&req) {
            Ok(resp) => {
                if let Some(out_b64) = resp.get("audio_f32_b64").and_then(Value::as_str)
                    && let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(out_b64)
                    && bytes.len() == audio_inout.len() * 4
                {
                    for (dst, chunk) in audio_inout.iter_mut().zip(bytes.as_chunks::<4>().0) {
                        let v = f32::from_le_bytes(*chunk);
                        *dst = if v.is_finite() { v } else { 0.0 };
                    }
                    return;
                }
                audio_inout.fill(0.0);
            }
            Err(_) => {
                // Crash isolation: emit safe silence rather than unwinding into host audio graph.
                audio_inout.fill(0.0);
            }
        }
    }
}

impl SubprocessPluginBridge {
    /// Actively query the child worker for a fresh opaque binary state chunk and cache it.
    pub fn fetch_state_chunk(&mut self) -> Result<Vec<u8>, String> {
        let resp = self.send(&json!({ "cmd": "get_state" }))?;
        let b64 = resp
            .get("chunk_b64")
            .and_then(Value::as_str)
            .ok_or_else(|| "plugin host get_state missing `chunk_b64`".to_owned())?;
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(b64)
            .map_err(|e| format!("invalid state chunk base64: {e}"))?;
        self.last_state_chunk = Some(bytes.clone());
        Ok(bytes)
    }
}

/// Resolve an out-of-process plugin host command from explicit override or `KERF_PLUGIN_HOST`.
pub fn resolve_plugin_host_cmd(override_cmd: Option<&[String]>) -> Option<Vec<String>> {
    if let Some(cmd) = override_cmd
        && !cmd.is_empty()
    {
        return Some(cmd.to_vec());
    }
    let raw = std::env::var(PLUGIN_HOST_ENV).ok()?;
    let parts: Vec<String> = raw.split_whitespace().map(str::to_owned).collect();
    (!parts.is_empty()).then_some(parts)
}

fn spawn_child(
    host_cmd: &[String],
) -> Result<(Sidecar, ChildStdin, BufReader<ChildStdout>), String> {
    let (exe, args) = host_cmd
        .split_first()
        .ok_or_else(|| "empty plugin host command".to_owned())?;
    let mut cmd = Command::new(exe);
    cmd.args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let mut child =
        Sidecar::start(&mut cmd).map_err(|e| format!("spawning plugin host `{exe}`: {e}"))?;
    let stdin = child
        .stdin
        .take()
        .ok_or_else(|| "plugin host missing stdin pipe".to_owned())?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "plugin host missing stdout pipe".to_owned())?;
    Ok((child, stdin, BufReader::new(stdout)))
}

fn roundtrip_io(
    stdin: &mut ChildStdin,
    stdout: &mut BufReader<ChildStdout>,
    req: &Value,
) -> Result<Value, String> {
    let line = serde_json::to_string(req).map_err(|e| format!("encoding request: {e}"))?;
    writeln!(stdin, "{line}").map_err(|e| format!("writing to plugin host: {e}"))?;
    stdin
        .flush()
        .map_err(|e| format!("flushing plugin host stdin: {e}"))?;
    let mut answer = String::new();
    let n = stdout
        .read_line(&mut answer)
        .map_err(|e| format!("reading plugin host stdout: {e}"))?;
    if n == 0 {
        return Err("plugin host exited unexpectedly (EOF)".to_owned());
    }
    serde_json::from_str(answer.trim()).map_err(|e| format!("decoding plugin host JSON: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atlas::extract_stiff_macros;

    #[test]
    fn subprocess_plugin_bridge_processes_audio_survives_crash_and_extracts_macros() {
        // Minimal self-contained Python test worker implementing kerf-plugin-host-v1:
        // a 4-param gain+brightness synth that intentionally crashes if param[3] > 0.99.
        let py_worker = r#"
import base64, json, math, struct, sys
params = [0.6, 0.2, 0.5, 0.0]
state = b"PYST1"
phase = 0.0
for line in sys.stdin:
    req = json.loads(line)
    cmd = req.get("cmd")
    if cmd == "load":
        desc = {
            "id": req["plugin_id"],
            "name": "Test Subprocess Synth",
            "vendor": "Test",
            "format": "clap",
            "kind": "instrument",
            "tags": ["test", "clap"],
            "params": [
                {"id": 0, "name": "gain", "default": 0.6, "min": 0.0, "max": 1.0, "discrete_steps": 0},
                {"id": 1, "name": "harmonic", "default": 0.2, "min": 0.0, "max": 1.0, "discrete_steps": 0},
                {"id": 2, "name": "sloppy_unused", "default": 0.5, "min": 0.0, "max": 1.0, "discrete_steps": 0},
                {"id": 3, "name": "crash_trigger", "default": 0.0, "min": 0.0, "max": 1.0, "discrete_steps": 0},
            ],
        }
        print(json.dumps({"ok": True, "descriptor": desc, "latency": 16, "params": params}), flush=True)
    elif cmd == "set_param":
        params[req["index"]] = float(req["value"])
        print(json.dumps({"ok": True}), flush=True)
    elif cmd == "set_all_params":
        params = [float(x) for x in req["values"]]
        print(json.dumps({"ok": True}), flush=True)
    elif cmd == "reset":
        phase = 0.0
        print(json.dumps({"ok": True}), flush=True)
    elif cmd == "get_state":
        blob = state + struct.pack("<4f", *params)
        print(json.dumps({"ok": True, "chunk_b64": base64.b64encode(blob).decode()}), flush=True)
    elif cmd == "set_state":
        raw = base64.b64decode(req["chunk_b64"])
        if len(raw) == 21 and raw[:5] == b"PYST1":
            params = list(struct.unpack("<4f", raw[5:]))
        print(json.dumps({"ok": True}), flush=True)
    elif cmd == "process":
        if params[3] > 0.95:
            sys.exit(139)  # Simulate plugin segfault!
        frames = int(req["frames"])
        out = []
        g = 0.05 + 0.45 * params[0]
        h = params[1]
        for i in range(frames):
            phase += 2.0 * math.pi * 220.0 / 48000.0
            v = g * (math.sin(phase) + h * math.sin(3.0 * phase))
            out.append(v)
            out.append(v)
        b = struct.pack(f"<{len(out)}f", *out)
        print(json.dumps({"ok": True, "audio_f32_b64": base64.b64encode(b).decode()}), flush=True)
    elif cmd == "shutdown":
        print(json.dumps({"ok": True}), flush=True)
        break
"#;
        let cmd = vec!["python3".to_owned(), "-c".to_owned(), py_worker.to_owned()];
        let mut bridge = SubprocessPluginBridge::spawn(cmd, "clap.test_sub", None)
            .expect("spawn test subprocess plugin");
        assert_eq!(bridge.latency_samples(), 16);

        // State chunk fetch & restore across process boundary.
        bridge.set_param(0, 0.8);
        let chunk = bridge.fetch_state_chunk().expect("fetch state chunk");
        assert_eq!(&chunk[..5], b"PYST1");

        // Sloppy-model Stiff Macro extraction works transparently across the subprocess boundary!
        let basis = extract_stiff_macros(&mut bridge, 2, 0.1);
        assert!(!basis.axes.is_empty());

        // Simulate plugin crash: host must NOT panic, emits safe silence, and respawns cleanly!
        bridge.set_param(3, 1.0);
        let mut audio = vec![0.5f32; 128 * 2];
        bridge.process(&[], &mut audio);
        assert!(bridge.has_crashed(), "bridge must detect subprocess crash");
        assert!(
            audio.iter().all(|&s| s == 0.0),
            "crashed plugin must emit safe silence"
        );

        // Respawn restores prior cached state (where crash_trigger was 0.0) and resumes audio.
        bridge.respawn_with_state().expect("respawn succeeds");
        assert!(!bridge.has_crashed());
        let mut resumed = vec![0.0f32; 128 * 2];
        bridge.process(&[], &mut resumed);
        let peak = resumed.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(peak > 0.1, "respawned worker must resume audio cleanly");
    }
}
