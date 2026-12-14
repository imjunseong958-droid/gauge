"""Procedural physics-texture & musical-transition SFX SDK (`kpy.sfx`).

Always available across video editing, 4D physics simulations, and music production with ZERO
external VST3/CLAP plugin or sample-library exposure. Every event compiles to Kerf's native
48 kHz stereo Rust DSP (`kerf audio`, `op: "sfx_render"`) synchronized bit-accurately to flicks.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .contract import KerfError
from .glb import Vec3, _find_kerf_bin, _kerf_ran, _vec3


def _run_audio_json(payload: dict[str, Any], base_dir: Path | None = None) -> dict[str, Any]:
    """Execute a `kerf audio` JSON spec via persistent worker or one-shot `kerf audio` CLI."""
    op_name = str(payload.get("op", "unknown"))
    work_dir = (base_dir or Path.cwd()).resolve()

    # Prefer warm persistent worker when active and configured.
    try:
        from ._worker import WorkerUnavailable, call_worker, worker_disabled

        if not worker_disabled():
            req = {"baseDir": str(work_dir), "request": payload}
            res = call_worker(work_dir, "audio", req)
            if isinstance(res, dict):
                return res
    except (ImportError, WorkerUnavailable):
        pass

    with tempfile.TemporaryDirectory(prefix="kerf_audio_") as tmp:
        spec_path = Path(tmp) / "spec.json"
        # Resolve relative output/input paths against `work_dir` before writing temp spec.
        resolved = _absolutize_paths(payload, work_dir)
        spec_path.write_text(json.dumps(resolved), encoding="utf-8")
        ran = _kerf_ran(_find_kerf_bin(), ["audio", str(spec_path)])
    lines = [line for line in ran.stdout.splitlines() if line.strip()]
    if not lines:
        raise KerfError(f"`kerf audio` returned empty output for op={op_name}")
    try:
        report = json.loads(lines[-1])
    except ValueError as err:
        raise KerfError(f"`kerf audio` returned unreadable JSON: {err}") from err
    if not isinstance(report, dict):
        raise KerfError(f"`kerf audio` returned non-object JSON: {type(report).__name__}")
    return report


def _absolutize_paths(obj: Any, base_dir: Path) -> Any:
    path_keys = {
        "out",
        "output_wav",
        "output_patch",
        "patch_path",
        "wav_path",
        "backing_wav",
        "target_wav",
        "index_path",
        "stems_out",
    }
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k in path_keys and isinstance(v, str) and v:
                p = Path(v)
                out[k] = str(p if p.is_absolute() else (base_dir / p).resolve())
            elif k == "dirs" and isinstance(v, list):
                out[k] = [
                    str(Path(d) if Path(d).is_absolute() else (base_dir / d).resolve())
                    for d in v
                ]
            else:
                out[k] = _absolutize_paths(v, base_dir)
        return out
    if isinstance(obj, list):
        return [_absolutize_paths(item, base_dir) for item in obj]
    return obj


@dataclass(frozen=True)
class SfxFire:
    """Physical fire crackling & convective flame roar."""

    time: float
    duration_sec: float
    intensity: float = 0.7
    crackle_rate: float = 28.0
    position: Vec3 = (0.0, 0.0, 0.0)
    gain: float = 0.85

    def to_spec(self) -> dict[str, Any]:
        return {
            "kind": "fire",
            "time": float(self.time),
            "duration_sec": float(self.duration_sec),
            "intensity": float(self.intensity),
            "crackle_rate": float(self.crackle_rate),
            "position": _vec3(self.position),
            "gain": float(self.gain),
        }


@dataclass(frozen=True)
class SfxWind:
    """Aerodynamic wind gusts with dual-formant swept turbulence."""

    time: float
    duration_sec: float
    speed: float = 0.7
    gustiness: float = 0.5
    position: Vec3 = (0.0, 0.0, 0.0)
    gain: float = 0.85

    def to_spec(self) -> dict[str, Any]:
        return {
            "kind": "wind",
            "time": float(self.time),
            "duration_sec": float(self.duration_sec),
            "speed": float(self.speed),
            "gustiness": float(self.gustiness),
            "position": _vec3(self.position),
            "gain": float(self.gain),
        }


@dataclass(frozen=True)
class SfxRiser:
    """Musical/cinematic buildup peaking precisely at `time + duration_sec`."""

    time: float
    duration_sec: float
    start_hz: float = 90.0
    end_hz: float = 2400.0
    curve: float = 2.4
    noise_mix: float = 0.45
    stereo_spread: float = 0.6
    gain: float = 0.85

    def to_spec(self) -> dict[str, Any]:
        return {
            "kind": "riser",
            "time": float(self.time),
            "duration_sec": float(self.duration_sec),
            "start_hz": float(self.start_hz),
            "end_hz": float(self.end_hz),
            "curve": float(self.curve),
            "noise_mix": float(self.noise_mix),
            "stereo_spread": float(self.stereo_spread),
            "gain": float(self.gain),
        }


@dataclass(frozen=True)
class SfxDownlifter:
    """Post-drop release sweep falling from `start_hz` down to `end_hz`."""

    time: float
    duration_sec: float
    start_hz: float = 2400.0
    end_hz: float = 65.0
    curve: float = 2.4
    noise_mix: float = 0.45
    gain: float = 0.85

    def to_spec(self) -> dict[str, Any]:
        return {
            "kind": "downlifter",
            "time": float(self.time),
            "duration_sec": float(self.duration_sec),
            "start_hz": float(self.start_hz),
            "end_hz": float(self.end_hz),
            "curve": float(self.curve),
            "noise_mix": float(self.noise_mix),
            "gain": float(self.gain),
        }


@dataclass(frozen=True)
class SfxImpact:
    """Cinematic boom / sub-drop impact hit at exact timestamp `time`."""

    time: float
    sub_hz: float = 120.0
    sub_end_hz: float = 36.0
    decay_sec: float = 1.2
    punch: float = 0.7
    brightness: float = 0.45
    gain: float = 0.85

    def to_spec(self) -> dict[str, Any]:
        return {
            "kind": "impact",
            "time": float(self.time),
            "sub_hz": float(self.sub_hz),
            "sub_end_hz": float(self.sub_end_hz),
            "decay_sec": float(self.decay_sec),
            "punch": float(self.punch),
            "brightness": float(self.brightness),
            "gain": float(self.gain),
        }


@dataclass(frozen=True)
class SfxWhoosh:
    """Editorial cut / motion whoosh panning smoothly from `pan_from` to `pan_to`."""

    time: float
    duration_sec: float
    pan_from: float = -0.85
    pan_to: float = 0.85
    peak_hz: float = 1400.0
    width: float = 0.55
    gain: float = 0.85

    def to_spec(self) -> dict[str, Any]:
        return {
            "kind": "whoosh",
            "time": float(self.time),
            "duration_sec": float(self.duration_sec),
            "pan_from": float(self.pan_from),
            "pan_to": float(self.pan_to),
            "peak_hz": float(self.peak_hz),
            "width": float(self.width),
            "gain": float(self.gain),
        }


SfxEvent = SfxFire | SfxWind | SfxRiser | SfxDownlifter | SfxImpact | SfxWhoosh


def render_sfx(
    events: Sequence[SfxEvent | dict[str, Any]],
    duration_sec: float,
    out: str | Path,
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Synthesize procedural SFX events into a 48 kHz stereo WAV via Kerf's Rust DSP engine."""
    spec_events = [ev.to_spec() if hasattr(ev, "to_spec") else dict(ev) for ev in events]
    payload = {
        "op": "sfx_render",
        "events": spec_events,
        "duration_sec": float(duration_sec),
        "out": str(out),
    }
    return _run_audio_json(payload, base_dir=base_dir)
