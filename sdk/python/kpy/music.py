"""Lazy DAW, External Plugin (CLAP/VST3), `.kerfpatch` Vault & Sound Atlas SDK (`kpy.music`).

Intentionally kept as a strictly lazy submodule so video, 3D, and physics workflows never see
any music plugin or preset catalog bloat. Import `kpy.music` only when authoring music.

Provides:
- `TempoMap`, `MidiNote`, `MidiCC`, `MidiClip` aligned to Kerf's exact flicks timebase.
- `scan_plugins`: discover installed CLAP/VST3/AU plugins, `.kerfpatch` snapshots, NKS previews,
  and local WAV sample libraries.
- `extract_stiff_macros`: Sloppy-Model Pullback Fisher Metric compression (500 knobs -> 6 macros).
- `probe_fx`: Farina Exponential Sine Sweep nonlinear FX operator identification.
- `snap_patch`: capture any plugin's opaque state chunk into a searchable `.kerfpatch` vault entry.
- `audio_contact_sheet`: render up to 8 candidates (dry or in-context over a backing mix) into
  ONE stereo WAV for single-turn listening by native-audio LLMs (Gemini / Astra).
- `search_atlas` & `refine_search`: ERB orthogonal complement masking + MMR diversity +
  cutting-plane preference refinement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .sfx import _run_audio_json


@dataclass(frozen=True)
class TempoChange:
    beat: float
    bpm: float

    def to_spec(self) -> dict[str, Any]:
        return {"beat": float(self.beat), "bpm": float(self.bpm)}


@dataclass(frozen=True)
class TempoMap:
    changes: tuple[TempoChange, ...] = (TempoChange(0.0, 120.0),)

    @classmethod
    def constant(cls, bpm: float) -> "TempoMap":
        return cls((TempoChange(0.0, float(bpm)),))

    def to_spec(self) -> dict[str, Any]:
        return {"changes": [c.to_spec() for c in self.changes]}


@dataclass(frozen=True)
class MidiNote:
    beat: float
    duration_beats: float
    pitch: int
    velocity: int = 100
    channel: int = 0

    def to_spec(self) -> dict[str, Any]:
        return {
            "beat": float(self.beat),
            "duration_beats": float(self.duration_beats),
            "pitch": int(self.pitch),
            "velocity": int(self.velocity),
            "channel": int(self.channel),
        }


@dataclass(frozen=True)
class MidiCC:
    beat: float
    controller: int
    value: float
    channel: int = 0

    def to_spec(self) -> dict[str, Any]:
        return {
            "beat": float(self.beat),
            "controller": int(self.controller),
            "value": float(self.value),
            "channel": int(self.channel),
        }


@dataclass(frozen=True)
class MidiClip:
    name: str = ""
    tempo_map: TempoMap = field(default_factory=TempoMap)
    notes: Sequence[MidiNote] = ()
    cc: Sequence[MidiCC] = ()

    def to_spec(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "tempo_map": self.tempo_map.to_spec(),
            "notes": [n.to_spec() for n in self.notes],
            "cc": [c.to_spec() for c in self.cc],
        }


@dataclass(frozen=True)
class FxStage:
    plugin_id: str
    patch_path: str | Path | None = None
    params: Sequence[float] | None = None

    def to_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = {"plugin_id": self.plugin_id}
        if self.patch_path is not None:
            spec["patch_path"] = str(self.patch_path)
        if self.params is not None:
            spec["params"] = [float(p) for p in self.params]
        return spec


@dataclass(frozen=True)
class AuditionCandidate:
    id: str
    name: str
    plugin_id: str | None = None
    patch_path: str | Path | None = None
    wav_path: str | Path | None = None
    params: Sequence[float] | None = None

    def to_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = {"id": self.id, "name": self.name}
        if self.plugin_id is not None:
            spec["plugin_id"] = self.plugin_id
        if self.patch_path is not None:
            spec["patch_path"] = str(self.patch_path)
        if self.wav_path is not None:
            spec["wav_path"] = str(self.wav_path)
        if self.params is not None:
            spec["params"] = [float(p) for p in self.params]
        return spec


def scan_plugins(
    dirs: Sequence[str | Path] = (),
    *,
    include_builtins: bool = True,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Discover installed CLAP/VST3/AU plugins, `.kerfpatch` vaults, NKS previews, and WAVs."""
    return _run_audio_json(
        {
            "op": "scan_plugins",
            "dirs": [str(d) for d in dirs],
            "include_builtins": bool(include_builtins),
        },
        base_dir=base_dir,
    )


def render_midi(
    plugin_id: str,
    clip: MidiClip | dict[str, Any],
    out: str | Path,
    *,
    patch_path: str | Path | None = None,
    params: Sequence[float] | None = None,
    macro_deltas: Sequence[float] = (),
    fx_chain: Sequence[FxStage | dict[str, Any]] = (),
    tail_sec: float = 0.45,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Render a MIDI clip through an instrument + optional Stiff Macros + FX chain to WAV."""
    payload: dict[str, Any] = {
        "op": "render_midi",
        "plugin_id": plugin_id,
        "clip": clip.to_spec() if isinstance(clip, MidiClip) else dict(clip),
        "macro_deltas": [float(d) for d in macro_deltas],
        "fx_chain": [s.to_spec() if isinstance(s, FxStage) else dict(s) for s in fx_chain],
        "tail_sec": float(tail_sec),
        "out": str(out),
    }
    if patch_path is not None:
        payload["patch_path"] = str(patch_path)
    if params is not None:
        payload["params"] = [float(p) for p in params]
    return _run_audio_json(payload, base_dir=base_dir)


def extract_stiff_macros(
    plugin_id: str,
    *,
    patch_path: str | Path | None = None,
    params: Sequence[float] | None = None,
    max_macros: int = 6,
    step_eps: float = 0.08,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Extract low-rank Sloppy-Model Pullback Fisher Stiff Macro axes for a plugin preset."""
    payload: dict[str, Any] = {
        "op": "extract_macros",
        "plugin_id": plugin_id,
        "max_macros": int(max_macros),
        "step_eps": float(step_eps),
    }
    if patch_path is not None:
        payload["patch_path"] = str(patch_path)
    if params is not None:
        payload["params"] = [float(p) for p in params]
    return _run_audio_json(payload, base_dir=base_dir)


def probe_fx(
    plugin_id: str,
    *,
    patch_path: str | Path | None = None,
    params: Sequence[float] | None = None,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Identify a black-box effect plugin via Farina Exponential Sine Sweep + dynamic step."""
    payload: dict[str, Any] = {
        "op": "probe_fx",
        "plugin_id": plugin_id,
    }
    if patch_path is not None:
        payload["patch_path"] = str(patch_path)
    if params is not None:
        payload["params"] = [float(p) for p in params]
    return _run_audio_json(payload, base_dir=base_dir)


def snap_patch(
    plugin_id: str,
    patch_id: str,
    name: str,
    out: str | Path,
    *,
    tags: Sequence[str] = (),
    params: Sequence[float] | None = None,
    extract_macros: bool = False,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Capture a plugin's state chunk + acoustic fingerprint into a `.kerfpatch` file."""
    payload: dict[str, Any] = {
        "op": "snap_patch",
        "plugin_id": plugin_id,
        "patch_id": patch_id,
        "name": name,
        "tags": list(tags),
        "extract_macros": bool(extract_macros),
        "out": str(out),
    }
    if params is not None:
        payload["params"] = [float(p) for p in params]
    return _run_audio_json(payload, base_dir=base_dir)


def audio_contact_sheet(
    candidates: Sequence[AuditionCandidate | dict[str, Any]],
    out: str | Path,
    *,
    backing_wav: str | Path | None = None,
    clip: MidiClip | dict[str, Any] | None = None,
    slot_duration_sec: float = 1.5,
    gap_sec: float = 0.15,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Render up to 8 candidates into ONE stereo Audio Contact Sheet (dry or in-context)."""
    payload: dict[str, Any] = {
        "op": "audio_contact_sheet",
        "candidates": [
            c.to_spec() if isinstance(c, AuditionCandidate) else dict(c) for c in candidates
        ],
        "slot_duration_sec": float(slot_duration_sec),
        "gap_sec": float(gap_sec),
        "out": str(out),
    }
    if backing_wav is not None:
        payload["backing_wav"] = str(backing_wav)
    if clip is not None:
        payload["clip"] = clip.to_spec() if isinstance(clip, MidiClip) else dict(clip)
    return _run_audio_json(payload, base_dir=base_dir)


def search_atlas(
    entries: Sequence[dict[str, Any]],
    *,
    include_tags: Sequence[str] = (),
    exclude_tags: Sequence[str] = (),
    target_fingerprint: dict[str, Any] | None = None,
    mix_erb_mask: Sequence[float] | None = None,
    backing_wav: str | Path | None = None,
    target_wav: str | Path | None = None,
    masking_weight: float = 0.45,
    diversity_weight: float = 0.35,
    top_k: int = 8,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Search Sound Atlas entries with ERB orthogonal complement masking & MMR diversity."""
    query: dict[str, Any] = {
        "include_tags": list(include_tags),
        "exclude_tags": list(exclude_tags),
        "masking_weight": float(masking_weight),
        "diversity_weight": float(diversity_weight),
        "top_k": int(top_k),
    }
    if target_fingerprint is not None:
        query["target_fingerprint"] = target_fingerprint
    if mix_erb_mask is not None:
        query["mix_erb_mask"] = [float(x) for x in mix_erb_mask]
    payload: dict[str, Any] = {
        "op": "search_atlas",
        "entries": list(entries),
        "query": query,
    }
    if backing_wav is not None:
        payload["backing_wav"] = str(backing_wav)
    if target_wav is not None:
        payload["target_wav"] = str(target_wav)
    return _run_audio_json(payload, base_dir=base_dir)


def refine_search(
    entries: Sequence[dict[str, Any]],
    winner_id: str,
    rejected_ids: Sequence[str] = (),
    *,
    current_target: dict[str, Any] | None = None,
    alpha: float = 0.7,
    beta: float = 0.3,
    query: dict[str, Any] | None = None,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Apply cutting-plane triplet preference update after auditioning an Audio Contact Sheet."""
    payload: dict[str, Any] = {
        "op": "refine_search",
        "entries": list(entries),
        "winner_id": winner_id,
        "rejected_ids": list(rejected_ids),
        "alpha": float(alpha),
        "beta": float(beta),
        "query": dict(query or {}),
    }
    if current_target is not None:
        payload["current_target"] = current_target
    return _run_audio_json(payload, base_dir=base_dir)
