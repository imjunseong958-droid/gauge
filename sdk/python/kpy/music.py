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
class MidiPitchBend:
    beat: float
    value: float
    channel: int = 0

    def to_spec(self) -> dict[str, Any]:
        return {"beat": float(self.beat), "value": float(self.value), "channel": int(self.channel)}


@dataclass(frozen=True)
class MidiAftertouch:
    beat: float
    pressure: float
    pitch: int | None = None
    channel: int = 0

    def to_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = {
            "beat": float(self.beat),
            "pressure": float(self.pressure),
            "channel": int(self.channel),
        }
        if self.pitch is not None:
            spec["pitch"] = int(self.pitch)
        return spec


@dataclass(frozen=True)
class MidiProgramChange:
    beat: float
    program: int
    bank_msb: int | None = None
    bank_lsb: int | None = None
    channel: int = 0

    def to_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = {
            "beat_thousandths": int(round(max(0.0, float(self.beat)) * 1000.0)),
            "program": int(self.program),
            "channel": int(self.channel),
        }
        if self.bank_msb is not None:
            spec["bank_msb"] = int(self.bank_msb)
        if self.bank_lsb is not None:
            spec["bank_lsb"] = int(self.bank_lsb)
        return spec


@dataclass(frozen=True)
class MidiNoteExpression:
    beat: float
    pitch: int
    channel: int = 0
    tuning_semitones: float = 0.0
    brightness: float = 0.5
    pressure: float = 0.0

    def to_spec(self) -> dict[str, Any]:
        return {
            "beat": float(self.beat),
            "pitch": int(self.pitch),
            "channel": int(self.channel),
            "tuning_semitones": float(self.tuning_semitones),
            "brightness": float(self.brightness),
            "pressure": float(self.pressure),
        }


@dataclass(frozen=True)
class MidiParamAutomation:
    beat: float
    param_index: int
    value: float

    def to_spec(self) -> dict[str, Any]:
        return {
            "beat": float(self.beat),
            "param_index": int(self.param_index),
            "value": float(self.value),
        }


@dataclass(frozen=True)
class MidiClip:
    name: str = ""
    tempo_map: TempoMap = field(default_factory=TempoMap)
    notes: Sequence[MidiNote] = ()
    cc: Sequence[MidiCC] = ()
    pitch_bends: Sequence[MidiPitchBend] = ()
    aftertouch: Sequence[MidiAftertouch] = ()
    program_changes: Sequence[MidiProgramChange] = ()
    note_expressions: Sequence[MidiNoteExpression] = ()
    param_automation: Sequence[MidiParamAutomation] = ()

    def to_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = {
            "name": self.name,
            "tempo_map": self.tempo_map.to_spec(),
            "notes": [n.to_spec() for n in self.notes],
            "cc": [c.to_spec() for c in self.cc],
        }
        if self.pitch_bends:
            spec["pitch_bends"] = [p.to_spec() for p in self.pitch_bends]
        if self.aftertouch:
            spec["aftertouch"] = [a.to_spec() for a in self.aftertouch]
        if self.program_changes:
            spec["program_changes"] = [p.to_spec() for p in self.program_changes]
        if self.note_expressions:
            spec["note_expressions"] = [e.to_spec() for e in self.note_expressions]
        if self.param_automation:
            spec["param_automation"] = [p.to_spec() for p in self.param_automation]
        return spec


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
    polytope: dict[str, Any] | None = None,
    alpha: float = 0.7,
    beta: float = 0.3,
    query: dict[str, Any] | None = None,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Apply cutting-plane (Rocchio or persistent ACCPM polytope) preference update."""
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
    if polytope is not None:
        payload["polytope"] = polytope
    return _run_audio_json(payload, base_dir=base_dir)


@dataclass(frozen=True)
class PlacedMidiClip:
    clip: MidiClip
    start_beat: float = 0.0

    def to_spec(self) -> dict[str, Any]:
        return {
            "start_beat": float(self.start_beat),
            "clip": self.clip.to_spec(),
        }


@dataclass(frozen=True)
class BusSend:
    bus_id: str
    level_db: float = -12.0
    pre_fader: bool = False

    def to_spec(self) -> dict[str, Any]:
        return {
            "bus_id": self.bus_id,
            "level_db": float(self.level_db),
            "pre_fader": bool(self.pre_fader),
        }


@dataclass(frozen=True)
class DawTrack:
    id: str
    source: dict[str, Any]
    name: str = ""
    gain_db: float = 0.0
    pan: float = 0.0
    mute: bool = False
    solo: bool = False
    fx_chain: Sequence[FxStage | dict[str, Any]] = ()
    bus: str | None = None
    sends: Sequence[BusSend | dict[str, Any]] = ()

    @classmethod
    def instrument(
        cls,
        id: str,
        plugin_id: str,
        clips: Sequence[PlacedMidiClip | dict[str, Any]],
        *,
        name: str = "",
        patch_path: str | Path | None = None,
        params: Sequence[float] | None = None,
        macro_deltas: Sequence[float] = (),
        host_cmd: Sequence[str] | None = None,
        gain_db: float = 0.0,
        pan: float = 0.0,
        mute: bool = False,
        solo: bool = False,
        fx_chain: Sequence[FxStage | dict[str, Any]] = (),
        bus: str | None = None,
        sends: Sequence[BusSend | dict[str, Any]] = (),
    ) -> "DawTrack":
        src: dict[str, Any] = {
            "kind": "instrument",
            "plugin_id": plugin_id,
            "clips": [c.to_spec() if isinstance(c, PlacedMidiClip) else dict(c) for c in clips],
            "macro_deltas": [float(d) for d in macro_deltas],
        }
        if patch_path is not None:
            src["patch_path"] = str(patch_path)
        if params is not None:
            src["params"] = [float(p) for p in params]
        if host_cmd is not None:
            src["host_cmd"] = list(host_cmd)
        return cls(
            id=id,
            name=name or id,
            source=src,
            gain_db=gain_db,
            pan=pan,
            mute=mute,
            solo=solo,
            fx_chain=fx_chain,
            bus=bus,
            sends=sends,
        )

    @classmethod
    def audio_clip(
        cls,
        id: str,
        wav_path: str | Path,
        *,
        start_beat: float = 0.0,
        clip_gain_db: float = 0.0,
        name: str = "",
        gain_db: float = 0.0,
        pan: float = 0.0,
        mute: bool = False,
        solo: bool = False,
        fx_chain: Sequence[FxStage | dict[str, Any]] = (),
        bus: str | None = None,
        sends: Sequence[BusSend | dict[str, Any]] = (),
    ) -> "DawTrack":
        src: dict[str, Any] = {
            "kind": "audio_clip",
            "wav_path": str(wav_path),
            "start_beat": float(start_beat),
            "gain_db": float(clip_gain_db),
        }
        return cls(
            id=id,
            name=name or id,
            source=src,
            gain_db=gain_db,
            pan=pan,
            mute=mute,
            solo=solo,
            fx_chain=fx_chain,
            bus=bus,
            sends=sends,
        )

    @classmethod
    def sfx(
        cls,
        id: str,
        events: Sequence[Any],
        *,
        name: str = "",
        gain_db: float = 0.0,
        pan: float = 0.0,
        mute: bool = False,
        solo: bool = False,
        fx_chain: Sequence[FxStage | dict[str, Any]] = (),
        bus: str | None = None,
        sends: Sequence[BusSend | dict[str, Any]] = (),
    ) -> "DawTrack":
        src: dict[str, Any] = {
            "kind": "sfx",
            "events": [ev.to_spec() if hasattr(ev, "to_spec") else dict(ev) for ev in events],
        }
        return cls(
            id=id,
            name=name or id,
            source=src,
            gain_db=gain_db,
            pan=pan,
            mute=mute,
            solo=solo,
            fx_chain=fx_chain,
            bus=bus,
            sends=sends,
        )

    def to_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = {
            "id": self.id,
            "name": self.name or self.id,
            "source": dict(self.source),
            "gain_db": float(self.gain_db),
            "pan": float(self.pan),
            "mute": bool(self.mute),
            "solo": bool(self.solo),
            "fx_chain": [s.to_spec() if isinstance(s, FxStage) else dict(s) for s in self.fx_chain],
            "sends": [s.to_spec() if isinstance(s, BusSend) else dict(s) for s in self.sends],
        }
        if self.bus is not None:
            spec["bus"] = self.bus
        return spec


@dataclass(frozen=True)
class DawBus:
    id: str
    name: str = ""
    gain_db: float = 0.0
    pan: float = 0.0
    fx_chain: Sequence[FxStage | dict[str, Any]] = ()

    def to_spec(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name or self.id,
            "gain_db": float(self.gain_db),
            "pan": float(self.pan),
            "fx_chain": [s.to_spec() if isinstance(s, FxStage) else dict(s) for s in self.fx_chain],
        }


@dataclass(frozen=True)
class DawProject:
    name: str = ""
    tempo_map: TempoMap = field(default_factory=TempoMap)
    tracks: Sequence[DawTrack | dict[str, Any]] = ()
    buses: Sequence[DawBus | dict[str, Any]] = ()
    master_fx: Sequence[FxStage | dict[str, Any]] = ()
    master_gain_db: float = 0.0
    duration_beats: float | None = None
    tail_sec: float = 0.75

    def to_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = {
            "name": self.name,
            "tempo_map": self.tempo_map.to_spec(),
            "tail_sec": float(self.tail_sec),
            "tracks": [t.to_spec() if isinstance(t, DawTrack) else dict(t) for t in self.tracks],
            "buses": [b.to_spec() if isinstance(b, DawBus) else dict(b) for b in self.buses],
            "master_fx": [s.to_spec() if isinstance(s, FxStage) else dict(s) for s in self.master_fx],
            "master_gain_db": float(self.master_gain_db),
        }
        if self.duration_beats is not None:
            spec["duration_beats"] = float(self.duration_beats)
        return spec

    def export_kerf(
        self,
        out: str | Path | None = None,
        *,
        base_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Export this arrangement directly as an editable canonical `.kerf` timeline."""
        return export_kerf_project(self, out=out, base_dir=base_dir)


def index_atlas(
    out: str | Path,
    dirs: Sequence[str | Path] = (),
    *,
    include_builtins: bool = True,
    max_clusters: int = 16,
    min_radius_eps: float = 0.12,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Incrementally index WAVs, `.kerfpatch` vaults, and built-ins into a persistent Sound Atlas."""
    return _run_audio_json(
        {
            "op": "index_atlas",
            "out": str(out),
            "dirs": [str(d) for d in dirs],
            "include_builtins": bool(include_builtins),
            "max_clusters": int(max_clusters),
            "min_radius_eps": float(min_radius_eps),
        },
        base_dir=base_dir,
    )


def list_archetypes(
    index_path: str | Path,
    *,
    max_clusters: int = 16,
    min_radius_eps: float = 0.12,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """List Level-0 epsilon-net Archetype cards from a persistent Sound Atlas index."""
    return _run_audio_json(
        {
            "op": "list_archetypes",
            "index_path": str(index_path),
            "max_clusters": int(max_clusters),
            "min_radius_eps": float(min_radius_eps),
        },
        base_dir=base_dir,
    )


def search_indexed_atlas(
    index_path: str | Path,
    *,
    cluster_id: str | None = None,
    max_clusters: int = 16,
    min_radius_eps: float = 0.12,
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
    """Search a persistent Sound Atlas index (optionally scoped to one Level-0 archetype)."""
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
        "op": "search_indexed_atlas",
        "index_path": str(index_path),
        "max_clusters": int(max_clusters),
        "min_radius_eps": float(min_radius_eps),
        "query": query,
    }
    if cluster_id is not None:
        payload["cluster_id"] = cluster_id
    if backing_wav is not None:
        payload["backing_wav"] = str(backing_wav)
    if target_wav is not None:
        payload["target_wav"] = str(target_wav)
    return _run_audio_json(payload, base_dir=base_dir)


def render_arrangement(
    project: DawProject | dict[str, Any],
    out: str | Path,
    *,
    stems_out: str | Path | None = None,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Render a multi-track DAW arrangement with buses, aux sends, PDC, and optional stem export."""
    payload: dict[str, Any] = {
        "op": "render_arrangement",
        "project": project.to_spec() if isinstance(project, DawProject) else dict(project),
        "out": str(out),
    }
    if stems_out is not None:
        payload["stems_out"] = str(stems_out)
    return _run_audio_json(payload, base_dir=base_dir)


def export_kerf_project(
    project: DawProject | dict[str, Any],
    out: str | Path | None = None,
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Convert a DAW arrangement into a canonical unified `.kerf` timeline (with tempo, buses, sends, and MIDI/SFX/Foley/Plugin bindings)."""
    payload: dict[str, Any] = {
        "op": "export_kerf_project",
        "project": project.to_spec() if isinstance(project, DawProject) else dict(project),
    }
    if out is not None:
        payload["out"] = str(out)
    return _run_audio_json(payload, base_dir=base_dir)
