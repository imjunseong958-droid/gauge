"""Pure-Code Sound Physics Music & Arrangement SDK (`kpy.music`).

Intentionally kept as a strictly lazy submodule so video, 3D, and physics workflows never load
music authoring symbols unless imported. Author instruments, expressive continuous-gesture scores,
3D acoustic stages, multi-track DAW arrangements, and canonical `.kerf` timelines in pure Python
with ZERO external VST3/CLAP plugins, `.kerfpatch` vaults, or sample libraries.

Every sound compiles deterministically to Kerf's native 48 kHz stereo Rust Sound Physics Engine:
- **4x-oversampled nonlinear ZDF analog circuits**: Moog 4-pole transistor ladder, SEM/Prophet SVF,
  MS-20 asymmetric diode Sallen–Key, TB-303 diode ladder, PolyBLEP/TZFM/hard-sync, 2nd-order ADAA
  waveshapers, Jiles–Atherton magnetic tape hysteresis, 3-phase BBD chorus, 8-channel Householder
  FDN concert hall, Gillespie OU thermal drift, and shared power-rail sag.
- **Unconditionally passive SAV O(M) nonlinear physical resonators**: Euler–Bernoulli stiff strings
  with Kirchhoff–Carrier tension glide, pitch-scaled Hunt–Crossley hammers, unison choirs, passive
  Kirchhoff soundboard bridge coupling, and acoustic wooden body radiation filters.
- **Continuous-excitation acoustic voices**: passive ZDF Bernoulli single-reed conical/cylindrical
  bores and hyperbolic stick-slip bowed strings driven by smooth gesture curves.
- **Unified `.kerf` timeline & 3D BVH/ARC room coupling**: arrange pure-code synth tracks, recorded
  audio/vocal `.wav` clips, and procedural SFX on Kerf's shared flicks `TempoMap`, spatialize any
  instrument inside real 3D room geometry, audition up to 8 sound-design variations in one stereo
  WAV (`audition_sheet`), and export directly to editable `.kerf` timelines.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Sequence

from .sfx import _run_audio_json


def _warn_legacy_daw(symbol: str, *, stacklevel: int = 3) -> None:
    """Emit a deprecation notice advising migration to Post-DAW Layer-P `World` APIs."""
    warnings.warn(
        f"`kpy.music.{symbol}` is deprecated in Post-DAW Kerf v2; migrate to "
        "`World.add_acoustic_body`, `World.add_circuit`, and `World.annotate` "
        "(with `kpy.music.AtomicGraph` for 5-Atom physical sound graphs).",
        DeprecationWarning,
        stacklevel=stacklevel,
    )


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


def note_hz(name: str) -> float:
    """Convert a musical note name (`'C4'`, `'F#3'`, `'Bb2'`) to exact Hz (`A4 = 440 Hz`)."""
    s = name.strip()
    if not s:
        return 440.0
    base_map = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    base = base_map.get(s[0].upper(), 9)
    idx = 1
    accidental = 0
    while idx < len(s):
        ch = s[idx]
        if ch == "#":
            accidental += 1
            idx += 1
        elif ch in ("b", "B"):
            accidental -= 1
            idx += 1
        else:
            break
    try:
        octave = int(s[idx:])
    except ValueError:
        octave = 4
    midi = (octave + 1) * 12 + base + accidental
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


@dataclass(frozen=True)
class GestureCurve:
    """Piecewise-linear normalized continuous gesture trajectory `(t_norm in [0, 1], value)`."""

    points: tuple[tuple[float, float], ...] = ((0.0, 1.0), (1.0, 1.0))

    @classmethod
    def constant(cls, value: float) -> "GestureCurve":
        v = float(value)
        return cls(((0.0, v), (1.0, v)))

    @classmethod
    def from_points(cls, points: Sequence[tuple[float, float]]) -> "GestureCurve":
        ordered = tuple(sorted((float(t), float(v)) for t, v in points))
        return cls(ordered or ((0.0, 1.0), (1.0, 1.0)))

    def to_spec(self) -> dict[str, Any]:
        return {"points": [[float(t), float(v)] for t, v in self.points]}


@dataclass(frozen=True)
class ScoreNote:
    """One expressive continuous-gesture musical event (deprecated; prefer `World.annotate`)."""

    beat: float
    duration_beats: float
    freq_hz: float
    velocity: float = 0.78
    brightness: float = 0.55
    micro_ms: float = 0.0
    glide_ms: float = 0.0
    vibrato: tuple[float, float, float] = (0.0, 0.0, 0.25)
    sustain_pedal: bool = False
    expression: GestureCurve = field(default_factory=GestureCurve)

    def __post_init__(self) -> None:
        _warn_legacy_daw("ScoreNote")

    @classmethod
    def named(
        cls,
        beat: float,
        duration_beats: float,
        note: str,
        *,
        velocity: float = 0.78,
        brightness: float = 0.55,
        micro_ms: float = 0.0,
        glide_ms: float = 0.0,
        vibrato: tuple[float, float, float] = (0.0, 0.0, 0.25),
        sustain_pedal: bool = False,
        expression: GestureCurve | None = None,
    ) -> "ScoreNote":
        return cls(
            beat=float(beat),
            duration_beats=float(duration_beats),
            freq_hz=note_hz(note),
            velocity=float(velocity),
            brightness=float(brightness),
            micro_ms=float(micro_ms),
            glide_ms=float(glide_ms),
            vibrato=(float(vibrato[0]), float(vibrato[1]), float(vibrato[2])),
            sustain_pedal=bool(sustain_pedal),
            expression=expression or GestureCurve.constant(1.0),
        )

    def to_spec(self) -> dict[str, Any]:
        return {
            "beat": float(self.beat),
            "duration_beats": float(self.duration_beats),
            "freq_hz": float(self.freq_hz),
            "velocity": float(self.velocity),
            "brightness": float(self.brightness),
            "micro_ms": float(self.micro_ms),
            "glide_ms": float(self.glide_ms),
            "vibrato": [float(self.vibrato[0]), float(self.vibrato[1]), float(self.vibrato[2])],
            "sustain_pedal": bool(self.sustain_pedal),
            "expression": self.expression.to_spec(),
        }


@dataclass
class Score:
    """Mutable expressive continuous-gesture score builder (deprecated; prefer `World.annotate`)."""

    tempo_map: TempoMap = field(default_factory=TempoMap)
    notes: list[ScoreNote] = field(default_factory=list)
    macro_brightness: GestureCurve | None = None

    def __post_init__(self) -> None:
        _warn_legacy_daw("Score")

    @classmethod
    def at_bpm(cls, bpm: float) -> "Score":
        return cls(tempo_map=TempoMap.constant(bpm))

    def note(
        self,
        beat: float,
        duration_beats: float,
        pitch: str | float,
        *,
        velocity: float = 0.78,
        brightness: float = 0.55,
        micro_ms: float = 0.0,
        glide_ms: float = 0.0,
        vibrato: tuple[float, float, float] = (0.0, 0.0, 0.25),
        sustain_pedal: bool = False,
        expression: GestureCurve | None = None,
    ) -> "Score":
        freq = note_hz(pitch) if isinstance(pitch, str) else float(pitch)
        self.notes.append(
            ScoreNote(
                beat=float(beat),
                duration_beats=float(duration_beats),
                freq_hz=freq,
                velocity=float(velocity),
                brightness=float(brightness),
                micro_ms=float(micro_ms),
                glide_ms=float(glide_ms),
                vibrato=(float(vibrato[0]), float(vibrato[1]), float(vibrato[2])),
                sustain_pedal=bool(sustain_pedal),
                expression=expression or GestureCurve.constant(1.0),
            )
        )
        return self

    def chord(
        self,
        beat: float,
        duration_beats: float,
        pitches: Sequence[str | float],
        *,
        velocity: float = 0.78,
        brightness: float = 0.55,
        roll_ms: float = 14.0,
        sustain_pedal: bool = False,
    ) -> "Score":
        n_voices = len(pitches)
        for idx, p in enumerate(pitches):
            bal = 1.05 if idx + 1 == n_voices else (0.96 if idx == 0 else 0.86)
            vel = max(0.05, min(1.0, float(velocity) * bal))
            self.note(
                beat,
                duration_beats,
                p,
                velocity=vel,
                brightness=brightness,
                micro_ms=idx * float(roll_ms),
                sustain_pedal=sustain_pedal,
            )
        return self

    def arpeggio(
        self,
        start_beat: float,
        step_beats: float,
        pitches: Sequence[str | float],
        *,
        note_beats: float | None = None,
        velocity: float = 0.74,
        brightness: float = 0.60,
        sustain_pedal: bool = True,
    ) -> "Score":
        dur = float(note_beats if note_beats is not None else step_beats * 1.6)
        for idx, p in enumerate(pitches):
            self.note(
                start_beat + idx * float(step_beats),
                dur,
                p,
                velocity=velocity,
                brightness=brightness,
                sustain_pedal=sustain_pedal,
            )
        return self

    def to_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = {
            "tempo_map": self.tempo_map.to_spec(),
            "notes": [n.to_spec() for n in self.notes],
        }
        if self.macro_brightness is not None:
            spec["macro_brightness"] = self.macro_brightness.to_spec()
        return spec


@dataclass(frozen=True)
class AnalogAliveness:
    component_spread: float = 0.022
    thermal_drift: float = 0.012
    rail_sag: float = 0.16
    stereo_spread: float = 0.65

    def to_spec(self) -> dict[str, Any]:
        return {
            "component_spread": float(self.component_spread),
            "thermal_drift": float(self.thermal_drift),
            "rail_sag": float(self.rail_sag),
            "stereo_spread": float(self.stereo_spread),
        }


@dataclass(frozen=True)
class BusFx:
    chorus: tuple[float, float, float] | None = None
    tape: tuple[float, float, float, float] | None = (1.15, 0.35, 0.35, 0.08)
    hall_reverb: tuple[float, float, float, float, float] | None = None
    bus_hp_hz: float = 24.0
    output_gain: float = 0.85

    def to_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = {
            "bus_hp_hz": float(self.bus_hp_hz),
            "output_gain": float(self.output_gain),
        }
        if self.chorus is not None:
            spec["chorus"] = [float(x) for x in self.chorus]
        if self.tape is not None:
            spec["tape"] = [float(x) for x in self.tape]
        if self.hall_reverb is not None:
            spec["hall_reverb"] = [float(x) for x in self.hall_reverb]
        return spec


@dataclass(frozen=True)
class AnalogVoice:
    """Declarative 4x-oversampled continuous-time analog/TZFM/wavefolder voice circuit."""

    osc1_wave: str = "saw"
    osc2_wave: str = "pulse"
    osc2_detune_cents: float = 8.5
    osc2_semitones: float = 0.0
    osc2_mix: float = 0.82
    sub_level: float = 0.32
    noise_level: float = 0.025
    pulse_width: float = 0.44
    pwm_rate_hz: float = 0.42
    pwm_depth: float = 0.24
    tzfm_index: float = 0.0
    tzfm_decay_sec: float = 0.0
    hard_sync: bool = False
    filter_kind: str = "ladder4p"
    cutoff_hz: float = 620.0
    resonance: float = 0.34
    filter_drive: float = 1.55
    filter_morph: float = 0.35
    key_track: float = 0.55
    filter_env_hz: float = 2900.0
    vel_to_cutoff: float = 0.45
    shaper: str | None = None
    shaper_drive: float = 1.0
    amp_adsr: tuple[float, float, float, float] = (0.38, 0.9, 0.82, 1.85)
    filt_adsr: tuple[float, float, float, float] = (0.55, 1.4, 0.45, 1.4)
    gain: float = 0.52

    def __post_init__(self) -> None:
        _warn_legacy_daw("AnalogVoice")

    def to_engine_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = {
            "engine": "analog",
            "osc1_wave": self.osc1_wave,
            "osc2_wave": self.osc2_wave,
            "osc2_detune_cents": float(self.osc2_detune_cents),
            "osc2_semitones": float(self.osc2_semitones),
            "osc2_mix": float(self.osc2_mix),
            "sub_level": float(self.sub_level),
            "noise_level": float(self.noise_level),
            "pulse_width": float(self.pulse_width),
            "pwm_rate_hz": float(self.pwm_rate_hz),
            "pwm_depth": float(self.pwm_depth),
            "tzfm_index": float(self.tzfm_index),
            "tzfm_decay_sec": float(self.tzfm_decay_sec),
            "hard_sync": bool(self.hard_sync),
            "filter_kind": self.filter_kind,
            "cutoff_hz": float(self.cutoff_hz),
            "resonance": float(self.resonance),
            "filter_drive": float(self.filter_drive),
            "filter_morph": float(self.filter_morph),
            "key_track": float(self.key_track),
            "filter_env_hz": float(self.filter_env_hz),
            "vel_to_cutoff": float(self.vel_to_cutoff),
            "shaper_drive": float(self.shaper_drive),
            "amp_adsr": [float(x) for x in self.amp_adsr],
            "filt_adsr": [float(x) for x in self.filt_adsr],
            "gain": float(self.gain),
        }
        if self.shaper is not None:
            spec["shaper"] = self.shaper
        return spec


@dataclass(frozen=True)
class StiffStringVoice:
    """Unconditionally passive SAV O(M) Euler–Bernoulli stiff string + Hunt–Crossley hammer (deprecated)."""

    num_modes: int = 48
    inharmonicity: float = 0.00028
    decay_base: float = 0.28
    decay_hf: float = 1.4e-8
    tension_nonlinearity: float = 0.18
    strike_pos: float = 0.125
    pickup_pos: float = 0.085
    hammer_exponent: float = 2.35
    hammer_stiffness: float = 9.0e5
    hammer_mass: float = 0.80
    unison_cents: float = 0.68
    unison_count: int = 2
    sympathetic_coupling: float = 0.20
    mechanical_noise: float = 0.18
    pickup_drive: float = 0.0
    body: str = "spruce_soundboard"

    def __post_init__(self) -> None:
        _warn_legacy_daw("StiffStringVoice")

    def to_engine_spec(self) -> dict[str, Any]:
        return {
            "engine": "stiff_string",
            "config": {
                "num_modes": int(self.num_modes),
                "inharmonicity": float(self.inharmonicity),
                "decay_base": float(self.decay_base),
                "decay_hf": float(self.decay_hf),
                "tension_nonlinearity": float(self.tension_nonlinearity),
                "strike_pos": float(self.strike_pos),
                "pickup_pos": float(self.pickup_pos),
                "hammer_exponent": float(self.hammer_exponent),
                "hammer_stiffness": float(self.hammer_stiffness),
                "hammer_mass": float(self.hammer_mass),
                "unison_cents": float(self.unison_cents),
                "unison_count": int(self.unison_count),
                "sympathetic_coupling": float(self.sympathetic_coupling),
                "mechanical_noise": float(self.mechanical_noise),
                "pickup_drive": float(self.pickup_drive),
            },
            "body": self.body,
        }


@dataclass(frozen=True)
class SynthPatch:
    """Complete open-source declarative pure-code instrument patch (deprecated; prefer `World.add_acoustic_body`)."""

    name: str
    engine: AnalogVoice | StiffStringVoice | dict[str, Any]
    polyphony: int = 8
    seed: int = 1
    aliveness: AnalogAliveness = field(default_factory=AnalogAliveness)
    bus_fx: BusFx = field(default_factory=BusFx)

    def __post_init__(self) -> None:
        _warn_legacy_daw("SynthPatch")

    def with_overrides(self, **kwargs: Any) -> "SynthPatch":
        return replace(self, **kwargs)

    def to_spec(self) -> dict[str, Any]:
        eng = self.engine.to_engine_spec() if hasattr(self.engine, "to_engine_spec") else dict(self.engine)
        return {
            "name": self.name,
            "polyphony": int(self.polyphony),
            "seed": int(self.seed),
            "engine": eng,
            "aliveness": self.aliveness.to_spec(),
            "bus_fx": self.bus_fx.to_spec(),
        }


RECIPE_NAMES: tuple[str, ...] = (
    "vintage_analog_pad",
    "moog_ladder_bass",
    "ms20_resonant_lead",
    "tzfm_wavefold_bell",
    "sav_felt_piano",
    "sav_electric_tine",
    "sav_acoustic_guitar",
    "phs_reed_horn",
    "phs_bowed_cello",
)


@dataclass(frozen=True)
class SpatialRoom:
    """3D BVH/ARC room stage coupling any synth render directly into physical room acoustics."""

    emitter: dict[str, Any] = field(
        default_factory=lambda: {
            "id": "instrument",
            "position": [0.0, 1.2, -3.0],
            "velocity": [0.0, 0.0, 0.0],
            "forward": [0.0, 0.0, 1.0],
            "directivity": 0.0,
            "gain": 1.0,
        }
    )
    listener: dict[str, Any] = field(
        default_factory=lambda: {
            "pose": {"rot": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}, "trans": [0.0, 0.0, 2.0]},
            "velocity": [0.0, 0.0, 0.0],
        }
    )
    walls: Sequence[dict[str, Any]] = ()
    room_size: tuple[float, float, float] | None = (14.0, 6.0, 18.0)
    room_material: str = "wood"

    def to_spec(self) -> dict[str, Any]:
        em = self.emitter.to_spec() if hasattr(self.emitter, "to_spec") else dict(self.emitter)
        li = self.listener.to_spec() if hasattr(self.listener, "to_spec") else dict(self.listener)
        spec: dict[str, Any] = {
            "emitter": em,
            "listener": li,
            "walls": [w.to_spec() if hasattr(w, "to_spec") else dict(w) for w in self.walls],
            "room_material": str(self.room_material),
        }
        if self.room_size is not None:
            spec["room_size"] = [float(c) for c in self.room_size]
        return spec


@dataclass(frozen=True)
class AuditionCandidate:
    """One pure-code timbre variation (or recorded WAV) inside an 8-slot `audition_sheet` (deprecated)."""

    id: str
    name: str
    recipe: str | None = None
    patch: SynthPatch | dict[str, Any] | None = None
    seed: int = 1
    wav_path: str | Path | None = None

    def __post_init__(self) -> None:
        _warn_legacy_daw("AuditionCandidate")

    def to_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = {"id": self.id, "name": self.name, "seed": int(self.seed)}
        if self.recipe is not None:
            spec["recipe"] = self.recipe
        if self.patch is not None:
            spec["patch"] = self.patch.to_spec() if isinstance(self.patch, SynthPatch) else dict(self.patch)
        if self.wav_path is not None:
            spec["wav_path"] = str(self.wav_path)
        return spec


@dataclass(frozen=True)
class AnalogFx:
    """Pure-code continuous-time track/bus coloration (`tape`, `chorus`, `hall_reverb`, ZDF filters, `body_resonator`)."""

    kind: str = "tape"
    drive: float = 1.2
    cutoff: float = 4000.0
    resonance: float = 0.25
    tone: float = 0.45
    rate: float = 0.5
    decay: float = 2.2
    seed: int = 1
    mix: float = 1.0

    def to_spec(self) -> dict[str, Any]:
        return {
            "fx": "analog_fx",
            "kind": self.kind,
            "drive": float(self.drive),
            "cutoff": float(self.cutoff),
            "resonance": float(self.resonance),
            "tone": float(self.tone),
            "rate": float(self.rate),
            "decay": float(self.decay),
            "seed": int(self.seed),
            "mix": float(self.mix),
        }


@dataclass(frozen=True)
class Eq3Fx:
    low: float = 0.0
    mid: float = 0.0
    high: float = 0.0

    def to_spec(self) -> dict[str, Any]:
        return {"fx": "eq3", "low": float(self.low), "mid": float(self.mid), "high": float(self.high)}


@dataclass(frozen=True)
class CompressorFx:
    threshold_db: float = -18.0
    ratio: float = 3.0
    attack_ms: float = 10.0
    release_ms: float = 100.0
    makeup_db: float = 0.0

    def to_spec(self) -> dict[str, Any]:
        return {
            "fx": "compressor",
            "threshold_db": float(self.threshold_db),
            "ratio": float(self.ratio),
            "attack_ms": float(self.attack_ms),
            "release_ms": float(self.release_ms),
            "makeup_db": float(self.makeup_db),
        }


@dataclass(frozen=True)
class LimiterFx:
    limit_db: float = -1.0
    release_ms: float = 50.0

    def to_spec(self) -> dict[str, Any]:
        return {"fx": "limiter", "limit_db": float(self.limit_db), "release_ms": float(self.release_ms)}


@dataclass(frozen=True)
class DelayFx:
    time_ms: float = 250.0
    feedback: float = 0.35
    mix: float = 0.30

    def to_spec(self) -> dict[str, Any]:
        return {
            "fx": "delay",
            "time_ms": float(self.time_ms),
            "feedback": float(self.feedback),
            "mix": float(self.mix),
        }


DawFx = AnalogFx | Eq3Fx | CompressorFx | LimiterFx | DelayFx


@dataclass(frozen=True)
class PlacedScore:
    score: Score | dict[str, Any]
    start_beat: float = 0.0

    def __post_init__(self) -> None:
        _warn_legacy_daw("PlacedScore")

    def to_spec(self) -> dict[str, Any]:
        return {
            "start_beat": float(self.start_beat),
            "score": self.score.to_spec() if isinstance(self.score, Score) else dict(self.score),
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
    fx_chain: Sequence[DawFx | dict[str, Any]] = ()
    bus: str | None = None
    sends: Sequence[BusSend | dict[str, Any]] = ()

    def __post_init__(self) -> None:
        _warn_legacy_daw("DawTrack")

    @classmethod
    def synth(
        cls,
        id: str,
        clips: Sequence[PlacedScore | Score | dict[str, Any]],
        *,
        recipe: str | None = None,
        patch: SynthPatch | dict[str, Any] | None = None,
        seed: int = 1,
        name: str = "",
        gain_db: float = 0.0,
        pan: float = 0.0,
        mute: bool = False,
        solo: bool = False,
        fx_chain: Sequence[DawFx | dict[str, Any]] = (),
        bus: str | None = None,
        sends: Sequence[BusSend | dict[str, Any]] = (),
    ) -> "DawTrack":
        norm_clips: list[dict[str, Any]] = []
        for c in clips:
            if isinstance(c, PlacedScore):
                norm_clips.append(c.to_spec())
            elif isinstance(c, Score):
                norm_clips.append(PlacedScore(score=c, start_beat=0.0).to_spec())
            else:
                norm_clips.append(dict(c))
        src: dict[str, Any] = {"kind": "synth", "seed": int(seed), "clips": norm_clips}
        if recipe is not None:
            src["recipe"] = recipe
        if patch is not None:
            src["patch"] = patch.to_spec() if isinstance(patch, SynthPatch) else dict(patch)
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
        fx_chain: Sequence[DawFx | dict[str, Any]] = (),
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
        fx_chain: Sequence[DawFx | dict[str, Any]] = (),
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
            "fx_chain": [s.to_spec() if hasattr(s, "to_spec") else dict(s) for s in self.fx_chain],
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
    fx_chain: Sequence[DawFx | dict[str, Any]] = ()

    def __post_init__(self) -> None:
        _warn_legacy_daw("DawBus")

    def to_spec(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name or self.id,
            "gain_db": float(self.gain_db),
            "pan": float(self.pan),
            "fx_chain": [s.to_spec() if hasattr(s, "to_spec") else dict(s) for s in self.fx_chain],
        }


@dataclass(frozen=True)
class DawProject:
    name: str = ""
    tempo_map: TempoMap = field(default_factory=TempoMap)
    tracks: Sequence[DawTrack | dict[str, Any]] = ()
    buses: Sequence[DawBus | dict[str, Any]] = ()
    master_fx: Sequence[DawFx | dict[str, Any]] = ()
    master_gain_db: float = 0.0
    duration_beats: float | None = None
    tail_sec: float = 1.5

    def __post_init__(self) -> None:
        _warn_legacy_daw("DawProject")

    def to_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = {
            "name": self.name,
            "tempo_map": self.tempo_map.to_spec(),
            "tail_sec": float(self.tail_sec),
            "tracks": [t.to_spec() if isinstance(t, DawTrack) else dict(t) for t in self.tracks],
            "buses": [b.to_spec() if isinstance(b, DawBus) else dict(b) for b in self.buses],
            "master_fx": [s.to_spec() if hasattr(s, "to_spec") else dict(s) for s in self.master_fx],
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


def list_recipes(*, seed: int = 1, base_dir: Path | None = None) -> dict[str, Any]:
    """List all legacy Sound Physics recipes (deprecated; prefer `World.add_acoustic_body`)."""
    _warn_legacy_daw("list_recipes", stacklevel=2)
    return _run_audio_json({"op": "list_recipes", "seed": int(seed)}, base_dir=base_dir)


def render_synth(
    score: Score | dict[str, Any],
    out: str | Path,
    *,
    recipe: str | None = None,
    patch: SynthPatch | dict[str, Any] | None = None,
    seed: int = 1,
    tail_sec: float = 1.5,
    spatial: SpatialRoom | dict[str, Any] | None = None,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Render a legacy `SynthPatch` + `Score` to 48 kHz WAV (deprecated; prefer `World.add_acoustic_body`)."""
    _warn_legacy_daw("render_synth", stacklevel=2)
    payload: dict[str, Any] = {
        "op": "render_synth",
        "seed": int(seed),
        "score": score.to_spec() if isinstance(score, Score) else dict(score),
        "tail_sec": float(tail_sec),
        "out": str(out),
    }
    if recipe is not None:
        payload["recipe"] = recipe
    if patch is not None:
        payload["patch"] = patch.to_spec() if isinstance(patch, SynthPatch) else dict(patch)
    if spatial is not None:
        payload["spatial"] = spatial.to_spec() if isinstance(spatial, SpatialRoom) else dict(spatial)
    return _run_audio_json(payload, base_dir=base_dir)


def audition_sheet(
    candidates: Sequence[AuditionCandidate | dict[str, Any]],
    out: str | Path,
    *,
    backing_wav: str | Path | None = None,
    score: Score | dict[str, Any] | None = None,
    slot_duration_sec: float = 1.8,
    gap_sec: float = 0.15,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Render up to 8 legacy timbre variations into ONE stereo Audio Contact Sheet WAV (deprecated)."""
    _warn_legacy_daw("audition_sheet", stacklevel=2)
    payload: dict[str, Any] = {
        "op": "audition_sheet",
        "candidates": [
            c.to_spec() if isinstance(c, AuditionCandidate) else dict(c) for c in candidates
        ],
        "slot_duration_sec": float(slot_duration_sec),
        "gap_sec": float(gap_sec),
        "out": str(out),
    }
    if backing_wav is not None:
        payload["backing_wav"] = str(backing_wav)
    if score is not None:
        payload["score"] = score.to_spec() if isinstance(score, Score) else dict(score)
    return _run_audio_json(payload, base_dir=base_dir)


def analyze_wav(
    wav_path: str | Path,
    *,
    backing_wav: str | Path | None = None,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Extract 24-band ERB perceptual fingerprint, loudness, and optional mix masking overlap from a WAV."""
    payload: dict[str, Any] = {"op": "analyze_wav", "wav_path": str(wav_path)}
    if backing_wav is not None:
        payload["backing_wav"] = str(backing_wav)
    return _run_audio_json(payload, base_dir=base_dir)


def render_arrangement(
    project: DawProject | dict[str, Any],
    out: str | Path,
    *,
    stems_out: str | Path | None = None,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Render a legacy multi-track DAW arrangement (deprecated; prefer `World.add_acoustic_body` + `World.annotate`)."""
    _warn_legacy_daw("render_arrangement", stacklevel=2)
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
    """Compile a legacy DAW arrangement into a `.kerf` timeline (deprecated; prefer `World.to_kerf`)."""
    _warn_legacy_daw("export_kerf_project", stacklevel=2)
    payload: dict[str, Any] = {
        "op": "export_kerf_project",
        "project": project.to_spec() if isinstance(project, DawProject) else dict(project),
    }
    if out is not None:
        payload["out"] = str(out)
    return _run_audio_json(payload, base_dir=base_dir)


# ================================================================================================
# Unified Exterior-GENERIC 5-Atom Sound Physics Graph Builder (Zero Instrument/Plugin Classes!)
# ================================================================================================


class AtomicGraph:
    """Declarative Exterior-GENERIC 5-Atom physical sound graph builder for music & sound design.

    Constructs arbitrary acoustic, mechanical, and nonlinear electronic systems strictly from
    Kerf's unified Layer-2 Exterior-GENERIC five physical primitives (`Storage`, `WaveLine`,
    `ModalField` / `AtomCochainField`, `PortLaw`, `Junction` / `AtomDiracPort`) plus virtual
    stereo Rayleigh–Kirchhoff microphone arrays and Weyl/GOE high-frequency diffuse tails.
    """

    def __init__(
        self,
        *,
        oversample: int = 1,
        output_gain: float = 1.0,
        soft_clip: bool = False,
    ) -> None:
        self._num_nodes = 1  # Node 0 is always Kirchhoff ground / reference.
        self.oversample = max(1, int(oversample))
        self.output_gain = float(output_gain)
        self.soft_clip = bool(soft_clip)
        self.storages: list[dict[str, Any]] = []
        self.wavelines: list[dict[str, Any]] = []
        self.modals: list[dict[str, Any]] = []
        self.port_laws: list[dict[str, Any]] = []
        self.junctions: list[dict[str, Any]] = []
        self.outputs: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.curves: list[dict[str, Any]] = []

    def node(self) -> int:
        """Allocate a new free Kirchhoff node (`>= 1`)."""
        nid = self._num_nodes
        self._num_nodes += 1
        return nid

    @staticmethod
    def port(pos: int, neg: int = 0) -> dict[str, int]:
        return {"pos": int(pos), "neg": int(neg)}

    def add_capacitor(self, pos: int, c: float, *, neg: int = 0, initial_e: float = 0.0) -> int:
        idx = len(self.storages)
        self.storages.append(
            {"kind": "capacitive", "port": self.port(pos, neg), "c": float(c), "initial_e": float(initial_e)}
        )
        return idx

    def add_inductor(self, pos: int, l: float, *, neg: int = 0, initial_f: float = 0.0) -> int:
        idx = len(self.storages)
        self.storages.append(
            {"kind": "inductive", "port": self.port(pos, neg), "l": float(l), "initial_f": float(initial_f)}
        )
        return idx

    def add_waveline_uniform(
        self,
        left: tuple[int, int] | int,
        right: tuple[int, int] | int,
        *,
        z0: float = 1.0,
        delay_samples: float = 128.0,
        loss_gain: float = 0.99,
        lp_alpha: float = 0.15,
    ) -> int:
        pl = self.port(*left) if isinstance(left, tuple) else self.port(left)
        pr = self.port(*right) if isinstance(right, tuple) else self.port(right)
        idx = len(self.wavelines)
        self.wavelines.append(
            {
                "kind": "uniform",
                "port_left": pl,
                "port_right": pr,
                "z0": float(z0),
                "delay_samples": float(delay_samples),
                "loss_gain": float(loss_gain),
                "lp_alpha": float(lp_alpha),
            }
        )
        return idx

    def add_waveline_tapered(
        self,
        left: tuple[int, int] | int,
        right: tuple[int, int] | int,
        *,
        z_base: float = 1.0,
        areas: Sequence[float],
        total_delay_samples: float,
        loss_gain: float = 0.99,
        lp_alpha: float = 0.16,
        burgers: float = 0.0,
    ) -> int:
        pl = self.port(*left) if isinstance(left, tuple) else self.port(left)
        pr = self.port(*right) if isinstance(right, tuple) else self.port(right)
        idx = len(self.wavelines)
        self.wavelines.append(
            {
                "kind": "tapered",
                "port_left": pl,
                "port_right": pr,
                "z_base": float(z_base),
                "areas": [float(a) for a in areas],
                "total_delay_samples": float(total_delay_samples),
                "loss_gain": float(loss_gain),
                "lp_alpha": float(lp_alpha),
                "burgers": float(burgers),
            }
        )
        return idx

    def add_modal(
        self,
        source: dict[str, Any],
        *,
        mics: dict[str, Any] | None = None,
        rmt_tail: dict[str, Any] | None = None,
        initial_v: Sequence[tuple[int, float]] = (),
    ) -> int:
        idx = len(self.modals)
        entry: dict[str, Any] = {
            "source": dict(source),
            "initial_v": [[int(m), float(v)] for m, v in initial_v],
        }
        if mics is not None:
            entry["mics"] = dict(mics)
        if rmt_tail is not None:
            entry["rmt_tail"] = dict(rmt_tail)
        self.modals.append(entry)
        return idx

    def add_port_law(self, spec: dict[str, Any]) -> int:
        idx = len(self.port_laws)
        self.port_laws.append(dict(spec))
        return idx

    def add_conductance(self, pos: int, g: float, *, neg: int = 0, seed: int = 1) -> int:
        return self.add_port_law(
            {"kind": "linear_conductance", "port": self.port(pos, neg), "g": float(g), "seed": int(seed)}
        )

    def add_flow_source(self, pos: int, value: float = 0.0, *, neg: int = 0, seed: int = 1) -> int:
        return self.add_port_law(
            {"kind": "flow_source", "port": self.port(pos, neg), "value": float(value), "seed": int(seed)}
        )

    def add_tanh_junction(
        self,
        pos: int,
        *,
        neg: int = 0,
        i_sat: float = 1.0,
        v_t: float = 1.0,
        bias: float = 0.0,
        asym: float = 0.0,
        seed: int = 1,
    ) -> int:
        return self.add_port_law(
            {
                "kind": "tanh_junction",
                "port": self.port(pos, neg),
                "i_sat": float(i_sat),
                "v_t": float(v_t),
                "bias": float(bias),
                "asym": float(asym),
                "seed": int(seed),
            }
        )

    def add_unilateral_contact(
        self,
        pos: int,
        neg: int,
        *,
        stiffness: float,
        alpha: float = 1.5,
        beta: float = 0.0003,
        gap: float = 0.0005,
        disp: float = 0.0,
        rattle_gain: float = 0.0,
        seed: int = 1,
    ) -> int:
        return self.add_port_law(
            {
                "kind": "unilateral_contact",
                "port": self.port(pos, neg),
                "stiffness": float(stiffness),
                "alpha": float(alpha),
                "beta": float(beta),
                "gap": float(gap),
                "disp": float(disp),
                "rattle_gain": float(rattle_gain),
                "seed": int(seed),
            }
        )

    def add_stribeck_bow(
        self,
        pos: int,
        *,
        neg: int = 0,
        v_bow: float = 0.35,
        f_normal: float = 6.0,
        v_scale: float = 0.22,
        mu_static: float = 1.25,
        mu_dyn: float = 0.20,
        rosin_noise: float = 0.025,
        seed: int = 1,
    ) -> int:
        return self.add_port_law(
            {
                "kind": "stribeck_friction",
                "port": self.port(pos, neg),
                "v_bow": float(v_bow),
                "f_normal": float(f_normal),
                "v_scale": float(v_scale),
                "mu_static": float(mu_static),
                "mu_dyn": float(mu_dyn),
                "rosin_noise": float(rosin_noise),
                "seed": int(seed),
            }
        )

    def add_magnetic_core(
        self,
        pos: int,
        *,
        neg: int = 0,
        l_unsat: float = 0.010,
        mu_ratio: float = 6.5,
        phi_sat: float = 0.014,
        k_pin: float = 0.35,
        c_rev: float = 0.25,
        g_loss: float = 0.40,
        seed: int = 1,
    ) -> int:
        return self.add_port_law(
            {
                "kind": "magnetic_core",
                "port": self.port(pos, neg),
                "l_unsat": float(l_unsat),
                "mu_ratio": float(mu_ratio),
                "phi_sat": float(phi_sat),
                "k_pin": float(k_pin),
                "c_rev": float(c_rev),
                "g_loss": float(g_loss),
                "seed": int(seed),
            }
        )

    def add_triode(
        self,
        pos: int,
        *,
        neg: int = 0,
        g_plate: float = 1.4,
        v_sat: float = 0.55,
        asym: float = 0.30,
        v_grid_knee: float = 0.30,
        g_grid: float = 0.50,
        seed: int = 1,
    ) -> int:
        return self.add_port_law(
            {
                "kind": "triode_valve",
                "port": self.port(pos, neg),
                "g_plate": float(g_plate),
                "v_sat": float(v_sat),
                "asym": float(asym),
                "v_grid_knee": float(v_grid_knee),
                "g_grid": float(g_grid),
                "seed": int(seed),
            }
        )

    def add_opto_cell(
        self,
        pos: int,
        *,
        neg: int = 0,
        g_dark: float = 0.05,
        g_max: float = 14.0,
        v_thresh: float = 0.08,
        gamma: float = 1.45,
        tau_attack: float = 0.010,
        tau_fast: float = 0.060,
        tau_slow: float = 0.800,
        slow_mix: float = 0.40,
        sidechain_drive: float = -1.0,
        seed: int = 1,
    ) -> int:
        return self.add_port_law(
            {
                "kind": "opto_cell",
                "port": self.port(pos, neg),
                "g_dark": float(g_dark),
                "g_max": float(g_max),
                "v_thresh": float(v_thresh),
                "gamma": float(gamma),
                "tau_attack": float(tau_attack),
                "tau_fast": float(tau_fast),
                "tau_slow": float(tau_slow),
                "slow_mix": float(slow_mix),
                "sidechain_drive": float(sidechain_drive),
                "seed": int(seed),
            }
        )

    def add_gyrator(self, a_pos: int, b_pos: int, g: float, *, a_neg: int = 0, b_neg: int = 0) -> int:
        idx = len(self.junctions)
        self.junctions.append(
            {"kind": "gyrator", "a": self.port(a_pos, a_neg), "b": self.port(b_pos, b_neg), "g": float(g)}
        )
        return idx

    def add_transformer(self, a_pos: int, b_pos: int, ratio: float, *, a_neg: int = 0, b_neg: int = 0) -> int:
        idx = len(self.junctions)
        self.junctions.append(
            {
                "kind": "transformer",
                "a": self.port(a_pos, a_neg),
                "b": self.port(b_pos, b_neg),
                "ratio": float(ratio),
            }
        )
        return idx

    def add_orthogonal_scatter(self, endpoints: Sequence[tuple[int, bool]]) -> int:
        idx = len(self.junctions)
        self.junctions.append(
            {"kind": "orthogonal_scatter", "endpoints": [[int(w), bool(r)] for w, r in endpoints]}
        )
        return idx

    def tap_modal_stereo(self, modal_id: int, gain_l: float = 1.0, gain_r: float = 1.0) -> None:
        self.outputs.append(
            {"kind": "modal_stereo", "modal_id": int(modal_id), "gain_l": float(gain_l), "gain_r": float(gain_r)}
        )

    def tap_node(self, node: int, gain_l: float = 1.0, gain_r: float = 1.0) -> None:
        self.outputs.append(
            {"kind": "node_effort", "node": int(node), "gain_l": float(gain_l), "gain_r": float(gain_r)}
        )

    def tap_waveline(
        self, waveline_id: int, *, is_right: bool = False, gain_l: float = 1.0, gain_r: float = 1.0
    ) -> None:
        self.outputs.append(
            {
                "kind": "wave_line_out",
                "waveline_id": int(waveline_id),
                "is_right": bool(is_right),
                "gain_l": float(gain_l),
                "gain_r": float(gain_r),
            }
        )

    def strike(
        self,
        time_sec: float,
        storage_id: int,
        velocity: float,
        *,
        contact_id: int | None = None,
        reset_disp: float | None = None,
    ) -> None:
        ev: dict[str, Any] = {
            "op": "strike",
            "time_sec": float(time_sec),
            "storage_id": int(storage_id),
            "velocity": float(velocity),
        }
        if contact_id is not None:
            ev["contact_id"] = int(contact_id)
        if reset_disp is not None:
            ev["reset_disp"] = float(reset_disp)
        self.events.append(ev)

    def automate(self, target: dict[str, Any], points: Sequence[tuple[float, float]]) -> None:
        self.curves.append(
            {"target": dict(target), "points": [[float(t), float(v)] for t, v in points]}
        )

    def to_spec(self) -> dict[str, Any]:
        return {
            "num_nodes": self._num_nodes,
            "oversample": self.oversample,
            "storages": self.storages,
            "wavelines": self.wavelines,
            "modals": self.modals,
            "port_laws": self.port_laws,
            "junctions": self.junctions,
            "outputs": self.outputs,
            "events": self.events,
            "curves": self.curves,
            "output_gain": self.output_gain,
            "soft_clip": self.soft_clip,
        }


def minimum_jerk_points(
    t_start: float,
    t_end: float,
    v_start: float,
    v_end: float,
    *,
    steps: int = 16,
) -> list[tuple[float, float]]:
    """Flash & Hogan (1985) C^2 minimum-jerk trajectory points for biomechanical phrasing."""
    n = max(2, int(steps))
    t0, t1 = float(t_start), float(t_end)
    v0, v1 = float(v_start), float(v_end)
    pts: list[tuple[float, float]] = []
    for i in range(n + 1):
        tau = i / n
        s = (tau**3) * (10.0 + tau * (-15.0 + 6.0 * tau))
        pts.append((t0 + (t1 - t0) * tau, v0 + (v1 - v0) * s))
    return pts


def render_atomic(
    graph: AtomicGraph | dict[str, Any],
    duration_sec: float,
    out: str | Path,
    *,
    spatial: SpatialRoom | dict[str, Any] | None = None,
    input_wav: str | Path | None = None,
    input_flow_source_id: int = 0,
    input_gain: float = 1.0,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Compile and render (or live re-amp) an arbitrary Exterior-GENERIC 5-Atom physical sound graph to 48 kHz WAV."""
    payload: dict[str, Any] = {
        "op": "render_atomic",
        "graph": graph.to_spec() if isinstance(graph, AtomicGraph) else dict(graph),
        "duration_sec": float(duration_sec),
        "out": str(out),
    }
    if spatial is not None:
        payload["spatial"] = spatial.to_spec() if isinstance(spatial, SpatialRoom) else dict(spatial)
    if input_wav is not None:
        payload["input_wav"] = str(input_wav)
        payload["input_flow_source_id"] = int(input_flow_source_id)
        payload["input_gain"] = float(input_gain)
    return _run_audio_json(payload, base_dir=base_dir)


