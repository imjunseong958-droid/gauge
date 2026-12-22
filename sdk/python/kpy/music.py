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

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Sequence

from .sfx import AcousticEmitter, AcousticListener, AcousticWall, _run_audio_json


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


VOWELS: tuple[str, ...] = ("a", "e", "i", "o", "u", "ae", "ih", "oo", "uh", "er")
"""Vowels a voice sings: father, bet, beet, bought, boot, bat, bit, book, but, bird."""


def _vowels(sing: str | Sequence[str]) -> tuple[str, ...]:
    """`"a i"`, `"a-i"` or `["a", "i"]` as checked vowel names."""
    names = tuple(sing.replace("-", " ").split()) if isinstance(sing, str) else tuple(sing)
    for name in names:
        if name not in VOWELS:
            raise ValueError(f"unknown vowel {name!r}; one of {', '.join(VOWELS)}")
    return names


@dataclass(frozen=True)
class ScoreNote:
    """One expressive continuous-gesture musical event (exact Hz pitch, timbre, micro-timing, glide, vibrato)."""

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
    sing: str | Sequence[str] = ()
    """Vowels a voice sings through the note (`"a i"`), from `VOWELS`; none is `a`."""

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
        sing: str | Sequence[str] = (),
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
            sing=_vowels(sing),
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
            **({"sing": list(_vowels(self.sing))} if self.sing else {}),
        }


@dataclass
class Score:
    """Mutable expressive continuous-gesture score builder on Kerf's exact `TempoMap`."""

    tempo_map: TempoMap = field(default_factory=TempoMap)
    notes: list[ScoreNote] = field(default_factory=list)
    macro_brightness: GestureCurve | None = None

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
        sing: str | Sequence[str] = (),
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
                sing=_vowels(sing),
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
    """Unconditionally passive SAV O(M) Euler–Bernoulli stiff string + Hunt–Crossley hammer."""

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
class SingingVoice:
    """Vocal folds and tract. `tract_cm` is about 17.5 for a man, 15 for a woman, 12 for a child, and
    `fold_mm` 16 and 10; `ring` and `breathiness` are 0..1; `singers` sing each note together."""

    tract_cm: float = 17.0
    fold_mm: float = 14.0
    ring: float = 0.7
    breathiness: float = 0.12
    vibrato: tuple[float, float, float] = (5.6, 45.0, 0.35)
    singers: int = 1

    def to_engine_spec(self) -> dict[str, Any]:
        return {
            "engine": "voice",
            "tract_cm": float(self.tract_cm),
            "fold_mm": float(self.fold_mm),
            "ring": float(self.ring),
            "breathiness": float(self.breathiness),
            "vibrato": [float(v) for v in self.vibrato],
            "singers": int(self.singers),
        }


@dataclass(frozen=True)
class SynthPatch:
    """Complete open-source declarative pure-code instrument patch (zero external plugins)."""

    name: str
    engine: AnalogVoice | StiffStringVoice | SingingVoice | dict[str, Any]
    polyphony: int = 8
    seed: int = 1
    aliveness: AnalogAliveness = field(default_factory=AnalogAliveness)
    bus_fx: BusFx = field(default_factory=BusFx)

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
    "acoustic_drum_kit",
    "solo_voice",
    "choir",
)


@dataclass(frozen=True)
class SpatialRoom:
    """3D BVH/ARC room stage coupling any synth render directly into physical room acoustics."""

    emitter: AcousticEmitter = field(default_factory=lambda: AcousticEmitter(id="instrument", position=(0.0, 1.2, -3.0)))
    listener: AcousticListener = field(default_factory=AcousticListener)
    walls: Sequence[AcousticWall] = ()
    room_size: tuple[float, float, float] | None = (14.0, 6.0, 18.0)
    room_material: str = "wood"

    def to_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = {
            "emitter": self.emitter.to_spec(),
            "listener": self.listener.to_spec(),
            "walls": [w.to_spec() for w in self.walls],
            "room_material": str(self.room_material),
        }
        if self.room_size is not None:
            spec["room_size"] = [float(c) for c in self.room_size]
        return spec


@dataclass(frozen=True)
class AuditionCandidate:
    """One pure-code timbre variation (or recorded WAV) inside an 8-slot `audition_sheet`."""

    id: str
    name: str
    recipe: str | None = None
    patch: SynthPatch | dict[str, Any] | None = None
    seed: int = 1
    wav_path: str | Path | None = None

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
    """Pure-code continuous-time track/bus coloration (`tape`, `transformer`, `chorus`, `hall_reverb`, ZDF filters, `body_resonator`)."""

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
class PassiveEqFx:
    """Passive programme EQ: broad lows and air that interact.

    `low_boost_db` and `low_cut_db` together lift the bottom and dip above it. `width` (0..1) is of
    the high boost; at 1 it reaches 11 dB at most.
    """

    low_hz: float = 60.0
    low_boost_db: float = 0.0
    low_cut_db: float = 0.0
    high_hz: float = 8000.0
    high_boost_db: float = 0.0
    width: float = 0.5
    high_cut_db: float = 0.0
    high_cut_hz: float = 10_000.0

    def to_spec(self) -> dict[str, Any]:
        return {"fx": "passive_eq", **{name: float(value) for name, value in vars(self).items()}}


@dataclass(frozen=True)
class CompressorFx:
    """Compressor. `model="opto"` is slow and gentle and keeps its own timing (attack and release
    are not read); `model="fet"` catches peaks, with `attack_ms` from 0.02."""

    threshold_db: float = -18.0
    ratio: float = 3.0
    attack_ms: float = 10.0
    release_ms: float = 100.0
    makeup_db: float = 0.0
    model: str = "clean"

    def to_spec(self) -> dict[str, Any]:
        return {
            "fx": "compressor",
            "model": self.model,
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


DawFx = AnalogFx | Eq3Fx | PassiveEqFx | CompressorFx | LimiterFx | DelayFx


@dataclass(frozen=True)
class PlacedScore:
    score: Score | dict[str, Any]
    start_beat: float = 0.0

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
    """List all open-source Sound Physics recipes with their full inspectable circuit/resonator parameters."""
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
    """Render a pure-code `SynthPatch` (or recipe) + expressive `Score` (+ optional 3D room) to 48 kHz WAV."""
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
    """Render up to 8 pure-code sound design variations into ONE stereo Audio Contact Sheet WAV."""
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
    """Render a multi-track pure-code DAW arrangement with buses, aux sends, and optional stem export."""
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
    """Compile a DAW arrangement into a canonical unified `.kerf` timeline (`audio.synth`, `audio.analog_fx`, `audio.sfx`)."""
    payload: dict[str, Any] = {
        "op": "export_kerf_project",
        "project": project.to_spec() if isinstance(project, DawProject) else dict(project),
    }
    if out is not None:
        payload["out"] = str(out)
    return _run_audio_json(payload, base_dir=base_dir)
