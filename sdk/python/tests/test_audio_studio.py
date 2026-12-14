"""Fast unit tests for `kpy.sfx` (always-on procedural SFX) and lazy `kpy.music` isolation."""

from __future__ import annotations

import sys

import kpy
from kpy import SfxFire, SfxImpact, SfxRiser, SfxWhoosh


def test_music_stays_isolated_when_using_kpy_sfx() -> None:
    """Using top-level procedural SFX must NOT eagerly import or expose `kpy.music`."""
    # Top-level kpy.__all__ must expose procedural SFX but NOT flood namespace with music plugins.
    assert "render_sfx" in kpy.__all__
    assert "SfxRiser" in kpy.__all__
    assert "scan_plugins" not in kpy.__all__
    assert "audio_contact_sheet" not in kpy.__all__

    # Constructing SFX specs works cleanly with zero music module loaded.
    riser = SfxRiser(time=0.0, duration_sec=2.0, start_hz=80.0, end_hz=3000.0)
    impact = SfxImpact(time=2.0, sub_hz=110.0, decay_sec=1.0)
    fire = SfxFire(time=0.0, duration_sec=3.0, crackle_rate=35.0)
    whoosh = SfxWhoosh(time=1.0, duration_sec=0.5, pan_from=-1.0, pan_to=1.0)

    assert riser.to_spec()["kind"] == "riser"
    assert impact.to_spec()["kind"] == "impact"
    assert fire.to_spec()["kind"] == "fire"
    assert whoosh.to_spec()["kind"] == "whoosh"
    assert "kpy.music" not in sys.modules


def test_lazy_music_submodule_builds_valid_midi_and_audition_specs() -> None:
    """Explicitly accessing `kpy.music` loads MIDI, FX, and Audio Contact Sheet builders."""
    music = kpy.music
    clip = music.MidiClip(
        name="verse_chords",
        tempo_map=music.TempoMap.constant(118.0),
        notes=[
            music.MidiNote(beat=0.0, duration_beats=2.0, pitch=53, velocity=95),
            music.MidiNote(beat=0.0, duration_beats=2.0, pitch=60, velocity=90),
        ],
    )
    spec = clip.to_spec()
    assert spec["tempo_map"]["changes"] == [{"beat": 0.0, "bpm": 118.0}]
    assert len(spec["notes"]) == 2

    cand = music.AuditionCandidate(
        id="felt",
        name="Felt Piano",
        plugin_id="builtin.felt_piano",
    )
    assert cand.to_spec() == {
        "id": "felt",
        "name": "Felt Piano",
        "plugin_id": "builtin.felt_piano",
    }
