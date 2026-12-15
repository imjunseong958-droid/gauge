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
    assert "render_arrangement" not in kpy.__all__
    assert "index_atlas" not in kpy.__all__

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


def test_daw_arrangement_and_path_absolutization() -> None:
    """Phase 2 DAW arrangement specs serialize cleanly and absolutize index/stem paths."""
    from pathlib import Path
    from kpy.sfx import _absolutize_paths

    music = kpy.music
    clip = music.MidiClip(
        name="hook",
        tempo_map=music.TempoMap.constant(120.0),
        notes=[music.MidiNote(beat=0.0, duration_beats=2.0, pitch=60, velocity=90)],
    )
    proj = music.DawProject(
        name="demo",
        tempo_map=music.TempoMap.constant(120.0),
        duration_beats=4.0,
        tracks=[
            music.DawTrack.instrument(
                id="keys",
                plugin_id="builtin.felt_piano",
                clips=[music.PlacedMidiClip(clip=clip, start_beat=0.0)],
                sends=[music.BusSend(bus_id="tape", level_db=-9.0)],
            ),
            music.DawTrack.sfx(
                id="riser",
                events=[SfxRiser(time=0.0, duration_sec=1.5)],
            ),
        ],
        buses=[
            music.DawBus(
                id="tape",
                fx_chain=[music.FxStage(plugin_id="builtin.tape_channel")],
            )
        ],
    )
    spec = proj.to_spec()
    assert spec["tracks"][0]["source"]["kind"] == "instrument"
    assert spec["tracks"][1]["source"]["kind"] == "sfx"
    assert spec["buses"][0]["id"] == "tape"

    resolved = _absolutize_paths(
        {"op": "render_arrangement", "out": "mix/master.wav", "stems_out": "mix/stems", "index_path": "atlas.json"},
        Path("/tmp/work"),
    )
    assert resolved["out"] == "/tmp/work/mix/master.wav"
    assert resolved["stems_out"] == "/tmp/work/mix/stems"
    assert resolved["index_path"] == "/tmp/work/atlas.json"
    assert "export_kerf_project" not in kpy.__all__
    assert callable(music.export_kerf_project)
    assert callable(proj.export_kerf)


def test_spatial_sfx_3d_emitter_binding_and_occlusion_spec() -> None:
    """Layer-1 SFX binds cleanly to 3D emitter + walls/room for 4D transfer without loading kpy.music."""
    from kpy.sfx import AcousticEmitter, AcousticListener, AcousticWall, build_spatial_sfx_request

    assert "AcousticEmitter" in kpy.__all__
    assert "render_spatial_sfx" in kpy.__all__

    req = build_spatial_sfx_request(
        [SfxRiser(time=0.0, duration_sec=1.5, start_hz=120.0, end_hz=3600.0)],
        duration_sec=1.5,
        out="out/hangar_riser.wav",
        emitter=AcousticEmitter(id="turbine", position=(0.0, 1.0, -3.0), velocity=(0.0, 0.0, 15.0)),
        listener=AcousticListener(position=(0.0, 1.0, 3.0)),
        walls=[AcousticWall(center=(0.0, 1.0, 0.0), half_extents=(4.0, 3.0, 0.2), material="concrete")],
        room_size=(12.0, 5.0, 12.0),
        room_material="concrete",
    )
    assert req["op"] == "spatial_render"
    assert req["emitter"]["id"] == "turbine"
    assert req["emitter"]["velocity"] == [0.0, 0.0, 15.0]
    assert req["walls"][0]["material"] == "concrete"
    assert req["room_size"] == [12.0, 5.0, 12.0]
