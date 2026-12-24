"""Fast unit tests for `kpy.sfx` (always-on procedural SFX) and lazy pure-code `kpy.music` SDK."""

from __future__ import annotations

import sys

import kpy
from kpy import SfxFire, SfxImpact, SfxRiser, SfxWhoosh


def test_music_stays_isolated_when_using_kpy_sfx() -> None:
    """Using top-level procedural SFX must NOT eagerly import or expose `kpy.music`."""
    assert "render_sfx" in kpy.__all__
    assert "SfxRiser" in kpy.__all__
    assert "render_synth" not in kpy.__all__
    assert "audition_sheet" not in kpy.__all__
    assert "render_arrangement" not in kpy.__all__

    riser = SfxRiser(time=0.0, duration_sec=2.0, start_hz=80.0, end_hz=3000.0)
    impact = SfxImpact(time=2.0, sub_hz=110.0, decay_sec=1.0)
    fire = SfxFire(time=0.0, duration_sec=3.0, crackle_rate=35.0)
    whoosh = SfxWhoosh(time=1.0, duration_sec=0.5, pan_from=-1.0, pan_to=1.0)

    assert riser.to_spec()["kind"] == "riser"
    assert impact.to_spec()["kind"] == "impact"
    assert fire.to_spec()["kind"] == "fire"
    assert whoosh.to_spec()["kind"] == "whoosh"
    assert "kpy.music" not in sys.modules


def test_lazy_music_submodule_builds_sound_physics_score_patch_and_audition_specs() -> None:
    """Explicitly accessing `kpy.music` loads pure-code Sound Physics Score, Patch, and Audition builders."""
    music = kpy.music
    assert abs(music.note_hz("A4") - 440.0) < 1e-6
    assert abs(music.note_hz("C4") - 261.625565) < 1e-3

    score = music.Score.at_bpm(112.0)
    score.chord(0.0, 2.0, ["D3", "A3", "E4", "F4"], velocity=0.80, brightness=0.62, sustain_pedal=True)
    score.note(
        2.0,
        1.5,
        "A4",
        velocity=0.84,
        glide_ms=25.0,
        vibrato=(5.2, 18.0, 0.2),
        expression=music.GestureCurve.from_points([(0.0, 0.2), (0.4, 1.0), (1.0, 0.15)]),
    )
    spec = score.to_spec()
    assert spec["tempo_map"]["changes"] == [{"beat": 0.0, "bpm": 112.0}]
    assert len(spec["notes"]) == 5
    assert spec["notes"][-1]["vibrato"] == [5.2, 18.0, 0.2]

    custom_patch = music.SynthPatch(
        name="custom_blade_brass",
        polyphony=8,
        seed=42,
        engine=music.AnalogVoice(filter_kind="ladder4p", cutoff_hz=780.0, filter_drive=1.8),
        bus_fx=music.BusFx(chorus=(0.45, 0.65, 0.35), tape=(1.2, 0.35, 0.35, 0.08)),
    )
    pspec = custom_patch.to_spec()
    assert pspec["engine"]["engine"] == "analog"
    assert pspec["engine"]["filter_kind"] == "ladder4p"
    assert pspec["bus_fx"]["chorus"] == [0.45, 0.65, 0.35]

    cand = music.AuditionCandidate(id="blade", name="Blade Brass", patch=custom_patch)
    assert cand.to_spec()["patch"]["name"] == "custom_blade_brass"


def test_daw_arrangement_and_path_absolutization() -> None:
    """Multi-track pure-code DAW arrangement specs serialize cleanly and absolutize stem/wav paths."""
    from pathlib import Path
    from kpy.sfx import _absolutize_paths

    music = kpy.music
    score = music.Score.at_bpm(120.0).chord(0.0, 2.0, ["C3", "G3", "D4"], velocity=0.78, sustain_pedal=True)
    proj = music.DawProject(
        name="demo",
        tempo_map=music.TempoMap.constant(120.0),
        duration_beats=4.0,
        tracks=[
            music.DawTrack.synth(
                id="keys",
                recipe="sav_felt_piano",
                clips=[music.PlacedScore(score=score, start_beat=0.0)],
                fx_chain=[music.Eq3Fx(low=-1.0, mid=0.5, high=1.5)],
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
                fx_chain=[music.AnalogFx(kind="tape", drive=1.45, tone=0.4, mix=1.0)],
            )
        ],
        master_fx=[music.LimiterFx(limit_db=-1.0)],
    )
    spec = proj.to_spec()
    assert spec["tracks"][0]["source"]["kind"] == "synth"
    assert spec["tracks"][0]["source"]["recipe"] == "sav_felt_piano"
    assert spec["tracks"][1]["source"]["kind"] == "sfx"
    assert spec["buses"][0]["fx_chain"][0]["fx"] == "analog_fx"

    resolved = _absolutize_paths(
        {"op": "render_arrangement", "out": "mix/master.wav", "stems_out": "mix/stems"},
        Path("/tmp/work"),
    )
    assert resolved["out"] == "/tmp/work/mix/master.wav"
    assert resolved["stems_out"] == "/tmp/work/mix/stems"
    assert "export_kerf_project" not in kpy.__all__
    assert callable(music.export_kerf_project)
    assert callable(proj.export_kerf)


def test_spatial_acoustics_unified_in_world_and_spatial_room() -> None:
    """Spatial acoustics live in `World` & `kpy.music.SpatialRoom`; `kpy.sfx` stays pure timeline SFX."""
    assert "AcousticEmitter" not in kpy.__all__
    assert "render_spatial_sfx" not in kpy.__all__

    w = (
        kpy.World(fps=30.0, duration_s=1.0)
        .add_acoustic_cavity("hangar", dims=(8, 8, 8), voxel_size=0.25, origin=(-1.0, 0.0, -1.0))
        .add_emitter("turbine", kind="acoustic", pos=(0.0, 1.0, -3.0), vel=(0.0, 0.0, 15.0), intensity=0.9, freq=440.0)
        .add_sensor("mic0", kind="microphone", pos=(0.0, 1.0, 3.0))
    )
    doc = w.to_kerf()
    assert "cavity hangar" in doc
    assert "emitter turbine kind=acoustic_source" in doc
    assert "sensor mic0 kind=acoustic_mic" in doc

    room = kpy.music.SpatialRoom(room_size=(12.0, 5.0, 12.0), room_material="concrete")
    rspec = room.to_spec()
    assert rspec["room_size"] == [12.0, 5.0, 12.0]
    assert rspec["room_material"] == "concrete"
    assert rspec["emitter"]["id"] == "instrument"


def test_atomic_graph_builder_spec() -> None:
    """Unified Exterior-GENERIC 5-Atom physical sound graph builder serializes cleanly with zero instrument classes."""
    music = kpy.music
    g = music.AtomicGraph(oversample=1, output_gain=0.9, soft_clip=True)
    n_stick = g.node()
    n_plate = g.node()
    m_id = g.add_modal(
        {
            "kind": "cymbal_mesh",
            "n_rad": 5,
            "n_ang": 12,
            "radius_m": 0.22,
            "compile": {
                "k_stretch": 0.01,
                "k_bend": 1.0,
                "freq_scale_hz": 280.0,
                "decay_base": 0.6,
                "decay_hf": 0.05,
                "num_modes": 24,
                "airy_channels": 4,
                "airy_rank": 2,
                "airy_strength": 0.8,
            },
            "ports": [{"port": g.port(n_plate), "vertex": 15, "gain": 1.4, "rms_normalize": True}],
        }
    )
    s_id = g.add_capacitor(n_stick, 0.011)
    g.add_conductance(n_stick, 0.25)
    c_id = g.add_unilateral_contact(n_stick, n_plate, stiffness=2e7, alpha=1.5, beta=0.0002, gap=0.0004)
    g.tap_modal_stereo(m_id)
    g.strike(0.01, s_id, 9.0, contact_id=c_id, reset_disp=0.00038)
    spec = g.to_spec()
    assert spec["num_nodes"] == 3
    assert len(spec["modals"]) == 1
    assert len(spec["port_laws"]) == 2
    assert spec["events"][0]["op"] == "strike"
    assert callable(music.render_atomic)


def test_atomic_micro_analog_and_minimum_jerk_python() -> None:
    """Phase 2-3 micro-analog PortLaw builders and minimum-jerk curves serialize cleanly."""
    music = kpy.music
    g = music.AtomicGraph(oversample=4)
    n1 = g.node()
    n2 = g.node()
    n3 = g.node()
    g.add_flow_source(n1, 0.0)
    g.add_opto_cell(n1, g_max=16.0, tau_slow=0.8)
    g.add_triode(n1, neg=n2, g_plate=1.2, asym=0.32)
    g.add_magnetic_core(n2, mu_ratio=7.0, phi_sat=0.015)
    g.add_transformer(n2, n3, 1.5)
    g.tap_node(n3)
    pts = music.minimum_jerk_points(0.0, 0.5, 0.0, 1.0, steps=8)
    assert len(pts) == 9
    assert abs(pts[0][1]) < 1e-12 and abs(pts[4][1] - 0.5) < 1e-12 and abs(pts[-1][1] - 1.0) < 1e-12
    g.automate({"target": "opto_sidechain", "port_law_id": 1}, pts)
    spec = g.to_spec()
    kinds = [p["kind"] for p in spec["port_laws"]]
    assert kinds == ["flow_source", "opto_cell", "triode_valve", "magnetic_core"]
    assert spec["curves"][0]["target"]["target"] == "opto_sidechain"


def test_absolutize_paths_resolves_input_wav() -> None:
    """Regression: `sfx._absolutize_paths` must resolve relative `input_wav` paths (used by `render_atomic`)."""
    from pathlib import Path

    from kpy.sfx import _absolutize_paths

    resolved = _absolutize_paths(
        {
            "op": "render_atomic",
            "input_wav": "takes/gtr.wav",
            "out": "mix/reamp.wav",
            "nested": {"input_wav": "/abs/already.wav"},
        },
        Path("/tmp/work"),
    )
    assert resolved["input_wav"] == "/tmp/work/takes/gtr.wav"
    assert resolved["out"] == "/tmp/work/mix/reamp.wav"
    assert resolved["nested"]["input_wav"] == "/abs/already.wav"


def test_legacy_daw_classes_emit_deprecation_warning_while_atomic_graph_is_clean() -> None:
    """Legacy MIDI/DAW classes emit `DeprecationWarning` pointing to Post-DAW `World` APIs; `AtomicGraph` stays clean."""
    import warnings

    music = kpy.music
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        g = music.AtomicGraph(oversample=2)
        n = g.node()
        g.add_capacitor(n, 1e-3)
        g.tap_node(n)
    assert [w for w in caught if issubclass(w.category, DeprecationWarning)] == []

    for factory in (
        lambda: music.Score.at_bpm(120.0),
        lambda: music.AnalogVoice(),
        lambda: music.StiffStringVoice(),
        lambda: music.SynthPatch(name="p", engine={"engine": "analog"}),
        lambda: music.AuditionCandidate(id="c", name="C", recipe="sav_felt_piano"),
        lambda: music.DawBus(id="b1"),
        lambda: music.DawTrack.sfx(id="t1", events=[]),
        lambda: music.DawProject(name="legacy"),
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            factory()
        deps = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert deps, "expected DeprecationWarning"
        msg = str(deps[0].message)
        assert "World.add_acoustic_body" in msg
        assert "World.add_circuit" in msg
        assert "World.annotate" in msg



