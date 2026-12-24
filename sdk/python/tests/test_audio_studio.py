"""Post-DAW zero-legacy contract tests for `kpy` (verifies legacy `kpy.music`/`kpy.sfx` are deleted
and unified `kpy.AtomicGraph` + `World` + `Sequence.audio_atomic` APIs work cleanly)."""

from __future__ import annotations

import importlib

import kpy


def test_legacy_music_and_sfx_submodules_are_deleted() -> None:
    """Legacy DAW/MIDI/SFX submodules (`kpy.music`, `kpy.sfx`, `Sfx*`, `render_sfx`) must not exist."""
    for removed in ("music", "sfx", "SfxFire", "SfxWind", "SfxImpact", "SfxRiser", "render_sfx"):
        assert not hasattr(kpy, removed), f"legacy symbol `kpy.{removed}` must be deleted"
    for mod_name in ("kpy.music", "kpy.sfx"):
        try:
            importlib.import_module(mod_name)
        except ModuleNotFoundError:
            pass
        else:
            raise AssertionError(f"legacy module `{mod_name}` must not be importable")


def test_unified_atomic_graph_and_minimum_jerk() -> None:
    """Unified `kpy.AtomicGraph` builds a valid 5-Atom Exterior-GENERIC graph spec directly from `kpy`."""
    g = kpy.AtomicGraph(oversample=2, output_gain=0.85, soft_clip=True)
    n_in = g.node()
    n_out = g.node()
    g.add_flow_source(n_in, 0.0)
    g.add_capacitor(n_in, 1e-4, initial_e=0.25)
    g.add_tanh_junction(n_in, neg=n_out, i_sat=1.0, v_t=0.5)
    g.add_conductance(n_out, 0.5)
    g.tap_node(n_out, 1.0, 1.0)
    pts = kpy.minimum_jerk_points(0.0, 1.0, 0.0, 1.0, steps=8)
    assert len(pts) == 9
    assert pts[0] == (0.0, 0.0)
    assert pts[-1] == (1.0, 1.0)
    g.automate({"kind": "flow_source", "index": 0}, pts)

    spec = g.to_spec()
    assert spec["num_nodes"] == 3
    assert spec["oversample"] == 2
    assert len(spec["storages"]) == 1
    assert len(spec["port_laws"]) == 3
    assert len(spec["outputs"]) == 1
    assert len(spec["curves"]) == 1


def test_sequence_exposes_audio_atomic_and_drops_legacy_synth_sfx() -> None:
    """`Sequence` exposes `audio_atomic` and `audio_foley`, with legacy `audio_synth`/`audio_sfx` removed."""
    assert not hasattr(kpy.Sequence, "audio_synth")
    assert not hasattr(kpy.Sequence, "audio_sfx")
    assert hasattr(kpy.Sequence, "audio_atomic")
    assert hasattr(kpy.Sequence, "audio_foley")
