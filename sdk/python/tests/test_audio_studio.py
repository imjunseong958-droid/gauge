"""Post-DAW zero-legacy contract tests for `gpy` (verifies legacy `gpy.music`/`gpy.sfx` are deleted
and unified `gpy.AtomicGraph` + `World` + `Sequence.audio_atomic` APIs work cleanly)."""

from __future__ import annotations

import importlib

import gpy


def test_legacy_music_and_sfx_submodules_are_deleted() -> None:
    """Legacy DAW/MIDI/SFX submodules (`gpy.music`, `gpy.sfx`, `Sfx*`, `render_sfx`) must not exist."""
    for removed in ("music", "sfx", "SfxFire", "SfxWind", "SfxImpact", "SfxRiser", "render_sfx"):
        assert not hasattr(gpy, removed), f"legacy symbol `gpy.{removed}` must be deleted"
    for mod_name in ("gpy.music", "gpy.sfx"):
        try:
            importlib.import_module(mod_name)
        except ModuleNotFoundError:
            pass
        else:
            raise AssertionError(f"legacy module `{mod_name}` must not be importable")


def test_unified_atomic_graph_and_minimum_jerk() -> None:
    """Unified `gpy.AtomicGraph` builds a valid 5-Atom Exterior-GENERIC graph spec directly from `gpy`."""
    g = gpy.AtomicGraph(oversample=2, output_gain=0.85, soft_clip=True)
    n_in = g.node()
    n_out = g.node()
    g.add_flow_source(n_in, 0.0)
    g.add_capacitor(n_in, 1e-4, initial_e=0.25)
    g.add_tanh_junction(n_in, neg=n_out, i_sat=1.0, v_t=0.5)
    g.add_conductance(n_out, 0.5)
    g.tap_node(n_out, 1.0, 1.0)
    pts = gpy.minimum_jerk_points(0.0, 1.0, 0.0, 1.0, steps=8)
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


def test_sequence_drops_legacy_audio_clip_builders_in_favor_of_layer_p_world() -> None:
    """Legacy NLE `Sequence` audio clip builders are excised; unified 5-Atom audio lives on `World`."""
    for removed in ("audio_synth", "audio_sfx", "audio_atomic", "audio_foley", "track"):
        assert not hasattr(gpy.Sequence, removed), f"legacy `Sequence.{removed}` must be deleted"
    assert hasattr(gpy.World, "add_circuit")
    assert hasattr(gpy.World, "add_acoustic_body")


def test_render_atomic_produces_real_wav_via_gauge_audio() -> None:
    """Gate 4 live render: `gauge audio` compiles and renders a 5-Atom `AtomicGraph` to a non-silent 48 kHz WAV."""
    import json
    import os
    import struct
    import subprocess
    import tempfile
    import wave
    from pathlib import Path

    gauge_bin = os.environ.get("GAUGE_BIN")
    if not gauge_bin or not Path(gauge_bin).is_file():
        root = Path(__file__).resolve().parents[3]
        for rel in ("target/debug/gauge", "target/debug/gauge.exe", "target/release/gauge", "target/release/gauge.exe"):
            cand = root / rel
            if cand.is_file():
                gauge_bin = str(cand)
                break
    assert gauge_bin and Path(gauge_bin).is_file(), "Gate 4 requires compiled `gauge` binary (set GAUGE_BIN)"

    # Build a passive LC + damped resistor 5-Atom oscillator with nonzero initial capacitor charge.
    g = gpy.AtomicGraph(oversample=2, output_gain=1.0, soft_clip=True)
    n1 = g.node()
    g.add_capacitor(n1, 1.0e-4, initial_e=0.8)
    g.add_inductor(n1, 2.5e-3, initial_f=0.0)
    g.add_conductance(n1, 0.02)
    g.tap_node(n1, 1.0, 1.0)

    with tempfile.TemporaryDirectory(prefix="gauge-gate4-audio-") as tmp:
        root = Path(tmp)
        spec_path = root / "atomic_spec.json"
        out_wav = root / "osc.wav"
        spec_path.write_text(
            json.dumps(
                {
                    "op": "render_atomic",
                    "graph": g.to_spec(),
                    "duration_sec": 0.12,
                    "out": str(out_wav),
                }
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [gauge_bin, "audio", str(spec_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        assert payload["op"] == "render_atomic"
        assert out_wav.is_file()
        with wave.open(str(out_wav), "rb") as wf:
            assert wf.getframerate() == 48000
            assert wf.getnchannels() == 2
            n_frames = wf.getnframes()
            assert n_frames >= 4800
            raw = wf.readframes(n_frames)
            samples = struct.unpack(f"<{len(raw) // 2}h", raw)
            peak = max(abs(s) for s in samples)
            assert peak > 50, f"expected audible 5-Atom oscillation, got peak={peak}"

