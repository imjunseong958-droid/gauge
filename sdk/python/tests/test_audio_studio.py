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


def test_render_atomic_produces_real_wav_via_kerf_audio() -> None:
    """Gate 4 live render: `kerf audio` compiles and renders a 5-Atom `AtomicGraph` to a non-silent 48 kHz WAV."""
    import json
    import os
    import struct
    import subprocess
    import tempfile
    import wave
    from pathlib import Path

    kerf_bin = os.environ.get("KERF_BIN")
    if not kerf_bin or not Path(kerf_bin).is_file():
        root = Path(__file__).resolve().parents[3]
        for rel in ("target/debug/kerf", "target/debug/kerf.exe", "target/release/kerf", "target/release/kerf.exe"):
            cand = root / rel
            if cand.is_file():
                kerf_bin = str(cand)
                break
    assert kerf_bin and Path(kerf_bin).is_file(), "Gate 4 requires compiled `kerf` binary (set KERF_BIN)"

    # Build a passive LC + damped resistor 5-Atom oscillator with nonzero initial capacitor charge.
    g = kpy.AtomicGraph(oversample=2, output_gain=1.0, soft_clip=True)
    n1 = g.node()
    g.add_capacitor(n1, 1.0e-4, initial_e=0.8)
    g.add_inductor(n1, 2.5e-3, initial_f=0.0)
    g.add_conductance(n1, 0.02)
    g.tap_node(n1, 1.0, 1.0)

    with tempfile.TemporaryDirectory(prefix="kerf-gate4-audio-") as tmp:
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
            [kerf_bin, "audio", str(spec_path)],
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

