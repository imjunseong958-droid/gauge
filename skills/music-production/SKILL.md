---
name: music-production
description: Compose, design physical/analog timbres in pure code, spatialize in 3D rooms, optimize expressive gestures, and mix audio in Gauge using unified `gpy.World`, `gpy.AtomicGraph`, `ControlAnnotation`, and canonical `.gauge` timelines — zero external plugins or legacy DAW/MIDI abstractions.
---

# Producing music and sound in Gauge (Post-DAW)

- Author **everything as physics in code** on Gauge's unified 48 kHz stereo Rust Sound Physics & Multi-Physics Engine — no external VST3/CLAP plugins, no separate DAW/MIDI sequencer, and no 7-bit MIDI bottlenecks:
  - **Physical instruments & analog circuits (`gpy.AtomicGraph`, `World.add_acoustic_body`, `World.add_circuit`, `Sequence.audio_atomic`)**: compose instruments, soundboards, wavefolders, ladder filters, BBD/tape stages, and nonlinear circuits directly from the 5 Port-Hamiltonian atoms (`Storage`, `Dissipation`, `Gyro`, `Nonlinearity`, `Waveguide`) wired via energy-preserving `Dirac` / `Coupler` junctions.
  - **Expressive continuous gestures (`World.annotate`, `gpy.minimum_jerk_points`)**: author exact-Flicks continuous curves and impulses on any Layer-P domain port (bow force/velocity, pluck/hammer impulse, pitch, vowel formants, circuit bias) instead of discrete MIDI notes.
  - **3D room acoustics, foley & recorded audio**: couple `AcousticBody` and `AnalogCircuit` domains into 3D `AcousticCavity` rooms (`World.add_acoustic_cavity`) and Dirac ports (`World.couple`), capture stereo mixes with `World.add_sensor(..., kind="microphone")` / `audio.world_mic`, and layer `audio.atomic`, `audio.foley`, and recorded audio clips directly on the shared `.gauge` timeline.
- **Closed-loop sound design & inverse optimization**:
  1. **Direct audition & spectral inspection**: render `AtomicGraph` clips via `gauge audio` (`render_atomic`, `render_vocal`, `render_bowed`) or `SimEnv.render_foley_wav()`, and inspect `lufs_est`, `true_peak_db`, and 24-band ERB perceptual fingerprints with `analyze_wav` (including `backing_wav` masking overlap).
  2. **Differentiable gesture & timbre optimization**: call `World.optimize(targets={"acoustic": ...}, domain=...)` to optimize `ControlAnnotation` curves against target waveforms using exact discrete symplectic modal adjoints (`SymplecticModalAdjoint`) and L-BFGS.
  3. **One unified `.gauge` timeline**: music, foley, 3D rooms, multi-physics simulations, and cinema edits share the same `World`, `Sequence`, and Flicks clock.
