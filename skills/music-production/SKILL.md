---
name: music-production
description: Compose, design physical/analog timbres in pure code, spatialize in 3D rooms, audition variations, and mix multi-track music in Kerf using lazy `kpy.music`, `kpy.sfx`, and canonical `.kerf` timelines — zero external plugins required.
---

# Producing music in Kerf

- Author **everything in code** on Kerf's unified 48 kHz stereo Rust Sound Physics Engine — no external VST3/CLAP plugins, `.kerfpatch` hunting, or 7-bit MIDI bottlenecks:
  - **Musical instruments & sound design (`kpy.music`, `audio.synth`)**: start from any open recipe (`vintage_analog_pad`, `moog_ladder_bass`, `ms20_resonant_lead`, `tzfm_wavefold_bell`, `sav_felt_piano`, `sav_electric_tine`, `sav_acoustic_guitar`, `phs_reed_horn`, `phs_bowed_cello`) via `kpy.music.list_recipes()` or construct/mutate `SynthPatch` directly in Python (`AnalogVoice` 4x ZDF Ladder/SVF/Sallen–Key/Diode filters + TZFM + ADAA2 wavefolder; `StiffStringVoice` SAV $O(M)$ stiff strings + Hunt–Crossley hammers + passive bridge; passive reed bore & stick-slip bowed string).
  - **Expressive continuous scores (`Score`, `ScoreNote`, `GestureCurve`)**: write exact Hz pitches (12-TET, Just Intonation, or microtonal), micro-timing (`micro_ms`), portamento (`glide_ms`), delayed vibrato, sustain pedal, and continuous breath/bow/brightness curves on Kerf's shared flicks `TempoMap`.
  - **SFX, foley & recorded audio**: layer procedural risers/impacts/whooshes (`kpy.sfx`, `audio.sfx`), 3D physics foley (`audio.foley`), and live recorded vocals/acoustic stems (`DawTrack.audio_clip`).
- **Closed-loop sound design & ear-first iteration**:
  1. **Design & compare up to 8 timbre variations in one turn**: pass 2–8 modified `SynthPatch` candidates (dry or in-context over `backing_wav`) to `kpy.music.audition_sheet(candidates, out="audition.wav", backing_wav="mix.wav", score=part)` and listen directly.
  2. **Spatialize instruments in real 3D room physics**: pass `spatial=kpy.music.SpatialRoom(room_size=..., room_material=...)` to `kpy.music.render_synth(...)` (or declare acoustic cavities/emitters/mics in `kpy.World` / attach `audio.world_mic` in the `.kerf` timeline) to couple musical voices to Kerf's 3D BVH/ARC acoustic transfer operator.
  3. **Mix & inspect spectral balance**: call `kpy.music.render_arrangement(project, out="mix.wav", stems_out="stems/")` with native `AnalogFx` (tape hysteresis, BBD chorus, FDN hall, ZDF filters, acoustic body), EQ3, compressor, delay, limiter, and aux sends. Read `lufs_est`, `true_peak_db`, and `mix_fingerprint.erb_spectrum` (or `analyze_wav(..., backing_wav=...)` for ERB masking overlap) before adding the next layer.
  4. **Export to editable `.kerf` timeline**: call `project.export_kerf(out="song.kerf")` so music, 3D scenes, physics simulations, and video cuts live in ONE unified project.
