---
name: music-production
description: Compose, arrange, audition, and mix multi-track music in Kerf using lazy `kpy.music`, external CLAP/VST3 plugins or `.kerfpatch` vaults, Audio Contact Sheets, and procedural SFX risers/impacts.
---

# Producing music in Kerf

- Keep the sound boundary sharp:
  - Synthesize **SFX and transitions** (risers, downlifters, impacts, whooshes, fire, wind) in code via `kpy.sfx` (`kerf audio`, `op: "sfx_render"`).
  - Use **external plugins (CLAP/VST3), `.kerfpatch` vaults, and local sample libraries** for musical instruments and effects — never reinvent vintage modules or pianos from scratch.
- Never dump thousands of presets or raw plugin parameters into context. Navigate progressively:
  1. **Index once**: call `kpy.music.index_atlas(out=".kerf/sound_atlas.json", dirs=[...])` to incrementally fingerprint `.kerfpatch` snapshots, local `.wav` samples, and built-in instruments, returning compact **Level-0 Archetypes** (`archetype_01..16`).
  2. **Drill down in the orthogonal complement**: pick an archetype (or pass a `target_wav` from a reference stem / `MusicSketchOracle` Audio-as-Query) and call `kpy.music.search_indexed_atlas(..., backing_wav="mix.wav", exclude_tags=[...])` so candidates avoid masking the current mix's 24-band ERB energy.
  3. **Listen by ear via Audio Contact Sheet**: render Top-8 candidates into ONE 12–16 s stereo WAV via `kpy.music.audio_contact_sheet(candidates, out="audition.wav", backing_wav="mix.wav", clip=part_midi)` and audition all 8 in context in a single turn.
  4. **Refine or lock in**: if round 1 is close, call `kpy.music.refine_search(..., winner_id=..., rejected_ids=[...])` (cutting-plane preference update) for round 2; once chosen, shape tone with 6 **Stiff Macros** (`extract_stiff_macros`) rather than raw knobs.
- Understand black-box effects before chaining them: call `kpy.music.probe_fx(plugin_id)` (Farina Exponential Sine Sweep + staircase dynamics) to inspect EQ tilt, $\text{RT}_{60}$, even/odd harmonic character, and compression ratio.
- Arrange and mix on Kerf's shared flicks timeline via `kpy.music.render_arrangement(project, out="mix.wav", stems_out="stems/")` — combining instrument tracks, sample clips, procedural SFX risers/impacts, aux sends, bus FX, and automatic PDC. Read the returned `lufs_est`, `true_peak_db`, and `mix_fingerprint.erb_spectrum` before adding the next layer.
