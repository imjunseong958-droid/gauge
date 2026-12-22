# Industrial Kerf

> **Ultimate Goal — Total Spacetime Sovereignty: A Unified Reality Simulation Space for Cinema, Sound, and Physical AI**
>
> Industrial Kerf is **not a game engine**. Its goal is to build a **massive, physically grounded 4D simulation space that reproduces all of reality** through the convergence of a **strong deterministic physics engine + mathematical physics solvers + open diffusion/generative models** — a code- and mathematics-driven space where autonomous agents freely dominate and control 4D spacetime $(x, y, z, t)$ to both **direct film-grade cinema & music** and **train embodied robots from scratch**.
>
> Disciplines that traditionally looked separate — **non-linear timeline editing**, **Houdini-grade procedural 3D (SOP/VDB/Wrangle)**, **multi-physics simulation**, **pure-code physical-modeling & analog-circuit sound/music synthesis**, and **code-first authoring (`kpy`)** — converge here into **one single idea and one unified engine**: every 4D space, dynamical system, optical observation, and acoustic signal is governed by mathematics and physics on the same deterministic spacetime graph, with agent-friendly progressive disclosure (`kpy` + 3-tool MCP) so agents select only the capabilities they need without overflowing context windows.

Industrial Kerf is a native, code-first, agent-driven 4D spacetime simulation, editing, 3D, and audio engine built in Rust ([GPUI](https://www.gpui.rs) desktop UI, local `kerfd` daemon, and 3-tool MCP server).

## Architecture

One unified spacetime engine — zero bolted-on sub-engines — structured so capabilities are composed on demand:

- **Agent-First Code Surface (`kpy` Python SDK + 3-Tool MCP)**: `kpy` exists so autonomous agents and engineers control the entire 4D spacetime directly in concise Python — timeline cuts & stratified time-warps (`Project`, `Sequence`), Houdini-style procedural SOP/VDB/Wrangle geometry (`kpy.Geo`), multi-physics & inverse design (`kpy.sim`), closed-loop robotics environments & domain randomization (`kpy.env`), procedural SFX (`kpy.sfx`), pure-code physical-modeling & analog-circuit music synthesis (`kpy.music`), E-Graph differentiable kernels (`Kernel`, `Transition`), native Rust vision/camera solvers (`kpy.solve`), and Posterior v2 (`.kpb2`) diffusion packets — all compiling into atomic CAS-backed transactions.
- **Single Declarative IR & Film/Robotics Interchange (`project.kerf`, `.kerfpreset`, `.usda`, `.exr`, `.kvdb`, `kerfd`)**: `kerfd` owns revisions, proposals, diffs, and atomic undo over a single Merkle-hashed project IR (`kerf-model`) on an exact integer `Flicks` ($705{,}600{,}000\text{ Hz}$) clock unifying video frames, physics substeps, robot control ticks, audio samples, and rational `TempoMap` beat morphisms. Heavy payloads (meshes, sparse $8^3$ volumes, synth patch/score JSONs, recorded audio stems) bind cleanly as content-addressed sidecars, keeping Git diffs and agent context compact.
- **Unified 4D Spacetime Engine (Rust + WGSL/OpenCL/CPU)**:
  - **Physics & Multi-Physics Core (`kerf-sim` + `kerf-world` + `kerf-gpu`)**: Deterministic $SE(3)$ rigid bodies, Featherstone $O(n)$ ABA articulated robots (URDF/UsdSkel), Voronoi fracture + breakable XPBD glue, intersection-free IPC $C^2$ log-barrier + GPU graph-colored AVBD cloth, 1D Cosserat rods, GPU-resident fused G2P2G MLS-MPM/APIC continua (liquid/elastic/snow), Eulerian 3D MAC Pyro/Smoke fluid, and energy-preserving Port-Hamiltonian Dirac coupling — serving both single-world cinema ($B=1$) and closed-loop multimodal robot environments (RGB/Depth/Normals/Flow/IDs, LiDAR, 6-axis F/T, Tactile, IMU, Modal Foley).
  - **Unified Pure-Code Sound Physics & Streaming Audio DAG (`kerf-audio`)**: One zero-latency, sample-accurate 48 kHz stereo DAG mixer with aux sends, topological longest-path PDC, and 3D BVH/ARC spatial acoustics — **procedural SFX and physics-synchronized modal foley** (`audio.sfx`, `audio.foley`, and the ring of any closed `kpy.Geo` solid from its own shape and material with `Geo.strike`) run right alongside **pure-code musical instruments and vintage analog circuits** (`audio.synth`, `audio.analog_fx`: 4x PolyBLEP + ADAA2 oscillators, ZDF/TPT Newton-solved Ladder/SVF/Sallen-Key/Diode filters, SAV stiff-string + Kirchhoff soundboard bridge, reed/bowed continuous-gesture voices, an acoustic drum kit (`acoustic_drum_kit`, General MIDI keys) of coupled heads, snare wires and cymbals, singing voices (`solo_voice`, `choir`; vowels per note) of vocal folds and a tract shaped from each vowel's formants, BBD chorus, Jiles-Atherton tape hysteresis, a flux-saturating transformer, a passive programme EQ (`audio.passive_eq`), opto and FET compressors (`audio.compressor model=opto|fet`), FDN hall reverb, and 24-band ERB perceptual fingerprinting) directly on the shared timeline alongside recorded audio clips, live playback, render, and audio-reactive visuals.
  - **Unified Optics, Kernels, Embedded Physics Accelerators & Generative/Audio Oracles (`kerf-compose` + `kerf-kernel` + `kerf-kmdl` + `kerf-geode` + `kerf-generate-api` + `kerf-render`)**: Compiles the spacetime worldsheet once (`CompiledWorldsheet`) with 2D/4D DoD/RoI pruning, E-Graph-fused differentiable kernels across `Image`, `Surface`, `Geometry`, `Audio`, and `Field` domains, linear ACEScg multi-AOV rendering (`.exr`), schema-free `.kmdl` weight capsules (`kerf-kmdl`), first-party embedded GEODE `0004` SPD/Metriplectic physics acceleration (`kerf-geode`) guarded by `kerf-sim::accel` analytical invariants (`PhysicsAccelerator` / `PhysicsOptimizer`), generative video/appearance diffusion (`PosteriorOracle` / `.kpb2` in `kerf-generate-api`), and spatial acoustics (`AudioOracle` in `kerf-audio`). FFmpeg/ffprobe act only as controlled sidecars for decode/encode/probe.

## Build and run

```bash
cargo build --release -p kerfd --bin kerfd \
  -p kerf-editor --bin kerf-editor \
  -p kerf-cli --bin kerf \
  -p kerf-mcp --bin kerf-mcp
```

Requires FFmpeg dev libs (`libav*` via `pkg-config` or `FFMPEG_DIR`, CI uses
FFmpeg 9) and `libclang` (`libclang-dev` on Debian/Ubuntu, LLVM + `LIBCLANG_PATH`
on Windows, Command Line Tools on macOS). On Linux, also install GPUI/audio deps:

```bash
sudo apt install libclang-dev libasound2-dev \
  libxkbcommon-dev libxkbcommon-x11-dev libwayland-dev libxcb1-dev \
  libx11-xcb-dev libfontconfig-dev libfreetype-dev libvulkan1 mesa-vulkan-drivers
```

Install locally (`~/.local/bin`, macOS `~/Applications/Industrial Kerf.app`):

```bash
scripts/install-kerf-local.sh          # or: cli, editor
```

For fast local dev iteration (auto-selects `wild`/`mold`/`lld`, plus optional `--no-debug` or nightly `--cranelift`):

```bash
scripts/dev-fast.sh run -p kerf-editor
```

Launch editor, terminal agent, or project CLI:

```bash
kerf                                   # open desktop editor (last project, else a new untitled one)
kerf --dir ./my-project clip.mp4       # import media and open project
kerf --terminal --dir ./my-project -p "trim clip to 2s and add a title"
kerf proposals | kerf accept <id> | kerf reject <id>
kerf preset save presets/card.kerfpreset
kerf preset apply presets/card.kerfpreset --param headline="Launch" --param accent=#ff3366
kerf render --dir ./my-project         # or: kerf frame, kerf export cut.otio / cut.fcpxml
```

Set `KERF_GPU=opencl` for OpenCL or `KERF_GPU=0` for CPU rendering.

## Agents and MCP

`kerf-mcp` exposes a slim **3-tool** JSON-RPC MCP surface over stdio (all
mutations stage reviewable proposals through `kerfd`):

| Tool | Purpose |
|---|---|
| `observe` | Read-only inspection (`state`, `frame`, `measure`, `catalog`, skills/manuals). |
| `python` | Sandboxed Python (`RLIMIT_*`, isolated `TMPDIR`, scrubbed env) with bundled `kpy` SDK and automatic CAS proposal collection (`Project.submit()` / `World.submit()`). |
| `produce` | Deliverables & external runs (`render`, `handoff`, `export_kpb`, `make`, `preview`, `job`, `scene`, `save_preset`). |

```bash
kerf-mcp --dir ./my-project --print-config   # print client MCP config
kerf-mcp --dir ./my-project                  # run stdio server
```

External MCP servers (local `stdio` commands or remote `http://`/`https://`
endpoints, such as external video generation MCPs) can attach into Kerf chat
(API key, Claude Code, or Codex) and terminal via `~/.kerf/mcp.json` or
`<project>/.kerf/mcp.json` (`Settings → MCP` or `--mcp-tools`). Optional local
transcription uses `whisper.cpp` (`KERF_WHISPER_BIN`, `KERF_WHISPER_MODEL`), while
native audio-capable MCP agents can inspect bounded raw audio clips directly via
`observe` `measure` with `audio: true` (emitted as MCP `audio` content blocks,
with no transcriber required).

## Models, providers, and generation

Embedded GEODE physics capsules (`.kmdl`, active revision **`0004`**, PolyForm Noncommercial 1.0.0)
use 4-digit zero-padded sequential versioning starting at `0001` (`0001` → **`0002`** → `0003` → …,
incremented by `+1` on every GEODE update and synced from `geode/spec.py` via
`python3 -m geode.export_rust_mirror`). Trained **`GEODE 0004 Nano`** (`6.08 KB` FP16) is compiled
directly into `kerf-geode` and enabled out of the box; higher-capacity external capsules placed in
`~/.kerf/models/` (`geode.kmdl`, `geode_pro.kmdl`, `geode_core.kmdl`, `geode_spd_core.kmdl`, or
`geode_nano.kmdl`) or pointed to by `KERF_GEODE_KMDL` override the built-in Nano weights (set
`KERF_GEODE_KMDL=off` to force pure analytical `ZeroModel` fallback).
For built-in chat/terminal (not needed for `kerf-mcp`),
connect an API key (`ANTHROPIC_API_KEY` or `OPENAI_API_KEY`, with optional
`--provider`, `--model`, `--base-url`) or use an installed local CLI (`Claude
Code` or `Codex`) in **Settings → Chat**.

External render/generation servers (including **Posterior v2** `.kpb2` live
renderers and the Python reference server in `services/kerf-gen`) are configured
in `~/.kerf/generation.json` (`KERF_GENERATION`) with keys in the OS keychain:

```bash
kerf posterior pack shot.kerf --frames 0..48 --scale 0.5 -o shot.kpb2
kerf posterior stream shot.kerf --frames 0..48 --chunk 4 -o made.kpb2
services/kerf-gen/kerf-gen serve --data ~/kerf-gen --listen 127.0.0.1:8190 --model fake
```

## Testing

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets --no-deps -- -D warnings
cargo test --workspace                                # fast local suite (skips #[ignore = "slow ..."] E2E tests)
cargo test --workspace -- --ignored --skip crash_on_purpose --skip real_keychain --skip real_footage_roto_under_a_shutter
KERF_BIN="$PWD/target/debug/kerf" KERFD_BIN="$PWD/target/debug/kerfd" \
  python3 -m unittest discover -s sdk/python/tests -t sdk/python
python3 -m unittest discover -s services/kerf-gen -t services/kerf-gen
```

Heavy FFmpeg render, multi-second daemon, and 3D solver E2E tests are marked `#[ignore = "slow ..."]` so local `cargo test` stays fast while CI runs both the fast and slow/E2E suites.

## Licenses

Licensed under the **PolyForm Noncommercial License 1.0.0** ([LICENSE](LICENSE))
for noncommercial use; commercial use requires a separate license.

```text
Required Notice: Copyright (c) 2026 LIM JUN SEONG (https://github.com/imjunseong958-droid/industrial-kerf)
```

Bundled fonts are under SIL OFL 1.1; see [licenses/README.md](licenses/README.md).
