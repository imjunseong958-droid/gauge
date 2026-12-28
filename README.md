# GAUGE

> **Ultimate Goal — Total Spacetime Sovereignty: A Unified Reality Simulation Space for Cinema, Sound, and Physical AI**
>
> GAUGE is **not a game engine**. Its goal is to build a **massive, physically grounded 4D simulation space that reproduces all of reality** through the convergence of a **strong deterministic physics engine + mathematical physics solvers + open diffusion/generative models** — a code- and mathematics-driven space where autonomous agents freely dominate and control 4D spacetime $(x, y, z, t)$ to both **direct film-grade cinema & music** and **train embodied robots from scratch**.
>
> Disciplines that traditionally looked separate — **non-linear timeline editing**, **Houdini-grade procedural 3D (SOP/VDB/Wrangle)**, **multi-physics simulation**, **pure-code physical-modeling & analog-circuit sound/music synthesis**, and **code-first authoring (`gpy`)** — converge here into **one single idea and one unified engine**: every 4D space, dynamical system, optical observation, and acoustic signal is governed by mathematics and physics on the same deterministic spacetime graph, with agent-friendly progressive disclosure (`gpy` + 3-tool MCP) so agents select only the capabilities they need without overflowing context windows.

GAUGE is a native, code-first 4D spacetime simulation, physics, optics, audio, and editing engine built in Rust (`gauge`, `gauged`, `gauge-bridge`, `gauge-mcp`, and the bundled `gpy` Python SDK). The native [GPUI](https://www.gpui.rs) Desktop Studio & Coding App lives in the standalone [GRAIN](https://github.com/imjunseong958-droid/grain) repository and connects to GAUGE over `gauge-bridge` wire + atomic SHM frames.

## Architecture

One unified spacetime engine — zero bolted-on sub-engines — cleanly separated into **Layer P** (`gauge-spacetime` + `gauge-sim` + `gauge-world` + `gauge-gpu` + `gauge-geode` + `gauge-glint`: pure 4D physics, optics, and acoustics with zero NLE dependency) and **Layer E** (`gauge-model` + `gauge-compose` + `gauge-kernel` + `gauge-render`: pure functional editorial/signal algebra):

- **Agent-First Code Surface (`gpy` Python SDK + 3-Tool MCP)**: `gpy` exists so autonomous agents and engineers control the entire 4D spacetime directly in concise Python — timeline cuts & stratified time-warps (`Project`, `Sequence`), Houdini-style procedural SOP/VDB/Wrangle geometry (`gpy.Geo`), unified 4D worlds with multi-physics, inverse design, USD bake, and closed-loop robotics environments (`World`, `World.to_env()`, `World.to_vec_env()`, `World.optimize()`, `World.export_usd()`, `gpy.env`), unified 5-Atom physical sound & analog circuits (`World.add_acoustic_body()`, `World.add_circuit()`, `World.annotate()`, `gpy.AtomicGraph`, `Sequence.audio_atomic()`), E-Graph differentiable kernels (`Kernel`, `Transition`), native Rust vision/camera solvers (`gpy.solve`), and offline Posterior v2 (`.gpb2`) packing (`Project.pack_gpb2()`) — all compiling into canonical `.gauge` IR and atomic CAS-backed transactions.
- **Single Declarative IR & Film/Robotics Interchange (`project.gauge`, `.gpreset`, `.usda`, `.exr`, `.gvdb`, `gauged`)**: `gauged` owns revisions, proposals, diffs, and atomic undo over a single Merkle-hashed project IR (`gauge-spacetime` + `gauge-model`) on an exact integer `Flicks` ($705{,}600{,}000\text{ Hz}$) clock unifying video frames, physics substeps, robot control ticks, audio samples, and rational `TempoMap` beat morphisms. Heavy payloads (meshes, sparse $8^3$ volumes, atomic graph specs, recorded audio stems) bind cleanly as content-addressed sidecars, keeping Git diffs and agent context compact.
- **Unified 4D Spacetime Engine (Rust + WGSL/OpenCL/CPU)**:
  - **Physics & Multi-Physics Core (`gauge-spacetime` + `gauge-sim` + `gauge-world` + `gauge-gpu`)**: Deterministic $SE(3)$ rigid bodies, Featherstone $O(n)$ ABA articulated robots (URDF/UsdSkel), Voronoi fracture + breakable XPBD glue, intersection-free IPC $C^2$ log-barrier + GPU graph-colored AVBD cloth, 1D Cosserat rods, GPU-resident fused G2P2G MLS-MPM/APIC continua (liquid/elastic/snow), Eulerian 3D MAC Pyro/Smoke fluid, DEC cochain multiphysics (`ChipCochainField`), 3-Band Hybrid Room Acoustics (`AcousticCavity`), 5-Atom Port-Hamiltonian acoustic bodies & circuits (`AcousticBody`, `AnalogCircuit`), and energy-preserving Dirac port coupling — serving both single-world cinema ($B=1$) and closed-loop multimodal robot environments (RGB/Depth/Normals/Flow/IDs, LiDAR, 6-axis F/T, Tactile, IMU, Unified Acoustic Foley).
  - **Unified Post-DAW Sound Physics & Streaming Audio DAG (`gauge-audio`)**: One zero-latency, sample-accurate 48 kHz stereo DAG mixer with aux sends, topological longest-path PDC, and 3D BVH/ARC spatial acoustics — **5-Atom Port-Hamiltonian instruments & circuits** (`audio.atomic`), **physics-synchronized foley** (`audio.foley`), and **live world microphones** (`audio.world_mic`) run directly on the shared Flicks timeline alongside recorded audio clips, live playback, render, and audio-reactive visuals, with 24-band ERB perceptual fingerprinting (`analyze_wav`).
  - **Unified Optics, Kernels, Embedded Physics & Optical Oracles (`gauge-compose` + `gauge-kernel` + `gauge-gmdl` + `gauge-geode` + `gauge-glint` + `gauge-generate-api` + `gauge-render`)**: Compiles the spacetime worldsheet once (`CompiledWorldsheet`) with 2D/4D DoD/RoI pruning, E-Graph-fused differentiable kernels across `Image`, `Surface`, `Geometry`, `Audio`, and `Field` domains, linear ACEScg multi-AOV rendering (`.exr`), schema-free `.gmdl` weight capsules (`gauge-gmdl`), first-party embedded GEODE `0006` Operator-Space Deflation & Mori–Zwanzig Closure (`gauge-geode`) guarded by `gauge-sim::accel` analytical invariants (`PhysicsAccelerator` / `PhysicsOptimizer`), embedded GLINT optical residual inference (`gauge-glint` + `gauge-gpu::optical`) with offline `.gpb2` packet export (`gauge-generate-api`), unified 5-Atom & 3-Band Hybrid Room Acoustics in `gauge-sim`, and the 48 kHz streaming Audio Mixer in `gauge-audio`. FFmpeg/ffprobe act only as controlled sidecars for decode/encode/probe.

## Build and run

```bash
cargo build --release -p gauged --bin gauged \
  -p gauge-bridge --bin gauge-bridge \
  -p gauge-cli --bin gauge \
  -p gauge-mcp --bin gauge-mcp
```

Requires FFmpeg dev libs (`libav*` via `pkg-config` or `FFMPEG_DIR`, CI uses
FFmpeg 9) and `libclang` (`libclang-dev` on Debian/Ubuntu, LLVM + `LIBCLANG_PATH`
on Windows, Command Line Tools on macOS). On Linux, also install audio/Vulkan deps:

```bash
sudo apt install libclang-dev libasound2-dev libvulkan1 mesa-vulkan-drivers
```

For fast local dev iteration (auto-selects `wild`/`mold`/`lld`, plus optional `--no-debug` or nightly `--cranelift`):

```bash
scripts/dev-fast.sh build -p gauge-cli --bin gauge -p gauged --bin gauged -p gauge-bridge --bin gauge-bridge
```

Launch engine CLI, bridge server (for [GRAIN](https://github.com/imjunseong958-droid/grain)), or project workflows:

```bash
gauge-bridge --dir ./my-project --frame-slot /dev/shm/gauge.gfm1
gauge --dir ./my-project clip.mp4       # import media into project
gauge --terminal --dir ./my-project -p "trim clip to 2s and add a title"
gauge proposals | gauge accept <id> | gauge reject <id>
gauge preset save presets/card.gpreset
gauge preset apply presets/card.gpreset --param headline="Launch" --param accent=#ff3366
gauge render --dir ./my-project         # or: gauge frame, gauge world sheet
```

Set `GAUGE_GPU=opencl` for OpenCL or `GAUGE_GPU=0` for CPU rendering.

## Agents and MCP

`gauge-mcp` exposes a slim **3-tool** JSON-RPC MCP surface over **stdio** or
**Streamable HTTP** (`POST /mcp`, `DELETE /mcp`, `GET /health`), plus standard
MCP `resources`, `resources/templates`, `prompts` (skills & playbooks),
`completions`, and `logging/setLevel` (all mutations stage reviewable proposals
through `gauged`):

| Tool | Purpose |
|---|---|
| `observe` | Read-only inspection (`state`, `frame`, `measure`, `catalog`, skills/manuals). |
| `python` | Sandboxed Python (`RLIMIT_*`, isolated `TMPDIR`, scrubbed env) with bundled `gpy` SDK and automatic CAS proposal collection (`Project.submit()` / `World.submit()`). |
| `produce` | Deliverables & external runs (`render`, `handoff`, `export_gpb2`, `make`, `preview`, `job`, `scene`, `save_preset`). |

```bash
gauge-mcp --dir ./my-project --print-config              # print stdio client MCP config
gauge-mcp --dir ./my-project                             # run stdio MCP server
gauge-mcp --dir ./my-project --http 127.0.0.1:7700       # run Streamable HTTP MCP server
gauge-mcp --dir ./my-project --http --print-config       # print Streamable HTTP client config
```

External MCP servers (local `stdio` commands or remote `http://`/`https://`
endpoints, such as external video generation MCPs) can attach into Gauge chat
(API key, Claude Code, or Codex) and terminal via `~/.gauge/mcp.json` or
`<project>/.gauge/mcp.json` (`Settings → MCP` or `--mcp-tools`). Optional local
transcription uses `whisper.cpp` (`GAUGE_WHISPER_BIN`, `GAUGE_WHISPER_MODEL`), while
native audio-capable MCP agents can inspect bounded raw audio clips directly via
`observe` `measure` with `audio: true` (emitted as MCP `audio` content blocks,
with no transcriber required).

## Models, providers, and generation

Embedded GEODE physics capsules (`.gmdl`, active revision **`0006`**, PolyForm Noncommercial 1.0.0)
use 4-digit zero-padded sequential versioning starting at `0001` (`0001` → `0002` → … → **`0006`**,
incremented by `+1` on every GEODE update and synced from `geode/spec.py` via
`python3 -m geode.export_rust_mirror`). **`GEODE 0006 Nano`** (`38.9 KB` FP16) is compiled
directly into `gauge-geode` and enabled out of the box; higher-capacity external capsules placed in
`~/.gauge/models/` (`geode.gmdl`, `geode_pro.gmdl`, `geode_core.gmdl`, `geode_spd_core.gmdl`, or
`geode_nano.gmdl`) or pointed to by `GAUGE_GEODE_GMDL` override the built-in Nano weights (set
`GAUGE_GEODE_GMDL=off` to force pure analytical `ZeroModel` fallback). Similarly, local GLINT
`.gmdl` optical capsules placed in `~/.gauge/models/` (or pointed to by `GAUGE_GLINT_GMDL` /
`--glint <auto|off|path>`) run embedded in-process with zero HTTP transport (set
`GAUGE_GLINT_GMDL=off` or `--glint off` for pure analytical `ZeroModel` fallback).
For built-in chat/terminal (not needed for `gauge-mcp`),
connect an API key (`ANTHROPIC_API_KEY` or `OPENAI_API_KEY`, with optional
`--provider`, `--model`, `--base-url`) or use an installed local CLI (`Claude
Code` or `Codex`) in **Settings → Chat**.

Local command providers for recipe `generate` steps and custom `.gmdl` overrides are configured in
`~/.gauge/generation.json` (`GAUGE_GENERATION`). Offline Posterior v2 `.gpb2` datasets are packed and
verified directly with `gauge posterior`:

```bash
gauge posterior pack shot.gauge --frames 0..48 --scale 0.5 -o shot.gpb2
gauge posterior dataset rooms/* --each 8 --scale 0.5 --target across=2,paths=64 -o train/
gauge posterior inspect --verify shot.gpb2
```

## Testing

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets --no-deps -- -D warnings
cargo test --workspace                                # fast local suite (skips #[ignore = "slow ..."] E2E tests)
cargo test --workspace -- --ignored --skip crash_on_purpose --skip real_keychain --skip real_footage_roto_under_a_shutter
GAUGE_BIN="$PWD/target/debug/gauge" GAUGED_BIN="$PWD/target/debug/gauged" \
  python3 -m unittest discover -s sdk/python/tests -t sdk/python
(cd lean && lake build && lake test)
```

Heavy FFmpeg render, multi-second daemon, and 3D solver E2E tests are marked `#[ignore = "slow ..."]` so local `cargo test` stays fast while CI runs both the fast and slow/E2E suites.

## Licenses

Licensed under the **PolyForm Noncommercial License 1.0.0** ([LICENSE](LICENSE))
for noncommercial use; commercial use requires a separate license.

```text
Required Notice: Copyright (c) 2026 LIM JUN SEONG (https://github.com/imjunseong958-droid/gauge)
```

Bundled fonts are under SIL OFL 1.1; see [licenses/README.md](licenses/README.md).
