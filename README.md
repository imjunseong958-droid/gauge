# Industrial Kerf

> **Ultimate Goal — Infinite Physically Grounded Reality for Cinema & Physical AI**
>
> Industrial Kerf combines a **high-precision, Houdini-grade deterministic 4D physics & procedural engine** with **open neural solver hooks** (so future learned physics solvers can accelerate simulation without breaking physical laws) and **open generative/diffusion model hooks** (so evolving video/image diffusion models deliver photorealistic appearance).
>
> Autonomous agents orchestrate everything at the right level of fidelity—fast timeline editing when full simulation isn't needed, full continuum/rigid/cloth/fluid physics when precision matters—to both **produce film-grade cinema** and **generate infinite, physically grounded, multi-AOV 4D training data for Physical AI, robotics, and embodied world models**.

Industrial Kerf is a native, code-first, agent-driven 4D world, physics, and video engine built in Rust ([GPUI](https://www.gpui.rs) desktop UI, local `kerfd` daemon, and 3-tool MCP server).

## Architecture

- **Frontend (`kpy` Python SDK + 3-tool MCP)**: Agents and scripts author
  everything—timeline time-axis edits, Houdini-style procedural SOP/VDB/Wrangle
  geometry (`kpy.Geo`), declarative DOP physics (`kpy.sim`: RBD Voronoi Fracture,
  IPC cloth, Pyro/Smoke fluid, unified MLS-MPM/APIC liquid/elastic/snow, and
  bi-level differentiable 4D inverse design), 3D/4D scenes (`Scene3D`, `World`),
  custom kernels & `.cube` LUTs, Rust solvers (`kpy.solve`), and Posterior v2
  (`.kpb2`)—in Python with the bundled [`kpy`](sdk/python/kpy) SDK, compiled
  into atomic CAS-backed transactions.
- **Declarative IR & Film Interchange (`project.kerf`, `.kerfpreset` v2, `.usda`, `.exr`, `.kvdb`, `kerfd`)**:
  `kerfd` (started on demand, one per project) owns revisions, proposals, diffs,
  and atomic undo. Projects are plain text for Git merging (`kerf new`, `kerf sync`),
  and pure-Rust film interchange supports OpenUSD (`.usda` animated scenes),
  ACEScg 32-bit multi-AOV OpenEXR (`.exr`), and lossless sparse $8^3$ volumetric
  archives (`.kvdb`).
- **Unified 4D Engine (Rust + WGSL/OpenCL/CPU)**: Compiles the full spacetime
  worldsheet (cuts, transitions, speed ramps, rich-text `title@1`, 27 blend
  modes, `aux` track mattes, 3D meshes, sparse `.kvdb`/`.usda` volumes with
  exact Z-buffer occlusion, linear-light/ACEScg color, and Rust audio) with
  Merkle-DAG incremental caching and open hooks for learned physics optimizers
  (`kerf-oracle`) and external generative/neural renderers (`kerf-generate-api`).
  FFmpeg/ffprobe are used as controlled sidecars for decode/encode/probe.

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
kerf                                   # open desktop editor (last project or launcher)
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

## Providers and generation

Kerf ships no AI models. For built-in chat/terminal (not needed for `kerf-mcp`),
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
