# Industrial Kerf editor

The native desktop editor for Kerf: one Rust program, `kerf-editor`, drawn with
[GPUI](https://www.gpui.rs), the UI framework Zed is built on. It keeps the project in
`kerfd` through `kerf-bridge` (`crates/agent/kerf-bridge`), which it links; the
window keeps no second editable copy of the project, and draws what the bridge's events
leave. It draws with Metal on macOS, DirectX 11 on Windows, and Vulkan on Linux, on X11
or Wayland.

## Build

From the repository root, with kerfd beside it:

```sh
cargo build -p kerf-editor --bin kerf-editor
cargo build -p kerfd --bin kerfd
```

The editor and its crates under `crates/` are members of the repository's unified Cargo
workspace, so `cargo fmt --all`, `cargo clippy --workspace --all-targets`, and
`cargo test --workspace` cover them alongside the engine and runtime. Its parts are split
into crates so a change rebuilds its own crate and those above it rather than the whole
editor; `tests/editor/layers.rs` keeps the crates and modules to their layers. It links
FFmpeg through the bridge, found as kerfd finds it (`FFMPEG_DIR`, or `pkg-config`).
Build it with `--release` to judge playback: the live preview draws its frames in the
bridge.

What it needs to build, beside FFmpeg and the libclang that makes its bindings:

- **Linux**: xkbcommon, xcb, Wayland, fontconfig and freetype, and the Vulkan loader, for
  GPUI, and ALSA, for playback. On Debian and Ubuntu:

  ```sh
  sudo apt install libclang-dev libasound2-dev \
      libxkbcommon-dev libxkbcommon-x11-dev libwayland-dev libxcb1-dev \
      libx11-xcb-dev libfontconfig-dev libfreetype-dev libvulkan1 mesa-vulkan-drivers
  ```

  At run time it loads libxkbcommon, libxcb, libwayland-client and the Vulkan loader
  from the system, and needs a Vulkan driver: Mesa's (`mesa-vulkan-drivers`), or the GPU
  vendor's. With no GPU, Mesa's lavapipe draws it in software.
- **macOS**: the Command Line Tools (`xcode-select --install`). Xcode is not needed: the
  editor compiles GPUI's Metal shaders as it opens (`runtime_shaders`, in `Cargo.toml`).
- **Windows**: Visual Studio's C++ tools, for the linker and the resource compiler that
  puts Kerf's icon in `kerf-editor.exe` (`assets/icon/kerf-editor.rc`). A release build
  also needs `fxc.exe`, from a Windows SDK, to compile GPUI's shaders (a debug build
  compiles them as it opens). GPUI looks for it on `PATH` and in SDK 10.0.26100.0 alone,
  and stops with "Failed to find fxc.exe": with another SDK, set `GPUI_FXC_PATH` to its
  `bin\<version>\x64\fxc.exe`. `scripts/package-kerf-windows.ps1` does this by itself.

## Run

```sh
target/debug/kerf-editor [project-dir] [kerfd-binary]
```

The project and kerfd may come from `KERF_PROJECT_DIR` and `KERFD_BIN` instead. Without
a project the editor opens the one last worked on, or with none to go back to, makes an
untitled one where new projects go and opens that: it starts on the conversation, and
the project launcher is what New Project… opens. A `kerf://<project>/rev<N>@HH:MM:SS:FF` link in place of the project
opens the recent project it names at that moment (`crates/editor_state/src/links.rs`); macOS hands links to
the running editor. `kerf` opens it the same way, finding it
beside itself, in the installed app on macOS, or in `target/debug` and `target/release`
(`KERF_EDITOR_BIN` names another), and passes it kerfd through `KERFD_BIN`.

- `--quit-after-ms <ms>` quits after that long, for a smoke run; the package checks start
  the editor so and need it to exit cleanly. A smoke run (one that quits on its own, or
  asks for `--screenshot`) opens no project it was not given and makes none (with no
  project it shows the launcher), and says nothing on its own at launch.
- `--settings-dir <dir>` keeps the editor's settings in that folder (`editor.json`), and
  keys out of the system's keychain; `KERF_EDITOR_PREFS` names the file itself.
- `--window-size WxH` (as `1600x1000`) opens each window of the run at that size rather
  than edge to edge.
- `--render-preview` renders the project's preview once it is open, saying nothing else
  at launch.
- `--screenshot <file>` writes a PNG of the first window as the run quits (after
  `--quit-after-ms`, else half a second) on X11 and macOS; on Wayland and Windows it says
  it cannot, and the picture is taken from outside (below).
- `--serve-mcp --dir <project>` opens no window: it serves Kerf's tools over MCP on stdin
  and stdout, as `kerf-mcp` does. Claude Code and Codex, as the editor's chat providers, are
  given the editor to run this way where no `kerf-mcp` is found (`kerf-providers`'
  `server.rs`).

Off macOS, an editor started for `kerf://` links alone hands them to the editor already
open, through a link inbox (a socket in the runtime folder, else a port named in the
settings folder), and ends.

Where `--screenshot` cannot (Wayland, Windows), or to catch the window mid-run, a picture
of it is taken from outside.
On Linux with no display, on a virtual X server, which needs the Composite extension or
the Vulkan frames come out black, with ImageMagick's `import` and `xdotool`:

```sh
xvfb-run -a -s "-screen 0 1600x1000x24 +extension Composite" sh -c '
    target/debug/kerf-editor /path/to/project & P=$!
    sleep 3; xdotool mousemove 800 500; sleep 6
    import -window "$(xdotool search --pid $P | tail -1)" /tmp/kerf.png
    kill $P'
```

With no window manager, GPUI draws its first frame on the first input event, so the
pointer is moved over the window before the picture is taken.

`KERF_REDUCE_MOTION=1` turns motion off, as Settings ▸ Appearance does, and `=0` keeps it on
whatever Settings and the system say. `RUST_LOG=editor_session::session=debug` logs every
event the bridge sends.

If Vulkan finds no driver there, point it at lavapipe:
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`. On macOS, `screencapture -l`
takes a window by its id.

## Assets

`assets/fonts` holds the faces the interface is set in, each with its licence beside it
(`licenses/README.md`, Fonts); the packages carry the licences in their `fonts` folder.
`assets/icon` holds Kerf's icon, drawn once in `industrial-kerf.svg` and rendered by
`tools/kerf-icon` to the PNG, `.ico` and `.icns` files beside it
([assets/icon/README.md](assets/icon/README.md)).

## Packaging

`packaging/` holds what the packages carry beside the programs; the scripts in
`scripts/` build the editor with `cargo build --release -p kerf-editor --bin kerf-editor` and put it with
`kerfd`, `kerf`, `kerf-mcp`, `ffmpeg` and `ffprobe`:

- **Windows** (`scripts/package-kerf-windows.ps1`): a zip with `kerf-editor.exe`, the
  FFmpeg DLLs and the Visual C++ runtime, and the same folder as an installer
  (`packaging/windows/kerf.iss`, Inno Setup) that registers `kerf://` links.
- **macOS** (`scripts/package-kerf-macos.sh`): `Industrial Kerf.app`, laid out by
  `scripts/bundle-kerf-macos.sh` from `packaging/macos/Info.plist`, with FFmpeg and the
  Homebrew libraries it loads copied into `Contents/Frameworks`.
- **Linux** (`scripts/package-kerf-linux.sh`, `-deb.sh`, `-rpm.sh`): a folder with the
  programs in `bin/` and FFmpeg in `lib/`, taking from the system only what
  `packaging/linux/system-libraries.txt` lists, packed as a `.tar.xz`, a `.deb` and an
  `.rpm`; `packaging/linux/install-desktop-entry.sh` registers the folder's editor for
  `kerf://` links, and `industrial-kerf.desktop` is the entry the `.deb` and `.rpm`
  install.

Each `THIRD-PARTY.txt` says what its package carries and on what terms. The
`scripts/check-kerf-*` scripts run what was packed with nothing else on `PATH` and fail
when it loads anything it should carry from outside itself.
