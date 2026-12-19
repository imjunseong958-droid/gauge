# Kerf's icon

`industrial-kerf.svg` is the icon, and the only place it is drawn: the Penrose
diagram of Minkowski spacetime, all of it folded into one diamond (the mark of a
keyframe, too), cut along a moving observer's simultaneity slice, coloured as
lacquerware after a red-crowned crane (the future in vermilion over the past in ink
black, the black inlaid with gold, on a snow-white tile). Everything else here is
made from it by `tools/kerf-icon`:

```sh
cargo run -p kerf-icon            # writes the files below again
cargo run -p kerf-icon -- --check # fails if any no longer matches the SVG
```

| File | For |
|---|---|
| `industrial-kerf-<side>.png`, 16 to 1024 | The Linux package's `icons/` (16 to 512), which `install-desktop-entry.sh` installs into the user's hicolor theme, where the desktop entry finds the editor's icon |
| `industrial-kerf.ico` | `kerf-editor.exe`, through `kerf-editor.rc`, and the Windows installer (`SetupIconFile`): 16, 24, 32, 48, 64 and 256 pixels |
| `industrial-kerf.icns` | The macOS app's `Resources`, named by `CFBundleIconFile`: 16 to 512 points at 1x and 2x, the tile at macOS's 824 of 1024 where the others' is 896 |

The files are in the repository, not made by the build, so that building the editor
needs no SVG renderer on any of the three systems, the build and the installer can
name them as plain files, and a change to the icon shows in review as the pictures it
changes. `cargo test -p kerf-icon` renders the SVG again and fails when a file is
missing or differs from it by more than rounding, so the two cannot drift apart.
