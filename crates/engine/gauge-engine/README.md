# gauge-engine

Native media engine for Gauge. `gauged`, the agent harness, and the editor's bridge call
it in-process as the `gauge_engine` library; the `gauge-engine` binary exposes the
same operations for debugging and scripting.

```
cargo test -p gauge-engine
cargo build --release -p gauge-engine
cargo build --profile maxperf -p gauge-engine   # fat LTO, slowest link, fastest binary
```

Release builds use thin LTO and `codegen-units = 1`, and the binary's allocator is mimalloc.

Default resource limits:

- CPU budget from `available_parallelism` (override with `GAUGE_CPUS`)
- ffmpeg thread caps so decode does not oversubscribe
- hardware encode by default when VideoToolbox/NVENC/QSV/AMF is listed, but not on a Mac in a virtual machine, whose VideoToolbox can stop answering (`--software` or `GAUGE_ENCODER=software` to force libx264; `--prefer-hardware` or `GAUGE_ENCODER=hardware` to force a hardware attempt)
- libx264 `veryfast`/`faster` on small machines instead of `medium`
- frame extraction parallelism is capped
- a transcription runs on half the CPUs, four at most (whisper.cpp alone takes four whatever the machine has)
- decode hwaccel: VideoToolbox on macOS (not in a virtual machine, where it can stop answering), D3D11VA on Windows (only where a D3D11 video device opens: a machine without one decodes in software) (`GAUGE_HWACCEL=none` disables; `GAUGE_HWACCEL=cuda` forces another backend, with nothing tried first)

`gauge-engine resources` prints the resolved budget. Other knobs: `GAUGE_FFMPEG_THREADS`,
`GAUGE_WHISPER_THREADS`, `GAUGE_EXTRACT_JOBS`, `GAUGE_PRESET`, `GAUGE_CRF`, `GAUGE_PROBE_TIMEOUT_MS`.

A render encodes its picture a stretch of about four seconds at a time and keeps the stretches,
and its sound beside them (each media file's decoded ten seconds at a time, and the AAC in pieces of
22 seconds), so rendering again after an edit encodes only what the edit touched and joins the rest
(`../gauge-render/src/sections.rs`, `../gauge-render/src/kept_sound.rs`). `GAUGE_SECTION_CACHE` names their
folder, or `off` encodes every render whole; `GAUGE_SECTION_CACHE_GB` is how much they may take, 10 unless
told. `cargo run --release --example export_bench` says where a render's time goes.

A render's sound, and the loudness and peaks QC measures, are mixed by `gauge-audio`, the mixer playback
plays. There is no other mixer: `GAUGE_SOUND`, which once chose FFmpeg's filter graph, is not read.

ffmpeg/ffprobe paths, encoder listings, and hwaccel flags are resolved once per
process. Multi-frame `probe frames` seeks in bounded parallel. Exact frame
and timeline-capture artifacts use the project-local
`.gauge/cache/derived` cache and publish a manifest only after generation
completes. Compile regexes are cached.

Commands:

| Command | Role |
|---|---|
| `probe info/silence/scenes/frames/frame` | ffprobe/ffmpeg analysis and exact frames |
| `probe transcribe/listen` | Optional local whisper.cpp transcription and explicitly bounded listening observations |
| `encoders` / `select-encoder` | hardware encoder discovery (`select-encoder` stays opt-in) |
| `resources` | laptop CPU/encode budget |
| `proxy-key` / `proxy-args` / `proxy-run` | deterministic proxy cache keys, proxy ffmpeg argv, and proxy transcodes |
| `probe media-info` | codec, profile, pixel format, bit depth, colour tags, and the camera, lens, reel and timecode tags a file carries |
| `render --preset standard\|review\|prores_hq` | a program render; `review` is full-size H.264 at 12 Mb/s, `prores_hq` the ProRes 422 HQ master in QuickTime with 24-bit PCM |
| `loudness` | programme EBU R128 loudness (`analysis::loudness::measure_program`): integrated, LRA, true peak per channel, momentary/short-term series every 100 ms |
| `qc` | the picture QC pass (`analysis::qc::picture_qc`): Rec.709 gamut (BRNG), Y′ 64–940, flashing, black |

Loudness mixes the program's sound with the render graph and runs FFmpeg's
`ebur128` over it; levels with no signal are `-inf` in Rust and `null` in
JSON. Picture QC draws every frame with the compositor at 360 p, converts it
to 10-bit 4:2:2 Rec.709 limited range as a master is encoded, and measures it
with `signalstats` and `blackdetect`. The ProRes master uses
`prores_videotoolbox` on a Mac where it opens, otherwise `prores_ks` profile 3.

Transcription uses `GAUGE_WHISPER_BIN` (or `whisper-cli` on `PATH`) and
`GAUGE_WHISPER_MODEL`. It prepares mono 16 kHz WAV ranges and stores typed JSON
under `.gauge/cache/derived`; `listen` requires a start plus an end/duration and
is limited to two minutes. `GAUGE_WHISPER_CPP_VERSION` and
`GAUGE_WHISPER_MODEL_VERSION` can pin cache identity. Provider transcription is
not selected from API keys and is unavailable until an explicit upload/consent
adapter is implemented.
