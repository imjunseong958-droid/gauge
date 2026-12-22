//! On-demand topic manuals for `observe(op="catalog", help="<topic>")` and MCP resources (`kerf://manual/<topic>`).
//!
//! Moving observation-space glossaries and deep workflow guides out of the Turn-0
//! tool input schemas keeps the cached Turn-0 prefix compact while preserving every
//! detail on demand with zero cache invalidation.

use kerf_lang::reference;
use kerf_model::Catalog;
use serde_json::{json, Value};

/// One static on-demand manual entry.
pub struct Topic {
    pub name: &'static str,
    pub summary: &'static str,
    pub(crate) body: &'static str,
}

/// Every static topic available via `observe(op="catalog", help="<name>")` or `kerf://manual/<name>`.
/// (`"reference"` is also served dynamically from `kerf_lang::reference`.)
pub const TOPICS: &[Topic] = &[
    Topic {
        name: "cuts",
        summary: "Sound cuts, speech joins, pauses, repeats, restarts, and `snap=pause` report fields.",
        body: "\
# `observe(op=\"measure\", cuts=true | {\"pauses\": <seconds>})`

Measures how every audio cut sits in each media's own sound levels (0.01 s windows) and transcripts:
- `summary`: counts of `quiet` (in a pause), `low` (breath/decay), `sound` (speech-level sound), `inWords` (cut inside a transcribed word), `tight` (quiet but within 0.05 s of clip sound), `faded` (under a transition), `fadesInSound` (transition plays past a quiet cut into speech-level sound; listed with `fade.seconds` and `fade.level`), `notMeasured`, `tookMore`, and `air` (`least` and `median` quiet in seconds).
- `cuts`: up to 40 unclean cuts (`cutsNotListed` for overflow): `clip`, `end`, `at` (sequence), `source` (media), `before`/`after` dBFS, and `word`.
- `media`: speech and pause dBFS thresholds per media.
- `joins`: where sound crosses between footage stretches: `plays` (words either side with `‖` at cut), `took` (`tookSeconds`), or `replays`. `tookMore` flags joins that cut a restart plus 1–2 extra unmatched words (`out`, `in`) — read `plays` as a sentence.
- With a transcript: `pauses` (waits ≥ 0.75 s unless `{\"pauses\": <seconds>}`, min 0.3 s), `repeats` (doubled words/phrases), and `restarts` (`said`, `between`, `again`), each with `cutTo` when straddling a cut.
- Editing helpers: trim/split with `snap=pause`, shorten a pause with `extract <clip> pause=\"…\" leave=<dur>`, remove repeats/restarts with `extract <clip> said=\"…\"`.",
    },
    Topic {
        name: "eye",
        summary: "Eye-trace across video cuts between shots with guides (`guide`, `take`, `jump`, `reversed`).",
        body: "\
# `observe(op=\"measure\", eye=true | {\"subjects\": {\"<media>\": \"<clip>\"}})`

Reads where the subject sits either side of every video cut between shots that have guide render steps (`render <sequence> …`):
- `summary`: `cuts`, `read`, `held` (subject jumps < 0.1 frame height), `jumps`, `reversed`, `takes`, `notMeasured`.
- `cuts`: each cut (`at`, `from`, `to`, `on` subject clip, optional `transition` and `under` tracks above).
- `guide`: read from the two guides' `ids` passes with nothing made: `out` and `in` boxes `[left, top, right, bottom]` in program frame shares, `jump` (frame heights), `across`/`down` (+right/+down), `size` ratio (>1 larger), `going` (`left`|`right`|`still`), `reversed: true` on opposite motion.
- `take`: same boxes/metrics measured in the generated take frames when both shots have files. If `guide` jumps unintentionally, fix the guide before paying for a take; if `guide` holds and `take` drifts, regenerate or pick another take.
- Use `from`/`to` to narrow long sequences (at most 64 cuts per call; `unread` counts the rest).",
    },
    Topic {
        name: "scopes",
        summary: "Luma/RGB/zones/histogram/vectorscope/HDR numeric color readings and `before` comparisons.",
        body: "\
# `observe(op=\"measure\", scopes=true, at=[...])` (or `tx(verify.scopes=[...])`)

Numeric video scope readings at program positions (8-bit SDR or PQ/HLG BT.2020 HDR):
- `luma`, `red`, `green`, `blue`: `min`, `mean`, `max` in percent.
- `clipped`: sample shares at `black` and `white` as `[R, G, B]`.
- `zones`: shares in `shadows` (<25% luma), `midtones`, and `highlights` (>75%).
- `histogram`: 16 even luma bands, darkest first.
- `chroma`: `castHueDeg`, `castMagnitude` (vectorscope vector in %), `saturation`, `onSkinLine` (share near skin tone line). Vectorscope angles from +Cb: magenta 50, red 103, skin 123, yellow 175, green 230, cyan 283, blue 355.
- `peaks`: densest colors (`hueDeg`, `magnitude`, `share`).
- `hdr` (HDR sequences): `peakNits`, `meanNits`, `overWhite`, `outsideBt709`, `referenceWhite`.
- With `proposal` (or `edit.scopes`), each reading includes `before` so one call compares pre- and post-grade numbers.",
    },
    Topic {
        name: "shows",
        summary: "Frame visibility, bounding boxes, occlusion (`hidden`/`by`), and edge clipping (`shows`).",
        body: "\
# `observe(op=\"measure\", shows=true, at=[...])`

Reads what actually appears on rendered frames from the `ids` pass (lowest track up):
- Per clip: `box` `[left, top, right, bottom]` in frame shares (absent if off-frame), `area` (unoccluded frame share), `shows` (visible frame share), `hidden` (occluded share), `by` (occluders, largest first), `edges` (frame edges touched), `opacity` (when < 1).
- `empty`: share of the frame covered by no clip.
- Watch for: a floor appearing in `by` of an object standing on it, a subject with no `box`, or an unintended edge clip.
- `unread`: clips omitted when exceeding per-frame clip/ID color limits.",
    },
    Topic {
        name: "stands",
        summary: "3D floor contact, floating/sunk/interpenetrating checks, and auto-grounding `script`.",
        body: "\
# `observe(op=\"measure\", stands=true[, at=[...]])`

Measures 3D clip contacts directly in scene geometry (units: frame heights, +Y down) with nothing rendered:
- `ground`: largest lowest clip with nothing underneath.
- `clips` (lowest track up): `on` (supporting clip). Resting clips list `slope` (deg) and `gap`.
- Non-resting runs (`frames: [first, last]`): `floats` (distance above floor), `sunk` (depth below surface + `share` of feet), or `air: true` (`over`/`up`), plus `worst` frame.
- `script`: ready-to-run `set <clip> y=…` grounding line (`cannot` if unsolvable). Run with `tx` and re-check because stacked objects do not move automatically.
- `through`: edge interpenetrations with other clips (`deep`, `share`, `frames`).
- `notMeasured`: mesh-into-mesh detail, round silhouettes inside boxes, alpha/masked/2D clips, cameras/lights/nulls/signals.",
    },
    Topic {
        name: "track",
        summary: "Zero-model point tracking, planar corner pinning, object rotoscoping, 3D camera solve, and GRIC `trackCamera`.",
        body: "\
# `solve(track={...}, from=..., to=...)` & `solve(trackCamera={...})`

Five zero-model visual trackers:
1. **Point**: `track: {\"x\": 0.5, \"y\": 0.4, \"clip\": \"n1\"}` — follows a textured corner; with `clip`, returns a `set` script for x/y keyframes (`lostAt` if lost). Parent overlays to a `gen=null@1`.
2. **Planar surface**: `track: {\"corners\": [[ul],[ur],[lr],[ll]], \"clip\": \"c2\"}` — tracks a flat screen/sign; returns animated corners, `outline` mask keyframes, and with `clip` a 3D surface placement script.
3. **Deforming object roto**: `track: {\"inside\": [[x,y],...], \"outside\": [...], \"box\": [l,t,r,b], \"clip\": \"c1\"}` — returns animated mask `outline` (3rd value per corner = edge softness) or `script` (`mask c add object points=...`). For crowded scenes, prefer a segmentation model step (`generate model=<matte>`).
4. **3D camera solve**: `track: {\"camera\": true, \"fov\": 40, \"clip\": \"cam1\"}` — solves moving camera through a static scene (hide moving overlays first); returns `gen=camera@1` `script`, reprojection `fit` (`error`, `worst`, `agreeing`; <1 px holds, >2 px slides), `fov`, `points`, `solved`/`reason`/`lensKnown`.
5. **GRIC SO(3)/SE(3) moving-camera tracker**: `solve(trackCamera={...})` (`from`, `to`, `maxFrames`, `fov`, `excludeBox`, `track`, `clip`, `workWidth`, `backgroundOnly`, `splitCuts`) — strips existing 3D overlays by default on real footage, auto-splits cuts into per-shot `gen=camera@1` keyframes, and reports `regime`/`fovDeg`/`meanReprojPx`/`gricHomography`/`gricEssential`/`cutsDetected`/`cutTimesSecs`/`shots`.",
    },
    Topic {
        name: "mesh",
        summary: "glTF inspection, embedded/external camera extraction, multi-mesh alignment, and scale fitting.",
        body: "\
# `solve(mesh={\"clip\": \"<id>\", ...})`

Inspects a `gen=mesh@1` clip's glTF file, reads the cameras it holds or a camera path file, and places meshes made in one space together:
- Basic: returns `triangles`, `size` (at `height=1`), `animations` (`name`, `number`, `seconds`, `playing`), and `cameras` (`name`, `number`, `fov`).
- `camera`: name or index of an embedded glTF camera → returns `gen=camera@1` `script` (onto `as` or a new camera) matching the mesh clip's placement and animation.
- `beside`: another mesh clip whose file is in the same space → returns `height`/`x`/`y`/`z` `script` placing the two together as one set.
- `from`: external camera path file (`extrinsics`/`intrinsics` per frame, or a single vertical FOV number) with optional `frame` (default 0), `rate`, `scale`, `lens`, `as`.
- `fits`: footage media id for `from` → solves world `scale` (and `fit.lens` when `lens` omitted) against footage frames, reporting `error` (out of 255) and `sure` confidence ratio.",
    },
    Topic {
        name: "sync",
        summary: "Audio multicam alignment, clock drift/jump detection, and `media sync` / multicam script.",
        body: "\
# `solve(sync=[\"ma\", \"mb\", ...])`

Aligns recordings of the same event by audio against the first media:
- `recordings`: per media `offset` (seconds into first), `confidence`, and minute-by-minute `course`:
  - `steady` (`within` seconds),
  - `drift` (`msPerMinute`, `minutes`, `from`→`to`),
  - `jump` (`jumps`: `after`/`before` timestamps and offset change), or
  - `unknown` (<2 matched stretches; `unknown` ranges are never guessed).
- `script`: builds a `multicam` sequence with each steady camera on its own track and writes `media sync mb with=ma@1.5s` (enforced by `sync.slipped` check). Drifting/jumping recordings are omitted into `notPlaced`. Use `seq=multicam` clips with `angle=V2` to switch cameras.",
    },
    Topic {
        name: "takes",
        summary: "Shot graphs (`graph`), take-vs-guide tracking (`takes`, `follows`, `placed`, `held`).",
        body: "\
# Shot Graphs & Take Evaluation (`graph`, `takes`, `follows`, `placed`, `held`)

- `observe(op=\"measure\", graph=\"<media>\")`: returns the shot's step DAG (`text`, `nodes`, `edges`, `cannot`, `notes`, `takes` with `use` lines, and `change` hints). Read before modifying a generated shot.
- `observe(op=\"measure\", takes=\"<media>\")`: scores every kept take of a shot against its guide (`moves=` subjects) with no model call, returning per-take `overlap` (0..1), per-clip `off`/`size`/`frames` of `shown`, and `best`.
- `observe(op=\"measure\", follows=\"<depth_media>\")`: compares a take's estimated depth map against the guide's depth pass (`off`, `farther`, `worst`, `order` rank correlation, per-clip breakdown).
- `observe(op=\"measure\", placed={\"take\": ..., \"clip\": ...})`: tracks one guide subject inside the take picture (`overlap`, `off`, `across`, `down`, `size`, `worst`, `read`).
- `observe(op=\"measure\", held={\"take\": ..., \"depth\": ..., \"clips\": [...]})`: combines `follows` + `placed` into a single 0..1 `held` score per subject and overall.",
    },
    Topic {
        name: "proxy",
        summary: "Fitting an authored 3D proxy to a reference video: compare/fitScene with no matte, autoBlock, horizon, matte IoU/Chamfer, lift, fit/fitTrack, adjoint `fit`, coverage, refs, trustOut, camera projection (`project`/`vdtm`), and what they feed `.kpb2` `footage`.",
        body: "\
# `solve(proxy={...})`, `solve(fit={...})`, & `produce(op=\"export_kpb2\", kpb2={...})`

Fit an authored 3D proxy to measurements of the reference video, and check it. A measurement (horizon, matte, tracked contacts) is a target to fit, never the result: the passes of the authored scene guide a model, which makes the pixels (`make`). All zero-model:
- `proxy.autoBlock`: places an atomic `kind` seed (`box|ball|cylinder|sheet`) and fits it to the reference in one call (`inside`/`outside`/`box`, `from`/`to`, `groundY`, `smooth`, `knots`, `refine`, `addRoom`, `matteOut`, `trustOut`) — measures the horizon, tracks the subject's silhouette, lifts its ground contacts into a path, fits the seed to the silhouette, and returns the `script`.
- `proxy.horizon: true` (optional `at`): measures the horizon from the vanishing lines of the program frame at `at`: `v` (row, `0` top .. `1` bottom), `tiltDeg` (camera pitch; roll is not measured), `confidence`, `pairs`, and `suggestedGroundY`.
- `proxy.compare` (`reference` video or media id, `at` or `frames`, optional `weigh`, `overlay`): with no matte, how well the scene reproduces the reference, frame by frame with `worstFrame`: `edgePx`, how far its region boundaries sit from the reference's colour edges (the measure to lower; about 0 once every boundary is within a compared pixel of an edge), and `bitsPerPx`, the bits a pixel of the reference costs said region by region. Both tell a scene far off from one near; neither tells apart versions within a pixel or so of each other, so a scene at 0 `edgePx` may still be off in what the picture does not fix (`unconstrained`). Neither compares between scenes. `weigh: [clip ids]` adds `sensitivity` (pixels a step of `x`/`y`/`z`/`scale`/`rotate_y` moves the picture) and `unconstrained` (per clip, combinations the picture does not fix, as distance against size: pin them by floor contact or a known size, never by the loss; numbers worked out from time are `skipped`). `overlay` writes the worst frame with the scene's boundaries in red.
- `proxy.fitScene` (`reference`, `at`/`frames`, `numbers: [{clip, params, stand}]`, `prior`, `photoWeight`, `evals`, `overlay`): you decide what is there and roughly where; it sets the named numbers (`x`, `y`, `z`, `scale`, `rotate_x`, `rotate_y`, `rotation`, a box's `width`/`height`/`length`, a person's `height`, a shape's `width`/`height`, and a camera clip's `pan`/`tilt`/`roll`/`fov`; a keyed one as a whole) in seconds to a minute, coarse to fine (code length plus `0.25 * photoWeight` consistency to bring a draft far off near, kept only where the edges agree, then edges plus optional multi-frame interior `photoWeight` consistency), projected off coupled `unconstrained` Fisher nullspace directions (damped when `photoWeight > 0`) and held near where you put it; `stand: true` keeps a clip's bottom where it is as its `scale` or `height` moves. Returns `before`/`after`, `moves`, `gaugeRank`, optional `photoBefore`/`photoAfter`, a `script` of `set` lines (apply the returned `patch` with `tx`), and with `overlay` the fitted scene's worst frame to look at, in the same call.
- Units: `x` is in frame widths; `y` (down), `z` (away) and sizes in frame heights; `z=0` is the camera's resting distance, and a camera clip at `z` sees from `z - 1.3737`.
- Fastest loop: write the whole scene once from a few frames (every object, rough place and size, the tracked camera), run one `fitScene` with every clip's numbers and `overlay`, apply its `script`, look at the overlay; fix only what is structurally wrong (a missing or extra object, the wrong kind), then fit once more. Do not tune numbers by hand.
- `proxy.matte` (+ optional `clips`): silhouette IoU & Chamfer score of the rendered proxies against a matte video (white on black).
- `proxy.coverage: true` (optional `at`, `focusDepth`, default 2): how much of the frame the 3D set covers from orbit ±45°, orbit +90°, and crane views about `focusDepth` (`minCovered`, `worstView`); flat backdrops out of depth do not count.
- `proxy.lift`: projects tracked 2D foot/wheel contacts `(frame, u, v, heightShare)` onto `groundY` via projective Gauss-Newton smoothing → returns 3D `set` script.
- `proxy.fit` (static clip id) / `proxy.fitTrack` (multi-knot spline, `knots: 2..6`) + `matte`: optimizes 3D pose against a matte video.
- `solve(fit={...})`: Reynolds-Transport 7-DoF rigid or 4D Euler-Lagrange trajectory adjoint fit (`clip`, `matte` or `box`+`inside`/`outside`, `at` or `from`/`to`/`keyframes:1..16`, `allowTiltRoll`, `iterations:5..160`, `cage:true` to fit a skinned clip's `handles` too).
- `proxy.refs` (`1..16`, optional `media`, `clips`): submodular K-frame selection anchored at Frame 0 maximizing 3D surface coverage; with `media`, `recipeArgs` names it (`first=`, `ref=`).
- `proxy.trustOut` + `matte`: writes a grey video of how far each pixel of the footage is to be kept beside the fitted proxies: added as a media, `kpb2.trust`.
- `proxy.project` (`spec` or `specPath`): multi-frame calibrated camera projection onto an authored mesh's UV atlas (`op: \"project\"`), writing observed RGB, continuous epistemic trust, residual, and optional specular/SH/shadow-albedo/displacement diagnostics inside the project folder.
- `proxy.vdtm` (`spec` or `specPath`): UV-free render-time novel-view camera projection (`op: \"vdtm\"`) via BVH + Unstructured Lumigraph Rendering + depth-gated EWA, writing projected novel-view RGB (`out`) and epistemic trust (`trustOut`) maps inside the project folder.
- `produce(op=\"export_kpb2\", kpb2={...})` (whole schema: `help: \"produce.kpb2\"`): a Posterior v2 `.kpb2` file of the sequence's frames, as `kerf posterior pack` writes it (`out`, `frames` `a..b`, `scale` 1/16..1, `policy` a mode or a `PosteriorPolicy` object, `holdout` `anchors=near2,seed=7,exposure=0.75,patch=16` for training data in which no target frame observes itself, `metresPerFrameHeight`, which is the sequence's `metres=` when absent and 1 where it says none, `refs` `[\"<frame>:<clip>\"]` for paired references, each that frame as the mesh clip shows in it with its places at rest, `footage` `behind`|`clean`|a media's id with an optional `trust` media: what every frame observes, as `footage_rgb` and how far each pixel is to be kept in `precision`. `behind` is what is behind the foreground meshes, `clean` that with what moves taken out, and a `vdtm` `out`/`trustOut` pair added as two media is a projection with its trust; a policy's `preserve_observed_min_precision`, as 0.5, holds the model to what is known that well); every tensor the engine's own number, no key and no network. `kerf posterior inspect --verify` reads it back. With `kpb2.live` (`chunk`, `provider`, `model`, `prompt`) the frames go instead, as `kerf posterior stream` sends them, through the person's Posterior v2 render model, and those it made are written: `frames` may then be several ranges, comma-joined (a seek between), at most 33 frames in all; it sends the project's frames to the person's provider, so it runs only in `auto` and counts against `previews`, as `preview` does.",
    },
    Topic {
        name: "direct",
        summary: "Inverse XPBD launch physics, cloth drape readings, SE(3) follow cameras, cameraPath, and CBF actor avoidance.",
        body: "\
# `solve(direct={...})`

Physics & cinematography solvers returning ready-to-run `tx` scripts (a cloth reading measures and returns none):
- **Inverse physics launch**: `clip` + `target: [x, y, z]` (`x` in frame widths, `y`/`z` in frame heights) + `at` → exact XPBD launch velocity.
- **SE(3) tracking camera**: `follow: \"<clip>\"` (+ optional `camera`, `offset: [x,y,z]`, `smoothing`, `fov`, `every`).
- **Frame-0-anchored camera move**: `cameraPath: \"orbit\"|\"crane\"|\"whip\"` (+ optional `degrees`, `rise`, `focusDepth`, `camera`, `fov`, `every`).
- **Multi-actor CBF avoidance**: `separate: [\"c1\", \"c2\", ...]` (+ optional `radius`, `margin`, `gamma`) → Control Barrier Function collision-free trajectories.
- **Cloth drape reading**: `clip: \"<physics=cloth clip>\"` alone (+ optional `at`, `every`) runs the clip's simulation as it is drawn, from the clip's start to `at` (its end when unsaid), and returns up to 16 `samples` (`at`, `box` and `center` as `target` is given, `drop` below rest, RMS `speed` in frame heights/s, worst edge `stretch` as a ratio, `touching` vertex count), with `vertices`, `pinned`, `obstacles`, and `settled`/`settledAt` (speed under 0.01). The sequence's `physics=static|dynamic` bodies are in the cloth's way (spheres, boxes, floors, static meshes, with their `friction`); the cloth moves none of them, and `touching` counts contact with spheres, boxes and floors only. Change `stretch`/`bending`/`cloth_pin`/`mass`/wind with the `tx` op `set-soft-surface` and read again.",
    },
    Topic {
        name: "edit",
        summary: "Edit scripts through `tx`: proposals, versions, previews, check findings, steps, takes, cast.",
        body: "\
# Edit scripts and proposals (`tx`)

- Every staging `tx` makes one proposal for user review, returning the document diff, check findings, `snapped` adjustments (edge moves / `said=` / `pause=` cuts), and before/after preview contact sheets (up to 8 frames per sheet: generators first, then earliest cut/change frames; before sheet first). Lines of the edit language go in a `script` op; typed ops beside them run in order (`help: \"tx\"`).
- **Versioning**: `mode: \"extend\"` with `proposal: \"<newest_id>\"` runs more ops on top of a pending proposal; `mode: \"revise\"` replaces it on the base project; `mode: \"forward\"` rebases a stale proposal onto the current revision (refused if referenced clips moved/cut/removed — then `revise`).
- **Steps & takes**: write `media add` + `step <media> add` lines directly in a script (or `media-add`/`step-add` ops); tweak with `step <media> set <n> key=val`; revert to a previous take's steps with the `restore-take` op.
- **Cast/styles**: the `set-cast` op adds new cast/style entries to the cast file with the proposal, when it is accepted (existing ones are user-owned).
- **One-shot grading**: `verify: {\"scopes\": [\"1s\", ...]}` gives post-edit + `before` scope readings in the same call.
- **Check findings**: black frames, edge gaps, flash frames, 1–2 frame stray shots at cuts/overlays, audio cuts inside words, titles/captions outside 90% title safe or overlapping, captions >17 chars/s, <5/6 s, or <2 frames apart.",
    },
    Topic {
        name: "presets",
        summary: "Inspecting, saving, and binding portable `.kerfpreset` templates.",
        body: "\
# Portable `.kerfpreset` Workflow

1. List presets: `observe(op=\"catalog\", presets=true)` (shared `presets/`, `.kerf/presets`, project root).
2. Inspect before binding: `observe(op=\"catalog\", preset=\"file.kerfpreset\")` → shows pattern, text slots, media slots with compatible imported `fits` (including `latestFrame`), and `made` step-generated media (no binding needed).
3. Save current sequence: `produce(op=\"save_preset\", savePreset=\"file.kerfpreset\"[, sequence=..., name=...])` (never overwrites existing files).
4. Apply preset: a `tx` op `{\"op\": \"apply-preset\", \"preset\": \"file.kerfpreset\", \"bindings\": {\"slot\": {\"media\": \"m1\", \"from\": \"0f\"}}, \"texts\": {\"t1\": \"New title\"}}`. Every slot must be bound (min duration includes transition handles). Answer's `ids` maps template ids to new project ids; run `make` for any `made` media.",
    },
    Topic {
        name: "steps",
        summary: "Recipe steps, `make`, neural `preview`, `toMake`, `models`, `cast`/`styles`/`brand`, and multi-part shots.",
        body: "\
# Generative Steps, `make`, & Neural `preview` Workflow

- `observe` `state` with `include: [\"toMake\", \"cast\", \"models\"]` reports `toMake` media (steps unrun or stale inputs, with `cannot` blockers and `notes`), `cast`, `styles`, `brand` (colors/fonts/tone/words), and `models` (`size`, `rate`, max `seconds`, `reads`, `more`, `guide`). Where the person has set up a Posterior v2 render model's server, `renderModels` lists it beside `models` (`provider`, `protocol` `posterior-v2`, `renderModel`): it is no `generate` model, and `produce` `export_kpb2` with `kpb2.live` streams frames through it (`help: \"produce.kpb2\"`).
- Write steps directly under a media with `tx`: `media add` (at model's size & rate) + `step <media> add …`.
- `render <seq> {packets.kpb2} [policy=forward|inverse|relight|harmonize|complete|compose_4d] [preserve=<precision>] [size=WxH] [from=<s>] [seconds=<s>]` packs the frames as Posterior v2 packets in the making, as `produce` `export_kpb2` `kpb2` does (`policy`: what each asks of a render model; `preserve`: the model is held to pixels known that well; `size` one scale of the sequence's, 1/16 to 1; no `pass=`, `matte=`, `rate=`). A later `generate … guide={packets.kpb2}` hands the file on; the steps stream through no Posterior v2 render model, which is `kpb2.live`.
- For shots longer than a model's `seconds`: split into parts with `render <seq> {d2.mp4} from=<s> seconds=<s>`, continue with `generate … guide={d2.mp4} first={a.mp4} from=<s> out={b.mp4}`, and join with `join {a.mp4} {b.mp4} {out} lap=1`.
- Call `produce(op=\"make\", media=\"<id>\"[, why=\"...\", rolls=1..8, wait=true])` once the edit is accepted (fix any `toMake.cannot` first). In `ask` mode it presents a Make card (`asked`); in `auto` mode it runs (`making`) as a `job` to poll/wait/cancel. Remove scratch trial media with `media remove <id>` once inspected.
- **Fast neural lookdev preview** (`auto` permissions): `produce(op=\"preview\", preview={...}[, sequence=..., proposal=...])` asks a shot model for a quick look (`prompt`, `model`, `still`, `at`, `seconds`, `decode:\"vae\"|\"surrogate\"`, `bgPreserve`, `first`, `refs`, `seed`, `editLambda`, `regionLambdas`, `codeOnly`, `out`). It draws each other pass the model `reads` as `guide_<pass>` (`depth`, `relative`, `normals`, `motion` for clips, `ids`, `clay`, `picture`), what is behind the meshes as `guide_bg` with `bgPreserve`, and sets preview speed (`steps`, `warm_start`, `decode`, …) only where the model takes it; the result's `session` is the name a model may keep its warm state and checkpoint branch by.",
    },
    Topic {
        name: "handoff",
        summary: "Exporting `.otio` and `.fcpxml` timelines and `.srt`/`.vtt` captions via `produce(op=\"handoff\", handoff=...)`, and `notCarried`.",
        body: "\
# Timeline Handoff (`produce(op=\"handoff\", handoff=\"otio\"|\"fcpxml\")`)

- Writes the whole sequence into `deliveries/` with no Python or FFmpeg: `otio` (OpenTimelineIO JSON for DaVinci Resolve & Premiere Pro) or `fcpxml` (FCPXML 1.9 for Final Cut Pro & DaVinci Resolve).
- Always tell the user what `notCarried` and `check` report:
  - Generators, titles, and nested sequences arrive as gaps; captions, clip properties, masks, effects, links, and mix are omitted;
  - Speed ramps export as overall speed and reverse as forward; non-dissolve transitions become dissolves (and in `fcpxml`, off-V1 transitions become cuts and tracks above V1 become connected clips); `otio` carries no frame size.
- `handoff=\"srt\"|\"vtt\"` writes the sequence's captions beside them, as subtitles a player or a platform reads; a sequence with none is refused.
- The finished video is `produce(op=\"render\", quality=\"master\")` (ProRes 422 HQ) or `quality=\"review\"` (H.264 to send round), written into `deliveries/` under the sequence's name (`name` for another, `codec` for another codec); poll it with `job` and `wait`, then tell the person where the file is.",
    },
    Topic {
        name: "python",
        summary: "Python authoring with the `kpy` SDK (`Scene3D`, `Project`, `World`, `Kernel`, `Transition`, `kpy.solve`, `kpy.posterior`) through the sandboxed `python` tool.",
        body: "\
# Python authoring with the `kpy` SDK

Kerf exposes a code-first 3-tool surface: `observe` (read), `python` (compute/solve/stage via `kpy`), and `produce` (render/export/make).
Use the **`python` tool** with the **`kpy` SDK** (Blender `bpy`-style Kerf Python) for timeline edits, procedural 3D `.glb` scenes (`Scene3D`), loops/math/PBR textures, authored 4D worlds (`World`), programmable shaders (`Kernel`/`Transition`) & `.cube` LUTs, Rust solvers (`kpy.solve`), and Posterior v2 packets (`kpy.posterior`). Pass the source as `python(script=..., name=...)`: it runs in an OS-sandboxed subprocess (isolated `TMPDIR`, credential scrubbing, Unix `rlimit` CPU/fsize/fd caps) inside the project folder, and the result carries `stdout`/`stderr`, `exit`, `wrote`, `sandbox`, and automatically collected `proposals` + `casAttachments` submitted via `Project.submit()` / `World.submit()`. Reuse `name` to revise a script; `python(file=\"scripts/<name>.py\")` runs one again. A script runs only in `auto` mode: otherwise the result is `asked`, nothing is written into the project, and the user starts it themself by sending `/run scripts/<name>.py` in the chat, or by switching the chat to Auto.

```python
import kpy
from kpy import Kernel, Material, Project, Scene3D, Transition, World, compile_check

# 1. Procedural 3D asset (.glb) + timeline + custom math filters/transitions
scene = Scene3D()
scene.box(size=(1.0, 0.5, 1.0), mat=Material(color=\"#d08040\", roughness=0.4))
scene.save(\"assets/prop.glb\")

proj = Project(\"demo\", dir=\".\")
seq = proj.sequence(\"s1\", rate=24, size=(1280, 720), metres=2.0)
c1 = seq.mesh(\"prop1\", file=\"assets/prop.glb\", track=\"V_3d\", at=\"0f\", dur=\"48f\", y=0.2, z=2.0)

# Compute color matrix / tone curve / FIR stencil / track matte / custom DSL in Python, run on Rust/WGSL:
c1.fx(Kernel.color_matrix([[1.08, 0.02, 0.0], [0.0, 1.0, 0.0], [0.0, -0.02, 0.94]]))
c1.fx(Kernel.dsl(\"let g = 1.0 + p0 * audio.y; vec4(color.rgb * g, color.a)\", p0=0.4))
compile_check(Kernel.dsl(\"vec4(color.rgb * 1.1, color.a)\"))  # optional pre-flight check

# Preferred: submit atomically as ONE kerfd transaction (`kerf tx`): accepted at once where
# the person allows an agent's edits, else staged for their review
receipt = proj.submit()
```

- **Dual-layer compute rule**: compute geometry, physics, curves, matrices, beat keyframes, and procedural Kernel DSL expressions in Python (`NumPy` + `Scene3D`, `World`, `Kernel`, `Transition`); execute every pixel on Rust/WGSL via `kernel.fx@1` and `kernel.transition@1`. `proj.check()` and `compile_check(...)` compile-check all inline DSL `code` against the real Rust compiler.
- **Rust solver bridge (`kpy.solve` & `kpy.look`)**: call `kpy.solve.track_camera(video)`, `kpy.solve.world_sheet()`, `kpy.solve.segment_layers(video)`, `kpy.solve.match_grade(...)`, `kpy.solve.match_sensor(...)`, `kpy.solve.fit_scene(...)`, `kpy.solve.fit(...)`, `kpy.solve.direct(...)`, `kpy.solve.horizon()`, `kpy.solve.proxy_coverage()`, `kpy.solve.proxy_auto_block(...)` — or `kpy.look(...)` (`look(at=[\"24f\"], scopes=True)`, `look(at=[\"24f\"], shows=True)`, `look(from_=\"0f\", to=\"48f\", flicker=True)`) — then blend/transform those numbers with NumPy before emitting `Kernel` / `Transition` / keyframes.
- **Posterior v2 (`kpy.posterior`)**: `kpy.posterior.pack(...)`, `kpy.posterior.inspect(..., verify=True)`, `kpy.posterior.stream(...)`, `kpy.posterior.contract()`, `kpy.posterior.check()`, `kpy.posterior.probe()`, and `proj.export_kpb2(...)`.
- **`Project.submit()` / `World.submit()`**: commits the compiled project/world and any `tx` `ops` as ONE `TransactionEnvelope` (`kerf tx`) written on the `revision` that `Project.observe()` reads (`REVISION_CONFLICT` if the project moved). `World.submit()` attaches new `.glb` bytes via CAS `attachments` so rejected proposals never dirty `assets/`. (`Project.stage_proposal()` / `World.stage_proposal()` remain supported.)
- The `kerf` a script calls is told your session and mode (`KERF_ACTING_AS`) and holds itself to them: what it stages is yours to `tx` revise or reject; it accepts or rejects only what `tx` would let you; it writes into the project only where your tools may; and it refuses what only the person does (`sync`, `make`, `carry`, `takes --use`, `load`, a direct `edit` without `--propose`). It has no provider key. The script itself runs as the person's OS user: one that drops the variables or speaks to kerfd directly has their authority, which is why running scripts is the person's grant (`runs`, or `auto`).
- Two spaces meet here. A `.glb` is glTF's: `+Y` up, `+Z` toward the viewer, any unit. The timeline is Kerf's: `+X` right, `+Y` down, `+Z` away, in frame heights. A mesh clip does not place a file's coordinates in the world: it centres the file's box and scales it to the clip's `height`, then puts that at the clip's `x`/`y`/`z`. So build a model about its own middle at any size, and place and size it with the clip.
- The package runs the `kerf` program for what only the engine knows, and first asks it what it speaks (`kerf contract`): a `kerf` of another version of the commands is refused as `kpy.ContractMismatch`, which names both. `kpy.__version__` is the package's, and `kpy.engine_contract(path)` what a `kerf` says. A command of the engine's that fails raises `kpy.KerfError`, whose `code` says which failure it is (`RUNTIME_UNAVAILABLE`, `REVISION_CONFLICT`, ..., or `FAILED`) and whose `engine_unreachable` whether kerfd was out of reach: decide by those, not by the words.
- A shot that follows a reference video is authored, not taken from it. Measure the reference: `kpy.solve.track_camera(video)` (`WorldCamera.from_track_camera(report)` reads it), `kpy.world.segment_video(path)` for what moves apart from the background, `kpy.solve.horizon()`, `kpy.solve.match_grade(...)`. Build the scene from `Scene3D` models, lights and that camera (`World.add_scene3d`, `World.add_light`), render its passes, compare them with the measurements (`kpy.solve.fit(...)`), refine, and let a model make the pixels with a `generate` step. A measurement is a target to fit, never the result.
- Give `track_camera` an `fov` when the lens is known: without it a camera moving past a flat scene cannot be told from one that turns, and is solved as a turn.
- `Scene3D` makes `box`, `beveled_box`, `plane`, `quad`, `sphere`, `cylinder`, `cone`, `torus`, `lathe`, `tube`, `strut`, `truss_span`, `mesh` and `skinned_mesh`, under a `group` if wanted, most with `pos`, `rot` (degrees) and `scale` (`tube`, `strut`, `truss_span` and `skinned_mesh` are placed by their own points), and all with `mat=Material(color, roughness, metallic, emissive, texture=tex_checker()/tex_wood()/..., unlit, alpha)`; `animate_node` keys a node, and `add_texture` and `set_node_extras` carry the rest. Sizes are each maker's own first arguments (`box((w, h, d))`, `plane(width, depth)`, `sphere(radius)`): print `help(Scene3D.plane)` in a script rather than guess one. `Project.save()` warns of what the engine would refuse in the document it wrote.
- Read before you compute: `kpy.read_project()` is the project's document as the engine reads it (sequences, tracks, clips in whole frames, parameters with keyframes), and `read_glb(path).meshes()` gives each mesh of a `.glb` as NumPy `positions` `(N, 3)` and `triangles` `(T, 3)` (with `normals`, `uvs`, `colors`). `Scene3D.mesh(positions, triangles)` takes the same arrays back, so a mesh can be read, changed with NumPy (`.copy()` an array first: what is read is a read-only view of the file) and written again.
- `World.save()` writes the world into `project.kerf` (its clips and the `.glb` files they name), which `observe(op=\"measure\", world=true)` reads.
- `Project.save()` writes a standalone `project.kerf` from scratch (for batch/headless creation when no daemon is active).",
    },
    Topic {
        name: "kernel",
        summary: "Kerf Kernel DSL syntax, builtins, 3D AOV samplers, audio uniforms, transitions, and Python `kpy.Kernel`/`Transition` authoring.",
        body: "\
# Kerf Kernel DSL (`kernel.fx@1` & `kernel.transition@1`)

Every video filter and transition runs through `kernel.fx@1` (7-operator basis: `op=map|blur|unsharp|bloom|bokeh|sdf_outline|surface`) and `kernel.transition@1`. Every `stdlib` id (`observe(op=\"catalog\", effects=\"...\")`) is a pure Kernel DSL expression compiled through the same E-Graph SSA pipeline to CPU bytecode VM, GPU WGSL/OpenCL compute shaders, and forward-mode AD.

## Language & return value
- Pure functional expression returning `vec4` or `vec3` (for `op=map` / `kernel.transition`: premultiplied linear RGBA; for `op=surface`: straight linear RGB albedo/emission — `.w` chains across `op=surface` stages and is discarded after the final stage).
- Bindings: `let name = expr;` statements followed by a final result expression.
- Types & constructors: `float(x)`, `vec2(...)`, `vec3(...)`, `vec4(...)`; swizzles `.x/.y/.z/.w` and `.r/.g/.b/.a` (1–4 lanes).
- Branching: `if (lhs < rhs) { then_expr } else { else_expr }` (`<`, `<=`, `>`, `>=`, IEEE-754 NaN-safe).
- Bounded loops: `for i in 0..8 (acc = init_expr) { next_acc_expr }` (`start..end` signed integer literals with `end > start`, max 64 iters/loop, 256 total; `i` is bound as a float).
- Limits: 16 KiB source, AST depth 64, 8192 IR nodes. Both `tx` (`check.findings` code `kernel.compile`) and `kerf check` / Python `proj.check()` compile-check every inline `code` immediately.

## Built-in variables & constants
- Coordinates: `uv` (`vec2` in `[0,1]`), plus `px` (`vec2` pixel coords) and `size` (`vec2` frame width, height) in 2D `op=map` / `kernel.transition` only.
- Time & transition: `t` or `time` (seconds), `u` (transition progress `0..1`).
- Pixels (`op=map`): `color` or `a` (`vec4` primary input, premultiplied linear), `b` (`vec4` incoming clip in `kernel.transition@1`).
- 3D surface manifold (`op=surface` on `gen=mesh@1`): `base_color`/`color` (`vec4`), `world_pos`/`pos` (`vec3` in frame heights), `normal` (`vec3`), `view_dir` (`vec3`), `roughness`, `metallic`, DEC mean `curvature` (`1/R` in `1/frame_height`), `uv` (`vec2`). Attaching `op=surface` to a non-mesh clip reports `check.findings` code `kernel.no_mesh`.
- Parameters: `p0`..`p7` (`float`, animatable via keyframes/expressions), `c0`, `c1` (`vec4` linear RGBA colors), `aux` (optional video track id whose rendered frame is bound to `sample(aux, uv)`, even when that track is `enabled=false` — use for track mattes like `matte.track_luma` / `matte.track_alpha` or displacement maps). In `kernel.transition@1` the `aux` track is a third picture beside `a` and `b`: a map or a matte of where and when `b` comes in (`transition.track_wipe` reveals `b` in the order of its brightness, dark first); a transition that names no `aux` reads `b` there.
- Audio reactive (reads real sequence audio envelopes): `audio` (`vec4(rms, bass, mid, high)` in `[0,1]`), `onset` (`float` in `[0,1]`).
- Constants: `pi`/`PI`, `tau`/`TAU`, `e`/`E`.

## Texture & 3D Camera AOV samplers (on `gen=camera@1`)
Only a camera's effects are given `depth`, `normal`, `velocity` and `ids`. On any other clip, footage included, and in every `kernel.transition`, they read an empty scene (depth `0`, as far as can be; a normal facing the camera; no motion; no ids), so the effect applies uniformly as if the whole frame were background (a depth fog washes the whole clip); `kerf check` warns and `tx` reports `check.findings` code `kernel.no_scene`.
- `sample(color|a|b|aux|depth|normal|velocity|ids, uv)` → `vec4` (bilinear except `ids`, which is exact nearest-neighbor).
- `depth(uv)` → `float` (`0` far .. `1` near, decoded & coverage-unpremultiplied).
- `normal(uv)` → `vec3` (decoded view-space normal in `[-1,1]`).
- `velocity(uv)` → `vec2` (screen-space UV motion per frame).
- `ids(uv)` → `vec4` (exact hard-edged clip ID color).

## Built-in functions
- Math: `abs`, `sqrt`, `sin`, `cos`, `tan`, `exp`, `ln`/`log`, `log10`, `floor`, `fract`, `sign`, `min`, `max`, `pow`, `mod`, `atan2`, `hypot`, `step`, `clamp`, `mix`/`lerp`, `smoothstep`.
- `pow(x, y)` holds its base at 0 and up, each lane of a vector alike: where `x < 0` it reads `x` as `0`, so `pow(x, 2.0)` is `0` there, not `x * x`. Square a signed value as `x * x`; for another power write `pow(abs(x), y)`, times `sign(x)` to keep its sign.
- Vector: `dot`, `length`, `distance`, `normalize`, `cross`, `reflect`.
- Color & noise: `luma(v3|v4)`, `rgb_to_hsv(v3)`, `hsv_to_rgb(v3)`, `lin_to_srgb(x)`, `srgb_to_lin(x)`, `hash21(vec2)` (`0..1` deterministic hash).

## Examples
```kerf
# Custom audio-reactive clip filter
fx c1 add kernel.fx@1 code=\"let pulse = 1.0 + p0 * audio.y; vec4(color.rgb * pulse, color.a)\" p0=0.35

# External track luma matte (V4 can have enabled=false so it is hidden from the main composite)
fx title1 add kernel.fx@1 stdlib=\"matte.track_luma\" aux=V4 p0=0.1 p1=0.9

# Custom 3D camera depth + rim highlight on gen=camera@1
fx cam add kernel.fx@1 code=\"let z = depth(uv); let n = normalize(normal(uv)); let rim = pow(clamp(1.0 - max(n.z, 0.0), 0.0, 1.0), 2.5); vec4(color.rgb + c0.rgb * (rim * z * p0), color.a)\" p0=0.8 c0=#66ccff

# Transition led by another track: b comes in where hidden track V4's picture is dark first, behind a glowing front (p0=softness, p2=edge_glow, c0=glow_color)
transition add from=c1 to=c2 fx=kernel.transition@1 dur=24f stdlib=\"transition.track_wipe\" aux=V4 p0=0.06 p2=3 c0=#ff7a1a

# Custom radial swirl transition mixing a, b, and u
transition add from=c1 to=c2 fx=kernel.transition@1 dur=18f code=\"let d = uv - vec2(0.5, 0.5); let ang = (1.0 - smoothstep(0.0, 0.7, length(d))) * sin(u * pi) * p0; let cs = cos(ang); let sn = sin(ang); let ruv = vec2(d.x * cs - d.y * sn, d.x * sn + d.y * cs) + vec2(0.5, 0.5); mix(sample(a, ruv), sample(b, ruv), smoothstep(0.0, 1.0, u))\" p0=2.2
```
- **Python workflow**: for complex math (3×3 color matrices, polynomial tone curves, FIR/Gaussian stencils, multi-clip parameterized VFX/transitions), compute in Python with `kpy.Kernel` / `kpy.Transition` (`observe(op=\"catalog\", help=\"python\")`) and execute at full speed on Rust/WGSL.",
    },
    Topic {
        name: "stability",
        summary: "Temporal stability (`flicker`: Watson TCSF, Lagrangian global/local shimmer, cuts) and L5 sensor matching (`matchSensor`).",
        body: "\
# `observe(op=\"measure\", flicker=true | {...})` & `solve(matchSensor={...})`

Two physics-grounded verification and L5 finishing tools:

## 1. Temporal stability (`flicker`)
Measures temporal instability over `from`–`to` (default full sequence, up to `maxFrames` 3..=480, default 120):
- Automatically excludes editorial cuts (`cuts`) so hard cuts never inflate flicker scores.
- Compensates rigid camera pans via residual-gated PGL(3) homographies (`compensateCamera: true`, zero blur on static shots).
- Decomposes perceptual lightness (CIE L*) curvature into exact orthogonal components (`total² == global² + local²`):
  - `tcsfRmsLstar`: continuous-time Watson (1986) TCSF-weighted perceptual flicker (sampling-rate invariant across 24/30/60 fps).
  - `robustGlobalLstar` / `globalRmsLstar`: coherent global exposure/lighting flicker (MAD-robust and L2).
  - `localShimmerLstar`: orthogonal local texture boiling/shimmer (catches zero-mean generative boiling that region means miss).
  - `excursions`: isolated single-frame pop/glitch frames (`> 3.5 σ_MAD`) inside continuous shots.
  - `regions`: horizontal thirds (`top`/`middle`/`bottom`) breakdown plus `unrenderRmsU8` raw baseline.
  - `verdict`: `stable`, `global_flicker`, `local_shimmer`, `mixed_instability`, or `isolated_glitches`.

## 2. L5 camera sensor & optical matching (`matchSensor`)
`solve(matchSensor={\"clip\": \"<id>\", \"at\"?, \"targetAt\"?, \"targetMedia\"?})`:
- Automatically selects non-clipped flat blocks (zero manual boxes) and coherent slanted edges on both source and target at native resolution.
- Measures high-frequency/midband luma & R−B chroma noise, Gaussian-ACF grain correlation length, heteroscedastic Poisson–Gaussian NLF (`readSigmaU8`, `shotGainU8`, `zoneSigmaU8`), and 10–90% edge PSF sigma + halo overshoot.
- Solves closed-form `kernel.fx@1` (`op=blur` Gaussian semigroup, `op=unsharp`, and `stdlib=\"grade.film_grain\"` strength/size/monochrome) and returns a ready-to-apply `script` (pair with `matchGrade` for complete L3–L5 CG-to-footage matching).",
    },
    Topic {
        name: "tx",
        summary: "`tx` transactions: modes, every op and its fields, attachments, and the envelope it answers with.",
        body: "\
# `tx({baseRevision, mode?, proposal?, ops?, attachments?, verify?})`

The one way to change the project. `baseRevision` (or `base_revision`) is the revision `observe` `state` said; a transaction on another is refused (`REVISION_CONFLICT`): read again and write it there.

## Modes
- `apply` (default): `ops` and `attachments` become one proposal, accepted at once where the person lets an agent's edits through (their mode is `accept-edits` or `auto`); where they do not, it waits, staged, and `detail.notAccepted` says why. The ops run in order, each on what the ones before it made; one refused (`ops[i]` names it), nothing is staged or written.
- `stage`: the same proposal, left for the person's review whatever they allow: for one they asked to see first, or one of several to choose between.
- `revise` / `extend` (`proposal`): its next version, `ops` written on the project (`revise`) or after what it does (`extend`, which keeps the files it writes, and adds the cast lines of both).
- `forward` (`proposal`): a stale proposal brought onto the project as it is now. It then waits for the person: an agent does not accept it.
- `accept` (`proposal`): where the person lets an agent's edits be accepted (else `PERMISSIONS`). One accepted transaction is one journal record and one undo, its files included. Refused (`PROPOSAL_STALE`) where a file it writes changed since it was staged.
- `undo` / `redo`: likewise, and only of this agent's own: `undo` its last accept while nothing came after, `redo` what its own undo just took back.
- `reject` (`proposal`).
- `revise`, `extend`, `forward`, `accept` and `reject` act only on this agent's own proposals; another's, the person's or another agent's, is the person's to decide (`PERMISSIONS`).

## Answer
`{proposal, status, revision, targets: {clips, tracks, times}, detail}`; `detail` has the `script` it is kept as, `diff`, `check`, `preview`, `files`, and `lowered` (the model operations, by op).

## Ops
Positions and amounts in timeline ops are frames from the sequence start (`at`) or the clip (`frames`); `*?` is optional.
- `script`: `script` (lines of the edit language, for what has no typed op, or `snap=`/`said=`/`captions`).
- `set-pose`: `clip`, `position?` `[x,y,z]` (x in frame widths, y/z in frame heights), `rotation?` `[rotate_x,rotate_y,rotation]` degrees, `scale?`, `keys?` `[{at, position?, rotation?, scale?, interp?}]` (sequence positions), `geodesic?`, `cubic?`.
- `set-camera`: `clip` (`gen=camera@1`), `position?`, `pan?`, `tilt?`, `roll?`, `fov?`, `focus?`, `aperture?`, `lookAt?`, `geodesic?`, `cubic?`, `framing?`, `headroom?`, `frameX?`, `avoid?`.
- `set-handles`: `clip` (`gen=mesh@1`), `handles` (`id:dx,dy,dz[,rx,ry,rz] …`).
- `set-soft-surface`: `clip`, `stretch?`, `bending?`, `pin?`, `mass?`, `windX?`, `windZ?`, `worldGravity?`, `linearDrag?`, `friction?` (DEC cloth).
- `upsert-light`: `clip`; to place a new one `track`, `at`, `dur`; `kind?`, `position?`, `color?`, `intensity?`, `shadow?`, `size?`, `shCoeffs?`, `image?`.
- `upsert-kernel`: `clip` (`index?` sets that effect, else adds `kernel.fx@1`) or `transition`; `params` (`op`, `stdlib`, `code`, `aux`, `p0`..`p7`, `c0`, `c1`, `mix`).
- `bind-field`: `clip`, `param`, `path` (a project file, or one this transaction attaches).
- `set-cast`: `lines` (`cast <name> \"…\"`, `style <name> \"…\"`), written to the cast file with the transaction.
- `media-add` / `media-replace`: `id`, `path`, `rate`, `dur`, `tc?`, `video?`, `alpha?`, `audio?`, `reel?`; `media-relink`: `id`, `path`; `media-remove`: `id`; `media-sync`: `id`, `with?` (`m1@1.5s`, empty for none).
- `step-add`: `media`, `step`, `index?`; `step-set`: `media`, `index`, `step`; `step-remove`: `media`, `index`.
- `world-set`: `sequence?`, `fields?` (the `world` line's: `fps=`, `seconds=`, `lights=a,b`, `objects=c,d`), `lines?` (those under it, as a document writes them: `camera t= x= y= z= pan= tilt= roll= fov=`, `light <id> kind= at= color= intensity= shadow=`, `object <id> …` with its `key`/`has`/`said` lines two spaces deeper); `world-remove`: `sequence?`. See `help: \"reference\"`.
- `set-role`: `clip`, `role` (`foreground`, `shell`: the environment as geometry, `plate`: a flat backdrop).
- Timeline: `trim` clip edge(`in`|`out`) frames ripple?; `roll` clip frames alone?; `slip` clip frames; `slide` clip frames; `move` clip frames? track?; `split` clip at tail?; `blade` at tracks? sequence?; `delete`/`ripple-delete`/`extract` clips; `lift` from to tracks? sequence?; `set` clip props? name? enabled? parent? retime? angle? caption?; `speed` clip speed? ramp?; `insert`/`overwrite` media?|generator? sourceIn? frames at tracks ids? sequence? mode?; `add-marker` at frames? id? name? color? note? sequence?; `set-marker` marker at? frames? name? note? color?; `remove-marker` id; `link`/`unlink`/`detach` clips; `attach` clips to.
- Effects, masks, transitions, buses: `fx-add` clip fx params? index?; `fx-set` clip index enabled? params?; `fx-remove` clip index; `fx-move` clip index to; `mask-add` clip name? outline mode? inverted? params? index?; `mask-set` clip name outline mode? inverted? params?; `mask-remove` clip name; `transition-add` id? from to fx frames align? params?; `transition-set` id frames? align? params?; `transition-remove` id; `bus-add` id name? to? sequence?; `bus-set` bus sequence? name? to? params?; `bus-remove` bus sequence?; `bus-fx-add` bus fx params? index? sequence?; `bus-fx-set` bus index enabled? params? sequence?; `bus-fx-remove` bus index sequence?.
- Tracks and sequences: `add-track` kind id? name? sequence?; `set-track` track sequence? name? bus? enabled? locked? muted? role? syncLocked?; `remove-track` track sequence?; `add-sequence` id? name width height rate sampleRate? color? start? metres?; `set-sequence` width? height? name? rate? sampleRate? color? start? metres? sequence? (`metres`: how many metres a frame height of the sequence's world is, what a render model's lengths are told in); `remove-sequence` sequence.
- A parameter in `props`/`params` is a value, or keys `[{at, value, interp?}]` (`at` in frames from the clip start).

## Attachments
`[{path, sha256 | from | base64}]`: a file written into the project folder when the transaction is accepted, and taken back by its undo. `path` is the cast file or one under `assets/`, `media/`, `guides/` or `.kerf/fields/` (no hidden file, no link out of the project, not a file a media names), at most 256 MiB. `sha256` is a blob of the content store (a `solve` result's `casArtifacts` `sha256`); `from` a file of the project (`casArtifacts` `from`, in `.kerf/cache/`). The person reviews each in the proposal's diff (`+file <path> new|overwrite <bytes> bytes sha256 <prefix>`, `-file <path> delete`).",
    },
];

/// List every available on-demand help topic (static topics + dynamic `reference`).
pub(crate) fn list_topics() -> Value {
    let mut topics: Vec<Value> = TOPICS
        .iter()
        .map(|topic| json!({"topic": topic.name, "summary": topic.summary}))
        .collect();
    topics.push(json!({
        "topic": "reference",
        "summary": "Complete `.kerf` language reference including every generator, audio effect, and unified `kernel.fx` / `kernel.transition` id.",
    }));
    json!({
        "topics": topics,
        "hint": "Call `observe` with `help: \"<topic>\"` (or read MCP resource `kerf://manual/<topic>`).",
    })
}

/// Return one on-demand manual body by exact topic name.
pub fn lookup(topic: &str, catalog: &Catalog) -> Option<(&'static str, String)> {
    let key = topic.trim();
    if key == "reference" {
        return Some(("Complete `.kerf` language reference", reference(catalog)));
    }
    TOPICS
        .iter()
        .find(|entry| entry.name == key)
        .map(|entry| (entry.summary, entry.body.to_owned()))
}

/// All valid topic names for helpful error messages.
pub(crate) fn topic_names() -> String {
    let mut names: Vec<&str> = TOPICS.iter().map(|entry| entry.name).collect();
    names.push("reference");
    names.join(", ")
}
