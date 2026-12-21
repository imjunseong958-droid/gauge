---
name: proxy-scene
description: Make a shot that follows a reference video in 3D/4D by measuring the reference, authoring a proxy scene fitted to the measurements (zero-model autoBlock, fit), making exact camera, timing, motion, or VFX edits there, and having a model make the pixels.
---

# A shot that follows a reference video

Use this when a shot needs 3D consistency that 2D compositing or direct I2V cannot hold: novel camera moves (orbit, crane, whip), per-subject or per-limb retiming, multi-actor paths, or 3D-interacting VFX. Color, cuts and 2D inserts stay in normal editing (`footage-parts`), small surface changes in I2V.

One loop: measure the reference, author a 3D scene, render its passes, compare them with the measurements, refine, and let a model make the pixels. A measurement is a target to fit, never the result.

## 1. Measure the reference (zero external ML models)

- Inspect it (`observe` `frame` with `media`, `sheet`, `facts`); the `media` index has its scene cuts.
- Camera: `solve` `trackCamera: {}` (GRIC `gen=camera@1` keys per shot; `backgroundOnly: true`). Give `fov` when the lens is known.
- Horizon: `solve` `proxy: {"horizon": true}` (`v`, `tiltDeg`, no roll, `suggestedGroundY`) reads the program frame: measure before the scene covers the footage.
- Subjects: a matte (white on black) from `autoBlock`'s `matteOut` or a segmentation step (`footage-parts`); motion layers from `kerf world segment`.

## 2. Author the scene

- `gen=mesh@1` seeds (`kind=box|grid|sphere|tube|line`), inline `geo` DAG (`kpy.Geo.to_json()`), or `.glb`/`.usda`/`.kvdb` `file`, with `gen=camera@1` and `gen=light@1`.
- **One-shot `autoBlock`**: `solve` `proxy: {"autoBlock": {"kind": "box"|"grid"|"sphere"|"tube"|"line", "clip": "<id>", "box": [x0,y0,x1,y1], "matteOut": "guides/matte.mp4", "trustOut": "guides/trust.mp4", "addRoom": true}}` (optional `inside`/`outside`) fits that seed as a `patch`; stage `casArtifacts` via `tx` `attachments`.
- By hand: `proxy: {"lift": {"clip": "<id>", "points": [...], "groundY": 0.55}}`.
- Models of your own: `Scene3D`/`Material` via `script`, in a `World` with lights and the tracked camera (`WorldCamera.from_track_camera`), staged with `stage_proposal()` (`help: "python"`).

## 3. Render passes and compare (layered gates)

Accept each layer before the next (whole-frame overlap hides local errors):

- **L0/L1 Camera & grounding**: check the camera solve and horizon, then run `observe` `measure` with `stands` and apply its grounding `script` (a `tx` `script` op) before refining pose.
- **No matte**: `solve` `proxy: {"compare": {"reference": "<video>", "weigh": ["<clip>"], "overlay": "cmp.png"}}`: `edgePx` (lower), `bitsPerPx`, `unconstrained` (pin: floor contact, known size). `fitScene` (`reference`, `numbers: [{"clip", "params": ["x","z"]}]`) sets them; apply its `patch`.
- **L2 Silhouette**: `solve` `proxy: {"matte": "<matte>"}` scores IoU/Chamfer; refit with `proxy.fit`/`fitTrack` + `matte`, or `solve` `fit: {"clip": "<id>", "box": [x0,y0,x1,y1], "from": "0f", "to": "24f", "keyframes": 5}` (7-DoF). A camera clip at rest (`z=0`) sees from world `z=-1.3737` (`RESTING_FOV=40°`) looking `+Z`; `z=0` is the frame plane.
- **Toric framing**: `gen=camera@1` supports `look_at=<clip> framing=ecu|closeup|mcu|medium|full|wide headroom=... frame_x=... avoid=bottom|<clip_id> geodesic=true`.
- Inspect G-buffer passes: `observe` `frame` (`pass: "clay"|"depth"|"relative"|"normals"|"motion"|"ids"`) and `shows` at start/mid/end frames (margins, occlusions). Before orbit/crane, check `solve` (`proxy: {"coverage": true, "focusDepth": <z>}`); if `minCovered < 0.75`, add back/side geometry for novel views.

## 4. Edit cleanly in 4D

- **Frame-0 camera moves**: `solve` (`direct: {"cameraPath": "orbit"|"crane"|"whip", "degrees": ..., "rise": ..., "focusDepth": ...}`) emits a `geodesic=true` `gen=camera@1` script locked to Frame 0.
- **Per-subject & per-part retiming**: key `seconds={...}`, `past_end=extrapolate|loop|hold|rest`, `parts="arms=1.6 legs=0.5 turn=0"`, and `morphs`/`morph_weight`.
- **Multi-actor avoidance**: `solve` (`direct: {"separate": ["a1", "a2", ...]}`) for CBF separation with Frame 0 locked.
- **Parametric 3D VFX**: parametrize by `START`, `DURATION`, `STRENGTH` via scene queries; camera/AOV post uses `kernel.fx@1` (`depth`/`normal`/`velocity`/`ids`) on `gen=camera@1`.

## 5. Generate the pixels and pass L5 stability QC

- Complementary appearance frames: `solve` (`proxy: {"refs": 4, "media": "<src>"}`) returns Frame-0-anchored `recipeArgs`.
- Multi-pass conditioning: prefer Posterior v2 `.kpb2` conditioning streams (`kerf posterior pack` / `kerf posterior stream` → standalone `GLINT` or `/v2/posterior` renderer) carrying physical light transport, canonical 3D rest coordinates, and paired references; legacy lossless `.kpb` bundles (`produce` `op: "export_kpb"` `bundle: {"out": "assets/passes.kpb", "includeBg": true, "cleanPlate": true}` — 16-bit depth + `"bg"` + clean-plate `"mask"` when `frames >= 3`) or `guide_trust=guides/trust.mp4` (`trust_mode="spectral_rms"`) remain available for v1 renderers. A model's other inputs are its `more` (`observe` `state` `include: ["models"]`).
- Fast lookdev preview (`auto`): `produce` `op: "preview"` `preview: {"prompt": "...", "still": true, "at": "0f", "bgPreserve": true}` (a short clip with `"still": false`; more flags in `help: "steps"`) runs before a full `produce` `make`.
- Wire steps:
  1. `step <shot> add render <proxy-seq> {clay.mp4} size=<W>x<H> rate=<R> pass=clay`, or with `{passes.kpb}` and no `pass=` to draw the lossless bundle in the making. A step is `render`, `generate`, or `join`: `produce`'s `bundle` is a tool argument, not a step.
  2. `step <shot> add generate model=<renderer> prompt="<appearance + edited action>" guide={clay.mp4} first=<src>@0f ref=<src>@<f1>f ... [guide_trust=guides/trust.mp4] [bg_preserve=true] [auto_lighting=true] seconds=<S> seed=<N>` (`guide={passes.kpb}` for step 1's bundle, `guide=assets/passes.kpb` for one `produce` wrote).
- **L5 finish & temporal stability gate**:
  - For CG/3D inserts over real footage, pair `solve(matchGrade=...)` (color/tone) with `solve(matchSensor=...)` (PSF blur + Poisson–Gaussian grain) so CG matches the camera sensor.
  - After accepting `produce` `make`, inspect the take (`media` + `sheet`, `follows`/`placed`, and `observe(op="measure", flicker=true)` over the shot range). If `verdict` flags flicker, shimmer or glitches, tighten `color_lock`/`guide_trust` or re-roll the seed before delivering.
