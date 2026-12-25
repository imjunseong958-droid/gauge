"""Zero-model Rust solver & vision measurement facade (`gpy.solve`).

Provides typed Python entry points for Gauge's built-in Rust solvers (camera tracking,
motion-layer segmentation, 4D world sheet, horizon estimation, grade & sensor matching,
proxy fitting/coverage, inverse physics / cinematography direction, multicam audio sync,
and 2D/planar/roto tracking) so Python scripts can compute with NumPy directly over engine
measurements without shelling out by hand.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable, Sequence

from .project import _call_project_worker, _find_gauge_bin, _gauge_ran, _spoken_for, look


def _run_json(args: list[str], *, gauge_bin: str | Path | None = None) -> dict[str, Any]:
    exe = _spoken_for(gauge_bin) if gauge_bin is not None else _find_gauge_bin()
    res = _gauge_ran(exe, args)
    text = res.stdout.strip()
    return json.loads(text) if text else {}


def _standalone_project_dir(target: str | Path) -> Path:
    p = Path(target)
    if p.is_dir():
        return p.resolve()
    if p.parent.is_dir():
        return p.parent.resolve()
    return Path.cwd()


# ----------------------------------------------------------------- Standalone video / world solvers (no gauged needed)


def track_camera(
    video: str | Path,
    *,
    split_cuts: bool = True,
    max_frames: int | None = None,
    fov: float | None = None,
    sample_at: Sequence[float] | str | None = None,
    frame_size: tuple[int, int] | str | None = None,
    gauge_bin: str | Path | None = None,
) -> dict[str, Any]:
    """Track moving-camera SO(3)/SE(3) poses from a standalone video file (`gauge world track`)."""
    video_p = Path(video)
    params: dict[str, Any] = {
        "op": "camera-track",
        "video": str(video_p.resolve()) if video_p.exists() else str(video),
        "splitCuts": bool(split_cuts),
    }
    if max_frames is not None:
        params["maxFrames"] = int(max_frames)
    if fov is not None:
        params["fov"] = float(fov)
    if sample_at is not None:
        params["sampleAt"] = sample_at if isinstance(sample_at, str) else [float(t) for t in sample_at]
    if frame_size is not None:
        params["frameSize"] = (
            frame_size if isinstance(frame_size, str) else f"{int(frame_size[0])}x{int(frame_size[1])}"
        )
    via_worker = _call_project_worker(
        _standalone_project_dir(video_p),
        "solve",
        params,
        gauge_bin=gauge_bin,
        match_dir=False,
    )
    if via_worker is not None:
        return via_worker

    cmd = ["world", "track", str(video)]
    if not split_cuts:
        cmd.append("--no-split-cuts")
    if max_frames is not None:
        cmd.extend(["--max-frames", str(int(max_frames))])
    if fov is not None:
        cmd.extend(["--fov", f"{float(fov):g}"])
    if sample_at is not None:
        if isinstance(sample_at, str):
            cmd.extend(["--sample-at", sample_at])
        else:
            cmd.extend(["--sample-at", ",".join(f"{float(t):g}" for t in sample_at)])
    if frame_size is not None:
        if isinstance(frame_size, str):
            cmd.extend(["--frame-size", frame_size])
        else:
            cmd.extend(["--frame-size", f"{int(frame_size[0])}x{int(frame_size[1])}"])
    return _run_json(cmd, gauge_bin=gauge_bin)


def segment_layers(
    video: str | Path,
    *,
    max_frames: int | None = None,
    max_layers: int | None = None,
    work_width: int | None = None,
    from_secs: float | None = None,
    to_secs: float | None = None,
    gauge_bin: str | Path | None = None,
) -> dict[str, Any]:
    """Segment a standalone video into motion layers (`gauge world segment`)."""
    video_p = Path(video)
    params: dict[str, Any] = {
        "op": "segment-layers",
        "video": str(video_p.resolve()) if video_p.exists() else str(video),
    }
    if max_frames is not None:
        params["maxFrames"] = int(max_frames)
    if max_layers is not None:
        params["maxLayers"] = int(max_layers)
    if work_width is not None:
        params["workWidth"] = int(work_width)
    if from_secs is not None:
        params["fromSecs"] = float(from_secs)
    if to_secs is not None:
        params["toSecs"] = float(to_secs)
    via_worker = _call_project_worker(
        _standalone_project_dir(video_p),
        "solve",
        params,
        gauge_bin=gauge_bin,
        match_dir=False,
    )
    if via_worker is not None:
        return via_worker

    cmd = ["world", "segment", str(video)]
    if max_frames is not None:
        cmd.extend(["--max-frames", str(int(max_frames))])
    if max_layers is not None:
        cmd.extend(["--max-layers", str(int(max_layers))])
    if work_width is not None:
        cmd.extend(["--work-width", str(int(work_width))])
    if from_secs is not None:
        cmd.extend(["--from", f"{float(from_secs):g}"])
    if to_secs is not None:
        cmd.extend(["--to", f"{float(to_secs):g}"])
    return _run_json(cmd, gauge_bin=gauge_bin)


def world_sheet(
    world_path: str | Path = ".",
    *,
    gauge_bin: str | Path | None = None,
) -> dict[str, Any]:
    """Compute the compact Sovereign 4D World Matrix Sheet (`gauge world sheet`)."""
    wp = Path(world_path)
    resolved = str(wp.resolve()) if wp.exists() else str(world_path)
    via_worker = _call_project_worker(
        _standalone_project_dir(wp),
        "solve",
        {"op": "world-sheet", "world": resolved},
        gauge_bin=gauge_bin,
        match_dir=False,
    )
    if via_worker is not None:
        return via_worker
    return _run_json(["world", "sheet", str(world_path)], gauge_bin=gauge_bin)


# ----------------------------------------------------------------- Project-scoped Rust solvers (via persistent gauge worker / gauge look)


def _project_look(
    payload: dict[str, Any],
    *,
    dir: str | Path | None = None,
    sequence: str | None = None,
    proposal: str | None = None,
    from_: str | None = None,
    to: str | None = None,
    at: str | Sequence[str] | None = None,
    media: str | None = None,
    width: int | None = None,
    gauged: str | Path | None = None,
    gauge_bin: str | Path | None = None,
) -> dict[str, Any]:
    q = dict(payload)
    if sequence is not None:
        q["sequence"] = sequence
    if proposal is not None:
        q["proposal"] = proposal
    if from_ is not None:
        q["from"] = from_
    if to is not None:
        q["to"] = to
    if at is not None:
        q["at"] = [at] if isinstance(at, str) else list(at)
    if media is not None:
        q["media"] = media
    if width is not None:
        q["width"] = int(width)
    project_dir = Path(dir) if dir is not None else Path(os.environ.get("GAUGE_PROJECT_DIR") or ".")
    via_worker = _call_project_worker(
        project_dir,
        "solve",
        {**q, "raw": True},
        gauged=gauged,
        gauge_bin=gauge_bin,
    )
    if via_worker is not None:
        return via_worker
    return look(q, dir=dir, gauged=gauged, gauge_bin=gauge_bin)


def horizon(
    *,
    dir: str | Path | None = None,
    at: str | None = None,
    sequence: str | None = None,
    proposal: str | None = None,
    gauged: str | Path | None = None,
    gauge_bin: str | Path | None = None,
) -> dict[str, Any]:
    """Estimate horizon row `v`, camera pitch `tiltDeg`, and `suggestedGroundY` from vanishing lines."""
    spec: dict[str, Any] = {"horizon": True}
    if at is not None:
        spec["at"] = at
    return _project_look(
        {"proxy": spec},
        dir=dir,
        sequence=sequence,
        proposal=proposal,
        gauged=gauged,
        gauge_bin=gauge_bin,
    )


def match_grade(
    clip: str,
    *,
    dir: str | Path | None = None,
    at: str | None = None,
    target_at: str | None = None,
    target_media: str | None = None,
    sequence: str | None = None,
    proposal: str | None = None,
    gauged: str | Path | None = None,
    gauge_bin: str | Path | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Solve L3–L4 linear color & tone match (`matchGrade`) for `clip` against reference footage."""
    spec: dict[str, Any] = {"clip": clip, **extra}
    if at is not None:
        spec["at"] = at
    if target_at is not None:
        spec["targetAt"] = target_at
    if target_media is not None:
        spec["targetMedia"] = target_media
    return _project_look(
        {"matchGrade": spec},
        dir=dir,
        sequence=sequence,
        proposal=proposal,
        gauged=gauged,
        gauge_bin=gauge_bin,
    )


def match_sensor(
    clip: str,
    *,
    dir: str | Path | None = None,
    at: str | None = None,
    target_at: str | None = None,
    target_media: str | None = None,
    sequence: str | None = None,
    proposal: str | None = None,
    gauged: str | Path | None = None,
    gauge_bin: str | Path | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Solve L5 optical PSF blur, unsharp halo, and Poisson-Gaussian film grain (`matchSensor`)."""
    spec: dict[str, Any] = {"clip": clip, **extra}
    if at is not None:
        spec["at"] = at
    if target_at is not None:
        spec["targetAt"] = target_at
    if target_media is not None:
        spec["targetMedia"] = target_media
    return _project_look(
        {"matchSensor": spec},
        dir=dir,
        sequence=sequence,
        proposal=proposal,
        gauged=gauged,
        gauge_bin=gauge_bin,
    )


def fit_scene(
    reference: str,
    numbers: Sequence[dict[str, Any]],
    *,
    dir: str | Path | None = None,
    at: str | Sequence[str] | None = None,
    frames: int | None = None,
    prior: float | None = None,
    photo_weight: float | None = None,
    evals: int | None = None,
    overlay: str | None = None,
    sequence: str | None = None,
    proposal: str | None = None,
    gauged: str | Path | None = None,
    gauge_bin: str | Path | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Optimize authored 3D scene clip parameters against a reference video (`proxy.fitScene`)."""
    fit_spec: dict[str, Any] = {
        "reference": reference,
        "numbers": [dict(n) for n in numbers],
        **extra,
    }
    if at is not None:
        fit_spec["at"] = [at] if isinstance(at, str) else [str(t) for t in at]
    if frames is not None:
        fit_spec["frames"] = int(frames)
    if prior is not None:
        fit_spec["prior"] = float(prior)
    if photo_weight is not None:
        fit_spec["photoWeight"] = float(photo_weight)
    if evals is not None:
        fit_spec["evals"] = int(evals)
    if overlay is not None:
        fit_spec["overlay"] = overlay
    return _project_look(
        {"proxy": {"fitScene": fit_spec}},
        dir=dir,
        sequence=sequence,
        proposal=proposal,
        gauged=gauged,
        gauge_bin=gauge_bin,
    )


def fit(
    clip: str,
    *,
    dir: str | Path | None = None,
    matte: str | None = None,
    box: Sequence[float] | None = None,
    inside: Sequence[Sequence[float]] | None = None,
    outside: Sequence[Sequence[float]] | None = None,
    at: str | None = None,
    from_: str | None = None,
    to: str | None = None,
    keyframes: int | None = None,
    allow_tilt_roll: bool | None = None,
    iterations: int | None = None,
    cage: bool | None = None,
    sequence: str | None = None,
    proposal: str | None = None,
    gauged: str | Path | None = None,
    gauge_bin: str | Path | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Run Reynolds-Transport 7-DoF rigid or 4D Euler-Lagrange trajectory adjoint fit."""
    spec: dict[str, Any] = {"clip": clip, **extra}
    if matte is not None:
        spec["matte"] = matte
    if box is not None:
        spec["box"] = [float(v) for v in box]
    if inside is not None:
        spec["inside"] = [[float(x), float(y)] for x, y in inside]
    if outside is not None:
        spec["outside"] = [[float(x), float(y)] for x, y in outside]
    if at is not None:
        spec["at"] = at
    if from_ is not None:
        spec["from"] = from_
    if to is not None:
        spec["to"] = to
    if keyframes is not None:
        spec["keyframes"] = int(keyframes)
    if allow_tilt_roll is not None:
        spec["allowTiltRoll"] = bool(allow_tilt_roll)
    if iterations is not None:
        spec["iterations"] = int(iterations)
    if cage is not None:
        spec["cage"] = bool(cage)
    return _project_look(
        {"fit": spec},
        dir=dir,
        sequence=sequence,
        proposal=proposal,
        gauged=gauged,
        gauge_bin=gauge_bin,
    )


def direct(
    spec: dict[str, Any] | None = None,
    *,
    dir: str | Path | None = None,
    sequence: str | None = None,
    proposal: str | None = None,
    gauged: str | Path | None = None,
    gauge_bin: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run inverse XPBD launch physics, STL director, SE(3) follow/orbit/crane camera, CBF avoidance, or cloth reading."""
    merged = {**(spec or {}), **{k: v for k, v in kwargs.items() if v is not None}}
    return _project_look(
        {"direct": merged},
        dir=dir,
        sequence=sequence,
        proposal=proposal,
        gauged=gauged,
        gauge_bin=gauge_bin,
    )


def direct_stl(
    clip: str,
    constraints: Sequence[dict[str, Any]],
    *,
    initial_velocity: Sequence[float] | None = None,
    target_margin: float | None = None,
    lock_axes: Sequence[str] | None = None,
    freeze_window: Sequence[str] | None = None,
    stage: bool = False,
    dir: str | Path | None = None,
    sequence: str | None = None,
    proposal: str | None = None,
    gauged: str | Path | None = None,
    gauge_bin: str | Path | None = None,
) -> dict[str, Any]:
    """Synthesize initial velocity for `clip` satisfying Signal Temporal Logic (STL) constraints."""
    stl: dict[str, Any] = {
        "clip": clip,
        "constraints": [dict(c) for c in constraints],
    }
    if initial_velocity is not None:
        stl["initialVelocity"] = [float(v) for v in initial_velocity]
    if target_margin is not None:
        stl["targetMargin"] = float(target_margin)
    if lock_axes:
        stl["lockAxes"] = [str(a) for a in lock_axes]
    if freeze_window is not None:
        stl["freezeWindow"] = [str(x) for x in freeze_window]
    payload: dict[str, Any] = {"stl": stl}
    if stage:
        payload["stage"] = True
    return direct(
        payload,
        dir=dir,
        sequence=sequence,
        proposal=proposal,
        gauged=gauged,
        gauge_bin=gauge_bin,
    )


def proxy_coverage(
    *,
    dir: str | Path | None = None,
    at: str | None = None,
    focus_depth: float | None = None,
    sequence: str | None = None,
    proposal: str | None = None,
    gauged: str | Path | None = None,
    gauge_bin: str | Path | None = None,
) -> dict[str, Any]:
    """Measure 3D set novel-view coverage from orbit ±45°, +90°, and crane views."""
    spec: dict[str, Any] = {"coverage": True}
    if at is not None:
        spec["at"] = at
    if focus_depth is not None:
        spec["focusDepth"] = float(focus_depth)
    return _project_look(
        {"proxy": spec},
        dir=dir,
        sequence=sequence,
        proposal=proposal,
        gauged=gauged,
        gauge_bin=gauge_bin,
    )


def proxy_auto_block(
    kind: str,
    *,
    dir: str | Path | None = None,
    box: Sequence[float] | None = None,
    inside: Sequence[Sequence[float]] | None = None,
    outside: Sequence[Sequence[float]] | None = None,
    from_: str | None = None,
    to: str | None = None,
    ground_y: float | None = None,
    smooth: float | None = None,
    knots: int | None = None,
    refine: bool | None = None,
    add_room: bool | None = None,
    matte_out: str | None = None,
    trust_out: str | None = None,
    sequence: str | None = None,
    proposal: str | None = None,
    gauged: str | Path | None = None,
    gauge_bin: str | Path | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Place and fit an atomic 3D seed (`box|grid|sphere|tube|line`) to a reference shot in one call."""
    ab: dict[str, Any] = {"kind": kind, **extra}
    if box is not None:
        ab["box"] = [float(v) for v in box]
    if inside is not None:
        ab["inside"] = [[float(x), float(y)] for x, y in inside]
    if outside is not None:
        ab["outside"] = [[float(x), float(y)] for x, y in outside]
    if from_ is not None:
        ab["from"] = from_
    if to is not None:
        ab["to"] = to
    if ground_y is not None:
        ab["groundY"] = float(ground_y)
    if smooth is not None:
        ab["smooth"] = float(smooth)
    if knots is not None:
        ab["knots"] = int(knots)
    if refine is not None:
        ab["refine"] = bool(refine)
    if add_room is not None:
        ab["addRoom"] = bool(add_room)
    if matte_out is not None:
        ab["matteOut"] = matte_out
    if trust_out is not None:
        ab["trustOut"] = trust_out
    return _project_look(
        {"proxy": {"autoBlock": ab}},
        dir=dir,
        sequence=sequence,
        proposal=proposal,
        gauged=gauged,
        gauge_bin=gauge_bin,
    )


def sync(
    media_ids: Iterable[str],
    *,
    dir: str | Path | None = None,
    gauged: str | Path | None = None,
    gauge_bin: str | Path | None = None,
) -> dict[str, Any]:
    """Align multicam recordings by audio (`sync`) with drift/jump detection."""
    return _project_look(
        {"sync": [str(m) for m in media_ids]},
        dir=dir,
        gauged=gauged,
        gauge_bin=gauge_bin,
    )


def track_point(
    x: float,
    y: float,
    *,
    clip: str | None = None,
    dir: str | Path | None = None,
    from_: str | None = None,
    to: str | None = None,
    sequence: str | None = None,
    proposal: str | None = None,
    gauged: str | Path | None = None,
    gauge_bin: str | Path | None = None,
) -> dict[str, Any]:
    """Track a 2D textured corner across frames and optionally emit keyframes for `clip`."""
    spec: dict[str, Any] = {"x": float(x), "y": float(y)}
    if clip is not None:
        spec["clip"] = clip
    return _project_look(
        {"track": spec},
        dir=dir,
        from_=from_,
        to=to,
        sequence=sequence,
        proposal=proposal,
        gauged=gauged,
        gauge_bin=gauge_bin,
    )


def track_planar(
    corners: Sequence[Sequence[float]],
    *,
    clip: str | None = None,
    dir: str | Path | None = None,
    from_: str | None = None,
    to: str | None = None,
    sequence: str | None = None,
    proposal: str | None = None,
    gauged: str | Path | None = None,
    gauge_bin: str | Path | None = None,
) -> dict[str, Any]:
    """Track a 4-corner planar surface and optionally return a 3D surface placement script."""
    spec: dict[str, Any] = {"corners": [[float(x), float(y)] for x, y in corners]}
    if clip is not None:
        spec["clip"] = clip
    return _project_look(
        {"track": spec},
        dir=dir,
        from_=from_,
        to=to,
        sequence=sequence,
        proposal=proposal,
        gauged=gauged,
        gauge_bin=gauge_bin,
    )


def track_roto(
    *,
    inside: Sequence[Sequence[float]] | None = None,
    outside: Sequence[Sequence[float]] | None = None,
    box: Sequence[float] | None = None,
    clip: str | None = None,
    dir: str | Path | None = None,
    from_: str | None = None,
    to: str | None = None,
    sequence: str | None = None,
    proposal: str | None = None,
    gauged: str | Path | None = None,
    gauge_bin: str | Path | None = None,
) -> dict[str, Any]:
    """Track a deforming object silhouette into animated mask outlines."""
    spec: dict[str, Any] = {}
    if inside is not None:
        spec["inside"] = [[float(x), float(y)] for x, y in inside]
    if outside is not None:
        spec["outside"] = [[float(x), float(y)] for x, y in outside]
    if box is not None:
        spec["box"] = [float(v) for v in box]
    if clip is not None:
        spec["clip"] = clip
    return _project_look(
        {"track": spec},
        dir=dir,
        from_=from_,
        to=to,
        sequence=sequence,
        proposal=proposal,
        gauged=gauged,
        gauge_bin=gauge_bin,
    )


def interactions(
    *,
    dir: str | Path | None = None,
    sequence: str | None = None,
    proposal: str | None = None,
    gauged: str | Path | None = None,
    gauge_bin: str | Path | None = None,
) -> dict[str, Any]:
    """Compute the full-shot kinetic spatiotemporal interaction report (`interactions=true`)."""
    return _project_look(
        {"interactions": True},
        dir=dir,
        sequence=sequence,
        proposal=proposal,
        gauged=gauged,
        gauge_bin=gauge_bin,
    )


def real2sim(
    spec: dict[str, Any],
    *,
    gauge_bin: str | Path | None = None,
) -> dict[str, Any]:
    """Run ZeroModel Real2Sim Bayesian inversion (`source` or `conductivity`) in Rust `gauge-sim`
    via `gauge scene` (`op: "real2sim"`)."""
    import tempfile

    from .glb import _run_scene_json

    req = {"op": "real2sim", **dict(spec)}
    with tempfile.TemporaryDirectory(prefix="gauge_real2sim_") as tmp_s:
        spec_path = Path(tmp_s) / "real2sim.json"
        spec_path.write_text(json.dumps(req, allow_nan=False), encoding="utf-8")
        return _run_scene_json(spec_path, "real2sim", gauge_bin=gauge_bin)


__all__ = [
    "direct",
    "direct_stl",
    "fit",
    "fit_scene",
    "horizon",
    "interactions",
    "match_grade",
    "match_sensor",
    "proxy_auto_block",
    "proxy_coverage",
    "real2sim",
    "segment_layers",
    "sync",
    "track_camera",
    "track_planar",
    "track_point",
    "track_roto",
    "world_sheet",
]
