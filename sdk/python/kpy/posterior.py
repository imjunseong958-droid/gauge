"""Posterior v2 (`.kpb2`) Python interface for Industrial Kerf (`kpy.posterior`).

Wraps `kerf posterior contract|check|probe|pack|stream|inspect` through the pooled
`kerf worker` runner with structured `KerfError` codes and zero external dependencies.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from .project import _find_kerf_bin, _kerf_ran, _spoken_for


def _run_json(args: list[str], *, kerf_bin: str | Path | None = None) -> dict[str, Any]:
    exe = _spoken_for(kerf_bin) if kerf_bin is not None else _find_kerf_bin()
    res = _kerf_ran(exe, args)
    text = res.stdout.strip()
    return json.loads(text) if text else {}


def contract(*, kerf_bin: str | Path | None = None) -> dict[str, Any]:
    """Return the Posterior v2 wire contract schema (`kerf posterior contract`)."""
    return _run_json(["posterior", "contract"], kerf_bin=kerf_bin)


def check(*, provider: str | None = None, kerf_bin: str | Path | None = None) -> dict[str, Any]:
    """Check Posterior v2 provider readiness (`kerf posterior check`)."""
    cmd = ["posterior", "check"]
    if provider is not None:
        cmd.extend(["--provider", str(provider)])
    return _run_json(cmd, kerf_bin=kerf_bin)


def probe(
    *,
    provider: str | None = None,
    model: str | None = None,
    size: tuple[int, int] | str | None = None,
    frames: int | None = None,
    cut_at: int | None = None,
    kerf_bin: str | Path | None = None,
) -> dict[str, Any]:
    """Probe a live Posterior v2 render model server (`kerf posterior probe`)."""
    cmd = ["posterior", "probe"]
    if provider is not None:
        cmd.extend(["--provider", str(provider)])
    if model is not None:
        cmd.extend(["--model", str(model)])
    if size is not None:
        if isinstance(size, str):
            cmd.extend(["--size", size])
        else:
            cmd.extend(["--size", f"{int(size[0])}x{int(size[1])}"])
    if frames is not None:
        cmd.extend(["--frames", str(int(frames))])
    if cut_at is not None:
        cmd.extend(["--cut-at", str(int(cut_at))])
    return _run_json(cmd, kerf_bin=kerf_bin)


def pack(
    project: str | Path,
    out: str | Path,
    *,
    sequence: str | None = None,
    frames: str | None = None,
    scale: float | None = None,
    policy: str | None = None,
    holdout: str | bool | None = None,
    refs: Iterable[str] = (),
    footage: str | None = None,
    trust: str | None = None,
    metres_per_frame_height: float | None = None,
    cpu: bool = False,
    kerf_bin: str | Path | None = None,
) -> dict[str, Any]:
    """Pack a `.kerf` project's frames into a deterministic `.kpb2` Posterior v2 packet file."""
    out_p = Path(out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["posterior", "pack", str(project), "--out", str(out_p)]
    if sequence is not None:
        cmd.extend(["--seq", str(sequence)])
    if frames is not None:
        cmd.extend(["--frames", str(frames)])
    if scale is not None:
        cmd.extend(["--scale", f"{float(scale):g}"])
    if policy is not None:
        cmd.extend(["--policy", str(policy)])
    if holdout is True:
        cmd.append("--holdout")
    elif isinstance(holdout, str) and holdout.strip():
        cmd.append(f"--holdout={holdout.strip()}")
    for ref in refs:
        cmd.extend(["--ref", str(ref)])
    if footage is not None:
        cmd.extend(["--footage", str(footage)])
    if trust is not None:
        cmd.extend(["--trust", str(trust)])
    if metres_per_frame_height is not None:
        cmd.extend(["--metres-per-frame-height", f"{float(metres_per_frame_height):g}"])
    if cpu:
        cmd.append("--cpu")
    return _run_json(cmd, kerf_bin=kerf_bin)


def stream(
    project: str | Path,
    out: str | Path,
    *,
    sequence: str | None = None,
    frames: str | None = None,
    chunk: int | None = None,
    provider: str | None = None,
    model: str | None = None,
    scale: float | None = None,
    policy: str | None = None,
    refs: Iterable[str] = (),
    footage: str | None = None,
    trust: str | None = None,
    metres_per_frame_height: float | None = None,
    cpu: bool = False,
    kerf_bin: str | Path | None = None,
) -> dict[str, Any]:
    """Stream Posterior v2 packets from a `.kerf` project through a configured render model."""
    out_p = Path(out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["posterior", "stream", str(project), "--out", str(out_p)]
    if sequence is not None:
        cmd.extend(["--seq", str(sequence)])
    if frames is not None:
        cmd.extend(["--frames", str(frames)])
    if chunk is not None:
        cmd.extend(["--chunk", str(int(chunk))])
    if provider is not None:
        cmd.extend(["--provider", str(provider)])
    if model is not None:
        cmd.extend(["--model", str(model)])
    if scale is not None:
        cmd.extend(["--scale", f"{float(scale):g}"])
    if policy is not None:
        cmd.extend(["--policy", str(policy)])
    for ref in refs:
        cmd.extend(["--ref", str(ref)])
    if footage is not None:
        cmd.extend(["--footage", str(footage)])
    if trust is not None:
        cmd.extend(["--trust", str(trust)])
    if metres_per_frame_height is not None:
        cmd.extend(["--metres-per-frame-height", f"{float(metres_per_frame_height):g}"])
    if cpu:
        cmd.append("--cpu")
    return _run_json(cmd, kerf_bin=kerf_bin)


def inspect(
    file: str | Path,
    *,
    verify: bool = False,
    kerf_bin: str | Path | None = None,
) -> dict[str, Any]:
    """Inspect a `.kpb2` file (`kerf posterior inspect [--verify]`)."""
    cmd = ["posterior", "inspect", str(file)]
    if verify:
        cmd.append("--verify")
    return _run_json(cmd, kerf_bin=kerf_bin)


__all__ = [
    "check",
    "contract",
    "inspect",
    "pack",
    "probe",
    "stream",
]
