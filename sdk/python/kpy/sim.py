"""Houdini-style DOP (Dynamics Operator) simulation SDK (`kpy.sim`).

Bridges procedural `kpy.Geo` SOP/VDB/Voronoi graphs directly into Kerf's native Rust physics
solvers (`kerf scene` op `"sim"`):
- `simulate_fracture`: Rigid-body Voronoi fracture with breakable XPBD glue constraint networks,
  localized shockwave impulses, and animated OpenUSD (`xformOp:transform.timeSamples`) export.
- `simulate_ipc`: Intersection-free Incremental Potential Contact (IPC) $C^2$ log-barrier + CCD
  deformable cloth/soft-body solver over DEC surfaces.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from .glb import Vec3, _run_scene_json, _vec3

if TYPE_CHECKING:
    from .geo import Geo


@dataclass(frozen=True)
class ShardImpulse:
    """Localized shockwave/projectile impulse applied at `frame` during an RBD fracture sim."""

    point: Vec3
    radius: float
    impulse: Vec3
    frame: int = 0

    def to_spec(self) -> dict[str, Any]:
        return {
            "frame": int(self.frame),
            "point": _vec3(self.point),
            "radius": float(self.radius),
            "impulse": _vec3(self.impulse),
        }


@dataclass(frozen=True)
class IpcPlane:
    """Infinite rigid half-space obstacle keeping deformable vertices on `(x - point) · normal > 0`."""

    point: Vec3
    normal: Vec3 = (0.0, 1.0, 0.0)

    def to_spec(self) -> dict[str, Any]:
        return {
            "kind": "plane",
            "point": _vec3(self.point),
            "normal": _vec3(self.normal),
        }


@dataclass(frozen=True)
class IpcSphere:
    """Rigid spherical obstacle keeping deformable vertices strictly outside `||x - center|| > radius`."""

    center: Vec3
    radius: float

    def to_spec(self) -> dict[str, Any]:
        return {
            "kind": "sphere",
            "center": _vec3(self.center),
            "radius": float(self.radius),
        }


@dataclass(frozen=True)
class BreakEvent:
    """Recorded glue bond fracture event (useful for audio impact cues and debris emission)."""

    time_sec: float
    piece_a: int
    piece_b: int
    anchor: tuple[float, float, float]
    impulse: float


@dataclass(frozen=True)
class SimReport:
    """Diagnostic and output summary returned by `simulate_fracture` or `simulate_ipc`."""

    solver: str
    frames: int
    fps: float
    piece_count: int
    initial_bonds: int
    intact_bonds: int
    broken_bonds: int
    break_events: tuple[BreakEvent, ...]
    min_obstacle_clearance: float | None
    min_y: float
    max_speed: float
    final_positions: tuple[tuple[float, float, float], ...]
    usd_out: Path | None
    usd_bytes: int

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> SimReport:
        usd_raw = data.get("usd_out")
        events = tuple(
            BreakEvent(
                time_sec=float(e["time_sec"]),
                piece_a=int(e["piece_a"]),
                piece_b=int(e["piece_b"]),
                anchor=(float(e["anchor"][0]), float(e["anchor"][1]), float(e["anchor"][2])),
                impulse=float(e["impulse"]),
            )
            for e in data.get("break_events", ())
        )
        positions = tuple(
            (float(p[0]), float(p[1]), float(p[2])) for p in data.get("final_positions", ())
        )
        clearance = data.get("min_obstacle_clearance")
        return cls(
            solver=str(data.get("solver", "")),
            frames=int(data.get("frames", 0)),
            fps=float(data.get("fps", 24.0)),
            piece_count=int(data.get("piece_count", 0)),
            initial_bonds=int(data.get("initial_bonds", 0)),
            intact_bonds=int(data.get("intact_bonds", 0)),
            broken_bonds=int(data.get("broken_bonds", 0)),
            break_events=events,
            min_obstacle_clearance=float(clearance) if clearance is not None else None,
            min_y=float(data.get("min_y", 0.0)),
            max_speed=float(data.get("max_speed", 0.0)),
            final_positions=positions,
            usd_out=Path(usd_raw) if usd_raw else None,
            usd_bytes=int(data.get("usd_bytes", 0)),
        )


def build_fracture_request(
    geo: Geo,
    *,
    frames: int = 24,
    fps: float = 24.0,
    substeps: int = 4,
    density: float = 2400.0,
    gravity: Vec3 = (0.0, -9.81, 0.0),
    ground_y: float | None = -1.5,
    restitution: float = 0.25,
    friction: float = 0.5,
    glue_strength: float = 1200.0,
    pinned_pieces: Sequence[int] = (),
    impulses: Sequence[ShardImpulse] = (),
    usd_out: str | Path | None = None,
    name: str = "fracture_sim",
) -> dict[str, Any]:
    """Compile a declarative RBD fracture DOP spec dict without executing the engine."""
    req: dict[str, Any] = {
        "op": "sim",
        "solver": "rbd_fracture",
        "name": str(name),
        "graph": geo.to_graph_spec(),
        "frames": int(frames),
        "fps": float(fps),
        "substeps": int(substeps),
        "density": float(density),
        "gravity": _vec3(gravity),
        "restitution": float(restitution),
        "friction": float(friction),
        "glue_strength": float(glue_strength),
        "pinned_pieces": [int(i) for i in pinned_pieces],
        "impulses": [imp.to_spec() for imp in impulses],
    }
    if ground_y is not None:
        req["ground_y"] = float(ground_y)
    if usd_out is not None:
        u_path = Path(usd_out).resolve()
        u_path.parent.mkdir(parents=True, exist_ok=True)
        req["usd_out"] = str(u_path)
    return req


def simulate_fracture(
    geo: Geo,
    *,
    frames: int = 24,
    fps: float = 24.0,
    substeps: int = 4,
    density: float = 2400.0,
    gravity: Vec3 = (0.0, -9.81, 0.0),
    ground_y: float | None = -1.5,
    restitution: float = 0.25,
    friction: float = 0.5,
    glue_strength: float = 1200.0,
    pinned_pieces: Sequence[int] = (),
    impulses: Sequence[ShardImpulse] = (),
    usd_out: str | Path | None = None,
    name: str = "fracture_sim",
) -> SimReport:
    """Run Houdini-style RBD Voronoi fracture + glue network in Rust and optionally bake animated `.usda`."""
    req = build_fracture_request(
        geo,
        frames=frames,
        fps=fps,
        substeps=substeps,
        density=density,
        gravity=gravity,
        ground_y=ground_y,
        restitution=restitution,
        friction=friction,
        glue_strength=glue_strength,
        pinned_pieces=pinned_pieces,
        impulses=impulses,
        usd_out=usd_out,
        name=name,
    )
    with tempfile.TemporaryDirectory(prefix="kerf_sim_") as tmp_s:
        spec_path = Path(tmp_s) / "sim.json"
        spec_path.write_text(json.dumps(req, allow_nan=False), encoding="utf-8")
        return SimReport.from_json(_run_scene_json(spec_path, "sim"))


def build_ipc_request(
    geo: Geo,
    *,
    frames: int = 24,
    fps: float = 24.0,
    substeps: int = 2,
    gravity: Vec3 = (0.0, -9.81, 0.0),
    stretch_stiffness: float = 12.0,
    bending_stiffness: float = 0.25,
    linear_damping: float = 0.25,
    d_hat: float = 0.04,
    kappa: float = 500.0,
    enable_self_collision: bool = True,
    pinned_vertices: Sequence[int] = (),
    obstacles: Sequence[IpcPlane | IpcSphere] = (),
    usd_out: str | Path | None = None,
    name: str = "ipc_cloth",
) -> dict[str, Any]:
    """Compile a declarative IPC deformable cloth DOP spec dict without executing the engine."""
    req: dict[str, Any] = {
        "op": "sim",
        "solver": "ipc_cloth",
        "name": str(name),
        "graph": geo.to_graph_spec(),
        "frames": int(frames),
        "fps": float(fps),
        "substeps": int(substeps),
        "gravity": _vec3(gravity),
        "stretch_stiffness": float(stretch_stiffness),
        "bending_stiffness": float(bending_stiffness),
        "linear_damping": float(linear_damping),
        "d_hat": float(d_hat),
        "kappa": float(kappa),
        "enable_self_collision": bool(enable_self_collision),
        "pinned_vertices": [int(i) for i in pinned_vertices],
        "obstacles": [o.to_spec() for o in obstacles],
    }
    if usd_out is not None:
        u_path = Path(usd_out).resolve()
        u_path.parent.mkdir(parents=True, exist_ok=True)
        req["usd_out"] = str(u_path)
    return req


def simulate_ipc(
    geo: Geo,
    *,
    frames: int = 24,
    fps: float = 24.0,
    substeps: int = 2,
    gravity: Vec3 = (0.0, -9.81, 0.0),
    stretch_stiffness: float = 12.0,
    bending_stiffness: float = 0.25,
    linear_damping: float = 0.25,
    d_hat: float = 0.04,
    kappa: float = 500.0,
    enable_self_collision: bool = True,
    pinned_vertices: Sequence[int] = (),
    obstacles: Sequence[IpcPlane | IpcSphere] = (),
    usd_out: str | Path | None = None,
    name: str = "ipc_cloth",
) -> SimReport:
    """Run penetration-free IPC deformable cloth simulation in Rust and optionally bake `.usda`."""
    req = build_ipc_request(
        geo,
        frames=frames,
        fps=fps,
        substeps=substeps,
        gravity=gravity,
        stretch_stiffness=stretch_stiffness,
        bending_stiffness=bending_stiffness,
        linear_damping=linear_damping,
        d_hat=d_hat,
        kappa=kappa,
        enable_self_collision=enable_self_collision,
        pinned_vertices=pinned_vertices,
        obstacles=obstacles,
        usd_out=usd_out,
        name=name,
    )
    with tempfile.TemporaryDirectory(prefix="kerf_sim_") as tmp_s:
        spec_path = Path(tmp_s) / "sim.json"
        spec_path.write_text(json.dumps(req, allow_nan=False), encoding="utf-8")
        return SimReport.from_json(_run_scene_json(spec_path, "sim"))
