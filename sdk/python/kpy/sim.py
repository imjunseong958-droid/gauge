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
    exr_out: Path | None = None
    exr_bytes: int | None = None
    active_volume_blocks: int | None = None
    volume_stats: dict[str, Any] | None = None
    gpu_accelerated: bool = False
    momentum_residual: float | None = None
    energy_balance_residual: float | None = None
    dissipated_energy: float | None = None

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> SimReport:
        usd_raw = data.get("usd_out")
        exr_raw = data.get("exr_out")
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
        exr_bytes = data.get("exr_bytes")
        active_blocks = data.get("active_volume_blocks")
        mom_res = data.get("momentum_residual")
        en_res = data.get("energy_balance_residual")
        diss_en = data.get("dissipated_energy")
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
            exr_out=Path(exr_raw) if exr_raw else None,
            exr_bytes=int(exr_bytes) if exr_bytes is not None else None,
            active_volume_blocks=int(active_blocks) if active_blocks is not None else None,
            volume_stats=data.get("volume_stats"),
            gpu_accelerated=bool(data.get("gpu_accelerated", False)),
            momentum_residual=float(mom_res) if mom_res is not None else None,
            energy_balance_residual=float(en_res) if en_res is not None else None,
            dissipated_energy=float(diss_en) if diss_en is not None else None,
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
    use_gpu_vbd: bool = False,
    vbd_iterations: int = 12,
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
        "use_gpu_vbd": bool(use_gpu_vbd),
        "vbd_iterations": int(vbd_iterations),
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
    use_gpu_vbd: bool = False,
    vbd_iterations: int = 12,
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
        use_gpu_vbd=use_gpu_vbd,
        vbd_iterations=vbd_iterations,
        pinned_vertices=pinned_vertices,
        obstacles=obstacles,
        usd_out=usd_out,
        name=name,
    )
    with tempfile.TemporaryDirectory(prefix="kerf_sim_") as tmp_s:
        spec_path = Path(tmp_s) / "sim.json"
        spec_path.write_text(json.dumps(req, allow_nan=False), encoding="utf-8")
        return SimReport.from_json(_run_scene_json(spec_path, "sim"))


@dataclass(frozen=True)
class FluidEmitter:
    """Spherical smoke/fire/velocity emitter for Eulerian Pyro fluid simulation."""

    center: Vec3
    radius: float
    density_rate: float = 4.0
    temperature: float = 1800.0
    fuel_rate: float = 1.0
    velocity: Vec3 = (0.0, 0.5, 0.0)

    def to_spec(self) -> dict[str, Any]:
        return {
            "center": _vec3(self.center),
            "radius": float(self.radius),
            "density_rate": float(self.density_rate),
            "temperature": float(self.temperature),
            "fuel_rate": float(self.fuel_rate),
            "velocity": _vec3(self.velocity),
        }


@dataclass(frozen=True)
class VolumeRender:
    """Pinhole camera and optical scattering settings for volumetric ACEScg EXR rendering."""

    width: int = 320
    height: int = 320
    camera_pos: Vec3 = (0.0, 1.2, 3.2)
    camera_target: Vec3 = (0.0, 0.9, 0.0)
    camera_up: Vec3 = (0.0, 1.0, 0.0)
    fov_deg: float = 45.0
    light_dir: Vec3 = (0.6, 0.8, 0.45)
    light_color_acescg: Vec3 = (4.5, 4.3, 4.0)
    ambient_color_acescg: Vec3 = (0.18, 0.22, 0.28)
    smoke_albedo: Vec3 = (0.72, 0.74, 0.78)
    extinction: float = 3.5
    phase_g: float = 0.35
    emission_scale: float = 1.8
    emission_threshold_kelvin: float = 850.0
    step_ratio: float = 0.6
    shadow_steps: int = 16

    def to_spec(self) -> dict[str, Any]:
        return {
            "width": int(self.width),
            "height": int(self.height),
            "camera_pos": _vec3(self.camera_pos),
            "camera_target": _vec3(self.camera_target),
            "camera_up": _vec3(self.camera_up),
            "fov_deg": float(self.fov_deg),
            "light_dir": _vec3(self.light_dir),
            "light_color_acescg": _vec3(self.light_color_acescg),
            "ambient_color_acescg": _vec3(self.ambient_color_acescg),
            "smoke_albedo": _vec3(self.smoke_albedo),
            "extinction": float(self.extinction),
            "phase_g": float(self.phase_g),
            "emission_scale": float(self.emission_scale),
            "emission_threshold_kelvin": float(self.emission_threshold_kelvin),
            "step_ratio": float(self.step_ratio),
            "shadow_steps": int(self.shadow_steps),
        }


def build_fluid_request(
    *,
    emitters: Sequence[FluidEmitter],
    dims: tuple[int, int, int] = (24, 32, 24),
    voxel_size: float = 0.08,
    origin: Vec3 = (-0.96, 0.0, -0.96),
    frames: int = 24,
    fps: float = 24.0,
    substeps: int = 2,
    buoyancy_beta: float = 0.012,
    vorticity_confinement: float = 1.5,
    density_dissipation: float = 0.15,
    temperature_cooling: float = 0.8,
    open_top: bool = True,
    exr_out: str | Path | None = None,
    render: VolumeRender | None = None,
    usd_out: str | Path | None = None,
    field_wrangle: str | None = None,
    field_params: Sequence[float] | None = None,
    name: str = "pyro_sim",
) -> dict[str, Any]:
    """Compile a declarative Eulerian Pyro/Smoke fluid DOP spec dict without executing the engine."""
    req: dict[str, Any] = {
        "op": "sim",
        "solver": "smoke_fluid",
        "name": str(name),
        "dims": [int(dims[0]), int(dims[1]), int(dims[2])],
        "voxel_size": float(voxel_size),
        "origin": _vec3(origin),
        "frames": int(frames),
        "fps": float(fps),
        "substeps": int(substeps),
        "buoyancy_beta": float(buoyancy_beta),
        "vorticity_confinement": float(vorticity_confinement),
        "density_dissipation": float(density_dissipation),
        "temperature_cooling": float(temperature_cooling),
        "open_top": bool(open_top),
        "emitters": [e.to_spec() for e in emitters],
    }
    if exr_out is not None:
        e_path = Path(exr_out).resolve()
        e_path.parent.mkdir(parents=True, exist_ok=True)
        req["exr_out"] = str(e_path)
    if render is not None:
        req["render"] = render.to_spec()
    if usd_out is not None:
        u_path = Path(usd_out).resolve()
        u_path.parent.mkdir(parents=True, exist_ok=True)
        req["usd_out"] = str(u_path)
    if field_wrangle is not None:
        req["field_wrangle"] = str(field_wrangle)
    if field_params is not None:
        padded = [float(v) for v in field_params][:8]
        padded.extend([0.0] * (8 - len(padded)))
        req["field_params"] = padded
    return req


def simulate_fluid(
    *,
    emitters: Sequence[FluidEmitter],
    dims: tuple[int, int, int] = (24, 32, 24),
    voxel_size: float = 0.08,
    origin: Vec3 = (-0.96, 0.0, -0.96),
    frames: int = 24,
    fps: float = 24.0,
    substeps: int = 2,
    buoyancy_beta: float = 0.012,
    vorticity_confinement: float = 1.5,
    density_dissipation: float = 0.15,
    temperature_cooling: float = 0.8,
    open_top: bool = True,
    exr_out: str | Path | None = None,
    render: VolumeRender | None = None,
    usd_out: str | Path | None = None,
    field_wrangle: str | None = None,
    field_params: Sequence[float] | None = None,
    name: str = "pyro_sim",
) -> SimReport:
    """Run Eulerian Pyro/Smoke fluid simulation in Rust with optional volumetric ACEScg EXR & USD export."""
    req = build_fluid_request(
        emitters=emitters,
        dims=dims,
        voxel_size=voxel_size,
        origin=origin,
        frames=frames,
        fps=fps,
        substeps=substeps,
        buoyancy_beta=buoyancy_beta,
        vorticity_confinement=vorticity_confinement,
        density_dissipation=density_dissipation,
        temperature_cooling=temperature_cooling,
        open_top=open_top,
        exr_out=exr_out,
        render=render,
        usd_out=usd_out,
        field_wrangle=field_wrangle,
        field_params=field_params,
        name=name,
    )
    with tempfile.TemporaryDirectory(prefix="kerf_sim_") as tmp_s:
        spec_path = Path(tmp_s) / "sim.json"
        spec_path.write_text(json.dumps(req, allow_nan=False), encoding="utf-8")
        return SimReport.from_json(_run_scene_json(spec_path, "sim"))


@dataclass(frozen=True)
class LandmarkTarget:
    """Per-vertex target landmark constraint for differentiable inverse asset design."""

    vertex: int
    target: Vec3
    weight: float = 1.0

    def to_spec(self) -> dict[str, Any]:
        return {
            "vertex": int(self.vertex),
            "target": _vec3(self.target),
            "weight": float(self.weight),
        }


@dataclass(frozen=True)
class InversePhysics:
    """Optional inner elastic equilibrium stage coupled via Implicit Function Theorem Adjoint."""

    gravity: Vec3 = (0.0, -9.81, 0.0)
    anchor_stiffness: float = 50.0
    edge_stiffness: float = 15.0
    stretch_stiffness: float = 0.0
    bending_stiffness: float = 0.0

    def to_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = {
            "gravity": _vec3(self.gravity),
            "anchor_stiffness": float(self.anchor_stiffness),
            "edge_stiffness": float(self.edge_stiffness),
        }
        if self.stretch_stiffness > 0.0:
            spec["stretch_stiffness"] = float(self.stretch_stiffness)
        if self.bending_stiffness > 0.0:
            spec["bending_stiffness"] = float(self.bending_stiffness)
        return spec


@dataclass(frozen=True)
class InverseDesignReport:
    """Result of Bi-Level Differentiable 4D Inverse Design (`optimize_wrangle_design`)."""

    name: str
    point_count: int
    optimized_param_indices: tuple[int, ...]
    optimized_params: tuple[float, ...]
    initial_loss: float
    final_loss: float
    grad_norm: float
    iterations: int
    converged: bool
    used_implicit_adjoint: bool
    final_centroid: tuple[float, float, float]
    final_rms_extent: tuple[float, float, float]
    usd_out: Path | None
    usd_bytes: int

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> InverseDesignReport:
        usd_raw = data.get("usd_out")
        c = data.get("final_centroid", [0.0, 0.0, 0.0])
        r = data.get("final_rms_extent", [0.0, 0.0, 0.0])
        return cls(
            name=str(data.get("name", "")),
            point_count=int(data.get("point_count", 0)),
            optimized_param_indices=tuple(int(i) for i in data.get("optimized_param_indices", ())),
            optimized_params=tuple(float(v) for v in data.get("optimized_params", ())),
            initial_loss=float(data.get("initial_loss", 0.0)),
            final_loss=float(data.get("final_loss", 0.0)),
            grad_norm=float(data.get("grad_norm", 0.0)),
            iterations=int(data.get("iterations", 0)),
            converged=bool(data.get("converged", False)),
            used_implicit_adjoint=bool(data.get("used_implicit_adjoint", False)),
            final_centroid=(float(c[0]), float(c[1]), float(c[2])),
            final_rms_extent=(float(r[0]), float(r[1]), float(r[2])),
            usd_out=Path(usd_raw) if usd_raw else None,
            usd_bytes=int(data.get("usd_bytes", 0)),
        )


def build_inverse_design_request(
    geo: Geo,
    wrangle: str,
    *,
    init_params: Sequence[float] = (0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0),
    optimize_params: Sequence[int] = (0, 1, 2),
    target_centroid: Vec3 | None = None,
    target_rms_extent: Vec3 | None = None,
    landmarks: Sequence[LandmarkTarget] = (),
    physics: InversePhysics | None = None,
    regularization: float = 0.0,
    max_iters: int = 40,
    grad_tol: float = 1e-6,
    usd_out: str | Path | None = None,
    name: str = "inverse_design",
) -> dict[str, Any]:
    """Compile a declarative Bi-Level Differentiable 4D Inverse Design spec dict."""
    padded = [0.0] * 8
    for i, val in enumerate(init_params):
        if i < 8:
            padded[i] = float(val)
    req: dict[str, Any] = {
        "op": "inverse_design",
        "name": str(name),
        "graph": geo.to_graph_spec(),
        "wrangle": str(wrangle),
        "init_params": padded,
        "optimize_params": [int(i) for i in optimize_params],
        "landmarks": [lm.to_spec() for lm in landmarks],
        "regularization": float(regularization),
        "max_iters": int(max_iters),
        "grad_tol": float(grad_tol),
    }
    if target_centroid is not None:
        req["target_centroid"] = _vec3(target_centroid)
    if target_rms_extent is not None:
        req["target_rms_extent"] = _vec3(target_rms_extent)
    if physics is not None:
        req["physics"] = physics.to_spec()
    if usd_out is not None:
        u_path = Path(usd_out).resolve()
        u_path.parent.mkdir(parents=True, exist_ok=True)
        req["usd_out"] = str(u_path)
    return req


def optimize_wrangle_design(
    geo: Geo,
    wrangle: str,
    *,
    init_params: Sequence[float] = (0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0),
    optimize_params: Sequence[int] = (0, 1, 2),
    target_centroid: Vec3 | None = None,
    target_rms_extent: Vec3 | None = None,
    landmarks: Sequence[LandmarkTarget] = (),
    physics: InversePhysics | None = None,
    regularization: float = 0.0,
    max_iters: int = 40,
    grad_tol: float = 1e-6,
    usd_out: str | Path | None = None,
    name: str = "inverse_design",
) -> InverseDesignReport:
    """Optimize procedural Wrangle parameters via Forward-Mode Dual AD + IFT Adjoint + L-BFGS."""
    req = build_inverse_design_request(
        geo,
        wrangle,
        init_params=init_params,
        optimize_params=optimize_params,
        target_centroid=target_centroid,
        target_rms_extent=target_rms_extent,
        landmarks=landmarks,
        physics=physics,
        regularization=regularization,
        max_iters=max_iters,
        grad_tol=grad_tol,
        usd_out=usd_out,
        name=name,
    )
    with tempfile.TemporaryDirectory(prefix="kerf_inv_") as tmp_s:
        spec_path = Path(tmp_s) / "inverse_design.json"
        spec_path.write_text(json.dumps(req, allow_nan=False), encoding="utf-8")
        return InverseDesignReport.from_json(_run_scene_json(spec_path, "inverse_design"))


@dataclass(frozen=True)
class MpmLiquid:
    """Weakly-compressible Newtonian liquid material for `simulate_mpm` (Tait EOS + viscosity)."""

    bulk_modulus: float = 400.0
    gamma: float = 3.0
    viscosity: float = 0.04

    def to_spec(self) -> dict[str, Any]:
        return {
            "kind": "liquid",
            "bulk_modulus": float(self.bulk_modulus),
            "gamma": float(self.gamma),
            "viscosity": float(self.viscosity),
        }


@dataclass(frozen=True)
class MpmNeoHookean:
    """Finite-strain Neo-Hookean hyperelastic elastomer/jelly material for `simulate_mpm`."""

    youngs_modulus: float = 5000.0
    poisson_ratio: float = 0.25

    def to_spec(self) -> dict[str, Any]:
        return {
            "kind": "neo_hookean",
            "youngs_modulus": float(self.youngs_modulus),
            "poisson_ratio": float(self.poisson_ratio),
        }


@dataclass(frozen=True)
class MpmSnow:
    """Elasto-plastic snow / granular solid material for `simulate_mpm` (SVD yield + hardening)."""

    youngs_modulus: float = 5000.0
    poisson_ratio: float = 0.2
    critical_compression: float = 0.025
    critical_stretch: float = 0.0075
    hardening: float = 10.0

    def to_spec(self) -> dict[str, Any]:
        return {
            "kind": "snow",
            "youngs_modulus": float(self.youngs_modulus),
            "poisson_ratio": float(self.poisson_ratio),
            "critical_compression": float(self.critical_compression),
            "critical_stretch": float(self.critical_stretch),
            "hardening": float(self.hardening),
        }


def build_mpm_request(
    geo: Geo,
    *,
    material: MpmLiquid | MpmNeoHookean | MpmSnow | None = None,
    dims: tuple[int, int, int] = (24, 24, 24),
    voxel_size: float = 0.1,
    origin: Vec3 = (-1.2, 0.0, -1.2),
    particle_spacing: float = 0.065,
    density: float = 1000.0,
    initial_velocity: Vec3 = (0.0, 0.0, 0.0),
    frames: int = 24,
    fps: float = 24.0,
    gravity: Vec3 = (0.0, -9.81, 0.0),
    boundary_friction: float = 0.25,
    surface_voxel_size: float | None = None,
    particle_radius: float | None = None,
    usd_out: str | Path | None = None,
    kvdb_out: str | Path | None = None,
    field_wrangle: str | None = None,
    field_params: Sequence[float] | None = None,
    name: str = "mpm_sim",
) -> dict[str, Any]:
    """Compile a declarative unified MLS-MPM / APIC continuum DOP request dict."""
    mat = material if material is not None else MpmLiquid()
    req: dict[str, Any] = {
        "op": "sim",
        "solver": "mpm",
        "name": str(name),
        "graph": geo.to_graph_spec(),
        "material": mat.to_spec(),
        "dims": [int(dims[0]), int(dims[1]), int(dims[2])],
        "voxel_size": float(voxel_size),
        "origin": _vec3(origin),
        "particle_spacing": float(particle_spacing),
        "density": float(density),
        "initial_velocity": _vec3(initial_velocity),
        "frames": int(frames),
        "fps": float(fps),
        "gravity": _vec3(gravity),
        "boundary_friction": float(boundary_friction),
    }
    if surface_voxel_size is not None:
        req["surface_voxel_size"] = float(surface_voxel_size)
    if particle_radius is not None:
        req["particle_radius"] = float(particle_radius)
    if usd_out is not None:
        u_path = Path(usd_out).resolve()
        u_path.parent.mkdir(parents=True, exist_ok=True)
        req["usd_out"] = str(u_path)
    if kvdb_out is not None:
        k_path = Path(kvdb_out).resolve()
        k_path.parent.mkdir(parents=True, exist_ok=True)
        req["kvdb_out"] = str(k_path)
    if field_wrangle is not None:
        req["field_wrangle"] = str(field_wrangle)
    if field_params is not None:
        padded = [float(v) for v in field_params][:8]
        padded.extend([0.0] * (8 - len(padded)))
        req["field_params"] = padded
    return req


def simulate_mpm(
    geo: Geo,
    *,
    material: MpmLiquid | MpmNeoHookean | MpmSnow | None = None,
    dims: tuple[int, int, int] = (24, 24, 24),
    voxel_size: float = 0.1,
    origin: Vec3 = (-1.2, 0.0, -1.2),
    particle_spacing: float = 0.065,
    density: float = 1000.0,
    initial_velocity: Vec3 = (0.0, 0.0, 0.0),
    frames: int = 24,
    fps: float = 24.0,
    gravity: Vec3 = (0.0, -9.81, 0.0),
    boundary_friction: float = 0.25,
    surface_voxel_size: float | None = None,
    particle_radius: float | None = None,
    usd_out: str | Path | None = None,
    kvdb_out: str | Path | None = None,
    field_wrangle: str | None = None,
    field_params: Sequence[float] | None = None,
    name: str = "mpm_sim",
) -> SimReport:
    """Run unified MLS-MPM / APIC continuum physics (liquid / Neo-Hookean / snow) in Rust."""
    req = build_mpm_request(
        geo,
        material=material,
        dims=dims,
        voxel_size=voxel_size,
        origin=origin,
        particle_spacing=particle_spacing,
        density=density,
        initial_velocity=initial_velocity,
        frames=frames,
        fps=fps,
        gravity=gravity,
        boundary_friction=boundary_friction,
        surface_voxel_size=surface_voxel_size,
        particle_radius=particle_radius,
        usd_out=usd_out,
        kvdb_out=kvdb_out,
        field_wrangle=field_wrangle,
        field_params=field_params,
        name=name,
    )
    with tempfile.TemporaryDirectory(prefix="kerf_mpm_") as tmp_s:
        spec_path = Path(tmp_s) / "mpm.json"
        spec_path.write_text(json.dumps(req, allow_nan=False), encoding="utf-8")
        return SimReport.from_json(_run_scene_json(spec_path, "sim"))


def build_articulation_request(
    *,
    skeleton: dict[str, Any] | None = None,
    urdf_xml: str | None = None,
    geo: Geo | None = None,
    initial_q: Sequence[float] = (),
    target_q: Sequence[float] = (),
    kp: float = 120.0,
    kd: float = 18.0,
    max_effort: float = 200.0,
    frames: int = 24,
    fps: float = 24.0,
    substeps: int = 8,
    gravity: Vec3 = (0.0, -9.81, 0.0),
    ground_y: float | None = None,
    usd_out: str | Path | None = None,
    name: str = "articulation_sim",
) -> dict[str, Any]:
    """Compile a Featherstone ABA articulation / Active Ragdoll DOP request."""
    if skeleton is None and urdf_xml is None:
        raise ValueError("build_articulation_request requires either `skeleton` or `urdf_xml`")
    req: dict[str, Any] = {
        "op": "sim",
        "solver": "articulation",
        "name": str(name),
        "initial_q": [float(v) for v in initial_q],
        "target_q": [float(v) for v in target_q],
        "kp": float(kp),
        "kd": float(kd),
        "max_effort": float(max_effort),
        "frames": int(frames),
        "fps": float(fps),
        "substeps": int(substeps),
        "gravity": _vec3(gravity),
    }
    if skeleton is not None:
        req["skeleton"] = skeleton
    if urdf_xml is not None:
        req["urdf_xml"] = str(urdf_xml)
    if geo is not None:
        req["graph"] = geo.to_graph_spec()
    if ground_y is not None:
        req["ground_y"] = float(ground_y)
    if usd_out is not None:
        u_path = Path(usd_out).resolve()
        u_path.parent.mkdir(parents=True, exist_ok=True)
        req["usd_out"] = str(u_path)
    return req


def simulate_articulation(
    *,
    skeleton: dict[str, Any] | None = None,
    urdf_xml: str | None = None,
    geo: Geo | None = None,
    initial_q: Sequence[float] = (),
    target_q: Sequence[float] = (),
    kp: float = 120.0,
    kd: float = 18.0,
    max_effort: float = 200.0,
    frames: int = 24,
    fps: float = 24.0,
    substeps: int = 8,
    gravity: Vec3 = (0.0, -9.81, 0.0),
    ground_y: float | None = None,
    usd_out: str | Path | None = None,
    name: str = "articulation_sim",
) -> SimReport:
    """Run unified Featherstone ABA articulation / Active Ragdoll physics with `UsdSkel` export."""
    req = build_articulation_request(
        skeleton=skeleton,
        urdf_xml=urdf_xml,
        geo=geo,
        initial_q=initial_q,
        target_q=target_q,
        kp=kp,
        kd=kd,
        max_effort=max_effort,
        frames=frames,
        fps=fps,
        substeps=substeps,
        gravity=gravity,
        ground_y=ground_y,
        usd_out=usd_out,
        name=name,
    )
    with tempfile.TemporaryDirectory(prefix="kerf_art_") as tmp_s:
        spec_path = Path(tmp_s) / "articulation.json"
        spec_path.write_text(json.dumps(req, allow_nan=False), encoding="utf-8")
        return SimReport.from_json(_run_scene_json(spec_path, "sim"))


def build_rod_request(
    *,
    points: Sequence[Vec3] = (),
    start: Vec3 = (0.0, 1.0, 0.0),
    end: Vec3 = (1.0, 1.0, 0.0),
    segments: int = 12,
    radius: float = 0.015,
    density: float = 0.4,
    stretch_compliance: float = 1e-6,
    bend_compliance: float = 2e-3,
    twist_compliance: float = 4e-3,
    pinned_nodes: Sequence[int] = (0,),
    pinned_orientations: Sequence[int] = (),
    frames: int = 24,
    fps: float = 24.0,
    substeps: int = 8,
    gravity: Vec3 = (0.0, -9.81, 0.0),
    ground_y: float | None = None,
    usd_out: str | Path | None = None,
    name: str = "rod_sim",
) -> dict[str, Any]:
    """Compile a 1D Cosserat Elastic Rod DOP request."""
    req: dict[str, Any] = {
        "op": "sim",
        "solver": "cosserat_rod",
        "name": str(name),
        "points": [_vec3(p) for p in points],
        "start": _vec3(start),
        "end": _vec3(end),
        "segments": int(segments),
        "radius": float(radius),
        "density": float(density),
        "stretch_compliance": float(stretch_compliance),
        "bend_compliance": float(bend_compliance),
        "twist_compliance": float(twist_compliance),
        "pinned_nodes": [int(i) for i in pinned_nodes],
        "pinned_orientations": [int(i) for i in pinned_orientations],
        "frames": int(frames),
        "fps": float(fps),
        "substeps": int(substeps),
        "gravity": _vec3(gravity),
    }
    if ground_y is not None:
        req["ground_y"] = float(ground_y)
    if usd_out is not None:
        u_path = Path(usd_out).resolve()
        u_path.parent.mkdir(parents=True, exist_ok=True)
        req["usd_out"] = str(u_path)
    return req


def simulate_rod(
    *,
    points: Sequence[Vec3] = (),
    start: Vec3 = (0.0, 1.0, 0.0),
    end: Vec3 = (1.0, 1.0, 0.0),
    segments: int = 12,
    radius: float = 0.015,
    density: float = 0.4,
    stretch_compliance: float = 1e-6,
    bend_compliance: float = 2e-3,
    twist_compliance: float = 4e-3,
    pinned_nodes: Sequence[int] = (0,),
    pinned_orientations: Sequence[int] = (),
    frames: int = 24,
    fps: float = 24.0,
    substeps: int = 8,
    gravity: Vec3 = (0.0, -9.81, 0.0),
    ground_y: float | None = None,
    usd_out: str | Path | None = None,
    name: str = "rod_sim",
) -> SimReport:
    """Run 1D Cosserat Elastic Rod simulation in Rust with `UsdGeomBasisCurves` export."""
    req = build_rod_request(
        points=points,
        start=start,
        end=end,
        segments=segments,
        radius=radius,
        density=density,
        stretch_compliance=stretch_compliance,
        bend_compliance=bend_compliance,
        twist_compliance=twist_compliance,
        pinned_nodes=pinned_nodes,
        pinned_orientations=pinned_orientations,
        frames=frames,
        fps=fps,
        substeps=substeps,
        gravity=gravity,
        ground_y=ground_y,
        usd_out=usd_out,
        name=name,
    )
    with tempfile.TemporaryDirectory(prefix="kerf_rod_") as tmp_s:
        spec_path = Path(tmp_s) / "rod.json"
        spec_path.write_text(json.dumps(req, allow_nan=False), encoding="utf-8")
        return SimReport.from_json(_run_scene_json(spec_path, "sim"))


@dataclass(frozen=True)
class CoupledSolid:
    """Rigid or kinematic solid boundary participating in two-way coupled multiphysics."""

    shape: dict[str, Any]
    position: Vec3 = (0.0, 0.0, 0.0)
    linear_velocity: Vec3 = (0.0, 0.0, 0.0)
    angular_velocity: Vec3 = (0.0, 0.0, 0.0)
    mass: float = 1.0
    kinematic: bool = False
    friction: float = 0.5
    name: str = ""

    @classmethod
    def sphere(
        cls,
        radius: float,
        *,
        position: Vec3 = (0.0, 0.0, 0.0),
        mass: float = 1.0,
        kinematic: bool = False,
        name: str = "",
    ) -> CoupledSolid:
        return cls(
            shape={"kind": "sphere", "radius": float(radius)},
            position=position,
            mass=mass,
            kinematic=kinematic,
            name=name,
        )

    @classmethod
    def box(
        cls,
        half_extents: Vec3,
        *,
        position: Vec3 = (0.0, 0.0, 0.0),
        mass: float = 1.0,
        kinematic: bool = False,
        name: str = "",
    ) -> CoupledSolid:
        return cls(
            shape={"kind": "box", "half_extents": _vec3(half_extents)},
            position=position,
            mass=mass,
            kinematic=kinematic,
            name=name,
        )

    @classmethod
    def capsule(
        cls,
        radius: float,
        length: float,
        *,
        position: Vec3 = (0.0, 0.0, 0.0),
        mass: float = 1.0,
        kinematic: bool = False,
        name: str = "",
    ) -> CoupledSolid:
        return cls(
            shape={"kind": "capsule", "radius": float(radius), "length": float(length)},
            position=position,
            mass=mass,
            kinematic=kinematic,
            name=name,
        )

    @classmethod
    def cup(
        cls,
        *,
        outer_radius: float = 0.16,
        inner_radius: float = 0.12,
        height: float = 0.28,
        bottom_thickness: float = 0.04,
        position: Vec3 = (0.0, 0.0, 0.0),
        linear_velocity: Vec3 = (0.0, 0.0, 0.0),
        angular_velocity: Vec3 = (0.0, 0.0, 0.0),
        name: str = "cup",
    ) -> CoupledSolid:
        return cls(
            shape={
                "kind": "cup",
                "outer_radius": float(outer_radius),
                "inner_radius": float(inner_radius),
                "height": float(height),
                "bottom_thickness": float(bottom_thickness),
            },
            position=position,
            linear_velocity=linear_velocity,
            angular_velocity=angular_velocity,
            mass=0.0,
            kinematic=True,
            name=name,
        )

    def to_spec(self) -> dict[str, Any]:
        return {
            "name": str(self.name),
            "shape": dict(self.shape),
            "position": _vec3(self.position),
            "linear_velocity": _vec3(self.linear_velocity),
            "angular_velocity": _vec3(self.angular_velocity),
            "mass": float(self.mass),
            "kinematic": bool(self.kinematic),
            "friction": float(self.friction),
        }


def build_coupled_request(
    *,
    solids: Sequence[CoupledSolid] = (),
    urdf_xml: str | None = None,
    mpm_geo: Geo | None = None,
    mpm_material: MpmLiquid | MpmNeoHookean | MpmSnow | None = None,
    mpm_dims: tuple[int, int, int] = (20, 20, 20),
    mpm_voxel_size: float = 0.05,
    mpm_origin: Vec3 = (-0.5, 0.0, -0.5),
    mpm_particle_spacing: float = 0.035,
    mpm_density: float = 1000.0,
    fluid_emitters: Sequence[FluidEmitter] = (),
    fluid_dims: tuple[int, int, int] = (20, 20, 20),
    fluid_voxel_size: float = 0.08,
    fluid_origin: Vec3 = (-0.8, 0.0, -0.8),
    fluid_buoyancy_beta: float = 0.012,
    rods: Sequence[dict[str, Any]] = (),
    frames: int = 24,
    fps: float = 24.0,
    substeps: int = 4,
    gravity: Vec3 = (0.0, -9.81, 0.0),
    ground_y: float | None = 0.0,
    usd_out: str | Path | None = None,
    name: str = "coupled_sim",
) -> dict[str, Any]:
    """Compile a declarative two-way coupled multiphysics (`solver: "coupled"`) request."""
    req: dict[str, Any] = {
        "op": "sim",
        "solver": "coupled",
        "name": str(name),
        "solids": [s.to_spec() for s in solids],
        "rods": [dict(r) for r in rods],
        "frames": int(frames),
        "fps": float(fps),
        "substeps": int(substeps),
        "gravity": _vec3(gravity),
    }
    if urdf_xml is not None:
        req["urdf_xml"] = str(urdf_xml)
    if mpm_geo is not None:
        req["mpm"] = {
            "graph": mpm_geo.to_graph_spec(),
            "material": (mpm_material or MpmLiquid()).to_spec(),
            "dims": [int(mpm_dims[0]), int(mpm_dims[1]), int(mpm_dims[2])],
            "voxel_size": float(mpm_voxel_size),
            "origin": _vec3(mpm_origin),
            "particle_spacing": float(mpm_particle_spacing),
            "density": float(mpm_density),
        }
    if fluid_emitters:
        req["fluid"] = {
            "dims": [int(fluid_dims[0]), int(fluid_dims[1]), int(fluid_dims[2])],
            "voxel_size": float(fluid_voxel_size),
            "origin": _vec3(fluid_origin),
            "buoyancy_beta": float(fluid_buoyancy_beta),
            "emitters": [e.to_spec() for e in fluid_emitters],
        }
    if ground_y is not None:
        req["ground_y"] = float(ground_y)
    if usd_out is not None:
        u_path = Path(usd_out).resolve()
        u_path.parent.mkdir(parents=True, exist_ok=True)
        req["usd_out"] = str(u_path)
    return req


def simulate_coupled(
    *,
    solids: Sequence[CoupledSolid] = (),
    urdf_xml: str | None = None,
    mpm_geo: Geo | None = None,
    mpm_material: MpmLiquid | MpmNeoHookean | MpmSnow | None = None,
    mpm_dims: tuple[int, int, int] = (20, 20, 20),
    mpm_voxel_size: float = 0.05,
    mpm_origin: Vec3 = (-0.5, 0.0, -0.5),
    mpm_particle_spacing: float = 0.035,
    mpm_density: float = 1000.0,
    fluid_emitters: Sequence[FluidEmitter] = (),
    fluid_dims: tuple[int, int, int] = (20, 20, 20),
    fluid_voxel_size: float = 0.08,
    fluid_origin: Vec3 = (-0.8, 0.0, -0.8),
    fluid_buoyancy_beta: float = 0.012,
    rods: Sequence[dict[str, Any]] = (),
    frames: int = 24,
    fps: float = 24.0,
    substeps: int = 4,
    gravity: Vec3 = (0.0, -9.81, 0.0),
    ground_y: float | None = 0.0,
    usd_out: str | Path | None = None,
    name: str = "coupled_sim",
) -> SimReport:
    """Run unified two-way coupled multiphysics (solids/URDF ↔ MPM/fluid/rods) in Rust."""
    req = build_coupled_request(
        solids=solids,
        urdf_xml=urdf_xml,
        mpm_geo=mpm_geo,
        mpm_material=mpm_material,
        mpm_dims=mpm_dims,
        mpm_voxel_size=mpm_voxel_size,
        mpm_origin=mpm_origin,
        mpm_particle_spacing=mpm_particle_spacing,
        mpm_density=mpm_density,
        fluid_emitters=fluid_emitters,
        fluid_dims=fluid_dims,
        fluid_voxel_size=fluid_voxel_size,
        fluid_origin=fluid_origin,
        fluid_buoyancy_beta=fluid_buoyancy_beta,
        rods=rods,
        frames=frames,
        fps=fps,
        substeps=substeps,
        gravity=gravity,
        ground_y=ground_y,
        usd_out=usd_out,
        name=name,
    )
    with tempfile.TemporaryDirectory(prefix="kerf_coupled_") as tmp_s:
        spec_path = Path(tmp_s) / "coupled.json"
        spec_path.write_text(json.dumps(req, allow_nan=False), encoding="utf-8")
        return SimReport.from_json(_run_scene_json(spec_path, "sim"))


@dataclass(frozen=True)
class PhsBody:
    """Translational rigid body participating in an energy-preserving Port-Hamiltonian world."""

    position: Vec3
    velocity: Vec3 = (0.0, 0.0, 0.0)
    mass: float = 1.0
    damping: float = 0.0
    name: str = ""

    def to_spec(self) -> dict[str, Any]:
        return {
            "name": str(self.name),
            "position": _vec3(self.position),
            "velocity": _vec3(self.velocity),
            "mass": float(self.mass),
            "damping": float(self.damping),
        }


@dataclass(frozen=True)
class PhsPort:
    """Power-conserving skew-symmetric Dirac coupling port between rigid bodies and/or surface vertices."""

    a_kind: str
    a_index: int
    b_kind: str
    b_index: int
    stiffness: float = 200.0
    damping: float = 0.0
    rest_offset: Vec3 | None = None

    @classmethod
    def body_to_surface(
        cls,
        body_index: int,
        vertex_index: int,
        *,
        stiffness: float = 200.0,
        damping: float = 0.0,
        rest_offset: Vec3 | None = None,
    ) -> PhsPort:
        return cls(
            a_kind="rigid_body",
            a_index=int(body_index),
            b_kind="surface_vertex",
            b_index=int(vertex_index),
            stiffness=float(stiffness),
            damping=float(damping),
            rest_offset=rest_offset,
        )

    def to_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = {
            "a": {"kind": str(self.a_kind), "index": int(self.a_index)},
            "b": {"kind": str(self.b_kind), "index": int(self.b_index)},
            "stiffness": float(self.stiffness),
            "damping": float(self.damping),
        }
        if self.rest_offset is not None:
            spec["rest_offset"] = _vec3(self.rest_offset)
        return spec


def build_port_hamiltonian_request(
    geo: Geo,
    *,
    bodies: Sequence[PhsBody] = (),
    ports: Sequence[PhsPort] = (),
    stretch_stiffness: float = 12.0,
    bending_stiffness: float = 0.25,
    surface_damping: float = 0.0,
    pinned_vertices: Sequence[int] = (),
    frames: int = 24,
    fps: float = 24.0,
    substeps: int = 4,
    gravity: Vec3 = (0.0, -9.81, 0.0),
    usd_out: str | Path | None = None,
    name: str = "phs_sim",
) -> dict[str, Any]:
    """Compile a declarative energy-preserving Port-Hamiltonian (`solver: "port_hamiltonian"`) DOP spec."""
    req: dict[str, Any] = {
        "op": "sim",
        "solver": "port_hamiltonian",
        "name": str(name),
        "graph": geo.to_graph_spec(),
        "bodies": [b.to_spec() for b in bodies],
        "ports": [p.to_spec() for p in ports],
        "stretch_stiffness": float(stretch_stiffness),
        "bending_stiffness": float(bending_stiffness),
        "surface_damping": float(surface_damping),
        "pinned_vertices": [int(i) for i in pinned_vertices],
        "frames": int(frames),
        "fps": float(fps),
        "substeps": int(substeps),
        "gravity": _vec3(gravity),
    }
    if usd_out is not None:
        u_path = Path(usd_out).resolve()
        u_path.parent.mkdir(parents=True, exist_ok=True)
        req["usd_out"] = str(u_path)
    return req


def simulate_port_hamiltonian(
    geo: Geo,
    *,
    bodies: Sequence[PhsBody] = (),
    ports: Sequence[PhsPort] = (),
    stretch_stiffness: float = 12.0,
    bending_stiffness: float = 0.25,
    surface_damping: float = 0.0,
    pinned_vertices: Sequence[int] = (),
    frames: int = 24,
    fps: float = 24.0,
    substeps: int = 4,
    gravity: Vec3 = (0.0, -9.81, 0.0),
    usd_out: str | Path | None = None,
    name: str = "phs_sim",
) -> SimReport:
    """Run an energy-preserving Port-Hamiltonian multiphysics solve with exact discrete energy-balance reporting."""
    req = build_port_hamiltonian_request(
        geo,
        bodies=bodies,
        ports=ports,
        stretch_stiffness=stretch_stiffness,
        bending_stiffness=bending_stiffness,
        surface_damping=surface_damping,
        pinned_vertices=pinned_vertices,
        frames=frames,
        fps=fps,
        substeps=substeps,
        gravity=gravity,
        usd_out=usd_out,
        name=name,
    )
    with tempfile.TemporaryDirectory(prefix="kerf_phs_") as tmp_s:
        spec_path = Path(tmp_s) / "phs.json"
        spec_path.write_text(json.dumps(req, allow_nan=False), encoding="utf-8")
        return SimReport.from_json(_run_scene_json(spec_path, "sim"))



