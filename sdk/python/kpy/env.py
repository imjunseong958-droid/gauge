"""Closed-loop interactive Physical AI environment (`kpy.env`) & headless dataset exporter.

Provides:
- `KerfEnv`: Gym/RL-style closed-loop `reset(seed, randomization) -> obs` and
  `step(action) -> (obs, metrics, done)` executing deterministically in Kerf's native Rust
  Featherstone ABA + rigid-body engine (`kerf scene` op `"env_rollout"`).
- `DomainRandomization`: Seed-driven deterministic sampling over mass, friction, stiffness,
  lighting, camera jitter, prop placement, and initial joint noise.
- `export_dataset`: Headless Rayon-parallel batch episode exporter writing LeRobot/RLDS
  JSONL trajectories, pixel-aligned multi-AOV ACEScg `.exr` frames, and Posterior v2 `.kpb2`
  bundles carrying diffusion prompt & reference metadata.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .glb import Vec3, _run_scene_json, _vec3


@dataclass(frozen=True)
class DomainRandomization:
    """Deterministic seed-sampled domain randomization ranges for `KerfEnv` & `export_dataset`."""

    mass_scale: tuple[float, float] = (1.0, 1.0)
    friction_scale: tuple[float, float] = (1.0, 1.0)
    stiffness_scale: tuple[float, float] = (1.0, 1.0)
    light_azimuth_jitter_deg: float = 0.0
    light_intensity_scale: tuple[float, float] = (1.0, 1.0)
    camera_pos_jitter: Vec3 = (0.0, 0.0, 0.0)
    prop_pos_jitter: Vec3 = (0.0, 0.0, 0.0)
    initial_q_noise: float = 0.0

    def to_spec(self) -> dict[str, Any]:
        return {
            "mass_scale": [float(self.mass_scale[0]), float(self.mass_scale[1])],
            "friction_scale": [float(self.friction_scale[0]), float(self.friction_scale[1])],
            "stiffness_scale": [float(self.stiffness_scale[0]), float(self.stiffness_scale[1])],
            "light_azimuth_jitter_deg": float(self.light_azimuth_jitter_deg),
            "light_intensity_scale": [
                float(self.light_intensity_scale[0]),
                float(self.light_intensity_scale[1]),
            ],
            "camera_pos_jitter": _vec3(self.camera_pos_jitter),
            "prop_pos_jitter": _vec3(self.prop_pos_jitter),
            "initial_q_noise": float(self.initial_q_noise),
        }


@dataclass(frozen=True)
class EnvCamera:
    """Virtual camera for pixel-aligned multi-AOV capture (static or mounted on a robot link)."""

    name: str
    eye: Vec3 = (0.5, 0.8, 2.0)
    target: Vec3 = (0.0, 0.3, 0.0)
    width: int = 64
    height: int = 64
    fov_y_deg: float = 50.0
    mount_link: int | None = None

    def to_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = {
            "name": str(self.name),
            "width": int(self.width),
            "height": int(self.height),
            "fov_y_deg": float(self.fov_y_deg),
            "eye": _vec3(self.eye),
            "target": _vec3(self.target),
        }
        if self.mount_link is not None:
            spec["mount_link"] = int(self.mount_link)
        return spec


@dataclass(frozen=True)
class DiffusionGuide:
    """External diffusion prompt & reference metadata embedded into `.kpb2` and `episodes.jsonl`."""

    prompt: str = ""
    negative_prompt: str = ""
    reference_images: tuple[str, ...] = ()
    style_notes: str = ""

    def to_spec(self) -> dict[str, Any]:
        return {
            "prompt": str(self.prompt),
            "negative_prompt": str(self.negative_prompt),
            "reference_images": [str(p) for p in self.reference_images],
            "style_notes": str(self.style_notes),
        }


@dataclass(frozen=True)
class EnvProp:
    """Dynamic rigid prop placed in a `KerfEnv` scene."""

    name: str
    initial_pos: Vec3
    mass: float = 0.5
    half_extents: Vec3 | None = (0.1, 0.1, 0.1)
    radius: float | None = None
    color: Vec3 = (0.75, 0.35, 0.22)
    friction: float = 0.5
    restitution: float = 0.2
    entity_id: int = 0

    def to_spec(self) -> dict[str, Any]:
        if self.radius is not None:
            shape: dict[str, Any] = {"kind": "sphere", "radius": float(self.radius)}
        else:
            he = self.half_extents if self.half_extents is not None else (0.1, 0.1, 0.1)
            shape = {"kind": "box", "half_extents": _vec3(he)}
        return {
            "name": str(self.name),
            "entity_id": int(self.entity_id),
            "shape": shape,
            "mass": float(self.mass),
            "initial_pos": _vec3(self.initial_pos),
            "color": _vec3(self.color),
            "friction": float(self.friction),
            "restitution": float(self.restitution),
        }


@dataclass
class KerfEnv:
    """Closed-loop interactive physical environment (`reset` / `step`) backed by Kerf's Rust core."""

    env_spec: dict[str, Any]
    render_aovs: bool = False
    _seed: int = field(default=0, init=False)
    _randomization: DomainRandomization | None = field(default=None, init=False)
    _actions: list[dict[str, Any]] = field(default_factory=list, init=False)

    @classmethod
    def from_urdf(
        cls,
        urdf_xml: str,
        *,
        name: str = "kerf_env",
        props: Sequence[EnvProp] = (),
        cameras: Sequence[EnvCamera] = (),
        fps: float = 24.0,
        substeps: int = 6,
        max_steps: int = 120,
        kp: float = 120.0,
        kd: float = 18.0,
        max_effort: float = 150.0,
        torque_control: bool = False,
        ground_y: float = 0.0,
        gravity: Vec3 = (0.0, -9.81, 0.0),
        goal_pos: Vec3 | None = None,
        diffusion: DiffusionGuide | None = None,
        render_aovs: bool = False,
    ) -> KerfEnv:
        action_mode: dict[str, Any] = (
            {"mode": "torque", "max_effort": float(max_effort)}
            if torque_control
            else {
                "mode": "pd_target",
                "kp": float(kp),
                "kd": float(kd),
                "max_effort": float(max_effort),
            }
        )
        spec: dict[str, Any] = {
            "name": str(name),
            "urdf_xml": str(urdf_xml),
            "props": [p.to_spec() for p in props],
            "cameras": [c.to_spec() for c in cameras],
            "fps": float(fps),
            "substeps": int(substeps),
            "max_steps": int(max_steps),
            "action_mode": action_mode,
            "ground_y": float(ground_y),
            "gravity": _vec3(gravity),
        }
        if goal_pos is not None:
            spec["goal_pos"] = _vec3(goal_pos)
        if diffusion is not None:
            spec["diffusion"] = diffusion.to_spec()
        return cls(env_spec=spec, render_aovs=render_aovs)

    def build_rollout_request(self, actions: Sequence[Sequence[float]]) -> dict[str, Any]:
        """Compile a deterministic `env_rollout` request without executing the engine."""
        req: dict[str, Any] = {
            "op": "env_rollout",
            "env": self.env_spec,
            "seed": int(self._seed),
            "actions": [{"values": [float(v) for v in a]} for a in actions],
            "render_aovs": bool(self.render_aovs),
        }
        if self._randomization is not None:
            req["randomization"] = self._randomization.to_spec()
        return req

    def reset(
        self,
        *,
        seed: int = 0,
        randomization: DomainRandomization | None = None,
    ) -> dict[str, Any]:
        """Deterministically reset the environment and return the initial observation dict."""
        self._seed = int(seed)
        self._randomization = randomization
        self._actions = []
        req = self.build_rollout_request([])
        with tempfile.TemporaryDirectory(prefix="kerf_env_") as tmp_s:
            spec_path = Path(tmp_s) / "env.json"
            spec_path.write_text(json.dumps(req, allow_nan=False), encoding="utf-8")
            rep = _run_scene_json(spec_path, "env_rollout")
        return rep["initial_obs"]

    def step(self, action: Sequence[float]) -> tuple[dict[str, Any], dict[str, Any], bool]:
        """Apply `action` and return `(obs, metrics, done)` deterministically."""
        self._actions.append({"values": [float(v) for v in action]})
        req: dict[str, Any] = {
            "op": "env_rollout",
            "env": self.env_spec,
            "seed": int(self._seed),
            "actions": list(self._actions),
            "render_aovs": bool(self.render_aovs),
        }
        if self._randomization is not None:
            req["randomization"] = self._randomization.to_spec()
        with tempfile.TemporaryDirectory(prefix="kerf_env_") as tmp_s:
            spec_path = Path(tmp_s) / "env.json"
            spec_path.write_text(json.dumps(req, allow_nan=False), encoding="utf-8")
            rep = _run_scene_json(spec_path, "env_rollout")
        last = rep["steps"][-1]
        return last["obs"], last["metrics"], bool(last["done"])


def build_dataset_export_request(
    env_spec: dict[str, Any],
    output_dir: str | Path,
    *,
    episodes: int = 8,
    steps_per_episode: int = 24,
    base_seed: int = 0,
    randomization: DomainRandomization | None = None,
    policy: dict[str, Any] | None = None,
    write_exr: bool = True,
    write_kpb2: bool = True,
) -> dict[str, Any]:
    """Compile a headless Rayon-parallel `dataset_export` request."""
    out_path = Path(output_dir).resolve()
    req: dict[str, Any] = {
        "op": "dataset_export",
        "env": env_spec,
        "randomization": (randomization or DomainRandomization()).to_spec(),
        "episodes": int(episodes),
        "steps_per_episode": int(steps_per_episode),
        "base_seed": int(base_seed),
        "policy": policy or {"kind": "sinusoidal_wave", "amplitude": 0.6, "frequency_hz": 1.0},
        "output_dir": str(out_path),
        "write_exr": bool(write_exr),
        "write_kpb2": bool(write_kpb2),
    }
    return req


def export_dataset(
    env_spec: dict[str, Any],
    output_dir: str | Path,
    *,
    episodes: int = 8,
    steps_per_episode: int = 24,
    base_seed: int = 0,
    randomization: DomainRandomization | None = None,
    policy: dict[str, Any] | None = None,
    write_exr: bool = True,
    write_kpb2: bool = True,
) -> dict[str, Any]:
    """Run headless Rayon-parallel domain-randomized episode export (EXR + `.kpb2` + JSONL)."""
    req = build_dataset_export_request(
        env_spec,
        output_dir,
        episodes=episodes,
        steps_per_episode=steps_per_episode,
        base_seed=base_seed,
        randomization=randomization,
        policy=policy,
        write_exr=write_exr,
        write_kpb2=write_kpb2,
    )
    with tempfile.TemporaryDirectory(prefix="kerf_ds_") as tmp_s:
        spec_path = Path(tmp_s) / "dataset.json"
        spec_path.write_text(json.dumps(req, allow_nan=False), encoding="utf-8")
        return _run_scene_json(spec_path, "dataset_export")
