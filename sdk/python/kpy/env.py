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
    """Closed-loop interactive physical environment (`reset` / `step`) backed by Kerf's Rust core.

    Uses the persistent `kerf worker` NDJSON session (`env.create` / `env.reset` / $O(1)$
    `env.step` / `env.close`) whenever available, transparently falling back to one-shot
    `kerf scene` (`env_rollout`) when `KERF_NO_WORKER=1` or the worker is unavailable.
    """

    env_spec: dict[str, Any]
    render_aovs: bool = False
    use_worker: bool = True
    _seed: int = field(default=0, init=False)
    _randomization: DomainRandomization | None = field(default=None, init=False)
    _actions: list[dict[str, Any]] = field(default_factory=list, init=False)
    _worker_client: Any = field(default=None, init=False, repr=False)
    _worker_env_id: str | None = field(default=None, init=False, repr=False)

    def __enter__(self) -> KerfEnv:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Release any resident `SimEnv` session held inside `kerf worker`."""
        if self._worker_client is not None and self._worker_env_id is not None:
            try:
                self._worker_client.call("env.close", {"env_id": self._worker_env_id})
            except Exception:
                pass
        self._worker_client = None
        self._worker_env_id = None

    def _ensure_worker_session(self) -> tuple[Any, str] | None:
        if not self.use_worker:
            return None
        if self._worker_client is not None and self._worker_env_id is not None:
            return self._worker_client, self._worker_env_id
        from . import _worker
        from .glb import _find_kerf_bin

        client = _worker.get_worker(locate_kerf=_find_kerf_bin, match_dir=False)
        if client is None:
            return None
        try:
            created = client.call("env.create", {"env": self.env_spec})
            env_id = str(created["env_id"])
        except Exception:
            return None
        self._worker_client = client
        self._worker_env_id = env_id
        return client, env_id

    @classmethod
    def from_urdf(
        cls,
        urdf_xml: str,
        *,
        name: str = "kerf_env",
        props: Sequence[EnvProp] = (),
        cameras: Sequence[EnvCamera] = (),
        force_torque: Sequence[ForceTorqueSensor] = (),
        tactile: Sequence[TactileSensor] = (),
        imus: Sequence[ImuSensor] = (),
        lidars: Sequence[LidarSensor] = (),
        record_foley: bool = False,
        foley_material: str = "concrete",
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
        mpm: dict[str, Any] | None = None,
        fluid: dict[str, Any] | None = None,
        rods: Sequence[dict[str, Any]] = (),
        field_wrangle: str | None = None,
        field_params: Sequence[float] | None = None,
        render_aovs: bool = False,
        use_worker: bool = True,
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
            "sensors": {
                "force_torque": [s.to_spec() for s in force_torque],
                "tactile": [s.to_spec() for s in tactile],
                "imus": [s.to_spec() for s in imus],
                "lidars": [s.to_spec() for s in lidars],
            },
            "record_foley": bool(record_foley),
            "foley_material": str(foley_material),
        }
        if goal_pos is not None:
            spec["goal_pos"] = _vec3(goal_pos)
        if diffusion is not None:
            spec["diffusion"] = diffusion.to_spec()
        if mpm is not None:
            spec["mpm"] = dict(mpm)
        if fluid is not None:
            spec["fluid"] = dict(fluid)
        if rods:
            spec["rods"] = [dict(r) for r in rods]
        if field_wrangle is not None:
            spec["field_wrangle"] = str(field_wrangle)
        if field_params is not None:
            padded = [float(v) for v in field_params][:8]
            padded.extend([0.0] * (8 - len(padded)))
            spec["field_params"] = padded
        return cls(env_spec=spec, render_aovs=render_aovs, use_worker=use_worker)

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

        session = self._ensure_worker_session()
        if session is not None:
            client, env_id = session
            params: dict[str, Any] = {
                "env_id": env_id,
                "seed": int(self._seed),
                "render_aovs": bool(self.render_aovs),
            }
            if self._randomization is not None:
                params["randomization"] = self._randomization.to_spec()
            try:
                rep = client.call("env.reset", params)
                return rep["obs"]
            except Exception:
                self.close()

        req = self.build_rollout_request([])
        with tempfile.TemporaryDirectory(prefix="kerf_env_") as tmp_s:
            spec_path = Path(tmp_s) / "env.json"
            spec_path.write_text(json.dumps(req, allow_nan=False), encoding="utf-8")
            rep = _run_scene_json(spec_path, "env_rollout")
        return rep["initial_obs"]

    def step(self, action: Sequence[float]) -> tuple[dict[str, Any], dict[str, Any], bool]:
        """Apply `action` and return `(obs, metrics, done)` in $O(1)$ via `kerf worker`."""
        act_payload = {"values": [float(v) for v in action]}
        self._actions.append(act_payload)

        if self._worker_client is not None and self._worker_env_id is not None:
            try:
                rep = self._worker_client.call(
                    "env.step",
                    {
                        "env_id": self._worker_env_id,
                        "action": act_payload,
                        "render_aovs": bool(self.render_aovs),
                    },
                )
                return rep["obs"], rep["metrics"], bool(rep["done"])
            except Exception:
                self.close()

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

    def render_spatial_audio(
        self,
        *,
        camera_idx: int = 0,
        sample_rate: int = 48_000,
        num_samples: int = 1024,
    ) -> dict[str, Any]:
        """Render a 4D camera-`Se3`-coupled stereo acoustic frame via `SpatialFoleyAudioOracle`."""
        session = self._ensure_worker_session()
        if session is None:
            raise RuntimeError("render_spatial_audio requires an active `kerf worker` session")
        client, env_id = session
        return client.call(
            "env.spatial_audio",
            {
                "env_id": env_id,
                "camera_idx": int(camera_idx),
                "sample_rate": int(sample_rate),
                "num_samples": int(num_samples),
            },
        )


@dataclass
class KerfVecEnv:
    """Rayon-parallel batched `VecSimEnv` arena (`B` environments stepped in parallel) over `kerf worker`.

    Mirrors `KerfEnv` while executing `reset_all` and `step_all` concurrently across all `batch_size`
    fibers inside one persistent Rust worker process.
    """

    env_spec: dict[str, Any]
    batch_size: int = 4
    render_aovs: bool = False
    _worker_client: Any = field(default=None, init=False, repr=False)
    _vec_id: str | None = field(default=None, init=False, repr=False)

    def __enter__(self) -> KerfVecEnv:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @classmethod
    def from_urdf(
        cls,
        urdf_xml: str,
        *,
        batch_size: int = 4,
        render_aovs: bool = False,
        **kwargs: Any,
    ) -> KerfVecEnv:
        base = KerfEnv.from_urdf(urdf_xml, render_aovs=render_aovs, use_worker=False, **kwargs)
        return cls(
            env_spec=base.env_spec,
            batch_size=max(1, int(batch_size)),
            render_aovs=render_aovs,
        )

    def build_create_params(self) -> dict[str, Any]:
        """Compile the `env.vec_create` RPC parameter payload without spawning a worker."""
        return {
            "env": self.env_spec,
            "batch_size": max(1, int(self.batch_size)),
        }

    def close(self) -> None:
        if self._worker_client is not None and self._vec_id is not None:
            try:
                self._worker_client.call("env.vec_close", {"vec_id": self._vec_id})
            except Exception:
                pass
        self._worker_client = None
        self._vec_id = None

    def _ensure_session(self) -> tuple[Any, str]:
        if self._worker_client is not None and self._vec_id is not None:
            return self._worker_client, self._vec_id
        from . import _worker
        from .glb import _find_kerf_bin

        client = _worker.get_worker(locate_kerf=_find_kerf_bin, match_dir=False)
        if client is None:
            raise RuntimeError("KerfVecEnv requires an available `kerf` worker binary")
        created = client.call("env.vec_create", self.build_create_params())
        self._worker_client = client
        self._vec_id = str(created["vec_id"])
        return client, self._vec_id

    def reset_all(
        self,
        *,
        seeds: Sequence[int] | None = None,
        randomization: DomainRandomization | None = None,
    ) -> list[dict[str, Any]]:
        """Reset all `batch_size` environments in parallel and return `list[obs]`."""
        client, vec_id = self._ensure_session()
        seed_list = (
            [int(s) for s in seeds]
            if seeds is not None
            else list(range(max(1, int(self.batch_size))))
        )
        params: dict[str, Any] = {
            "vec_id": vec_id,
            "seeds": seed_list,
            "render_aovs": bool(self.render_aovs),
        }
        if randomization is not None:
            params["randomization"] = randomization.to_spec()
        rep = client.call("env.vec_reset", params)
        return list(rep["obs"])

    def step_all(
        self, actions: Sequence[Sequence[float]]
    ) -> list[tuple[dict[str, Any], dict[str, Any], bool]]:
        """Step all `batch_size` environments in parallel and return `[(obs, metrics, done), ...]`."""
        client, vec_id = self._ensure_session()
        rep = client.call(
            "env.vec_step",
            {
                "vec_id": vec_id,
                "actions": [{"values": [float(v) for v in a]} for a in actions],
                "render_aovs": bool(self.render_aovs),
            },
        )
        return [(r["obs"], r["metrics"], bool(r["done"])) for r in rep["results"]]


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
    write_foley_wav: bool = True,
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
        "write_foley_wav": bool(write_foley_wav),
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
    write_foley_wav: bool = True,
) -> dict[str, Any]:
    """Run headless Rayon-parallel domain-randomized episode export (EXR + `.kpb2` + JSONL + WAV)."""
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
        write_foley_wav=write_foley_wav,
    )
    with tempfile.TemporaryDirectory(prefix="kerf_ds_") as tmp_s:
        spec_path = Path(tmp_s) / "dataset.json"
        spec_path.write_text(json.dumps(req, allow_nan=False), encoding="utf-8")
        return _run_scene_json(spec_path, "dataset_export")


@dataclass(frozen=True)
class ForceTorqueSensor:
    """6-axis Force/Torque load-cell specification attached to an articulation link."""

    name: str
    link_index: int
    force_noise_std: float = 0.0
    torque_noise_std: float = 0.0

    def to_spec(self) -> dict[str, Any]:
        return {
            "name": str(self.name),
            "link_index": int(self.link_index),
            "force_noise_std": float(self.force_noise_std),
            "torque_noise_std": float(self.torque_noise_std),
        }


@dataclass(frozen=True)
class TactileSensor:
    """M x N tactile taxel pressure & tangential shear array specification."""

    name: str
    link_index: int
    rows: int = 4
    cols: int = 4
    size: tuple[float, float] = (0.04, 0.04)
    kernel_sigma: float = 0.02

    def to_spec(self) -> dict[str, Any]:
        return {
            "name": str(self.name),
            "link_index": int(self.link_index),
            "rows": int(self.rows),
            "cols": int(self.cols),
            "size": [float(self.size[0]), float(self.size[1])],
            "kernel_sigma": float(self.kernel_sigma),
        }


@dataclass(frozen=True)
class ImuSensor:
    """MEMS IMU specification (proper acceleration, angular velocity, white noise, bias walk)."""

    name: str
    link_index: int
    accel_noise_std: float = 0.0
    gyro_noise_std: float = 0.0
    accel_bias_walk: float = 0.0
    gyro_bias_walk: float = 0.0

    def to_spec(self) -> dict[str, Any]:
        return {
            "name": str(self.name),
            "link_index": int(self.link_index),
            "accel_noise_std": float(self.accel_noise_std),
            "gyro_noise_std": float(self.gyro_noise_std),
            "accel_bias_walk": float(self.accel_bias_walk),
            "gyro_bias_walk": float(self.gyro_bias_walk),
        }


@dataclass(frozen=True)
class LidarSensor:
    """Multi-beam 3D LiDAR point-cloud scanner specification reusing Layer-0 TriangleBvh."""

    name: str
    h_beams: int = 64
    v_beams: int = 16
    h_fov_deg: float = 360.0
    v_fov_deg: tuple[float, float] = (-15.0, 15.0)
    min_range: float = 0.1
    max_range: float = 50.0
    range_noise_std: float = 0.0
    mount_link: int | None = None

    def to_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = {
            "name": str(self.name),
            "h_beams": int(self.h_beams),
            "v_beams": int(self.v_beams),
            "h_fov_deg": float(self.h_fov_deg),
            "v_fov_deg": [float(self.v_fov_deg[0]), float(self.v_fov_deg[1])],
            "min_range": float(self.min_range),
            "max_range": float(self.max_range),
            "range_noise_std": float(self.range_noise_std),
        }
        if self.mount_link is not None:
            spec["mount_link"] = int(self.mount_link)
        return spec


def stereo_camera_pair(
    name_prefix: str,
    eye: Vec3 = (0.0, 0.8, 2.0),
    target: Vec3 = (0.0, 0.3, 0.0),
    *,
    baseline_m: float = 0.065,
    width: int = 64,
    height: int = 64,
    fov_y_deg: float = 50.0,
    mount_link: int | None = None,
) -> tuple[EnvCamera, EnvCamera]:
    """Create a matched left/right stereo camera pair separated by `baseline_m`."""
    half = 0.5 * abs(float(baseline_m))
    e = _vec3(eye)
    t = _vec3(target)
    fx, dz = t[0] - e[0], t[2] - e[2]
    rx, rz = dz, -fx
    rlen = (rx * rx + rz * rz) ** 0.5
    if rlen > 1e-9:
        rx, rz = rx / rlen, rz / rlen
    else:
        rx, rz = 1.0, 0.0
    left = EnvCamera(
        name=f"{name_prefix}_left",
        eye=(e[0] - half * rx, e[1], e[2] - half * rz),
        target=(t[0] - half * rx, t[1], t[2] - half * rz),
        width=width,
        height=height,
        fov_y_deg=fov_y_deg,
        mount_link=mount_link,
    )
    right = EnvCamera(
        name=f"{name_prefix}_right",
        eye=(e[0] + half * rx, e[1], e[2] + half * rz),
        target=(t[0] + half * rx, t[1], t[2] + half * rz),
        width=width,
        height=height,
        fov_y_deg=fov_y_deg,
        mount_link=mount_link,
    )
    return left, right

