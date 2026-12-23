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
import mmap
import struct
import tempfile
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .glb import Vec3, _run_scene_json, _vec3


def _finalize_env_session(state: list[Any]) -> None:
    client, env_id = state[0], state[1]
    state[0] = None
    state[1] = None
    if client is not None and env_id is not None:
        try:
            client.call("env.close", {"env_id": env_id})
        except Exception:
            pass


def _finalize_vec_session(state: list[Any]) -> None:
    client, vec_id, shm = state[0], state[1], state[2]
    state[0] = None
    state[1] = None
    state[2] = None
    if shm is not None:
        try:
            shm.close(notify_worker=False)
        except Exception:
            pass
    if client is not None and vec_id is not None:
        try:
            client.call("env.vec_close", {"vec_id": vec_id})
        except Exception:
            pass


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
    mount_offset: Vec3 | None = None
    mount_quat: tuple[float, float, float, float] | None = None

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
        if self.mount_offset is not None or self.mount_quat is not None:
            q = self.mount_quat if self.mount_quat is not None else (1.0, 0.0, 0.0, 0.0)
            t = _vec3(self.mount_offset) if self.mount_offset is not None else [0.0, 0.0, 0.0]
            spec["mount_offset"] = {
                "rot": {"w": float(q[0]), "x": float(q[1]), "y": float(q[2]), "z": float(q[3])},
                "trans": t,
            }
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
    acoustic_material: str = "concrete"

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
            "acoustic_material": str(self.acoustic_material),
        }


@dataclass(frozen=True)
class EnvAcousticEmitter:
    """3D acoustic emitter placed in a `KerfEnv` (evaluated through shared `TriangleBvh` acoustics)."""

    id: str
    position: Vec3
    velocity: Vec3 = (0.0, 0.0, 0.0)
    gain: float = 0.85
    directivity: float = 0.0
    freq_hz: float | None = None

    def to_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = {
            "id": str(self.id),
            "position": _vec3(self.position),
            "velocity": _vec3(self.velocity),
            "gain": float(self.gain),
            "directivity": float(self.directivity),
        }
        if self.freq_hz is not None:
            spec["freq_hz"] = float(self.freq_hz)
        return spec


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
    _finalizer_state: list[Any] = field(default_factory=lambda: [None, None], init=False, repr=False)
    _finalizer: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self._finalizer = weakref.finalize(self, _finalize_env_session, self._finalizer_state)

    def __enter__(self) -> KerfEnv:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Release any resident `SimEnv` session held inside `kerf worker`."""
        _finalize_env_session(self._finalizer_state)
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
        self._finalizer_state[0] = client
        self._finalizer_state[1] = env_id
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
        acoustic_emitters: Sequence[EnvAcousticEmitter] = (),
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
        if acoustic_emitters:
            spec["acoustic_emitters"] = [e.to_spec() for e in acoustic_emitters]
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

        session = self._ensure_worker_session()
        if session is not None:
            client, env_id = session
            try:
                rep = client.call(
                    "env.step",
                    {
                        "env_id": env_id,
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

    def real2sim(self, spec: dict[str, Any]) -> dict[str, Any]:
        """Run a ZeroModel Real2Sim Bayesian inverse update (`source` or `conductivity`) on this
        `SimEnv`, reusing its resident `GEODE 0006` deflation cache via `env.real2sim`."""
        payload = dict(spec)
        session = self._ensure_worker_session()
        if session is not None:
            client, env_id = session
            try:
                return client.call("env.real2sim", {"env_id": env_id, **payload})
            except Exception:
                self.close()

        req = {"op": "real2sim", **payload}
        with tempfile.TemporaryDirectory(prefix="kerf_real2sim_") as tmp_s:
            spec_path = Path(tmp_s) / "real2sim.json"
            spec_path.write_text(json.dumps(req, allow_nan=False), encoding="utf-8")
            return _run_scene_json(spec_path, "real2sim")

    def render_spatial_audio(
        self,
        *,
        camera_idx: int = 0,
        sample_rate: int = 48_000,
        num_samples: int = 1024,
    ) -> dict[str, Any]:
        """Render a 4D camera-`Se3`-coupled stereo acoustic frame via unified 5-Atom/3-Band acoustics in `kerf-sim`."""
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

    def foley_events(self) -> list[dict[str, Any]]:
        """Return contact-impulse modal foley events accumulated by this environment."""
        session = self._ensure_worker_session()
        if session is None:
            raise RuntimeError("foley_events requires an active `kerf worker` session")
        client, env_id = session
        rep = client.call("env.foley_events", {"env_id": env_id})
        return list(rep.get("events", []))

    def render_foley_wav(self, *, output_wav: str | Path | None = None) -> dict[str, Any]:
        """Render accumulated modal foley events to WAV (on disk if `output_wav` is given, else base64)."""
        session = self._ensure_worker_session()
        if session is None:
            raise RuntimeError("render_foley_wav requires an active `kerf worker` session")
        client, env_id = session
        params: dict[str, Any] = {"env_id": env_id}
        if output_wav is not None:
            params["output_wav"] = str(Path(output_wav).resolve())
        return client.call("env.render_foley_wav", params)


_VEC_SHM_MAGIC = b"KVSH"
_VEC_SHM_HEADER_FMT = "<4sIIIIIQQQQQ"
_VEC_SHM_HEADER_BYTES = 64


class VecShmViews:
    """Zero-copy shared-memory tensor views (`actions: [B, D] f64`, `obs: [B, S] f64`) for `KerfVecEnv`.

    Backs directly onto the worker's `/dev/shm` (or temp-file) `KVSH` buffer via Python stdlib
    `mmap` + `memoryview` with zero JSON serialization on the inner RL control loop. Compatible
    with `numpy.frombuffer(shm.obs, dtype=np.float64).reshape(shm.batch_size, shm.obs_stride)`
    and `torch.from_numpy(...)` without copies.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        worker_client: Any = None,
        vec_id: str | None = None,
    ) -> None:
        self.path = Path(path)
        self._worker_client = worker_client
        self._vec_id = vec_id
        self._file = self.path.open("r+b")
        self._mmap = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_WRITE)
        if len(self._mmap) < _VEC_SHM_HEADER_BYTES:
            self.close()
            raise ValueError(f"SHM file too small ({len(self._mmap)} bytes): {self.path}")
        (
            magic,
            version,
            batch_size,
            dof,
            obs_stride,
            _flags,
            action_offset,
            obs_offset,
            total_bytes,
            _step_seq,
            _reserved,
        ) = struct.unpack_from(_VEC_SHM_HEADER_FMT, self._mmap, 0)
        if magic != _VEC_SHM_MAGIC or version != 1:
            self.close()
            raise ValueError(f"Invalid Kerf VecShm header: magic={magic!r}, version={version}")
        if total_bytes > len(self._mmap):
            self.close()
            raise ValueError(
                f"SHM mapping truncated: header expects {total_bytes}, file has {len(self._mmap)}"
            )
        self.version = int(version)
        self.batch_size = int(batch_size)
        self.dof = int(dof)
        self.obs_stride = int(obs_stride)
        self.action_offset = int(action_offset)
        self.obs_offset = int(obs_offset)
        self.total_bytes = int(total_bytes)

        action_bytes = self.batch_size * self.dof * 8
        obs_bytes = self.batch_size * self.obs_stride * 8
        self._raw_view = memoryview(self._mmap)
        self.actions: memoryview = self._raw_view[
            self.action_offset : self.action_offset + action_bytes
        ].cast("d")
        self.obs: memoryview = self._raw_view[
            self.obs_offset : self.obs_offset + obs_bytes
        ].cast("d")
        self._closed = False

    def __enter__(self) -> VecShmViews:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @property
    def step_seq(self) -> int:
        """Monotonic step sequence counter written atomically by Rust after each step/reset."""
        if self._closed:
            return 0
        return int(struct.unpack_from("<Q", self._mmap, 48)[0])

    def set_action(self, env_idx: int, values: Sequence[float]) -> None:
        """Write joint actions for environment `env_idx` directly into shared memory."""
        base = int(env_idx) * self.dof
        for j in range(min(self.dof, len(values))):
            self.actions[base + j] = float(values[j])

    def set_actions(self, actions: Sequence[Sequence[float]]) -> None:
        """Write a `[B, D]` action batch directly into shared memory."""
        for i in range(min(self.batch_size, len(actions))):
            self.set_action(i, actions[i])

    def obs_row(self, env_idx: int) -> list[float]:
        """Read one environment's flat observation vector `[q(D), qd(D), ee_xyz(3), goal_dist, contacts, min_prop_y, action_l2, done]`."""
        base = int(env_idx) * self.obs_stride
        return [float(self.obs[base + k]) for k in range(self.obs_stride)]

    def step(self, actions: Sequence[Sequence[float]] | None = None) -> dict[str, Any]:
        """Trigger a Rayon-parallel zero-copy `env.vec_shm_step` over the mapped tensors."""
        if self._closed:
            raise RuntimeError("VecShmViews is closed")
        if self._worker_client is None or self._vec_id is None:
            raise RuntimeError("VecShmViews is not attached to an active KerfVecEnv worker")
        if actions is not None:
            self.set_actions(actions)
        return self._worker_client.call("env.vec_shm_step", {"vec_id": self._vec_id})

    def close(self, *, notify_worker: bool = True) -> None:
        if getattr(self, "_closed", False):
            return
        self._closed = True
        for attr in ("actions", "obs", "_raw_view"):
            view = getattr(self, attr, None)
            if view is not None:
                try:
                    view.release()
                except Exception:
                    pass
                setattr(self, attr, None)
        mm = getattr(self, "_mmap", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass
            self._mmap = None
        f = getattr(self, "_file", None)
        if f is not None:
            try:
                f.close()
            except Exception:
                pass
            self._file = None
        if notify_worker and self._worker_client is not None and self._vec_id is not None:
            try:
                self._worker_client.call("env.vec_shm_close", {"vec_id": self._vec_id})
            except Exception:
                pass


@dataclass
class KerfVecEnv:
    """Rayon-parallel batched `VecSimEnv` arena (`B` environments stepped in parallel) over `kerf worker`.

    Mirrors `KerfEnv` while executing `reset_all` and `step_all` concurrently across all `batch_size`
    fibers inside one persistent Rust worker process. Call `open_shm()` for zero-copy `mmap`
    binary tensor stepping without JSON marshaling on the inner RL loop.
    """

    env_spec: dict[str, Any]
    batch_size: int = 4
    render_aovs: bool = False
    _worker_client: Any = field(default=None, init=False, repr=False)
    _vec_id: str | None = field(default=None, init=False, repr=False)
    _shm: VecShmViews | None = field(default=None, init=False, repr=False)
    _finalizer_state: list[Any] = field(
        default_factory=lambda: [None, None, None], init=False, repr=False
    )
    _finalizer: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self._finalizer = weakref.finalize(self, _finalize_vec_session, self._finalizer_state)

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
        _finalize_vec_session(self._finalizer_state)
        self._shm = None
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
        self._finalizer_state[0] = client
        self._finalizer_state[1] = self._vec_id
        return client, self._vec_id

    def open_shm(self) -> VecShmViews:
        """Open (or return) the zero-copy `mmap` shared-memory tensor bridge for this arena."""
        if self._shm is not None and not self._shm._closed:
            return self._shm
        client, vec_id = self._ensure_session()
        meta = client.call("env.vec_shm_open", {"vec_id": vec_id})
        self._shm = VecShmViews(meta["path"], worker_client=client, vec_id=vec_id)
        self._finalizer_state[2] = self._shm
        return self._shm

    def step_shm(self, actions: Sequence[Sequence[float]] | None = None) -> memoryview:
        """Step all environments through shared memory and return the zero-copy `obs` `memoryview`."""
        shm = self.open_shm()
        shm.step(actions)
        return shm.obs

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

    def render_spatial_audio_all(
        self,
        *,
        camera_idx: int = 0,
        sample_rate: int = 48_000,
        num_samples: int = 1024,
    ) -> list[dict[str, Any]]:
        """Render 4D BVH-occluded stereo acoustic frames for all `batch_size` environments."""
        client, vec_id = self._ensure_session()
        rep = client.call(
            "env.vec_spatial_audio",
            {
                "vec_id": vec_id,
                "camera_idx": int(camera_idx),
                "sample_rate": int(sample_rate),
                "num_samples": int(num_samples),
            },
        )
        return list(rep.get("frames", []))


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
    left_offset = (-half, 0.0, 0.0) if mount_link is not None else None
    right_offset = (half, 0.0, 0.0) if mount_link is not None else None
    left = EnvCamera(
        name=f"{name_prefix}_left",
        eye=(e[0] - half * rx, e[1], e[2] - half * rz),
        target=(t[0] - half * rx, t[1], t[2] - half * rz),
        width=width,
        height=height,
        fov_y_deg=fov_y_deg,
        mount_link=mount_link,
        mount_offset=left_offset,
    )
    right = EnvCamera(
        name=f"{name_prefix}_right",
        eye=(e[0] + half * rx, e[1], e[2] + half * rz),
        target=(t[0] + half * rx, t[1], t[2] + half * rz),
        width=width,
        height=height,
        fov_y_deg=fov_y_deg,
        mount_link=mount_link,
        mount_offset=right_offset,
    )
    return left, right

