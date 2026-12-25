"""Pure runtime closed-loop Physical AI environments (`gpy.env`).

Scene and physics schema live exclusively in `gpy.World` (Layer-1 `.gauge` IR).
Instantiate environments via `world.to_env(...)` or `world.to_vec_env(...)`, which lower
the canonical `.gauge` world directly on the persistent `gauge worker` (`env.create_from_world`
and `env.vec_create_from_world`).
"""

from __future__ import annotations

import mmap
import struct
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .glb import Vec3, _vec3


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
    """Deterministic seed-sampled domain randomization ranges for `GaugeEnv` & `World.export_dataset`."""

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


@dataclass
class GaugeEnv:
    """Closed-loop interactive physical environment (`reset` / `step`) backed by `gauge worker`.

    Created from a canonical `gpy.World` via `world.to_env(...)` (`env.create_from_world`).
    """

    world_doc: str
    seed: int = 0
    render_aovs: bool = False
    action_mode: str | dict[str, Any] = "torque"
    geode: str = "auto"
    glint: str = "off"
    sequence: str | None = None
    name: str | None = None
    metres_per_frame_height: float | None = None
    project_dir: Path | None = None
    _worker_client: Any = field(default=None, init=False, repr=False)
    _worker_env_id: str | None = field(default=None, init=False, repr=False)
    _dof: int = field(default=0, init=False)
    _initial_obs: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _geode_meta: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _glint_meta: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _finalizer_state: list[Any] = field(default_factory=lambda: [None, None], init=False, repr=False)
    _finalizer: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self._finalizer = weakref.finalize(self, _finalize_env_session, self._finalizer_state)

    @property
    def handle(self) -> str | None:
        return self._worker_env_id

    @property
    def dof(self) -> int:
        return self._dof

    @property
    def initial_obs(self) -> dict[str, Any] | None:
        return self._initial_obs

    @property
    def geode_meta(self) -> dict[str, Any] | None:
        return self._geode_meta

    @property
    def glint_meta(self) -> dict[str, Any] | None:
        return self._glint_meta

    def __enter__(self) -> GaugeEnv:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the resident `SimEnv` session held inside `gauge worker`."""
        _finalize_env_session(self._finalizer_state)
        self._worker_client = None
        self._worker_env_id = None

    def build_create_params(self) -> dict[str, Any]:
        """Compile the `env.create_from_world` RPC parameter payload without spawning a worker."""
        params: dict[str, Any] = {
            "doc": self.world_doc,
            "seed": int(self.seed),
            "render_aovs": bool(self.render_aovs),
            "action_mode": self.action_mode,
            "geode": str(self.geode),
            "glint": str(self.glint),
        }
        if self.sequence is not None:
            params["sequence"] = str(self.sequence)
        if self.name is not None:
            params["name"] = str(self.name)
        if self.metres_per_frame_height is not None:
            params["metres_per_frame_height"] = float(self.metres_per_frame_height)
        return params

    def _ensure_session(self) -> tuple[Any, str]:
        if self._worker_client is not None and self._worker_env_id is not None:
            return self._worker_client, self._worker_env_id
        from . import _worker
        from .glb import _find_gauge_bin

        client = _worker.get_worker(
            self.project_dir,
            locate_gauge=_find_gauge_bin,
            match_dir=False,
        )
        if client is None:
            raise RuntimeError("GaugeEnv requires an available `gauge` worker binary")
        created = client.call("env.create_from_world", self.build_create_params())
        env_id = str(created.get("env_id") or created["handle"])
        self._worker_client = client
        self._worker_env_id = env_id
        self._dof = int(created.get("dof", 0))
        self._initial_obs = created.get("obs")
        self._geode_meta = created.get("geode")
        self._glint_meta = created.get("glint")
        self._finalizer_state[0] = client
        self._finalizer_state[1] = env_id
        return client, env_id

    def reset(
        self,
        *,
        seed: int | None = None,
        randomization: DomainRandomization | None = None,
    ) -> dict[str, Any]:
        """Deterministically reset the environment and return the initial observation dict."""
        if seed is not None:
            self.seed = int(seed)
        client, env_id = self._ensure_session()
        params: dict[str, Any] = {
            "env_id": env_id,
            "seed": int(self.seed),
            "render_aovs": bool(self.render_aovs),
        }
        if randomization is not None:
            params["randomization"] = randomization.to_spec()
        rep = client.call("env.reset", params)
        self._initial_obs = rep["obs"]
        return rep["obs"]

    def step(
        self, action: Sequence[float] = ()
    ) -> tuple[dict[str, Any], dict[str, Any], bool]:
        """Apply `action` and return `(obs, metrics, done)` in O(1) via `gauge worker`."""
        client, env_id = self._ensure_session()
        rep = client.call(
            "env.step",
            {
                "env_id": env_id,
                "action": {"values": [float(v) for v in action]},
                "render_aovs": bool(self.render_aovs),
            },
        )
        return rep["obs"], rep["metrics"], bool(rep["done"])

    def real2sim(self, spec: dict[str, Any]) -> dict[str, Any]:
        """Run a ZeroModel/GEODE Real2Sim Bayesian inverse update on this resident `SimEnv`."""
        client, env_id = self._ensure_session()
        return client.call("env.real2sim", {"env_id": env_id, **dict(spec)})

    def render_spatial_audio(
        self,
        *,
        camera_idx: int = 0,
        sample_rate: int = 48_000,
        num_samples: int = 1024,
    ) -> dict[str, Any]:
        """Render a 4D camera-SE(3)-coupled stereo acoustic frame via `gauge-sim` acoustics."""
        client, env_id = self._ensure_session()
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
        client, env_id = self._ensure_session()
        rep = client.call("env.foley_events", {"env_id": env_id})
        return list(rep.get("events", []))

    def render_foley_wav(self, *, output_wav: str | Path | None = None) -> dict[str, Any]:
        """Render accumulated modal foley events to WAV (on disk if `output_wav` is given, else base64)."""
        client, env_id = self._ensure_session()
        params: dict[str, Any] = {"env_id": env_id}
        if output_wav is not None:
            params["output_wav"] = str(Path(output_wav).resolve())
        return client.call("env.render_foley_wav", params)


_VEC_SHM_MAGIC = b"KVSH"
_VEC_SHM_HEADER_FMT = "<4sIIIIIQQQQQ"
_VEC_SHM_HEADER_BYTES = 64


class VecShmViews:
    """Zero-copy shared-memory tensor views (`actions: [B, D] f64`, `obs: [B, S] f64`) for `GaugeVecEnv`.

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
            raise ValueError(f"Invalid Gauge VecShm header: magic={magic!r}, version={version}")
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
            raise RuntimeError("VecShmViews is not attached to an active GaugeVecEnv worker")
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
class GaugeVecEnv:
    """Rayon-parallel batched `VecSimEnv` arena (`B` environments stepped in parallel) over `gauge worker`.

    Created from a canonical `gpy.World` via `world.to_vec_env(num_envs, seed=0, shm=True)`.
    """

    world_doc: str
    num_envs: int = 4
    seed: int = 0
    shm: bool = True
    render_aovs: bool = False
    action_mode: str | dict[str, Any] = "torque"
    geode: str = "auto"
    glint: str = "off"
    sequence: str | None = None
    name: str | None = None
    metres_per_frame_height: float | None = None
    project_dir: Path | None = None
    _worker_client: Any = field(default=None, init=False, repr=False)
    _vec_id: str | None = field(default=None, init=False, repr=False)
    _dof: int = field(default=0, init=False)
    _geode_meta: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _glint_meta: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _shm_views: VecShmViews | None = field(default=None, init=False, repr=False)
    _finalizer_state: list[Any] = field(
        default_factory=lambda: [None, None, None], init=False, repr=False
    )
    _finalizer: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self._finalizer = weakref.finalize(self, _finalize_vec_session, self._finalizer_state)

    @property
    def batch_size(self) -> int:
        return max(1, int(self.num_envs))

    @property
    def handle(self) -> str | None:
        return self._vec_id

    @property
    def dof(self) -> int:
        return self._dof

    @property
    def geode_meta(self) -> dict[str, Any] | None:
        return self._geode_meta

    @property
    def glint_meta(self) -> dict[str, Any] | None:
        return self._glint_meta

    def __enter__(self) -> GaugeVecEnv:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def build_create_params(self) -> dict[str, Any]:
        """Compile the `env.vec_create_from_world` RPC parameter payload without spawning a worker."""
        params: dict[str, Any] = {
            "doc": self.world_doc,
            "num_envs": self.batch_size,
            "seed": int(self.seed),
            "render_aovs": bool(self.render_aovs),
            "action_mode": self.action_mode,
            "geode": str(self.geode),
            "glint": str(self.glint),
            "shm": bool(self.shm),
        }
        if self.sequence is not None:
            params["sequence"] = str(self.sequence)
        if self.name is not None:
            params["name"] = str(self.name)
        if self.metres_per_frame_height is not None:
            params["metres_per_frame_height"] = float(self.metres_per_frame_height)
        return params

    def close(self) -> None:
        _finalize_vec_session(self._finalizer_state)
        self._shm_views = None
        self._worker_client = None
        self._vec_id = None

    def _ensure_session(self) -> tuple[Any, str]:
        if self._worker_client is not None and self._vec_id is not None:
            return self._worker_client, self._vec_id
        from . import _worker
        from .glb import _find_gauge_bin

        client = _worker.get_worker(
            self.project_dir,
            locate_gauge=_find_gauge_bin,
            match_dir=False,
        )
        if client is None:
            raise RuntimeError("GaugeVecEnv requires an available `gauge` worker binary")
        created = client.call("env.vec_create_from_world", self.build_create_params())
        vec_id = str(created.get("vec_id") or created["handle"])
        self._worker_client = client
        self._vec_id = vec_id
        self._dof = int(created.get("dof", 0))
        self._geode_meta = created.get("geode")
        self._glint_meta = created.get("glint")
        self._finalizer_state[0] = client
        self._finalizer_state[1] = vec_id
        shm_meta = created.get("shm")
        if isinstance(shm_meta, dict) and shm_meta.get("path"):
            self._shm_views = VecShmViews(shm_meta["path"], worker_client=client, vec_id=vec_id)
            self._finalizer_state[2] = self._shm_views
        return client, vec_id

    def open_shm(self) -> VecShmViews:
        """Open (or return) the zero-copy `mmap` shared-memory tensor bridge for this arena."""
        client, vec_id = self._ensure_session()
        if self._shm_views is not None and not self._shm_views._closed:
            return self._shm_views
        meta = client.call("env.vec_shm_open", {"vec_id": vec_id})
        self._shm_views = VecShmViews(meta["path"], worker_client=client, vec_id=vec_id)
        self._finalizer_state[2] = self._shm_views
        return self._shm_views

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
        """Reset all `num_envs` environments in parallel and return `list[obs]`."""
        client, vec_id = self._ensure_session()
        seed_list = (
            [int(s) for s in seeds]
            if seeds is not None
            else [int(self.seed) + i for i in range(self.batch_size)]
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
        """Step all `num_envs` environments in parallel and return `[(obs, metrics, done), ...]`."""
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
        """Render 4D BVH-occluded stereo acoustic frames for all `num_envs` environments."""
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


__all__ = [
    "DomainRandomization",
    "GaugeEnv",
    "GaugeVecEnv",
    "VecShmViews",
]
