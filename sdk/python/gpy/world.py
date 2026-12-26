"""An authored 4D world: 3D models, 3D titles, lights, physics, and a camera in one Gauge world frame.

`World` defaults to Gauge's canonical Right-Handed Y-Up SI meter frame (`frame="metric_y_up"`,
`+X` right, `+Y` up, `-Z` forward, in meters), matching glTF 2.0 directly with an identity basis
(no Y/Z flip) and metric scaling. Legacy 2.5D NLE documents (`frame="legacy_y_down"`, `+X` right,
`+Y` down, `+Z` away, in frame heights) remain fully supported with `gauge.glb.gltf_to_world` /
`world_to_gltf` axis conversion and Gauge's projection (`gauge-geom::place::Camera::of`).

- Every object takes the same edits (`offset_se3`, `set_pose`, `set_material_mode`,
  `set_collider`, `set_cloth`, `set_scale`, `parent_to`, `retime`, `hide`), each an edit on top
  of where the object was placed, which `reset_edits()` takes off again.
- `WorldObject.set_collider` and `WorldObject.set_cloth` mirror directly into the bound world's
  declarative Layer-1 `PhysicsSystem` (`world._physics_domains`) so visual objects and `to_env()`
  simulation share one unified declaration with zero duplicate bodies.
- A world is saved as a `project.gauge` the engine renders, beside content-addressed `.glb` files
  (`save`, `load`, `sync_from_project`), or staged as a reviewable proposal (`stage_proposal`).
- `world.matrix_sheet()` says the camera, lights and objects in compact JSON, as
  `gauge world sheet` says them of a saved world.

A camera solved from footage comes in with `WorldCamera.from_track_camera` (`gauge world
track`), and a video's motion layers are measured by `segment_video` (`gauge world segment`).

Every place, move and length this module's public API takes or gives is in the world's spatial
frame (SI meters Y-up for `metric_y_up`, or frame heights Y-down for `legacy_y_down`). Two edges
convert between frames in one place:

- A document's clips write `x` in frame widths (`diag(aspect, 1, 1)` from world units, `aspect`
  the frame's width over its height): `place_in_world` and `place_in_document`, which the SDK
  applies where it writes or reads a clip and nowhere else. A camera's numbers are a lens's
  own as its clip writes them (`CameraKey`: `x` in widths, `z` from where the camera rests);
  its eye in world units is `CameraKey.eye`.
- A `Scene3D` or `.glb` file has glTF's Right-Handed Y-Up axes (`+X` right, `+Y` up, `+Z` toward
  the viewer): `WorldObject.to_world` and `WorldObject.from_world` use identity axes + metric scale
  in `metric_y_up`, and `gauge.glb.gltf_to_world` / `world_to_gltf` in `legacy_y_down`.
"""

from __future__ import annotations

import bisect
import copy
import functools
import hashlib
import json
import math
import os
import re
import secrets
import struct
import tempfile
import warnings
import weakref
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence

_SAFE_OBJ_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _validate_object_id(oid: str) -> str:
    if not isinstance(oid, str) or not _SAFE_OBJ_ID_RE.match(oid) or ".." in oid:
        raise ValueError(
            f"invalid object id `{oid!r}` (must match [A-Za-z0-9][A-Za-z0-9._-]{{0,63}} without '..')"
        )
    return oid


def _compose_direct(delta: SE3, base: SE3) -> SE3:
    """Object-centered direct-product composition in $SO(3) \\times \\mathbb{R}^3$:
    `R_eff = delta.R @ base.R`, `t_eff = base.t + delta.t`."""
    R = _mat3_mul(delta.R, base.R)
    return SE3(
        R=((R[0][0], R[0][1], R[0][2]), (R[1][0], R[1][1], R[1][2]), (R[2][0], R[2][1], R[2][2])),
        t=(base.t[0] + delta.t[0], base.t[1] + delta.t[1], base.t[2] + delta.t[2]),
    )


def _unwrap_deg(prev: float, cur: float) -> float:
    """Unwrap an angle in degrees relative to `prev` so keyframe interpolation never jumps 360°."""
    diff = (cur - prev + 180.0) % 360.0 - 180.0
    return prev + diff


def _continue_deg(prev: float, cur: float) -> float:
    """`cur` as the next key after `prev`: unwrapped only when it is more than a half turn away.

    An angle already within a half turn is kept as it is, so a half-turn step (which could
    unwrap either way) is written the same way every time it is read back and written again.
    """
    return cur if abs(cur - prev) <= 180.0 else _unwrap_deg(prev, cur)


try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

from . import contract as _contract
from .glb import Scene3D, gltf_to_world, read_glb, world_to_gltf
from .project import (
    FLICKS_PER_SECOND,
    DocumentError,
    GaugeError,
    Project,
    _clean_f32_num,
    _coerce_fluid_advection_spec,
    _coerce_fluid_multiphase_spec,
    _coerce_fluid_turbulence_spec,
    _coerce_mpm_integrator_spec,
    _coerce_role,
    _extract_world_extras_from_lines,
    _find_gauge_bin,
    _fmt_num,
    _is_document,
    _gauge_ran,
    _KeyedText,
    _light_rigs,
    _normalize_annotation_interp,
    _normalize_annotation_origin,
    _normalize_annotation_value,
    _normalize_atomic_graph_value,
    _normalize_frame_name,
    _normalize_output_dict,
    _normalize_physics_dict,
    _read_document_lenient,
    _role_unsaid,
    _scan_gauge_ids,
    _spoken_for,
    _world_num,
    world_lines,
)


def _fmt_compact_float(v: float, decimals: int = 5) -> str:
    """Format a finite float compactly with no `-0` or trailing zeros."""
    fv = float(v)
    if not math.isfinite(fv):
        raise ValueError(f"non-finite float value: {v!r}")
    rv = round(fv, decimals)
    if abs(rv) < 0.5 * (10.0 ** (-decimals)):
        return "0"
    if abs(rv - round(rv)) < 1e-9:
        return str(int(round(rv)))
    return f"{rv:.{decimals}f}".rstrip("0").rstrip(".")


def _parse_sh_coeffs_text(text: str) -> list[float] | None:
    """Parse 27 comma/whitespace-separated finite Order-2 SH coefficients `[r0..r8, g0..g8, b0..b8]`."""
    parts = [tok for tok in re.split(r"[,\s]+", text.strip()) if tok]
    if len(parts) != 27:
        return None
    out: list[float] = []
    for tok in parts:
        try:
            fv = float(tok)
        except ValueError:
            return None
        if not math.isfinite(fv):
            return None
        out.append(fv)
    return out


def _normalize_sh_coeffs(raw: Any) -> list[float] | None:
    """Normalize a 27-float list, 3x9 RGB matrix, or comma-separated string into 27 finite floats."""
    if raw is None:
        return None
    if isinstance(raw, str):
        return _parse_sh_coeffs_text(raw)
    if isinstance(raw, (list, tuple)):
        if len(raw) == 3 and all(isinstance(row, (list, tuple)) and len(row) == 9 for row in raw):
            flat = [float(v) for row in raw for v in row]
        elif len(raw) == 27:
            flat = [float(v) for v in raw]
        else:
            return None
        return flat if all(math.isfinite(v) for v in flat) else None
    return None


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write `data` to `path` via a sibling temp file + `os.replace` so readers never see partial files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Created with the usual permissions (the process umask applies), as a plain write gives.
    tmp_name = str(path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp")
    fd = os.open(tmp_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o666)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


# Clip id of a world of before's anchor: one disabled mesh clip whose `.glb` held what a
# document now says in its sequence's `world` block. The engine still reads one, so no world
# object may take the id.
WORLD_META_ID = "world_meta"


@functools.lru_cache(maxsize=4)
def _doc_rate(doc_text: str, sequence: str) -> float:
    """The frame rate a document's sequence says (kept for the last few texts: a save that
    changes nothing asks about the same one again)."""
    return float(_parse_gauge_doc(doc_text, target_sequence=sequence)["rate"])


def _is_anchor_id(clip_id: str) -> bool:
    """Whether a clip id is the world anchor's: `world_meta`, or `world_meta_<n>` where a
    document has deleted that id and so never gives it out again."""
    head, _, count = clip_id.partition(WORLD_META_ID + "_")
    return clip_id == WORLD_META_ID or (head == "" and count.isascii() and count.isdigit())



def _world_x(doc_x: float, aspect: float) -> float:
    """A clip's `x` (in widths of the frame, the `.gauge` gauge) as the world has it, in
    heights. This and [`_document_x`] are the one place the SDK turns one into the other;
    `y` and `z` count heights in both."""
    return float(doc_x) * aspect


def _document_x(world_x: float, aspect: float) -> float:
    """A world's `x` (in heights) as a clip writes it, in widths of the frame."""
    return float(world_x) / max(aspect, 1e-9)


def place_in_world(doc: Sequence[float], aspect: float) -> Vec3:
    """A place as a clip writes it (`x` in widths, `y` and `z` in heights) in the world's
    isotropic frame, every number in heights: `gauge_model::world::place_in_world`."""
    return (_world_x(doc[0], aspect), float(doc[1]), float(doc[2]))


def place_in_document(world: Sequence[float], aspect: float) -> Vec3:
    """A place of the world as a clip writes it: the inverse of [`place_in_world`]."""
    return (_document_x(world[0], aspect), float(world[1]), float(world[2]))


def _rz(value: float, digits: int) -> float:
    """`value` rounded to `digits` decimals, with negative zero written as zero."""
    r = round(float(value), digits)
    return 0.0 if r == 0.0 else r


def _frame_of(t: float, fps: float) -> int:
    """The frame the engine puts a time on: the nearest one, a half going to the later frame."""
    return int(math.floor(float(t) * float(fps) + 0.5))


# `(path, size, modification time) -> hash12`: an asset file is read once, not on every save.
_FILE_HASHES: dict[tuple[str, int, int], str] = {}
# `(key) -> (middle, size, tall)` of the rest box a `.glb` fits into.
_FITS: dict[tuple[Any, ...], tuple[Vec3, Vec3, float]] = {}


def _glb_rest_fit(glb_bytes: bytes | None, glb_path: Path | None) -> tuple[Vec3, Vec3, float]:
    """Return `(middle, size, tall)` for a `.glb` buffer or file path, cached by content/stat."""
    if glb_bytes is not None:
        key: tuple[Any, ...] = ("bytes", hashlib.sha256(glb_bytes).hexdigest(), len(glb_bytes))
        source: Path | bytes = glb_bytes
    elif glb_path is not None and glb_path.is_file():
        info = glb_path.stat()
        key = (str(glb_path), info.st_size, info.st_mtime_ns)
        source = glb_path
    else:
        raise ValueError("no `.glb` file or bytes available to inspect bounds")
    known = _FITS.get(key)
    if known is None:
        least, most = read_glb(source).rest_bounds()
        size: Vec3 = (most[0] - least[0], most[1] - least[1], most[2] - least[2])
        tall = size[1] if size[1] > 1e-12 else max(size[0], size[2], 1e-12)
        middle: Vec3 = ((least[0] + most[0]) * 0.5, (least[1] + most[1]) * 0.5, (least[2] + most[2]) * 0.5)
        known = (middle, size, tall)
        if len(_FITS) >= 4096:
            _FITS.clear()
        _FITS[key] = known
    return known


def _file_hash12(path: Path) -> str:
    """First 12 hex digits of the SHA-256 of a file's bytes."""
    path = Path(path)
    info = path.stat()
    key = (str(path), info.st_size, info.st_mtime_ns)
    known = _FILE_HASHES.get(key)
    if known is None:
        known = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        if len(_FILE_HASHES) >= 4096:
            _FILE_HASHES.clear()
        _FILE_HASHES[key] = known
    return known


GAUGE_RESTING_FOV_DEG: float = 40.0
GAUGE_REST_DIST: float = 0.5 / math.tan(math.radians(GAUGE_RESTING_FOV_DEG) * 0.5)

Vec3 = tuple[float, float, float]


def _require_numpy() -> None:
    if np is None:
        raise RuntimeError("`gauge.world.segment_video` requires `numpy`")


# ---------------------------------------------------------------------------
# SE(3) Lie group in Gauge's canonical world coordinates (+X right, +Y down, +Z away)
# ---------------------------------------------------------------------------


def _rot_x(rad: float) -> list[list[float]]:
    c, s = math.cos(rad), math.sin(rad)
    return [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]


def _rot_y(rad: float) -> list[list[float]]:
    c, s = math.cos(rad), math.sin(rad)
    return [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]


def _rot_z(rad: float) -> list[list[float]]:
    c, s = math.cos(rad), math.sin(rad)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def _mat3_mul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    # Written out: this is most of what reading or writing a pose costs. Each sum starts at
    # `0.0` and adds left to right, which is bit for bit what `sum()` gave before Python 3.12
    # (the sign of a zero too); from 3.12 `sum()` compensates its rounding, so this form is
    # also the one that gives the same poses on every interpreter.
    (a0, a1, a2), (b0, b1, b2) = a, b
    return [
        [
            0.0 + r[0] * b0[0] + r[1] * b1[0] + r[2] * b2[0],
            0.0 + r[0] * b0[1] + r[1] * b1[1] + r[2] * b2[1],
            0.0 + r[0] * b0[2] + r[1] * b1[2] + r[2] * b2[2],
        ]
        for r in (a0, a1, a2)
    ]


def _mat3_vec(a: Sequence[Sequence[float]], v: Sequence[float]) -> Vec3:
    return (
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    )


def _mat3_t(a: Sequence[Sequence[float]]) -> list[list[float]]:
    return [[a[c][r] for c in range(3)] for r in range(3)]


def _skew(w: Sequence[float]) -> list[list[float]]:
    return [
        [0.0, -w[2], w[1]],
        [w[2], 0.0, -w[0]],
        [-w[1], w[0], 0.0],
    ]


# The three numbers a turn by an angle `th` is written with, and the one its inverse needs,
# each as accurate as a float is at every angle. Written as they stand in a textbook
# (`(1 - cos th) / th^2`, `(th - sin th) / th^3`, `(1 - (th/2) cot(th/2)) / th^2`) they take
# the difference of two nearly equal numbers at a small angle and lose most of their digits:
# so the first is written as a square, which has no difference in it, and the other two are
# summed as series below half a radian, to as many terms as are exact to the last digit there.
# `gauge-geom`'s `lie.rs` does the same.
def _sinc(th2: float) -> float:
    """`sin(th) / th`."""
    if th2 < 1e-10:
        return 1.0 - th2 / 6.0 + (th2 * th2) / 120.0
    th = math.sqrt(th2)
    return math.sin(th) / th


def _cosc(th2: float) -> float:
    """`(1 - cos(th)) / th^2`, as `2 sin^2(th/2) / th^2`."""
    if th2 < 1e-10:
        return 0.5 - th2 / 24.0 + (th2 * th2) / 720.0
    half = 0.5 * math.sqrt(th2)
    s = math.sin(half) / half
    return 0.5 * s * s


def _sincc(th2: float) -> float:
    """`(th - sin(th)) / th^3`."""
    if th2 < 0.25:
        return 1.0 / 6.0 + th2 * (
            -1.0 / 120.0 + th2 * (1.0 / 5040.0 + th2 * (-1.0 / 362880.0 + th2 * (1.0 / 39916800.0 - th2 / 6227020800.0)))
        )
    th = math.sqrt(th2)
    return (th - math.sin(th)) / (th2 * th)


def _cotc(th2: float) -> float:
    """`(1 - (th/2) cot(th/2)) / th^2`."""
    if th2 < 0.25:
        h2 = 0.25 * th2
        return 1.0 / 12.0 + h2 * (
            1.0 / 180.0
            + h2
            * (
                1.0 / 1890.0
                + h2
                * (
                    1.0 / 18900.0
                    + h2
                    * (
                        1.0 / 187110.0
                        + h2 * (691.0 / 1277025750.0 + h2 * (1.0 / 18243225.0 + h2 * (3617.0 / 651283132500.0)))
                    )
                )
            )
        )
    half = 0.5 * math.sqrt(th2)
    return (1.0 - half * math.cos(half) / math.sin(half)) / th2


def _so3_exp(omega: Sequence[float]) -> list[list[float]]:
    wx, wy, wz = float(omega[0]), float(omega[1]), float(omega[2])
    th2 = wx * wx + wy * wy + wz * wz
    a = _sinc(th2)
    b = _cosc(th2)
    K = _skew((wx, wy, wz))
    K2 = _mat3_mul(K, K)
    return [
        [(1.0 if r == c else 0.0) + a * K[r][c] + b * K2[r][c] for c in range(3)]
        for r in range(3)
    ]


def _so3_log(R: Sequence[Sequence[float]]) -> Vec3:
    """The turn `R` is, as its axis times its angle, of at most half a turn.

    Read from the quaternion of `R`, whose angle is an arctangent of two lengths: exact at
    every angle, where the arccosine of the trace loses half its digits near no turn and
    near half a turn. `gauge-geom`'s `Quat::log` reads it the same way.
    """
    qx, qy, qz, qw = _mat3_to_quat_xyzw(R)
    if abs(qw) < 1e-12:
        qw = 0.0
        for c in (qx, qy, qz):
            if abs(c) > 1e-9:
                if c < 0.0:
                    qx, qy, qz = -qx, -qy, -qz
                break
    elif qw < 0.0:
        qx, qy, qz, qw = -qx, -qy, -qz, -qw
    vlen = math.sqrt(qx * qx + qy * qy + qz * qz)
    if vlen < 1e-10:
        ratio = vlen / qw
        s = 2.0 / qw * (1.0 - ratio * ratio / 3.0)
    else:
        s = 2.0 * math.atan2(vlen, qw) / vlen
    return (qx * s, qy * s, qz * s)


def _mat3_to_quat_xyzw(R: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    """Shepperd's numerically stable rotation matrix -> unit quaternion `(qx, qy, qz, qw)`."""
    m00, m01, m02 = R[0][0], R[0][1], R[0][2]
    m10, m11, m12 = R[1][0], R[1][1], R[1][2]
    m20, m21, m22 = R[2][0], R[2][1], R[2][2]
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(max(tr + 1.0, 1e-18)) * 2.0
        qx, qy, qz, qw = (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(max(1.0 + m00 - m11 - m22, 1e-18)) * 2.0
        qx, qy, qz, qw = 0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s
    elif m11 > m22:
        s = math.sqrt(max(1.0 + m11 - m00 - m22, 1e-18)) * 2.0
        qx, qy, qz, qw = (m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s
    else:
        s = math.sqrt(max(1.0 + m22 - m00 - m11, 1e-18)) * 2.0
        qx, qy, qz, qw = (m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n <= 1e-15:
        return (0.0, 0.0, 0.0, 1.0)
    return (qx / n, qy / n, qz / n, qw / n)


def _quat_xyzw_to_mat3(q: Sequence[float]) -> list[list[float]]:
    qx, qy, qz, qw = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n <= 1e-15:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ]


@dataclass(frozen=True)
class SE3:
    """Rigid transformation `(R, t) ∈ SE(3)` in Gauge's canonical normalized world space.

    Axes: `+X` right, `+Y` down, `+Z` away from viewer (units of frame height `H = 1.0`).
    Matches `gauge-geom::lie::Se3` and `gauge-compose` `lifted()` Euler factorization
    `R = Ry(ry) * Rx(rx) * Rz(rz)`.

    This arithmetic stays in Python on purpose, though the engine does the SDK's heavy
    computing: one pose takes microseconds here, and asking `gauge` for it means starting a
    process (about 15 ms), thousands of times slower. A script composes, inverts and
    interpolates poses one at a time as it steers a world, so they are worked out where the
    script runs.
    """

    R: tuple[Vec3, Vec3, Vec3] = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )
    t: Vec3 = (0.0, 0.0, 0.0)

    @classmethod
    def identity(cls) -> SE3:
        return cls()

    @classmethod
    def from_translation(cls, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> SE3:
        return cls(t=(float(dx), float(dy), float(dz)))

    @classmethod
    def from_gauge_euler_deg(
        cls,
        rx: float = 0.0,
        ry: float = 0.0,
        rz: float = 0.0,
        t: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> SE3:
        """Build `SE3` matching Gauge's exact `Ry(ry) * Rx(rx) * Rz(rz)` convention."""
        R = _mat3_mul(_mat3_mul(_rot_y(math.radians(ry)), _rot_x(math.radians(rx))), _rot_z(math.radians(rz)))
        return cls(
            R=((R[0][0], R[0][1], R[0][2]), (R[1][0], R[1][1], R[1][2]), (R[2][0], R[2][1], R[2][2])),
            t=(float(t[0]), float(t[1]), float(t[2])),
        )

    @classmethod
    def from_quat_xyzw(cls, q: Sequence[float], t: Sequence[float] = (0.0, 0.0, 0.0)) -> SE3:
        R = _quat_xyzw_to_mat3(q)
        return cls(
            R=((R[0][0], R[0][1], R[0][2]), (R[1][0], R[1][1], R[1][2]), (R[2][0], R[2][1], R[2][2])),
            t=(float(t[0]), float(t[1]), float(t[2])),
        )

    @classmethod
    def from_matrix4(cls, m: Sequence[Sequence[float]]) -> SE3:
        return cls(
            R=(
                (float(m[0][0]), float(m[0][1]), float(m[0][2])),
                (float(m[1][0]), float(m[1][1]), float(m[1][2])),
                (float(m[2][0]), float(m[2][1]), float(m[2][2])),
            ),
            t=(float(m[0][3]), float(m[1][3]), float(m[2][3])),
        )

    def compose(self, other: SE3) -> SE3:
        R = _mat3_mul(self.R, other.R)
        rt = _mat3_vec(self.R, other.t)
        return SE3(
            R=((R[0][0], R[0][1], R[0][2]), (R[1][0], R[1][1], R[1][2]), (R[2][0], R[2][1], R[2][2])),
            t=(self.t[0] + rt[0], self.t[1] + rt[1], self.t[2] + rt[2]),
        )

    def __matmul__(self, other: SE3) -> SE3:
        return self.compose(other)

    def inverse(self) -> SE3:
        Rt = _mat3_t(self.R)
        nt = _mat3_vec(Rt, (-self.t[0], -self.t[1], -self.t[2]))
        return SE3(
            R=((Rt[0][0], Rt[0][1], Rt[0][2]), (Rt[1][0], Rt[1][1], Rt[1][2]), (Rt[2][0], Rt[2][1], Rt[2][2])),
            t=nt,
        )

    def transform_point(self, p: Sequence[float]) -> Vec3:
        rp = _mat3_vec(self.R, p)
        return (rp[0] + self.t[0], rp[1] + self.t[1], rp[2] + self.t[2])

    def transform_vec(self, v: Sequence[float]) -> Vec3:
        return _mat3_vec(self.R, v)

    def to_matrix4(self) -> list[list[float]]:
        return [
            [self.R[0][0], self.R[0][1], self.R[0][2], self.t[0]],
            [self.R[1][0], self.R[1][1], self.R[1][2], self.t[1]],
            [self.R[2][0], self.R[2][1], self.R[2][2], self.t[2]],
            [0.0, 0.0, 0.0, 1.0],
        ]

    def to_gauge_euler_deg(self) -> Vec3:
        """Extract `(rx, ry, rz)` in degrees matching `R = Ry(ry) * Rx(rx) * Rz(rz)`."""
        # The tilt from its sine and its cosine both, which is exact close to the pole, where the
        # arcsine of the sine alone has lost half its digits.
        cos_rx = math.hypot(self.R[1][0], self.R[1][1])
        length = math.hypot(cos_rx, self.R[1][2])
        if cos_rx <= 1e-14 * length:
            rx = math.copysign(0.5 * math.pi, -self.R[1][2])
        else:
            rx = math.atan2(-self.R[1][2], cos_rx)
        if cos_rx <= 1e-7 * length:
            # At the pole pan and roll turn about one axis, and the pan is given all of it.
            # So it is this close to the pole too, where which of the two a turn is would
            # hang on what rounding left of the matrix: the turn read back is then off by as
            # much as the tilt is short of the pole, which is under 6e-6 of a degree.
            # `gauge-geom`'s `Quat::to_euler_yxz_deg` draws the same line.
            ry = math.atan2(-self.R[2][0], self.R[0][0])
            return (math.degrees(rx), math.degrees(ry), 0.0)
        ry = math.atan2(self.R[0][2], self.R[2][2])
        # The roll is what is left of the turn once the tilt and the pan are undone, so the
        # three together are the turn to the last digit: near the pole the pan alone is not
        # known that well, and the roll makes up what it is off by.
        sin_ry, cos_ry = math.sin(ry), math.cos(ry)
        rz = (
            math.atan2(
                math.cos(rx) * self.R[1][0] + math.sin(rx) * (sin_ry * self.R[0][0] + cos_ry * self.R[2][0]),
                cos_ry * self.R[0][0] - sin_ry * self.R[2][0],
            )
            + 0.0
        )
        return (math.degrees(rx), math.degrees(ry), math.degrees(rz))

    def to_quat_xyzw(self) -> tuple[float, float, float, float]:
        return _mat3_to_quat_xyzw(self.R)

    def to_gltf_quat_xyzw(self) -> tuple[float, float, float, float]:
        """Exact conjugate `C * R * C` into glTF Y-up (`C = diag(1, -1, -1)`)."""
        qx, qy, qz, qw = self.to_quat_xyzw()
        return (qx, -qy, -qz, qw)

    def is_identity(self, tol: float = 1e-7) -> bool:
        if max(abs(self.t[0]), abs(self.t[1]), abs(self.t[2])) > tol:
            return False
        for r in range(3):
            for c in range(3):
                target = 1.0 if r == c else 0.0
                if abs(self.R[r][c] - target) > tol:
                    return False
        return True

    @classmethod
    def exp(cls, omega: Sequence[float], v: Sequence[float]) -> SE3:
        """Closed-form Lie exponential `exp: se(3) -> SE(3)`."""
        wx, wy, wz = float(omega[0]), float(omega[1]), float(omega[2])
        th2 = wx * wx + wy * wy + wz * wz
        R = _so3_exp((wx, wy, wz))
        c1 = _cosc(th2)
        c2 = _sincc(th2)
        K = _skew((wx, wy, wz))
        K2 = _mat3_mul(K, K)
        V = [[(1.0 if r == c else 0.0) + c1 * K[r][c] + c2 * K2[r][c] for c in range(3)] for r in range(3)]
        t = _mat3_vec(V, v)
        return cls(
            R=((R[0][0], R[0][1], R[0][2]), (R[1][0], R[1][1], R[1][2]), (R[2][0], R[2][1], R[2][2])),
            t=t,
        )

    def log(self) -> tuple[Vec3, Vec3]:
        """Closed-form Lie logarithm `log: SE(3) -> se(3)` returning `(omega, v)`."""
        omega = _so3_log(self.R)
        wx, wy, wz = omega
        th2 = wx * wx + wy * wy + wz * wz
        c2 = _cotc(th2)
        K = _skew(omega)
        K2 = _mat3_mul(K, K)
        Vinv = [[(1.0 if r == c else 0.0) - 0.5 * K[r][c] + c2 * K2[r][c] for c in range(3)] for r in range(3)]
        v = _mat3_vec(Vinv, self.t)
        return (omega, v)

    def interpolate(self, other: SE3, alpha: float) -> SE3:
        """Shortest geodesic interpolation on SE(3): `self @ exp(alpha * log(self^-1 @ other))`."""
        a = max(0.0, min(1.0, float(alpha)))
        if a <= 0.0:
            return self
        if a >= 1.0:
            return other
        rel = self.inverse().compose(other)
        omega, v = rel.log()
        step = SE3.exp((omega[0] * a, omega[1] * a, omega[2] * a), (v[0] * a, v[1] * a, v[2] * a))
        return self.compose(step)

    def to_rigid_pose_dict(self) -> dict[str, Any]:
        return {
            "r": [[self.R[r][c] for c in range(3)] for r in range(3)],
            "t": [self.t[0], self.t[1], self.t[2]],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SE3:
        t = d.get("t", [0.0, 0.0, 0.0])
        if "q" in d:
            return cls.from_quat_xyzw(d["q"], t)
        eu = d.get("euler_deg", [0.0, 0.0, 0.0])
        return cls.from_gauge_euler_deg(eu[0], eu[1], eu[2], t)


def _canon_euler(pose: SE3) -> Vec3:
    """Gauge Euler degrees of `pose` at 5 decimals, chosen so they read back as themselves.

    Rounding and gimbal lock (`rx = +-90`, where only `ry -+ rz` is defined) can make
    `euler -> R -> euler` land on a different triple; repeating it reaches one that stays put.
    """
    e = tuple(_rz(v, 5) for v in pose.to_gauge_euler_deg())
    for _ in range(6):
        nxt = tuple(_rz(v, 5) for v in SE3.from_gauge_euler_deg(e[0], e[1], e[2]).to_gauge_euler_deg())
        if nxt == e:
            break
        e = nxt
    # -180 and 180 are one angle; which of them comes out of a matrix is noise.
    return tuple(180.0 if v == -180.0 else v for v in e)  # type: ignore[return-value]


def _canon_pose_dict(pose: SE3) -> dict[str, Any]:
    """A pose as a world's files hold one: its move `t` at 6 decimals, its turn as `euler_deg`
    at 5 and as the quaternion `q` (x, y, z, w) at 7. Writing, reading and writing again gives
    the same dict; `q` is the quaternion of the rounded Euler triple, so the three fields
    always describe one rotation.
    """
    e = _canon_euler(pose)
    q = SE3.from_gauge_euler_deg(e[0], e[1], e[2]).to_quat_xyzw()
    return {
        "t": [_rz(pose.t[0], 6), _rz(pose.t[1], 6), _rz(pose.t[2], 6)],
        "euler_deg": [e[0], e[1], e[2]],
        "q": [_rz(v, 7) for v in q],
    }


def _pose_from_canon(d: dict[str, Any]) -> SE3:
    """Read a pose dict written by `_canon_pose_dict`, or one with only `t` and `q`."""
    if "euler_deg" in d:
        eu = d["euler_deg"]
        return SE3.from_gauge_euler_deg(float(eu[0]), float(eu[1]), float(eu[2]), d.get("t", [0.0, 0.0, 0.0]))
    return SE3.from_dict(d)


def _canon_pose(pose: SE3) -> SE3:
    return _pose_from_canon(_canon_pose_dict(pose))


def _canon_track(track: Sequence[tuple[float, SE3]]) -> list[list[Any]]:
    """A track as a `.glb` records it: key times as they are (a rounded time would slide a key
    off its frame), poses in canonical form."""
    return [[float(t) + 0.0, _canon_pose_dict(p)] for t, p in track]


def _track_from_canon(raw: Any) -> list[tuple[float, SE3]]:
    return [(float(t), _pose_from_canon(d)) for t, d in raw]


def _mat3_inv(a: Sequence[Sequence[float]]) -> list[list[float]]:
    """The inverse of an invertible 3x3 matrix."""
    (a0, a1, a2), (b0, b1, b2), (c0, c1, c2) = a
    co = [
        [b1 * c2 - b2 * c1, a2 * c1 - a1 * c2, a1 * b2 - a2 * b1],
        [b2 * c0 - b0 * c2, a0 * c2 - a2 * c0, a2 * b0 - a0 * b2],
        [b0 * c1 - b1 * c0, a1 * c0 - a0 * c1, a0 * b1 - a1 * b0],
    ]
    det = a0 * co[0][0] + a1 * co[1][0] + a2 * co[2][0]
    return [[v / det for v in row] for row in co]


def _said_of_local(local: SE3, across: Sequence[Sequence[float]], roll: float) -> SE3:
    """The pose a child's clip says, for its pose `local` in its parent's frame.

    The engine takes a child's place with its parents otherwise than the world composes it, by
    `across`: the place a child says is `across` of where it is in its parent's frame
    ([`World._carry_frame`]). A parent's `scale` moves a child farther across the frame but
    not in depth, and a mesh on one path is moved through each parent in turn
    (`gauge_geom::place::Rigid`). A title (any clip but a mesh that holds a rigid pose) is turned
    in depth by its own `rotate_x` and `rotate_y` before its parents' `rotation` (`roll`, in
    degrees) turns it on the frame: so it says its turn seen from a frame turned back by `roll`.
    The inverse of [`_local_of_said`]."""
    R = local.R
    if roll:
        turn = _rot_z(math.radians(roll))
        R = _mat3_mul(_mat3_mul(turn, R), _mat3_t(turn))
    return SE3(R=tuple(tuple(row) for row in R), t=_mat3_vec(_mat3_inv(across), local.t))


def _local_of_said(said: SE3, across: Sequence[Sequence[float]], roll: float) -> SE3:
    """Where the pose a child's clip says puts it in its parent's frame: [`_said_of_local`]
    undone."""
    R = said.R
    if roll:
        turn = _rot_z(math.radians(roll))
        R = _mat3_mul(_mat3_mul(_mat3_t(turn), R), turn)
    return SE3(R=tuple(tuple(row) for row in R), t=_mat3_vec(across, said.t))


# ---------------------------------------------------------------------------
# Exact Gauge Camera Key & WorldCamera
# ---------------------------------------------------------------------------


def _lens_eye_in_world(x: float, y: float, z: float, aspect: float) -> Vec3:
    """Where a camera clip's `x y z` put its eye in the world: `x` counts frame widths and `z`
    how far the camera has come from where it rests, `GAUGE_REST_DIST` in front of the frame.
    This and [`_world_eye_in_lens`] are the one place a camera's numbers become a place."""
    return (_world_x(x, aspect), float(y), float(z) - GAUGE_REST_DIST)


def _world_eye_in_lens(eye: Sequence[float], aspect: float) -> Vec3:
    """A camera's eye in the world as its clip writes it: the inverse of [`_lens_eye_in_world`]."""
    return (_document_x(eye[0], aspect), float(eye[1]), float(eye[2]) + GAUGE_REST_DIST)


@dataclass
class CameraKey:
    """One camera keyframe matching Gauge's `gen=camera@1` (`gauge-geom::place::Lens`).

    Its numbers are a lens's own, as a camera clip writes them, and not a place in the world:
    `x` in frame widths, `y` in frame heights, `z` in frame heights from where the camera rests
    (`GAUGE_REST_DIST` in front of the frame, at world `z = -GAUGE_REST_DIST`), `pan`, `tilt` and
    `roll` in degrees, and `fov` the vertical field of view in degrees. They are kept so because
    a world writes them into its camera clip and its `world` block as they are, and a script
    that builds a key from numbers keeps writing the same document. Where the eye is in the
    world's own units (frame heights each way) is `eye(aspect)` and `to_se3(aspect)`, and a key
    is made from such a place with `from_eye` and `from_se3`; `aspect` is the frame's width over
    its height, and these are the one place it and `GAUGE_REST_DIST` come in."""

    t: float = 0.0
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    pan: float = 0.0
    tilt: float = 0.0
    roll: float = 0.0
    fov: float = GAUGE_RESTING_FOV_DEG
    # How each number eases on from this key, by its name, where its document says other than
    # a straight line (`{"x": "ease-in"}`): written back as it was read. It is the document's
    # word for the engine, and `WorldCamera.at` does not read it.
    easing: dict[str, str] | None = field(default=None, compare=False, repr=False)

    def eye(self, aspect: float) -> Vec3:
        """Where this key puts the camera's eye in the world, in world units (frame heights
        each way, `+X` right, `+Y` down, `+Z` away), on a frame `aspect` widths to a height."""
        return _lens_eye_in_world(self.x, self.y, self.z, aspect)

    @classmethod
    def from_eye(
        cls,
        eye: Sequence[float],
        aspect: float,
        *,
        t: float = 0.0,
        pan: float = 0.0,
        tilt: float = 0.0,
        roll: float = 0.0,
        fov: float = GAUGE_RESTING_FOV_DEG,
    ) -> CameraKey:
        """The key whose eye is at `eye` in the world (world units) on a frame `aspect` widths to
        a height, turned by `pan`, `tilt` and `roll`: the inverse of [`eye`]."""
        x, y, z = _world_eye_in_lens(eye, aspect)
        return cls(t=float(t), x=x, y=y, z=z, pan=float(pan), tilt=float(tilt), roll=float(roll), fov=float(fov))

    def basis(self, aspect: float) -> tuple[Vec3, Vec3, Vec3, Vec3, float]:
        """Exact `(eye, right, down, forward, focal)` matching `gauge_geom::place::Camera::of`:
        the eye in world units, the camera's axes in the world, and the focal length in frame
        heights."""
        eye = self.eye(aspect)
        pose = SE3.from_gauge_euler_deg(self.tilt, self.pan, self.roll, eye)
        right = (pose.R[0][0], pose.R[1][0], pose.R[2][0])
        down = (pose.R[0][1], pose.R[1][1], pose.R[2][1])
        forward = (pose.R[0][2], pose.R[1][2], pose.R[2][2])
        fov_c = max(1.0, min(170.0, float(self.fov)))
        focal = 0.5 / math.tan(math.radians(fov_c) * 0.5)
        return (eye, right, down, forward, focal)

    def to_se3(self, aspect: float) -> SE3:
        """The camera's pose in the world (world units): its eye, and its axes `right`, `down`
        and `forward` as the columns of `R`."""
        return SE3.from_gauge_euler_deg(self.tilt, self.pan, self.roll, self.eye(aspect))

    @classmethod
    def from_se3(cls, pose: SE3, aspect: float, *, fov: float = GAUGE_RESTING_FOV_DEG, t: float = 0.0) -> CameraKey:
        """The key of a camera at `pose` in the world (world units): the inverse of [`to_se3`]."""
        tilt, pan, roll = pose.to_gauge_euler_deg()
        x, y, z = _world_eye_in_lens(pose.t, aspect)
        return cls(
            t=float(t),
            x=x,
            y=y,
            z=z,
            pan=pan,
            tilt=tilt,
            roll=roll,
            fov=float(fov),
        )

    def project(self, p_world: Sequence[float], aspect: float) -> tuple[float, float, float] | None:
        """Where a point of the world (world units) is in this camera's picture: `(u, v,
        ahead)`, `u` and `v` across and down the frame from its top left corner, each from 0 to
        1, and `ahead` how far in front of the eye it is, in world units. None behind the eye."""
        eye, right, down, forward, focal = self.basis(aspect)
        dx, dy, dz = p_world[0] - eye[0], p_world[1] - eye[1], p_world[2] - eye[2]
        ahead = dx * forward[0] + dy * forward[1] + dz * forward[2]
        if ahead <= 1e-9:
            return None
        u = 0.5 + (focal / max(aspect, 1e-9)) * (dx * right[0] + dy * right[1] + dz * right[2]) / ahead
        v = 0.5 + focal * (dx * down[0] + dy * down[1] + dz * down[2]) / ahead
        return (u, v, ahead)

    def unproject(self, u: float, v: float, ahead: float, aspect: float) -> Vec3:
        eye, right, down, forward, focal = self.basis(aspect)
        rx = ((u - 0.5) * aspect) / max(focal, 1e-9)
        ry = (v - 0.5) / max(focal, 1e-9)
        return (
            eye[0] + ahead * (forward[0] + rx * right[0] + ry * down[0]),
            eye[1] + ahead * (forward[1] + rx * right[1] + ry * down[1]),
            eye[2] + ahead * (forward[2] + rx * right[2] + ry * down[2]),
        )

    def to_rust_dict(self) -> dict[str, float]:
        return {
            "x": float(self.x),
            "y": float(self.y),
            "z": float(self.z),
            "pan": float(self.pan),
            "tilt": float(self.tilt),
            "roll": float(self.roll),
            "fov": float(self.fov),
        }

    def to_dict(self) -> dict[str, float]:
        return {"t": round(float(self.t), 5), **{k: round(v, 6) for k, v in self.to_rust_dict().items()}}

    @classmethod
    def from_dict(cls, d: dict[str, Any], *, default_fov: float = GAUGE_RESTING_FOV_DEG) -> CameraKey:
        raw_t = d.get("t")
        if raw_t is None:
            raw_t = d.get("at_secs")
        if raw_t is None:
            raw_t = d.get("atSecs")
        raw_fov = d.get("fov")
        return cls(
            t=float(0.0 if raw_t is None else raw_t),
            x=float(d.get("x", 0.0)),
            y=float(d.get("y", 0.0)),
            z=float(d.get("z", 0.0)),
            pan=float(d.get("pan", 0.0)),
            tilt=float(d.get("tilt", 0.0)),
            roll=float(d.get("roll", 0.0)),
            fov=float(default_fov if raw_fov is None else raw_fov),
        )


class WorldCamera:
    """A world's camera: keys over time (authored, or from a camera track), plus composable
    SE(3)/orbit deltas on top of them.

    Its keys are `CameraKey`s, a lens's numbers as the camera clip writes them; what moves or
    turns the camera (`compose_delta`, `set_orbit`) takes world units."""

    def __init__(
        self,
        keys: Sequence[CameraKey] | None = None,
        *,
        aspect: float = 16.0 / 9.0,
        geodesic: bool = True,
    ) -> None:
        self.aspect = float(aspect)
        self.geodesic = bool(geodesic)
        base = list(keys) if keys else [CameraKey()]
        base.sort(key=lambda k: k.t)
        self._base_keys: list[CameraKey] = base
        self._effective_keys: list[CameraKey] = [CameraKey(**k.__dict__) for k in base]
        self._delta_applied: bool = False
        self.toric_target: str | None = None
        self.toric_framing: str | None = None
        self.toric_headroom: float | None = None
        self.toric_screen_x: float | None = None
        self.toric_avoid: str | None = None

    @property
    def keys(self) -> list[CameraKey]:
        return list(self._effective_keys)

    @property
    def delta_applied(self) -> bool:
        return self._delta_applied

    @classmethod
    def from_track_camera(
        cls,
        track_report: dict[str, Any],
        *,
        shot_index: int | None = 0,
        aspect: float = 16.0 / 9.0,
    ) -> WorldCamera:
        """Build a `WorldCamera` from any Gauge camera-tracking report schema:
        - MCP `look(trackCamera)` envelope (`{"trackCamera": {"shots": [{"keyframes": [{"atSecs": ...}]}]}}`),
        - Rust `CameraTrackResult` (`gauge world track`: `shots[].keyframes[].at_secs` / `keyframes[].at_secs`),
        - Flat/legacy `{"keyframes": [{"at_secs" | "atSecs" | "t": ...}]}` or `{"keys": [...]}`.
        Pass `shot_index=None` to use the top-level combined `keyframes` list across all shots.
        """
        if not isinstance(track_report, dict):
            raise TypeError(f"track_report must be a dict, got {type(track_report).__name__}")
        payload: dict[str, Any] = track_report
        for env_key in ("trackCamera", "track_camera"):
            inner = track_report.get(env_key)
            if isinstance(inner, dict):
                payload = inner
                break

        def _fov_from(d: dict[str, Any]) -> float | None:
            for fk in ("fov_deg", "fovDeg", "fov"):
                val = d.get(fk)
                if val is not None:
                    fv = float(val)
                    if math.isfinite(fv) and fv > 0.0:
                        return fv
            return None

        default_fov = _fov_from(payload) or GAUGE_RESTING_FOV_DEG
        raw_keys: list[dict[str, Any]] = []
        shots = payload.get("shots")
        if isinstance(shots, list) and shots and shot_index is not None:
            idx = int(shot_index)
            if not (-len(shots) <= idx < len(shots)):
                raise IndexError(f"shot_index {idx} out of range for {len(shots)} shot(s)")
            shot = shots[idx]
            if isinstance(shot, dict):
                shot_fov = _fov_from(shot)
                if shot_fov is not None:
                    default_fov = shot_fov
                raw_keys = list(shot.get("keyframes") or shot.get("keys") or [])
            if not raw_keys and idx == 0:
                raw_keys = list(payload.get("keyframes") or payload.get("keys") or [])
        else:
            raw_keys = list(payload.get("keyframes") or payload.get("keys") or [])

        keys = [CameraKey.from_dict(k, default_fov=default_fov) for k in raw_keys if isinstance(k, dict)]
        if not keys:
            keys = [CameraKey(fov=default_fov)]
        return cls(keys, aspect=aspect, geodesic=True)

    def at(self, t: float) -> CameraKey:
        keys = self._effective_keys
        if len(keys) == 1 or t <= keys[0].t:
            return keys[0]
        if t >= keys[-1].t:
            return keys[-1]
        for i in range(len(keys) - 1):
            k0, k1 = keys[i], keys[i + 1]
            if k0.t <= t <= k1.t:
                dt = max(k1.t - k0.t, 1e-9)
                alpha = (t - k0.t) / dt
                p0 = k0.to_se3(self.aspect)
                p1 = k1.to_se3(self.aspect)
                pose = p0.interpolate(p1, alpha)
                fov = k0.fov + (k1.fov - k0.fov) * alpha
                return CameraKey.from_se3(pose, self.aspect, fov=fov, t=t)
        return keys[-1]

    def reset_delta(self) -> WorldCamera:
        self._effective_keys = [CameraKey(**k.__dict__) for k in self._base_keys]
        self._delta_applied = False
        return self

    def compose_delta(
        self,
        *,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        pan_delta: float = 0.0,
        tilt_delta: float = 0.0,
        roll_delta: float = 0.0,
        orbit_yaw: float = 0.0,
        orbit_pitch: float = 0.0,
        dolly: float = 0.0,
        fov_delta: float = 0.0,
        target: Vec3 = (0.0, 0.0, 0.0),
    ) -> WorldCamera:
        """Compose a sovereign camera offset/orbit/dolly/FOV delta onto every camera keyframe.

        `dx`, `dy`, `dz`, `dolly` and `target` are in world units; the angles in degrees."""
        pivot = SE3.from_translation(target[0], target[1], target[2])
        orbit_rot = SE3.from_gauge_euler_deg(orbit_pitch, orbit_yaw, 0.0)
        world_orbit = pivot @ orbit_rot @ pivot.inverse()
        local_rot = SE3.from_gauge_euler_deg(tilt_delta, pan_delta, roll_delta)
        local_dolly = SE3.from_translation(0.0, 0.0, dolly)
        world_shift = SE3.from_translation(dx, dy, dz)

        updated: list[CameraKey] = []
        for k in self._effective_keys:
            pose = k.to_se3(self.aspect)
            pose = world_shift @ world_orbit @ pose @ local_dolly @ local_rot
            fov = max(5.0, min(160.0, k.fov + fov_delta))
            updated.append(CameraKey.from_se3(pose, self.aspect, fov=fov, t=k.t))
        self._effective_keys = updated
        if any(
            abs(v) > 1e-9
            for v in (dx, dy, dz, pan_delta, tilt_delta, roll_delta, orbit_yaw, orbit_pitch, dolly, fov_delta)
        ):
            self._delta_applied = True
        return self

    def set_orbit(
        self,
        *,
        target: Vec3 = (0.0, 0.0, 0.0),
        yaw_start: float = -18.0,
        yaw_end: float = 18.0,
        pitch: float = -6.0,
        distance: float = GAUGE_REST_DIST,
        fov: float = GAUGE_RESTING_FOV_DEG,
        duration: float = 2.0,
        steps: int = 9,
    ) -> WorldCamera:
        """Replace camera path with a smooth geodesic turntable orbit around `target`, `distance`
        away (both in world units)."""
        n = max(2, int(steps))
        out: list[CameraKey] = []
        for i in range(n):
            f = i / (n - 1)
            yaw = yaw_start + (yaw_end - yaw_start) * f
            rot = SE3.from_gauge_euler_deg(pitch, yaw, 0.0)
            fwd = (rot.R[0][2], rot.R[1][2], rot.R[2][2])
            eye = (
                target[0] - fwd[0] * distance,
                target[1] - fwd[1] * distance,
                target[2] - fwd[2] * distance,
            )
            pose = SE3(R=rot.R, t=eye)
            out.append(CameraKey.from_se3(pose, self.aspect, fov=fov, t=f * duration))
        self._effective_keys = out
        self.geodesic = True
        self._delta_applied = True
        return self


# ---------------------------------------------------------------------------
# World lights and objects
# ---------------------------------------------------------------------------


@dataclass
class WorldLight:
    """A light in the world's frame. `pos` is in world units: where a point light is, or a
    directional light's direction. Its clip writes it in the document's gauge (`x` in widths)
    when the world is saved."""

    id: str
    kind: str = "point"  # "point" | "directional" | "ambient" | "environment" | "sh" | "bounce"
    pos: Vec3 = (0.0, -0.5, -0.5)  # world position (point) or shine direction (directional)
    color: str = "#ffffff"
    intensity: float = 1.0
    shadow: float = 0.0
    size: float | None = None
    image: str | None = None
    sh_coeffs: list[float] | None = None


@dataclass
class WorldObject:
    """One object of a world: a `Scene3D` model or `.glb` file (`python_3d`), or a 3D title
    (`title_3d`).

    In Gauge's canonical `frame="metric_y_up"` world, poses and extents are in Right-Handed Y-Up
    SI meters (identity basis with glTF 2.0). In legacy `frame="legacy_y_down"` worlds, poses and
    heights are in Y-down frame heights with `gltf_to_world` / `world_to_gltf` axis conversion.
    """

    id: str
    kind: str  # "python_3d" | "title_3d"
    mid_world: Vec3 = (0.0, 0.0, 0.0)
    tall_world: float = 1.0
    bbox_min: Vec3 = (-0.5, -0.5, -0.5)
    bbox_max: Vec3 = (0.5, 0.5, 0.5)
    glb_path: Path | None = None
    _glb_bytes: bytes | None = field(default=None, repr=False)
    # How a mesh is drawn: "relightable_pbr" (lit by the world's lights) or "unlit_footage"
    # (its own colors as they are, the clip's `unlit=true`). The second keeps its name because
    # saved worlds record it and `gauge world sheet` prints it.
    material_mode: str = "unlit_footage"
    roughness: float | None = 0.72
    metallic: float | None = 0.0
    emissive: float = 0.0
    scale: float = 1.0
    opacity: float = 1.0
    visible: bool = True
    parent_id: str | None = None
    physics: str = "none"  # "none" | "static" | "dynamic" | "cloth"
    mass: float = 1.0
    restitution: float = 0.4
    friction: float = 0.35
    stretch: float = 12.0
    bending: float = 0.002
    cloth_pin: str = "top"
    wind_x: float = 0.0
    wind_z: float = 0.0
    time_scale: float = 1.0
    time_offset: float = 0.0
    title_text: str | None = None
    title_color: str = "#ffffff"
    title_size: float = 0.08
    # What a mesh is to the world: a thing in front (`foreground`), or part of its
    # environment, a `shell` around the scene or a backdrop `plate`, which `--clean-bg` stills
    # keep. Its clip says it (`role=`). Given none, a mesh named as a shell was before roles
    # (`bg_shell...`) is one, as a clip of that name is.
    role: str | None = None
    base_track: list[tuple[float, SE3]] = field(default_factory=list)
    delta_track: list[tuple[float, SE3]] = field(default_factory=list)
    # The `handles` its mesh clip holds (moving the joints of a skinned `.glb`), plain or keyed,
    # as the document wrote them. The SDK does not read inside it: it is written back unchanged,
    # unless `reset_edits()` takes it off.
    _handles: str | None = field(default=None, repr=False)
    # How each pose number of the object's clip eases on from a frame it keys, by frame and
    # then by name, where its document says other than a straight line: written back as it
    # was read.
    _pose_easing: dict[int, dict[str, str]] = field(default_factory=dict, repr=False, compare=False)
    # The six numbers its document said on each frame the world keys only because the object is
    # carried (`World._emit`), as it said them: written so again while they still put it where
    # the world has it there, as a loaded world's rounded numbers would not quite.
    _said_between: dict[int, tuple[float, ...]] = field(default_factory=dict, repr=False, compare=False)
    _said_straight: set[int] = field(default_factory=set, repr=False, compare=False)
    # `(_said_between, its items in frame order)` as `World._emit_state` last read them: that
    # map is only ever replaced, never changed in place, so while it is the same one so is this.
    _said_between_held: tuple[dict[int, tuple[float, ...]], tuple[Any, ...]] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _world: weakref.ReferenceType[World] | None = field(default=None, init=False, repr=False, compare=False)
    _collider_spec: str | None = field(default=None, init=False, repr=False, compare=False)
    _cloth_graph_spec: dict[str, Any] | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _validate_object_id(self.id)
        self.role = (
            _role_unsaid(self.id, "gen=mesh@1" if self.kind == "python_3d" else "")
            if self.role is None
            else _coerce_role(self.role)
        )
        if not self.base_track:
            self.base_track = [(0.0, SE3.from_translation(*self.mid_world))]
        if not self.delta_track:
            self.delta_track = [(0.0, SE3.identity())]

    def _bound_world(self) -> World | None:
        world = self._world() if self._world is not None else None
        if world is not None and world._objects.get(self.id) is self:
            return world
        return None

    def _world_frame(self) -> str:
        world = self._bound_world()
        return world.frame if world is not None else "metric_y_up"

    def _infer_half_extents(self) -> Vec3:
        if self.kind == "python_3d":
            try:
                _middle, size, tall = self._fit_bounds()
                s = self.tall_world * self.scale / tall
                return (
                    max(1e-3, _clean_f32_num(size[0] * 0.5 * s)),
                    max(1e-3, _clean_f32_num(size[1] * 0.5 * s)),
                    max(1e-3, _clean_f32_num(size[2] * 0.5 * s)),
                )
            except (ValueError, OSError):
                pass
        return (
            max(1e-3, abs(self.bbox_max[0] - self.bbox_min[0]) * 0.5 * self.scale),
            max(1e-3, abs(self.bbox_max[1] - self.bbox_min[1]) * 0.5 * self.scale),
            max(1e-3, abs(self.bbox_max[2] - self.bbox_min[2]) * 0.5 * self.scale),
        )

    def _infer_collider(self) -> Collider:
        return Collider.box(self._infer_half_extents())

    @staticmethod
    def _cloth_pin_indices(pin: str, rows: int, cols: int) -> list[int]:
        stride = cols + 1
        if pin == "top":
            return list(range(stride))
        if pin == "corners":
            return [0, cols]
        if pin == "left":
            return [iz * stride for iz in range(rows + 1)]
        if pin == "right":
            return [iz * stride + cols for iz in range(rows + 1)]
        return []

    def _sync_physics_domain(self, *, collider: Collider | str | None = None) -> None:
        world = self._bound_world()
        if world is None:
            return
        if self.physics == "none":
            self._collider_spec = None
            self._cloth_graph_spec = None
            world._remove_physics_domain(self.id)
            return
        if self.physics == "cloth":
            self._sync_cloth_domain()
            return
        existing = next(
            (d for d in world._physics_domains if d.get("id") == self.id and d.get("kind") == "body"),
            None,
        )
        vel = tuple(existing["vel"]) if existing is not None and "vel" in existing else (0.0, 0.0, 0.0)
        omega = tuple(existing["omega"]) if existing is not None and "omega" in existing else (0.0, 0.0, 0.0)
        color = tuple(existing["color"]) if existing is not None and "color" in existing else (0.75, 0.35, 0.22)
        inferred = False
        mpfh = float(getattr(world, "meters_per_frame_height", 1.0) or 1.0)
        is_legacy = self._world_frame() == "legacy_y_down"
        if collider is not None:
            shape_spec = Collider.coerce(collider).format_spec()
            self._collider_spec = shape_spec
        elif self._collider_spec is not None:
            shape_spec = self._collider_spec
        elif existing is not None and self.id not in world._mirrored_physics_ids and existing.get("shape"):
            shape_spec = str(existing["shape"])
        else:
            hx, hy, hz = self._infer_half_extents()
            if is_legacy:
                hx, hy, hz = hx * mpfh, hy * mpfh, hz * mpfh
            shape_spec = Collider.box((hx, hy, hz)).format_spec()
            inferred = True
        pose = self.effective_pose_at(0.0)
        world.add_rigid(
            self.id,
            pose=pose,
            vel=vel,
            omega=omega,
            mass=self.mass,
            restitution=self.restitution,
            friction=self.friction,
            collider=shape_spec,
            color=color,
            is_static=(self.physics == "static"),
        )
        if inferred:
            world._mirrored_physics_ids.add(self.id)

    def _sync_cloth_domain(
        self,
        *,
        damping: float = 0.02,
        use_ipc: bool = False,
        graph: Any = None,
        pinned_vertices: Sequence[int] | None = None,
        area_density: float | None = None,
        contact_margin: float | None = None,
        self_collision: bool = False,
    ) -> None:
        world = self._bound_world()
        if world is None:
            return
        existing = next(
            (d for d in world._physics_domains if d.get("id") == self.id and d.get("kind") == "cloth"),
            None,
        )
        synthesized = False
        if graph is not None:
            graph_spec = _graph_to_spec_dict(graph)
            self._cloth_graph_spec = graph_spec
        elif self._cloth_graph_spec is not None:
            graph_spec = self._cloth_graph_spec
        elif existing is not None and existing.get("graph") and self.id not in world._mirrored_physics_ids:
            graph_spec = existing["graph"]
        else:
            from .geo import Geo

            mpfh = float(getattr(world, "meters_per_frame_height", 1.0) or 1.0)
            is_legacy = self._world_frame() == "legacy_y_down"
            hx, hy, hz = self._infer_half_extents()
            if is_legacy:
                hx, hy, hz = hx * mpfh, hy * mpfh, hz * mpfh
            width = max(0.05, 2.0 * hx)
            depth = max(0.05, 2.0 * max(hy, hz))
            pose = self.effective_pose_at(0.0)
            if is_legacy:
                tx, ty, tz = pose.t
                r0, r1, r2 = pose.R
                pose = SE3(
                    R=(
                        (r0[0], -r0[1], -r0[2]),
                        (-r1[0], r1[1], r1[2]),
                        (-r2[0], r2[1], r2[2]),
                    ),
                    t=(tx * mpfh, -ty * mpfh, -tz * mpfh),
                )
            rx, ry, rz = pose.to_gauge_euler_deg()
            graph_spec = (
                Geo.grid(width, depth, 4, 4)
                .transform(translate=pose.t, rotate_deg=(rx, ry, rz))
                .to_graph_spec()
            )
            synthesized = True
        if pinned_vertices is not None:
            pins = [int(v) for v in pinned_vertices]
        elif existing is not None and self.id not in world._mirrored_physics_ids and "pins" in existing:
            pins = [int(v) for v in existing["pins"]]
        else:
            pins = self._cloth_pin_indices(self.cloth_pin, 4, 4)
        world.add_cloth(
            self.id,
            graph_spec,
            stretch=self.stretch,
            bend=self.bending,
            damping=damping,
            use_ipc=use_ipc,
            pinned_vertices=pins,
            area_density=area_density,
            contact_margin=contact_margin,
            self_collision=self_collision,
        )
        if synthesized:
            world._mirrored_physics_ids.add(self.id)

    def _resync_mirrored_physics(self) -> None:
        world = self._bound_world()
        if world is None:
            return
        if self.physics in ("static", "dynamic"):
            if any(d.get("id") == self.id and d.get("kind") == "body" for d in world._physics_domains):
                self._sync_physics_domain()
        elif self.physics == "cloth" and self.id in world._mirrored_physics_ids and self._cloth_graph_spec is None:
            self._sync_cloth_domain()

    def offset_se3(
        self,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        *,
        rx: float = 0.0,
        ry: float = 0.0,
        rz: float = 0.0,
        se3: SE3 | None = None,
        at: float | None = None,
    ) -> WorldObject:
        """Compose an object-centered rigid edit delta (`R = delta.R @ R`, `t = t + delta.t`) in Gauge world space."""
        delta = se3 if se3 is not None else SE3.from_gauge_euler_deg(rx, ry, rz, (dx, dy, dz))
        if at is None:
            self.delta_track = [(t, _compose_direct(delta, d)) for (t, d) in self.delta_track]
        else:
            tf = float(at)
            if not math.isfinite(tf) or tf < 0.0:
                raise ValueError(f"keyframe time `at` must be finite and >= 0, got {at!r}")
            for idx, (t, d) in enumerate(self.delta_track):
                if abs(t - tf) < 1e-6:
                    self.delta_track[idx] = (tf, _compose_direct(delta, d))
                    break
            else:
                cur = self._eval_track(self.delta_track, tf)
                self.delta_track.append((tf, _compose_direct(delta, cur)))
                self.delta_track.sort(key=lambda item: item[0])
        self._resync_mirrored_physics()
        return self

    def set_pose(
        self,
        x: float,
        y: float,
        z: float,
        *,
        rx: float = 0.0,
        ry: float = 0.0,
        rz: float = 0.0,
        at: float | None = None,
    ) -> WorldObject:
        """Set absolute Gauge world-space pose for this object (exact inverse of `effective_pose_at`)."""
        t_world = 0.0 if at is None else float(at)
        if not math.isfinite(t_world) or t_world < 0.0:
            raise ValueError(f"keyframe time `at` must be finite and >= 0, got {at!r}")
        target = SE3.from_gauge_euler_deg(rx, ry, rz, (x, y, z))
        # A pose set here is a new motion: it does not ease as the document's did.
        self._pose_easing = {}
        self._forget_said_between()
        t_src = t_world * self.time_scale + self.time_offset
        base = self._eval_track(self.base_track, t_src)
        # Solve object-centered direct product:
        # `R_delta @ base.R = target.R` => `R_delta = target.R @ base.R^T`
        # `base.t + t_delta = target.t` => `t_delta = target.t - base.t`
        R_d = _mat3_mul(target.R, _mat3_t(base.R))
        delta = SE3(
            R=((R_d[0][0], R_d[0][1], R_d[0][2]), (R_d[1][0], R_d[1][1], R_d[1][2]), (R_d[2][0], R_d[2][1], R_d[2][2])),
            t=(target.t[0] - base.t[0], target.t[1] - base.t[1], target.t[2] - base.t[2]),
        )
        if at is None:
            self.delta_track = [(0.0, delta)]
        else:
            self.delta_track = [(t, d) for (t, d) in self.delta_track if abs(t - t_world) >= 1e-6]
            self.delta_track.append((t_world, delta))
            self.delta_track.sort(key=lambda item: item[0])
        self._resync_mirrored_physics()
        return self

    def set_material_mode(
        self,
        mode: str,
        *,
        roughness: float | None = None,
        metallic: float | None = None,
        emissive: float | None = None,
    ) -> WorldObject:
        """Draw the object lit by the world's lights (`'relightable_pbr'`) or in its own colors
        as they are (`'unlit_footage'`).

        The clip says it (`unlit=true|false`, `roughness`, `metallic`, `emissive`), so switching
        never writes a `.glb`.
        """
        if mode not in ("unlit_footage", "relightable_pbr"):
            raise ValueError(f"material_mode must be 'unlit_footage' or 'relightable_pbr', got `{mode}`")
        self.material_mode = mode
        if roughness is not None:
            self.roughness = max(0.045, min(1.0, float(roughness)))
        if metallic is not None:
            self.metallic = max(0.0, min(1.0, float(metallic)))
        if emissive is not None:
            self.emissive = max(0.0, float(emissive))
        return self

    def set_collider(
        self,
        mode: str | None = "static",
        *,
        mass: float = 1.0,
        restitution: float = 0.4,
        friction: float = 0.35,
        collider: Collider | str | None = None,
    ) -> WorldObject:
        """Set rigid/cloth physics mode on this object and mirror into the bound `World`'s `PhysicsSystem`.

        Upserts by `id=self.id` in `world._physics_domains` (inferring an AABB `Collider.box` when
        `collider` is omitted, setting `is_static=(mode == "static")`, and removing the domain when
        `mode` is `"none"` or `None`) without creating duplicate physics bodies.
        """
        eff_mode = "none" if mode is None else str(mode)
        if eff_mode not in ("none", "static", "dynamic", "cloth"):
            raise ValueError(f"physics collider mode must be none|static|dynamic|cloth, got `{mode}`")
        self.physics = eff_mode
        self.mass = max(0.01, float(mass))
        self.restitution = max(0.0, min(1.0, float(restitution)))
        self.friction = max(0.0, min(2.0, float(friction)))
        self._sync_physics_domain(collider=collider)
        return self

    def set_cloth(
        self,
        *,
        stretch: float = 12.0,
        bending: float = 0.002,
        cloth_pin: str = "top",
        mass: float = 1.0,
        wind_x: float = 0.0,
        wind_z: float = 0.0,
        damping: float = 0.02,
        use_ipc: bool = False,
        graph: Any = None,
        pinned_vertices: Sequence[int] | None = None,
        area_density: float | None = None,
        contact_margin: float | None = None,
        self_collision: bool = False,
    ) -> WorldObject:
        """Enable DEC variational cloth/soft-surface simulation (`physics=cloth`) on this mesh and
        mirror the cloth domain into the bound `World`'s `PhysicsSystem` (upserting by `id=self.id`)."""
        pin = str(cloth_pin).strip().lower()
        if pin not in ("top", "corners", "left", "right", "none"):
            raise ValueError(f"cloth_pin must be top|corners|left|right|none, got `{cloth_pin}`")
        for label, val in (
            ("stretch", stretch),
            ("bending", bending),
            ("mass", mass),
            ("wind_x", wind_x),
            ("wind_z", wind_z),
            ("damping", damping),
        ):
            if not math.isfinite(float(val)):
                raise ValueError(f"cloth `{label}` must be finite, got {val!r}")
        self.physics = "cloth"
        self.mass = max(0.01, float(mass))
        self.stretch = max(0.0, float(stretch))
        self.bending = max(0.0, float(bending))
        self.cloth_pin = pin
        self.wind_x = float(wind_x)
        self.wind_z = float(wind_z)
        self._sync_cloth_domain(
            damping=float(damping),
            use_ipc=bool(use_ipc),
            graph=graph,
            pinned_vertices=pinned_vertices,
            area_density=area_density,
            contact_margin=contact_margin,
            self_collision=bool(self_collision),
        )
        return self

    def set_scale(self, scale: float) -> WorldObject:
        self.scale = max(1e-4, float(scale))
        self._resync_mirrored_physics()
        return self

    def retime(self, speed: float = 1.0, offset: float = 0.0) -> WorldObject:
        self._pose_easing = {}
        self._forget_said_between()
        self.time_scale = max(1e-4, float(speed))
        self.time_offset = float(offset)
        return self

    def parent_to(self, parent: WorldObject | str | None) -> WorldObject:
        self.parent_id = parent.id if isinstance(parent, WorldObject) else parent
        self._forget_said_between()
        return self

    def hide(self) -> WorldObject:
        self.visible = False
        return self

    def show(self) -> WorldObject:
        self.visible = True
        return self

    def reset_edits(self) -> WorldObject:
        """Take every edit off: the object is where it was placed, and its clip's `handles` go."""
        self._pose_easing = {}
        self._forget_said_between()
        self.delta_track = [(0.0, SE3.identity())]
        self._handles = None
        self._resync_mirrored_physics()
        return self

    @staticmethod
    def _eval_track(track: list[tuple[float, SE3]], t: float) -> SE3:
        if not track:
            return SE3.identity()
        if len(track) == 1 or t <= track[0][0]:
            return track[0][1]
        if t >= track[-1][0]:
            return track[-1][1]
        # The first stretch that holds `t`, found by halving in a track in time order (every
        # one the SDK makes is). In one that is not, halving may find another stretch that holds
        # `t`, which is then taken; only where it finds none is each looked at in turn.
        i = bisect.bisect_left(track, t, key=lambda key: key[0]) - 1
        if i >= 0 and track[i][0] <= t <= track[i + 1][0]:
            t0, p0 = track[i]
            t1, p1 = track[i + 1]
            return p0.interpolate(p1, (t - t0) / max(t1 - t0, 1e-9))
        for i in range(len(track) - 1):
            t0, p0 = track[i]
            t1, p1 = track[i + 1]
            if t0 <= t <= t1:
                alpha = (t - t0) / max(t1 - t0, 1e-9)
                return p0.interpolate(p1, alpha)
        return track[-1][1]

    def effective_pose_at(self, t: float) -> SE3:
        t_src = t * self.time_scale + self.time_offset
        base = self._eval_track(self.base_track, t_src)
        delta = self._eval_track(self.delta_track, t)
        # Apply translation + rotation delta about the object's center (not world origin) when base
        # is positioned at `base.t`: `R_eff = R_delta @ R_base`, `t_eff = base.t + t_delta`.
        R = _mat3_mul(delta.R, base.R)
        return SE3(
            R=((R[0][0], R[0][1], R[0][2]), (R[1][0], R[1][1], R[1][2]), (R[2][0], R[2][1], R[2][2])),
            t=(base.t[0] + delta.t[0], base.t[1] + delta.t[1], base.t[2] + delta.t[2]),
        )

    def _forget_said_between(self) -> None:
        """Its motion is the world's own again: what its document said between its keys no
        longer holds."""
        self._said_between = {}
        self._said_straight = set()

    def has_se3_edit(self) -> bool:
        return any(not d.is_identity() for _, d in self.delta_track)

    # -- the model's own points in the world -----------------------------------------------------

    def _fit_bounds(self) -> tuple[Vec3, Vec3, float]:
        """`(middle, size, tall)` of this object's `.glb` rest box in glTF axes and file units."""
        if self.kind != "python_3d":
            raise ValueError(f"object `{self.id}` has no `.glb` file whose points could be placed")
        try:
            return _glb_rest_fit(self._glb_bytes, self.glb_path)
        except ValueError:
            raise ValueError(f"object `{self.id}` has no `.glb` file whose points could be placed") from None

    def _fit(self) -> tuple[Vec3, float]:
        """`(middle, tall)` of the box the engine fits this object's file into, in the file's
        units and glTF's axes: the middle of its rest box, and the box's height along `Y` (or,
        for a flat file, its widest side), as `gltf::Read::fit_bounds` has them."""
        middle, _size, tall = self._fit_bounds()
        return (middle, tall)

    def _drawn_pose(self, t: float) -> SE3:
        """Where the engine has this object at `t` seconds: what its world writes of it, read as
        the engine reads it (`World._pose_at`)."""
        world = self._bound_world()
        if world is None:
            raise ValueError(f"object `{self.id}` is in no world, whose clip would say where it is drawn")
        return world._pose_at(self, t)

    def to_world(self, point: Sequence[float], *, t: float = 0.0) -> Vec3:
        """Where a point of this object's own model is in the world at `t` seconds, in the bound
        world's frame. `point` is said as its `Scene3D` or `.glb` file says it at rest: glTF's
        Right-Handed Y-Up axes (`+X` right, `+Y` up, `+Z` toward the viewer) in the file's units,
        after the file's own nodes.

        - In `frame="metric_y_up"` (default): glTF is already Right-Handed Y-Up, so no axis flip is
          applied — only centering, metric scaling (`s = tall_world * scale / tall`, `1.0` at native
          metric height), and the object's drawn SE(3) pose: `pose(t) · (s · (point − middle))`.
        - In `frame="legacy_y_down"`: converts glTF axes to Y-down via `gauge.glb.gltf_to_world`
          (`C = diag(1, -1, -1)`): `pose(t) · (s · C · (point − middle))`.

        The object must be in a world (`ValueError` otherwise)."""
        middle, tall = self._fit()
        s = self.tall_world * self.scale / tall
        scaled: Vec3 = (
            (float(point[0]) - middle[0]) * s,
            (float(point[1]) - middle[1]) * s,
            (float(point[2]) - middle[2]) * s,
        )
        pose = self._drawn_pose(t)
        local = scaled if self._world_frame() == "metric_y_up" else gltf_to_world(scaled)
        return pose.transform_point(local)

    def from_world(self, point: Sequence[float], *, t: float = 0.0) -> Vec3:
        """The point of this object's own model (glTF's Right-Handed Y-Up axes, the file's units)
        that is at `point` of the world at `t` seconds: the exact inverse of [`to_world`]."""
        middle, tall = self._fit()
        s = self.tall_world * self.scale / tall
        local = self._drawn_pose(t).inverse().transform_point(point)
        model = local if self._world_frame() == "metric_y_up" else world_to_gltf(local)
        return (model[0] / s + middle[0], model[1] / s + middle[1], model[2] / s + middle[2])

    # -- the object's `.glb` ---------------------------------------------------------------------

    def content_hash(self) -> str:
        """First 12 hex digits of the SHA-256 of this object's `.glb` file: the `<hash12>` in
        `assets/<id>_<hash12>.glb`.

        What a clip declares (material mode, PBR scalars, pose edits, visibility, opacity, scale,
        physics, parent, retime) is not in the file, so changing those never changes the hash or
        writes a file. An object with no file is named by its id, kind and placement.
        """
        if self._glb_bytes is not None:
            return hashlib.sha256(self._glb_bytes).hexdigest()[:12]
        if self.glb_path is not None and self.glb_path.is_file():
            return _file_hash12(self.glb_path)
        h = hashlib.sha256()
        h.update(b"gauge.glb.ref.v1\n")
        h.update(self.id.encode("utf-8"))
        h.update(b"\x00")
        h.update(self.kind.encode("utf-8"))
        h.update(struct.pack("<4d", *self.mid_world, float(self.tall_world)))
        return h.hexdigest()[:12]

    def glb_bytes(self) -> bytes:
        """Return raw `.glb` bytes from memory or disk without writing anything."""
        if self._glb_bytes is not None:
            return self._glb_bytes
        if self.glb_path is not None and self.glb_path.is_file():
            return self.glb_path.read_bytes()
        raise RuntimeError(f"object `{self.id}` has no `.glb` file (glb_path: {self.glb_path})")

    def glb_name(self) -> str:
        """File name of this object's content-addressed `.glb` (`<id>_<hash12>.glb`); writes nothing."""
        if self._glb_bytes is None and (self.glb_path is None or not self.glb_path.is_file()):
            raise RuntimeError(f"object `{self.id}` has no `.glb` file (glb_path: {self.glb_path})")
        return f"{self.id}_{self.content_hash()}.glb"

    def ensure_glb(self, assets_dir: Path) -> Path:
        """Return the immutable `assets/<id>_<hash12>.glb` for this object, writing or copying
        its file there only if that file is not there yet."""
        assets_dir = Path(assets_dir)
        raw = self.glb_bytes()
        h12 = hashlib.sha256(raw).hexdigest()[:12]
        dst = assets_dir / f"{self.id}_{h12}.glb"
        if not dst.is_file():
            _atomic_write_bytes(dst, raw)
        self.glb_path = dst
        return dst


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Layer-1 SpatialFrame, Multirate ClockStrata, & Exterior-GENERIC PhysicsSystem
# ---------------------------------------------------------------------------

SpatialFrameLiteral = Literal["metric_y_up", "legacy_y_down", "legacy_frame_heights_y_down"]

_FRAME_ALIASES: dict[str, str] = {
    "metric_y_up": "metric_y_up",
    "legacy_y_down": "legacy_y_down",
    "legacy_frame_heights_y_down": "legacy_y_down",
}

_PORT_KIND_ALIASES: dict[str, str] = {
    "mechanical": "mechanical",
    "vibro_acoustic": "vibro_acoustic",
    "acoustic_radiation": "vibro_acoustic",
    "fluid_structure": "fluid_structure",
    "electro_thermo_elastic": "electro_thermo_elastic",
    "thermal_elastic": "electro_thermo_elastic",
    "em_thermal": "electro_thermo_elastic",
}

_SENSOR_KIND_ALIASES: dict[str, str] = {
    "camera": "camera",
    "lidar": "lidar",
    "force_torque": "force_torque",
    "tactile": "tactile",
    "imu": "imu",
    "acoustic_mic": "acoustic_mic",
    "microphone": "acoustic_mic",
    "mic": "acoustic_mic",
}

_EMITTER_KIND_ALIASES: dict[str, str] = {
    "fluid_smoke": "fluid_smoke",
    "fluid": "fluid_smoke",
    "smoke": "fluid_smoke",
    "acoustic_source": "acoustic_source",
    "acoustic": "acoustic_source",
    "sound": "acoustic_source",
}


def _normalize_frame(frame: str) -> str:
    return _normalize_frame_name(frame)


def _normalize_port_kind(kind: str) -> str:
    key = str(kind).strip().lower()
    if key not in _PORT_KIND_ALIASES:
        raise ValueError(
            f"unknown Dirac port kind `{kind!r}` (expected mechanical, vibro_acoustic, fluid_structure, or electro_thermo_elastic)"
        )
    return _PORT_KIND_ALIASES[key]


def _normalize_sensor_kind(kind: str) -> str:
    key = str(kind).strip().lower()
    if key not in _SENSOR_KIND_ALIASES:
        raise ValueError(
            f"unknown sensor kind `{kind!r}` (expected camera, lidar, force_torque, tactile, imu, or acoustic_mic)"
        )
    return _SENSOR_KIND_ALIASES[key]


def _normalize_emitter_kind(kind: str) -> str:
    key = str(kind).strip().lower()
    if key not in _EMITTER_KIND_ALIASES:
        raise ValueError(
            f"unknown emitter kind `{kind!r}` (expected fluid_smoke or acoustic_source)"
        )
    return _EMITTER_KIND_ALIASES[key]


def _fnum(v: float) -> str:
    f = float(v)
    if not math.isfinite(f):
        raise ValueError(f"non-finite number: {v!r}")
    return _world_num(f)


def _parse_finite_float(text: str, context: str) -> float:
    try:
        v = float(text)
    except ValueError as exc:
        raise ValueError(f"`{text}` is not a finite number in `{context}`") from exc
    if not math.isfinite(v):
        raise ValueError(f"`{text}` is not a finite number in `{context}`")
    return v


def _vec3_finite(v: Sequence[float], label: str) -> list[float]:
    vals = [float(c) for c in v]
    if len(vals) != 3 or not all(math.isfinite(c) for c in vals):
        raise ValueError(f"{label} must be 3 finite numbers, got {v!r}")
    return vals


def _norm_quat_wxyz(q: Sequence[float] | None) -> tuple[float, float, float, float]:
    if q is None:
        return (1.0, 0.0, 0.0, 0.0)
    vals = [float(c) for c in q]
    if len(vals) != 4 or not all(math.isfinite(c) for c in vals):
        raise ValueError(f"quaternion must have 4 finite components (w, x, y, z), got {q!r}")
    return (vals[0], vals[1], vals[2], vals[3])


def _resolve_pose_fields(
    pose: SE3 | None,
    pos: Sequence[float] | None,
    q_wxyz: Sequence[float] | None,
) -> tuple[list[float], list[float]]:
    if pose is not None:
        if not isinstance(pose, SE3):
            raise TypeError(f"expected SE3 for pose, got {type(pose).__name__}")
        qx, qy, qz, qw = pose.to_quat_xyzw()
        eff_pos = _vec3_finite(pos if pos is not None else pose.t, "pos")
        eff_q = list(_norm_quat_wxyz(q_wxyz if q_wxyz is not None else (qw, qx, qy, qz)))
        return eff_pos, eff_q
    eff_pos = _vec3_finite(pos if pos is not None else (0.0, 0.0, 0.0), "pos")
    eff_q = list(_norm_quat_wxyz(q_wxyz if q_wxyz is not None else (1.0, 0.0, 0.0, 0.0)))
    return eff_pos, eff_q


def _graph_to_spec_dict(graph: Any) -> dict[str, Any]:
    if hasattr(graph, "to_graph_spec"):
        return dict(graph.to_graph_spec())
    if isinstance(graph, str):
        parsed = json.loads(graph)
        if not isinstance(parsed, dict):
            raise ValueError("graph JSON must decode to a JSON object")
        return parsed
    if isinstance(graph, dict):
        return dict(graph)
    raise TypeError(f"expected Geo, dict, or JSON string for graph, got {type(graph).__name__}")


@dataclass(frozen=True)
class ClockStrata:
    """Multirate clock strata anchored to exact integer `Flicks` (705,600,000 Hz)."""

    optical_hz: int = 60
    macro_hz: int = 240
    acoustic_hz: int = 48_000
    micro_hz: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "optical_hz": int(self.optical_hz),
            "macro_hz": int(self.macro_hz),
            "acoustic_hz": int(self.acoustic_hz),
        }
        if self.micro_hz is not None:
            out["micro_hz"] = int(self.micro_hz)
        return out

    @classmethod
    def coerce(cls, value: ClockStrata | dict[str, Any] | Sequence[int] | None) -> ClockStrata | None:
        if value is None:
            return None
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            return cls(
                optical_hz=int(value["optical_hz"]),
                macro_hz=int(value["macro_hz"]),
                acoustic_hz=int(value["acoustic_hz"]),
                micro_hz=int(value["micro_hz"]) if value.get("micro_hz") is not None else None,
            )
        parts = [int(v) for v in value]
        if len(parts) == 3:
            return cls(parts[0], parts[1], parts[2], None)
        if len(parts) == 4:
            return cls(parts[0], parts[1], parts[2], parts[3])
        raise ValueError(f"clock_strata must have 3 or 4 Hz integers, got {value!r}")


@dataclass(frozen=True)
class ControlAnnotation:
    """First-class Flicks-indexed Post-DAW/Post-NLE control annotation targeting a Layer-P domain port."""

    domain: str
    port: str
    value: Any
    t_flicks: int = 0
    duration_flicks: int | None = None
    interpolation: str = "linear"
    origin: str = "user_control"
    tags: dict[str, str] = field(default_factory=dict)
    id: str | None = None

    @classmethod
    def at_sec(
        cls,
        domain: str,
        port: str,
        value: Any,
        t_sec: float = 0.0,
        *,
        duration_sec: float | None = None,
        interpolation: str = "linear",
        origin: str = "user_control",
        tags: dict[str, str] | None = None,
        id: str | None = None,
    ) -> ControlAnnotation:
        return cls(
            domain=domain,
            port=port,
            value=value,
            t_flicks=round(float(t_sec) * FLICKS_PER_SECOND),
            duration_flicks=None if duration_sec is None else round(float(duration_sec) * FLICKS_PER_SECOND),
            interpolation=interpolation,
            origin=origin,
            tags=dict(tags or {}),
            id=id,
        )

    def to_dict(self, fallback_id: str = "ann_0") -> dict[str, Any]:
        norm_val = (
            _normalize_annotation_value(self.value)
            if isinstance(self.value, dict) and set(self.value.keys()) == {"kind", "data"}
            else _normalize_annotation_value(
                {"kind": "bool", "data": self.value}
                if isinstance(self.value, bool)
                else {"kind": "symbol", "data": self.value}
                if isinstance(self.value, str)
                else {"kind": "scalar", "data": self.value}
                if isinstance(self.value, (int, float))
                else {"kind": "map", "data": self.value}
                if isinstance(self.value, dict)
                else {"kind": "vec", "data": list(self.value)}
            )
        )
        out: dict[str, Any] = {
            "id": str(self.id or fallback_id),
            "domain": str(self.domain),
            "port": str(self.port),
            "t_flicks": int(self.t_flicks),
            "interpolation": _normalize_annotation_interp(self.interpolation),
            "origin": _normalize_annotation_origin(self.origin),
            "value": norm_val,
        }
        if self.duration_flicks is not None:
            out["duration_flicks"] = int(self.duration_flicks)
        if self.tags:
            out["tags"] = {str(k): str(v) for k, v in sorted(self.tags.items())}
        return out


@dataclass(frozen=True)
class Collider:
    """Declarative SI-meter rigid-body collider matching `gauge_model::world::ColliderDecl`."""

    spec: str

    @classmethod
    def box(cls, half_extents: Vec3) -> Collider:
        hx, hy, hz = (float(c) for c in half_extents)
        return cls(f"box:{_fnum(hx)},{_fnum(hy)},{_fnum(hz)}")

    @classmethod
    def sphere(cls, radius: float) -> Collider:
        return cls(f"sphere:{_fnum(radius)}")

    @classmethod
    def capsule(cls, radius: float, length: float) -> Collider:
        return cls(f"capsule:{_fnum(radius)},{_fnum(length)}")

    @classmethod
    def cup(
        cls,
        outer_radius: float = 0.08,
        inner_radius: float = 0.068,
        height: float = 0.14,
        bottom_thickness: float = 0.015,
    ) -> Collider:
        return cls(
            f"cup:{_fnum(outer_radius)},{_fnum(inner_radius)},{_fnum(height)},{_fnum(bottom_thickness)}"
        )

    @classmethod
    def plane(cls, normal: Vec3 = (0.0, 1.0, 0.0), offset: float = 0.0) -> Collider:
        nx, ny, nz = (float(c) for c in normal)
        return cls(f"plane:{_fnum(nx)},{_fnum(ny)},{_fnum(nz)},{_fnum(offset)}")

    def format_spec(self) -> str:
        return self.spec

    @classmethod
    def coerce(cls, value: Collider | str | None) -> Collider:
        if value is None:
            return cls.box((0.1, 0.1, 0.1))
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            return cls(value.strip())
        raise TypeError(f"expected Collider or shape spec string, got {type(value).__name__}")


class MpmMaterial:
    """Base class for Layer-1 MPM continuum materials matching `gauge_model::world::MpmMaterialDecl`."""

    def format_spec(self) -> str:
        raise NotImplementedError

    @classmethod
    def coerce(cls, value: MpmMaterial | str | None) -> str:
        if value is None:
            return MpmLiquid().format_spec()
        if isinstance(value, MpmMaterial):
            return value.format_spec()
        if isinstance(value, str):
            return value.strip()
        raise TypeError(f"expected MpmMaterial or material spec string, got {type(value).__name__}")


@dataclass(frozen=True)
class MpmLiquid(MpmMaterial):
    """Weakly-compressible MLS-MPM liquid."""

    bulk_modulus: float = 300.0
    gamma: float = 3.0
    viscosity: float = 0.04

    def format_spec(self) -> str:
        return f"liquid:{_fnum(self.bulk_modulus)},{_fnum(self.gamma)},{_fnum(self.viscosity)}"


@dataclass(frozen=True)
class MpmNeoHookean(MpmMaterial):
    """Hyperelastic Neo-Hookean MLS-MPM solid."""

    youngs_modulus: float = 5000.0
    poisson_ratio: float = 0.3

    def format_spec(self) -> str:
        return f"neo_hookean:{_fnum(self.youngs_modulus)},{_fnum(self.poisson_ratio)}"


@dataclass(frozen=True)
class MpmSnow(MpmMaterial):
    """Elastoplastic snow with critical stretch/compression clamping & hardening."""

    youngs_modulus: float = 140_000.0
    poisson_ratio: float = 0.2
    critical_compression: float = 0.025
    critical_stretch: float = 0.0075
    hardening: float = 10.0

    def format_spec(self) -> str:
        return (
            f"snow:{_fnum(self.youngs_modulus)},{_fnum(self.poisson_ratio)},"
            f"{_fnum(self.critical_compression)},{_fnum(self.critical_stretch)},{_fnum(self.hardening)}"
        )


@dataclass(frozen=True)
class MpmSand(MpmMaterial):
    """Drucker-Prager granular sand continuum."""

    youngs_modulus: float = 35_370.0
    poisson_ratio: float = 0.3
    friction_angle_deg: float = 30.0
    cohesion: float = 0.0

    def format_spec(self) -> str:
        return (
            f"sand:{_fnum(self.youngs_modulus)},{_fnum(self.poisson_ratio)},"
            f"{_fnum(self.friction_angle_deg)},{_fnum(self.cohesion)}"
        )


@dataclass(frozen=True)
class MpmMetal(MpmMaterial):
    """Von Mises elastoplastic metal with isotropic hardening."""

    youngs_modulus: float = 1_000_000.0
    poisson_ratio: float = 0.3
    yield_stress: float = 5000.0
    hardening: float = 0.1

    def format_spec(self) -> str:
        return (
            f"metal:{_fnum(self.youngs_modulus)},{_fnum(self.poisson_ratio)},"
            f"{_fnum(self.yield_stress)},{_fnum(self.hardening)}"
        )


@dataclass(frozen=True)
class FluidAdvection:
    """Declarative Eulerian fluid velocity advection scheme matching `gauge_model::world::FluidAdvectionDecl`."""

    spec: str

    @classmethod
    def maccormack(cls) -> FluidAdvection:
        return cls("maccormack")

    @classmethod
    def covector_flow_map(cls, reinit_interval: int = 4) -> FluidAdvection:
        if isinstance(reinit_interval, bool) or int(reinit_interval) < 1:
            raise ValueError(f"covector_flow_map requires reinit_interval >= 1, got {reinit_interval!r}")
        return cls(f"covector_flow_map:{int(reinit_interval)}")

    def format_spec(self) -> str:
        return self.spec

    @classmethod
    def coerce(cls, value: FluidAdvection | str | None) -> str:
        if value is not None and not isinstance(value, (cls, str)):
            raise TypeError(f"expected FluidAdvection or advection spec string, got {type(value).__name__}")
        return _coerce_fluid_advection_spec(value)


@dataclass(frozen=True)
class FluidTurbulence:
    """Declarative Eulerian fluid subgrid turbulence model matching `gauge_model::world::FluidTurbulenceDecl`."""

    spec: str

    @classmethod
    def legacy_vorticity(cls) -> FluidTurbulence:
        return cls("legacy_vorticity")

    @classmethod
    def none(cls) -> FluidTurbulence:
        return cls("none")

    @classmethod
    def wave_packet_sgs(
        cls,
        strength: float = 0.18,
        viscosity: float = 2e-4,
        energy_budget_eta: float = 0.0,
    ) -> FluidTurbulence:
        return cls(
            f"wave_packet_sgs:{_fnum(strength)},{_fnum(viscosity)},{_fnum(energy_budget_eta)}"
        )

    @classmethod
    def symplectic_reservoir_sgs(
        cls,
        gamma_helical: float = 0.25,
        gamma_curl: float = 0.15,
        eddy_viscosity: float = 0.02,
        t_sgs_scale: float = 0.25,
        vorticity_mode: bool = False,
        seed: int = 0,
    ) -> FluidTurbulence:
        if isinstance(seed, bool) or int(seed) < 0:
            raise ValueError(f"symplectic_reservoir_sgs requires seed >= 0, got {seed!r}")
        vm = 1 if vorticity_mode else 0
        return cls(
            f"symplectic_reservoir_sgs:{_fnum(gamma_helical)},{_fnum(gamma_curl)},"
            f"{_fnum(eddy_viscosity)},{_fnum(t_sgs_scale)},{vm},{int(seed)}"
        )

    def format_spec(self) -> str:
        return self.spec

    @classmethod
    def coerce(cls, value: FluidTurbulence | str | None) -> str:
        if value is not None and not isinstance(value, (cls, str)):
            raise TypeError(f"expected FluidTurbulence or turbulence spec string, got {type(value).__name__}")
        return _coerce_fluid_turbulence_spec(value)


@dataclass(frozen=True)
class FluidMultiphase:
    """Declarative two-phase liquid-gas level-set spec matching `gauge_model::world::FluidMultiphaseDecl`."""

    spec: str

    @classmethod
    def water_air(cls, interface_y: float = 0.25) -> FluidMultiphase:
        return cls.custom(1000.0, 1.2, 0.072, interface_y)

    @classmethod
    def custom(
        cls,
        rho_heavy: float = 1000.0,
        rho_light: float = 1.2,
        surface_tension_sigma: float = 0.072,
        interface_y: float = 0.25,
    ) -> FluidMultiphase:
        rh = float(rho_heavy)
        rl = float(rho_light)
        sig = float(surface_tension_sigma)
        iy = float(interface_y)
        if not (math.isfinite(rh) and rh > 0.0 and math.isfinite(rl) and rl > 0.0):
            raise ValueError(f"FluidMultiphase requires finite positive densities, got ({rh!r}, {rl!r})")
        if not math.isfinite(sig) or sig < 0.0:
            raise ValueError(f"FluidMultiphase requires finite surface_tension_sigma >= 0, got {sig!r}")
        if not math.isfinite(iy):
            raise ValueError(f"FluidMultiphase requires finite interface_y, got {iy!r}")
        return cls(f"{_fnum(rh)},{_fnum(rl)},{_fnum(sig)},{_fnum(iy)}")

    def format_spec(self) -> str:
        return self.spec

    @classmethod
    def coerce(cls, value: FluidMultiphase | dict[str, Any] | str | bool | None) -> str | None:
        return _coerce_fluid_multiphase_spec(value)


@dataclass(frozen=True)
class MpmIntegrator:
    """Declarative MPM time-integration scheme matching `gauge_model::world::MpmIntegratorDecl`."""

    spec: str

    @classmethod
    def explicit_apic(cls) -> MpmIntegrator:
        return cls("explicit_apic")

    @classmethod
    def implicit_cg(cls, max_cg_iters: int = 32, tol: float = 1e-4) -> MpmIntegrator:
        if isinstance(max_cg_iters, bool) or int(max_cg_iters) < 1:
            raise ValueError(f"implicit_cg requires max_cg_iters >= 1, got {max_cg_iters!r}")
        tol_f = float(tol)
        if not math.isfinite(tol_f) or tol_f <= 0.0:
            raise ValueError(f"implicit_cg requires finite tol > 0, got {tol!r}")
        return cls(f"implicit_cg:{int(max_cg_iters)},{_fnum(tol_f)}")

    def format_spec(self) -> str:
        return self.spec

    @classmethod
    def coerce(cls, value: MpmIntegrator | str | None) -> str:
        if value is not None and not isinstance(value, (cls, str)):
            raise TypeError(f"expected MpmIntegrator or integrator spec string, got {type(value).__name__}")
        return _coerce_mpm_integrator_spec(value)


@dataclass(frozen=True)
class SimReport:
    """Structured simulation / USD bake report returned by `World.export_usd()`."""

    solver: str
    frames: int
    fps: float
    piece_count: int = 0
    min_y: float = 0.0
    max_speed: float = 0.0
    final_positions: tuple[tuple[float, float, float], ...] = ()
    usd_out: Path | None = None
    usd_bytes: int = 0
    gpu_accelerated: bool = False
    foley_event_count: int = 0
    domains_baked: dict[str, int] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> SimReport:
        usd_raw = data.get("usd_out")
        positions = tuple(
            (float(p[0]), float(p[1]), float(p[2]))
            for p in (data.get("final_positions") or ())
            if len(p) == 3
        )
        raw_domains = data.get("domains_baked")
        domains_baked = (
            {str(k): int(v) for k, v in raw_domains.items()}
            if isinstance(raw_domains, dict)
            else {}
        )
        return cls(
            solver=str(data.get("solver", "world_bake")),
            frames=int(data.get("frames", 0)),
            fps=float(data.get("fps", 24.0)),
            piece_count=int(data.get("piece_count", 0)),
            min_y=float(data.get("min_y", 0.0)),
            max_speed=float(data.get("max_speed", 0.0)),
            final_positions=positions,
            usd_out=Path(usd_raw) if usd_raw else None,
            usd_bytes=int(data.get("usd_bytes", 0)),
            gpu_accelerated=bool(data.get("gpu_accelerated", False)),
            foley_event_count=int(data.get("foley_event_count", 0)),
            domains_baked=domains_baked,
            raw=dict(data),
        )


@dataclass(frozen=True)
class InverseDesignReport:
    """Structured report returned by `World.optimize()` (`world.optimize` RPC)."""

    name: str
    point_count: int
    optimized_param_indices: tuple[int, ...]
    optimized_params: tuple[float, ...]
    initial_loss: float
    final_loss: float
    grad_norm: float
    iterations: int
    converged: bool
    used_implicit_adjoint: bool = False
    used_contact_saltation: bool = False
    saltation_events_applied: int = 0
    used_nilsas: bool = False
    nilsas_regime_used: str | None = None
    used_acoustic_adjoint: bool = False
    used_coupled_multiphysics_rollout: bool = False
    optimized_annotation_ids: tuple[str, ...] = ()
    optimized_annotations: tuple[dict[str, Any], ...] = ()
    achieved_ee_pos: tuple[float, float, float] | None = None
    achieved_body_pos: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    achieved_chip_temps_k: dict[str, float] = field(default_factory=dict)
    achieved_audio_rms: float | None = None
    achieved_image_mse: float | None = None
    optimized_materials: dict[str, Any] | None = None
    control_optimization: dict[str, Any] | None = None
    final_centroid: tuple[float, float, float] = (0.0, 0.0, 0.0)
    final_rms_extent: tuple[float, float, float] = (0.0, 0.0, 0.0)
    usd_out: Path | None = None
    usd_bytes: int = 0
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> InverseDesignReport:
        c = data.get("final_centroid") or (0.0, 0.0, 0.0)
        e = data.get("final_rms_extent") or (0.0, 0.0, 0.0)
        usd_raw = data.get("usd_out")
        ctrl_opt = data.get("control_optimization")
        opt_anns = tuple(
            dict(a)
            for a in (data.get("optimized_annotations") or ())
            if isinstance(a, dict)
        )
        ee_raw = data.get("achieved_ee_pos")
        ee_pos = (
            (float(ee_raw[0]), float(ee_raw[1]), float(ee_raw[2]))
            if isinstance(ee_raw, (list, tuple)) and len(ee_raw) == 3
            else None
        )
        body_raw = data.get("achieved_body_pos")
        body_pos: dict[str, tuple[float, float, float]] = {}
        if isinstance(body_raw, dict):
            for k, v in body_raw.items():
                if isinstance(v, (list, tuple)) and len(v) == 3:
                    body_pos[str(k)] = (float(v[0]), float(v[1]), float(v[2]))
        chips_raw = data.get("achieved_chip_temps_k")
        chip_temps = (
            {str(k): float(v) for k, v in chips_raw.items()}
            if isinstance(chips_raw, dict)
            else {}
        )
        audio_rms_raw = data.get("achieved_audio_rms")
        image_mse_raw = data.get("achieved_image_mse")
        opt_mats_raw = data.get("optimized_materials")
        return cls(
            name=str(data.get("name", "inverse_design")),
            point_count=int(data.get("point_count", 0)),
            optimized_param_indices=tuple(int(i) for i in (data.get("optimized_param_indices") or ())),
            optimized_params=tuple(float(v) for v in (data.get("optimized_params") or ())),
            initial_loss=float(data.get("initial_loss", 0.0)),
            final_loss=float(data.get("final_loss", 0.0)),
            grad_norm=float(data.get("grad_norm", 0.0)),
            iterations=int(data.get("iterations", 0)),
            converged=bool(data.get("converged", False)),
            used_implicit_adjoint=bool(data.get("used_implicit_adjoint", False)),
            used_contact_saltation=bool(data.get("used_contact_saltation", False)),
            saltation_events_applied=int(data.get("saltation_events_applied", 0)),
            used_nilsas=bool(data.get("used_nilsas", False)),
            nilsas_regime_used=str(data["nilsas_regime_used"]) if data.get("nilsas_regime_used") is not None else None,
            used_acoustic_adjoint=bool(data.get("used_acoustic_adjoint", False)),
            used_coupled_multiphysics_rollout=bool(data.get("used_coupled_multiphysics_rollout", False)),
            optimized_annotation_ids=tuple(str(s) for s in (data.get("optimized_annotation_ids") or ())),
            optimized_annotations=opt_anns,
            achieved_ee_pos=ee_pos,
            achieved_body_pos=body_pos,
            achieved_chip_temps_k=chip_temps,
            achieved_audio_rms=float(audio_rms_raw) if audio_rms_raw is not None else None,
            achieved_image_mse=float(image_mse_raw) if image_mse_raw is not None else None,
            optimized_materials=dict(opt_mats_raw) if isinstance(opt_mats_raw, dict) else None,
            control_optimization=dict(ctrl_opt) if isinstance(ctrl_opt, dict) else None,
            final_centroid=(float(c[0]), float(c[1]), float(c[2])),
            final_rms_extent=(float(e[0]), float(e[1]), float(e[2])),
            usd_out=Path(usd_raw) if usd_raw else None,
            usd_bytes=int(data.get("usd_bytes", 0)),
            raw=dict(data),
        )


# The world
# ---------------------------------------------------------------------------


class World:
    """Unified Layer-1 4D World: visual objects, lights, camera, spatial frame, multirate
    `Flicks` clock strata, and Exterior-GENERIC `PhysicsSystem` compiled deterministically to
    canonical `.gauge` IR (`to_gauge()`, `to_project()`, `to_env()`, `to_vec_env()`, `optimize()`,
    `export_usd()`, `export_dataset()`).

    Defaults to canonical Right-Handed Y-up SI meters (`frame="metric_y_up"`). Legacy NLE
    Y-down frame-height scenes pass `frame="legacy_y_down"` (or `"legacy_frame_heights_y_down"`).
    """

    def __init__(
        self,
        *,
        size: tuple[int, int] = (1280, 720),
        fps: float = 30.0,
        duration_s: float = 2.0,
        out_dir: str | Path | None = None,
        camera: WorldCamera | None = None,
        frame: SpatialFrameLiteral = "metric_y_up",
        clock_strata: ClockStrata | dict[str, Any] | Sequence[int] | None = None,
        gravity: Vec3 | None = None,
        ground_y: float | None = 0.0,
        substeps: int | None = None,
    ) -> None:
        self.size: tuple[int, int] = (int(size[0]), int(size[1]))
        self.fps: float = float(fps)
        self.duration_s: float = max(1.0 / max(self.fps, 1.0), float(duration_s))
        self.aspect: float = self.size[0] / max(1, self.size[1])
        self.out_dir: Path = (
            Path(out_dir).resolve()
            if out_dir is not None
            else Path(tempfile.mkdtemp(prefix="gauge_world_"))
        )
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.frame: str = _normalize_frame(frame)
        self.clock_strata: ClockStrata | None = ClockStrata.coerce(clock_strata)
        self._explicit_physics: bool = (
            gravity is not None or substeps is not None or ground_y != 0.0
        )
        self._has_physics: bool = self._explicit_physics
        self.gravity: Vec3 = (
            (float(gravity[0]), float(gravity[1]), float(gravity[2]))
            if gravity is not None
            else (0.0, -9.81, 0.0)
        )
        self.ground_y: float | None = None if ground_y is None else float(ground_y)
        self.substeps: int = max(1, int(substeps)) if substeps is not None else 4
        self._physics_domains: list[dict[str, Any]] = []
        self._physics_ports: list[dict[str, Any]] = []
        self._physics_sensors: list[dict[str, Any]] = []
        self._physics_emitters: list[dict[str, Any]] = []
        self._physics_lights: list[dict[str, Any]] = []
        self._physics_media_sources: list[dict[str, Any]] = []
        self._physics_annotations: list[dict[str, Any]] = []
        self._mirrored_physics_ids: set[str] = set()
        self._output_cuts: list[dict[str, Any]] = []
        self._output_optical_ops: list[dict[str, Any]] = []
        self._output_audio_ops: list[dict[str, Any]] = []
        self._output_overlays: list[dict[str, Any]] = []

        self.camera: WorldCamera = camera if camera is not None else WorldCamera(aspect=self.aspect)
        self._objects: dict[str, WorldObject] = {}
        self._object_order: list[str] = []
        self._lights: dict[str, WorldLight] = {}
        self._light_order: list[str] = []
        # Clip ids this world wrote to or read from its `project.gauge`, by what they are
        # ("camera" | "light" | "object" | "meta"): what `save()` may replace or retire.
        self._owned_clips: dict[str, str] = {}
        # The last document `_anchor_meta` loaded on trial, and what it loaded as.
        self._trial_memo: tuple[Any, World] | None = None
        # What `_emit` worked out, and the state of the world it worked it out for.
        self._emit_memo: dict[str, tuple[Any, dict[str, Any]]] = {}
        # Asset files each staged proposal created: what `discard_proposal()` may remove.
        self._staged_assets: dict[str, list[str]] = {}

    @property
    def physics(self) -> dict[str, Any] | None:
        """Return the declarative Layer-1 `PhysicsSystem` dictionary, or `None` if unused."""
        if (
            not self._has_physics
            and not self._physics_domains
            and not self._physics_ports
            and not self._physics_sensors
            and not self._physics_emitters
            and not self._physics_lights
            and not self._physics_media_sources
            and not self._physics_annotations
        ):
            return None
        out: dict[str, Any] = {
            "gravity": [float(c) for c in self.gravity],
            "ground_y": self.ground_y,
            "substeps": max(1, int(self.substeps)),
            "domains": [dict(d) for d in self._physics_domains],
            "ports": [dict(p) for p in self._physics_ports],
            "sensors": [dict(s) for s in self._physics_sensors],
            "emitters": [dict(e) for e in self._physics_emitters],
            "annotations": [dict(a) for a in self._physics_annotations],
        }
        if self._physics_lights:
            out["lights"] = [dict(lt) for lt in self._physics_lights]
        if self._physics_media_sources:
            out["media_sources"] = [dict(ms) for ms in self._physics_media_sources]
        return out

    @property
    def output(self) -> dict[str, Any] | None:
        """Return the thin Layer-E `OutputGraph` dictionary, or `None` if empty."""
        if (
            not self._output_cuts
            and not self._output_optical_ops
            and not self._output_audio_ops
            and not self._output_overlays
        ):
            return None
        out: dict[str, Any] = {}
        if self._output_cuts:
            out["cuts"] = [dict(c) for c in self._output_cuts]
        if self._output_optical_ops:
            out["optical_ops"] = [dict(op) for op in self._output_optical_ops]
        if self._output_audio_ops:
            out["audio_ops"] = [dict(op) for op in self._output_audio_ops]
        if self._output_overlays:
            out["overlays"] = [dict(ov) for ov in self._output_overlays]
        return out

    @property
    def physics_domains(self) -> list[dict[str, Any]]:
        return list(self._physics_domains)

    @property
    def physics_ports(self) -> list[dict[str, Any]]:
        return list(self._physics_ports)

    @property
    def physics_sensors(self) -> list[dict[str, Any]]:
        return list(self._physics_sensors)

    @property
    def physics_emitters(self) -> list[dict[str, Any]]:
        return list(self._physics_emitters)

    @property
    def physics_lights(self) -> list[dict[str, Any]]:
        return list(self._physics_lights)

    @property
    def physics_media_sources(self) -> list[dict[str, Any]]:
        return list(self._physics_media_sources)

    @property
    def physics_annotations(self) -> list[dict[str, Any]]:
        return list(self._physics_annotations)

    def _replace_or_append_entry(self, entries: list[dict[str, Any]], entry: dict[str, Any]) -> None:
        self._has_physics = True
        eid = entry["id"]
        if entries is self._physics_domains:
            self._mirrored_physics_ids.discard(eid)
        for i, existing in enumerate(entries):
            if existing.get("id") == eid:
                entries[i] = entry
                return
        entries.append(entry)

    def _remove_physics_domain(self, domain_id: str) -> None:
        self._physics_domains = [d for d in self._physics_domains if d.get("id") != domain_id]
        self._mirrored_physics_ids.discard(domain_id)
        if (
            not self._explicit_physics
            and not self._physics_domains
            and not self._physics_ports
            and not self._physics_sensors
            and not self._physics_emitters
            and not self._physics_lights
            and not self._physics_media_sources
            and not self._physics_annotations
        ):
            self._has_physics = False

    def _apply_physics_dict(self, phys: dict[str, Any] | None) -> None:
        """Replace this world's declarative `PhysicsSystem` state from a parsed/normalized dict (or clear it)."""
        self._mirrored_physics_ids.clear()
        if not isinstance(phys, dict):
            self._explicit_physics = False
            self._has_physics = False
            self.gravity = (0.0, -9.81, 0.0)
            self.ground_y = 0.0
            self.substeps = 4
            self._physics_domains = []
            self._physics_ports = []
            self._physics_sensors = []
            self._physics_emitters = []
            self._physics_lights = []
            self._physics_media_sources = []
            self._physics_annotations = []
            return
        norm = _normalize_physics_dict(phys)
        g = norm["gravity"]
        self.gravity = (float(g[0]), float(g[1]), float(g[2]))
        self.ground_y = norm["ground_y"]
        self.substeps = max(1, int(norm["substeps"]))
        self._physics_domains = norm["domains"]
        self._physics_ports = norm["ports"]
        self._physics_sensors = norm["sensors"]
        self._physics_emitters = norm["emitters"]
        self._physics_lights = list(norm.get("lights") or ())
        self._physics_media_sources = list(norm.get("media_sources") or ())
        self._physics_annotations = norm["annotations"]
        self._explicit_physics = (
            self.gravity != (0.0, -9.81, 0.0)
            or self.substeps != 4
            or self.ground_y != 0.0
            or (
                not self._physics_domains
                and not self._physics_ports
                and not self._physics_sensors
                and not self._physics_emitters
                and not self._physics_lights
                and not self._physics_media_sources
                and not self._physics_annotations
            )
        )
        self._has_physics = True

    def _apply_output_dict(self, output: dict[str, Any] | None) -> None:
        """Replace this world's Layer-E `OutputGraph` state from a parsed/normalized dict (or clear it)."""
        if not isinstance(output, dict):
            self._output_cuts = []
            self._output_optical_ops = []
            self._output_audio_ops = []
            self._output_overlays = []
            return
        norm = _normalize_output_dict(output)
        self._output_cuts = list(norm.get("cuts") or ())
        self._output_optical_ops = list(norm.get("optical_ops") or ())
        self._output_audio_ops = list(norm.get("audio_ops") or ())
        self._output_overlays = list(norm.get("overlays") or ())

    def add_rigid(
        self,
        id: str,
        *,
        pos: Vec3 | None = None,
        q_wxyz: Sequence[float] | None = None,
        pose: SE3 | None = None,
        vel: Vec3 = (0.0, 0.0, 0.0),
        linear_vel: Vec3 | None = None,
        omega: Vec3 = (0.0, 0.0, 0.0),
        ang_vel: Vec3 | None = None,
        angular_vel: Vec3 | None = None,
        mass: float = 1.0,
        restitution: float = 0.2,
        friction: float = 0.5,
        collider: Collider | str | None = None,
        shape: Collider | str | None = None,
        color: Vec3 = (0.75, 0.35, 0.22),
        is_static: bool = False,
        static: bool | None = None,
    ) -> World:
        """Add a rigid-body domain (`body`) to this world's `PhysicsSystem`."""
        eff_pos, eff_q = _resolve_pose_fields(pose, pos, q_wxyz)
        eff_vel = _vec3_finite(linear_vel if linear_vel is not None else vel, "vel")
        eff_omega = _vec3_finite(
            angular_vel if angular_vel is not None else (ang_vel if ang_vel is not None else omega),
            "omega",
        )
        col = Collider.coerce(collider if collider is not None else shape)
        stat = bool(static) if static is not None else bool(is_static)
        self._replace_or_append_entry(
            self._physics_domains,
            {
                "kind": "body",
                "id": str(id),
                "pos": eff_pos,
                "q_wxyz": eff_q,
                "vel": eff_vel,
                "omega": eff_omega,
                "mass": float(mass),
                "restitution": float(restitution),
                "friction": float(friction),
                "shape": col.format_spec(),
                "color": [float(c) for c in color],
                "is_static": stat,
            },
        )
        return self

    def add_fracture(
        self,
        id: str,
        graph: Any,
        *,
        density: float = 2400.0,
        glue_strength: float = 50.0,
        glue: float | None = None,
        restitution: float = 0.2,
        friction: float = 0.5,
    ) -> World:
        """Add an RBD Voronoi fracture domain (`fracture`) seeded from a `Geo` DAG."""
        self._replace_or_append_entry(
            self._physics_domains,
            {
                "kind": "fracture",
                "id": str(id),
                "graph": _graph_to_spec_dict(graph),
                "density": float(density),
                "glue": float(glue if glue is not None else glue_strength),
                "restitution": float(restitution),
                "friction": float(friction),
            },
        )
        return self

    def add_cloth(
        self,
        id: str,
        graph: Any,
        *,
        stretch: float = 10.0,
        bend: float = 0.1,
        damping: float = 0.02,
        use_ipc: bool = False,
        ipc: bool | None = None,
        pinned_vertices: Sequence[int] = (),
        pins: Sequence[int] | None = None,
        area_density: float | None = None,
        contact_margin: float | None = None,
        margin: float | None = None,
        self_collision: bool = False,
    ) -> World:
        """Add a DEC / IPC deformable cloth domain (`cloth`) seeded from a `Geo` DAG."""
        pin_list = [int(v) for v in (pins if pins is not None else pinned_vertices)]
        if any(v < 0 for v in pin_list):
            raise ValueError(f"cloth `{id}` pinned_vertices must be non-negative integers, got {pin_list!r}")
        entry: dict[str, Any] = {
            "kind": "cloth",
            "id": str(id),
            "graph": _graph_to_spec_dict(graph),
            "stretch": float(stretch),
            "bend": float(bend),
            "damping": float(damping),
            "ipc": bool(ipc) if ipc is not None else bool(use_ipc),
            "pins": pin_list,
        }
        if area_density is not None:
            rho = float(area_density)
            if not math.isfinite(rho) or rho <= 0.0:
                raise ValueError(f"cloth `{id}` requires area_density > 0, got {area_density!r}")
            entry["area_density"] = rho
        cm_raw = margin if margin is not None else contact_margin
        if cm_raw is not None:
            cm = float(cm_raw)
            if not math.isfinite(cm) or cm <= 0.0:
                raise ValueError(f"cloth `{id}` requires contact_margin > 0, got {cm_raw!r}")
            entry["contact_margin"] = cm
        if self_collision:
            entry["self_collision"] = True
        self._replace_or_append_entry(self._physics_domains, entry)
        return self

    def add_tet_fem(
        self,
        id: str,
        graph: Any,
        *,
        youngs: float = 5000.0,
        poisson: float = 0.3,
        density: float = 1000.0,
        damping: float | None = None,
        pinned_vertices: Sequence[int] = (),
        pins: Sequence[int] | None = None,
    ) -> World:
        """Add a tetrahedral FEM volumetric solid domain (`tet_fem`)."""
        pin_list = [int(v) for v in (pins if pins is not None else pinned_vertices)]
        if any(v < 0 for v in pin_list):
            raise ValueError(f"tet_fem `{id}` pinned_vertices must be non-negative integers, got {pin_list!r}")
        entry: dict[str, Any] = {
            "kind": "tet_fem",
            "id": str(id),
            "graph": _graph_to_spec_dict(graph),
            "youngs": float(youngs),
            "poisson": float(poisson),
            "density": float(density),
        }
        if damping is not None:
            damp = float(damping)
            if not math.isfinite(damp) or damp < 0.0:
                raise ValueError(f"tet_fem `{id}` requires damping >= 0, got {damping!r}")
            entry["damping"] = damp
        if pin_list:
            entry["pins"] = pin_list
        self._replace_or_append_entry(self._physics_domains, entry)
        return self

    def add_mpm(
        self,
        id: str,
        graph: Any,
        *,
        material: MpmMaterial | str | None = None,
        dims: tuple[int, int, int] = (16, 16, 16),
        voxel_size: float = 0.1,
        voxel: float | None = None,
        origin: Vec3 = (0.0, 0.0, 0.0),
        density: float = 1000.0,
        particle_spacing: float | None = None,
        spacing: float | None = None,
        initial_velocity: Vec3 = (0.0, 0.0, 0.0),
        vel: Vec3 | None = None,
        integrator: MpmIntegrator | str | None = None,
        flip_ratio: float = 0.0,
        flip: float | None = None,
        boundary_friction: float | None = None,
        friction: float | None = None,
        cfl: float | None = None,
        field_wrangle: str | None = None,
        wrangle: str | None = None,
    ) -> World:
        """Add an MLS-MPM/APIC continuum domain (`mpm`) supporting Liquid/NeoHookean/Snow/Sand/Metal."""
        fw = wrangle if wrangle is not None else field_wrangle
        entry: dict[str, Any] = {
            "kind": "mpm",
            "id": str(id),
            "graph": _graph_to_spec_dict(graph),
            "material": MpmMaterial.coerce(material),
            "dims": [int(dims[0]), int(dims[1]), int(dims[2])],
            "voxel": float(voxel if voxel is not None else voxel_size),
            "origin": [float(c) for c in origin],
            "density": float(density),
        }
        sp_raw = spacing if spacing is not None else particle_spacing
        if sp_raw is not None:
            sp = float(sp_raw)
            if not math.isfinite(sp) or sp <= 0.0:
                raise ValueError(f"mpm `{id}` requires particle_spacing > 0, got {sp_raw!r}")
            entry["particle_spacing"] = sp
        v0 = _vec3_finite(vel if vel is not None else initial_velocity, "initial_velocity")
        if any(c != 0.0 for c in v0):
            entry["initial_velocity"] = v0
        integ = MpmIntegrator.coerce(integrator)
        if integ != "explicit_apic":
            entry["integrator"] = integ
        fl = float(flip if flip is not None else flip_ratio)
        if not math.isfinite(fl) or not (0.0 <= fl <= 1.0):
            raise ValueError(f"mpm `{id}` requires flip_ratio in [0, 1], got {fl!r}")
        if fl != 0.0:
            entry["flip_ratio"] = fl
        mu_raw = friction if friction is not None else boundary_friction
        if mu_raw is not None:
            mu = float(mu_raw)
            if not math.isfinite(mu) or mu < 0.0:
                raise ValueError(f"mpm `{id}` requires boundary_friction >= 0, got {mu_raw!r}")
            entry["boundary_friction"] = mu
        if cfl is not None:
            cfl_f = float(cfl)
            if not math.isfinite(cfl_f) or cfl_f <= 0.0:
                raise ValueError(f"mpm `{id}` requires cfl > 0, got {cfl!r}")
            entry["cfl"] = cfl_f
        if fw is not None:
            entry["wrangle"] = str(fw)
        self._replace_or_append_entry(self._physics_domains, entry)
        return self

    def add_fluid(
        self,
        id: str,
        *,
        dims: tuple[int, int, int] = (16, 16, 16),
        voxel_size: float = 0.1,
        voxel: float | None = None,
        origin: Vec3 = (0.0, 0.0, 0.0),
        buoyancy: float = 1.5,
        vorticity: float = 0.2,
        advection: FluidAdvection | str | None = None,
        turbulence: FluidTurbulence | str | None = None,
        open_top: bool = True,
        use_mgpcg: bool = True,
        mgpcg: bool | None = None,
        density_dissipation: float | None = None,
        dissipation: float | None = None,
        temperature_cooling: float | None = None,
        cooling: float | None = None,
        multiphase: FluidMultiphase | dict[str, Any] | str | bool | None = None,
        field_wrangle: str | None = None,
        wrangle: str | None = None,
    ) -> World:
        """Add an Eulerian 3D MAC pyro/smoke/multiphase fluid domain (`fluid`)."""
        fw = wrangle if wrangle is not None else field_wrangle
        entry: dict[str, Any] = {
            "kind": "fluid",
            "id": str(id),
            "dims": [int(dims[0]), int(dims[1]), int(dims[2])],
            "voxel": float(voxel if voxel is not None else voxel_size),
            "origin": [float(c) for c in origin],
            "buoyancy": float(buoyancy),
            "vorticity": float(vorticity),
        }
        adv = FluidAdvection.coerce(advection)
        if adv != "maccormack":
            entry["advection"] = adv
        turb = FluidTurbulence.coerce(turbulence)
        if turb != "legacy_vorticity":
            entry["turbulence"] = turb
        if not bool(open_top):
            entry["open_top"] = False
        um = bool(mgpcg) if mgpcg is not None else bool(use_mgpcg)
        if not um:
            entry["use_mgpcg"] = False
        diss_raw = dissipation if dissipation is not None else density_dissipation
        if diss_raw is not None:
            diss = float(diss_raw)
            if not math.isfinite(diss) or diss < 0.0:
                raise ValueError(f"fluid `{id}` requires density_dissipation >= 0, got {diss_raw!r}")
            entry["density_dissipation"] = diss
        cool_raw = cooling if cooling is not None else temperature_cooling
        if cool_raw is not None:
            cool = float(cool_raw)
            if not math.isfinite(cool) or cool < 0.0:
                raise ValueError(f"fluid `{id}` requires temperature_cooling >= 0, got {cool_raw!r}")
            entry["temperature_cooling"] = cool
        mp = FluidMultiphase.coerce(multiphase)
        if mp is not None:
            entry["multiphase"] = mp
        if fw is not None:
            entry["wrangle"] = str(fw)
        self._replace_or_append_entry(self._physics_domains, entry)
        return self

    def add_articulation(
        self,
        id: str,
        *,
        urdf: str | None = None,
        urdf_xml: str | None = None,
        pos: Vec3 | None = None,
        q_wxyz: Sequence[float] | None = None,
        pose: SE3 | None = None,
        initial_q: Sequence[float] = (),
        q0: Sequence[float] | None = None,
        use_hydroelastic: bool = False,
        hydroelastic: bool | None = None,
        enable_self_collision: bool = False,
        self_collision: bool | None = None,
        hydroelastic_modulus: float | None = None,
        hydro_modulus: float | None = None,
    ) -> World:
        """Add a Featherstone O(n) ABA articulated robot domain (`articulation`)."""
        eff_pos, eff_q = _resolve_pose_fields(pose, pos, q_wxyz)
        xml = urdf_xml if urdf_xml is not None else urdf
        q_init = [float(v) for v in (q0 if q0 is not None else initial_q)]
        uh = bool(hydroelastic) if hydroelastic is not None else bool(use_hydroelastic)
        sc = bool(self_collision) if self_collision is not None else bool(enable_self_collision)
        entry: dict[str, Any] = {
            "kind": "articulation",
            "id": str(id),
            "pos": eff_pos,
            "q_wxyz": eff_q,
            "q0": q_init,
        }
        if uh:
            entry["use_hydroelastic"] = True
        if sc:
            entry["enable_self_collision"] = True
        hm_raw = hydro_modulus if hydro_modulus is not None else hydroelastic_modulus
        if hm_raw is not None:
            hm = float(hm_raw)
            if not math.isfinite(hm) or hm <= 0.0:
                raise ValueError(f"articulation `{id}` requires hydroelastic_modulus > 0, got {hm_raw!r}")
            entry["hydroelastic_modulus"] = hm
        if xml is not None:
            entry["urdf"] = str(xml)
        self._replace_or_append_entry(self._physics_domains, entry)
        return self

    def add_rod(
        self,
        id: str,
        points: Sequence[Vec3],
        *,
        radius: float = 0.01,
        density: float = 1200.0,
        stretch: float = 1e-4,
        bend: float = 1e-3,
        twist: float = 1e-3,
        pinned_nodes: Sequence[int] = (),
        pins: Sequence[int] | None = None,
    ) -> World:
        """Add a 1D Cosserat rod domain (`rod`)."""
        pin_list = [int(v) for v in (pins if pins is not None else pinned_nodes)]
        if any(v < 0 for v in pin_list):
            raise ValueError(f"rod `{id}` pinned_nodes must be non-negative integers, got {pin_list!r}")
        entry: dict[str, Any] = {
            "kind": "rod",
            "id": str(id),
            "points": [[float(c) for c in pt] for pt in points],
            "radius": float(radius),
            "density": float(density),
            "stretch": float(stretch),
            "bend": float(bend),
            "twist": float(twist),
        }
        if pin_list:
            entry["pins"] = pin_list
        self._replace_or_append_entry(self._physics_domains, entry)
        return self

    def add_acoustic_cavity(
        self,
        id: str,
        *,
        dims: tuple[int, int, int] = (8, 8, 8),
        voxel_size: float = 0.25,
        voxel: float | None = None,
        origin: Vec3 = (0.0, 0.0, 0.0),
        speed_of_sound: float = 343.0,
        c: float | None = None,
        air_density: float = 1.225,
        rho: float | None = None,
        absorption: float | None = None,
        material: str | None = None,
    ) -> World:
        """Add a 3D acoustic cavity domain (`cavity`)."""
        entry: dict[str, Any] = {
            "kind": "cavity",
            "id": str(id),
            "dims": [int(dims[0]), int(dims[1]), int(dims[2])],
            "voxel": float(voxel if voxel is not None else voxel_size),
            "origin": [float(c0) for c0 in origin],
            "c": float(c if c is not None else speed_of_sound),
            "rho": float(rho if rho is not None else air_density),
        }
        if absorption is not None:
            ab = float(absorption)
            if not math.isfinite(ab) or not (0.0 <= ab <= 1.0):
                raise ValueError(f"cavity `{id}` requires absorption in [0, 1], got {absorption!r}")
            entry["absorption"] = ab
        if material is not None:
            mat = str(material).strip()
            if mat:
                entry["material"] = mat
        self._replace_or_append_entry(self._physics_domains, entry)
        return self

    def add_chip_field(
        self,
        id: str,
        *,
        axiom_mask: int = 0,
        mask: int | None = None,
        dims: tuple[int, int, int] = (8, 8, 8),
        voxel_size: float = 1e-4,
        voxel: float | None = None,
        origin: Vec3 = (0.0, 0.0, 0.0),
    ) -> World:
        """Add a discrete exterior-calculus chip/EM cochain field domain (`chip`)."""
        self._replace_or_append_entry(
            self._physics_domains,
            {
                "kind": "chip",
                "id": str(id),
                "mask": int(mask if mask is not None else axiom_mask),
                "dims": [int(dims[0]), int(dims[1]), int(dims[2])],
                "voxel": float(voxel if voxel is not None else voxel_size),
                "origin": [float(c) for c in origin],
            },
        )
        return self

    def add_acoustic_body(
        self,
        id: str,
        graph: Any,
        *,
        pos: Vec3 | None = None,
        q_wxyz: Sequence[float] | None = None,
        pose: SE3 | None = None,
        material: str = "metal",
    ) -> World:
        """Add a 5-Atom Exterior-GENERIC physical acoustic instrument/resonator body (`acoustic_body`).

        Accepts a `gpy.AtomicGraph`, a serialized graph `dict`, or a JSON string.
        """
        did = str(id).strip()
        if not did:
            raise ValueError("acoustic_body requires a non-empty `id`")
        mat = str(material).strip() or "metal"
        if isinstance(graph, str):
            try:
                parsed = json.loads(graph)
            except ValueError as exc:
                raise ValueError(f"acoustic_body `{did}` graph must be valid JSON: {exc}") from exc
            if type(parsed) is not dict:
                raise ValueError(f"acoustic_body `{did}` graph JSON must be an object")
        elif not isinstance(graph, dict) and not hasattr(graph, "to_spec") and not hasattr(graph, "to_graph_spec"):
            raise TypeError(
                f"acoustic_body `{did}` expects an AtomicGraph, dict, or JSON string, got {type(graph).__name__}"
            )
        eff_pos, eff_q = _resolve_pose_fields(pose, pos, q_wxyz)
        self._replace_or_append_entry(
            self._physics_domains,
            {
                "kind": "acoustic_body",
                "id": did,
                "pos": list(eff_pos),
                "q_wxyz": list(eff_q),
                "material": mat,
                "graph": _normalize_atomic_graph_value(graph),
            },
        )
        return self

    def add_circuit(
        self,
        id: str,
        graph: Any,
        *,
        pos: Vec3 | None = None,
        q_wxyz: Sequence[float] | None = None,
        pose: SE3 | None = None,
    ) -> World:
        """Add a 5-Atom Exterior-GENERIC nonlinear analog circuit domain (`circuit`).

        Accepts a `gpy.AtomicGraph`, a serialized graph `dict`, or a JSON string.
        """
        did = str(id).strip()
        if not did:
            raise ValueError("circuit requires a non-empty `id`")
        if isinstance(graph, str):
            try:
                parsed = json.loads(graph)
            except ValueError as exc:
                raise ValueError(f"circuit `{did}` graph must be valid JSON: {exc}") from exc
            if type(parsed) is not dict:
                raise ValueError(f"circuit `{did}` graph JSON must be an object")
        elif not isinstance(graph, dict) and not hasattr(graph, "to_spec") and not hasattr(graph, "to_graph_spec"):
            raise TypeError(
                f"circuit `{did}` expects an AtomicGraph, dict, or JSON string, got {type(graph).__name__}"
            )
        eff_pos, eff_q = _resolve_pose_fields(pose, pos, q_wxyz)
        self._replace_or_append_entry(
            self._physics_domains,
            {
                "kind": "circuit",
                "id": did,
                "pos": list(eff_pos),
                "q_wxyz": list(eff_q),
                "graph": _normalize_atomic_graph_value(graph),
            },
        )
        return self

    def add_visual_mesh(
        self,
        id: str,
        *,
        asset_path: str | None = None,
        geo_graph: Any = None,
        graph: Any = None,
        pos: Vec3 | None = None,
        q_wxyz: Sequence[float] | None = None,
        pose: SE3 | None = None,
        scale: Vec3 = (1.0, 1.0, 1.0),
        is_environment_shell: bool = False,
        material_override: str | None = None,
    ) -> World:
        """Add a Layer-P `VisualMesh` domain (`visual_mesh`) backed by an asset path and/or `Geo` SOP graph."""
        did = str(id).strip()
        if not did:
            raise ValueError("visual_mesh requires a non-empty `id`")
        eff_pos, eff_q = _resolve_pose_fields(pose, pos, q_wxyz)
        eff_scale = _vec3_finite(scale, "scale")
        entry: dict[str, Any] = {
            "kind": "visual_mesh",
            "id": did,
            "pos": list(eff_pos),
            "q_wxyz": list(eff_q),
            "scale": list(eff_scale),
            "is_environment_shell": bool(is_environment_shell),
        }
        if asset_path is not None:
            entry["asset_path"] = str(asset_path)
        if material_override is not None:
            entry["material_override"] = str(material_override)
        eff_graph = geo_graph if geo_graph is not None else graph
        if eff_graph is not None:
            entry["graph"] = _graph_to_spec_dict(eff_graph)
        self._replace_or_append_entry(self._physics_domains, entry)
        return self

    def add_domain(self, kind: str, id: str, *args: Any, **kwargs: Any) -> World:
        """Unified Layer-1 domain entry point dispatching all 13 `PhysicsDomainSpec` variants."""
        key = str(kind).strip().lower().replace("-", "_")
        dispatch: dict[str, Any] = {
            "body": self.add_rigid,
            "rigid": self.add_rigid,
            "rigid_body": self.add_rigid,
            "fracture": self.add_fracture,
            "rbd_fracture": self.add_fracture,
            "cloth": self.add_cloth,
            "tet_fem": self.add_tet_fem,
            "fem": self.add_tet_fem,
            "soft_body": self.add_tet_fem,
            "tet": self.add_tet_fem,
            "mpm": self.add_mpm,
            "continuum": self.add_mpm,
            "fluid": self.add_fluid,
            "smoke": self.add_fluid,
            "pyro": self.add_fluid,
            "articulation": self.add_articulation,
            "robot": self.add_articulation,
            "urdf": self.add_articulation,
            "rod": self.add_rod,
            "cosserat_rod": self.add_rod,
            "cable": self.add_rod,
            "cavity": self.add_acoustic_cavity,
            "acoustic_cavity": self.add_acoustic_cavity,
            "room": self.add_acoustic_cavity,
            "chip": self.add_chip_field,
            "chip_field": self.add_chip_field,
            "chip_cochain_field": self.add_chip_field,
            "cochain_field": self.add_chip_field,
            "acoustic_body": self.add_acoustic_body,
            "instrument": self.add_acoustic_body,
            "resonator": self.add_acoustic_body,
            "circuit": self.add_circuit,
            "analog_circuit": self.add_circuit,
            "visual_mesh": self.add_visual_mesh,
            "mesh": self.add_visual_mesh,
        }
        builder = dispatch.get(key)
        if builder is None:
            raise ValueError(
                f"unknown physics domain kind `{kind}` (expected one of body, fracture, cloth, "
                "tet_fem, mpm, fluid, articulation, rod, cavity, chip, acoustic_body, circuit, visual_mesh)"
            )
        return builder(id, *args, **kwargs)

    def add_port(
        self,
        id: str,
        endpoint_a: str,
        endpoint_b: str,
        *,
        kind: str = "mechanical",
        z0: float = 1.0,
        z0_impedance: float | None = None,
        multirate_substeps: int | None = None,
        substeps: int | None = None,
    ) -> World:
        """Add a Z0-normalized Exterior-GENERIC Dirac coupling port (`port`)."""
        z_val = float(z0_impedance if z0_impedance is not None else z0)
        if not math.isfinite(z_val) or z_val <= 0.0:
            raise ValueError(f"Dirac port `{id}` requires z0 > 0, got {z_val!r}")
        sub = substeps if substeps is not None else multirate_substeps
        entry: dict[str, Any] = {
            "id": str(id),
            "a": str(endpoint_a),
            "b": str(endpoint_b),
            "kind": _normalize_port_kind(kind),
            "z0": z_val,
        }
        if sub is not None:
            entry["substeps"] = max(1, int(sub))
        self._replace_or_append_entry(self._physics_ports, entry)
        return self

    def add_sensor(
        self,
        id: str,
        *,
        kind: str = "camera",
        pos: Vec3 = (0.0, 0.0, 0.0),
        q_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        mount: str | None = None,
        mount_domain: str | None = None,
        width: int | None = None,
        height: int | None = None,
        size: tuple[int, int] | None = None,
        fov: float | None = None,
        fov_y_deg: float | None = None,
    ) -> World:
        """Add a multimodal virtual sensor (`camera`, `lidar`, `force_torque`, `tactile`, `imu`, `acoustic_mic`)."""
        w = int(size[0]) if size is not None else (int(width) if width is not None else None)
        h = int(size[1]) if size is not None else (int(height) if height is not None else None)
        fov_val = fov_y_deg if fov_y_deg is not None else fov
        mount_val = mount_domain if mount_domain is not None else mount
        entry: dict[str, Any] = {
            "id": str(id),
            "kind": _normalize_sensor_kind(kind),
            "pos": [float(c) for c in pos],
            "q_wxyz": list(_norm_quat_wxyz(q_wxyz)),
        }
        if mount_val is not None:
            entry["mount"] = str(mount_val)
        if w is not None and h is not None:
            entry["width"] = w
            entry["height"] = h
        if fov_val is not None:
            entry["fov"] = float(fov_val)
        self._replace_or_append_entry(self._physics_sensors, entry)
        return self

    def add_emitter(
        self,
        id: str,
        *,
        kind: str = "acoustic_source",
        pos: Vec3 = (0.0, 0.0, 0.0),
        vel: Vec3 = (0.0, 0.0, 0.0),
        intensity: float = 1.0,
        radius: float | None = None,
        freq: float | None = None,
        freq_hz: float | None = None,
    ) -> World:
        """Add a physical emitter (`fluid_smoke` or `acoustic_source`)."""
        f_val = freq_hz if freq_hz is not None else freq
        entry: dict[str, Any] = {
            "id": str(id),
            "kind": _normalize_emitter_kind(kind),
            "pos": [float(c) for c in pos],
            "vel": [float(c) for c in vel],
            "intensity": float(intensity),
        }
        if radius is not None:
            entry["radius"] = float(radius)
        if f_val is not None:
            entry["freq"] = float(f_val)
        self._replace_or_append_entry(self._physics_emitters, entry)
        return self

    def add_physical_light(
        self,
        id: str,
        *,
        kind: str = "point",
        pos: Vec3 | None = None,
        q_wxyz: Sequence[float] | None = None,
        pose: SE3 | None = None,
        color_rgb: Vec3 = (1.0, 1.0, 1.0),
        intensity: float = 1.0,
        radius_m: float | None = None,
        spot_cone_deg: float | None = None,
        shadow: bool = True,
        environment_path: str | None = None,
    ) -> World:
        """Add a Layer-P `LightDecl` (`directional`, `point`, `area`, `spot`, `environment_ibl`)."""
        lid = str(id).strip()
        if not lid:
            raise ValueError("physical light requires a non-empty `id`")
        eff_pos, eff_q = _resolve_pose_fields(pose, pos, q_wxyz)
        col = _vec3_finite(color_rgb, "color_rgb")
        entry: dict[str, Any] = {
            "id": lid,
            "kind": str(kind).strip().lower(),
            "pos": list(eff_pos),
            "q_wxyz": list(eff_q),
            "color_rgb": list(col),
            "intensity": float(intensity),
            "shadow": bool(shadow),
        }
        if radius_m is not None:
            entry["radius_m"] = float(radius_m)
        if spot_cone_deg is not None:
            entry["spot_cone_deg"] = float(spot_cone_deg)
        if environment_path is not None:
            entry["environment_path"] = str(environment_path)
        self._replace_or_append_entry(self._physics_lights, entry)
        return self

    def add_media_source(
        self,
        id: str,
        media_path: str,
        *,
        kind: str = "video_screen",
        pos: Vec3 | None = None,
        q_wxyz: Sequence[float] | None = None,
        pose: SE3 | None = None,
        size_m: tuple[float, float] = (1.6, 0.9),
        start_flicks: int = 0,
        source_in_flicks: int = 0,
        duration_flicks: int | None = None,
        rate_scale: float = 1.0,
        gain_db: float = 0.0,
        loop_media: bool = False,
        enabled: bool = True,
    ) -> World:
        """Add a Layer-P `MediaSourceDecl` (`video_screen`, `acoustic_transducer`, `image_plate`, `audio_bed`)."""
        mid = str(id).strip()
        if not mid:
            raise ValueError("media_source requires a non-empty `id`")
        eff_pos, eff_q = _resolve_pose_fields(pose, pos, q_wxyz)
        entry: dict[str, Any] = {
            "id": mid,
            "kind": str(kind).strip().lower(),
            "media_path": str(media_path),
            "pos": list(eff_pos),
            "q_wxyz": list(eff_q),
            "size_m": [float(size_m[0]), float(size_m[1])],
            "start_flicks": int(start_flicks),
            "rate_scale": float(rate_scale),
            "gain_db": float(gain_db),
        }
        if int(source_in_flicks) != 0:
            entry["source_in_flicks"] = int(source_in_flicks)
        if duration_flicks is not None:
            entry["duration_flicks"] = int(duration_flicks)
        if loop_media:
            entry["loop_media"] = True
        if not enabled:
            entry["enabled"] = False
        self._replace_or_append_entry(self._physics_media_sources, entry)
        return self

    def add_observer_cut(
        self,
        id: str,
        observer_id: str,
        *,
        layer: int = 0,
        out_start_flicks: int = 0,
        duration_flicks: int,
        world_start_flicks: int = 0,
        time_scale: float = 1.0,
        audio_observer_id: str | None = None,
        audio_offset_flicks: int = 0,
        transition: str | None = None,
        transition_flicks: int = 0,
        transition_code: str | None = None,
        transition_aux: str | None = None,
        transition_align: str = "center",
        audio_crossfade: str | None = None,
        rect_norm: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        blend: str | None = None,
        opacity: float = 1.0,
    ) -> World:
        """Add a Layer-E `ObserverCut` selecting an observer over an exact Flicks window."""
        entry: dict[str, Any] = {
            "id": str(id),
            "observer_id": str(observer_id),
            "out_start_flicks": int(out_start_flicks),
            "duration_flicks": int(duration_flicks),
            "world_start_flicks": int(world_start_flicks),
            "time_scale": float(time_scale),
        }
        if int(layer) != 0:
            entry["layer"] = int(layer)
        if audio_observer_id is not None:
            entry["audio_observer_id"] = str(audio_observer_id)
        if int(audio_offset_flicks) != 0:
            entry["audio_offset_flicks"] = int(audio_offset_flicks)
        if transition is not None:
            entry["transition"] = str(transition)
        if int(transition_flicks) != 0:
            entry["transition_flicks"] = int(transition_flicks)
        if transition_code is not None:
            entry["transition_code"] = str(transition_code)
        if transition_aux is not None:
            entry["transition_aux"] = str(transition_aux)
        if str(transition_align) != "center":
            entry["transition_align"] = str(transition_align)
        if audio_crossfade is not None:
            entry["audio_crossfade"] = str(audio_crossfade)
        rn = [float(c) for c in rect_norm]
        if rn != [0.0, 0.0, 1.0, 1.0]:
            entry["rect_norm"] = rn
        if blend is not None:
            entry["blend"] = str(blend)
        if abs(float(opacity) - 1.0) > 0.0:
            entry["opacity"] = float(opacity)
        self._output_cuts = [c for c in self._output_cuts if c.get("id") != entry["id"]] + [entry]
        return self

    def add_optical_op(
        self,
        id: str,
        kind: str,
        *,
        op: str | None = None,
        code: str | None = None,
        aux: str | None = None,
        params: dict[str, float] | None = None,
        asset_path: str | None = None,
        start_flicks: int | None = None,
        duration_flicks: int | None = None,
        blend: str | None = None,
        opacity: float = 1.0,
        mix: float = 1.0,
        enabled: bool = True,
    ) -> World:
        """Add a Layer-E pure functional optical post-processing operator (`OutputKernelOp`)."""
        entry: dict[str, Any] = {"id": str(id), "kind": str(kind), "enabled": bool(enabled)}
        if op is not None:
            entry["op"] = str(op)
        if code is not None:
            entry["code"] = str(code)
        if aux is not None:
            entry["aux"] = str(aux)
        if asset_path is not None:
            entry["asset_path"] = str(asset_path)
        if start_flicks is not None:
            entry["start_flicks"] = int(start_flicks)
        if duration_flicks is not None:
            entry["duration_flicks"] = int(duration_flicks)
        if blend is not None:
            entry["blend"] = str(blend)
        if abs(float(opacity) - 1.0) > 0.0:
            entry["opacity"] = float(opacity)
        if abs(float(mix) - 1.0) > 0.0:
            entry["mix"] = float(mix)
        if params:
            entry["params"] = {str(k): float(v) for k, v in sorted(params.items())}
        self._output_optical_ops = [x for x in self._output_optical_ops if x.get("id") != entry["id"]] + [entry]
        return self

    def add_audio_op(
        self,
        id: str,
        kind: str,
        *,
        code: str | None = None,
        params: dict[str, float] | None = None,
        asset_path: str | None = None,
        start_flicks: int | None = None,
        duration_flicks: int | None = None,
        mix: float = 1.0,
        enabled: bool = True,
    ) -> World:
        """Add a Layer-E pure functional audio finishing/mastering operator (`OutputKernelOp`)."""
        entry: dict[str, Any] = {"id": str(id), "kind": str(kind), "enabled": bool(enabled)}
        if code is not None:
            entry["code"] = str(code)
        if asset_path is not None:
            entry["asset_path"] = str(asset_path)
        if start_flicks is not None:
            entry["start_flicks"] = int(start_flicks)
        if duration_flicks is not None:
            entry["duration_flicks"] = int(duration_flicks)
        if abs(float(mix) - 1.0) > 0.0:
            entry["mix"] = float(mix)
        if params:
            entry["params"] = {str(k): float(v) for k, v in sorted(params.items())}
        self._output_audio_ops = [x for x in self._output_audio_ops if x.get("id") != entry["id"]] + [entry]
        return self

    def add_overlay(
        self,
        id: str,
        *,
        kind: str = "title",
        stage: str = "post_grade",
        z_order: int = 0,
        start_flicks: int = 0,
        duration_flicks: int,
        text: str | None = None,
        asset_path: str | None = None,
        rect_norm: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        opacity: float = 1.0,
        blend: str | None = None,
        style: dict[str, str] | None = None,
        enabled: bool = True,
    ) -> World:
        """Add a Layer-E 2D output overlay (`title`, `subtitle`, `hud`, `graphic`, `vector`, `shape`, `particles`, `sound_viz`, `solid`, `mask`)."""
        entry: dict[str, Any] = {
            "id": str(id),
            "kind": str(kind).strip().lower(),
            "start_flicks": int(start_flicks),
            "duration_flicks": int(duration_flicks),
            "rect_norm": [float(c) for c in rect_norm],
            "opacity": float(opacity),
        }
        if str(stage) != "post_grade":
            entry["stage"] = str(stage)
        if int(z_order) != 0:
            entry["z_order"] = int(z_order)
        if blend is not None:
            entry["blend"] = str(blend)
        if not enabled:
            entry["enabled"] = False
        if text is not None:
            entry["text"] = str(text)
        if asset_path is not None:
            entry["asset_path"] = str(asset_path)
        if style:
            entry["style"] = {str(k): str(v) for k, v in sorted(style.items())}
        self._output_overlays = [ov for ov in self._output_overlays if ov.get("id") != entry["id"]] + [entry]
        return self

    def annotate(
        self,
        domain: str | ControlAnnotation,
        port: str = "",
        t_flicks: int | None = None,
        t_sec: float | None = None,
        duration_flicks: int | None = None,
        duration_sec: float | None = None,
        curve: Sequence[Any] | None = None,
        value: Any = None,
        interpolation: str | None = None,
        tags: dict[str, Any] | None = None,
        id: str | None = None,
        *,
        origin: str = "user_control",
        curve_unit: Literal["auto", "flicks", "sec"] = "auto",
    ) -> World:
        """Attach a Flicks-indexed Post-DAW `ControlAnnotation` stream to any physical domain port.

        Unifies robot `joint_torque`, cello `bow_contact`, circuit `v_in`, chip `vdd_pulse`, fluid
        nozzles, rigid forces/torques, light gates, and camera `se3_pose` trajectories under one
        Layer-1 schema (`FLICKS_PER_SECOND = 705_600_000`).
        """
        if isinstance(domain, ControlAnnotation):
            existing_ids = {str(a.get("id")) for a in self._physics_annotations}
            idx = len(self._physics_annotations)
            while f"ann_{idx}" in existing_ids:
                idx += 1
            self._replace_or_append_entry(self._physics_annotations, domain.to_dict(fallback_id=f"ann_{idx}"))
            return self
        dom = str(domain).strip()
        prt = str(port).strip()
        if not dom or not prt:
            raise ValueError("annotate requires non-empty `domain` and `port`")
        if t_flicks is not None and t_sec is not None:
            raise ValueError("specify either `t_flicks` or `t_sec`, not both")
        if duration_flicks is not None and duration_sec is not None:
            raise ValueError("specify either `duration_flicks` or `duration_sec`, not both")
        if curve is not None and value is not None:
            raise ValueError("specify either `value` or `curve`, not both")
        if curve is None and value is None:
            raise ValueError("annotate requires either `value` or `curve`")
        if curve_unit not in ("auto", "flicks", "sec"):
            raise ValueError(f"curve_unit must be 'auto', 'flicks', or 'sec', got {curve_unit!r}")

        _EXPLICIT_KINDS = (
            "scalar",
            "vec",
            "map",
            "curve",
            "se3_spline",
            "bool",
            "symbol",
            "color",
            "bezier_curve",
        )

        def _sec_to_flicks(sec: Any, label: str) -> int:
            if isinstance(sec, bool):
                raise TypeError(f"{label} must be numeric, not bool")
            fv = float(sec)
            if not math.isfinite(fv):
                raise ValueError(f"{label} must be finite, got {sec!r}")
            return round(fv * FLICKS_PER_SECOND)

        def _se3_to_dict(p: SE3) -> dict[str, list[float]]:
            qx, qy, qz, qw = p.to_quat_xyzw()
            return {
                "pos": [float(p.t[0]), float(p.t[1]), float(p.t[2])],
                "q_wxyz": [float(qw), float(qx), float(qy), float(qz)],
            }

        def _coerce_curve(seq: Sequence[Any]) -> dict[str, Any]:
            items = list(seq)
            if not items:
                raise ValueError("annotate `curve` must not be empty")
            for it in items:
                if not isinstance(it, (list, tuple)) or len(it) != 2:
                    raise ValueError(f"each curve keyframe must be a `(time, payload)` pair, got {it!r}")
                if isinstance(it[0], bool):
                    raise TypeError("curve timestamp must be int or float, not bool")
            use_sec = (
                curve_unit == "sec"
                or (curve_unit == "auto" and any(isinstance(it[0], float) for it in items))
            )
            is_se3 = any(
                isinstance(it[1], SE3)
                or (isinstance(it[1], dict) and ("pos" in it[1] or "trans" in it[1] or "q_wxyz" in it[1]))
                for it in items
            )
            if is_se3:
                se3_pts: list[list[Any]] = []
                for tk, pv in items:
                    tf = _sec_to_flicks(tk, "curve time") if use_sec else int(tk)
                    if isinstance(pv, SE3):
                        se3_pts.append([tf, _se3_to_dict(pv)])
                    elif isinstance(pv, dict):
                        se3_pts.append([tf, pv])
                    else:
                        raise TypeError(f"se3_spline keyframe expects SE3 or pose dict, got {type(pv).__name__}")
                return _normalize_annotation_value({"kind": "se3_spline", "data": se3_pts})
            num_pts: list[list[Any]] = []
            for tk, vv in items:
                tf = _sec_to_flicks(tk, "curve time") if use_sec else int(tk)
                num_pts.append([tf, vv])
            return _normalize_annotation_value({"kind": "curve", "data": num_pts})

        eff_t: int | None
        if t_flicks is not None:
            if isinstance(t_flicks, bool):
                raise TypeError("t_flicks must be int, not bool")
            eff_t = int(t_flicks)
        elif t_sec is not None:
            eff_t = _sec_to_flicks(t_sec, "t_sec")
        else:
            eff_t = None

        eff_dur: int | None
        if duration_flicks is not None:
            if isinstance(duration_flicks, bool):
                raise TypeError("duration_flicks must be int, not bool")
            eff_dur = int(duration_flicks)
        elif duration_sec is not None:
            eff_dur = _sec_to_flicks(duration_sec, "duration_sec")
        else:
            eff_dur = None
        if eff_dur is not None and eff_dur < 0:
            raise ValueError(f"annotation duration must be >= 0, got {eff_dur}")

        if curve is not None:
            if isinstance(curve, dict):
                if set(curve.keys()) == {"kind", "data"} and str(curve["kind"]).lower() in _EXPLICIT_KINDS:
                    norm_val = _normalize_annotation_value(curve)
                    if eff_t is None:
                        eff_t = (
                            int(norm_val["data"][0][0])
                            if norm_val["kind"] in ("curve", "se3_spline", "bezier_curve") and norm_val["data"]
                            else 0
                        )
                else:
                    norm_val = _normalize_annotation_value({"kind": "map", "data": curve})
                    if eff_t is None:
                        eff_t = 0
            else:
                norm_val = _coerce_curve(curve)
                if eff_t is None:
                    eff_t = int(norm_val["data"][0][0])
        elif isinstance(value, bool):
            norm_val = _normalize_annotation_value({"kind": "bool", "data": value})
            if eff_t is None:
                eff_t = 0
        elif isinstance(value, str):
            norm_val = _normalize_annotation_value({"kind": "symbol", "data": value})
            if eff_t is None:
                eff_t = 0
        elif isinstance(value, SE3):
            if eff_t is None:
                eff_t = 0
            norm_val = _normalize_annotation_value({"kind": "se3_spline", "data": [[eff_t, _se3_to_dict(value)]]})
        elif isinstance(value, dict) and set(value.keys()) == {"kind", "data"} and str(value["kind"]).lower() in _EXPLICIT_KINDS:
            norm_val = _normalize_annotation_value(value)
            if eff_t is None:
                eff_t = (
                    int(norm_val["data"][0][0])
                    if norm_val["kind"] in ("curve", "se3_spline", "bezier_curve") and norm_val["data"]
                    else 0
                )
        elif isinstance(value, dict):
            norm_val = _normalize_annotation_value({"kind": "map", "data": value})
            if eff_t is None:
                eff_t = 0
        elif isinstance(value, (int, float)):
            norm_val = _normalize_annotation_value({"kind": "scalar", "data": value})
            if eff_t is None:
                eff_t = 0
        elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
            seq_val = list(value)
            if seq_val and all(isinstance(el, (list, tuple)) and len(el) == 2 for el in seq_val):
                norm_val = _coerce_curve(seq_val)
                if eff_t is None:
                    eff_t = int(norm_val["data"][0][0])
            else:
                norm_val = _normalize_annotation_value({"kind": "vec", "data": seq_val})
                if eff_t is None:
                    eff_t = 0
        else:
            raise TypeError(f"unsupported annotation value type: {type(value).__name__}")

        if interpolation is None:
            if norm_val["kind"] == "se3_spline":
                eff_interp = "se3_lie_spline"
            elif norm_val["kind"] == "bezier_curve":
                eff_interp = "bezier"
            elif norm_val["kind"] in ("bool", "symbol"):
                eff_interp = "step_zoh"
            else:
                eff_interp = "linear"
        else:
            eff_interp = _normalize_annotation_interp(interpolation)
        eff_origin = _normalize_annotation_origin(origin)

        if id is None:
            existing_ids = {str(a.get("id")) for a in self._physics_annotations}
            idx = len(self._physics_annotations)
            while f"ann_{idx}" in existing_ids:
                idx += 1
            aid = f"ann_{idx}"
        else:
            aid = str(id).strip()
            if not aid:
                raise ValueError("annotation `id` must be non-empty")

        entry: dict[str, Any] = {
            "id": aid,
            "domain": dom,
            "port": prt,
            "t_flicks": eff_t,
            "interpolation": eff_interp,
            "origin": eff_origin,
            "value": norm_val,
        }
        if eff_dur is not None:
            entry["duration_flicks"] = eff_dur
        if tags:
            entry["tags"] = {str(k): str(v) for k, v in sorted(tags.items())}
        self._replace_or_append_entry(self._physics_annotations, entry)
        return self

    @property
    def objects(self) -> list[WorldObject]:
        return [self._objects[oid] for oid in self._object_order]

    @property
    def lights(self) -> list[WorldLight]:
        return [self._lights[lid] for lid in self._light_order]

    def obj(self, id: str) -> WorldObject:
        if id not in self._objects:
            raise KeyError(f"unknown world object `{id}` (available: {self._object_order})")
        return self._objects[id]

    def light(self, id: str) -> WorldLight:
        if id not in self._lights:
            raise KeyError(f"unknown world light `{id}` (available: {self._light_order})")
        return self._lights[id]

    def _register_obj(self, obj: WorldObject) -> WorldObject:
        if _is_anchor_id(obj.id):
            raise ValueError(f"`{obj.id}` is reserved for the anchor clip of a world of before; give the object another id")
        if obj.id not in self._objects:
            self._object_order.append(obj.id)
        self._objects[obj.id] = obj
        # The world whose clip says where the object is (`WorldObject.to_world`).
        obj._world = weakref.ref(self)
        return obj

    def add_light(
        self,
        id: str,
        *,
        kind: str = "point",
        pos: Vec3 = (-0.6, -0.5, -0.5),
        color: str = "#ffffff",
        intensity: float = 1.2,
        shadow: float = 0.0,
        size: float | None = None,
        image: str | None = None,
        sh_coeffs: Sequence[float] | str | None = None,
    ) -> WorldLight:
        norm_sh: list[float] | None = None
        if sh_coeffs is not None:
            norm_sh = _normalize_sh_coeffs(sh_coeffs)
            if norm_sh is None:
                raise ValueError("`sh_coeffs` must contain 27 finite floats (flat 27, 3x9 matrix, or string)")
        lt = WorldLight(
            id=id,
            kind=kind,
            pos=(float(pos[0]), float(pos[1]), float(pos[2])),
            color=color,
            intensity=float(intensity),
            shadow=float(shadow),
            size=size,
            image=image,
            sh_coeffs=norm_sh,
        )
        if id not in self._lights:
            self._light_order.append(id)
        self._lights[id] = lt
        return lt

    def clear_lights(self) -> World:
        self._lights.clear()
        self._light_order.clear()
        return self

    def frame_object(
        self,
        obj: WorldObject | str,
        *,
        framing: str = "medium",
        headroom: float = 0.10,
        screen_x: float = 0.50,
        frame_x: float | None = None,
        avoid: WorldObject | str | None = None,
    ) -> World:
        """Bind Gauge's projective Toric camera framing to a world object.

        `screen_x` is normalized horizontal screen position in `[0, 1]` (`0.50` = center), converted
        to Gauge's signed `frame_x = clamp(screen_x - 0.5, -0.45, 0.45)` offset. Pass `frame_x`
        directly to specify a signed offset in `[-0.45, 0.45]`.
        """
        oid = obj.id if isinstance(obj, WorldObject) else str(obj)
        if oid not in self._objects:
            raise KeyError(f"unknown world object `{oid}` (available: {self._object_order})")
        self.camera.toric_target = oid
        self.camera.toric_framing = str(framing)
        self.camera.toric_headroom = float(headroom)
        signed_x = float(frame_x) if frame_x is not None else (float(screen_x) - 0.5)
        self.camera.toric_screen_x = max(-0.45, min(0.45, signed_x))
        self.camera.toric_avoid = (
            avoid.id if isinstance(avoid, WorldObject) else (str(avoid) if avoid else None)
        )
        return self

    def relight(self, preset: str = "studio", *, shadow: float = 0.45, intensity: float = 1.0) -> World:
        """Put a light rig (`studio`, `dramatic`, `sunset`, `neon`, `daylight`) in place of the
        world's lights.

        Each light is the light of the same rig that `Sequence.light_rig` places: the places
        the rig gives are numbers a light clip writes (`x` in widths of the frame), so they
        are put in the world for its frame's shape.
        """
        self.clear_lights()
        key = preset.lower()
        rigs = _light_rigs(shadow)
        if key not in rigs:
            raise ValueError(f"unknown relight preset `{preset}` (expected {sorted(rigs)})")
        for suffix, lkind, col, base_i, x, y, z, sh, sz in rigs[key]:
            pos = (x, y, z)
            self.add_light(
                f"relight_{suffix}",
                kind=lkind,
                pos=place_in_world(pos, self.aspect),
                color=col,
                intensity=round(base_i * intensity, 4),
                shadow=sh,
                size=sz,
            )
        return self

    def add_scene3d(
        self,
        id: str,
        scene: Scene3D | Path | str,
        *,
        pos: Vec3 = (0.0, 0.0, 0.0),
        rot: Vec3 = (0.0, 0.0, 0.0),
        height: float | None = None,
        roughness: float | None = None,
        metallic: float | None = None,
        emissive: float = 0.0,
        physics: str = "none",
        parent: WorldObject | str | None = None,
        write: bool = True,
    ) -> WorldObject:
        """Add a Python `Scene3D` (written to `<out_dir>/assets` now when `write=True`, or kept in
        memory for atomic `World.submit()` CAS staging when `write=False`) or a `.glb` file (copied
        there when the world is saved) to the world at `pos`, turned by `rot`.

        - In `frame="metric_y_up"` (default): `pos` and `height` are in Right-Handed Y-Up SI meters
          (identity basis with glTF 2.0). When `height=None`, uses the model's native glTF metric
          height (1:1 scale) and proportional metric AABB.
        - In `frame="legacy_y_down"`: `pos` and `height` (default `0.35`) are in Y-down frame
          heights, with glTF axes converted via `gltf_to_world`.

        Passing `physics="static"|"dynamic"|"cloth"` also mirrors the collider/cloth into this
        world's Layer-1 `PhysicsSystem` (`_physics_domains`). Leaves `roughness=None` and
        `metallic=None` by default so per-part glTF PBR materials are preserved intact.
        """
        _validate_object_id(id)
        if physics not in ("none", "static", "dynamic", "cloth"):
            raise ValueError(f"physics mode must be none|static|dynamic|cloth, got `{physics}`")
        glb_path: Path | None = None
        glb_raw: bytes | None = None
        if isinstance(scene, Scene3D):
            raw_glb = scene.to_glb_bytes()
            if write:
                assets_dir = self.out_dir / "assets"
                assets_dir.mkdir(parents=True, exist_ok=True)
                h12 = hashlib.sha256(raw_glb).hexdigest()[:12]
                glb_path = assets_dir / f"{id}_{h12}.glb"
                if not glb_path.is_file():
                    _atomic_write_bytes(glb_path, raw_glb)
            else:
                glb_raw = raw_glb
        else:
            glb_path = Path(scene).resolve()
        pos_f = (float(pos[0]), float(pos[1]), float(pos[2]))
        if self.frame == "metric_y_up":
            fit_bounds: tuple[Vec3, Vec3, float] | None = None
            try:
                fit_bounds = _glb_rest_fit(glb_raw, glb_path)
            except (ValueError, OSError):
                fit_bounds = None
            if height is None:
                h = max(1e-4, float(fit_bounds[2]) if fit_bounds is not None else 1.0)
            else:
                h = max(1e-4, float(height))
            if fit_bounds is not None:
                _mid, raw_size, raw_tall = fit_bounds
                scale_fit = h / raw_tall
                hx = max(1e-4, raw_size[0] * 0.5 * scale_fit)
                hy = max(1e-4, raw_size[1] * 0.5 * scale_fit)
                hz = max(1e-4, raw_size[2] * 0.5 * scale_fit)
            else:
                hx = hy = hz = h * 0.5
        else:
            h = max(1e-4, float(0.35 if height is None else height))
            hx = hy = hz = h * 0.5
        obj = WorldObject(
            id=id,
            kind="python_3d",
            mid_world=pos_f,
            tall_world=h,
            bbox_min=(pos_f[0] - hx, pos_f[1] - hy, pos_f[2] - hz),
            bbox_max=(pos_f[0] + hx, pos_f[1] + hy, pos_f[2] + hz),
            glb_path=glb_path,
            _glb_bytes=glb_raw,
            material_mode="relightable_pbr",
            roughness=roughness,
            metallic=metallic,
            emissive=emissive,
            physics=physics,
            parent_id=parent.id if isinstance(parent, WorldObject) else parent,
            base_track=[(0.0, SE3.from_gauge_euler_deg(rot[0], rot[1], rot[2], pos_f))],
        )
        self._register_obj(obj)
        if physics != "none":
            obj._sync_physics_domain()
        return obj

    def add_title(
        self,
        id: str,
        text: str,
        *,
        pos: Vec3 = (0.0, -0.25, 0.0),
        rot: Vec3 = (0.0, 0.0, 0.0),
        size: float = 0.075,
        color: str = "#ffffff",
        parent: WorldObject | str | None = None,
    ) -> WorldObject:
        """Place a 3D world-anchored title card in the same unified matrix space."""
        obj = WorldObject(
            id=id,
            kind="title_3d",
            mid_world=(float(pos[0]), float(pos[1]), float(pos[2])),
            tall_world=float(size),
            bbox_min=(pos[0] - 0.25, pos[1] - size * 0.6, pos[2] - 0.01),
            bbox_max=(pos[0] + 0.25, pos[1] + size * 0.6, pos[2] + 0.01),
            title_text=str(text),
            title_color=color,
            title_size=float(size),
            parent_id=parent.id if isinstance(parent, WorldObject) else parent,
            base_track=[(0.0, SE3.from_gauge_euler_deg(rot[0], rot[1], rot[2], pos))],
        )
        return self._register_obj(obj)

    def matrix_sheet(self) -> dict[str, Any]:
        """The world's compact matrix sheet (`gauge.world.sheet.v1`): camera, lights and objects
        in a few kilobytes of JSON, as `gauge world sheet` says them of the saved world.

        Objects' `origin` and `se3_delta` and lights' `pos` are in world units. The camera's
        `t0` is its first key's numbers as its clip writes them (`CameraKey`: `x` in frame
        widths, `z` from where the camera rests), as the engine's sheet says them, and beside
        them its `eye`: where they put the camera in world units,
        `world.camera.at(0.0).eye(world.aspect)`, so that a camera and an object at one point
        of the world say the same three numbers."""
        cam0 = self.camera.at(0.0)
        eye0 = cam0.eye(self.aspect)
        objs_summary: list[dict[str, Any]] = []
        for o in self.objects:
            p0 = o.effective_pose_at(0.0)
            rx, ry, rz = p0.to_gauge_euler_deg()
            d0 = o.delta_track[0][1]
            entry: dict[str, Any] = {
                "id": o.id,
                "kind": o.kind,
                "visible": o.visible,
                "origin": [round(p0.t[0], 3), round(p0.t[1], 3), round(p0.t[2], 3)],
                "rot_deg": [round(rx, 2), round(ry, 2), round(rz, 2)],
                "height": round(o.tall_world, 3),
                "material": o.material_mode,
                "physics": o.physics,
            }
            if o.has_se3_edit():
                d_rep = next((d for _, d in o.delta_track if not d.is_identity()), d0)
                entry["se3_delta"] = [round(d_rep.t[0], 3), round(d_rep.t[1], 3), round(d_rep.t[2], 3)]
            if o.parent_id:
                entry["parent"] = o.parent_id
            objs_summary.append(entry)

        lights_summary = [_light_on_sheet(l) for l in self.lights]
        sheet: dict[str, Any] = {
            "schema": _contract.WORLD_SHEET_SCHEMA,
            "size": [self.size[0], self.size[1]],
            "fps": round(self.fps, 3),
            "duration_s": round(self.duration_s, 3),
            "camera": {
                "keys": len(self.camera.keys),
                "delta_applied": self.camera.delta_applied,
                "t0": {
                    "x": round(cam0.x, 3),
                    "y": round(cam0.y, 3),
                    "z": round(cam0.z, 3),
                    "pan": round(cam0.pan, 2),
                    "tilt": round(cam0.tilt, 2),
                    "roll": round(cam0.roll, 2),
                    "fov": round(cam0.fov, 2),
                    "eye": [round(eye0[0], 3), round(eye0[1], 3), round(eye0[2], 3)],
                },
            },
            "objects": objs_summary,
            "lights": lights_summary,
        }
        return sheet

    # -- compiling to `.gauge` ------------------------------------------------------------------

    def _dur_frames(self) -> int:
        """Length of every world clip in frames: one more than the last frame, so that
        `t == duration_s` still renders. `duration_s = (frames - 1) / fps` reads it back."""
        return _frame_of(self.duration_s, self.fps) + 1

    def _composed_parent(self, obj: WorldObject) -> WorldObject | None:
        """The parent whose frame `obj`'s clip is written in. The engine composes no hidden
        (disabled) parent, so a child of one is written in world space; so is anything whose
        parents run in a ring."""
        parent = self._objects.get(obj.parent_id) if obj.parent_id else None
        if parent is None or not parent.visible:
            return None
        seen = {obj.id}
        cur: WorldObject | None = parent
        while cur is not None:
            if cur.id in seen:
                return None
            seen.add(cur.id)
            cur = self._objects.get(cur.parent_id) if cur.parent_id else None
        return parent

    def _legacy_carry_scale(self, obj: WorldObject | None) -> float:
        """Legacy NLE clip parent-scale inheritance factor (read-only import path until Wave 4)."""
        if obj is None or obj.kind == "title_3d":
            return 1.0
        return obj.scale

    def _carry_scale(self, obj: WorldObject | None) -> float:
        """In Layer-P, a parent's scale is purely its own visual size and never scales children."""
        return 1.0

    def _said_scale(self, obj: WorldObject) -> float:
        """In Layer-P, each `VisualMesh` declares its own world scale directly."""
        return obj.scale

    def _drawn_local(self, obj: WorldObject, frame: float, cache: dict[str, dict[str, Any]] | None = None) -> SE3:
        """The pose `obj`'s Layer-P domain says at `frame`, in its composed parent's frame, as the
        engine draws it and carries its children: pure rigid SE(3) spline (`_on_one_path`)."""
        rec = self._emit(obj, cache)
        drawn = rec.setdefault("drawn", {})
        if frame not in drawn:
            drawn[frame] = self._clip_pose_at(obj, frame, cache)
        return drawn[frame]

    def _said_pose(self, nums: Sequence[float]) -> SE3:
        """The pose six numbers a clip says (`x y z rotate_x rotate_y rotation`) put it at."""
        return SE3.from_gauge_euler_deg(nums[3], nums[4], nums[5], place_in_world(nums[:3], self.aspect))

    def _legacy_carry_roll(self, obj: WorldObject | None, frame: float, cache: dict[str, dict[str, Any]] | None = None) -> float:
        """Legacy NLE clip cumulative parent roll for 3D titles (read-only import path until Wave 4)."""
        roll = 0.0
        seen: set[str] = set()
        while obj is not None and obj.id not in seen:
            seen.add(obj.id)
            roll += self._drawn_local(obj, frame, cache).to_gauge_euler_deg()[2]
            obj = self._composed_parent(obj)
        return roll

    def _carry_roll(self, obj: WorldObject | None, frame: float, cache: dict[str, dict[str, Any]] | None = None) -> float:
        """In Layer-P, `VisualText` composes pure rigid SE(3) without legacy roll double-counting."""
        return 0.0

    def _carry_frame(
        self, obj: WorldObject, parent: WorldObject | None, parent_w: SE3 | None, frame: float, cache: dict[str, dict[str, Any]] | None = None
    ) -> tuple[SE3 | None, list[list[float]]]:
        """[`_carry_frame_of`], kept with the parent's record for each frame it is asked for."""
        if parent is None:
            return self._carry_frame_of(obj, parent, parent_w, frame, cache)
        held = self._emit(parent, cache).setdefault("carries", {})
        key = (False, frame)
        if key not in held:
            held[key] = self._carry_frame_of(obj, parent, parent_w, frame, cache)
        return held[key]

    def _carry_frame_of(
        self, obj: WorldObject, parent: WorldObject | None, parent_w: SE3 | None, frame: float, cache: dict[str, dict[str, Any]] | None = None
    ) -> tuple[SE3 | None, list[list[float]]]:
        """Layer-P pure rigid SE(3) parent world frame (`parent_world * child_local`, `across = I`)."""
        eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        if parent is None:
            return parent_w, eye
        return self._drawn_world(parent, frame, cache), eye

    def _legacy_carry_frame(
        self, obj: WorldObject, parent: WorldObject | None, parent_w: SE3 | None, frame: float, cache: dict[str, dict[str, Any]] | None = None
    ) -> tuple[SE3 | None, list[list[float]]]:
        """Legacy NLE clip parent frame with `S = diag(s, s, 1)` scale distortion (read-only import)."""
        eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        if parent is None:
            return parent_w, eye
        if obj.kind == "title_3d":
            by = self._legacy_carry_scale(parent)
            return self._drawn_world(parent, frame, cache), [[by, 0.0, 0.0], [0.0, by, 0.0], [0.0, 0.0, 1.0]]
        chain: list[WorldObject] = []
        cur: WorldObject | None = parent
        while cur is not None and all(cur.id != c.id for c in chain):
            chain.append(cur)
            cur = self._composed_parent(cur)
        Q, A, b = eye, eye, (0.0, 0.0, 0.0)
        for anc in reversed(chain):
            drawn = self._drawn_local(anc, frame, cache)
            s = self._legacy_carry_scale(anc) / self._legacy_carry_scale(self._composed_parent(anc))
            moved = _mat3_vec(A, drawn.t)
            b = (b[0] + moved[0], b[1] + moved[1], b[2] + moved[2])
            Q = _mat3_mul(Q, drawn.R)
            A = _mat3_mul(_mat3_mul(A, drawn.R), [[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, 1.0]])
        return SE3(R=tuple(tuple(row) for row in Q), t=b), _mat3_mul(_mat3_t(Q), A)

    def _snapped_base(self, obj: WorldObject) -> list[tuple[float, SE3]]:
        """`obj`'s base keys on the world timeline as `(frame, pose)`: source times mapped through
        the retime and put on the frame the engine would put them on, poses in the rounded form
        a `.glb` holds (so the same numbers come out before a save and after a load)."""
        scale = obj.time_scale or 1.0
        out: dict[int, SE3] = {}
        for t_src, pose in obj.base_track:
            out[_frame_of((t_src - obj.time_offset) / scale, self.fps)] = _canon_pose(pose)
        return [(float(f), out[f]) for f in sorted(out)]

    def _snapped_delta(self, obj: WorldObject) -> list[tuple[float, SE3]]:
        out: dict[int, SE3] = {}
        for t, pose in obj.delta_track:
            out[_frame_of(t, self.fps)] = pose
        return [(float(f), out[f]) for f in sorted(out)]

    def _emit(self, obj: WorldObject, cache: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
        """What `obj`'s Layer-P domain says of its pose (`local_se3`, `world`, `frames`, `local`)."""
        if cache is None:
            cache = {}
        if obj.id in cache:
            return cache[obj.id]
        state = self._emit_state(obj)
        known = self._emit_memo.get(obj.id)
        if known is not None and known[0] == state:
            cache[obj.id] = known[1]
            return known[1]
        rec = self._emit_fresh(obj, cache)
        self._emit_memo[obj.id] = (state, rec)
        return rec

    def _emit_fresh(self, obj: WorldObject, cache: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """[`_emit`], worked out on pure rigid SE(3) matching Layer-P `resolve_domain_states`."""
        end = _frame_of(self.duration_s, self.fps)
        base = self._snapped_base(obj)
        delta = self._snapped_delta(obj)
        keyed = [int(f) for f, _ in base] + [int(f) for f, _ in delta]
        frames = {f for f in keyed if 0 <= f <= end}
        if any(f < 0 for f in keyed):
            frames.add(0)
        if any(f > end for f in keyed):
            frames.add(end)
        parent = self._composed_parent(obj)
        own = sorted(frames) or [0]

        def raw_at(frame: float) -> SE3:
            return _compose_direct(WorldObject._eval_track(delta, frame), WorldObject._eval_track(base, frame))

        if parent is None:
            local, local_se3, world = self._said_on(obj, own, raw_at, None, cache)
            rec = {
                "frames": own,
                "local": local,
                "local_se3": local_se3,
                "world": world,
                "easing": self._own_easing(obj, own, set()),
            }
            if len(own) == 1:
                rec["frames"], rec["world"] = [0], [(0.0, world[0][1])]
            cache[obj.id] = rec
            return rec

        _, alone_se3, _ = self._said_on(obj, own, raw_at, None, cache)
        alone_eased = [obj._pose_easing.get(f, {}) for f in own]
        alone_keys = [(float(f), p) for f, p in zip(own, alone_se3)]
        alone_times = [float(f) for f in own]

        def alone_at(frame: float) -> SE3:
            return _on_one_path(alone_keys, alone_eased, frame, alone_times)

        own_set = set(own)

        def wanted(frame: float) -> SE3:
            return raw_at(frame) if frame in own_set else alone_at(frame)

        parent_world = self._emit(parent, cache)["world"]
        keyed_at = set(own) | ({int(f) for f, _ in parent_world} if len(parent_world) > 1 else set())
        keyed_at |= {f for f in obj._said_between if own[0] <= f <= own[-1] or f in keyed_at}
        plain: set[int] = {f for f in obj._said_straight if f in own_set} if obj._said_between else set()
        carry: dict[int, tuple[SE3, list[list[float]], float]] = {}

        def carried(frame: int) -> tuple[SE3, list[list[float]], float]:
            if frame not in carry:
                took_w, across = self._carry_frame(obj, parent, None, float(frame), cache)
                assert took_w is not None
                carry[frame] = (took_w, across, 0.0)
            return carry[frame]

        for _ in range(8):
            ordered = sorted(keyed_at)
            local, local_se3, world = self._said_on(obj, ordered, wanted, carried, cache, own_set)
            easing = self._own_easing(obj, ordered, plain | (keyed_at - own_set))
            eased = [easing.get(f, {}) for f in ordered]
            keys = [(float(f), p) for f, p in zip(ordered, local_se3)]
            times = [float(f) for f in ordered]
            missed: set[int] = set()
            for i in range(len(ordered) - 1):
                a, b = ordered[i], ordered[i + 1]
                for frame in range(a + 1, b):
                    took_w, _across, _roll = carried(frame)
                    said = _on_one_path(keys, eased, float(frame), times)
                    if not _poses_close(took_w @ said, wanted(float(frame)), 1e-4):
                        missed |= set(range(a, b))
                        break
            if not missed:
                break
            keyed_at |= missed
            plain |= missed
        else:
            ordered = list(range(min(keyed_at), max(keyed_at) + 1))
            plain |= set(ordered)
            local, local_se3, world = self._said_on(obj, ordered, wanted, carried, cache, own_set)
            easing = self._own_easing(obj, ordered, plain)
        rec = {"frames": ordered, "local": local, "local_se3": local_se3, "world": world, "easing": easing}
        rec["between"] = [f for f in ordered if f not in own_set]
        rec["straight"] = sorted(f for f in own_set & plain if obj._pose_easing.get(f))
        if len(ordered) == 1:
            rec["frames"], rec["world"] = [0], [(0.0, world[0][1])]
        cache[obj.id] = rec
        return rec

    def _emit_state(self, obj: WorldObject) -> tuple[Any, ...]:
        """All `_emit` reads to write `obj`'s domain: the world's frame rate, length and shape, and
        of `obj` and each parent it names in turn its tracks, easing, parent, scale, retime and
        showing. While these are as they were, so is its domain."""
        chain: list[tuple[Any, ...]] = []
        seen: set[str] = set()
        cur: WorldObject | None = obj
        while cur is not None and cur.id not in seen:
            seen.add(cur.id)
            chain.append(
                (
                    cur.id,
                    cur.kind,
                    cur.parent_id,
                    cur.visible,
                    cur.scale,
                    cur.time_scale,
                    cur.time_offset,
                    tuple(cur.base_track),
                    tuple(cur.delta_track),
                    tuple(sorted((f, tuple(sorted(e.items()))) for f, e in cur._pose_easing.items())),
                    self._said_between_items(cur),
                    frozenset(cur._said_straight),
                )
            )
            cur = self._objects.get(cur.parent_id) if cur.parent_id else None
        return (self.fps, self.duration_s, self.size, tuple(chain))

    @staticmethod
    def _said_between_items(obj: WorldObject) -> tuple[Any, ...]:
        """`obj._said_between`'s items in frame order, sorted once for each map it holds."""
        held = obj._said_between_held
        if held is None or held[0] is not obj._said_between:
            held = (obj._said_between, tuple(sorted(obj._said_between.items())))
            obj._said_between_held = held
        return held[1]

    def _own_easing(self, obj: WorldObject, frames: Sequence[int], plain: set[int]) -> dict[int, dict[str, Any]]:
        """How `_emit` eases on from each of `frames`: straight on from a frame in `plain`."""
        return {f: obj._pose_easing[f] for f in frames if f not in plain and obj._pose_easing.get(f)}

    def _said_on(
        self,
        obj: WorldObject,
        frames: Sequence[int],
        wanted: Any,
        carried: Any,
        cache: dict[str, dict[str, Any]],
        own: set[int] | None = None,
    ) -> tuple[list[tuple[float, float, float, float, float, float]], list[SE3], list[tuple[float, SE3]]]:
        """Canonical Layer-P local poses `(local_euler_6, local_se3, world_se3)` on each of `frames`."""
        local: list[tuple[float, float, float, float, float, float]] = []
        local_se3: list[SE3] = []
        world: list[tuple[float, SE3]] = []
        prev: tuple[float, float, float] | None = None
        for frame in frames:
            raw = wanted(float(frame))
            if carried is not None:
                took_w, _across, _roll = carried(frame)
                loc = took_w.inverse() @ raw
            else:
                took_w = None
                loc = raw
            p_c, q_c = _se3_to_pos_qwxyz(loc)
            written = _se3_from_pos_qwxyz(p_c, q_c)
            e = _canon_euler(written)
            if prev is not None:
                e = (_continue_deg(prev[0], e[0]), _continue_deg(prev[1], e[1]), _continue_deg(prev[2], e[2]))
            nums = (
                _text_num(_document_x(written.t[0], self.aspect)),
                _text_num(written.t[1]),
                _text_num(written.t[2]),
                _text_num(e[0]),
                _text_num(e[1]),
                _text_num(e[2]),
            )
            kept = obj._said_between.get(frame) if carried is not None and own is not None and frame not in own else None
            if kept is not None:
                if len(kept) == 7:
                    was_c = _se3_from_pos_qwxyz(kept[:3], kept[3:])
                    if took_w is not None and _poses_close(took_w @ was_c, raw, 1e-4):
                        written = was_c
                        e = _canon_euler(written)
                        if prev is not None:
                            e = (_continue_deg(prev[0], e[0]), _continue_deg(prev[1], e[1]), _continue_deg(prev[2], e[2]))
                        nums = (
                            _text_num(_document_x(written.t[0], self.aspect)),
                            _text_num(written.t[1]),
                            _text_num(written.t[2]),
                            _text_num(e[0]),
                            _text_num(e[1]),
                            _text_num(e[2]),
                        )
                else:
                    was = self._said_pose(kept)
                    wp, wq = _se3_to_pos_qwxyz(was)
                    was_c = _se3_from_pos_qwxyz(wp, wq)
                    if took_w is not None and _poses_close(took_w @ was_c, raw, 1e-4) and all(
                        abs(a - b) < 1.0 for a, b in zip(nums[3:], kept[3:])
                    ):
                        nums, written = tuple(kept), was_c  # type: ignore[assignment]
            prev = (nums[3], nums[4], nums[5])
            local.append(nums)
            local_se3.append(written)
            world.append((float(frame), took_w @ written if took_w is not None else written))
        return local, local_se3, world

    def _keyed_at(self, obj: WorldObject, frame: float, cache: dict[str, dict[str, Any]] | None = None) -> tuple[int, float, Any] | None:
        """`(key, how far on, easing)` of the stretch between two of the keys `_emit` writes for `obj`."""
        rec = self._emit(obj, cache)
        frames = rec["frames"]
        if len(frames) < 2 or frame <= frames[0] or frame >= frames[-1]:
            return None
        i = max(k for k, f in enumerate(frames) if f <= frame)
        across = (frame - frames[i]) / (frames[i + 1] - frames[i])
        return i, across, rec["easing"].get(int(frames[i]), {})

    def _clip_pose_at(self, obj: WorldObject, frame: float, cache: dict[str, dict[str, Any]] | None = None) -> SE3:
        """Where `obj`'s Layer-P domain puts it at `frame`, in its composed parent's frame."""
        rec = self._emit(obj, cache)
        if "keys" not in rec:
            rec["keys"] = [(float(f), p) for f, p in zip(rec["frames"], rec["local_se3"])]
            rec["eased"] = [rec["easing"].get(int(f), {}) for f in rec["frames"]]
        return _on_one_path(rec["keys"], rec["eased"], frame, rec["frames"])

    def _pose_at(self, obj: WorldObject, t: float) -> SE3:
        """Where the engine has `obj` in the world at `t` seconds."""
        if obj.physics in ("dynamic", "cloth"):
            raise ValueError(
                f"object `{obj.id}` is moved by its physics, which the engine works out as it draws: "
                "where its points are is not worked out here"
            )
        return self._drawn_world(obj, float(t) * self.fps)

    def _drawn_world(self, obj: WorldObject, frame: float, cache: dict[str, dict[str, Any]] | None = None) -> SE3:
        """Where the engine draws `obj` in the world at `frame`: pure rigid SE(3) composition."""
        said = self._drawn_local(obj, frame, cache)
        parent = self._composed_parent(obj)
        if parent is None:
            return said
        took_w, _across = self._carry_frame(obj, parent, None, frame, cache)
        assert took_w is not None
        return took_w @ said

    def _pose_props(self, obj: WorldObject, cache: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
        """The six pose parameters of `obj` (retained for legacy helper compatibility)."""
        rec = self._emit(obj, cache)
        if len(rec["frames"]) == 1:
            return dict(zip(_POSE_KEYS, rec["local"][0]))
        one_path = obj.kind != "title_3d"

        def keyed(key: str, frame: int, number: float) -> Any:
            eased = rec["easing"].get(frame, {})
            easing = next((eased[n] for n in _OBJECT_PATH_KEYS if n in eased), None) if one_path else eased.get(key)
            return number if easing is None else (number, easing)

        return {
            key: {frame: keyed(key, frame, nums[i]) for frame, nums in zip(rec["frames"], rec["local"])}
            for i, key in enumerate(_POSE_KEYS)
        }

    def _scratch_dir(self) -> Path:
        """Where a throwaway `World` may point: one is never written, and making it must not
        create this world's directory (a dry run leaves the disk alone)."""
        return self.out_dir if self.out_dir.is_dir() else Path(tempfile.gettempdir())

    @staticmethod
    def _auto_lights() -> list[WorldLight]:
        """The lights `to_project` adds on its own when a relightable object has no light at all.
        Their ids are the ones earlier worlds saved them under, so such a world saves as it was."""
        return [
            WorldLight("sh_amb", kind="ambient", pos=(0.0, 0.0, 0.0), color="#d8e4f5", intensity=0.45),
            WorldLight("sh_key", kind="directional", pos=(0.35, 0.65, 0.65), color="#fff6eb", intensity=1.1, shadow=0.35),
        ]

    def _lights_to_emit(self) -> tuple[list[WorldLight], list[str]]:
        """`(lights to write, ids of those added automatically)`."""
        lights = list(self.lights)
        if lights:
            return lights, []
        any_pbr = any(
            o.visible and o.kind != "title_3d" and o.material_mode == "relightable_pbr" for o in self.objects
        )
        if not any_pbr:
            return [], []
        auto = self._auto_lights()
        return auto, [lt.id for lt in auto]

    def _compile(
        self,
        name: str,
        sequence: str,
        track_prefix: str,
        *,
        write_assets: bool,
        live: dict[str, Any] | None = None,
        size_override: tuple[int, int] | None = None,
    ) -> tuple[Project, dict[str, Any]]:
        """Build the trackless Layer-P/Layer-E `Project` of this world and report `{"new_assets", "clips", "legacy"}`.

        Every camera (`SensorKind::Camera`), light (`LightDecl`), 3D mesh (`VisualMesh`), 3D title
        (`VisualText`), paired physics domain (`body`/`cloth`), animated trajectory (`ControlAnnotation`
        `Se3Spline`/`Curve`), and observer cut (`OutputGraph::cuts`) is emitted natively inside
        `sequence.world` with zero legacy NLE tracks or clips.
        """
        for oid in self._objects:
            if _is_anchor_id(oid):
                raise ValueError(f"`{oid}` is reserved for the anchor clip of a world of before; give the object another id")
        assets_dir = self.out_dir / "assets"
        if write_assets:
            assets_dir.mkdir(parents=True, exist_ok=True)
        out_size = size_override if size_override is not None else self.size
        proj = Project(name, dir=self.out_dir, rate=self.fps, size=out_size)
        seq = proj.sequence(sequence, rate=self.fps, size=out_size)
        n_frames = self._dur_frames()
        live_clips: dict[str, Any] = (live or {}).get("clips", {})
        new_assets: list[str] = []
        owned: dict[str, str] = {}

        base_phys = self.physics
        if base_phys is not None:
            phys = copy.deepcopy(base_phys)
        else:
            phys = {
                "gravity": [float(c) for c in self.gravity],
                "ground_y": None if self.ground_y is None else float(self.ground_y),
                "substeps": max(1, int(self.substeps)),
                "domains": [],
                "ports": [],
                "sensors": [],
                "emitters": [],
                "annotations": [],
            }
        phys_domains: list[dict[str, Any]] = list(phys.get("domains") or ())
        phys_sensors: list[dict[str, Any]] = list(phys.get("sensors") or ())
        phys_lights: list[dict[str, Any]] = list(phys.get("lights") or ())
        phys_annotations: list[dict[str, Any]] = list(phys.get("annotations") or ())

        # 1. Camera (`SensorKind::Camera` + optional `se3_pose` / `fov` `ControlAnnotation`s).
        by_frame: dict[int, CameraKey] = {}
        for ck in self.camera.keys:
            by_frame[max(0, _frame_of(ck.t, self.fps))] = ck
        cam_frames = sorted(by_frame)
        cam_keys = [by_frame[f] for f in cam_frames]
        has_explicit_cam = any(s.get("kind") == "camera" for s in phys_sensors)
        if has_explicit_cam and _is_default_world_camera(self.camera, self.fps) and not self.objects and not self.lights:
            default_observer = next(str(s["id"]) for s in phys_sensors if s.get("kind") == "camera")
        elif (
            (self._output_cuts or (base_phys is not None and self.frame == "metric_y_up"))
            and _is_default_world_camera(self.camera, self.fps)
            and not self.objects
            and not self.lights
        ):
            default_observer = str(self._output_cuts[0].get("observer_id") or "cam") if self._output_cuts else "cam"
        else:
            default_observer = "cam"
            ck0 = cam_keys[0]
            cam_p0, cam_q0 = _se3_to_pos_qwxyz(ck0.to_se3(self.aspect))
            cam_sensor: dict[str, Any] = {
                "id": "cam",
                "kind": "camera",
                "pos": cam_p0,
                "q_wxyz": cam_q0,
                "fov": float(ck0.fov),
            }
            toric: dict[str, Any] = {}
            if self.camera.toric_target:
                toric["look_at"] = str(self.camera.toric_target)
            if self.camera.toric_framing:
                toric["framing"] = str(self.camera.toric_framing)
            if self.camera.toric_headroom is not None:
                toric["headroom"] = float(self.camera.toric_headroom)
            if self.camera.toric_screen_x is not None:
                toric["frame_x"] = float(self.camera.toric_screen_x)
            if self.camera.toric_avoid:
                toric["avoid"] = str(self.camera.toric_avoid)
            if toric:
                cam_sensor["toric"] = toric
            phys_sensors = [s for s in phys_sensors if s.get("id") != "cam"]
            phys_sensors.insert(0, cam_sensor)
            if len(cam_keys) > 1 or cam_frames[0] != 0 or not self.camera.geodesic:
                spline_pts = []
                for f, ck in zip(cam_frames, cam_keys):
                    cp, cq = _se3_to_pos_qwxyz(ck.to_se3(self.aspect))
                    spline_pts.append([_frame_to_flicks(f, self.fps), {"pos": cp, "q_wxyz": cq}])
                cam_interp = "se3_lie_spline" if self.camera.geodesic else "linear"
                phys_annotations.append(
                    {
                        "id": "gpy_cam_pose",
                        "domain": "cam",
                        "port": "se3_pose",
                        "t_flicks": 0,
                        "interpolation": cam_interp,
                        "origin": "user_control",
                        "tags": {"_gpy": "world_camera"},
                        "value": {"kind": "se3_spline", "data": spline_pts},
                    }
                )
                if len(cam_keys) > 1 and any(abs(k.fov - ck0.fov) > 1e-6 for k in cam_keys[1:]):
                    phys_annotations.append(
                        {
                            "id": "gpy_cam_fov",
                            "domain": "cam",
                            "port": "fov",
                            "t_flicks": 0,
                            "interpolation": "linear",
                            "origin": "user_control",
                            "tags": {"_gpy": "world_camera"},
                            "value": {
                                "kind": "curve",
                                "data": [
                                    [_frame_to_flicks(f, self.fps), [float(ck.fov)]]
                                    for f, ck in zip(cam_frames, cam_keys)
                                ],
                            },
                        }
                    )

        # 2. Lights (`LightDecl`). If a visible object is `relightable_pbr` and the world has no
        # light, a default key + ambient rig is emitted so relightable surfaces are never dark.
        emit_lights, auto_ids = self._lights_to_emit()
        existing_light_ids = {str(lt.get("id")) for lt in phys_lights}
        for lt in emit_lights:
            if lt.id in existing_light_ids:
                phys_lights = [x for x in phys_lights if x.get("id") != lt.id]
            lkind = "environment" if lt.kind in ("environment", "environment_ibl") else str(lt.kind)
            lentry: dict[str, Any] = {
                "id": lt.id,
                "kind": lkind,
                "pos": [round(float(c), 6) + 0.0 for c in lt.pos],
                "q_wxyz": [1.0, 0.0, 0.0, 0.0],
                "color_rgb": _hex_to_rgb01(lt.color),
                "intensity": float(lt.intensity),
                "shadow": bool(lt.shadow > 0.0),
            }
            if lt.shadow > 0.0:
                lentry["shadow_strength"] = float(lt.shadow)
            if lt.size is not None:
                lentry["radius_m"] = float(lt.size)
            if lt.image is not None:
                lentry["environment_path"] = str(lt.image)
            if lt.sh_coeffs is not None and len(lt.sh_coeffs) == 27:
                lentry["sh_coeffs"] = [float(v) for v in lt.sh_coeffs]
            phys_lights.append(lentry)

        # 3. Objects (`VisualMesh`, `VisualText`, optional `Se3Spline` pose annotations, and paired
        # rigid/cloth physics domains when `obj.physics != "none"`).
        emit_cache: dict[str, dict[str, Any]] = {}
        existing_phys_dom_keys = {(str(d.get("kind")), str(d.get("id"))) for d in phys_domains}
        for obj in self.objects:
            parent_obj = self._composed_parent(obj)
            rec = self._emit(obj, emit_cache)
            frames: list[int] = rec["frames"]
            local_se3s: list[SE3] = rec["local_se3"]
            p0, q0 = _se3_to_pos_qwxyz(local_se3s[0])

            if obj.kind == "title_3d":
                vt: dict[str, Any] = {
                    "kind": "visual_text",
                    "id": obj.id,
                    "text": obj.title_text or obj.id,
                    "pos": p0,
                    "q_wxyz": q0,
                    "scale": [1.0, 1.0, 1.0],
                    "size_m": float(obj.title_size),
                    "color_rgb": _hex_to_rgb01(obj.title_color),
                    "opacity": float(obj.opacity),
                    "enabled": bool(obj.visible),
                }
                if parent_obj is not None:
                    vt["parent"] = parent_obj.id
                phys_domains.append(vt)
            else:
                glb_name = obj.glb_name()
                existed = (assets_dir / glb_name).is_file()
                if write_assets:
                    obj.ensure_glb(assets_dir)
                file_rel = f"assets/{glb_name}"
                if not existed:
                    new_assets.append(file_rel)

                vm: dict[str, Any] = {
                    "kind": "visual_mesh",
                    "id": obj.id,
                    "pos": p0,
                    "q_wxyz": q0,
                    "scale": [float(obj.scale), float(obj.scale), float(obj.scale)],
                    "is_environment_shell": obj.role == "shell",
                    "asset_path": file_rel,
                    "fit_height": float(obj.tall_world),
                    "unlit": obj.material_mode == "unlit_footage",
                }
                if parent_obj is not None:
                    vm["parent"] = parent_obj.id
                if obj.material_mode == "relightable_pbr":
                    if obj.roughness is not None:
                        vm["roughness"] = float(obj.roughness)
                    if obj.metallic is not None:
                        vm["metallic"] = float(obj.metallic)
                    if obj.emissive > 0.0:
                        vm["emissive"] = float(obj.emissive)
                if abs(float(obj.opacity) - 1.0) > 1e-9:
                    vm["opacity"] = float(obj.opacity)
                if not obj.visible:
                    vm["enabled"] = False
                if obj.role != "foreground" or obj.id.startswith("bg_shell"):
                    vm["role"] = str(obj.role)
                if obj._handles is not None:
                    vm["handles"] = _format_layer_p_handles(obj._handles, self.fps)
                phys_domains.append(vm)

                # Ensure paired rigid/cloth physics domain exists if `obj.physics` was set directly.
                if obj.physics in ("static", "dynamic") and ("body", obj.id) not in existing_phys_dom_keys:
                    hx, hy, hz = obj._infer_half_extents()
                    mpfh = float(getattr(self, "meters_per_frame_height", 1.0) or 1.0)
                    if self.frame == "legacy_y_down":
                        hx, hy, hz = hx * mpfh, hy * mpfh, hz * mpfh
                    wp, wq = _se3_to_pos_qwxyz(obj.effective_pose_at(0.0))
                    phys_domains.append(
                        {
                            "kind": "body",
                            "id": obj.id,
                            "pos": wp,
                            "q_wxyz": wq,
                            "vel": [0.0, 0.0, 0.0],
                            "omega": [0.0, 0.0, 0.0],
                            "mass": float(obj.mass),
                            "restitution": float(obj.restitution),
                            "friction": float(obj.friction),
                            "shape": Collider.box((hx, hy, hz)).format_spec(),
                            "color": [0.75, 0.35, 0.22],
                            "is_static": obj.physics == "static",
                        }
                    )
                    existing_phys_dom_keys.add(("body", obj.id))
                elif obj.physics == "cloth" and ("cloth", obj.id) not in existing_phys_dom_keys:
                    from .geo import Geo

                    hx, hy, hz = obj._infer_half_extents()
                    mpfh = float(getattr(self, "meters_per_frame_height", 1.0) or 1.0)
                    if self.frame == "legacy_y_down":
                        hx, hy, hz = hx * mpfh, hy * mpfh, hz * mpfh
                    width = max(0.05, 2.0 * hx)
                    depth = max(0.05, 2.0 * max(hy, hz))
                    cpose = obj.effective_pose_at(0.0)
                    if self.frame == "legacy_y_down":
                        tx, ty, tz = cpose.t
                        r0, r1, r2 = cpose.R
                        cpose = SE3(
                            R=((r0[0], -r0[1], -r0[2]), (-r1[0], r1[1], r1[2]), (-r2[0], r2[1], r2[2])),
                            t=(tx * mpfh, -ty * mpfh, -tz * mpfh),
                        )
                    rx, ry, rz = cpose.to_gauge_euler_deg()
                    graph_spec = Geo.grid(width, depth, 4, 4).transform(translate=cpose.t, rotate_deg=(rx, ry, rz)).to_graph_spec()
                    phys_domains.append(
                        {
                            "kind": "cloth",
                            "id": obj.id,
                            "stretch": float(obj.stretch),
                            "bend": float(obj.bending),
                            "damping": 0.02,
                            "ipc": False,
                            "pins": obj._cloth_pin_indices(obj.cloth_pin, 4, 4),
                            "graph": graph_spec,
                        }
                    )
                    existing_phys_dom_keys.add(("cloth", obj.id))

            if len(frames) > 1 or frames[0] != 0:
                spline_pts = []
                for f, se3 in zip(frames, local_se3s):
                    sp, sq = _se3_to_pos_qwxyz(se3)
                    spline_pts.append([_frame_to_flicks(f, self.fps), {"pos": sp, "q_wxyz": sq}])
                phys_annotations.append(
                    {
                        "id": f"gpy_{obj.id}_pose",
                        "domain": obj.id,
                        "port": "se3_pose",
                        "t_flicks": 0,
                        "interpolation": "se3_lie_spline" if len(frames) >= 3 else "linear",
                        "origin": "user_control",
                        "tags": {"_gpy": "world_object"},
                        "value": {"kind": "se3_spline", "data": spline_pts},
                    }
                )

        phys["domains"] = phys_domains
        phys["sensors"] = phys_sensors
        phys["annotations"] = phys_annotations
        if phys_lights:
            phys["lights"] = phys_lights
        elif "lights" in phys:
            del phys["lights"]

        # 4. OutputGraph (`world -> output`): preserve explicit user cuts/ops/overlays, or emit
        # one canonical default cut `c0` referencing the active observer for the world's duration.
        base_out = self.output
        compiled_output: dict[str, Any] = copy.deepcopy(base_out) if base_out is not None else {}
        if not compiled_output.get("cuts"):
            compiled_output["cuts"] = [
                {
                    "id": "c0",
                    "observer_id": default_observer,
                    "out_start_flicks": 0,
                    "duration_flicks": _frame_to_flicks(n_frames, self.fps),
                    "world_start_flicks": 0,
                }
            ]

        # 5. Sequence world block (Layer-P physics + Layer-E output + minimal non-scene metadata).
        meta = self._anchor_meta(
            proj.to_gauge(),
            sequence,
            emit_lights if auto_ids else [],
            None,
            compiled_physics=phys,
            compiled_output=compiled_output,
        )
        seq.world = _world_of_meta(meta)
        # Clean up any legacy anchor or legacy world clips if migrating an older document in place.
        legacy = [cid for cid in live_clips if _is_anchor_id(cid)]

        return proj, {"new_assets": new_assets, "clips": owned, "legacy": legacy}

    def to_project(
        self,
        name: str = "Sovereign4DWorld",
        *,
        sequence: str = "main",
        track_prefix: str = "V",
        width: int | None = None,
        height: int | None = None,
    ) -> Project:
        """Compile the world into a canonical `.gauge` `Project`.

        The clips say everything that renders. Each mesh clip names an immutable
        `assets/<id>_<hash12>.glb`, written into `<out_dir>/assets` if it is not there yet, and
        the sequence's `world` block says the spatial frame, clock strata, physics system, and
        any world metadata.
        """
        size_override = None
        if width is not None or height is not None:
            size_override = (
                int(width if width is not None else self.size[0]),
                int(height if height is not None else self.size[1]),
            )
        return self._compile(
            name,
            sequence,
            track_prefix,
            write_assets=True,
            size_override=size_override,
        )[0]

    def to_gauge(
        self,
        name: str = "Sovereign4DWorld",
        *,
        sequence: str = "main",
        track_prefix: str = "V",
        width: int | None = None,
        height: int | None = None,
    ) -> str:
        """Serialize this `World` directly to a canonical `.gauge` document string."""
        size_override = None
        if width is not None or height is not None:
            size_override = (
                int(width if width is not None else self.size[0]),
                int(height if height is not None else self.size[1]),
            )
        proj, _ = self._compile(
            name,
            sequence,
            track_prefix,
            write_assets=False,
            size_override=size_override,
        )
        return proj.to_gauge()

    def to_env(
        self,
        *,
        seed: int = 0,
        render_aovs: bool = False,
        action_mode: str | dict[str, Any] = "torque",
        geode: str = "auto",
        glint: str = "off",
        sequence: str = "main",
        metres_per_frame_height: float | None = None,
    ) -> Any:
        """Lower this `World` directly into a closed-loop `GaugeEnv` (`env.create_from_world`)."""
        from .env import GaugeEnv

        return GaugeEnv(
            world_doc=self.to_gauge(sequence=sequence),
            seed=int(seed),
            render_aovs=bool(render_aovs),
            action_mode=action_mode,
            geode=str(geode),
            glint=str(glint),
            sequence=sequence,
            metres_per_frame_height=metres_per_frame_height,
            project_dir=self.out_dir,
        )

    def to_vec_env(
        self,
        num_envs: int = 4,
        *,
        seed: int = 0,
        shm: bool = True,
        render_aovs: bool = False,
        action_mode: str | dict[str, Any] = "torque",
        geode: str = "auto",
        glint: str = "off",
        sequence: str = "main",
        metres_per_frame_height: float | None = None,
    ) -> Any:
        """Lower this `World` directly into a Rayon-parallel `GaugeVecEnv` (`env.vec_create_from_world`)."""
        from .env import GaugeVecEnv

        return GaugeVecEnv(
            world_doc=self.to_gauge(sequence=sequence),
            num_envs=max(1, int(num_envs)),
            seed=int(seed),
            shm=bool(shm),
            render_aovs=bool(render_aovs),
            action_mode=action_mode,
            geode=str(geode),
            glint=str(glint),
            sequence=sequence,
            metres_per_frame_height=metres_per_frame_height,
            project_dir=self.out_dir,
        )

    def optimize(
        self,
        targets: dict[str, Any],
        params: Any = (0, 1, 2),
        *,
        regime: str = "auto",
        max_iters: int = 40,
        grad_tol: float = 1e-6,
        domain: str | None = None,
        wrangle: str | None = None,
        graph: Any = None,
        usd_out: str | Path | None = None,
        geode: str = "auto",
        glint: str = "off",
    ) -> InverseDesignReport:
        """Run bi-level differentiable 4D inverse design on the persistent worker (`world.optimize`)."""
        from . import _worker

        client = _worker.get_worker(
            self.out_dir,
            locate_gauge=_find_gauge_bin,
            match_dir=False,
        )
        if client is None:
            raise RuntimeError("World.optimize requires an available `gauge` worker binary")
        graph_spec = _graph_to_spec_dict(graph) if graph is not None else None
        rep = client.world_optimize(
            self.to_gauge(),
            targets=targets,
            params=list(params) if isinstance(params, tuple) else params,
            regime=regime,
            max_iters=max_iters,
            grad_tol=grad_tol,
            domain=domain,
            wrangle=wrangle,
            graph=graph_spec,
            usd_out=Path(usd_out).resolve() if usd_out is not None else None,
            geode=str(geode),
            glint=str(glint),
            base_dir=self.out_dir,
        )
        return InverseDesignReport.from_json(rep)

    def apply_optimization(self, report: InverseDesignReport) -> World:
        """Write optimized `ControlAnnotation` curves and physical material scalars from an
        `InverseDesignReport` back onto this `World` for subsequent `to_gauge()`/`export_usd()`/
        `export_dataset()` calls."""
        for ann in report.optimized_annotations:
            if not isinstance(ann, dict):
                continue
            aid = str(ann.get("id", "")).strip()
            dom = str(ann.get("domain", "")).strip()
            prt = str(ann.get("port", "")).strip()
            if not aid or not dom or not prt or "value" not in ann:
                continue
            entry: dict[str, Any] = {
                "id": aid,
                "domain": dom,
                "port": prt,
                "t_flicks": int(ann.get("t_flicks", 0)),
                "interpolation": _normalize_annotation_interp(ann.get("interpolation", "linear")),
                "origin": _normalize_annotation_origin(ann.get("origin", "user_control")),
                "value": _normalize_annotation_value(ann["value"]),
            }
            if ann.get("duration_flicks") is not None:
                entry["duration_flicks"] = int(ann["duration_flicks"])
            tags = ann.get("tags")
            if isinstance(tags, dict) and tags:
                entry["tags"] = {str(k): str(v) for k, v in sorted(tags.items())}
            self._replace_or_append_entry(self._physics_annotations, entry)

        if isinstance(report.optimized_materials, dict):
            color_ch = {"r": 0, "g": 1, "b": 2}
            for key, raw_val in report.optimized_materials.items():
                if not isinstance(raw_val, (int, float)) or isinstance(raw_val, bool):
                    continue
                val = float(raw_val)
                parts = str(key).split(".")
                if len(parts) < 2:
                    continue
                dom_id = parts[0]
                dom_entry = next(
                    (d for d in self._physics_domains if d.get("id") == dom_id),
                    None,
                )
                if dom_entry is not None:
                    if len(parts) == 3 and parts[1] == "color" and parts[2] in color_ch:
                        rgb = list(dom_entry.get("color") or [0.75, 0.35, 0.22])
                        while len(rgb) < 3:
                            rgb.append(0.5)
                        rgb[color_ch[parts[2]]] = max(0.0, min(1.0, val))
                        dom_entry["color"] = rgb[:3]
                    elif parts[1] in ("friction", "restitution", "roughness", "metallic", "drive_current_a"):
                        dom_entry[parts[1]] = val
                obj = self._objects.get(dom_id)
                if obj is not None:
                    if parts[1] == "roughness":
                        obj.roughness = max(0.045, min(1.0, val))
                    elif parts[1] == "metallic":
                        obj.metallic = max(0.0, min(1.0, val))
                    elif parts[1] == "friction":
                        obj.friction = max(0.0, val)
                    elif parts[1] == "restitution":
                        obj.restitution = max(0.0, min(1.0, val))
        return self

    def export_usd(
        self,
        out: str | Path,
        *,
        frames: int = 120,
        seed: int = 0,
        sequence: str = "main",
    ) -> SimReport:
        """Simulate this `World` for `frames` steps and bake animated OpenUSD (`.usda`) via `world.bake`."""
        from . import _worker

        out_p = Path(out).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        client = _worker.get_worker(
            self.out_dir,
            locate_gauge=_find_gauge_bin,
            match_dir=False,
        )
        if client is None:
            raise RuntimeError("World.export_usd requires an available `gauge` worker binary")
        rep = client.world_bake(
            self.to_gauge(sequence=sequence),
            out=out_p,
            frames=frames,
            seed=seed,
            sequence=sequence,
            base_dir=out_p.parent,
        )
        return SimReport.from_json(rep)

    def export_dataset(
        self,
        out_dir: str | Path,
        *,
        episodes: int = 16,
        steps_per_episode: int = 16,
        seed: int = 0,
        randomization: Any = None,
        policy: dict[str, Any] | None = None,
        holdout: dict[str, Any] | None = None,
        action_mode: str | dict[str, Any] | None = None,
        write_gpb2: bool = False,
        render_aovs: bool = False,
        write_exr: bool | None = None,
        write_foley_wav: bool = True,
        geode: str = "auto",
        glint: str = "off",
        sequence: str = "main",
    ) -> dict[str, Any]:
        """Export deterministic episodes in parallel via Rust Rayon (`world.export_dataset` RPC).

        Writes `meta/episodes.jsonl`, unified Flicks `meta/annotations.jsonl` +
        `meta/annotations.arrow` + `meta/annotations_schema.json`, per-episode
        `data/episode_*.jsonl` with `timestamp_flicks`, and optional `.gpb2` / EXR / Foley WAV
        artifacts.
        """
        from . import _worker

        out_root = Path(out_dir).resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        n_eps = max(1, int(episodes))
        n_steps = max(1, int(steps_per_episode))

        rand_payload: dict[str, Any] | None = None
        if randomization is not None:
            if hasattr(randomization, "to_spec"):
                rand_payload = randomization.to_spec()
            elif hasattr(randomization, "to_dict"):
                rand_payload = randomization.to_dict()
            elif isinstance(randomization, dict):
                rand_payload = dict(randomization)
            else:
                raise TypeError(
                    f"randomization must be a DomainRandomization or dict, got {type(randomization).__name__}"
                )

        client = _worker.get_worker(
            self.out_dir,
            locate_gauge=_find_gauge_bin,
            match_dir=False,
        )
        if client is None:
            raise RuntimeError("World.export_dataset requires an available `gauge` worker binary")

        eff_write_exr = bool(render_aovs) if write_exr is None else bool(write_exr)
        return client.world_export_dataset(
            self.to_gauge(sequence=sequence),
            out_dir=out_root,
            episodes=n_eps,
            steps_per_episode=n_steps,
            seed=int(seed),
            sequence=sequence,
            randomization=rand_payload,
            policy=policy,
            holdout=dict(holdout) if holdout is not None else None,
            action_mode=action_mode,
            write_exr=eff_write_exr,
            write_gpb2=bool(write_gpb2),
            write_foley_wav=bool(write_foley_wav),
            geode=str(geode),
            glint=str(glint),
            base_dir=out_root,
        )

    # -- the world anchor ----------------------------------------------------------------------

    def _anchor_meta(
        self,
        doc_text: str,
        sequence: str,
        auto_lights: Sequence[WorldLight],
        order: dict[str, list[str]] | None = None,
        *,
        compiled_physics: dict[str, Any] | None = None,
        compiled_output: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """What the sequence's `world` block must hold: Layer-P `physics`, Layer-E `output`,
        spatial `frame`, `clock_strata`, and any non-scene metadata (`base_camera`, `auto_lights`,
        object `base_track`/stashes/retimes) that loading `doc_text` without it would get wrong.
        """
        pre: dict[str, Any] = {}
        if self.frame == "metric_y_up":
            pre["frame"] = "metric_y_up"
        else:
            pre["frame"] = "legacy_y_down"
        if self.clock_strata is not None:
            pre["clock_strata"] = self.clock_strata.to_dict()
        phys = compiled_physics if compiled_physics is not None else self.physics
        if phys is not None:
            pre["physics"] = phys
        out = compiled_output if compiled_output is not None else self.output
        if out is not None:
            pre["output"] = out
        if self.camera.delta_applied:
            pre["camera_base_keys"] = [k.to_dict() for k in self.camera._base_keys]
        if self.objects:
            doc_rate = _doc_rate(doc_text, sequence)
        else:
            try:
                doc_rate = _doc_rate(doc_text, sequence)
            except FileNotFoundError:
                doc_rate = float(self.fps)
        if doc_rate != self.fps:
            pre["fps"] = float(self.fps)
        if (self._dur_frames() - 1) / self.fps != self.duration_s:
            pre["duration_s"] = float(self.duration_s)
        if auto_lights:
            # Lights written for a world that has none are not the world's. Each goes in full
            # beside their ids, so the engine's sheet can tell them from lights the document
            # has changed since, as a load here does.
            pre["auto_lights"] = [lt.id for lt in auto_lights]
            pre["auto_lights_said"] = [
                {
                    "id": lt.id,
                    "kind": lt.kind,
                    "pos": [float(v) for v in lt.pos],
                    "color": lt.color,
                    "intensity": float(lt.intensity),
                    "shadow": float(lt.shadow),
                    "size": None if lt.size is None else float(lt.size),
                    "image": lt.image,
                    "sh_coeffs": None if lt.sh_coeffs is None else [float(v) for v in lt.sh_coeffs],
                }
                for lt in auto_lights
            ]
        pre.update(order or {})
        objects: dict[str, dict[str, Any]] = {
            o.id: {"retime": [float(o.time_scale), float(o.time_offset)]}
            for o in self.objects
            if (o.time_scale, o.time_offset) != (1.0, 0.0)
        }
        if objects:
            pre["objects"] = {oid: dict(rec) for oid, rec in objects.items()}
        if not self.objects:
            meta = dict(pre)
            meta.pop("objects", None)
            if meta and self.frame == "legacy_y_down":
                meta["frame"] = "legacy_y_down"
            return meta
        # Loading the document on trial is most of what a save costs, and a save that changes
        # nothing asks for the same load again. What it loads as hangs on the text and on `pre`
        # alone: the load reads no object's file.
        key = (doc_text, sequence, str(self.out_dir), json.dumps(pre, sort_keys=True, default=repr))
        if self._trial_memo is not None and self._trial_memo[0] == key:
            trial = self._trial_memo[1]
        else:
            trial = World._from_doc_text(
                doc_text,
                base_dir=self.out_dir,
                out_dir=self._scratch_dir(),
                sequence=sequence,
                meta=pre,
            )
            self._trial_memo = (key, trial)
        for obj in self.objects:
            got = trial._objects.get(obj.id)
            if got is None:
                continue
            rec = objects.get(obj.id, {})
            # Beside each thing the clips could not say goes what they did say (`doc`): a load
            # takes the anchor's word only while the document still reads that way, so a value
            # an editor changes in `project.gauge` is not put back by a stale anchor.
            doc: dict[str, Any] = {}
            if not all(
                _num_close(getattr(obj, k), getattr(got, k)) for k in ("roughness", "metallic", "emissive")
            ):
                rec["material"] = {"roughness": obj.roughness, "metallic": obj.metallic, "emissive": obj.emissive}
                doc["material"] = {k: getattr(got, k) for k in _ANCHOR_SAID_BY["material"]}
            if not all(_num_close(getattr(obj, k), getattr(got, k)) for k in ("mass", "restitution", "friction")):
                rec["physics"] = {"mass": obj.mass, "restitution": obj.restitution, "friction": obj.friction}
                doc["physics"] = {k: getattr(got, k) for k in _ANCHOR_SAID_BY["physics"]}
            if obj.parent_id != got.parent_id:
                rec["parent_id"] = obj.parent_id
                doc["parent_id"] = got.parent_id
            # No object's `.glb` holds its base: once an edit (or a moving parent) parts it from
            # the pose the clip shows, only the anchor has it. The stored, rounded form is what is
            # compared, so a loaded world decides the same.
            between = self._emit(obj).get("between", [])
            if between:
                # Keys written only because a parent carries it: not the world's own keys; and
                # its own keys written straight because the stretch on from them is keyed so.
                rec["between"] = between
                straight = self._emit(obj).get("straight", [])
                if straight:
                    rec["straight"] = straight
            if obj._pose_easing != got._pose_easing:
                # A key of a stretch keyed on every frame is written straight: its own easing
                # is the anchor's to keep.
                rec["easing"] = {str(f): dict(e) for f, e in sorted(obj._pose_easing.items())}
                doc["easing"] = {str(f): dict(e) for f, e in sorted(got._pose_easing.items())}
            stored = _canon_track(obj.base_track)
            if not _tracks_close(_track_from_canon(stored), got.base_track) or not _tracks_close(
                obj.delta_track, got.delta_track
            ):
                rec["base_track"] = stored
            for key in ("mid_world", "bbox_min", "bbox_max"):
                if not all(_num_close(a, b) for a, b in zip(getattr(obj, key), getattr(got, key))):
                    rec[key] = [float(v) for v in getattr(obj, key)]
            fields: dict[str, Any] = {}
            for key in _META_FIELDS:
                a, b = getattr(obj, key), getattr(got, key)
                numeric = isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float))
                if not (_num_close(a, b) if numeric else a == b):
                    fields[key] = a
                    doc.setdefault("fields", {})[key] = b
            if fields:
                rec["fields"] = fields
            if doc:
                rec["doc"] = doc
            if rec:
                objects[obj.id] = rec
        meta = dict(pre)
        meta.pop("objects", None)
        if objects:
            meta["objects"] = objects
        if meta and self.frame == "legacy_y_down":
            meta["frame"] = "legacy_y_down"
        return meta

    # -- saving --------------------------------------------------------------------------------

    def _doc_is_only_this_world(self, doc_text: str, folder: Path | None = None) -> bool:
        """True when `project.gauge` holds nothing but clips this world wrote: rewriting it whole
        then loses nothing. Media, effects, transitions, retired ids, other sequences, clips of
        other ids, and parameters the world does not manage all make the answer False."""
        known = set(self._owned_clips) | {o.id for o in self.objects} | set(self._light_order) | {"cam"}
        if not doc_text.strip():
            return True
        try:
            view, _refused = _read_document_lenient(doc_text, str(folder) if folder is not None else None)
        except DocumentError:
            # Not written as a document: nothing of it is this world's to write over.
            return False
        sequences = 0
        gen: str | None = None
        # The engine's own reading of each line, as `[key, said]` words.
        for words in view.get("lines") or []:
            head = words[0][1] if words and words[0][0] is None else None
            keys = [key for key, _said in words[1:] if key is not None]
            bare = [said for key, said in words[1:] if key is None]
            if head in ("gauge", *_WORLD_BLOCK_HEADS):
                # The world block is the world's own.
                continue
            if head == "project":
                if any(key != "name" for key in keys):
                    return False
            elif head == "sequence":
                sequences += 1
                if sequences > 1 or any(key not in ("name", "rate", "size", "audio", "start") for key in keys):
                    return False
            elif head == "track":
                if bare[1:2] != ["video"] or any(key != "name" for key in keys):
                    return False
            elif head == "clip":
                if not bare or (bare[0] not in known and not _is_anchor_id(bare[0])):
                    return False
                gen = None
                for key, said in words[1:]:
                    if key == "gen":
                        gen = (said or "").split("@", 1)[0]
                    elif key not in (None, "at", "dur", "enabled", "parent", "role"):
                        return False
                if gen not in ("camera", "light", "mesh", "title"):
                    return False
            elif head == "set":
                allowed = _WORLD_PROPS_BY_GEN.get(gen or "", frozenset())
                if bare or any(key not in allowed for key in keys):
                    return False
            else:
                return False
        return True

    @staticmethod
    def _doc_summary(doc_text: str) -> Any:
        """A document reduced to what it says, so two spellings of one document compare equal
        (the SDK's and the engine's canonical print differ in order, timecodes and quoting)."""
        parsed = _parse_gauge_doc(doc_text)
        rate = float(parsed["rate"])
        scan = _scan_gauge_ids(doc_text)
        tracks = {cid: info["track"] for seq_clips in scan["clips"].values() for cid, info in seq_clips.items()}

        def norm(value: Any) -> Any:
            if isinstance(value, bool):
                return value
            if isinstance(value, (int, float)):
                return _fmt_num(float(value))
            if isinstance(value, dict):
                return {_frame_of(float(t), rate): norm(v) for t, v in value.items()}
            return str(value)

        clips = []
        for cid in parsed["clip_order"]:
            entry = parsed["clips"][cid]
            props = {k: norm(v) for k, v in entry["props"].items()}
            props.setdefault("enabled", True)
            clips.append(
                (
                    cid,
                    entry.get("gen"),
                    tracks.get(cid),
                    _frame_of(entry.get("at_s", 0.0), rate),
                    _frame_of(entry.get("dur_s", 0.0), rate),
                    entry.get("role", "foreground"),
                    sorted(props.items(), key=lambda kv: kv[0]),
                )
            )
        world = world_lines(parsed.get("world"), 1)
        return (_fmt_num(rate), parsed["size"], sorted(scan["sequences"]), world, clips)

    def _stale_clips(self, info: dict[str, Any]) -> tuple[list[str], list[str]]:
        """`(clips to delete, clips to switch off)`: clips this world put in the document for
        things it no longer has, and the anchor clip a world of before was kept in. A light is
        switched off, not deleted: a deleted id is retired for good and lights get the same
        ids again (`relight`, the lights `to_project` adds)."""
        owned_now: dict[str, str] = info["clips"]
        delete = [cid for cid, kind in self._owned_clips.items() if kind == "object" and cid not in owned_now]
        delete += [cid for cid in info.get("legacy", ()) if cid not in delete]
        disable = [cid for cid, kind in self._owned_clips.items() if kind == "light" and cid not in owned_now]
        return delete, disable

    def save(self, directory: str | Path | None = None) -> Path:
        """Persist this world as `project.gauge` plus immutable content-addressed `.glb` files, and
        return the path of `project.gauge`.

        `project.gauge` holds everything that renders (camera, lights, each object's clip, with
        `enabled=false` for a hidden object), and its sequence's `world` block what no clip
        can say. `assets/<id>_<hash12>.glb` holds an object's canonical content in glTF 2.0
        with `extras`, named by the SHA-256 of its bytes. Nothing else is written. A world
        saved before its document said it itself, in a `world_meta` clip and its `.glb`, is
        written as the document says it now, and that clip is deleted. A file whose content did not change is not touched; changed content
        gets a new name, so earlier revisions stay valid for `gauged` proposal reject and undo.

        A `project.gauge` that holds more than this world (other clips, media, effects, ...) is
        edited in place through `gauge edit` instead of rewritten, which needs the `gauge` binary.
        """
        root = Path(directory).resolve() if directory is not None else self.out_dir
        root.mkdir(parents=True, exist_ok=True)
        self.out_dir = root
        target = root / "project.gauge"
        old = target.read_text(encoding="utf-8") if target.is_file() else None

        if old is not None and not self._doc_is_only_this_world(old, root):
            try:
                gauge_bin = _find_gauge_bin()
            except FileNotFoundError as err:
                raise RuntimeError(
                    f"`{target}` holds more than this world, so it is edited in place rather than "
                    f"rewritten, and that needs the `gauge` binary: {err}"
                ) from None
            scan = _scan_gauge_ids(old, root)
            seq_id = _world_sequence(old, root)
            live = {
                "clips": scan["clips"].get(seq_id, {}),
                "tracks": scan["tracks"].get(seq_id, set()),
                "retired": scan["retired"],
            }
            proj, info = self._compile("Sovereign4DWorld", seq_id, "W", write_assets=True, live=live)
            delete, disable = self._stale_clips(info)
            script = proj.to_edit_script(
                existing_doc=old, exact=_WORLD_CLIP_PROPS, delete_clips=delete, disable_clips=disable, folder=root
            )
            if script.strip():
                edit = ["edit", str(target), "--script", "-"]
                # A script that changes nothing (every clip already says this) leaves the file alone.
                probe = proj._run_gauge([*edit, "--dry-run"], input_text=script, gauge_bin=gauge_bin)
                if json.loads(probe.stdout).get("diff"):
                    proj._run_gauge(edit, input_text=script, gauge_bin=gauge_bin)
            self._owned_clips = dict(info["clips"])
            return target

        name = "Sovereign4DWorld"
        if old is not None:
            m = re.search(r'^project\s+name="((?:[^"\\]|\\.)*)"', old, re.M)
            if m:
                name = _unquote_gauge(f'"{m.group(1)}"')
        proj, info = self._compile(name, "main", "V", write_assets=True)
        text = proj.to_gauge()
        if old is None or (old != text and self._doc_summary(old) != self._doc_summary(text)):
            _atomic_write_bytes(target, text.encode("utf-8"))
        self._owned_clips = dict(info["clips"])
        return target

    def to_edit_script(
        self,
        existing_doc: str | Path | None = None,
        *,
        sequence: str = "main",
        name: str = "sovereign_world",
        track_prefix: str = "W",
        replace_clips: bool = True,
    ) -> str:
        """Compile this 4D World into a non-destructive `.gauge` edit script.

        Writes the content-addressed `.glb` files the script names into `<out_dir>/assets`; it
        does not write `project.gauge`.
        """
        doc_text = self._doc_text(existing_doc)
        # The folder of a document's file has the looks its project adds to the catalog.
        folder = existing_doc.parent if isinstance(existing_doc, Path) else None
        proj, info = self._compile(
            name, sequence, track_prefix, write_assets=True, live=self._live_layout(doc_text, sequence, folder)
        )
        delete, disable = self._stale_clips(info)
        return proj.to_edit_script(
            existing_doc=doc_text,
            replace_clips=replace_clips,
            exact=_WORLD_CLIP_PROPS,
            delete_clips=delete,
            disable_clips=disable,
            folder=folder,
        )

    @staticmethod
    def _doc_text(existing_doc: str | Path | None) -> str:
        if isinstance(existing_doc, Path):
            return existing_doc.read_text(encoding="utf-8") if existing_doc.is_file() else ""
        return existing_doc if isinstance(existing_doc, str) else ""

    @staticmethod
    def _live_layout(doc_text: str, sequence: str, folder: Path | None = None) -> dict[str, Any]:
        scan = _scan_gauge_ids(doc_text, folder)
        return {
            "clips": scan["clips"].get(sequence, {}),
            "tracks": scan["tracks"].get(sequence, set()),
            "retired": scan["retired"],
        }

    def stage_proposal(
        self,
        directory: str | Path | None = None,
        *,
        sequence: str = "main",
        name: str = "sovereign_world",
        track_prefix: str = "W",
        author: str = "python-world",
        revise: str | None = None,
        dry_run: bool = False,
        replace_clips: bool = True,
        fallback_direct: bool = False,
        gauged: str | Path | None = None,
    ) -> dict[str, Any]:
        """Stage this world's changes as a reviewable `gauged` proposal against `project.gauge`.

        Writes only the new content-addressed `.glb` files the proposal names (`project.gauge` is
        `gauged`'s to change, when the proposal is accepted) and lists them as `new_assets` in the
        result. If the proposal is rejected, `discard_proposal()` removes exactly those files
        again; files of an accepted proposal are never removed, so undo and redo keep working.

        `dry_run=True` writes no file at all: the `.glb` files are only named, and the edit
        script is checked with `gauge edit --dry-run` without `gauged`. The result then lists the
        files a real run would create.
        """
        root = Path(directory).resolve() if directory is not None else self.out_dir
        target = root / "project.gauge"
        doc_text = target.read_text(encoding="utf-8") if target.is_file() else ""
        prev_out = self.out_dir
        self.out_dir = root
        try:
            proj, info = self._compile(
                name, sequence, track_prefix, write_assets=not dry_run, live=self._live_layout(doc_text, sequence, root)
            )
        finally:
            if dry_run:
                self.out_dir = prev_out
        delete, disable = self._stale_clips(info)
        edit_kwargs: dict[str, Any] = {
            "replace_clips": replace_clips,
            "exact": _WORLD_CLIP_PROPS,
            "delete_clips": delete,
            "disable_clips": disable,
        }
        if dry_run:
            script = proj.to_edit_script(existing_doc=doc_text, folder=root, **edit_kwargs)
            if not script.strip():
                return {"ok": True, "mode": "noop", "ops": 0, "diff": "", "dry_run": True, "new_assets": []}
            if target.is_file():
                res = proj._run_gauge(["edit", str(target), "--script", "-", "--dry-run"], input_text=script)
            else:
                # No document yet: check against an empty one kept outside the world directory.
                with tempfile.TemporaryDirectory(prefix="gauge_dry_run_") as tmp:
                    stub = Path(tmp) / "project.gauge"
                    stub.write_text(f'gauge 1\nproject name="{name}"\n', encoding="utf-8")
                    res = proj._run_gauge(["edit", str(stub), "--script", "-", "--dry-run"], input_text=script)
            out = json.loads(res.stdout)
            out.update({"ok": True, "mode": "proposal_dry_run", "dry_run": True, "new_assets": info["new_assets"]})
            return out

        out = proj.stage_proposal(
            target,
            author=author,
            revise=revise,
            dry_run=False,
            fallback_direct=fallback_direct,
            gauged=gauged,
            **edit_kwargs,
        )
        out["new_assets"] = list(info["new_assets"])
        proposal_id = out.get("proposalId")
        if isinstance(proposal_id, str):
            self._staged_assets[proposal_id] = list(info["new_assets"])
        elif out.get("mode") != "noop":
            # Applied directly (`fallback_direct`): the document now holds these clips.
            self._owned_clips = dict(info["clips"])
        return out

    def submit(
        self,
        directory: str | Path | None = None,
        *,
        sequence: str = "main",
        name: str = "sovereign_world",
        track_prefix: str = "W",
        mode: str = "apply",
        base_revision: int | None = None,
        proposal: str | None = None,
        ops: Iterable[dict[str, Any]] = (),
        attachments: Iterable[dict[str, Any]] = (),
        scopes: Iterable[str] = (),
        replace_clips: bool = True,
        gauged: str | Path | None = None,
        gauge_bin: str | Path | None = None,
    ) -> dict[str, Any]:
        """Submit this 4D world as ONE atomic `gauge tx` transaction with CAS `.glb` attachments.

        Unlike `stage_proposal()`, no `.glb` files are written into `assets/` until the proposal
        is accepted: every new `.glb` asset is attached in the `TransactionEnvelope` (`attachments`)
        so rejecting or undoing the transaction leaves `assets/` untouched.
        """
        import base64

        root = Path(directory).resolve() if directory is not None else self.out_dir
        probe = Project(name, dir=root, rate=self.fps, size=self.size)
        writes = mode in ("stage", "apply", "revise", "extend")
        if not writes:
            return probe.submit(
                ops,
                mode=mode,
                base_revision=base_revision,
                proposal=proposal,
                attachments=attachments,
                scopes=scopes,
                compile_project=False,
                gauged=gauged,
                gauge_bin=gauge_bin,
            )

        on = proposal if mode == "extend" else None
        state = probe.observe(
            "state",
            include=["document"],
            proposal=on,
            gauged=gauged,
            gauge_bin=gauge_bin,
        )
        if base_revision is None:
            base_revision = int(state["revision"])
        doc_text = str(state.get("document", ""))

        prev_out = self.out_dir
        self.out_dir = root
        try:
            proj, info = self._compile(
                name,
                sequence,
                track_prefix,
                write_assets=False,
                live=self._live_layout(doc_text, sequence, root),
            )
        finally:
            self.out_dir = prev_out

        all_attachments: list[dict[str, Any]] = [dict(a) for a in attachments]
        needed = set(info["new_assets"])
        if needed:
            seen_rel: set[str] = {str(a.get("path", "")) for a in all_attachments}
            for obj in self.objects:
                if obj.kind == "title_3d":
                    continue
                glb_name = obj.glb_name()
                rel = f"assets/{glb_name}"
                if rel in needed and rel not in seen_rel:
                    b64 = base64.b64encode(obj.glb_bytes()).decode("ascii")
                    all_attachments.append({"path": rel, "base64": b64})
                    seen_rel.add(rel)

        delete, disable = self._stale_clips(info)
        script = proj.to_edit_script(
            existing_doc=doc_text,
            folder=root,
            replace_clips=replace_clips,
            exact=_WORLD_CLIP_PROPS,
            delete_clips=delete,
            disable_clips=disable,
        )
        all_ops: list[dict[str, Any]] = []
        if script.strip():
            all_ops.append({"op": "script", "script": script})
        all_ops.extend(dict(op) for op in ops)
        res = proj.submit(
            all_ops,
            mode=mode,
            base_revision=base_revision,
            proposal=proposal,
            attachments=all_attachments,
            scopes=scopes,
            compile_project=False,
            gauged=gauged,
            gauge_bin=gauge_bin,
        )
        if res.get("status") == "accepted":
            self._owned_clips = dict(info["clips"])
        return res

    def discard_proposal(
        self,
        proposal_id: str,
        directory: str | Path | None = None,
        *,
        new_assets: Sequence[str] | None = None,
        gauged: str | Path | None = None,
    ) -> dict[str, Any]:
        """Reject a proposal this world staged and remove the asset files only it brought in.

        Asks `gauged` to reject `proposal_id` and, only once that succeeded, deletes the files
        `stage_proposal()` reported as `new_assets` for it (pass them as `new_assets` when the
        proposal was staged by another `World` instance). A file is kept when the current
        `project.gauge` or any proposal still waiting names it. A proposal that was accepted
        cannot be rejected, so the files of anything undo or redo can reach are never deleted.
        Returns `{"rejected", "removed", "kept"}`.
        """
        root = Path(directory).resolve() if directory is not None else self.out_dir
        staged = list(new_assets) if new_assets is not None else list(self._staged_assets.get(proposal_id, []))
        base_cmd = ["--dir", str(root)]
        gauged_bin = str(gauged) if gauged is not None else os.environ.get("GAUGED_BIN")
        if gauged_bin:
            base_cmd += ["--gauged", gauged_bin]
        runner = Project("discard", dir=root)
        res = runner._run_gauge([*base_cmd, "reject", proposal_id, "--json"])
        # An id is long, and enough of its start or end to be one proposal's names it too.
        rejected = json.loads(res.stdout).get("rejected")
        if not (isinstance(rejected, str) and (rejected.startswith(proposal_id) or rejected.endswith(proposal_id))):
            raise RuntimeError(f"`gauge reject {proposal_id}` did not confirm the rejection: {res.stdout.strip()!r}")

        referenced = ""
        target = root / "project.gauge"
        if target.is_file():
            referenced += target.read_text(encoding="utf-8")
        # What the proposals still waiting would run: a file one of them names is kept.
        listing = json.loads(runner._run_gauge([*base_cmd, "proposals", "--json"]).stdout)
        for waiting in listing["proposals"]:
            referenced += f"{waiting.get('script', '')}\n{waiting.get('source', '')}\n{waiting.get('documentDiff', '')}\n"
        removed: list[str] = []
        kept: list[str] = []
        root_res = root.resolve()
        for rel in staged:
            file = (root / rel).resolve()
            if not file.is_relative_to(root_res / "assets") or Path(rel).name in referenced:
                kept.append(rel)
                continue
            if file.is_file():
                file.unlink()
                removed.append(rel)
        self._staged_assets.pop(proposal_id, None)
        return {"rejected": proposal_id, "removed": removed, "kept": kept}

    # -- loading -------------------------------------------------------------------------------

    @classmethod
    def load(cls, path: str | Path) -> World:
        """Load a saved world from its directory, or from the `project.gauge` in it.

        `<dir>/project.gauge` and the `.glb` files it names are the world. A `world.json`
        manifest, which a world was saved as before its document held it, is not read.
        """
        p = Path(path).resolve()
        doc = p / "project.gauge" if p.is_dir() else p
        if doc.suffix == ".gauge" and doc.is_file():
            return cls._load_project(doc)
        raise FileNotFoundError(
            f"no world at `{p}`: expected a directory holding `project.gauge`, or that file" + _of_before(p)
        )

    @classmethod
    def _load_project(cls, doc_path: Path, *, sequence: str | None = None, out_dir: Path | None = None) -> World:
        base_dir = doc_path.parent
        return cls._from_doc_text(
            doc_path.read_text(encoding="utf-8"),
            base_dir=base_dir,
            out_dir=out_dir if out_dir is not None else base_dir,
            sequence=sequence,
        )

    @classmethod
    def _from_doc_text(
        cls,
        text: str,
        *,
        base_dir: Path,
        out_dir: Path,
        sequence: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> World:
        """Build a world from `.gauge` text: what the clips cannot say from its sequence's
        `world` (`meta`, as the engine reads it when not given: from the block, or from the
        `.glb` of a world of before's `world_meta` clip), and every edit derived as
        `effective (-) base`."""
        parsed = _parse_gauge_doc(text, default_fps=30.0, target_sequence=sequence, folder=base_dir)
        clips: dict[str, dict[str, Any]] = parsed["clips"]
        _refuse_footage_objects(clips, base_dir)
        if meta is None:
            _warn_of_anchor(parsed.get("legacy_anchor"), base_dir)
            meta = _meta_of_world(parsed.get("world"))
        phys = meta.get("physics")
        if isinstance(phys, dict):
            _refuse_footage_visual_meshes(phys.get("domains") or (), base_dir)
        doc_rate = float(parsed["rate"] or 30.0)
        fps = float(meta["fps"]) if "fps" in meta else doc_rate
        # Every world clip / default observer cut is one frame longer than the world, so its last moment renders.
        ends = [
            _frame_of(c.get("at_s", 0.0) + c.get("dur_s", 0.0), doc_rate)
            for c in clips.values()
            if _is_world_clip(c)
        ]
        if not ends and isinstance(meta.get("output"), dict):
            cuts = meta["output"].get("cuts") or ()
            if cuts:
                max_fl = max(int(c.get("out_start_flicks", 0)) + int(c.get("duration_flicks", 0)) for c in cuts)
                if max_fl > 0:
                    ends = [_flicks_to_frame(max_fl, doc_rate)]
        duration = 2.0
        if ends:
            duration = max(1, max(ends) - 1) / fps
        if "duration_s" in meta:
            duration = float(meta["duration_s"])
        default_frame = "metric_y_up" if parsed.get("world") is not None else "legacy_y_down"
        frame = meta.get("frame") or default_frame
        user_phys = _strip_scene_from_physics(phys) if isinstance(phys, dict) else None
        world = cls(
            size=parsed["size"] or (1280, 720),
            fps=fps,
            duration_s=duration,
            out_dir=out_dir,
            frame=frame,
            clock_strata=meta.get("clock_strata"),
            gravity=tuple(user_phys["gravity"]) if isinstance(user_phys, dict) and "gravity" in user_phys else None,
            ground_y=user_phys.get("ground_y") if isinstance(user_phys, dict) else 0.0,
            substeps=user_phys.get("substeps") if isinstance(user_phys, dict) else None,
        )
        if isinstance(user_phys, dict):
            world._apply_physics_dict(user_phys)
        raw_out = meta.get("output")
        if isinstance(raw_out, dict) and not _is_implicit_default_cut(raw_out):
            world._apply_output_dict(raw_out)
        base_keys = meta.get("camera_base_keys")
        if base_keys:
            world.camera = WorldCamera([CameraKey.from_dict(k) for k in base_keys], aspect=world.aspect)
        world._sync_parsed(parsed, base_dir=base_dir, fresh=True, meta=meta)
        return world

    def sync_from_project(
        self,
        project_path: str | Path,
        *,
        sequence: str | None = None,
    ) -> World:
        """Reverse-sync Editor/MCP edits from a `.gauge` document (or edit script) back into this `World`."""
        p = Path(project_path).resolve()
        if p.is_dir():
            p = p / "project.gauge"
        if not p.is_file():
            raise FileNotFoundError(f"project file not found: {p}")
        text = p.read_text(encoding="utf-8")
        full_doc = _is_document(text)
        if full_doc:
            parsed = _parse_gauge_doc(
                text, default_fps=self.fps, target_sequence=sequence, folder=p.parent, frames_fps=self.fps
            )
            sync_world = True
        else:
            parsed = self._sets_of_script(text, sequence)
            sync_world = any(
                ln.lstrip().startswith(("world set", "world remove", "output ")) for ln in text.splitlines()
            )
        self._sync_parsed(parsed, base_dir=p.parent, fresh=False, sync_world=sync_world)
        return self

    def _sets_of_script(self, script_text: str, sequence: str | None) -> dict[str, Any]:
        """What an edit script sets of this world ([`_sets_of_script`])."""
        saved = self.out_dir / "project.gauge" if self.out_dir is not None else None
        saved_text = saved.read_text(encoding="utf-8") if saved is not None and saved.is_file() else None
        own = sequence or (_world_sequence(saved_text, saved.parent) if saved_text is not None else None) or "main"
        if saved is not None and saved_text is not None and not self._doc_is_only_this_world(saved_text, saved.parent):
            try:
                return _sets_of_script(script_text, saved, default_fps=self.fps, target_sequence=own)
            except GaugeError as refused:
                raise GaugeError(
                    f"{refused}\nThe script was run on {saved}, which holds more than this world: "
                    "what of the world is not saved there yet is not there for a script to set.",
                    code=refused.code,
                    message=refused.message,
                ) from refused
        proj, _info = self._compile("Sovereign4DWorld", own, "V", write_assets=False)
        with tempfile.TemporaryDirectory(prefix="gauge-script-") as folder:
            base = Path(folder) / "project.gauge"
            base.write_text(proj.to_gauge(), encoding="utf-8")
            return _sets_of_script(script_text, base, default_fps=self.fps, target_sequence=own)

    def _sync_parsed(
        self,
        parsed: dict[str, Any],
        *,
        base_dir: Path,
        fresh: bool,
        meta: dict[str, Any] | None = None,
        sync_world: bool = False,
    ) -> None:
        """Apply a parsed `.gauge` document or edit script to this world."""
        meta = meta or {}
        world_meta: dict[str, Any] = meta
        if not fresh and sync_world and parsed.get("world") is not None:
            world_meta = _meta_of_world(parsed.get("world"))
            self.frame = world_meta.get("frame") or "metric_y_up"
            self.clock_strata = ClockStrata.coerce(world_meta.get("clock_strata"))
            raw_phys = world_meta.get("physics")
            self._apply_physics_dict(_strip_scene_from_physics(raw_phys) if isinstance(raw_phys, dict) else None)
            raw_out = world_meta.get("output")
            self._apply_output_dict(None if _is_implicit_default_cut(raw_out) else raw_out)
        meta_objs: dict[str, Any] = (meta.get("objects") or {}) if fresh else {}
        fps = self.fps
        doc_size = parsed["size"]
        doc_aspect = (doc_size[0] / max(1, doc_size[1])) if doc_size is not None else self.aspect
        clips: dict[str, dict[str, Any]] = parsed["clips"]
        clip_order: list[str] = parsed["clip_order"]
        has_legacy_world_clips = any(
            not _is_anchor_id(cid)
            and (
                _is_world_clip(c)
                or cid == "cam"
                or cid in self._objects
                or cid in self._lights
            )
            for cid, c in clips.items()
        )
        raw_phys_scene = world_meta.get("physics") if (fresh or sync_world) else None
        if isinstance(raw_phys_scene, dict) and not has_legacy_world_clips and _physics_has_scene_entities(raw_phys_scene):
            self._sync_layer_p_scene(
                raw_phys_scene,
                meta=world_meta,
                meta_objs=meta_objs,
                base_dir=base_dir,
                fresh=fresh,
                doc_aspect=doc_aspect,
            )
            return

        def enabled_in_doc(cid: str, current: bool) -> bool:
            centry = clips.get(cid)
            if centry is None:
                return current
            if centry.get("track_enabled") is False:
                return False  # a clip shows only on a track that does
            raw = centry["props"].get("enabled")
            if raw is None:
                return True if centry.get("is_full_clip") else current
            return raw if isinstance(raw, bool) else str(raw).lower() != "false"

        def resets_of(centry: dict[str, Any]) -> set[str]:
            raw = centry["props"].get("reset")
            return {s.strip() for s in str(raw).split(",") if s.strip()} if raw else set()

        # 1. Sync camera clip (`cam` preferred, else first `gen=camera`).
        cam_cid: str | None = None
        if "cam" in clips and clips["cam"].get("gen") in ("camera", None):
            cam_cid = "cam"
        else:
            for cid in clip_order:
                if clips[cid].get("gen") == "camera":
                    cam_cid = cid
                    break
        if cam_cid is not None:
            centry = clips[cam_cid]
            cprops = centry["props"]
            cleared = resets_of(centry)
            whole = bool(centry.get("is_full_clip"))
            if "geodesic" in cprops:
                gv = cprops["geodesic"]
                self.camera.geodesic = gv if isinstance(gv, bool) else str(gv).lower() == "true"
            elif "geodesic" in cleared or (whole and any(isinstance(cprops.get(k), dict) for k in _CAMERA_KEYS)):
                # A camera clip that moves and does not say it is on one path moves each
                # number on its own curve. One that stays says nothing either way.
                self.camera.geodesic = False
            if "look_at" in cprops:
                lv = str(cprops["look_at"]).strip()
                self.camera.toric_target = lv or None
            elif whole or "look_at" in cleared:
                self.camera.toric_target = None
            if "framing" in cprops:
                fv = str(cprops["framing"]).strip()
                self.camera.toric_framing = None if (not fv or fv == "none") else fv
            elif whole or "framing" in cleared:
                self.camera.toric_framing = None
            if "headroom" in cprops:
                self.camera.toric_headroom = _eval_kf_float(cprops["headroom"], 0.0, 0.10)
            elif whole or "headroom" in cleared:
                self.camera.toric_headroom = None
            if "frame_x" in cprops:
                self.camera.toric_screen_x = _eval_kf_float(cprops["frame_x"], 0.0, 0.0)
            elif whole or "frame_x" in cleared:
                self.camera.toric_screen_x = None
            if "avoid" in cprops:
                av = str(cprops["avoid"]).strip()
                self.camera.toric_avoid = av or None
            elif whole or "avoid" in cleared:
                self.camera.toric_avoid = None

            cam_pose_keys = _CAMERA_KEYS
            if any(k in cprops for k in cam_pose_keys):
                cam_frames = sorted({max(0, _frame_of(t, fps)) for t in _collect_kf_times(cprops, cam_pose_keys)})
                new_cam_keys: list[CameraKey] = []
                eased_before = {
                    max(0, _frame_of(k.t, fps)): k.easing or {} for k in self.camera._effective_keys
                }
                # What the document does not say keeps the easing it had, while the keys stay
                # on the frames they were on: a key on a new frame cuts the curves of the
                # numbers it does not say, and those are then straight, as a world draws them.
                keeps = not whole and sorted(eased_before) == cam_frames
                for frame in cam_frames:
                    t_val = frame / fps
                    ref = self.camera.at(t_val)
                    easing = {k: e for k, e in eased_before.get(frame, {}).items() if k not in cprops and keeps}
                    for key in cam_pose_keys:
                        said_easing = _easing_at_frame(cprops.get(key), frame, fps)
                        if said_easing is not None:
                            easing[key] = said_easing
                    new_cam_keys.append(
                        CameraKey(
                            t=t_val,
                            easing=easing or None,
                            **{
                                key: (
                                    _kf_at_frame(cprops[key], frame, fps, getattr(ref, key))
                                    if key in cprops
                                    else getattr(ref, key)
                                )
                                for key in cam_pose_keys
                            },
                        )
                    )
                self.camera._effective_keys = new_cam_keys
                if fresh:
                    # With base keys in the anchor the camera has a delta; without, the keys
                    # the document shows are the base.
                    if meta.get("camera_base_keys"):
                        self.camera._delta_applied = True
                    else:
                        self.camera._base_keys = [CameraKey(**k.__dict__) for k in new_cam_keys]
                        self.camera._delta_applied = False
                else:
                    base_k = self.camera._base_keys
                    same_as_base = len(base_k) == len(new_cam_keys) and all(
                        abs(a.t - b.t) < 1e-4
                        and abs(a.x - b.x) < 1e-5
                        and abs(a.y - b.y) < 1e-5
                        and abs(a.z - b.z) < 1e-5
                        and abs(a.pan - b.pan) < 1e-4
                        and abs(a.tilt - b.tilt) < 1e-4
                        and abs(a.roll - b.roll) < 1e-4
                        and abs(a.fov - b.fov) < 1e-4
                        for a, b in zip(base_k, new_cam_keys)
                    )
                    self.camera._delta_applied = not same_as_base
                    if same_as_base:
                        # The same keys, eased as the document now says.
                        for base_key, key in zip(base_k, new_cam_keys):
                            base_key.easing = dict(key.easing) if key.easing else None
            self._owned_clips[cam_cid] = "camera"

        # 2. Sync lights (including native Order-2 `kind=sh` lights with `sh_coeffs`).
        for cid in clip_order:
            centry = clips[cid]
            if _is_anchor_id(cid) or (centry.get("gen") != "light" and cid not in self._lights):
                continue
            if centry.get("gen") == "light":
                self._owned_clips[cid] = "light"
            if not enabled_in_doc(cid, True):
                # A light switched off in the document is not one of the world's lights.
                if cid in self._lights:
                    del self._lights[cid]
                    self._light_order.remove(cid)
                continue
            lprops = centry["props"]
            prev_lt = self._lights.get(cid)
            lkind = str(lprops.get("kind", prev_lt.kind if prev_lt else "point"))
            prev_pos = prev_lt.pos if prev_lt else (0.0, 0.0, 0.0)
            lx = (
                _world_x(_eval_kf_float(lprops["x"], 0.0, _document_x(prev_pos[0], doc_aspect)), doc_aspect)
                if "x" in lprops
                else prev_pos[0]
            )
            ly = _eval_kf_float(lprops["y"], 0.0, prev_pos[1]) if "y" in lprops else prev_pos[1]
            lz = _eval_kf_float(lprops["z"], 0.0, prev_pos[2]) if "z" in lprops else prev_pos[2]
            lcolor = str(lprops.get("color", prev_lt.color if prev_lt else "#ffffff"))
            lint = _eval_kf_float(lprops["intensity"], 0.0, prev_lt.intensity if prev_lt else 1.0) if "intensity" in lprops else (prev_lt.intensity if prev_lt else 1.0)
            lshadow = _eval_kf_float(lprops["shadow"], 0.0, prev_lt.shadow if prev_lt else 0.0) if "shadow" in lprops else (prev_lt.shadow if prev_lt else 0.0)
            lsize = _eval_kf_float(lprops["size"], 0.0) if "size" in lprops else (prev_lt.size if prev_lt else None)
            limg = (str(lprops["image"]) or None) if "image" in lprops else (prev_lt.image if prev_lt else None)
            if "sh_coeffs" in lprops:
                lsh = _normalize_sh_coeffs(lprops["sh_coeffs"])
            elif lkind == "sh" and prev_lt is not None:
                lsh = prev_lt.sh_coeffs
            else:
                lsh = None
            lt = WorldLight(
                id=cid,
                kind=lkind,
                pos=(lx, ly, lz),
                color=lcolor,
                intensity=lint,
                shadow=lshadow,
                size=lsize,
                image=limg,
                sh_coeffs=lsh,
            )
            if cid not in self._lights:
                self._light_order.append(cid)
            self._lights[cid] = lt

        # 3. Sync objects (`gen=mesh`, a `gen=title` in depth, and `set <existing_id>` edits).
        obj_cids: list[str] = []
        for cid in clip_order:
            centry = clips[cid]
            gen = centry.get("gen")
            if _is_anchor_id(cid):
                if gen == "mesh":
                    self._owned_clips[cid] = "meta"
                continue
            if cid == cam_cid or (gen is None and cid in self._lights):
                continue
            if cid in self._objects or gen == "mesh" or (gen == "title" and _is_true(centry["props"].get("three_d"))):
                obj_cids.append(cid)

        # Ensure new objects exist, and settle parents and visibility, before pose resolution.
        new_obj_ids: set[str] = set()
        for cid in obj_cids:
            centry = clips[cid]
            oprops = centry["props"]
            gen = centry.get("gen")
            if cid not in self._objects:
                if not _SAFE_OBJ_ID_RE.match(cid) or ".." in cid:
                    continue
                if gen == "title":
                    size = _eval_kf_float(oprops.get("size", 0.075), 0.0, 0.075)
                    obj = WorldObject(
                        id=cid,
                        kind="title_3d",
                        tall_world=size,
                        title_text=str(oprops.get("text", cid)),
                        title_color=str(oprops.get("color", "#ffffff")),
                        title_size=size,
                    )
                else:
                    raw_file = oprops.get("file")
                    tall = max(1e-4, _eval_kf_float(oprops.get("height", 0.25), 0.0, 0.25))
                    half = 0.5 * tall
                    obj = WorldObject(
                        id=cid,
                        kind="python_3d",
                        tall_world=tall,
                        bbox_min=(-half, -half, -half),
                        bbox_max=(half, half, half),
                        glb_path=_resolve_doc_file(raw_file, base_dir),
                        material_mode="unlit_footage" if _is_true(oprops.get("unlit")) else "relightable_pbr",
                        roughness=None,
                        metallic=None,
                    )
                new_obj_ids.add(cid)
                retime = (meta_objs.get(cid) or {}).get("retime")
                if retime:
                    # The poses below are read against the base at the object's own time.
                    obj.time_scale, obj.time_offset = float(retime[0]), float(retime[1])
                self._register_obj(obj)
            obj = self._objects[cid]
            self._owned_clips[cid] = "object"
            if gen == "mesh" and "role" in centry:
                obj.role = centry["role"]
            parent_val = centry.get("parent")
            if "parent" in oprops:
                parent_val = str(oprops["parent"]).strip()
            if parent_val is not None:
                obj.parent_id = None if (not parent_val or parent_val == "none") else str(parent_val)
            elif centry.get("is_full_clip"):
                # A whole clip without `parent=` has none composed. The link itself is dropped
                # only if it would have been written: a hidden parent's children carry none.
                par = self._objects.get(obj.parent_id) if obj.parent_id else None
                if par is not None and enabled_in_doc(par.id, par.visible):
                    obj.parent_id = None
            obj.visible = enabled_in_doc(cid, obj.visible)

        composed: dict[str, str | None] = {}
        for cid in obj_cids:
            if cid in self._objects:
                par = self._composed_parent(self._objects[cid])
                composed[cid] = par.id if par is not None else None

        # Topologically sort objects (parents before children) so parent-local poses un-nest cleanly.
        ordered_cids: list[str] = []
        visited: set[str] = set()
        visiting: set[str] = set()
        cid_set = set(obj_cids)

        def _visit(cid: str) -> None:
            if cid in visited or cid in visiting or cid not in self._objects:
                return
            visiting.add(cid)
            pid = composed.get(cid)
            if pid and pid in cid_set and pid not in visited:
                _visit(pid)
            visiting.remove(cid)
            visited.add(cid)
            ordered_cids.append(cid)

        for cid in obj_cids:
            _visit(cid)

        poses_by_cid: dict[str, list[tuple[int, SE3]]] = {}
        # The poses each clip says, in its parent's frame as the engine reads them there.
        local_by_cid: dict[str, list[tuple[int, SE3]]] = {}
        # What an object new to this world that the anchor holds no base of was settled with.
        placed_by_cid: dict[str, tuple[set[int], set[int]]] = {}
        said_by_cid: dict[str, dict[int, tuple[float, ...]]] = {}
        for cid in ordered_cids:
            obj = self._objects[cid]
            centry = clips[cid]
            oprops = centry["props"]
            is_full_clip = bool(centry.get("is_full_clip"))
            cleared = resets_of(centry)

            if "unlit" in oprops:
                uv = oprops["unlit"]
                if uv is True or str(uv).lower() == "true":
                    obj.material_mode = "unlit_footage"
                elif uv is False or str(uv).lower() == "false":
                    obj.material_mode = "relightable_pbr"
            if "roughness" in oprops:
                obj.roughness = _keep_exact(obj.roughness, max(0.045, min(1.0, _eval_kf_float(oprops["roughness"], 0.0, 0.72))))
            if "metallic" in oprops:
                obj.metallic = _keep_exact(obj.metallic, max(0.0, min(1.0, _eval_kf_float(oprops["metallic"], 0.0, 0.0))))
            if "emissive" in oprops:
                obj.emissive = _keep_exact(obj.emissive, max(0.0, _eval_kf_float(oprops["emissive"], 0.0, 0.0)))
            # What carries it draws it as large again: a size the clip says is over that.
            pid = composed.get(cid)
            by = self._legacy_carry_scale(self._objects.get(pid) if pid else None)
            if obj.kind != "title_3d" and ("scale" in oprops or (is_full_clip and centry.get("gen") == "mesh")):
                # A whole clip that says no `scale` is at its parents' size.
                said_scale = max(1e-4, _eval_kf_float(oprops.get("scale", 1.0), 0.0, obj.scale / by))
                obj.scale = _keep_scaled(obj.scale, said_scale, by)
            if "opacity" in oprops:
                obj.opacity = _keep_exact(obj.opacity, _eval_kf_float(oprops["opacity"], 0.0, obj.opacity))
            if "height" in oprops:
                obj.tall_world = _keep_exact(obj.tall_world, max(1e-4, _eval_kf_float(oprops["height"], 0.0, obj.tall_world)))
            if "physics" in oprops:
                pm = str(oprops["physics"]).strip().lower()
                if pm in ("none", "static", "dynamic", "cloth"):
                    obj.physics = pm
            elif "physics" in cleared or (is_full_clip and centry.get("gen") == "mesh"):
                obj.physics = "none"
            if "mass" in oprops:
                obj.mass = _keep_exact(obj.mass, max(0.01, _eval_kf_float(oprops["mass"], 0.0, obj.mass)))
            if "restitution" in oprops:
                obj.restitution = _keep_exact(
                    obj.restitution, max(0.0, min(1.0, _eval_kf_float(oprops["restitution"], 0.0, obj.restitution)))
                )
            if "friction" in oprops:
                obj.friction = _keep_exact(
                    obj.friction, max(0.0, min(2.0, _eval_kf_float(oprops["friction"], 0.0, obj.friction)))
                )
            if "stretch" in oprops:
                obj.stretch = _keep_exact(obj.stretch, max(0.0, _eval_kf_float(oprops["stretch"], 0.0, obj.stretch)))
            if "bending" in oprops:
                obj.bending = _keep_exact(obj.bending, max(0.0, _eval_kf_float(oprops["bending"], 0.0, obj.bending)))
            if "cloth_pin" in oprops:
                cp = str(oprops["cloth_pin"]).strip().lower()
                if cp in ("top", "corners", "left", "right", "none"):
                    obj.cloth_pin = cp
            if "wind_x" in oprops:
                obj.wind_x = _keep_exact(obj.wind_x, _eval_kf_float(oprops["wind_x"], 0.0, obj.wind_x))
            if "wind_z" in oprops:
                obj.wind_z = _keep_exact(obj.wind_z, _eval_kf_float(oprops["wind_z"], 0.0, obj.wind_z))
            if "file" in oprops and isinstance(oprops["file"], str) and oprops["file"].strip():
                resolved_fp = _resolve_doc_file(oprops["file"], base_dir)
                if resolved_fp is not None and (resolved_fp.is_file() or obj.glb_path is None):
                    obj.glb_path = resolved_fp
            if obj.kind == "title_3d":
                if "text" in oprops:
                    obj.title_text = str(oprops["text"])
                if "color" in oprops:
                    obj.title_color = str(oprops["color"])
                if "size" in oprops or "scale" in oprops:
                    # Its `size` as large again as its `scale` and what carries it (`by`) say;
                    # what it leaves unsaid is as the world wrote it.
                    if "scale" in oprops:
                        said_scale = _eval_kf_float(oprops["scale"], 0.0, 1.0)
                    else:
                        said_scale = 1.0 if is_full_clip else 1.0 / by
                    net = max(1e-9, said_scale * by)
                    said_size = _eval_kf_float(oprops["size"], 0.0, obj.title_size) if "size" in oprops else obj.title_size
                    obj.title_size = _keep_scaled(obj.title_size, said_size, net)

            if "handles" in oprops:
                # Kept as the document says them, plain or keyed: the SDK does not read inside.
                said_h = oprops["handles"]
                obj._handles = said_h if isinstance(said_h, _KeyedText) else str(said_h)
            elif is_full_clip or "handles" in cleared:
                # A whole clip without `handles=` (or one that resets it) has none.
                obj._handles = None

            # What the world wrote of it, as it was before this clip is read.
            had_easing = dict(obj._pose_easing)
            before = self._emit(obj) if any(k in oprops for k in _POSE_KEYS) else None
            if is_full_clip:
                # A whole clip says all of its easing again.
                obj._pose_easing = {}
            if any(k in oprops for k in _POSE_KEYS):
                pid = composed.get(cid)
                parent_obj = self._objects.get(pid) if pid else None
                assert before is not None
                cur_track = before["world"]
                frames = sorted({max(0, _frame_of(t, fps)) for t in _collect_kf_times(oprops, _POSE_KEYS)})
                world_poses: list[tuple[int, SE3]] = []
                # What the document does not say keeps the easing it had, while the keys stay
                # on the frames they were on (see the camera's).
                same_keys = frames == [int(f) for f, _ in cur_track]
                if not same_keys:
                    obj._pose_easing = {}
                # How the clip was written to ease: where the document still says that, the world
                # keeps its own (a stretch keyed on every frame is written straight).
                wrote = before["easing"] if same_keys else {}
                # A mesh is saved on one path, where one easing takes all of its pose on: a
                # whole clip that eases each number on its own has none to give it.
                on_one_path = obj.kind == "title_3d" or not is_full_clip or oprops.get("geodesic") is True
                # Its parents are read already: what they write is worked out once for all its keys.
                carried: dict[str, dict[str, Any]] = {}
                for frame in frames:
                    doc_eased = {
                        k: e
                        for k in (_POSE_KEYS if on_one_path else ())
                        if (e := _easing_at_frame(oprops.get(k), frame, fps)) is not None
                    }
                    as_written = {k: e for k, e in wrote.get(frame, {}).items() if k in oprops}
                    if obj.kind != "title_3d" and wrote.get(frame):
                        # A mesh writes the easing its pose takes on all six of its numbers.
                        one = next((wrote[frame][n] for n in _OBJECT_PATH_KEYS if n in wrote[frame]), None)
                        as_written = {k: one for k in _POSE_KEYS if k in oprops and one not in (None, "linear")}
                    if same_keys and on_one_path and doc_eased == as_written:
                        if frame in had_easing:
                            obj._pose_easing[frame] = had_easing[frame]
                    else:
                        eased = {k: e for k, e in obj._pose_easing.get(frame, {}).items() if k not in oprops}
                        eased.update(doc_eased)
                        if eased:
                            obj._pose_easing[frame] = eased
                        else:
                            obj._pose_easing.pop(frame, None)
                    cur_w = WorldObject._eval_track(cur_track, float(frame))
                    # What the clip says, and so what it does not say keeps (`_said_of_local`).
                    roll = self._legacy_carry_roll(parent_obj, float(frame), carried) if obj.kind == "title_3d" else 0.0
                    took_w, across = self._legacy_carry_frame(obj, parent_obj, None, float(frame), carried)
                    cur_local = _said_of_local(took_w.inverse() @ cur_w, across, roll) if took_w is not None else cur_w
                    cur_rx, cur_ry, cur_rz = cur_local.to_gauge_euler_deg()

                    def said(key: str, current: float) -> float:
                        return _kf_at_frame(oprops[key], frame, fps, current) if key in oprops else current

                    lx = _world_x(said("x", 0.0), doc_aspect) if "x" in oprops else cur_local.t[0]
                    local_pose = SE3.from_gauge_euler_deg(
                        said("rotate_x", cur_rx),
                        said("rotate_y", cur_ry),
                        said("rotation", cur_rz),
                        (lx, said("y", cur_local.t[1]), said("z", cur_local.t[2])),
                    )
                    world_poses.append(
                        (frame, (took_w @ _local_of_said(local_pose, across, roll)) if took_w is not None else local_pose)
                    )
                    local_by_cid.setdefault(cid, []).append((frame, local_pose))
                poses_by_cid[cid] = world_poses
                # The six numbers the document says on each key: where a clip says only some
                # of them on the keys the world wrote, the rest are still the ones it wrote.
                unsaid = dict(zip(before["frames"], before["local"])) if same_keys else {}
                said_by_cid[cid] = {
                    frame: tuple(
                        _kf_at_frame(oprops[k], frame, fps, 0.0) if k in oprops else unsaid[frame][i]
                        for i, k in enumerate(_POSE_KEYS)
                    )
                    for frame in frames
                } if all(k in oprops for k in _POSE_KEYS) or same_keys else {}

                if cid in new_obj_ids:
                    # Nothing holds a base for this object: where the document puts it is its base.
                    self._place_where_said(obj, world_poses, fps)
                    p0 = world_poses[0][1].t
                    obj.mid_world = p0
                    if obj.kind == "title_3d":
                        obj.tall_world = obj.title_size
                        obj.bbox_min = (p0[0] - 0.25, p0[1] - obj.title_size * 0.6, p0[2] - 0.01)
                        obj.bbox_max = (p0[0] + 0.25, p0[1] + obj.title_size * 0.6, p0[2] + 0.01)
                    else:
                        half = 0.5 * obj.tall_world
                        obj.bbox_min = (p0[0] - half, p0[1] - half, p0[2] - half)
                        obj.bbox_max = (p0[0] + half, p0[1] + half, p0[2] + half)
                anchored = cid in new_obj_ids and isinstance(meta_objs.get(cid), dict) and "base_track" in meta_objs[cid]
                if (cid not in new_obj_ids or all(k in oprops for k in _POSE_KEYS)) and not anchored:
                    # (One the anchor holds the base of is settled once that base is in.) What a
                    # world new to the object would write is no word of its document's.
                    wrote_it = same_keys and cid not in new_obj_ids
                    between = set(before.get("between", [])) if wrote_it else set()
                    straight = set(before.get("straight", [])) if wrote_it else set()
                    self._settle_carried(obj, world_poses, between, straight, said_by_cid[cid], oprops)
                    placed_by_cid[cid] = (between, straight)

        if not fresh:
            return

        # A load: finish with what only the anchor knows, on top of what the clips gave.
        for cid, rec in meta_objs.items():
            obj = self._objects.get(cid)
            if obj is None or not isinstance(rec, dict):
                continue
            # An anchor written before it kept `doc` is taken at its word, as it was then.
            trusted = "doc" not in rec
            doc = rec.get("doc")
            doc = doc if isinstance(doc, dict) else {}
            # What the clips say now, before the anchor adds anything: each of the anchor's
            # values is taken only where the document still reads as it did when it was written.
            says = {key: getattr(obj, key) for key in {*_META_FIELDS, *_ANCHOR_SAID_BY["material"], *_ANCHOR_SAID_BY["physics"]}}

            def unchanged(was: Any) -> bool:
                return trusted or (
                    isinstance(was, dict) and all(_same_said(says.get(key), value) for key, value in was.items())
                )

            stash = rec.get("material")
            if isinstance(stash, dict) and unchanged(doc.get("material")):
                obj.roughness = None if stash.get("roughness") is None else float(stash["roughness"])
                obj.metallic = None if stash.get("metallic") is None else float(stash["metallic"])
                obj.emissive = float(stash.get("emissive", 0.0))
            stash = rec.get("physics")
            if isinstance(stash, dict) and unchanged(doc.get("physics")):
                obj.mass = float(stash.get("mass", obj.mass))
                obj.restitution = float(stash.get("restitution", obj.restitution))
                obj.friction = float(stash.get("friction", obj.friction))
            if "parent_id" in rec and (trusted or ("parent_id" in doc and obj.parent_id == doc["parent_id"])):
                obj.parent_id = rec["parent_id"]
            for key in ("mid_world", "bbox_min", "bbox_max"):
                if key in rec:
                    setattr(obj, key, tuple(float(v) for v in rec[key]))
            was_fields = doc.get("fields")
            for key, value in (rec.get("fields") or {}).items():
                if key in _META_FIELDS and (
                    trusted
                    or (isinstance(was_fields, dict) and key in was_fields and _same_said(says[key], was_fields[key]))
                ):
                    setattr(obj, key, value)
        # Then the base only the anchor holds, read against the rest as the anchor has it.
        for cid in ordered_cids:
            rec = meta_objs.get(cid)
            obj = self._objects[cid]
            said_easing = rec.get("easing") if isinstance(rec, dict) and cid in new_obj_ids else None
            if isinstance(said_easing, dict):
                was = rec.get("doc", {}).get("easing") if isinstance(rec.get("doc"), dict) else None
                now = {str(f): dict(e) for f, e in sorted(obj._pose_easing.items())}
                if "doc" not in rec or was == now:
                    obj._pose_easing = {int(f): dict(e) for f, e in said_easing.items() if isinstance(e, dict)}
            if cid not in new_obj_ids or cid not in poses_by_cid:
                continue
            # What its clip says is said in its parents' frame: it is placed in the world by its
            # parents as they are now, each settled before it from its anchor, as a save carries
            # it. (Above, a parent the anchor holds the base of was where its clip alone put it,
            # which the five decimals of its text leave a little off.)
            pid = composed.get(cid)
            parent_obj = self._objects.get(pid) if pid else None
            poses = self._said_in_world(obj, parent_obj, local_by_cid[cid]) if parent_obj is not None else poses_by_cid[cid]
            if isinstance(rec, dict) and "base_track" in rec:
                obj.base_track = _track_from_canon(rec["base_track"])
                between = {int(f) for f in rec.get("between") or []}
                said = said_by_cid.get(cid, {})
                straight = {int(f) for f in rec.get("straight") or []}
                self._settle_carried(obj, poses, between, straight, said, clips[cid]["props"])
            elif cid in placed_by_cid and poses != poses_by_cid[cid]:
                # Settled above against its parents as they were then: again, where they have
                # moved since.
                self._place_where_said(obj, poses, fps)
                self._settle_carried(obj, poses, *placed_by_cid[cid], said_by_cid[cid], clips[cid]["props"])
        in_doc = [cid for cid in clip_order if cid in self._objects]
        self._object_order = in_doc + [oid for oid in self._object_order if oid not in in_doc]
        if fresh:
            # The world's own order, where the document could not take it (clips that were
            # already there keep their place). Ids the anchor does not list follow, as they are.
            for key, ids in (("light_order", self._light_order), ("object_order", self._object_order)):
                rank = {str(cid): i for i, cid in enumerate(meta.get(key) or [])}
                ids.sort(key=lambda cid: rank.get(cid, len(rank)))
        auto_ids = [str(v) for v in (meta.get("auto_lights") or [])]
        if auto_ids and auto_ids == self._light_order:
            # Lights `to_project` added on its own are not the world's: they are left out again,
            # unless the document has changed them since.
            # By place, not by id: an automatic light takes another id where its own is not free.
            expect = self._auto_lights()
            if len(expect) == len(auto_ids) and all(
                _lights_close(self._lights[cid], a) for cid, a in zip(auto_ids, expect)
            ):
                self._lights.clear()
                self._light_order.clear()

    def _sync_layer_p_scene(
        self,
        phys: dict[str, Any],
        *,
        meta: dict[str, Any],
        meta_objs: dict[str, Any],
        base_dir: Path,
        fresh: bool,
        doc_aspect: float,
    ) -> None:
        """Load or reverse-sync camera, lights, and 3D objects from a Layer-P `PhysicsSystem`."""
        fps = self.fps
        annotations: list[dict[str, Any]] = list(phys.get("annotations") or ())
        ann_by_dom_port: dict[tuple[str, str], dict[str, Any]] = {}
        for a in annotations:
            dom = str(a.get("domain", ""))
            port = str(a.get("port", ""))
            if dom and port:
                ann_by_dom_port[(dom, port)] = a

        # 1. Camera (`SensorKind::Camera` without sensor-rig `width`/`height`/`mount`).
        sensors: list[dict[str, Any]] = list(phys.get("sensors") or ())
        cam_sensor = next(
            (s for s in sensors if s.get("kind") == "camera" and s.get("id") == "cam" and _is_scene_camera_sensor(s)),
            None,
        )
        if cam_sensor is None:
            cam_sensor = next(
                (s for s in sensors if s.get("kind") == "camera" and _is_scene_camera_sensor(s)),
                None,
            )
        if cam_sensor is not None:
            cam_id = str(cam_sensor["id"])
            toric = cam_sensor.get("toric")
            if isinstance(toric, dict):
                la = toric.get("look_at")
                self.camera.toric_target = str(la).strip() or None if la else None
                fr = toric.get("framing")
                self.camera.toric_framing = None if (not fr or str(fr) == "none") else str(fr)
                self.camera.toric_headroom = float(toric["headroom"]) if toric.get("headroom") is not None else None
                self.camera.toric_screen_x = float(toric["frame_x"]) if toric.get("frame_x") is not None else None
                av = toric.get("avoid")
                self.camera.toric_avoid = str(av).strip() if av else None
            else:
                self.camera.toric_target = None
                self.camera.toric_framing = None
                self.camera.toric_headroom = None
                self.camera.toric_screen_x = None
                self.camera.toric_avoid = None

            base_fov = float(cam_sensor.get("fov", GAUGE_RESTING_FOV_DEG))
            pose_ann = ann_by_dom_port.get((cam_id, "se3_pose")) or ann_by_dom_port.get((cam_id, "pose"))
            fov_ann = (
                ann_by_dom_port.get((cam_id, "fov"))
                or ann_by_dom_port.get((cam_id, "fov_y"))
                or ann_by_dom_port.get((cam_id, "fov_y_deg"))
            )
            fov_by_flicks: dict[int, float] = {}
            if isinstance(fov_ann, dict):
                fval = fov_ann.get("value")
                if isinstance(fval, dict) and fval.get("kind") == "curve":
                    for pt in fval.get("data") or ():
                        if isinstance(pt, (list, tuple)) and len(pt) == 2 and pt[1]:
                            fov_by_flicks[int(pt[0])] = float(pt[1][0])
                elif isinstance(fval, dict) and fval.get("kind") == "scalar":
                    base_fov = float(fval.get("data", base_fov))

            new_cam_keys: list[CameraKey] = []
            if (
                isinstance(pose_ann, dict)
                and isinstance(pose_ann.get("value"), dict)
                and pose_ann["value"].get("kind") == "se3_spline"
                and pose_ann["value"].get("data")
            ):
                interp = str(pose_ann.get("interpolation", "linear"))
                self.camera.geodesic = interp in ("se3_lie_spline", "pchip")
                for pt in pose_ann["value"]["data"]:
                    t_fl = int(pt[0])
                    pd = pt[1]
                    frame = _flicks_to_frame(t_fl, fps)
                    pose = _se3_from_pos_qwxyz(pd["pos"], pd["q_wxyz"])
                    kf_fov = fov_by_flicks.get(t_fl, base_fov)
                    new_cam_keys.append(CameraKey.from_se3(pose, doc_aspect, fov=kf_fov, t=frame / fps))
            else:
                self.camera.geodesic = True
                pose = _se3_from_pos_qwxyz(cam_sensor.get("pos", (0.0, 0.0, 0.0)), cam_sensor.get("q_wxyz", (1.0, 0.0, 0.0, 0.0)))
                new_cam_keys.append(CameraKey.from_se3(pose, doc_aspect, fov=base_fov, t=0.0))

            if new_cam_keys:
                self.camera._effective_keys = new_cam_keys
                if fresh:
                    if meta.get("camera_base_keys"):
                        self.camera._delta_applied = True
                    else:
                        self.camera._base_keys = [CameraKey(**k.__dict__) for k in new_cam_keys]
                        self.camera._delta_applied = False
                else:
                    base_k = self.camera._base_keys
                    same_as_base = len(base_k) == len(new_cam_keys) and all(
                        abs(a.t - b.t) < 1e-4
                        and abs(a.x - b.x) < 1e-5
                        and abs(a.y - b.y) < 1e-5
                        and abs(a.z - b.z) < 1e-5
                        and abs(a.pan - b.pan) < 1e-4
                        and abs(a.tilt - b.tilt) < 1e-4
                        and abs(a.roll - b.roll) < 1e-4
                        and abs(a.fov - b.fov) < 1e-4
                        for a, b in zip(base_k, new_cam_keys)
                    )
                    self.camera._delta_applied = not same_as_base

        # 2. Lights (`LightDecl`).
        phys_lights: list[dict[str, Any]] = list(phys.get("lights") or ())
        self._lights.clear()
        self._light_order.clear()
        for lt in phys_lights:
            lid = str(lt["id"])
            lkind = "environment" if lt.get("kind") in ("environment", "environment_ibl") else str(lt.get("kind", "point"))
            lpos = tuple(float(c) for c in (lt.get("pos") or (0.0, 0.0, 0.0)))
            lcolor = _rgb01_to_hex(lt.get("color_rgb") or (1.0, 1.0, 1.0))
            lint = float(lt.get("intensity", 1.0))
            if lt.get("shadow_strength") is not None:
                lshadow = float(lt["shadow_strength"])
            else:
                lshadow = 1.0 if bool(lt.get("shadow", True)) else 0.0
            lsize = float(lt["radius_m"]) if lt.get("radius_m") is not None else None
            limg = str(lt["environment_path"]) if lt.get("environment_path") is not None else None
            sh_raw = lt.get("sh_coeffs")
            lsh = tuple(float(v) for v in sh_raw) if isinstance(sh_raw, (list, tuple)) and len(sh_raw) == 27 else None
            self._light_order.append(lid)
            self._lights[lid] = WorldLight(
                id=lid,
                kind=lkind,
                pos=lpos,  # type: ignore[arg-type]
                color=lcolor,
                intensity=lint,
                shadow=lshadow,
                size=lsize,
                image=limg,
                sh_coeffs=lsh,
            )

        # 3. Objects (`VisualMesh` + `VisualText`, paired `body`/`cloth`, and `se3_pose` splines).
        domains: list[dict[str, Any]] = list(phys.get("domains") or ())
        paired_bodies = {str(d["id"]): d for d in domains if d.get("kind") == "body"}
        paired_cloths = {str(d["id"]): d for d in domains if d.get("kind") == "cloth"}
        scene_doms: list[dict[str, Any]] = [
            d for d in domains if d.get("kind") == "visual_text" or _is_scene_visual_mesh(d, self._objects)
        ]
        dom_by_id: dict[str, dict[str, Any]] = {}
        obj_cids: list[str] = []
        new_obj_ids: set[str] = set()
        for d in scene_doms:
            cid = str(d["id"])
            if not _SAFE_OBJ_ID_RE.match(cid) or ".." in cid:
                continue
            dom_by_id[cid] = d
            obj_cids.append(cid)
            if cid not in self._objects:
                if d["kind"] == "visual_text":
                    size = max(1e-4, float(d.get("size_m", 0.075)))
                    obj = WorldObject(
                        id=cid,
                        kind="title_3d",
                        tall_world=size,
                        title_text=str(d.get("text", cid)),
                        title_color=_rgb01_to_hex(d.get("color_rgb") or (1.0, 1.0, 1.0)),
                        title_size=size,
                    )
                else:
                    tall = max(1e-4, float(d.get("fit_height", 0.25)))
                    half = 0.5 * tall
                    obj = WorldObject(
                        id=cid,
                        kind="python_3d",
                        tall_world=tall,
                        bbox_min=(-half, -half, -half),
                        bbox_max=(half, half, half),
                        glb_path=_resolve_doc_file(d.get("asset_path"), base_dir),
                        material_mode="unlit_footage" if d.get("unlit") else "relightable_pbr",
                        roughness=None,
                        metallic=None,
                    )
                new_obj_ids.add(cid)
                retime = (meta_objs.get(cid) or {}).get("retime")
                if retime:
                    obj.time_scale, obj.time_offset = float(retime[0]), float(retime[1])
                self._register_obj(obj)
            obj = self._objects[cid]
            parent_val = d.get("parent")
            if parent_val is not None:
                p_str = str(parent_val).strip()
                obj.parent_id = None if (not p_str or p_str == "none") else p_str
            else:
                par = self._objects.get(obj.parent_id) if obj.parent_id else None
                par_dom = dom_by_id.get(par.id) if par is not None else None
                par_vis = bool(par_dom.get("enabled", True)) if par_dom is not None else (par.visible if par is not None else False)
                if par is not None and par_vis:
                    obj.parent_id = None
            obj.visible = bool(d.get("enabled", True))
            if d["kind"] == "visual_text":
                obj.title_text = str(d.get("text", obj.title_text))
                obj.title_color = _rgb01_to_hex(d.get("color_rgb") or (1.0, 1.0, 1.0))
                obj.title_size = _keep_exact(obj.title_size, max(1e-4, float(d.get("size_m", obj.title_size))))
                obj.opacity = _keep_exact(obj.opacity, float(d.get("opacity", 1.0)))
            else:
                scale_v = d.get("scale") or (1.0, 1.0, 1.0)
                obj.scale = _keep_exact(obj.scale, max(1e-4, float(scale_v[0])))
                if d.get("fit_height") is not None:
                    obj.tall_world = _keep_exact(obj.tall_world, max(1e-4, float(d["fit_height"])))
                obj.opacity = _keep_exact(obj.opacity, float(d.get("opacity", 1.0)))
                if d.get("unlit") is not None:
                    obj.material_mode = "unlit_footage" if bool(d["unlit"]) else "relightable_pbr"
                if d.get("roughness") is not None:
                    obj.roughness = _keep_exact(obj.roughness, max(0.045, min(1.0, float(d["roughness"]))))
                if d.get("metallic") is not None:
                    obj.metallic = _keep_exact(obj.metallic, max(0.0, min(1.0, float(d["metallic"]))))
                if d.get("emissive") is not None:
                    obj.emissive = _keep_exact(obj.emissive, max(0.0, float(d["emissive"])))
                obj.role = "shell" if d.get("is_environment_shell") else str(d.get("role") or "foreground")
                if d.get("handles") is not None:
                    obj._handles = _parse_layer_p_handles(str(d["handles"]), fps)
                else:
                    obj._handles = None
                if d.get("asset_path"):
                    resolved_fp = _resolve_doc_file(d["asset_path"], base_dir)
                    if resolved_fp is not None and (resolved_fp.is_file() or obj.glb_path is None):
                        obj.glb_path = resolved_fp
                if cid in paired_bodies:
                    bd = paired_bodies[cid]
                    obj.physics = "static" if bd.get("is_static") else "dynamic"
                    obj.mass = _keep_exact(obj.mass, max(0.01, float(bd.get("mass", obj.mass))))
                    obj.restitution = _keep_exact(obj.restitution, max(0.0, min(1.0, float(bd.get("restitution", obj.restitution)))))
                    obj.friction = _keep_exact(obj.friction, max(0.0, min(2.0, float(bd.get("friction", obj.friction)))))
                elif cid in paired_cloths:
                    cd = paired_cloths[cid]
                    obj.physics = "cloth"
                    obj.stretch = _keep_exact(obj.stretch, max(0.0, float(cd.get("stretch", obj.stretch))))
                    obj.bending = _keep_exact(obj.bending, max(0.0, float(cd.get("bend", obj.bending))))
                    pins = [int(i) for i in (cd.get("pins") or ())]
                    rows, cols = 4, 4
                    cg = cd.get("graph")
                    if isinstance(cg, dict):
                        for node in cg.get("nodes") or ():
                            if isinstance(node, dict) and node.get("op") == "seed_grid":
                                rows = int(node.get("rows", 4))
                                cols = int(node.get("cols", 4))
                                break
                    for cand in ("none", "top", "corners", "left", "right"):
                        if WorldObject._cloth_pin_indices(cand, rows, cols) == pins:
                            obj.cloth_pin = cand
                            break
                else:
                    obj.physics = "none"

        composed: dict[str, str | None] = {}
        for cid in obj_cids:
            if cid in self._objects:
                par = self._composed_parent(self._objects[cid])
                composed[cid] = par.id if par is not None else None

        ordered_cids: list[str] = []
        visited: set[str] = set()
        visiting: set[str] = set()
        cid_set = set(obj_cids)

        def _visit_lp(cid: str) -> None:
            if cid in visited or cid in visiting or cid not in self._objects:
                return
            visiting.add(cid)
            pid = composed.get(cid)
            if pid and pid in cid_set and pid not in visited:
                _visit_lp(pid)
            visiting.remove(cid)
            visited.add(cid)
            ordered_cids.append(cid)

        for cid in obj_cids:
            _visit_lp(cid)

        poses_by_cid: dict[str, list[tuple[int, SE3]]] = {}
        local_by_cid: dict[str, list[tuple[int, SE3]]] = {}
        placed_by_cid: dict[str, tuple[set[int], set[int]]] = {}
        for cid in ordered_cids:
            obj = self._objects[cid]
            d = dom_by_id[cid]
            pose_ann = ann_by_dom_port.get((cid, "se3_pose")) or ann_by_dom_port.get((cid, "pose"))
            local_keys: list[tuple[int, SE3]] = []
            if (
                isinstance(pose_ann, dict)
                and isinstance(pose_ann.get("value"), dict)
                and pose_ann["value"].get("kind") == "se3_spline"
                and pose_ann["value"].get("data")
            ):
                for pt in pose_ann["value"]["data"]:
                    fr = _flicks_to_frame(int(pt[0]), fps)
                    pd = pt[1]
                    local_keys.append((fr, _se3_from_pos_qwxyz(pd["pos"], pd["q_wxyz"])))
            else:
                local_keys.append((0, _se3_from_pos_qwxyz(d.get("pos", (0.0, 0.0, 0.0)), d.get("q_wxyz", (1.0, 0.0, 0.0, 0.0)))))

            pid = composed.get(cid)
            parent_obj = self._objects.get(pid) if pid else None
            carried: dict[str, dict[str, Any]] = {}
            world_poses: list[tuple[int, SE3]] = []
            for frame, local_pose in local_keys:
                if parent_obj is not None:
                    took_w = self._drawn_world(parent_obj, float(frame), carried)
                    world_poses.append((frame, took_w @ local_pose))
                else:
                    world_poses.append((frame, local_pose))
            poses_by_cid[cid] = world_poses
            local_by_cid[cid] = local_keys

            if cid in new_obj_ids:
                self._place_where_said(obj, world_poses, fps)
                p0 = world_poses[0][1].t
                obj.mid_world = p0
                if obj.kind == "title_3d":
                    obj.tall_world = obj.title_size
                    obj.bbox_min = (p0[0] - 0.25, p0[1] - obj.title_size * 0.6, p0[2] - 0.01)
                    obj.bbox_max = (p0[0] + 0.25, p0[1] + obj.title_size * 0.6, p0[2] + 0.01)
                else:
                    half = 0.5 * obj.tall_world
                    obj.bbox_min = (p0[0] - half, p0[1] - half, p0[2] - half)
                    obj.bbox_max = (p0[0] + half, p0[1] + half, p0[2] + half)
            anchored = cid in new_obj_ids and isinstance(meta_objs.get(cid), dict) and "base_track" in meta_objs[cid]
            if not anchored:
                between: set[int] = set()
                straight: set[int] = set()
                if not fresh:
                    rec_m = meta_objs.get(cid)
                    if isinstance(rec_m, dict) and ("between" in rec_m or "straight" in rec_m):
                        between = {int(f) for f in rec_m.get("between") or []}
                        straight = {int(f) for f in rec_m.get("straight") or []}
                    elif parent_obj is not None:
                        em = self._emit(obj)
                        between = {int(f) for f in em.get("between") or []}
                        straight = {int(f) for f in em.get("straight") or []}
                self._settle_carried_layer_p(obj, world_poses, between, straight, local_keys)
                placed_by_cid[cid] = (between, straight)

        if not fresh:
            auto_ids = [str(v) for v in (meta.get("auto_lights") or [])]
            if auto_ids and auto_ids == self._light_order:
                expect = self._auto_lights()
                if len(expect) == len(auto_ids) and all(
                    _lights_close(self._lights[cid], a) for cid, a in zip(auto_ids, expect)
                ):
                    self._lights.clear()
                    self._light_order.clear()
            return

        # Apply non-scene metadata diffs on top (stashes, disabled parents, bounds, fields, base_track).
        for cid, rec in meta_objs.items():
            obj = self._objects.get(cid)
            if obj is None or not isinstance(rec, dict):
                continue
            trusted = "doc" not in rec
            doc = rec.get("doc")
            doc = doc if isinstance(doc, dict) else {}
            says = {key: getattr(obj, key) for key in {*_META_FIELDS, *_ANCHOR_SAID_BY["material"], *_ANCHOR_SAID_BY["physics"]}}

            def unchanged(was: Any) -> bool:
                return trusted or (
                    isinstance(was, dict) and all(_same_said(says.get(key), value) for key, value in was.items())
                )

            stash = rec.get("material")
            if isinstance(stash, dict) and unchanged(doc.get("material")):
                obj.roughness = None if stash.get("roughness") is None else float(stash["roughness"])
                obj.metallic = None if stash.get("metallic") is None else float(stash["metallic"])
                obj.emissive = float(stash.get("emissive", 0.0))
            stash = rec.get("physics")
            if isinstance(stash, dict) and unchanged(doc.get("physics")):
                obj.mass = float(stash.get("mass", obj.mass))
                obj.restitution = float(stash.get("restitution", obj.restitution))
                obj.friction = float(stash.get("friction", obj.friction))
            if "parent_id" in rec and (trusted or ("parent_id" in doc and obj.parent_id == doc["parent_id"])):
                obj.parent_id = rec["parent_id"]
            for key in ("mid_world", "bbox_min", "bbox_max"):
                if key in rec:
                    setattr(obj, key, tuple(float(v) for v in rec[key]))
            was_fields = doc.get("fields")
            for key, value in (rec.get("fields") or {}).items():
                if key in _META_FIELDS and (
                    trusted
                    or (isinstance(was_fields, dict) and key in was_fields and _same_said(says[key], was_fields[key]))
                ):
                    setattr(obj, key, value)

        for cid in ordered_cids:
            rec = meta_objs.get(cid)
            obj = self._objects[cid]
            said_easing = rec.get("easing") if isinstance(rec, dict) and cid in new_obj_ids else None
            if isinstance(said_easing, dict):
                was = rec.get("doc", {}).get("easing") if isinstance(rec.get("doc"), dict) else None
                now = {str(f): dict(e) for f, e in sorted(obj._pose_easing.items())}
                if "doc" not in rec or was == now:
                    obj._pose_easing = {int(f): dict(e) for f, e in said_easing.items() if isinstance(e, dict)}
            if cid not in new_obj_ids or cid not in poses_by_cid:
                continue
            pid = composed.get(cid)
            parent_obj = self._objects.get(pid) if pid else None
            if parent_obj is not None:
                carried_now: dict[str, dict[str, Any]] = {}
                poses = [
                    (fr, self._drawn_world(parent_obj, float(fr), carried_now) @ lp)
                    for fr, lp in local_by_cid[cid]
                ]
            else:
                poses = poses_by_cid[cid]
            if isinstance(rec, dict) and "base_track" in rec:
                obj.base_track = _track_from_canon(rec["base_track"])
                between = {int(f) for f in rec.get("between") or []}
                straight = {int(f) for f in rec.get("straight") or []}
                self._settle_carried_layer_p(obj, poses, between, straight, local_by_cid[cid])
            elif cid in placed_by_cid and poses != poses_by_cid[cid]:
                self._place_where_said(obj, poses, fps)
                self._settle_carried_layer_p(obj, poses, *placed_by_cid[cid], local_by_cid[cid])

        in_doc = [cid for cid in obj_cids if cid in self._objects]
        self._object_order = in_doc + [oid for oid in self._object_order if oid not in in_doc]
        for key, ids in (("light_order", self._light_order), ("object_order", self._object_order)):
            rank = {str(cid): i for i, cid in enumerate(meta.get(key) or [])}
            ids.sort(key=lambda cid: rank.get(cid, len(rank)))
        auto_ids = [str(v) for v in (meta.get("auto_lights") or [])]
        if auto_ids and auto_ids == self._light_order:
            expect = self._auto_lights()
            if len(expect) == len(auto_ids) and all(
                _lights_close(self._lights[cid], a) for cid, a in zip(auto_ids, expect)
            ):
                self._lights.clear()
                self._light_order.clear()

    def _settle_carried_layer_p(
        self,
        obj: WorldObject,
        world_poses: Sequence[tuple[int, SE3]],
        between: set[int],
        straight: set[int],
        doc_local: Sequence[tuple[int, SE3]],
    ) -> None:
        """Settle `obj.delta_track` against Layer-P local SE(3) poses, preserving exact between keys."""
        said_7: dict[int, tuple[float, ...]] = {}
        for f, lp in doc_local:
            if f in between:
                p, q = _se3_to_pos_qwxyz(lp)
                said_7[f] = (*p, *q)
        obj._said_between = said_7
        obj._said_straight = set(straight)
        own = [(f, w) for f, w in world_poses if f not in between] or list(world_poses)
        obj.delta_track = self._settle_delta_layer_p(obj, self._deltas_to(obj, own), doc_local)
        if not between:
            return
        for _ in range(len(between)):
            written = {int(f): w for f, w in self._emit(obj)["world"]}
            moved = [
                (f, w)
                for f, w in world_poses
                if f in obj._said_between and not (f in written and _poses_close(written[f], w, 1e-4))
            ]
            if not moved:
                break
            moved_fs = {m for m, _ in moved}
            obj._said_between = {f: n for f, n in obj._said_between.items() if f not in moved_fs}
            own = sorted(own + moved)
            obj.delta_track = self._settle_delta_layer_p(obj, self._deltas_to(obj, own), doc_local)

    def _settle_delta_layer_p(
        self,
        obj: WorldObject,
        per_key: list[tuple[float, SE3]],
        doc_local: Sequence[tuple[int, SE3]],
    ) -> list[tuple[float, SE3]]:
        if not per_key:
            return [(0.0, SE3.identity())]
        first = per_key[0][1]
        candidates: list[SE3] = [SE3.identity()]
        if all(_poses_close(d, first, 1e-4) for _, d in per_key):
            mean_t = [sum(d.t[i] for _, d in per_key) / len(per_key) for i in range(3)]
            e = _canon_euler(first)
            for t_digits, e_digits in ((6, 4), (5, 4), (4, 3)):
                candidates.append(
                    SE3.from_gauge_euler_deg(
                        round(e[0], e_digits) + 0.0,
                        round(e[1], e_digits) + 0.0,
                        round(e[2], e_digits) + 0.0,
                        tuple(round(v, t_digits) + 0.0 for v in mean_t),  # type: ignore[arg-type]
                    )
                )
            candidates.append(first)
        for cand in candidates:
            obj.delta_track = [(0.0, cand)]
            if self._reemits_layer_p(obj, doc_local):
                return [(0.0, cand)]
        return per_key

    def _reemits_layer_p(self, obj: WorldObject, doc_local: Sequence[tuple[int, SE3]]) -> bool:
        rec = self._emit(obj)
        doc_frames = [int(f) for f, _ in doc_local]
        if rec["frames"] != doc_frames:
            return False
        for lp_out, (_f, lp_doc) in zip(rec["local_se3"], doc_local):
            if _se3_to_pos_qwxyz(lp_out) != _se3_to_pos_qwxyz(lp_doc):
                return False
        return True

    @staticmethod
    def _place_where_said(obj: WorldObject, world_poses: Sequence[tuple[int, SE3]], fps: float) -> None:
        """Make where the document puts `obj` (`(frame, pose)`) its base, with no edit."""
        obj.base_track = [((frame / fps) * obj.time_scale + obj.time_offset, w_pose) for frame, w_pose in world_poses]
        obj.delta_track = [(0.0, SE3.identity())]

    def _said_in_world(
        self, obj: WorldObject, parent: WorldObject | None, said: Sequence[tuple[int, SE3]]
    ) -> list[tuple[int, SE3]]:
        """Legacy clip parent-frame helper (read-only import path until Wave 4)."""
        carried: dict[str, dict[str, Any]] = {}
        out: list[tuple[int, SE3]] = []
        for frame, local_pose in said:
            roll = self._legacy_carry_roll(parent, float(frame), carried) if obj.kind == "title_3d" else 0.0
            took_w, across = self._legacy_carry_frame(obj, parent, None, float(frame), carried)
            out.append((frame, (took_w @ _local_of_said(local_pose, across, roll)) if took_w is not None else local_pose))
        return out

    def _settle_carried(
        self,
        obj: WorldObject,
        world_poses: Sequence[tuple[int, SE3]],
        between: set[int],
        straight: set[int],
        said: dict[int, tuple[float, ...]],
        oprops: dict[str, Any],
    ) -> None:
        """Settle `obj`'s edit from the poses its document gives (`(frame, pose)`), where the
        frames in `between` were keyed only because a parent carries it ([`_emit`]): those
        are not its own keys, and their numbers (`said`) are kept to be written again, as are
        its own keys written straight there (`straight`), unless the document has them
        elsewhere than the world would write them, which is an edit like any other."""
        obj._said_between = {f: said[f] for f in between if f in said}
        obj._said_straight = set(straight)
        own = [(f, w) for f, w in world_poses if f not in between] or list(world_poses)
        obj.delta_track = self._settle_delta(obj, self._deltas_to(obj, own), oprops)
        if not between:
            return
        # A frame the document has elsewhere is its own key; taking one changes the path the
        # others are worked out on, so until none moves.
        for _ in range(len(between)):
            written = {int(f): w for f, w in self._emit(obj)["world"]}
            moved = [
                (f, w)
                for f, w in world_poses
                if f in obj._said_between and not (f in written and _poses_close(written[f], w, 1e-4))
            ]
            if not moved:
                break
            obj._said_between = {f: n for f, n in obj._said_between.items() if f not in {m for m, _ in moved}}
            own = sorted(own + moved)
            obj.delta_track = self._settle_delta(obj, self._deltas_to(obj, own), oprops)

    def _deltas_to(self, obj: WorldObject, world_poses: Sequence[tuple[int, SE3]]) -> list[tuple[float, SE3]]:
        """The edit that takes `obj`'s base to each of `world_poses` (`(frame, pose)`), per key."""
        base = self._snapped_base(obj)
        return [
            (frame / self.fps, _delta_between(w_pose, WorldObject._eval_track(base, float(frame))))
            for frame, w_pose in world_poses
        ]

    def _settle_delta(
        self,
        obj: WorldObject,
        per_key: list[tuple[float, SE3]],
        oprops: dict[str, Any],
    ) -> list[tuple[float, SE3]]:
        """Pick `obj`'s edit track from the per-key deltas a document gives.

        No edit, or one constant edit, is preferred, but only when writing the object out again
        gives the document's own numbers; otherwise the per-key deltas, which always do, are
        kept. Either way the next save prints what was read.
        """
        if not per_key:
            return [(0.0, SE3.identity())]
        first = per_key[0][1]
        if not all(k in oprops for k in _POSE_KEYS):
            # A partial edit cannot be checked against the document: keep the simple reading.
            if len(per_key) > 1 and all((first.inverse() @ d).is_identity(tol=1e-5) for _, d in per_key[1:]):
                return [(0.0, first)]
            return per_key
        # No edit is tried first: a parented clip keyed on every frame of a stretch reads as
        # an edit on each of them, and is none if writing it out again gives the document.
        candidates: list[SE3] = [SE3.identity()]
        if all(_poses_close(d, first, 1e-4) for _, d in per_key):
            # Five decimals of text blur a constant edit by a few 1e-6 per key: try its round
            # numbers before the first key's own.
            mean_t = [sum(d.t[i] for _, d in per_key) / len(per_key) for i in range(3)]
            e = _canon_euler(first)
            for t_digits, e_digits in ((5, 4), (4, 3)):
                candidates.append(
                    SE3.from_gauge_euler_deg(
                        round(e[0], e_digits) + 0.0,
                        round(e[1], e_digits) + 0.0,
                        round(e[2], e_digits) + 0.0,
                        tuple(round(v, t_digits) + 0.0 for v in mean_t),  # type: ignore[arg-type]
                    )
                )
            candidates.append(first)
        for cand in candidates:
            obj.delta_track = [(0.0, cand)]
            if self._reemits(obj, oprops):
                return [(0.0, cand)]
        return per_key

    def _reemits(self, obj: WorldObject, oprops: dict[str, Any]) -> bool:
        """Whether `obj`'s clip would be written with exactly the six pose parameters `oprops` has."""
        rec = self._emit(obj)
        doc_frames = sorted({max(0, _frame_of(t, self.fps)) for t in _collect_kf_times(oprops, _POSE_KEYS)})
        if rec["frames"] != doc_frames:
            return False
        for frame, nums in zip(rec["frames"], rec["local"]):
            for key, num in zip(_POSE_KEYS, nums):
                if _fmt_num(num) != _fmt_num(_kf_at_frame(oprops[key], frame, self.fps, 0.0)):
                    return False
        return True

    @classmethod
    def from_project(
        cls,
        project_path: str | Path,
        *,
        world_dir: str | Path | None = None,
        sequence: str | None = None,
    ) -> World:
        """Load a `World` from a `project.gauge` and the `.glb` files it names. `world_dir` is
        the folder the world is saved into from then on, where that is not the document's."""
        p = Path(project_path).resolve()
        if p.is_dir():
            p = p / "project.gauge"
        if not p.is_file():
            raise FileNotFoundError(f"project file not found: {p}")
        out_dir = p.parent
        if world_dir is not None:
            out_dir = Path(world_dir).resolve()
            if out_dir.is_file():
                raise FileNotFoundError(f"`{out_dir}` is not a folder to save a world into" + _of_before(out_dir))
        return cls._load_project(p, sequence=sequence, out_dir=out_dir)


def _of_before(path: Path) -> str:
    """What to do with the `world.json` manifest a world was saved as before its document held
    it, for the error of a folder that has one or of the manifest itself. Nothing otherwise."""
    manifest = path / "world.json" if path.is_dir() else path
    if manifest.name != "world.json" or not manifest.is_file():
        return ""
    return (
        f". The `{manifest.name}` there is a world saved before its document held it, which is no "
        "longer read: load and save it once with the Gauge it was made with"
    )


# Parameters the world writes on its clips. Only these are reset when a clip stops setting them,
# and a document whose world clips set anything else is edited in place, never rewritten.
_WORLD_PROPS_BY_GEN: dict[str, frozenset[str]] = {
    "camera": frozenset(
        {"x", "y", "z", "pan", "tilt", "roll", "fov", "geodesic", "cubic", "look_at", "framing", "headroom", "frame_x", "avoid"}
    ),
    "light": frozenset({"kind", "color", "intensity", "x", "y", "z", "shadow", "size", "image", "sh_coeffs"}),
    "mesh": frozenset(
        {
            "file", "height", "x", "y", "z", "rotate_x", "rotate_y", "rotation", "scale", "opacity", "three_d",
            "unlit", "geodesic", "cubic", "roughness", "metallic", "emissive", "handles",
            "physics", "mass", "restitution", "friction",
            "stretch", "bending", "cloth_pin", "wind_x", "wind_z",
        }
    ),
    "title": frozenset(
        {"text", "three_d", "x", "y", "z", "rotate_x", "rotate_y", "rotation", "size", "scale", "color", "opacity"}
    ),
}
_WORLD_CLIP_PROPS: frozenset[str] = frozenset().union(*_WORLD_PROPS_BY_GEN.values())
_POSE_KEYS = ("x", "y", "z", "rotate_x", "rotate_y", "rotation")
# Object fields the anchor's per-object `fields` record may carry (those no clip parameter shows).
_META_FIELDS = (
    "kind", "tall_world", "scale", "opacity", "visible", "material_mode", "physics",
    "title_text", "title_color", "title_size", "wind_x", "wind_z",
)

# What in the document decides a stash the anchor keeps: the values themselves, and the switch
# that makes the document leave them out.
_ANCHOR_SAID_BY = {
    "material": ("material_mode", "roughness", "metallic", "emissive"),
    "physics": ("physics", "mass", "restitution", "friction"),
}


def _same_said(a: Any, b: Any) -> bool:
    """Whether the document says now (`a`) what it said when the anchor was written (`b`)."""
    numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (a, b))
    return _num_close(a, b) if numeric else a == b


def _num_close(a: Any, b: Any, tol: float = 5e-5) -> bool:
    """Equal at the precision the `.gauge` text carries (`None` only equals `None`)."""
    if a is None or b is None:
        return a is b
    return abs(float(a) - float(b)) <= tol


def _poses_close(a: SE3, b: SE3, tol: float) -> bool:
    return all(abs(x - y) <= tol for x, y in zip(a.t, b.t)) and all(
        abs(a.R[r][c] - b.R[r][c]) <= tol for r in range(3) for c in range(3)
    )


def _tracks_close(a: Sequence[tuple[float, SE3]], b: Sequence[tuple[float, SE3]]) -> bool:
    return len(a) == len(b) and all(
        abs(ta - tb) <= 1e-6 and _poses_close(pa, pb, 5e-5) for (ta, pa), (tb, pb) in zip(a, b)
    )


def _light_on_sheet(light: WorldLight) -> dict[str, Any]:
    """A light as the compact world sheet says it."""
    return {
        "id": light.id,
        "kind": light.kind,
        "pos": [round(v, 3) for v in light.pos],
        "color": light.color,
        "intensity": round(light.intensity, 3),
        "shadow": round(light.shadow, 2),
        **({"sh_order": 2} if light.kind == "sh" and light.sh_coeffs is not None else {}),
    }


def _lights_close(a: WorldLight, b: WorldLight) -> bool:
    return (
        a.kind == b.kind
        and a.color == b.color
        and a.image == b.image
        and _num_close(a.intensity, b.intensity)
        and _num_close(a.shadow, b.shadow)
        and _num_close(a.size, b.size)
        and all(_num_close(x, y) for x, y in zip(a.pos, b.pos))
        and (a.sh_coeffs is None) == (b.sh_coeffs is None)
        and all(_num_close(x, y, 2e-6) for x, y in zip(a.sh_coeffs or [], b.sh_coeffs or []))
    )


def _text_num(value: float) -> float:
    """`value` as the `.gauge` text carries it (five decimals)."""
    return float(_fmt_num(float(value)))


# The numbers of a clip on one path (`geodesic=true`), in the order the engine looks to them
# for how the pose eases on from a key.
_CAMERA_KEYS = ("x", "y", "z", "pan", "tilt", "roll", "fov")
_CAMERA_PATH_KEYS = ("pan", "tilt", "roll", "x", "y", "z")
_OBJECT_PATH_KEYS = ("rotate_x", "rotate_y", "rotation", "x", "y", "z")


class _Eased(dict):
    """A pose number's keys as `{seconds: value}`, with how each eases on to the next as the
    engine says it (`easing`, by the same seconds)."""

    easing: dict[float, str]


def _easing_at_frame(val: Any, frame: int, fps: float) -> str | None:
    """How a keyed pose number eases on from its key on `frame`, where that is not a straight
    line: the last such key's, as the engine has it where two fall on one frame."""
    eased = getattr(val, "easing", None)
    if not eased:
        return None

    def by_frame(eased: dict[Any, Any], fps: float) -> dict[int, Any]:
        out: dict[int, Any] = {}
        for kt, easing in sorted(eased.items()):
            out[max(0, _frame_of(kt, fps))] = easing
        return out

    said = _indexed("easing", eased, fps, by_frame).get(frame)
    return None if said in (None, "linear") else said


def _eased(easing: Any, t: float) -> float:
    """How far a number has gone from its key toward the next, `t` of the way across in time,
    as the engine eases it (`gauge_model::Interp::curve`): straight on, held, one of the named
    easings, or a curve's four numbers `"x1,y1,x2,y2"`, which the engine keeps to 1/10000."""
    if easing is None or easing == "linear":
        return t
    if easing == "hold":
        return 0.0
    if easing == "ease-in":
        return t * t
    if easing == "ease-out":
        return 1.0 - (1.0 - t) * (1.0 - t)
    if easing == "ease":
        return t * t * (3.0 - 2.0 * t)
    try:
        x1, y1, x2, y2 = (math.copysign(math.floor(abs(float(v)) * 10_000.0 + 0.5), float(v)) / 10_000.0 for v in str(easing).split(","))
    except (ValueError, OverflowError):
        # Not a curve's four finite numbers: straight on.
        return t

    def cubic(a: float, b: float, s: float) -> float:
        r = 1.0 - s
        return 3.0 * r * r * s * a + 3.0 * r * s * s * b + s * s * s

    # Where along the curve it is `t` across: it only goes forward, so halving finds it.
    low, high = 0.0, 1.0
    for _ in range(40):
        middle = (low + high) / 2.0
        if cubic(x1, x2, middle) < t:
            low = middle
        else:
            high = middle
    return cubic(y1, y2, (low + high) / 2.0)


def _geodesic(a: SE3, b: SE3, alpha: float) -> SE3:
    """`a · exp(alpha · log(a⁻¹ b))`, with `alpha` as it is: a curve that overshoots goes past
    `b` (`gauge_geom::lie::Se3::interpolate`)."""
    omega, v = a.inverse().compose(b).log()
    return a.compose(SE3.exp(tuple(w * alpha for w in omega), tuple(x * alpha for x in v)))


def _on_one_path(
    keys: Sequence[tuple[float, SE3]], eased: Sequence[dict[str, Any]], frame: float, times: Sequence[float] | None = None
) -> SE3:
    """Where a mesh clip keyed at `keys` (`(frame, pose)`, each key easing on as `eased` of it
    says) has it at `frame`: held before its first key and from its last, between them on the
    geodesic, or with three keys or more on the cubic path through them all, eased as the key
    it leaves says (`geodesic_mesh_plane`). `times` are the keys' frames, where known."""
    if len(keys) == 1 or frame <= keys[0][0]:
        return keys[0][1]
    if frame >= keys[-1][0]:
        return keys[-1][1]
    times = times if times is not None else [f for f, _ in keys]
    i = bisect.bisect_right(times, frame) - 1
    (f0, p0), (f1, p1) = keys[i], keys[i + 1]
    easing = next((eased[i][n] for n in _OBJECT_PATH_KEYS if n in eased[i]), None)
    alpha = _eased(easing, (frame - f0) / (f1 - f0))
    if len(keys) >= 3:
        return _se3_cubic(keys, frame if easing in (None, "linear") else f0 + alpha * (f1 - f0), times)
    return _geodesic(p0, p1, alpha)


def _each_number(
    frames: Sequence[float], nums: Sequence[Sequence[float]], eased: Sequence[dict[str, Any]], frame: float
) -> list[float]:
    """The six numbers a clip keyed at `frames` with `nums` says at `frame`, each eased on its
    own as its key says (a title's)."""
    if len(frames) == 1 or frame <= frames[0]:
        return list(nums[0])
    if frame >= frames[-1]:
        return list(nums[-1])
    i = bisect.bisect_right(frames, frame) - 1
    across = (frame - frames[i]) / (frames[i + 1] - frames[i])
    return [a + (b - a) * _eased(eased[i].get(key), across) for key, a, b in zip(_POSE_KEYS, nums[i], nums[i + 1])]


def _se3_cubic(keys: Sequence[tuple[float, SE3]], t: float, times: Sequence[float] | None = None) -> SE3:
    """The cumulative cubic Hermite path on SE(3) through `keys` (time, pose) at `t`, its
    tangents the time-weighted average of the chords on either side (each end's its chord's):
    `gauge_geom::lie::Se3::eval_cubic_spline`, which a moving mesh with three keys or more is
    drawn on."""
    first_t, first = keys[0]
    last_t, last = keys[-1]
    if len(keys) == 1 or not math.isfinite(t) or t <= first_t:
        return first
    if t >= last_t:
        return last
    if len(keys) == 2:
        span = last_t - first_t
        return first if span <= 1e-12 else _geodesic(first, last, (t - first_t) / span)
    after = bisect.bisect_right(times if times is not None else [kt for kt, _ in keys], t)
    seg = min(max(after - 1, 0), len(keys) - 2)
    (t0, p0), (t1, p1) = keys[seg], keys[seg + 1]
    dt = t1 - t0
    if dt <= 1e-12:
        return p0

    def chord(a: int, b: int) -> tuple[float, tuple[Vec3, Vec3]] | None:
        span = keys[b][0] - keys[a][0]
        if span <= 1e-12:
            return None
        omega, v = keys[a][1].inverse().compose(keys[b][1]).log()
        return span, (tuple(w / span for w in omega), tuple(x / span for x in v))

    def tangent(k: int) -> tuple[Vec3, Vec3]:
        zero = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        if k == 0 or k == len(keys) - 1:
            found = chord(0, 1) if k == 0 else chord(k - 1, k)
            return found[1] if found is not None else zero
        left, right = chord(k - 1, k), chord(k, k + 1)
        if left is not None and right is not None:
            (dl, xl), (dr, xr) = left, right
            inv = 1.0 / (dl + dr)
            return tuple(  # type: ignore[return-value]
                tuple(a * dr * inv + b * dl * inv for a, b in zip(xl[part], xr[part])) for part in range(2)
            )
        found = left or right
        return found[1] if found is not None else zero

    def scaled(twist: tuple[Vec3, Vec3], k: float) -> tuple[Vec3, Vec3]:
        return (tuple(w * k for w in twist[0]), tuple(x * k for x in twist[1]))  # type: ignore[return-value]

    w1 = scaled(tangent(seg), dt / 3.0)
    w3 = scaled(tangent(seg + 1), dt / 3.0)
    rel = p0.inverse().compose(p1)
    w2 = SE3.exp(*scaled(w1, -1.0)).compose(rel).compose(SE3.exp(*scaled(w3, -1.0))).log()
    u = (t - t0) / dt
    b1 = 1.0 - (1.0 - u) ** 3
    b2 = 3.0 * u * u - 2.0 * u ** 3
    b3 = u ** 3
    return p0.compose(SE3.exp(*scaled(w1, b1))).compose(SE3.exp(*scaled(w2, b2))).compose(SE3.exp(*scaled(w3, b3)))


# A keyed parameter's keys by frame, and its easings by frame, as last worked out: a document
# keyed on every frame asks for each of them in turn. `id(value) -> (value, fps, index)`.
_KEY_INDEX: dict[tuple[str, int], tuple[Any, float, Any]] = {}


def _indexed(kind: str, val: Any, fps: float, build: Any) -> Any:
    """`build(val, fps)`, kept while `val` is the same object at the same frame rate."""
    known = _KEY_INDEX.get((kind, id(val)))
    if known is not None and known[0] is val and known[1] == fps:
        return known[2]
    if len(_KEY_INDEX) >= 512:
        _KEY_INDEX.clear()
    index = build(val, fps)
    _KEY_INDEX[(kind, id(val))] = (val, fps, index)
    return index


def _keys_by_frame(val: dict[Any, Any], fps: float) -> tuple[list[int], list[Any]]:
    keys = sorted((float(kt), kv) for kt, kv in val.items())
    return [max(0, _frame_of(kt, fps)) for kt, _ in keys], [kv for _, kv in keys]


def _kf_at_frame(val: Any, frame: int, fps: float, default: float) -> float:
    """A parameter's number on `frame`: its key there. The engine keys every pose number of a
    clip on each frame one of them has a key, so there is one; a number keyed by other means
    stays, between two keys, as the earlier one left it."""
    if isinstance(val, dict) and val:
        ats, values = _indexed("keys", val, fps, _keys_by_frame)
        # Keys before the clip all count as its first frame: the last of them is the one on it.
        at = bisect.bisect_right(ats, frame) - 1
        return _eval_kf_float(values[max(at, 0)], 0.0, default)
    return _eval_kf_float(val, 0.0, default)


def _delta_between(target: SE3, base: SE3) -> SE3:
    """The object-centered edit that takes `base` to `target`:
    `R_delta = target.R @ base.R^T`, `t_delta = target.t - base.t`."""
    R_d = _mat3_mul(target.R, _mat3_t(base.R))
    return SE3(
        R=((R_d[0][0], R_d[0][1], R_d[0][2]), (R_d[1][0], R_d[1][1], R_d[1][2]), (R_d[2][0], R_d[2][1], R_d[2][2])),
        t=(target.t[0] - base.t[0], target.t[1] - base.t[1], target.t[2] - base.t[2]),
    )


def _is_true(value: Any) -> bool:
    return value is True or str(value).lower() == "true"


def _is_world_clip(entry: dict[str, Any]) -> bool:
    """A camera, a light, a mesh, or a title in depth: what a world is made of."""
    gen = entry.get("gen")
    return gen in ("camera", "light", "mesh") or (gen == "title" and _is_true(entry["props"].get("three_d")))


def _keep_scaled(current: float, said: float, by: float) -> float:
    """`current`, a size the document says `by` times smaller, when it says `current` at its
    precision; else what it says, `by` times larger ([`_keep_exact`])."""
    if _fmt_num(float(current) / by) == _fmt_num(float(said)):
        return float(current)
    return float(said) * by


def _keep_exact(current: float | None, incoming: float) -> float:
    """`current` when the document's number is `current` at the document's precision; else the
    document's number. Reading a value back therefore never wears its digits down."""
    if current is not None and _fmt_num(float(current)) == _fmt_num(float(incoming)):
        return float(current)
    return float(incoming)


def _resolve_doc_file(raw_file: Any, base_dir: Path) -> Path | None:
    """The file a clip's `file=` names: absolute, or relative to the document's directory."""
    if not isinstance(raw_file, str) or not raw_file.strip():
        return None
    fp = Path(raw_file)
    return fp if fp.is_absolute() else (base_dir / fp).resolve()


_FOOTAGE_OBJECT_SCHEMA = "gauge.world.object.v1"
"""What an object a Gauge of before `cli` contract 2 made from footage named its `.glb` by. Such
a file is refused, not read: what it held (the track it was solved on, its cage) is no part of an
authored world, and reading it as one would change what the world means without a word."""


def _glb_schema(file: Path) -> str | None:
    """`asset.extras.gauge.schema` of a `.glb`, read from its header and JSON chunk alone (its
    geometry is not read), or None where it says none or is no `.glb`."""
    try:
        with open(file, "rb") as handle:
            head = handle.read(20)
            if len(head) < 20 or head[:4] != b"glTF":
                return None
            length, kind = struct.unpack_from("<II", head, 12)
            if kind != 0x4E4F534A:
                return None
            gltf = json.loads(handle.read(length))
    except (OSError, ValueError):
        return None
    gauge = ((gltf.get("asset") or {}).get("extras") or {}).get("gauge") if isinstance(gltf, dict) else None
    schema = gauge.get("schema") if isinstance(gauge, dict) else None
    return schema if isinstance(schema, str) else None


def _refuse_footage_objects(clips: dict[str, dict[str, Any]], base_dir: Path) -> None:
    """Refuse a world holding an object an earlier Gauge made from footage."""
    for cid, clip in clips.items():
        if _is_anchor_id(cid):
            continue
        file = _resolve_doc_file(clip.get("props", {}).get("file"), base_dir)
        if file is not None and file.suffix.lower() == ".glb" and file.is_file() and _glb_schema(file) == _FOOTAGE_OBJECT_SCHEMA:
            raise ValueError(
                f"`{cid}` is an object an earlier Gauge made from footage (`{file.name}`, "
                f"`{_FOOTAGE_OBJECT_SCHEMA}`). Gauge now authors worlds and no longer reads those: "
                "author it again with `add_scene3d`, or open this world with the Gauge that saved it"
            )


def _warn_of_anchor(anchor: dict[str, Any] | None, base_dir: Path) -> None:
    """Warn where the anchor of a world of before, which the engine reads in its view
    (`legacyAnchor`), could not be read: what only it held loads as defaults."""
    if not anchor or anchor.get("read") == "lifted":
        return
    file = _resolve_doc_file(anchor.get("file"), base_dir)
    if anchor.get("read") == "missing":
        warnings.warn(
            f"the world anchor `{file}` named by the `{anchor.get('clip')}` clip is missing; what only it "
            "held (camera base keys, retimes, ...) loads as defaults",
            RuntimeWarning,
            stacklevel=4,
        )
    else:
        warnings.warn(
            f"the world anchor `{file}` cannot be read ({anchor.get('why')}); loading without it",
            RuntimeWarning,
            stacklevel=4,
        )


# The heads of a sequence's world block's lines.
_WORLD_BLOCK_HEADS = (
    "world",
    "camera",
    "light",
    "object",
    "key",
    "has",
    "said",
    "physics",
    "body",
    "fracture",
    "cloth",
    "tet_fem",
    "mpm",
    "fluid",
    "articulation",
    "rod",
    "cavity",
    "chip",
    "acoustic_body",
    "circuit",
    "visual_mesh",
    "visual_text",
    "media_source",
    "port",
    "sensor",
    "emitter",
    "annotate",
    "output",
    "cut",
    "optical_op",
    "audio_op",
    "overlay",
)


def _hex_to_rgb01(color: str) -> list[float]:
    """Convert `#rrggbb` (or `#rgb`) to normalized `[r, g, b]` in `[0, 1]`."""
    s = str(color or "#ffffff").strip()
    if s.startswith("#"):
        s = s[1:]
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) >= 6:
        try:
            r = int(s[0:2], 16) / 255.0
            g = int(s[2:4], 16) / 255.0
            b = int(s[4:6], 16) / 255.0
            return [round(r, 6) + 0.0, round(g, 6) + 0.0, round(b, 6) + 0.0]
        except ValueError:
            pass
    return [1.0, 1.0, 1.0]


def _rgb01_to_hex(rgb: Sequence[float]) -> str:
    """Convert normalized `[r, g, b]` in `[0, 1]` to `#rrggbb` matching `world_sheet.rs::hex_color`."""
    ch = [max(0, min(255, int(round(float(c) * 255.0)))) for c in list(rgb)[:3]]
    while len(ch) < 3:
        ch.append(255)
    return f"#{ch[0]:02x}{ch[1]:02x}{ch[2]:02x}"


def _se3_to_pos_qwxyz(pose: SE3) -> tuple[list[float], list[float]]:
    """Canonical idempotent `(pos, q_wxyz)` projection on `SE(3)` with unit norm `|q| = 1`."""
    pos = [round(float(c), 6) + 0.0 for c in pose.t]
    qx, qy, qz, qw = pose.to_quat_xyzw()
    q = [float(qw), float(qx), float(qy), float(qz)]
    cos_rx = math.hypot(pose.R[1][0], pose.R[1][1])
    if cos_rx <= 2e-7:
        # Exact gimbal-pole submanifold `tilt = ±90°` (`q_w = s*q_x, q_y = -s*q_z, a^2 + b^2 = 1/2`)
        # so `to_gauge_euler_deg()` recovers exact `±90.0°` and `from_se3 -> to_se3` is bit-identical.
        s = 1.0 if pose.R[1][2] < 0.0 else -1.0
        a = 0.5 * (q[0] + s * q[1])
        b = 0.5 * (q[2] - s * q[3])
        if abs(a) >= abs(b):
            if a < 0.0:
                a, b = -a, -b
            bm = round(b, 8) + 0.0
            if abs(bm) < 1e-12:
                bm = 0.0
            while True:
                am = math.sqrt(max(0.0, 0.5 - bm * bm))
                if abs(bm) >= am - 5e-9:
                    bm = round(bm + (-1e-8 if bm > 0.0 else 1e-8), 8) + 0.0
                else:
                    break
            return pos, [am, s * am, bm, -s * bm]
        if b < 0.0:
            a, b = -a, -b
        am = round(a, 8) + 0.0
        if abs(am) < 1e-12:
            am = 0.0
        while True:
            bm = math.sqrt(max(0.0, 0.5 - am * am))
            if abs(am) >= bm - 5e-9:
                am = round(am + (-1e-8 if am > 0.0 else 1e-8), 8) + 0.0
            else:
                break
        return pos, [am, s * am, bm, -s * bm]
    best_i = max(range(4), key=lambda i: (abs(q[i]), -i))
    if q[best_i] < 0.0:
        q = [-v for v in q]
    out_q = [0.0, 0.0, 0.0, 0.0]
    for i in range(4):
        if i != best_i:
            v = round(q[i], 8) + 0.0
            out_q[i] = 0.0 if abs(v) < 1e-12 else v
    # Guarantee a strict >= 5e-9 gap between the dominant component and every rounded minor
    # component so `SE3 -> q -> R -> Euler -> R -> q` never flips `best_i` or hemisphere sign.
    while True:
        sq_other = sum(out_q[i] * out_q[i] for i in range(4) if i != best_i)
        dom = math.sqrt(max(0.0, 1.0 - sq_other))
        nudged = False
        for i in range(4):
            if i != best_i and abs(out_q[i]) >= dom - 5e-9:
                step = -1e-8 if out_q[i] > 0.0 else 1e-8
                out_q[i] = round(out_q[i] + step, 8) + 0.0
                nudged = True
        if not nudged:
            break
    if abs(dom - 1.0) < 1e-12:
        dom = 1.0
    elif abs(dom) < 1e-12:
        dom = 0.0
    out_q[best_i] = dom
    return pos, out_q


def _se3_from_pos_qwxyz(pos: Sequence[float], q_wxyz: Sequence[float]) -> SE3:
    """Reconstruct an `SE3` from Layer-P `pos=[x,y,z]` and `q_wxyz=[w,x,y,z]`."""
    qw, qx, qy, qz = (float(c) for c in q_wxyz)
    return SE3.from_quat_xyzw((qx, qy, qz, qw), (float(pos[0]), float(pos[1]), float(pos[2])))


def _frame_to_flicks(frame: int, fps: float) -> int:
    """Convert an integer frame index at `fps` into exact integer Flicks (`705_600_000 / s`)."""
    rf = round(fps)
    if abs(fps - rf) < 1e-9 and rf >= 1 and 705_600_000 % int(rf) == 0:
        return int(frame) * (705_600_000 // int(rf))
    return int(round(int(frame) * 705_600_000.0 / float(fps)))


def _flicks_to_frame(flicks: int, fps: float) -> int:
    """Inverse of [`_frame_to_flicks`] on integer frames."""
    return int(round(int(flicks) * float(fps) / 705_600_000.0))


def _format_layer_p_handles(handles: Any, fps: float) -> str:
    return str(handles)


def _parse_layer_p_handles(text: str, fps: float) -> str | _KeyedText:
    s = str(text)
    if s.startswith("{") and s.endswith("}"):
        return _KeyedText(s)
    return s


def _is_default_world_camera(cam: WorldCamera, fps: float) -> bool:
    keys = cam.keys
    if len(keys) != 1 or max(0, _frame_of(keys[0].t, fps)) != 0:
        return False
    if cam.delta_applied or cam.toric_target or cam.toric_framing or cam.toric_headroom is not None or cam.toric_screen_x is not None or cam.toric_avoid:
        return False
    k0 = keys[0]
    return (
        abs(k0.x) < 1e-9
        and abs(k0.y) < 1e-9
        and abs(k0.z) < 1e-9
        and abs(k0.pan) < 1e-9
        and abs(k0.tilt) < 1e-9
        and abs(k0.roll) < 1e-9
        and abs(k0.fov - GAUGE_RESTING_FOV_DEG) < 1e-9
    )


def _is_implicit_default_cut(output: dict[str, Any] | None) -> bool:
    """True when `output` holds only the single SDK-synthesized default cut `c0`."""
    if not isinstance(output, dict):
        return False
    if output.get("optical_ops") or output.get("audio_ops") or output.get("overlays") or output.get("annotations"):
        return False
    cuts = output.get("cuts") or ()
    if len(cuts) != 1:
        return False
    c = cuts[0]
    if str(c.get("id")) != "c0":
        return False
    if int(c.get("out_start_flicks", 0)) != 0 or int(c.get("world_start_flicks", 0)) != 0 or int(c.get("layer", 0)) != 0:
        return False
    if abs(float(c.get("time_scale", 1.0)) - 1.0) > 1e-9 or abs(float(c.get("opacity", 1.0)) - 1.0) > 1e-9:
        return False
    if any(
        c.get(k) is not None
        for k in ("audio_observer_id", "transition", "transition_code", "transition_aux", "audio_crossfade", "blend")
    ):
        return False
    if int(c.get("audio_offset_flicks", 0)) != 0 or int(c.get("transition_flicks", 0)) != 0:
        return False
    rn = c.get("rect_norm")
    if rn is not None and [float(x) for x in rn] != [0.0, 0.0, 1.0, 1.0]:
        return False
    return True


def _is_scene_camera_sensor(s: dict[str, Any]) -> bool:
    """True when a Layer-P `SensorDecl` is a scene `WorldCamera` (not a sensor-rig camera with `size=`/`mount=`)."""
    return (
        s.get("kind") == "camera"
        and s.get("width") is None
        and s.get("height") is None
        and s.get("mount") is None
    )


def _is_scene_visual_mesh(d: dict[str, Any], known_objects: dict[str, Any] | None = None) -> bool:
    """True when a Layer-P `VisualMesh` domain belongs to `World.objects` (authored asset/fitted mesh)."""
    if d.get("kind") != "visual_mesh":
        return False
    if known_objects and str(d.get("id", "")) in known_objects:
        return True
    return d.get("asset_path") is not None or d.get("fit_height") is not None


def _physics_has_scene_entities(phys: dict[str, Any]) -> bool:
    if any(_is_scene_camera_sensor(s) for s in (phys.get("sensors") or ())):
        return True
    if phys.get("lights"):
        return True
    for d in phys.get("domains") or ():
        if d.get("kind") == "visual_text" or _is_scene_visual_mesh(d):
            return True
    return False


def _strip_scene_from_physics(phys: dict[str, Any]) -> dict[str, Any] | None:
    """Return only explicitly authored physics domains/sensors/annotations, or `None` if all default/empty."""
    domains = [
        d for d in (phys.get("domains") or ())
        if d.get("kind") != "visual_text" and not _is_scene_visual_mesh(d)
    ]
    sensors = [s for s in (phys.get("sensors") or ()) if not _is_scene_camera_sensor(s)]
    ports = list(phys.get("ports") or ())
    emitters = list(phys.get("emitters") or ())
    media_sources = list(phys.get("media_sources") or ())
    annotations = [
        a for a in (phys.get("annotations") or ())
        if not (isinstance(a.get("tags"), dict) and a["tags"].get("_gpy") in ("world_camera", "world_object"))
    ]
    gravity = [float(c) for c in (phys.get("gravity") or (0.0, -9.81, 0.0))]
    ground_y = phys.get("ground_y")
    substeps = max(1, int(phys.get("substeps", 4)))
    if (
        not domains
        and not sensors
        and not ports
        and not emitters
        and not media_sources
        and not annotations
        and gravity == [0.0, -9.81, 0.0]
        and ground_y == 0.0
        and substeps == 4
    ):
        return None
    out: dict[str, Any] = {
        "gravity": gravity,
        "ground_y": ground_y,
        "substeps": substeps,
        "domains": domains,
        "ports": ports,
        "sensors": sensors,
        "emitters": emitters,
        "annotations": annotations,
    }
    if media_sources:
        out["media_sources"] = media_sources
    return out


def _refuse_footage_visual_meshes(domains: Sequence[dict[str, Any]], base_dir: Path) -> None:
    """Refuse a Layer-P `visual_mesh` holding an object an earlier Gauge made from footage."""
    for d in domains:
        if d.get("kind") != "visual_mesh":
            continue
        cid = str(d.get("id", ""))
        file = _resolve_doc_file(d.get("asset_path"), base_dir)
        if file is not None and file.suffix.lower() == ".glb" and file.is_file() and _glb_schema(file) == _FOOTAGE_OBJECT_SCHEMA:
            raise ValueError(
                f"`{cid}` is an object an earlier Gauge made from footage (`{file.name}`, "
                f"`{_FOOTAGE_OBJECT_SCHEMA}`). Gauge now authors worlds and no longer reads those: "
                "author it again with `add_scene3d`, or open this world with the Gauge that saved it"
            )

# What an anchor kept of an object, by its stash: the numbers of a material and of physics.
_STASHED = {"material": ("roughness", "metallic", "emissive"), "physics": ("mass", "restitution", "friction")}


def _first_wins(*groups: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for group in groups:
        for key, value in (group or {}).items():
            out.setdefault(key, value)
    return out


def _easing_text(easing: dict[str, dict[str, Any]]) -> str:
    """An object's easing by frame (`{"12": {"x": "ease-in"}}`) as one word of a world's `has`
    or `said` line: `12:x=ease-in;y=hold|30:...`, `-` for none."""
    return "|".join(
        f"{frame}:" + ";".join(f"{k}={v}" for k, v in sorted(e.items())) for frame, e in sorted(easing.items(), key=lambda fe: int(fe[0]))
    ) or "-"


def _easing_of_text(text: Any) -> dict[str, dict[str, str]] | None:
    """[`_easing_text`] read back; None where a frame in it is not a whole number or an
    easing is neither one the engine names nor a curve's four finite numbers."""
    out: dict[str, dict[str, str]] = {}
    for part in str(text).split("|"):
        if ":" not in part:
            continue
        frame, said = part.split(":", 1)
        at = _whole_frame(frame)
        eased = dict(kv.split("=", 1) for kv in said.split(";") if "=" in kv)
        if at is None or not all(_is_easing(e) for e in eased.values()):
            return None
        out[str(at)] = eased
    return out


# A number as the engine reads one (Rust's `f64` from text, which takes no spaces and no `_`).
_ENGINE_NUMBER = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def _is_easing(text: str) -> bool:
    """Whether the engine reads `text` as an easing (`gauge_model::Interp::parse`): one it names,
    or a curve's four finite numbers `x1,y1,x2,y2` with `x1` and `x2` in [0, 1] and `y1` and
    `y2` in [-5, 5] (`Bezier::new`)."""
    if text in ("linear", "hold", "ease-in", "ease-out", "ease"):
        return True
    parts = text.split(",")
    if len(parts) != 4 or not all(_ENGINE_NUMBER.fullmatch(part) for part in parts):
        return False
    x1, y1, x2, y2 = (float(part) for part in parts)
    return 0.0 <= x1 <= 1.0 and 0.0 <= x2 <= 1.0 and -5.0 <= y1 <= 5.0 and -5.0 <= y2 <= 5.0


def _frames_of_text(text: Any) -> list[int] | None:
    """A world block's list of frames (`1,2,3`, as `between` and `straight` say them) read
    back; None where one of them is not a whole number."""
    frames = [_whole_frame(part) for part in str(text).split(",") if part.strip()]
    return None if any(f is None for f in frames) else frames  # type: ignore[return-value]


def _whole_frame(text: str) -> int | None:
    """A frame said as a whole number (`12`, or `12.0` as the engine gives a number it read
    unquoted); None for anything else."""
    try:
        return int(text)
    except ValueError:
        pass
    try:
        number = float(text)
    except ValueError:
        return None
    return int(number) if number.is_integer() else None


def _warn_unread(oid: Any, word: str, value: Any) -> None:
    """Warn that a value of an object's line in a world block cannot be read: it is left out,
    as if the block did not say it."""
    warnings.warn(
        f"`{word}={value}` of object `{oid}` in the world block cannot be read; loading as if it were not there",
        RuntimeWarning,
        stacklevel=5,
    )


def _world_of_meta(meta: dict[str, Any]) -> dict[str, Any] | None:
    """What [`World._anchor_meta`] found the world must hold, as a sequence's `world` (the
    form `gauge check --view` gives it in and [`world_lines`] writes): None where it holds
    nothing. An object's stashes and fields are one list of what it `has`, and what the
    document said of them one list of what it `said`, as the engine reads a world of before."""
    if not meta:
        return None
    world: dict[str, Any] = {}
    if meta.get("frame") is not None:
        world["frame"] = _normalize_frame(str(meta["frame"]))
    if meta.get("clock_strata") is not None:
        world["clock_strata"] = dict(meta["clock_strata"])
    if meta.get("physics") is not None:
        world["physics"] = dict(meta["physics"])
    if meta.get("output") is not None:
        world["output"] = dict(meta["output"])
    if "fps" in meta:
        world["fps"] = float(meta["fps"])
    if "duration_s" in meta:
        world["seconds"] = float(meta["duration_s"])
    if meta.get("camera_base_keys"):
        world["base_camera"] = [
            {name: float(key[name]) for name in ("t", *_CAMERA_KEYS)} for key in meta["camera_base_keys"]
        ]
    if meta.get("auto_lights"):
        said = meta.get("auto_lights_said") or []
        world["auto_lights"] = [
            {"id": lid, **({"said": {k: v for k, v in said[i].items() if k != "id"}} if i < len(said) else {})}
            for i, lid in enumerate(meta["auto_lights"])
        ]
    for key in ("light_order", "object_order"):
        if meta.get(key):
            world[key] = list(meta[key])
    objects = []
    for oid, rec in (meta.get("objects") or {}).items():
        obj: dict[str, Any] = {"id": oid}
        if "retime" in rec:
            obj["retime"] = list(rec["retime"])
        if "parent_id" in rec:
            obj["parent"] = rec["parent_id"]
        for key, word in (("mid_world", "mid"), ("bbox_min", "min"), ("bbox_max", "max")):
            if key in rec:
                obj[word] = list(rec[key])
        if rec.get("base_track"):
            obj["base"] = [
                {
                    "t": t,
                    "at": pose.get("t", [0.0, 0.0, 0.0]),
                    **({"turn": pose["euler_deg"]} if "euler_deg" in pose else {}),
                    **({"q": pose["q"]} if "q" in pose else {}),
                }
                for t, pose in rec["base_track"]
            ]
        has = _first_wins(rec.get("material"), rec.get("physics"), rec.get("fields"))
        if rec.get("between"):
            has["between"] = ",".join(str(int(f)) for f in rec["between"])
        if rec.get("straight"):
            has["straight"] = ",".join(str(int(f)) for f in rec["straight"])
        if "easing" in rec:
            has["easing"] = _easing_text(rec["easing"])
        if has:
            obj["has"] = has
        doc = rec.get("doc") or {}
        said = _first_wins(doc.get("material"), doc.get("physics"), doc.get("fields"))
        if "parent_id" in doc:
            said.setdefault("parent_id", doc["parent_id"])
        if "easing" in doc:
            said["easing"] = _easing_text(doc["easing"])
        if said:
            obj["said"] = said
        objects.append(obj)
    if objects:
        world["objects"] = objects
    return world


def _meta_of_world(world: dict[str, Any] | None) -> dict[str, Any]:
    """A sequence's `world`, as the engine's view gives it, in the form [`World._anchor_meta`]
    says it in: the inverse of [`_world_of_meta`]. An object's `has` holds a stash of material
    or physics numbers where it holds any of them, and its `said` what the document said of
    the stashes it has and of its fields; `{}` for no world."""
    if not world:
        return {}
    meta: dict[str, Any] = {}
    if world.get("frame") is not None:
        meta["frame"] = _normalize_frame(str(world["frame"]))
    if world.get("clock_strata") is not None:
        cs = ClockStrata.coerce(world["clock_strata"])
        if cs is not None:
            meta["clock_strata"] = cs.to_dict()
    if world.get("physics") is not None:
        meta["physics"] = _normalize_physics_dict(world["physics"])
    if world.get("output") is not None:
        out_norm = _normalize_output_dict(world["output"])
        if out_norm:
            meta["output"] = out_norm
    if world.get("fps") is not None:
        meta["fps"] = float(world["fps"])
    if world.get("seconds") is not None:
        meta["duration_s"] = float(world["seconds"])
    if world.get("base_camera"):
        meta["camera_base_keys"] = [dict(key) for key in world["base_camera"]]
    if world.get("auto_lights"):
        meta["auto_lights"] = [str(light["id"]) for light in world["auto_lights"]]
        if all(light.get("said") is not None for light in world["auto_lights"]):
            meta["auto_lights_said"] = [{"id": light["id"], **light["said"]} for light in world["auto_lights"]]
    for key in ("light_order", "object_order"):
        if world.get(key):
            meta[key] = [str(i) for i in world[key]]
    objects: dict[str, dict[str, Any]] = {}
    for obj in world.get("objects") or []:
        rec: dict[str, Any] = {}
        if obj.get("retime") is not None:
            rec["retime"] = [float(v) for v in obj["retime"]]
        if obj.get("base"):
            rec["base_track"] = [
                [
                    float(key["t"]),
                    {
                        "t": [float(v) for v in key["at"]],
                        **({"euler_deg": [float(v) for v in key["turn"]]} if key.get("turn") is not None else {}),
                        **({"q": [float(v) for v in key["q"]]} if key.get("q") is not None else {}),
                    },
                ]
                for key in obj["base"]
            ]
        for word, key in (("mid", "mid_world"), ("min", "bbox_min"), ("max", "bbox_max")):
            if obj.get(word) is not None:
                rec[key] = [float(v) for v in obj[word]]
        has = obj.get("has") or {}
        said = obj.get("said") or {}
        doc: dict[str, Any] = {}
        for stash, names in _STASHED.items():
            if any(name in has for name in names):
                rec[stash] = {name: has.get(name) for name in names}
                doc[stash] = {name: said.get(name) for name in _ANCHOR_SAID_BY[stash] if name in said}
        fields = {name: value for name, value in has.items() if name in _META_FIELDS}
        if fields:
            rec["fields"] = fields
            doc["fields"] = {name: said[name] for name in fields if name in said}
        # A value that cannot be read (written by hand) is left out: the object is then read
        # from its clip as if its world said nothing of it.
        for word in ("between", "straight"):
            if has.get(word):
                frames = _frames_of_text(has[word])
                if frames is None:
                    _warn_unread(obj["id"], word, has[word])
                else:
                    rec[word] = frames
        for kept, said_by in ((rec, has), (doc, said)):
            if "easing" in said_by:
                easing = _easing_of_text(said_by["easing"])
                if easing is None:
                    _warn_unread(obj["id"], "easing", said_by["easing"])
                else:
                    kept["easing"] = easing
        if "parent" in obj:
            rec["parent_id"] = obj["parent"] or None
            if "parent_id" in said:
                doc["parent_id"] = said["parent_id"]
        if said:
            # A world whose document said nothing of its object is taken at its word.
            rec["doc"] = doc
        if rec:
            objects[str(obj["id"])] = rec
    if objects:
        meta["objects"] = objects
    return meta


# ---------------------------------------------------------------------------
# Reading `.gauge` documents and edit scripts (by the engine)
# ---------------------------------------------------------------------------



def _unquote_gauge(tok: str) -> str:
    """Strip surrounding double quotes and unescape standard `.gauge` escape sequences."""
    s = tok.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        inner = s[1:-1]
        out: list[str] = []
        i = 0
        n = len(inner)
        while i < n:
            ch = inner[i]
            if ch == "\\" and i + 1 < n:
                nxt = inner[i + 1]
                if nxt == "n":
                    out.append("\n")
                elif nxt == "r":
                    out.append("\r")
                elif nxt == "t":
                    out.append("\t")
                else:
                    out.append(nxt)
                i += 2
            else:
                out.append(ch)
                i += 1
        return "".join(out)
    return s


def _collect_kf_times(props: dict[str, Any], keys: Sequence[str]) -> list[float]:
    seen: list[float] = []
    for k in keys:
        v = props.get(k)
        if isinstance(v, dict):
            seen.extend(float(t) for t in v)
    if not seen:
        return [0.0]
    # One time for keys within 1e-6 of one another.
    times: list[float] = []
    for tf in sorted(seen):
        if not times or abs(tf - times[-1]) >= 1e-6:
            times.append(tf)
    return times


def _eval_kf_float(val: Any, t: float, default: float = 0.0) -> float:
    """A parameter's number as its clip starts: its own, or its first key's. `t` is not read:
    what a keyed number comes to at a time is the engine's to say."""
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float)):
        fv = float(val)
        return fv if math.isfinite(fv) else default
    if isinstance(val, dict) and val:
        return _eval_kf_float(min((float(kt), kv) for kt, kv in val.items())[1], t, default)
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else default
    except (TypeError, ValueError):
        return default


def _parse_gauge_doc(
    doc_text: str,
    *,
    default_fps: float = 30.0,
    target_sequence: str | None = None,
    folder: str | Path | None = None,
    frames_fps: float | None = None,
) -> dict[str, Any]:
    """What a `project.gauge` document says of a sequence's clips: `rate`, `size`, `clips`
    (each with `gen`, `parent`, `role`, `props`, `at_s`, `dur_s`, `track_enabled`),
    `clip_order`, and its `world` and `legacy_anchor` ([`_clips_of_view`]).
    `frames_fps` is the rate of the world that reads it, where it has one already: the pose
    keys of a sequence at another rate are then told on that world's frames.

    It is read by the engine ([`_read_document_lenient`]): its own parser is the one that
    knows the grammar, and with no `gauge` that answers there is no reading one.
    """
    view, refused = _read_document_lenient(doc_text, str(folder) if folder is not None else None, frames_fps)
    if refused is not None:
        # Read all the same, so a world can still be loaded from, or saved over, a document
        # that needs mending. What the engine says of it is passed on: it will not render
        # until that is put right.
        warnings.warn(f"{refused}; read as it stands", stacklevel=2)
    return _clips_of_view(view, doc_text, default_fps=default_fps, target_sequence=target_sequence)


def _world_sequence(doc_text: str, folder: Path | None = None) -> str:
    """The sequence of a document a world is in: the one with its camera or its world (or a
    world of before's anchor clip), else the first, and `main` in a document with none."""
    scan = _scan_gauge_ids(doc_text, folder)
    clips = scan["clips"]
    return next(
        (
            sid
            for sid, seq_clips in clips.items()
            if "cam" in seq_clips or scan["worlds"].get(sid) or any(_is_anchor_id(cid) for cid in seq_clips)
        ),
        next(iter(clips), "main"),
    )


def _sets_of_script(
    script_text: str,
    base_doc: Path,
    *,
    default_fps: float,
    target_sequence: str | None,
) -> dict[str, Any]:
    """What an edit script (`set <id> ...`, `overwrite ... as=<id>`, with its macros) sets of
    a sequence's clips, in the form [`_parse_gauge_doc`] gives: a clip the script puts there is
    whole, and of one it only sets, only what it set is there.

    The engine runs the script on `base_doc` without writing it (`gauge edit --dry-run
    --view`) and says what the script set and what the document then holds: a script is
    words for the engine, and what they come to (a time, an expression, a macro's lines) is
    not worked out a second time here. Raises `GaugeError` for a script the engine does not
    take, with its words for it.
    """
    proc = _gauge_ran(
        _find_gauge_bin(),
        ["edit", str(base_doc), "--script", "-", "--dry-run", "--view", "--view-fps", repr(float(default_fps))],
        input_text=script_text,
    )
    said = json.loads(proc.stdout)
    base_text = base_doc.read_text(encoding="utf-8")
    after = _clips_of_view(said["view"], base_text, default_fps=default_fps, target_sequence=target_sequence)
    enabled = {
        clip["id"]: bool(clip.get("enabled", True))
        for sequence in said["view"].get("sequences") or []
        for track in sequence.get("tracks", [])
        for clip in track.get("clips", [])
    }
    clips: dict[str, dict[str, Any]] = {}
    clip_order: list[str] = []
    for entry in said.get("sets") or []:
        cid = entry["clip"]
        full = after["clips"].get(cid)
        if full is None:
            continue  # of another sequence, or taken off again further down the script
        if cid not in clips:
            clip_order.append(cid)
            clips[cid] = {"id": cid, "gen": None, "parent": None, "props": {}, "is_full_clip": False}
        clip = clips[cid]
        if entry.get("whole"):
            clip.update({**full, "props": {**clip["props"], **full["props"]}})
            continue
        written = entry.get("written") or {}
        cleared = set(entry.get("cleared") or [])
        # What the script put back to unsaid, as `reset=` names it to [`World._sync_parsed`].
        unsaid = {name.strip() for name in str(clip["props"].pop("reset", "")).split(",") if name.strip()}
        for name in entry.get("params") or []:
            unsaid.discard(name)
            if name == "parent":
                # No parent is said as an empty one: none at all is a parent left as it was.
                clip["parent"] = clip["props"]["parent"] = full["parent"] if full["parent"] is not None else ""
            elif name in cleared:
                clip["props"].pop(name, None)
                unsaid.add(name)
            elif name == "enabled":
                clip["props"]["enabled"] = enabled.get(cid, True)
            elif name == "role":
                clip["role"] = full.get("role", "foreground")
            elif name == "handles" and name in written:
                # Keyed handles are kept as the script writes them, as a document's are.
                clip["props"][name] = _KeyedText(written[name])
            elif name in full["props"]:
                clip["props"][name] = full["props"][name]
        if unsaid:
            clip["props"]["reset"] = ",".join(sorted(unsaid))
    return {**after, "clips": clips, "clip_order": clip_order}


def _written_rate(sequence: dict[str, Any], view: dict[str, Any]) -> float:
    """A sequence's rate as its document writes it, which is the rate a world is made at and
    writes back: `29.97` stays 29.97 and `23.98` 23.98, though the engine counts the frames
    of both at an NTSC fraction and says so in its view. A rate written as a fraction, or
    not found on the sequence's line, is the engine's."""
    for words in view.get("lines") or []:
        if [said for key, said in words[:2] if key is None] == ["sequence", sequence["id"]]:
            try:
                rate = float(next((said for key, said in words if key == "rate"), None) or "")
            except ValueError:
                break
            if math.isfinite(rate) and rate > 0.0:
                return rate
            break
    return float(sequence["fps"])


def _clips_of_view(
    view: dict[str, Any],
    doc_text: str,
    *,
    default_fps: float,
    target_sequence: str | None,
) -> dict[str, Any]:
    """The engine's view of a document as [`_parse_gauge_doc`] hands it on: the clips of
    `target_sequence`, or of the first sequence, each with its role, the sequence's `world`
    and, where a world of before is kept in an anchor clip, that clip (`legacy_anchor`)."""
    sequences = view.get("sequences") or []
    chosen = next((seq for seq in sequences if seq["id"] == target_sequence), None)
    if chosen is None and target_sequence is None and sequences:
        chosen = sequences[0]
    if chosen is None:
        return {"rate": float(default_fps), "size": None, "duration_s": 0.0, "clips": {}, "clip_order": []}
    rate = _written_rate(chosen, view)
    pose_rate = float(chosen.get("poseFps") or rate)
    clips: dict[str, dict[str, Any]] = {}
    clip_order: list[str] = []
    for track in chosen.get("tracks", []):
        for clip in track.get("clips", []):
            props: dict[str, Any] = {}
            pose = clip.get("poseKeys") or {}
            for name, value in (clip.get("props") or {}).items():
                if not isinstance(value, list):
                    props[name] = value
                elif name == "handles":
                    # Handles keyed over time are text the world writes back as it was
                    # written (`24f`, not the `1s` the engine would print), so that text is
                    # taken as the document has it.
                    written = (clip.get("written") or {}).get("handles")
                    if written is not None:
                        props[name] = _KeyedText(written)
                elif name in pose:
                    # A pose number, keyed by the engine on every frame its clip's pose has a
                    # key: the world's own frames where it said so, else the sequence's.
                    keys = _Eased({frame / pose_rate: said for frame, said, _easing in pose[name]})
                    keys.easing = {frame / pose_rate: easing for frame, _said, easing in pose[name]}
                    props[name] = keys
                else:
                    # Whole frames of the sequence, which is what the world keys on.
                    props[name] = {key["frame"] / rate: key["value"] for key in value}
            parent = clip.get("parent")
            if parent is not None:
                props["parent"] = parent
            if not clip.get("enabled", True):
                props["enabled"] = False
            clips[clip["id"]] = {
                "id": clip["id"],
                "gen": clip.get("fx") if clip.get("kind") == "generator" else None,
                "parent": parent,
                "role": str(clip.get("role") or "foreground"),
                "props": props,
                "is_full_clip": True,
                "at_s": clip["startFrame"] / rate,
                "dur_s": clip["durationFrames"] / rate,
                "track_enabled": bool(track.get("enabled", True)),
            }
            clip_order.append(clip["id"])
    world_dict = dict(chosen.get("world") or {})
    extras = _extract_world_extras_from_lines(view, str(chosen["id"]))
    for key, val in extras.items():
        world_dict.setdefault(key, val)
    return {
        "rate": rate,
        "size": (int(chosen["width"]), int(chosen["height"])),
        "duration_s": float(chosen.get("duration") or 0.0),
        "clips": clips,
        "clip_order": clip_order,
        "world": world_dict or None,
        "legacy_anchor": chosen.get("legacyAnchor"),
    }


# ---------------------------------------------------------------------------
# Measuring a reference video
# ---------------------------------------------------------------------------


@dataclass
class MotionSegmentation:
    """The motion layers `gauge world segment` found in a video: which of its pixels move together.

    `labels[frame, y, x]` is the layer a pixel of a sampled frame belongs to: 0 for the background,
    1 and up for each flat thing that moves another way, and 255 for a pixel no layer accounts for
    (something that moves and is not flat, or that has no detail to follow). `layers` describes
    each as the command prints it: `index`, `kind` (`background`, `plane` or `residual`),
    `area_mean`, `inliers`, `gric`, `homographies_to_ref` (9 numbers a frame, row by row, from that
    frame's pixels to those of frame `ref_frame`) and `bboxes`.
    """

    labels: Any
    layers: list[dict[str, Any]]
    frame_times_secs: list[float]
    fps: float
    ref_frame: int
    mode: str
    label_paths: list[str] = field(default_factory=list)
    frame_numbers: list[int] = field(default_factory=list)
    """Each sampled frame's number in the video."""

    def mask(self, layer: int, frame: int) -> Any:
        """The pixels of sampled frame `frame` that are layer `layer`'s, as a boolean picture."""
        return self.labels[frame] == layer


def segment_video(
    video_path: str | Path,
    *,
    max_frames: int = 12,
    max_layers: int = 3,
    out_dir: str | Path | None = None,
    gauge_bin: str | None = None,
    work_width: int = 384,
    start_s: float | None = None,
    end_s: float | None = None,
    frame_rate: float | None = None,
) -> MotionSegmentation:
    """Split a video into motion layers with `gauge world segment`.

    `max_frames` frames (3 to 24) are sampled evenly from `start_s` to `end_s`, the whole video
    by default, and read `work_width` pixels wide at most; up to `max_layers` layers are looked
    for, the background among them. The label maps are kept as `labels_0000.u8` and on in
    `out_dir` when one is given, and their paths are then in `label_paths`. `frame_numbers` counts
    the sampled frames at `frame_rate` frames a second, the video's own by default.

    Raises `FileNotFoundError` when the video or the `gauge` binary is missing and `RuntimeError`
    when the command fails. A thing of one color all over that moves less than its own length
    while the frames are sampled is not told from the background behind it.
    """
    _require_numpy()
    vp = Path(video_path).resolve()
    if not vp.is_file():
        raise FileNotFoundError(f"video not found: {vp}")
    binary = _spoken_for(gauge_bin) if gauge_bin else _find_gauge_bin()
    with tempfile.TemporaryDirectory(prefix="gauge_segment_") as scratch:
        folder = Path(out_dir).resolve() if out_dir is not None else Path(scratch)
        cmd = [
            "world", "segment", str(vp),
            "--max-frames", str(int(max_frames)),
            "--max-layers", str(int(max_layers)),
            "--work-width", str(int(work_width)),
            "--out-dir", str(folder),
        ]
        if start_s is not None:
            cmd += ["--from", repr(float(start_s))]
        if end_s is not None:
            cmd += ["--to", repr(float(end_s))]
        if frame_rate is not None:
            cmd += ["--frame-rate", repr(float(frame_rate))]
        proc = _gauge_ran(binary, cmd)
        report = json.loads(proc.stdout)
        width, height = int(report["width"]), int(report["height"])
        labels = np.stack(
            [np.fromfile(path, dtype=np.uint8).reshape(height, width) for path in report["label_paths"]]
        )
    return MotionSegmentation(
        labels=labels,
        layers=list(report["layers"]),
        frame_times_secs=[float(t) for t in report["frame_times_secs"]],
        fps=float(report["fps"]),
        ref_frame=int(report["ref_frame"]),
        mode=str(report["mode"]),
        label_paths=[str(path) for path in report["label_paths"]] if out_dir is not None else [],
        frame_numbers=[int(n) for n in report["frame_numbers"]],
    )


class AtomicGraph:
    """Declarative Exterior-GENERIC 5-Atom physical sound/circuit graph builder.

    Constructs arbitrary acoustic, mechanical, and nonlinear electronic systems strictly from
    Gauge's unified Layer-P Exterior-GENERIC five physical primitives (`Storage`, `WaveLine`,
    `ModalField` / `AtomCochainField`, `PortLaw`, `Junction` / `AtomDiracPort`) for direct use
    with `World.add_acoustic_body`, `World.add_circuit`, and `Sequence.audio_atomic`.
    """

    def __init__(
        self,
        *,
        oversample: int = 1,
        output_gain: float = 1.0,
        soft_clip: bool = False,
    ) -> None:
        self._num_nodes = 1
        self.oversample = max(1, int(oversample))
        self.output_gain = float(output_gain)
        self.soft_clip = bool(soft_clip)
        self.storages: list[dict[str, Any]] = []
        self.wavelines: list[dict[str, Any]] = []
        self.modals: list[dict[str, Any]] = []
        self.port_laws: list[dict[str, Any]] = []
        self.junctions: list[dict[str, Any]] = []
        self.outputs: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.curves: list[dict[str, Any]] = []

    def node(self) -> int:
        nid = self._num_nodes
        self._num_nodes += 1
        return nid

    @staticmethod
    def port(pos: int, neg: int = 0) -> dict[str, int]:
        return {"pos": int(pos), "neg": int(neg)}

    def add_capacitor(self, pos: int, c: float, *, neg: int = 0, initial_e: float = 0.0) -> int:
        idx = len(self.storages)
        self.storages.append(
            {"kind": "capacitive", "port": self.port(pos, neg), "c": float(c), "initial_e": float(initial_e)}
        )
        return idx

    def add_inductor(self, pos: int, l: float, *, neg: int = 0, initial_f: float = 0.0) -> int:
        idx = len(self.storages)
        self.storages.append(
            {"kind": "inductive", "port": self.port(pos, neg), "l": float(l), "initial_f": float(initial_f)}
        )
        return idx

    def add_waveline_uniform(
        self,
        left: tuple[int, int] | int,
        right: tuple[int, int] | int,
        *,
        z0: float = 1.0,
        delay_samples: float = 128.0,
        loss_gain: float = 0.99,
        lp_alpha: float = 0.15,
    ) -> int:
        pl = self.port(*left) if isinstance(left, tuple) else self.port(left)
        pr = self.port(*right) if isinstance(right, tuple) else self.port(right)
        idx = len(self.wavelines)
        self.wavelines.append(
            {
                "kind": "uniform",
                "port_left": pl,
                "port_right": pr,
                "z0": float(z0),
                "delay_samples": float(delay_samples),
                "loss_gain": float(loss_gain),
                "lp_alpha": float(lp_alpha),
            }
        )
        return idx

    def add_waveline_tapered(
        self,
        left: tuple[int, int] | int,
        right: tuple[int, int] | int,
        *,
        z_base: float = 1.0,
        areas: Sequence[float],
        total_delay_samples: float,
        loss_gain: float = 0.99,
        lp_alpha: float = 0.16,
        burgers: float = 0.0,
    ) -> int:
        pl = self.port(*left) if isinstance(left, tuple) else self.port(left)
        pr = self.port(*right) if isinstance(right, tuple) else self.port(right)
        idx = len(self.wavelines)
        self.wavelines.append(
            {
                "kind": "tapered",
                "port_left": pl,
                "port_right": pr,
                "z_base": float(z_base),
                "areas": [float(a) for a in areas],
                "total_delay_samples": float(total_delay_samples),
                "loss_gain": float(loss_gain),
                "lp_alpha": float(lp_alpha),
                "burgers": float(burgers),
            }
        )
        return idx

    def add_modal(
        self,
        source: dict[str, Any],
        *,
        mics: dict[str, Any] | None = None,
        rmt_tail: dict[str, Any] | None = None,
        initial_v: Sequence[tuple[int, float]] = (),
    ) -> int:
        idx = len(self.modals)
        entry: dict[str, Any] = {
            "source": dict(source),
            "initial_v": [[int(m), float(v)] for m, v in initial_v],
        }
        if mics is not None:
            entry["mics"] = dict(mics)
        if rmt_tail is not None:
            entry["rmt_tail"] = dict(rmt_tail)
        self.modals.append(entry)
        return idx

    def add_port_law(self, spec: dict[str, Any]) -> int:
        idx = len(self.port_laws)
        self.port_laws.append(dict(spec))
        return idx

    def add_conductance(self, pos: int, g: float, *, neg: int = 0, seed: int = 1) -> int:
        return self.add_port_law(
            {"kind": "linear_conductance", "port": self.port(pos, neg), "g": float(g), "seed": int(seed)}
        )

    def add_flow_source(self, pos: int, value: float = 0.0, *, neg: int = 0, seed: int = 1) -> int:
        return self.add_port_law(
            {"kind": "flow_source", "port": self.port(pos, neg), "value": float(value), "seed": int(seed)}
        )

    def add_tanh_junction(
        self,
        pos: int,
        *,
        neg: int = 0,
        i_sat: float = 1.0,
        v_t: float = 1.0,
        bias: float = 0.0,
        asym: float = 0.0,
        seed: int = 1,
    ) -> int:
        return self.add_port_law(
            {
                "kind": "tanh_junction",
                "port": self.port(pos, neg),
                "i_sat": float(i_sat),
                "v_t": float(v_t),
                "bias": float(bias),
                "asym": float(asym),
                "seed": int(seed),
            }
        )

    def add_unilateral_contact(
        self,
        pos: int,
        neg: int,
        *,
        stiffness: float,
        alpha: float = 1.5,
        beta: float = 0.0003,
        gap: float = 0.0005,
        disp: float = 0.0,
        rattle_gain: float = 0.0,
        seed: int = 1,
    ) -> int:
        return self.add_port_law(
            {
                "kind": "unilateral_contact",
                "port": self.port(pos, neg),
                "stiffness": float(stiffness),
                "alpha": float(alpha),
                "beta": float(beta),
                "gap": float(gap),
                "disp": float(disp),
                "rattle_gain": float(rattle_gain),
                "seed": int(seed),
            }
        )

    def add_stribeck_bow(
        self,
        pos: int,
        *,
        neg: int = 0,
        v_bow: float = 0.35,
        f_normal: float = 6.0,
        v_scale: float = 0.22,
        mu_static: float = 1.25,
        mu_dyn: float = 0.20,
        rosin_noise: float = 0.025,
        seed: int = 1,
    ) -> int:
        return self.add_port_law(
            {
                "kind": "stribeck_friction",
                "port": self.port(pos, neg),
                "v_bow": float(v_bow),
                "f_normal": float(f_normal),
                "v_scale": float(v_scale),
                "mu_static": float(mu_static),
                "mu_dyn": float(mu_dyn),
                "rosin_noise": float(rosin_noise),
                "seed": int(seed),
            }
        )

    def add_magnetic_core(
        self,
        pos: int,
        *,
        neg: int = 0,
        l_unsat: float = 0.010,
        mu_ratio: float = 6.5,
        phi_sat: float = 0.014,
        k_pin: float = 0.35,
        c_rev: float = 0.25,
        g_loss: float = 0.40,
        seed: int = 1,
    ) -> int:
        return self.add_port_law(
            {
                "kind": "magnetic_core",
                "port": self.port(pos, neg),
                "l_unsat": float(l_unsat),
                "mu_ratio": float(mu_ratio),
                "phi_sat": float(phi_sat),
                "k_pin": float(k_pin),
                "c_rev": float(c_rev),
                "g_loss": float(g_loss),
                "seed": int(seed),
            }
        )

    def add_triode(
        self,
        pos: int,
        *,
        neg: int = 0,
        g_plate: float = 1.4,
        v_sat: float = 0.55,
        asym: float = 0.30,
        v_grid_knee: float = 0.30,
        g_grid: float = 0.50,
        seed: int = 1,
    ) -> int:
        return self.add_port_law(
            {
                "kind": "triode_valve",
                "port": self.port(pos, neg),
                "g_plate": float(g_plate),
                "v_sat": float(v_sat),
                "asym": float(asym),
                "v_grid_knee": float(v_grid_knee),
                "g_grid": float(g_grid),
                "seed": int(seed),
            }
        )

    def add_opto_cell(
        self,
        pos: int,
        *,
        neg: int = 0,
        g_dark: float = 0.05,
        g_max: float = 14.0,
        v_thresh: float = 0.08,
        gamma: float = 1.45,
        tau_attack: float = 0.010,
        tau_fast: float = 0.060,
        tau_slow: float = 0.800,
        slow_mix: float = 0.40,
        sidechain_drive: float = -1.0,
        seed: int = 1,
    ) -> int:
        return self.add_port_law(
            {
                "kind": "opto_cell",
                "port": self.port(pos, neg),
                "g_dark": float(g_dark),
                "g_max": float(g_max),
                "v_thresh": float(v_thresh),
                "gamma": float(gamma),
                "tau_attack": float(tau_attack),
                "tau_fast": float(tau_fast),
                "tau_slow": float(tau_slow),
                "slow_mix": float(slow_mix),
                "sidechain_drive": float(sidechain_drive),
                "seed": int(seed),
            }
        )

    def add_gyrator(self, a_pos: int, b_pos: int, g: float, *, a_neg: int = 0, b_neg: int = 0) -> int:
        idx = len(self.junctions)
        self.junctions.append(
            {"kind": "gyrator", "a": self.port(a_pos, a_neg), "b": self.port(b_pos, b_neg), "g": float(g)}
        )
        return idx

    def add_transformer(self, a_pos: int, b_pos: int, ratio: float, *, a_neg: int = 0, b_neg: int = 0) -> int:
        idx = len(self.junctions)
        self.junctions.append(
            {
                "kind": "transformer",
                "a": self.port(a_pos, a_neg),
                "b": self.port(b_pos, b_neg),
                "ratio": float(ratio),
            }
        )
        return idx

    def add_orthogonal_scatter(self, endpoints: Sequence[tuple[int, bool]]) -> int:
        idx = len(self.junctions)
        self.junctions.append(
            {"kind": "orthogonal_scatter", "endpoints": [[int(w), bool(r)] for w, r in endpoints]}
        )
        return idx

    def tap_modal_stereo(self, modal_id: int, gain_l: float = 1.0, gain_r: float = 1.0) -> None:
        self.outputs.append(
            {"kind": "modal_stereo", "modal_id": int(modal_id), "gain_l": float(gain_l), "gain_r": float(gain_r)}
        )

    def tap_node(self, node: int, gain_l: float = 1.0, gain_r: float = 1.0) -> None:
        self.outputs.append(
            {"kind": "node_effort", "node": int(node), "gain_l": float(gain_l), "gain_r": float(gain_r)}
        )

    def tap_waveline(
        self, waveline_id: int, *, is_right: bool = False, gain_l: float = 1.0, gain_r: float = 1.0
    ) -> None:
        self.outputs.append(
            {
                "kind": "wave_line_out",
                "waveline_id": int(waveline_id),
                "is_right": bool(is_right),
                "gain_l": float(gain_l),
                "gain_r": float(gain_r),
            }
        )

    def strike(
        self,
        time_sec: float,
        storage_id: int,
        velocity: float,
        *,
        contact_id: int | None = None,
        reset_disp: float | None = None,
    ) -> None:
        ev: dict[str, Any] = {
            "op": "strike",
            "time_sec": float(time_sec),
            "storage_id": int(storage_id),
            "velocity": float(velocity),
        }
        if contact_id is not None:
            ev["contact_id"] = int(contact_id)
        if reset_disp is not None:
            ev["reset_disp"] = float(reset_disp)
        self.events.append(ev)

    def automate(self, target: dict[str, Any], points: Sequence[tuple[float, float]]) -> None:
        self.curves.append(
            {"target": dict(target), "points": [[float(t), float(v)] for t, v in points]}
        )

    def to_spec(self) -> dict[str, Any]:
        return {
            "num_nodes": self._num_nodes,
            "oversample": self.oversample,
            "storages": self.storages,
            "wavelines": self.wavelines,
            "modals": self.modals,
            "port_laws": self.port_laws,
            "junctions": self.junctions,
            "outputs": self.outputs,
            "events": self.events,
            "curves": self.curves,
            "output_gain": self.output_gain,
            "soft_clip": self.soft_clip,
        }


def minimum_jerk_points(
    t_start: float,
    t_end: float,
    v_start: float,
    v_end: float,
    *,
    steps: int = 16,
) -> list[tuple[float, float]]:
    """Flash & Hogan (1985) C^2 minimum-jerk trajectory points for biomechanical phrasing."""
    n = max(2, int(steps))
    t0, t1 = float(t_start), float(t_end)
    v0, v1 = float(v_start), float(v_end)
    pts: list[tuple[float, float]] = []
    for i in range(n + 1):
        tau = i / n
        s = (tau**3) * (10.0 + tau * (-15.0 + 6.0 * tau))
        pts.append((t0 + (t1 - t0) * tau, v0 + (v1 - v0) * s))
    return pts

