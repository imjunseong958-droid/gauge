"""`gpy.world`: a saved 4D World is `project.gauge` plus content-addressed `.glb` files.

Run with `python -m unittest discover -s python/tests -t python`. Tests that render, check or
stage need the `gauge` binary (`GAUGE_BIN`, or the one the SDK finds) and for proposals `gauged`
(`GAUGED_BIN`, or the one beside `gauge`), and those that read motion layers need NumPy; each is
skipped with a message saying what is missing.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import math
import os
import random
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import gpy
import gpy.world as kw
from gpy import SE3, CameraKey, Scene3D, World, WorldCamera, WorldObject
from gpy.project import _find_gauge_bin

try:
    import numpy as np
except ImportError:  # the stdlib-only interpreter
    np = None

try:
    from PIL import Image
except ImportError:  # the stdlib-only interpreter
    Image = None

NEEDS_NUMPY = unittest.skipIf(np is None, "NumPy is not installed: label maps cannot be read")
LEGACY_SUFFIXES = (".json", ".npz", ".png")


# -- builders --------------------------------------------------------------------------------------


def triangle(seed: int = 0) -> Scene3D:
    """A scene of one triangle, a different file for every seed."""
    scene = Scene3D("tri")
    scene.mesh([(0, 0, 0), (1, 0, 0), (0, 1 + seed / 8, 0)], [0, 1, 2])
    return scene


class RawGltf:
    """A `.glb` written by hand, number for number, for the parts of glTF a `Scene3D` never
    writes: strips and fans, morph weights, whole numbers read as shares, a turn that is not of
    length one, a scene that names no nodes. Every material is white, two-sided and unlit."""

    _CODES = {5120: "b", 5121: "B", 5122: "h", 5123: "H", 5125: "I", 5126: "f"}

    def __init__(self) -> None:
        self.bin = bytearray()
        self.json: dict = {
            "asset": {"version": "2.0"},
            "extensionsUsed": ["KHR_materials_unlit"],
            "materials": [
                {
                    "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1]},
                    "doubleSided": True,
                    "extensions": {"KHR_materials_unlit": {}},
                }
            ],
            "accessors": [],
            "bufferViews": [],
            "meshes": [],
            "nodes": [],
        }

    def data(self, rows, *, component: int = 5126, normalized: bool = False, indices: bool = False) -> int:
        """An accessor of `rows` (tuples, or numbers for indices), each element padded to four
        bytes as glTF asks of a vertex attribute."""
        rows = [r if isinstance(r, (tuple, list)) else (r,) for r in rows]
        across = len(rows[0])
        size = struct.calcsize("<" + self._CODES[component] * across)
        stride = size if indices else (size + 3) // 4 * 4
        while len(self.bin) % 4:
            self.bin.append(0)
        start = len(self.bin)
        for row in rows:
            self.bin += struct.pack("<" + self._CODES[component] * across, *row)
            self.bin += bytes(stride - size)
        view = {"buffer": 0, "byteOffset": start, "byteLength": len(self.bin) - start}
        if not indices and stride != size:
            view["byteStride"] = stride
        self.json["bufferViews"].append(view)
        accessor = {
            "bufferView": len(self.json["bufferViews"]) - 1,
            "componentType": component,
            "count": len(rows),
            "type": {1: "SCALAR", 3: "VEC3", 4: "VEC4"}[across],
        }
        if normalized:
            accessor["normalized"] = True
        if across == 3 and not indices:
            accessor["min"] = [min(r[a] for r in rows) for a in range(3)]
            accessor["max"] = [max(r[a] for r in rows) for a in range(3)]
        self.json["accessors"].append(accessor)
        return len(self.json["accessors"]) - 1

    def mesh(self, primitives: list[dict], **more) -> int:
        for primitive in primitives:
            primitive.setdefault("material", 0)
        self.json["meshes"].append({"primitives": primitives, **more})
        return len(self.json["meshes"]) - 1

    def node(self, **said) -> int:
        self.json["nodes"].append(said)
        return len(self.json["nodes"]) - 1

    def save(self, path: Path) -> Path:
        self.json["buffers"] = [{"byteLength": len(self.bin)}]
        text = json.dumps(self.json).encode()
        text += b" " * (-len(text) % 4)
        binary = bytes(self.bin) + bytes(-len(self.bin) % 4)
        body = struct.pack("<II", len(text), 0x4E4F534A) + text + struct.pack("<II", len(binary), 0x004E4942) + binary
        path.write_bytes(struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body)
        return path


def flat_model(corners, triangles) -> RawGltf:
    """A model of plain triangles: `corners` as floats, one node, nothing to move them."""
    model = RawGltf()
    position = model.data([tuple(float(v) for v in c) for c in corners])
    index = model.data([i for three in triangles for i in three], component=5125, indices=True)
    model.node(mesh=model.mesh([{"attributes": {"POSITION": position}, "indices": index}]))
    model.json["scenes"] = [{"nodes": [0]}]
    return model


# Models made by another program than the world's, in a folder of their own outside every world's.
_ELSEWHERE = tempfile.TemporaryDirectory(prefix="gauge_world_test_models_")


def tearDownModule() -> None:
    _ELSEWHERE.cleanup()


@functools.lru_cache(maxsize=None)
def made_elsewhere(seed: int) -> Path:
    """A `.glb` file outside the world's folder: the world copies it into its `assets` only when
    it is saved."""
    return triangle(100 + seed).save(Path(_ELSEWHERE.name) / f"model_{seed}.glb")


def skinned(joints: int = 3) -> Scene3D:
    """A strip bent by `joints` joints (`handle_0_x`, `handle_1_x`, ...), which a mesh clip's
    `handles` move."""
    n = 8
    positions = [(x / (n - 1) - 0.5, y * 0.25, 0.0) for x in range(n) for y in (0, 1)]
    indices = [i for x in range(n - 1) for i in (2 * x, 2 * x + 2, 2 * x + 1, 2 * x + 1, 2 * x + 2, 2 * x + 3)]
    anchors = [(k / max(1, joints - 1) - 0.5, 0.125, 0.0) for k in range(joints)]
    nearest = [min(range(joints), key=lambda k: abs(anchors[k][0] - p[0])) for p in positions]
    scene = Scene3D("strip")
    scene.skinned_mesh(
        positions,
        indices,
        joints=[(k, 0, 0, 0) for k in nearest],
        weights=[(1.0, 0.0, 0.0, 0.0)] * len(positions),
        joint_anchors=anchors,
        joint_names=[f"handle_{k}_x" for k in range(joints)],
        mat=gpy.Material(color="#d04030"),
    )
    return scene


def moving_base(mid: tuple[float, float, float]) -> list:
    return [
        (0.0, SE3.from_translation(*mid)),
        (0.5, SE3.from_gauge_euler_deg(3, 4, 5, (mid[0] + 0.1, mid[1], mid[2]))),
        (1.0, SE3.from_gauge_euler_deg(-2, 8, 1, (mid[0] + 0.15, mid[1] + 0.02, mid[2]))),
    ]


def full_world(out_dir: str | Path) -> World:
    """One world with everything a world can hold: a camera delta, lights, a skinned `Scene3D`
    model whose clip moves its joints (`handles`), a model from a `.glb` made elsewhere with a
    rigid edit on a moving base, a hidden object on a moving base, a child of a visible parent
    and one of a hidden parent, and a 3D title."""
    w = World(frame="legacy_y_down", size=(640, 360), fps=30.0, duration_s=2.0, out_dir=out_dir)
    w.camera = WorldCamera(
        [
            CameraKey(t=0.0, x=0.0, y=0.0, z=-2.4, fov=40.0),
            CameraKey(t=1.0, x=0.1, y=-0.05, z=-2.3, pan=4.0, tilt=-2.0, fov=42.0),
            CameraKey(t=2.0, x=0.2, y=-0.05, z=-2.2, pan=9.0, tilt=-3.0, roll=1.0, fov=44.0),
        ],
        aspect=w.aspect,
    )
    w.camera.compose_delta(dx=0.05, orbit_yaw=6.0, dolly=0.1, fov_delta=2.0)
    stage = w.add_scene3d("stage", skinned(), pos=(0.0, 0.0, 0.6), height=0.6).set_material_mode("unlit_footage")
    # As a document that moves its joints leaves it: `handles=` on its clip, which only a
    # document says.
    stage._handles = "1:0.02,-0.01,0 handle_2_x:0,0.03,0,0,0,10"
    actor = w.add_scene3d("actor", made_elsewhere(2), pos=(0.3, -0.1, 0.2), height=0.4)
    actor.base_track = moving_base(actor.mid_world)
    actor.offset_se3(dx=0.07, dy=-0.02, ry=12.0)
    ghost = w.add_scene3d("ghost", triangle(3), pos=(-0.5, 0.2, 0.1), height=0.3)
    ghost.base_track = moving_base(ghost.mid_world)
    ghost.hide()
    w.add_scene3d("prop", triangle(), pos=(0.2, -0.1, -0.3), rot=(0, 30, 0), height=0.2, parent=actor)
    w.add_scene3d("lost", triangle(), pos=(-0.4, 0.1, -0.2), rot=(10, 0, 5), height=0.15, parent=ghost)
    w.add_title("ttl", "Hello", pos=(0.0, -0.3, -0.1), size=0.08, color="#ffcc00")
    w.add_light("key", kind="point", pos=(-0.6, -0.5, -0.5), intensity=1.4, shadow=0.3)
    w.add_light("fill", kind="ambient", pos=(0, 0, 0), color="#8899ff", intensity=0.3)
    return w


def random_world(seed: int, out_dir: str | Path) -> World:
    """A seeded random world and random edits to it. Every key sits on a whole frame, which is
    where a `.gauge` document holds keys."""
    rnd = random.Random(seed)
    fps = rnd.choice([24.0, 25.0, 30.0, 30.0, 60.0, 29.97, 23.976])
    frames = rnd.randint(6, 40)
    duration = frames / fps if rnd.random() < 0.7 else rnd.uniform(0.3, 1.6)
    w = World(frame="legacy_y_down", size=rnd.choice([(640, 360), (320, 320), (360, 640)]), fps=fps, duration_s=duration, out_dir=out_dir)
    end = kw._frame_of(w.duration_s, fps)

    def at() -> float:
        return rnd.randint(0, end) / fps

    cam_frames = sorted(rnd.sample(range(0, end + 1), min(rnd.choice([1, 1, 2, 3, 4]), end + 1)))
    keys = [
        CameraKey(
            t=f / fps,
            x=rnd.uniform(-0.3, 0.3),
            y=rnd.uniform(-0.2, 0.2),
            z=rnd.uniform(-3, -2),
            pan=rnd.uniform(-200, 200),
            tilt=rnd.choice([rnd.uniform(-60, 60), 90.0, -90.0]),
            roll=rnd.uniform(-30, 30),
            fov=rnd.uniform(25, 70),
        )
        for f in cam_frames
    ]
    w.camera = WorldCamera(keys, aspect=w.aspect, geodesic=rnd.random() < 0.8)
    roll = rnd.random()
    if roll < 0.3:
        w.camera.compose_delta(
            dx=rnd.uniform(-0.1, 0.1), orbit_yaw=rnd.uniform(-20, 20), dolly=rnd.uniform(-0.2, 0.2), fov_delta=rnd.uniform(-3, 3)
        )
    elif roll < 0.4:
        # `steps` keys spread over the duration: one more than a divisor of its frames puts each on a frame.
        w.camera.set_orbit(duration=end / fps, steps=1 + next(s for s in (4, 3, 2, 1) if end % s == 0))
    ids: list[str] = []
    for i in range(rnd.randint(0, 5)):
        kind = rnd.choice(["scene", "scene", "skinned", "elsewhere", "title"])
        oid = f"o{i}"
        c = (rnd.uniform(-0.5, 0.5), rnd.uniform(-0.3, 0.3), rnd.uniform(-0.3, 0.6))
        if kind in ("scene", "skinned", "elsewhere"):
            model = {"scene": lambda: triangle(rnd.randrange(4)), "skinned": skinned, "elsewhere": lambda: made_elsewhere(rnd.randrange(3))}
            o = w.add_scene3d(
                oid,
                model[kind](),
                pos=c,
                rot=(rnd.choice([0.0, 90.0, -90.0, rnd.uniform(-80, 80)]), rnd.uniform(-170, 170), rnd.uniform(-60, 60)),
                height=rnd.uniform(0.1, 0.4),
                roughness=rnd.choice([None, 0.3]),
                metallic=rnd.choice([None, 0.8]),
                emissive=rnd.choice([0.0, 0.5]),
            )
            if rnd.random() < 0.5:
                key_frames = sorted(rnd.sample(range(0, end + 1), min(rnd.randint(2, 4), end + 1)))
                # One sign per track: +90 then -90 is a half turn, which has no shortest way round.
                gimbal = rnd.choice([90.0, -90.0])
                o.base_track = [
                    (
                        f / fps,
                        SE3.from_gauge_euler_deg(
                            rnd.choice([rnd.uniform(-40, 40), gimbal, 0.0]),
                            rnd.uniform(-170, 170),
                            rnd.uniform(-40, 40),
                            (c[0] + rnd.uniform(-0.1, 0.1), c[1] + rnd.uniform(-0.1, 0.1), c[2]),
                        ),
                    )
                    for f in key_frames
                ]
            if kind == "skinned":
                # Handles as a document gives a clip them, which only a document says.
                o._handles = " ".join(
                    f"{joint}:" + ",".join(rnd.choice(["0", "0.05", "-0.02", "1e-3"]) for _ in range(rnd.choice([3, 6])))
                    for joint in rnd.sample(["0", "1", "2", "handle_1_x"], rnd.randint(1, 3))
                )
        else:
            o = w.add_title(
                oid, f'T{i} "q" #x', pos=c, rot=(0, rnd.uniform(-30, 30), 0), size=rnd.uniform(0.04, 0.12), color=rnd.choice(["#ffffff", "#12ab9f"])
            )
        ids.append(oid)
        for _ in range(rnd.randint(0, 3)):
            op = rnd.choice(
                ["offset", "offset_at", "set_pose", "mat", "collider", "scale", "opacity", "hide", "parent", "retime", "height"]
            )
            if op == "offset":
                o.offset_se3(rnd.choice([0.07, rnd.uniform(-0.1, 0.1)]), rnd.uniform(-0.1, 0.1), 0.0, ry=rnd.choice([0.0, 12.0, rnd.uniform(-90, 90)]))
            elif op == "offset_at":
                o.offset_se3(rnd.uniform(-0.1, 0.1), 0.0, rnd.uniform(-0.1, 0.1), rx=rnd.uniform(-20, 20), at=at())
            elif op == "set_pose":
                o.set_pose(
                    rnd.uniform(-0.4, 0.4),
                    rnd.uniform(-0.3, 0.3),
                    rnd.uniform(-0.2, 0.5),
                    rx=rnd.choice([0.0, 90.0, -90.0, rnd.uniform(-50, 50)]),
                    ry=rnd.uniform(-170, 170),
                    at=rnd.choice([None, at()]),
                )
            elif op == "mat" and o.kind != "title_3d":
                o.set_material_mode(
                    rnd.choice(["unlit_footage", "relightable_pbr"]),
                    roughness=rnd.choice([None, 0.2, 0.61234567]),
                    metallic=rnd.choice([None, 0.9]),
                    emissive=rnd.choice([None, 0.0, 1.5]),
                )
            elif op == "collider" and o.kind != "title_3d":
                o.set_collider(
                    rnd.choice(["none", "static", "dynamic"]),
                    mass=rnd.choice([1.0, 2.5]),
                    restitution=rnd.choice([0.4, 0.9]),
                    friction=rnd.choice([0.35, 1.2]),
                )
            elif op == "scale" and o.kind != "title_3d":
                o.set_scale(rnd.choice([1.0, 2.0, 0.123456789]))
            elif op == "opacity":
                o.opacity = rnd.choice([1.0, 0.5, 0.333333333])
            elif op == "hide":
                o.hide()
            elif op == "parent" and len(ids) > 1:
                o.parent_to(rnd.choice(ids[:-1]))
            elif op == "retime":
                o.retime(rnd.choice([1.0, 2.0, 0.5]), rnd.choice([0.0, 2 / fps, 0.1]))
            elif op == "height" and o.kind != "title_3d":
                o.tall_world = rnd.uniform(0.2, 0.8)
    for i in range(rnd.choice([0, 0, 1, 2, 3])):
        kind = rnd.choice(["point", "ambient", "directional", "sh"])
        w.add_light(
            f"l{i}",
            kind=kind,
            pos=(rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-1, 1)),
            color=rnd.choice(["#ffffff", "#ffcc88"]),
            intensity=rnd.uniform(0.2, 2),
            shadow=rnd.choice([0.0, 0.4]),
            size=rnd.choice([None, 3.0]),
            sh_coeffs=[rnd.uniform(-1, 1) for _ in range(27)] if kind == "sh" else None,
        )
    if rnd.random() < 0.2:
        w.camera.toric_target = ids[0] if ids else None
        w.camera.toric_framing = "medium"
        w.camera.toric_headroom = 0.12
        w.camera.toric_screen_x = -0.1
    return w


# -- comparing -------------------------------------------------------------------------------------

# A `.gauge` number is printed with five decimals, and a pose is several of them composed.
TOL = 5e-5


def _close(a, b, tol: float = TOL) -> bool:
    if a is None or b is None:
        return a is b
    return abs(float(a) - float(b)) <= tol


def _pose_close(a: SE3, b: SE3, tol: float = TOL) -> bool:
    return all(_close(x, y, tol) for x, y in zip(a.t, b.t)) and all(
        _close(a.R[r][c], b.R[r][c], tol) for r in range(3) for c in range(3)
    )


def _differ(path: str, a, b) -> None:
    raise AssertionError(f"worlds differ at {path}: {a!r} != {b!r}")


def _reset_copy(obj: WorldObject) -> WorldObject:
    """What `reset_edits()` leaves of `obj`, without touching `obj`."""
    return dataclasses.replace(obj, delta_track=list(obj.delta_track)).reset_edits()


def assert_worlds_equal(a: World, b: World) -> None:
    """`a` and `b` are one world: what the document carries to its printed precision, what a
    `.glb` carries exactly."""
    for name in ("size", "fps", "duration_s"):
        if getattr(a, name) != getattr(b, name):
            _differ(name, getattr(a, name), getattr(b, name))
    ca, cb = a.camera, b.camera
    for name in ("geodesic", "delta_applied", "toric_target", "toric_framing", "toric_avoid"):
        if getattr(ca, name) != getattr(cb, name):
            _differ(f"camera.{name}", getattr(ca, name), getattr(cb, name))
    for name in ("toric_headroom", "toric_screen_x"):
        if not _close(getattr(ca, name), getattr(cb, name)):
            _differ(f"camera.{name}", getattr(ca, name), getattr(cb, name))
    for label, ka, kb in (("keys", ca.keys, cb.keys), ("base_keys", ca._base_keys, cb._base_keys)):
        if len(ka) != len(kb):
            _differ(f"camera.{label} count", len(ka), len(kb))
        for i, (x, y) in enumerate(zip(ka, kb)):
            # Base keys are stored with their times rounded to five decimals.
            t_tol = 1e-9 if label == "keys" else 5.1e-6
            if not (_close(x.t, y.t, t_tol) and _close(x.fov, y.fov) and _pose_close(x.to_se3(a.aspect), y.to_se3(b.aspect))):
                _differ(f"camera.{label}[{i}]", x, y)
    if [lt.id for lt in a.lights] != [lt.id for lt in b.lights]:
        _differ("light ids", [lt.id for lt in a.lights], [lt.id for lt in b.lights])
    for la, lb in zip(a.lights, b.lights):
        same = (
            (la.kind, la.color, la.image) == (lb.kind, lb.color, lb.image)
            and _close(la.intensity, lb.intensity)
            and _close(la.shadow, lb.shadow)
            and _close(la.size, lb.size)
            and all(_close(x, y) for x, y in zip(la.pos, lb.pos))
            and (la.sh_coeffs is None) == (lb.sh_coeffs is None)
            and all(_close(x, y, 2e-6) for x, y in zip(la.sh_coeffs or [], lb.sh_coeffs or []))
        )
        if not same:
            _differ(f"light {la.id}", la, lb)
    if [o.id for o in a.objects] != [o.id for o in b.objects]:
        _differ("object ids", [o.id for o in a.objects], [o.id for o in b.objects])
    grid = [i * 0.5 / a.fps for i in range(int(a.duration_s * a.fps * 2) + 3)]
    for oa, ob in zip(a.objects, b.objects):
        where = f"object {oa.id}"
        for name in ("kind", "visible", "material_mode", "physics", "parent_id", "title_text", "title_color", "time_scale", "time_offset", "_handles"):
            if getattr(oa, name) != getattr(ob, name):
                _differ(f"{where}.{name}", getattr(oa, name), getattr(ob, name))
        for name in ("tall_world", "scale", "opacity", "roughness", "metallic", "emissive", "mass", "restitution", "friction", "title_size"):
            if not _close(getattr(oa, name), getattr(ob, name)):
                _differ(f"{where}.{name}", getattr(oa, name), getattr(ob, name))
        for name in ("mid_world", "bbox_min", "bbox_max"):
            if not all(_close(x, y) for x, y in zip(getattr(oa, name), getattr(ob, name))):
                _differ(f"{where}.{name}", getattr(oa, name), getattr(ob, name))
        ra, rb = _reset_copy(oa), _reset_copy(ob)
        for t in grid:
            if not _pose_close(oa.effective_pose_at(t), ob.effective_pose_at(t)):
                _differ(f"{where}.effective_pose_at({t})", oa.effective_pose_at(t), ob.effective_pose_at(t))
            if not _pose_close(ra.effective_pose_at(t), rb.effective_pose_at(t)):
                _differ(f"{where}.reset_edits().effective_pose_at({t})", ra.effective_pose_at(t), rb.effective_pose_at(t))
        if oa.kind != "title_3d" and not (
            oa.glb_path.is_file() and ob.glb_path.is_file() and oa.content_hash() == ob.content_hash()
        ):
            _differ(f"{where} file", oa.glb_path, ob.glb_path)


def stamp(root: str | Path, *, runtime: bool = False) -> dict[str, tuple[str, int]]:
    """Every file under `root` with its SHA-256 and its modification time: equal stamps mean no
    file was added, removed, changed or written again. `gauged`'s own journal files are left out."""
    out = {}
    for p in sorted(Path(root).rglob("*")):
        if p.is_file() and (runtime or not p.name.startswith(".gauge-runtime")):
            out[str(p.relative_to(root))] = (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
    return out


def asset_names(root: str | Path) -> set[str]:
    assets = Path(root) / "assets"
    return {p.name for p in assets.iterdir()} if assets.is_dir() else set()


# What an object has that a clip has a word for, which a world block therefore never says.
WORLD_FIELDS = (
    "kind", "tall_world", "scale", "opacity", "visible", "material_mode", "physics",
    "title_text", "title_color", "title_size",
)


def clip_line(doc: str, clip_id: str) -> str:
    eid = re.escape(clip_id)
    found = re.search(rf"^\s*(?:visual_mesh|visual_text|sensor) {eid}\b.*$", doc, re.M)
    if found is None:
        found = re.search(rf"^\s*light {eid} kind=\S+ pos=.*$", doc, re.M)
    if found is None:
        found = re.search(rf"^\s*clip {eid} .*$", doc, re.M)
    if found is None:
        raise AssertionError(f"no entity `{clip_id}` in:\n{doc}")
    return found.group(0)


def set_line(doc: str, clip_id: str) -> str:
    """The parameter line for an entity (legacy `set` line under a clip, or Layer-P declaration)."""
    eid = re.escape(clip_id)
    found = re.search(rf"^\s*clip {eid} .*\n\s*(set .*)$", doc, re.M)
    if found is not None:
        return found.group(1)
    return clip_line(doc, clip_id).strip()


def pose_spline_knots(doc: str, obj_id: str) -> list[list[Any]]:
    """Decoded `se3_spline` knots of `annotate gpy_<obj_id>_pose` from a Layer-P document."""
    eid = re.escape(obj_id)
    m = re.search(rf'^\s*annotate gpy_{eid}_pose [^\n]* value="((?:[^"\\]|\\.)*)"', doc, re.M)
    if m is None:
        return []
    val = json.loads(json.loads(f'"{m.group(1)}"'))
    return list(val.get("data") or [])


def keyed_handles(seed: int) -> str:
    """Keyframed cage handles the engine takes, in one of the spellings a document may hold:
    times in frames or seconds, handles by index or by name (one named as an easing is), three or
    six numbers written every way a number can be, and each kind of easing or none."""
    rnd = random.Random(seed)
    seconds = {12: "0.5s", 24: "1s"}
    numbers = ["0", "0.1", "-0.25", ".5", "-0", "1e-3", "10.", "+2"]
    keys = []
    for frame in sorted(rnd.sample(range(25), rnd.randint(1, 4))):
        at = seconds[frame] if frame in seconds and rnd.random() < 0.5 else f"{frame}f"
        handles = ";".join(
            f"{target}:" + ",".join(rnd.choice(numbers) for _ in range(rnd.choice([3, 6])))
            for target in rnd.sample(["0", "1", "2", "handle_1_x", "ease", "hold"], rnd.randint(1, 3))
        )
        keys.append(f"{at}:{handles}" + rnd.choice(["", ":linear", ":hold", ":ease", ":ease-in", ":ease-out", ":0.3,0,0.7,1"]))
    return "{" + " ".join(keys) + "}"


class WorldCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(prefix="gauge_world_test_")
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()

    def need_gauge(self) -> str:
        try:
            return _find_gauge_bin()
        except FileNotFoundError:
            self.skipTest("no `gauge` binary found: set GAUGE_BIN or build one with `cargo build -p gauge-cli`")

    def ask_gauged(self, gauged_bin: str, operation: str, **fields) -> dict:
        """What the `gauged` of this test's folder answers to `operation`, which it must take."""
        endpoint = subprocess.run(
            [gauged_bin, "--dir", str(self.tmp), "--endpoint"], capture_output=True, text=True, check=True
        ).stdout.strip()
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as link:
            link.settimeout(60)
            link.connect(endpoint)
            request = {"protocolVersion": 1, "id": operation, "operation": operation, **fields}
            link.sendall((json.dumps(request) + "\n").encode("utf-8"))
            reply = b""
            while not reply.endswith(b"\n"):
                chunk = link.recv(65536)
                if not chunk:
                    break
                reply += chunk
        answer = json.loads(reply)
        self.assertTrue(answer.get("ok"), f"gauged refused `{operation}`: {answer}")
        return answer

    def need_gauged(self) -> tuple[str, str]:
        gauge_bin = self.need_gauge()
        if not hasattr(socket, "AF_UNIX"):
            self.skipTest("this test talks to `gauged` over a Unix socket, which this platform lacks")
        named = os.environ.get("GAUGED_BIN")
        beside = Path(gauge_bin).with_name("gauged" + Path(gauge_bin).suffix)
        gauged_bin = named if named and Path(named).is_file() else str(beside) if beside.is_file() else None
        if gauged_bin is None:
            self.skipTest("no `gauged` binary found: set GAUGED_BIN or build one with `cargo build -p gauged`")
        # A daemon started for a test leaves when its folder is removed; this bounds it anyway.
        patch = mock.patch.dict(os.environ, {"GAUGED_IDLE_TIMEOUT": "120"})
        patch.start()
        self.addCleanup(patch.stop)
        return gauge_bin, gauged_bin

    def gauge(self, *args: str, input_text: str | None = None) -> str:
        proc = subprocess.run([self.need_gauge(), *args], input=input_text, capture_output=True, text=True)
        if proc.returncode != 0:
            self.fail(f"`gauge {' '.join(args)}` failed ({proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
        return proc.stdout


# -- the saved form --------------------------------------------------------------------------------


class SavedForm(WorldCase):
    def test_save_writes_project_gauge_and_glbs_named_by_the_sha256_of_their_bytes_and_nothing_else(self):
        w = full_world(self.tmp)
        self.assertEqual(w.save(), self.tmp / "project.gauge")
        files = sorted(stamp(self.tmp))
        self.assertEqual(files[-1], "project.gauge")
        self.assertFalse([f for f in files if f.endswith(LEGACY_SUFFIXES)], "a legacy sidecar was written")
        owners = []
        for rel in files[:-1]:
            named = re.fullmatch(r"assets/(\w+)_([0-9a-f]{12})\.glb", rel)
            self.assertIsNotNone(named, f"unexpected file `{rel}`")
            self.assertEqual(named.group(2), hashlib.sha256((self.tmp / rel).read_bytes()).hexdigest()[:12], rel)
            owners.append(named.group(1))
        # One file per mesh object (the title has none). What no clip can say is the sequence's
        # world block, in the document itself.
        self.assertEqual(sorted(owners), ["actor", "ghost", "lost", "prop", "stage"])
        doc = (self.tmp / "project.gauge").read_text(encoding="utf-8")
        for obj in w.objects:
            if obj.kind != "title_3d":
                self.assertEqual(obj.glb_path.name, f"{obj.id}_{obj.content_hash()}.glb")
                self.assertIn(f'asset="assets/{obj.glb_path.name}"', doc)
        # The model made elsewhere is copied in, byte for byte.
        self.assertEqual(w.obj("actor").glb_path.read_bytes(), made_elsewhere(2).read_bytes())
        self.assertIn("enabled=false", clip_line(doc, "ghost"))
        self.assertRegex(doc, r"\nsequence main [^\n]*\n  world[^\n]*\n    ")
        self.assertNotIn("world_meta", doc)
        self.assertNotIn("  track ", doc)
        self.assertNotIn("enabled=false", clip_line(doc, "actor"))

    def test_what_a_clip_declares_never_writes_a_glb_and_a_new_model_gets_a_new_name(self):
        """An object `.glb` is immutable: a clip-level edit leaves every one alone, and a new
        model for an object is written under a new name beside the old file."""
        w = full_world(self.tmp)
        w.save()
        before = {k: v for k, v in stamp(self.tmp).items() if not k.startswith("assets/world_") and k != "project.gauge"}
        actor, stage = w.obj("actor"), w.obj("stage")
        actor.offset_se3(dx=0.2, ry=30.0).set_material_mode("relightable_pbr", roughness=0.3).set_scale(1.5)
        actor.set_collider("dynamic", mass=2.0)
        actor.opacity = 0.5
        actor.parent_to("stage").hide()
        stage.retime(2.0, 0.1).set_material_mode("relightable_pbr")
        w.camera.compose_delta(orbit_yaw=5.0)
        w.save()
        after = {k: v for k, v in stamp(self.tmp).items() if not k.startswith("assets/world_") and k != "project.gauge"}
        self.assertEqual(after, before)

        old_name = stage.glb_path.name
        w.add_scene3d("stage", made_elsewhere(5), pos=(0.0, 0.0, 0.6), height=0.6)
        w.save()
        self.assertNotEqual(w.obj("stage").glb_path.name, old_name)
        now = stamp(self.tmp)
        self.assertEqual(now[f"assets/{old_name}"], before[f"assets/{old_name}"])
        self.assertIn(f"assets/{w.obj('stage').glb_path.name}", now)
        self.assertEqual({k: v for k, v in now.items() if k in before}, before)

    def test_the_anchor_id_is_reserved(self):
        w = World(frame="legacy_y_down", out_dir=self.tmp)
        with self.assertRaisesRegex(ValueError, "world_meta"):
            w.add_title("world_meta", "no")
        with self.assertRaisesRegex(ValueError, "world_meta"):
            w.add_scene3d("world_meta", triangle())
        self.assertEqual(w.objects, [])


# -- the seven invariants --------------------------------------------------------------------------


class Invariants(WorldCase):
    def test_i1_save_load_save_changes_no_hash_no_name_no_byte_and_writes_nothing(self):
        """I1: save -> load -> save leaves every object's `content_hash()`, every `.glb` name and
        every `.glb` byte unchanged, and the second save writes no file."""
        for case, build in enumerate([full_world, *(lambda d, s=s: random_world(s, d) for s in (3, 17, 58, 101))]):
            with self.subTest(case=case):
                root = self.tmp / f"w{case}"
                a = build(root)
                a.save()
                first = stamp(root)
                b = World.load(root)
                for obj in a.objects:
                    if obj.kind != "title_3d":
                        self.assertEqual(b.obj(obj.id).content_hash(), obj.content_hash(), obj.id)
                        self.assertEqual(b.obj(obj.id).glb_path, obj.glb_path, obj.id)
                b.save()
                self.assertEqual(stamp(root), first)
                World.load(root).save()
                self.assertEqual(stamp(root), first)

    def test_i2_worlds_without_any_object_glb_round_trip(self):
        """I2: an empty world and a titles-only world, with a camera delta, come back whole, and
        no object `.glb` is written for them."""

        def empty(root: Path) -> World:
            return World(frame="legacy_y_down", size=(320, 180), fps=24.0, duration_s=1.5, out_dir=root)

        def empty_with_camera(root: Path) -> World:
            w = empty(root)
            w.camera = WorldCamera([CameraKey(t=0.0, z=-2.0, pan=10.0), CameraKey(t=1.0, x=0.2, z=-1.8, fov=50.0)], aspect=w.aspect)
            w.camera.compose_delta(dx=0.1, orbit_yaw=15.0, fov_delta=-3.0)
            return w

        def titles_only(root: Path) -> World:
            w = empty_with_camera(root)
            w.add_title("t_shown", 'Say "hi" #1', pos=(0.1, -0.2, 0.3), rot=(0, 20, 0), size=0.09, color="#12ab9f")
            w.add_title("t_hidden", "Hidden", pos=(-0.2, 0.1, 0.0)).hide()
            w.obj("t_shown").offset_se3(dx=0.05, ry=10.0)
            return w

        for build, anchored in ((empty, False), (empty_with_camera, True), (titles_only, True)):
            with self.subTest(world=build.__name__):
                root = self.tmp / build.__name__
                a = build(root)
                a.save()
                self.assertEqual(asset_names(root), set())
                doc = (root / "project.gauge").read_text(encoding="utf-8")
                self.assertNotIn("  track ", doc)
                self.assertEqual(bool(re.search(r"^    (?:camera|object)\b", doc, re.M)), anchored, doc)
                b = World.load(root)
                assert_worlds_equal(a, b)
                first = stamp(root)
                b.save()
                self.assertEqual(stamp(root), first)
        hidden = World.load(self.tmp / "titles_only").obj("t_hidden")
        self.assertFalse(hidden.visible)
        self.assertEqual(hidden.title_text, "Hidden")
        self.assertIn("enabled=false", clip_line((self.tmp / "titles_only" / "project.gauge").read_text(), "t_hidden"))

    def test_i2_a_hidden_object_keeps_its_clip_switched_off_and_all_of_its_content(self):
        """I2: `visible=False` is the clip's `enabled=false`: the object, its `.glb` and its edits
        are all still there, and showing it again is one clip parameter."""
        a = World(frame="legacy_y_down", size=(640, 360), fps=30.0, duration_s=1.0, out_dir=self.tmp)
        ghost = a.add_scene3d("ghost", made_elsewhere(4), pos=(0.3, -0.1, 0.2), height=0.4)
        ghost.base_track = moving_base(ghost.mid_world)
        ghost.offset_se3(dx=0.1, ry=25.0).hide()
        a.add_scene3d("prop", triangle(), pos=(0.1, 0.0, 0.2), parent=ghost).hide()
        a.save()
        doc = (self.tmp / "project.gauge").read_text(encoding="utf-8")
        self.assertIn("enabled=false", clip_line(doc, "ghost"))
        self.assertIn("enabled=false", clip_line(doc, "prop"))
        self.assertTrue(ghost.glb_path.is_file())

        b = World.load(self.tmp)
        self.assertEqual([(o.id, o.visible) for o in b.objects], [("ghost", False), ("prop", False)])
        assert_worlds_equal(a, b)
        object_files = {k: v for k, v in stamp(self.tmp).items() if re.match(r"assets/(ghost|prop)_", k)}
        self.assertEqual(len(object_files), 2)
        b.obj("ghost").show()
        b.save()
        self.assertEqual({k: v for k, v in stamp(self.tmp).items() if re.match(r"assets/(ghost|prop)_", k)}, object_files)
        self.assertNotIn("enabled=false", clip_line((self.tmp / "project.gauge").read_text(encoding="utf-8"), "ghost"))
        a.obj("ghost").show()
        assert_worlds_equal(a, World.load(self.tmp))

    def test_i3_pbr_scalars_survive_unlit_toggles_across_save_and_load(self):
        """I3: `roughness`, `metallic` and `emissive`, set in either material mode, come back
        after save -> load and a switch to `relightable_pbr`, and no switch writes a `.glb`."""
        a = World(frame="legacy_y_down", size=(320, 180), fps=24.0, duration_s=1.0, out_dir=self.tmp)
        a.add_scene3d("was_pbr", triangle(), pos=(0.1, 0.0, 0.3)).set_material_mode(
            "relightable_pbr", roughness=0.37, metallic=0.81, emissive=1.25
        )
        a.obj("was_pbr").set_material_mode("unlit_footage")
        a.add_scene3d("set_unlit", triangle(), pos=(-0.1, 0.0, 0.3)).set_material_mode(
            "unlit_footage", roughness=0.2, metallic=0.3, emissive=0.4
        )
        a.add_scene3d("plain", triangle(), pos=(0.0, 0.1, 0.3)).set_material_mode("unlit_footage")
        a.save()
        names = asset_names(self.tmp)
        doc = (self.tmp / "project.gauge").read_text(encoding="utf-8")
        # An unlit visual_mesh does not say them: only the sequence's world can.
        self.assertNotIn("roughness", "\n".join(line for line in doc.splitlines() if line.lstrip().startswith("visual_mesh ")))
        self.assertIn("has emissive=1.25 metallic=0.81 roughness=0.37", doc)

        b = World.load(self.tmp)
        assert_worlds_equal(a, b)
        want = {"was_pbr": (0.37, 0.81, 1.25), "set_unlit": (0.2, 0.3, 0.4), "plain": (None, None, 0.0)}
        for oid, scalars in want.items():
            obj = b.obj(oid)
            self.assertEqual(obj.material_mode, "unlit_footage")
            self.assertEqual((obj.roughness, obj.metallic, obj.emissive), scalars, oid)
            obj.set_material_mode("relightable_pbr")
        b.save()
        self.assertEqual({n for n in asset_names(self.tmp) if not n.startswith("world_")}, {n for n in names if not n.startswith("world_")})
        doc = (self.tmp / "project.gauge").read_text(encoding="utf-8")
        self.assertRegex(doc, r"visual_mesh was_pbr [^\n]*unlit=false[^\n]*roughness=0\.37 metallic=0\.81 emissive=1\.25")
        c = World.load(self.tmp)
        for oid, scalars in want.items():
            self.assertEqual((c.obj(oid).material_mode, c.obj(oid).roughness, c.obj(oid).metallic, c.obj(oid).emissive), ("relightable_pbr", *scalars))
            c.obj(oid).set_material_mode("unlit_footage")
        c.save()
        d = World.load(self.tmp)
        for oid, scalars in want.items():
            self.assertEqual((d.obj(oid).material_mode, d.obj(oid).roughness, d.obj(oid).metallic, d.obj(oid).emissive), ("unlit_footage", *scalars))

    def test_i4_duration_and_clip_dur_do_not_drift_over_five_round_trips(self):
        """I4: `duration_s` is the same float and every output cut's `dur` the same text after five
        consecutive save -> load round trips, at any frame rate and any length."""
        cases = [(30.0, 2.0), (29.97, 1.234567), (23.976, 0.5), (24.0, 1 / 3), (60.0, 2.0000001), (25.0, 0.04), (30.0, 10 / 3), (59.94, 7.77), (30.0, 0.049)]
        for fps, duration in cases:
            with self.subTest(fps=fps, duration=duration):
                root = self.tmp / f"{fps}_{duration}"
                w = World(frame="legacy_y_down", size=(320, 180), fps=fps, duration_s=duration, out_dir=root)
                w.add_title("t", "T")
                w.add_scene3d("p", triangle(), pos=(0.1, 0.0, 0.3))
                w.add_light("l", kind="point", pos=(0.0, -0.5, -0.5))
                first_duration = w.duration_s
                w.save()
                doc = (root / "project.gauge").read_text(encoding="utf-8")
                first_durs = re.findall(r"^\s*cut [^\n]* dur=(\S+)", doc, re.M)
                self.assertEqual(len(first_durs), len(re.findall(r"^\s*cut ", doc, re.M)))
                self.assertGreaterEqual(len(first_durs), 1)
                # One whole frame more than the world is long, so its last moment renders.
                n_frames = int(first_duration * fps + 0.5) + 1
                self.assertEqual(set(first_durs), {str(int(round(n_frames * 705_600_000.0 / fps)))})
                for trip in range(5):
                    w = World.load(root)
                    self.assertEqual((w.duration_s, w.fps), (first_duration, fps), f"round trip {trip}")
                    w.save()
                    durs = re.findall(r"^\s*cut [^\n]* dur=(\S+)", (root / "project.gauge").read_text(encoding="utf-8"), re.M)
                    self.assertEqual(durs, first_durs, f"round trip {trip}")

    def test_i5_resets_after_a_load_restore_what_they_restored_before_the_save(self):
        """I5: on a loaded world, `reset_edits()` and `camera.reset_delta()` give the base track,
        the base camera keys and the clip's handles (none) they gave before the world was saved."""

        def edited(root: Path) -> World:
            w = full_world(root)
            w.obj("stage").offset_se3(dx=0.04, rz=20.0, at=1.0)
            w.obj("actor").offset_se3(dz=0.1, rx=8.0, at=1.0)
            w.obj("ghost").retime(2.0, 0.1).set_pose(0.2, 0.1, 0.4, ry=40.0)
            w.obj("prop").set_pose(0.5, 0.2, -0.1, rx=15.0, at=0.5)
            w.obj("lost").offset_se3(dy=0.2)
            w.obj("ttl").offset_se3(dx=-0.1, ry=30.0)
            return w

        edited(self.tmp / "saved").save()
        before, after = edited(self.tmp / "never_saved"), World.load(self.tmp / "saved")
        assert_worlds_equal(before, after)
        untouched = full_world(self.tmp / "untouched")
        for w in (before, after):
            for obj in w.objects:
                obj.reset_edits()
            w.camera.reset_delta()
        assert_worlds_equal(before, after)
        for obj in after.objects:
            source = untouched.obj(obj.id)
            self.assertTrue(all(d.is_identity() for _, d in obj.delta_track), obj.id)
            self.assertIsNone(obj._handles, obj.id)
            self.assertEqual(len(obj.base_track), len(source.base_track), obj.id)
            for (t1, p1), (t2, p2) in zip(obj.base_track, source.base_track):
                self.assertEqual(t1, t2, obj.id)
                self.assertTrue(_pose_close(p1, p2, 1e-5), f"{obj.id} base at {t1}")
        self.assertFalse(after.camera.delta_applied)
        self.assertEqual(len(after.camera.keys), 3)
        for got, base in zip(after.camera.keys, [CameraKey(t=0.0, z=-2.4, fov=40.0), CameraKey(t=1.0, x=0.1, y=-0.05, z=-2.3, pan=4.0, tilt=-2.0, fov=42.0), CameraKey(t=2.0, x=0.2, y=-0.05, z=-2.2, pan=9.0, tilt=-3.0, roll=1.0, fov=44.0)]):
            self.assertEqual(got.t, base.t)
            for name in ("x", "y", "z", "pan", "tilt", "roll", "fov"):
                self.assertAlmostEqual(getattr(got, name), getattr(base, name), places=5, msg=name)

    def test_i6_a_dry_run_writes_no_file(self):
        """I6: `stage_proposal(dry_run=True)` writes nothing anywhere under the world directory,
        whether or not the world was saved before, and names the files a real run would write."""
        self.need_gauge()
        fresh = full_world(self.tmp / "fresh")
        # `add_scene3d` has put the `.glb`s of its `Scene3D`s there already; nothing else is, and
        # nothing else comes.
        before = stamp(self.tmp / "fresh", runtime=True)
        self.assertEqual(sorted(n.split("_")[0] for n in before), ["assets/ghost", "assets/lost", "assets/prop", "assets/stage"])
        out = fresh.stage_proposal(dry_run=True)
        self.assertEqual(stamp(self.tmp / "fresh", runtime=True), before)
        self.assertEqual((out["ok"], out["mode"], out["dry_run"]), (True, "proposal_dry_run", True))
        self.assertEqual(sorted(n.split("_")[0] for n in out["new_assets"]), ["assets/actor"])
        self.assertIn("visual_mesh actor", out["diff"])
        empty = World(frame="legacy_y_down", out_dir=self.tmp / "empty")
        empty.add_title("t", "T")
        self.assertEqual(empty.stage_proposal(dry_run=True)["new_assets"], [])
        self.assertEqual(list((self.tmp / "empty").iterdir()), [])

        saved = full_world(self.tmp / "saved")
        saved.save()
        before = stamp(self.tmp / "saved", runtime=True)
        saved.add_scene3d("stage", made_elsewhere(4), pos=(0.0, 0.0, 0.6), height=0.6)  # a new model: a new `.glb`
        saved.obj("ttl").offset_se3(dx=0.1)  # an edit to an object without a `.glb`: no file
        out = saved.stage_proposal(dry_run=True)
        self.assertEqual(stamp(self.tmp / "saved", runtime=True), before)
        self.assertEqual(sorted(n.split("_")[0] for n in out["new_assets"]), ["assets/stage"])
        self.assertFalse([n for n in out["new_assets"] if (self.tmp / "saved" / n).exists()])
        self.assertIn("stage", out["diff"])
        # The dry run did not settle anything in the world either: a real save still writes them.
        saved.save()
        self.assertTrue(all((self.tmp / "saved" / n).is_file() for n in out["new_assets"]))

    def test_i6_stage_then_reject_leaves_the_directory_as_it_was(self):
        """I6: after `stage_proposal` -> `discard_proposal`, the directory holds exactly the
        files it held before, `project.gauge` byte for byte, and loads as the pre-proposal world."""
        gauge_bin, gauged_bin = self.need_gauged()
        w = full_world(self.tmp)
        w.save()
        # `gauged` writes the document in its own spelling when it first takes the folder.
        self.gauge("--dir", str(self.tmp), "--gauged", gauged_bin, "proposals")
        before_world = World.load(self.tmp)
        before = stamp(self.tmp)

        edited = World.load(self.tmp)
        edited.add_scene3d("stage", made_elsewhere(4), pos=(0.0, 0.0, 0.6), height=0.6)  # a new object `.glb`
        edited.obj("ttl").offset_se3(dx=0.1)  # a new world block, and no file
        edited.obj("actor").offset_se3(dx=0.2)
        edited.camera.compose_delta(orbit_yaw=4.0)
        staged = edited.stage_proposal(gauged=gauged_bin)
        self.assertEqual((staged["ok"], staged["mode"], staged["status"]), (True, "proposal", "awaiting_review"))
        self.assertEqual(sorted(n.split("_")[0] for n in staged["new_assets"]), ["assets/stage"])
        during = stamp(self.tmp)
        self.assertEqual(during["project.gauge"], before["project.gauge"])
        self.assertEqual(sorted(set(during) - set(before)), sorted(staged["new_assets"]))
        assert_worlds_equal(before_world, World.load(self.tmp))

        gone = edited.discard_proposal(staged["proposalId"], gauged=gauged_bin)
        self.assertEqual(gone, {"rejected": staged["proposalId"], "removed": staged["new_assets"], "kept": []})
        self.assertEqual(stamp(self.tmp), before)
        assert_worlds_equal(before_world, World.load(self.tmp))
        self.assertNotIn("proposal-", self.gauge("--dir", str(self.tmp), "--gauged", gauged_bin, "proposals"))

    def test_i6_a_file_another_waiting_proposal_names_is_never_removed(self):
        """I6: rejecting a proposal removes only files nothing else names: one that a proposal
        still waiting also names stays."""
        gauge_bin, gauged_bin = self.need_gauged()
        w = full_world(self.tmp)
        w.save()
        first = World.load(self.tmp)
        first.add_scene3d("stage", made_elsewhere(4), pos=(0.0, 0.0, 0.6), height=0.6)
        one = first.stage_proposal(gauged=gauged_bin, author="one")
        second = World.load(self.tmp)
        second.add_scene3d("stage", made_elsewhere(4), pos=(0.0, 0.0, 0.6), height=0.6)
        second.obj("actor").offset_se3(dx=0.1)
        two = second.stage_proposal(gauged=gauged_bin, author="two")
        shared = [n for n in one["new_assets"] if n.startswith("assets/stage_")]
        self.assertEqual(len(shared), 1)
        self.assertEqual(two["new_assets"], [])  # the first proposal already wrote the file both name

        gone = first.discard_proposal(one["proposalId"], gauged=gauged_bin)
        self.assertEqual((gone["removed"], gone["kept"]), ([], shared))
        self.assertTrue((self.tmp / shared[0]).is_file())
        self.gauge("--dir", str(self.tmp), "--gauged", gauged_bin, "accept", two["proposalId"], "--yes")
        assert_worlds_equal(second, World.load(self.tmp))

    def test_i6_accept_then_undo_and_redo_find_every_glb_they_need(self):
        """I6: an accepted proposal's files are never removed, so after an undo the world loads
        as the pre-proposal world from the old `.glb`s, and after a redo as the edited one. The
        engine takes each document, and draws the edit only while it is accepted."""
        gauge_bin, gauged_bin = self.need_gauged()
        ask = functools.partial(self.ask_gauged, gauged_bin)

        w = full_world(self.tmp)
        w.save()
        self.gauge("--dir", str(self.tmp), "--gauged", gauged_bin, "proposals")
        before_world = World.load(self.tmp)
        before = stamp(self.tmp)

        def drawn(name: str) -> bytes:
            self.assertTrue(json.loads(self.gauge("check", str(self.tmp)))["ok"])
            picture = self.tmp.with_name(f"{self.tmp.name}_{name}.png")
            self.addCleanup(picture.unlink, missing_ok=True)
            self.gauge("frame", str(self.tmp / "project.gauge"), "--at", "15f", "--out", str(picture))
            return picture.read_bytes()

        as_it_was = drawn("before")
        edited = World.load(self.tmp)
        edited.add_scene3d("stage", made_elsewhere(4), pos=(0.0, 0.0, 0.6), height=0.6)
        edited.obj("actor").offset_se3(dx=0.2)
        staged = edited.stage_proposal(gauged=gauged_bin)
        self.gauge("--dir", str(self.tmp), "--gauged", gauged_bin, "accept", staged["proposalId"], "--yes")
        assert_worlds_equal(edited, World.load(self.tmp))
        as_edited = drawn("accepted")
        self.assertNotEqual(as_edited, as_it_was, "the accepted edit does not show in the frame")

        with self.assertRaises(RuntimeError):
            edited.discard_proposal(staged["proposalId"], gauged=gauged_bin)
        self.assertTrue(all((self.tmp / n).is_file() for n in staged["new_assets"]))

        revision = ask("get_state")["state"]["revision"]
        undone = ask("undo", actor="ui", idempotencyKey="undo-1", baseRevision=revision)
        assert_worlds_equal(before_world, World.load(self.tmp))
        self.assertEqual(drawn("undone"), as_it_was)
        now = stamp(self.tmp)
        self.assertEqual({k: v for k, v in now.items() if k in before and k != "project.gauge"}, {k: v for k, v in before.items() if k != "project.gauge"})
        self.assertTrue(all(n in now for n in staged["new_assets"]))

        ask("redo", actor="ui", idempotencyKey="redo-1", baseRevision=undone["state"]["revision"])
        assert_worlds_equal(edited, World.load(self.tmp))
        self.assertEqual(drawn("redone"), as_edited)

    def test_a_world_built_again_writes_the_lights_it_brings_over_the_ones_it_brought(self):
        """A script that builds its world afresh on every run and saves it into a document that
        holds more than the world: the lights the SDK brings for a relightable object are the
        same clips each time, not more of them."""
        self.need_gauge()

        def build() -> World:
            w = World(frame="legacy_y_down", size=(320, 180), fps=24.0, duration_s=1.0, out_dir=self.tmp)
            w.add_scene3d("m", triangle(), pos=(0.3, -0.1, 0.2)).set_material_mode("relightable_pbr", roughness=0.4)
            return w

        doc_path = build().save()
        first = doc_path.read_text(encoding="utf-8")
        note = '  track T9 video\n    clip note gen=title@1 at=0f dur=24f\n      set text="hi"\n'
        doc_path.write_text(first.rstrip("\n") + "\n" + note, encoding="utf-8")
        for _ in range(3):
            build().save()
        doc = doc_path.read_text(encoding="utf-8")
        self.assertIn("clip note ", doc)
        self.assertEqual(doc.count("gen=light"), first.count("gen=light"))
        self.assertEqual(World.load(self.tmp).lights, [])

    def test_an_edit_that_brings_its_own_light_stages_again_after_it_was_undone(self):
        """Making an object relightable in a world with no light has the SDK write a light under
        an id of its choosing. Undoing the accepted proposal deletes that clip, and a document
        never gives a deleted id out again: staging the same edit once more still works, the
        accepted world loads as the edited one with no light of its own, and the engine's sheet
        is the SDK's."""
        gauge_bin, gauged_bin = self.need_gauged()
        ask = functools.partial(self.ask_gauged, gauged_bin)

        w = World(frame="legacy_y_down", size=(320, 180), fps=24.0, duration_s=1.0, out_dir=self.tmp)
        w.add_scene3d("m", triangle(), pos=(0.3, -0.1, 0.2)).set_material_mode("unlit_footage")
        w.save()
        self.gauge("--dir", str(self.tmp), "--gauged", gauged_bin, "proposals")
        unlit = World.load(self.tmp)

        def stage_and_accept() -> World:
            edited = World.load(self.tmp)
            edited.obj("m").set_material_mode("relightable_pbr", roughness=0.4, metallic=0.2)
            staged = edited.stage_proposal(gauged=gauged_bin)
            self.gauge("--dir", str(self.tmp), "--gauged", gauged_bin, "accept", staged["proposalId"], "--yes")
            return edited

        edited = stage_and_accept()
        self.assertGreater(len(re.findall(r"^\s*light \S+ kind=\S+ pos=", (self.tmp / "project.gauge").read_text(encoding="utf-8"), re.M)), 0)
        ask("undo", actor="ui", idempotencyKey="undo-1", baseRevision=ask("get_state")["state"]["revision"])
        assert_worlds_equal(unlit, World.load(self.tmp))

        again = stage_and_accept()
        assert_worlds_equal(edited, again)
        loaded = World.load(self.tmp)
        assert_worlds_equal(edited, loaded)
        self.assertEqual(loaded.lights, [])
        sheet = _normal_zeros(json.loads(self.gauge("world", "sheet", str(self.tmp))))
        self.assertEqual(sheet, _normal_zeros(loaded.matrix_sheet()))
        self.assertEqual(sheet["lights"], [])
        first = stamp(self.tmp)
        loaded.save()
        self.assertEqual(stamp(self.tmp), first)
        # A light the SDK wrote is the world's own once the document changes it, however
        # little: both sheets then list it.
        changed = self.tmp.with_name(self.tmp.name + "_changed")
        shutil.copytree(self.tmp, changed, ignore=shutil.ignore_patterns(".gauge*"))
        self.addCleanup(shutil.rmtree, changed, True)
        lines = (changed / "project.gauge").read_text(encoding="utf-8").split("\n")
        # The physics light line, not what the world metadata says the SDK wrote it as.
        said = [i for i, line in enumerate(lines) if line.lstrip().startswith("light ") and "pos=" in line and "intensity=1.1 " in line]
        self.assertEqual(len(said), 1)
        lines[said[0]] = lines[said[0]].replace("intensity=1.1 ", "intensity=1.1004 ")
        (changed / "project.gauge").write_text("\n".join(lines), encoding="utf-8")
        lit = World.load(changed)
        self.assertEqual(len(lit.lights), 2)
        self.assertEqual(
            _normal_zeros(json.loads(self.gauge("world", "sheet", str(changed)))), _normal_zeros(lit.matrix_sheet())
        )
        # Drawn unlit again the world needs no light: the SDK removes its auto lights, and neither sheet lists them.
        loaded.obj("m").set_material_mode("unlit_footage")
        loaded.save()
        self.assertEqual(len(re.findall(r"^\s*light \S+ kind=\S+ pos=", (self.tmp / "project.gauge").read_text(encoding="utf-8"), re.M)), 0)
        sheet = _normal_zeros(json.loads(self.gauge("world", "sheet", str(self.tmp))))
        self.assertEqual(sheet, _normal_zeros(World.load(self.tmp).matrix_sheet()))
        self.assertEqual(sheet["lights"], [])


# -- a world saved before its document held it ------------------------------------------------------


class WorldJsonOfBefore(WorldCase):
    def test_a_folder_with_no_world_says_what_it_looked_for(self):
        """With no `project.gauge`, `load` raises `FileNotFoundError` naming it."""
        for missing in (self.tmp, self.tmp / "nowhere"):
            with self.assertRaises(FileNotFoundError) as caught:
                World.load(missing)
            self.assertIn("project.gauge", str(caught.exception))
            self.assertNotIn("world.json", str(caught.exception))

    def test_a_world_json_is_not_read_and_the_refusal_says_what_to_do_with_it(self):
        """A `world.json` manifest is what a world was saved as before its document held it.
        It is not read, by its folder or by its own name, and nothing of it is touched; a
        document beside it is the world, whatever the manifest says."""
        manifest = self.tmp / "world.json"
        manifest.write_text('{"schema":"gauge.world.v1","size":[320,180],"camera":{},"objects":[]}', encoding="utf-8")
        for asked in (self.tmp, manifest):
            with self.assertRaisesRegex(FileNotFoundError, r"world\.json.*no longer read"):
                World.load(asked)
        # A path that is not there says nothing of the manifest beside it.
        with self.assertRaises(FileNotFoundError) as caught:
            World.load(self.tmp / "typo")
        self.assertNotIn("world.json", str(caught.exception))
        self.assertEqual(sorted(f.name for f in self.tmp.iterdir()), ["world.json"])

        self.need_gauge()
        saved = World(frame="legacy_y_down", size=(320, 180), fps=24.0, duration_s=1.0, out_dir=self.tmp)
        saved.add_title("ttl", "Hi")
        saved.save()
        self.assertTrue(manifest.is_file())
        self.assertEqual([o.id for o in World.load(self.tmp).objects], ["ttl"])
        # Nor is a manifest taken as the place of a world read from a document: a folder is,
        # there yet or not.
        with self.assertRaisesRegex(FileNotFoundError, r"world\.json.*no longer read"):
            World.from_project(self.tmp, world_dir=manifest)
        self.assertEqual(World.from_project(self.tmp, world_dir=self.tmp / "new").out_dir, self.tmp / "new")

    def test_an_object_an_earlier_gauge_made_from_footage_is_refused_not_read_as_authored(self):
        """A world an earlier Gauge saved with an object made from footage (its `.glb` names
        itself `gauge.world.object.v1`) is refused with what to do, not loaded as if it were
        authored, which would quietly drop the track it was solved on."""
        self.need_gauge()
        world = World(frame="legacy_y_down", size=(320, 180), fps=24.0, duration_s=1.0, out_dir=self.tmp)
        world.add_scene3d("layer", triangle(), pos=(0.0, 0.0, 1.0), height=0.3)
        world.save()
        World.load(self.tmp)
        # The same file as an earlier Gauge wrote an object it made from footage.
        (glb,) = [p for p in (self.tmp / "assets").glob("layer_*.glb")]
        made = Scene3D("layer", asset_extras={"gauge": {"schema": "gauge.world.object.v1", "kind": "video_layer"}})
        made.box(size=(0.3, 0.3, 0.3))
        made.save(glb)
        with self.assertRaisesRegex(ValueError, r"`layer` is an object an earlier Gauge made from footage"):
            World.load(self.tmp)


# -- round trips -----------------------------------------------------------------------------------


def _world_set_script(doc: str, seq: str = "main") -> str:
    """Convert the `world` block in `doc` into a `use <seq> / world set ...` edit script."""
    m = re.search(r"(?m)^  world([^\n]*\n(?:    [^\n]*\n)*)", doc)
    if m is None:
        raise AssertionError(f"no world block in:\n{doc}")
    lines = m.group(0).splitlines()
    return f"use {seq}\n" + lines[0][2:].replace("world", "world set", 1) + "\n" + "\n".join(l[2:] for l in lines[1:]) + "\n"


def carried_world(out_dir: Path) -> tuple[World, WorldObject]:
    """A world at 10 fps with a mesh `c` on a scaled, moving parent `p`, keyed off its parent's
    keys and eased, which the SDK writes keyed on every frame of a stretch; and `c`."""
    world = World(frame="legacy_y_down", size=(320, 180), fps=10, duration_s=2.0, out_dir=out_dir)
    box = Scene3D("box")
    box.box((0.3, 0.3, 0.3))
    parent = world.add_scene3d("p", box, height=0.2).set_scale(1.3)
    child = world.add_scene3d("c", box, height=0.1, parent=parent)
    for t, x, turn in ((0.0, -0.2, 0.0), (1.0, 0.1, 40.0), (2.0, 0.3, 90.0)):
        parent.set_pose(x, 0.0, 0.2, rx=turn / 2, ry=turn, rz=turn, at=t)
    for t in (0.0, 0.5, 2.0):
        there = parent.effective_pose_at(t) @ SE3.from_gauge_euler_deg(10.0 + 20.0 * t, 20.0, 30.0, (0.1, 0.0, 0.0))
        rx, ry, rz = there.to_gauge_euler_deg()
        child.set_pose(*there.t, rx=rx, ry=ry, rz=rz, at=t)
    child._pose_easing = {0: {"x": "ease-in"}, 5: {"x": "ease-out"}}
    return world, child


class RoundTrips(WorldCase):
    def test_a_carried_object_keyed_between_its_keys_comes_back_as_it_was(self):
        """A mesh on a moving parent, keyed off its parent's keys and eased, is written keyed on
        every frame where the engine would otherwise carry it elsewhere than the world has it:
        loading that and saving it, or reading it into the world that wrote it and saving that,
        writes the same document, and the world keeps its own keys and easing."""
        world, child = carried_world(self.tmp / "w")
        world.save()
        doc = world.out_dir / "project.gauge"
        first = doc.read_text(encoding="utf-8")
        self.assertGreater(len(pose_spline_knots(first, "c")), 10, "the carried mesh is keyed between its keys")
        loaded = World.load(world.out_dir)
        assert_worlds_equal(world, loaded)
        got = loaded._objects["c"]
        self.assertEqual(got._pose_easing, child._pose_easing)
        self.assertEqual([t for t, _ in got.delta_track], [t for t, _ in child.delta_track])
        loaded.save()
        self.assertEqual(doc.read_text(encoding="utf-8"), first)
        world.sync_from_project(doc)
        self.assertEqual(child._pose_easing, {0: {"x": "ease-in"}, 5: {"x": "ease-out"}})
        self.assertEqual(len(child.delta_track), 3)

    def test_an_edit_script_that_moves_a_carried_object_on_a_frame_keyed_for_its_parent_is_saved(self):
        """An edit script that moves a carried mesh on a frame the SDK keyed only because its
        parent carries it is an edit: the next save writes the script's pose there and every
        other key as it was. A script that sets the pose as it was changes nothing."""
        self.need_gauge()
        world, _ = carried_world(self.tmp / "w")
        doc = world.save()
        first = doc.read_text(encoding="utf-8")
        knots = pose_spline_knots(first, "c")
        self.assertGreater(len(knots), 3)
        script = self.tmp / "edit.gauge"
        script.write_text(_world_set_script(first), encoding="utf-8")
        world.sync_from_project(script)
        world.save()
        self.assertEqual(doc.read_text(encoding="utf-8"), first)

        mid_i = len(knots) // 2
        mid_t, mid_pose = knots[mid_i]
        was_x = mid_pose["pos"][0]
        moved_x = round(float(was_x) + 0.05, 6)
        moved_knots = [
            [t, {"pos": [moved_x, p["pos"][1], p["pos"][2]], "q_wxyz": list(p["q_wxyz"])} if i == mid_i else p]
            for i, (t, p) in enumerate(knots)
        ]
        moved_val = json.dumps({"kind": "se3_spline", "data": moved_knots}, separators=(",", ":"), sort_keys=True)
        escaped = moved_val.replace("\\", "\\\\").replace('"', '\\"')
        edited_doc = re.sub(
            r'(annotate gpy_c_pose [^\n]* value=")(?:[^"\\]|\\.)*(")',
            lambda m: m.group(1) + escaped + m.group(2),
            first,
            count=1,
        )
        script.write_text(_world_set_script(edited_doc), encoding="utf-8")
        world.sync_from_project(script)
        world.save()
        written_knots = pose_spline_knots(doc.read_text(encoding="utf-8"), "c")
        self.assertEqual(len(written_knots), len(knots))
        for i, ((wt, wp), (ot, op)) in enumerate(zip(written_knots, knots)):
            self.assertEqual(wt, ot)
            want_x = moved_x if i == mid_i else op["pos"][0]
            self.assertAlmostEqual(wp["pos"][0], want_x, places=4)
            self.assertAlmostEqual(wp["pos"][1], op["pos"][1], places=4)
            self.assertAlmostEqual(wp["pos"][2], op["pos"][2], places=4)

    def test_a_world_block_value_written_by_hand_that_cannot_be_read_loses_no_key(self):
        """Where a carried object's line in the world block says its frames or easing in words
        the SDK cannot read, it loads all the same, as if the line did not say them, and the
        next save writes each of its keys where its document had it."""
        self.need_gauge()
        world, _ = carried_world(self.tmp / "w")
        doc = world.save()
        first = doc.read_text(encoding="utf-8")
        first_knots = pose_spline_knots(first, "c")
        has = re.search(r"^\s*has between=.*$", first, re.MULTILINE).group(0)
        for said, hostile in (
            ('between="', 'between="1.5,'),
            ('between="', 'between="a,'),
            ("easing=\"0:", "easing=\"x:"),
            ("easing=\"0:x=ease-in", "easing=\"0:x=1e999,0,0,1"),
            ("easing=\"0:x=ease-in", "easing=\"0:x=2,0,3,1"),
            ("easing=\"0:x=ease-in", "easing=\"0:x=0.3,0,0.7,0_1"),
            ('straight="', 'straight="0.5,'),
        ):
            with self.subTest(hostile=hostile):
                self.assertIn(said, has)
                doc.write_text(first.replace(has, has.replace(said, hostile, 1)), encoding="utf-8")
                with self.assertWarnsRegex(RuntimeWarning, "object `c`.*cannot be read"):
                    loaded = World.load(doc.parent)
                loaded.save()
                written_knots = pose_spline_knots(doc.read_text(encoding="utf-8"), "c")
                self.assertEqual(written_knots, first_knots)
        # A frame said as a number, not as text, is read as that frame.
        doc.write_text(first.replace(has, re.sub(r'between="[^"]*"', "between=12", has)), encoding="utf-8")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loaded = World.load(doc.parent)
        self.assertEqual([str(w.message) for w in caught if "cannot be read" in str(w.message)], [])
        self.assertEqual(set(loaded.obj("c")._said_between), {12})
        loaded.save()
        self.assertEqual(pose_spline_knots(doc.read_text(encoding="utf-8"), "c"), first_knots)

    def test_a_chain_of_scaled_parents_keyed_together_saves_as_it_loads(self):
        """A mesh carried two parents down, under parents that are scaled, every one of them
        keyed at the same times: loading what was saved and saving it writes the same text,
        and so does doing that again. So does a document whose world block has no line for the
        mesh at the end of the chain (one added in an editor): its pose is written back as the
        document has it."""
        self.need_gauge()
        root = self.tmp / "w"
        w = World(frame="legacy_y_down", size=(384, 216), fps=10, duration_s=2.0, out_dir=root)
        box = Scene3D("box")
        box.box((0.9, 0.25, 0.4))
        a = w.add_scene3d("a", box, height=0.2).set_scale(1.4)
        b = w.add_scene3d("b", box, height=0.1, parent=a).set_scale(0.6)
        c = w.add_scene3d("c", box, height=0.16, parent=b)
        for i in range(3):
            t = float(i)
            a.set_pose(-0.3 + 0.2 * i, 0.1 - 0.05 * i, 0.1 * i, rx=10 * i, ry=-20 * i, rz=50 * i, at=t)
            there = a.effective_pose_at(t) @ SE3.from_gauge_euler_deg(30 * i, 15, -20 * i, (0.05, 0.1, 0.06))
            b.set_pose(*there.t, rx=there.to_gauge_euler_deg()[0], ry=there.to_gauge_euler_deg()[1], rz=there.to_gauge_euler_deg()[2], at=t)
            there = there @ SE3.from_gauge_euler_deg(-20 * i, 25 * i, 10, (0.12, -0.04, 0.03))
            c.set_pose(*there.t, rx=there.to_gauge_euler_deg()[0], ry=there.to_gauge_euler_deg()[1], rz=there.to_gauge_euler_deg()[2], at=t)
        doc = w.save()
        first = doc.read_text(encoding="utf-8")
        for cycle in (1, 2):
            World.load(root).save()
            self.assertEqual(doc.read_text(encoding="utf-8"), first, f"load -> save #{cycle}")
        doc.write_text(re.sub(r"    object c [^\n]*\n(      [^\n]*\n)*", "", first), encoding="utf-8")
        World.load(root).save()
        self.assertEqual(pose_spline_knots(doc.read_text(encoding="utf-8"), "c"), pose_spline_knots(first, "c"))

    def test_random_worlds_come_back_equal_and_saving_them_again_changes_nothing(self):
        """For any world, `load(save(w))` equals `w`, and saving the loaded world changes no file."""
        for seed in range(150):
            with self.subTest(seed=seed):
                root = self.tmp / f"s{seed}"
                a = random_world(seed, root)
                a.save()
                # The clips say every parameter they have a word for: the world repeats none.
                doc = (root / "project.gauge").read_text(encoding="utf-8")
                for line in doc.splitlines():
                    if line.lstrip().startswith("has "):
                        self.assertFalse(set(re.findall(r"(\w+)=", line)) & set(WORLD_FIELDS), line)
                b = World.load(root)
                assert_worlds_equal(a, b)
                first = stamp(root)
                b.save()
                self.assertEqual(stamp(root), first)
                assert_worlds_equal(a, World.load(root))

    def test_a_tilt_of_plus_or_minus_90_degrees_round_trips(self):
        """At a tilt of +-90 degrees pan and roll turn about one axis, so many Euler triples say
        one pose: the pose that comes back is the same one, for the camera and for an object,
        and it is written the same way again. That holds too when the camera goes from +90 to
        -90: a half turn, which unwraps either way, as exact or as float arithmetic leaves it."""
        cases = ((90.0, 90.0, True), (-90.0, -90.0, True), (90.0, -90.0, False), (90.0, -90.0 - 1e-9, False), (-90.0, 90.0 + 1e-9, False))
        for case, (sign, last_tilt, camera_edit) in enumerate(cases):
            with self.subTest(tilt=sign, last_tilt=last_tilt):
                root = self.tmp / f"tilt{case}"
                a = World(frame="legacy_y_down", size=(640, 360), fps=30.0, duration_s=1.0, out_dir=root)
                a.camera = WorldCamera(
                    [CameraKey(t=0.0, z=-2.0, pan=35.0, tilt=sign, roll=-20.0), CameraKey(t=1.0, x=0.1, z=-2.0, pan=80.0, tilt=last_tilt, roll=10.0)],
                    aspect=a.aspect,
                )
                if camera_edit:
                    a.camera.compose_delta(dx=0.05)
                straight = a.add_scene3d("straight", triangle(), pos=(0.3, -0.1, 0.2))
                straight.base_track = [
                    (0.0, SE3.from_gauge_euler_deg(sign, 30.0, 45.0, straight.mid_world)),
                    (0.5, SE3.from_gauge_euler_deg(sign, 70.0, 10.0, straight.mid_world)),
                    (1.0, SE3.from_gauge_euler_deg(sign, -40.0, -80.0, straight.mid_world)),
                ]
                straight.offset_se3(dx=0.1, rz=15.0)
                a.add_scene3d("posed", triangle(), pos=(0.1, 0.2, 0.3), rot=(sign, 60.0, -30.0)).set_pose(0.0, 0.1, 0.4, rx=sign, ry=-120.0, rz=75.0, at=1.0)
                a.add_title("ttl", "Up", rot=(sign, 10.0, 20.0))
                a.save()
                b = World.load(root)
                assert_worlds_equal(a, b)
                first = stamp(root)
                b.save()
                self.assertEqual(stamp(root), first)
                self.assertAlmostEqual(abs(b.camera.keys[0].tilt), 90.0, places=4)

    def test_edits_made_in_the_document_are_what_loads(self):
        """The document is the truth: what an editor changes in `project.gauge` is what loads. For
        an object whose placement the anchor holds, the change is an edit `reset_edits()` takes
        off."""
        a = World(frame="legacy_y_down", size=(320, 180), fps=24.0, duration_s=1.0, out_dir=self.tmp)
        a.add_scene3d("b", triangle(), pos=(0.16, 0.0, 0.5)).offset_se3(dx=0.02)
        a.add_scene3d("q", triangle(), pos=(-0.16, 0.1, 0.5), height=0.3)
        a.add_light("key", kind="point", pos=(0.0, -0.5, -0.5), intensity=1.0)
        doc_path = a.save()
        doc = doc_path.read_text(encoding="utf-8")
        placed = a.obj("b").base_track[0][1]
        base_z = a.obj("b").effective_pose_at(0.0).t[2]
        edited = doc.replace(clip_line(doc, "q"), clip_line(doc, "q") + " enabled=false")
        edited, moved_count = re.subn(r"(visual_mesh b pos=[^,\s]+,[^,\s]+,)[^\s]+", r"\g<1>0.75", edited)
        edited = edited.replace("intensity=1 ", "intensity=2.5 ")
        self.assertEqual((moved_count, edited.count("intensity=2.5")), (1, 1))
        self.assertIn("enabled=false", clip_line(edited, "q"))
        doc_path.write_text(edited, encoding="utf-8")

        b = World.load(self.tmp)
        self.assertFalse(b.obj("q").visible)
        self.assertEqual(b.light("key").intensity, 2.5)
        moved = b.obj("b")
        # To the six decimals the document prints.
        self.assertAlmostEqual(moved.effective_pose_at(0.0).t[2], 0.75, delta=5e-6)
        self.assertAlmostEqual(moved.delta_track[0][1].t[2], 0.75 - base_z, delta=1e-5)
        self.assertEqual(moved.content_hash(), a.obj("b").content_hash())
        moved.reset_edits()
        self.assertTrue(_pose_close(moved.effective_pose_at(0.0), placed, 1e-6))
        first = stamp(self.tmp)
        World.load(self.tmp).save()
        self.assertEqual(stamp(self.tmp), first)

    def test_what_the_world_keeps_for_a_clip_yields_to_an_edit_of_that_clip(self):
        """A mesh drawn unlit, or with no collider, does not say its PBR or physics numbers: its
        sequence's world keeps them. Once the document says them, the document is what loads, and
        a save writes the document's numbers back, not the world's. A parameter nobody touched
        keeps what the world holds for it."""
        rnd = random.Random(5)
        for case in range(20):
            with self.subTest(case=case):
                root = self.tmp / f"e{case}"
                a = World(frame="legacy_y_down", size=(320, 180), fps=24.0, duration_s=1.0, out_dir=root)
                obj = a.add_scene3d("m", triangle(), pos=(0.3, -0.1, 0.2))
                kept = [round(rnd.uniform(0.3, 0.9), 5) for _ in range(6)]
                obj.set_material_mode("unlit_footage", roughness=kept[0], metallic=kept[1], emissive=kept[2])
                kept[3] = round(kept[3] + 1.0, 5)
                obj.set_collider("none", mass=kept[3], restitution=kept[4], friction=kept[5])
                doc_path = a.save()
                doc = doc_path.read_text(encoding="utf-8")
                line = clip_line(doc, "m")
                said = [round(rnd.uniform(0.05, 0.25), 3) for _ in range(6)]
                said[3] = round(said[3] + 5.0, 3)
                material, physics = rnd.random() < 0.7, rnd.random() < 0.7
                edited_line = line
                if material:
                    edited_line = edited_line.replace("unlit=true", "unlit=false") + f" roughness={said[0]} metallic={said[1]} emissive={said[2]}"
                replacement = edited_line
                if physics:
                    replacement += (
                        f"\n      body m pos=0.3,-0.1,0.2 q=1,0,0,0 vel=0,0,0 omega=0,0,0"
                        f" mass={said[3]} restitution={said[4]} friction={said[5]}"
                        f' shape="box:0.175,0.175,0.175" color=0.75,0.35,0.22 static=false'
                    )
                doc_path.write_text(doc.replace(line, replacement), encoding="utf-8")

                def numbers(world: World) -> tuple[list, list]:
                    o = world.obj("m")
                    return [o.material_mode, o.roughness, o.metallic, o.emissive], [o.physics, o.mass, o.restitution, o.friction]

                want = (
                    ["relightable_pbr", *said[:3]] if material else ["unlit_footage", *kept[:3]],
                    ["dynamic", *said[3:]] if physics else ["none", *kept[3:]],
                )
                b = World.load(root)
                self.assertEqual(numbers(b), want)
                b.save()
                self.assertEqual(numbers(World.load(root)), want)
                if material and physics:
                    saved_now = doc_path.read_text(encoding="utf-8")
                    self.assertEqual(clip_line(saved_now, "m").strip(), edited_line.strip())
                    self.assertIn(f"mass={said[3]} restitution={said[4]} friction={said[5]}", saved_now)

    def test_handles_made_in_the_document_are_written_back_as_they_are(self):
        """A mesh's `handles`, plain or keyed (`{...}`, handles text at each key), move the
        joints of a skinned model, and the SDK does not read inside them. They load as the
        document holds them, and a save writes them back character for character: no file is
        written while nothing else changed, and a document written anew holds them as they
        were. Handles an edit script sets are kept the same way, and `reset_edits()` takes them
        off."""
        static = 'handles="1:0.02,-0.01,0,0,0,0"'
        for seed in range(25):
            with self.subTest(seed=seed):
                root = self.tmp / f"k{seed}"
                keyed = f'handles="{keyed_handles(seed)}"'
                a = World(frame="legacy_y_down", size=(320, 180), fps=24.0, duration_s=1.0, out_dir=root)
                a.add_scene3d("b", skinned(), pos=(0.3, -0.1, 0.2))
                a.add_scene3d("other", skinned(2), pos=(-0.3, 0.1, 0.4))
                doc_path = a.save()
                doc = doc_path.read_text(encoding="utf-8")
                doc_path.write_text(doc.replace(clip_line(doc, "b"), f"{clip_line(doc, 'b')} {static}"), encoding="utf-8")
                first = stamp(root)
                World.load(root).save()
                self.assertEqual(stamp(root), first)
                doc = doc_path.read_text(encoding="utf-8")
                self.assertEqual(doc.count(static), 1)
                doc_path.write_text(doc.replace(static, keyed), encoding="utf-8")
                posed = set_line(doc_path.read_text(encoding="utf-8"), "b")

                b = World.load(root)
                first = stamp(root)
                b.save()
                self.assertEqual(stamp(root), first)

                b.obj("other").opacity = 0.5
                b.save()
                written = doc_path.read_text(encoding="utf-8")
                self.assertIn("opacity=0.5", set_line(written, "other"))
                self.assertEqual(set_line(written, "b"), posed)

                script = self.tmp / f"k{seed}.gauge"
                other_edited = written.replace(clip_line(written, "other"), f"{clip_line(written, 'other')} {keyed}")
                script.write_text(_world_set_script(other_edited), encoding="utf-8")
                b.sync_from_project(script)
                b.save()
                written = doc_path.read_text(encoding="utf-8")
                self.assertIn(keyed, set_line(written, "other"))
                self.assertEqual(set_line(written, "b"), posed)
                first = stamp(root)
                World.load(root).save()
                self.assertEqual(stamp(root), first)

                b.obj("other").reset_edits()
                b.save()
                written = doc_path.read_text(encoding="utf-8")
                self.assertNotIn("handles=", set_line(written, "other"))
                self.assertEqual(set_line(written, "b"), posed)

    def test_a_title_keeps_every_character_of_its_text(self):
        """A title's text loads as it was said, whatever characters it holds: those a document
        escapes, and those Python calls line breaks but a `.gauge` document does not."""
        w, said = world_of_titles(self.tmp, carriage_return=True)
        w.save()
        self.assertEqual({o.id: o.title_text for o in World.load(self.tmp).objects}, said)


def world_of_titles(out_dir: Path, *, carriage_return: bool) -> tuple[World, dict[str, str]]:
    """A world of titles, one for each character a document's text could trip on, and what each
    says by its id."""
    marks = ['"', "\\", "\n", "\t", "#", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"]
    if carriage_return:
        marks.append("\r")
    said = {f"t{i}": f"a{mark}b {mark}" for i, mark in enumerate(marks)}
    w = World(frame="legacy_y_down", size=(320, 180), fps=24.0, duration_s=1.0, out_dir=out_dir)
    for name, text in said.items():
        w.add_title(name, text)
    return w, said


# -- what moves in a video -------------------------------------------------------------------------

BOX_RED = (250, 20, 20)


def _crossing_video(folder: Path, pan: float) -> tuple[Path, list]:
    """A second of video, 12 frames of 192 by 108: a wall with detail all over that slides `pan`
    pixels a frame, as under a camera that pans, and a red box that crosses it 14 pixels a frame:
    an even number, and the box of even size, so that its edges fall where the video keeps its
    colors and are as sharp read back as drawn. With it, which pixels of each frame are the box's."""
    ys, xs = np.mgrid[0:108, 0:192].astype(np.float64)

    def wall(shift: float):
        def channel(seed: float):
            def wave(fx: float, fy: float, phase: float):
                return np.sin(((xs + shift) * fx + ys * fy) * 0.13 + phase + seed)

            value = wave(1.0, 0.31, 0.0) + wave(-0.42, 1.13, 1.1) + 0.7 * wave(2.7, 1.9, 2.3)
            value += 0.7 * wave(-1.7, 3.1, 0.7) + 0.5 * wave(5.3, -3.7, 4.1) + 0.5 * wave(3.3, 6.1, 5.3)
            return np.clip(value / 8.8 + 0.5, 0.0, 1.0) * 255.0

        return np.stack([channel(0.0), channel(1.3), channel(2.9)], axis=-1).astype(np.uint8)

    frames, boxes = [], []
    for n in range(12):
        box = (xs >= 8 + 14 * n) & (xs < 36 + 14 * n) & (ys >= 40 + 2 * n) & (ys < 64 + 2 * n)
        frame = wall(pan * n)
        frame[box] = BOX_RED
        frames.append(frame)
        boxes.append(box)
    video = folder / "crossing.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "192x108", "-framerate", "12"]
        + ["-i", "-", "-c:v", "mpeg4", "-q:v", "2", "-pix_fmt", "yuv420p", str(video)],
        input=b"".join(frame.tobytes() for frame in frames),
        check=True,
    )
    return video, boxes


def _overlap(a, b) -> float:
    return float((a & b).sum()) / max(float((a | b).sum()), 1.0)


@NEEDS_NUMPY
class MotionLayers(WorldCase):
    def need_ffmpeg(self) -> None:
        if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
            self.skipTest("no `ffmpeg` and `ffprobe` on the path: a video can be neither written nor read")

    def test_segment_video_finds_a_box_that_crosses_a_wall_the_camera_pans_over(self):
        """The label maps `gauge world segment` writes come back as one array, a frame each, with
        the layers they index: the wall is the background though it moves, and the box, which has
        no detail to follow, is what no layer accounts for."""
        self.need_ffmpeg()
        self.need_gauge()
        video, boxes = _crossing_video(self.tmp, pan=3.0)
        found = kw.segment_video(video, out_dir=self.tmp / "layers")
        self.assertEqual(found.labels.shape, (12, 108, 192))
        self.assertEqual(found.labels.dtype, np.uint8)
        self.assertEqual((found.mode, found.ref_frame, found.fps), ("homography_compensated", 6, 12.0))
        self.assertEqual(found.frame_times_secs, [n / 12.0 for n in range(12)])
        kinds = [(layer["index"], layer["kind"]) for layer in found.layers]
        self.assertEqual(kinds, [(0, "background"), (255, "residual")])
        self.assertEqual(len(found.layers[0]["homographies_to_ref"]), 12)
        kept = [self.tmp / "layers" / f"labels_{n:04d}.u8" for n in range(12)]
        self.assertEqual([Path(p) for p in found.label_paths], kept)
        self.assertTrue(all(Path(p).stat().st_size == 108 * 192 for p in found.label_paths))
        for layer in found.layers:
            share = float(np.mean([found.mask(layer["index"], n).mean() for n in range(12)]))
            self.assertAlmostEqual(share, layer["area_mean"], places=9)
        # All of the box in every frame, and with it, in a frame or two, a strip of the wall at
        # the side the pan leaves behind, which only a frame with the box in front also shows.
        overlaps = [_overlap(found.mask(255, n), boxes[n]) for n in range(12)]
        self.assertGreater(min(overlaps), 0.8, overlaps)
        self.assertGreater(sum(overlaps) / 12, 0.95, overlaps)

        # With no folder to keep them in, the same label maps are read and gone.
        again = kw.segment_video(video)
        self.assertTrue(np.array_equal(again.labels, found.labels))
        self.assertEqual(again.label_paths, [])

        # A part of the video, fewer frames of it, smaller, and no layer but the background's.
        part = kw.segment_video(video, max_frames=5, max_layers=1, work_width=96, start_s=0.25, end_s=0.75)
        self.assertEqual(part.labels.shape, (5, 54, 96))
        self.assertEqual(part.frame_times_secs, [n / 12.0 for n in (3, 5, 6, 8, 9)])

        with self.assertRaises(FileNotFoundError):
            kw.segment_video(self.tmp / "none.mp4")
        with self.assertRaisesRegex(RuntimeError, "3 frames or more"):
            kw.segment_video(video, start_s=0.9, end_s=0.95)


# -- with the real binaries ------------------------------------------------------------------------


def _normal_zeros(value):
    """`-0.0` as `0.0` all through a sheet: Rust's rounding never gives a negative zero."""
    if isinstance(value, float):
        return value + 0.0
    if isinstance(value, list):
        return [_normal_zeros(v) for v in value]
    if isinstance(value, dict):
        return {k: _normal_zeros(v) for k, v in value.items()}
    return value


def _lit(png: Path) -> set[tuple[int, int]]:
    """The pixels of a matte `gauge frame --matte` wrote that are more than half on, as
    `(x, y)`: an 8-bit grey, grey-and-alpha, RGB or RGBA PNG, read with the standard library."""
    import struct
    import zlib

    data = png.read_bytes()
    pos, chunks = 8, []
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        chunks.append((data[pos + 4 : pos + 8], data[pos + 8 : pos + 8 + length]))
        pos += 12 + length
    width, height, depth, color = struct.unpack(">IIBB", chunks[0][1][:10])
    assert depth == 8 and color in (0, 2, 4, 6), (depth, color)
    channels = {0: 1, 2: 3, 4: 2, 6: 4}[color]
    raw = zlib.decompress(b"".join(body for kind, body in chunks if kind == b"IDAT"))
    stride = width * channels
    rows: list[bytearray] = []
    prev = bytearray(stride)
    for y in range(height):
        kind, row = raw[y * (stride + 1)], bytearray(raw[y * (stride + 1) + 1 : (y + 1) * (stride + 1)])
        for i in range(stride):
            left = row[i - channels] if i >= channels else 0
            up = prev[i]
            corner = prev[i - channels] if i >= channels else 0
            if kind == 1:
                row[i] = (row[i] + left) & 0xFF
            elif kind == 2:
                row[i] = (row[i] + up) & 0xFF
            elif kind == 3:
                row[i] = (row[i] + (left + up) // 2) & 0xFF
            elif kind == 4:
                p = left + up - corner
                pa, pb, pc = abs(p - left), abs(p - up), abs(p - corner)
                row[i] = (row[i] + (left if pa <= pb and pa <= pc else up if pb <= pc else corner)) & 0xFF
        rows.append(row)
        prev = row
    return {(x, y) for y, row in enumerate(rows) for x in range(width) if row[x * channels] > 127}


class WithGauge(WorldCase):
    def test_a_videos_cuts_flashes_and_beats_are_the_engines_reading(self):
        """`analyze_video_beats_and_cuts` computes nothing itself: it gives what `gauge index`
        reads of the file. A clip that cuts to white for three frames at two seconds, under a
        click every half second, has its cuts on either side of the white, the three white
        frames as its flashes, and an onset at each click."""
        self.need_gauge()
        if shutil.which("ffmpeg") is None:
            self.skipTest("no `ffmpeg` on the path: a video cannot be written")
        clip = self.tmp / "clip.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y"]
            + ["-f", "lavfi", "-i", "color=c=0x203040:s=320x180:r=30:d=2"]
            + ["-f", "lavfi", "-i", "color=c=white:s=320x180:r=30:d=0.1"]
            + ["-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=1.9"]
            + ["-f", "lavfi", "-i", "sine=f=1000:d=4:sample_rate=48000,volume='if(lt(mod(t,0.5),0.05),1,0)':eval=frame"]
            + ["-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]", "-map", "[v]", "-map", "3:a"]
            + ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(clip)],
            check=True,
        )
        # What the engine keeps of the clip, it keeps in this test's folder.
        with mock.patch.dict(os.environ, {"GAUGE_PROJECT_DIR": str(self.tmp)}):
            read = gpy.analyze_video_beats_and_cuts(clip, flash_luma=228.0)
            said = json.loads(self.gauge("index", str(clip), "--flash-luma", "228"))
        for ours, theirs in (("cuts_s", "cuts"), ("flashes_s", "flashes"), ("onsets_s", "onsets"), ("beats_s", "beats")):
            self.assertEqual(read[ours], [round(t, 3) for t in said[theirs]], ours)
        self.assertEqual(read["cuts_s"], [2.0, 2.1])
        self.assertEqual(read["flashes_s"], [2.0, 2.033, 2.067])
        self.assertEqual(len(read["onsets_s"]), 8)
        for click, onset in zip([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5], read["onsets_s"]):
            self.assertAlmostEqual(onset, click, delta=0.03)
        self.assertEqual((read["duration_s"], read["fps"], read["frames"]), (4.0, 30.0, 120))
        self.assertGreater(read["bpm"], 0.0)

    def test_a_models_point_is_where_the_engine_draws_it_through_a_scene_or_through_the_world(self):
        """A red marker in a `Scene3D`, above, right of and toward the viewer from a white box
        (glTF's axes), placed in a world with the box: `WorldObject.to_world` says where the
        marker is in world units. The same marker as an object of its own, put at that place
        through `World`, is drawn by the engine where the first was, `gauge world sheet` says
        it is there, and the camera, set by its eye in world units, sees it there. In a frame
        wider than tall, taller than wide, and square, at two scales."""
        self.need_gauge()
        if Image is None:
            self.skipTest("Pillow is not installed: a frame cannot be read")
        from gpy import Material

        g = (0.9, 0.7, 0.3)
        red = Material(color="#ff0000", unlit=True)

        for size in ((320, 180), (180, 320), (240, 240)):
            aspect = size[0] / size[1]
            camera = CameraKey.from_eye((0.12, -0.04, -1.2), aspect, pan=4.0, tilt=-3.0)
            for scale in (1.0, 1.5):
                with self.subTest(size=size, scale=scale):
                    scene = Scene3D("marked")
                    scene.box(size=(1.0, 1.0, 1.0), mat=Material(color="#ffffff", unlit=True))
                    scene.box(size=(0.25, 0.25, 0.25), pos=g, mat=red)
                    through_scene = World(frame="legacy_y_down", size=size, fps=24, duration_s=1.0, out_dir=self.tmp / f"scene_{size[0]}_{scale}")
                    through_scene.camera = WorldCamera([camera], aspect=through_scene.aspect)
                    origin = (-0.1, 0.05, 0.6)
                    marked = through_scene.add_scene3d("marked", scene, pos=origin, rot=(10.0, 25.0, 0.0), height=0.5)
                    marked.set_material_mode("unlit_footage").set_scale(scale)
                    place = marked.to_world(g)
                    self.assertTrue(all(abs(a - b) < 1e-9 for a, b in zip(marked.from_world(place), g)))
                    # Any point of the model, at any time of an edited motion, comes back.
                    roaming = World(frame="legacy_y_down", size=size, fps=24, duration_s=1.0, out_dir=self.tmp / f"roam_{size[0]}_{scale}")
                    moving = roaming.add_scene3d("moving", marked.glb_path, pos=origin, rot=(10.0, 25.0, 0.0), height=0.5)
                    moving.set_scale(scale)
                    moving.offset_se3(0.2, -0.1, 0.3, rx=20.0, ry=-35.0, at=1.0)
                    rng = random.Random(size[0] * 10 + int(scale * 10))
                    for _ in range(50):
                        p = (rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(-3, 3))
                        t = rng.uniform(0.0, 1.0)
                        back = moving.from_world(moving.to_world(p, t=t), t=t)
                        self.assertTrue(all(abs(a - b) < 1e-9 for a, b in zip(back, p)), (p, t, back))
                    # glTF's up is the world's `-Y`: the marker is above the box's middle.
                    self.assertLess(place[1], origin[1])
                    through_scene.save()

                    marker = Scene3D("marker")
                    marker.box(size=(0.25, 0.25, 0.25), mat=red)
                    middle, tall = marked._fit()
                    through_world = World(frame="legacy_y_down", size=size, fps=24, duration_s=1.0, out_dir=self.tmp / f"world_{size[0]}_{scale}")
                    through_world.camera = WorldCamera([camera], aspect=through_world.aspect)
                    alone = through_world.add_scene3d("marker", marker, pos=place, rot=(10.0, 25.0, 0.0), height=0.25 * 0.5 * scale / tall)
                    alone.set_material_mode("unlit_footage")
                    through_world.save()

                    sheets = [json.loads(self.gauge("world", "sheet", str(w.out_dir))) for w in (through_scene, through_world)]
                    self.assertEqual(sheets[0]["objects"][0]["origin"], [round(v, 3) for v in origin])
                    self.assertEqual(sheets[1]["objects"][0]["origin"], [round(v, 3) for v in place])
                    # The box's middle stands where the clip's numbers, written to five decimals, put it.
                    self.assertTrue(all(abs(a - b) < 1e-5 for a, b in zip(marked.to_world(middle), origin)))

                    drawn_in_scene, drawn_alone = self.red_middle(through_scene.out_dir), self.red_middle(through_world.out_dir)
                    self.assertLess(math.dist(drawn_in_scene, drawn_alone), 1.0)
                    u, v, _ = camera.project(place, aspect)
                    self.assertLess(math.dist((u * size[0], v * size[1]), drawn_in_scene), 0.01 * size[1] + 1.0)

    def red_middle(self, folder: Path, at: int = 0) -> tuple[float, float]:
        """The middle, in pixels, of what is drawn red in frame `at` of the project in `folder`."""
        picture = Image.open(self.gauge_frame(folder, at)).convert("RGB")
        pixels = picture.load()
        xs, ys = [], []
        for y in range(picture.height):
            for x in range(picture.width):
                r, gr, b = pixels[x, y]
                if r > 150 and gr < 90 and b < 90:
                    xs.append(x + 0.5)
                    ys.append(y + 0.5)
        self.assertGreater(len(xs), 50, f"no marker drawn in {folder}")
        return (sum(xs) / len(xs), sum(ys) / len(ys))

    def test_a_moving_models_point_between_keys_is_where_the_engine_draws_it(self):
        """A model whose placed motion moves and turns over two seconds, with an edit keyed at
        one second, is drawn between its keys where `WorldObject.to_world` says: on the path
        the engine takes through the keys the world writes (a cubic through three), not the
        placed motion and the edit eased each on its own. So is a model of its own motion on
        a moving parent, itself on a scaled and turned parent: where the engine carries it
        through each parent in turn; a model its physics moves has no such place. A red marker
        of the model is drawn where the same marker, alone and turned as the model is turned
        there, is drawn when put at that place, in a frame wider than tall and one taller than
        wide."""
        self.need_gauge()
        if Image is None:
            self.skipTest("Pillow is not installed: a frame cannot be read")
        from gpy import Material, read_glb

        g = (0.9, 0.7, 0.3)
        red = Material(color="#ff0000", unlit=True)
        scene = Scene3D("marked")
        scene.box(size=(0.3, 0.3, 0.3), mat=Material(color="#ffffff", unlit=True))
        scene.box(size=(0.25, 0.25, 0.25), pos=g, mat=red)
        marker = Scene3D("marker")
        marker.box(size=(0.25, 0.25, 0.25), mat=red)
        plain = Scene3D("plain")
        plain.box(size=(0.3, 0.3, 0.3), mat=Material(color="#ffffff", unlit=True))
        for size in ((320, 180), (180, 320)):
            aspect = size[0] / size[1]
            camera = CameraKey.from_eye((0.0, 0.0, -1.4), aspect)
            moving = World(frame="legacy_y_down", size=size, fps=24, duration_s=2.0, out_dir=self.tmp / f"moving_{size[0]}")
            moving.camera = WorldCamera([camera], aspect=aspect)
            marked = moving.add_scene3d("marked", scene, pos=(-0.2, 0.1, 0.4), rot=(10.0, 25.0, 0.0), height=0.35)
            marked.set_material_mode("unlit_footage")
            marked.base_track = [
                (0.0, SE3.from_gauge_euler_deg(10.0, 25.0, 0.0, (-0.2, 0.1, 0.4))),
                (2.0, SE3.from_gauge_euler_deg(-20.0, -35.0, 25.0, (0.25, -0.1, 0.9))),
            ]
            marked.offset_se3(0.05, 0.15, -0.15, rx=30.0, ry=20.0, at=1.0)
            rig = World(frame="legacy_y_down", size=size, fps=24, duration_s=2.0, out_dir=self.tmp / f"rig_{size[0]}")
            rig.camera = WorldCamera([camera], aspect=aspect)
            base = rig.add_scene3d("base", plain, pos=(0.1, -0.05, 0.6), rot=(15.0, -30.0, 40.0), height=0.2).set_scale(1.3)
            holder = rig.add_scene3d("holder", plain, height=0.2, parent=base).set_scale(0.8)
            carried = rig.add_scene3d("carried", scene, height=0.35, parent=holder)
            for obj in (base, holder):
                # Nothing for the marker to hide behind.
                obj.opacity = 0.0
            for obj in (base, holder, carried):
                obj.set_material_mode("unlit_footage")
            for at, (x, y, z, rx, ry, rz) in (
                (0.0, (-0.15, 0.1, 0.5, 0.0, 20.0, 10.0)),
                (1.0, (0.05, 0.15, 0.6, -20.0, 10.0, 40.0)),
                (2.0, (0.2, -0.05, 0.8, 35.0, -25.0, 70.0)),
            ):
                holder.set_pose(x, y, z, rx=rx, ry=ry, rz=rz, at=at)
                there = holder.effective_pose_at(at) @ SE3.from_gauge_euler_deg(25.0 + 30.0 * at, -10.0, 5.0 * at, (0.1, 0.05 * at, -0.05))
                rx, ry, rz = there.to_gauge_euler_deg()
                carried.set_pose(*there.t, rx=rx, ry=ry, rz=rz, at=at)
            # A model its physics moves is where the engine works out as it draws: no place.
            fall = World(frame="legacy_y_down", size=size, fps=24, duration_s=2.0, out_dir=self.tmp / f"fall_{size[0]}")
            falling = fall.add_scene3d("falling", scene, height=0.35).set_collider("dynamic")
            with self.assertRaises(ValueError):
                falling.to_world(g)
            moving.save()
            rig.save()
            least, most = read_glb(marked.glb_path).rest_bounds()
            for model, world in ((marked, moving), (carried, rig)):
                for frame in (6, 33):
                    t = frame / 24
                    place = model.to_world(g, t=t)
                    # Which way the model's own axes point there, said as a turn of the world's.
                    ways = []
                    for axis, sign in ((0, 1.0), (1, -1.0), (2, -1.0)):
                        step = list(g)
                        step[axis] += 1.0
                        d = [b - a for a, b in zip(place, model.to_world(step, t=t))]
                        ways.append([sign * v / math.sqrt(sum(c * c for c in d)) for v in d])
                    turn = SE3(R=tuple(tuple(ways[c][r] for c in range(3)) for r in range(3)), t=(0.0, 0.0, 0.0))
                    for point in (g, (0.1, -0.2, 0.3)):
                        self.assertLess(math.dist(model.from_world(model.to_world(point, t=t), t=t), point), 1e-9)
                    alone = World(frame="legacy_y_down", size=size, fps=24, duration_s=1.0, out_dir=self.tmp / f"alone_{model.id}_{size[0]}_{frame}")
                    alone.camera = WorldCamera([camera], aspect=aspect)
                    tall = 0.25 * 0.35 * model.scale / (most[1] - least[1])
                    put = alone.add_scene3d("marker", marker, pos=place, rot=turn.to_gauge_euler_deg(), height=tall)
                    put.set_material_mode("unlit_footage")
                    alone.save()
                    with self.subTest(size=size, model=model.id, frame=frame):
                        drawn = self.red_middle(world.out_dir, frame)
                        self.assertLess(math.dist(drawn, self.red_middle(alone.out_dir)), 1.0)

    def gauge_frame(self, folder: Path, at: int = 0) -> Path:
        """Frame `at` of the project in `folder`, as `gauge frame` draws it."""
        out = folder / f"frame_{at}.png"
        self.gauge("frame", str(folder), "--at", f"{at}f", "--out", str(out))
        return out

    def drawn_box(self, folder: Path) -> tuple[tuple[int, int, int, int], int]:
        """`((left, top, right, bottom), pixels)` of what is drawn on the black of the first
        frame of the project in `folder`."""
        picture = Image.open(self.gauge_frame(folder)).convert("L")
        pixels = picture.load()
        lit = [(x, y) for y in range(picture.height) for x in range(picture.width) if pixels[x, y] > 60]
        self.assertGreater(len(lit), 100, f"nothing drawn in {folder}")
        xs, ys = [x for x, _ in lit], [y for _, y in lit]
        return (min(xs), min(ys), max(xs) + 1, max(ys) + 1), len(lit)

    def test_the_box_a_model_is_fitted_into_is_the_engines(self):
        """`GlbDocument.rest_bounds`, which `WorldObject.to_world` fits a model by, is the box of
        the corners the engine reads at rest, wherever it reads them otherwise than a plain
        triangle list does: strips and fans; morph targets at the node's weights, or else the
        mesh's; whole numbers read as shares of the most they hold; a turn of length two, under
        a parent placed by a matrix, in a scene that names no nodes, with a corner no triangle
        uses; and a skin whose bones were bound elsewhere than they are, one corner on two
        bones that turn differently. Each case's corners are worked out by hand, and the engine
        draws the file just as it draws those corners written as plain triangles, in a frame
        wider than tall and one taller than wide."""
        self.need_gauge()
        if Image is None:
            self.skipTest("Pillow is not installed: a frame cannot be read")
        from gpy import Material, read_glb

        def strips_and_fans(path: Path) -> Path:
            m = RawGltf()
            triangle = m.data([(0, 0, 0), (0.2, 0, 0), (0, 0.2, 0)])
            strip = m.data([(1, 0, 0), (1.4, 0, 0), (1, 0.5, 0), (1.4, 0.5, 0)])
            fan = m.data([(-1, 1, 0), (-0.6, 1, 0), (-0.7, 1.4, 0), (-1, 1.6, 0)])
            order = m.data([0, 1, 2, 3], component=5123, indices=True)
            primitives = [
                {"attributes": {"POSITION": triangle}},
                {"attributes": {"POSITION": strip}, "indices": order, "mode": 5},
                {"attributes": {"POSITION": fan}, "mode": 6},
            ]
            m.node(mesh=m.mesh(primitives))
            m.json["scenes"] = [{"nodes": [0]}]
            return m.save(path)

        def morph_weights(path: Path) -> Path:
            m = RawGltf()
            square = m.data([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)])
            moved = m.data([(0, 0, 0), (0, 0, 0), (0, 0, 0), (1, 1, 0)])
            order = m.data([0, 1, 2, 1, 3, 2], component=5125, indices=True)
            mesh = m.mesh([{"attributes": {"POSITION": square}, "indices": order, "targets": [{"POSITION": moved}]}], weights=[0.25])
            m.node(mesh=mesh, weights=[1.0])
            m.node(mesh=mesh, translation=[3, 0, 0])
            m.json["scenes"] = [{"nodes": [0, 1]}]
            return m.save(path)

        def shares(path: Path) -> Path:
            m = RawGltf()
            floats = m.data([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
            bytes_ = m.data([(255, 255, 0), (255, 51, 0), (51, 255, 0)], component=5121, normalized=True)
            shorts = m.data([(-32767, 0, 0), (0, -32767, 0), (-32768, -32767, 0)], component=5122, normalized=True)
            m.node(mesh=m.mesh([{"attributes": {"POSITION": a}} for a in (floats, bytes_, shorts)]))
            m.json["scenes"] = [{"nodes": [0]}]
            return m.save(path)

        def nodes(path: Path) -> Path:
            m = RawGltf()
            square = m.data([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (5, 5, 0)])
            order = m.data([0, 1, 2, 1, 3, 2], component=5125, indices=True)
            mesh = m.mesh([{"attributes": {"POSITION": square}, "indices": order}])
            m.node(children=[1], matrix=[2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 1, 0, 1])
            m.node(mesh=mesh, rotation=[0, 0, 2, 2], translation=[0.5, 0, 0])
            m.json["scene"] = 0
            m.json["scenes"] = [{}]
            return m.save(path)

        def skin(path: Path) -> Path:
            scene = Scene3D("bound")
            moved_by = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0.5, 0, 0, 1]
            quarter_turn = [0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
            still = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
            scene.skinned_mesh(
                [(1, 0, 0), (0, 1, 0), (2, 0, 0), (0, -1, 0)],
                [1, 3, 0, 1, 0, 2],
                joints=[(0, 0, 0, 0), (1, 0, 0, 0), (1, 2, 0, 0), (2, 0, 0, 0)],
                weights=[(1, 0, 0, 0), (1, 0, 0, 0), (0.5, 0.5, 0, 0), (1, 0, 0, 0)],
                joint_anchors=[(0, 0, 0)] * 3,
                inverse_bind_matrices=[moved_by, quarter_turn, still],
                mat=Material(color="#ffffff", unlit=True, double_sided=True),
            )
            return scene.save(path)

        half = math.sqrt(0.5)
        cases = {
            # Every corner of the three, in the order the plain model lists them.
            strips_and_fans: (
                [(0, 0, 0), (0.2, 0, 0), (0, 0.2, 0), (1, 0, 0), (1.4, 0, 0), (1, 0.5, 0), (1.4, 0.5, 0)]
                + [(-1, 1, 0), (-0.6, 1, 0), (-0.7, 1.4, 0), (-1, 1.6, 0)],
                [(0, 1, 2), (3, 4, 5), (4, 6, 5), (7, 8, 9), (7, 9, 10)],
            ),
            # The first square's corner moved all the way, the second's a quarter, 3 across.
            morph_weights: (
                [(0, 0, 0), (1, 0, 0), (0, 1, 0), (2, 2, 0), (3, 0, 0), (4, 0, 0), (3, 1, 0), (4.25, 1.25, 0)],
                [(0, 1, 2), (1, 3, 2), (4, 5, 6), (5, 7, 6)],
            ),
            shares: (
                [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (1, 51 / 255, 0), (51 / 255, 1, 0), (-1, 0, 0), (0, -1, 0), (-1, -1, 0)],
                [(0, 1, 2), (3, 4, 5), (6, 7, 8)],
            ),
            # A quarter turn about z and half across, then twice as large and one up; the corner
            # at (5, 5) is in no triangle and the primitive tells no normals.
            nodes: ([(1, 1, 0), (1, 3, 0), (-1, 1, 0), (-1, 3, 0)], [(0, 1, 2), (1, 3, 2)]),
            # One bone moved half across, one turned a quarter, one still: the corner on the last
            # two halfway is turned an eighth (the bones blend as dual quaternions).
            skin: ([(1.5, 0, 0), (-1, 0, 0), (2 * half, 2 * half, 0), (0, -1, 0)], [(1, 3, 0), (1, 0, 2)]),
        }
        for make, (corners, triangles) in cases.items():
            model = make(self.tmp / f"{make.__name__}.glb")
            least = tuple(min(c[a] for c in corners) for a in range(3))
            most = tuple(max(c[a] for c in corners) for a in range(3))
            with self.subTest(case=make.__name__):
                got = read_glb(model).rest_bounds()
                # The file holds its numbers as 32-bit floats.
                for ours, theirs in zip(got[0] + got[1], least + most):
                    self.assertAlmostEqual(ours, theirs, delta=1e-6)
            plain = flat_model(corners, triangles).save(self.tmp / f"{make.__name__}_plain.glb")
            for size in ((320, 180), (180, 320)):
                aspect = size[0] / size[1]
                drawn = {}
                for name, path in (("file", model), ("plain", plain)):
                    world = World(frame="legacy_y_down", size=size, fps=24, duration_s=1.0, out_dir=self.tmp / f"{make.__name__}_{name}_{size[0]}")
                    world.camera = WorldCamera([CameraKey.from_eye((0.0, 0.0, -2.5), aspect)], aspect=aspect)
                    obj = world.add_scene3d("model", path, pos=(0.05, -0.02, 0.0), rot=(0.0, 0.0, 0.0), height=0.3)
                    obj.set_material_mode("unlit_footage")
                    middle = tuple((a + b) / 2 for a, b in zip(least, most))
                    with self.subTest(case=make.__name__, size=size, model=name):
                        # The box's middle stands where the clip's numbers, written to five
                        # decimals, put it.
                        self.assertTrue(all(abs(a - b) < 1e-5 for a, b in zip(obj.to_world(middle), (0.05, -0.02, 0.0))))
                    world.save()
                    drawn[name] = self.drawn_box(world.out_dir)
                with self.subTest(case=make.__name__, size=size):
                    (box, count), (plain_box, plain_count) = drawn["file"], drawn["plain"]
                    self.assertTrue(all(abs(a - b) <= 1 for a, b in zip(box, plain_box)), (box, plain_box))
                    self.assertLess(abs(count - plain_count), 0.03 * plain_count, (count, plain_count))

    def test_a_model_whose_nodes_are_no_tree_has_no_box(self):
        """A file whose nodes are no tree is refused, as the engine refuses it: a node under
        itself, two each under the other, one under two, and one named twice beside a ring
        nothing leads to (as many names as nodes, and not each node once)."""
        from gpy import read_glb

        def box(nodes: list[dict]):
            model = flat_model([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)])
            model.json["nodes"] = nodes
            return read_glb(model.save(self.tmp / "nodes.glb")).rest_bounds()

        for what, nodes in (
            ("a node under itself", [{"mesh": 0, "children": [0]}]),
            ("two nodes each under the other", [{"mesh": 0}, {"children": [2]}, {"children": [1]}]),
            ("a node under two", [{"mesh": 0, "children": [2]}, {"children": [2]}, {}]),
            ("a node named twice beside a ring", [{"mesh": 0, "children": [1, 1]}, {}, {"children": [2]}]),
        ):
            with self.subTest(what), self.assertRaisesRegex(ValueError, "its nodes go round in a ring"):
                box(nodes)
        self.assertEqual(box([{"mesh": 0, "children": [1, 2]}, {}, {"children": [3]}, {}]), ((0, 0, 0), (1, 1, 0)))

    def test_a_parented_mesh_is_drawn_where_the_world_composes_it_on_and_between_keys(self):
        """A mesh with a parent is where the world puts it, `parent_world * child_local`: the
        engine draws it on the very pixels it draws an object with no parent on, set at those
        world poses in a world of its own, on its keys and between them, on wide, tall and
        square frames, whether its parent moves, turning every way, or holds still, and when
        that parent, tilted and panned, has a parent of its own that rolls."""
        self.need_gauge()

        def model(kind: str) -> Scene3D:
            # Lopsided, so that a turn the world and the engine disagree on shows in its matte.
            scene = Scene3D(kind)
            scene.box((1.0, 0.3, 0.3), pos=(0.2, 0.0, 0.0))
            scene.sphere(0.3, pos=(-0.4, 0.3, 0.2))
            return scene

        moving = [
            (0.0, (-0.25, 0.05, 0.0), (0.0, 0.0, 0.0)),
            (1.0, (0.15, -0.1, 0.3), (20.0, 35.0, 40.0)),
            (2.0, (0.3, 0.1, -0.1), (-15.0, 60.0, 90.0)),
        ]
        still = [(0.0, (0.1, -0.05, 0.1), (25.0, 30.0, 50.0))]
        local = SE3.from_gauge_euler_deg(20.0, -35.0, 15.0, (0.22, 0.08, 0.05))
        between = SE3.from_gauge_euler_deg(60.0, 25.0, -10.0, (-0.1, 0.12, 0.08))
        for size in ((320, 180), (180, 320), (240, 240)):
            for name, parent_keys in (("moving", moving), ("still", still), ("nested", moving)):
                with self.subTest(size=size, parent=name):
                    folder = self.tmp / f"{name}_{size[0]}x{size[1]}"
                    held = World(frame="legacy_y_down", size=size, fps=10.0, duration_s=2.0, out_dir=folder / "held")
                    free = World(frame="legacy_y_down", size=size, fps=10.0, duration_s=2.0, out_dir=folder / "free")
                    outer = held.add_scene3d("rig", model("rig"), height=0.2)
                    inner = held.add_scene3d("arm", model("arm"), height=0.1, parent=outer)
                    parent = inner if name == "nested" else outer
                    child = held.add_scene3d("thing", model("thing"), height=0.15, parent=parent)
                    alone = free.add_scene3d("thing", model("thing"), height=0.15)
                    # Its parents carry it but draw nothing, so that they hide none of it.
                    outer.opacity = inner.opacity = 0.0
                    for t, pos, rot in parent_keys:
                        outer.set_pose(*pos, rx=rot[0], ry=rot[1], rz=rot[2], at=t)
                        arm = outer.effective_pose_at(t) @ between
                        arm_turn = arm.to_gauge_euler_deg()
                        inner.set_pose(*arm.t, rx=arm_turn[0], ry=arm_turn[1], rz=arm_turn[2], at=t)
                        there = parent.effective_pose_at(t) @ local
                        rx, ry, rz = there.to_gauge_euler_deg()
                        for obj in (child, alone):
                            obj.set_pose(*there.t, rx=rx, ry=ry, rz=rz, at=t)
                    held.save()
                    free.save()
                    for frame in (0, 5, 10, 15, 20):
                        mattes = []
                        for world in ("held", "free"):
                            doc, out = folder / world / "project.gauge", folder / f"{world}_{frame}.png"
                            self.gauge("frame", str(doc), "--at", f"{frame}f", "--matte", "thing", "--out", str(out))
                            mattes.append(_lit(out))
                        drawn, put = mattes
                        self.assertGreater(len(put), 30, f"frame {frame}")
                        self.assertGreater(
                            len(drawn & put) / len(drawn | put),
                            0.97,
                            f"frame {frame}: {len(drawn)} px drawn against {len(put)} where the world puts it",
                        )

    def test_what_a_scaled_parent_carries_is_as_large_and_where_the_world_puts_it_and_a_title_turned_so(self):
        """A parent's `scale` is its own size, as an object's is: a mesh and a 3D title it
        carries are drawn on the very pixels a copy of them with no parent is drawn on, set at
        their world poses in a world of their own, as large as their own `scale` and `size`
        say; and a title is turned as the world turns it, under a parent turned every way. So is
        a mesh two parents down, under a scaled mesh, whether the parent between is a mesh of a
        scale of its own or a title. Each moves in what carries it as well, and is drawn where
        its copy is on its keys and between them, a title keyed between its parent's keys too,
        on wide, tall and square frames, whether the parent moves or holds still."""
        self.need_gauge()

        def model(kind: str) -> Scene3D:
            scene = Scene3D(kind)
            scene.box((1.0, 0.3, 0.3), pos=(0.2, 0.0, 0.0))
            scene.sphere(0.3, pos=(-0.4, 0.3, 0.2))
            return scene

        moving = [
            (0.0, (-0.25, 0.05, 0.0), (0.0, 0.0, 0.0)),
            (1.0, (0.15, -0.1, 0.3), (20.0, 35.0, 40.0)),
            (2.0, (0.3, 0.1, -0.1), (-15.0, 60.0, 90.0)),
        ]
        still = [(0.0, (0.1, -0.05, 0.1), (25.0, 30.0, 50.0))]
        places = {
            "thing": SE3.from_gauge_euler_deg(20.0, -35.0, 15.0, (0.22, 0.08, 0.05)),
            "sign": SE3.from_gauge_euler_deg(-25.0, 40.0, 10.0, (-0.1, -0.15, 0.08)),
        }
        between = SE3.from_gauge_euler_deg(60.0, 25.0, -10.0, (-0.1, 0.12, 0.08))
        for size in ((320, 180), (180, 320), (240, 240)):
            for name, parent_keys in (("moving", moving), ("still", still)):
                for target in ("thing", "sign", "deep", "under_sign"):
                    with self.subTest(size=size, parent=name, carried=target):
                        folder = self.tmp / f"{target}_{name}_{size[0]}x{size[1]}"
                        held = World(frame="legacy_y_down", size=size, fps=10.0, duration_s=2.0, out_dir=folder / "held")
                        free = World(frame="legacy_y_down", size=size, fps=10.0, duration_s=2.0, out_dir=folder / "free")
                        parent = held.add_scene3d("rig", model("rig"), height=0.2).set_scale(1.6)
                        # Nothing to hide behind, which its copy with no parent does not have.
                        parent.opacity = 0.0
                        middle = None
                        if target == "deep":
                            middle = held.add_scene3d("arm", model("arm"), height=0.1, parent=parent).set_scale(0.7)
                        elif target == "under_sign":
                            middle = held.add_title("arm", "HELLO", size=0.3, parent=parent)
                        if middle is not None:
                            middle.opacity = 0.0
                        if target == "sign":
                            child = held.add_title("sign", "HELLO", size=0.3, parent=parent)
                            alone = free.add_title("sign", "HELLO", size=0.3)
                        else:
                            child = held.add_scene3d(target, model("thing"), height=0.15, parent=middle or parent).set_scale(0.8)
                            alone = free.add_scene3d(target, model("thing"), height=0.15).set_scale(0.8)
                        for t, pos, rot in parent_keys:
                            parent.set_pose(*pos, rx=rot[0], ry=rot[1], rz=rot[2], at=t)
                            there = parent.effective_pose_at(t)
                            if middle is not None:
                                there = there @ between
                                rx, ry, rz = there.to_gauge_euler_deg()
                                middle.set_pose(*there.t, rx=rx, ry=ry, rz=rz, at=t)
                            # Moving in what carries it, too.
                            own = SE3.from_gauge_euler_deg(15.0 * t, -10.0 * t, 20.0 * t, (0.01 * t, -0.01 * t, 0.0))
                            there = there @ places["sign" if target == "sign" else "thing"] @ own
                            rx, ry, rz = there.to_gauge_euler_deg()
                            for obj in (child, alone):
                                obj.set_pose(*there.t, rx=rx, ry=ry, rz=rz, at=t)
                        if target == "sign" and name == "moving":
                            # A title keyed between its parent's keys, where the parent is on its
                            # cubic path through all three.
                            there = parent.effective_pose_at(0.5) @ places["sign"]
                            rx, ry, rz = there.to_gauge_euler_deg()
                            for obj in (child, alone):
                                obj.set_pose(*there.t, rx=rx, ry=ry, rz=rz, at=0.5)
                        held.save()
                        free.save()
                        frames = (0, 3, 5, 8, 10, 13, 15, 18, 20)
                        for frame in frames if name == "moving" else (0,):
                            mattes = []
                            for world in ("held", "free"):
                                doc, out = folder / world / "project.gauge", folder / f"{world}_{frame}.png"
                                self.gauge("frame", str(doc), "--at", f"{frame}f", "--matte", target, "--out", str(out))
                                mattes.append(_lit(out))
                            drawn, put = mattes
                            self.assertGreater(len(put), 30, f"frame {frame}")
                            self.assertGreater(
                                len(drawn & put) / len(drawn | put),
                                0.97,
                                f"frame {frame}: {len(drawn)} px drawn against {len(put)} where the world puts it",
                            )

    def test_relight_puts_each_light_where_light_rig_puts_it_whatever_the_frames_shape(self):
        """`World.relight` and `Sequence.light_rig` place one rig: in a frame of any shape the
        engine reads each light of either at the same place in the world (a light clip's `x`
        counts widths of the frame, a world's heights)."""
        self.need_gauge()
        for size in ((1280, 720), (720, 720)):
            for preset in ("studio", "dramatic", "sunset", "neon", "daylight"):
                with self.subTest(size=size, preset=preset):
                    rig_dir = self.tmp / f"rig_{size[0]}_{preset}"
                    proj = gpy.Project("rig", dir=rig_dir, size=size)
                    seq = proj.sequence("main")
                    seq.camera("cam")
                    seq.light_rig(preset, prefix="relight", shadow=0.4)
                    proj.save()
                    relit_dir = self.tmp / f"relit_{size[0]}_{preset}"
                    World(frame="legacy_y_down", size=size, out_dir=relit_dir).relight(preset, shadow=0.4).save()

                    def places(folder: Path) -> dict:
                        # Each light whole: where it is, and its kind, color and strength.
                        sheet = json.loads(self.gauge("world", "sheet", str(folder)))
                        return {light["id"]: light for light in sheet["lights"]}

                    self.assertEqual(places(relit_dir), places(rig_dir))

    def test_a_world_kept_in_an_anchor_clip_loads_as_it_did_and_is_saved_as_a_document_says_it_now(self):
        """A world a Gauge of before saved kept what its clips could not say in the `.glb` of a
        disabled `world_meta` clip, and named an environment shell `bg_shell...`. It loads as it
        did; a save writes it in the sequence's `world` block, with the shell's role, and takes
        the clip away; and it loads as the same world again."""
        self.need_gauge()
        anchor = Scene3D(
            name="world",
            asset_extras={
                "gauge": {
                    "schema": "gauge.world.v2",
                    "duration_s": 1.3,
                    "camera_base_keys": [{"t": 0.0, "x": 0.0, "y": 0.0, "z": -0.5, "pan": 5.0, "tilt": 0.0, "roll": 0.0, "fov": 40.0}],
                    "objects": {"hero": {"retime": [2.0, 0.1]}},
                }
            },
        )
        (self.tmp / "assets").mkdir()
        (self.tmp / "assets/world_old.glb").write_bytes(anchor.to_glb_bytes())
        (self.tmp / "assets/sky.glb").write_bytes(triangle(5).to_glb_bytes())
        (self.tmp / "assets/hero.glb").write_bytes(triangle(2).to_glb_bytes())
        (self.tmp / "project.gauge").write_text(
            "gauge 1\n"
            'project name="old"\n'
            "sequence main rate=24 size=320x180 audio=48000\n"
            "  track CAM video\n"
            "    clip cam gen=camera@1 at=0f dur=31f\n"
            "      set x=0 y=0 z=0 pan=10 tilt=0 roll=0 fov=40\n"
            "  track V1 video\n"
            "    clip bg_shell_sky gen=mesh@1 at=0f dur=31f\n"
            '      set file="assets/sky.glb" height=3 z=3 three_d=true unlit=true\n'
            "  track V2 video\n"
            "    clip hero gen=mesh@1 at=0f dur=31f\n"
            '      set file="assets/hero.glb" height=0.5 z=0.5 three_d=true unlit=true\n'
            "  track META video\n"
            "    clip world_meta gen=mesh@1 at=0f dur=31f enabled=false\n"
            '      set file="assets/world_old.glb"\n',
            encoding="utf-8",
        )
        old = World.load(self.tmp)
        self.assertEqual(old.duration_s, 1.3)
        self.assertEqual((old.obj("hero").time_scale, old.obj("hero").time_offset), (2.0, 0.1))
        self.assertTrue(old.camera.delta_applied)
        self.assertEqual(old.camera._base_keys[0].pan, 5.0)
        self.assertEqual((old.obj("bg_shell_sky").role, old.obj("hero").role), ("shell", "foreground"))
        sheet = json.loads(self.gauge("world", "sheet", str(self.tmp)))

        old.save()
        doc = (self.tmp / "project.gauge").read_text(encoding="utf-8")
        self.assertNotIn("world_meta", doc)
        self.assertIn("\n  world frame=legacy_y_down seconds=1.3\n", doc)
        self.assertIn("\n    object hero retime=2,0.1\n", doc)
        self.assertIn("role=shell", clip_line(doc, "bg_shell_sky"))
        self.assertNotIn("role=", clip_line(doc, "hero"))
        assert_worlds_equal(old, World.load(self.tmp))
        self.assertEqual(json.loads(self.gauge("world", "sheet", str(self.tmp))), sheet)

    def test_an_environment_shell_is_a_mesh_whose_role_says_so(self):
        """A mesh's role is the world's word for what it is, kept by its clip whatever its id:
        a shell or a plate is written `role=`, comes back after a load, and an edit to it
        writes the role, not an id. A mesh given no role and named as a shell was before roles
        (`bg_shell...`) is one still, as it was for a script of before."""
        self.need_gauge()
        w = World(frame="legacy_y_down", size=(320, 180), fps=24.0, duration_s=1.0, out_dir=self.tmp)
        w.add_scene3d("sky", triangle(5), pos=(0.0, 0.0, 3.0), height=3.0).role = "shell"
        w.add_scene3d("far", triangle(3), pos=(0.0, 0.0, 2.0), height=1.0).role = "plate"
        w.add_scene3d("bg_shell_room", triangle(4), pos=(0.0, 0.0, 2.5), height=2.0)
        w.add_scene3d("bg_shell_actor", triangle(2), pos=(0.0, 0.0, 0.5), height=0.5).role = "foreground"
        w.save()
        doc = (self.tmp / "project.gauge").read_text(encoding="utf-8")
        self.assertIn("role=shell", clip_line(doc, "sky"))
        self.assertIn("role=plate", clip_line(doc, "far"))
        self.assertIn("role=shell", clip_line(doc, "bg_shell_room"))
        # Named as a shell was before roles, but a thing in front: the document says so.
        self.assertIn("role=foreground", clip_line(doc, "bg_shell_actor"))
        b = World.load(self.tmp)
        ids = ("sky", "far", "bg_shell_room", "bg_shell_actor")
        self.assertEqual([b.obj(i).role for i in ids], ["shell", "plate", "shell", "foreground"])
        b.obj("far").role = "foreground"
        script = b.to_edit_script(self.tmp / "project.gauge")
        self.assertIn("visual_mesh far ", script)
        self.assertNotIn("role=plate", script)
        with self.assertRaisesRegex(ValueError, "role"):
            WorldObject(id="x", kind="python_3d", role="backdrop")

    def test_a_project_reads_back_with_the_same_roles_written_whole_or_as_an_edit(self):
        """A `Project`'s clips have one role whichever way it is written: as a whole document
        (`to_gauge`) or as an edit of one already there (`to_edit_script`). A mesh given no role
        and named `bg_shell...` is a shell either way, as before roles."""
        self.need_gauge()

        def build(folder: Path) -> gpy.Project:
            proj = gpy.Project("roles", dir=folder, size=(320, 180))
            seq = proj.sequence("main")
            seq.mesh("bg_shell_room", kind="box", height=4.0, z=2.0, track="V1")
            seq.mesh("prop", kind="box", height=0.5, z=1.0, track="V2")
            seq.mesh("far", kind="box", height=1.0, z=3.0, track="V3", role="plate")
            seq.mesh("bg_shell_actor", kind="box", height=0.5, z=0.5, track="V4", role="foreground")
            return proj

        def roles(doc: Path) -> dict[str, str]:
            view = gpy.read_project(doc)
            return {
                clip["id"]: clip.get("role", "foreground")
                for seq in view["sequences"]
                for track in seq["tracks"]
                for clip in track["clips"]
            }

        whole = self.tmp / "whole"
        build(whole).save()
        edited = self.tmp / "edited"
        edited.mkdir()
        (edited / "project.gauge").write_text('gauge 1\nproject name="roles"\n', encoding="utf-8")
        script = build(edited).to_edit_script(edited / "project.gauge")
        self.gauge("edit", str(edited / "project.gauge"), "--script", "-", input_text=script)
        want = {"bg_shell_room": "shell", "prop": "foreground", "far": "plate", "bg_shell_actor": "foreground"}
        self.assertEqual(roles(whole / "project.gauge"), want)
        self.assertEqual(roles(edited / "project.gauge"), want)

    def test_the_engine_reads_a_title_of_any_characters(self):
        """The document of such titles is one the engine takes, which ends a line at a newline
        alone, a carriage return among them: the SDK writes that as `\\r`, an escape the engine
        reads."""
        self.need_gauge()
        w, said = world_of_titles(self.tmp, carriage_return=True)
        w.save()
        self.assertTrue(json.loads(self.gauge("check", str(self.tmp)))["ok"])
        sheet = json.loads(self.gauge("world", "sheet", str(self.tmp)))
        self.assertEqual([o["id"] for o in sheet["objects"]], list(said))

    def test_a_document_in_the_engines_writing_syncs_as_the_same_one_in_plain_frames(self):
        """A document is read as the engine reads it. One that writes its times as the engine
        may (a rate as a fraction, a timecode from the sequence's origin, flicks) moves a
        world's camera as the same document in plain frames does."""
        self.need_gauge()
        head = 'gauge 1\nproject name="p"\n\n'
        plain = head + (
            "sequence main rate=29.97 size=320x180\n"
            "  track CAM video\n"
            "    clip cam gen=camera@1 at=30f dur=60f\n"
            "      set x={0f:0 30f:1:ease} y=0 z=-3 pan=0 tilt=0 roll=0 fov={0f:40 45f:30}\n"
        )
        engine = head + (
            "sequence main rate=30000/1001 size=320x180 start=01:00:00:00\n"
            "  track CAM video\n"
            "    clip cam gen=camera@1 at=01:00:01:00 dur=1412611200fl\n"
            "      set x={0f:0 706305600fl:1:ease} y=0 z=-3 pan=0 tilt=0 roll=0 fov={0f:40 45f:30}\n"
        )
        moves = []
        for name, text in (("plain", plain), ("engine", engine)):
            root = self.tmp / name
            root.mkdir()
            (root / "project.gauge").write_text(text, encoding="utf-8")
            w = World(frame="legacy_y_down", size=(320, 180), fps=29.97, duration_s=4.0, out_dir=root)
            w.sync_from_project(root)
            moves.append([k.to_dict() for k in w.camera.keys])
        self.assertEqual([k["x"] for k in moves[0]], [0.0, 1.0, 1.0])
        # To a ten-thousandth: 29.97 and 30000/1001 put a frame a millionth of a second apart.
        self.assertEqual(len(moves[1]), len(moves[0]))
        for mine, theirs in zip(moves[1], moves[0]):
            for name, value in theirs.items():
                self.assertAlmostEqual(mine[name], value, places=4, msg=name)

    def test_a_document_the_engine_does_not_take_still_syncs_and_says_what_the_engine_said(self):
        """A document the engine refuses can still be read from, as it could before the engine
        read documents, and the engine's own words for the line are passed on."""
        self.need_gauge()
        (self.tmp / "project.gauge").write_text(
            'gauge 1\nproject name="p"\n\nsequence main rate=24 size=320x180\n  track CAM video\n'
            "    clip cam gen=camera@1 at=0f dur=24f\n      set x={0f:0 12f:2} color=#FFF\n",
            encoding="utf-8",
        )
        w = World(frame="legacy_y_down", size=(320, 180), fps=24.0, duration_s=1.0, out_dir=self.tmp)
        with self.assertWarnsRegex(UserWarning, "line 7"):
            w.sync_from_project(self.tmp)
        self.assertEqual([(k.t, k.x) for k in w.camera.keys], [(0.0, 0.0), (0.5, 2.0)])

    def test_an_edit_script_is_run_by_the_engine_and_sets_only_what_it_sets(self):
        """An edit script is the engine's to read: what its `world set` block says is applied on
        this world as it is now, saved or not. A script the engine refuses changes nothing and says
        why."""
        self.need_gauge()
        w = World(frame="legacy_y_down", size=(320, 180), fps=24.0, duration_s=1.0, out_dir=self.tmp / "w")
        w.camera = WorldCamera([CameraKey(t=0.0, x=0.0, y=0.25, z=-2.0)], aspect=w.aspect)
        target = World(frame="legacy_y_down", size=(320, 180), fps=24.0, duration_s=1.0, out_dir=self.tmp / "t")
        target.camera = WorldCamera(
            [CameraKey(t=0.0, x=0.0, y=0.25, z=-2.0), CameraKey(t=0.5, x=3.0, y=0.25, z=-2.0)],
            aspect=target.aspect,
        )
        script = self.tmp / "edit.gauge"
        script.write_text(_world_set_script(target.to_gauge()), encoding="utf-8")
        w.sync_from_project(script)
        self.assertEqual(len(w.camera.keys), 2)
        for got, want in zip(w.camera.keys, [(0.0, 0.0, 0.25, -2.0), (0.5, 3.0, 0.25, -2.0)]):
            self.assertAlmostEqual(got.t, want[0], places=4)
            self.assertAlmostEqual(got.x, want[1], places=4)
            self.assertAlmostEqual(got.y, want[2], places=4)
            self.assertAlmostEqual(got.z, want[3], places=4)
        self.assertFalse((self.tmp / "w" / "project.gauge").exists())

        script.write_text("use main\nset nobody x=1\n", encoding="utf-8")
        with self.assertRaisesRegex(gpy.GaugeError, "nobody"):
            w.sync_from_project(script)
        self.assertEqual([round(k.x, 4) for k in w.camera.keys], [0.0, 3.0])

    def test_a_key_between_two_of_another_number_is_what_the_engines_curve_comes_to(self):
        """A legacy document whose camera is keyed on x at frames 0 and 24 (eased in) and on y at
        0, 12 and 24 syncs with a key at frame 12 whose x is a quarter of the way."""
        self.need_gauge()
        w = World(frame="legacy_y_down", size=(320, 180), fps=24.0, duration_s=1.0, out_dir=self.tmp / "w")
        w.camera = WorldCamera([CameraKey(t=0.0, x=0.0, y=0.0, z=-2.0)], aspect=w.aspect)
        legacy_doc = self.tmp / "legacy.gauge"
        legacy_doc.write_text(
            'gauge 1\nproject name="p"\n\nsequence main rate=24 size=320x180\n  track CAM video\n'
            "    clip cam gen=camera@1 at=0f dur=25f\n"
            "      set x={0f:0:ease-in 24f:4} y={0f:0 12f:0.5 24f:0} z=-2\n",
            encoding="utf-8",
        )
        w.sync_from_project(legacy_doc)
        self.assertEqual([(k.t, k.x, k.y) for k in w.camera.keys], [(0.0, 0.0, 0.0), (0.5, 1.0, 0.5), (1.0, 4.0, 0.0)])

    def test_a_world_at_another_rate_than_its_document_has_the_engines_curve_between_keys(self):
        """A world that counts 30 frames to the second reads a document written at 24: the
        camera's key half a second in is on the world's frame 15, and its x there is what the
        document's eased curve comes to, a quarter of the way, as it is for a world at 24."""
        self.need_gauge()
        (self.tmp / "project.gauge").write_text(
            'gauge 1\nproject name="p"\n\nsequence main rate=24 size=320x180\n  track CAM video\n'
            "    clip cam gen=camera@1 at=0f dur=48f\n"
            "      set x={0f:0:ease-in 24f:4} y={0f:0 12f:0.5 24f:0} z=-3\n",
            encoding="utf-8",
        )
        for fps in (24.0, 30.0):
            w = World(frame="legacy_y_down", size=(320, 180), fps=fps, duration_s=2.0, out_dir=self.tmp / f"w{fps}")
            w.sync_from_project(self.tmp)
            self.assertEqual(
                [(k.t, k.x, k.y) for k in w.camera.keys], [(0.0, 0.0, 0.0), (0.5, 1.0, 0.5), (1.0, 4.0, 0.0)], fps
            )

    def test_a_world_saves_each_key_with_the_easing_its_document_gave_it(self):
        """A legacy eased camera and title load their evaluated curve keys, save cleanly to
        Layer-P without forcing geodesic interpolation on a non-geodesic camera, and round-trip
        byte-for-byte on subsequent load -> save."""
        self.need_gauge()
        src = self.tmp / "src"
        src.mkdir()
        (src / "project.gauge").write_text(
            'gauge 1\nproject name="p"\n\nsequence main rate=24 size=320x180\n  track CAM video\n'
            "    clip cam gen=camera@1 at=0f dur=48f\n"
            "      set x={0f:0:ease-in 24f:4:hold 47f:0} y=0 z=-3 pan=0 tilt=0 roll=0 fov=40\n"
            "  track T video\n    clip t1 gen=title@1 at=0f dur=48f\n"
            '      set text="hi" three_d=true x={0f:0:ease 24f:0.2:hold 48f:0} y={0f:0:ease-in 48f:1} z=0\n',
            encoding="utf-8",
        )
        out = self.tmp / "out"
        loaded_src = World.load(src)
        loaded_src.save(out)
        saved = (out / "project.gauge").read_text(encoding="utf-8")
        cam_knots = pose_spline_knots(saved, "cam")
        self.assertEqual(len(cam_knots), 3)
        self.assertAlmostEqual(cam_knots[1][1]["pos"][0], 4.0 * (320.0 / 180.0), places=4)
        self.assertFalse(loaded_src.camera.geodesic)
        self.assertNotIn("gpy_cam_pose domain=cam port=se3_pose t=0 interp=se3_lie_spline", saved)
        # Held, the title's x is still 0.2 (world 0.2 * aspect) on frame 47; y is (47/48)^2.
        t1_knots = pose_spline_knots(saved, "t1")
        self.assertAlmostEqual(t1_knots[2][1]["pos"][0], 0.2 * (320.0 / 180.0), places=4)
        self.assertAlmostEqual(t1_knots[2][1]["pos"][1], (47.0 / 48.0) ** 2, places=4)
        World.load(out).save(out)
        self.assertEqual((out / "project.gauge").read_text(encoding="utf-8"), saved)

    def test_an_edit_script_unsays_what_it_resets_and_is_run_in_the_worlds_own_sequence(self):
        """Removing optional fields (`handles=`, `parent=`) via a `world set` edit script clears
        them in the world, updating them sets the new value, and a world whose document names its
        sequence otherwise is synced from a script that uses that name."""
        self.need_gauge()
        root = self.tmp / "w"
        w = full_world(root)
        w.save()
        doc0 = (root / "project.gauge").read_text(encoding="utf-8")
        self.assertIn('handles="1:0.02,-0.01,0 handle_2_x:0,0.03,0,0,0,10"', set_line(doc0, "stage"))
        self.assertEqual(w.obj("prop").parent_id, "actor")
        script = self.tmp / "edit.gauge"
        cleared_doc = doc0.replace(' handles="1:0.02,-0.01,0 handle_2_x:0,0.03,0,0,0,10"', "").replace(" parent=actor", "")
        script.write_text(_world_set_script(cleared_doc), encoding="utf-8")
        w.sync_from_project(script)
        self.assertIsNone(w.obj("prop").parent_id)
        w.save()
        doc1 = (root / "project.gauge").read_text(encoding="utf-8")
        self.assertNotIn("handles=", set_line(doc1, "stage"))

        with_handles = doc1.replace(clip_line(doc1, "stage"), clip_line(doc1, "stage") + ' handles="0:0.05,0,0"')
        script.write_text(_world_set_script(with_handles), encoding="utf-8")
        w.sync_from_project(script)
        w.save()
        self.assertIn('handles="0:0.05,0,0"', set_line((root / "project.gauge").read_text(encoding="utf-8"), "stage"))

        elsewhere = self.tmp / "shot"
        shutil.copytree(root, elsewhere)
        doc = elsewhere / "project.gauge"
        shot_doc = doc.read_text(encoding="utf-8").replace("sequence main", "sequence shot")
        doc.write_text(shot_doc, encoding="utf-8")
        there = World.load(elsewhere)
        panned = World.load(elsewhere)
        panned.camera = WorldCamera([CameraKey(t=0.0, pan=33.0, z=-2.0)], aspect=panned.aspect)
        script.write_text(_world_set_script(panned.to_gauge(sequence="shot"), seq="shot"), encoding="utf-8")
        there.sync_from_project(script)
        self.assertAlmostEqual(there.camera.keys[0].pan, 33.0, places=4)

    def test_a_world_at_a_rate_near_an_ntsc_one_keeps_its_frames_through_a_save(self):
        """A world's rate is the one its document writes: at 23.98, which the engine counts as
        24000/1001, a key thousands of frames in loads on the frame it was saved on."""
        self.need_gauge()
        w = World(frame="legacy_y_down", size=(320, 180), fps=23.98, duration_s=200.0, out_dir=self.tmp)
        w.camera = WorldCamera(
            [CameraKey(t=frame / 23.98, x=x, z=-2.0) for frame, x in ((0, 0.0), (4000, 1.0), (4700, 2.0))],
            aspect=w.aspect,
        )
        w.save()
        loaded = World.load(self.tmp)
        self.assertEqual(loaded.fps, 23.98)
        self.assertEqual([round(k.t * 23.98) for k in loaded.camera.keys], [0, 4000, 4700])

    def test_gauge_world_sheet_of_a_saved_world_is_its_matrix_sheet(self):
        """`gauge world sheet <dir>`, computed by the engine from `project.gauge` and the `.glb`
        extras, is `World.matrix_sheet()`, before the save and after a load."""
        self.need_gauge()
        w = full_world(self.tmp)
        w.save()
        rust = _normal_zeros(json.loads(self.gauge("world", "sheet", str(self.tmp))))
        self.assertEqual(rust["schema"], "gauge.world.sheet.v1")
        self.assertEqual([o["id"] for o in rust["objects"]], ["stage", "actor", "ghost", "prop", "lost", "ttl"])
        self.assertEqual(rust, _normal_zeros(w.matrix_sheet()))
        self.assertEqual(rust, _normal_zeros(World.load(self.tmp).matrix_sheet()))

    def test_a_camera_and_an_object_at_one_point_say_one_place_whatever_the_frames_shape(self):
        """The sheet's camera says its lens's numbers, `x` in frame widths and `z` from where a
        camera rests, and beside them its `eye` in the units an object's `origin` is in: with a
        camera and an object at one point of the world the two are the same numbers, in a wide
        frame and a tall one, and the engine's camera is the SDK's."""
        self.need_gauge()
        for size in ((1280, 720), (720, 1280)):
            for n, point in enumerate(((0.4, -0.25, 0.7), (-0.615, 0.1, -1.2), (0.0, 0.0, 0.0))):
                with self.subTest(size=size, point=point):
                    folder = self.tmp / f"eye_{size[0]}_{n}"
                    w = World(frame="legacy_y_down", size=size, fps=30.0, duration_s=1.0, out_dir=folder)
                    w.camera = WorldCamera([CameraKey.from_eye(point, w.aspect, pan=7.0, fov=35.0)], aspect=w.aspect)
                    w.add_scene3d("thing", triangle(), pos=point, height=0.2)
                    w.save()
                    sheet = _normal_zeros(json.loads(self.gauge("world", "sheet", str(folder))))
                    self.assertEqual(sheet["camera"]["t0"]["eye"], sheet["objects"][0]["origin"])
                    self.assertEqual(sheet["camera"]["t0"]["eye"], [round(v, 3) for v in point])
                    self.assertEqual(sheet["camera"], _normal_zeros(w.matrix_sheet()["camera"]))
                    self.assertEqual(sheet["camera"], _normal_zeros(World.load(folder).matrix_sheet()["camera"]))

    def test_an_edit_script_leaves_each_live_clip_where_the_project_asks_whatever_the_clock(self):
        """A project's edit script over a live document moves and trims a clip to the frames
        the project's own document gives it, counted as the engine counts them: at a rate
        near an NTSC one past the first minute, on a sequence that starts at an hour, for a
        second that ends on half a frame and for a drop-frame timecode. A clip already there
        is not moved."""
        self.need_gauge()

        def placed(text):
            said = json.loads(self.gauge("check", "-", "--view", input_text=text).split("\n", 1)[0])
            return {
                clip["id"]: (track["id"], clip["startFrame"], clip["durationFrames"])
                for seq in said["view"]["sequences"]
                for track in seq["tracks"]
                for clip in track["clips"]
            }

        def project(rate, times):
            made = gpy.Project("p", rate=rate, size=(320, 180))
            seq = made.sequence("main")
            seq.track("V1")
            for n, (at, dur) in enumerate(times):
                seq.title(text=f"c{n}", track="V1", at=at, dur=dur, id=f"c{n}")
            return made

        cases = [
            (23.98, [(0, 24), (1500, 30), (4000, 48)], [(0, 24), (1502, 31), (4000, 48)]),
            (29.97, [(0, 30), ("00:02:00;04", "1s")], [(0, 30), ("00:03:00;06", "2s")]),
            (25, [(0.1, 10.5), (20.0, 0.5)], [(0.1, 10.5), (20.0, 0.5)]),
            (30, [(0.15, 0.75), (2.0, 0.35)], [(0.15, 0.35), (2.0, 0.75)]),
        ]
        for rate, before, after in cases:
            live = project(rate, before).to_gauge()
            asked = project(rate, after)
            folder = self.tmp / f"at{rate}"
            folder.mkdir()
            for spelled in ("the package's", "the engine's"):
                with self.subTest(rate=rate, document=spelled):
                    doc = folder / "project.gauge"
                    doc.write_text(live, encoding="utf-8")
                    if spelled == "the engine's":
                        # Written back by the engine, in timecodes; one starting at an hour too.
                        self.gauge("edit", str(doc), "--script", "-", input_text='set c0 text="c0"\n')
                    script = asked.to_edit_script(existing_doc=doc)
                    if before == after:
                        self.assertNotRegex(script, r"(?m)^(move|trim) ")
                    self.gauge("edit", str(doc), "--script", "-", input_text=script)
                    self.assertEqual(placed(doc.read_text(encoding="utf-8")), placed(asked.to_gauge()))

    def test_saving_into_a_document_that_holds_more_edits_it_in_place(self):
        """A `project.gauge` with other content is never rewritten whole: the world is added or
        changed through `gauge edit` (`world set`) and everything else stays as it is."""
        self.need_gauge()
        user = (
            'gauge 1\nproject name="UserEdit"\nsequence main rate=30 size=640x360\n  track V1 video\n'
            "    clip user_bg gen=solid@1 at=0f dur=48f\n      set color=#112233\n      fx kernel.fx@1 p0=0.25\n"
            '  track V_title video\n    clip user_title gen=title@1 at=0f dur=24f\n      set text="Keep Me"\n'
        )
        (self.tmp / "project.gauge").write_text(user, encoding="utf-8")
        w = full_world(self.tmp)
        script = w.to_edit_script(self.tmp / "project.gauge")
        self.assertEqual((self.tmp / "project.gauge").read_text(encoding="utf-8"), user)
        self.assertIn("visual_mesh actor ", script)

        w.save()
        doc = (self.tmp / "project.gauge").read_text(encoding="utf-8")
        for kept in ('project name="UserEdit"', "clip user_bg", "p0=0.25", "clip user_title", 'text="Keep Me"'):
            self.assertIn(kept, doc)
        self.assertTrue(json.loads(self.gauge("check", str(self.tmp)))["ok"])
        loaded = World.load(self.tmp)
        assert_worlds_equal(w, loaded)
        first = stamp(self.tmp)
        loaded.save()
        self.assertEqual(stamp(self.tmp), first)

        # A light the world drops is removed from physics.lights, and comes back under its id in order.
        loaded.clear_lights()
        loaded.add_light("rim", kind="directional", pos=(0.4, 0.5, -0.6), intensity=0.8)
        loaded.save()
        doc = (self.tmp / "project.gauge").read_text(encoding="utf-8")
        self.assertNotIn("light key kind=", doc)
        self.assertIn("light rim kind=directional", doc)
        self.assertIn("clip user_bg", doc)
        again = World.load(self.tmp)
        assert_worlds_equal(loaded, again)
        again.add_light("key", kind="point", pos=(-0.6, -0.5, -0.5), intensity=1.1)
        again.save()
        self.assertEqual([lt.id for lt in World.load(self.tmp).lights], ["rim", "key"])
        assert_worlds_equal(again, World.load(self.tmp))
        self.assertTrue(json.loads(self.gauge("check", str(self.tmp)))["ok"])

    def test_the_engine_takes_the_keyed_handles_a_save_writes_back(self):
        """Handles keyed through `gauge edit` (`world set`) bend the mesh from key to key, and a
        save keeps them: one that writes the document anew and one that edits it in place through
        `gauge edit` both leave a document the engine checks, with the same handles and the same
        frames."""
        self.need_gauge()
        root = self.tmp / "w"
        doc_path = root / "project.gauge"
        w = World(frame="legacy_y_down", size=(320, 180), fps=24.0, duration_s=1.0, out_dir=root)
        w.add_scene3d("b", skinned(), pos=(0.0, 0.0, 0.0), height=0.5)
        w.add_title("ttl", "one").hide()
        w.save()
        keyed = 'handles="{0f:0:0,0,0 12f:0:0.1,0,0,0,0,10;handle_1_x:0,0.2,0:ease 24f:handle_1_x:0,0.1,0,45,0,0:0.3,0,0.7,1}"'
        base_doc = doc_path.read_text(encoding="utf-8")
        edited_doc = base_doc.replace(clip_line(base_doc, "b"), f"{clip_line(base_doc, 'b')} {keyed}")
        self.gauge("edit", str(doc_path), "--script", "-", input_text=_world_set_script(edited_doc))
        self.assertIn(keyed, set_line(doc_path.read_text(encoding="utf-8"), "b"))

        def frames() -> list[bytes]:
            self.assertTrue(json.loads(self.gauge("check", str(root)))["ok"])
            shown = []
            for at in ("0f", "12f", "24f"):
                self.gauge("frame", str(doc_path), "--at", at, "--out", str(self.tmp / f"{at}.png"))
                shown.append((self.tmp / f"{at}.png").read_bytes())
            return shown

        bent = frames()
        self.assertEqual(len(set(bent)), 3, "the keyed handles do not bend the mesh from key to key")

        # A hidden title's text shows in no frame: only the document changes.
        loaded = World.load(root)
        loaded.obj("ttl").title_text = "two"
        loaded.save()
        doc = doc_path.read_text(encoding="utf-8")
        self.assertIn('text="two"', doc)
        self.assertIn(keyed, set_line(doc, "b"))
        self.assertEqual(frames(), bent)

        # With a clip of someone else's in it, the document is edited in place.
        doc_path.write_text(
            doc + '  track U1 video\n    clip user_note gen=title@1 at=0f dur=24f enabled=false\n      set text="Keep Me"\n',
            encoding="utf-8",
        )
        loaded = World.load(root)
        loaded.obj("ttl").title_text = "three"
        loaded.save()
        doc = doc_path.read_text(encoding="utf-8")
        for kept in ('text="three"', "clip user_note", 'text="Keep Me"'):
            self.assertIn(kept, doc)
        self.assertIn(keyed, set_line(doc, "b"))
        self.assertEqual(frames(), bent)

    def test_footage_is_packed_beside_the_engines_picture(self) -> None:
        gauge_bin = self.need_gauge()
        root = self.tmp / "footage"
        root.mkdir(parents=True, exist_ok=True)
        proj = gpy.Project("Footage", dir=root, rate=24, size=(160, 90))
        seq = proj.sequence("main", rate=24, size=(160, 90))
        seq.shape("bg1", track="V1", at=0.0, dur="12f", width=1.0, height=1.0, fill="#223344")
        seq.mesh("b1", kind="box", track="V2", at=0.0, dur="12f", z=2.0)
        plain = proj.export_gpb2(root / "plain.gpb2", frames="0..1", cpu=True, gauge_bin=gauge_bin)
        self.assertNotIn("footage_rgb", plain["tensors"])
        behind = proj.export_gpb2(
            root / "behind.gpb2", frames="0..1", footage="behind", cpu=True, gauge_bin=gauge_bin
        )
        for tensor in ("footage_rgb", "footage_alpha", "precision"):
            self.assertIn(tensor, behind["tensors"])


class EngineContract(WorldCase):
    def test_the_gauge_found_speaks_what_this_package_was_written_against(self) -> None:
        said = gpy.engine_contract(self.need_gauge())
        self.assertEqual(said["gauge"], gpy.__version__)
        self.assertEqual(said["cli"], gpy.CLI_CONTRACT)
        for schema in gpy.contract.SCHEMAS:
            self.assertIn(schema, said["schemas"])
        for feature in gpy.contract.REQUIRES:
            self.assertIn(feature, said["features"])

    @unittest.skipIf(os.name == "nt", "the stand-in `gauge` is a script with a `#!` line")
    def test_a_gauge_of_another_contract_is_refused_before_it_is_run(self) -> None:
        """A `gauge` that speaks another version of the commands, one that lacks a schema this
        package writes and one too early to have what it relies on are refused by name; one from before `gauge contract` is no engine
        to ask, as one that is missing. No command of any is run."""
        ran = self.tmp / "ran"
        (self.tmp / "project.gauge").write_text('gauge 1\nproject name="p"\n')
        theirs = {
            "gauge": "9.9.9",
            "cli": gpy.CLI_CONTRACT,
            "ipc": 1,
            "mcp": "x",
            "schemas": list(gpy.contract.SCHEMAS),
            "features": list(gpy.contract.REQUIRES),
        }
        for name, said, expected, refusal in (
            ("newer", {**theirs, "cli": gpy.CLI_CONTRACT + 1}, "command contract", gpy.ContractMismatch),
            ("lacking", {**theirs, "schemas": ["gauge.world.v2"]}, "gauge.world.sheet.v1", gpy.ContractMismatch),
            ("early", {**theirs, "features": ["errors-json"]}, "proposals-json", gpy.ContractMismatch),
            ("older", None, "older than this SDK", gpy.EngineUnavailable),
        ):
            stand_in = self.tmp / f"gauge_{name}"
            answer = "sys.exit(2)" if said is None else f"print({json.dumps(json.dumps(said))})"
            stand_in.write_text(
                f"#!{sys.executable}\nimport sys\n"
                f"if sys.argv[1:] == ['contract']:\n    {answer}\n"
                f"else:\n    open({str(ran)!r}, 'w').close()\n"
            )
            stand_in.chmod(0o755)
            with mock.patch.dict(os.environ, {"GAUGE_BIN": str(stand_in)}):
                with self.assertRaises(refusal) as refused:
                    gpy.read_project(self.tmp)
            self.assertIn(expected, str(refused.exception), name)
            self.assertIn(str(stand_in), str(refused.exception), name)
        self.assertFalse(ran.exists())

    def test_a_document_is_not_read_with_no_engine_to_read_it(self):
        """The engine is the one reader of a document: with a `gauge` that gives no answer a
        world is not synced from one by some other reading of its lines, and says so."""
        (self.tmp / "project.gauge").write_text(
            'gauge 1\nproject name="p"\n\nsequence main rate=24 size=320x180\n  track CAM video\n'
            "    clip cam gen=camera@1 at=0f dur=24f\n      set x={0f:0 12f:2}\n",
            encoding="utf-8",
        )
        stand_in = self.tmp / "gauge_silent"
        stand_in.write_text(f"#!{sys.executable}\nimport sys\nsys.exit(2)\n")
        stand_in.chmod(0o755)
        w = World(frame="legacy_y_down", size=(320, 180), fps=24.0, duration_s=1.0, out_dir=self.tmp)
        before = [(k.t, k.x) for k in w.camera.keys]
        with mock.patch.dict(os.environ, {"GAUGE_BIN": str(stand_in)}):
            with self.assertRaises(gpy.EngineUnavailable):
                w.sync_from_project(self.tmp)
        self.assertEqual([(k.t, k.x) for k in w.camera.keys], before)


class CodedFailures(WorldCase):
    def test_a_failed_command_says_which_failure_it_is_and_only_an_unreachable_gauged_is_gone_around(self) -> None:
        """A `gauge` command that fails raises with the engine's own code. `fallback_direct`
        goes by it: with no gauged to start, the edit is applied to the document itself, and
        without the fallback that same failure is raised, said to be the engine out of reach."""
        self.need_gauge()
        project = gpy.Project("coded", dir=self.tmp)
        sequence = project.sequence("s1", rate=24, size=(320, 180))
        sequence.shape("mark", dur="12f", width=0.2, height=0.2, fill="#30d060")
        no_gauged = str(self.tmp / "no-gauged")

        with self.assertRaises(gpy.GaugeError) as refused:
            project.stage_proposal(gauged=no_gauged)
        self.assertEqual(refused.exception.code, "RUNTIME_UNAVAILABLE")
        self.assertTrue(refused.exception.engine_unreachable)
        self.assertIn("no-gauged", refused.exception.message)

        applied = project.stage_proposal(gauged=no_gauged, fallback_direct=True)
        self.assertTrue(applied["ok"], applied)
        self.assertIn("clip mark", (self.tmp / "project.gauge").read_text(encoding="utf-8"))

        # A failure that is the document's own, not the engine being away: its code says so.
        with self.assertRaises(gpy.GaugeError) as failed:
            project._run_gauge(["inspect", str(self.tmp / "none.gauge"), "--at", "0"])
        self.assertEqual(failed.exception.code, "FAILED")
        self.assertFalse(failed.exception.engine_unreachable)
        self.assertIn("none.gauge", failed.exception.message)


class ReadProject(WorldCase):
    def test_a_script_reads_back_the_clips_it_wrote_as_the_engine_counts_them(self):
        """A script computes on the project it is run in: what a `Project` writes,
        `read_project` gives back as data, in the engine's whole frames."""
        self.need_gauge()
        rnd = random.Random(7)
        project = gpy.Project("read", dir=self.tmp)
        seq = project.sequence("main", rate=24, size=(320, 180))
        wrote = {}
        at = 0
        for index in range(12):
            dur = rnd.randrange(1, 90)
            wrote[f"t{index}"] = (at, dur)
            seq.title(f"line {index}", f"t{index}", track="V1", at=f"{at}f", dur=f"{dur}f")
            at += dur
        project.save()
        for source in (self.tmp, self.tmp / "project.gauge"):
            (main,) = gpy.read_project(source)["sequences"]
            self.assertEqual((main["width"], main["height"], main["fps"]), (320, 180, 24.0))
            read = {clip["id"]: (clip["startFrame"], clip["durationFrames"]) for track in main["tracks"] for clip in track["clips"]}
            self.assertEqual(read, wrote)
        (self.tmp / "project.gauge").write_text("gauge 1\nnot a document\n", encoding="utf-8")
        with self.assertRaises(gpy.DocumentError):
            gpy.read_project(self.tmp)
        with self.assertRaises(FileNotFoundError):
            gpy.read_project(self.tmp / "nowhere")

class SavedAsWritten(WorldCase):
    def test_saving_says_what_the_engine_would_refuse(self):
        """`Project.save` writes whatever it was given, and a property a clip does not have is
        only found when the document is drawn. Saving says so then and there, and says nothing
        of a document the engine takes."""
        self.need_gauge()
        project = gpy.Project("said", dir=self.tmp)
        sequence = project.sequence("s1", rate=24, size=(320, 180))
        sequence.shape("mark", dur="12f", width=0.2, height=0.2, fill="#30d060")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            project.save()
        sequence.shape("wrong", dur="12f", colour="#30d060")
        with self.assertWarnsRegex(UserWarning, "colour"):
            written = project.save()
        self.assertIn("colour", written.read_text(encoding="utf-8"))


@NEEDS_NUMPY
class KnownLens(WorldCase):
    def test_a_slide_past_a_wall_is_a_move_once_the_lens_is_known(self):
        """A wall sliding across the picture is a camera turning or a camera moving: with the
        lens given (`gauge world track --fov`), the engine's tracker tells them apart, and
        `WorldCamera.from_track_camera` takes the camera it solved."""
        self.need_gauge()
        if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
            self.skipTest("no `ffmpeg` and `ffprobe` on the path: a video can be neither written nor read")
        rng = np.random.default_rng(3)
        wall = np.kron(rng.integers(0, 256, (30, 70, 3), dtype=np.uint8), np.ones((6, 6, 1), np.uint8))
        frames = [wall[:, 4 * n : 4 * n + 320] for n in range(16)]
        video = self.tmp / "slide.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "320x180", "-framerate", "12"]
            + ["-i", "-", "-c:v", "mpeg4", "-q:v", "2", "-pix_fmt", "yuv420p", str(video)],
            input=b"".join(np.ascontiguousarray(frame).tobytes() for frame in frames),
            check=True,
        )
        ends = {}
        for name, lens in (("known", ["--fov", "40"]), ("unknown", [])):
            track = json.loads(self.gauge("world", "track", str(video), "--max-frames", "8", *lens))
            ends[name] = WorldCamera.from_track_camera(track, aspect=320 / 180).keys[-1]
        for no_lens in ("0", "-10", "200", "nan"):
            refused = subprocess.run(
                [self.need_gauge(), "world", "track", str(video), f"--fov={no_lens}"], capture_output=True, text=True
            )
            self.assertNotEqual(refused.returncode, 0, no_lens)
            self.assertIn("--fov must be between 1 and 170 degrees", refused.stderr, no_lens)
        self.assertGreater(abs(ends["known"].x), 0.05)
        self.assertLess(abs(ends["known"].pan), 0.5)
        self.assertEqual(ends["unknown"].x, 0.0)
        self.assertGreater(abs(ends["unknown"].pan), 2.0)


class PoseNumbers(unittest.TestCase):
    """A pose's numbers are right to the last digits a float has, at every angle: the small
    ones, the ones close to half a turn, and a tilt close to straight up or down."""

    TIGHT = 1e-12

    def _unit(self, rng: random.Random) -> tuple[float, float, float]:
        while True:
            v = (rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))
            n = sum(x * x for x in v) ** 0.5
            if 0.1 < n <= 1.0:
                return (v[0] / n, v[1] / n, v[2] / n)

    def test_a_motion_made_in_two_steps_is_the_motion_made_in_one(self):
        rng = random.Random(7)
        for case in range(400):
            axis = self._unit(rng)
            angle = 10.0 ** rng.uniform(-7.0, 0.4)
            omega = tuple(a * angle for a in axis)
            v = (rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-5, 5))
            s = 10.0 ** rng.uniform(-6.0, 0.0)
            part = lambda k: SE3.exp([k * w for w in omega], [k * x for x in v])  # noqa: E731
            with self.subTest(case=case, angle=angle, s=s):
                self.assertTrue(_pose_close(part(s) @ part(1.0 - s), part(1.0), self.TIGHT))

    def test_a_turn_is_read_back_from_its_pose_at_every_angle(self):
        rng = random.Random(11)
        angles = [10.0 ** rng.uniform(-9.0, 0.0) for _ in range(150)]
        angles += [math.pi - 10.0 ** rng.uniform(-7.0, -1.0) for _ in range(150)]
        for case, angle in enumerate(angles):
            axis = self._unit(rng)
            omega = tuple(a * angle for a in axis)
            v = (rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-5, 5))
            got_omega, got_v = SE3.exp(omega, v).log()
            with self.subTest(case=case, angle=angle):
                for want, got in zip((*omega, *v), (*got_omega, *got_v)):
                    self.assertLessEqual(abs(want - got), self.TIGHT * (1.0 + abs(want)))

    def test_tilt_pan_and_roll_are_read_back_as_the_same_turn_close_to_the_pole(self):
        rng = random.Random(13)
        for case in range(400):
            tilt = rng.choice((-1.0, 1.0)) * (90.0 - 10.0 ** rng.uniform(-5.0, 0.0))
            pose = SE3.from_gauge_euler_deg(tilt, rng.uniform(-180, 180), rng.uniform(-180, 180), (0, 0, 0))
            back = SE3.from_gauge_euler_deg(*pose.to_gauge_euler_deg(), (0, 0, 0))
            with self.subTest(case=case, tilt=tilt):
                self.assertTrue(_pose_close(pose, back, self.TIGHT))

    def test_kernel_code_prop_is_always_quoted(self):
        from gpy.project import _fmt_value

        self.assertEqual(_fmt_value("(color * 2.0)", key="code"), '"(color * 2.0)"')
        self.assertEqual(_fmt_value("optics.depth_fog", key="stdlib"), "optics.depth_fog")


#: Frames of three shapes: one wider than tall, one taller than wide, and a square, which alone
#: would hide a width taken for a height.
SHAPES = ((1280, 720), (720, 1280), (720, 720))


class WorldUnits(unittest.TestCase):
    """The public API's places are in world units, and each other way of saying a place is
    turned into them by one map whose inverse is exact: a camera clip's numbers (`x` in frame
    widths, `z` from where the camera rests) and glTF's axes (`+Y` up, `+Z` toward the viewer)."""

    def test_a_camera_keys_eye_is_in_world_units_and_round_trips_whatever_the_frames_shape(self):
        rng = random.Random(17)
        for size in SHAPES:
            aspect = size[0] / size[1]
            for case in range(200):
                key = CameraKey(
                    t=rng.uniform(0, 3),
                    x=rng.uniform(-2, 2),
                    y=rng.uniform(-2, 2),
                    z=rng.uniform(-2, 2),
                    pan=rng.uniform(-170, 170),
                    tilt=rng.uniform(-80, 80),
                    roll=rng.uniform(-170, 170),
                    fov=rng.uniform(10, 120),
                )
                with self.subTest(size=size, case=case):
                    eye = key.eye(aspect)
                    self.assertEqual(eye, (key.x * aspect, key.y, key.z - kw.GAUGE_REST_DIST))
                    self.assertEqual(key.to_se3(aspect).t, eye)
                    self.assertEqual(key.basis(aspect)[0], eye)
                    back = CameraKey.from_eye(eye, aspect, t=key.t, pan=key.pan, tilt=key.tilt, roll=key.roll, fov=key.fov)
                    for name in ("x", "y", "z"):
                        self.assertAlmostEqual(getattr(back, name), getattr(key, name), delta=1e-12)
                    again = CameraKey.from_se3(key.to_se3(aspect), aspect, fov=key.fov, t=key.t)
                    self.assertTrue(_pose_close(again.to_se3(aspect), key.to_se3(aspect), 1e-9))
                    # A point the camera sees comes back from where it is seen.
                    p = key.unproject(rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0.2, 5), aspect)
                    u, v, ahead = key.project(p, aspect)
                    self.assertTrue(all(abs(a - b) < 1e-9 for a, b in zip(key.unproject(u, v, ahead, aspect), p)))

    def test_gltf_axes_turn_into_the_worlds_by_half_a_turn_that_is_its_own_inverse(self):
        from gpy import gltf_to_world, world_to_gltf
        from gpy.glb import gltf_quat_to_world, world_quat_to_gltf

        x, y, z = (gltf_to_world(axis) for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
        # glTF's up is the world's up (`-Y`), its toward-the-viewer the world's toward (`-Z`), and
        # the turn keeps handedness: x × y = z.
        self.assertEqual((x, y, z), ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)))
        cross = (x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0])
        self.assertEqual(cross, z)
        self.assertIs(Scene3D.to_world, gltf_to_world)
        self.assertIs(Scene3D.from_world, world_to_gltf)
        def turned(q, v):
            """`v` turned by the unit quaternion `q = (x, y, z, w)`."""
            u, w = q[:3], q[3]
            t = [2 * (u[1] * v[2] - u[2] * v[1]), 2 * (u[2] * v[0] - u[0] * v[2]), 2 * (u[0] * v[1] - u[1] * v[0])]
            ut = [u[1] * t[2] - u[2] * t[1], u[2] * t[0] - u[0] * t[2], u[0] * t[1] - u[1] * t[0]]
            return [v[a] + w * t[a] + ut[a] for a in range(3)]

        rng = random.Random(19)
        for case in range(300):
            p = (rng.uniform(-9, 9), rng.uniform(-9, 9), rng.uniform(-9, 9))
            q = [rng.gauss(0, 1) for _ in range(4)]
            q = [v / math.sqrt(sum(c * c for c in q)) for v in q]
            with self.subTest(case=case):
                self.assertEqual(world_to_gltf(gltf_to_world(p)), p)
                self.assertEqual(gltf_to_world(world_to_gltf(p)), p)
                # A turn said in glTF's axes, said in the world's, turns the world's point where
                # the glTF turn takes the glTF point: turning and then changing axes is changing
                # axes and then turning.
                there = gltf_to_world(turned(q, p))
                here = turned(gltf_quat_to_world(q), gltf_to_world(p))
                for a, b in zip(there, here):
                    self.assertAlmostEqual(a, b, delta=1e-12)
                back = turned(world_quat_to_gltf(q), world_to_gltf(p))
                for a, b in zip(world_to_gltf(turned(q, p)), back):
                    self.assertAlmostEqual(a, b, delta=1e-12)


class KernelAuthoringTests(unittest.TestCase):
    def test_stdlib_catalog_constants_cover_all_35_unique_ids(self):
        from gpy import STDLIB_ALL, STDLIB_EFFECTS, STDLIB_FX, STDLIB_OPTICS, STDLIB_TRANSITIONS

        self.assertEqual(len(STDLIB_ALL), 35)
        self.assertEqual(len(set(STDLIB_ALL)), 35)
        self.assertEqual(STDLIB_FX, STDLIB_OPTICS + STDLIB_EFFECTS)
        self.assertEqual(STDLIB_ALL, STDLIB_FX + STDLIB_TRANSITIONS)

    def test_kernel_and_transition_builders_validate_inputs_and_emit_project(self):
        from gpy import Kernel, Project, Transition

        with self.assertRaises(ValueError):
            Kernel.stdlib("transition.dissolve")
        with self.assertRaises(ValueError):
            Transition.stdlib("optics.depth_fog")
        with self.assertRaises(ValueError):
            Kernel.op("not_an_op")
        with self.assertRaises(ValueError):
            Kernel.conv1d([0.5, 0.5])  # even tap count rejected
        with self.assertRaises(ValueError):
            Kernel.conv1d([1.0], axis=(0.0, 0.0))
        with self.assertRaises(ValueError):
            Kernel.tone_curve([0.0, 0.0, 1.0], [0.0, 0.5, 1.0], degree=2)
        with self.assertRaises(ValueError):
            Kernel.cdl(power=(1e-13, 1.0, 1.0))

        sharpen = Kernel.conv1d([-0.25, 1.5, -0.25], normalize=False)
        self.assertIn("vec4(acc.xyz, color.w)", sharpen.params["code"])

        proj = Project("ktest")
        seq = proj.sequence("s1", rate=24, size=(128, 72))
        c1 = seq.solid("c1", track="V1", at="0f", dur="24f", color="#cc4422")
        c2 = seq.solid("c2", track="V1", at="24f", dur="24f", color="#2266cc")
        with self.assertRaises(TypeError):
            c1.fx(Transition.dissolve())
        with self.assertRaises(TypeError):
            seq.transition(c1, c2, fx=Kernel.stdlib("grade.filmic"))
        c1.fx(Kernel.color_matrix([[1.1, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.9]]))
        c1.fx(Kernel.cdl(slope=(1.05, 1.0, 0.95), offset=(0.01, 0.0, -0.01), power=(1.0, 1.0, 1.0), saturation=1.1))
        c1.fx(Kernel.tone_curve([0.0, 0.25, 0.5, 0.75, 1.0], [0.0, 0.2, 0.55, 0.85, 1.0]))
        c1.fx(Kernel.gaussian_1d(1.5, axis="x"))
        seq.transition(
            c1,
            c2,
            fx=Transition.dsl("mix(a, b, smoothstep(0.0, 1.0, u))"),
            dur="12f",
        )
        doc = proj.to_gauge()
        self.assertIn("fx kernel.fx@1 code=", doc)
        self.assertIn("transition tr_1 from=c1 to=c2 fx=kernel.transition@1", doc)

        # Updating a kernel.fx from dsl -> stdlib emits reset=... containing code and op.
        proj2 = Project("ktest")
        seq2 = proj2.sequence("s1", rate=24, size=(128, 72))
        u1 = seq2.solid("c1", track="V1", at="0f", dur="24f", color="#cc4422")
        u2 = seq2.solid("c2", track="V1", at="24f", dur="24f", color="#2266cc")
        u1.fx(Kernel.stdlib("grade.filmic", p0=0.8))
        seq2.transition(u1, u2, id="tr_1", fx=Transition.dissolve(), dur="12f")
        script = proj2.to_edit_script(existing_doc=doc)
        self.assertIn("fx c1 set 1 reset=op,code,", script)
        self.assertIn("transition set tr_1 dur=12f align=center reset=code,", script)

    def test_compile_check_verifies_python_generated_kernels_against_real_rust_compiler(self):
        from gpy import DocumentError, Kernel, Transition, compile_check
        from gpy.project import _locate_gauge_bin

        try:
            gauge_bin = _locate_gauge_bin()
        except FileNotFoundError:
            self.skipTest("gauge binary not built")

        for spec in (
            Kernel.color_matrix([[1.05, 0.02, 0.0], [0.0, 1.0, 0.0], [0.0, -0.02, 0.95]]),
            Kernel.cdl(slope=(1.1, 1.0, 0.9), offset=(0.01, 0.0, 0.0), power=(1.05, 1.0, 0.95), saturation=1.15),
            Kernel.tone_curve([0.0, 0.25, 0.5, 0.75, 1.0], [0.0, 0.18, 0.52, 0.84, 1.0]),
            Kernel.gaussian_1d(1.2, axis="x"),
            Kernel.conv1d([-0.25, 1.5, -0.25], axis="y", normalize=False),
            Transition.dsl("let d = length(uv - vec2(0.5, 0.5)); mix(a, b, smoothstep(u - 0.1, u + 0.1, d))"),
            Transition.wipe(angle_deg=35.0, softness=0.08),
            Transition.dip(color="#111111"),
            Transition.whip_blur(strength=1.2),
            Transition.track_wipe("V4", softness=0.08, edge_glow=2.0, glow_color="#ff7a1a"),
            Transition.dsl("mix(sample(a, uv), sample(b, uv), step(u, sample(aux, uv).x))", aux="V4"),
        ):
            res = compile_check(spec, gauge_bin=gauge_bin)
            self.assertTrue(res["ok"], f"expected valid kernel, got {res}")

        with self.assertRaises(DocumentError) as fx_err:
            compile_check("vec4(does_not_exist, 1.0)", kind="fx", gauge_bin=gauge_bin)
        self.assertIn("does_not_exist", str(fx_err.exception))

        with self.assertRaises(DocumentError) as tr_err:
            compile_check("mix(a, b, unknown_var)", kind="transition", gauge_bin=gauge_bin)
        self.assertIn("unknown_var", str(tr_err.exception))

    def test_the_kernel_surface_is_the_engines_catalog(self):
        """`gpy.kernel` names every operator and standard-library kernel the engine's catalog
        has, and no other: `KERNEL_OPS` is its operators, and the kernels of each kind are its
        kernels of that kind. Where a `gauge` is found, its own `gauge contract kernel` says the
        same as the module the SDK carries."""
        from gpy import KERNEL_OPS, STDLIB_EFFECTS, STDLIB_OPTICS, STDLIB_SURFACE, STDLIB_TRANSITIONS
        from gpy import _kernel_catalog as catalog

        self.assertEqual(KERNEL_OPS, catalog.OPS)
        by_kind = {"optics": STDLIB_OPTICS, "effect": STDLIB_EFFECTS, "transition": STDLIB_TRANSITIONS, "surface": STDLIB_SURFACE}
        for kind, ids in by_kind.items():
            self.assertEqual(sorted(ids), sorted(e[0] for e in catalog.STDLIB if e[1] == kind), kind)
        self.assertEqual(sum(len(ids) for ids in by_kind.values()), len(catalog.STDLIB))
        self.assertIn("surface", KERNEL_OPS)

        try:
            gauge_bin = _find_gauge_bin()
        except FileNotFoundError:
            self.skipTest("no `gauge` binary found: set GAUGE_BIN or build one with `cargo build -p gauge-cli`")
        said = json.loads(subprocess.run([gauge_bin, "contract", "kernel"], capture_output=True, text=True, check=True).stdout)
        self.assertEqual(tuple(said["ops"]), catalog.OPS)
        self.assertEqual(
            [(e["id"], e["kind"], e["fx"], e["op"]) for e in said["stdlib"]],
            [e[:4] for e in catalog.STDLIB],
        )
        self.assertEqual([p["name"] for p in said["fx"]["params"]], [p[0] for p in catalog.FX_PARAMS])
        self.assertEqual([p["name"] for p in said["transition"]["params"]], [p[0] for p in catalog.TRANSITION_PARAMS])

    def test_every_operator_and_kernel_of_the_catalog_is_written_as_the_engine_takes_it(self):
        """Each operator of the catalog, and each of its standard-library kernels, made through
        `gpy.kernel` (`Kernel.op`, `Kernel.stdlib`, `Transition.stdlib`) is a document the
        engine takes; a surface shader is written with `op=surface`, on a mesh."""
        from gpy import Kernel, Transition, compile_check
        from gpy import _kernel_catalog as catalog

        made = [(f"op {op}", Kernel.op(op)) for op in catalog.OPS]
        for kernel_id, kind, _fx, op, _summary, _defaults in catalog.STDLIB:
            spec = Transition.stdlib(kernel_id) if kind == "transition" else Kernel.stdlib(kernel_id)
            if op == "surface":
                self.assertEqual(spec.params, {"op": "surface", "stdlib": kernel_id})
            made.append((kernel_id, spec))
        try:
            gauge_bin = _find_gauge_bin()
        except FileNotFoundError:
            self.skipTest("no `gauge` binary found: set GAUGE_BIN or build one with `cargo build -p gauge-cli`")
        for name, spec in made:
            with self.subTest(name):
                self.assertTrue(compile_check(spec, gauge_bin=gauge_bin)["ok"])

    def test_a_surface_shader_written_in_python_draws_on_a_mesh(self):
        """A surface shader made in Python (inline DSL, or a `surface.*` kernel) is taken by
        `gauge check` and changes what `gauge frame` draws of a mesh: the inline one paints the
        ball red, and a red Fresnel rim reddens its edge and leaves its middle."""
        from gpy import DocumentError, Kernel, Project, compile_check

        with self.assertRaises(ValueError):
            Kernel.surface()
        with self.assertRaises(ValueError):
            Kernel.surface("vec4(1.0)", stdlib="surface.rim_fresnel")
        with self.assertRaises(ValueError):
            Kernel.surface(stdlib="grade.filmic")
        try:
            gauge_bin = _find_gauge_bin()
        except FileNotFoundError:
            self.skipTest("no `gauge` binary found: set GAUGE_BIN or build one with `cargo build -p gauge-cli`")
        if Image is None:
            self.skipTest("Pillow is not installed: a frame cannot be read")
        with self.assertRaises(DocumentError) as refused:
            compile_check("vec4(no_such_input, 1.0)", kind="surface", gauge_bin=gauge_bin)
        self.assertIn("no_such_input", str(refused.exception))

        with tempfile.TemporaryDirectory() as td:

            def drawn(name: str, shader: Kernel | None):
                proj = Project(name, dir=Path(td) / name, size=(160, 90))
                seq = proj.sequence("main", rate=24)
                seq.camera("cam", dur="24f")
                seq.light("key", kind="point", x=-0.4, y=-0.5, z=-0.6, intensity=1.2, dur="24f", track="L1")
                seq.light("amb", kind="ambient", intensity=0.4, dur="24f", track="L2")
                ball = seq.mesh("ball", kind="sphere", width=0.5, height=0.5, length=0.5, color="#808080", dur="24f")
                if shader is not None:
                    ball.fx(shader)
                self.assertTrue(proj.check()["ok"])
                return Image.open(proj.frame(Path(td) / f"{name}.png", at="6f")).convert("RGB")

            plain = drawn("plain", None)
            red = drawn("red", Kernel.surface("vec4(1.0, 0.0, 0.0, base_color.w)"))
            rim = drawn("rim", Kernel.stdlib("surface.rim_fresnel", p0=2.0, p1=3.0, c0="#ff0000"))
        middle, edge = (80, 45), (80, 24)
        r, g, b = red.getpixel(middle)
        self.assertGreater(r, 150)
        self.assertLess(max(g, b), 20)
        self.assertEqual(plain.getpixel(middle)[0], plain.getpixel(middle)[1])
        self.assertLessEqual(abs(rim.getpixel(middle)[0] - plain.getpixel(middle)[0]), 3)
        rr, rg, _ = rim.getpixel(edge)
        self.assertGreater(rr - rg, 60)

    def test_look_bridge_feeds_rust_solver_results_into_python_kernel(self):
        import socket
        from gpy import Kernel, Project, look
        from gpy.project import _locate_gauge_bin

        with self.assertRaises(TypeError):
            look(["not-a-dict"])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            look({"from": "0f"}, from_="12f")
        with self.assertRaises(ValueError):
            look({"pass": "depth"}, pass_="normals")

        if not hasattr(socket, "AF_UNIX"):
            self.skipTest("gauged IPC requires Unix domain sockets")
        try:
            gauge_bin = _locate_gauge_bin()
        except FileNotFoundError:
            self.skipTest("gauge binary not built")
        gauged_env = os.environ.get("GAUGED_BIN")
        gauged_cand = (
            Path(gauged_env)
            if gauged_env and Path(gauged_env).is_file()
            else Path(gauge_bin).with_name("gauged" + Path(gauge_bin).suffix)
        )
        if not gauged_cand.is_file():
            self.skipTest(f"gauged not built beside {gauge_bin}")

        prev_idle = os.environ.get("GAUGED_IDLE_TIMEOUT")
        os.environ["GAUGED_IDLE_TIMEOUT"] = "2"
        try:
            with tempfile.TemporaryDirectory() as td:
                proj = Project("look_bridge", dir=td)
                seq = proj.sequence("s1", rate=24, size=(128, 72))
                c1 = seq.solid("c1", track="V1", at="0f", dur="24f", color="#cc4422")
                seq.solid("c2", track="V1", at="24f", dur="24f", color="#4488cc")
                proj.save()

                scopes = proj.look(at=["4f"], scopes=True, gauged=gauged_cand, gauge_bin=gauge_bin)
                self.assertEqual(len(scopes["readings"]), 1)

                # Dict form + `from_` keyword form both work cleanly.
                by_dict = look({"effect": "optics.depth_fog"}, dir=td, gauged=gauged_cand, gauge_bin=gauge_bin)
                self.assertEqual(by_dict["stdlib"], "optics.depth_fog")

                grade = look(
                    matchGrade={"clip": "c1", "targetAt": "28f"},
                    dir=td,
                    gauged=gauged_cand,
                    gauge_bin=gauge_bin,
                )
                cdl = grade["cdl"]
                blended_slope = [0.5 * float(s) + 0.5 for s in cdl["slope"]]
                c1.fx(
                    Kernel.cdl(
                        slope=blended_slope,
                        offset=cdl["offset"],
                        power=cdl["power"],
                        saturation=float(cdl["saturation"]),
                    )
                )
                self.assertTrue(proj.check()["ok"])
        finally:
            if prev_idle is None:
                os.environ.pop("GAUGED_IDLE_TIMEOUT", None)
            else:
                os.environ["GAUGED_IDLE_TIMEOUT"] = prev_idle

    def test_cloth_physics_sdk_emits_enum_and_round_trips_world(self):
        from gpy import Project, Scene3D, World

        with tempfile.TemporaryDirectory() as td:
            proj = Project("cloth_sdk", dir=td)
            seq = proj.sequence("s1", rate=24, size=(128, 72))
            seq.mesh(
                "banner",
                kind="grid",
                track="V1",
                at="0f",
                dur="24f",
                width=0.6,
                height=0.4,
                physics="cloth",
                cloth_pin="corners",
                stretch=12.0,
                bending=0.002,
                wind_z=1.5,
            )
            doc_text = proj.to_gauge()
            self.assertIn("kind=grid", doc_text)
            self.assertIn("physics=cloth", doc_text)
            self.assertIn("cloth_pin=corners", doc_text)
            self.assertNotIn('cloth_pin="corners"', doc_text)

            root = Path(td) / "world_cloth"
            w = World(frame="legacy_y_down", size=(128, 72), fps=24.0, duration_s=1.0, out_dir=root)
            scene = Scene3D()
            scene.box(size=(0.3, 0.3, 0.3))
            obj = w.add_scene3d("curtain", scene, pos=(0.0, 0.0, 0.4))
            obj.set_cloth(stretch=18.0, bending=0.005, cloth_pin="left", mass=1.5, wind_x=0.8, wind_z=1.2)
            doc_path = w.save()
            saved = doc_path.read_text(encoding="utf-8")
            self.assertIn("cloth curtain ", saved)
            self.assertIn("stretch=18 ", saved)
            self.assertIn("pins=0,5,10,15,20 ", saved)

            loaded = World.load(root)
            got = loaded.obj("curtain")
            self.assertEqual(got.physics, "cloth")
            self.assertEqual(got.cloth_pin, "left")
            self.assertAlmostEqual(got.stretch, 18.0, places=3)
            self.assertAlmostEqual(got.bending, 0.005, places=4)
            self.assertAlmostEqual(got.mass, 1.5, places=3)
            self.assertAlmostEqual(got.wind_x, 0.8, places=3)
            self.assertAlmostEqual(got.wind_z, 1.2, places=3)


# -- one transaction, as the agent a script acts for ------------------------------------------------


class OneTransaction(WorldCase):
    """`Project.submit()` commits a script's work as one `TransactionEnvelope` through `gauge tx`,
    and `Project.observe()` reads the project through `gauge observe`: where an agent's script
    runs (`GAUGE_ACTING_AS`), each is that agent's own tool's call, with its gates."""

    AGENT = {"kind": "mcp", "name": "Script Agent", "role": "MCP", "session": "session-of-the-agent"}

    def started(self) -> tuple[str, str]:
        gauge_bin, gauged_bin = self.need_gauged()
        (self.tmp / "project.gauge").write_text(
            "gauge 1\nproject name=\"tx\"\nsequence s1 rate=24 size=160x90 audio=48000\n"
            "  track V1 video\n    clip bg gen=solid@1 at=0f dur=24f\n      set color=#223344\n",
            encoding="utf-8",
        )
        self.gauge("--dir", str(self.tmp), "--gauged", gauged_bin, "proposals")
        return gauge_bin, gauged_bin

    def as_agent(self, mode: str = "ask") -> None:
        patch = mock.patch.dict(
            os.environ,
            {
                "GAUGE_ACTING_AS": json.dumps(self.AGENT),
                "GAUGE_ACTING_IN": str(self.tmp),
                "GAUGE_AGENT_PERMISSIONS": mode,
                "GAUGE_AGENT": str(self.tmp / "no-agent.json"),
                "GAUGE_WORKER": "0",
            },
        )
        patch.start()
        self.addCleanup(patch.stop)

    def test_a_scripts_work_is_one_proposal_of_its_agent_and_the_project_is_read_as_gauged_holds_it(self):
        _, gauged_bin = self.started()
        self.as_agent("ask")
        proj = gpy.Project("tx", dir=self.tmp, rate=24, size=(160, 90))
        before = proj.observe(gauged=gauged_bin)
        self.assertEqual(before["schema"], "gauge.state.v1")
        self.assertEqual(before["proposals"], [])
        seq = proj.sequence("s1", rate=24, size=(160, 90))
        seq.mesh("crate", kind="box", track="V2", at=0.0, dur="24f", z=2.0)
        receipt = proj.submit(
            [{"op": "script", "script": "set bg opacity=0.5"}],
            gauged=gauged_bin,
        )
        proposal = receipt["proposal"]
        after = proj.observe(gauged=gauged_bin)
        # Staged, not accepted: the person keeps an agent's edits for review in `ask`.
        self.assertEqual(after["revision"], before["revision"])
        [waiting] = after["proposals"]
        self.assertEqual((waiting["id"], waiting["author"]), (proposal, "Script Agent"))
        # One proposal of both: the compiled project and the op given.
        staged = proj.observe(include=["document"], proposal=proposal, gauged=gauged_bin)["document"]
        self.assertIn("clip crate gen=mesh@1", staged)
        self.assertIn("opacity=0.5", staged)

        # Decided only as the agent's own `tx` would: not accepted in `ask`.
        with self.assertRaises(gpy.GaugeError) as refused:
            proj.submit(mode="accept", proposal=proposal, compile_project=False, gauged=gauged_bin)
        self.assertEqual(refused.exception.code, "PERMISSIONS", refused.exception.message)
        # Written on a revision the project has left: refused, nothing staged.
        with self.assertRaises(gpy.GaugeError) as stale:
            proj.submit([{"op": "script", "script": "set bg opacity=0.7"}], base_revision=after["revision"] + 7,
                        compile_project=False, gauged=gauged_bin)
        self.assertEqual(stale.exception.code, "REVISION_CONFLICT", stale.exception.message)
        self.assertEqual(len(proj.observe(gauged=gauged_bin)["proposals"]), 1)

    def test_an_agent_scripts_transaction_neither_revises_nor_decides_the_persons_proposal(self):
        _, gauged_bin = self.started()
        person = gpy.Project("tx", dir=self.tmp, rate=24, size=(160, 90))
        mine = person.submit([{"op": "script", "script": "set bg opacity=0.25"}], compile_project=False,
                             gauged=gauged_bin)["proposal"]
        self.as_agent("auto")
        agent = gpy.Project("tx", dir=self.tmp, rate=24, size=(160, 90))
        for mode in ("revise", "extend", "reject", "accept"):
            ops = [{"op": "script", "script": "set bg opacity=0.75"}] if mode in ("revise", "extend") else []
            with self.assertRaises(gpy.GaugeError) as refused:
                agent.submit(ops, mode=mode, proposal=mine, compile_project=False, gauged=gauged_bin)
            self.assertEqual(refused.exception.code, "PERMISSIONS", f"{mode}: {refused.exception.message}")
        [waiting] = agent.observe(gauged=gauged_bin)["proposals"]
        self.assertEqual(waiting["id"], mine)

    def staged_document(self, proj: "gpy.Project", proposal: str, gauged_bin: str) -> str:
        return proj.observe(include=["document"], proposal=proposal, gauged=gauged_bin)["document"]

    def test_extending_a_proposal_adds_only_what_the_script_added_since(self):
        _, gauged_bin = self.started()
        self.as_agent("ask")
        proj = gpy.Project("tx", dir=self.tmp, rate=24, size=(160, 90))
        seq = proj.sequence("s1", rate=24, size=(160, 90))
        seq.mesh("crate", kind="box", track="V2", at=0.0, dur="24f", z=2.0)
        first = proj.submit(gauged=gauged_bin)["proposal"]
        seq.mesh("lamp", kind="sphere", track="V3", at=0.0, dur="24f", z=3.0)
        extended = proj.submit(mode="extend", proposal=first, gauged=gauged_bin)["proposal"]
        staged = self.staged_document(proj, extended, gauged_bin)
        # Each clip and track once: what the proposal held is not added again.
        self.assertEqual(staged.count("clip crate "), 1, staged)
        self.assertEqual(staged.count("clip lamp "), 1, staged)
        self.assertEqual(staged.count("track V2 "), 1, staged)
        # `revise` replaces the proposal with what is sent, written on the project.
        again = gpy.Project("tx", dir=self.tmp, rate=24, size=(160, 90))
        again.sequence("s1", rate=24, size=(160, 90)).mesh(
            "crate", kind="box", track="V2", at=0.0, dur="24f", z=2.0
        )
        revised = again.submit(mode="revise", proposal=extended, gauged=gauged_bin)["proposal"]
        staged = self.staged_document(again, revised, gauged_bin)
        self.assertEqual(staged.count("clip crate "), 1, staged)
        self.assertNotIn("clip lamp ", staged)

    def test_a_decision_sends_no_operations_of_the_project(self):
        _, gauged_bin = self.started()
        self.as_agent("auto")
        proj = gpy.Project("tx", dir=self.tmp, rate=24, size=(160, 90))
        proj.sequence("s1", rate=24, size=(160, 90)).mesh(
            "crate", kind="box", track="V2", at=0.0, dur="24f", z=2.0
        )
        # Staged by name: in `auto` a submit that names no mode is accepted at once.
        dropped = proj.submit(mode="stage", gauged=gauged_bin)["proposal"]
        proj.submit(mode="reject", proposal=dropped, gauged=gauged_bin)
        kept = proj.submit(mode="stage", gauged=gauged_bin)["proposal"]
        before = proj.observe(gauged=gauged_bin)["revision"]
        proj.submit(mode="accept", proposal=kept, gauged=gauged_bin)
        after = proj.observe(include=["document"], gauged=gauged_bin)
        self.assertGreater(after["revision"], before)
        self.assertEqual(after["proposals"], [])
        self.assertEqual(after["document"].count("clip crate "), 1, after["document"])
        # Operations given to a decision are still sent, and refused.
        with self.assertRaises(gpy.GaugeError) as refused:
            proj.submit([{"op": "script", "script": "set bg opacity=0.5"}], mode="undo", gauged=gauged_bin)
        self.assertEqual(refused.exception.code, "INVALID_ARGUMENTS", refused.exception.message)
        proj.submit(mode="undo", gauged=gauged_bin)
        self.assertNotIn("clip crate ", proj.observe(include=["document"], gauged=gauged_bin)["document"])

class DocumentsReadByWorkerOrAlone(unittest.TestCase):
    def test_a_document_is_read_alike_by_a_worker_and_no_gauge_is_started_for_it(self):
        """A document the SDK holds goes to the worker as the command's input: what the
        engine says of it is what a `gauge` started for it says, one it refuses too."""
        import subprocess

        from gpy import project

        taken = (
            'gauge 1\nproject name="t"\nsequence s rate=30000/1001 size=64x36 audio=48000\n'
            "  track V1 video\n    clip c1 gen=solid@1 at=00:00:01;00 dur=2.5s\n"
        )
        refused = taken + "    clip c1 gen=solid@1 at=10s dur=1s\n"
        unwritten = "not a document\n"

        def read(text: str):
            project._read_document_lenient.cache_clear()
            try:
                return project._read_document_lenient(text)
            except project.DocumentError as error:
                return str(error)

        with mock.patch.dict("os.environ", {"GAUGE_WORKER": "0"}):
            alone = [read(text) for text in (taken, refused, unwritten)]
        self.assertIsNone(alone[0][1])
        self.assertIsNotNone(alone[1][1])
        self.assertIsInstance(alone[2], str)
        with mock.patch.dict("os.environ", {"GAUGE_WORKER": "1"}), mock.patch.object(
            subprocess, "run", side_effect=AssertionError("a gauge was started")
        ):
            by_worker = [read(text) for text in (taken, refused, unwritten)]
            clock = [("rate", "30000/1001"), ("size", "64x36"), ("audio", "48000")]
            frames = project._frames_on_clock(clock, [("00:00:01;00", "2.5s")])
        self.assertEqual(by_worker, alone)
        self.assertEqual(frames, [(30, 75)])
        project._read_document_lenient.cache_clear()


class MetricYUpAndPhysicsSystemTests(unittest.TestCase):
    def test_default_metric_y_up_and_full_physics_gauge_parse_print_roundtrip(self) -> None:
        w = (
            World(
                size=(320, 180),
                fps=60.0,
                duration_s=1.0,
                clock_strata=gpy.ClockStrata(60, 240, 48_000),
                gravity=(0.0, -9.81, 0.0),
                ground_y=0.0,
                substeps=4,
            )
            .add_rigid("crate", pos=(0.2, 0.9, -0.1), q_wxyz=(1.0, 0.0, 0.0, 0.0), mass=2.0, collider=gpy.Collider.box((0.15, 0.15, 0.15)))
            .add_rigid("floor_pad", pos=(0.0, 0.05, 0.0), mass=0.0, collider=gpy.Collider.box((1.0, 0.05, 1.0)), is_static=True)
            .add_mpm("metal_bar", gpy.Geo.box((0.2, 0.1, 0.1)), material=gpy.MpmMetal(), dims=(8, 8, 8), voxel=0.05)
            .add_cloth("flag", gpy.Geo.grid(0.4, 0.4, 3, 3), pins=(0, 3))
            .add_rod("cable", points=[(0.0, 0.8, 0.0), (0.4, 0.8, 0.0)], radius=0.01)
            .add_acoustic_cavity("room", dims=(6, 6, 6), voxel=0.25, origin=(-0.75, 0.0, -0.75))
            .add_port("p0", "crate", "room", kind="acoustic_radiation", z0=413.0, substeps=200)
            .add_sensor("cam0", kind="camera", pos=(0.0, 0.8, 2.0), size=(64, 48), fov=50.0)
            .add_sensor("mic0", kind="microphone", pos=(0.0, 0.8, 1.5))
            .add_emitter("hum", kind="acoustic", pos=(0.3, 0.5, -0.2), intensity=0.9, freq=220.0)
        )
        self.assertEqual(w.frame, "metric_y_up")
        doc = w.to_gauge()
        self.assertNotIn("frame=legacy_y_down", doc)
        self.assertIn("  world strata=60,240,48000", doc)
        self.assertIn("physics gravity=0,-9.81,0 ground=0 substeps=4", doc)
        self.assertIn("static=true", doc)
        self.assertIn("metal:1000000,0.3,5000,0.1", doc)
        self.assertIn("kind=vibro_acoustic", doc)
        self.assertIn("kind=acoustic_mic", doc)
        self.assertIn("kind=acoustic_source", doc)

        try:
            _find_gauge_bin()
        except FileNotFoundError:
            return
        with tempfile.TemporaryDirectory(prefix="gauge_metric_rt_") as tmp:
            reloaded = World._from_doc_text(doc, base_dir=Path(tmp), out_dir=Path(tmp) / "out")
            self.assertEqual(reloaded.frame, "metric_y_up")
            self.assertEqual(reloaded.clock_strata, gpy.ClockStrata(60, 240, 48_000))
            self.assertEqual(len(reloaded.physics_domains), 6)
            self.assertEqual(len(reloaded.physics_ports), 1)
            self.assertEqual(len(reloaded.physics_sensors), 2)
            self.assertEqual(len(reloaded.physics_emitters), 1)
            self.assertEqual(reloaded.to_gauge(), doc)

    def test_wave1_advanced_domain_options_gauge_format_and_default_omission(self) -> None:
        from gpy.project import _physics_lines
        from gpy.world import _extract_world_extras_from_lines, _unquote_gauge

        box_geo = gpy.Geo.box(size=(0.2, 0.2, 0.2), divs=(1, 1, 1))
        grid_geo = gpy.Geo.grid(0.4, 0.4, 3, 3)

        # 1. Defaults (and explicit default values) must omit all new optional attributes.
        w_default = (
            World(fps=60.0, duration_s=1.0)
            .add_fluid(
                "fl_def",
                dims=(8, 8, 8),
                voxel_size=0.1,
                advection=gpy.FluidAdvection.maccormack(),
                turbulence="legacy_vorticity",
                open_top=True,
                use_mgpcg=True,
            )
            .add_mpm(
                "mpm_def",
                box_geo,
                material=gpy.MpmLiquid(),
                dims=(8, 8, 8),
                voxel_size=0.05,
                initial_velocity=(0.0, 0.0, 0.0),
                integrator=gpy.MpmIntegrator.explicit_apic(),
                flip_ratio=0.0,
            )
            .add_articulation("art_def", urdf="<robot name='a'/>")
            .add_cloth("cloth_def", grid_geo)
            .add_tet_fem("tet_def", box_geo)
            .add_rod("rod_def", points=[(0.0, 0.5, 0.0), (0.3, 0.5, 0.0)])
        )
        doc_def = w_default.to_gauge()
        for omitted in (
            "advection=",
            "turbulence=",
            "open_top=",
            "mgpcg=",
            "dissipation=",
            "cooling=",
            "spacing=",
            "vel=",
            "integrator=",
            "flip=",
            "friction=",
            "cfl=",
            "hydroelastic=",
            "self_collision=",
            "hydro_modulus=",
            "area_density=",
            "margin=",
            "pins=",
        ):
            self.assertNotIn(omitted, doc_def, f"default output unexpectedly emitted `{omitted}`:\n{doc_def}")
        tet_def_line = next(line for line in doc_def.splitlines() if "tet_fem tet_def " in line)
        self.assertNotIn("damping=", tet_def_line)
        self.assertNotIn("pins=", tet_def_line)

        # 2. All Wave 1 non-default options serialize in exact `gauge-lang/src/world/physics.rs` order.
        w_adv = (
            World(fps=60.0, duration_s=1.0)
            .add_fluid(
                "fl_wp",
                dims=(12, 16, 12),
                voxel_size=0.08,
                origin=(-0.5, 0.0, -0.5),
                buoyancy=2.0,
                vorticity=0.35,
                advection=gpy.FluidAdvection.covector_flow_map(6),
                turbulence=gpy.FluidTurbulence.wave_packet_sgs(0.22, 1e-4, 0.05),
                open_top=False,
                use_mgpcg=False,
                density_dissipation=0.02,
                temperature_cooling=0.05,
                field_wrangle="vec4(0.0, 1.0, 0.0, 0.0)",
            )
            .add_fluid(
                "fl_symp",
                dims=(8, 8, 8),
                advection="covector_flow_map",
                turbulence="symplectic_reservoir_sgs:0.3,0.12,0.015,0.4,true,42",
                density_dissipation=0.0,
                temperature_cooling=0.0,
            )
            .add_fluid("fl_noturb", dims=(6, 6, 6), turbulence=gpy.FluidTurbulence.none())
            .add_mpm(
                "mpm_imp",
                box_geo,
                material=gpy.MpmSnow(),
                dims=(10, 10, 10),
                voxel_size=0.05,
                origin=(-0.25, 0.0, -0.25),
                density=400.0,
                particle_spacing=0.025,
                initial_velocity=(1.5, -0.25, 0.5),
                integrator=gpy.MpmIntegrator.implicit_cg(48, 1e-5),
                flip_ratio=0.95,
                boundary_friction=0.0,
                cfl=0.4,
                field_wrangle="vec4(0.0, -9.81, 0.0, 0.0)",
            )
            .add_mpm("mpm_short", box_geo, integrator="implicit_cg", boundary_friction=0.35)
            .add_articulation(
                "arm_hydro",
                pos=(0.1, 0.2, -0.3),
                q_wxyz=(1.0, 0.0, 0.0, 0.0),
                initial_q=(0.25, -0.5),
                use_hydroelastic=True,
                enable_self_collision=True,
                hydroelastic_modulus=25_000.0,
                urdf="<robot name='hydro'/>",
            )
            .add_cloth(
                "silk",
                grid_geo,
                stretch=15.0,
                bend=0.05,
                damping=0.01,
                use_ipc=True,
                pinned_vertices=(0, 2),
                area_density=0.35,
                contact_margin=0.005,
                self_collision=True,
            )
            .add_tet_fem(
                "gel_pinned",
                box_geo,
                youngs=6000.0,
                poisson=0.35,
                density=1100.0,
                damping=0.05,
                pinned_vertices=(0, 3),
            )
            .add_tet_fem(
                "gel_undamped",
                box_geo,
                damping=0.0,
                pins=(1, 2),
            )
            .add_rod(
                "tether",
                points=[(0.0, 1.0, 0.0), (0.2, 0.9, 0.1), (0.5, 0.8, 0.0)],
                radius=0.012,
                density=1400.0,
                stretch=1e-4,
                bend=2e-3,
                twist=3e-3,
                pinned_nodes=(0, 2),
            )
        )
        doc_adv = w_adv.to_gauge()

        self.assertIn(
            'fluid fl_wp dims=12,16,12 voxel=0.08 origin=-0.5,0,-0.5 buoyancy=2 vorticity=0.35'
            ' advection="covector_flow_map:6" turbulence="wave_packet_sgs:0.22,0.0001,0.05"'
            ' open_top=false mgpcg=false dissipation=0.02 cooling=0.05'
            ' wrangle="vec4(0.0, 1.0, 0.0, 0.0)"',
            doc_adv,
        )
        self.assertIn(
            'fluid fl_symp dims=8,8,8 voxel=0.1 origin=0,0,0 buoyancy=1.5 vorticity=0.2'
            ' advection="covector_flow_map:4"'
            ' turbulence="symplectic_reservoir_sgs:0.3,0.12,0.015,0.4,1,42"'
            " dissipation=0 cooling=0",
            doc_adv,
        )
        self.assertIn('fluid fl_noturb dims=6,6,6 voxel=0.1 origin=0,0,0 buoyancy=1.5 vorticity=0.2 turbulence="none"', doc_adv)
        self.assertIn(
            'mpm mpm_imp material="snow:140000,0.2,0.025,0.0075,10" dims=10,10,10 voxel=0.05'
            ' origin=-0.25,0,-0.25 density=400 spacing=0.025 vel=1.5,-0.25,0.5'
            ' integrator="implicit_cg:48,0.00001" flip=0.95 friction=0 cfl=0.4'
            ' wrangle="vec4(0.0, -9.81, 0.0, 0.0)" graph=',
            doc_adv,
        )
        self.assertIn('integrator="implicit_cg:32,0.0001" friction=0.35 graph=', doc_adv)
        self.assertIn(
            'articulation arm_hydro pos=0.1,0.2,-0.3 q=1,0,0,0 q0=0.25,-0.5'
            ' hydroelastic=true self_collision=true hydro_modulus=25000'
            ' urdf="<robot name=\'hydro\'/>"',
            doc_adv,
        )
        self.assertIn(
            "cloth silk stretch=15 bend=0.05 damping=0.01 ipc=true pins=0,2"
            " area_density=0.35 margin=0.005 self_collision=true graph=",
            doc_adv,
        )
        self.assertIn(
            "tet_fem gel_pinned youngs=6000 poisson=0.35 density=1100 damping=0.05 pins=0,3 graph=",
            doc_adv,
        )
        self.assertIn(
            "tet_fem gel_undamped youngs=5000 poisson=0.3 density=1000 damping=0 pins=1,2 graph=",
            doc_adv,
        )
        self.assertIn(
            'rod tether points="0,1,0;0.2,0.9,0.1;0.5,0.8,0" radius=0.012 density=1400'
            " stretch=0.0001 bend=0.002 twist=0.003 pins=0,2",
            doc_adv,
        )

        # 3. Verify `_extract_world_extras_from_lines` -> `_physics_lines` lossless round-trip.
        def _lex_line(raw: str) -> list[tuple[str | None, str]]:
            tokens: list[str] = []
            buf: list[str] = []
            in_q = False
            esc = False
            for ch in raw.strip():
                if esc:
                    buf.append(ch)
                    esc = False
                elif ch == "\\" and in_q:
                    buf.append(ch)
                    esc = True
                elif ch == '"':
                    buf.append(ch)
                    in_q = not in_q
                elif ch.isspace() and not in_q:
                    if buf:
                        tokens.append("".join(buf))
                        buf = []
                else:
                    buf.append(ch)
            if buf:
                tokens.append("".join(buf))
            out: list[tuple[str | None, str]] = []
            for tok in tokens:
                if "=" in tok and not tok.startswith('"'):
                    k, v = tok.split("=", 1)
                    out.append((k, _unquote_gauge(v)))
                else:
                    out.append((None, _unquote_gauge(tok)))
            return out

        synthetic_view = {"lines": [_lex_line(line) for line in doc_adv.splitlines() if line.strip()]}
        parsed_extras = _extract_world_extras_from_lines(synthetic_view, "main")
        self.assertIn("physics", parsed_extras)
        assert w_adv.physics is not None
        self.assertEqual(
            _physics_lines(parsed_extras["physics"], depth=2),
            _physics_lines(w_adv.physics, depth=2),
        )

    def test_wave1_rigid_body_vel_ang_vel_pose_and_extended_colliders(self) -> None:
        half_turn_y = SE3.from_quat_xyzw(
            (0.0, math.sin(math.pi / 4.0), 0.0, math.cos(math.pi / 4.0)),
            t=(0.5, 1.25, -0.75),
        )
        w = (
            World(fps=60.0, duration_s=1.0)
            .add_rigid(
                "cap_dyn",
                pose=half_turn_y,
                vel=(1.2, -0.5, 0.3),
                ang_vel=(0.0, 3.5, -1.0),
                mass=2.0,
                collider=gpy.Collider.capsule(0.08, 0.4),
            )
            .add_rigid(
                "mug",
                pos=(0.0, 0.3, 0.2),
                linear_vel=(-0.4, 0.0, 0.2),
                angular_vel=(0.1, 0.2, 0.3),
                mass=0.6,
                collider=gpy.Collider.cup(0.09, 0.075, 0.16, 0.015),
            )
            .add_rigid(
                "ramp",
                pos=(0.0, 0.0, 0.0),
                mass=0.0,
                collider=gpy.Collider.plane((0.0, 0.866025, 0.5), 0.25),
                is_static=True,
            )
        )
        doc = w.to_gauge()
        cap_entry = w.physics_domains[0]
        self.assertEqual(cap_entry["pos"], [0.5, 1.25, -0.75])
        self.assertAlmostEqual(cap_entry["q_wxyz"][0], math.cos(math.pi / 4.0), places=6)
        self.assertAlmostEqual(cap_entry["q_wxyz"][2], math.sin(math.pi / 4.0), places=6)
        self.assertEqual(cap_entry["vel"], [1.2, -0.5, 0.3])
        self.assertEqual(cap_entry["omega"], [0.0, 3.5, -1.0])
        self.assertIn('body cap_dyn pos=0.5,1.25,-0.75 q=', doc)
        self.assertIn('vel=1.2,-0.5,0.3 omega=0,3.5,-1 mass=2', doc)
        self.assertIn('shape="capsule:0.08,0.4"', doc)
        self.assertIn('body mug pos=0,0.3,0.2 q=1,0,0,0 vel=-0.4,0,0.2 omega=0.1,0.2,0.3 mass=0.6', doc)
        self.assertIn('shape="cup:0.09,0.075,0.16,0.015"', doc)
        self.assertIn('body ramp pos=0,0,0 q=1,0,0,0 vel=0,0,0 omega=0,0,0 mass=0', doc)
        self.assertIn('shape="plane:0,0.866025,0.5,0.25"', doc)
        self.assertIn("static=true", doc)

    def test_wave1_multi_instance_domains_preserved_without_overwriting(self) -> None:
        box_geo = gpy.Geo.box(size=(0.2, 0.2, 0.2), divs=(1, 1, 1))
        grid_geo = gpy.Geo.grid(0.4, 0.4, 3, 3)
        w = (
            World(fps=60.0, duration_s=1.0)
            .add_rigid("body_1", pos=(0.0, 1.0, 0.0), collider=gpy.Collider.sphere(0.1))
            .add_rigid("body_2", pos=(0.5, 1.0, 0.0), collider=gpy.Collider.capsule(0.05, 0.3))
            .add_fluid("fluid_1", dims=(8, 8, 8), advection="covector_flow_map:4", open_top=False)
            .add_fluid("fluid_2", dims=(10, 12, 10), turbulence="wave_packet_sgs", use_mgpcg=False)
            .add_mpm("mpm_1", box_geo, material=gpy.MpmLiquid(), integrator="explicit_apic")
            .add_mpm("mpm_2", box_geo, material=gpy.MpmSand(), integrator="implicit_cg:24,1e-4", flip_ratio=0.5)
            .add_cloth("cloth_1", grid_geo, use_ipc=True, area_density=0.2, self_collision=True)
            .add_cloth("cloth_2", grid_geo, use_ipc=False, contact_margin=0.01)
            .add_fracture("frac_1", box_geo, glue_strength=40.0)
            .add_fracture("frac_2", box_geo, glue_strength=120.0)
            .add_tet_fem("tet_1", box_geo, youngs=3000.0, poisson=0.3)
            .add_tet_fem("tet_2", box_geo, youngs=9000.0, poisson=0.4)
            .add_rod("rod_1", points=[(0.0, 0.8, 0.0), (0.3, 0.8, 0.0)], pinned_nodes=(0,))
            .add_rod("rod_2", points=[(0.0, 0.5, 0.0), (0.2, 0.6, 0.0), (0.4, 0.5, 0.0)], pinned_nodes=(0, 2))
            .add_articulation("arm_1", urdf="<robot name='r1'/>", use_hydroelastic=True)
            .add_articulation("arm_2", urdf="<robot name='r2'/>", enable_self_collision=True, hydroelastic_modulus=1e4)
        )
        expected_ids = [
            "body_1", "body_2",
            "fluid_1", "fluid_2",
            "mpm_1", "mpm_2",
            "cloth_1", "cloth_2",
            "frac_1", "frac_2",
            "tet_1", "tet_2",
            "rod_1", "rod_2",
            "arm_1", "arm_2",
        ]
        self.assertEqual([d["id"] for d in w.physics_domains], expected_ids)
        doc = w.to_gauge()
        for did in expected_ids:
            self.assertIn(f" {did} ", doc)

        # Updating an existing id replaces only that entry and preserves every other instance.
        w.add_fluid("fluid_1", dims=(6, 6, 6), density_dissipation=0.1)
        self.assertEqual([d["id"] for d in w.physics_domains], expected_ids)
        fl1 = next(d for d in w.physics_domains if d["id"] == "fluid_1")
        fl2 = next(d for d in w.physics_domains if d["id"] == "fluid_2")
        self.assertEqual(fl1["dims"], [6, 6, 6])
        self.assertEqual(fl1["density_dissipation"], 0.1)
        self.assertEqual(fl2["dims"], [10, 12, 10])

    def test_wave1_validation_rejects_out_of_range_and_malformed_specs(self) -> None:
        box_geo = gpy.Geo.box(size=(0.2, 0.2, 0.2), divs=(1, 1, 1))
        grid_geo = gpy.Geo.grid(0.4, 0.4, 3, 3)
        w = World(fps=60.0, duration_s=1.0)

        with self.assertRaises(ValueError):
            gpy.FluidAdvection.covector_flow_map(0)
        with self.assertRaises(ValueError):
            gpy.FluidAdvection.coerce("covector_flow_map:0")
        with self.assertRaises(ValueError):
            gpy.FluidAdvection.coerce("bogus")
        with self.assertRaises(ValueError):
            gpy.FluidTurbulence.coerce("wave_packet_sgs:0.1,0.2")
        with self.assertRaises(ValueError):
            gpy.FluidTurbulence.coerce("symplectic_reservoir_sgs:0.1,0.2,0.3,0.4,maybe,0")
        with self.assertRaises(ValueError):
            gpy.FluidTurbulence.symplectic_reservoir_sgs(seed=-1)
        with self.assertRaises(ValueError):
            gpy.MpmIntegrator.implicit_cg(0, 1e-4)
        with self.assertRaises(ValueError):
            gpy.MpmIntegrator.implicit_cg(16, 0.0)
        with self.assertRaises(ValueError):
            gpy.MpmIntegrator.coerce("implicit_cg:bad")

        with self.assertRaises(ValueError):
            w.add_fluid("f_bad_d", density_dissipation=-0.1)
        with self.assertRaises(ValueError):
            w.add_fluid("f_bad_c", temperature_cooling=-0.5)
        with self.assertRaises(ValueError):
            w.add_mpm("m_bad_sp", box_geo, particle_spacing=0.0)
        with self.assertRaises(ValueError):
            w.add_mpm("m_bad_fl", box_geo, flip_ratio=1.2)
        with self.assertRaises(ValueError):
            w.add_mpm("m_bad_mu", box_geo, boundary_friction=-0.1)
        with self.assertRaises(ValueError):
            w.add_mpm("m_bad_cfl", box_geo, cfl=0.0)
        with self.assertRaises(ValueError):
            w.add_cloth("c_bad_rho", grid_geo, area_density=0.0)
        with self.assertRaises(ValueError):
            w.add_cloth("c_bad_m", grid_geo, contact_margin=-0.01)
        with self.assertRaises(ValueError):
            w.add_cloth("c_bad_pin", grid_geo, pinned_vertices=(-1,))
        with self.assertRaises(ValueError):
            w.add_articulation("a_bad_hm", hydroelastic_modulus=0.0)
        with self.assertRaises(ValueError):
            w.add_tet_fem("t_bad_damp", box_geo, damping=-0.01)
        with self.assertRaises(ValueError):
            w.add_tet_fem("t_bad_pin", box_geo, pinned_vertices=(-1,))
        with self.assertRaises(ValueError):
            w.add_rod("r_bad_pin", points=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], pinned_nodes=(-1,))

    @staticmethod
    def _write_box_glb(path: Path, size: tuple[float, float, float], center: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> Path:
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        cx, cy, cz = center
        corners = [
            (cx - hx, cy - hy, cz - hz),
            (cx + hx, cy - hy, cz - hz),
            (cx + hx, cy + hy, cz - hz),
            (cx - hx, cy + hy, cz - hz),
            (cx - hx, cy - hy, cz + hz),
            (cx + hx, cy - hy, cz + hz),
            (cx + hx, cy + hy, cz + hz),
            (cx - hx, cy + hy, cz + hz),
        ]
        tris = [
            (0, 1, 2), (0, 2, 3),
            (4, 6, 5), (4, 7, 6),
            (0, 4, 5), (0, 5, 1),
            (2, 6, 7), (2, 7, 3),
            (1, 5, 6), (1, 6, 2),
            (0, 3, 7), (0, 7, 4),
        ]
        return flat_model(corners, tris).save(path)

    def test_wave3_world_object_to_world_from_world_and_add_scene3d_frame_aware(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gauge_w3_frame_") as td:
            glb = self._write_box_glb(Path(td) / "crate.glb", size=(0.6, 0.4, 0.2), center=(0.1, 0.2, 0.3))

            # 1. Canonical metric_y_up: identity basis with glTF (no Y/Z flip), native metric scale when height=None.
            w_metric = World(size=(320, 180), fps=30.0, duration_s=1.0, out_dir=Path(td) / "m")
            self.assertEqual(w_metric.frame, "metric_y_up")
            obj = w_metric.add_scene3d("crate", glb, pos=(1.0, 2.0, -3.0))
            self.assertAlmostEqual(obj.tall_world, 0.4, places=6)
            for got, want in zip(obj.bbox_min, (0.7, 1.8, -3.1)):
                self.assertAlmostEqual(got, want, places=6)
            for got, want in zip(obj.bbox_max, (1.3, 2.2, -2.9)):
                self.assertAlmostEqual(got, want, places=6)

            # Top-right-front corner in glTF (+X, +Y, +Z from middle=(0.1, 0.2, 0.3)) stays (+X, +Y, +Z) in metric_y_up.
            corner_gltf = (0.4, 0.4, 0.4)
            corner_w = obj.to_world(corner_gltf)
            for got, want in zip(corner_w, (1.3, 2.2, -2.9)):
                self.assertAlmostEqual(got, want, places=5)
            self.assertGreater(corner_w[1], 2.0)  # +Y up preserved (no flip)
            self.assertGreater(corner_w[2], -3.0)  # +Z preserved (no flip)
            for got, want in zip(obj.from_world(corner_w), corner_gltf):
                self.assertAlmostEqual(got, want, places=6)

            # Explicit height + scale + rotation + animated offset_se3 round-trips cleanly in metric_y_up.
            obj_rot = w_metric.add_scene3d("crate_rot", glb, pos=(0.5, 1.0, -2.0), rot=(15.0, 45.0, -20.0), height=0.8)
            obj_rot.set_scale(1.5)
            obj_rot.offset_se3(0.2, 0.5, -0.4, rx=10.0, ry=-30.0, at=0.5)
            rng = random.Random(42)
            for _ in range(25):
                p = (rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0))
                t = rng.uniform(0.0, 1.0)
                back = obj_rot.from_world(obj_rot.to_world(p, t=t), t=t)
                for got, want in zip(back, p):
                    self.assertAlmostEqual(got, want, places=6)

            # 2. Legacy legacy_y_down: keeps default height=0.35 and gltf_to_world Y/Z flip.
            w_leg = World(frame="legacy_y_down", size=(320, 180), fps=30.0, duration_s=1.0, out_dir=Path(td) / "l")
            obj_leg = w_leg.add_scene3d("crate", glb, pos=(1.0, 2.0, -3.0))
            self.assertAlmostEqual(obj_leg.tall_world, 0.35, places=6)
            leg_corner = obj_leg.to_world(corner_gltf)
            # glTF +Y up flips to -Y in legacy_y_down; glTF +Z flips to -Z.
            self.assertLess(leg_corner[1], 2.0)
            self.assertLess(leg_corner[2], -3.0)
            for got, want in zip(obj_leg.from_world(leg_corner), corner_gltf):
                self.assertAlmostEqual(got, want, places=6)

    def test_wave3_set_collider_and_set_cloth_unified_with_physics_domains(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gauge_w3_col_") as td:
            glb = self._write_box_glb(Path(td) / "crate.glb", size=(0.6, 0.2, 0.4))
            w = World(size=(320, 180), fps=60.0, duration_s=1.0, out_dir=Path(td) / "w")
            obj = w.add_scene3d("crate", glb, pos=(0.2, 1.0, -0.3))
            self.assertIsNone(w.physics)

            # 1. set_collider("dynamic") mirrors into _physics_domains with inferred metric AABB box.
            obj.set_collider("dynamic", mass=2.5, restitution=0.3, friction=0.6)
            self.assertEqual(len(w.physics_domains), 1)
            dom = w.physics_domains[0]
            self.assertEqual(dom["kind"], "body")
            self.assertEqual(dom["id"], "crate")
            self.assertFalse(dom["is_static"])
            self.assertEqual(dom["shape"], "box:0.3,0.1,0.2")
            self.assertEqual(dom["mass"], 2.5)
            self.assertEqual(dom["pos"], [0.2, 1.0, -0.3])

            # Pose and scale edits resync mirrored body in-place with zero duplicates.
            obj.set_pose(0.5, 1.5, -0.1)
            obj.set_scale(2.0)
            self.assertEqual(len(w.physics_domains), 1)
            self.assertEqual(w.physics_domains[0]["pos"], [0.5, 1.5, -0.1])
            self.assertEqual(w.physics_domains[0]["shape"], "box:0.6,0.2,0.4")

            # Re-calling set_collider updates in place (static / explicit collider), never duplicates.
            obj.set_collider("static", restitution=0.1, friction=0.9)
            self.assertEqual(len(w.physics_domains), 1)
            self.assertTrue(w.physics_domains[0]["is_static"])
            obj.set_collider("dynamic", collider=gpy.Collider.sphere(0.25), mass=3.0)
            self.assertEqual(len(w.physics_domains), 1)
            self.assertEqual(w.physics_domains[0]["shape"], "sphere:0.25")
            self.assertFalse(w.physics_domains[0]["is_static"])

            # Removing collider via "none" or None clears the mirrored entry and leaves w.physics=None.
            obj.set_collider("none")
            self.assertEqual(w.physics_domains, [])
            self.assertIsNone(w.physics)
            obj.set_collider("static")
            self.assertEqual(len(w.physics_domains), 1)
            obj.set_collider(None)
            self.assertEqual(w.physics_domains, [])
            self.assertIsNone(w.physics)

            # Coexistence with explicit add_rigid: no duplicate body, preserves vel + explicit collider.
            w.add_rigid(
                "crate",
                pos=(0.5, 1.5, -0.1),
                vel=(1.5, 0.0, -0.25),
                mass=3.0,
                collider=gpy.Collider.capsule(0.1, 0.4),
            )
            obj.set_collider("dynamic", mass=4.0)
            self.assertEqual(len(w.physics_domains), 1)
            self.assertEqual(w.physics_domains[0]["shape"], "capsule:0.1,0.4")
            self.assertEqual(w.physics_domains[0]["vel"], [1.5, 0.0, -0.25])
            self.assertEqual(w.physics_domains[0]["mass"], 4.0)

            # 2. set_cloth mirrors a cloth domain with valid Geo graph + pin indices, upserting cleanly.
            curtain = w.add_scene3d("curtain", glb, pos=(0.0, 1.2, 0.0))
            curtain.set_cloth(stretch=16.0, bending=0.004, cloth_pin="corners", use_ipc=True, self_collision=True)
            cloths = [d for d in w.physics_domains if d["id"] == "curtain"]
            self.assertEqual(len(cloths), 1)
            self.assertEqual(cloths[0]["kind"], "cloth")
            self.assertEqual(cloths[0]["stretch"], 16.0)
            self.assertEqual(cloths[0]["bend"], 0.004)
            self.assertTrue(cloths[0]["ipc"])
            self.assertTrue(cloths[0]["self_collision"])
            self.assertEqual(cloths[0]["pins"], [0, 4])
            self.assertIn("nodes", cloths[0]["graph"])

            curtain.set_cloth(cloth_pin="top")
            cloths = [d for d in w.physics_domains if d["id"] == "curtain"]
            self.assertEqual(len(cloths), 1)
            self.assertEqual(cloths[0]["pins"], [0, 1, 2, 3, 4])

            # add_scene3d(..., physics="static") also mirrors cleanly on creation.
            pad = w.add_scene3d("pad", glb, pos=(0.0, 0.1, 0.0), physics="static")
            pads = [d for d in w.physics_domains if d["id"] == "pad"]
            self.assertEqual(len(pads), 1)
            self.assertTrue(pads[0]["is_static"])
            self.assertEqual(pad.physics, "static")

            # Verify serialized PhysicsSystem carries all 3 mirrored domains with zero duplicates.
            ids = [d["id"] for d in w.physics_domains]
            self.assertEqual(ids, ["crate", "curtain", "pad"])
            from gpy.project import _physics_lines

            phys_text = "\n".join(_physics_lines(w.physics, 2))
            self.assertIn("body crate ", phys_text)
            self.assertIn("cloth curtain ", phys_text)
            self.assertIn("body pad ", phys_text)
            self.assertIn("static=true", phys_text)
            try:
                _find_gauge_bin()
            except (FileNotFoundError, gpy.EngineUnavailable):
                pass
            else:
                env_params = w.to_env().build_create_params()
                env_doc = env_params["doc"]
                self.assertEqual(env_doc.count("body crate "), 1)
                self.assertEqual(env_doc.count("cloth curtain "), 1)
                self.assertEqual(env_doc.count("body pad "), 1)

            # Switching curtain from cloth -> static -> none leaves no stale cloth domain.
            curtain.set_collider("static")
            self.assertEqual([d["kind"] for d in w.physics_domains if d["id"] == "curtain"], ["body"])
            curtain.set_collider(None)
            self.assertEqual([d for d in w.physics_domains if d["id"] == "curtain"], [])

    def test_wave3_world_json_schema_sync_load_and_to_edit_script_strict_idempotency(self) -> None:
        """Pure-Python verification of `legacy.rs::world_json()` schema compatibility (including
        alphabetical `GeoGraphSpec` keys + `null` optional fields, `f32`-widened colors, and
        `ground_y=None`) across `World.load()`, `sync_from_project()`, and strictly idempotent
        `to_edit_script(existing_doc=...) == ""`."""
        from gpy import project as kproj

        box_geo = gpy.Geo.box(size=(0.2, 0.2, 0.2), divs=(1, 1, 1))
        grid_geo = gpy.Geo.grid(0.4, 0.4, 3, 3)

        with tempfile.TemporaryDirectory(prefix="gauge_w3_idem_") as td:
            root = Path(td) / "world"
            glb = self._write_box_glb(Path(td) / "prop.glb", size=(0.4, 0.4, 0.4))
            w = (
                World(
                    size=(320, 180),
                    fps=60.0,
                    duration_s=1.0,
                    out_dir=root,
                    clock_strata=gpy.ClockStrata(60, 240, 48_000, 96_000),
                    gravity=(0.0, -3.72, 0.0),
                    ground_y=None,
                    substeps=8,
                )
                .add_rigid(
                    "crate",
                    pos=(0.2, 0.9, -0.1),
                    vel=(0.5, 0.0, -0.2),
                    omega=(0.0, 1.0, 0.0),
                    mass=2.0,
                    collider=gpy.Collider.capsule(0.08, 0.4),
                    color=(0.75, 0.35, 0.22),
                )
                .add_fluid(
                    "plume",
                    dims=(10, 12, 10),
                    voxel_size=0.08,
                    origin=(-0.4, 0.0, -0.4),
                    advection=gpy.FluidAdvection.covector_flow_map(6),
                    turbulence=gpy.FluidTurbulence.wave_packet_sgs(0.22, 1e-4, 0.05),
                    open_top=False,
                    use_mgpcg=False,
                    density_dissipation=0.02,
                    temperature_cooling=0.05,
                    field_wrangle="vec4(0.0, 1.0, 0.0, 0.0)",
                )
                .add_mpm(
                    "snow",
                    box_geo,
                    material=gpy.MpmSnow(),
                    dims=(8, 8, 8),
                    voxel_size=0.05,
                    particle_spacing=0.025,
                    initial_velocity=(1.0, 0.0, 0.0),
                    integrator=gpy.MpmIntegrator.implicit_cg(48, 1e-5),
                    flip_ratio=0.95,
                    boundary_friction=0.1,
                    cfl=0.4,
                )
                .add_cloth(
                    "silk",
                    grid_geo,
                    use_ipc=True,
                    pinned_vertices=(0, 2),
                    area_density=0.35,
                    contact_margin=0.005,
                    self_collision=True,
                )
                .add_port("p0", "crate", "plume", kind="fluid_structure", z0=120.0, substeps=4)
                .add_sensor("cam0", kind="camera", pos=(0.0, 1.0, 2.5), size=(64, 48), fov=50.0)
                .add_emitter("smoke0", kind="fluid_smoke", pos=(0.0, 0.2, 0.0), intensity=2.0, radius=0.15)
            )
            w.add_scene3d("hero", glb, pos=(0.0, 0.5, -1.0))
            w.add_title("ttl", "Wave 3", pos=(0.0, 1.2, -1.0), size=0.08, color="#ffcc00")
            w.add_light("key", kind="point", pos=(1.0, 2.0, 1.0), intensity=1.5)

            # Build a synthetic `gauge check --view` matching `crates/core/gauge-lang/src/legacy.rs::world_json()`
            # with NO `lines` fallback, Rust-sorted GeoGraphSpec keys + null optional fields, and f32-widened color.
            rust_world_json = {
                "frame": "metric_y_up",
                "clock_strata": {"optical_hz": 60, "macro_hz": 240, "acoustic_hz": 48000, "micro_hz": 96000},
                "physics": {
                    "gravity": [0.0, -3.72, 0.0],
                    "ground_y": None,
                    "substeps": 8,
                    "domains": [
                        {
                            "kind": "body",
                            "id": "crate",
                            "pos": [0.2, 0.9, -0.1],
                            "q_wxyz": [1.0, 0.0, 0.0, 0.0],
                            "vel": [0.5, 0.0, -0.2],
                            "omega": [0.0, 1.0, 0.0],
                            "mass": 2.0,
                            "restitution": 0.2,
                            "friction": 0.5,
                            "shape": "capsule:0.08,0.4",
                            "color": [0.75, struct.unpack("<f", struct.pack("<f", 0.35))[0], struct.unpack("<f", struct.pack("<f", 0.22))[0]],
                            "is_static": False,
                        },
                        {
                            "kind": "fluid",
                            "id": "plume",
                            "dims": [10, 12, 10],
                            "voxel": 0.08,
                            "origin": [-0.4, 0.0, -0.4],
                            "buoyancy": 1.5,
                            "vorticity": 0.2,
                            "advection": "covector_flow_map:6",
                            "turbulence": "wave_packet_sgs:0.22,0.0001,0.05",
                            "open_top": False,
                            "use_mgpcg": False,
                            "density_dissipation": 0.02,
                            "temperature_cooling": 0.05,
                            "wrangle": "vec4(0.0, 1.0, 0.0, 0.0)",
                        },
                        {
                            "kind": "mpm",
                            "id": "snow",
                            "material": "snow:140000,0.2,0.025,0.0075,10",
                            "dims": [8, 8, 8],
                            "voxel": 0.05,
                            "origin": [0.0, 0.0, 0.0],
                            "density": 1000.0,
                            "particle_spacing": 0.025,
                            "initial_velocity": [1.0, 0.0, 0.0],
                            "integrator": "implicit_cg:48,0.00001",
                            "flip_ratio": 0.95,
                            "boundary_friction": 0.1,
                            "cfl": 0.4,
                            "graph": {
                                "nodes": [{"divs": [1, 1, 1], "id": "n0", "op": "seed_box", "size": [0.2, 0.2, 0.2], "group": None}],
                                "output": "n0",
                            },
                        },
                        {
                            "kind": "cloth",
                            "id": "silk",
                            "stretch": 10.0,
                            "bend": 0.1,
                            "damping": 0.02,
                            "ipc": True,
                            "pins": [0, 2],
                            "area_density": 0.35,
                            "contact_margin": 0.005,
                            "self_collision": True,
                            "graph": {
                                "nodes": [{"cols": 3, "depth": 0.4, "id": "n0", "op": "seed_grid", "rows": 3, "width": 0.4}],
                                "output": "n0",
                            },
                        },
                    ],
                    "ports": [{"id": "p0", "a": "crate", "b": "plume", "kind": "fluid_structure", "z0": 120.0, "substeps": 4}],
                    "sensors": [{"id": "cam0", "kind": "camera", "pos": [0.0, 1.0, 2.5], "q_wxyz": [1.0, 0.0, 0.0, 0.0], "width": 64, "height": 48, "fov": 50.0}],
                    "emitters": [{"id": "smoke0", "kind": "fluid_smoke", "pos": [0.0, 0.2, 0.0], "vel": [0.0, 0.0, 0.0], "intensity": 2.0, "radius": 0.15}],
                },
            }

            # Verify `_meta_of_world` + `world_lines` produce identical lines for Python dict and Rust `world_json`.
            meta = kw._meta_of_world(rust_world_json)
            self.assertEqual(meta["frame"], "metric_y_up")
            self.assertEqual(meta["clock_strata"], {"optical_hz": 60, "macro_hz": 240, "acoustic_hz": 48000, "micro_hz": 96000})
            self.assertIsNone(meta["physics"]["ground_y"])
            self.assertEqual(
                kproj.world_lines(
                    {"frame": w.frame, "clock_strata": w.clock_strata.to_dict(), "physics": w.physics}, 1
                ),
                kproj.world_lines(rust_world_json, 1),
            )

            # Pure-Python `Project.to_edit_script` idempotency against `legacy.rs::world_json()` (no `lines`).
            proj_check = kproj.Project("w3_check", dir=root, rate=60, size=(320, 180))
            seq_check = proj_check.sequence("main")
            seq_check.world = {"frame": w.frame, "clock_strata": w.clock_strata.to_dict(), "physics": w.physics}
            seq_check.camera("cam", track="CAM", at="0f", dur="61f", x=0.0, y=0.0, z=0.0, pan=0.0, tilt=0.0, roll=0.0, fov=40.0, geodesic=True)
            synthetic_view = {
                "media": [],
                "retired": [],
                "lines": [],
                "sequences": [
                    {
                        "id": "main",
                        "fps": 60.0,
                        "width": 320,
                        "height": 180,
                        "world": rust_world_json,
                        "tracks": [
                            {
                                "id": "CAM",
                                "clips": [
                                    {
                                        "id": "cam",
                                        "kind": "generator",
                                        "fx": "camera",
                                        "startFrame": 0,
                                        "durationFrames": 61,
                                        "enabled": True,
                                        "props": {
                                            "x": 0.0,
                                            "y": 0.0,
                                            "z": 0.0,
                                            "pan": 0.0,
                                            "tilt": 0.0,
                                            "roll": 0.0,
                                            "fov": 40.0,
                                            "geodesic": True,
                                        },
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }
            with (
                mock.patch.object(kproj, "_read_document_lenient", return_value=(synthetic_view, None)),
                mock.patch.object(kproj, "_frames_on_clock", return_value=[(0, 61)]),
            ):
                self.assertEqual(proj_check.to_edit_script(existing_doc="gauge 1\n"), "")

            # Verify `_sync_parsed(..., fresh=False, sync_world=True)` upgrades a legacy world cleanly.
            legacy_target = World(frame="legacy_y_down", size=(320, 180), fps=60.0, duration_s=1.0, out_dir=Path(td) / "sync_tgt")
            legacy_target._sync_parsed(
                {"rate": 60.0, "size": (320, 180), "duration_s": 1.0, "clips": {}, "clip_order": [], "world": rust_world_json},
                base_dir=root,
                fresh=False,
                sync_world=True,
            )
            self.assertEqual(legacy_target.frame, "metric_y_up")
            self.assertEqual(legacy_target.clock_strata, gpy.ClockStrata(60, 240, 48_000, 96_000))
            self.assertEqual(legacy_target.gravity, (0.0, -3.72, 0.0))
            self.assertIsNone(legacy_target.ground_y)
            self.assertEqual(legacy_target.substeps, 8)
            self.assertEqual([d["id"] for d in legacy_target.physics_domains], ["crate", "plume", "snow", "silk"])
            self.assertEqual(len(legacy_target.physics_ports), 1)
            self.assertEqual(len(legacy_target.physics_sensors), 1)
            self.assertEqual(len(legacy_target.physics_emitters), 1)

            # Syncing from a clip-only document (world=None) must NOT downgrade frame or drop clock_strata/physics.
            legacy_target._sync_parsed(
                {"rate": 60.0, "size": (320, 180), "duration_s": 1.0, "clips": {}, "clip_order": [], "world": None},
                base_dir=root,
                fresh=False,
                sync_world=True,
            )
            self.assertEqual(legacy_target.frame, "metric_y_up")
            self.assertEqual(legacy_target.clock_strata, gpy.ClockStrata(60, 240, 48_000, 96_000))
            self.assertEqual(len(legacy_target.physics_domains), 4)

            # End-to-end check with real `gauge` binary when available.
            try:
                _find_gauge_bin()
            except (FileNotFoundError, gpy.EngineUnavailable):
                return

            doc_path = w.save()
            saved = doc_path.read_text(encoding="utf-8")

            # 1. Strict idempotency: re-exporting an unchanged metric_y_up world yields `""`.
            self.assertEqual(w.to_edit_script(existing_doc=saved), "")
            self.assertEqual(w.to_edit_script(existing_doc=doc_path), "")

            # 2. World.load() preserves frame, clock_strata (4-stratum), ground_y=None, and all physics.
            reloaded = World.load(root)
            self.assertEqual(reloaded.frame, "metric_y_up")
            self.assertEqual(reloaded.clock_strata, gpy.ClockStrata(60, 240, 48_000, 96_000))
            self.assertEqual(reloaded.gravity, (0.0, -3.72, 0.0))
            self.assertIsNone(reloaded.ground_y)
            self.assertEqual(reloaded.substeps, 8)
            self.assertEqual([d["id"] for d in reloaded.physics_domains], ["crate", "plume", "snow", "silk"])
            self.assertEqual(reloaded.to_gauge(), saved)
            self.assertEqual(reloaded.to_edit_script(existing_doc=saved), "")

            # 3. sync_from_project() on full document preserves/updates frame, clock_strata, and physics.
            synced = World(frame="legacy_y_down", size=(320, 180), fps=60.0, duration_s=1.0, out_dir=Path(td) / "synced")
            synced.sync_from_project(doc_path)
            self.assertEqual(synced.frame, "metric_y_up")
            self.assertEqual(synced.clock_strata, gpy.ClockStrata(60, 240, 48_000, 96_000))
            self.assertIsNone(synced.ground_y)
            self.assertEqual([d["id"] for d in synced.physics_domains], ["crate", "plume", "snow", "silk"])

            # Mutating one title property emits a `world set` edit script updating `visual_text ttl`.
            reloaded.obj("ttl").opacity = 0.5
            diff_script = reloaded.to_edit_script(existing_doc=saved)
            self.assertIn("visual_text ttl ", diff_script)
            self.assertIn("opacity=0.5", diff_script)
            self.assertNotIn("set cam ", diff_script)

    def test_wave4_post_daw_acoustic_body_circuit_and_unified_annotations(self) -> None:
        """Wave 4C Post-DAW: `World.add_acoustic_body`, `World.add_circuit`, and `World.annotate`
        unify robot, cello, analog circuit, chip, fluid, and camera trajectories in exact Flicks
        with byte-identical `.gauge` serialization, `world_json` sync/load, and `to_edit_script == ""`."""
        import copy

        from gpy import project as kproj

        self.assertEqual(gpy.FLICKS_PER_SECOND, 705_600_000)

        # Build a real 5-Atom AtomicGraph for the acoustic body (no deprecation warning).
        cello_graph = gpy.AtomicGraph(oversample=1, output_gain=0.9)
        n0 = cello_graph.node()
        cello_graph.add_capacitor(n0, 0.01)
        cello_graph.add_conductance(n0, 0.2)
        cello_graph.tap_node(n0)

        preamp_graph = {"num_nodes": 2, "oversample": 4, "outputs": [{"kind": "node", "node": 1}]}

        with tempfile.TemporaryDirectory(prefix="gauge_w4_postdaw_") as td:
            root = Path(td) / "stage"
            p_cam0 = SE3.from_translation(0.0, 1.0, 2.5)
            p_cam1 = SE3.from_translation(1.0, 1.2, 2.0)

            w = (
                World(
                    size=(320, 180),
                    fps=60.0,
                    duration_s=1.0,
                    out_dir=root,
                    clock_strata=gpy.ClockStrata(60, 240, 48_000, 960_000),
                )
                .add_acoustic_body("cello", cello_graph, pos=(0.5, 0.8, -1.2), material="spruce")
                .add_circuit("preamp", json.dumps(preamp_graph), pose=SE3.from_translation(-0.4, 0.9, -0.8))
                .add_articulation("robot_arm", pos=(0.0, 0.0, 0.0), initial_q=(0.0, 0.0))
                .add_chip_field("mcu", axiom_mask=7, dims=(4, 4, 4), voxel_size=1e-4)
                .add_fluid("smoke", dims=(8, 8, 8), voxel_size=0.1)
                .add_acoustic_cavity("hall", dims=(6, 6, 6), voxel_size=0.25)
                .add_port("va0", "cello", "hall", kind="vibro_acoustic", z0=413.0, substeps=200)
                .add_sensor("mic0", kind="acoustic_mic", pos=(0.0, 1.2, 1.5))
                # 1. Robot joint torque vector (seconds -> Flicks, pchip, tags)
                .annotate(
                    "robot_arm",
                    "joint_torque",
                    t_sec=0.25,
                    duration_sec=0.5,
                    value=[1.0, -0.5],
                    interpolation="pchip",
                    tags={"phase": "reach", "axis": "xy"},
                    id="a_robot",
                )
                # 2. Cello bow_contact map (exact integer Flicks, default linear omitted)
                .annotate(
                    "cello",
                    "bow_contact",
                    t_flicks=0,
                    duration_flicks=gpy.FLICKS_PER_SECOND,
                    value={"bow_vel": 0.35, "bow_force": 0.75},
                    tags={"phrase": "arco"},
                    id="a_cello",
                )
                # 3. Analog circuit v_in multi-channel curve (integer Flicks)
                .annotate(
                    "preamp",
                    "v_in",
                    curve=[(0, [0.4, 0.8]), (gpy.FLICKS_PER_SECOND, [0.2, 0.5])],
                    id="a_circuit",
                )
                # 4. Chip vdd_pulse scalar (step_zoh)
                .annotate(
                    "mcu",
                    "vdd_pulse",
                    t_sec=0.1,
                    value=3.3,
                    interpolation="step_zoh",
                    id="a_chip",
                )
                # 5. Fluid nozzle scalar impulse
                .annotate(
                    "smoke",
                    "nozzle",
                    t_sec=0.05,
                    value=12.5,
                    interpolation="impulse",
                    id="a_fluid",
                )
                # 6. Camera SE(3) spline (float seconds -> Flicks, auto-selects se3_lie_spline)
                .annotate(
                    "cam",
                    "se3_pose",
                    curve=[(0.0, p_cam0), (1.0, p_cam1)],
                    id="a_cam",
                )
                # 7. Auto-recorded physical impact event (origin=auto_recorded_event)
                .annotate(
                    "cello",
                    "impact",
                    t_flicks=352_800_000,
                    value=42.0,
                    origin="auto_recorded_event",
                    tags={"event": "strike"},
                    id="a_auto",
                )
            )

            self.assertEqual(len(w.physics_annotations), 7)
            self.assertEqual(w.physics_annotations[0]["t_flicks"], 176_400_000)
            self.assertEqual(w.physics_annotations[0]["duration_flicks"], 352_800_000)
            self.assertEqual(w.physics_annotations[5]["interpolation"], "se3_lie_spline")
            self.assertEqual(w.physics_annotations[5]["value"]["kind"], "se3_spline")

            # Verify exact `.gauge` attribute order & canonical compact JSON matching `gauge-lang/src/world/physics.rs`.
            phys_lines = kproj._physics_lines(w.physics, 2)
            phys_text = "\n".join(phys_lines)
            self.assertIn("    acoustic_body cello pos=0.5,0.8,-1.2 q=1,0,0,0 material=spruce graph=", phys_text)
            self.assertIn("    circuit preamp pos=-0.4,0.9,-0.8 q=1,0,0,0 graph=", phys_text)
            self.assertIn(
                '    annotate a_robot domain=robot_arm port=joint_torque t=176400000 dur=352800000 '
                'interp=pchip tags="{\\"axis\\":\\"xy\\",\\"phase\\":\\"reach\\"}" '
                'value="{\\"kind\\":\\"vec\\",\\"data\\":[1,-0.5]}"',
                phys_text,
            )
            self.assertIn(
                '    annotate a_cello domain=cello port=bow_contact t=0 dur=705600000 '
                'tags="{\\"phrase\\":\\"arco\\"}" '
                'value="{\\"kind\\":\\"map\\",\\"data\\":{\\"bow_force\\":0.75,\\"bow_vel\\":0.35}}"',
                phys_text,
            )
            self.assertIn(
                '    annotate a_circuit domain=preamp port=v_in t=0 '
                'value="{\\"kind\\":\\"curve\\",\\"data\\":[[0,[0.4,0.8]],[705600000,[0.2,0.5]]]}"',
                phys_text,
            )
            self.assertIn(
                '    annotate a_chip domain=mcu port=vdd_pulse t=70560000 interp=step_zoh '
                'value="{\\"kind\\":\\"scalar\\",\\"data\\":3.3}"',
                phys_text,
            )
            self.assertIn(
                '    annotate a_fluid domain=smoke port=nozzle t=35280000 interp=impulse '
                'value="{\\"kind\\":\\"scalar\\",\\"data\\":12.5}"',
                phys_text,
            )
            self.assertIn(
                '    annotate a_cam domain=cam port=se3_pose t=0 interp=se3_lie_spline '
                'value="{\\"kind\\":\\"se3_spline\\",\\"data\\":[[0,{\\"pos\\":[0,1,2.5],\\"q_wxyz\\":[1,0,0,0]}],'
                '[705600000,{\\"pos\\":[1,1.2,2],\\"q_wxyz\\":[1,0,0,0]}]]}"',
                phys_text,
            )
            self.assertIn(
                '    annotate a_auto domain=cello port=impact t=352800000 origin=auto_recorded_event '
                'tags="{\\"event\\":\\"strike\\"}" value="{\\"kind\\":\\"scalar\\",\\"data\\":42}"',
                phys_text,
            )

            # Verify exact `legacy.rs::world_json()` round-trip (with `lines: []`) and `to_edit_script == ""`.
            rust_world_json = {
                "frame": "metric_y_up",
                "clock_strata": {"optical_hz": 60, "macro_hz": 240, "acoustic_hz": 48000, "micro_hz": 960000},
                "physics": copy.deepcopy(w.physics),
            }
            # Simulate Rust `serde_json::from_str` parsing integer values `1` / `0` / `42` as ints in JSON.
            rust_world_json["physics"]["annotations"][0]["value"] = {"kind": "vec", "data": [1, -0.5]}
            rust_world_json["physics"]["annotations"][6]["value"] = {"kind": "scalar", "data": 42}

            self.assertEqual(
                kproj.world_lines({"frame": w.frame, "clock_strata": w.clock_strata.to_dict(), "physics": w.physics}, 1),
                kproj.world_lines(rust_world_json, 1),
            )

            # Pure-Python `Project.to_edit_script` idempotency against `rust_world_json`.
            proj_check = kproj.Project("w4_check", dir=root, rate=60, size=(320, 180))
            seq_check = proj_check.sequence("main")
            seq_check.world = {"frame": w.frame, "clock_strata": w.clock_strata.to_dict(), "physics": w.physics}
            synthetic_view = {
                "media": [],
                "retired": [],
                "lines": [],
                "sequences": [{"id": "main", "fps": 60.0, "width": 320, "height": 180, "world": rust_world_json, "tracks": []}],
            }
            with mock.patch.object(kproj, "_read_document_lenient", return_value=(synthetic_view, None)):
                self.assertEqual(proj_check.to_edit_script(existing_doc="gauge 1\n"), "")

            # Syncing a fresh World from `rust_world_json` preserves acoustic_body, circuit, and all 7 annotations.
            synced = World(frame="legacy_y_down", size=(320, 180), fps=60.0, duration_s=1.0, out_dir=Path(td) / "sync")
            synced._sync_parsed(
                {"rate": 60.0, "size": (320, 180), "duration_s": 1.0, "clips": {}, "clip_order": [], "world": rust_world_json},
                base_dir=root,
                fresh=False,
                sync_world=True,
            )
            self.assertEqual(synced.frame, "metric_y_up")
            self.assertEqual(
                [d["kind"] for d in synced.physics_domains],
                ["acoustic_body", "circuit", "articulation", "chip", "fluid", "cavity"],
            )
            self.assertEqual(len(synced.physics_annotations), 7)
            self.assertEqual([a["id"] for a in synced.physics_annotations], ["a_robot", "a_cello", "a_circuit", "a_chip", "a_fluid", "a_cam", "a_auto"])
            self.assertEqual(kproj._physics_lines(synced.physics, 2), phys_lines)

            # Verify `_extract_world_extras_from_lines` line-parser fallback parses acoustic_body, circuit, annotate too.
            lexed_lines = [
                [[None, "sequence"], [None, "main"]],
                [[None, "world"], ["frame", "metric_y_up"], ["strata", "60,240,48000,960000"]],
                [[None, "physics"], ["gravity", "0,-9.81,0"], ["ground", "0"], ["substeps", "4"]],
                [
                    [None, "acoustic_body"],
                    [None, "cello"],
                    ["pos", "0.5,0.8,-1.2"],
                    ["q", "1,0,0,0"],
                    ["material", "spruce"],
                    ["graph", json.dumps(cello_graph.to_spec(), separators=(",", ":"), sort_keys=True)],
                ],
                [
                    [None, "circuit"],
                    [None, "preamp"],
                    ["pos", "-0.4,0.9,-0.8"],
                    ["q", "1,0,0,0"],
                    ["graph", json.dumps(preamp_graph, separators=(",", ":"), sort_keys=True)],
                ],
                [
                    [None, "annotate"],
                    [None, "a_robot"],
                    ["domain", "robot_arm"],
                    ["port", "joint_torque"],
                    ["t", "176400000"],
                    ["dur", "352800000"],
                    ["interp", "pchip"],
                    ["tags", '{"axis":"xy","phase":"reach"}'],
                    ["value", '{"kind":"vec","data":[1,-0.5]}'],
                ],
            ]
            extras = kproj._extract_world_extras_from_lines({"lines": lexed_lines}, "main")
            self.assertEqual(extras["frame"], "metric_y_up")
            self.assertEqual([d["kind"] for d in extras["physics"]["domains"]], ["acoustic_body", "circuit"])
            self.assertEqual(extras["physics"]["domains"][0]["material"], "spruce")
            self.assertEqual(len(extras["physics"]["annotations"]), 1)
            self.assertEqual(extras["physics"]["annotations"][0]["tags"], {"axis": "xy", "phase": "reach"})

    def test_wave4_post_daw_validation_and_upsert(self) -> None:
        """Validation & upsert semantics for `add_acoustic_body`, `add_circuit`, and `annotate`."""
        with tempfile.TemporaryDirectory(prefix="gauge_w4_val_") as td:
            w = World(out_dir=Path(td))
            # Auto-generated sequential IDs do not collide; explicit ID upserts in place.
            w.annotate("arm", "joint_torque", t_sec=0.0, value=1.0)
            w.annotate("arm", "joint_torque", t_sec=0.5, value=2.0)
            self.assertEqual([a["id"] for a in w.physics_annotations], ["ann_0", "ann_1"])
            w.annotate("arm", "joint_torque", t_sec=0.25, value=3.0, id="ann_0")
            self.assertEqual(len(w.physics_annotations), 2)
            self.assertEqual(w.physics_annotations[0]["value"], {"kind": "scalar", "data": 3.0})

            # Mixed int + float timestamps in curve auto-detect seconds (`(0, 0.0), (0.5, 1.0), (1, 0.0)`).
            w.annotate("cello", "bow_vel", curve=[(0, 0.0), (0.5, 1.0), (1, 0.0)], id="mixed_t")
            mixed = next(a for a in w.physics_annotations if a["id"] == "mixed_t")
            self.assertEqual(
                mixed["value"]["data"],
                [[0, [0.0]], [352_800_000, [1.0]], [705_600_000, [0.0]]],
            )

            # Error cases
            with self.assertRaises(ValueError):
                w.add_acoustic_body("", {"num_nodes": 1})
            with self.assertRaises(ValueError):
                w.add_acoustic_body("bad_json", "{not json")
            with self.assertRaises(ValueError):
                w.add_circuit("bad_json", "[]")
            with self.assertRaises(ValueError):
                w.annotate("", "port", value=1.0)
            with self.assertRaises(ValueError):
                w.annotate("arm", "port", t_flicks=0, t_sec=0.0, value=1.0)
            with self.assertRaises(ValueError):
                w.annotate("arm", "port", value=1.0, curve=[(0, [1.0])])
            with self.assertRaises(ValueError):
                w.annotate("arm", "port")
            with self.assertRaises(ValueError):
                w.annotate("arm", "port", duration_flicks=-1, value=1.0)
            with self.assertRaises(ValueError):
                w.annotate("arm", "port", curve=[(100, [1.0]), (50, [2.0])])
            with self.assertRaises(ValueError):
                w.annotate("arm", "port", value=float("nan"))
            with self.assertRaises(ValueError):
                w.annotate("arm", "port", value=1.0, interpolation="bogus")
            with self.assertRaises(ValueError):
                w.annotate("arm", "port", value=1.0, origin="bogus")

    def test_wave5_world_to_vec_env_geode_glint_and_license(self) -> None:
        """Wave 5C: `World.to_vec_env(geode=, glint=)` forwards oracle overrides to `GaugeVecEnv`."""
        import tomllib

        with tempfile.TemporaryDirectory(prefix="gauge_w5_vec_") as td:
            w = World(size=(320, 180), fps=30.0, duration_s=1.0, out_dir=Path(td))
            with mock.patch.object(World, "to_gauge", return_value="gauge 1\n"):
                vec_default = w.to_vec_env(num_envs=2)
                self.assertEqual(vec_default.geode, "auto")
                self.assertEqual(vec_default.glint, "off")
                p_def = vec_default.build_create_params()
                self.assertEqual(p_def["geode"], "auto")
                self.assertEqual(p_def["glint"], "off")

                vec_custom = w.to_vec_env(
                    num_envs=4,
                    seed=9,
                    shm=False,
                    geode="/tmp/geode_0006.gmdl",
                    glint="auto",
                )
                self.assertEqual(vec_custom.geode, "/tmp/geode_0006.gmdl")
                self.assertEqual(vec_custom.glint, "auto")
                p_custom = vec_custom.build_create_params()
                self.assertEqual(p_custom["geode"], "/tmp/geode_0006.gmdl")
                self.assertEqual(p_custom["glint"], "auto")
                self.assertEqual(p_custom["num_envs"], 4)
                self.assertFalse(p_custom["shm"])

        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        self.assertEqual(data["project"]["license"], {"text": "PolyForm-Noncommercial-1.0.0"})

    def test_p0_annotate_dict_curve_legacy_collider_and_real2sim_gauge_bin(self) -> None:
        """P0 audit fixes: PDF p.6 `curve={...}` map syntax, non-double-lifted `legacy_y_down`
        collider poses, and `_run_scene_json(..., gauge_bin=...)` forwarding."""
        import inspect
        from gpy.glb import _run_scene_json

        with tempfile.TemporaryDirectory(prefix="gauge_p0_sdk_") as td:
            w = World(size=(320, 180), fps=30.0, duration_s=1.0, out_dir=Path(td) / "metric")
            w.annotate("cello", "bow_contact", t_sec=0.1, duration_sec=0.5, curve={"v_bow": 0.4, "f_n": 0.6, "x": 0.12})
            w.annotate("moog", "cv", t_sec=0.0, duration_sec=0.4, curve={"v_pitch": 1.0, "v_cutoff": 2.4})
            w.annotate("soc_die", "vdd_pulse", t_sec=0.2, duration_sec=0.1, curve={"v": 0.85, "freq_hz": 1e6})
            anns = w.physics_annotations
            self.assertEqual(len(anns), 3)
            self.assertEqual(anns[0]["value"], {"kind": "map", "data": {"f_n": 0.6, "v_bow": 0.4, "x": 0.12}})
            self.assertEqual(anns[1]["value"], {"kind": "map", "data": {"v_cutoff": 2.4, "v_pitch": 1.0}})
            self.assertEqual(anns[2]["value"], {"kind": "map", "data": {"freq_hz": 1000000.0, "v": 0.85}})

            glb = self._write_box_glb(Path(td) / "crate.glb", size=(0.6, 0.2, 0.4))
            w_leg = World(
                frame="legacy_y_down",
                size=(320, 180),
                fps=30.0,
                duration_s=1.0,
                out_dir=Path(td) / "legacy",
            )
            w_leg.meters_per_frame_height = 2.0
            obj = w_leg.add_scene3d("crate", glb, pos=(0.25, -0.5, 0.75))
            obj.set_collider("dynamic", mass=1.5)
            # Pose stays in the World's own legacy frame; `EnvSpec::from_world` lifts it once.
            self.assertEqual(w_leg.physics_domains[0]["pos"], [0.25, -0.5, 0.75])

        sig = inspect.signature(_run_scene_json)
        self.assertIn("gauge_bin", sig.parameters)


if __name__ == "__main__":
    unittest.main()
