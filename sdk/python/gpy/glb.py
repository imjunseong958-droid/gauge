"""glTF 2.0 (`.glb`) 3D scenes and textures, said in Python and made by the engine.

A script says what a scene holds and `gauge` makes the file (`gauge scene`):
- Full glTF 2.0 PBR materials (`baseColorFactor`, embedded PNG `baseColorTexture`,
  `metallicFactor`, `roughnessFactor`, `emissiveFactor` + `KHR_materials_emissive_strength`,
  `doubleSided`, and `KHR_materials_unlit` for a texture drawn as it is, unlit).
- Outward-wound right-handed Y-up primitives (`box`, `beveled_box`, `cylinder`, `cone`,
  `sphere`, `torus`, `plane`, `quad`, `tube`, `lathe`, `truss_span`, and raw `mesh`).
- Hierarchical node groups and glTF keyframe animations.
- Procedural PBR textures (`tex_wood`, `tex_concrete`, `tex_checker`, `tex_stripes`,
  `tex_water`, `tex_gradient`), `tex_image` for a picture of one's own, and
  `project_mesh_textures` / `ProjectedTextures` to camera-project calibrated reference frames
  onto an authored mesh's UV atlas (`op: "project"`), and `render_vdtm_view` / `VdtmRender` for
  UV-free render-time novel-view camera projection (`op: "vdtm"`).
- glTF 2.0 `extras` on the asset, nodes and materials, plus auxiliary embedded images
  (`Scene3D.add_texture`), and `read_glb` to read all of it back.

`Scene3D` and `Material` only record: the meshes, normals, buffers, textures and the file
are the engine's work, so this module needs a `gauge` and nothing else installed (NumPy,
where there is one, only hands arrays over faster). The file is a pure function of what the
scene was given: no timestamps, a fixed JSON key order, and the same bytes with NumPy or
without. `read_glb` and `tex_image` of a PNG need no engine.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import math
import os
import struct
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable, Sequence

from .project import _find_gauge_bin, _gauge_ran

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]


Vec3 = tuple[float, float, float]

# Tests set this to run the stdlib packers on a machine that has NumPy, to compare the bytes.
_FORCE_STDLIB = False


def _np():
    """NumPy for the optional fast paths, or None when it is absent (or switched off by a test)."""
    return None if _FORCE_STDLIB else np


def _plain(values):
    """An array handed to the stdlib packers, as nested lists (exact for f32 and integers)."""
    if values is not None and _np() is None and hasattr(values, "tolist"):
        return values.tolist()
    return values


def _canonical_extras(value, where: str):
    """A plain-JSON copy of `value` with object keys sorted, so equal extras give equal bytes."""
    if isinstance(value, dict):
        out = {}
        for key in sorted(value, key=lambda k: (not isinstance(k, str), str(k))):
            if not isinstance(key, str):
                raise TypeError(f"{where}: extras object keys must be strings, got {key!r}")
            out[key] = _canonical_extras(value[key], where)
        return out
    if isinstance(value, (list, tuple)):
        return [_canonical_extras(v, where) for v in value]
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{where}: extras numbers must be finite, got {value!r}")
        return float(value)
    if hasattr(value, "tolist"):  # NumPy scalar or array
        return _canonical_extras(value.tolist(), where)
    raise TypeError(f"{where}: extras value {value!r} is not JSON")


def _extras_text(value, where: str) -> str:
    """Extras as the engine is given them: the JSON text that goes in the file as it is, so a
    number keeps the digits Python writes for it and an integer of any size stays one."""
    return json.dumps(_canonical_extras(value, where), separators=(",", ":"))


def _colour_spec(color: str | Sequence[float]) -> dict:
    """A colour as the engine is told it: the four bytes of `#rgb[a]` / `#rrggbb[aa]`, or the
    sRGB numbers `(r, g, b[, a])` given. The engine makes it linear."""
    if isinstance(color, str):
        s = color.strip().lstrip("#")
        if len(s) == 3:
            s = "".join(ch * 2 for ch in s) + "ff"
        elif len(s) == 4:
            s = "".join(ch * 2 for ch in s)
        elif len(s) == 6:
            s = s + "ff"
        if len(s) < 8:
            raise ValueError(f"invalid hex color `{color}`")
        return {"hex": [int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), int(s[6:8], 16)]}
    vals = [float(x) for x in color[:4]]
    if len(vals) < 3:
        raise ValueError(f"a color has three numbers or four, got {len(vals)}")
    return {"numbers": vals}


def _parse_rgb_u8(color: str | Sequence[float]) -> tuple[int, int, int]:
    if isinstance(color, str):
        s = color.strip().lstrip("#")
        if len(s) == 3:
            s = "".join(ch * 2 for ch in s)
        if len(s) < 6:
            raise ValueError(f"invalid hex color `{color}`")
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    vals = [float(x) for x in color[:3]]
    if all(v <= 1.0 for v in vals):
        return (
            max(0, min(255, int(round(vals[0] * 255)))),
            max(0, min(255, int(round(vals[1] * 255)))),
            max(0, min(255, int(round(vals[2] * 255)))),
        )
    return (
        max(0, min(255, int(round(vals[0])))),
        max(0, min(255, int(round(vals[1])))),
        max(0, min(255, int(round(vals[2])))),
    )


def _encode_png_rgb(arr_u8) -> bytes:
    """A `(H, W, 3)` uint8 numpy array (or PIL Image) as PNG bytes, written by the engine
    (`gauge scene`, op `png`): the bytes of a picture are the same whichever Pillow is
    installed, or none."""
    if Image is not None and isinstance(arr_u8, Image.Image):
        # A Pillow picture gives its own bytes: NumPy is only for an array.
        picture = arr_u8.convert("RGB")
        (width, height), pixels = picture.size, picture.tobytes()
    else:
        if np is None:
            raise RuntimeError("`numpy` is required to hand an array of pixels to the engine")
        rgb = np.ascontiguousarray(np.asarray(arr_u8, dtype=np.uint8))
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"a picture is rows of pixels of three colours, not of shape {rgb.shape}")
        (height, width), pixels = rgb.shape[:2], rgb.tobytes()
    if width < 1 or height < 1:
        raise ValueError(f"a picture of {width} by {height} has no pixels")
    with tempfile.TemporaryDirectory(prefix="gauge_png_") as tmp_s:
        tmp = Path(tmp_s)
        (tmp / "rgb.bin").write_bytes(pixels)
        spec = {"op": "png", "rgb_path": "rgb.bin", "width": int(width), "height": int(height), "out": "out.png"}
        (tmp / "png.json").write_text(json.dumps(spec), encoding="utf-8")
        _gauge_ran(_find_gauge_bin(), ["scene", str(tmp / "png.json")])
        return (tmp / "out.png").read_bytes()


def tex_image(source: bytes | str | Path | object) -> bytes:
    """Convert raw image bytes, a file path, PIL Image, or `(H,W,3)` uint8 array to PNG bytes."""
    if isinstance(source, (bytes, bytearray)):
        raw = bytes(source)
        if raw[:8] == b"\x89PNG\r\n\x1a\n":
            return raw
        if Image is None:
            raise RuntimeError("Pillow is required to transcode non-PNG image bytes")
        with Image.open(io.BytesIO(raw)) as im:
            return _encode_png_rgb(im)
    if isinstance(source, (str, Path)):
        p = Path(source)
        raw = p.read_bytes()
        if raw[:8] == b"\x89PNG\r\n\x1a\n":
            return raw
        if Image is None:
            raise RuntimeError("Pillow is required to transcode non-PNG image files")
        with Image.open(p) as im:
            return _encode_png_rgb(im)
    return _encode_png_rgb(source)


def _texture_by_engine(kind: str, w: int, h: int, **made_with) -> bytes:
    """The PNG of a texture the engine makes (`gauge scene`, op `texture`)."""
    if int(w) < 1 or int(h) < 1:
        raise ValueError(f"a texture is at least one pixel a side, got {w} by {h}")
    with tempfile.TemporaryDirectory(prefix="gauge_tex_") as tmp_s:
        tmp = Path(tmp_s)
        spec = {"op": "texture", "kind": kind, "width": int(w), "height": int(h), "out": "out.png", **made_with}
        (tmp / "texture.json").write_text(json.dumps(spec, allow_nan=False), encoding="utf-8")
        _gauge_ran(_find_gauge_bin(), ["scene", str(tmp / "texture.json")])
        return (tmp / "out.png").read_bytes()


def tex_wood(
    w: int = 256,
    h: int = 256,
    base: str | Sequence[float] = "#c99254",
    grain: str | Sequence[float] = "#8f5b28",
    planks: int = 8,
    seed: int = 0,
) -> bytes:
    """Procedural PBR wood plank texture with longitudinal grain streaks & plank tone variation."""
    return _texture_by_engine(
        "wood", w, h, base=_parse_rgb_u8(base), grain=_parse_rgb_u8(grain), planks=int(planks), seed=_seed(seed)
    )


def tex_concrete(
    w: int = 256,
    h: int = 256,
    base: str | Sequence[float] = "#7d828c",
    speck: float = 0.14,
    tiles: int = 0,
    seed: int = 0,
) -> bytes:
    """Procedural concrete / asphalt / stone texture with multi-scale grain and optional joints."""
    if float(speck) < 0.0:
        raise ValueError(f"speck is not negative, got {speck}")
    return _texture_by_engine(
        "concrete", w, h, base=_parse_rgb_u8(base), speck=float(speck), tiles=int(tiles), seed=_seed(seed)
    )


def tex_checker(
    w: int = 256,
    h: int = 256,
    a: str | Sequence[float] = "#e8eaf0",
    b: str | Sequence[float] = "#2c3140",
    cells: int = 8,
) -> bytes:
    """Crisp procedural checkerboard texture."""
    return _texture_by_engine("checker", w, h, a=_parse_rgb_u8(a), b=_parse_rgb_u8(b), cells=int(cells))


def tex_stripes(
    w: int = 256,
    h: int = 256,
    a: str | Sequence[float] = "#202838",
    b: str | Sequence[float] = "#e84868",
    bands: int = 8,
    vertical: bool = False,
) -> bytes:
    """Procedural stripe texture (road markings, wallpapers, awnings, banners)."""
    return _texture_by_engine(
        "stripes", w, h, a=_parse_rgb_u8(a), b=_parse_rgb_u8(b), bands=int(bands), vertical=bool(vertical)
    )


def tex_water(
    w: int = 256,
    h: int = 256,
    deep: str | Sequence[float] = "#1b4568",
    highlight: str | Sequence[float] = "#5ca0c8",
    seed: int = 0,
) -> bytes:
    """Procedural rippling water texture for rivers, bays, and pools."""
    return _texture_by_engine(
        "water", w, h, deep=_parse_rgb_u8(deep), highlight=_parse_rgb_u8(highlight), seed=_seed(seed)
    )


def tex_gradient(
    w: int = 256,
    h: int = 256,
    top: str | Sequence[float] = "#4a8ce0",
    bottom: str | Sequence[float] = "#e8f2fc",
    horizon: str | Sequence[float] | None = None,
) -> bytes:
    """Vertical gradient texture (skies, walls, environment panoramas)."""
    made_with = {"top": _parse_rgb_u8(top), "bottom": _parse_rgb_u8(bottom)}
    if horizon is not None:
        made_with["horizon"] = _parse_rgb_u8(horizon)
    return _texture_by_engine("gradient", w, h, **made_with)


def _seed(seed: int | None) -> int:
    """A seed as the engine takes one: a whole number of 64 bits, not negative. With none
    given, one drawn afresh: a different texture each time."""
    if seed is None:
        return int.from_bytes(os.urandom(8), "little")
    seed = int(seed)
    if seed < 0:
        raise ValueError(f"a seed is not negative, got {seed}")
    return seed & 0xFFFFFFFFFFFFFFFF


@dataclass(frozen=True)
class Material:
    """glTF 2.0 PBR surface material."""

    color: str | tuple[float, float, float] | tuple[float, float, float, float] = "#d8dce6"
    roughness: float = 0.55
    metallic: float = 0.0
    emissive: str | tuple[float, float, float] | None = None
    emissive_strength: float = 1.0
    texture: bytes | None = None
    double_sided: bool = False
    unlit: bool = False
    alpha: float | None = None
    alpha_mode: str | None = None
    alpha_cutoff: float | None = None
    # Written as the glTF material's `extras` (plain JSON; keys are sorted when written).
    extras: dict | None = field(default=None, hash=False)


def _coerce_material(
    mat: Material | str | tuple[float, float, float] | tuple[float, float, float, float] | None,
    double_sided: bool | None = None,
) -> Material:
    if mat is None:
        return Material(double_sided=bool(double_sided)) if double_sided is not None else Material()
    if isinstance(mat, Material):
        if double_sided is not None and mat.double_sided != double_sided:
            return replace(mat, double_sided=double_sided)
        return mat
    return Material(color=mat, double_sided=bool(double_sided) if double_sided is not None else False)


def _flat_triangles(indices):
    """Triangle indices as one flat run, from that or from one row of three per triangle.

    A `(T, 3)` array of faces is how NumPy, trimesh and Blender hand a mesh over; a flat list
    is how glTF stores it. Either is taken, and anything else is said to be neither.
    """
    shape = getattr(indices, "shape", None)
    if shape is not None:
        if len(shape) == 1:
            return indices
        if len(shape) == 2 and shape[1] == 3:
            return indices.reshape(-1)
        raise ValueError(f"triangle indices are a flat run or one row of 3 per triangle, not an array of shape {tuple(shape)}")
    def is_row(row) -> bool:
        if isinstance(row, (list, tuple)):
            return True
        return getattr(row, "ndim", None) == 1

    if len(indices) > 0 and any(is_row(row) for row in indices):
        if not all(is_row(row) and len(row) == 3 for row in indices):
            raise ValueError("triangle indices given as rows must have 3 in every row")
        return [i for row in indices for i in row]
    return indices


def _index_range(indices) -> tuple[int, int]:
    """`(min, max)` of a non-empty index list or array."""
    xp = _np()
    if xp is not None and hasattr(indices, "dtype"):
        arr = xp.asarray(indices)
        if arr.dtype.kind in "iu" and arr.size > 0:
            return int(arr.min()), int(arr.max())
    return int(min(indices)), int(max(indices))


def _coerce_scale(scale: float | Sequence[float]) -> Vec3:
    if isinstance(scale, (int, float)):
        s = float(scale)
        return (s, s, s)
    return (float(scale[0]), float(scale[1]), float(scale[2]))


def _f64_rows(values, arity: int) -> bytes:
    """Rows of `arity` numbers (the first `arity` of each) as little-endian 64-bit floats: how
    a scene's arrays go to the engine, which keeps every digit they were given with."""
    xp = _np()
    if xp is not None:
        try:
            arr = xp.asarray(values)
        except (TypeError, ValueError):
            arr = None
        if arr is not None and arr.dtype.kind in "fiu" and arr.ndim == 2 and arr.shape[1] >= arity:
            return xp.ascontiguousarray(arr[:, :arity], dtype="<f8").tobytes()
    values = _plain(values)
    flat = [float(row[c]) for row in values for c in range(arity)]
    return struct.pack(f"<{len(flat)}d", *flat) if flat else b""


def _u32_run(indices) -> bytes:
    """Triangle indices as little-endian 32-bit unsigned integers."""
    xp = _np()
    if xp is not None:
        try:
            arr = xp.asarray(indices)
        except (TypeError, ValueError):
            arr = None
        if arr is not None and arr.ndim == 1 and arr.dtype.kind in "iu" and arr.size > 0:
            return arr.astype("<u4").tobytes()
    indices = _plain(indices)
    return struct.pack(f"<{len(indices)}I", *indices)


def _u16_rows4(values) -> bytes:
    """Rows of four joint indices as little-endian 16-bit unsigned integers."""
    xp = _np()
    if xp is not None:
        try:
            arr = xp.asarray(values)
        except (TypeError, ValueError):
            arr = None
        if (
            arr is not None
            and arr.ndim == 2
            and arr.shape[1] >= 4
            and arr.dtype.kind in "iu"
            and arr.size > 0
            and int(arr.min()) >= 0
            and int(arr.max()) <= 0xFFFF
        ):
            return xp.ascontiguousarray(arr[:, :4], dtype="<u2").tobytes()
    values = _plain(values)
    flat: list[int] = []
    for row in values:
        flat.extend((int(row[0]), int(row[1]), int(row[2]), int(row[3])))
    return struct.pack(f"<{len(flat)}H", *flat) if flat else b""


def _vec3(v) -> list[float]:
    return [float(v[0]), float(v[1]), float(v[2])]


def gltf_to_world(v: Sequence[float]) -> Vec3:
    """A point or direction said with glTF's axes (`+X` right, `+Y` up, `+Z` toward the viewer)
    said with a Gauge world's (`+X` right, `+Y` down, `+Z` away): `(x, -y, -z)`.

    This is half a turn about `+X`, `C = diag(1, -1, -1)` (`gauge_geom::space::flip_yz`): a
    rotation, so lengths, angles and handedness are kept, and its own inverse. It turns axes
    and keeps units; where a world puts a model's points, fitted to the height it is given, is
    `WorldObject.to_world`."""
    return (float(v[0]), -float(v[1]), -float(v[2]))


def world_to_gltf(v: Sequence[float]) -> Vec3:
    """A point or direction said with a Gauge world's axes said with glTF's: the inverse of
    [`gltf_to_world`], which is the same map."""
    return (float(v[0]), -float(v[1]), -float(v[2]))


def gltf_quat_to_world(q: Sequence[float]) -> tuple[float, float, float, float]:
    """A turn said with glTF's axes, as a quaternion `(x, y, z, w)`, said with a world's:
    `C q C⁻¹ = (x, -y, -z, w)` (`gauge_geom::space::conjugate_gltf_world_quat`)."""
    return (float(q[0]), -float(q[1]), -float(q[2]), float(q[3]))


def world_quat_to_gltf(q: Sequence[float]) -> tuple[float, float, float, float]:
    """A turn said with a world's axes said with glTF's: the inverse of
    [`gltf_quat_to_world`], which is the same map."""
    return (float(q[0]), -float(q[1]), -float(q[2]), float(q[3]))


class Scene3D:
    """Declarative 3D scene graph that the engine compiles to binary glTF 2.0 (`.glb`).

    A scene is a record of what was added to it, in order: nothing is computed here. The
    engine makes the meshes, the normals, the buffers and the file when the scene is written
    (`to_glb_bytes`, `save`), in one run of `gauge scene`.

    Coordinate system follows glTF 2.0 standard: `+X` right, `+Y` up, `+Z` toward viewer, in
    the scene's own units. A Gauge world has `+Y` down and `+Z` away and counts frame heights:
    `Scene3D.to_world` and `Scene3D.from_world` turn the axes, and a world fits the scene to
    the height it is given (`World.add_scene3d`), whose object then places any of the scene's
    points (`WorldObject.to_world`).
    """

    to_world = staticmethod(gltf_to_world)
    from_world = staticmethod(world_to_gltf)

    def __init__(self, name: str = "scene", asset_extras: dict | None = None) -> None:
        self.name = name
        # Written as the glTF `asset.extras` (plain JSON; keys are sorted when written).
        self.asset_extras: dict | None = asset_extras
        self._ops: list[dict] = []
        # The arrays and images the ops name, as the bytes of the files the engine reads.
        self._files: list[bytes] = []
        # One entry per node, in the file's order: its `name`, and its `mesh` where it has one.
        self._nodes: list[dict] = []
        self._parent_stack: list[int] = []
        self._mesh_count = 0
        self._texture_of: dict[bytes, int] = {}
        self._node_by_name: dict[str, int] = {}

    def _file(self, data: bytes) -> str:
        self._files.append(data)
        return f"f{len(self._files) - 1}.bin"

    def _register_texture(self, png_bytes: bytes) -> int:
        if png_bytes[:8] != b"\x89PNG\r\n\x1a\n":
            raise ValueError("a texture is the bytes of a PNG (`tex_image` makes one of another picture)")
        digest = hashlib.sha256(png_bytes).digest()
        if digest in self._texture_of:
            return self._texture_of[digest]
        self._ops.append({"op": "texture", "path": self._file(png_bytes)})
        self._texture_of[digest] = len(self._texture_of)
        return self._texture_of[digest]

    def add_texture(self, png_bytes: bytes) -> int:
        """Embed a PNG as an image + texture and return the TEXTURE index.

        For images no standard material slot points at: put the returned index in a material's
        `extras`. The same bytes embed once, and textures are numbered in the order they are
        first added.

        Gauge draws one such image itself, a baked specular picture, on a mesh with `uvs` whose
        material also has a `texture`: `Material(texture=..., extras={"specularImage": {"index": i, "gain": 1.0,
        "exponent": 60.0, "direction_world": [x, y, z]}})` adds `gain * S * max(n.h, 0)^exponent`
        to what is drawn, `S` the picture and `h` halfway between the way to the eye and
        `direction_world`, the way to the light in the world's axes (x right, y down, z away).
        All four are needed, `gain` and `exponent` above 0 and the direction with a length: a
        record without them draws nothing more and fails nothing.
        """
        if not isinstance(png_bytes, (bytes, bytearray)):
            raise TypeError("add_texture expects encoded PNG bytes")
        return self._register_texture(bytes(png_bytes))

    def set_node_extras(self, node: int | str, extras: dict | None) -> None:
        """Set (or with None, remove) the glTF `extras` of a node given by index or name."""
        node_idx = self._node_by_name[node] if isinstance(node, str) else int(node)
        if node_idx < 0 or node_idx >= len(self._nodes):
            raise IndexError(f"set_node_extras index {node_idx} out of range [0, {len(self._nodes) - 1}]")
        self._ops.append(
            {
                "op": "node_extras",
                "node": node_idx,
                "extras": None if extras is None else _extras_text(extras, "node extras"),
            }
        )

    def _material_spec(self, mat: Material) -> dict:
        """A material as the engine is told it; its texture embedded where it is new."""
        spec: dict = {
            "color": _colour_spec(mat.color),
            "roughness": float(mat.roughness),
            "metallic": float(mat.metallic),
            "emissive_strength": float(mat.emissive_strength),
            "double_sided": bool(mat.double_sided),
            "unlit": bool(mat.unlit),
        }
        if mat.emissive is not None:
            spec["emissive"] = _colour_spec(mat.emissive)
        if mat.alpha is not None:
            spec["alpha"] = float(mat.alpha)
        if mat.alpha_mode:
            if str(mat.alpha_mode).upper() not in ("OPAQUE", "MASK", "BLEND"):
                raise ValueError(f"alpha_mode is OPAQUE, MASK or BLEND, got {mat.alpha_mode!r}")
            spec["alpha_mode"] = str(mat.alpha_mode)
        if mat.alpha_cutoff is not None:
            spec["alpha_cutoff"] = float(mat.alpha_cutoff)
        if mat.extras is not None:
            spec["extras"] = _extras_text(mat.extras, "Material.extras")
        if mat.texture is not None:
            spec["texture"] = self._register_texture(mat.texture)
        return spec

    def _node_spec(
        self,
        name: str | None = None,
        pos: Vec3 = (0.0, 0.0, 0.0),
        rot: Vec3 = (0.0, 0.0, 0.0),
        scale: float | Vec3 = (1.0, 1.0, 1.0),
        extras: dict | None = None,
    ) -> dict:
        spec: dict = {"pos": _vec3(pos), "rot": _vec3(rot), "scale": list(_coerce_scale(scale))}
        if name:
            spec["name"] = str(name)
        if extras is not None:
            spec["extras"] = _extras_text(extras, "node extras")
        if self._parent_stack:
            spec["parent"] = self._parent_stack[-1]
        return spec

    def _new_node(self, name: str | None = None, mesh: bool = False) -> int:
        """Count the node an op makes, as the engine will number it."""
        node: dict = {}
        if name:
            node["name"] = name
        if mesh:
            node["mesh"] = self._mesh_count
            self._mesh_count += 1
        idx = len(self._nodes)
        self._nodes.append(node)
        if name:
            self._node_by_name[name] = idx
        return idx

    @contextlib.contextmanager
    def group(
        self,
        name: str | None = None,
        pos: Vec3 = (0.0, 0.0, 0.0),
        rot: Vec3 = (0.0, 0.0, 0.0),
        scale: float | Vec3 = (1.0, 1.0, 1.0),
        extras: dict | None = None,
    ):
        """Context manager grouping child geometry under a shared transform node."""
        self._ops.append({"op": "group", "node": self._node_spec(name, pos, rot, scale, extras)})
        idx = self._new_node(name)
        self._parent_stack.append(idx)
        try:
            yield idx
        finally:
            self._parent_stack.pop()

    def _checked_mesh(self, what: str, positions, indices, normals, uvs, colors):
        """A mesh's arrays as plain rows, having said what does not hold together in them."""
        indices = _flat_triangles(indices)
        positions, indices, normals, uvs, colors = (_plain(v) for v in (positions, indices, normals, uvs, colors))
        if len(positions) == 0 or len(indices) == 0:
            raise ValueError(f"{what} requires non-empty positions and indices")
        if len(indices) % 3 != 0:
            raise ValueError(f"triangle mesh indices must be a multiple of 3, got {len(indices)}")
        n_pos = len(positions)
        lo_idx, hi_idx = _index_range(indices)
        if lo_idx < 0 or hi_idx >= n_pos:
            raise ValueError(f"mesh indices out of range [0, {n_pos - 1}]")
        if normals is not None and len(normals) != n_pos:
            raise ValueError(f"normals length {len(normals)} != positions length {n_pos}")
        if uvs is not None and len(uvs) != n_pos:
            raise ValueError(f"uvs length {len(uvs)} != positions length {n_pos}")
        if colors is not None and len(colors) != n_pos:
            raise ValueError(f"colors length {len(colors)} != positions length {n_pos}")
        return positions, indices, normals, uvs, colors

    def _mesh_arrays(self, positions, indices, normals, uvs, colors, indices_u32: bool) -> dict:
        arrays: dict = {
            "positions": self._file(_f64_rows(positions, 3)),
            "indices": self._file(_u32_run(indices)),
            "indices_u32": bool(indices_u32),
        }
        if normals is not None:
            arrays["normals"] = self._file(_f64_rows(normals, 3))
        if uvs is not None:
            arrays["uvs"] = self._file(_f64_rows(uvs, 2))
        if colors is not None:
            arrays["colors"] = self._file(_f64_rows(colors, 3))
        return arrays

    def mesh(
        self,
        positions: Sequence[Vec3],
        indices: Sequence[int],
        *,
        normals: Sequence[Vec3] | None = None,
        uvs: Sequence[tuple[float, float]] | None = None,
        colors: Sequence[tuple[float, float, float]] | None = None,
        mat: Material | str | tuple[float, float, float] | None = None,
        pos: Vec3 = (0.0, 0.0, 0.0),
        rot: Vec3 = (0.0, 0.0, 0.0),
        scale: float | Vec3 = (1.0, 1.0, 1.0),
        name: str | None = None,
        extras: dict | None = None,
        indices_u32: bool = False,
    ) -> int:
        """Add an arbitrary indexed triangle mesh (right-handed CCW front faces).

        The arrays may be nested sequences or NumPy arrays; `indices` is a flat run or one row of
        three per triangle (a `(T, 3)` array of faces). `indices_u32` always
        stores 32-bit indices; otherwise 16-bit ones are used when they fit. Normals left out
        are worked out from the faces.
        """
        positions, indices, normals, uvs, colors = self._checked_mesh("mesh", positions, indices, normals, uvs, colors)
        material = self._material_spec(_coerce_material(mat))
        self._ops.append(
            {
                "op": "mesh",
                **self._mesh_arrays(positions, indices, normals, uvs, colors, indices_u32),
                "node": self._node_spec(name, pos, rot, scale, extras),
                "material": material,
            }
        )
        return self._new_node(name, mesh=True)

    def skinned_mesh(
        self,
        positions: Sequence[Vec3],
        indices: Sequence[int],
        *,
        joints: Sequence[tuple[int, int, int, int]],
        weights: Sequence[tuple[float, float, float, float]],
        joint_anchors: Sequence[Vec3],
        inverse_bind_matrices: Sequence[Sequence[float]] | None = None,
        joint_names: Sequence[str] | None = None,
        normals: Sequence[Vec3] | None = None,
        uvs: Sequence[tuple[float, float]] | None = None,
        colors: Sequence[tuple[float, float, float]] | None = None,
        mat: Material | str | tuple[float, float, float] | None = None,
        name: str | None = None,
        joint_extras: Sequence[dict | None] | None = None,
        extras: dict | None = None,
        indices_u32: bool = False,
    ) -> tuple[int, list[int]]:
        """Add an indexed triangle mesh bound to a glTF 2.0 `SKIN` (for Dual-Quaternion Skinning).

        Each joint `k` rests at `joint_anchors[k]` with exact `inverseBindMatrices[k] = T(-anchor_k)`
        so at rest (`animation=None` or identity joint deltas) every vertex stays bit-identically at
        `positions[v]`. Returns `(mesh_node_idx, joint_node_indices)`.

        `inverse_bind_matrices`, where given, are those matrices already worked out: one
        column-major row of 16 for each joint.

        The arrays may be nested sequences or NumPy arrays. `joint_extras[k]` becomes joint node
        `k`'s glTF `extras`, `extras` the mesh node's.
        """
        indices = _flat_triangles(indices)
        positions, indices, joints, weights, normals, uvs, colors = (
            _plain(v) for v in (positions, indices, joints, weights, normals, uvs, colors)
        )
        n_pos = len(positions)
        if n_pos == 0 or len(indices) == 0:
            raise ValueError("skinned_mesh requires non-empty positions and indices")
        if len(indices) % 3 != 0:
            raise ValueError(f"triangle mesh indices must be a multiple of 3, got {len(indices)}")
        lo_idx, hi_idx = _index_range(indices)
        if lo_idx < 0 or hi_idx >= n_pos:
            raise ValueError(f"mesh indices out of range [0, {n_pos - 1}]")
        if len(joints) != n_pos or len(weights) != n_pos:
            raise ValueError(
                f"joints ({len(joints)}) and weights ({len(weights)}) must match positions ({n_pos})"
            )
        for label, rows in (("normals", normals), ("uvs", uvs), ("colors", colors)):
            if rows is not None and len(rows) != n_pos:
                raise ValueError(f"{label} length {len(rows)} != positions length {n_pos}")
        n_joints = len(joint_anchors)
        if n_joints == 0:
            raise ValueError("skinned_mesh requires at least one joint anchor")
        if n_joints > 65535:
            raise ValueError(f"skinned_mesh supports at most 65535 joints, got {n_joints}")
        joints_in_range = False
        xp = _np()
        if xp is not None and hasattr(joints, "dtype"):
            jarr = xp.asarray(joints)
            joints_in_range = bool(
                jarr.dtype.kind in "iu" and jarr.size > 0 and int(jarr.min()) >= 0 and int(jarr.max()) < n_joints
            )
        if not joints_in_range:
            for vi, jrow in enumerate(joints):
                for ji in jrow:
                    if ji < 0 or ji >= n_joints:
                        raise ValueError(
                            f"skinned_mesh vertex {vi} joint index {ji} out of range [0, {n_joints - 1}]"
                        )
        if joint_names is not None and len(joint_names) != n_joints:
            raise ValueError(f"joint_names length {len(joint_names)} != joint_anchors length {n_joints}")
        if joint_extras is not None and len(joint_extras) != n_joints:
            raise ValueError(f"joint_extras length {len(joint_extras)} != joint_anchors length {n_joints}")
        if inverse_bind_matrices is not None and len(inverse_bind_matrices) != n_joints:
            raise ValueError(
                f"inverse_bind_matrices length {len(inverse_bind_matrices)} != joint_anchors length {n_joints}"
            )

        op: dict = {
            "op": "skinned_mesh",
            "material": self._material_spec(_coerce_material(mat)),
            **self._mesh_arrays(positions, indices, normals, uvs, colors, indices_u32),
            "joints": self._file(_u16_rows4(joints)),
            "weights": self._file(_f64_rows(weights, 4)),
            "joint_anchors": [_vec3(anchor) for anchor in joint_anchors],
        }
        if inverse_bind_matrices is not None:
            flat: list[float] = []
            for m in inverse_bind_matrices:
                if len(m) != 16:
                    raise ValueError(f"MAT4 entry requires 16 floats, got {len(m)}")
                flat.extend(float(v) for v in m)
            op["inverse_bind"] = self._file(struct.pack(f"<{len(flat)}f", *flat))
        names = [str(n) for n in joint_names] if joint_names is not None else [f"handle_{k}" for k in range(n_joints)]
        if joint_names is not None:
            op["joint_names"] = names
        if joint_extras is not None:
            op["joint_extras"] = [
                None if e is None else _extras_text(e, "node extras") for e in joint_extras
            ]
        op["node"] = self._node_spec(name, extras=extras)
        self._ops.append(op)
        joint_nodes = [self._new_node(jname) for jname in names]
        return (self._new_node(name, mesh=True), joint_nodes)

    def _shape(
        self,
        shape: dict,
        mat: Material,
        name: str | None,
        pos: Vec3 = (0.0, 0.0, 0.0),
        rot: Vec3 = (0.0, 0.0, 0.0),
        scale: float | Vec3 = (1.0, 1.0, 1.0),
    ) -> int:
        """Ask the engine for a shape it makes the mesh of."""
        material = self._material_spec(mat)
        self._ops.append(
            {"op": "shape", "shape": shape, "node": self._node_spec(name, pos, rot, scale), "material": material}
        )
        return self._new_node(name, mesh=True)

    def box(
        self,
        size: Vec3 = (1.0, 1.0, 1.0),
        *,
        pos: Vec3 = (0.0, 0.0, 0.0),
        rot: Vec3 = (0.0, 0.0, 0.0),
        scale: float | Vec3 = (1.0, 1.0, 1.0),
        mat: Material | str | tuple[float, float, float] | None = None,
        uv_scale: tuple[float, float] = (1.0, 1.0),
        name: str | None = None,
    ) -> int:
        """Closed outward-wound axis-aligned box with per-face normals and UVs."""
        shape = {"kind": "box", "size": _vec3(size), "uv_scale": [float(uv_scale[0]), float(uv_scale[1])]}
        return self._shape(shape, _coerce_material(mat), name, pos, rot, scale)

    def beveled_box(
        self,
        size: Vec3 = (1.0, 1.0, 1.0),
        bevel: float = 0.05,
        *,
        pos: Vec3 = (0.0, 0.0, 0.0),
        rot: Vec3 = (0.0, 0.0, 0.0),
        scale: float | Vec3 = (1.0, 1.0, 1.0),
        mat: Material | str | tuple[float, float, float] | None = None,
        name: str | None = None,
    ) -> int:
        """Box with chamfered edges that catch crisp GGX specular rim highlights."""
        sx, sy, sz = abs(float(size[0])), abs(float(size[1])), abs(float(size[2]))
        if sx < 1e-6 or sy < 1e-6 or sz < 1e-6:
            raise ValueError(f"beveled_box requires positive extents, got {size}")
        shape = {"kind": "beveled_box", "size": [sx, sy, sz], "bevel": float(bevel)}
        return self._shape(shape, _coerce_material(mat), name, pos, rot, scale)

    def plane(
        self,
        width: float = 4.0,
        depth: float = 4.0,
        *,
        subdivs: tuple[int, int] = (1, 1),
        pos: Vec3 = (0.0, 0.0, 0.0),
        rot: Vec3 = (0.0, 0.0, 0.0),
        scale: float | Vec3 = (1.0, 1.0, 1.0),
        mat: Material | str | tuple[float, float, float] | None = None,
        uv_scale: tuple[float, float] = (1.0, 1.0),
        name: str | None = None,
    ) -> int:
        """Horizontal XZ surface facing `+Y` (floor, ground, lane, road, water)."""
        shape = {
            "kind": "plane",
            "width": float(width),
            "depth": float(depth),
            "subdivs": [int(subdivs[0]), int(subdivs[1])],
            "uv_scale": [float(uv_scale[0]), float(uv_scale[1])],
        }
        return self._shape(shape, _coerce_material(mat, double_sided=True), name, pos, rot, scale)

    def quad(
        self,
        width: float = 1.0,
        height: float = 1.0,
        *,
        pos: Vec3 = (0.0, 0.0, 0.0),
        rot: Vec3 = (0.0, 0.0, 0.0),
        scale: float | Vec3 = (1.0, 1.0, 1.0),
        mat: Material | str | tuple[float, float, float] | None = None,
        uv_scale: tuple[float, float] = (1.0, 1.0),
        name: str | None = None,
    ) -> int:
        """Vertical XY quad facing `+Z` (wall, screen, poster, backdrop)."""
        shape = {
            "kind": "quad",
            "width": float(width),
            "height": float(height),
            "uv_scale": [float(uv_scale[0]), float(uv_scale[1])],
        }
        return self._shape(shape, _coerce_material(mat, double_sided=True), name, pos, rot, scale)

    def sphere(
        self,
        radius: float = 0.5,
        *,
        rings: int = 16,
        segments: int = 24,
        pos: Vec3 = (0.0, 0.0, 0.0),
        rot: Vec3 = (0.0, 0.0, 0.0),
        scale: float | Vec3 = (1.0, 1.0, 1.0),
        mat: Material | str | tuple[float, float, float] | None = None,
        name: str | None = None,
    ) -> int:
        """Smooth UV sphere with outward analytical normals."""
        shape = {"kind": "sphere", "radius": float(radius), "rings": int(rings), "segments": int(segments)}
        return self._shape(shape, _coerce_material(mat), name, pos, rot, scale)

    def cylinder(
        self,
        radius: float = 0.5,
        height: float = 1.0,
        *,
        radius_top: float | None = None,
        segments: int = 24,
        capped: bool = True,
        pos: Vec3 = (0.0, 0.0, 0.0),
        rot: Vec3 = (0.0, 0.0, 0.0),
        scale: float | Vec3 = (1.0, 1.0, 1.0),
        mat: Material | str | tuple[float, float, float] | None = None,
        name: str | None = None,
    ) -> int:
        """Cylinder / frustum along Y with smooth side normals and flat caps."""
        shape = {
            "kind": "cylinder",
            "radius": float(radius),
            "height": float(height),
            "radius_top": None if radius_top is None else float(radius_top),
            "segments": int(segments),
            "capped": bool(capped),
        }
        return self._shape(shape, _coerce_material(mat), name, pos, rot, scale)

    def cone(
        self,
        radius: float = 0.5,
        height: float = 1.0,
        *,
        segments: int = 24,
        pos: Vec3 = (0.0, 0.0, 0.0),
        rot: Vec3 = (0.0, 0.0, 0.0),
        scale: float | Vec3 = (1.0, 1.0, 1.0),
        mat: Material | str | tuple[float, float, float] | None = None,
        name: str | None = None,
    ) -> int:
        return self.cylinder(
            radius=radius,
            height=height,
            radius_top=0.0,
            segments=segments,
            capped=True,
            pos=pos,
            rot=rot,
            scale=scale,
            mat=mat,
            name=name,
        )

    def torus(
        self,
        major: float = 0.5,
        minor: float = 0.15,
        *,
        major_segs: int = 28,
        minor_segs: int = 14,
        pos: Vec3 = (0.0, 0.0, 0.0),
        rot: Vec3 = (0.0, 0.0, 0.0),
        scale: float | Vec3 = (1.0, 1.0, 1.0),
        mat: Material | str | tuple[float, float, float] | None = None,
        name: str | None = None,
    ) -> int:
        """Torus lying in the XZ plane (around Y axis)."""
        shape = {
            "kind": "torus",
            "major": float(major),
            "minor": float(minor),
            "major_segs": int(major_segs),
            "minor_segs": int(minor_segs),
        }
        return self._shape(shape, _coerce_material(mat), name, pos, rot, scale)

    def lathe(
        self,
        profile_ry: Sequence[tuple[float, float]],
        *,
        segments: int = 24,
        pos: Vec3 = (0.0, 0.0, 0.0),
        rot: Vec3 = (0.0, 0.0, 0.0),
        scale: float | Vec3 = (1.0, 1.0, 1.0),
        mat: Material | str | tuple[float, float, float] | None = None,
        name: str | None = None,
    ) -> int:
        """Revolve a 2D `(radius, y)` profile (bottom-to-top) around the Y axis (bowling pins, lamps, vases)."""
        if len(profile_ry) < 2:
            raise ValueError("lathe profile requires at least 2 (radius, y) points")
        shape = {
            "kind": "lathe",
            "profile": [[float(r), float(y)] for r, y in profile_ry],
            "segments": int(segments),
        }
        return self._shape(shape, _coerce_material(mat), name, pos, rot, scale)

    def tube(
        self,
        points: Sequence[Vec3],
        radius: float | Sequence[float] = 0.04,
        *,
        segments: int = 10,
        capped: bool = True,
        mat: Material | str | tuple[float, float, float] | None = None,
        name: str | None = None,
    ) -> int:
        """Sweep a circular tube along a 3D polyline using minimal-rotation Bishop frames."""
        if len(points) < 2:
            raise ValueError("tube requires at least 2 points")
        if isinstance(radius, (int, float)):
            radii = [float(radius)] * len(points)
        else:
            radii = [float(r) for r in radius]
            if len(radii) != len(points):
                raise ValueError(
                    f"tube radius sequence length {len(radii)} != points length {len(points)}"
                )
        shape = {
            "kind": "tube",
            "points": [_vec3(p) for p in points],
            "radii": radii,
            "segments": int(segments),
            "capped": bool(capped),
        }
        return self._shape(shape, _coerce_material(mat), name)

    def strut(
        self,
        p0: Vec3,
        p1: Vec3,
        radius: float = 0.04,
        *,
        segments: int = 8,
        mat: Material | str | tuple[float, float, float] | None = None,
        name: str | None = None,
    ) -> int:
        """Structural beam/bar connecting `p0` to `p1` (trusses, cables, legs, handrails)."""
        return self.tube([p0, p1], radius=radius, segments=segments, capped=True, mat=mat, name=name)

    def truss_span(
        self,
        start: Vec3,
        end: Vec3,
        height: float = 1.0,
        width: float = 0.8,
        bays: int = 8,
        bar_radius: float = 0.045,
        *,
        mat: Material | str | tuple[float, float, float] | None = None,
        name: str | None = None,
    ) -> int:
        """Build a 3D Warren/Pratt steel bridge truss span in a single grouped node."""
        start, end = _vec3(start), _vec3(end)
        if math.dist(start, end) < 1e-6:
            raise ValueError("truss_span requires distinct `start` and `end` points")
        bays = max(1, int(bays))
        group_name = name or "truss_span"
        self._ops.append(
            {
                "op": "truss",
                "node": self._node_spec(group_name),
                "start": start,
                "end": end,
                "height": float(height),
                "width": float(width),
                "bays": bays,
                "bar_radius": float(bar_radius),
                "material": self._material_spec(_coerce_material(mat)),
            }
        )
        gid = self._new_node(group_name)
        # Two sides of two chords, a post at each bay's end and a diagonal across each bay;
        # then a deck strut and a top strut at each bay's end.
        for _bar in range(2 * (2 + (bays + 1) + bays) + 2 * (bays + 1)):
            self._new_node(mesh=True)
        return gid

    def add_geo(
        self,
        geo: object,
        *,
        pos: Vec3 = (0.0, 0.0, 0.0),
        rot: Vec3 = (0.0, 0.0, 0.0),
        scale: Vec3 | float = 1.0,
        mat: Material | str | tuple[float, float, float] | None = None,
        split_by: str | None = None,
        name: str | None = None,
        parent: int | None = None,
        extras: dict | None = None,
    ) -> int:
        """Embed a procedural `gpy.Geo` SOP/VDB/Wrangle graph directly into this `Scene3D`."""
        if not hasattr(geo, "to_graph_spec"):
            raise TypeError(f"add_geo expects a `gpy.Geo` instance, got {type(geo).__name__}")
        node_name = name or "geo"
        node_spec = self._node_spec(
            node_name,
            pos=pos,
            rot=rot,
            scale=scale,
            extras=extras,
        )
        if parent is not None:
            node_spec["parent"] = int(parent)
        op: dict = {
            "op": "geo",
            "graph": geo.to_graph_spec(),
            "node": node_spec,
            "material": self._material_spec(_coerce_material(mat)),
        }
        if split_by is not None:
            op["split_by"] = str(split_by)
        self._ops.append(op)
        return self._new_node(node_name, mesh=split_by is None)

    def animate_node(
        self,
        node: int | str,
        times: Sequence[float],
        *,
        translations: Sequence[Vec3] | None = None,
        rotations_deg: Sequence[Vec3] | None = None,
        rotations_quat: Sequence[tuple[float, float, float, float]] | None = None,
        scales: Sequence[Vec3] | None = None,
        name: str = "anim",
    ) -> None:
        """Add glTF keyframe animation channels on a node by index or name.

        Multiple calls sharing the same `name` merge their channels into one animation clip so
        the joints of one skin play synchronously under a single glTF animation name.
        """
        if translations is None and rotations_deg is None and rotations_quat is None and scales is None:
            return
        if rotations_deg is not None and rotations_quat is not None:
            raise ValueError("animate_node accepts either `rotations_deg` or `rotations_quat`, not both")
        t_list = [float(t) for t in times]
        if not t_list:
            raise ValueError("animate_node requires non-empty `times`")
        if t_list[0] < 0.0 or any(not math.isfinite(t) for t in t_list):
            raise ValueError("animate_node `times` must be finite and >= 0")
        for i in range(1, len(t_list)):
            if t_list[i] < t_list[i - 1]:
                raise ValueError(f"animate_node `times` must be non-decreasing: {t_list[i]} < {t_list[i - 1]}")
        for label, seq in (
            ("translations", translations),
            ("rotations_deg", rotations_deg),
            ("rotations_quat", rotations_quat),
            ("scales", scales),
        ):
            if seq is not None and len(seq) != len(t_list):
                raise ValueError(f"animate_node `{label}` length {len(seq)} != times length {len(t_list)}")
        node_idx = self._node_by_name[node] if isinstance(node, str) else int(node)
        if node_idx < 0 or node_idx >= len(self._nodes):
            raise IndexError(f"animate_node index {node_idx} out of range [0, {len(self._nodes) - 1}]")
        op: dict = {"op": "animate", "node": node_idx, "times": t_list, "name": str(name)}
        for label, seq, arity in (
            ("translations", translations, 3),
            ("rotations_deg", rotations_deg, 3),
            ("rotations_quat", rotations_quat, 4),
            ("scales", scales, 3),
        ):
            if seq is not None:
                op[label] = [[float(row[c]) for c in range(arity)] for row in _plain(seq)]
        self._ops.append(op)

    def to_glb_bytes(self) -> bytes:
        """Serialize the scene to a valid binary glTF 2.0 (`.glb`) byte buffer.

        The engine builds it, in one run of `gauge scene`: the same bytes for the same scene.
        """
        spec: dict = {"op": "build", "name": str(self.name), "ops": self._ops, "out": "scene.glb"}
        if self.asset_extras is not None:
            spec["asset_extras"] = _extras_text(self.asset_extras, "asset extras")
        try:
            text = json.dumps(spec, allow_nan=False)
        except ValueError as not_finite:
            raise ValueError(
                "the scene holds a number that is not finite (a NaN or an infinity in a "
                "position, a rotation, a scale, a colour, a material or an animation)"
            ) from not_finite
        with tempfile.TemporaryDirectory(prefix="gauge_scene_") as tmp_s:
            tmp = Path(tmp_s)
            for at, data in enumerate(self._files):
                (tmp / f"f{at}.bin").write_bytes(data)
            (tmp / "scene.json").write_text(text, encoding="utf-8")
            _gauge_ran(_find_gauge_bin(), ["scene", str(tmp / "scene.json")])
            return (tmp / "scene.glb").read_bytes()

    def save(self, path: str | Path) -> Path:
        """Write binary `.glb` to disk and return the resolved `Path`."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.to_glb_bytes())
        return p


def _encode_glb(gltf: dict, bin_chunk: bytes) -> bytes:
    """The GLB container for a glTF JSON object and its (possibly empty) binary buffer."""
    json_bytes = json.dumps(gltf, separators=(",", ":"), allow_nan=False).encode("utf-8")
    json_bytes += b" " * (-len(json_bytes) & 3)
    if len(bin_chunk) > 0:
        bin_bytes = bin_chunk + b"\x00" * (-len(bin_chunk) & 3)
        total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
        header = struct.pack("<III", _GLB_MAGIC, 2, total_len)
        json_hdr = struct.pack("<II", len(json_bytes), _GLB_CHUNK_JSON)
        bin_hdr = struct.pack("<II", len(bin_bytes), _GLB_CHUNK_BIN)
        return header + json_hdr + json_bytes + bin_hdr + bin_bytes
    total_len = 12 + 8 + len(json_bytes)
    header = struct.pack("<III", _GLB_MAGIC, 2, total_len)
    json_hdr = struct.pack("<II", len(json_bytes), _GLB_CHUNK_JSON)
    return header + json_hdr + json_bytes


_GLB_MAGIC = 0x46546C67
_GLB_CHUNK_JSON = 0x4E4F534A
_GLB_CHUNK_BIN = 0x004E4942

# glTF componentType -> (struct code, NumPy dtype, byte size)
_GLB_COMPONENTS = {
    5120: ("b", "<i1", 1),
    5121: ("B", "<u1", 1),
    5122: ("h", "<i2", 2),
    5123: ("H", "<u2", 2),
    5125: ("I", "<u4", 4),
    5126: ("f", "<f4", 4),
}
_GLB_TYPE_ARITY = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


# The most a whole-number component holds: what a `normalized` accessor's numbers are shares of.
_GLB_SHARE_MOST = {5120: 127.0, 5121: 255.0, 5122: 32767.0, 5123: 65535.0, 5125: 4294967295.0}

# A place as three rows of four (a 3x4 affine matrix), as the rest-box reader below keeps them.
_REST_IDENTITY = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]


def _rest_then(outer: list[list[float]], inner: list[list[float]]) -> list[list[float]]:
    """`inner`, and then `outer`."""
    return [
        [sum(outer[r][k] * inner[k][c] for k in range(3)) + (outer[r][3] if c == 3 else 0.0) for c in range(4)]
        for r in range(3)
    ]


def _rest_apply(place: list[list[float]], p: Sequence[float]) -> Vec3:
    return tuple(place[r][0] * p[0] + place[r][1] * p[1] + place[r][2] * p[2] + place[r][3] for r in range(3))  # type: ignore[return-value]


def _rest_rigid(place: list[list[float]]) -> bool:
    """Whether a bone's place is a turn and a move, as the engine judges it before it blends
    bones as dual quaternions (`is_rigid_se3`)."""
    x, y, z = ([place[r][c] for r in range(3)] for c in range(3))

    def dot(a, b):
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    yz = (y[1] * z[2] - y[2] * z[1], y[2] * z[0] - y[0] * z[2], y[0] * z[1] - y[1] * z[0])
    return (
        abs(dot(x, x) - 1.0) < 1e-3
        and abs(dot(y, y) - 1.0) < 1e-3
        and abs(dot(z, z) - 1.0) < 1e-3
        and abs(dot(x, y)) < 1e-3
        and abs(dot(y, z)) < 1e-3
        and abs(dot(z, x)) < 1e-3
        and dot(x, yz) > 0.99
    )


def _rest_quat_mul(a: Sequence[float], b: Sequence[float]) -> list[float]:
    """The Hamilton product of two quaternions `(w, x, y, z)`."""
    return [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]


def _rest_motor(place: list[list[float]]) -> tuple[list[float], list[float]]:
    """A rigid bone's place as a unit dual quaternion `(r, d)`, each `(w, x, y, z)`: its turn
    by Shepperd's method, divided by its length, and `d = t r / 2`
    (`gauge_geom::lie::Motor::from_affine3_unchecked`)."""
    m = place
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0.0:
        s = math.sqrt(max(trace + 1.0, 1e-18)) * 2.0
        q = [0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s]
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(max(1.0 + m[0][0] - m[1][1] - m[2][2], 1e-18)) * 2.0
        q = [(m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s]
    elif m[1][1] > m[2][2]:
        s = math.sqrt(max(1.0 + m[1][1] - m[0][0] - m[2][2], 1e-18)) * 2.0
        q = [(m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s]
    else:
        s = math.sqrt(max(1.0 + m[2][2] - m[0][0] - m[1][1], 1e-18)) * 2.0
        q = [(m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s]
    length = max(math.sqrt(sum(v * v for v in q)), 1e-300)
    r = [v / length for v in q]
    d = [0.5 * v for v in _rest_quat_mul([0.0, m[0][3], m[1][3], m[2][3]], r)]
    return r, d


def _rest_blend(r: list[float], d: list[float], p: Sequence[float]) -> Vec3 | None:
    """Where a weighted sum of dual quaternions takes `p`, brought back to a unit one first
    (`gauge_geom::lie::Motor::blend_apply`); None where the sum says no turn at all."""
    length_sq = sum(v * v for v in r)
    if length_sq <= 1e-12:
        return None
    inv = 1.0 / math.sqrt(length_sq)
    r = [v * inv for v in r]
    d = [v * inv for v in d]
    along = sum(a * b for a, b in zip(r, d))
    d = [d[k] - along * r[k] for k in range(4)]
    w, u = r[0], (r[1], r[2], r[3])
    t = (2 * (u[1] * p[2] - u[2] * p[1]), 2 * (u[2] * p[0] - u[0] * p[2]), 2 * (u[0] * p[1] - u[1] * p[0]))
    ut = (u[1] * t[2] - u[2] * t[1], u[2] * t[0] - u[0] * t[2], u[0] * t[1] - u[1] * t[0])
    moved = (
        2.0 * (r[0] * d[1] - d[0] * r[1] + r[2] * d[3] - r[3] * d[2]),
        2.0 * (r[0] * d[2] - d[0] * r[2] + r[3] * d[1] - r[1] * d[3]),
        2.0 * (r[0] * d[3] - d[0] * r[3] + r[1] * d[2] - r[2] * d[1]),
    )
    return tuple(p[a] + w * t[a] + ut[a] + moved[a] for a in range(3))  # type: ignore[return-value]


def _rest_skinned(at: Sequence[float], whole, skin, bone) -> Vec3:
    """Where a corner at `at` in its mesh's own space is at rest: placed by its node (`whole`),
    or by the bones of `skin` it names (`bone`, its four joints and their shares) as the engine
    places it, one bone's place for a corner wholly on one, else dual quaternions blended when
    every bone of the skin is a turn and a move, else the bones' places summed by share."""
    if skin is None or bone is None:
        return _rest_apply(whole, at)
    places, motors = skin
    joints, shares = bone
    if shares[1] == 0.0 and shares[2] == 0.0 and shares[3] == 0.0 and abs(shares[0] - 1.0) <= 1e-6 and joints[0] < len(places):
        return _rest_apply(places[joints[0]], at)
    total = 0.0
    if motors is not None:
        r, d = [0.0] * 4, [0.0] * 4
        pivot = None
        for joint, share in zip(joints, shares):
            if share == 0.0 or joint >= len(motors):
                continue
            motor = motors[joint]
            if pivot is None:
                pivot, sign = motor, 1.0
            else:
                # One on the far side of the first is the same motion, summed as its antipode.
                sign = -1.0 if sum(a * b for a, b in zip(pivot[0], motor[0])) < 0.0 else 1.0
            total += share
            for k in range(4):
                r[k] += motor[0][k] * share * sign
                d[k] += motor[1][k] * share * sign
        if total > 1e-9:
            placed = _rest_blend(r, d, at)
            return placed if placed is not None else (float(at[0]), float(at[1]), float(at[2]))
        return _rest_apply(whole, at)
    summed = [[0.0] * 4 for _ in range(3)]
    for joint, share in zip(joints, shares):
        if share == 0.0 or joint >= len(places):
            continue
        total += share
        for r in range(3):
            for c in range(4):
                summed[r][c] += places[joint][r][c] * share
    return _rest_apply(summed if total > 1e-9 else whole, at)
_GLB_OBJECT_LISTS = (
    "accessors",
    "animations",
    "bufferViews",
    "buffers",
    "images",
    "materials",
    "meshes",
    "nodes",
    "samplers",
    "scenes",
    "skins",
    "textures",
)


def _glb_count(value, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"malformed GLB: {what} must be a non-negative integer, got {value!r}")
    return value


class GlbDocument:
    """A binary glTF 2.0 file read by `read_glb`: the parsed JSON, the BIN chunk, and accessors to both.

    `json` is the glTF JSON object exactly as parsed (key order kept) and `bin` the binary buffer
    (`b""` when the file has none). Every helper raises `ValueError` for a file that does not
    hold together (an index out of range, a view that runs past the buffer, ...).
    """

    def __init__(self, gltf: dict, bin_chunk: bytes) -> None:
        self.json = gltf
        self.bin = bin_chunk

    def _item(self, collection: str, index) -> dict:
        items = self.json.get(collection)
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError(f"malformed GLB: {collection} index must be an integer, got {index!r}")
        if not isinstance(items, list) or index < 0 or index >= len(items):
            size = len(items) if isinstance(items, list) else 0
            raise ValueError(f"malformed GLB: {collection}[{index}] does not exist ({size} entries)")
        return items[index]

    @staticmethod
    def _extras(entry: dict):
        extras = entry.get("extras")
        return extras if isinstance(extras, dict) else None

    @property
    def asset_extras(self) -> dict | None:
        """`asset.extras`, or None when the file has none."""
        return self._extras(self.json["asset"])

    def node_extras(self, index: int) -> dict | None:
        """`nodes[index].extras`, or None when that node has none."""
        return self._extras(self._item("nodes", index))

    def material_extras(self, index: int) -> dict | None:
        """`materials[index].extras`, or None when that material has none."""
        return self._extras(self._item("materials", index))

    def _view_bytes(self, index) -> tuple[int, int, dict]:
        """`(start, length, view)` of a bufferView, checked against the BIN chunk."""
        view = self._item("bufferViews", index)
        if view.get("buffer", 0) != 0:
            raise ValueError(f"malformed GLB: bufferViews[{index}] uses a buffer other than the embedded one")
        start = _glb_count(view.get("byteOffset", 0), f"bufferViews[{index}].byteOffset")
        length = _glb_count(view.get("byteLength"), f"bufferViews[{index}].byteLength")
        if start + length > len(self.bin):
            raise ValueError(
                f"malformed GLB: bufferViews[{index}] covers bytes {start}..{start + length} "
                f"of a {len(self.bin)}-byte buffer"
            )
        return start, length, view

    def accessor(self, index: int):
        """The data of `accessors[index]`.

        With NumPy installed: a read-only array of shape `(count,)` for `SCALAR` and
        `(count, components)` otherwise, in the stored component type. Without it: a list of
        numbers for `SCALAR` and a list of tuples otherwise.
        """
        acc = self._item("accessors", index)
        where = f"accessors[{index}]"
        if "sparse" in acc:
            raise ValueError(f"unsupported GLB: {where} is sparse")
        component = acc.get("componentType")
        if isinstance(component, bool) or not isinstance(component, int) or component not in _GLB_COMPONENTS:
            raise ValueError(f"malformed GLB: {where}.componentType {component!r} is not a glTF component type")
        kind = acc.get("type")
        if not isinstance(kind, str) or kind not in _GLB_TYPE_ARITY:
            raise ValueError(f"malformed GLB: {where}.type {kind!r} is not a glTF accessor type")
        code, dtype, size = _GLB_COMPONENTS[component]
        arity = _GLB_TYPE_ARITY[kind]
        if kind.startswith("MAT") and size < 4:
            raise ValueError(f"unsupported GLB: {where} is a matrix of {size}-byte components")
        count = _glb_count(acc.get("count"), f"{where}.count")
        element = arity * size
        xp = _np()
        if "bufferView" not in acc:
            # glTF 2.0 §3.6.2: an accessor without a bufferView is all zeros.
            if count * element > 1 << 31:
                raise ValueError(f"malformed GLB: {where} declares {count} elements with no data")
            if xp is not None:
                out = xp.zeros((count,) if arity == 1 else (count, arity), dtype=dtype)
                out.setflags(write=False)
                return out
            zero = 0.0 if code == "f" else 0
            return [zero] * count if arity == 1 else [(zero,) * arity] * count
        start, length, view = self._view_bytes(acc["bufferView"])
        offset = start + _glb_count(acc.get("byteOffset", 0), f"{where}.byteOffset")
        stride = view.get("byteStride")
        stride = element if stride is None else _glb_count(stride, f"bufferViews[{acc['bufferView']}].byteStride")
        if count > 0 and stride < element:
            raise ValueError(f"malformed GLB: {where} elements are {element} bytes but its stride is {stride}")
        needed = stride * (count - 1) + element if count > 0 else 0
        if offset + needed > start + length:
            raise ValueError(
                f"malformed GLB: {where} needs {needed} bytes at {offset - start} of a {length}-byte bufferView"
            )
        if xp is not None:
            if stride == element or count == 0:
                out = xp.frombuffer(self.bin, dtype=dtype, count=count * arity, offset=offset)
                return out if arity == 1 else out.reshape(count, arity)
            out = xp.ndarray((count, arity), dtype=dtype, buffer=self.bin, offset=offset, strides=(stride, size)).copy()
            out.setflags(write=False)
            return out[:, 0] if arity == 1 else out
        if stride == element or count == 0:
            flat = struct.unpack_from(f"<{count * arity}{code}", self.bin, offset)
        else:
            flat = tuple(
                v for i in range(count) for v in struct.unpack_from(f"<{arity}{code}", self.bin, offset + i * stride)
            )
        if arity == 1:
            return list(flat)
        return [flat[i : i + arity] for i in range(0, count * arity, arity)]

    def meshes(self) -> list[dict]:
        """Every triangle primitive a node shows, as arrays to compute on.

        One entry per primitive of each node that has a mesh: `node` (its index), `name`,
        `material` (index, or None), `positions` `(N, 3)`, `triangles` `(T, 3)`, and `normals`,
        `uvs`, `colors` where the file has them (None otherwise). Positions are the mesh's own,
        before its node's transform, which is in `json["nodes"][node]`. A primitive with no
        indices is read as its vertices in order; one that is not triangles is left out. With
        NumPy the arrays are read-only views of the file: `.copy()` one to change it.
        """
        xp = _np()
        found: list[dict] = []
        nodes = self.json.get("nodes")
        for node_index, node in enumerate(nodes if isinstance(nodes, list) else []):
            if "mesh" not in node:
                continue
            where = f"nodes[{node_index}]'s mesh"
            mesh = self._item("meshes", node["mesh"])
            primitives = mesh.get("primitives", [])
            if not isinstance(primitives, list):
                raise ValueError(f"malformed GLB: the primitives of {where} are not a list")
            for primitive in primitives:
                attributes = primitive.get("attributes") if isinstance(primitive, dict) else None
                if not isinstance(attributes, dict):
                    raise ValueError(f"malformed GLB: a primitive of {where} has no attributes")
                if primitive.get("mode", 4) != 4 or "POSITION" not in attributes:
                    continue

                def read(key: str, kind: str):
                    if key not in attributes:
                        return None
                    if self._item("accessors", attributes[key]).get("type") != kind:
                        raise ValueError(f"malformed GLB: {key} of {where} is not {kind}")
                    return self.accessor(attributes[key])

                positions = read("POSITION", "VEC3")
                count = len(positions)
                if "indices" in primitive:
                    declared = self._item("accessors", primitive["indices"])
                    if declared.get("type") != "SCALAR" or declared.get("componentType") not in (5121, 5123, 5125):
                        raise ValueError(f"malformed GLB: the indices of {where} are not unsigned integers")
                    flat = self.accessor(primitive["indices"])
                    if len(flat) > 0 and int(max(flat) if xp is None else flat.max()) >= count:
                        raise ValueError(f"malformed GLB: the indices of {where} reach past its {count} vertices")
                elif xp is not None:
                    flat = xp.arange(count, dtype=xp.uint32)
                    flat.setflags(write=False)
                else:
                    flat = list(range(count))
                if len(flat) % 3 != 0:
                    raise ValueError(f"malformed GLB: a triangle primitive of {where} has {len(flat)} indices")
                if xp is not None:
                    triangles = flat.reshape(-1, 3)
                else:
                    triangles = [tuple(flat[i : i + 3]) for i in range(0, len(flat), 3)]
                found.append(
                    {
                        "node": node_index,
                        "name": node.get("name", mesh.get("name")),
                        "material": primitive.get("material"),
                        "positions": positions,
                        "triangles": triangles,
                        "normals": read("NORMAL", "VEC3"),
                        "uvs": read("TEXCOORD_0", "VEC2"),
                        "colors": self.accessor(attributes["COLOR_0"]) if "COLOR_0" in attributes else None,
                    }
                )
        return found

    # -- where the engine has the file's corners at rest ----------------------------------------
    #
    # The methods below read a file as Gauge's glTF reader (`gauge-compose`,
    # `draw/three_d/gltf.rs`) does, step for step, so that the box a world fits a model into is
    # the engine's: the nodes the scene shows, the corners each primitive gives (triangles,
    # strips and fans; without normals, only the corners a triangle uses), morph targets at
    # their rest weights, whole numbers of a `normalized` accessor as shares, a node's turn
    # divided by its length, and a skinned corner placed by its bones as the engine blends
    # them. A file the engine refuses is refused here.

    def _rest_numbers(self, index, across: int) -> list[tuple[float, ...]]:
        """The elements of accessor `index`, `across` numbers each, as the engine reads them:
        floats as they are, and the whole numbers of a `normalized` accessor as shares of the
        most their type holds, no less than -1."""
        acc = self._item("accessors", index)
        told = _GLB_TYPE_ARITY.get(acc.get("type"))
        if told != across:
            raise ValueError(f"malformed GLB: accessors[{index}] has {told} numbers to an element, read as {across}")
        data = self.accessor(index)
        rows = data.tolist() if hasattr(data, "tolist") else data
        if across == 1:
            rows = [(v,) for v in rows]
        component = acc.get("componentType")
        if acc.get("normalized") is True and component != 5126:
            most = _GLB_SHARE_MOST[component]
            return [tuple(max(float(v) / most, -1.0) for v in row) for row in rows]
        return [tuple(float(v) for v in row) for row in rows]

    def _rest_indices(self, index) -> list[int]:
        acc = self._item("accessors", index)
        if acc.get("type") != "SCALAR" or acc.get("componentType") not in (5121, 5123, 5125):
            raise ValueError(f"malformed GLB: accessors[{index}] holds indices that are not whole numbers")
        data = self.accessor(index)
        return [int(v) for v in (data.tolist() if hasattr(data, "tolist") else data)]

    @staticmethod
    def _rest_own_place(node: dict) -> list[list[float]]:
        """A node's own place as three rows of four: its `matrix`, read a column at a time with
        its last row left out, or else its translation, its rotation divided by its length and
        its scale."""
        matrix = node.get("matrix")
        if isinstance(matrix, list) and len(matrix) == 16:
            m = [float(v) for v in matrix]
            return [[m[col * 4 + row] for col in range(4)] for row in range(3)]

        def said(key: str, default: tuple[float, ...]) -> list[float]:
            value = node.get(key)
            ok = isinstance(value, list) and len(value) == len(default)
            return [float(v) for v in value] if ok else list(default)

        t = said("translation", (0.0, 0.0, 0.0))
        q = said("rotation", (0.0, 0.0, 0.0, 1.0))
        s = said("scale", (1.0, 1.0, 1.0))
        length = max(math.sqrt(sum(v * v for v in q)), 1e-300)
        x, y, z, w = (v / length for v in q)
        turn = [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
        return [[turn[r][0] * s[0], turn[r][1] * s[1], turn[r][2] * s[2], t[r]] for r in range(3)]

    def _rest_corners(self) -> list[Vec3]:
        """Every corner the engine fits, where it is at rest: in the file's units and glTF's
        axes, after its nodes, its morph targets at their rest weights and its bones."""
        doc = self.json

        def index_of(value, size: int) -> int | None:
            ok = isinstance(value, int) and not isinstance(value, bool) and 0 <= value < size
            return value if ok else None

        told = doc.get("nodes") if isinstance(doc.get("nodes"), list) else []
        count = len(told)

        def under(node) -> list[int]:
            children = node.get("children") if isinstance(node, dict) else None
            found = (index_of(c, count) for c in (children if isinstance(children, list) else []))
            return [c for c in found if c is not None]

        parent: list[int | None] = [None] * count
        for i, node in enumerate(told):
            for child in under(node):
                parent[child] = i
        # Every node after the one it is under, from those under none.
        order = [i for i in range(count) if parent[i] is None]
        k = 0
        while k < len(order) and len(order) <= count:
            order.extend(under(told[order[k]]))
            k += 1
        # As many as the file has is not each of them once: one named twice makes up the count
        # for one in a ring.
        if len(order) != count or len(set(order)) != count:
            raise ValueError("malformed GLB: its nodes go round in a ring")
        places: list[list[list[float]]] = [_REST_IDENTITY] * count
        for i in order:
            own = self._rest_own_place(told[i] if isinstance(told[i], dict) else {})
            places[i] = own if parent[i] is None else _rest_then(places[parent[i]], own)
        # The nodes of the scene it opens on, or, where that names none, those under no other.
        scenes = doc.get("scenes") if isinstance(doc.get("scenes"), list) else []
        scene = doc.get("scene")
        scene = scene if isinstance(scene, int) and not isinstance(scene, bool) and scene >= 0 else 0
        roots = scenes[scene].get("nodes") if scene < len(scenes) and isinstance(scenes[scene], dict) else None
        if isinstance(roots, list):
            shown = [r for r in (index_of(r, count) for r in roots) if r is not None]
        else:
            shown = [i for i in range(count) if parent[i] is None]
        k = 0
        while k < len(shown) and len(shown) <= count:
            shown.extend(under(told[shown[k]]))
            k += 1
        skins = []
        for skin in doc.get("skins") if isinstance(doc.get("skins"), list) else []:
            joints = skin.get("joints") if isinstance(skin, dict) else None
            joints = [j for j in (joints if isinstance(joints, list) else []) if isinstance(j, int) and not isinstance(j, bool) and j >= 0]
            bound = skin.get("inverseBindMatrices") if isinstance(skin, dict) else None
            if bound is None:
                inverse = [_REST_IDENTITY] * len(joints)
            else:
                inverse = [[[m[col * 4 + row] for col in range(4)] for row in range(3)] for m in self._rest_numbers(bound, 16)]
            if len(inverse) != len(joints):
                raise ValueError("malformed GLB: a skin's bones and where they were bound do not match")
            bones = [_rest_then(places[j], inv) if j < count else _REST_IDENTITY for j, inv in zip(joints, inverse)]
            motors = [_rest_motor(b) for b in bones] if all(_rest_rigid(b) for b in bones) else None
            skins.append((bones, motors))
        meshes = doc.get("meshes") if isinstance(doc.get("meshes"), list) else []
        corners: list[Vec3] = []
        triangles = 0
        for index in shown:
            node = told[index] if isinstance(told[index], dict) else {}
            mesh_index = index_of(node.get("mesh"), len(meshes))
            if mesh_index is None or not isinstance(meshes[mesh_index], dict):
                continue
            mesh = meshes[mesh_index]
            skin_index = index_of(node.get("skin"), len(skins))
            # How much of each morph target it has at rest: as its node says, or else its mesh.
            weights = node.get("weights") if isinstance(node.get("weights"), list) else mesh.get("weights")
            weights = [float(w) for w in weights] if isinstance(weights, list) else []
            primitives = mesh.get("primitives")
            for primitive in primitives if isinstance(primitives, list) else []:
                triangles += self._rest_primitive(
                    primitive if isinstance(primitive, dict) else {},
                    places[index],
                    skins[skin_index] if skin_index is not None else None,
                    weights,
                    corners,
                )
        if triangles == 0:
            raise ValueError("the file's scene shows no triangles")
        return corners

    def _rest_primitive(self, primitive: dict, whole, skin, weights: list[float], corners: list[Vec3]) -> int:
        """Add the corners of one primitive at rest to `corners`; how many triangles it has."""
        mode = primitive.get("mode", 4)
        if mode not in (4, 5, 6):
            # Points and lines have no sides.
            return 0
        attributes = primitive.get("attributes") if isinstance(primitive.get("attributes"), dict) else {}
        if "POSITION" not in attributes:
            return 0
        points = self._rest_numbers(attributes["POSITION"], 3)
        normals = None
        if "NORMAL" in attributes:
            normals = self._rest_numbers(attributes["NORMAL"], 3)
            normals = normals if len(normals) == len(points) else None
        if "indices" in primitive:
            indices = self._rest_indices(primitive["indices"])
        else:
            indices = list(range(len(points)))
        if any(i >= len(points) for i in indices):
            raise ValueError("malformed GLB: an index is past its points")
        if mode == 4:
            threes = [indices[i : i + 3] for i in range(0, len(indices) - 2, 3)]
        elif mode == 5:
            threes = [indices[i : i + 3] for i in range(len(indices) - 2)]
        else:
            threes = [[indices[0], indices[i], indices[i + 1]] for i in range(1, len(indices) - 1)]
        # Which bones move each corner, and how much each: the first four it names.
        bones = None
        if skin is not None and "JOINTS_0" in attributes and "WEIGHTS_0" in attributes:
            joints = self._rest_numbers(attributes["JOINTS_0"], 4)
            shares = self._rest_numbers(attributes["WEIGHTS_0"], 4)
            bones = [
                (tuple(int(j) for j in four), tuple(w / max(sum(ws), 1e-12) for w in ws))
                for four, ws in zip(joints, shares)
            ]
            if len(bones) != len(points):
                bones = None
        targets = []
        for target in primitive.get("targets") if isinstance(primitive.get("targets"), list) else []:
            moved = None
            if isinstance(target, dict) and "POSITION" in target:
                moved = self._rest_numbers(target["POSITION"], 3)
            targets.append(moved if moved is not None and len(moved) == len(points) else None)
        active = [
            (target, weights[i]) for i, target in enumerate(targets) if i < len(weights) and weights[i] != 0.0 and target is not None
        ]
        used = range(len(points)) if normals is not None else [c for three in threes for c in three]
        for corner in used:
            at = points[corner]
            for target, weight in active:
                by = target[corner]
                at = (at[0] + by[0] * weight, at[1] + by[1] * weight, at[2] + by[2] * weight)
            corners.append(_rest_skinned(at, whole, skin, bones[corner] if bones is not None else None))
        return len(threes)
    def rest_bounds(self) -> tuple[Vec3, Vec3]:
        """`(least, most)`: the smallest box along the file's own axes that holds every corner
        the engine fits, each where it is at rest, in the file's units and glTF's axes (`+Y` up).

        It is the box the engine fits a `gen=mesh` clip's file into: the middle of it is where
        the clip stands, and its height along `Y` is the clip's `height`
        (`WorldObject.to_world`). The corners are read as the engine reads them: those of the
        scene's nodes (or of every node under none, where the scene names none), of triangles,
        strips and fans, where a primitive tells no normals only the corners its triangles use,
        moved by their morph targets at the weights the node (or else the mesh) gives, a
        `normalized` accessor's whole numbers as shares of the most they hold, each node's turn
        divided by its length, and a skinned corner placed by its bones as the engine blends
        them at rest. A file with no triangles, or one the engine cannot read, is refused with
        `ValueError`."""
        corners = self._rest_corners()
        least = tuple(min(p[a] for p in corners) for a in range(3))
        most = tuple(max(p[a] for p in corners) for a in range(3))
        return (least, most)  # type: ignore[return-value]

    def image_bytes(self, index: int) -> bytes:
        """The encoded bytes (PNG, JPEG, ...) of the embedded `images[index]`."""
        image = self._item("images", index)
        if "bufferView" in image:
            start, length, _view = self._view_bytes(image["bufferView"])
            return bytes(self.bin[start : start + length])
        uri = image.get("uri")
        if isinstance(uri, str) and uri.startswith("data:") and ";base64," in uri:
            import base64
            import binascii

            try:
                return base64.b64decode(uri.split(";base64,", 1)[1], validate=True)
            except (binascii.Error, ValueError) as err:
                raise ValueError(f"malformed GLB: images[{index}] has a broken data URI: {err}") from None
        raise ValueError(f"unsupported GLB: images[{index}] is not embedded in the file")

    def texture_image_bytes(self, index: int) -> bytes:
        """The encoded bytes of the image `textures[index]` shows."""
        texture = self._item("textures", index)
        if "source" not in texture:
            raise ValueError(f"malformed GLB: textures[{index}] has no source image")
        return self.image_bytes(texture["source"])

    def to_glb_bytes(self) -> bytes:
        """Write the document back out; a file this module wrote comes back byte for byte."""
        return _encode_glb(self.json, self.bin)


def read_glb(source: bytes | bytearray | memoryview | str | Path) -> GlbDocument:
    """Read a binary glTF 2.0 file (a path, or its bytes) into a `GlbDocument`.

    Checks the container (magic, version 2, declared lengths, 4-byte chunk padding, a JSON chunk
    first) and that the JSON is a glTF object whose collections are lists of objects and whose
    buffer fits the BIN chunk. Raises `ValueError` saying what is wrong with a malformed file.
    """
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
    else:
        data = Path(source).read_bytes()
    if len(data) < 12:
        raise ValueError(f"malformed GLB: {len(data)} bytes is shorter than the 12-byte header")
    magic, version, total = struct.unpack_from("<III", data, 0)
    if magic != _GLB_MAGIC:
        raise ValueError("malformed GLB: the file does not start with the magic `glTF`")
    if version != 2:
        raise ValueError(f"unsupported GLB: container version {version} (only version 2 is read)")
    if total != len(data):
        raise ValueError(f"malformed GLB: the header declares {total} bytes but the file has {len(data)}")
    gltf_bytes = None
    bin_chunk = b""
    seen_bin = False
    offset = 12
    index = 0
    while offset < len(data):
        if offset + 8 > len(data):
            raise ValueError(f"malformed GLB: chunk {index} header runs past the end of the file")
        length, kind = struct.unpack_from("<II", data, offset)
        offset += 8
        if length & 3:
            raise ValueError(f"malformed GLB: chunk {index} is {length} bytes, not padded to a multiple of 4")
        if offset + length > len(data):
            raise ValueError(f"malformed GLB: chunk {index} declares {length} bytes but only {len(data) - offset} follow")
        if index == 0:
            if kind != _GLB_CHUNK_JSON:
                raise ValueError("malformed GLB: the first chunk is not the JSON chunk")
            gltf_bytes = data[offset : offset + length]
        elif index == 1 and kind == _GLB_CHUNK_BIN:
            bin_chunk = data[offset : offset + length]
            seen_bin = True
        elif kind in (_GLB_CHUNK_JSON, _GLB_CHUNK_BIN):
            raise ValueError(f"malformed GLB: chunk {index} repeats or misplaces a JSON/BIN chunk")
        offset += length
        index += 1
    if gltf_bytes is None:
        raise ValueError("malformed GLB: the file has no JSON chunk")
    try:
        gltf = json.loads(gltf_bytes.decode("utf-8"))
    except RecursionError:
        raise ValueError("malformed GLB: the JSON chunk nests too deeply") from None
    except ValueError as err:  # UnicodeDecodeError and JSONDecodeError are both ValueError
        raise ValueError(f"malformed GLB: the JSON chunk does not parse: {err}") from None
    if not isinstance(gltf, dict):
        raise ValueError("malformed GLB: the JSON chunk is not an object")
    asset = gltf.get("asset")
    if not isinstance(asset, dict) or not isinstance(asset.get("version"), str):
        raise ValueError("malformed GLB: the JSON has no `asset.version`")
    for key in _GLB_OBJECT_LISTS:
        items = gltf.get(key)
        if items is None:
            continue
        if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
            raise ValueError(f"malformed GLB: `{key}` must be a list of objects")
    buffers = gltf.get("buffers") or []
    if buffers:
        declared = _glb_count(buffers[0].get("byteLength"), "buffers[0].byteLength")
        if "uri" not in buffers[0]:
            if not seen_bin:
                raise ValueError("malformed GLB: the JSON declares an embedded buffer but the file has no BIN chunk")
            if declared > len(bin_chunk):
                raise ValueError(
                    f"malformed GLB: buffers[0] declares {declared} bytes but the BIN chunk has {len(bin_chunk)}"
                )
            # Drop the chunk's alignment padding so `bin` is exactly the declared buffer.
            if len(bin_chunk) - declared < 4:
                bin_chunk = bin_chunk[:declared]
    return GlbDocument(gltf, bin_chunk)


@dataclass(frozen=True)
class ProjectedTextures:
    """Output of :func:`project_mesh_textures` (`gauge scene`, ``op: "project"``).

    Raw ``rgb_png`` keeps unobserved texels black and matches ``trust_png`` (`0` strictly where
    unobserved). ``filled_png`` is populated only when ``fill_holes != "none"`` so preview seam
    extension never hides what was actually observed.
    """

    rgb_png: bytes
    trust_png: bytes
    residual_png: bytes
    width: int
    height: int
    observed_ratio: float
    mean_precision: float
    mean_residual: float
    max_residual: float
    sheaf: dict
    report: dict
    filled_png: bytes | None = None
    specular_png: bytes | None = None
    specular: dict | None = None
    sh_probe: dict | None = None
    precision_f32: bytes | None = None
    anisotropy_f32: bytes | None = None
    albedo_png: bytes | None = None
    visibility_png: bytes | None = None
    irradiance_f32: bytes | None = None
    shadow_albedo: dict | None = None
    ghosting_png: bytes | None = None
    displacement_uv_f32: bytes | None = None
    displacement_world_f32: bytes | None = None
    slip_f32: bytes | None = None
    normal_offset_f32: bytes | None = None
    condition_f32: bytes | None = None
    displacement: dict | None = None


@dataclass(frozen=True)
class VdtmRender:
    """Output of :func:`render_vdtm_view` (`gauge scene`, ``op: "vdtm"``).

    UV-free render-time multi-view camera projection (Unstructured Lumigraph Rendering with
    depth-gated Heckbert EWA pullback) directly on the authored triangle mesh.
    """

    rgb_png: bytes
    alpha_png: bytes
    trust_png: bytes
    residual_png: bytes
    width: int
    height: int
    mesh_pixels: int
    observed_pixels: int
    observed_ratio: float
    mean_precision: float
    mean_residual: float
    max_residual: float
    sheaf: dict
    report: dict
    depth_f32: bytes | None = None
    precision_f32: bytes | None = None


def _unwrap_scalar(value: object) -> object:
    if (
        hasattr(value, "item")
        and callable(value.item)
        and not isinstance(value, (int, float, bool, str, bytes))
        and getattr(value, "ndim", 0) == 0
    ):
        return value.item()
    return value


def _strict_bool(value: object, name: str) -> bool:
    raw = _unwrap_scalar(value)
    if not isinstance(raw, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}")
    return raw


def _json_scalar(value: object, name: str) -> float:
    raw = _unwrap_scalar(value)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {type(value).__name__}")
    try:
        out = float(raw)
    except OverflowError as err:
        raise ValueError(f"{name} overflows float: {value!r}") from err
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {out!r}")
    return out


def _strict_int(value: object, name: str) -> int:
    raw = _unwrap_scalar(value)
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    return int(raw)


def _coerce_row(row: object, length: int, name: str) -> list:
    if isinstance(row, (str, bytes, bytearray, memoryview, dict)):
        raise ValueError(f"{name} must have {length} elements, got {type(row).__name__}")
    src = row.tolist() if hasattr(row, "tolist") and callable(row.tolist) else row
    try:
        items = list(src)
    except TypeError as err:
        raise ValueError(f"{name} must be a sequence of length {length}, got {type(row).__name__}") from err
    if len(items) != length:
        raise ValueError(f"{name} must have {length} elements, got {len(items)}")
    return items


def _png_dimensions(raw: bytes) -> tuple[int, int] | None:
    if len(raw) >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[12:16] == b"IHDR":
        w, h = struct.unpack(">II", raw[16:24])
        if w > 0 and h > 0:
            return (w, h)
    return None


def _mask_elem_to_u8(value: object, name: str) -> int:
    raw = _unwrap_scalar(value)
    if isinstance(raw, bool):
        return 255 if raw else 0
    if isinstance(raw, (int, float)):
        try:
            fv = float(raw)
        except OverflowError:
            return 255 if raw > 0 else 0
        return 255 if (not math.isnan(fv) and fv > 0.0) else 0
    raise ValueError(f"{name} elements must be bool, int, or float, got {type(value).__name__}")


def _coerce_raw_bytes(src: object, name: str) -> bytes:
    if isinstance(src, (bytes, bytearray)):
        return bytes(src)
    if isinstance(src, memoryview):
        return src.tobytes()
    raise ValueError(f"{name} must be bytes, bytearray, or memoryview, got {type(src).__name__}")


def _coerce_camera_dict(cam: object, idx: int, *, label: str | None = None) -> dict[str, float]:
    prefix = label if label is not None else f"observation {idx} camera"
    fields = ("x", "y", "z", "pan", "tilt", "roll", "fov")
    if isinstance(cam, dict):
        extra = set(cam) - set(fields)
        if extra:
            raise ValueError(f"{prefix} has unexpected keys: {sorted(extra, key=repr)}")
        return {str(k): _json_scalar(v, f"{prefix}.{k}") for k, v in cam.items()}
    if all(hasattr(cam, f) for f in ("x", "y", "z", "pan", "tilt", "roll")):
        out = {f: _json_scalar(getattr(cam, f), f"{prefix}.{f}") for f in ("x", "y", "z", "pan", "tilt", "roll")}
        if hasattr(cam, "fov"):
            out["fov"] = _json_scalar(getattr(cam, "fov"), f"{prefix}.fov")
        return out
    raise ValueError(f"{prefix} must be a dict or CameraKey with {fields}, got {type(cam).__name__}")


def _coerce_pose_dict(pose: object, idx: int, *, label: str | None = None) -> dict:
    prefix = label if label is not None else f"observation {idx} object_pose"
    if isinstance(pose, dict):
        extra = set(pose) - {"r", "R", "t"}
        if extra:
            raise ValueError(f"{prefix} has unexpected keys: {sorted(extra, key=repr)}")
        if "r" in pose and "R" in pose:
            raise ValueError(f"{prefix} cannot specify both 'r' and 'R'")
        r_src = pose["r"] if "r" in pose else pose.get("R")
        t_src = pose.get("t")
    elif hasattr(pose, "R") and hasattr(pose, "t"):
        r_src = getattr(pose, "R")
        t_src = getattr(pose, "t")
    elif hasattr(pose, "r") and hasattr(pose, "t"):
        r_src = getattr(pose, "r")
        t_src = getattr(pose, "t")
    else:
        raise ValueError(f"{prefix} must be a dict or SE3, got {type(pose).__name__}")
    if r_src is None or t_src is None:
        raise ValueError(f"{prefix} requires both 'r' (3×3) and 't' (3)")
    r_rows_raw = _coerce_row(r_src, 3, f"{prefix}.r")
    r_rows = [_coerce_row(row, 3, f"{prefix}.r[{a}]") for a, row in enumerate(r_rows_raw)]
    t_vals = _coerce_row(t_src, 3, f"{prefix}.t")
    return {
        "r": [
            [_json_scalar(r_rows[a][b], f"{prefix}.r[{a}][{b}]") for b in range(3)]
            for a in range(3)
        ],
        "t": [_json_scalar(t_vals[a], f"{prefix}.t[{a}]") for a in range(3)],
    }


def _write_mask_entry(
    tmp: Path,
    idx: int,
    mask_src: object,
    entry: dict,
    expected_size: tuple[int, int] | None = None,
) -> None:
    png_magic = b"\x89PNG\r\n\x1a\n"
    if isinstance(mask_src, (bool, int, float)):
        raise ValueError(f"observation {idx} mask cannot be a scalar {type(mask_src).__name__}")
    if isinstance(mask_src, (bytes, bytearray, memoryview)):
        raw = mask_src.tobytes() if isinstance(mask_src, memoryview) else bytes(mask_src)
        if raw[:8] == png_magic:
            mname = f"mask_{idx}.png"
            (tmp / mname).write_bytes(raw)
            entry["mask_png_path"] = mname
        else:
            if expected_size is not None:
                exp_w, exp_h = expected_size
                if len(raw) != exp_w * exp_h:
                    raise ValueError(
                        f"observation {idx} raw mask length {len(raw)} != expected {exp_w * exp_h} ({exp_w}×{exp_h})"
                    )
            mname = f"mask_{idx}.bin"
            (tmp / mname).write_bytes(raw)
            entry["mask_path"] = mname
        return
    if isinstance(mask_src, (str, Path)):
        if isinstance(mask_src, str) and not mask_src.strip():
            raise ValueError(f"observation {idx} mask path is empty")
        mpath = Path(mask_src)
        raw = mpath.read_bytes()
        if raw[:8] == png_magic:
            mname = f"mask_{idx}.png"
            (tmp / mname).write_bytes(raw)
            entry["mask_png_path"] = mname
            return
        if mpath.suffix.lower() in (".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"):
            if Image is None:
                raise RuntimeError("Pillow is required to transcode non-PNG mask image files")
            with Image.open(mpath) as im:
                mname = f"mask_{idx}.png"
                im.convert("RGBA").save(tmp / mname, format="PNG")
                entry["mask_png_path"] = mname
            return
        if expected_size is not None:
            exp_w, exp_h = expected_size
            if len(raw) != exp_w * exp_h:
                raise ValueError(
                    f"observation {idx} raw mask length {len(raw)} != expected {exp_w * exp_h} ({exp_w}×{exp_h})"
                )
        mname = f"mask_{idx}.bin"
        (tmp / mname).write_bytes(raw)
        entry["mask_path"] = mname
        return
    if Image is not None and isinstance(mask_src, Image.Image):
        mname = f"mask_{idx}.png"
        mask_src.convert("RGBA").save(tmp / mname, format="PNG")
        entry["mask_png_path"] = mname
        return
    xp = _np()
    if xp is not None and isinstance(mask_src, xp.ndarray):
        arr = xp.asarray(mask_src)
        if arr.ndim != 2:
            raise ValueError(f"observation {idx} mask array must be 2D (H, W), got shape {arr.shape}")
        if expected_size is not None:
            exp_w, exp_h = expected_size
            if arr.shape != (exp_h, exp_w):
                raise ValueError(
                    f"observation {idx} mask shape {arr.shape} does not match frame (H={exp_h}, W={exp_w})"
                )
        if arr.dtype == xp.bool_:
            u8 = xp.where(arr, xp.uint8(255), xp.uint8(0))
        elif arr.dtype == xp.uint8:
            u8 = xp.ascontiguousarray(arr)
        elif xp.issubdtype(arr.dtype, xp.number) and not xp.issubdtype(arr.dtype, xp.complexfloating):
            u8 = xp.where(arr > 0, xp.uint8(255), xp.uint8(0))
        else:
            raise ValueError(f"observation {idx} mask array dtype {arr.dtype} must be bool or real numeric")
        mname = f"mask_{idx}.bin"
        (tmp / mname).write_bytes(xp.ascontiguousarray(u8).tobytes())
        entry["mask_path"] = mname
        return
    if isinstance(mask_src, (list, tuple)) and mask_src and isinstance(mask_src[0], (list, tuple)):
        mh = len(mask_src)
        mw = len(mask_src[0])
        if mw == 0:
            raise ValueError(f"observation {idx} 2D mask rows cannot be empty")
        if expected_size is not None:
            exp_w, exp_h = expected_size
            if (mh, mw) != (exp_h, exp_w):
                raise ValueError(
                    f"observation {idx} mask shape ({mh}, {mw}) does not match frame (H={exp_h}, W={exp_w})"
                )
        flat = bytearray()
        for r_idx, row in enumerate(mask_src):
            if not isinstance(row, (list, tuple)):
                raise ValueError(
                    f"observation {idx} mask row {r_idx} must be list or tuple, got {type(row).__name__}"
                )
            if len(row) != mw:
                raise ValueError(
                    f"observation {idx} mask row {r_idx} length {len(row)} != row 0 length {mw}"
                )
            for v in row:
                flat.append(_mask_elem_to_u8(v, f"observation {idx} mask"))
        mname = f"mask_{idx}.bin"
        (tmp / mname).write_bytes(bytes(flat))
        entry["mask_path"] = mname
        return
    raise ValueError(f"observation {idx} unsupported mask type {type(mask_src).__name__}")


def _coerce_mesh_geometry(
    positions: Sequence[Sequence[float]],
    triangles: Sequence[Sequence[int]],
    normals: Sequence[Sequence[float]] | None,
) -> tuple[list[list[float]], list[list[int]], list[list[float]] | None]:
    pos_list: list[list[float]] = []
    for vi, p in enumerate(positions):
        row = _coerce_row(p, 3, f"positions[{vi}]")
        pos_list.append([
            _json_scalar(row[0], f"positions[{vi}].x"),
            _json_scalar(row[1], f"positions[{vi}].y"),
            _json_scalar(row[2], f"positions[{vi}].z"),
        ])
    tri_list: list[list[int]] = []
    for ti, t in enumerate(triangles):
        row = _coerce_row(t, 3, f"triangles[{ti}]")
        tri_list.append([
            _strict_int(row[0], f"triangles[{ti}][0]"),
            _strict_int(row[1], f"triangles[{ti}][1]"),
            _strict_int(row[2], f"triangles[{ti}][2]"),
        ])
    n_verts = len(pos_list)
    if n_verts == 0 or not tri_list:
        raise ValueError("mesh must contain at least one vertex and one triangle")
    for ti, (a, b, c) in enumerate(tri_list):
        if a < 0 or b < 0 or c < 0 or a >= n_verts or b >= n_verts or c >= n_verts:
            raise ValueError(f"triangle {ti} index ({a}, {b}, {c}) out of range 0..{n_verts}")

    norm_list: list[list[float]] | None = None
    if normals is not None:
        norm_list = []
        for vi, n in enumerate(normals):
            row = _coerce_row(n, 3, f"normals[{vi}]")
            norm_list.append([
                _json_scalar(row[0], f"normals[{vi}].x"),
                _json_scalar(row[1], f"normals[{vi}].y"),
                _json_scalar(row[2], f"normals[{vi}].z"),
            ])
        if len(norm_list) != n_verts:
            raise ValueError(f"normal count {len(norm_list)} does not match vertex count {n_verts}")
    return pos_list, tri_list, norm_list


def _serialize_observations(tmp: Path, observations: Sequence[dict], n_verts: int) -> list[dict]:
    allowed_obs_keys = {
        "rgb_bytes",
        "image",
        "width",
        "height",
        "camera",
        "object_pose",
        "deformed_positions",
        "mask",
    }
    obs_specs: list[dict] = []
    for idx, obs in enumerate(observations):
        if not isinstance(obs, dict):
            raise ValueError(f"observation {idx} must be a dict, got {type(obs).__name__}")
        extra_keys = set(obs) - allowed_obs_keys
        if extra_keys:
            raise ValueError(f"observation {idx} has unexpected keys: {sorted(extra_keys, key=repr)}")
        has_raw = obs.get("rgb_bytes") is not None
        has_img = obs.get("image") is not None
        if has_raw and has_img:
            raise ValueError(f"observation {idx}: give either 'image' or 'rgb_bytes', not both")
        entry: dict = {}
        expected_size: tuple[int, int] | None = None
        if has_raw:
            if obs.get("width") is None or obs.get("height") is None:
                raise ValueError(f"observation {idx} with 'rgb_bytes' requires 'width' and 'height'")
            ow = _strict_int(obs["width"], f"observation {idx} width")
            oh = _strict_int(obs["height"], f"observation {idx} height")
            if ow < 1 or oh < 1:
                raise ValueError(f"observation {idx} width/height must be positive, got {ow}×{oh}")
            raw = _coerce_raw_bytes(obs["rgb_bytes"], f"observation {idx} rgb_bytes")
            want_rgb = ow * oh * 3
            if len(raw) != want_rgb:
                raise ValueError(
                    f"observation {idx} rgb_bytes length {len(raw)} != expected {want_rgb} ({ow}×{oh}×3)"
                )
            name = f"obs_{idx}.rgb"
            (tmp / name).write_bytes(raw)
            entry["rgb_path"] = name
            entry["width"] = ow
            entry["height"] = oh
            expected_size = (ow, oh)
        elif has_img:
            png_bytes = tex_image(obs["image"])
            name = f"obs_{idx}.png"
            (tmp / name).write_bytes(png_bytes)
            entry["png_path"] = name
            expected_size = _png_dimensions(png_bytes)
            if obs.get("width") is not None:
                ow = _strict_int(obs["width"], f"observation {idx} width")
                if ow < 1:
                    raise ValueError(f"observation {idx} width must be positive, got {ow}")
                entry["width"] = ow
            if obs.get("height") is not None:
                oh = _strict_int(obs["height"], f"observation {idx} height")
                if oh < 1:
                    raise ValueError(f"observation {idx} height must be positive, got {oh}")
                entry["height"] = oh
        else:
            raise ValueError(f"observation {idx} requires 'image' or 'rgb_bytes'")

        if obs.get("camera") is not None:
            entry["camera"] = _coerce_camera_dict(obs["camera"], idx)
        if obs.get("object_pose") is not None:
            entry["object_pose"] = _coerce_pose_dict(obs["object_pose"], idx)
        if obs.get("deformed_positions") is not None:
            dp_list = []
            for vi, p in enumerate(obs["deformed_positions"]):
                row = _coerce_row(p, 3, f"observation {idx} deformed_positions[{vi}]")
                dp_list.append([
                    _json_scalar(row[0], f"observation {idx} deformed.x"),
                    _json_scalar(row[1], f"observation {idx} deformed.y"),
                    _json_scalar(row[2], f"observation {idx} deformed.z"),
                ])
            if len(dp_list) != n_verts:
                raise ValueError(
                    f"observation {idx} deformed_positions count {len(dp_list)} != vertex count {n_verts}"
                )
            entry["deformed_positions"] = dp_list
        if obs.get("mask") is not None:
            _write_mask_entry(tmp, idx, obs["mask"], entry, expected_size=expected_size)
        obs_specs.append(entry)
    return obs_specs


def _run_scene_json(
    spec_path: Path,
    op_name: str,
    *,
    gauge_bin: str | Path | None = None,
) -> dict:
    from .contract import GaugeError

    # Prefer the warm persistent worker so GPU sessions, caches, and unified backends stay resident.
    if gauge_bin is None:
        try:
            from ._worker import WorkerUnavailable, call_worker, worker_disabled

            if not worker_disabled():
                spec_obj = json.loads(spec_path.read_text(encoding="utf-8"))
                if isinstance(spec_obj, dict):
                    base_dir = spec_path.parent.resolve()
                    res = call_worker(
                        base_dir,
                        "scene",
                        {"baseDir": str(base_dir), "request": spec_obj},
                        match_dir=False,
                    )
                    if isinstance(res, dict):
                        return res
        except (ImportError, WorkerUnavailable, OSError, ValueError):
            pass

    bin_path = Path(gauge_bin) if gauge_bin is not None else _find_gauge_bin()
    ran = _gauge_ran(bin_path, ["scene", str(spec_path)])
    lines = [line for line in ran.stdout.splitlines() if line.strip()]
    if not lines:
        raise GaugeError(f"`gauge scene` returned empty output for op={op_name}")
    try:
        report = json.loads(lines[-1])
    except ValueError as err:
        raise GaugeError(f"`gauge scene` returned unreadable JSON: {err}") from err
    if not isinstance(report, dict):
        raise GaugeError(f"`gauge scene` returned non-object JSON: {type(report).__name__}")
    return report


def _coerce_shadow_albedo_cfg(value: dict | bool | None) -> dict | None:
    if value is None or value is False:
        return None
    if value is True:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"shadow_albedo must be None, bool, or a config dict, got {type(value).__name__}")
    allowed = {
        "key_to_light_dir",
        "key_rgb",
        "ambient_rgb",
        "light_angular_radius_deg",
        "shadow_rays",
        "shadow_bias",
        "min_irradiance",
        "albedo_clamp",
        "refine_light_from_visibility",
        "normalize_exposure",
        "double_sided",
        "interreflections",
    }
    extra = set(value) - allowed
    if extra:
        raise ValueError(f"shadow_albedo has unexpected keys: {sorted(extra, key=repr)}")
    out: dict = {}
    if value.get("key_to_light_dir") is not None:
        row = _coerce_row(value["key_to_light_dir"], 3, "shadow_albedo.key_to_light_dir")
        vec = [_json_scalar(row[i], f"shadow_albedo.key_to_light_dir[{i}]") for i in range(3)]
        if max(abs(vec[0]), abs(vec[1]), abs(vec[2])) == 0.0:
            raise ValueError("shadow_albedo.key_to_light_dir must be nonzero")
        out["key_to_light_dir"] = vec
    for key in ("key_rgb", "ambient_rgb"):
        if value.get(key) is not None:
            row = _coerce_row(value[key], 3, f"shadow_albedo.{key}")
            rgb = [_json_scalar(row[i], f"shadow_albedo.{key}[{i}]") for i in range(3)]
            if any(c < 0.0 for c in rgb):
                raise ValueError(f"shadow_albedo.{key} entries must be non-negative, got {rgb}")
            out[key] = rgb
    if "light_angular_radius_deg" in value:
        ang = _json_scalar(value["light_angular_radius_deg"], "shadow_albedo.light_angular_radius_deg")
        if not (0.0 <= ang <= 89.0):
            raise ValueError(f"shadow_albedo.light_angular_radius_deg must be within [0, 89], got {ang}")
        out["light_angular_radius_deg"] = ang
    if "shadow_rays" in value:
        rays = _strict_int(value["shadow_rays"], "shadow_albedo.shadow_rays")
        if not (1 <= rays <= 256):
            raise ValueError(f"shadow_albedo.shadow_rays must be within 1..=256, got {rays}")
        out["shadow_rays"] = rays
    if "shadow_bias" in value:
        bias = _json_scalar(value["shadow_bias"], "shadow_albedo.shadow_bias")
        if bias < 0.0:
            raise ValueError(f"shadow_albedo.shadow_bias must be non-negative, got {bias}")
        out["shadow_bias"] = bias
    for key in ("min_irradiance", "albedo_clamp"):
        if key in value:
            v = _json_scalar(value[key], f"shadow_albedo.{key}")
            if v <= 0.0:
                raise ValueError(f"shadow_albedo.{key} must be positive, got {v}")
            out[key] = v
    for key in ("refine_light_from_visibility", "double_sided", "interreflections"):
        if key in value:
            out[key] = _strict_bool(value[key], f"shadow_albedo.{key}")
    if "normalize_exposure" in value and value["normalize_exposure"] is not None:
        out["normalize_exposure"] = _strict_bool(value["normalize_exposure"], "shadow_albedo.normalize_exposure")
    return out


def _coerce_displacement_cfg(value: dict | bool | None, n_obs: int) -> dict | None:
    if value is None or value is False:
        return None
    if value is True:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"displacement must be None, bool, or a config dict, got {type(value).__name__}")
    allowed = {
        "double_sided",
        "depth_tol_rel",
        "depth_tol_abs",
        "min_view_cos",
        "regularization",
        "normal_regularization",
        "max_displacement_world",
        "ghosting_threshold_world",
        "ghosting_scale_world",
        "exposure_mode",
        "exposure_anchor",
        "reference",
        "window_radius",
    }
    extra = set(value) - allowed
    if extra:
        raise ValueError(f"displacement has unexpected keys: {sorted(extra, key=repr)}")
    out: dict = {}
    if "double_sided" in value:
        out["double_sided"] = _strict_bool(value["double_sided"], "displacement.double_sided")
    for key, lo, hi in (
        ("depth_tol_rel", 0.0, 1.0),
        ("depth_tol_abs", 0.0, 10.0),
        ("min_view_cos", 0.0, 1.0),
    ):
        if key in value:
            v = _json_scalar(value[key], f"displacement.{key}")
            if not (lo <= v <= hi):
                raise ValueError(f"displacement.{key} must be within [{lo}, {hi}], got {v}")
            out[key] = v
    for key in ("regularization", "normal_regularization", "max_displacement_world", "ghosting_scale_world"):
        if key in value:
            v = _json_scalar(value[key], f"displacement.{key}")
            if v <= 0.0:
                raise ValueError(f"displacement.{key} must be positive, got {v}")
            out[key] = v
    if "ghosting_threshold_world" in value:
        v = _json_scalar(value["ghosting_threshold_world"], "displacement.ghosting_threshold_world")
        if v < 0.0:
            raise ValueError(f"displacement.ghosting_threshold_world must be non-negative, got {v}")
        out["ghosting_threshold_world"] = v
    if "exposure_mode" in value:
        em = value["exposure_mode"]
        if em not in ("off", "scalar", "per_channel"):
            raise ValueError(
                f"displacement.exposure_mode must be 'off', 'scalar', or 'per_channel', got {em!r}"
            )
        out["exposure_mode"] = em
    if "exposure_anchor" in value:
        ea = _strict_int(value["exposure_anchor"], "displacement.exposure_anchor")
        if ea < 0:
            raise ValueError(f"displacement.exposure_anchor must be non-negative, got {ea}")
        out["exposure_anchor"] = ea
    if "window_radius" in value:
        wr = _strict_int(value["window_radius"], "displacement.window_radius")
        if not (0 <= wr <= 4):
            raise ValueError(f"displacement.window_radius must be within 0..=4, got {wr}")
        out["window_radius"] = wr
    if "reference" in value:
        ref = value["reference"]
        if ref == "consensus":
            out["reference"] = "consensus"
        elif isinstance(ref, dict) and set(ref) == {"anchor"}:
            a_idx = _strict_int(ref["anchor"], "displacement.reference.anchor")
            if a_idx < 0 or a_idx >= n_obs:
                raise ValueError(
                    f"displacement.reference.anchor ({a_idx}) out of bounds for {n_obs} observations"
                )
            out["reference"] = {"anchor": a_idx}
        else:
            raise ValueError(
                f"displacement.reference must be 'consensus' or {{'anchor': int}}, got {ref!r}"
            )
    return out


def _validate_common_projection_scalars(
    depth_tol_rel: float,
    depth_tol_abs: float,
    min_view_cos: float,
    sensor_sigma: float,
) -> tuple[float, float, float, float]:
    dtr = _json_scalar(depth_tol_rel, "depth_tol_rel")
    if not (0.0 <= dtr <= 1.0):
        raise ValueError(f"depth_tol_rel must be within [0, 1], got {dtr}")
    dta = _json_scalar(depth_tol_abs, "depth_tol_abs")
    if not (0.0 <= dta <= 10.0):
        raise ValueError(f"depth_tol_abs must be within [0, 10], got {dta}")
    mvc = _json_scalar(min_view_cos, "min_view_cos")
    if not (0.0 <= mvc <= 1.0):
        raise ValueError(f"min_view_cos must be within [0, 1], got {mvc}")
    sig = _json_scalar(sensor_sigma, "sensor_sigma")
    if sig < 0.0:
        raise ValueError(f"sensor_sigma must be non-negative, got {sig}")
    return dtr, dta, mvc, sig


def project_mesh_textures(
    positions: Sequence[Sequence[float]],
    uvs: Sequence[Sequence[float]],
    triangles: Sequence[Sequence[int]],
    observations: Sequence[dict],
    width: int = 512,
    height: int = 512,
    *,
    normals: Sequence[Sequence[float]] | None = None,
    double_sided: bool = True,
    depth_tol_rel: float = 0.02,
    depth_tol_abs: float = 0.006,
    min_view_cos: float = 0.05,
    fill_holes: str = "none",
    pde_iters: int = 48,
    fit_specular: bool = True,
    exposure_mode: str = "off",
    exposure_anchor: int = 0,
    sensor_sigma: float = 0.02,
    residual_scale: float = 0.25,
    estimate_lighting: bool = False,
    include_raw_fields: bool = False,
    shadow_albedo: dict | bool | None = None,
    displacement: dict | bool | None = None,
) -> ProjectedTextures:
    """Project calibrated reference frames onto an authored mesh's UV atlas via ``gauge scene``.

    Each entry in ``observations`` is a dict with:
    - ``image``: PNG bytes, file path, PIL Image, or ``(H, W, 3)`` uint8 array (converted via
      :func:`tex_image`), **or** raw ``rgb_bytes`` (``bytes``/``bytearray``/``memoryview``) paired
      with ``width`` and ``height``.
    - ``camera`` (optional): dict or ``CameraKey`` with ``x, y, z, pan, tilt, roll, fov``.
    - ``object_pose`` (optional): dict ``{"r": 3×3, "t": 3}`` or ``SE3``.
    - ``mask`` (optional): PNG bytes/path, PIL Image, 2D NumPy array, 2D list, or raw ``W*H`` bytes.
    - ``deformed_positions`` (optional): per-frame ``N × 3`` canonical deformed vertex positions.

    Pass ``shadow_albedo=True`` (or a ``ShadowAlbedoConfig`` dict) for 32-ray golden-angle disk
    BVH visibility ratio-image shadow/albedo separation (``{"interreflections": True}`` also counts
    the light surfaces send one another and searches for the key light; the report's ``absolute``
    says whether that gave the lights and albedo in absolute terms), and ``displacement=True`` (or a
    ``DisplacementConfig`` dict) for tangential residual micro-displacement / ghosting diagnostics.
    """
    w = _strict_int(width, "width")
    h = _strict_int(height, "height")
    if w < 1 or h < 1 or w > 4096 or h > 4096:
        raise ValueError(f"atlas size {w}×{h} must be within 1..=4096")
    if fill_holes not in ("none", "isotropic", "anisotropic"):
        raise ValueError(f"fill_holes must be 'none', 'isotropic', or 'anisotropic', got {fill_holes!r}")
    if exposure_mode not in ("off", "scalar", "per_channel"):
        raise ValueError(f"exposure_mode must be 'off', 'scalar', or 'per_channel', got {exposure_mode!r}")
    pde_iters_i = _strict_int(pde_iters, "pde_iters")
    if pde_iters_i < 0:
        raise ValueError(f"pde_iters must be non-negative, got {pde_iters_i}")
    exposure_anchor_i = _strict_int(exposure_anchor, "exposure_anchor")
    if exposure_anchor_i < 0:
        raise ValueError(f"exposure_anchor must be non-negative, got {exposure_anchor_i}")
    res_scale = _json_scalar(residual_scale, "residual_scale")
    if res_scale <= 0.0:
        raise ValueError(f"residual_scale must be positive, got {residual_scale}")
    dtr, dta, mvc, sig = _validate_common_projection_scalars(
        depth_tol_rel, depth_tol_abs, min_view_cos, sensor_sigma
    )
    if not observations:
        raise ValueError("observations must contain at least one calibrated frame")

    sa_cfg = _coerce_shadow_albedo_cfg(shadow_albedo)
    disp_cfg = _coerce_displacement_cfg(displacement, len(observations))

    pos_list, tri_list, norm_list = _coerce_mesh_geometry(positions, triangles, normals)
    n_verts = len(pos_list)
    uv_list = []
    for vi, u in enumerate(uvs):
        row = _coerce_row(u, 2, f"uvs[{vi}]")
        uv_list.append([
            _json_scalar(row[0], f"uvs[{vi}].u"),
            _json_scalar(row[1], f"uvs[{vi}].v"),
        ])
    if len(uv_list) != n_verts:
        raise ValueError(f"uv count {len(uv_list)} does not match vertex count {n_verts}")

    with tempfile.TemporaryDirectory(prefix="gauge_proj_") as tmp_s:
        tmp = Path(tmp_s)
        obs_specs = _serialize_observations(tmp, observations, n_verts)

        spec: dict = {
            "op": "project",
            "positions": pos_list,
            "uvs": uv_list,
            "triangles": tri_list,
            "observations": obs_specs,
            "width": w,
            "height": h,
            "config": {
                "double_sided": bool(double_sided),
                "depth_tol_rel": dtr,
                "depth_tol_abs": dta,
                "min_view_cos": mvc,
                "fill_holes": fill_holes,
                "pde_iters": pde_iters_i,
                "fit_specular": bool(fit_specular),
                "exposure_mode": exposure_mode,
                "exposure_anchor": exposure_anchor_i,
                "sensor_sigma": sig,
            },
            "out": "albedo.png",
            "trust_out": "trust.png",
            "residual_out": "residual.png",
            "residual_scale": res_scale,
            "specular_out": "specular.png",
            "estimate_lighting": bool(estimate_lighting),
        }
        if norm_list is not None:
            spec["normals"] = norm_list
        if fill_holes != "none":
            spec["filled_out"] = "filled.png"
        if include_raw_fields:
            spec["precision_out"] = "precision.f32"
            spec["anisotropy_out"] = "anisotropy.f32"
        if sa_cfg is not None:
            sa_entry: dict = {
                "config": sa_cfg,
                "albedo_out": "separated_albedo.png",
                "visibility_out": "visibility.png",
            }
            if include_raw_fields:
                sa_entry["irradiance_out"] = "irradiance.f32"
            spec["shadow_albedo"] = sa_entry
        if disp_cfg is not None:
            disp_entry: dict = {
                "config": disp_cfg,
                "ghosting_out": "ghosting.png",
            }
            if include_raw_fields:
                disp_entry["displacement_uv_out"] = "disp_uv.f32"
                disp_entry["displacement_world_out"] = "disp_world.f32"
                disp_entry["slip_out"] = "slip.f32"
                disp_entry["normal_offset_out"] = "normal_offset.f32"
                disp_entry["condition_out"] = "condition.f32"
            spec["displacement"] = disp_entry

        spec_path = tmp / "project.json"
        spec_path.write_text(json.dumps(spec, allow_nan=False), encoding="utf-8")
        report = _run_scene_json(spec_path, "project")

        def _maybe(name: str) -> bytes | None:
            p = tmp / name
            return p.read_bytes() if p.is_file() else None

        # Strip ephemeral temporary-directory paths so metadata stays deterministic and safe to
        # embed straight into glTF `materials[].extras.specularImage`.
        clean_report = {
            k: copy.deepcopy(v)
            for k, v in report.items()
            if k not in ("out", "filled_out", "trust_out", "residual_out", "precision_out", "anisotropy_out")
        }
        spec_meta = report.get("specular")
        clean_spec = None
        if isinstance(spec_meta, dict):
            clean_spec = {k: copy.deepcopy(v) for k, v in spec_meta.items() if k != "out"}
            clean_report["specular"] = copy.deepcopy(clean_spec)
        sa_meta = report.get("shadow_albedo")
        clean_sa = None
        if isinstance(sa_meta, dict):
            clean_sa = {
                k: copy.deepcopy(v)
                for k, v in sa_meta.items()
                if k not in ("albedo_out", "visibility_out", "irradiance_out")
            }
            clean_report["shadow_albedo"] = copy.deepcopy(clean_sa)
        disp_meta = report.get("displacement")
        clean_disp = None
        if isinstance(disp_meta, dict):
            clean_disp = {
                k: copy.deepcopy(v)
                for k, v in disp_meta.items()
                if k
                not in (
                    "ghosting_out",
                    "displacement_uv_out",
                    "displacement_world_out",
                    "slip_out",
                    "normal_offset_out",
                    "condition_out",
                )
            }
            clean_report["displacement"] = copy.deepcopy(clean_disp)

        return ProjectedTextures(
            rgb_png=(tmp / "albedo.png").read_bytes(),
            trust_png=(tmp / "trust.png").read_bytes(),
            residual_png=(tmp / "residual.png").read_bytes(),
            filled_png=_maybe("filled.png"),
            specular_png=_maybe("specular.png"),
            specular=clean_spec,
            sh_probe=copy.deepcopy(report.get("sh_probe")),
            precision_f32=_maybe("precision.f32"),
            anisotropy_f32=_maybe("anisotropy.f32"),
            albedo_png=_maybe("separated_albedo.png"),
            visibility_png=_maybe("visibility.png"),
            irradiance_f32=_maybe("irradiance.f32"),
            shadow_albedo=clean_sa,
            ghosting_png=_maybe("ghosting.png"),
            displacement_uv_f32=_maybe("disp_uv.f32"),
            displacement_world_f32=_maybe("disp_world.f32"),
            slip_f32=_maybe("slip.f32"),
            normal_offset_f32=_maybe("normal_offset.f32"),
            condition_f32=_maybe("condition.f32"),
            displacement=clean_disp,
            width=int(report["width"]),
            height=int(report["height"]),
            observed_ratio=float(report["observed_ratio"]),
            mean_precision=float(report["mean_precision"]),
            mean_residual=float(report["mean_residual"]),
            max_residual=float(report["max_residual"]),
            sheaf=copy.deepcopy(report["sheaf"]),
            report=clean_report,
        )


def render_vdtm_view(
    positions: Sequence[Sequence[float]],
    triangles: Sequence[Sequence[int]],
    observations: Sequence[dict],
    novel_camera: object | None = None,
    width: int = 512,
    height: int = 512,
    *,
    normals: Sequence[Sequence[float]] | None = None,
    double_sided: bool = True,
    depth_tol_rel: float = 0.02,
    depth_tol_abs: float = 0.006,
    min_view_cos: float = 0.05,
    k_nearest: int = 4,
    angular_weight: float = 1.0,
    resolution_weight: float = 0.35,
    epipole_blend_eps: float = 1e-3,
    exposure_mode: str = "off",
    exposure_anchor: int = 0,
    sensor_sigma: float = 0.02,
    residual_scale: float = 0.25,
    novel_pose: object | None = None,
    novel_deformed_positions: Sequence[Sequence[float]] | None = None,
    include_raw_fields: bool = False,
) -> VdtmRender:
    """Render a novel calibrated camera view directly from calibrated multi-frame observations
    without UV unwrapping or baking (VDTM / Unstructured Lumigraph Rendering with EWA pullback).
    """
    w = _strict_int(width, "width")
    h = _strict_int(height, "height")
    if w < 1 or h < 1 or w > 4096 or h > 4096:
        raise ValueError(f"render size {w}×{h} must be within 1..=4096")
    k_i = _strict_int(k_nearest, "k_nearest")
    if k_i < 1 or k_i > 32:
        raise ValueError(f"k_nearest must be within 1..=32, got {k_i}")
    if exposure_mode not in ("off", "scalar", "per_channel"):
        raise ValueError(f"exposure_mode must be 'off', 'scalar', or 'per_channel', got {exposure_mode!r}")
    exposure_anchor_i = _strict_int(exposure_anchor, "exposure_anchor")
    if exposure_anchor_i < 0:
        raise ValueError(f"exposure_anchor must be non-negative, got {exposure_anchor_i}")
    res_scale = _json_scalar(residual_scale, "residual_scale")
    if res_scale <= 0.0:
        raise ValueError(f"residual_scale must be positive, got {residual_scale}")
    dtr, dta, mvc, sig = _validate_common_projection_scalars(
        depth_tol_rel, depth_tol_abs, min_view_cos, sensor_sigma
    )
    ang_w = _json_scalar(angular_weight, "angular_weight")
    if not (0.0 <= ang_w <= 1e6):
        raise ValueError(f"angular_weight must be within [0, 1e6], got {ang_w}")
    res_w = _json_scalar(resolution_weight, "resolution_weight")
    if not (0.0 <= res_w <= 1e6):
        raise ValueError(f"resolution_weight must be within [0, 1e6], got {res_w}")
    epi_eps = _json_scalar(epipole_blend_eps, "epipole_blend_eps")
    if not (0.0 < epi_eps <= 1e6):
        raise ValueError(f"epipole_blend_eps must be within (0, 1e6], got {epi_eps}")
    if not observations:
        raise ValueError("observations must contain at least one calibrated frame")
    novel_cam_dict = (
        _coerce_camera_dict(novel_camera, 0, label="novel_camera")
        if novel_camera is not None
        else None
    )

    pos_list, tri_list, norm_list = _coerce_mesh_geometry(positions, triangles, normals)
    n_verts = len(pos_list)
    cfg: dict = {
        "double_sided": bool(double_sided),
        "depth_tol_rel": dtr,
        "depth_tol_abs": dta,
        "min_view_cos": mvc,
        "k_nearest": k_i,
        "angular_weight": ang_w,
        "resolution_weight": res_w,
        "epipole_blend_eps": epi_eps,
        "exposure_mode": exposure_mode,
        "exposure_anchor": exposure_anchor_i,
        "sensor_sigma": sig,
    }
    if novel_pose is not None:
        cfg["novel_pose"] = _coerce_pose_dict(novel_pose, 0, label="novel_pose")
    if novel_deformed_positions is not None:
        dp_list = []
        for vi, p in enumerate(novel_deformed_positions):
            row = _coerce_row(p, 3, f"novel_deformed_positions[{vi}]")
            dp_list.append([
                _json_scalar(row[0], f"novel_deformed_positions[{vi}].x"),
                _json_scalar(row[1], f"novel_deformed_positions[{vi}].y"),
                _json_scalar(row[2], f"novel_deformed_positions[{vi}].z"),
            ])
        if len(dp_list) != n_verts:
            raise ValueError(
                f"novel_deformed_positions count {len(dp_list)} != vertex count {n_verts}"
            )
        cfg["novel_deformed_positions"] = dp_list

    with tempfile.TemporaryDirectory(prefix="gauge_vdtm_") as tmp_s:
        tmp = Path(tmp_s)
        obs_specs = _serialize_observations(tmp, observations, n_verts)
        spec: dict = {
            "op": "vdtm",
            "positions": pos_list,
            "triangles": tri_list,
            "observations": obs_specs,
            "width": w,
            "height": h,
            "config": cfg,
            "out": "render.png",
            "alpha_out": "alpha.png",
            "trust_out": "trust.png",
            "residual_out": "residual.png",
            "residual_scale": res_scale,
        }
        if novel_cam_dict is not None:
            spec["novel_camera"] = novel_cam_dict
        if norm_list is not None:
            spec["normals"] = norm_list
        if include_raw_fields:
            spec["depth_out"] = "depth.f32"
            spec["precision_out"] = "precision.f32"

        spec_path = tmp / "vdtm.json"
        spec_path.write_text(json.dumps(spec, allow_nan=False), encoding="utf-8")
        report = _run_scene_json(spec_path, "vdtm")

        clean_report = {
            k: copy.deepcopy(v)
            for k, v in report.items()
            if k not in ("out", "alpha_out", "trust_out", "residual_out", "depth_out", "precision_out")
        }
        depth_p = tmp / "depth.f32"
        prec_p = tmp / "precision.f32"
        return VdtmRender(
            rgb_png=(tmp / "render.png").read_bytes(),
            alpha_png=(tmp / "alpha.png").read_bytes(),
            trust_png=(tmp / "trust.png").read_bytes(),
            residual_png=(tmp / "residual.png").read_bytes(),
            depth_f32=depth_p.read_bytes() if depth_p.is_file() else None,
            precision_f32=prec_p.read_bytes() if prec_p.is_file() else None,
            width=int(report["width"]),
            height=int(report["height"]),
            mesh_pixels=int(report["mesh_pixels"]),
            observed_pixels=int(report["observed_pixels"]),
            observed_ratio=float(report["observed_ratio"]),
            mean_precision=float(report["mean_precision"]),
            mean_residual=float(report["mean_residual"]),
            max_residual=float(report["max_residual"]),
            sheaf=copy.deepcopy(report["sheaf"]),
            report=clean_report,
        )
