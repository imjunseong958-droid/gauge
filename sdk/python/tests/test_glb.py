"""`gpy.glb`: the `.glb` writer and reader, checked through their public interface.

Runs on a stdlib-only interpreter as well as one with NumPy:
`python -m unittest discover -s python/tests -t python`.
"""

from __future__ import annotations

import copy
import json
import random
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

import gpy.glb as kg
from gpy import GlbDocument, GaugeError, Material, Scene3D, read_glb


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _png(seed: int, width: int = 3, height: int = 2) -> bytes:
    """A real RGB PNG written with the standard library, different for every seed."""
    rnd = random.Random(seed)
    rows = b"".join(b"\x00" + bytes(rnd.randrange(256) for _ in range(width * 3)) for _ in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    head = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def _extras(rnd: random.Random, depth: int = 0):
    """Random plain JSON, with keys in random order and of any script."""
    roll = rnd.random()
    if depth >= 3 or roll < 0.45:
        return rnd.choice(
            [None, True, False, rnd.randint(-(2**40), 2**40), rnd.uniform(-1e6, 1e6), 0.1, -0.0, "", "héllo ✓", "a\"b\\c"]
        )
    if roll < 0.7:
        return [_extras(rnd, depth + 1) for _ in range(rnd.randint(0, 4))]
    keys = rnd.sample(["gauge", "z", "a", "ключ", "k k", "10", "2", "Ä"], rnd.randint(0, 5))
    return {key: _extras(rnd, depth + 1) for key in keys}


def _rows(data) -> list:
    """Accessor data as plain Python, whichever of NumPy or lists the reader returned."""
    data = data.tolist() if hasattr(data, "tolist") else data
    return [list(row) if isinstance(row, (list, tuple)) else row for row in data]


def _random_scene(seed: int) -> tuple[Scene3D, dict]:
    """A scene using every part of the writer, and what a reader must find in its file."""
    rnd = random.Random(seed)
    asset_extras = {"gauge": _extras(rnd), "other": _extras(rnd)} if rnd.random() < 0.8 else None
    scene = Scene3D(f"scene {seed}", asset_extras=asset_extras)
    want: dict = {"asset_extras": asset_extras, "meshes": [], "node_extras": {}, "material_extras": {}, "textures": {}}

    def material() -> Material:
        extras = None
        if rnd.random() < 0.5:
            png = _png(rnd.randrange(4))
            extras = {"specularImage": {"index": scene.add_texture(png), "gain": rnd.random()}, "x": _extras(rnd)}
            want["textures"][extras["specularImage"]["index"]] = png
        texture = _png(10 + rnd.randrange(3)) if rnd.random() < 0.5 else None
        return Material(
            color=(rnd.random(), rnd.random(), rnd.random()),
            roughness=rnd.uniform(0.1, 1.0),
            metallic=rnd.random(),
            texture=texture,
            unlit=rnd.random() < 0.3,
            extras=extras,
        )

    def geometry() -> tuple[list, list, list]:
        n = rnd.randint(3, 40)
        positions = [(rnd.uniform(-2, 2), rnd.uniform(-2, 2), rnd.uniform(-2, 2)) for _ in range(n)]
        indices = [rnd.randrange(n) for _ in range(3 * rnd.randint(1, 30))]
        uvs = [(rnd.random(), rnd.random()) for _ in range(n)]
        return positions, indices, uvs

    for i in range(rnd.randint(0, 3)):
        positions, indices, uvs = geometry()
        mat = material()
        extras = {"gauge": _extras(rnd)} if rnd.random() < 0.6 else None
        node = scene.mesh(
            positions,
            indices,
            uvs=uvs if rnd.random() < 0.7 else None,
            mat=mat,
            pos=(rnd.uniform(-1, 1), 0.0, rnd.uniform(-1, 1)),
            rot=(rnd.uniform(-90, 90), rnd.uniform(-90, 90), 0.0),
            name=f"mesh_{i}",
            extras=extras,
            indices_u32=rnd.random() < 0.5,
        )
        want["meshes"].append((node, positions, indices))
        want["node_extras"][node] = extras
        want["material_extras"][scene._nodes[node]["mesh"]] = mat.extras
    if rnd.random() < 0.6:
        positions, indices, uvs = geometry()
        joints_n = rnd.randint(1, 4)
        weights = []
        for _ in positions:
            raw = [rnd.random() + 0.01 for _ in range(4)]
            weights.append(tuple(v / sum(raw) for v in raw))
        joint_extras = [{"gauge": {"handle": {"index": k, "anchor_world": [rnd.random()] * 3}}} for k in range(joints_n)]
        mat = material()
        node, joint_nodes = scene.skinned_mesh(
            positions,
            indices,
            joints=[tuple(rnd.randrange(joints_n) for _ in range(4)) for _ in positions],
            weights=weights,
            joint_anchors=[(rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-1, 1)) for _ in range(joints_n)],
            uvs=uvs,
            mat=mat,
            name="skinned",
            joint_extras=joint_extras,
            extras={"gauge": _extras(rnd)},
        )
        want["meshes"].append((node, positions, indices))
        want["material_extras"][scene._nodes[node]["mesh"]] = mat.extras
        for joint_node, extras in zip(joint_nodes, joint_extras):
            want["node_extras"][joint_node] = extras
        if rnd.random() < 0.7:
            times = sorted(rnd.uniform(0, 2) for _ in range(rnd.randint(1, 4)))
            scene.animate_node(
                joint_nodes[0],
                times,
                translations=[(rnd.random(), rnd.random(), rnd.random()) for _ in times],
                rotations_deg=[(rnd.uniform(-40, 40), 0.0, rnd.uniform(-40, 40)) for _ in times],
                name="cage",
            )
    return scene, want


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


class GlbRoundTrip(unittest.TestCase):
    def test_a_written_file_reads_back_whole_and_rewrites_byte_for_byte(self):
        """write -> read -> re-write is the identity on bytes, and the reader returns what was written."""
        for seed in range(60):
            with self.subTest(seed=seed):
                scene, want = _random_scene(seed)
                data = scene.to_glb_bytes()
                doc = read_glb(data)
                self.assertIsInstance(doc, GlbDocument)
                self.assertEqual(doc.to_glb_bytes(), data)
                self.assertEqual(read_glb(doc.to_glb_bytes()).to_glb_bytes(), data)
                self.assertEqual(len(data) % 4, 0)
                self.assertEqual(struct.unpack_from("<I", data, 8)[0], len(data))

                self.assertEqual(_canonical(doc.asset_extras), _canonical(want["asset_extras"]))
                for node, extras in want["node_extras"].items():
                    self.assertEqual(_canonical(doc.node_extras(node)), _canonical(extras))
                for mesh_index, extras in want["material_extras"].items():
                    material = doc.json["meshes"][mesh_index]["primitives"][0]["material"]
                    self.assertEqual(_canonical(doc.material_extras(material)), _canonical(extras))
                for texture, png in want["textures"].items():
                    self.assertEqual(doc.texture_image_bytes(texture), png)
                for node, positions, indices in want["meshes"]:
                    primitive = doc.json["meshes"][doc.json["nodes"][node]["mesh"]]["primitives"][0]
                    got = _rows(doc.accessor(primitive["attributes"]["POSITION"]))
                    self.assertEqual(got, [[_f32(v) for v in p] for p in positions])
                    self.assertEqual(_rows(doc.accessor(primitive["indices"])), indices)

    def test_a_file_reads_the_same_from_a_path_as_from_its_bytes(self):
        scene, _ = _random_scene(7)
        data = scene.to_glb_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            path = scene.save(Path(tmp) / "nested" / "scene.glb")
            self.assertEqual(path.read_bytes(), data)
            for source in (path, str(path), bytearray(data), memoryview(data)):
                doc = read_glb(source)
                self.assertEqual((doc.json, doc.bin), (read_glb(data).json, read_glb(data).bin))

    def test_a_scene_without_geometry_is_a_file_of_json_alone(self):
        """The world anchor's form: `asset.extras` and no node, mesh or buffer."""
        data = Scene3D("world", asset_extras={"gauge": {"schema": "gauge.world.v2", "duration_s": 1.25}}).to_glb_bytes()
        doc = read_glb(data)
        self.assertEqual(doc.asset_extras, {"gauge": {"schema": "gauge.world.v2", "duration_s": 1.25}})
        self.assertEqual(doc.bin, b"")
        for absent in ("nodes", "meshes", "buffers", "bufferViews", "accessors"):
            self.assertNotIn(absent, doc.json)
        self.assertEqual(doc.to_glb_bytes(), data)


class GlbDamage(unittest.TestCase):
    """Bytes that are not a whole `.glb` are refused with `ValueError`, whatever is wrong with them."""

    def _probe(self, blob: bytes, label: str) -> None:
        """Read `blob` and use every helper of the result: only `ValueError` may come out."""
        try:
            try:
                doc = read_glb(blob)
            except ValueError:
                return
            calls = [lambda: doc.asset_extras, doc.to_glb_bytes]
            for name, collection in (
                ("node_extras", "nodes"),
                ("material_extras", "materials"),
                ("accessor", "accessors"),
                ("image_bytes", "images"),
                ("texture_image_bytes", "textures"),
            ):
                items = doc.json.get(collection)
                count = len(items) if isinstance(items, list) else 0
                for index in (-1, *range(count + 1)):
                    calls.append(lambda name=name, index=index: getattr(doc, name)(index))
            for call in calls:
                try:
                    call()
                except ValueError:
                    pass
        except Exception as err:  # the property under test: nothing but ValueError escapes
            self.fail(f"{label}: {type(err).__name__}: {err}")

    def test_truncated_and_corrupted_bytes_raise_nothing_but_value_error(self):
        for seed in (1, 2, 3, 5, 8, 13):
            scene, _ = _random_scene(seed)
            data = scene.to_glb_bytes()
            rnd = random.Random(seed)
            cuts = set(range(0, min(len(data), 64))) | {rnd.randrange(len(data)) for _ in range(150)}
            for cut in sorted(cuts):
                self._probe(data[:cut], f"seed {seed} cut at {cut}")
                with self.assertRaises(ValueError, msg=f"seed {seed}: a file cut at {cut} of {len(data)} was read"):
                    read_glb(data[:cut])
            json_end = 20 + struct.unpack_from("<I", data, 12)[0]
            for step in range(400):
                blob = bytearray(data)
                for _ in range(rnd.randint(1, 4)):
                    # Half of the damage goes to the header and the JSON, where the structure is.
                    at = rnd.randrange(json_end) if rnd.random() < 0.5 else rnd.randrange(len(blob))
                    blob[at] = rnd.randrange(256)
                self._probe(bytes(blob), f"seed {seed} flip {step}")
            self._probe(data + b"\x00\x00\x00\x00", f"seed {seed} trailing bytes")

    def test_json_that_is_not_gltf_raises_nothing_but_value_error(self):
        """Well-formed containers whose JSON has wrong types, indices and sizes in it."""
        junk = [None, True, -1, 0, 3, 2**40, 1.5, float("nan"), "x", [], [1], {}, {"bufferView": 0}, [None], [{}]]
        for seed in (1, 2, 3, 5, 8, 13):
            scene, _ = _random_scene(seed)
            doc = read_glb(scene.to_glb_bytes())
            rnd = random.Random(seed * 7919)
            for step in range(500):
                gltf = copy.deepcopy(doc.json)
                for _ in range(rnd.randint(1, 3)):
                    # Walk to a random place in the JSON and put junk there.
                    holder, key = None, None
                    here = gltf
                    while isinstance(here, (dict, list)) and len(here) > 0:
                        key = rnd.choice(sorted(here)) if isinstance(here, dict) else rnd.randrange(len(here))
                        holder, here = here, here[key]
                        if rnd.random() < 0.25:
                            break
                    if holder is None:
                        continue
                    if rnd.random() < 0.15:
                        del holder[key]
                    else:
                        holder[key] = copy.deepcopy(rnd.choice(junk))
                payload = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
                payload += b" " * (-len(payload) & 3)
                body = doc.bin + b"\x00" * (-len(doc.bin) & 3)
                blob = struct.pack("<II", len(payload), 0x4E4F534A) + payload
                if body:
                    blob += struct.pack("<II", len(body), 0x004E4942) + body
                blob = struct.pack("<III", 0x46546C67, 2, 12 + len(blob)) + blob
                self._probe(blob, f"seed {seed} json damage {step}")

    def test_what_is_wrong_with_a_file_is_said(self):
        data = Scene3D("s", asset_extras={"k": 1}).to_glb_bytes()
        cases = {
            "magic": b"XXXX" + data[4:],
            "version 3": data[:4] + struct.pack("<I", 3) + data[8:],
            "declares": data + b"\x00\x00\x00\x00",
            "first chunk": data[:16] + struct.pack("<I", 0x004E4942) + data[20:],
            "does not parse": data[:20] + b"]" + data[21:],
        }
        for expected, blob in cases.items():
            with self.assertRaisesRegex(ValueError, expected):
                read_glb(blob)


class GlbExtras(unittest.TestCase):
    def test_equal_extras_give_equal_bytes_whatever_their_key_order(self):
        """Extras are written with sorted keys, so content addressing does not see dict order."""

        def build(flip: bool) -> bytes:
            def ordered(pairs: list) -> dict:
                return dict(reversed(pairs) if flip else pairs)

            scene = Scene3D("s", asset_extras=ordered([("gauge", ordered([("schema", "x"), ("kind", "y")])), ("a", 1)]))
            mat = Material(color="#336699", extras=ordered([("specularImage", ordered([("index", 0), ("gain", 0.5)])), ("b", 2)]))
            node = scene.mesh([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [0, 1, 2], mat=mat, extras=ordered([("p", 1), ("q", [1, 2])]))
            scene.set_node_extras(node, ordered([("q", [1, 2]), ("p", 1), ("r", None)]))
            return scene.to_glb_bytes()

        self.assertEqual(build(False), build(True))
        doc = read_glb(build(True))
        self.assertEqual(list(doc.asset_extras), ["a", "gauge"])
        self.assertEqual(list(doc.asset_extras["gauge"]), ["kind", "schema"])
        self.assertEqual(doc.node_extras(0), {"p": 1, "q": [1, 2], "r": None})
        self.assertEqual(doc.material_extras(0), {"b": 2, "specularImage": {"gain": 0.5, "index": 0}})

    def test_numbers_in_extras_keep_every_digit(self):
        """A float in extras is written in its shortest exact form: what is read is the same float."""
        values = [0.1, 1 / 3, 0.123456789012, 31.4159265, 5e-324, 1.7976931348623157e308, -0.0, 2**53 + 1]
        doc = read_glb(Scene3D("s", asset_extras={"v": values}).to_glb_bytes())
        self.assertEqual([repr(v) for v in doc.asset_extras["v"]], [repr(v) for v in values])

    def test_extras_that_are_not_json_are_refused(self):
        for bad in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaises(ValueError):
                Scene3D("s", asset_extras={"v": [1.0, bad]}).to_glb_bytes()
            with self.assertRaises(ValueError):
                Scene3D("s").mesh([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [0, 1, 2], extras={"v": bad})
        with self.assertRaises(TypeError):
            Scene3D("s", asset_extras={1: "integer key"}).to_glb_bytes()
        with self.assertRaises(TypeError):
            Scene3D("s", asset_extras={"v": object()}).to_glb_bytes()

    def test_a_node_without_extras_has_none(self):
        scene = Scene3D("s")
        node = scene.mesh([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [0, 1, 2], extras={"gone": True})
        scene.set_node_extras(node, None)
        doc = read_glb(scene.to_glb_bytes())
        self.assertIsNone(doc.node_extras(node))
        self.assertIsNone(doc.asset_extras)
        self.assertIsNone(doc.material_extras(0))


class GlbAuxiliaryImages(unittest.TestCase):
    def test_an_auxiliary_image_is_embedded_once_and_read_back_exactly(self):
        """An image no standard slot points at lives in the file, named by a texture index in extras."""
        base, spec = _png(1), _png(2)
        scene = Scene3D("s")
        first = scene.add_texture(spec)
        self.assertEqual(scene.add_texture(spec), first)
        mat = Material(texture=base, extras={"specularImage": {"index": first, "gain": 0.25}})
        scene.mesh([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [0, 1, 2], uvs=[(0, 0), (1, 0), (0, 1)], mat=mat)
        doc = read_glb(scene.to_glb_bytes())
        self.assertEqual(len(doc.json["images"]), 2)
        record = doc.material_extras(0)["specularImage"]
        self.assertEqual(doc.texture_image_bytes(record["index"]), spec)
        color = doc.json["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        self.assertNotEqual(color, record["index"])
        self.assertEqual(doc.texture_image_bytes(color), base)
        with self.assertRaises(TypeError):
            scene.add_texture("not bytes")


def _png_rows(png: bytes) -> tuple[int, int, bytes]:
    """An 8-bit RGB PNG's width, height and pixels, read with the standard library alone."""
    width, height = struct.unpack(">II", png[16:24])
    packed, at = b"", 8
    while at < len(png):
        (size,), kind = struct.unpack(">I", png[at : at + 4]), png[at + 4 : at + 8]
        if kind == b"IDAT":
            packed += png[at + 8 : at + 8 + size]
        at += 12 + size
    raw, stride, out = zlib.decompress(packed), width * 3, bytearray()
    before = bytearray(stride)
    for row in range(height):
        kind, line = raw[row * (stride + 1)], bytearray(raw[row * (stride + 1) + 1 : (row + 1) * (stride + 1)])
        for i in range(stride):
            left = line[i - 3] if i >= 3 else 0
            up, corner = before[i], before[i - 3] if i >= 3 else 0
            if kind == 1:
                add = left
            elif kind == 2:
                add = up
            elif kind == 3:
                add = (left + up) // 2
            elif kind == 4:
                near = left + up - corner
                add = min((left, up, corner), key=lambda v: abs(near - v))
            else:
                add = 0
            line[i] = (line[i] + add) & 255
        out += line
        before = line
    return width, height, bytes(out)


class PicturesAsPng(unittest.TestCase):
    def test_pixels_become_a_png_that_reads_back_as_them_with_no_pillow_installed(self):
        """An array of pixels is written as a PNG by the engine: it reads back as the array,
        the same bytes each time, and no different where Pillow is not installed."""
        try:
            import numpy as np
        except ImportError:
            self.skipTest("needs NumPy")
        pixels = (np.arange(5 * 9 * 3, dtype=np.uint32) * 2654435761 >> 13).astype(np.uint8).reshape(5, 9, 3)
        made = kg.tex_image(pixels)
        self.assertEqual(made[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(_png_rows(made), (9, 5, pixels.tobytes()))
        # Rows and columns that are not side by side in memory are the picture all the same.
        turned = pixels[::-1, ::2]
        self.assertEqual(_png_rows(kg.tex_image(turned)), (5, 5, np.ascontiguousarray(turned).tobytes()))
        with mock.patch.object(kg, "Image", None):
            self.assertEqual(kg.tex_image(pixels), made)
        with self.assertRaises(ValueError):
            kg.tex_image(pixels[:, :, :2])

    def test_a_pillow_picture_becomes_a_png_with_no_numpy_installed(self):
        """A picture Pillow holds needs no NumPy to be written."""
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("needs Pillow")
        picture = Image.new("RGB", (4, 3), (10, 200, 30))
        picture.putpixel((1, 2), (255, 0, 7))
        with mock.patch.object(kg, "np", None):
            made = kg.tex_image(picture)
        self.assertEqual(_png_rows(made), (4, 3, picture.tobytes()))


@unittest.skipIf(kg.np is None, "NumPy is not installed: there is no fast path to compare with the stdlib one")
class GlbNumpyAndStdlibAgree(unittest.TestCase):
    def test_both_packers_write_the_same_bytes_and_read_the_same_values(self):
        """The NumPy fast path is an optimisation only: every byte equals the stdlib path's."""
        np = kg.np
        for seed in range(25):
            with self.subTest(seed=seed):
                fast = _random_scene(seed)[0].to_glb_bytes()
                with mock.patch.object(kg, "_FORCE_STDLIB", True):
                    slow = _random_scene(seed)[0].to_glb_bytes()
                self.assertEqual(fast, slow)
                doc = read_glb(fast)
                for index in range(len(doc.json.get("accessors", []))):
                    quick = doc.accessor(index)
                    with mock.patch.object(kg, "_FORCE_STDLIB", True):
                        plain = doc.accessor(index)
                    self.assertEqual(_rows(quick), _rows(plain))

        rng = np.random.default_rng(3)
        positions = rng.standard_normal((70000, 3))  # float64 in, more vertices than 16-bit indices reach
        triangles = rng.integers(0, 70000, (500, 3)).astype(np.uint32)
        uvs = rng.random((70000, 2)).astype(np.float32)
        joints = rng.integers(0, 3, (70000, 4)).astype(np.uint16)
        weights = rng.random((70000, 4)).astype(np.float32)

        def build(as_lists: bool) -> bytes:
            conv = (lambda a: a.tolist()) if as_lists else (lambda a: a)
            scene = Scene3D("big")
            scene.skinned_mesh(
                conv(positions),
                conv(triangles.reshape(-1)),
                joints=conv(joints),
                weights=conv(weights),
                joint_anchors=[(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.0, 0.5, 0.0)],
                uvs=conv(uvs),
            )
            return scene.to_glb_bytes()

        from_arrays = build(False)
        self.assertEqual(from_arrays, build(True))
        with mock.patch.object(kg, "_FORCE_STDLIB", True):
            self.assertEqual(from_arrays, build(True))
            self.assertEqual(from_arrays, build(False))


class Faces(unittest.TestCase):
    def test_faces_given_as_rows_are_the_mesh_given_flat_and_read_back_as_rows(self):
        """A mesh is handed over as rows of three (NumPy, trimesh, Blender) or flat (glTF): the
        file is the same, and `meshes()` gives back the faces that went in."""
        for seed in range(20):
            with self.subTest(seed=seed):
                rnd = random.Random(seed)
                count = rnd.randrange(3, 40)
                positions = [tuple(_f32(rnd.uniform(-2, 2)) for _ in range(3)) for _ in range(count)]
                rows = [tuple(rnd.randrange(count) for _ in range(3)) for _ in range(rnd.randrange(1, 30))]
                flat = [i for row in rows for i in row]

                def build(indices) -> bytes:
                    scene = Scene3D("faces")
                    scene.mesh(positions, indices, name="part")
                    return scene.to_glb_bytes()

                written = build(rows)
                self.assertEqual(written, build(flat))
                if kg.np is not None:
                    self.assertEqual(written, build(kg.np.array(rows, dtype=kg.np.uint32)))
                # Read with NumPy and without: the same faces either way.
                for stdlib in (False, True):
                    with mock.patch.object(kg, "_FORCE_STDLIB", stdlib):
                        self.assertEqual(written, build(rows))
                        (part,) = read_glb(written).meshes()
                    self.assertEqual(part["name"], "part")
                    self.assertEqual(_rows(part["triangles"]), [list(row) for row in rows])
                    self.assertEqual(_rows(part["positions"]), [list(p) for p in positions])
        for neither in ([(0, 1, 2, 3)], [(0, 1, 2), 3, 1, 2], [(0, 1), (2, 3)]):
            with self.assertRaises(ValueError, msg=neither):
                Scene3D("bad").mesh([(0, 0, 0)] * 4, neither)

    def test_meshes_of_a_file_that_does_not_hold_together_raise_nothing_but_value_error(self):
        """`meshes()` keeps the reader's word: what is wrong with a file is a `ValueError`."""
        scene = Scene3D("whole")
        scene.mesh([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [0, 1, 2])
        whole = read_glb(scene.to_glb_bytes())

        def broken(change) -> GlbDocument:
            gltf = copy.deepcopy(whole.json)
            change(gltf)
            return GlbDocument(gltf, whole.bin)

        primitive = lambda g: g["meshes"][0]["primitives"][0]  # noqa: E731
        changes = [
            lambda g: g["meshes"][0].update(primitives=5),
            lambda g: g["meshes"][0].update(primitives=[3]),
            lambda g: primitive(g).update(attributes="POSITION"),
            # The indices named as the positions, and the positions as the indices.
            lambda g: primitive(g)["attributes"].update(POSITION=primitive(g)["indices"]),
            lambda g: primitive(g).update(indices=primitive(g)["attributes"]["POSITION"]),
            lambda g: g["accessors"][primitive(g)["attributes"]["POSITION"]].update(count=2),
        ]
        for index, change in enumerate(changes):
            for stdlib in (False, True):
                with self.subTest(change=index, stdlib=stdlib), mock.patch.object(kg, "_FORCE_STDLIB", stdlib):
                    with self.assertRaises(ValueError):
                        broken(change).meshes()

class GlbByWorkerOrAlone(unittest.TestCase):
    def test_a_scene_is_the_same_bytes_whether_a_worker_builds_it_or_a_gauge_started_for_it(self):
        """`GAUGE_WORKER=0` starts `gauge` for every command; without it one that stays answers them."""
        scenes = [_random_scene(seed)[0] for seed in range(6)]
        from gpy import _worker, project

        self.assertFalse(hasattr(project, "_Worker"), "legacy project._Worker must be deleted")
        self.assertFalse(hasattr(project, "_Workers"), "legacy project._Workers must be deleted")
        with mock.patch.dict("os.environ", {"GAUGE_WORKER": "1"}):
            by_worker = [scene.to_glb_bytes() for scene in scenes]
            self.assertTrue(
                _worker._registry._stdio or _worker._registry._endpoints,
                "no unified worker answered: every command was started alone",
            )
        with mock.patch.dict("os.environ", {"GAUGE_WORKER": "0"}):
            alone = [scene.to_glb_bytes() for scene in scenes]
        self.assertEqual(by_worker, alone)
        # And once more by the worker, which the commands started alone did not disturb.
        with mock.patch.dict("os.environ", {"GAUGE_WORKER": "1"}):
            self.assertEqual([scene.to_glb_bytes() for scene in scenes], alone)

    def test_a_refused_scene_is_refused_alike_and_the_next_is_built(self):
        def refusal() -> tuple[str, str]:
            scene = Scene3D("s")
            scene.cone(0.0, 1.0)  # no triangles
            with self.assertRaises(GaugeError) as raised:
                scene.to_glb_bytes()
            return raised.exception.code, raised.exception.message

        with mock.patch.dict("os.environ", {"GAUGE_WORKER": "1"}):
            by_worker = refusal()
        with mock.patch.dict("os.environ", {"GAUGE_WORKER": "0"}):
            alone = refusal()
        self.assertEqual(by_worker, alone)
        scene = Scene3D("s")
        scene.box()
        self.assertEqual(read_glb(scene.to_glb_bytes()).json["nodes"][0]["mesh"], 0)


class ProjectMeshTexturesTests(unittest.TestCase):
    def test_projects_raw_and_png_frames_with_sheaf_and_optional_fill_without_numpy(self):
        from gpy import ProjectedTextures, project_mesh_textures
        from gpy.glb import Material

        positions = [
            [-0.4, -0.35, 0.0],
            [0.4, -0.35, 0.0],
            [0.4, 0.35, 0.0],
            [-0.4, 0.35, 0.0],
        ]
        # Map quad to left half of UV space so right half stays unobserved.
        uvs = [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]]
        triangles = [[0, 1, 2], [0, 2, 3]]
        w, h = 64, 40
        frame0 = bytes([160, 110, 80]) * (w * h)
        # Frame 1 scaled darker in sRGB (~half brightness) to test sheaf exposure harmonization.
        frame1 = bytes([118, 80, 58]) * (w * h)
        # Frame 2 identical to frame0 passed as a PNG produced by the engine.
        png_obs = kg.tex_checker(w, h, a="#a06e50", b="#a06e50", cells=2)
        identity_pose = {
            "r": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "t": [0.0, 0.0, 0.0],
        }
        full_mask = bytes([255]) * (w * h)

        projected = project_mesh_textures(
            positions,
            uvs,
            triangles,
            [
                {"rgb_bytes": frame0, "width": w, "height": h, "mask": full_mask, "object_pose": identity_pose},
                {"rgb_bytes": frame1, "width": w, "height": h, "camera": {"x": 0.02}},
                {"image": png_obs, "camera": {"x": -0.02}},
            ],
            width=32,
            height=32,
            fill_holes="anisotropic",
            pde_iters=8,
            fit_specular=False,
            exposure_mode="scalar",
            estimate_lighting=True,
            include_raw_fields=True,
        )
        self.assertIsInstance(projected, ProjectedTextures)
        self.assertTrue(projected.rgb_png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertTrue(projected.trust_png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertTrue(projected.residual_png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertIsNotNone(projected.filled_png)
        self.assertTrue(projected.filled_png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertGreater(projected.observed_ratio, 0.95)
        self.assertGreater(projected.mean_precision, 0.5)
        self.assertLess(projected.mean_residual, 0.03)
        self.assertEqual(len(projected.precision_f32), 32 * 32 * 4)
        self.assertEqual(len(projected.anisotropy_f32), 32 * 32 * 12)
        self.assertIsNotNone(projected.sh_probe)
        self.assertEqual(len(projected.sheaf["gains"]), 3)
        self.assertAlmostEqual(projected.sheaf["gains"][0][0], 1.0, places=6)
        self.assertLess(projected.sheaf["gains"][1][0], 0.75)
        # Ephemeral tempdir output keys must be stripped from returned report.
        for path_key in ("out", "filled_out", "trust_out", "residual_out", "precision_out", "anisotropy_out"):
            self.assertNotIn(path_key, projected.report)
        self.assertNotIn("gauge_proj_", str(projected.report))

        # Half-masked single observation drops observed ratio accordingly.
        half_mask = bytearray([255]) * (w * h)
        for y in range(h):
            for x in range(w // 2, w):
                half_mask[y * w + x] = 0
        masked = project_mesh_textures(
            positions,
            uvs,
            triangles,
            [{"rgb_bytes": frame0, "width": w, "height": h, "mask": bytes(half_mask)}],
            width=32,
            height=32,
            fit_specular=False,
        )
        self.assertGreater(masked.observed_ratio, 0.35)
        self.assertLess(masked.observed_ratio, 0.60)

        # 2D list mask uses NumPy `> 0` semantics (negative & NaN are invalid = 0).
        neg_mask = [[-1.0, float("nan"), 0.0, 0.0] for _ in range(3)]
        all_masked = project_mesh_textures(
            positions,
            uvs,
            triangles,
            [{"rgb_bytes": bytes([200, 150, 100]) * 12, "width": 4, "height": 3, "mask": neg_mask}],
            width=8,
            height=8,
            fit_specular=False,
        )
        self.assertEqual(all_masked.observed_ratio, 0.0)

        # Output PNG plugs straight into an authored Scene3D GLB material.
        scene = Scene3D("projected")
        scene.quad(1.0, 1.0, mat=Material(texture=projected.filled_png, unlit=True))
        doc = read_glb(scene.to_glb_bytes())
        self.assertEqual(len(doc.json["images"]), 1)

    def test_rejects_invalid_projection_inputs(self):
        from gpy import project_mesh_textures

        positions = [[-0.4, -0.35, 0.0], [0.4, -0.35, 0.0], [0.4, 0.35, 0.0]]
        uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]
        triangles = [[0, 1, 2]]
        frame = bytes([128, 128, 128]) * 6
        png_obs = kg.tex_checker(3, 2, a="#808080", b="#808080", cells=1)
        eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        base_obs = [{"rgb_bytes": frame, "width": 3, "height": 2}]

        bad_calls = [
            # Out-of-bounds triangle index
            lambda: project_mesh_textures(positions, uvs, [[0, 1, 9]], base_obs, width=8, height=8),
            # Float/bool triangle index & bool atlas dimension
            lambda: project_mesh_textures(positions, uvs, [[0.5, 1, 2]], base_obs, width=8, height=8),
            lambda: project_mesh_textures(positions, uvs, [[False, True, 2]], base_obs, width=8, height=8),
            lambda: project_mesh_textures(positions, uvs, triangles, base_obs, width=True, height=8),
            # Quad instead of triangle / 4D vertex instead of 3D
            lambda: project_mesh_textures(positions, uvs, [[0, 1, 2, 0]], base_obs, width=8, height=8),
            lambda: project_mesh_textures([[0, 0, 0, 1], positions[1], positions[2]], uvs, triangles, base_obs, width=8, height=8),
            # Both rgb_bytes and image
            lambda: project_mesh_textures(positions, uvs, triangles, [{"rgb_bytes": frame, "image": png_obs, "width": 3, "height": 2}], width=8, height=8),
            # Unknown observation key & unknown camera key
            lambda: project_mesh_textures(positions, uvs, triangles, [{"rgb_bytes": frame, "width": 3, "height": 2, "pose": {}}], width=8, height=8),
            lambda: project_mesh_textures(positions, uvs, triangles, [{"rgb_bytes": frame, "width": 3, "height": 2, "camera": {"yaw": 10.0}}], width=8, height=8),
            # Dual r and R in object_pose & non-iterable pose
            lambda: project_mesh_textures(positions, uvs, triangles, [{"rgb_bytes": frame, "width": 3, "height": 2, "object_pose": {"r": eye, "R": eye, "t": [0, 0, 0]}}], width=8, height=8),
            lambda: project_mesh_textures(positions, uvs, triangles, [{"rgb_bytes": frame, "width": 3, "height": 2, "object_pose": {"r": 1.0, "t": [0, 0, 0]}}], width=8, height=8),
            # Scalar, ragged, and transposed (W, H) 2D masks
            lambda: project_mesh_textures(positions, uvs, triangles, [{"rgb_bytes": frame, "width": 3, "height": 2, "mask": True}], width=8, height=8),
            lambda: project_mesh_textures(positions, uvs, triangles, [{"rgb_bytes": frame, "width": 3, "height": 2, "mask": [[1, 1, 1], [1, 1]]}], width=8, height=8),
            lambda: project_mesh_textures(positions, uvs, triangles, [{"rgb_bytes": frame, "width": 3, "height": 2, "mask": [[1, 1], [1, 1], [1, 1]]}], width=8, height=8),
        ]
        for fn in bad_calls:
            with self.assertRaises(ValueError):
                fn()

    def test_vdtm_and_intrinsic_projection_sdk(self):
        from gpy import VdtmRender, project_mesh_textures, render_vdtm_view

        positions = [[-0.45, -0.35, 0.25], [0.45, -0.35, 0.25], [0.45, 0.35, 0.25], [-0.45, 0.35, 0.25]]
        normals = [[0.0, 0.0, -1.0]] * 4
        uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        triangles = [[0, 1, 2], [0, 2, 3]]
        frame = bytes([160, 140, 120]) * (32 * 24)
        obs = [
            {"rgb_bytes": frame, "width": 32, "height": 24, "camera": {"x": -0.06}},
            {"rgb_bytes": frame, "width": 32, "height": 24, "camera": {"x": 0.06}},
        ]

        rendered = render_vdtm_view(
            positions,
            triangles,
            obs,
            novel_camera={"x": 0.0},
            width=24,
            height=18,
            include_raw_fields=True,
        )
        self.assertIsInstance(rendered, VdtmRender)
        self.assertGreater(rendered.mesh_pixels, 40)
        self.assertEqual(rendered.observed_pixels, rendered.mesh_pixels)
        self.assertTrue(rendered.rgb_png.startswith(b"\x89PNG"))
        self.assertTrue(rendered.alpha_png.startswith(b"\x89PNG"))
        self.assertEqual(len(rendered.depth_f32 or b""), 24 * 18 * 4)
        self.assertNotIn("out", rendered.report)

        proj = project_mesh_textures(
            positions,
            uvs,
            triangles,
            obs,
            width=16,
            height=16,
            normals=normals,
            include_raw_fields=True,
            shadow_albedo={"key_to_light_dir": [0.0, 0.0, -1.0], "shadow_rays": 16},
            displacement=True,
        )
        self.assertIsNotNone(proj.albedo_png)
        self.assertIsNotNone(proj.visibility_png)
        self.assertIsNotNone(proj.ghosting_png)
        self.assertEqual(len(proj.irradiance_f32 or b""), 16 * 16 * 12)
        self.assertEqual(len(proj.displacement_uv_f32 or b""), 16 * 16 * 8)
        self.assertEqual(len(proj.slip_f32 or b""), 16 * 16 * 4)
        self.assertGreater(proj.shadow_albedo["mean_visibility"], 0.99)
        self.assertNotIn("albedo_out", proj.shadow_albedo)
        self.assertNotIn("ghosting_out", proj.displacement)

        # Nothing else is there to light the wall, so nothing tells the unit of the light.
        between = project_mesh_textures(
            positions,
            uvs,
            triangles,
            obs,
            width=16,
            height=16,
            normals=normals,
            shadow_albedo={"interreflections": True},
        )
        self.assertFalse(between.shadow_albedo["absolute"])

        with self.assertRaises(ValueError):
            render_vdtm_view(positions, triangles, obs, k_nearest=0, width=8, height=8)
        with self.assertRaises(ValueError):
            project_mesh_textures(positions, uvs, triangles, obs, width=8, height=8, shadow_albedo="bad")


if __name__ == "__main__":
    unittest.main()
