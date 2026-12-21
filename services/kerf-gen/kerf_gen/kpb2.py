"""The container every Posterior v2 tensor travels in, as `kerf_generate_api::kpb2` writes it:
a `.kpb2` training file, a request frame of a session and a response frame are one layout, so a
model reads a frame live exactly as it read it in training.

A container is a 64-byte header, a JSON manifest, and the data, each tensor uncompressed,
little-endian and starting on a multiple of 64 bytes from the container's start. A tensor of a
container is read in place (a `memoryview` of the bytes, or a NumPy array over them where NumPy is
there), never copied; `Kpb2Dataset` reads training files through a memory map.

The tensors a container may name are the protocol's catalog (`CATALOG`), which
`contract_v2.json` holds as Kerf writes it, and a model's own beside them.
"""
import hashlib
import json
import math
import mmap
import struct
import sys

FORMAT_VERSION = 2
# What a held-out frame's observation is: 2 is a finite `precision`, the sum of the weights of
# the anchors that saw a pixel, and a `footage_rgb` that is their colours' mean by those weights.
# A file that does not say is of version 1 (`precision` +inf, the nearest anchor's colour).
HOLDOUT_OBSERVATION_VERSION = 2
# The `preserve_observed_min_precision` that holds a model to every observed pixel.
EVERY_OBSERVED_PIXEL = 2.2250738585072014e-308
HEADER_LEN = 64
ALIGN = 64
MAX_MANIFEST_LEN = 64 << 20
MAGIC = {"file": b"KPB2", "request": b"KPRQ", "response": b"KPRS"}
DTYPES = {"f16": 2, "f32": 4, "u8": 1, "u16": 2, "u32": 4, "i32": 4}
_STRUCT = {"f16": "e", "f32": "f", "u8": "B", "u16": "H", "u32": "I", "i32": "i"}
_NUMPY = {"f16": "<f2", "f32": "<f4", "u8": "u1", "u16": "<u2", "u32": "<u4", "i32": "<i4"}
CONTINUITY = ["continuous", "cut", "seek", "edit_delta", "drag_preview"]
# magic, version, total, manifest offset, manifest length, data offset, data length, seq_id,
# continuity, three zero bytes, flags.
HEADER = struct.Struct("<4sIQQQQQQB3sI")
NAME_CHARS = set("abcdefghijklmnopqrstuvwxyz0123456789_")

try:  # NumPy is optional: a tensor is a memoryview without it.
    import numpy
except ImportError:  # pragma: no cover - depends on the machine
    numpy = None


def _row(name, stream, dtype, channels, required):
    return {"name": name, "stream": stream, "dtype": dtype, "channels": channels, "required": required}


# Every tensor of the protocol, as `kerf_generate_api::posterior::CATALOG` says it: name, stream,
# dtype, channels, and whether Kerf always sends it. Units and what each is are said there.
CATALOG = [
    _row("direct_radiance", "photometric", "f16", 3, True),
    _row("footage_rgb", "photometric", "f16", 3, False),
    _row("albedo", "photometric", "f16", 3, False),
    _row("footage_alpha", "photometric", "f16", 1, False),
    _row("viewport_cue", "photometric", "f16", 3, False),
    _row("indirect_diffuse", "photometric", "f16", 3, False),
    _row("indirect_specular", "photometric", "f16", 3, False),
    _row("volume_radiance", "photometric", "f16", 3, False),
    _row("sss_radiance", "photometric", "f16", 3, False),
    _row("depth", "geometric", "f32", 1, True),
    _row("world_xyz", "geometric", "f32", 3, True),
    _row("canonical_xyz", "geometric", "f32", 3, True),
    _row("normals_cam", "geometric", "f16", 3, False),
    _row("pbr", "geometric", "f16", 4, False),
    _row("motion_bwd", "geometric", "f16", 2, False),
    _row("motion_fwd", "geometric", "f16", 2, False),
    _row("disocclusion", "geometric", "f16", 1, False),
    _row("entity_id", "geometric", "u32", 1, True),
    _row("surface_uv", "geometric", "f16", 2, False),
    _row("precision", "geometric", "f32", 1, False),
    _row("residual", "geometric", "f16", 1, False),
    _row("anisotropy", "geometric", "f16", 3, False),
    _row("obs_count", "geometric", "u16", 1, False),
    _row("ref_rgb", "reference", "f16", 3, True),
    _row("ref_canonical_xyz", "reference", "f32", 3, True),
    _row("ref_mask", "reference", "u8", 1, False),
    _row("target_rgb", "supervision", "f16", 3, False),
    _row("obs_source_frame", "supervision", "i32", 1, False),
    _row("exposure_mask", "supervision", "u8", 1, False),
    _row("hdr_linear_rgb", "output", "f16", 3, True),
    _row("confidence", "output", "f16", 1, True),
]
SPEC = {row["name"]: row for row in CATALOG}


class Kpb2Error(ValueError):
    """A container that is refused: nothing of it is read."""


def well_formed_name(name):
    return (
        isinstance(name, str)
        and 0 < len(name) <= 64
        and "a" <= name[0] <= "z"
        and set(name) <= NAME_CHARS
    )


def byte_length(dtype, shape):
    length = DTYPES[dtype]
    for extent in shape:
        length *= extent
    return length


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def round_up(value):
    return (value + ALIGN - 1) // ALIGN * ALIGN


def canonical(manifest):
    """The manifest's bytes as Kerf writes them: keys sorted, no spaces, UTF-8, and each number as
    serde_json writes it. A number JSON cannot say (NaN, an infinity) is refused."""
    return _canonical(manifest).encode("utf-8")


def _canonical(value):
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return number(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_canonical(item) for item in value) + "]"
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("a JSON object's keys are text")
        return "{" + ",".join(
            json.dumps(key, ensure_ascii=False) + ":" + _canonical(value[key]) for key in sorted(value)
        ) + "}"
    raise TypeError(f"{type(value).__name__} is not JSON")


def number(value):
    """`value` as serde_json writes an f64 (by zmij, as of serde_json 1.0.157): its shortest
    digits, plainly from 1e-5 up to below 1e16 (`0.00001`, `1000.0`) and otherwise as `1e+16`,
    `1.5e-7`. The contract test holds the two to it, number for number."""
    if not math.isfinite(value):
        raise ValueError(f"{value} is not a number JSON can say")
    if value == 0:
        return "-0.0" if math.copysign(1.0, value) < 0 else "0.0"
    sign = "-" if value < 0 else ""
    # repr gives the shortest digits that read back as `value`, as serde_json does.
    mantissa, _, power = repr(abs(value)).partition("e")
    whole, _, fraction = mantissa.partition(".")
    digits = (whole + fraction).lstrip("0")
    exponent = int(power or 0) - len(fraction)
    kept = digits.rstrip("0")
    exponent += len(digits) - len(kept)
    digits, length = kept, len(kept)
    point = length + exponent  # 10^(point-1) <= value < 10^point
    if 0 <= exponent and point <= 16:
        return sign + digits + "0" * exponent + ".0"
    if 0 < point <= 16:
        return sign + digits[:point] + "." + digits[point:]
    if -5 < point <= 0:
        return sign + "0." + "0" * -point + digits
    if length == 1:
        return f"{sign}{digits}e{point - 1:+d}"
    return f"{sign}{digits[0]}.{digits[1:]}e{point - 1:+d}"


def _no_constant(name):
    raise ValueError(f"{name} is not a number JSON can say")


def f16_bits(value):
    """`value` as the bits of the nearest half, ties to even, as Kerf converts it."""
    if math.isnan(value):
        return 0x7E00 | (0x8000 if math.copysign(1.0, value) < 0 else 0)
    try:
        return struct.unpack("<H", struct.pack("<e", value))[0]
    except OverflowError:
        return 0xFC00 if value < 0 else 0x7C00


def pack(dtype, values):
    """`values` as a tensor's bytes of `dtype`."""
    if dtype == "f16":
        return b"".join(struct.pack("<H", f16_bits(value)) for value in values)
    return struct.pack(f"<{len(values)}{_STRUCT[dtype]}", *values)


def _check_entry(entry):
    if not isinstance(entry, dict):
        raise Kpb2Error("a tensor's entry is a JSON object")
    name = entry.get("name")
    if not well_formed_name(name):
        raise Kpb2Error(f"tensor `{name}`: a tensor's name is lowercase letters, digits and `_`")
    dtype = entry.get("dtype")
    shape = entry.get("shape")
    if dtype not in DTYPES:
        raise Kpb2Error(f"tensor `{name}`: no dtype `{dtype}`")
    if (
        not isinstance(shape, list)
        or len(shape) != 4
        or not all(isinstance(extent, int) and 0 <= extent < 1 << 32 for extent in shape)
    ):
        raise Kpb2Error(f"tensor `{name}`: its shape is not [T, H, W, C]")
    spec = SPEC.get(name)
    if spec is not None and (spec["dtype"] != dtype or spec["channels"] != shape[3]):
        raise Kpb2Error(
            f"tensor `{name}`: it is {dtype}×{shape[3]}, and the catalog says {spec['dtype']}×{spec['channels']}"
        )
    if entry.get("length") != byte_length(dtype, shape):
        raise Kpb2Error(f"tensor `{name}`: its shape and dtype take {byte_length(dtype, shape)} bytes")


def write(out, kind, manifest, tensors, seq_id=0, continuity="continuous", hashed=False):
    """Write a container of `kind` (`file`, `request` or `response`) to `out`: `manifest`, an
    object without `tensors`, and `tensors`, each a dict of `name`, `dtype`, `shape` and either
    `data` (bytes) or `slab` (a SHA-256). Gives back the bytes written."""
    hashed = hashed or kind == "file"
    entries = []
    offset = 0
    for tensor in tensors:
        entry = {
            "name": tensor["name"],
            "dtype": tensor["dtype"],
            "shape": list(tensor["shape"]),
            "length": byte_length(tensor["dtype"], tensor["shape"]),
        }
        if tensor.get("slab") is not None:
            if kind == "file":
                raise Kpb2Error(f"tensor `{entry['name']}` names a slab: a file holds every tensor's bytes")
            entry["slab"] = tensor["slab"]
        else:
            data = tensor["data"]
            if len(data) != entry["length"]:
                raise Kpb2Error(f"tensor `{entry['name']}` has {len(data)} bytes and its shape takes {entry['length']}")
            entry["offset"] = offset
            if hashed:
                entry["sha256"] = sha256(data)
            offset = round_up(offset + entry["length"])
        _check_entry(entry)
        if any(said["name"] == entry["name"] for said in entries):
            raise Kpb2Error(f"tensor `{entry['name']}` is written twice")
        entries.append(entry)
    body = dict(manifest)
    body["tensors"] = entries
    manifest_bytes = canonical(body)
    data_offset = round_up(HEADER_LEN + len(manifest_bytes))
    total = data_offset + offset
    code = CONTINUITY.index(continuity) if kind == "request" else 0
    out.write(
        HEADER.pack(
            MAGIC[kind], FORMAT_VERSION, total, HEADER_LEN, len(manifest_bytes), data_offset, offset,
            seq_id, code, b"\0\0\0", 0,
        )
    )
    out.write(manifest_bytes)
    out.write(b"\0" * (data_offset - HEADER_LEN - len(manifest_bytes)))
    for tensor in tensors:
        if tensor.get("slab") is None:
            data = tensor["data"]
            out.write(data)
            out.write(b"\0" * (round_up(len(data)) - len(data)))
    return total


def encode(kind, manifest, tensors, seq_id=0, continuity="continuous", hashed=False):
    """`write` to new bytes."""
    import io

    buffer = io.BytesIO()
    write(buffer, kind, manifest, tensors, seq_id=seq_id, continuity=continuity, hashed=hashed)
    return buffer.getvalue()


class Container:
    """A container read in place: its header, its manifest (without `tensors`), its entries, and
    each tensor's bytes as a view of the buffer it was read from."""

    def __init__(self, kind, header, manifest, entries, buffer):
        self.kind = kind
        self.total_len, self.manifest_len, self.data_offset, self.data_len, self.seq_id, self.continuity = header
        self.manifest = manifest
        self.entries = entries
        self.buffer = buffer

    def entry(self, name):
        return next((entry for entry in self.entries if entry["name"] == name), None)

    def data(self, name):
        """The bytes of tensor `name` as a memoryview of the container's own, or None where it
        has none here (it names a slab, or there is no such tensor)."""
        entry = self.entry(name)
        if entry is None or "offset" not in entry:
            return None
        start = self.data_offset + entry["offset"]
        return self.buffer[start:start + entry["length"]]

    def array(self, name):
        """Tensor `name` as a NumPy array `[T, H, W, C]` over the container's bytes."""
        if numpy is None:
            raise RuntimeError("NumPy is not installed: read `data(name)` instead")
        entry = self.entry(name)
        data = self.data(name)
        if data is None:
            return None
        return numpy.frombuffer(data, dtype=_NUMPY[entry["dtype"]]).reshape(entry["shape"])

    def values(self, name):
        """Tensor `name`'s elements as Python numbers, in order."""
        entry = self.entry(name)
        data = self.data(name)
        if data is None:
            return None
        return unpack(entry["dtype"], data)

    def references(self):
        """The paired references a file holds, in its order: each a dict, by tensor name
        (`ref_rgb`, `ref_canonical_xyz`, `ref_mask`), of its `[1, H, W, C]` bytes. A reference
        tensor of a file has one such slice a reference, not one a frame; a slice is the bytes a
        frame's `stream_c.paired_refs` names by their SHA-256 and a session is sent as a slab."""
        names = [row["name"] for row in CATALOG
                 if row["stream"] == "reference" and self.data(row["name"]) is not None]
        held = []
        for which in range(self.entry(names[0])["shape"][0] if names else 0):
            one = {}
            for name in names:
                entry = self.entry(name)
                size = entry["length"] // max(entry["shape"][0], 1)
                one[name] = self.data(name)[which * size:(which + 1) * size]
            held.append(one)
        return held

    def verify_hashes(self):
        for entry in self.entries:
            data = self.data(entry["name"])
            if data is not None and "sha256" in entry and sha256(data) != entry["sha256"]:
                raise Kpb2Error(f"tensor `{entry['name']}` is not the bytes its SHA-256 names")

    def full_manifest(self):
        manifest = dict(self.manifest)
        manifest["tensors"] = self.entries
        return manifest


def unpack(dtype, data):
    """The elements of `data`, bytes of `dtype`, as Python numbers."""
    view = memoryview(data)
    if sys.byteorder == "little" and view.contiguous:
        return view.cast("B").cast(_STRUCT[dtype]).tolist()
    count = len(view) // DTYPES[dtype]
    return list(struct.unpack(f"<{count}{_STRUCT[dtype]}", view))


def parse(buffer, kind):
    """The container of `kind` at the start of `buffer` (bytes, a memoryview or a memory map),
    refused with `Kpb2Error` unless its header, manifest and every entry are what they say."""
    view = memoryview(buffer)
    if len(view) < HEADER_LEN:
        raise Kpb2Error(f"the container is cut short: it needs {HEADER_LEN} bytes and has {len(view)}")
    (magic, version, total, manifest_offset, manifest_len, data_offset, data_len, seq_id, code, zero,
     flags) = HEADER.unpack(view[:HEADER_LEN])
    if magic != MAGIC[kind]:
        raise Kpb2Error(f"it is not a {MAGIC[kind].decode()} container: it starts {bytes(magic)!r}")
    if version != FORMAT_VERSION:
        raise Kpb2Error(f"the container is of version {version}, and this server reads version {FORMAT_VERSION}")
    if flags != 0:
        raise Kpb2Error(f"the container sets flags {flags:#x}, which this server does not read")
    if zero != b"\0\0\0" or code >= len(CONTINUITY):
        raise Kpb2Error("the container's header is wrong")
    if manifest_offset != HEADER_LEN or manifest_len > MAX_MANIFEST_LEN:
        raise Kpb2Error("the container's manifest is not where its header says")
    if data_offset % ALIGN or total % ALIGN or HEADER_LEN + manifest_len > data_offset:
        raise Kpb2Error("the container's data does not start or end on a multiple of 64 bytes")
    if data_offset + data_len != total:
        raise Kpb2Error("the container's data does not run to its end")
    if total > len(view):
        raise Kpb2Error(f"the container is cut short: it needs {total} bytes and has {len(view)}")
    view = view[:total]
    try:
        manifest = json.loads(bytes(view[HEADER_LEN:HEADER_LEN + manifest_len]), parse_constant=_no_constant)
    except ValueError as error:
        raise Kpb2Error(f"the container's manifest is not JSON: {error}") from None
    if not isinstance(manifest, dict) or not isinstance(manifest.get("tensors"), list):
        raise Kpb2Error("the container's manifest is not an object with `tensors`")
    entries = manifest.pop("tensors")
    placed = []
    names = set()
    for entry in entries:
        _check_entry(entry)
        name = entry["name"]
        if name in names:
            raise Kpb2Error(f"tensor `{name}` is listed twice")
        names.add(name)
        offset, slab = entry.get("offset"), entry.get("slab")
        if offset is not None and slab is None:
            if not isinstance(offset, int) or offset < 0 or offset % ALIGN:
                raise Kpb2Error(f"tensor `{name}` does not start on a multiple of 64 bytes")
            if offset + entry["length"] > data_len:
                raise Kpb2Error(f"tensor `{name}`'s bytes run past the container's end")
            placed.append((offset, offset + entry["length"], name))
        elif offset is None and isinstance(slab, str) and kind != "file":
            pass
        else:
            raise Kpb2Error(f"tensor `{name}` has either both an `offset` and a `slab`, or neither, or a slab in a file")
        if kind == "file" and "sha256" not in entry:
            raise Kpb2Error(f"tensor `{name}` has no SHA-256, which every tensor of a file has")
    placed.sort()
    for before, after in zip(placed, placed[1:]):
        if after[0] < before[1]:
            raise Kpb2Error(f"tensor `{after[2]}`'s bytes overlap those of `{before[2]}`")
    return Container(kind, (total, manifest_len, data_offset, data_len, seq_id, CONTINUITY[code]), manifest,
                     entries, view)


def split(buffer, kind):
    """Each container of `kind` in `buffer`, one after the other."""
    view = memoryview(buffer)
    found = []
    while len(view):
        container = parse(view, kind)
        found.append(container)
        view = view[container.total_len:]
    return found


def _whole(value):
    """Whether `value` is a whole number of JSON, not `true` or `false`."""
    return isinstance(value, int) and not isinstance(value, bool)


def verify_cross_time_holdout(container):
    """Check a training file holds to its holdout, as Kerf checks it: every target frame `t` has
    anchors, none of them `t`, every pixel of `t` with an observation took it from an anchor and
    never from `t`, and a pixel the exposure mask hides carries none: where a pixel of `t` has no
    observation its `direct_radiance`, `footage_rgb`, `footage_alpha`, `precision` and `anisotropy`
    are each 0, and where it has one its `precision` is finite and above 0 and its `anisotropy`
    finite. A file whose
    observations are of another version than `HOLDOUT_OBSERVATION_VERSION` is refused first.
    Gives back what it counted; raises `Kpb2Error` at the first pixel that is wrong."""
    manifest = container.manifest
    holdout = manifest.get("cross_time_holdout")
    if not holdout:
        raise Kpb2Error("the file says no cross-time holdout")
    version = holdout.get("observation_version", 1) if isinstance(holdout, dict) else None
    if isinstance(holdout, dict) and (not _whole(version) or version != HOLDOUT_OBSERVATION_VERSION):
        raise Kpb2Error(
            f"the holdout's observations are of version {version}, and this Kerf reads version "
            f"{HOLDOUT_OBSERVATION_VERSION}: its precision and footage do not mean what they do here, "
            "so pack the file again"
        )
    frames, size = manifest.get("frames"), manifest.get("size")
    if not _whole(frames) or not (isinstance(size, list) and len(size) == 2 and all(_whole(side) for side in size)):
        raise Kpb2Error("the file does not say how many frames it has and their size")
    width, height = size
    if not (
        isinstance(holdout, dict)
        and isinstance(holdout.get("target_tensor"), str)
        and isinstance(holdout.get("source_tensor"), str)
        and isinstance(holdout.get("exposure"), dict)
    ):
        raise Kpb2Error("the holdout does not name its target and source tensors and its exposure")
    target = container.entry(holdout["target_tensor"])
    if target is None or target["shape"][:3] != [frames, height, width]:
        raise Kpb2Error(f"the target tensor `{holdout['target_tensor']}` is not the size of the frames")
    source_entry = container.entry(holdout["source_tensor"])
    if source_entry is None or source_entry["dtype"] != "i32" or source_entry["shape"] != [frames, height, width, 1]:
        raise Kpb2Error(f"the source tensor `{holdout['source_tensor']}` is not i32×1 of the frames")
    source = container.values(holdout["source_tensor"])
    mask_name = holdout["exposure"].get("mask_tensor")
    mask = None
    if mask_name:
        mask_entry = container.entry(mask_name)
        if mask_entry is None or mask_entry["dtype"] != "u8" or mask_entry["shape"] != [frames, height, width, 1]:
            raise Kpb2Error(f"the exposure mask `{mask_name}` is not u8×1 of the frames")
        mask = container.values(mask_name)
    targets = holdout.get("targets")
    if not isinstance(targets, list) or not targets:
        raise Kpb2Error("the holdout names no target frames")
    # What carries an observation into a frame: none of it may be where a target frame's pixel
    # has no observation, whatever the source tensor says. When a simulation container marks
    # `direct_radiance` as a separate Layer-1 physical shading base, still verify its dtype/shape
    # while enforcing strict zero on the four observation carriers wherever unobserved.
    extra = manifest.get("extra")
    holdout_extra = extra.get("holdout") if isinstance(extra, dict) else None
    direct_is_layer1_base = (
        isinstance(holdout_extra, dict)
        and holdout_extra.get("direct_radiance_is_layer1_base") is True
    )
    carriers = []
    for name in ("direct_radiance", "footage_rgb", "footage_alpha", "precision", "anisotropy"):
        entry = container.entry(name)
        if entry is None:
            continue
        spec = SPEC[name]
        if entry["dtype"] != spec["dtype"] or entry["shape"] != [frames, height, width, spec["channels"]]:
            raise Kpb2Error(f"`{name}` is not {spec['dtype']}×{spec['channels']} of the frames")
        if name == "direct_radiance" and direct_is_layer1_base:
            continue
        carriers.append((name, spec["channels"], container.values(name)))
    pixels = width * height
    report = {"targets": 0, "observed": 0, "unobserved": 0}
    seen = set()
    for target_frame in targets:
        t = target_frame.get("frame") if isinstance(target_frame, dict) else None
        anchors = target_frame.get("anchors") if isinstance(target_frame, dict) else None
        if not _whole(t) or not isinstance(anchors, list) or not all(_whole(anchor) for anchor in anchors):
            raise Kpb2Error("a target is a frame and its anchor frames, each a whole number")
        if not 0 <= t < frames or t in seen:
            raise Kpb2Error(f"target frame {t} is past the file's frames or listed twice")
        seen.add(t)
        if not anchors:
            raise Kpb2Error(f"target frame {t} has no anchor frames")
        for anchor in anchors:
            if anchor == t or not 0 <= anchor < frames:
                raise Kpb2Error(f"target frame {t} names anchor {anchor}: an anchor is another frame of the file")
        for pixel in range(pixels):
            at = t * pixels + pixel
            came = source[at]
            row, column = divmod(pixel, width)
            hidden = mask is not None and mask[at] == 0
            if came < 0 or hidden:
                for name, channels, values in carriers:
                    for channel in range(channels):
                        value = values[at * channels + channel]
                        if value != 0:
                            raise Kpb2Error(
                                f"pixel ({column}, {row}) of target frame {t} has no observation, "
                                f"and its `{name}` is {value}, not 0"
                            )
            if came < 0:
                report["unobserved"] += 1
                continue
            if came == t:
                raise Kpb2Error(f"pixel ({column}, {row}) of target frame {t} is observed from frame {t} itself")
            if came not in anchors:
                raise Kpb2Error(
                    f"pixel ({column}, {row}) of target frame {t} is observed from frame {came}, which is none of its anchors"
                )
            if hidden:
                raise Kpb2Error(f"pixel ({column}, {row}) of target frame {t} is hidden and still carries an observation")
            for name, channels, values in carriers:
                if name == "precision" and not (math.isfinite(values[at]) and values[at] > 0):
                    raise Kpb2Error(
                        f"pixel ({column}, {row}) of target frame {t} is observed, and its `precision` "
                        f"is {values[at]}, not a finite number above 0"
                    )
                if name == "anisotropy":
                    for channel in range(channels):
                        metric = values[at * channels + channel]
                        if not math.isfinite(metric):
                            raise Kpb2Error(
                                f"pixel ({column}, {row}) of target frame {t} is observed, and its "
                                f"`anisotropy` is {metric}, not a finite number"
                            )
            report["observed"] += 1
        report["targets"] += 1
    return report


class Kpb2Dataset:
    """Training frames of `.kpb2` files, each read through a memory map: `dataset[i]` is frame
    `i` of them all, a dict of each tensor's frame (`[H, W, C]`, a NumPy array over the map where
    NumPy is there, else a memoryview) and its `stream_c`. Nothing is copied until it is used.
    Every file's tensors are checked against their SHA-256 when it is opened, unless `verify` is
    False.

    Of a file held out across time, only its target frames are training frames by default: an
    anchor frame (its `stream_c.extra.role`) is shown to the model as it is, and has nothing to
    learn. `targets_only=False` takes every frame, and `True` takes no frame of a file with no
    holdout."""

    def __init__(self, paths, verify=True, targets_only=None):
        self._files = []
        self._maps = []
        self._index = []
        for path in paths:
            with open(path, "rb") as file:
                mapped = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
            self._maps.append(mapped)
            container = parse(mapped, "file")
            if verify:
                container.verify_hashes()
            self._files.append(container)
            holdout = container.manifest.get("cross_time_holdout")
            frames = range(container.manifest["frames"])
            if targets_only or (targets_only is None and holdout is not None):
                targets = {target["frame"] for target in (holdout or {}).get("targets", [])}
                frames = [t for t in frames if t in targets]
            for t in frames:
                self._index.append((len(self._files) - 1, t))

    def __len__(self):
        return len(self._index)

    def __getitem__(self, i):
        which, t = self._index[i]
        container = self._files[which]
        frame = {"stream_c": container.manifest["stream_c"][t]}
        for entry in container.entries:
            if SPEC.get(entry["name"], {}).get("stream") == "reference":
                # One slice a reference, not one a frame: `Container.references` has them.
                continue
            _, height, width, channels = entry["shape"]
            size = height * width * channels * DTYPES[entry["dtype"]]
            if numpy is not None:
                frame[entry["name"]] = container.array(entry["name"])[t]
            else:
                frame[entry["name"]] = container.data(entry["name"])[t * size:(t + 1) * size]
        return frame

    def close(self):
        # Views of a map hold it open: drop them before the map is closed.
        self._files = []
        self._index = []
        for mapped in self._maps:
            try:
                mapped.close()
            except BufferError:
                pass
        self._maps = []
