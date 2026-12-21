"""Posterior v2 over HTTP, beside the generation API's `/v1`: a render model's capabilities, slabs
sent once by their SHA-256, sessions whose frames are answered as they come, and `.kpb2` files in
batch, as `kerf_generate_api::posterior` says them. Every request is checked for a key (by the
server's `Handler.allowed`) and for `X-Kerf-Posterior-Version: 2`.

The model here is a reference, deterministic, so that what a client does can be tested before any
real model exists (`ReferenceModel`): it lays the footage over what the engine drew, keeps the
pixels the policy says are observed exactly as observed, blends each frame with the one before
until a cut or a seek, and keeps a long-term bank of the entities and references it has seen,
which a cut does not empty.
"""
import hashlib
import json
import math
import os
import re
import socket
import sys
import threading
import time
import urllib.parse
import uuid

from . import kpb2

POSTERIOR_VERSION = 2
VERSION_HEADER = "X-Kerf-Posterior-Version"
FRAMES_CONTENT_TYPE = "application/x-kerf-posterior-frames"
KPB2_CONTENT_TYPE = "application/x-kerf-kpb2"
MODES = ["forward", "inverse", "relight", "harmonize", "complete", "compose_4d"]
# The most bytes one stream request or one file may be.
MAX_REQUEST_BYTES = 512 << 20
SLAB_PATH = re.compile(r"^/v2/slabs/([^/]+)$")
SESSION_PATH = re.compile(r"^/v2/sessions/([A-Za-z0-9_-]{1,64})$")
STREAM_PATH = re.compile(r"^/v2/sessions/([A-Za-z0-9_-]{1,64})/stream$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")


class Refused(Exception):
    """A frame the model does not make, and why."""


def merge_patch(target, patch):
    """`patch` applied to `target` as an RFC 7386 JSON merge patch."""
    if not isinstance(patch, dict):
        return patch
    merged = dict(target) if isinstance(target, dict) else {}
    for name, value in patch.items():
        if value is None:
            merged.pop(name, None)
        else:
            merged[name] = merge_patch(merged.get(name), value)
    return merged


class ReferenceModel:
    """The reference model: deterministic, small, and honest about what it does."""

    NAME = "kerf-reference"
    CAPABILITIES = {
        "name": NAME,
        "about": "footage over what the engine drew, observed pixels kept, frames blended until a cut",
        "modes": ["forward", "complete"],
        "supported_chunk_frames": [1, 4, 8],
        "supports_two_stage_switch": False,
        "max_size": [1024, 1024],
        "required": ["direct_radiance"],
        "optional": ["footage_rgb", "footage_alpha", "precision", "entity_id"],
        "outputs": ["hdr_linear_rgb", "confidence"],
        "extra": {"state": "reference"},
    }

    def new_state(self):
        return {"short": None, "short_frames": 0, "bank": {}}

    def step(self, state, stream_c, continuity, size, tensors):
        """Make one frame: `tensors` by name, each `(entry, bytes)` of one frame. Gives back the
        output tensors, the consistency over observed pixels, and what the model says of its
        state."""
        width, height = size
        pixels = width * height
        if "direct_radiance" not in tensors:
            raise Refused("the frame has no `direct_radiance`, which this model cannot do without")

        def floats(name, channels):
            if name not in tensors:
                return None
            entry, data = tensors[name]
            if entry["shape"] != [1, height, width, channels]:
                raise Refused(f"`{name}` is not one frame of {width}×{height}")
            return kpb2.unpack(entry["dtype"], data)

        direct = floats("direct_radiance", 3)
        footage = floats("footage_rgb", 3)
        alpha = floats("footage_alpha", 1)
        precision = floats("precision", 1)
        footage_bytes = bytes(tensors["footage_rgb"][1]) if footage is not None else None
        policy = stream_c.get("policy") or {}
        threshold = policy.get("preserve_observed_min_precision")

        flushed = continuity in ("cut", "seek")
        if flushed:
            state["short"] = None
            state["short_frames"] = 0
        previous = state["short"]
        rgb = bytearray(pixels * 6)
        confidence = []
        made = []
        observed_error = 0.0
        observed = 0
        for pixel in range(pixels):
            preserved = (
                threshold is not None
                and footage is not None
                and precision is not None
                and precision[pixel] >= threshold
            )
            for channel in range(3):
                at = pixel * 3 + channel
                if preserved:
                    # Observed: handed back exactly as observed, bit for bit.
                    rgb[at * 2:at * 2 + 2] = footage_bytes[at * 2:at * 2 + 2]
                else:
                    cover = alpha[pixel] if alpha is not None else (1.0 if footage is not None else 0.0)
                    value = direct[at] if footage is None else cover * footage[at] + (1.0 - cover) * direct[at]
                    if previous is not None:
                        value = 0.5 * value + 0.5 * previous[at]
                    rgb[at * 2:at * 2 + 2] = kpb2.pack("f16", [value])
            made.extend(kpb2.unpack("f16", rgb[pixel * 6:pixel * 6 + 6]))
            if preserved:
                confidence.append(1.0)
                for channel in range(3):
                    at = pixel * 3 + channel
                    # The same bits are no error, an infinity or a NaN observed as well.
                    if rgb[at * 2:at * 2 + 2] == footage_bytes[at * 2:at * 2 + 2]:
                        continue
                    difference = made[at] - footage[at]
                    if math.isfinite(difference):
                        observed_error += difference * difference
                observed += 1
            elif precision is not None:
                confidence.append(precision[pixel] / (1.0 + precision[pixel]))
            else:
                confidence.append(0.0)
        # A drag's frame and a frame done again after an edit leave the state as it was.
        if continuity not in ("drag_preview", "edit_delta"):
            state["short"] = made
            state["short_frames"] += 1
        for entity in stream_c.get("entities") or []:
            kept = state["bank"].setdefault(f"inst:{entity['inst_id']}", {"seen": 0})
            kept["seen"] += 1
        for reference in stream_c.get("paired_refs") or []:
            state["bank"].setdefault(f"ref:{reference['ref_rgb']}", {"seen": 0})["seen"] += 1
        outputs = [
            {"name": "hdr_linear_rgb", "dtype": "f16", "shape": [1, height, width, 3], "data": bytes(rgb)},
            {"name": "confidence", "dtype": "f16", "shape": [1, height, width, 1],
             "data": kpb2.pack("f16", confidence)},
        ]
        rms = None
        if threshold is not None and footage is not None and precision is not None:
            rms = math.sqrt(observed_error / (3 * observed)) if observed else 0.0
        said = {
            "reference": {
                "flushed": flushed,
                "short_term_frames": state["short_frames"],
                "long_term_entries": len(state["bank"]),
                "preserved_pixels": observed,
            }
        }
        return outputs, rms, said


from .interim_posterior import InterimPosteriorModel

# Built-in zero-torch Posterior v2 models. The custom neural residual posterior (GLINT)
# lives in its own standalone repository (`imjunseong958-droid/glint`) and speaks `/v2`.
MODELS = {
    ReferenceModel.NAME: ReferenceModel,
    InterimPosteriorModel.NAME: InterimPosteriorModel,
}


def _ordered_model_names(models):
    """Order model names deterministically with `kerf-reference` first when present so default
    probe and batch selection stays backward-compatible while advertising newer models."""
    return sorted(models, key=lambda name: (name != ReferenceModel.NAME, name))


def capabilities(models):
    """What `GET /v2/capabilities` answers of `models`, by name."""
    return {
        "posterior": POSTERIOR_VERSION,
        "models": [models[name].CAPABILITIES for name in _ordered_model_names(models)],
        "tensors": [
            {key: row[key] for key in ("name", "stream", "dtype", "channels")} for row in kpb2.CATALOG
        ],
        "dtypes": list(kpb2.DTYPES),
        # Frames go one POST a chunk: honest about it, so a client never expects a socket.
        "transports": ["http_slab", "http_frames", "http_bundle"],
        "output_formats": ["kpb2_tensor"],
        "max_request_bytes": MAX_REQUEST_BYTES,
    }


class Session:
    def __init__(self, model, opened):
        self.model = model
        self.opened = opened
        self.state = model.new_state()
        self.stream_c = None
        self.frames = 0
        self.lock = threading.Lock()


class Service:
    """What `/v2` serves: its models, the slabs in the data folder, and the open sessions."""

    def __init__(self, data, models=None):
        self.slabs = os.path.join(data, "slabs")
        self.work = os.path.join(data, "work")
        os.makedirs(self.slabs, exist_ok=True)
        os.makedirs(self.work, exist_ok=True)
        self.models = {name: kind() for name, kind in (models or MODELS).items()}
        self.sessions = {}
        self.lock = threading.Lock()

    def slab(self, sha256):
        return os.path.join(self.slabs, sha256)

    def has_slab(self, sha256):
        return bool(SHA256.match(sha256)) and os.path.isfile(self.slab(sha256))

    def read_slab(self, sha256):
        with open(self.slab(sha256), "rb") as file:
            return file.read()

    def open(self, asked):
        """A session opened as `asked` says, or a Refused."""
        if not isinstance(asked, dict):
            raise Refused("a session is asked as a JSON object")
        model = self.models.get(asked.get("model"))
        if model is None:
            raise Refused(f"no model `{asked.get('model')}` here: the models are {', '.join(sorted(self.models))}")
        size = asked.get("size")
        if not (isinstance(size, list) and len(size) == 2 and all(isinstance(s, int) and s > 0 for s in size)):
            raise Refused("`size` is a width and a height")
        most = model.CAPABILITIES.get("max_size")
        if most and (size[0] > most[0] or size[1] > most[1]):
            raise Refused(f"`{model.NAME}` makes at most {most[0]}×{most[1]}")
        chunk = asked.get("chunk_frames")
        if chunk not in model.CAPABILITIES["supported_chunk_frames"]:
            raise Refused(f"`chunk_frames` is one of {model.CAPABILITIES['supported_chunk_frames']}")
        for reference in asked.get("paired_refs") or []:
            self.check_reference(reference)
        session_id = uuid.uuid4().hex
        session = Session(model, asked)
        for reference in asked.get("paired_refs") or []:
            session.state["bank"].setdefault(f"ref:{reference['ref_rgb']}", {"seen": 0})
        with self.lock:
            self.sessions[session_id] = session
        return {"session_id": session_id, "chunk_frames": chunk}

    def check_reference(self, reference):
        width, height = reference.get("size") or (0, 0)
        for key, dtype, channels in (
            ("ref_rgb", "f16", 3),
            ("ref_canonical_xyz", "f32", 3),
            ("ref_mask", "u8", 1),
        ):
            sha256 = reference.get(key)
            if sha256 is None and key == "ref_mask":
                continue
            if not isinstance(sha256, str) or not self.has_slab(sha256):
                raise Refused(f"no slab {sha256} has been sent for `{key}`: PUT /v2/slabs/{sha256} first")
            if os.path.getsize(self.slab(sha256)) != kpb2.byte_length(dtype, [1, height, width, channels]):
                raise Refused(f"slab {sha256} is not `{key}` of {width}×{height}")

    def close(self, session_id):
        with self.lock:
            session = self.sessions.pop(session_id, None)
        if session is None:
            return None
        return {"closed": session_id, "frames": session.frames}

    def frame_tensors(self, container, size):
        """A frame's tensors by name, each `(entry, bytes)`, slabs read for those that name one."""
        tensors = {}
        for entry in container.entries:
            if entry["shape"][1:3] != [size[1], size[0]] or entry["shape"][0] != 1:
                raise Refused(f"`{entry['name']}` is not one frame of {size[0]}×{size[1]}")
            if "slab" in entry:
                if not self.has_slab(entry["slab"]):
                    raise Refused(f"no slab {entry['slab']} has been sent for `{entry['name']}`")
                data = self.read_slab(entry["slab"])
                if len(data) != entry["length"]:
                    raise Refused(f"slab {entry['slab']} is not `{entry['name']}`'s {entry['length']} bytes")
            else:
                data = container.data(entry["name"])
            tensors[entry["name"]] = (entry, data)
        return tensors

    def take_deltas(self, session, frames):
        """Each frame's whole Stream C, its delta taken over the one before. Every delta of a
        body is taken before any frame is made, whatever becomes of the frames: the client's
        next is over the last, and a client that sees the answer begin knows they all were."""
        taken = []
        for container in frames:
            session.stream_c = merge_patch(session.stream_c, container.manifest.get("stream_c"))
            taken.append(session.stream_c)
        return taken

    def answer_frame(self, session, container, stream_c):
        """The response frame to one request frame of `session`, its Stream C whole."""
        started = time.perf_counter()
        manifest = {}
        outputs = []
        try:
            if not isinstance(stream_c, dict) or "camera" not in stream_c or "clock" not in stream_c:
                raise Refused("the frame's Stream C has no camera or no clock: the first frame's is whole")
            if stream_c["clock"].get("continuity") != container.continuity:
                raise Refused("the frame's header and its clock say different continuities")
            mode = (stream_c.get("policy") or {}).get("mode", "forward")
            if mode not in session.model.CAPABILITIES["modes"]:
                raise Refused(f"`{session.model.NAME}` does not do `{mode}`")
            tensors = self.frame_tensors(container, session.opened["size"])
            outputs, rms, said = session.model.step(
                session.state, stream_c, container.continuity, session.opened["size"], tensors
            )
            if rms is not None:
                manifest["observed_consistency_rms"] = rms
            manifest["extra"] = said
            session.frames += 1
        except Refused as why:
            manifest["error"] = str(why)
            outputs = []
        except (AttributeError, KeyError, TypeError, ValueError, IndexError) as why:
            manifest["error"] = f"the frame is not one this model reads: {why!r}"
            outputs = []
        manifest["elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
        return kpb2.encode("response", manifest, outputs, seq_id=container.seq_id)

    def stream(self, session_id, body):
        """Session `session_id` and the request frames of `body`, checked, or None where there
        is no such session. Their answers are [`Service.answers`]."""
        with self.lock:
            session = self.sessions.get(session_id)
        if session is None:
            return None
        frames = kpb2.split(body, "request")
        if not frames:
            raise kpb2.Kpb2Error("a stream request carries at least one frame")
        if len(frames) > session.opened["chunk_frames"]:
            raise kpb2.Kpb2Error(f"a stream request carries at most {session.opened['chunk_frames']} frames")
        return session, frames

    def answers(self, session_id, session, frames):
        """The response frame to each of `frames`, each made as the one before it is sent on,
        every frame's delta taken first. The caller holds `session.lock` until the last."""
        for container, stream_c in zip(frames, self.take_deltas(session, frames)):
            answered = self.answer_frame(session, container, stream_c)
            # What a client can watch a session by: each frame, and the continuity it came as.
            print(
                f"posterior session {session_id[:8]} frame {container.seq_id} {container.continuity}",
                file=sys.stderr,
                flush=True,
            )
            yield answered

    def posterior(self, body, model_name):
        """A `.kpb2` file of what the model made of the file `body`, frame by frame."""
        if model_name is None:
            model_name = _ordered_model_names(self.models)[0]
        model = self.models.get(model_name)
        if model is None:
            raise Refused(f"no model `{model_name}` here")
        container = kpb2.parse(body, "file")
        container.verify_hashes()
        manifest = container.manifest
        frames = manifest.get("frames")
        size = manifest.get("size")
        stream_cs = manifest.get("stream_c")
        if not isinstance(stream_cs, list) or len(stream_cs) != frames:
            raise Refused("the file has not one Stream C for each frame")
        state = model.new_state()
        width, height = size
        # The references the file holds, each slice by its SHA-256: what a frame may name.
        held = {kpb2.sha256(data): name
                for reference in container.references() for name, data in reference.items()}
        rgb = []
        confidence = []
        said = []
        for t in range(frames):
            stream_c = stream_cs[t]
            mode = (stream_c.get("policy") or {}).get("mode", "forward")
            if mode not in model.CAPABILITIES["modes"]:
                raise Refused(f"`{model.NAME}` does not do `{mode}`")
            # A file with no reference of its own may name ones sent as slabs, so only a file
            # that holds references is held to them, as `kerf posterior inspect` holds it.
            for reference in (stream_c.get("paired_refs") or []) if held else []:
                for key in ("ref_rgb", "ref_canonical_xyz", "ref_mask"):
                    sha256 = reference.get(key)
                    if sha256 is None and key == "ref_mask":
                        continue
                    if held.get(sha256) != key or reference.get("size") != size:
                        raise Refused(f"frame {t} names the `{key}` {sha256}, and the file holds none: "
                                      f"a file holds the references its frames name, each {width}×{height}")
            tensors = {}
            for entry in container.entries:
                if entry["shape"][1:3] != [height, width]:
                    raise Refused(f"`{entry['name']}` is not of {width}×{height}")
                if kpb2.SPEC.get(entry["name"], {}).get("stream") == "reference":
                    # One slice a reference, not one a frame: named by the frame's Stream C.
                    continue
                one = dict(entry, shape=[1] + entry["shape"][1:])
                size_one = kpb2.byte_length(entry["dtype"], one["shape"])
                tensors[entry["name"]] = (one, container.data(entry["name"])[t * size_one:(t + 1) * size_one])
            started = time.perf_counter()
            outputs, rms, extra = model.step(state, stream_c, stream_c["clock"]["continuity"], size, tensors)
            rgb.append(outputs[0]["data"])
            confidence.append(outputs[1]["data"])
            said.append({
                "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3),
                "observed_consistency_rms": rms,
                "extra": extra,
            })
        out = {
            "frames": frames,
            "size": size,
            "stream_c": stream_cs,
            "extra": {"model": model.NAME, "frames": said},
        }
        return kpb2.encode("file", out, [
            {"name": "hdr_linear_rgb", "dtype": "f16", "shape": [frames, height, width, 3], "data": b"".join(rgb)},
            {"name": "confidence", "dtype": "f16", "shape": [frames, height, width, 1], "data": b"".join(confidence)},
        ])


def _send(handler, status, body=b"", content_type=None):
    handler.send_response(status)
    handler.send_header(VERSION_HEADER, str(POSTERIOR_VERSION))
    if content_type:
        handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    if handler.command != "HEAD":
        handler.wfile.write(body)


def _send_each(handler, frames):
    """Answer with `frames`, each sent as soon as it is made: one HTTP chunk a frame. A client
    hands each on as it comes, the containers being self-delimiting; one that reads the answer
    whole reads the same bytes."""
    handler.send_response(200)
    handler.send_header(VERSION_HEADER, str(POSTERIOR_VERSION))
    handler.send_header("Content-Type", FRAMES_CONTENT_TYPE)
    handler.send_header("Transfer-Encoding", "chunked")
    handler.end_headers()
    for frame in frames:
        handler.wfile.write(b"%x\r\n" % len(frame) + frame + b"\r\n")
        handler.wfile.flush()
    handler.wfile.write(b"0\r\n\r\n")
    handler.wfile.flush()


def _json(handler, status, value):
    _send(handler, status, json.dumps(value).encode("utf-8"), "application/json")


def _refuse(handler, status, why):
    _json(handler, status, {"error": why})


def _drop_body(handler, refusing):
    """Read the body a request is not answered from and drop it. After a refusal, or where the
    body is more than is read, the connection ends with the answer: what is left of the body is
    never read as the next request."""
    from .server import MAX_JSON_BYTES  # what `drain` reads at most; server imports this module

    raw = handler.headers.get("Content-Length")
    try:
        length = int(raw or 0)
    except ValueError:
        length = -1
    if refusing or not 0 <= length <= MAX_JSON_BYTES:
        handler.close_connection = True
    handler.drain()


def _body(handler, most):
    raw = handler.headers.get("Content-Length")
    try:
        length = int(raw)
    except (TypeError, ValueError):
        handler.close_connection = True
        raise Refused("a body is sent with its Content-Length") from None
    if length < 0 or length > most:
        handler.close_connection = True
        raise Refused(f"a body is at most {most} bytes")
    data = handler.rfile.read(length)
    if len(data) != length:
        handler.close_connection = True
        raise Refused("the body came cut short")
    return data


def handle(handler, service):
    """Answer a request under `/v2`, its key already taken."""
    # An answer's head and body go out as they are written: a frame waits on no ACK.
    try:
        handler.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except (AttributeError, OSError):
        pass
    said = handler.headers.get(VERSION_HEADER)
    if said != str(POSTERIOR_VERSION):
        _drop_body(handler, refusing=True)
        return _refuse(
            handler, 400, f"this server speaks Posterior v{POSTERIOR_VERSION}: send {VERSION_HEADER}: {POSTERIOR_VERSION}"
        )
    parsed = urllib.parse.urlsplit(handler.path)
    path, method = parsed.path, handler.command
    try:
        if path == "/v2/capabilities" and method == "GET":
            return _json(handler, 200, capabilities(service.models))
        found = SLAB_PATH.match(path)
        if found:
            sha256 = found.group(1)
            if not SHA256.match(sha256):
                _drop_body(handler, refusing=True)
                return _refuse(handler, 404, "a slab is named by its SHA-256 in lowercase hex")
            if method == "HEAD":
                return _send(handler, 200 if service.has_slab(sha256) else 404)
            if method == "GET":
                if not service.has_slab(sha256):
                    return _refuse(handler, 404, "no such slab")
                return _send(handler, 200, service.read_slab(sha256), "application/octet-stream")
            if method == "PUT":
                data = _body(handler, MAX_REQUEST_BYTES)
                if hashlib.sha256(data).hexdigest() != sha256:
                    return _refuse(handler, 400, "the slab sent is not the one its SHA-256 names")
                receiving = os.path.join(service.work, f"slab-{uuid.uuid4().hex}")
                with open(receiving, "wb") as file:
                    file.write(data)
                os.replace(receiving, service.slab(sha256))
                return _json(handler, 201, {"sha256": sha256})
        if path == "/v2/sessions" and method == "POST":
            try:
                asked = json.loads(_body(handler, kpb2.MAX_MANIFEST_LEN) or b"null")
            except ValueError:
                return _refuse(handler, 400, "a session is asked as JSON")
            return _json(handler, 201, service.open(asked))
        found = SESSION_PATH.match(path)
        if found and method == "DELETE":
            _drop_body(handler, refusing=False)
            closed = service.close(found.group(1))
            if closed is None:
                return _refuse(handler, 404, "no such session")
            return _json(handler, 200, closed)
        found = STREAM_PATH.match(path)
        if found and method == "POST":
            body = _body(handler, MAX_REQUEST_BYTES)
            try:
                asked = service.stream(found.group(1), body)
            except kpb2.Kpb2Error as why:
                return _refuse(handler, 400, f"the frames are not Posterior v2 frames: {why}")
            if asked is None:
                return _refuse(handler, 404, "no such session")
            session, frames = asked
            with session.lock:
                return _send_each(handler, service.answers(found.group(1), session, frames))
        if path == "/v2/posterior" and method == "POST":
            body = _body(handler, MAX_REQUEST_BYTES)
            model = urllib.parse.parse_qs(parsed.query).get("model", [None])[0]
            try:
                answered = service.posterior(body, model)
            except kpb2.Kpb2Error as why:
                return _refuse(handler, 400, f"the file is not a .kpb2 file: {why}")
            return _send(handler, 200, answered, KPB2_CONTENT_TYPE)
    except Refused as why:
        return _refuse(handler, 400, str(why))
    except (AttributeError, KeyError, TypeError, ValueError, IndexError) as why:
        return _refuse(handler, 400, f"the request is not one Posterior v2 reads: {why!r}")
    _drop_body(handler, refusing=True)
    return _refuse(handler, 404, "no such path in Posterior v2")
