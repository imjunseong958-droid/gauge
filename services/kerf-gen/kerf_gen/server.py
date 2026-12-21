"""The Kerf generation API, version 1, over HTTP: the standard library's server, every request
checked for a key, the files a request names kept by their SHA-256, and one worker that runs the
requests in turn. Posterior v2, under `/v2`, is served beside it with the same keys
(`posterior_v2`).
"""
import hashlib
import http.server
import json
import os
import re
import selectors
import shutil
import socket
import sys
import threading
import time
import traceback
import urllib.parse
import uuid

from . import jobs as jobs_module
from . import posterior_v2
from .keys import Keys
from .models import Stopped

REQUEST_VERSION = 1
# The version of the Kerf generation API this server speaks, which `GET /v1` answers.
API_VERSION = 1
SHA256 = re.compile(r"^[0-9a-f]{64}$")
FILE_PATH = re.compile(r"^/v1/files/([^/]+)$")
GENERATION_PATH = re.compile(r"^/v1/generations/([0-9a-f]+)$")
CANCEL_PATH = re.compile(r"^/v1/generations/([0-9a-f]+)/cancel$")
# Cap JSON request bodies to prevent OOM DoS.
MAX_JSON_BYTES = 16 * 1024 * 1024
# Cap PUT file uploads to prevent disk exhaustion on malformed/abusive Content-Length headers.
MAX_FILE_BYTES = 2 * 1024 * 1024 * 1024


class _PayloadTooLarge(ValueError):
    """Raised when an HTTP JSON body exceeds `MAX_JSON_BYTES`."""


# What a request's `out` may be called: a name, whose extension says what file is wanted.
OUT_NAME = re.compile(r"\A[A-Za-z0-9._-]{1,200}\Z")


def api_info():
    """What `GET /v1` answers: the API version it speaks, and what it serves beyond models,
    files and generations."""
    return {"api": API_VERSION, "serves": ["preview"]}


def created(job_id):
    """What `POST /v1/generations` answers."""
    return {"id": job_id}


def refusal(why):
    """What a refused request answers, with its status."""
    return {"error": why}


def listing(models):
    """What `GET /v1/models` answers of `models`, by name."""
    return {"models": [dict(name=name, **model.SPEC) for name, model in sorted(models.items())]}


class Store:
    """The files sent and made, each kept by the SHA-256 of its bytes."""

    def __init__(self, data):
        self.folder = os.path.join(data, "files")
        self.work = os.path.join(data, "work")
        os.makedirs(self.folder, exist_ok=True)
        os.makedirs(self.work, exist_ok=True)

    def path(self, sha256):
        return os.path.join(self.folder, sha256)

    def has(self, sha256):
        return os.path.isfile(self.path(sha256))

    def keep(self, path):
        """Keep the file at `path`, moving it in, and give back its SHA-256."""
        digest = hashlib.sha256()
        with open(path, "rb") as file:
            for block in iter(lambda: file.read(1 << 16), b""):
                digest.update(block)
        sha256 = digest.hexdigest()
        os.replace(path, self.path(sha256))
        return sha256


def files_of(request):
    """Every file `request` names, as the API's GenerateRequest names them."""
    named = []
    if request.get("guide") is not None:
        named.append(request["guide"])
    named.extend((request.get("guides") or {}).values())
    for key in ("first", "last"):
        if request.get(key) is not None:
            named.append(request[key])
    named.extend(request.get("references") or [])
    named.extend(region["mask"] for region in request.get("regions") or [])
    return named


def with_paths(request, store):
    """`request` with each file it names, a SHA-256, as where that file is here."""
    here = dict(request)
    path = store.path
    if here.get("guide") is not None:
        here["guide"] = path(here["guide"])
    here["guides"] = {name: path(sha) for name, sha in (here.get("guides") or {}).items()}
    for key in ("first", "last"):
        if here.get(key) is not None:
            here[key] = path(here[key])
    here["references"] = [path(sha) for sha in here.get("references") or []]
    here["regions"] = [
        {"prompt": region["prompt"], "mask": path(region["mask"])}
        for region in here.get("regions") or []
    ]
    return here


def refuse_request(request, models, store):
    """Why `request` cannot be asked, or None where it can."""
    if not isinstance(request, dict):
        return "a request is a JSON object"
    if request.get("kerf-request") != REQUEST_VERSION:
        return f"this server reads requests of version {REQUEST_VERSION}"
    if request.get("model") not in models:
        return f"no model `{request.get('model')}` here: the models are {', '.join(sorted(models))}"
    out = request.get("out")
    if not isinstance(out, str) or out in (".", "..") or not OUT_NAME.match(out):
        return "`out` is a file's name, such as out.mp4"
    try:
        named = files_of(request)
    except (AttributeError, KeyError, TypeError):
        return "the files a request names are SHA-256s, where the API says"
    for sha256 in named:
        if not isinstance(sha256, str) or not SHA256.match(sha256):
            return f"`{sha256}` is not a SHA-256 in lowercase hex"
        if not store.has(sha256):
            return f"no file {sha256} has been sent: PUT /v1/files/{sha256} first"
    return None


class _JobMeta:
    """Thread-safe sidecar metadata attached to a completed job before terminal state publish."""

    def __init__(self, max_items=1000):
        self._lock = threading.Lock()
        self._items = {}
        self._order = []
        self._max_items = max(1, int(max_items))

    def set(self, job_id, meta):
        with self._lock:
            if job_id not in self._items:
                self._order.append(job_id)
            self._items[job_id] = dict(meta)
            while len(self._order) > self._max_items:
                oldest = self._order.pop(0)
                self._items.pop(oldest, None)

    def get(self, job_id):
        with self._lock:
            item = self._items.get(job_id)
            return None if item is None else dict(item)


def _persist_prompt_sidecar(store, out):
    """Persist `{out}.prompt.json` in `store` before temporary workdir cleanup.

    Returns `{"prompt_id": <sha256>, "prompt_meta": <parsed_json>}` (omitting `prompt_meta`
    if the sidecar is not valid JSON), or `None` when no non-empty sidecar was emitted.
    """
    sidecar = f"{out}.prompt.json"
    if not os.path.isfile(sidecar) or os.path.getsize(sidecar) == 0:
        return None
    prompt_meta = None
    try:
        with open(sidecar, "r", encoding="utf-8") as file:
            prompt_meta = json.load(file)
    except (OSError, ValueError):
        prompt_meta = None
    prompt_id = store.keep(sidecar)
    info = {"prompt_id": prompt_id}
    if prompt_meta is not None:
        info["prompt_meta"] = prompt_meta
    return info


class Worker(threading.Thread):
    """Runs the requests one at a time, as they came."""

    def __init__(self, jobs, models, store, gpu_lock, job_meta=None):
        super().__init__(daemon=True, name="kerf-gen worker")
        self.jobs = jobs
        self.models = models
        self.store = store
        self.gpu_lock = gpu_lock
        self.job_meta = _JobMeta() if job_meta is None else job_meta
        self.stopping = threading.Event()

    def run(self):
        while not self.stopping.is_set():
            job = self.jobs.take(timeout=0.2)
            if job is not None:
                self.run_job(job)

    def run_job(self, job):
        request = job.request
        model = self.models[request["model"]]
        folder = os.path.join(self.store.work, job.id)
        os.makedirs(folder, exist_ok=True)
        out = os.path.join(folder, request["out"])
        try:
            with self.gpu_lock:
                model.generate(
                    with_paths(request, self.store),
                    out,
                    lambda progress=None, line=None: self.jobs.progress(job.id, progress, line),
                    job.stop.is_set,
                )
            if job.stop.is_set():
                raise Stopped()
            if not os.path.isfile(out) or os.path.getsize(out) == 0:
                raise RuntimeError("the model ended and wrote nothing")
            out_sha = self.store.keep(out)
            sidecar_info = _persist_prompt_sidecar(self.store, out)
            if sidecar_info is not None:
                # Publish sidecar metadata before transitioning the job to DONE so concurrent
                # readers never observe a terminal response missing sidecar fields.
                self.job_meta.set(job.id, sidecar_info)
            self.jobs.done(job.id, out_sha)
        except Stopped:
            self.jobs.cancelled(job.id)
        except Exception as error:  # A model's failure is the request's, not the server's.
            traceback.print_exc()
            self.jobs.failed(job.id, error)
        finally:
            shutil.rmtree(folder, ignore_errors=True)


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "kerf-gen/1"

    # Set on the class the server makes for itself.
    keys = None
    jobs = None
    models = None
    store = None
    gpu_lock = None
    job_meta = None
    posterior = None

    def _job_state(self, job_id, state):
        if state is None:
            return None
        if state.get("state") == jobs_module.DONE and self.job_meta is not None:
            extra = self.job_meta.get(job_id)
            if extra:
                merged = dict(state)
                merged.update(extra)
                return merged
        return state

    def log_message(self, form, *args):
        # To stderr, as the standard library's server logs: stdout says only where it listens.
        # The key is in a header, never in a line logged.
        print(f"{self.address_string()} {form % args}", file=sys.stderr, flush=True)

    def answer(self, status, body=None):
        data = b"" if body is None else json.dumps(body).encode("utf-8")
        self.send_response(status)
        if body is not None:
            self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def refuse(self, status, why):
        self.answer(status, refusal(why))

    def allowed(self):
        said = self.headers.get("Authorization", "")
        if said.startswith("Bearer ") and self.keys.takes(said[len("Bearer "):].strip()):
            return True
        # What a request sends is read, so the connection stays in step for the next.
        self.drain()
        self.refuse(401, "this server takes an API key: Authorization: Bearer <key>")
        return False

    def is_posterior(self):
        """Whether the request is of Posterior v2, under `/v2`."""
        path = self.path.split("?", 1)[0]
        return path == "/v2" or path.startswith("/v2/")

    def drain(self):
        raw = self.headers.get("Content-Length")
        try:
            left = int(raw or 0)
        except ValueError:
            return
        left = max(0, min(left, MAX_JSON_BYTES))
        while left > 0:
            block = self.rfile.read(min(left, 1 << 16))
            if not block:
                break
            left -= len(block)

    def body_json(self):
        raw = self.headers.get("Content-Length")
        try:
            length = int(raw or 0)
        except ValueError:
            raise ValueError("invalid Content-Length")
        if length < 0:
            raise ValueError("negative Content-Length")
        if length > MAX_JSON_BYTES:
            self.drain()
            raise _PayloadTooLarge(f"request body exceeds {MAX_JSON_BYTES} bytes")
        return json.loads(self.rfile.read(length) or b"null")

    def do_GET(self):
        if not self.allowed():
            return
        if self.is_posterior():
            return posterior_v2.handle(self, self.posterior)
        if self.path == "/v1":
            return self.answer(200, api_info())
        if self.path == "/v1/models":
            return self.answer(200, listing(self.models))
        found = FILE_PATH.match(self.path)
        if found:
            return self.send_file(found.group(1))
        found = GENERATION_PATH.match(self.path)
        if found:
            job_id = found.group(1)
            state = self._job_state(job_id, self.jobs.state(job_id))
            if state is None:
                return self.refuse(404, "no such request")
            return self.answer(200, state)
        self.refuse(404, "no such path in the Kerf generation API, version 1")

    def do_HEAD(self):
        if not self.allowed():
            return
        if self.is_posterior():
            return posterior_v2.handle(self, self.posterior)
        found = FILE_PATH.match(self.path)
        if not found or not SHA256.match(found.group(1)):
            return self.answer(404)
        self.answer(200 if self.store.has(found.group(1)) else 404)

    def do_PUT(self):
        if not self.allowed():
            return
        if self.is_posterior():
            return posterior_v2.handle(self, self.posterior)
        found = FILE_PATH.match(self.path)
        if not found or not SHA256.match(found.group(1)):
            self.drain()
            return self.refuse(404, "a file is sent to /v1/files/<its SHA-256>")
        sha256 = found.group(1)
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return self.refuse(411, "a file is sent with its Content-Length")
        try:
            length = int(raw_len)
        except ValueError:
            return self.refuse(400, "invalid Content-Length")
        if length < 0:
            return self.refuse(400, "negative Content-Length")
        if length > MAX_FILE_BYTES:
            return self.refuse(413, f"file upload exceeds {MAX_FILE_BYTES} bytes")
        receiving = os.path.join(self.store.work, f"receiving-{uuid.uuid4().hex}")
        digest = hashlib.sha256()
        moved = False
        try:
            with open(receiving, "wb") as file:
                left = length
                while left > 0:
                    block = self.rfile.read(min(left, 1 << 16))
                    if not block:
                        break
                    digest.update(block)
                    file.write(block)
                    left -= len(block)
            if digest.hexdigest() != sha256:
                return self.refuse(400, "the file sent is not the one its SHA-256 names")
            os.replace(receiving, self.store.path(sha256))
            moved = True
        finally:
            if not moved and os.path.exists(receiving):
                try:
                    os.remove(receiving)
                except OSError:
                    pass
        self.answer(201, {"sha256": sha256})

    def do_POST(self):
        if not self.allowed():
            return
        if self.is_posterior():
            return posterior_v2.handle(self, self.posterior)
        if self.path == "/v1/generations":
            try:
                request = self.body_json()
            except _PayloadTooLarge as err:
                return self.refuse(413, str(err))
            except ValueError:
                return self.refuse(400, "a request is JSON")
            why = refuse_request(request, self.models, self.store)
            if why:
                return self.refuse(400, why)
            return self.answer(201, created(self.jobs.submit(request)))
        if self.path == "/v1/preview":
            try:
                request = self.body_json()
            except _PayloadTooLarge as err:
                return self.refuse(413, str(err))
            except ValueError:
                return self.refuse(400, "a request is JSON")
            why = refuse_request(request, self.models, self.store)
            if why:
                return self.refuse(400, why)
            return self.run_preview(request)
        found = CANCEL_PATH.match(self.path)
        if found:
            self.drain()
            job_id = found.group(1)
            state = self._job_state(job_id, self.jobs.cancel(job_id))
            if state is None:
                return self.refuse(404, "no such request")
            return self.answer(200, state)
        self.drain()
        self.refuse(404, "no such path in the Kerf generation API, version 1")

    def do_DELETE(self):
        if not self.allowed():
            return
        if self.is_posterior():
            return posterior_v2.handle(self, self.posterior)
        self.drain()
        self.refuse(404, "no such path in the Kerf generation API, version 1")

    def _client_disconnected(self):
        conn = getattr(self, "connection", None)
        if conn is None:
            return False
        try:
            if conn.fileno() < 0:
                return True
            with selectors.DefaultSelector() as sel:
                sel.register(conn, selectors.EVENT_READ)
                events = sel.select(timeout=0.0)
            if not events:
                return False
            peek_flags = socket.MSG_PEEK | getattr(socket, "MSG_DONTWAIT", 0)
            if peek_flags == socket.MSG_PEEK:
                prev_timeout = conn.gettimeout()
                try:
                    conn.settimeout(0.0)
                    peek = conn.recv(1, peek_flags)
                finally:
                    conn.settimeout(prev_timeout)
            else:
                peek = conn.recv(1, peek_flags)
            return len(peek) == 0
        except (BlockingIOError, TimeoutError):
            return False
        except (OSError, ValueError):
            return True

    def run_preview(self, request):
        """Synchronous low-latency neural preview path bypassing batch job queue polling."""
        req = dict(request)
        more = dict(req.get("more") or {})
        more.setdefault("preview", True)
        req["more"] = more
        model = self.models[req["model"]]
        folder = os.path.join(self.store.work, f"preview-{uuid.uuid4().hex}")
        os.makedirs(folder, exist_ok=True)
        out = os.path.join(folder, req["out"])
        started = time.perf_counter()
        try:
            stats = None
            with self.gpu_lock:
                if self._client_disconnected():
                    raise Stopped()
                model.generate(
                    with_paths(req, self.store),
                    out,
                    lambda progress=None, line=None: None,
                    self._client_disconnected,
                )
                if self._client_disconnected():
                    raise Stopped()
                if hasattr(model, "last_stats"):
                    stats = model.last_stats()
            if not os.path.isfile(out) or os.path.getsize(out) == 0:
                return self.refuse(500, "the model ended and wrote nothing")
            sha256 = self.store.keep(out)
            sidecar_info = _persist_prompt_sidecar(self.store, out)
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
            payload = {"out": sha256, "elapsed_ms": elapsed_ms}
            if stats:
                payload["stats"] = stats
            if sidecar_info is not None:
                payload.update(sidecar_info)
            return self.answer(200, payload)
        except Stopped:
            self.close_connection = True
            return self.refuse(499, "preview cancelled")
        except Exception as error:
            traceback.print_exc()
            return self.refuse(500, str(error))
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def send_file(self, sha256):
        if not SHA256.match(sha256) or not self.store.has(sha256):
            return self.refuse(404, "no such file")
        path = self.store.path(sha256)
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(os.path.getsize(path)))
        self.end_headers()
        with open(path, "rb") as file:
            shutil.copyfileobj(file, self.wfile, 1 << 16)


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # A client that closes a connection it kept open is no error of the server's.
        if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


def make_server(data, listen, models):
    """A server for the data folder `data`, at `listen` (`host:port`), running `models` (by
    name), its worker started. A port of 0 is one the system picks."""
    host, _, port = listen.rpartition(":")
    keys = Keys(data)
    jobs = jobs_module.Jobs()
    store = Store(data)
    gpu_lock = threading.Lock()
    job_meta = _JobMeta()
    handler = type(
        "Bound",
        (Handler,),
        {
            "keys": keys,
            "jobs": jobs,
            "models": models,
            "store": store,
            "gpu_lock": gpu_lock,
            "job_meta": job_meta,
            "posterior": posterior_v2.Service(data),
        },
    )
    server = Server((host or "127.0.0.1", int(port)), handler)
    worker = Worker(jobs, models, store, gpu_lock, job_meta=job_meta)
    worker.start()
    server.worker = worker
    return server
