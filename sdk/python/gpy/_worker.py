"""Persistent NDJSON local IPC client for `gauge worker` (zero external dependencies).

Connection priority:
  1. `GAUGE_WORKER_ENDPOINT` environment variable (Unix domain socket or Windows named pipe),
     typically provided by `gauge-mcp` so sandboxed Python scripts reuse its warm Phase 3 caches
     (`SharedFootage`, `CompiledWorldsheet::compile_cached`, `QcCache`, `PREVIEW_FRAME_CACHE`).
  2. Lazily spawned per-project `gauge --dir <proj> worker --stdio` subprocess, reused until
     process exit with 1 automatic restart on unexpected crash.
  3. Disabled (`GAUGE_NO_WORKER=1` or `GAUGE_WORKER=0`) or unreachable -> raises
     `WorkerUnavailable` so callers transparently fall back to the existing one-shot CLI.
"""

from __future__ import annotations

import atexit
import contextlib
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from .contract import GaugeError

WORKER_ENDPOINT_ENV = "GAUGE_WORKER_ENDPOINT"
_MAX_STATELESS_STDIO_WORKERS = 16

_RELEVANT_ENV_KEYS = (
    "GAUGE_ACTING_AS",
    "GAUGE_ACTING_IN",
    "GAUGE_AGENT",
    "GAUGE_AGENT_PERMISSIONS",
    "GAUGE_AGENT_RUN_SCRIPTS",
    "GAUGE_GENERATION",
    "GAUGE_GPU",
    "GAUGE_PROJECT_DIR",
    "GAUGE_RUNTIME_DIR",
    "GAUGE_SECRETS",
    "GAUGED_BIN",
)

_TRANSPORT_RUNTIME_CODES = frozenset({
    "IPC_CONNECT_ERROR",
    "IPC_ERROR",
    "IPC_TIMEOUT",
    "RUNTIME_UNAVAILABLE",
})


class WorkerUnavailable(RuntimeError):
    """Transport or startup failure indicating the caller should fall back to one-shot CLI."""


def worker_disabled() -> bool:
    """Return True when the user/test explicitly opted out of persistent workers."""
    no_worker = os.environ.get("GAUGE_NO_WORKER", "").strip().lower()
    if no_worker in ("1", "true", "yes", "on"):
        return True
    if os.environ.get("GAUGE_WORKER", "1").strip() == "0":
        return True
    return False


def _normalize_endpoint(raw: str) -> str:
    text = raw.strip()
    if text.startswith("unix://"):
        return text[len("unix://") :]
    if text.startswith("unix:"):
        return text[len("unix:") :]
    return text


def _canonical_dir(path: str | Path) -> str:
    try:
        return str(Path(path).resolve())
    except OSError:
        return str(Path(path).absolute())


def _env_fingerprint() -> tuple[tuple[str, str | None], ...]:
    return tuple((k, os.environ.get(k)) for k in _RELEVANT_ENV_KEYS)


def _gauge_error_from_payload(method: str, error: dict[str, Any]) -> GaugeError:
    code = str(error.get("code") or "FAILED")
    message = str(error.get("message") or f"gauge worker `{method}` failed")
    details = error.get("details") if isinstance(error.get("details"), dict) else {}
    runtime_code = details.get("runtimeCode")
    if isinstance(runtime_code, str) and runtime_code:
        effective_code = runtime_code
    else:
        effective_code = code
    unreachable = bool(details.get("unreachable")) or effective_code in _TRANSPORT_RUNTIME_CODES
    expected_rev = details.get("expectedRevision")
    actual_rev = details.get("actualRevision")
    return GaugeError(
        f"`gauge worker {method}` failed ({effective_code}):\n{message}",
        code=effective_code,
        message=message,
        engine_unreachable=unreachable,
        expected_revision=int(expected_rev) if isinstance(expected_rev, int) else None,
        actual_revision=int(actual_rev) if isinstance(actual_rev, int) else None,
    )


class _UnixTransport:
    def __init__(self, path: str) -> None:
        if not hasattr(socket, "AF_UNIX"):
            raise WorkerUnavailable("AF_UNIX sockets are unavailable on this platform")
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.connect(path)
        except OSError as exc:
            sock.close()
            raise WorkerUnavailable(f"failed to connect to worker socket {path}: {exc}") from exc
        self._sock: socket.socket | None = sock
        self._rfile: Any = sock.makefile("rb")

    def send_and_recv(self, payload: bytes) -> bytes:
        if self._sock is None or self._rfile is None:
            raise WorkerUnavailable("worker socket is closed")
        try:
            self._sock.sendall(payload)
            line = self._rfile.readline()
        except OSError as exc:
            raise WorkerUnavailable(f"worker socket I/O failed: {exc}") from exc
        if not line:
            raise WorkerUnavailable("worker socket closed before answering")
        return line

    def is_alive(self) -> bool:
        return self._sock is not None

    def close(self, *, send_shutdown: bool = False) -> None:
        del send_shutdown  # Endpoint sockets are host-managed; never send global shutdown.
        self.drop()

    def drop(self) -> None:
        rfile, self._rfile = self._rfile, None
        sock, self._sock = self._sock, None
        if rfile is not None:
            with contextlib.suppress(OSError):
                rfile.close()
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.close()


class _NamedPipeTransport:
    """Stdlib-only Windows Named Pipe transport (`\\\\.\\pipe\\...`)."""

    def __init__(self, pipe_name: str) -> None:
        handle = None
        last_err: OSError | None = None
        for _ in range(25):
            try:
                handle = open(pipe_name, "r+b", buffering=0)
                break
            except OSError as exc:
                last_err = exc
                # ERROR_PIPE_BUSY (231): wait briefly for server to mint next instance.
                if getattr(exc, "winerror", None) == 231:
                    time.sleep(0.005)
                    continue
                break
        if handle is None:
            raise WorkerUnavailable(
                f"failed to open worker named pipe {pipe_name}: {last_err}"
            ) from last_err
        self._pipe: Any = handle
        self._buf = bytearray()

    def send_and_recv(self, payload: bytes) -> bytes:
        if self._pipe is None:
            raise WorkerUnavailable("worker named pipe is closed")
        try:
            self._pipe.write(payload)
            self._pipe.flush()
            while True:
                nl = self._buf.find(b"\n")
                if nl != -1:
                    line = bytes(self._buf[: nl + 1])
                    del self._buf[: nl + 1]
                    return line
                chunk = self._pipe.read(4096)
                if not chunk:
                    if self._buf:
                        line = bytes(self._buf)
                        self._buf.clear()
                        return line
                    raise WorkerUnavailable("worker named pipe closed before answering")
                self._buf.extend(chunk)
        except OSError as exc:
            raise WorkerUnavailable(f"worker named pipe I/O failed: {exc}") from exc

    def is_alive(self) -> bool:
        return self._pipe is not None

    def close(self, *, send_shutdown: bool = False) -> None:
        del send_shutdown
        self.drop()

    def drop(self) -> None:
        pipe, self._pipe = self._pipe, None
        self._buf.clear()
        if pipe is not None:
            with contextlib.suppress(OSError):
                pipe.close()


class _StdioTransport:
    """Persistent `gauge --dir <proj> worker --stdio` child process transport."""

    def __init__(self, gauge_bin: str, project_dir: str, gauged_bin: str | None) -> None:
        cmd = [gauge_bin, "--dir", project_dir]
        if gauged_bin:
            cmd.extend(["--gauged", gauged_bin])
        cmd.extend(["worker", "--stdio"])
        try:
            self._proc: subprocess.Popen[bytes] | None = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            raise WorkerUnavailable(f"failed to spawn `gauge worker --stdio`: {exc}") from exc

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def send_and_recv(self, payload: bytes) -> bytes:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.stdout is None:
            raise WorkerUnavailable("worker process is closed")
        if proc.poll() is not None:
            raise WorkerUnavailable(f"worker process exited (code {proc.returncode})")
        try:
            proc.stdin.write(payload)
            proc.stdin.flush()
            line = proc.stdout.readline()
        except (OSError, ValueError) as exc:
            raise WorkerUnavailable(f"worker stdio I/O failed: {exc}") from exc
        if not line:
            code = proc.poll()
            raise WorkerUnavailable(f"worker process ended before answering (code {code})")
        return line

    def close(self, *, send_shutdown: bool = True) -> None:
        proc = self._proc
        if proc is None:
            return
        if send_shutdown and proc.poll() is None and proc.stdin is not None:
            with contextlib.suppress(OSError, ValueError):
                proc.stdin.write(b'{"id":0,"method":"shutdown"}\n')
                proc.stdin.flush()
        self.drop()
        with contextlib.suppress(OSError):
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)

    def drop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        for stream in (proc.stdin, proc.stdout):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()


class WorkerClient:
    """Thread-safe persistent NDJSON IPC client for a single project worker or endpoint."""

    def __init__(
        self,
        *,
        endpoint: str | None = None,
        gauge_bin: str | None = None,
        project_dir: str | None = None,
        gauged_bin: str | None = None,
    ) -> None:
        if endpoint is None and (gauge_bin is None or project_dir is None):
            raise ValueError("WorkerClient requires either `endpoint` or (`gauge_bin`, `project_dir`)")
        self._endpoint = _normalize_endpoint(endpoint) if endpoint is not None else None
        self._gauge_bin = gauge_bin
        self._project_dir = _canonical_dir(project_dir) if project_dir is not None else None
        self._gauged_bin = gauged_bin
        self._lock = threading.Lock()
        self._next_id = 1
        self._transport: _UnixTransport | _NamedPipeTransport | _StdioTransport | None = None
        self._remote_dir: str | None = None
        self._remote_pid: int | None = None
        self._has_stateful_sessions: bool = False

    @property
    def is_endpoint(self) -> bool:
        return self._endpoint is not None

    @property
    def endpoint(self) -> str | None:
        return self._endpoint

    @property
    def project_dir(self) -> str | None:
        return self._remote_dir or self._project_dir

    @property
    def remote_pid(self) -> int | None:
        return self._remote_pid

    def _open_transport(self) -> _UnixTransport | _NamedPipeTransport | _StdioTransport:
        if self._endpoint is not None:
            if sys.platform == "win32" and self._endpoint.startswith("\\\\.\\pipe\\"):
                return _NamedPipeTransport(self._endpoint)
            return _UnixTransport(self._endpoint)
        assert self._gauge_bin is not None and self._project_dir is not None
        return _StdioTransport(self._gauge_bin, self._project_dir, self._gauged_bin)

    def _reset_transport_locked(self) -> None:
        transport, self._transport = self._transport, None
        if transport is not None:
            transport.close(send_shutdown=False)

    def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Send one NDJSON request and return its decoded `result` dict.

        Automatically restarts/reconnects once on worker crash or broken pipe.
        Raises `GaugeError` for engine/tool errors and `WorkerUnavailable` for transport failures.
        """
        with self._lock:
            last_err: WorkerUnavailable | None = None
            for attempt in range(2):
                if self._transport is None or not self._transport.is_alive():
                    self._reset_transport_locked()
                    try:
                        self._transport = self._open_transport()
                    except WorkerUnavailable as exc:
                        last_err = exc
                        if attempt == 0 and self._endpoint is None:
                            continue
                        raise
                req_id = self._next_id
                self._next_id += 1
                envelope: dict[str, Any] = {"id": req_id, "method": method}
                if params:
                    envelope["params"] = params
                try:
                    raw = (json.dumps(envelope, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
                        "utf-8"
                    )
                except (TypeError, ValueError, UnicodeError) as exc:
                    raise WorkerUnavailable(f"could not encode worker request: {exc}") from exc
                try:
                    reply_bytes = self._transport.send_and_recv(raw)
                except WorkerUnavailable as exc:
                    last_err = exc
                    self._reset_transport_locked()
                    if attempt == 0:
                        continue
                    raise
                try:
                    reply = json.loads(reply_bytes.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    last_err = WorkerUnavailable(f"malformed worker JSON response: {exc}")
                    self._reset_transport_locked()
                    if attempt == 0:
                        continue
                    raise last_err from exc
                if not isinstance(reply, dict):
                    last_err = WorkerUnavailable("worker response was not a JSON object")
                    self._reset_transport_locked()
                    if attempt == 0:
                        continue
                    raise last_err
                if reply.get("ok") is True:
                    result = reply.get("result")
                    if method in (
                        "env.create",
                        "env.create_from_world",
                        "env.vec_create",
                        "env.vec_create_from_world",
                    ):
                        self._has_stateful_sessions = True
                    if method == "ping" and isinstance(result, dict):
                        if isinstance(result.get("dir"), str):
                            self._remote_dir = _canonical_dir(result["dir"])
                        if isinstance(result.get("pid"), int):
                            self._remote_pid = result["pid"]
                    return result if isinstance(result, dict) else {"value": result}
                err_obj = reply.get("error")
                if not isinstance(err_obj, dict):
                    err_obj = {"code": "FAILED", "message": str(reply)}
                raise _gauge_error_from_payload(method, err_obj)
            raise last_err or WorkerUnavailable("worker request failed")

    def ping(self) -> dict[str, Any]:
        return self.call("ping")

    def env_create_from_world(
        self,
        doc: str,
        *,
        sequence: str | None = None,
        name: str | None = None,
        seed: int = 0,
        render_aovs: bool = False,
        action_mode: str | dict[str, Any] = "torque",
        metres_per_frame_height: float | None = None,
        randomization: dict[str, Any] | None = None,
        geode: str = "auto",
        glint: str = "off",
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "doc": str(doc),
            "seed": int(seed),
            "render_aovs": bool(render_aovs),
            "action_mode": action_mode,
            "geode": str(geode),
            "glint": str(glint),
        }
        if sequence is not None:
            params["sequence"] = str(sequence)
        if name is not None:
            params["name"] = str(name)
        if metres_per_frame_height is not None:
            params["metres_per_frame_height"] = float(metres_per_frame_height)
        if randomization is not None:
            params["randomization"] = dict(randomization)
        return self.call("env.create_from_world", params)

    def env_vec_create_from_world(
        self,
        doc: str,
        *,
        num_envs: int = 4,
        sequence: str | None = None,
        name: str | None = None,
        seed: int = 0,
        render_aovs: bool = False,
        action_mode: str | dict[str, Any] = "torque",
        metres_per_frame_height: float | None = None,
        randomization: dict[str, Any] | None = None,
        geode: str = "auto",
        glint: str = "off",
        shm: bool = True,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "doc": str(doc),
            "num_envs": max(1, int(num_envs)),
            "seed": int(seed),
            "render_aovs": bool(render_aovs),
            "action_mode": action_mode,
            "geode": str(geode),
            "glint": str(glint),
            "shm": bool(shm),
        }
        if sequence is not None:
            params["sequence"] = str(sequence)
        if name is not None:
            params["name"] = str(name)
        if metres_per_frame_height is not None:
            params["metres_per_frame_height"] = float(metres_per_frame_height)
        if randomization is not None:
            params["randomization"] = dict(randomization)
        return self.call("env.vec_create_from_world", params)

    def world_optimize(
        self,
        doc: str,
        *,
        targets: dict[str, Any] | None = None,
        params: Any = None,
        regime: str = "auto",
        max_iters: int = 40,
        grad_tol: float = 1e-6,
        domain: str | None = None,
        wrangle: str | None = None,
        graph: dict[str, Any] | None = None,
        usd_out: str | Path | None = None,
        geode: str = "auto",
        glint: str = "off",
        base_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        req: dict[str, Any] = {
            "doc": str(doc),
            "targets": dict(targets) if targets is not None else {},
            "regime": str(regime),
            "max_iters": int(max_iters),
            "grad_tol": float(grad_tol),
            "geode": str(geode),
            "glint": str(glint),
        }
        if params is not None:
            req["params"] = params
        if domain is not None:
            req["domain"] = str(domain)
        if wrangle is not None:
            req["wrangle"] = str(wrangle)
        if graph is not None:
            req["graph"] = dict(graph)
        if usd_out is not None:
            req["usd_out"] = str(Path(usd_out))
        if base_dir is not None:
            req["base_dir"] = str(Path(base_dir).resolve())
        return self.call("world.optimize", req)

    def world_bake(
        self,
        doc: str,
        *,
        out: str | Path | None = None,
        frames: int = 120,
        seed: int = 0,
        sequence: str | None = None,
        name: str | None = None,
        metres_per_frame_height: float | None = None,
        base_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        req: dict[str, Any] = {
            "doc": str(doc),
            "frames": max(1, int(frames)),
            "seed": int(seed),
        }
        if out is not None:
            req["out"] = str(Path(out))
        if sequence is not None:
            req["sequence"] = str(sequence)
        if name is not None:
            req["name"] = str(name)
        if metres_per_frame_height is not None:
            req["metres_per_frame_height"] = float(metres_per_frame_height)
        if base_dir is not None:
            req["base_dir"] = str(Path(base_dir).resolve())
        return self.call("world.bake", req)

    def world_export_dataset(
        self,
        doc: str,
        *,
        out_dir: str | Path,
        episodes: int = 16,
        steps_per_episode: int = 16,
        seed: int = 0,
        sequence: str | None = None,
        name: str | None = None,
        metres_per_frame_height: float | None = None,
        randomization: dict[str, Any] | None = None,
        policy: dict[str, Any] | None = None,
        holdout: dict[str, Any] | None = None,
        action_mode: str | dict[str, Any] | None = None,
        write_exr: bool = False,
        write_gpb2: bool = False,
        write_foley_wav: bool = True,
        geode: str = "auto",
        glint: str = "off",
        base_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        req: dict[str, Any] = {
            "doc": str(doc),
            "out_dir": str(Path(out_dir)),
            "episodes": max(1, int(episodes)),
            "steps_per_episode": max(1, int(steps_per_episode)),
            "seed": int(seed),
            "write_exr": bool(write_exr),
            "write_gpb2": bool(write_gpb2),
            "write_foley_wav": bool(write_foley_wav),
            "geode": str(geode),
            "glint": str(glint),
        }
        if sequence is not None:
            req["sequence"] = str(sequence)
        if name is not None:
            req["name"] = str(name)
        if metres_per_frame_height is not None:
            req["metres_per_frame_height"] = float(metres_per_frame_height)
        if randomization is not None:
            req["randomization"] = dict(randomization)
        if policy is not None:
            req["policy"] = dict(policy)
        if holdout is not None:
            req["holdout"] = dict(holdout)
        if action_mode is not None:
            req["action_mode"] = action_mode
        if base_dir is not None:
            req["base_dir"] = str(Path(base_dir).resolve())
        return self.call("world.export_dataset", req)

    def cli_exec(
        self,
        args: list[str],
        *,
        cwd: str | None = None,
        stdin: str | None = None,
    ) -> dict[str, Any]:
        """Run a direct `gauge` CLI invocation in-process inside the single persistent worker."""
        params: dict[str, Any] = {
            "args": [str(a) for a in args],
            "cwd": str(cwd) if cwd is not None else os.getcwd(),
        }
        if stdin is not None:
            params["stdin"] = stdin
        try:
            return self.call("cli.exec", params)
        except GaugeError as exc:
            # Older endpoints / external `gauge-mcp` socket servers may not expose `cli.exec`.
            if exc.code in ("METHOD_NOT_FOUND", "UNKNOWN_METHOD", "UNKNOWN_TOOL"):
                return {"unsupported": True}
            raise

    @property
    def pid(self) -> int | None:
        """OS PID of the running worker subprocess (or remote PID returned by `ping`)."""
        if self._remote_pid is not None:
            return self._remote_pid
        transport = self._transport
        if isinstance(transport, _StdioTransport) and transport._proc is not None:
            return transport._proc.pid
        return None

    def close(self) -> None:
        with self._lock:
            transport, self._transport = self._transport, None
        if transport is not None:
            transport.close(send_shutdown=not self.is_endpoint)

    def drop(self) -> None:
        transport, self._transport = self._transport, None
        if transport is not None:
            transport.drop()


class _WorkerRegistry:
    """Process-wide cache of persistent `WorkerClient` instances."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._endpoints: dict[str, WorkerClient] = {}
        self._endpoint_dirs: dict[str, str] = {}
        self._stdio: dict[tuple[Any, ...], WorkerClient] = {}
        self._dir_agnostic_keys: set[tuple[Any, ...]] = set()

    def _get_endpoint_client(self, endpoint: str) -> tuple[WorkerClient, str] | None:
        norm = _normalize_endpoint(endpoint)
        with self._lock:
            client = self._endpoints.get(norm)
            cached_dir = self._endpoint_dirs.get(norm)
        if client is not None and cached_dir is not None:
            return client, cached_dir
        client = WorkerClient(endpoint=norm)
        try:
            info = client.ping()
        except (WorkerUnavailable, GaugeError):
            client.close()
            return None
        remote_dir = _canonical_dir(info.get("dir", "."))
        with self._lock:
            existing = self._endpoints.get(norm)
            if existing is not None:
                client.close()
                return existing, self._endpoint_dirs.get(norm, remote_dir)
            self._endpoints[norm] = client
            self._endpoint_dirs[norm] = remote_dir
        return client, remote_dir

    def get(
        self,
        project_dir: str | Path | None = None,
        *,
        gauge_bin: str | Path | None = None,
        gauged: str | Path | None = None,
        locate_gauge: Any = None,
        match_dir: bool = True,
    ) -> WorkerClient | None:
        """Return the highest-priority `WorkerClient` for `project_dir`, or `None` if disabled/unavailable."""
        if worker_disabled():
            return None

        target_dir = _canonical_dir(
            project_dir if project_dir is not None else (os.environ.get("GAUGE_PROJECT_DIR") or ".")
        )

        # Priority (a): `GAUGE_WORKER_ENDPOINT` socket/pipe connection (e.g. from `gauge-mcp`).
        env_endpoint = os.environ.get(WORKER_ENDPOINT_ENV, "").strip()
        if env_endpoint and gauge_bin is None and gauged is None:
            found = self._get_endpoint_client(env_endpoint)
            if found is not None:
                client, remote_dir = found
                if not match_dir or remote_dir == target_dir:
                    return client

        # Priority (b): Lazily spawn one `gauge --dir <proj> worker --stdio` per project.
        if gauge_bin is not None:
            exe = str(gauge_bin)
        elif locate_gauge is not None:
            try:
                exe = str(locate_gauge())
            except Exception:
                return None
        else:
            return None

        gauged_bin = str(gauged) if gauged is not None else os.environ.get("GAUGED_BIN")
        try:
            mtime = os.stat(exe).st_mtime_ns
        except OSError:
            mtime = 0
        env_fp = _env_fingerprint()
        key = (target_dir, exe, mtime, gauged_bin or "", env_fp)

        stale: list[WorkerClient] = []
        with self._lock:
            existing = self._stdio.get(key)
            if existing is not None:
                if match_dir:
                    self._dir_agnostic_keys.discard(key)
                # Refresh LRU recency in dict insertion order.
                self._stdio.pop(key, None)
                self._stdio[key] = existing
                return existing
            if not match_dir:
                # Prefer a project-bound worker over a dir-agnostic one when both exist, so
                # `Project`, `World`, `Scene3D`, and `GaugeEnv` converge onto one single process.
                fallback_client: WorkerClient | None = None
                for other_key, other_client in self._stdio.items():
                    if other_key[1:] == key[1:]:
                        if other_key not in self._dir_agnostic_keys:
                            return other_client
                        if fallback_client is None:
                            fallback_client = other_client
                if fallback_client is not None:
                    return fallback_client
            # Evict stale workers for the same (project_dir, exe) whose env/binary changed,
            # plus idle stateless workers whose project directory was deleted (e.g. tmpdirs).
            for other_key in [
                k
                for k, c in self._stdio.items()
                if (k[0] == target_dir and k[1] == exe and k != key)
                or (
                    k != key
                    and not getattr(c, "_has_stateful_sessions", False)
                    and not os.path.isdir(k[0])
                )
            ]:
                self._dir_agnostic_keys.discard(other_key)
                stale.append(self._stdio.pop(other_key))
            # When a project-bound worker starts after an earlier stateless `match_dir=False`
            # worker for the same binary/env, retire the redundant stateless dir-agnostic worker
            # so subsequent `match_dir=False` calls share this single project worker.
            if match_dir:
                for ag_key in [
                    k
                    for k in list(self._dir_agnostic_keys)
                    if k != key and k[1:] == key[1:]
                ]:
                    ag_client = self._stdio.get(ag_key)
                    if ag_client is not None and not getattr(ag_client, "_has_stateful_sessions", False):
                        self._dir_agnostic_keys.discard(ag_key)
                        stale.append(self._stdio.pop(ag_key))
            # Cap live idle stateless stdio workers (LRU) so long-lived scripts/test suites
            # never accumulate hundreds of idle subprocesses.
            stateless_keys = [
                k
                for k, c in self._stdio.items()
                if not getattr(c, "_has_stateful_sessions", False)
            ]
            while len(stateless_keys) >= _MAX_STATELESS_STDIO_WORKERS:
                evict_key = stateless_keys.pop(0)
                self._dir_agnostic_keys.discard(evict_key)
                evicted = self._stdio.pop(evict_key, None)
                if evicted is not None:
                    stale.append(evicted)
            client = WorkerClient(
                gauge_bin=exe,
                project_dir=target_dir,
                gauged_bin=gauged_bin,
            )
            self._stdio[key] = client
            if not match_dir:
                self._dir_agnostic_keys.add(key)
        for old in stale:
            old.close()
        return client

    def close_all(self) -> None:
        with self._lock:
            clients = list(self._endpoints.values()) + list(self._stdio.values())
            self._endpoints.clear()
            self._endpoint_dirs.clear()
            self._stdio.clear()
            self._dir_agnostic_keys.clear()
        for client in clients:
            client.close()

    def forget_in_child(self) -> None:
        for client in list(self._endpoints.values()) + list(self._stdio.values()):
            client.drop()
        self._lock = threading.Lock()
        self._endpoints = {}
        self._endpoint_dirs = {}
        self._stdio = {}
        self._dir_agnostic_keys = set()


_registry = _WorkerRegistry()
atexit.register(_registry.close_all)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_registry.forget_in_child)


def get_worker(
    project_dir: str | Path | None = None,
    *,
    gauge_bin: str | Path | None = None,
    gauged: str | Path | None = None,
    locate_gauge: Any = None,
    match_dir: bool = True,
) -> WorkerClient | None:
    """Resolve or lazily start the persistent `WorkerClient` for `project_dir`."""
    return _registry.get(
        project_dir,
        gauge_bin=gauge_bin,
        gauged=gauged,
        locate_gauge=locate_gauge,
        match_dir=match_dir,
    )


def call_worker(
    project_dir: str | Path | None,
    method: str,
    params: dict[str, Any] | None = None,
    *,
    gauge_bin: str | Path | None = None,
    gauged: str | Path | None = None,
    locate_gauge: Any = None,
    match_dir: bool = False,
) -> Any:
    """Call `method` on the persistent `gauge worker` (or raise `WorkerUnavailable` for fallback)."""
    if locate_gauge is None:
        from .glb import _find_gauge_bin

        locate_gauge = _find_gauge_bin
    client = get_worker(
        project_dir,
        gauge_bin=gauge_bin,
        gauged=gauged,
        locate_gauge=locate_gauge,
        match_dir=match_dir,
    )
    if client is None:
        raise WorkerUnavailable(f"no persistent worker available for `{method}`")
    return client.call(method, params or {})


def close_all_workers() -> None:
    """Cleanly shut down all spawned stdio workers and close endpoint sockets."""
    _registry.close_all()
