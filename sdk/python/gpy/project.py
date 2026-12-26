"""Standard Python authoring API compiling cleanly to canonical `.gauge` IR + CLI execution.

Lets frontier VLMs author timelines, 3D PBR meshes, lighting rigs, cameras, transitions,
and subtitles in 100% standard Python (`for` loops, functions, math, `Scene3D`, `World`)
while keeping `project.gauge` flat, deterministic, SHA-256 cacheable, and Git-mergeable.
"""

from __future__ import annotations

import base64
import contextlib
import copy
import functools
import io
import json
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from . import _worker as _ipc_worker
from . import contract as _contract

_HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")
_EXPR_CHARS_RE = re.compile(r"^[0-9A-Za-z_+\-*/.,%() \t]+$")
_EXPR_ADJ_WORDS_RE = re.compile(r"[0-9A-Za-z_%]\s+[0-9A-Za-z_]")
_EXPR_OP_OR_CALL_RE = re.compile(r"[+\-*/]|[A-Za-z_][A-Za-z0-9_]*\(")
# Free-text / path parameters that must ALWAYS be quoted so strings like `(hello)` or `(a+b)`
# are never misclassified as bare Gauge math expressions.
_QUOTED_PROPS = frozenset({
    "text", "name", "font", "caption", "note", "file", "path", "prompt", "negative", "avoid",
    "handles", "sh_coeffs", "code", "notes", "events", "patch", "host",
})
# Non-numeric string/enum/id parameters that should never be treated as math expressions.
_LITERAL_PROPS = _QUOTED_PROPS | frozenset({
    "style", "id", "color", "fill", "stroke", "align", "kind", "mat", "animation", "past_end",
    "physics", "cloth_pin", "framing", "look_at", "parent", "image", "preset", "region_lambdas", "session",
    "pose", "unlit", "stdlib", "op", "plugin", "emitter",
    "material",
})


def _is_gauge_expr(s: str) -> bool:
    """Return True iff `s` is a balanced Gauge math/reactive expression like `(sin(t * 3) + 1)`."""
    if len(s) < 3 or not (s.startswith("(") and s.endswith(")")):
        return False
    if not _EXPR_CHARS_RE.match(s):
        return False
    # Verify outer parens enclose the entire string (rejects `"(a) (b)"`).
    depth = 0
    for idx, ch in enumerate(s):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0 or (depth == 0 and idx != len(s) - 1):
                return False
    if depth != 0:
        return False
    inner = s[1:-1].strip()
    if not inner or _EXPR_ADJ_WORDS_RE.search(inner):
        return False
    return bool(_EXPR_OP_OR_CALL_RE.search(inner)) or inner.isidentifier()


def _quote(s: str) -> str:
    esc = (
        s.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{esc}"'


def _fmt_num(v: float | int) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    fv = float(v)
    if not math.isfinite(fv):
        raise ValueError(f"non-finite numeric parameter value: {v!r}")
    r = round(fv, 5)
    if abs(r - round(r)) < 1e-6:
        return str(int(round(r)))
    return f"{r:.5f}".rstrip("0").rstrip(".")


def _fmt_time(t: str | int | float, rate: float = 30.0) -> str:
    if isinstance(t, str):
        return t
    if isinstance(t, int):
        return f"{t}f"
    fv = float(t)
    if not math.isfinite(fv):
        raise ValueError(f"non-finite time value: {t!r}")
    return f"{fv:.4f}".rstrip("0").rstrip(".") + "s"


def _fmt_scalar_kf(v: Any) -> str:
    if isinstance(v, (bool, int, float)):
        return _fmt_num(v)
    s = str(v)
    if _HEX_COLOR_RE.match(s) or (
        s and all(ch.isalnum() or ch in "_.-+" for ch in s) and not any(ch.isspace() for ch in s)
    ):
        return s
    return _quote(s)


class _KeyedText(str):
    """A keyframe group whose keys hold text, not numbers (a mesh clip's keyed `handles`),
    as the document wrote it, braces and all. The SDK does not read inside it, and `_fmt_value`
    writes it back unchanged."""

    __slots__ = ()


def _fmt_value(v: Any, rate: float = 30.0, *, key: str | None = None) -> str:
    if isinstance(v, _KeyedText):
        return str(v)
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return _fmt_num(v)
    if isinstance(v, Path):
        return _quote(str(v))
    if isinstance(v, dict):
        if not v:
            raise ValueError("keyframe map cannot be empty")
        # Keyframe map `{0: 0.0, 24: (90.0, "ease")}` or `{"0f": "#ff0000", "1.5s": "#00ff00"}`
        parts: list[str] = []
        for k, val in v.items():
            tk = _fmt_time(k, rate)
            if isinstance(val, tuple) and len(val) == 2:
                parts.append(f"{tk}:{_fmt_scalar_kf(val[0])}:{val[1]}")
            else:
                parts.append(f"{tk}:{_fmt_scalar_kf(val)}")
        return "{" + " ".join(parts) + "}"
    s = str(v)
    if key in _QUOTED_PROPS:
        return _quote(s)
    if _HEX_COLOR_RE.match(s):
        return s
    # Keep bare Gauge math expressions like `(sin(t*3)*0.2)` ONLY on numeric/non-literal parameters
    # (compacting optional whitespace so `(sin(t * 3) * 0.2)` stays a single valid Gauge token).
    if key not in _LITERAL_PROPS and _is_gauge_expr(s):
        return re.sub(r"\s+", "", s)
    if (
        s
        and not s.startswith("#")
        and all(ch.isalnum() or ch in "_.-+/:@" for ch in s)
        and not any(ch.isspace() for ch in s)
        and "/" not in s
        and "\\" not in s
    ):
        return s
    return _quote(s)


def _find_gauge_bin() -> str:
    """The `gauge` to run, known to speak what this SDK was written against:
    `FileNotFoundError` where there is none, `EngineUnavailable` where the one found gives
    no answer, and `ContractMismatch` where it answers with another contract."""
    return _spoken_for(_locate_gauge_bin())


def _spoken_for(gauge_bin: str | Path) -> str:
    """`gauge_bin`, the caller's own or the one found, having asked it what it speaks."""
    found = str(gauge_bin)
    try:
        stamp = os.stat(found).st_mtime_ns
    except OSError:
        stamp = 0
    _checked_contract(found, stamp)
    return found


@functools.lru_cache(maxsize=8)
def _checked_contract(gauge_bin: str, _stamp: int) -> None:
    """Asked once of each `gauge`, and again of one that was built anew."""
    _contract.check(gauge_bin)


def _run_cli_via_worker(
    gauge: str,
    args: list[str],
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str] | None:
    """Execute `gauge args` inside the single unified `_worker` JSON-RPC process (`cli.exec`),
    returning `None` when workers are disabled, unavailable, or decline the command so the
    caller transparently falls back to a one-shot `subprocess.run`."""
    if _ipc_worker.worker_disabled():
        return None
    try:
        cwd = os.getcwd()
        argv = [str(a) for a in args]
        # Verify UTF-8 encodability before sending over NDJSON; non-UTF-8 paths fall back
        # to a standalone `gauge` child process using OS bytes.
        cwd.encode("utf-8")
        for word in argv:
            word.encode("utf-8")
        if input_text is not None:
            input_text.encode("utf-8")
    except (UnicodeError, OSError):
        return None

    client = _ipc_worker.get_worker(
        None,
        locate_gauge=lambda: gauge,
        match_dir=False,
    )
    if client is None:
        return None
    try:
        answer = client.cli_exec(argv, cwd=cwd, stdin=input_text)
    except _ipc_worker.WorkerUnavailable:
        return None
    if not isinstance(answer, dict) or answer.get("unsupported") or "code" not in answer:
        return None
    return subprocess.CompletedProcess(
        [gauge, "--errors", "json", *argv],
        int(answer["code"]),
        str(answer.get("stdout", "")),
        str(answer.get("stderr", "")),
    )


def _gauge_ran(gauge: str, args: list[str], *, input_text: str | None = None) -> subprocess.CompletedProcess[str]:
    """`gauge args`, run: what it printed, or `GaugeError` with the engine's code where it
    failed. A failure is asked for as JSON, whose code says which failure it is.

    A command is sent via `cli.exec` to the unified persistent `_worker` process, and started
    by itself where the worker does not run it or is disabled (`GAUGE_NO_WORKER=1` or
    `GAUGE_WORKER=0`).
    """
    proc = _run_cli_via_worker(gauge, args, input_text)
    if proc is None:
        proc = subprocess.run(
            [gauge, "--errors", "json", *args], input=input_text, capture_output=True, text=True
        )
    if proc.returncode != 0:
        error = _contract.error_of(proc.stderr)
        if error is not None:
            detail = "\n".join(s for s in (str(error.get("message", "")), proc.stdout.strip()) if s)
        else:
            detail = "\n".join(s for s in (proc.stderr.strip(), proc.stdout.strip()) if s)
        raise GaugeError(
            f"`gauge {' '.join(args)}` failed (code {proc.returncode}):\n{detail}",
            code=str(error["code"]) if error is not None else "FAILED",
            message=str(error.get("message", "")) if error is not None else detail,
            engine_unreachable=bool(error.get("unreachable")) if error is not None else False,
            expected_revision=error.get("expectedRevision") if error is not None else None,
            actual_revision=error.get("actualRevision") if error is not None else None,
        )
    return proc


def _call_project_worker(
    project_dir: str | Path | None,
    method: str,
    params: dict[str, Any] | None = None,
    *,
    gauged: str | Path | None = None,
    gauge_bin: str | Path | None = None,
    match_dir: bool = True,
) -> dict[str, Any] | None:
    """Invoke `method` on the persistent project worker (endpoint or lazy `--stdio`), or return
    `None` when workers are disabled/unavailable so the caller falls back to one-shot CLI.

    Application errors returned by the worker raise `GaugeError` directly without fallback.
    """
    if _ipc_worker.worker_disabled():
        return None
    exe = _spoken_for(gauge_bin) if gauge_bin is not None else None
    worker = _ipc_worker.get_worker(
        project_dir,
        gauge_bin=exe,
        gauged=gauged,
        locate_gauge=_find_gauge_bin,
        match_dir=match_dir,
    )
    if worker is None:
        return None
    try:
        return worker.call(method, params)
    except _ipc_worker.WorkerUnavailable:
        return None


def _locate_gauge_bin() -> str:
    env_bin = os.environ.get("GAUGE_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    # Check workspace target directories before falling back to PATH.
    here = Path(__file__).resolve().parents[3]
    for rel in (
        "target/release/gauge",
        "target/release/gauge.exe",
        "target/debug/gauge",
        "target/debug/gauge.exe",
    ):
        cand = here / rel
        if cand.is_file():
            return str(cand)
    found = shutil.which("gauge")
    if found:
        return found
    raise FileNotFoundError(
        "Could not locate `gauge` binary (set GAUGE_BIN or build with `cargo build -p gauge-cli`)"
    )


class DocumentError(ValueError):
    """A `.gauge` document the engine does not take, with what it says of it."""


EngineUnavailable = _contract.EngineUnavailable
GaugeError = _contract.GaugeError


@functools.lru_cache(maxsize=8)
def _read_document_lenient(
    doc_text: str, folder: str | None = None, fps: float | None = None
) -> tuple[dict[str, Any], str | None]:
    """A `.gauge` document as the engine reads it (`gauge check --view`), and what the engine
    refuses it for, if it does: its media, retired ids and, for each sequence, the rate, size
    and tracks with every clip's times in seconds and frames and its parameters' values and
    keyframes (and, as `written`, its keyed parameters as the document writes them).

    The engine's parser is the one reader of a document. Its grammar (indentation, timecodes
    at a sequence's origin and at NTSC rates, flicks, expressions, a clip that follows
    another) is not written a second time here, where it would come to differ. A document
    that is written as one and says what cannot be (a clip past its media's end, an id used
    twice) is read all the same, for a world to be loaded from it and saved over it; one that
    is not written as a document raises `DocumentError`. `folder` is the project's, for the
    looks it adds to the catalog, and `fps` the rate whose frames a world counts, for the
    pose keys of a sequence at another rate (`poseKeys`). Kept for the last few texts: a save asks about the same
    document more than once.
    """
    said: dict[str, Any] | None = None
    stderr = ""
    if folder is not None and not _ipc_worker.worker_disabled():
        check_params: dict[str, Any] = {"document": doc_text, "view": True}
        if fps is not None:
            check_params["viewFps"] = float(fps)
        try:
            via_worker = _call_project_worker(folder, "check", check_params)
            if isinstance(via_worker, dict):
                said = via_worker
        except GaugeError:
            said = None
    if said is None:
        gauge = _find_gauge_bin()
        with tempfile.TemporaryDirectory(prefix="gauge-read-") as empty:
            args = ["check", "-", "--view", "--dir", folder or empty]
            args += [] if fps is None else ["--view-fps", repr(float(fps))]
            # A worker that is already running reads it, where there is one: a save reads a
            # document several times over, and starting `gauge` costs more than the reading.
            ran = _run_cli_via_worker(gauge, args, doc_text)
            if ran is not None and ran.stdout:
                error = _contract.error_of(ran.stderr)
                stdout, stderr = ran.stdout, str(error.get("message", "")) if error is not None else ran.stderr
                proc = ran
            else:
                proc = subprocess.run(
                    [gauge, *args],
                    # Bytes, not text: text mode would turn each newline about on Windows.
                    input=doc_text.encode("utf-8"),
                    capture_output=True,
                )
                stdout = proc.stdout.decode("utf-8", "replace")
                stderr = proc.stderr.decode("utf-8", "replace")
        # A newline alone ends the answer: a title may hold any other line break.
        first = stdout.split("\n", 1)[0]
        try:
            parsed = json.loads(first)
            if not isinstance(parsed, dict):
                raise ValueError(first)
            said = parsed
        except ValueError:
            raise EngineUnavailable(
                f"`gauge check --view` gave no answer (code {proc.returncode}): {stderr.strip()}"
            ) from None
    refused = None
    if not said.get("ok"):
        errors = "; ".join(
            f"line {e['line']}: {e.get('message')}"
            if e.get("line") is not None
            else str(e.get("message", e))
            for e in said.get("errors", [])
        )
        refused = f"the engine does not take this document: {errors or stderr.strip()}"
    if "view" not in said:
        raise DocumentError(refused or f"`gauge check --view` gave no view: {stderr.strip()}")
    return said["view"], refused


def _read_document(doc_text: str, folder: str | None = None) -> dict[str, Any]:
    """A `.gauge` document the engine takes, as it reads it ([`_read_document_lenient`]).
    Raises `DocumentError` for one it does not."""
    view, refused = _read_document_lenient(doc_text, folder)
    if refused is not None:
        raise DocumentError(refused)
    return view


def read_project(path: str | Path | None = None) -> dict[str, Any]:
    """The project's document as the engine reads it, as data to compute on.

    `path` is a `.gauge` file or a project folder (its `project.gauge`); with none it is the
    project a script was run in (`GAUGE_PROJECT_DIR`, else the current folder). The answer has
    `media` (`id`, `path`), `retired` ids and `sequences`, each with its `rate`, `fps`,
    `width`, `height`, `start`, `duration` and `tracks` of clips with their times in seconds
    and frames and their parameters' values and keyframes.

    Raises `FileNotFoundError` when there is no document there, `DocumentError` with the
    engine's own words for one it does not take, `EngineUnavailable` when no `gauge`
    answers, and `ContractMismatch` when the one found speaks another contract than this
    package was written against.
    """
    target = Path(path if path is not None else os.environ.get("GAUGE_PROJECT_DIR") or ".")
    if target.is_dir():
        target = target / "project.gauge"
    # A file some editors save opens with a byte-order mark, which is no part of the document.
    text = target.read_text(encoding="utf-8-sig")
    if not (os.environ.get(_ipc_worker.WORKER_ENDPOINT_ENV) and not _ipc_worker.worker_disabled()):
        try:
            _find_gauge_bin()
        except FileNotFoundError as missing:
            raise EngineUnavailable(str(missing)) from None
    return copy.deepcopy(_read_document(text, str(target.resolve().parent)))


def look(
    query: dict[str, Any] | None = None,
    *,
    dir: str | Path | None = None,
    from_: str | None = None,
    pass_: str | None = None,
    include_images: bool = False,
    gauged: str | Path | None = None,
    gauge_bin: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Call Gauge's built-in `look` analyzers and Rust solvers from Python and return structured JSON.

    Exposes `scopes`, `shows`, `stands`, `matchGrade`, `matchSensor`, `trackCamera`, `direct`,
    `fit`, `flicker`, `cuts`, `sync`, `signal`, `pick`, `world`, `proxy`, `effect`, `effects`,
    and every other `look` option directly so Python/NumPy scripts can compose Rust solver outputs
    into custom `Kernel` / `Transition` / `Scene3D` authoring.

    Pass arguments either as a dict (`look({"from": "0f", "to": "48f", "flicker": True})`) or as
    keyword arguments (`look(at=["24f"], scopes=True)`, using `from_="0f"` for `from` and
    `pass_="depth"` for `pass`). Runs against `dir` (defaults to `GAUGE_PROJECT_DIR`, else `"."`).
    """
    payload: dict[str, Any] = {}
    if query is not None:
        if not isinstance(query, dict):
            raise TypeError(f"look() query must be a dict or None, got {type(query).__name__}")
        payload.update(query)
    if from_ is not None:
        if "from" in payload or "from" in kwargs:
            raise ValueError("look() received both `from_` and `from`")
        payload["from"] = from_
    if pass_ is not None:
        if "pass" in payload or "pass" in kwargs:
            raise ValueError("look() received both `pass_` and `pass`")
        payload["pass"] = pass_
    for k, v in kwargs.items():
        if v is not None:
            payload[k] = v

    project_dir = Path(dir) if dir is not None else Path(os.environ.get("GAUGE_PROJECT_DIR") or ".")
    worker_payload = dict(payload)
    if include_images:
        worker_payload["includeImages"] = True
    via_worker = _call_project_worker(
        project_dir,
        "look",
        worker_payload,
        gauged=gauged,
        gauge_bin=gauge_bin,
    )
    if via_worker is not None:
        return via_worker

    cmd: list[str] = ["--dir", str(project_dir)]
    gauged_bin = str(gauged) if gauged is not None else os.environ.get("GAUGED_BIN")
    if gauged_bin:
        cmd.extend(["--gauged", gauged_bin])
    cmd.extend(["look", "-"])
    if include_images:
        cmd.append("--images")

    gauge = _spoken_for(gauge_bin) if gauge_bin is not None else _find_gauge_bin()
    res = _gauge_ran(gauge, cmd, input_text=json.dumps(payload))
    return json.loads(res.stdout)


def _is_document(text: str) -> bool:
    """Whether `text` is a whole document (it opens with its `gauge <version>` line) and not
    an edit script."""
    for raw in text.split("\n"):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        return parts[0] == "gauge" and len(parts) >= 2 and parts[1].isdigit() and (len(parts) == 2 or parts[2].startswith("#"))
    return False


# What a clip is to a 4D world, as its `role=` says: a thing in front (`foreground`, which a
# document leaves unsaid), an environment shell around the scene (`shell`), or a backdrop
# plate (`plate`). `--clean-bg` stills keep the meshes of the last two.
ROLES = ("foreground", "shell", "plate")

# A mesh named this way, with no role written, reads as a shell, as it did before roles: the
# one place such a name still means anything.
_LEGACY_SHELL_PREFIX = "bg_shell"


def _coerce_role(value: Any) -> str:
    role = str(value).strip()
    if role not in ROLES:
        raise ValueError(f"clip `role` must be one of {ROLES}, got {value!r}")
    return role


def _role_unsaid(clip_id: str, content: str) -> str:
    """The role a clip whose line writes none has."""
    mesh = content.split("@", 1)[0] == "gen=mesh"
    return "shell" if mesh and clip_id.startswith(_LEGACY_SHELL_PREFIX) else "foreground"


def _role_written(clip: _ClipNode) -> str | None:
    """The role a clip's line writes: its own where it is not a thing in front, and where an
    unwritten one would read as another, so a document says each role itself."""
    if clip.role is None or clip.role == "foreground" == _role_unsaid(clip.id, clip.content):
        return None
    return clip.role


class _Unsaid:
    """A sequence's world left as its document has it."""

    def __repr__(self) -> str:
        return "UNSAID"


UNSAID: Any = _Unsaid()


def _world_num(value: Any) -> str:
    """A number of a world block as the engine prints one: the shortest decimal that reads
    back as the same double, never in exponent form, with no `.0` on a whole number."""
    from decimal import Decimal

    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"a world's numbers are finite, got {value!r}")
    if fv == 0.0:
        return "0"
    text = format(Decimal(repr(fv)), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _world_nums(values: Iterable[Any]) -> str:
    return ",".join(_world_num(v) for v in values)


def _world_name(text: str) -> str:
    """A light's kind or color: bare where it is a plain name, quoted where it is not."""
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*", text):
        return text
    return _quote(text)


def _world_said(value: Any) -> str:
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return _world_num(value)
    return _quote(str(value))


FLICKS_PER_SECOND: int = 705_600_000

_FRAME_NAME_ALIASES: dict[str, str] = {
    "metric_y_up": "metric_y_up",
    "legacy_y_down": "legacy_y_down",
    "legacy_frame_heights_y_down": "legacy_y_down",
}

_ANNOTATION_INTERP_ALIASES: dict[str, str] = {
    "impulse": "impulse",
    "step_zoh": "step_zoh",
    "step": "step_zoh",
    "zoh": "step_zoh",
    "linear": "linear",
    "pchip": "pchip",
    "se3_lie_spline": "se3_lie_spline",
    "se3": "se3_lie_spline",
    "bezier": "bezier",
    "minimum_jerk": "minimum_jerk",
    "min_jerk": "minimum_jerk",
}

_ANNOTATION_ORIGIN_ALIASES: dict[str, str] = {
    "user_control": "user_control",
    "auto_recorded_event": "auto_recorded_event",
}


def _normalize_frame_name(frame: str) -> str:
    key = str(frame).strip()
    if key not in _FRAME_NAME_ALIASES:
        raise ValueError(
            f"unknown spatial frame `{frame!r}` (expected 'metric_y_up', 'legacy_y_down', or 'legacy_frame_heights_y_down')"
        )
    return _FRAME_NAME_ALIASES[key]


def _normalize_annotation_interp(value: Any) -> str:
    if value is None:
        return "linear"
    key = str(value).strip().lower()
    if key not in _ANNOTATION_INTERP_ALIASES:
        raise ValueError(
            f"unknown annotation interpolation `{value!r}` "
            "(expected impulse|step_zoh|linear|pchip|se3_lie_spline|bezier|minimum_jerk)"
        )
    return _ANNOTATION_INTERP_ALIASES[key]


def _normalize_annotation_origin(value: Any) -> str:
    if value is None:
        return "user_control"
    key = str(value).strip().lower()
    if key not in _ANNOTATION_ORIGIN_ALIASES:
        raise ValueError(
            f"unknown annotation origin `{value!r}` (expected user_control|auto_recorded_event)"
        )
    return _ANNOTATION_ORIGIN_ALIASES[key]


def _finite_f64(value: Any, label: str = "number") -> float:
    if isinstance(value, bool):
        raise TypeError(f"{label} must be numeric, not bool")
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return fv


def _normalize_annotation_value(value: Any) -> dict[str, Any]:
    """Normalize a canonical `ControlAnnotation` value dict `{'kind': ..., 'data': ...}`."""
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict) or "kind" not in value or "data" not in value:
        raise ValueError(f"annotation value must be a {{'kind', 'data'}} object, got {value!r}")
    kind = str(value["kind"]).strip().lower()
    data = value["data"]
    if kind == "scalar":
        return {"kind": "scalar", "data": _finite_f64(data, "annotation scalar")}
    if kind == "vec":
        return {"kind": "vec", "data": [_finite_f64(c, "annotation vec element") for c in data]}
    if kind == "map":
        if not isinstance(data, dict):
            raise ValueError("annotation `map` data must be a dict")
        return {
            "kind": "map",
            "data": {str(k): _finite_f64(v, f"annotation map[{k!r}]") for k, v in sorted(data.items())},
        }
    if kind == "bool":
        if not isinstance(data, bool):
            raise TypeError(f"annotation `bool` data must be bool, got {type(data).__name__}")
        return {"kind": "bool", "data": bool(data)}
    if kind == "symbol":
        if not isinstance(data, str):
            raise TypeError(f"annotation `symbol` data must be str, got {type(data).__name__}")
        return {"kind": "symbol", "data": str(data)}
    if kind == "color":
        rgba = [_finite_f64(c, "annotation color channel") for c in data]
        if len(rgba) != 4:
            raise ValueError(f"annotation `color` requires 4 RGBA values, got {len(rgba)}")
        return {"kind": "color", "data": rgba}
    if kind == "curve":
        pts: list[list[Any]] = []
        prev_t: int | None = None
        for item in data:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError(f"annotation `curve` keyframe must be [t_flicks, [v...]], got {item!r}")
            t_raw, vals_raw = item
            if isinstance(t_raw, bool):
                raise TypeError("curve t_flicks must be int, not bool")
            t_i = int(t_raw)
            if prev_t is not None and t_i < prev_t:
                raise ValueError(f"annotation `curve` keyframes must have non-decreasing t_flicks ({t_i} < {prev_t})")
            prev_t = t_i
            vs = (
                [_finite_f64(vals_raw, "curve value")]
                if isinstance(vals_raw, (int, float)) and not isinstance(vals_raw, bool)
                else [_finite_f64(c, "curve value") for c in vals_raw]
            )
            pts.append([t_i, vs])
        return {"kind": "curve", "data": pts}
    if kind == "bezier_curve":
        bpts: list[list[Any]] = []
        prev_t = None
        for item in data:
            if isinstance(item, dict):
                t_raw = _first_present(item, "t_flicks", "t", default=0)
                vals_raw = item.get("values", ())
                out_raw = item.get("out_tangent", (0.25, 0.25))
                in_raw = item.get("in_tangent", (0.75, 0.75))
            elif isinstance(item, (list, tuple)) and len(item) == 4:
                t_raw, vals_raw, out_raw, in_raw = item
            else:
                raise ValueError(
                    f"annotation `bezier_curve` key must be [t_flicks, [v...], [ox,oy], [ix,iy]], got {item!r}"
                )
            if isinstance(t_raw, bool):
                raise TypeError("bezier_curve t_flicks must be int, not bool")
            t_i = int(t_raw)
            if prev_t is not None and t_i < prev_t:
                raise ValueError(
                    f"annotation `bezier_curve` keys must have non-decreasing t_flicks ({t_i} < {prev_t})"
                )
            prev_t = t_i
            vs = (
                [_finite_f64(vals_raw, "bezier_curve value")]
                if isinstance(vals_raw, (int, float)) and not isinstance(vals_raw, bool)
                else [_finite_f64(c, "bezier_curve value") for c in vals_raw]
            )
            out_t = [_finite_f64(c, "bezier out_tangent") for c in out_raw]
            in_t = [_finite_f64(c, "bezier in_tangent") for c in in_raw]
            if len(out_t) != 2 or len(in_t) != 2:
                raise ValueError("annotation `bezier_curve` tangents require 2D [x, y] pairs")
            bpts.append([t_i, vs, out_t, in_t])
        return {"kind": "bezier_curve", "data": bpts}
    if kind == "se3_spline":
        pts = []
        prev_t = None
        for item in data:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError(f"annotation `se3_spline` keyframe must be [t_flicks, pose], got {item!r}")
            t_raw, p_raw = item
            if isinstance(t_raw, bool):
                raise TypeError("se3_spline t_flicks must be int, not bool")
            t_i = int(t_raw)
            if prev_t is not None and t_i < prev_t:
                raise ValueError(
                    f"annotation `se3_spline` keyframes must have non-decreasing t_flicks ({t_i} < {prev_t})"
                )
            prev_t = t_i
            if not isinstance(p_raw, dict):
                raise TypeError(f"annotation `se3_spline` pose must be a dict, got {type(p_raw).__name__}")
            pos_raw = _first_present(p_raw, "pos", "trans", default=(0.0, 0.0, 0.0))
            q_raw = _first_present(p_raw, "q_wxyz", "quat_wxyz", "q", default=(1.0, 0.0, 0.0, 0.0))
            pos_f = [_finite_f64(c, "se3_spline pos") for c in pos_raw]
            q_f = [_finite_f64(c, "se3_spline q_wxyz") for c in q_raw]
            if len(pos_f) != 3 or len(q_f) != 4:
                raise ValueError("annotation `se3_spline` pose requires 3D pos and 4D q_wxyz")
            pts.append([t_i, {"pos": pos_f, "q_wxyz": q_f}])
        return {"kind": "se3_spline", "data": pts}
    raise ValueError(f"unknown annotation value kind `{kind}`")


def _fmt_annotation_value_json(val: dict[str, Any]) -> str:
    """Format a normalized `AnnotationValue` matching Rust `AnnotationValue::to_json()` byte-for-byte."""
    norm = _normalize_annotation_value(val)
    kind = norm["kind"]
    data = norm["data"]
    if kind == "scalar":
        return f'{{"kind":"scalar","data":{_world_num(data)}}}'
    if kind == "vec":
        return f'{{"kind":"vec","data":[{_world_nums(data)}]}}'
    if kind == "map":
        pairs = ",".join(f"{json.dumps(k)}:{_world_num(v)}" for k, v in sorted(data.items()))
        return f'{{"kind":"map","data":{{{pairs}}}}}'
    if kind == "bool":
        return f'{{"kind":"bool","data":{"true" if data else "false"}}}'
    if kind == "symbol":
        return f'{{"kind":"symbol","data":{json.dumps(data)}}}'
    if kind == "color":
        return f'{{"kind":"color","data":[{_world_nums(data)}]}}'
    if kind == "curve":
        items = ",".join(f"[{int(t)},[{_world_nums(vs)}]]" for t, vs in data)
        return f'{{"kind":"curve","data":[{items}]}}'
    if kind == "bezier_curve":
        items = ",".join(
            f"[{int(t)},[{_world_nums(vs)}],[{_world_nums(out_t)}],[{_world_nums(in_t)}]]"
            for t, vs, out_t, in_t in data
        )
        return f'{{"kind":"bezier_curve","data":[{items}]}}'
    if kind == "se3_spline":
        items = ",".join(
            f'[{int(t)},{{"pos":[{_world_nums(p["pos"])}],"q_wxyz":[{_world_nums(p["q_wxyz"])}]}}]'
            for t, p in data
        )
        return f'{{"kind":"se3_spline","data":[{items}]}}'
    raise ValueError(f"unknown annotation value kind `{kind}`")


def _normalize_atomic_graph_value(graph: Any) -> dict[str, Any] | str:
    """Normalize an `AtomicGraph`, dict, or JSON string into canonical sorted JSON dict (or raw string fallback)."""
    if hasattr(graph, "to_spec"):
        graph = graph.to_spec()
    elif hasattr(graph, "to_graph_spec"):
        graph = graph.to_graph_spec()
    elif isinstance(graph, str):
        try:
            parsed = json.loads(graph)
        except ValueError:
            return graph
        if isinstance(parsed, dict):
            return _canon_graph_json(parsed)
        return graph
    if isinstance(graph, dict):
        return _canon_graph_json(graph)
    return {}


def _clean_f32_num(v: Any) -> float:
    """Undo exact `f32 -> f64` widening noise (e.g. `0.35f32 as f64`) while preserving exact `f64` values."""
    fv = float(v)
    if not math.isfinite(fv):
        return fv
    r = round(fv, 6)
    if r != fv and struct.unpack("<f", struct.pack("<f", r))[0] == fv:
        return r
    return fv


def _canon_graph_json(value: Any) -> Any:
    """Recursively sort object keys and omit `None` fields so Python `Geo` dicts and Rust `GeoGraphSpec` JSON match."""
    if isinstance(value, dict):
        return {k: _canon_graph_json(v) for k, v in sorted(value.items()) if v is not None}
    if isinstance(value, (list, tuple)):
        return [_canon_graph_json(v) for v in value]
    return value


def _parse_finite_spec_float(text: str, context: str) -> float:
    try:
        v = float(text)
    except ValueError as exc:
        raise ValueError(f"`{text}` is not a finite number in `{context}`") from exc
    if not math.isfinite(v):
        raise ValueError(f"`{text}` is not a finite number in `{context}`")
    return v


def _coerce_fluid_advection_spec(value: Any) -> str:
    if value is None:
        return "maccormack"
    if hasattr(value, "format_spec") and not isinstance(value, str):
        raw = str(value.format_spec()).strip()
    elif isinstance(value, str):
        raw = value.strip()
    else:
        raise TypeError(f"expected FluidAdvection or advection spec string, got {type(value).__name__}")
    low = raw.lower()
    if low == "maccormack":
        return "maccormack"
    if low == "covector_flow_map":
        return "covector_flow_map:4"
    if ":" in raw:
        kind, rest = raw.split(":", 1)
        if kind.strip().lower() == "covector_flow_map":
            try:
                n = int(rest.strip())
            except ValueError as exc:
                raise ValueError(f"invalid covector_flow_map reinit_interval `{rest}`") from exc
            if n < 1:
                raise ValueError(f"invalid covector_flow_map reinit_interval `{rest}`")
            return f"covector_flow_map:{n}"
    raise ValueError(f"invalid fluid advection `{raw}`")


def _coerce_fluid_turbulence_spec(value: Any) -> str:
    if value is None:
        return "legacy_vorticity"
    if hasattr(value, "format_spec") and not isinstance(value, str):
        raw = str(value.format_spec()).strip()
    elif isinstance(value, str):
        raw = value.strip()
    else:
        raise TypeError(f"expected FluidTurbulence or turbulence spec string, got {type(value).__name__}")
    low = raw.lower()
    if low == "legacy_vorticity":
        return "legacy_vorticity"
    if low == "none":
        return "none"
    if low == "wave_packet_sgs":
        return f"wave_packet_sgs:{_world_num(0.18)},{_world_num(2e-4)},{_world_num(0.0)}"
    if low == "symplectic_reservoir_sgs":
        return (
            f"symplectic_reservoir_sgs:{_world_num(0.25)},{_world_num(0.15)},"
            f"{_world_num(0.02)},{_world_num(0.25)},0,0"
        )
    if ":" in raw:
        kind, rest = raw.split(":", 1)
        klow = kind.strip().lower()
        if klow == "wave_packet_sgs":
            parts = [p.strip() for p in rest.split(",")]
            if len(parts) != 3:
                raise ValueError(f"invalid wave_packet_sgs `{raw}`")
            vals = [_parse_finite_spec_float(p, raw) for p in parts]
            return f"wave_packet_sgs:{_world_num(vals[0])},{_world_num(vals[1])},{_world_num(vals[2])}"
        if klow == "symplectic_reservoir_sgs":
            parts = [p.strip() for p in rest.split(",")]
            if len(parts) != 6:
                raise ValueError(f"symplectic_reservoir_sgs expects 6 params, got `{raw}`")
            vals = [_parse_finite_spec_float(p, raw) for p in parts[:4]]
            vm_tok = parts[4].lower()
            if vm_tok in ("0", "false"):
                vm = 0
            elif vm_tok in ("1", "true"):
                vm = 1
            else:
                raise ValueError(f"invalid vorticity_mode `{parts[4]}`")
            try:
                seed_i = int(parts[5])
            except ValueError as exc:
                raise ValueError(f"invalid seed `{parts[5]}`") from exc
            if seed_i < 0:
                raise ValueError(f"invalid seed `{parts[5]}`")
            return (
                f"symplectic_reservoir_sgs:{_world_num(vals[0])},{_world_num(vals[1])},"
                f"{_world_num(vals[2])},{_world_num(vals[3])},{vm},{seed_i}"
            )
    raise ValueError(f"invalid fluid turbulence `{raw}`")


def _coerce_fluid_multiphase_spec(value: Any) -> str | None:
    if value is None or value is False:
        return None
    if value is True:
        return f"{_world_num(1000.0)},{_world_num(1.2)},{_world_num(0.072)},{_world_num(0.25)}"
    if isinstance(value, dict):
        rho_heavy = _parse_finite_spec_float(str(value.get("rho_heavy", 1000.0)), "fluid.multiphase")
        rho_light = _parse_finite_spec_float(str(value.get("rho_light", 1.2)), "fluid.multiphase")
        sigma_raw = _first_present(value, "surface_tension_sigma", "sigma", default=0.072)
        sigma = _parse_finite_spec_float(str(sigma_raw), "fluid.multiphase")
        interface_y = _parse_finite_spec_float(str(value.get("interface_y", 0.25)), "fluid.multiphase")
        if rho_heavy <= 0.0 or rho_light <= 0.0:
            raise ValueError(
                f"fluid multiphase requires positive densities (rho_heavy={rho_heavy}, rho_light={rho_light})"
            )
        if sigma < 0.0:
            raise ValueError(f"fluid multiphase requires surface_tension_sigma >= 0, got {sigma}")
        return f"{_world_num(rho_heavy)},{_world_num(rho_light)},{_world_num(sigma)},{_world_num(interface_y)}"
    if hasattr(value, "format_spec") and not isinstance(value, str):
        raw = str(value.format_spec()).strip()
    elif isinstance(value, str):
        raw = value.strip()
    else:
        raise TypeError(f"expected FluidMultiphase, dict, bool, or spec string, got {type(value).__name__}")
    low = raw.lower()
    if low in ("default", "water_air"):
        return f"{_world_num(1000.0)},{_world_num(1.2)},{_world_num(0.072)},{_world_num(0.25)}"
    body = raw[len("multiphase:") :] if low.startswith("multiphase:") else raw
    parts = [p.strip() for p in body.split(",")]
    if len(parts) != 4:
        raise ValueError(
            f"invalid fluid multiphase `{raw}` (expected rho_heavy,rho_light,sigma,interface_y)"
        )
    vals = [_parse_finite_spec_float(p, raw) for p in parts]
    if vals[0] <= 0.0 or vals[1] <= 0.0:
        raise ValueError(f"fluid multiphase requires positive densities in `{raw}`")
    if vals[2] < 0.0:
        raise ValueError(f"fluid multiphase requires surface_tension_sigma >= 0 in `{raw}`")
    return f"{_world_num(vals[0])},{_world_num(vals[1])},{_world_num(vals[2])},{_world_num(vals[3])}"


def _coerce_mpm_integrator_spec(value: Any) -> str:
    if value is None:
        return "explicit_apic"
    if hasattr(value, "format_spec") and not isinstance(value, str):
        raw = str(value.format_spec()).strip()
    elif isinstance(value, str):
        raw = value.strip()
    else:
        raise TypeError(f"expected MpmIntegrator or integrator spec string, got {type(value).__name__}")
    low = raw.lower()
    if low == "explicit_apic":
        return "explicit_apic"
    if low == "implicit_cg":
        return f"implicit_cg:32,{_world_num(1e-4)}"
    if ":" in raw:
        kind, rest = raw.split(":", 1)
        if kind.strip().lower() == "implicit_cg":
            if "," not in rest:
                raise ValueError(f"implicit_cg expects `iters,tol`, got `{raw}`")
            iters_s, tol_s = rest.split(",", 1)
            try:
                iters = int(iters_s.strip())
            except ValueError as exc:
                raise ValueError(f"invalid max_cg_iters `{iters_s}`") from exc
            if iters < 1:
                raise ValueError(f"implicit_cg requires max_cg_iters >= 1, got {iters!r}")
            tol_f = _parse_finite_spec_float(tol_s.strip(), raw)
            if tol_f <= 0.0:
                raise ValueError(f"implicit_cg requires finite tol > 0, got {tol_f!r}")
            return f"implicit_cg:{iters},{_world_num(tol_f)}"
    raise ValueError(f"invalid MPM integrator `{raw}`")


def _first_present(d: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in d and d[key] is not None:
            return d[key]
    return default


def _normalize_graph_value(graph: Any) -> dict[str, Any]:
    if hasattr(graph, "to_graph_spec"):
        graph = graph.to_graph_spec()
    elif isinstance(graph, str):
        graph = json.loads(graph)
    if isinstance(graph, dict):
        return _canon_graph_json(graph)
    return {}


def _normalize_physics_dict(phys: dict[str, Any]) -> dict[str, Any]:
    """Deep-copy and normalize a `PhysicsSystem` dict from `legacy.rs::world_json()` or `.gauge` lines."""
    gravity = [float(c) for c in (phys.get("gravity") or (0.0, -9.81, 0.0))]
    ground_raw = phys.get("ground_y")
    ground_y = None if ground_raw is None else float(ground_raw)
    substeps = max(1, int(phys.get("substeps", 4)))

    domains: list[dict[str, Any]] = []
    for raw in phys.get("domains") or ():
        if not isinstance(raw, dict) or "kind" not in raw or "id" not in raw:
            continue
        kind = str(raw["kind"])
        did = str(raw["id"])
        if kind == "body":
            pos = _first_present(raw, "pos", "trans", default=(0.0, 0.0, 0.0))
            q = _first_present(raw, "q_wxyz", "quat_wxyz", "q", default=(1.0, 0.0, 0.0, 0.0))
            vel = _first_present(raw, "vel", "linear_vel", default=(0.0, 0.0, 0.0))
            omega = _first_present(raw, "omega", "angular_vel", default=(0.0, 0.0, 0.0))
            shape = _first_present(raw, "shape", "collider", default="box:0.1,0.1,0.1")
            color = _first_present(raw, "color", default=(0.75, 0.35, 0.22))
            is_static = bool(_first_present(raw, "is_static", "static", default=False))
            domains.append(
                {
                    "kind": "body",
                    "id": did,
                    "pos": [float(c) for c in pos],
                    "q_wxyz": [float(c) for c in q],
                    "vel": [float(c) for c in vel],
                    "omega": [float(c) for c in omega],
                    "mass": float(raw.get("mass", 1.0)),
                    "restitution": float(raw.get("restitution", 0.2)),
                    "friction": float(raw.get("friction", 0.5)),
                    "shape": str(shape),
                    "color": [_clean_f32_num(c) for c in color],
                    "is_static": is_static,
                }
            )
        elif kind == "fracture":
            domains.append(
                {
                    "kind": "fracture",
                    "id": did,
                    "density": float(raw.get("density", 2400.0)),
                    "glue": float(_first_present(raw, "glue", "glue_strength", default=50.0)),
                    "restitution": float(raw.get("restitution", 0.2)),
                    "friction": float(raw.get("friction", 0.5)),
                    "graph": _normalize_graph_value(raw.get("graph") or {}),
                }
            )
        elif kind == "cloth":
            pins_raw = _first_present(raw, "pins", "pinned_vertices", default=())
            entry: dict[str, Any] = {
                "kind": "cloth",
                "id": did,
                "stretch": float(_first_present(raw, "stretch", "stretch_stiffness", default=10.0)),
                "bend": float(_first_present(raw, "bend", "bending_stiffness", default=0.1)),
                "damping": float(raw.get("damping", 0.02)),
                "ipc": bool(_first_present(raw, "ipc", "use_ipc", default=False)),
                "pins": [int(v) for v in pins_raw],
                "graph": _normalize_graph_value(raw.get("graph") or {}),
            }
            area_density = raw.get("area_density")
            if area_density is not None:
                entry["area_density"] = float(area_density)
            cm = _first_present(raw, "contact_margin", "margin")
            if cm is not None:
                entry["contact_margin"] = float(cm)
            if raw.get("self_collision"):
                entry["self_collision"] = True
            domains.append(entry)
        elif kind == "tet_fem":
            entry = {
                "kind": "tet_fem",
                "id": did,
                "youngs": float(_first_present(raw, "youngs", "youngs_modulus", default=5000.0)),
                "poisson": float(_first_present(raw, "poisson", "poisson_ratio", default=0.3)),
                "density": float(raw.get("density", 1000.0)),
                "graph": _normalize_graph_value(raw.get("graph") or {}),
            }
            damping = raw.get("damping")
            if damping is not None:
                entry["damping"] = float(damping)
            pins_raw = _first_present(raw, "pins", "pinned_vertices")
            if pins_raw:
                entry["pins"] = [int(v) for v in pins_raw]
            domains.append(entry)
        elif kind == "mpm":
            dims = raw.get("dims") or (16, 16, 16)
            entry = {
                "kind": "mpm",
                "id": did,
                "material": str(raw.get("material", "liquid:300,3,0.04")),
                "dims": [int(dims[0]), int(dims[1]), int(dims[2])],
                "voxel": float(_first_present(raw, "voxel", "voxel_size", default=0.1)),
                "origin": [float(c) for c in (raw.get("origin") or (0.0, 0.0, 0.0))],
                "density": float(raw.get("density", 1000.0)),
                "graph": _normalize_graph_value(raw.get("graph") or {}),
            }
            sp = _first_present(raw, "particle_spacing", "spacing")
            if sp is not None:
                entry["particle_spacing"] = float(sp)
            v0 = _first_present(raw, "initial_velocity", "vel")
            if v0 is not None:
                v0_f = [float(c) for c in v0]
                if any(c != 0.0 for c in v0_f):
                    entry["initial_velocity"] = v0_f
            integ_raw = raw.get("integrator")
            if integ_raw is not None:
                integ = _coerce_mpm_integrator_spec(integ_raw)
                if integ != "explicit_apic":
                    entry["integrator"] = integ
            flip = _first_present(raw, "flip_ratio", "flip")
            if flip is not None and float(flip) != 0.0:
                entry["flip_ratio"] = float(flip)
            mu = _first_present(raw, "boundary_friction", "friction")
            if mu is not None:
                entry["boundary_friction"] = float(mu)
            if raw.get("cfl") is not None:
                entry["cfl"] = float(raw["cfl"])
            wrangle = _first_present(raw, "wrangle", "field_wrangle")
            if wrangle:
                entry["wrangle"] = str(wrangle)
            domains.append(entry)
        elif kind == "fluid":
            dims = raw.get("dims") or (16, 16, 16)
            entry = {
                "kind": "fluid",
                "id": did,
                "dims": [int(dims[0]), int(dims[1]), int(dims[2])],
                "voxel": float(_first_present(raw, "voxel", "voxel_size", default=0.1)),
                "origin": [float(c) for c in (raw.get("origin") or (0.0, 0.0, 0.0))],
                "buoyancy": float(_first_present(raw, "buoyancy", "buoyancy_beta", default=1.5)),
                "vorticity": float(_first_present(raw, "vorticity", "vorticity_confinement", default=0.2)),
            }
            adv_raw = raw.get("advection")
            if adv_raw is not None:
                adv = _coerce_fluid_advection_spec(adv_raw)
                if adv != "maccormack":
                    entry["advection"] = adv
            turb_raw = raw.get("turbulence")
            if turb_raw is not None:
                turb = _coerce_fluid_turbulence_spec(turb_raw)
                if turb != "legacy_vorticity":
                    entry["turbulence"] = turb
            if "open_top" in raw and not bool(raw["open_top"]):
                entry["open_top"] = False
            mgpcg = _first_present(raw, "use_mgpcg", "mgpcg", default=True)
            if not bool(mgpcg):
                entry["use_mgpcg"] = False
            diss = _first_present(raw, "density_dissipation", "dissipation")
            if diss is not None:
                entry["density_dissipation"] = float(diss)
            cool = _first_present(raw, "temperature_cooling", "cooling")
            if cool is not None:
                entry["temperature_cooling"] = float(cool)
            mp_raw = raw.get("multiphase")
            if mp_raw is not None:
                mp = _coerce_fluid_multiphase_spec(mp_raw)
                if mp is not None:
                    entry["multiphase"] = mp
            wrangle = _first_present(raw, "wrangle", "field_wrangle")
            if wrangle:
                entry["wrangle"] = str(wrangle)
            domains.append(entry)
        elif kind == "articulation":
            pos = _first_present(raw, "pos", "trans", default=(0.0, 0.0, 0.0))
            q = _first_present(raw, "q_wxyz", "quat_wxyz", "q", default=(1.0, 0.0, 0.0, 0.0))
            q0 = _first_present(raw, "q0", "initial_q", default=())
            entry = {
                "kind": "articulation",
                "id": did,
                "pos": [float(c) for c in pos],
                "q_wxyz": [float(c) for c in q],
                "q0": [float(v) for v in q0],
            }
            if _first_present(raw, "use_hydroelastic", "hydroelastic", default=False):
                entry["use_hydroelastic"] = True
            if _first_present(raw, "enable_self_collision", "self_collision", default=False):
                entry["enable_self_collision"] = True
            hm = _first_present(raw, "hydroelastic_modulus", "hydro_modulus")
            if hm is not None:
                entry["hydroelastic_modulus"] = float(hm)
            urdf = _first_present(raw, "urdf", "urdf_xml")
            if urdf is not None:
                entry["urdf"] = str(urdf)
            domains.append(entry)
        elif kind == "rod":
            entry = {
                "kind": "rod",
                "id": did,
                "points": [[float(c) for c in pt] for pt in (raw.get("points") or ())],
                "radius": float(raw.get("radius", 0.01)),
                "density": float(raw.get("density", 1200.0)),
                "stretch": float(_first_present(raw, "stretch", "stretch_compliance", default=1e-4)),
                "bend": float(_first_present(raw, "bend", "bend_compliance", default=1e-3)),
                "twist": float(_first_present(raw, "twist", "twist_compliance", default=1e-3)),
            }
            pins_raw = _first_present(raw, "pins", "pinned_nodes")
            if pins_raw:
                entry["pins"] = [int(v) for v in pins_raw]
            domains.append(entry)
        elif kind == "cavity":
            dims = raw.get("dims") or (8, 8, 8)
            entry = {
                "kind": "cavity",
                "id": did,
                "dims": [int(dims[0]), int(dims[1]), int(dims[2])],
                "voxel": float(_first_present(raw, "voxel", "voxel_size", default=0.25)),
                "origin": [float(c) for c in (raw.get("origin") or (0.0, 0.0, 0.0))],
                "c": float(_first_present(raw, "c", "speed_of_sound", default=343.0)),
                "rho": float(_first_present(raw, "rho", "air_density", default=1.225)),
            }
            if raw.get("absorption") is not None:
                entry["absorption"] = float(raw["absorption"])
            mat_raw = raw.get("material")
            if mat_raw is not None and str(mat_raw).strip():
                entry["material"] = str(mat_raw).strip()
            domains.append(entry)
        elif kind == "chip":
            dims = raw.get("dims") or (8, 8, 8)
            domains.append(
                {
                    "kind": "chip",
                    "id": did,
                    "mask": int(_first_present(raw, "mask", "axiom_mask", default=0)),
                    "dims": [int(dims[0]), int(dims[1]), int(dims[2])],
                    "voxel": float(_first_present(raw, "voxel", "voxel_size", default=1e-4)),
                    "origin": [float(c) for c in (raw.get("origin") or (0.0, 0.0, 0.0))],
                }
            )
        elif kind == "acoustic_body":
            pos = _first_present(raw, "pos", "trans", default=(0.0, 0.0, 0.0))
            q = _first_present(raw, "q_wxyz", "quat_wxyz", "q", default=(1.0, 0.0, 0.0, 0.0))
            graph_raw = _first_present(raw, "graph", "graph_json", default={})
            domains.append(
                {
                    "kind": "acoustic_body",
                    "id": did,
                    "pos": [float(c) for c in pos],
                    "q_wxyz": [float(c) for c in q],
                    "material": str(raw.get("material") or "metal"),
                    "graph": _normalize_atomic_graph_value(graph_raw),
                }
            )
        elif kind in ("circuit", "analog_circuit"):
            pos = _first_present(raw, "pos", "trans", default=(0.0, 0.0, 0.0))
            q = _first_present(raw, "q_wxyz", "quat_wxyz", "q", default=(1.0, 0.0, 0.0, 0.0))
            graph_raw = _first_present(raw, "graph", "graph_json", default={})
            domains.append(
                {
                    "kind": "circuit",
                    "id": did,
                    "pos": [float(c) for c in pos],
                    "q_wxyz": [float(c) for c in q],
                    "graph": _normalize_atomic_graph_value(graph_raw),
                }
            )
        elif kind == "visual_mesh":
            pos = _first_present(raw, "pos", "trans", default=(0.0, 0.0, 0.0))
            q = _first_present(raw, "q_wxyz", "quat_wxyz", "q", default=(1.0, 0.0, 0.0, 0.0))
            scale = raw.get("scale") or (1.0, 1.0, 1.0)
            entry = {
                "kind": "visual_mesh",
                "id": did,
                "pos": [float(c) for c in pos],
                "q_wxyz": [float(c) for c in q],
                "scale": [float(c) for c in scale],
                "is_environment_shell": bool(_first_present(raw, "is_environment_shell", "shell", default=False)),
            }
            asset = _first_present(raw, "asset_path", "asset")
            if asset is not None:
                entry["asset_path"] = str(asset)
            mat_ov = _first_present(raw, "material_override", "material")
            if mat_ov is not None:
                entry["material_override"] = str(mat_ov)
            if raw.get("parent") is not None:
                entry["parent"] = str(raw["parent"])
            if raw.get("fit_height") is not None:
                entry["fit_height"] = float(raw["fit_height"])
            if raw.get("unlit") is not None:
                entry["unlit"] = bool(raw["unlit"])
            col_rgb = _first_present(raw, "color_rgb", "color")
            if col_rgb is not None:
                entry["color_rgb"] = [float(c) for c in col_rgb]
            for fk in ("roughness", "metallic", "emissive", "opacity"):
                if raw.get(fk) is not None:
                    entry[fk] = float(raw[fk])
            if raw.get("enabled") is not None:
                entry["enabled"] = bool(raw["enabled"])
            if raw.get("role") is not None:
                entry["role"] = str(raw["role"])
            if raw.get("handles") is not None:
                entry["handles"] = str(raw["handles"])
            surf = _first_present(raw, "surface_shader", "surface")
            if surf is not None:
                entry["surface_shader"] = str(surf)
            graph_raw = _first_present(raw, "graph", "geo_graph")
            if graph_raw is not None:
                entry["graph"] = _normalize_graph_value(graph_raw)
            domains.append(entry)
        elif kind == "visual_text":
            pos = _first_present(raw, "pos", "trans", default=(0.0, 0.0, 0.0))
            q = _first_present(raw, "q_wxyz", "quat_wxyz", "q", default=(1.0, 0.0, 0.0, 0.0))
            scale = raw.get("scale") or (1.0, 1.0, 1.0)
            col_rgb = _first_present(raw, "color_rgb", "color", default=(1.0, 1.0, 1.0))
            entry = {
                "kind": "visual_text",
                "id": did,
                "text": str(raw.get("text", "")),
                "pos": [float(c) for c in pos],
                "q_wxyz": [float(c) for c in q],
                "scale": [float(c) for c in scale],
                "size_m": float(_first_present(raw, "size_m", "size", default=0.075)),
                "color_rgb": [float(c) for c in col_rgb],
                "opacity": float(raw.get("opacity", 1.0)),
                "enabled": bool(raw.get("enabled", True)),
            }
            if raw.get("parent") is not None:
                entry["parent"] = str(raw["parent"])
            if raw.get("font") is not None:
                entry["font"] = str(raw["font"])
            domains.append(entry)
        else:
            domains.append(copy.deepcopy(raw))

    ports: list[dict[str, Any]] = []
    for p in phys.get("ports") or ():
        if not isinstance(p, dict):
            continue
        pentry: dict[str, Any] = {
            "id": str(p["id"]),
            "a": str(_first_present(p, "a", "endpoint_a", default="")),
            "b": str(_first_present(p, "b", "endpoint_b", default="")),
            "kind": str(p.get("kind", "mechanical")),
            "z0": float(_first_present(p, "z0", "z0_impedance", default=1.0)),
        }
        sub = _first_present(p, "substeps", "multirate_substeps")
        if sub is not None:
            pentry["substeps"] = int(sub)
        ports.append(pentry)

    sensors: list[dict[str, Any]] = []
    for s in phys.get("sensors") or ():
        if not isinstance(s, dict):
            continue
        pos = _first_present(s, "pos", "trans", default=(0.0, 0.0, 0.0))
        q = _first_present(s, "q_wxyz", "quat_wxyz", "q", default=(1.0, 0.0, 0.0, 0.0))
        sentry: dict[str, Any] = {
            "id": str(s["id"]),
            "kind": str(s.get("kind", "camera")),
            "pos": [float(c) for c in pos],
            "q_wxyz": [float(c) for c in q],
        }
        mount = _first_present(s, "mount", "mount_domain")
        if mount is not None:
            sentry["mount"] = str(mount)
        if s.get("width") is not None and s.get("height") is not None:
            sentry["width"] = int(s["width"])
            sentry["height"] = int(s["height"])
        fov = _first_present(s, "fov", "fov_y_deg")
        if fov is not None:
            sentry["fov"] = float(fov)
        toric_raw = s.get("toric")
        toric_src = toric_raw if isinstance(toric_raw, dict) else s
        tentry: dict[str, Any] = {}
        if toric_src.get("look_at"):
            tentry["look_at"] = str(toric_src["look_at"])
        if toric_src.get("framing") is not None:
            tentry["framing"] = str(toric_src["framing"])
        if toric_src.get("headroom") is not None:
            tentry["headroom"] = float(toric_src["headroom"])
        if toric_src.get("frame_x") is not None:
            tentry["frame_x"] = float(toric_src["frame_x"])
        if toric_src.get("avoid") is not None:
            tentry["avoid"] = str(toric_src["avoid"])
        if tentry:
            sentry["toric"] = tentry
        sensors.append(sentry)

    emitters: list[dict[str, Any]] = []
    for e in phys.get("emitters") or ():
        if not isinstance(e, dict):
            continue
        pos = _first_present(e, "pos", "position", default=(0.0, 0.0, 0.0))
        vel = _first_present(e, "vel", "velocity", default=(0.0, 0.0, 0.0))
        eentry: dict[str, Any] = {
            "id": str(e["id"]),
            "kind": str(e.get("kind", "acoustic_source")),
            "pos": [float(c) for c in pos],
            "vel": [float(c) for c in vel],
            "intensity": float(e.get("intensity", 1.0)),
        }
        if e.get("radius") is not None:
            eentry["radius"] = float(e["radius"])
        freq = _first_present(e, "freq", "freq_hz")
        if freq is not None:
            eentry["freq"] = float(freq)
        emitters.append(eentry)

    lights: list[dict[str, Any]] = []
    for lt in phys.get("lights") or ():
        if not isinstance(lt, dict):
            continue
        pos = _first_present(lt, "pos", "trans", default=(0.0, 0.0, 0.0))
        q = _first_present(lt, "q_wxyz", "quat_wxyz", "q", default=(1.0, 0.0, 0.0, 0.0))
        color = _first_present(lt, "color_rgb", "color", default=(1.0, 1.0, 1.0))
        lentry: dict[str, Any] = {
            "id": str(lt["id"]),
            "kind": str(lt.get("kind", "point")),
            "pos": [float(c) for c in pos],
            "q_wxyz": [float(c) for c in q],
            "color_rgb": [float(c) for c in color],
            "intensity": float(lt.get("intensity", 1.0)),
            "shadow": bool(lt.get("shadow", True)),
        }
        if lt.get("shadow_strength") is not None:
            lentry["shadow_strength"] = float(lt["shadow_strength"])
        radius = _first_present(lt, "radius_m", "radius")
        if radius is not None:
            lentry["radius_m"] = float(radius)
        cone = _first_present(lt, "spot_cone_deg", "cone")
        if cone is not None:
            lentry["spot_cone_deg"] = float(cone)
        env_p = _first_present(lt, "environment_path", "env")
        if env_p is not None:
            lentry["environment_path"] = str(env_p)
        sh_raw = _first_present(lt, "sh_coeffs", "sh")
        if sh_raw is not None:
            lentry["sh_coeffs"] = [float(v) for v in sh_raw]
        lights.append(lentry)

    media_sources: list[dict[str, Any]] = []
    for ms in phys.get("media_sources") or ():
        if not isinstance(ms, dict):
            continue
        pos = _first_present(ms, "pos", "trans", default=(0.0, 0.0, 0.0))
        q = _first_present(ms, "q_wxyz", "quat_wxyz", "q", default=(1.0, 0.0, 0.0, 0.0))
        size_m = _first_present(ms, "size_m", "size", default=(1.6, 0.9))
        ms_entry: dict[str, Any] = {
            "id": str(ms["id"]),
            "kind": str(ms.get("kind", "video_screen")),
            "media_path": str(_first_present(ms, "media_path", "media", default="")),
            "pos": [float(c) for c in pos],
            "q_wxyz": [float(c) for c in q],
            "size_m": [float(c) for c in size_m],
            "start_flicks": int(_first_present(ms, "start_flicks", "start", default=0)),
            "rate_scale": float(_first_present(ms, "rate_scale", "rate", default=1.0)),
            "gain_db": float(_first_present(ms, "gain_db", "gain", default=0.0)),
        }
        src_in = int(_first_present(ms, "source_in_flicks", "source_in", default=0))
        if src_in != 0:
            ms_entry["source_in_flicks"] = src_in
        dur_fl = _first_present(ms, "duration_flicks", "dur")
        if dur_fl is not None:
            ms_entry["duration_flicks"] = int(dur_fl)
        if bool(_first_present(ms, "loop_media", "loop", default=False)):
            ms_entry["loop_media"] = True
        if not bool(ms.get("enabled", True)):
            ms_entry["enabled"] = False
        media_sources.append(ms_entry)

    annotations: list[dict[str, Any]] = []
    for a in phys.get("annotations") or ():
        if not isinstance(a, dict):
            continue
        aentry: dict[str, Any] = {
            "id": str(a["id"]),
            "domain": str(a["domain"]),
            "port": str(a["port"]),
            "t_flicks": int(_first_present(a, "t_flicks", "t", default=0)),
            "interpolation": _normalize_annotation_interp(_first_present(a, "interpolation", "interp")),
            "origin": _normalize_annotation_origin(a.get("origin")),
            "value": _normalize_annotation_value(a["value"]),
        }
        dur = _first_present(a, "duration_flicks", "dur")
        if dur is not None:
            aentry["duration_flicks"] = int(dur)
        tags_raw = a.get("tags")
        if isinstance(tags_raw, str):
            tags_raw = json.loads(tags_raw)
        if isinstance(tags_raw, dict) and tags_raw:
            aentry["tags"] = {str(k): str(v) for k, v in sorted(tags_raw.items())}
        annotations.append(aentry)

    out_phys: dict[str, Any] = {
        "gravity": gravity,
        "ground_y": ground_y,
        "substeps": substeps,
        "domains": domains,
        "ports": ports,
        "sensors": sensors,
        "emitters": emitters,
        "annotations": annotations,
    }
    if lights:
        out_phys["lights"] = lights
    if media_sources:
        out_phys["media_sources"] = media_sources
    return out_phys


def _normalize_output_dict(output: dict[str, Any]) -> dict[str, Any]:
    """Deep-copy and normalize a Layer-E `OutputGraph` dict from `world_json()` or `.gauge` lines."""
    cuts: list[dict[str, Any]] = []
    for c in output.get("cuts") or ():
        if not isinstance(c, dict):
            continue
        centry: dict[str, Any] = {
            "id": str(c["id"]),
            "observer_id": str(_first_present(c, "observer_id", "observer", default="")),
            "out_start_flicks": int(_first_present(c, "out_start_flicks", "out", default=0)),
            "duration_flicks": int(_first_present(c, "duration_flicks", "dur", default=0)),
            "world_start_flicks": int(_first_present(c, "world_start_flicks", "world", default=0)),
            "time_scale": float(_first_present(c, "time_scale", "scale", default=1.0)),
        }
        layer = int(c.get("layer", 0))
        if layer != 0:
            centry["layer"] = layer
        aobs = _first_present(c, "audio_observer_id", "audio_observer")
        if aobs is not None:
            centry["audio_observer_id"] = str(aobs)
        aoff = int(_first_present(c, "audio_offset_flicks", "audio_offset", default=0))
        if aoff != 0:
            centry["audio_offset_flicks"] = aoff
        tr = c.get("transition")
        if tr is not None:
            centry["transition"] = str(tr)
        tr_d = int(_first_present(c, "transition_flicks", "trans_dur", default=0))
        if tr_d != 0:
            centry["transition_flicks"] = tr_d
        tr_code = _first_present(c, "transition_code", "trans_code")
        if tr_code is not None:
            centry["transition_code"] = str(tr_code)
        tr_aux = _first_present(c, "transition_aux", "trans_aux")
        if tr_aux is not None:
            centry["transition_aux"] = str(tr_aux)
        tr_align = _first_present(c, "transition_align", "trans_align")
        if tr_align is not None and str(tr_align) != "center":
            centry["transition_align"] = str(tr_align)
        ac = c.get("audio_crossfade")
        if ac is not None:
            centry["audio_crossfade"] = str(ac)
        rn = _first_present(c, "rect_norm", "rect")
        if rn is not None:
            rnf = [float(x) for x in rn]
            if rnf != [0.0, 0.0, 1.0, 1.0]:
                centry["rect_norm"] = rnf
        if c.get("blend") is not None:
            centry["blend"] = str(c["blend"])
        opac = float(c.get("opacity", 1.0))
        if abs(opac - 1.0) > 0.0:
            centry["opacity"] = opac
        cuts.append(centry)

    def _norm_ops(items: Any) -> list[dict[str, Any]]:
        res: list[dict[str, Any]] = []
        for op in items or ():
            if not isinstance(op, dict):
                continue
            oentry: dict[str, Any] = {
                "id": str(op["id"]),
                "kind": str(op["kind"]),
                "enabled": bool(op.get("enabled", True)),
            }
            if op.get("op") is not None:
                oentry["op"] = str(op["op"])
            if op.get("code") is not None:
                oentry["code"] = str(op["code"])
            if op.get("aux") is not None:
                oentry["aux"] = str(op["aux"])
            asset = _first_present(op, "asset_path", "asset")
            if asset is not None:
                oentry["asset_path"] = str(asset)
            st = _first_present(op, "start_flicks", "start")
            if st is not None:
                oentry["start_flicks"] = int(st)
            du = _first_present(op, "duration_flicks", "dur")
            if du is not None:
                oentry["duration_flicks"] = int(du)
            if op.get("blend") is not None:
                oentry["blend"] = str(op["blend"])
            opac = float(op.get("opacity", 1.0))
            if abs(opac - 1.0) > 0.0:
                oentry["opacity"] = opac
            mix = float(op.get("mix", 1.0))
            if abs(mix - 1.0) > 0.0:
                oentry["mix"] = mix
            params_raw = op.get("params")
            if isinstance(params_raw, str):
                params_raw = json.loads(params_raw)
            if isinstance(params_raw, dict) and params_raw:
                oentry["params"] = {
                    str(k): _finite_f64(v, f"output op param[{k!r}]")
                    for k, v in sorted(params_raw.items())
                }
            res.append(oentry)
        return res

    overlays: list[dict[str, Any]] = []
    for ov in output.get("overlays") or ():
        if not isinstance(ov, dict):
            continue
        rect = _first_present(ov, "rect_norm", "rect", default=(0.0, 0.0, 1.0, 1.0))
        oventry: dict[str, Any] = {
            "id": str(ov["id"]),
            "kind": str(ov.get("kind", "title")),
            "start_flicks": int(_first_present(ov, "start_flicks", "start", default=0)),
            "duration_flicks": int(_first_present(ov, "duration_flicks", "dur", default=0)),
            "rect_norm": [float(c) for c in rect],
            "opacity": float(ov.get("opacity", 1.0)),
        }
        stage = ov.get("stage")
        if stage is not None and str(stage) != "post_grade":
            oventry["stage"] = str(stage)
        z = int(_first_present(ov, "z_order", "z", default=0))
        if z != 0:
            oventry["z_order"] = z
        if ov.get("blend") is not None:
            oventry["blend"] = str(ov["blend"])
        if not bool(ov.get("enabled", True)):
            oventry["enabled"] = False
        if ov.get("text") is not None:
            oventry["text"] = str(ov["text"])
        asset = _first_present(ov, "asset_path", "asset")
        if asset is not None:
            oventry["asset_path"] = str(asset)
        style_raw = ov.get("style")
        if isinstance(style_raw, str):
            style_raw = json.loads(style_raw)
        if isinstance(style_raw, dict) and style_raw:
            oventry["style"] = {str(k): str(v) for k, v in sorted(style_raw.items())}
        overlays.append(oventry)

    out_g: dict[str, Any] = {}
    if cuts:
        out_g["cuts"] = cuts
    optical_ops = _norm_ops(output.get("optical_ops"))
    if optical_ops:
        out_g["optical_ops"] = optical_ops
    audio_ops = _norm_ops(output.get("audio_ops"))
    if audio_ops:
        out_g["audio_ops"] = audio_ops
    if overlays:
        out_g["overlays"] = overlays
    return out_g


def _extract_world_extras_from_lines(view: dict[str, Any], seq_id: str) -> dict[str, Any]:
    """Parse `frame=`, `strata=`, `physics`, and `output` block lines for `seq_id` from `gauge check --view`'s lexed lines."""
    extras: dict[str, Any] = {}
    in_seq = False
    in_world = False
    in_physics = False
    in_output = False
    phys: dict[str, Any] | None = None
    out_g: dict[str, Any] | None = None

    def _fcsv(text: str) -> list[float]:
        return [float(p) for p in text.split(",") if p.strip()]

    def _icsv(text: str) -> list[int]:
        return [int(p) for p in text.split(",") if p.strip()]

    for words in view.get("lines") or []:
        if not words:
            continue
        bare = [said for key, said in words if key is None]
        kv = {key: said for key, said in words if key is not None}
        head = bare[0] if bare else None
        if head == "sequence":
            in_seq = len(bare) >= 2 and bare[1] == seq_id
            in_world = False
            in_physics = False
            in_output = False
            continue
        if not in_seq:
            continue
        if head in ("track", "warp", "marker", "link", "attach", "media", "step", "project"):
            in_world = False
            in_physics = False
            in_output = False
            continue
        if head == "world":
            in_world = True
            in_physics = False
            in_output = False
            if "frame" in kv:
                extras["frame"] = _normalize_frame_name(kv["frame"])
            if "strata" in kv:
                parts = _icsv(kv["strata"])
                if len(parts) in (3, 4):
                    cs: dict[str, Any] = {
                        "optical_hz": parts[0],
                        "macro_hz": parts[1],
                        "acoustic_hz": parts[2],
                    }
                    if len(parts) == 4:
                        cs["micro_hz"] = parts[3]
                    extras["clock_strata"] = cs
            continue
        if not in_world:
            continue
        if head in ("camera", "object", "key", "has", "said") or (
            head == "light" and not (in_physics and ("pos" in kv or "q" in kv or ("at" not in kv and "intensity" in kv)))
        ):
            in_physics = False
            in_output = False
            continue
        if head == "physics":
            in_physics = True
            in_output = False
            phys = {
                "gravity": _fcsv(kv["gravity"]) if "gravity" in kv else [0.0, -9.81, 0.0],
                "ground_y": float(kv["ground"]) if "ground" in kv else None,
                "substeps": max(1, int(kv.get("substeps", 4))),
                "domains": [],
                "ports": [],
                "sensors": [],
                "emitters": [],
                "annotations": [],
            }
            extras["physics"] = phys
            continue
        if head == "output":
            in_physics = False
            in_output = True
            out_g = {}
            extras["output"] = out_g
            continue
        if in_output and out_g is not None and len(bare) >= 2:
            eid = bare[1]
            if head == "cut":
                centry: dict[str, Any] = {
                    "id": eid,
                    "observer_id": kv.get("observer", ""),
                    "out_start_flicks": int(kv.get("out", 0)),
                    "duration_flicks": int(kv.get("dur", 0)),
                    "world_start_flicks": int(kv.get("world", 0)),
                    "time_scale": float(kv.get("scale", 1.0)),
                }
                if "layer" in kv and int(kv["layer"]) != 0:
                    centry["layer"] = int(kv["layer"])
                if "audio_observer" in kv:
                    centry["audio_observer_id"] = kv["audio_observer"]
                if "audio_offset" in kv and int(kv["audio_offset"]) != 0:
                    centry["audio_offset_flicks"] = int(kv["audio_offset"])
                if "transition" in kv:
                    centry["transition"] = kv["transition"]
                if "trans_dur" in kv:
                    centry["transition_flicks"] = int(kv["trans_dur"])
                if "trans_code" in kv:
                    centry["transition_code"] = kv["trans_code"]
                if "trans_aux" in kv:
                    centry["transition_aux"] = kv["trans_aux"]
                if "trans_align" in kv and kv["trans_align"] != "center":
                    centry["transition_align"] = kv["trans_align"]
                if "audio_crossfade" in kv:
                    centry["audio_crossfade"] = kv["audio_crossfade"]
                if "rect" in kv:
                    centry["rect_norm"] = _fcsv(kv["rect"])
                if "blend" in kv:
                    centry["blend"] = kv["blend"]
                if "opacity" in kv:
                    centry["opacity"] = float(kv["opacity"])
                out_g.setdefault("cuts", []).append(centry)
            elif head in ("optical_op", "audio_op"):
                oentry: dict[str, Any] = {
                    "id": eid,
                    "kind": kv.get("kind", ""),
                    "enabled": kv.get("enabled", "true") != "false",
                }
                if "op" in kv:
                    oentry["op"] = kv["op"]
                if "code" in kv:
                    oentry["code"] = kv["code"]
                if "aux" in kv:
                    oentry["aux"] = kv["aux"]
                if "asset" in kv:
                    oentry["asset_path"] = kv["asset"]
                if "start" in kv:
                    oentry["start_flicks"] = int(kv["start"])
                if "dur" in kv:
                    oentry["duration_flicks"] = int(kv["dur"])
                if "blend" in kv:
                    oentry["blend"] = kv["blend"]
                if "opacity" in kv:
                    oentry["opacity"] = float(kv["opacity"])
                if "mix" in kv:
                    oentry["mix"] = float(kv["mix"])
                if "params" in kv:
                    parsed_p = json.loads(kv["params"])
                    if isinstance(parsed_p, dict) and parsed_p:
                        oentry["params"] = {str(k): float(v) for k, v in sorted(parsed_p.items())}
                key_name = "optical_ops" if head == "optical_op" else "audio_ops"
                out_g.setdefault(key_name, []).append(oentry)
            elif head == "overlay":
                oventry: dict[str, Any] = {
                    "id": eid,
                    "kind": kv.get("kind", "title"),
                    "start_flicks": int(kv.get("start", 0)),
                    "duration_flicks": int(kv.get("dur", 0)),
                    "rect_norm": _fcsv(kv.get("rect", "0,0,1,1")),
                    "opacity": float(kv.get("opacity", 1.0)),
                }
                if "stage" in kv and kv["stage"] != "post_grade":
                    oventry["stage"] = kv["stage"]
                if "z" in kv and int(kv["z"]) != 0:
                    oventry["z_order"] = int(kv["z"])
                if "blend" in kv:
                    oventry["blend"] = kv["blend"]
                if kv.get("enabled", "true") == "false":
                    oventry["enabled"] = False
                if "text" in kv:
                    oventry["text"] = kv["text"]
                if "asset" in kv:
                    oventry["asset_path"] = kv["asset"]
                if "style" in kv:
                    parsed_s = json.loads(kv["style"])
                    if isinstance(parsed_s, dict) and parsed_s:
                        oventry["style"] = {str(k): str(v) for k, v in sorted(parsed_s.items())}
                out_g.setdefault("overlays", []).append(oventry)
            continue
        if not in_physics or phys is None or len(bare) < 2:
            continue
        eid = bare[1]
        if head == "body":
            phys["domains"].append(
                {
                    "kind": "body",
                    "id": eid,
                    "pos": _fcsv(kv.get("pos", "0,0,0")),
                    "q_wxyz": _fcsv(kv.get("q", "1,0,0,0")),
                    "vel": _fcsv(kv.get("vel", "0,0,0")),
                    "omega": _fcsv(kv.get("omega", "0,0,0")),
                    "mass": float(kv.get("mass", 1.0)),
                    "restitution": float(kv.get("restitution", 0.2)),
                    "friction": float(kv.get("friction", 0.5)),
                    "shape": kv.get("shape", "box:0.1,0.1,0.1"),
                    "color": [_clean_f32_num(c) for c in _fcsv(kv.get("color", "0.75,0.35,0.22"))],
                    "is_static": kv.get("static", "false") == "true",
                }
            )
        elif head == "fracture":
            phys["domains"].append(
                {
                    "kind": "fracture",
                    "id": eid,
                    "density": float(kv.get("density", 2400.0)),
                    "glue": float(kv.get("glue", 50.0)),
                    "restitution": float(kv.get("restitution", 0.2)),
                    "friction": float(kv.get("friction", 0.5)),
                    "graph": _normalize_graph_value(kv["graph"]) if "graph" in kv else {},
                }
            )
        elif head == "cloth":
            entry: dict[str, Any] = {
                "kind": "cloth",
                "id": eid,
                "stretch": float(kv.get("stretch", 10.0)),
                "bend": float(kv.get("bend", 0.1)),
                "damping": float(kv.get("damping", 0.02)),
                "ipc": kv.get("ipc", "false") == "true",
                "pins": _icsv(kv["pins"]) if kv.get("pins") else [],
                "graph": _normalize_graph_value(kv["graph"]) if "graph" in kv else {},
            }
            if "area_density" in kv:
                entry["area_density"] = float(kv["area_density"])
            if "margin" in kv:
                entry["contact_margin"] = float(kv["margin"])
            if kv.get("self_collision") == "true":
                entry["self_collision"] = True
            phys["domains"].append(entry)
        elif head == "tet_fem":
            entry = {
                "kind": "tet_fem",
                "id": eid,
                "youngs": float(kv.get("youngs", 5000.0)),
                "poisson": float(kv.get("poisson", 0.3)),
                "density": float(kv.get("density", 1000.0)),
                "graph": _normalize_graph_value(kv["graph"]) if "graph" in kv else {},
            }
            if "damping" in kv:
                entry["damping"] = float(kv["damping"])
            if kv.get("pins"):
                entry["pins"] = _icsv(kv["pins"])
            phys["domains"].append(entry)
        elif head == "mpm":
            entry = {
                "kind": "mpm",
                "id": eid,
                "material": kv.get("material", "liquid:300,3,0.04"),
                "dims": _icsv(kv.get("dims", "16,16,16")),
                "voxel": float(kv.get("voxel", 0.1)),
                "origin": _fcsv(kv.get("origin", "0,0,0")),
                "density": float(kv.get("density", 1000.0)),
                "graph": _normalize_graph_value(kv["graph"]) if "graph" in kv else {},
            }
            if "spacing" in kv:
                entry["particle_spacing"] = float(kv["spacing"])
            if "vel" in kv:
                v0 = _fcsv(kv["vel"])
                if any(c != 0.0 for c in v0):
                    entry["initial_velocity"] = v0
            if "integrator" in kv:
                integ = _coerce_mpm_integrator_spec(kv["integrator"])
                if integ != "explicit_apic":
                    entry["integrator"] = integ
            if "flip" in kv:
                fl = float(kv["flip"])
                if fl != 0.0:
                    entry["flip_ratio"] = fl
            if "friction" in kv:
                entry["boundary_friction"] = float(kv["friction"])
            if "cfl" in kv:
                entry["cfl"] = float(kv["cfl"])
            if "wrangle" in kv:
                entry["wrangle"] = kv["wrangle"]
            phys["domains"].append(entry)
        elif head == "fluid":
            entry = {
                "kind": "fluid",
                "id": eid,
                "dims": _icsv(kv.get("dims", "16,16,16")),
                "voxel": float(kv.get("voxel", 0.1)),
                "origin": _fcsv(kv.get("origin", "0,0,0")),
                "buoyancy": float(kv.get("buoyancy", 1.5)),
                "vorticity": float(kv.get("vorticity", 0.2)),
            }
            if "advection" in kv:
                adv = _coerce_fluid_advection_spec(kv["advection"])
                if adv != "maccormack":
                    entry["advection"] = adv
            if "turbulence" in kv:
                turb = _coerce_fluid_turbulence_spec(kv["turbulence"])
                if turb != "legacy_vorticity":
                    entry["turbulence"] = turb
            if kv.get("open_top") == "false":
                entry["open_top"] = False
            if kv.get("mgpcg") == "false":
                entry["use_mgpcg"] = False
            if "dissipation" in kv:
                entry["density_dissipation"] = float(kv["dissipation"])
            if "cooling" in kv:
                entry["temperature_cooling"] = float(kv["cooling"])
            if "multiphase" in kv:
                mp = _coerce_fluid_multiphase_spec(kv["multiphase"])
                if mp is not None:
                    entry["multiphase"] = mp
            if "wrangle" in kv:
                entry["wrangle"] = kv["wrangle"]
            phys["domains"].append(entry)
        elif head == "articulation":
            entry = {
                "kind": "articulation",
                "id": eid,
                "pos": _fcsv(kv.get("pos", "0,0,0")),
                "q_wxyz": _fcsv(kv.get("q", "1,0,0,0")),
                "q0": _fcsv(kv["q0"]) if kv.get("q0") else [],
            }
            if kv.get("hydroelastic") == "true":
                entry["use_hydroelastic"] = True
            if kv.get("self_collision") == "true":
                entry["enable_self_collision"] = True
            if "hydro_modulus" in kv:
                entry["hydroelastic_modulus"] = float(kv["hydro_modulus"])
            if "urdf" in kv:
                entry["urdf"] = kv["urdf"]
            phys["domains"].append(entry)
        elif head == "rod":
            pts_raw = kv.get("points", "")
            pts = [_fcsv(p) for p in pts_raw.split(";") if p.strip()]
            entry = {
                "kind": "rod",
                "id": eid,
                "points": pts,
                "radius": float(kv.get("radius", 0.01)),
                "density": float(kv.get("density", 1200.0)),
                "stretch": float(kv.get("stretch", 1e-4)),
                "bend": float(kv.get("bend", 1e-3)),
                "twist": float(kv.get("twist", 1e-3)),
            }
            if kv.get("pins"):
                entry["pins"] = _icsv(kv["pins"])
            phys["domains"].append(entry)
        elif head == "cavity":
            entry = {
                "kind": "cavity",
                "id": eid,
                "dims": _icsv(kv.get("dims", "8,8,8")),
                "voxel": float(kv.get("voxel", 0.25)),
                "origin": _fcsv(kv.get("origin", "0,0,0")),
                "c": float(kv.get("c", 343.0)),
                "rho": float(kv.get("rho", 1.225)),
            }
            if "absorption" in kv:
                entry["absorption"] = float(kv["absorption"])
            if "material" in kv and kv["material"].strip():
                entry["material"] = kv["material"].strip()
            phys["domains"].append(entry)
        elif head == "chip":
            phys["domains"].append(
                {
                    "kind": "chip",
                    "id": eid,
                    "mask": int(kv.get("mask", 0)),
                    "dims": _icsv(kv.get("dims", "8,8,8")),
                    "voxel": float(kv.get("voxel", 1e-4)),
                    "origin": _fcsv(kv.get("origin", "0,0,0")),
                }
            )
        elif head == "acoustic_body":
            phys["domains"].append(
                {
                    "kind": "acoustic_body",
                    "id": eid,
                    "pos": _fcsv(kv.get("pos", "0,0,0")),
                    "q_wxyz": _fcsv(kv.get("q", "1,0,0,0")),
                    "material": kv.get("material", "metal"),
                    "graph": _normalize_atomic_graph_value(kv["graph"]) if "graph" in kv else {},
                }
            )
        elif head == "circuit":
            phys["domains"].append(
                {
                    "kind": "circuit",
                    "id": eid,
                    "pos": _fcsv(kv.get("pos", "0,0,0")),
                    "q_wxyz": _fcsv(kv.get("q", "1,0,0,0")),
                    "graph": _normalize_atomic_graph_value(kv["graph"]) if "graph" in kv else {},
                }
            )
        elif head == "visual_mesh":
            ventry: dict[str, Any] = {
                "kind": "visual_mesh",
                "id": eid,
                "pos": _fcsv(kv.get("pos", "0,0,0")),
                "q_wxyz": _fcsv(kv.get("q", "1,0,0,0")),
                "scale": _fcsv(kv.get("scale", "1,1,1")),
                "is_environment_shell": kv.get("shell", "false") == "true",
            }
            if "asset" in kv:
                ventry["asset_path"] = kv["asset"]
            if "material" in kv:
                ventry["material_override"] = kv["material"]
            if "parent" in kv:
                ventry["parent"] = kv["parent"]
            if "fit_height" in kv:
                ventry["fit_height"] = float(kv["fit_height"])
            if "unlit" in kv:
                ventry["unlit"] = kv["unlit"] == "true"
            if "color" in kv:
                ventry["color_rgb"] = _fcsv(kv["color"])
            for fk in ("roughness", "metallic", "emissive", "opacity"):
                if fk in kv:
                    ventry[fk] = float(kv[fk])
            if "enabled" in kv:
                ventry["enabled"] = kv["enabled"] != "false"
            if "role" in kv:
                ventry["role"] = kv["role"]
            if "handles" in kv:
                ventry["handles"] = kv["handles"]
            if "surface" in kv:
                ventry["surface_shader"] = kv["surface"]
            if "graph" in kv:
                ventry["graph"] = _normalize_graph_value(kv["graph"])
            phys["domains"].append(ventry)
        elif head == "visual_text":
            vtentry: dict[str, Any] = {
                "kind": "visual_text",
                "id": eid,
                "text": kv.get("text", ""),
                "pos": _fcsv(kv.get("pos", "0,0,0")),
                "q_wxyz": _fcsv(kv.get("q", "1,0,0,0")),
                "scale": _fcsv(kv.get("scale", "1,1,1")),
                "size_m": float(kv.get("size", 0.075)),
                "color_rgb": _fcsv(kv.get("color", "1,1,1")),
                "opacity": float(kv.get("opacity", 1.0)),
                "enabled": kv.get("enabled", "true") != "false",
            }
            if "parent" in kv:
                vtentry["parent"] = kv["parent"]
            if "font" in kv:
                vtentry["font"] = kv["font"]
            phys["domains"].append(vtentry)
        elif head == "light":
            sh_raw_val = kv.get("shadow")
            if sh_raw_val is None:
                l_shadow, l_shadow_strength = True, None
            elif sh_raw_val == "true":
                l_shadow, l_shadow_strength = True, None
            elif sh_raw_val == "false":
                l_shadow, l_shadow_strength = False, None
            else:
                st = float(sh_raw_val)
                l_shadow, l_shadow_strength = st > 0.0, st
            lentry: dict[str, Any] = {
                "id": eid,
                "kind": kv.get("kind", "point"),
                "pos": _fcsv(kv.get("pos", "0,0,0")),
                "q_wxyz": _fcsv(kv.get("q", "1,0,0,0")),
                "color_rgb": _fcsv(kv.get("color", "1,1,1")),
                "intensity": float(kv.get("intensity", 1.0)),
                "shadow": l_shadow,
            }
            if l_shadow_strength is not None:
                lentry["shadow_strength"] = l_shadow_strength
            if "radius" in kv:
                lentry["radius_m"] = float(kv["radius"])
            if "cone" in kv:
                lentry["spot_cone_deg"] = float(kv["cone"])
            if "env" in kv:
                lentry["environment_path"] = kv["env"]
            if "sh" in kv:
                lentry["sh_coeffs"] = _fcsv(kv["sh"])
            phys.setdefault("lights", []).append(lentry)
        elif head == "media_source":
            ms_e: dict[str, Any] = {
                "id": eid,
                "kind": kv.get("kind", "video_screen"),
                "media_path": kv.get("media", ""),
                "pos": _fcsv(kv.get("pos", "0,0,0")),
                "q_wxyz": _fcsv(kv.get("q", "1,0,0,0")),
                "size_m": _fcsv(kv.get("size", "1.6,0.9")),
                "start_flicks": int(kv.get("start", 0)),
                "rate_scale": float(kv.get("rate", 1.0)),
                "gain_db": float(kv.get("gain", 0.0)),
            }
            if "source_in" in kv and int(kv["source_in"]) != 0:
                ms_e["source_in_flicks"] = int(kv["source_in"])
            if "dur" in kv:
                ms_e["duration_flicks"] = int(kv["dur"])
            if kv.get("loop") == "true":
                ms_e["loop_media"] = True
            if kv.get("enabled") == "false":
                ms_e["enabled"] = False
            phys.setdefault("media_sources", []).append(ms_e)
        elif head == "annotate":
            aentry: dict[str, Any] = {
                "id": eid,
                "domain": kv.get("domain", ""),
                "port": kv.get("port", ""),
                "t_flicks": int(kv.get("t", 0)),
                "interpolation": _normalize_annotation_interp(kv.get("interp")),
                "origin": _normalize_annotation_origin(kv.get("origin")),
                "value": _normalize_annotation_value(kv["value"]) if "value" in kv else {"kind": "scalar", "data": 0.0},
            }
            if "dur" in kv:
                aentry["duration_flicks"] = int(kv["dur"])
            if "tags" in kv:
                tags_parsed = json.loads(kv["tags"])
                if isinstance(tags_parsed, dict) and tags_parsed:
                    aentry["tags"] = {str(k): str(v) for k, v in sorted(tags_parsed.items())}
            phys["annotations"].append(aentry)
        elif head == "port":
            entry = {
                "id": eid,
                "a": kv.get("a", ""),
                "b": kv.get("b", ""),
                "kind": kv.get("kind", "mechanical"),
                "z0": float(kv.get("z0", 1.0)),
            }
            if "substeps" in kv:
                entry["substeps"] = int(kv["substeps"])
            phys["ports"].append(entry)
        elif head == "sensor":
            entry = {
                "id": eid,
                "kind": kv.get("kind", "camera"),
                "pos": _fcsv(kv.get("pos", "0,0,0")),
                "q_wxyz": _fcsv(kv.get("q", "1,0,0,0")),
            }
            if "mount" in kv:
                entry["mount"] = kv["mount"]
            if "size" in kv:
                wh = _icsv(kv["size"])
                if len(wh) == 2:
                    entry["width"], entry["height"] = wh[0], wh[1]
            if "fov" in kv:
                entry["fov"] = float(kv["fov"])
            if any(k in kv for k in ("look_at", "framing", "headroom", "frame_x", "avoid")):
                tentry: dict[str, Any] = {}
                if "look_at" in kv:
                    tentry["look_at"] = kv["look_at"]
                if "framing" in kv:
                    tentry["framing"] = kv["framing"]
                if "headroom" in kv:
                    tentry["headroom"] = float(kv["headroom"])
                if "frame_x" in kv:
                    tentry["frame_x"] = float(kv["frame_x"])
                if "avoid" in kv:
                    tentry["avoid"] = kv["avoid"]
                entry["toric"] = tentry
            phys["sensors"].append(entry)
        elif head == "emitter":
            entry = {
                "id": eid,
                "kind": kv.get("kind", "acoustic_source"),
                "pos": _fcsv(kv.get("pos", "0,0,0")),
                "vel": _fcsv(kv.get("vel", "0,0,0")),
                "intensity": float(kv.get("intensity", 1.0)),
            }
            if "radius" in kv:
                entry["radius"] = float(kv["radius"])
            if "freq" in kv:
                entry["freq"] = float(kv["freq"])
            phys["emitters"].append(entry)
    return extras


def _physics_pose_fields(pose: Any) -> str:
    """Format a `physics` entry SE(3) pose with `pos=x,y,z q=w,x,y,z` (matches `gauge-lang/src/world/physics.rs`)."""
    if isinstance(pose, dict):
        pos = pose.get("pos") or pose.get("trans") or (0.0, 0.0, 0.0)
        q = pose.get("q_wxyz") or pose.get("quat_wxyz") or pose.get("q") or (1.0, 0.0, 0.0, 0.0)
    else:
        pos = (0.0, 0.0, 0.0)
        q = (1.0, 0.0, 0.0, 0.0)
    return f"pos={_world_nums(pos)} q={_world_nums(q)}"


def _physics_lines(phys: dict[str, Any], depth: int) -> list[str]:
    """Serialize a `PhysicsSystem` dict verbatim to `gauge-lang/src/world/physics.rs` lines."""
    p1 = "  " * depth
    p2 = "  " * (depth + 1)
    gravity = phys.get("gravity", (0.0, -9.81, 0.0))
    substeps = max(1, int(phys.get("substeps", 4)))
    head = f"{p1}physics gravity={_world_nums(gravity)}"
    if phys.get("ground_y") is not None:
        head += f" ground={_world_num(phys['ground_y'])}"
    head += f" substeps={substeps}"
    lines = [head]

    def _gj(graph: Any) -> str:
        if hasattr(graph, "to_graph_spec"):
            graph = graph.to_graph_spec()
        elif hasattr(graph, "to_spec"):
            graph = graph.to_spec()
        elif isinstance(graph, str):
            try:
                graph = json.loads(graph)
            except ValueError:
                return _quote(graph)
        return _quote(json.dumps(_canon_graph_json(graph), separators=(",", ":"), sort_keys=True, allow_nan=False))

    for d in phys.get("domains") or []:
        kind = str(d["kind"])
        did = _world_name(str(d["id"]))
        if kind == "body":
            static_str = "true" if _first_present(d, "is_static", "static", default=False) else "false"
            vel = _first_present(d, "vel", "linear_vel", default=(0.0, 0.0, 0.0))
            omega = _first_present(d, "omega", "angular_vel", default=(0.0, 0.0, 0.0))
            shape = _first_present(d, "shape", "collider", default="box:0.1,0.1,0.1")
            color = [_clean_f32_num(c) for c in (d.get("color") or (0.75, 0.35, 0.22))]
            lines.append(
                f"{p2}body {did} {_physics_pose_fields(d)} vel={_world_nums(vel)}"
                f" omega={_world_nums(omega)} mass={_world_num(d.get('mass', 1.0))}"
                f" restitution={_world_num(d.get('restitution', 0.2))} friction={_world_num(d.get('friction', 0.5))}"
                f" shape={_quote(str(shape))} color={_world_nums(color)}"
                f" static={static_str}"
            )
        elif kind == "fracture":
            glue = _first_present(d, "glue", "glue_strength", default=50.0)
            lines.append(
                f"{p2}fracture {did} density={_world_num(d.get('density', 2400.0))}"
                f" glue={_world_num(glue)} restitution={_world_num(d.get('restitution', 0.2))}"
                f" friction={_world_num(d.get('friction', 0.5))} graph={_gj(d['graph'])}"
            )
        elif kind == "cloth":
            ipc_str = "true" if _first_present(d, "ipc", "use_ipc", default=False) else "false"
            stretch = _first_present(d, "stretch", "stretch_stiffness", default=10.0)
            bend = _first_present(d, "bend", "bending_stiffness", default=0.1)
            line = (
                f"{p2}cloth {did} stretch={_world_num(stretch)}"
                f" bend={_world_num(bend)} damping={_world_num(d.get('damping', 0.02))}"
                f" ipc={ipc_str}"
            )
            pins = _first_present(d, "pins", "pinned_vertices") or ()
            if pins:
                line += " pins=" + ",".join(str(int(v)) for v in pins)
            area_density = d.get("area_density")
            if area_density is not None:
                line += f" area_density={_world_num(area_density)}"
            margin = _first_present(d, "margin", "contact_margin")
            if margin is not None:
                line += f" margin={_world_num(margin)}"
            if d.get("self_collision"):
                line += " self_collision=true"
            line += f" graph={_gj(d['graph'])}"
            lines.append(line)
        elif kind == "tet_fem":
            youngs = _first_present(d, "youngs", "youngs_modulus", default=5000.0)
            poisson = _first_present(d, "poisson", "poisson_ratio", default=0.3)
            line = (
                f"{p2}tet_fem {did} youngs={_world_num(youngs)}"
                f" poisson={_world_num(poisson)} density={_world_num(d.get('density', 1000.0))}"
            )
            damping = d.get("damping")
            if damping is not None:
                line += f" damping={_world_num(damping)}"
            pins = _first_present(d, "pins", "pinned_vertices")
            if pins:
                line += " pins=" + ",".join(str(int(v)) for v in pins)
            line += f" graph={_gj(d['graph'])}"
            lines.append(line)
        elif kind == "mpm":
            dims = d.get("dims", (16, 16, 16))
            voxel = _first_present(d, "voxel", "voxel_size", default=0.1)
            line = (
                f"{p2}mpm {did} material={_quote(str(d['material']))}"
                f" dims={int(dims[0])},{int(dims[1])},{int(dims[2])}"
                f" voxel={_world_num(voxel)} origin={_world_nums(d.get('origin', (0.0, 0.0, 0.0)))}"
                f" density={_world_num(d.get('density', 1000.0))}"
            )
            spacing = _first_present(d, "spacing", "particle_spacing")
            if spacing is not None:
                line += f" spacing={_world_num(spacing)}"
            vel = _first_present(d, "vel", "initial_velocity")
            if vel is not None and any(float(c) != 0.0 for c in vel):
                line += f" vel={_world_nums(vel)}"
            integrator = d.get("integrator")
            if integrator is not None:
                integ_s = integrator.format_spec() if hasattr(integrator, "format_spec") else str(integrator).strip()
                if integ_s and integ_s.lower() != "explicit_apic":
                    line += f" integrator={_quote(integ_s)}"
            flip = _first_present(d, "flip", "flip_ratio")
            if flip is not None and float(flip) != 0.0:
                line += f" flip={_world_num(flip)}"
            friction = _first_present(d, "friction", "boundary_friction")
            if friction is not None:
                line += f" friction={_world_num(friction)}"
            cfl = d.get("cfl")
            if cfl is not None:
                line += f" cfl={_world_num(cfl)}"
            wrangle = _first_present(d, "wrangle", "field_wrangle")
            if wrangle:
                line += f" wrangle={_quote(str(wrangle))}"
            line += f" graph={_gj(d['graph'])}"
            lines.append(line)
        elif kind == "fluid":
            dims = d.get("dims", (16, 16, 16))
            voxel = _first_present(d, "voxel", "voxel_size", default=0.1)
            buoyancy = _first_present(d, "buoyancy", "buoyancy_beta", default=1.5)
            vorticity = _first_present(d, "vorticity", "vorticity_confinement", default=0.2)
            line = (
                f"{p2}fluid {did} dims={int(dims[0])},{int(dims[1])},{int(dims[2])}"
                f" voxel={_world_num(voxel)} origin={_world_nums(d.get('origin', (0.0, 0.0, 0.0)))}"
                f" buoyancy={_world_num(buoyancy)} vorticity={_world_num(vorticity)}"
            )
            advection = d.get("advection")
            if advection is not None:
                adv_s = advection.format_spec() if hasattr(advection, "format_spec") else str(advection).strip()
                if adv_s and adv_s.lower() != "maccormack":
                    line += f" advection={_quote(adv_s)}"
            turbulence = d.get("turbulence")
            if turbulence is not None:
                turb_s = turbulence.format_spec() if hasattr(turbulence, "format_spec") else str(turbulence).strip()
                if turb_s and turb_s.lower() != "legacy_vorticity":
                    line += f" turbulence={_quote(turb_s)}"
            if not bool(d.get("open_top", True)):
                line += " open_top=false"
            mgpcg = _first_present(d, "mgpcg", "use_mgpcg", default=True)
            if not bool(mgpcg):
                line += " mgpcg=false"
            dissipation = _first_present(d, "dissipation", "density_dissipation")
            if dissipation is not None:
                line += f" dissipation={_world_num(dissipation)}"
            cooling = _first_present(d, "cooling", "temperature_cooling")
            if cooling is not None:
                line += f" cooling={_world_num(cooling)}"
            multiphase = d.get("multiphase")
            if multiphase is not None:
                mp_s = _coerce_fluid_multiphase_spec(multiphase)
                if mp_s:
                    line += f" multiphase={_quote(mp_s)}"
            wrangle = _first_present(d, "wrangle", "field_wrangle")
            if wrangle:
                line += f" wrangle={_quote(str(wrangle))}"
            lines.append(line)
        elif kind == "articulation":
            line = f"{p2}articulation {did} {_physics_pose_fields(d)}"
            q0 = _first_present(d, "q0", "initial_q") or ()
            if q0:
                line += f" q0={_world_nums(q0)}"
            if d.get("hydroelastic") or d.get("use_hydroelastic"):
                line += " hydroelastic=true"
            if d.get("self_collision") or d.get("enable_self_collision"):
                line += " self_collision=true"
            hydro_modulus = _first_present(d, "hydro_modulus", "hydroelastic_modulus")
            if hydro_modulus is not None:
                line += f" hydro_modulus={_world_num(hydro_modulus)}"
            urdf = _first_present(d, "urdf", "urdf_xml")
            if urdf:
                line += f" urdf={_quote(str(urdf))}"
            lines.append(line)
        elif kind == "rod":
            pts = ";".join(_world_nums(pt) for pt in (d.get("points") or ()))
            stretch = _first_present(d, "stretch", "stretch_compliance", default=1e-4)
            bend = _first_present(d, "bend", "bend_compliance", default=1e-3)
            twist = _first_present(d, "twist", "twist_compliance", default=1e-3)
            line = (
                f"{p2}rod {did} points={_quote(pts)} radius={_world_num(d.get('radius', 0.01))}"
                f" density={_world_num(d.get('density', 1200.0))} stretch={_world_num(stretch)}"
                f" bend={_world_num(bend)} twist={_world_num(twist)}"
            )
            pins = _first_present(d, "pins", "pinned_nodes")
            if pins:
                line += " pins=" + ",".join(str(int(v)) for v in pins)
            lines.append(line)
        elif kind == "cavity":
            dims = d.get("dims", (8, 8, 8))
            voxel = _first_present(d, "voxel", "voxel_size", default=0.25)
            c_val = _first_present(d, "c", "speed_of_sound", default=343.0)
            rho_val = _first_present(d, "rho", "air_density", default=1.225)
            line = (
                f"{p2}cavity {did} dims={int(dims[0])},{int(dims[1])},{int(dims[2])}"
                f" voxel={_world_num(voxel)} origin={_world_nums(d.get('origin', (0.0, 0.0, 0.0)))}"
                f" c={_world_num(c_val)} rho={_world_num(rho_val)}"
            )
            absorption = d.get("absorption")
            if absorption is not None:
                line += f" absorption={_world_num(absorption)}"
            material = d.get("material")
            if material is not None and str(material).strip():
                line += f" material={_world_name(str(material).strip())}"
            lines.append(line)
        elif kind == "chip":
            dims = d.get("dims", (8, 8, 8))
            mask = int(_first_present(d, "mask", "axiom_mask", default=0))
            voxel = _first_present(d, "voxel", "voxel_size", default=1e-4)
            lines.append(
                f"{p2}chip {did} mask={mask} dims={int(dims[0])},{int(dims[1])},{int(dims[2])}"
                f" voxel={_world_num(voxel)} origin={_world_nums(d.get('origin', (0.0, 0.0, 0.0)))}"
            )
        elif kind == "acoustic_body":
            material = _world_name(str(d.get("material") or "metal"))
            graph_val = _first_present(d, "graph", "graph_json", default={})
            lines.append(
                f"{p2}acoustic_body {did} {_physics_pose_fields(d)} material={material} graph={_gj(graph_val)}"
            )
        elif kind in ("circuit", "analog_circuit"):
            graph_val = _first_present(d, "graph", "graph_json", default={})
            lines.append(
                f"{p2}circuit {did} {_physics_pose_fields(d)} graph={_gj(graph_val)}"
            )
        elif kind == "visual_mesh":
            line = f"{p2}visual_mesh {did} {_physics_pose_fields(d)}"
            scale = [float(c) for c in (d.get("scale") or (1.0, 1.0, 1.0))]
            if scale != [1.0, 1.0, 1.0]:
                line += f" scale={_world_nums(scale)}"
            if _first_present(d, "is_environment_shell", "shell", default=False):
                line += " shell=true"
            asset = _first_present(d, "asset_path", "asset")
            if asset is not None:
                line += f" asset={_quote(str(asset))}"
            mat_ov = _first_present(d, "material_override", "material")
            if mat_ov is not None:
                line += f" material={_quote(str(mat_ov))}"
            if d.get("parent") is not None:
                line += f" parent={_world_name(str(d['parent']))}"
            if d.get("fit_height") is not None:
                line += f" fit_height={_world_num(d['fit_height'])}"
            if d.get("unlit") is not None:
                line += f" unlit={'true' if d['unlit'] else 'false'}"
            col_rgb = _first_present(d, "color_rgb", "color")
            if col_rgb is not None:
                line += f" color={_world_nums(col_rgb)}"
            for fk in ("roughness", "metallic", "emissive", "opacity"):
                if d.get(fk) is not None:
                    line += f" {fk}={_world_num(d[fk])}"
            if d.get("enabled") is not None:
                line += f" enabled={'true' if d['enabled'] else 'false'}"
            if d.get("role") is not None:
                line += f" role={_world_name(str(d['role']))}"
            if d.get("handles") is not None:
                line += f" handles={_quote(str(d['handles']))}"
            surf = _first_present(d, "surface_shader", "surface")
            if surf is not None:
                line += f" surface={_quote(str(surf))}"
            graph_val = _first_present(d, "graph", "geo_graph")
            if graph_val is not None:
                line += f" graph={_gj(graph_val)}"
            lines.append(line)
        elif kind == "visual_text":
            text = str(d.get("text", ""))
            size_m = float(_first_present(d, "size_m", "size", default=0.075))
            col_rgb = _first_present(d, "color_rgb", "color", default=(1.0, 1.0, 1.0))
            line = (
                f"{p2}visual_text {did} {_physics_pose_fields(d)}"
                f" text={_quote(text)} size={_world_num(size_m)} color={_world_nums(col_rgb)}"
            )
            scale = [float(c) for c in (d.get("scale") or (1.0, 1.0, 1.0))]
            if scale != [1.0, 1.0, 1.0]:
                line += f" scale={_world_nums(scale)}"
            if d.get("parent") is not None:
                line += f" parent={_world_name(str(d['parent']))}"
            if d.get("font") is not None:
                line += f" font={_quote(str(d['font']))}"
            opac = float(d.get("opacity", 1.0))
            if abs(opac - 1.0) > 0.0:
                line += f" opacity={_world_num(opac)}"
            if not bool(d.get("enabled", True)):
                line += " enabled=false"
            lines.append(line)

    for p in phys.get("ports") or []:
        a_id = _first_present(p, "a", "endpoint_a", default="")
        b_id = _first_present(p, "b", "endpoint_b", default="")
        z0 = _first_present(p, "z0", "z0_impedance", default=1.0)
        line = (
            f"{p2}port {_world_name(str(p['id']))} a={_world_name(str(a_id))}"
            f" b={_world_name(str(b_id))} kind={p['kind']} z0={_world_num(z0)}"
        )
        sub = _first_present(p, "substeps", "multirate_substeps")
        if sub is not None:
            line += f" substeps={int(sub)}"
        lines.append(line)

    for s in phys.get("sensors") or []:
        line = f"{p2}sensor {_world_name(str(s['id']))} kind={s['kind']} {_physics_pose_fields(s)}"
        mount = _first_present(s, "mount", "mount_domain")
        if mount:
            line += f" mount={_world_name(str(mount))}"
        if s.get("width") is not None and s.get("height") is not None:
            line += f" size={int(s['width'])},{int(s['height'])}"
        fov = _first_present(s, "fov", "fov_y_deg")
        if fov is not None:
            line += f" fov={_world_num(fov)}"
        toric = s.get("toric")
        if isinstance(toric, dict) and any(toric.get(k) is not None for k in ("look_at", "framing", "headroom", "frame_x", "avoid")):
            if toric.get("look_at"):
                line += f" look_at={_world_name(str(toric['look_at']))}"
            if toric.get("framing") is not None:
                line += f" framing={_world_name(str(toric['framing']))}"
            if toric.get("headroom") is not None:
                line += f" headroom={_world_num(toric['headroom'])}"
            if toric.get("frame_x") is not None:
                line += f" frame_x={_world_num(toric['frame_x'])}"
            if toric.get("avoid") is not None:
                line += f" avoid={_quote(str(toric['avoid']))}"
        lines.append(line)

    for e in phys.get("emitters") or []:
        pos = _first_present(e, "pos", "position", default=(0.0, 0.0, 0.0))
        vel = _first_present(e, "vel", "velocity", default=(0.0, 0.0, 0.0))
        line = (
            f"{p2}emitter {_world_name(str(e['id']))} kind={e['kind']}"
            f" pos={_world_nums(pos)}"
            f" vel={_world_nums(vel)}"
            f" intensity={_world_num(e.get('intensity', 1.0))}"
        )
        if e.get("radius") is not None:
            line += f" radius={_world_num(e['radius'])}"
        freq = _first_present(e, "freq", "freq_hz")
        if freq is not None:
            line += f" freq={_world_num(freq)}"
        lines.append(line)

    for lt in phys.get("lights") or []:
        color = _first_present(lt, "color_rgb", "color", default=(1.0, 1.0, 1.0))
        line = (
            f"{p2}light {_world_name(str(lt['id']))} kind={lt['kind']} {_physics_pose_fields(lt)}"
            f" color={_world_nums(color)} intensity={_world_num(lt.get('intensity', 1.0))}"
        )
        radius = _first_present(lt, "radius_m", "radius")
        if radius is not None:
            line += f" radius={_world_num(radius)}"
        cone = _first_present(lt, "spot_cone_deg", "cone")
        if cone is not None:
            line += f" cone={_world_num(cone)}"
        if lt.get("shadow_strength") is not None:
            line += f" shadow={_world_num(lt['shadow_strength'])}"
        elif not bool(lt.get("shadow", True)):
            line += " shadow=false"
        env_p = _first_present(lt, "environment_path", "env")
        if env_p is not None:
            line += f" env={_quote(str(env_p))}"
        sh_coeffs = _first_present(lt, "sh_coeffs", "sh")
        if sh_coeffs is not None and len(sh_coeffs) == 27:
            line += f" sh={_world_nums(sh_coeffs)}"
        lines.append(line)

    for ms in phys.get("media_sources") or []:
        media_p = _first_present(ms, "media_path", "media", default="")
        size_m = _first_present(ms, "size_m", "size", default=(1.6, 0.9))
        line = (
            f"{p2}media_source {_world_name(str(ms['id']))} kind={ms['kind']}"
            f" media={_quote(str(media_p))} {_physics_pose_fields(ms)} size={_world_nums(size_m)}"
        )
        start_fl = int(_first_present(ms, "start_flicks", "start", default=0))
        if start_fl != 0:
            line += f" start={start_fl}"
        src_in = int(_first_present(ms, "source_in_flicks", "source_in", default=0))
        if src_in != 0:
            line += f" source_in={src_in}"
        dur_fl = _first_present(ms, "duration_flicks", "dur")
        if dur_fl is not None:
            line += f" dur={int(dur_fl)}"
        rate_s = float(_first_present(ms, "rate_scale", "rate", default=1.0))
        if abs(rate_s - 1.0) > 0.0:
            line += f" rate={_world_num(rate_s)}"
        gain_db = float(_first_present(ms, "gain_db", "gain", default=0.0))
        if gain_db != 0.0:
            line += f" gain={_world_num(gain_db)}"
        if bool(_first_present(ms, "loop_media", "loop", default=False)):
            line += " loop=true"
        if not bool(ms.get("enabled", True)):
            line += " enabled=false"
        lines.append(line)

    for a in phys.get("annotations") or []:
        aid = _world_name(str(a["id"]))
        dom = _world_name(str(a["domain"]))
        port = _world_name(str(a["port"]))
        t_fl = int(_first_present(a, "t_flicks", "t", default=0))
        line = f"{p2}annotate {aid} domain={dom} port={port} t={t_fl}"
        dur = _first_present(a, "duration_flicks", "dur")
        if dur is not None:
            line += f" dur={int(dur)}"
        interp = _normalize_annotation_interp(_first_present(a, "interpolation", "interp"))
        if interp != "linear":
            line += f" interp={interp}"
        origin = _normalize_annotation_origin(a.get("origin"))
        if origin != "user_control":
            line += f" origin={origin}"
        tags = a.get("tags") or {}
        if tags:
            tags_s = json.dumps(
                {str(k): str(v) for k, v in sorted(tags.items())},
                separators=(",", ":"),
                sort_keys=True,
            )
            line += f" tags={_quote(tags_s)}"
        line += f" value={_quote(_fmt_annotation_value_json(a['value']))}"
        lines.append(line)

    return lines


def _output_lines(output: dict[str, Any], depth: int) -> list[str]:
    """Serialize a Layer-E `OutputGraph` dict verbatim to `gauge-lang/src/world.rs::print_output` lines."""
    p1 = "  " * depth
    p2 = "  " * (depth + 1)
    lines = [f"{p1}output"]
    for c in output.get("cuts") or []:
        cid = _world_name(str(c["id"]))
        obs = _world_name(str(_first_present(c, "observer_id", "observer", default="")))
        out_s = int(_first_present(c, "out_start_flicks", "out", default=0))
        dur = int(_first_present(c, "duration_flicks", "dur", default=0))
        ws = int(_first_present(c, "world_start_flicks", "world", default=0))
        line = f"{p2}cut {cid} observer={obs} out={out_s} dur={dur} world={ws}"
        layer = int(c.get("layer", 0))
        if layer != 0:
            line += f" layer={layer}"
        scale = float(_first_present(c, "time_scale", "scale", default=1.0))
        if abs(scale - 1.0) > 0.0:
            line += f" scale={_world_num(scale)}"
        aobs = _first_present(c, "audio_observer_id", "audio_observer")
        if aobs is not None:
            line += f" audio_observer={_world_name(str(aobs))}"
        aoff = int(_first_present(c, "audio_offset_flicks", "audio_offset", default=0))
        if aoff != 0:
            line += f" audio_offset={aoff}"
        tr = c.get("transition")
        if tr is not None:
            line += f" transition={_world_name(str(tr))}"
        tr_d = int(_first_present(c, "transition_flicks", "trans_dur", default=0))
        if tr_d != 0:
            line += f" trans_dur={tr_d}"
        tr_code = _first_present(c, "transition_code", "trans_code")
        if tr_code is not None:
            line += f" trans_code={_quote(str(tr_code))}"
        tr_aux = _first_present(c, "transition_aux", "trans_aux")
        if tr_aux is not None:
            line += f" trans_aux={_world_name(str(tr_aux))}"
        tr_align = _first_present(c, "transition_align", "trans_align")
        if tr_align is not None and str(tr_align) != "center":
            line += f" trans_align={str(tr_align)}"
        ac = c.get("audio_crossfade")
        if ac is not None:
            line += f" audio_crossfade={_world_name(str(ac))}"
        rn = _first_present(c, "rect_norm", "rect")
        if rn is not None and [float(x) for x in rn] != [0.0, 0.0, 1.0, 1.0]:
            line += f" rect={_world_nums(rn)}"
        if c.get("blend") is not None:
            line += f" blend={_world_name(str(c['blend']))}"
        opac = float(c.get("opacity", 1.0))
        if abs(opac - 1.0) > 0.0:
            line += f" opacity={_world_num(opac)}"
        lines.append(line)
    for kw, key in (("optical_op", "optical_ops"), ("audio_op", "audio_ops")):
        for op in output.get(key) or []:
            line = f"{p2}{kw} {_world_name(str(op['id']))} kind={_world_name(str(op['kind']))}"
            if op.get("op") is not None:
                line += f" op={_world_name(str(op['op']))}"
            if op.get("code") is not None:
                line += f" code={_quote(str(op['code']))}"
            if op.get("aux") is not None:
                line += f" aux={_world_name(str(op['aux']))}"
            asset = _first_present(op, "asset_path", "asset")
            if asset is not None:
                line += f" asset={_quote(str(asset))}"
            st = _first_present(op, "start_flicks", "start")
            if st is not None:
                line += f" start={int(st)}"
            du = _first_present(op, "duration_flicks", "dur")
            if du is not None:
                line += f" dur={int(du)}"
            if op.get("blend") is not None:
                line += f" blend={_world_name(str(op['blend']))}"
            opac = float(op.get("opacity", 1.0))
            if abs(opac - 1.0) > 0.0:
                line += f" opacity={_world_num(opac)}"
            mix = float(op.get("mix", 1.0))
            if abs(mix - 1.0) > 0.0:
                line += f" mix={_world_num(mix)}"
            if not bool(op.get("enabled", True)):
                line += " enabled=false"
            params = op.get("params") or {}
            if params:
                pj = json.dumps(
                    {str(k): float(v) for k, v in sorted(params.items())},
                    separators=(",", ":"),
                    sort_keys=True,
                )
                line += f" params={_quote(pj)}"
            lines.append(line)
    for ov in output.get("overlays") or []:
        ovid = _world_name(str(ov["id"]))
        kind = str(ov.get("kind", "title"))
        start = int(_first_present(ov, "start_flicks", "start", default=0))
        dur = int(_first_present(ov, "duration_flicks", "dur", default=0))
        rect = _first_present(ov, "rect_norm", "rect", default=(0.0, 0.0, 1.0, 1.0))
        line = f"{p2}overlay {ovid} kind={kind} start={start} dur={dur} rect={_world_nums(rect)}"
        stage = ov.get("stage")
        if stage is not None and str(stage) != "post_grade":
            line += f" stage={stage}"
        z = int(_first_present(ov, "z_order", "z", default=0))
        if z != 0:
            line += f" z={z}"
        opac = float(ov.get("opacity", 1.0))
        if abs(opac - 1.0) > 0.0:
            line += f" opacity={_world_num(opac)}"
        if ov.get("blend") is not None:
            line += f" blend={_world_name(str(ov['blend']))}"
        if not bool(ov.get("enabled", True)):
            line += " enabled=false"
        if ov.get("text") is not None:
            line += f" text={_quote(str(ov['text']))}"
        asset = _first_present(ov, "asset_path", "asset")
        if asset is not None:
            line += f" asset={_quote(str(asset))}"
        style = ov.get("style") or {}
        if style:
            sj = json.dumps(
                {str(k): str(v) for k, v in sorted(style.items())},
                separators=(",", ":"),
                sort_keys=True,
            )
            line += f" style={_quote(sj)}"
        lines.append(line)
    return lines


def world_lines(world: dict[str, Any] | None, depth: int = 1) -> list[str]:
    """A sequence's 4D world as the lines its document writes under the sequence's line,
    `depth` levels in: the form `gauge check --view` gives it as (`world` of a sequence).

    Supports canonical Right-Handed Y-up SI meter worlds (`frame=metric_y_up`, default, omitted on
    print), multirate `Flicks` clock strata (`strata=O,M,A[,U]`), declarative Layer-P `physics`
    blocks, thin Layer-E `output` blocks, and legacy Y-down frame-height worlds
    (`frame=legacy_y_down`).
    """
    if not world:
        return []
    pad = "  " * depth
    head = "world"
    frame = world.get("frame")
    if frame == "legacy_y_down":
        head += " frame=legacy_y_down"
    strata = world.get("clock_strata")
    if strata is not None:
        if isinstance(strata, dict):
            o_hz = int(strata["optical_hz"])
            m_hz = int(strata["macro_hz"])
            a_hz = int(strata["acoustic_hz"])
            u_hz = strata.get("micro_hz")
            head += (
                f" strata={o_hz},{m_hz},{a_hz},{int(u_hz)}"
                if u_hz is not None
                else f" strata={o_hz},{m_hz},{a_hz}"
            )
        else:
            vals = [int(v) for v in strata if v is not None]
            if len(vals) in (3, 4):
                head += " strata=" + ",".join(str(v) for v in vals)
    if world.get("fps") is not None:
        head += f" fps={_world_num(world['fps'])}"
    if world.get("seconds") is not None:
        head += f" seconds={_world_num(world['seconds'])}"
    for key, word in (("light_order", "lights"), ("object_order", "objects")):
        if world.get(key):
            head += f" {word}=" + ",".join(str(i) for i in world[key])
    lines = [pad + head]
    inner = pad + "  "
    for key in world.get("base_camera") or []:
        lines.append(
            inner
            + "camera "
            + " ".join(f"{n}={_world_num(key[n])}" for n in ("t", "x", "y", "z", "pan", "tilt", "roll", "fov"))
        )
    for light in world.get("auto_lights") or []:
        line = f"{inner}light {light['id']}"
        said = light.get("said")
        if said is not None:
            line += (
                f" kind={_world_name(str(said['kind']))} at={_world_nums(said['pos'])}"
                f" color={_world_name(str(said['color']))} intensity={_world_num(said['intensity'])}"
                f" shadow={_world_num(said['shadow'])}"
            )
            if said.get("size") is not None:
                line += f" size={_world_num(said['size'])}"
            if said.get("image") is not None:
                line += f" image={_quote(str(said['image']))}"
            if said.get("sh_coeffs") is not None:
                line += f" sh={_world_nums(said['sh_coeffs'])}" if said["sh_coeffs"] else ' sh=""'
        lines.append(line)
    for obj in world.get("objects") or []:
        line = f"{inner}object {obj['id']}"
        if obj.get("retime") is not None:
            line += f" retime={_world_nums(obj['retime'])}"
        if "parent" in obj:
            line += f" parent={obj['parent']}" if obj["parent"] else ' parent=""'
        for key in ("mid", "min", "max"):
            if obj.get(key) is not None:
                line += f" {key}={_world_nums(obj[key])}"
        lines.append(line)
        for key in obj.get("base") or []:
            kline = f"{inner}  key t={_world_num(key['t'])} at={_world_nums(key['at'])}"
            if key.get("turn") is not None:
                kline += f" turn={_world_nums(key['turn'])}"
            if key.get("q") is not None:
                kline += f" q={_world_nums(key['q'])}"
            lines.append(kline)
        for word in ("has", "said"):
            values = obj.get(word) or {}
            if values:
                lines.append(
                    f"{inner}  {word} " + " ".join(f"{n}={_world_said(values[n])}" for n in sorted(values))
                )
    if world.get("physics") is not None:
        lines.extend(_physics_lines(world["physics"], depth + 1))
    if world.get("output") is not None:
        lines.extend(_output_lines(world["output"], depth + 1))
    return lines


def _coerce_enabled(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "false"):
        return text == "true"
    raise ValueError(f"clip `enabled` must be True or False, got {value!r}")


def _fmt_speed(value: Any, rate: float = 30.0) -> str:
    """Format a clip speed (constant float/int, ratio string `'1/2'`, raw ramp `'{...}'`, or dict)."""
    if isinstance(value, str):
        s = value.strip()
        if not s:
            raise ValueError("speed string must not be empty")
        return s
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return _fmt_num(value)
    if isinstance(value, dict):
        parts: list[str] = []
        for t, val in value.items():
            ts = _fmt_time(t, rate)
            if isinstance(val, tuple) and len(val) == 2:
                v_raw, interp = val
                v_str = v_raw.strip() if isinstance(v_raw, str) else _fmt_num(v_raw)
                parts.append(f"{ts}:{v_str}:{interp}")
            else:
                v_str = val.strip() if isinstance(val, str) else _fmt_num(val)
                parts.append(f"{ts}:{v_str}")
        return "{" + " ".join(parts) + "}"
    return _fmt_value(value, rate, key="speed")


def _fmt_mask_outline_val(kind: str, val: Any, *, quote_points: bool) -> str:
    if kind in ("rect", "ellipse"):
        if isinstance(val, str):
            return val.strip()
        vals = [float(v) for v in val]
        if len(vals) != 4:
            raise ValueError(f"mask `{kind}` expects 4 numbers")
        return ",".join(_fmt_num(v) for v in vals)
    # kind == "points"
    if isinstance(val, str):
        s = val.strip()
        return _quote(s) if quote_points else s.replace(" ", ";")
    sep = " " if quote_points else ";"
    pts = sep.join(",".join(_fmt_num(float(c)) for c in pt) for pt in val)
    return _quote(pts) if quote_points else pts


def _fmt_mask_outline(
    *,
    rect: Iterable[float] | str | dict[Any, Any] | None = None,
    ellipse: Iterable[float] | str | dict[Any, Any] | None = None,
    points: Iterable[Iterable[float]] | str | dict[Any, Any] | None = None,
    rate: float = 30.0,
) -> tuple[str, str]:
    given = sum(x is not None for x in (rect, ellipse, points))
    if given != 1:
        raise ValueError("mask requires exactly one of `rect`, `ellipse`, or `points`")
    if rect is not None:
        kind, raw = "rect", rect
    elif ellipse is not None:
        kind, raw = "ellipse", ellipse
    else:
        assert points is not None
        kind, raw = "points", points
    if isinstance(raw, dict):
        parts: list[str] = []
        for t, val in raw.items():
            ts = _fmt_time(t, rate)
            if (
                isinstance(val, tuple)
                and len(val) == 2
                and isinstance(val[1], str)
                and (not isinstance(val[0], (int, float)))
            ):
                outline_s = _fmt_mask_outline_val(kind, val[0], quote_points=False)
                parts.append(f"{ts}:{outline_s}:{val[1]}")
            else:
                outline_s = _fmt_mask_outline_val(kind, val, quote_points=False)
                parts.append(f"{ts}:{outline_s}")
        return kind, "{" + " ".join(parts) + "}"
    return kind, _fmt_mask_outline_val(kind, raw, quote_points=True)


@dataclass
class _ClipNode:
    id: str
    content: str
    at: str
    dur: str
    track: str
    props: dict[str, Any] = field(default_factory=dict)
    effects: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    masks: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    parent: str | None = None
    name: str | None = None
    enabled: bool = True
    # The clip's role (`ROLES`), or None to leave a live clip's as its document has it.
    role: str | None = None
    speed_val: Any = None
    link_group: str | None = None


class ClipRef:
    """Handle to a placed clip supporting fluent `.fx(...)`, `.mask(...)`, `.speed(...)`, `.set(...)`, `.parent_to(...)`, and `.disable()`."""

    def __init__(self, seq: Sequence, node: _ClipNode) -> None:
        self._seq = seq
        self._node = node

    @property
    def id(self) -> str:
        return self._node.id

    def set(self, **props: Any) -> ClipRef:
        """Set clip parameters. `enabled=False` turns the clip off (it stays in the document),
        and `role="shell"` or `"plate"` makes a mesh part of a 4D world's environment."""
        if "enabled" in props:
            self._node.enabled = _coerce_enabled(props.pop("enabled"))
        if "role" in props:
            self._node.role = _coerce_role(props.pop("role"))
        self._node.props.update(props)
        return self

    def disable(self) -> ClipRef:
        """Keep the clip in the document but out of the picture and the sound (`enabled=false`)."""
        self._node.enabled = False
        return self

    def enable(self) -> ClipRef:
        self._node.enabled = True
        return self

    def speed(self, value: float | int | dict[Any, Any] | str) -> ClipRef:
        """Set constant speed (`2.0`, `0.5`, `-1.0`) or speed ramp keyframes (`{0: 1.0, 24: 0.25}`)."""
        self._node.speed_val = value
        return self

    def mask(
        self,
        name: str,
        *,
        rect: Iterable[float] | str | dict[Any, Any] | None = None,
        ellipse: Iterable[float] | str | dict[Any, Any] | None = None,
        points: Iterable[Iterable[float]] | str | dict[Any, Any] | None = None,
        closed: bool | None = None,
        mode: str | None = None,
        inverted: bool | None = None,
        feather: Any = None,
        opacity: Any = None,
        expansion: Any = None,
    ) -> ClipRef:
        """Attach a vector mask (`rect`, `ellipse`, or `points`) to this clip."""
        outline_key, outline_val = _fmt_mask_outline(
            rect=rect, ellipse=ellipse, points=points, rate=float(self._seq.rate)
        )
        spec: dict[str, Any] = {
            "_outline_key": outline_key,
            "_outline_val": outline_val,
        }
        if closed is not None:
            spec["closed"] = bool(closed)
        if mode is not None:
            spec["mode"] = str(mode)
        if inverted is not None:
            spec["inverted"] = bool(inverted)
        if feather is not None:
            spec["feather"] = feather
        if opacity is not None:
            spec["opacity"] = opacity
        if expansion is not None:
            spec["expansion"] = expansion
        self._node.masks.append((str(name), spec))
        return self

    def fx(self, effect: str | Any, **params: Any) -> ClipRef:
        self._node.effects.append(_coerce_fx(effect, params))
        return self

    def parent_to(self, parent: ClipRef | str) -> ClipRef:
        self._node.parent = parent.id if isinstance(parent, ClipRef) else str(parent)
        return self


def _coerce_fx(effect: str | Any, params: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    from .kernel import AudioKernel, Kernel, Transition

    if isinstance(effect, Transition):
        raise TypeError(
            "expected a Kernel, AudioKernel, or effect id string, not a Transition (use seq.transition(..., fx=...))"
        )
    if isinstance(effect, (Kernel, AudioKernel)):
        return (effect.fx, {**effect.params, **params})
    return (str(effect), dict(params))


def _fmt_warp_cmd(warp: dict[str, Any], rate: float, *, compose: bool = False) -> str:
    knot_parts: list[str] = []
    for obs, world, interp in warp["knots"]:
        obs_s = _fmt_time(obs, rate)
        world_s = _fmt_time(world, rate)
        suffix = f"@{interp}" if interp and interp != "linear" else ""
        knot_parts.append(f"{obs_s}->{world_s}{suffix}")
    prefix = "warp compose " if compose else "warp "
    cmd = prefix + "knots={" + " ".join(knot_parts) + "}"
    if warp.get("before") is not None and abs(float(warp["before"]) - 1.0) > 1e-12:
        cmd += f" before={_fmt_num(warp['before'])}"
    if warp.get("after") is not None and abs(float(warp["after"]) - 1.0) > 1e-12:
        cmd += f" after={_fmt_num(warp['after'])}"
    return cmd


@dataclass
class _Track:
    id: str
    kind: str  # "video" | "audio" | "subtitle"
    name: str | None = None
    enabled: bool = True
    locked: bool = False
    muted: bool = False
    solo: bool = False
    role: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    effects: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    clips: list[_ClipNode] = field(default_factory=list)


class Sequence:
    """One timeline sequence inside a [`Project`]."""

    def __init__(
        self,
        project: Project,
        id: str,
        rate: int | float = 30,
        size: tuple[int, int] = (1280, 720),
        audio_hz: int = 48000,
        name: str | None = None,
        *,
        metres: float | None = None,
        color: str | None = None,
        start: str | None = None,
    ) -> None:
        self._project = project
        self.id = id
        self.rate = rate
        self.size = size
        self.audio_hz = audio_hz
        self.name = name
        self.metres = metres
        self.color = color
        self.start = start
        self._tracks: dict[str, _Track] = {}
        self._track_order: list[str] = []
        self._transitions: list[tuple[str, str, str, str, str, str, str, dict[str, Any]]] = []
        self._markers: list[dict[str, Any]] = []
        self._links: list[tuple[list[str], str | None]] = []
        self._attaches: list[tuple[list[str], str]] = []
        self._warps: list[dict[str, Any]] = []
        self._auto_idx = 0
        # The sequence's 4D world (`world_lines`' form), None for none, or `UNSAID` to leave a
        # live document's as it is.
        self.world: Any = UNSAID

    def _next_id(self, prefix: str) -> str:
        return self._project._next_id(prefix)

    def warp(
        self,
        knots: Iterable[tuple[Any, ...]],
        *,
        before: float | None = None,
        after: float | None = None,
    ) -> Sequence:
        """Attach (or compose) a piecewise sequence `TimeWarp` (`knots=[(obs, world[, interp]), ...]`)."""
        parsed: list[tuple[Any, Any, str | None]] = []
        valid_interps = frozenset({"linear", "hold", "step", "ease_in", "ease_out", "smoothstep", "smooth"})
        for knot in knots:
            if len(knot) == 2:
                obs, world = knot
                interp = None
            elif len(knot) == 3:
                obs, world, interp = knot
                interp = str(interp).strip() if interp is not None else None
                if interp is not None and interp not in valid_interps:
                    raise ValueError(f"unknown warp interpolation `{interp}`")
            else:
                raise ValueError(f"warp knot must be (obs, world) or (obs, world, interp), got {knot!r}")
            parsed.append((obs, world, interp))
        if not parsed:
            raise ValueError("warp() requires at least one knot")
        if before is not None and not math.isfinite(float(before)):
            raise ValueError(f"warp `before` must be finite, got {before!r}")
        if after is not None and not math.isfinite(float(after)):
            raise ValueError(f"warp `after` must be finite, got {after!r}")
        self._warps.append({"knots": parsed, "before": before, "after": after})
        return self

    def track(
        self,
        id: str,
        kind: str = "video",
        name: str | None = None,
        *,
        enabled: bool | None = None,
        locked: bool | None = None,
        muted: bool | None = None,
        solo: bool | None = None,
        role: str | None = None,
        gain: Any = None,
        pan: Any = None,
        effects: Iterable[Any] | None = None,
        **params: Any,
    ) -> _Track:
        p = dict(params)
        if gain is not None:
            p["gain"] = gain
        if pan is not None:
            p["pan"] = pan
        if id not in self._tracks:
            self._tracks[id] = _Track(
                id=id,
                kind=kind,
                name=name,
                enabled=True if enabled is None else bool(enabled),
                locked=False if locked is None else bool(locked),
                muted=False if muted is None else bool(muted),
                solo=False if solo is None else bool(solo),
                role=role,
                params=p,
            )
            self._track_order.append(id)
        else:
            tr = self._tracks[id]
            if tr.kind != kind:
                raise ValueError(
                    f"track `{id}` already exists with kind `{tr.kind}`, cannot reuse as `{kind}`"
                )
            if name is not None:
                tr.name = name
            if enabled is not None:
                tr.enabled = bool(enabled)
            if locked is not None:
                tr.locked = bool(locked)
            if muted is not None:
                tr.muted = bool(muted)
            if solo is not None:
                tr.solo = bool(solo)
            if role is not None:
                tr.role = role
            if p:
                tr.params.update(p)
        tr = self._tracks[id]
        if effects:
            for fx_item in effects:
                if isinstance(fx_item, tuple) and len(fx_item) == 2 and isinstance(fx_item[1], dict):
                    self.track_fx(id, fx_item[0], **fx_item[1])
                else:
                    self.track_fx(id, fx_item)
        return tr

    def track_fx(self, track_id: str, effect: str | Any, **params: Any) -> _Track:
        """Append an insert effect (including [`AudioKernel`]) to an audio track."""
        if track_id not in self._tracks:
            self.track(track_id, kind="audio")
        tr = self._tracks[track_id]
        tr.effects.append(_coerce_fx(effect, params))
        return tr

    def _place(
        self,
        id: str | None,
        content: str,
        at: str | int | float,
        dur: str | int | float,
        track: str,
        kind: str = "video",
        track_name: str | None = None,
        parent: ClipRef | str | None = None,
        name: str | None = None,
        props: dict[str, Any] | None = None,
    ) -> ClipRef:
        tr = self.track(track, kind=kind, name=track_name)
        cid = self._project._claim_id(id) if id else self._next_id("c")
        clip_props = dict(props or {})
        # `enabled` and `role` are a clip's attributes, not a generator's parameters: every
        # builder takes `enabled=False` and `role=`.
        enabled = _coerce_enabled(clip_props.pop("enabled", True))
        role = _coerce_role(clip_props.pop("role")) if clip_props.get("role") is not None else None
        clip_props.pop("role", None)
        node = _ClipNode(
            id=cid,
            content=content,
            at=_fmt_time(at, float(self.rate)),
            dur=_fmt_time(dur, float(self.rate)),
            track=track,
            props=clip_props,
            parent=parent.id if isinstance(parent, ClipRef) else parent,
            name=name,
            enabled=enabled,
            role=role,
        )
        tr.clips.append(node)
        return ClipRef(self, node)

    def mesh(
        self,
        id: str | None = None,
        *,
        file: str | Path | None = None,
        kind: str | None = None,
        geo: Any = None,
        at: str | int | float = "0f",
        dur: str | int | float = "48f",
        track: str = "V2",
        parent: ClipRef | str | None = None,
        unlit: str | bool | None = None,
        handles: str | None = None,
        geodesic: bool | None = None,
        cubic: bool | None = None,
        **props: Any,
    ) -> ClipRef:
        p = dict(props)
        if file is not None:
            p["file"] = Path(file)
        if kind is not None:
            p["kind"] = kind
        if geo is not None:
            if hasattr(geo, "to_json"):
                p["geo"] = geo.to_json()
            elif isinstance(geo, dict):
                p["geo"] = json.dumps(geo, separators=(",", ":"), allow_nan=False)
            else:
                p["geo"] = str(geo)
        if unlit is not None:
            if isinstance(unlit, bool):
                p["unlit"] = "true" if unlit else "false"
            else:
                mode = str(unlit).strip().lower()
                if mode not in ("auto", "true", "false"):
                    raise ValueError(f"mesh `unlit` must be 'auto', 'true', or 'false', got {unlit!r}")
                p["unlit"] = mode
        if handles is not None:
            p["handles"] = str(handles)
        if geodesic is not None:
            p["geodesic"] = bool(geodesic)
        if cubic is not None:
            p["cubic"] = bool(cubic)
        p.setdefault("three_d", True)
        return self._place(id or self._next_id("mesh"), "gen=mesh@1", at, dur, track, parent=parent, props=p)

    def shape(
        self,
        id: str | None = None,
        *,
        kind: str = "rect",
        at: str | int | float = "0f",
        dur: str | int | float = "48f",
        track: str = "V1",
        parent: ClipRef | str | None = None,
        **props: Any,
    ) -> ClipRef:
        p = {"kind": kind, **props}
        return self._place(id or self._next_id("shp"), "gen=shape@1", at, dur, track, parent=parent, props=p)

    def solid(
        self,
        id: str | None = None,
        *,
        color: str = "#000000",
        at: str | int | float = "0f",
        dur: str | int | float = "48f",
        track: str = "V1",
        parent: ClipRef | str | None = None,
        **props: Any,
    ) -> ClipRef:
        p = {"color": color, **props}
        return self._place(id or self._next_id("sol"), "gen=solid@1", at, dur, track, parent=parent, props=p)

    def adjustment(
        self,
        id: str | None = None,
        *,
        at: str | int | float = "0f",
        dur: str | int | float = "48f",
        track: str = "V4",
        parent: ClipRef | str | None = None,
        **props: Any,
    ) -> ClipRef:
        return self._place(
            id or self._next_id("adj"), "gen=adjustment@1", at, dur, track, parent=parent, props=props
        )

    def title(
        self,
        text: str,
        id: str | None = None,
        *,
        at: str | int | float = "0f",
        dur: str | int | float = "48f",
        track: str = "V5",
        **props: Any,
    ) -> ClipRef:
        p = {"text": str(text), **props}
        if "spans" in p and isinstance(p["spans"], (list, tuple)):
            p["spans"] = json.dumps(list(p["spans"]), separators=(",", ":"))
        return self._place(id or self._next_id("txt"), "gen=title@1", at, dur, track, props=p)

    def pill_subtitle(
        self,
        text: str,
        *,
        at: str | int | float,
        dur: str | int | float,
        prefix: str = "sub",
        bg_track: str = "V4",
        txt_track: str = "V5",
        x: float = 0.0,
        y: float = 0.38,
        bg: str = "#141422",
        bg_opacity: float = 0.86,
        color: str = "#ffffff",
        size: float = 0.044,
        weight: int = 700,
    ) -> tuple[ClipRef, ClipRef]:
        """Place a clean pill backdrop + centered text clip pair."""
        units = sum(0.62 if ord(ch) < 128 else 1.05 for ch in text)
        pw = max(0.20, min(1.65, units * size + 0.09))
        ph = max(0.06, min(0.26, size * 1.55 + 0.044))
        c_bg = self.shape(
            self._next_id(f"{prefix}_bg"),
            kind="rect",
            at=at,
            dur=dur,
            track=bg_track,
            x=x,
            y=y,
            width=pw,
            height=ph,
            round=0.022,
            fill=bg,
            opacity=bg_opacity,
        )
        c_txt = self.title(
            text,
            id=self._next_id(f"{prefix}_txt"),
            at=at,
            dur=dur,
            track=txt_track,
            x=x,
            y=y,
            size=size,
            color=color,
            weight=weight,
        )
        return (c_bg, c_txt)

    def video(
        self,
        media_id: str,
        id: str | None = None,
        *,
        at: str | int | float = "0f",
        dur: str | int | float = "48f",
        src: str | int | float = "0f",
        track: str = "V1",
        **props: Any,
    ) -> ClipRef:
        content = f"media={media_id} src={_fmt_time(src, float(self.rate))}"
        return self._place(id or self._next_id("vid"), content, at, dur, track, props=props)

    def seq_clip(
        self,
        seq_id: str,
        id: str | None = None,
        *,
        at: str | int | float = "0f",
        dur: str | int | float = "48f",
        src: str | int | float = "0f",
        track: str = "V1",
        **props: Any,
    ) -> ClipRef:
        content = f"seq={seq_id} src={_fmt_time(src, float(self.rate))}"
        return self._place(id or self._next_id("sqc"), content, at, dur, track, props=props)

    def audio(
        self,
        media_id: str,
        id: str | None = None,
        *,
        at: str | int | float = "0f",
        dur: str | int | float = "48f",
        src: str | int | float = "0f",
        track: str = "A1",
        **props: Any,
    ) -> ClipRef:
        content = f"media={media_id} src={_fmt_time(src, float(self.rate))}"
        return self._place(
            id or self._next_id("aud"), content, at, dur, track, kind="audio", props=props
        )

    def audio_atomic(
        self,
        id: str | None = None,
        *,
        graph: str | dict[str, Any] | Any | None = None,
        file: str | Path | None = None,
        at: str | int | float = "0f",
        dur: str | int | float = "48f",
        track: str = "A1",
        **props: Any,
    ) -> ClipRef:
        """Place a `gen=audio.atomic@1` 5-Atom Exterior-GENERIC sound graph clip on an audio track."""
        p = dict(props)
        if graph is not None:
            graph_obj = graph.to_spec() if hasattr(graph, "to_spec") else graph
            p["graph"] = (
                graph_obj
                if isinstance(graph_obj, str)
                else json.dumps(graph_obj, separators=(",", ":"))
            )
        if file is not None:
            p["file"] = Path(file)
        return self._place(
            id or self._next_id("atomic"),
            "gen=audio.atomic@1",
            at,
            dur,
            track,
            kind="audio",
            props=p,
        )

    def audio_foley(
        self,
        id: str | None = None,
        *,
        events: str | list[Any] | tuple[Any, ...] | None = None,
        file: str | Path | None = None,
        material: str | None = None,
        scale: float | int | None = None,
        listener_x: float | int | None = None,
        listener_y: float | int | None = None,
        listener_z: float | int | None = None,
        listener_yaw: float | int | None = None,
        at: str | int | float = "0f",
        dur: str | int | float = "48f",
        track: str = "A1",
        **props: Any,
    ) -> ClipRef:
        """Place a `gen=audio.foley@1` physics-synced modal foley clip on an audio track."""
        p = dict(props)
        if events is not None:
            p["events"] = (
                events
                if isinstance(events, str)
                else json.dumps(list(events), separators=(",", ":"))
            )
        if file is not None:
            p["file"] = Path(file)
        if material is not None:
            p["material"] = str(material)
        if scale is not None:
            p["scale"] = scale
        if listener_x is not None:
            p["listener_x"] = listener_x
        if listener_y is not None:
            p["listener_y"] = listener_y
        if listener_z is not None:
            p["listener_z"] = listener_z
        if listener_yaw is not None:
            p["listener_yaw"] = listener_yaw
        return self._place(
            id or self._next_id("fol"), "gen=audio.foley@1", at, dur, track, kind="audio", props=p
        )

    def camera(
        self,
        id: str | None = None,
        *,
        at: str | int | float = "0f",
        dur: str | int | float = "48f",
        track: str = "CAM",
        look_at: ClipRef | str | None = None,
        parent: ClipRef | str | None = None,
        geodesic: bool | None = None,
        cubic: bool | None = None,
        **props: Any,
    ) -> ClipRef:
        p = dict(props)
        if look_at is not None:
            p["look_at"] = look_at.id if isinstance(look_at, ClipRef) else str(look_at)
        if geodesic is not None:
            p["geodesic"] = bool(geodesic)
        if cubic is not None:
            p["cubic"] = bool(cubic)
        cam_id = id if id is not None else ("cam" if "cam" not in self._project._used_ids else self._next_id("cam"))
        return self._place(
            cam_id, "gen=camera@1", at, dur, track, track_name="Camera", parent=parent, props=p
        )

    def light(
        self,
        id: str | None = None,
        *,
        kind: str = "point",
        at: str | int | float = "0f",
        dur: str | int | float = "48f",
        track: str = "L1",
        color: str = "#ffffff",
        intensity: float = 1.0,
        x: float = 0.0,
        y: float = 0.0,
        z: float = 0.0,
        shadow: float = 0.0,
        size: float | None = None,
        image: str | None = None,
        sh_coeffs: str | list[float] | tuple[float, ...] | None = None,
        **props: Any,
    ) -> ClipRef:
        p: dict[str, Any] = {
            "kind": kind,
            "color": color,
            "intensity": intensity,
        }
        if kind not in ("ambient", "sh"):
            p["x"] = x
            p["y"] = y
            p["z"] = z
            if shadow != 0.0:
                p["shadow"] = shadow
        if size is not None:
            p["size"] = size
        if image is not None:
            p["image"] = image
        if sh_coeffs is not None:
            if isinstance(sh_coeffs, str):
                p["sh_coeffs"] = sh_coeffs
            else:
                vals = [float(v) for v in sh_coeffs]
                if len(vals) != 27:
                    raise ValueError(f"light `sh_coeffs` expects 27 floats, got {len(vals)}")
                p["sh_coeffs"] = ",".join(_fmt_num(v) for v in vals)
        if props:
            p.update(props)
        return self._place(id or self._next_id("lgt"), "gen=light@1", at, dur, track, props=p)

    def light_rig(
        self,
        preset: str = "studio",
        *,
        at: str | int | float = "0f",
        dur: str | int | float = "48f",
        intensity: float = 1.0,
        shadow: float = 0.35,
        prefix: str | None = None,
        tracks: tuple[str, str, str] = ("L1", "L2", "L3"),
    ) -> list[ClipRef]:
        """Place a clean 3-point PBR light rig (`studio`, `dramatic`, `sunset`, `neon`, `daylight`)."""
        presets = _light_rigs(shadow)
        key = preset.lower()
        if key not in presets:
            raise ValueError(f"unknown light_rig preset `{preset}` (expected {sorted(presets)})")
        if prefix is None:
            default_taken = any(
                f"lgt_{suffix}" in self._project._used_ids for suffix, *_ in presets[key]
            )
            eff_prefix = self._next_id("lgt") if default_taken else "lgt"
        else:
            eff_prefix = prefix
        out: list[ClipRef] = []
        for (suffix, kind, col, base_i, x, y, z, sh, sz), tr in zip(presets[key], tracks):
            out.append(
                self.light(
                    id=f"{eff_prefix}_{suffix}",
                    kind=kind,
                    at=at,
                    dur=dur,
                    track=tr,
                    color=col,
                    intensity=round(base_i * intensity, 4),
                    x=x,
                    y=y,
                    z=z,
                    shadow=sh,
                    size=sz,
                )
            )
        return out

    def transition(
        self,
        from_clip: ClipRef | str,
        to_clip: ClipRef | str,
        *,
        id: str | None = None,
        fx: str | Any = "kernel.transition@1",
        dur: str | int | float = "12f",
        align: str = "center",
        track: str | None = None,
        **params: Any,
    ) -> str:
        from .kernel import Kernel, Transition

        if isinstance(fx, Kernel):
            raise TypeError(
                "Sequence.transition() expects a Transition or transition id string, not a Kernel (use clip.fx(...))"
            )
        if isinstance(fx, Transition):
            fx_id = fx.fx
            merged = {**fx.params, **params}
        else:
            fx_id = str(fx)
            merged = dict(params)
        a = from_clip.id if isinstance(from_clip, ClipRef) else str(from_clip)
        b = to_clip.id if isinstance(to_clip, ClipRef) else str(to_clip)
        owner = track
        if owner is None:
            if isinstance(from_clip, ClipRef):
                owner = from_clip._node.track
            elif isinstance(to_clip, ClipRef):
                owner = to_clip._node.track
            else:
                for tr in self._tracks.values():
                    if any(c.id in (a, b) for c in tr.clips):
                        owner = tr.id
                        break
        if owner is None:
            raise ValueError(f"cannot determine owning track for transition from `{a}` to `{b}`")
        tr_id = id or self._next_id("tr")
        self._transitions.append(
            (tr_id, owner, a, b, fx_id, _fmt_time(dur, float(self.rate)), align, merged)
        )
        return tr_id

    def particles(
        self,
        id: str | None = None,
        *,
        at: str | int | float = "0f",
        dur: str | int | float = "48f",
        track: str = "V3",
        parent: ClipRef | str | None = None,
        **props: Any,
    ) -> ClipRef:
        """Place a `gen=particles@1` emitter clip."""
        return self._place(
            id or self._next_id("prt"), "gen=particles@1", at, dur, track, parent=parent, props=props
        )

    def null(
        self,
        id: str | None = None,
        *,
        at: str | int | float = "0f",
        dur: str | int | float = "48f",
        track: str = "V3",
        parent: ClipRef | str | None = None,
        **props: Any,
    ) -> ClipRef:
        """Place a `gen=null@1` transform parent clip."""
        return self._place(
            id or self._next_id("nul"), "gen=null@1", at, dur, track, parent=parent, props=props
        )

    def signal(
        self,
        id: str | None = None,
        *,
        value: Any = 0.0,
        at: str | int | float = "0f",
        dur: str | int | float = "48f",
        track: str = "V3",
        **props: Any,
    ) -> ClipRef:
        """Place a `gen=signal@1` control-signal clip (`value` in `0..1`, keyframeable)."""
        p = {"value": value, **props}
        return self._place(id or self._next_id("sig"), "gen=signal@1", at, dur, track, props=p)

    def sound(
        self,
        id: str | None = None,
        *,
        at: str | int | float = "0f",
        dur: str | int | float = "48f",
        track: str = "V3",
        parent: ClipRef | str | None = None,
        **props: Any,
    ) -> ClipRef:
        """Place a `gen=sound@1` audio-reactive visualizer clip."""
        return self._place(
            id or self._next_id("snd"), "gen=sound@1", at, dur, track, parent=parent, props=props
        )

    sound_viz = sound

    def caption(
        self,
        text: str,
        id: str | None = None,
        *,
        at: str | int | float = "0f",
        dur: str | int | float = "48f",
        track: str = "S1",
        **props: Any,
    ) -> ClipRef:
        """Place a subtitle caption clip (`caption="..."`) on a subtitle track."""
        return self._place(
            id or self._next_id("cap"),
            f"caption={_quote(str(text))}",
            at,
            dur,
            track,
            kind="subtitle",
            props=props,
        )

    def marker(
        self,
        at: str | int | float,
        *,
        dur: str | int | float | None = None,
        id: str | None = None,
        name: str | None = None,
        color: str | None = None,
        note: str | None = None,
    ) -> str:
        """Add a timeline marker (`marker <id> at=...`)."""
        mk_id = self._project._claim_id(id) if id else self._next_id("mk")
        self._markers.append(
            {
                "id": mk_id,
                "at": _fmt_time(at, float(self.rate)),
                "dur": _fmt_time(dur, float(self.rate)) if dur is not None else None,
                "name": name,
                "color": color,
                "note": note,
            }
        )
        return mk_id

    def link(self, *clips: ClipRef | str, group: str | None = None) -> str:
        """Link clips together so move/trim/split/delete keep them in sync."""
        ids = [c.id if isinstance(c, ClipRef) else str(c) for c in clips]
        if len(ids) < 2:
            raise ValueError("link() requires at least 2 clips")
        gid = self._project._claim_id(group) if group else self._next_id("lnk")
        for tr in self._tracks.values():
            for node in tr.clips:
                if node.id in ids:
                    node.link_group = gid
        self._links.append((ids, gid))
        return gid

    def attach(self, *clips: ClipRef | str, to: ClipRef | str) -> None:
        """Attach clips to follow `to` when `to` moves, slides, or ripples."""
        ids = [c.id if isinstance(c, ClipRef) else str(c) for c in clips]
        target = to.id if isinstance(to, ClipRef) else str(to)
        if not ids:
            raise ValueError("attach() requires at least 1 clip")
        self._attaches.append((ids, target))

    def _emit_lines(self) -> list[str]:
        w, h = self.size
        rate_f = float(self.rate)
        hdr = f"sequence {self.id}"
        if self.name:
            hdr += f" name={_quote(self.name)}"
        hdr += f" rate={_fmt_num(self.rate)} size={w}x{h} audio={self.audio_hz}"
        if self.start:
            hdr += f" start={self.start}"
        if self.color:
            hdr += f" color={self.color}"
        if self.metres is not None:
            hdr += f" metres={_fmt_num(self.metres)}"
        lines = [hdr]
        if isinstance(self.world, dict):
            lines.extend(world_lines(self.world, 1))
        for warp in self._warps:
            lines.append("  " + _fmt_warp_cmd(warp, rate_f))
        attached_to: dict[str, str] = {}
        for ids, target in self._attaches:
            for cid in ids:
                attached_to[cid] = target
        clip_at_map: dict[str, str] = {
            clip.id: clip.at for tid in self._track_order for clip in self._tracks[tid].clips
        }

        def _parse_frames(ts: str) -> int | None:
            s = ts.strip()
            if s.endswith("f") and (s[:-1].isdigit() or (s.startswith("-") and s[1:-1].isdigit())):
                return int(s[:-1])
            return None

        for tid in self._track_order:
            tr = self._tracks[tid]
            tl = f"  track {tr.id} {tr.kind}"
            if tr.name:
                tl += f" name={_quote(tr.name)}"
            if not tr.enabled:
                tl += " enabled=false"
            if tr.locked:
                tl += " locked=true"
            if tr.muted:
                tl += " muted=true"
            if tr.solo:
                tl += " solo=true"
            if tr.role:
                tl += f" role={tr.role}"
            for k, v in tr.params.items():
                if v is not None:
                    tl += f" {k}={_fmt_value(v, rate_f, key=k)}"
            lines.append(tl)
            for fx_id, fx_params in tr.effects:
                fkv = " ".join(
                    f"{k}={_fmt_value(v, rate_f, key=k)}" for k, v in fx_params.items() if v is not None
                )
                lines.append(f"    fx {fx_id} {fkv}" if fkv else f"    fx {fx_id}")
            for clip in tr.clips:
                at_expr = clip.at
                if clip.id in attached_to:
                    target = attached_to[clip.id]
                    t_at = clip_at_map.get(target)
                    c_fr = _parse_frames(clip.at)
                    t_fr = _parse_frames(t_at) if t_at is not None else None
                    if c_fr is not None and t_fr is not None:
                        delta = c_fr - t_fr
                        if delta == 0:
                            at_expr = f"{target}.start"
                        elif delta > 0:
                            at_expr = f"{target}.start+{delta}f"
                        else:
                            at_expr = f"{target}.start{delta}f"
                    elif clip.at in ("0f", "0s"):
                        at_expr = f"{target}.start"
                    else:
                        at_expr = f"{target}.start+{clip.at}"
                cl = f"    clip {clip.id} {clip.content} at={at_expr} dur={clip.dur}"
                if clip.speed_val is not None:
                    cl += f" speed={_fmt_speed(clip.speed_val, rate_f)}"
                if clip.name:
                    cl += f" name={_quote(clip.name)}"
                if not clip.enabled:
                    cl += " enabled=false"
                if clip.link_group:
                    cl += f" link={clip.link_group}"
                if clip.parent:
                    cl += f" parent={clip.parent}"
                if _role_written(clip) is not None:
                    cl += f" role={clip.role}"
                lines.append(cl)
                if clip.props:
                    kv = " ".join(
                        f"{k}={_fmt_value(v, rate_f, key=k)}" for k, v in clip.props.items() if v is not None
                    )
                    if kv:
                        lines.append(f"      set {kv}")
                for mname, mspec in clip.masks:
                    parts = [f"{mspec['_outline_key']}={mspec['_outline_val']}"]
                    for mk in ("closed", "mode", "inverted", "feather", "opacity", "expansion"):
                        if mk in mspec and mspec[mk] is not None:
                            parts.append(f"{mk}={_fmt_value(mspec[mk], rate_f, key=mk)}")
                    lines.append(f"      mask {mname} " + " ".join(parts))
                for fx_id, fx_params in clip.effects:
                    if fx_params:
                        fkv = " ".join(
                            f"{k}={_fmt_value(v, rate_f, key=k)}" for k, v in fx_params.items() if v is not None
                        )
                        lines.append(f"      fx {fx_id} {fkv}")
                    else:
                        lines.append(f"      fx {fx_id}")
            for tr_id, owner, a, b, fx, dur, align, params in self._transitions:
                if owner != tr.id:
                    continue
                tl = f"    transition {tr_id} from={a} to={b} fx={fx} dur={dur} align={align}"
                if params:
                    tl += " " + " ".join(
                        f"{k}={_fmt_value(v, rate_f, key=k)}" for k, v in params.items() if v is not None
                    )
                lines.append(tl)
        for mk in self._markers:
            ml = f"  marker {mk['id']} at={mk['at']}"
            if mk.get("dur"):
                ml += f" dur={mk['dur']}"
            if mk.get("name"):
                ml += f" name={_quote(mk['name'])}"
            if mk.get("color"):
                ml += f" color={mk['color']}"
            if mk.get("note"):
                ml += f" note={_quote(mk['note'])}"
            lines.append(ml)
        return lines


def _light_rigs(
    shadow: float,
) -> dict[str, list[tuple[str, str, str, float, float, float, float, float, float | None]]]:
    """The light rigs by name, each light as its id's ending, kind, color, intensity, place
    as a light clip writes it (`x` in widths of the frame), shadow and size. The one table
    `Sequence.light_rig` and `World.relight` both place, so that a rig is one rig in each."""
    return {
        "studio": [
            ("key", "point", "#fff6eb", 1.35, -0.75, -0.65, -0.60, shadow, 0.14),
            ("fill", "ambient", "#d6e6ff", 0.38, 0.0, 0.0, 0.0, 0.0, None),
            ("rim", "point", "#d8ecff", 0.90, 0.55, -0.55, 1.15, 0.0, None),
        ],
        "daylight": [
            ("sun", "directional", "#fff5e4", 1.55, -0.45, 0.65, 0.55, shadow, 3.0),
            ("sky", "ambient", "#bcd8ff", 0.52, 0.0, 0.0, 0.0, 0.0, None),
            ("bounce", "point", "#ffe8c8", 0.35, 0.60, 0.30, -0.80, 0.0, None),
        ],
        "dramatic": [
            ("key", "point", "#ffe2bd", 1.65, -0.85, -0.60, -0.45, max(shadow, 0.6), 0.10),
            ("fill", "ambient", "#263656", 0.28, 0.0, 0.0, 0.0, 0.0, None),
            ("rim", "point", "#7cc4ff", 1.25, 0.70, -0.50, 1.20, 0.0, None),
        ],
        "sunset": [
            ("key", "directional", "#ff9a52", 1.50, -0.75, 0.30, 0.45, shadow, 4.0),
            ("fill", "ambient", "#6a5aa0", 0.42, 0.0, 0.0, 0.0, 0.0, None),
            ("rim", "point", "#ffd488", 0.95, 0.40, -0.45, 1.15, 0.0, None),
        ],
        "neon": [
            ("key", "point", "#30f0ff", 1.35, -0.70, -0.35, -0.55, shadow, 0.12),
            ("fill", "point", "#ff30b8", 1.00, 0.75, -0.25, -0.45, 0.0, None),
            ("amb", "ambient", "#3a2860", 0.35, 0.0, 0.0, 0.0, 0.0, None),
        ],
    }


def _frames_on_clock(
    clock: list[tuple[str, str]], times: list[tuple[str, str]], folder: str | Path | None = None
) -> list[tuple[int | None, int | None]]:
    """Each `(at, dur)` this package was given (`48f`, `2.5s`, `01:00:02:00`, `00:01:00;02`) as
    the first frame and the length in frames the engine counts them as, on a sequence whose
    line gives it `clock` (its `rate`, `start` and the rest), the frames from the sequence's
    start as its view counts a live clip's. The engine counts them, in a document of one
    clip a pair: how a second rounds to a frame and what a drop-frame timecode skips are not
    written a second time here. None for a time the engine does not read.
    """
    if not times:
        return []

    def word(said: str) -> str:
        return said if said and not any(ch.isspace() or ch in '"#{}' for ch in said) else _quote(said)

    lines = ["gauge 1", 'project name="times"', "sequence s " + " ".join(f"{k}={word(v)}" for k, v in clock)]
    for n, (at, dur) in enumerate(times):
        lines += [f"  track t{n} video", f"    clip k{n} gen=solid@1 at={at} dur={dur}"]
    try:
        view, _refused = _read_document_lenient("\n".join(lines) + "\n", str(folder) if folder is not None else None)
    except DocumentError:
        return [(None, None)] * len(times)
    counted: dict[str, tuple[int, int]] = {}
    for seq in view.get("sequences") or []:
        for track in seq.get("tracks") or []:
            for clip in track.get("clips") or []:
                counted[str(clip["id"])] = (int(clip["startFrame"]), int(clip["durationFrames"]))
    return [counted.get(f"k{n}", (None, None)) for n in range(len(times))]


def _norm_hex_color(text: str) -> str | None:
    if not _HEX_COLOR_RE.match(text):
        return None
    h = text[1:].lower()
    if len(h) in (3, 4):
        h = "".join(c * 2 for c in h)
    if len(h) == 8 and h.endswith("ff"):
        h = h[:6]
    return "#" + h


def _scalar_prop_matches(ours: Any, live: Any) -> bool:
    if isinstance(live, list):
        return False
    if isinstance(live, bool):
        if isinstance(ours, bool):
            return ours is live
        if isinstance(ours, str) and ours.strip().lower() in ("true", "false"):
            return (ours.strip().lower() == "true") is live
        return False
    if isinstance(ours, bool):
        return False
    if isinstance(ours, (int, float)) and isinstance(live, (int, float)):
        return _fmt_num(ours) == _fmt_num(live)
    if isinstance(ours, (str, Path)) and isinstance(live, str):
        s = str(ours)
        if s == live:
            return True
        hc_a, hc_b = _norm_hex_color(s), _norm_hex_color(live)
        return hc_a is not None and hc_a == hc_b
    return False


def _parse_frame_key(k: Any) -> int | None:
    if isinstance(k, bool):
        return None
    if isinstance(k, int):
        return k
    if isinstance(k, str):
        s = k.strip()
        if s.endswith("f") and s[:-1].lstrip("+-").isdigit():
            return int(s[:-1])
    return None


def _prop_matches_live(
    key: str,
    ours_val: Any,
    live_props: dict[str, Any],
    live_written: dict[str, Any],
    rate: float,
) -> bool:
    """Return True iff `ours_val` already matches the live clip's parameter value in `view`."""
    if key not in live_props and key not in live_written:
        return False
    if isinstance(ours_val, _KeyedText):
        return key in live_written and str(ours_val) == str(live_written[key])
    if isinstance(ours_val, dict):
        if key in live_written and _fmt_value(ours_val, rate, key=key) == str(live_written[key]):
            return True
        live_val = live_props.get(key)
        if not isinstance(live_val, list) or len(live_val) != len(ours_val):
            return False
        ours_items: list[tuple[int, Any, str]] = []
        for kt, kv in ours_val.items():
            kf = _parse_frame_key(kt)
            if kf is None:
                return False
            if isinstance(kv, tuple) and len(kv) == 2:
                ours_items.append((kf, kv[0], str(kv[1])))
            else:
                ours_items.append((kf, kv, "linear"))
        ours_items.sort(key=lambda item: item[0])
        for (kf, kv, ki), lk in zip(ours_items, live_val):
            if not isinstance(lk, dict):
                return False
            if int(lk.get("frame", -1)) != kf:
                return False
            if str(lk.get("interp", "linear")) != ki:
                return False
            if not _scalar_prop_matches(kv, lk.get("value")):
                return False
        return True
    if key not in live_props:
        return False
    return _scalar_prop_matches(ours_val, live_props[key])


def _scan_gauge_ids(doc_text: str, folder: str | Path | None = None) -> dict[str, Any]:
    """The media, sequence, track, clip, transition and retired ids of a document, as the
    engine reads it (`_read_document_lenient`: a document it refuses is told as far as it
    reads). An empty text holds none and asks no engine.

    Each clip records its track, its first frame and its length in frames from its sequence's
    start, its fx stack, whether it is enabled, its parent, its role, and the names and values
    of the parameters it sets. Each sequence records its clock (what its line gives it but its
    name), its world (`worlds`, None for none) and, where it still has one, the clip of a world
    of before (`legacy_anchors`, as the engine's view says it).
    """
    scan: dict[str, Any] = {
        "media": {},
        "sequences": set(),
        "tracks": {},
        "markers": {},
        "clips": {},
        "transitions": {},
        "retired": set(),
        "clocks": {},
        "worlds": {},
        "legacy_anchors": {},
    }
    if not doc_text.strip():
        return scan
    view, _refused = _read_document_lenient(doc_text, str(folder) if folder is not None else None)
    scan["media"] = {str(m["id"]): str(m.get("path", "")) for m in view.get("media") or []}
    scan["retired"] = {str(r) for r in view.get("retired") or []}
    for seq in view.get("sequences") or []:
        sid = str(seq["id"])
        scan["sequences"].add(sid)
        tracks = scan["tracks"].setdefault(sid, set())
        scan["markers"].setdefault(sid, set())
        clips = scan["clips"].setdefault(sid, {})
        transitions = scan["transitions"].setdefault(sid, set())
        raw_world = seq.get("world")
        world_dict = dict(raw_world) if isinstance(raw_world, dict) else {}
        extras = _extract_world_extras_from_lines(view, sid)
        for k, v in extras.items():
            world_dict.setdefault(k, v)
        scan["worlds"][sid] = world_dict or None
        if seq.get("legacyAnchor"):
            scan["legacy_anchors"][sid] = seq["legacyAnchor"]
        for track in seq.get("tracks") or []:
            tid = str(track["id"])
            tracks.add(tid)
            transitions.update(str(t["id"]) for t in track.get("transitions") or [])
            for clip in track.get("clips") or []:
                prop_values = dict(clip.get("props") or {})
                written_values = dict(clip.get("written") or {})
                names = list(prop_values)
                names += [name for name in written_values if name not in names]
                clips[str(clip["id"])] = {
                    "gen": str(clip.get("fx") or "") if clip.get("kind") == "generator" else "",
                    "name": clip.get("name"),
                    "track": tid,
                    "at": int(clip["startFrame"]),
                    "dur": int(clip["durationFrames"]),
                    "fx_ids": [f"{fx['fx']}@{fx['version']}" for fx in clip.get("effects") or []],
                    "masks": set(),
                    "enabled": bool(clip.get("enabled", True)),
                    "parent": clip.get("parent") or None,
                    "props": names,
                    "prop_values": prop_values,
                    "written": written_values,
                    "role": str(clip.get("role") or "foreground"),
                }
    cur_seq: str | None = None
    cur_clip: str | None = None
    for words in view.get("lines") or []:
        bare = [said for key, said in words if key is None]
        if bare[:1] == ["sequence"] and len(bare) > 1 and bare[1] in scan["sequences"]:
            cur_seq = bare[1]
            cur_clip = None
            scan["clocks"].setdefault(
                bare[1], [(key, said) for key, said in words if key not in (None, "name") and said is not None]
            )
        elif cur_seq is not None and bare[:1] == ["marker"] and len(bare) > 1:
            scan["markers"].setdefault(cur_seq, set()).add(str(bare[1]))
            cur_clip = None
        elif cur_seq is not None and bare[:1] == ["clip"] and len(bare) > 1:
            cur_clip = str(bare[1])
        elif cur_seq is not None and cur_clip is not None and bare[:1] == ["mask"] and len(bare) > 1:
            cinfo = scan["clips"].get(cur_seq, {}).get(cur_clip)
            if cinfo is not None:
                cinfo["masks"].add(str(bare[1]))
    return scan


class Project:
    """Top-level Gauge project compiling Python code into canonical `.gauge` IR."""

    def __init__(
        self,
        name: str = "project",
        *,
        dir: str | Path | None = None,
        rate: int | float = 30,
        size: tuple[int, int] = (1280, 720),
        audio_hz: int = 48000,
    ) -> None:
        self.name = name
        default_dir = os.environ.get("GAUGE_PROJECT_DIR") or "."
        self.dir = Path(dir if dir is not None else default_dir).resolve()
        self.rate = rate
        self.size = size
        self.audio_hz = audio_hz
        self._media: list[str] = []
        self._media_specs: list[tuple[str, str]] = []
        self._media_paths: dict[str, str] = {}
        self._sequences: dict[str, Sequence] = {}
        self._seq_order: list[str] = []
        self._auto_idx: int = 0
        self._used_ids: set[str] = set()

    def _claim_id(self, cid: str) -> str:
        self._used_ids.add(cid)
        return cid

    def _next_id(self, prefix: str) -> str:
        while True:
            self._auto_idx += 1
            cand = f"{prefix}_{self._auto_idx}"
            if cand not in self._used_ids:
                self._used_ids.add(cand)
                return cand

    def media(
        self,
        id: str,
        path: str | Path,
        *,
        rate: int | float | None = None,
        dur: str | int | float = "10s",
        video: tuple[int, int] | None = None,
        audio: str | None = None,
    ) -> str:
        """Declare a media asset line in the project."""
        r = self.rate if rate is None else rate
        tail = f"path={_quote(str(path))} rate={_fmt_num(r)} dur={_fmt_time(dur, float(r))}"
        if video is not None:
            tail += f" video={video[0]}x{video[1]}"
        if audio is not None:
            tail += f" audio={audio}"
        self._media.append(f"media {id} {tail}")
        self._media_specs.append((id, tail))
        self._media_paths[id] = str(path)
        return id

    def sequence(
        self,
        id: str = "main",
        *,
        rate: int | float | None = None,
        size: tuple[int, int] | None = None,
        audio_hz: int | None = None,
        name: str | None = None,
        metres: float | None = None,
        color: str | None = None,
        start: str | None = None,
    ) -> Sequence:
        if id not in self._sequences:
            self._sequences[id] = Sequence(
                self,
                id=id,
                rate=self.rate if rate is None else rate,
                size=self.size if size is None else size,
                audio_hz=self.audio_hz if audio_hz is None else audio_hz,
                name=name,
                metres=metres,
                color=color,
                start=start,
            )
            self._seq_order.append(id)
        return self._sequences[id]

    def to_gauge(self) -> str:
        """Compile this project to canonical `gauge 1` declarative text."""
        lines = ["gauge 1", f"project name={_quote(self.name)}"]
        if self._media:
            lines.append("")
            lines.extend(self._media)
        for sid in self._seq_order:
            lines.append("")
            lines.extend(self._sequences[sid]._emit_lines())
        return "\n".join(lines) + "\n"

    def to_edit_script(
        self,
        existing_doc: str | Path | None = None,
        *,
        replace_clips: bool = True,
        exact: bool | Iterable[str] = False,
        delete_clips: Iterable[str] = (),
        disable_clips: Iterable[str] = (),
        folder: str | Path | None = None,
    ) -> str:
        """Compile this project into a non-destructive `.gauge` edit script.

        When `existing_doc` is supplied (as document text or a `.gauge` file path),
        already-present media, sequences, and tracks are preserved without interfering
        with untouched tracks/clips, and matching clip IDs are replaced cleanly when
        `replace_clips=True`. A clip's `enabled` state always follows this project: a live clip
        is turned off or back on to match.

        A sequence whose `world` is set writes it (`world set`, or `world remove` for None)
        where the document's differs; one left `UNSAID` keeps the document's.

        `exact=True` makes each clip this project places match it exactly: parameters the live
        clip sets but this project does not are reset to their defaults, and a parent this project
        does not give is let go. Given parameter names instead of `True`, only those are reset.
        `delete_clips` lists live clip ids to delete (a deleted id is retired for good) and
        `disable_clips` live clip ids to switch off; ids that are not live, or that this project
        places, are skipped.

        A document that is there is read by the engine (the `gauge` binary), with the looks of
        its project's `folder`: its file's own, or the one given beside a document's text.
        """
        if isinstance(existing_doc, Path):
            doc_text = existing_doc.read_text(encoding="utf-8") if existing_doc.is_file() else ""
            folder = existing_doc.parent if folder is None else folder
        elif isinstance(existing_doc, str):
            doc_text = existing_doc
        else:
            doc_text = ""
        existing = _scan_gauge_ids(doc_text, folder)
        retired_ids: set[str] = existing["retired"]
        lines: list[str] = []

        for mid, tail in self._media_specs:
            if mid in existing["media"]:
                if existing["media"][mid] != self._media_paths[mid]:
                    lines.append(f"media replace {mid} {tail}")
            else:
                if mid in retired_ids:
                    raise ValueError(f"media id `{mid}` is permanently retired in existing project.gauge")
                lines.append(f"media add {mid} {tail}")

        for sid in self._seq_order:
            seq = self._sequences[sid]
            w, h = seq.size
            if sid not in existing["sequences"]:
                if sid in retired_ids:
                    raise ValueError(f"sequence id `{sid}` is permanently retired in existing project.gauge")
                shdr = f"sequence add {sid}"
                if seq.name:
                    shdr += f" name={_quote(seq.name)}"
                shdr += f" rate={_fmt_num(seq.rate)} size={w}x{h} audio={seq.audio_hz}"
                if seq.start:
                    shdr += f" start={seq.start}"
                if seq.color:
                    shdr += f" color={seq.color}"
                if seq.metres is not None:
                    shdr += f" metres={_fmt_num(seq.metres)}"
                lines.append(shdr)
            elif seq.metres is not None or seq.color is not None or seq.start is not None:
                sset = f"sequence set {sid}"
                if seq.start:
                    sset += f" start={seq.start}"
                if seq.color:
                    sset += f" color={seq.color}"
                if seq.metres is not None:
                    sset += f" metres={_fmt_num(seq.metres)}"
                lines.append(sset)
            seq_lines: list[str] = []

            known_tracks: set[str] = existing["tracks"].get(sid, set())
            known_markers: set[str] = existing["markers"].get(sid, set())
            known_clips: dict[str, dict[str, Any]] = existing["clips"].get(sid, {})
            known_transitions: set[str] = existing["transitions"].get(sid, set())

            rate_f = float(seq.rate)
            for idx, warp in enumerate(seq._warps):
                seq_lines.append(_fmt_warp_cmd(warp, rate_f, compose=idx > 0))

            locked_tracks: list[str] = []
            for tid in seq._track_order:
                tr = seq._tracks[tid]
                if tid not in known_tracks:
                    if tid in retired_ids:
                        raise ValueError(f"track id `{tid}` is permanently retired in existing project.gauge")
                    tl = f"track add {tr.id} {tr.kind}"
                    if tr.name:
                        tl += f" name={_quote(tr.name)}"
                    seq_lines.append(tl)
                tset_parts: list[str] = []
                if not tr.enabled:
                    tset_parts.append("enabled=false")
                if tr.muted:
                    tset_parts.append("muted=true")
                if tr.solo:
                    tset_parts.append("solo=true")
                if tr.role:
                    tset_parts.append(f"role={tr.role}")
                for k, v in tr.params.items():
                    if v is not None:
                        tset_parts.append(f"{k}={_fmt_value(v, rate_f, key=k)}")
                if tset_parts:
                    seq_lines.append(f"track set {tr.id} " + " ".join(tset_parts))
                for fx_id, fx_params in tr.effects:
                    fkv = " ".join(
                        f"{k}={_fmt_value(v, rate_f, key=k)}"
                        for k, v in fx_params.items()
                        if v is not None
                    )
                    seq_lines.append(
                        f"track fx {tr.id} add {fx_id} {fkv}" if fkv else f"track fx {tr.id} add {fx_id}"
                    )
                if tr.locked:
                    locked_tracks.append(tr.id)

            parent_links: list[tuple[str, str]] = []
            # What this project asks of each live clip, in frames of the clock its document
            # gives the sequence, which is how the engine's view counts where the clip is.
            asked = [
                clip
                for tid in seq._track_order
                for clip in seq._tracks[tid].clips
                if replace_clips and clip.id in known_clips
            ]
            frames = dict(
                zip(
                    (clip.id for clip in asked),
                    _frames_on_clock(existing["clocks"].get(sid, []), [(c.at, c.dur) for c in asked], folder),
                )
            )
            for tid in seq._track_order:
                for clip in seq._tracks[tid].clips:
                    live = known_clips.get(clip.id) if replace_clips else None
                    if live is not None:
                        # In-place Lens reconciliation: Gauge permanently retires deleted IDs,
                        # so live clips update via `move`/`trim`/`set`/`fx set|add` without reuse.
                        cur_at, cur_dur = live["at"], live["dur"]
                        tgt_at, tgt_dur = frames[clip.id]
                        if live["track"] != clip.track or (tgt_at is not None and cur_at != tgt_at):
                            seq_lines.append(f"move {clip.id} on={clip.track} at={clip.at}")
                        if tgt_dur is not None and tgt_at is not None and cur_dur != tgt_dur:
                            seq_lines.append(f"trim {clip.id} out to={tgt_at + tgt_dur}f")
                        set_parts: list[str] = []
                        if clip.name and live.get("name") != clip.name:
                            set_parts.append(f"name={_quote(clip.name)}")
                        if bool(live.get("enabled", True)) != clip.enabled:
                            set_parts.append(f"enabled={'true' if clip.enabled else 'false'}")
                        if clip.role is not None and live.get("role", "foreground") != clip.role:
                            set_parts.append(f"role={clip.role}")
                        live_prop_values = live.get("prop_values") or {}
                        live_written = live.get("written") or {}
                        for k, v in clip.props.items():
                            if v is not None and not _prop_matches_live(k, v, live_prop_values, live_written, rate_f):
                                set_parts.append(f"{k}={_fmt_value(v, rate_f, key=k)}")
                        if exact:
                            kept = {k for k, v in clip.props.items() if v is not None}
                            eligible = None if exact is True else set(exact)
                            stale = [
                                k
                                for k in live.get("props", [])
                                if k not in kept and (eligible is None or k in eligible)
                            ]
                            if stale:
                                set_parts.append("reset=" + ",".join(stale))
                            if live.get("parent") and not clip.parent:
                                set_parts.append('parent=""')
                        if set_parts:
                            seq_lines.append(f"set {clip.id} " + " ".join(set_parts))
                        live_fx: list[str] = list(live["fx_ids"])
                        used_slots: set[int] = set()
                        for fx_id, fx_params in clip.effects:
                            fx_base = fx_id.split("@", 1)[0]
                            matched_idx: int | None = None
                            for idx, existing_fx in enumerate(live_fx, start=1):
                                if idx in used_slots:
                                    continue
                                if existing_fx == fx_id or existing_fx.split("@", 1)[0] == fx_base:
                                    matched_idx = idx
                                    used_slots.add(idx)
                                    break
                            fkv = " ".join(
                                f"{k}={_fmt_value(v, rate_f, key=k)}"
                                for k, v in fx_params.items()
                                if v is not None
                            )
                            if matched_idx is not None:
                                reset_str = ""
                                if fx_base == "kernel.fx":
                                    all_kfx = (
                                        "op", "stdlib", "code", "file", "aux",
                                        "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7",
                                        "c0", "c1", "mix",
                                    )
                                    to_reset = [
                                        k for k in all_kfx
                                        if k not in fx_params or fx_params[k] is None
                                    ]
                                    if to_reset:
                                        reset_str = "reset=" + ",".join(to_reset)
                                parts = " ".join(p for p in (reset_str, fkv) if p)
                                if parts:
                                    seq_lines.append(f"fx {clip.id} set {matched_idx} {parts}")
                            elif fkv:
                                seq_lines.append(f"fx {clip.id} add {fx_id} {fkv}")
                            else:
                                seq_lines.append(f"fx {clip.id} add {fx_id}")
                        if clip.speed_val is not None:
                            seq_lines.append(f"speed {clip.id} {_fmt_speed(clip.speed_val, rate_f)}")
                        live_masks: set[str] = set(live.get("masks") or ())
                        for mname, mspec in clip.masks:
                            mparts = [f"{mspec['_outline_key']}={mspec['_outline_val']}"]
                            for mk in ("closed", "mode", "inverted", "feather", "opacity", "expansion"):
                                if mk in mspec and mspec[mk] is not None:
                                    mparts.append(f"{mk}={_fmt_value(mspec[mk], rate_f, key=mk)}")
                            mverb = "set" if mname in live_masks else "add"
                            seq_lines.append(f"mask {clip.id} {mverb} {mname} " + " ".join(mparts))
                    else:
                        if clip.id in retired_ids:
                            raise ValueError(
                                f"clip id `{clip.id}` is permanently retired in existing project.gauge; pick a fresh id"
                            )
                        cl = (
                            f"overwrite {clip.content} at={clip.at} dur={clip.dur} "
                            f"on={clip.track} as={clip.id}"
                        )
                        if clip.name:
                            cl += f" name={_quote(clip.name)}"
                        seq_lines.append(cl)
                        if clip.speed_val is not None:
                            seq_lines.append(f"speed {clip.id} {_fmt_speed(clip.speed_val, rate_f)}")
                        # `overwrite` cannot place a clip switched off; a `set` right after does.
                        kv = " ".join(
                            ([] if clip.enabled else ["enabled=false"])
                            + ([f"role={clip.role}"] if _role_written(clip) is not None else [])
                            + [
                                f"{k}={_fmt_value(v, rate_f, key=k)}"
                                for k, v in clip.props.items()
                                if v is not None
                            ]
                        )
                        if kv:
                            seq_lines.append(f"set {clip.id} {kv}")
                        for mname, mspec in clip.masks:
                            mparts = [f"{mspec['_outline_key']}={mspec['_outline_val']}"]
                            for mk in ("closed", "mode", "inverted", "feather", "opacity", "expansion"):
                                if mk in mspec and mspec[mk] is not None:
                                    mparts.append(f"{mk}={_fmt_value(mspec[mk], rate_f, key=mk)}")
                            seq_lines.append(f"mask {clip.id} add {mname} " + " ".join(mparts))
                        for fx_id, fx_params in clip.effects:
                            if fx_params:
                                fkv = " ".join(
                                    f"{k}={_fmt_value(v, rate_f, key=k)}"
                                    for k, v in fx_params.items()
                                    if v is not None
                                )
                                seq_lines.append(f"fx {clip.id} add {fx_id} {fkv}")
                            else:
                                seq_lines.append(f"fx {clip.id} add {fx_id}")
                    if clip.parent and (live is None or live.get("parent") != clip.parent):
                        parent_links.append((clip.id, clip.parent))

            for cid, parent_id in parent_links:
                seq_lines.append(f"set {cid} parent={parent_id}")
            for ids, gid in seq._links:
                ll = "link " + " ".join(ids)
                if gid:
                    ll += f" as={gid}"
                seq_lines.append(ll)
            for ids, target in seq._attaches:
                seq_lines.append("attach " + " ".join(ids) + f" to={target}")

            placed = {clip.id for tid in seq._track_order for clip in seq._tracks[tid].clips}
            for cid in disable_clips:
                if cid in known_clips and cid not in placed and known_clips[cid].get("enabled", True):
                    seq_lines.append(f"set {cid} enabled=false")
            for cid in delete_clips:
                if cid in known_clips and cid not in placed:
                    seq_lines.append(f"delete {cid}")

            if seq.world is not UNSAID:
                # A document whose world is still kept in an anchor clip says none itself: the
                # world it reads as is written, whatever it is.
                live_world = existing["worlds"].get(sid)
                legacy = sid in existing["legacy_anchors"]
                ours = world_lines(seq.world if isinstance(seq.world, dict) else None, 1)
                if ours and (legacy or ours != world_lines(live_world, 1)):
                    seq_lines.append("world set" + ours[0].strip()[len("world"):])
                    seq_lines.extend(line[2:] for line in ours[1:])
                elif not ours and (legacy or live_world):
                    seq_lines.append("world remove")

            for tr_id, _owner, a, b, fx, dur, align, params in seq._transitions:
                pkv = " ".join(
                    f"{k}={_fmt_value(v, rate_f, key=k)}" for k, v in params.items() if v is not None
                )
                if replace_clips and tr_id in known_transitions:
                    tl = f"transition set {tr_id} dur={dur} align={align}"
                    if fx.split("@", 1)[0] == "kernel.transition":
                        all_ktr = (
                            "stdlib", "code",
                            "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7",
                            "c0", "c1",
                        )
                        to_reset = [
                            k for k in all_ktr
                            if k not in params or params[k] is None
                        ]
                        if to_reset:
                            tl += " reset=" + ",".join(to_reset)
                else:
                    if tr_id in retired_ids:
                        raise ValueError(
                            f"transition id `{tr_id}` is permanently retired in existing project.gauge; pick a fresh id"
                        )
                    tl = f"transition add from={a} to={b} fx={fx} dur={dur} align={align} as={tr_id}"
                if pkv:
                    tl += " " + pkv
                seq_lines.append(tl)

            for mk in seq._markers:
                mk_id = mk["id"]
                if mk_id in known_markers:
                    ml = f"marker set {mk_id} at={mk['at']}"
                else:
                    ml = f"marker add at={mk['at']}"
                if mk.get("dur"):
                    ml += f" dur={mk['dur']}"
                if mk.get("name"):
                    ml += f" name={_quote(mk['name'])}"
                if mk.get("color"):
                    ml += f" color={mk['color']}"
                if mk.get("note"):
                    ml += f" note={_quote(mk['note'])}"
                if mk_id not in known_markers:
                    ml += f" as={mk_id}"
                seq_lines.append(ml)

            for tid in locked_tracks:
                seq_lines.append(f"track set {tid} locked=true")

            if seq_lines:
                lines.append(f"use {sid}")
                lines.extend(seq_lines)

        return "\n".join(lines) + ("\n" if lines else "")

    def save(self, path: str | Path | None = None) -> Path:
        """Write `project.gauge` to disk.

        The file is written whatever it says. Where a `gauge` is found to read it, what the
        engine does not take of it (a property a clip does not have, a value out of range) is
        said in a warning: it would not render as written.
        """
        target = Path(path) if path is not None else (self.dir / "project.gauge")
        target.parent.mkdir(parents=True, exist_ok=True)
        text = self.to_gauge()
        target.write_text(text, encoding="utf-8")
        try:
            _read_document(text, str(target.parent))
        except DocumentError as refused:
            warnings.warn(f"{target} is written, and the engine does not take it: {refused}", stacklevel=2)
        except (FileNotFoundError, EngineUnavailable, OSError):
            pass
        return target

    def _run_gauge(
        self,
        args: list[str],
        *,
        input_text: str | None = None,
        gauge_bin: str | Path | None = None,
    ) -> subprocess.CompletedProcess[str]:
        gauge = _spoken_for(gauge_bin) if gauge_bin is not None else _find_gauge_bin()
        return _gauge_ran(gauge, args, input_text=input_text)

    def stage_proposal(
        self,
        path: str | Path | None = None,
        *,
        author: str = "python-sdk",
        revise: str | None = None,
        dry_run: bool = False,
        replace_clips: bool = True,
        fallback_direct: bool = False,
        gauged: str | Path | None = None,
        exact: bool | Iterable[str] = False,
        delete_clips: Iterable[str] = (),
        disable_clips: Iterable[str] = (),
    ) -> dict[str, Any]:
        """Stage Python-authored edits as a reviewable `gauged` proposal without clobbering untouched tracks.

        Compiles this `Project` into canonical `.gauge` edit operations relative to the existing
        `project.gauge` and pipes them to `gauge edit --script - --propose`. If `fallback_direct=True`
        and `gauged` cannot be reached, applies the same non-destructive edit script directly.
        `exact`, `delete_clips` and `disable_clips` are passed to `to_edit_script`.
        """
        target = Path(path) if path is not None else (self.dir / "project.gauge")
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file():
            target.write_text(
                f"gauge 1\nproject name={_quote(self.name)}\n", encoding="utf-8"
            )
        existing_doc = target.read_text(encoding="utf-8")
        script = self.to_edit_script(
            existing_doc=existing_doc,
            folder=target.parent,
            replace_clips=replace_clips,
            exact=exact,
            delete_clips=delete_clips,
            disable_clips=disable_clips,
        )
        if not script.strip():
            return {"ok": True, "mode": "noop", "ops": 0, "diff": ""}

        cmd: list[str] = []
        gauged_bin = str(gauged) if gauged is not None else os.environ.get("GAUGED_BIN")
        if gauged_bin:
            cmd.extend(["--gauged", gauged_bin])
        cmd.extend(["edit", str(target), "--script", "-", "--propose", "--author", author])
        if revise:
            cmd.extend(["--revise", revise])
        if dry_run:
            cmd.append("--dry-run")

        try:
            res = self._run_gauge(cmd, input_text=script)
            return json.loads(res.stdout)
        except GaugeError as err:
            # Only where `gauged` itself could not be started or reached, which its code says:
            # a refusal of the script, of an id or of a project that has moved on is raised.
            if not (fallback_direct and err.engine_unreachable):
                raise
            direct_cmd = ["edit", str(target), "--script", "-"]
            if dry_run:
                direct_cmd.append("--dry-run")
            res = self._run_gauge(direct_cmd, input_text=script)
            return json.loads(res.stdout)

    def check(self, path: str | Path | None = None, *, fix: bool = False) -> dict[str, Any]:
        doc = self.save(path)
        via_worker = _call_project_worker(
            self.dir,
            "tx",
            {"mode": "check", "path": str(doc), "fix": bool(fix)},
        )
        if via_worker is not None:
            if not via_worker.get("ok"):
                errors = via_worker.get("errors", [])
                detail = json.dumps(via_worker)
                raise GaugeError(
                    f"`gauge check {doc}` failed ({len(errors)} validation error(s)):\n{detail}",
                    code="FAILED",
                    message=f"{len(errors)} validation error(s) in {doc}",
                )
            return via_worker
        cmd = ["check", str(doc)]
        if fix:
            cmd.append("--fix")
        res = self._run_gauge(cmd)
        return json.loads(res.stdout)

    def look(
        self,
        query: dict[str, Any] | None = None,
        *,
        from_: str | None = None,
        pass_: str | None = None,
        include_images: bool = False,
        gauged: str | Path | None = None,
        gauge_bin: str | Path | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run Gauge's built-in `look` analyzers and Rust solvers against this project's `self.dir`.

        Reads the live project state owned by `gauged`: call `save()` to seed a fresh project before
        `gauged` starts, or pass `proposal=receipt["proposalId"]` to inspect edits staged with
        `stage_proposal()`.
        """
        return look(
            query,
            dir=self.dir,
            from_=from_,
            pass_=pass_,
            include_images=include_images,
            gauged=gauged,
            gauge_bin=gauge_bin,
            **kwargs,
        )

    def _tool(
        self,
        command: str,
        arguments: dict[str, Any],
        *,
        include_images: bool = False,
        gauged: str | Path | None = None,
        gauge_bin: str | Path | None = None,
    ) -> dict[str, Any]:
        """`gauge <command> -` on `self.dir`, given `arguments` as JSON: an agent tool's answer."""
        if command in ("observe", "tx", "look"):
            payload = dict(arguments)
            if include_images:
                payload["includeImages"] = True
            via_worker = _call_project_worker(
                self.dir,
                command,
                payload,
                gauged=gauged,
                gauge_bin=gauge_bin,
            )
            if via_worker is not None:
                return via_worker
        cmd: list[str] = ["--dir", str(self.dir)]
        gauged_bin = str(gauged) if gauged is not None else os.environ.get("GAUGED_BIN")
        if gauged_bin:
            cmd.extend(["--gauged", gauged_bin])
        cmd.extend([command, "-"])
        if include_images:
            cmd.append("--images")
        res = self._run_gauge(cmd, input_text=json.dumps(arguments), gauge_bin=gauge_bin)
        return json.loads(res.stdout)

    def observe(
        self,
        op: str = "state",
        *,
        from_: str | None = None,
        pass_: str | None = None,
        include_images: bool = False,
        gauged: str | Path | None = None,
        gauge_bin: str | Path | None = None,
        **query: Any,
    ) -> dict[str, Any]:
        """Read the project in `self.dir` as an agent's `observe` tool reads it (`gauge observe`):
        `op` `state` (its revision, sequences, pending proposals, clips on screen `at` positions,
        and the slices `include` asks for), `frame`, `measure` or `catalog`, with the rest of
        that op's arguments as keywords. Where an agent's script runs, it reads as that agent.

        This is what gauged holds, not the file: read `revision` here and pass it to `submit()`.
        """
        payload: dict[str, Any] = {"op": op, **{k: v for k, v in query.items() if v is not None}}
        if from_ is not None:
            payload["from"] = from_
        if pass_ is not None:
            payload["pass"] = pass_
        return self._tool(
            "observe",
            payload,
            include_images=include_images,
            gauged=gauged,
            gauge_bin=gauge_bin,
        )

    def geo_spreadsheet(
        self,
        *,
        clip: str | None = None,
        at: str | int | float | None = None,
        rows: int = 16,
        sequence: str | None = None,
        proposal: str | None = None,
        gauged: str | Path | None = None,
        gauge_bin: str | Path | None = None,
    ) -> dict[str, Any]:
        """Inspect 4-class Geometry Spreadsheets (Detail/Prim/Point/Vertex) of `gen=mesh@1` clips via `observe(op="measure", geo=...)`."""
        geo_arg: Any = {"rows": int(rows)} if clip is None else {"clip": str(clip), "rows": int(rows)}
        query: dict[str, Any] = {"geo": geo_arg}
        if at is not None:
            query["at"] = [str(at)]
        if sequence is not None:
            query["sequence"] = sequence
        if proposal is not None:
            query["proposal"] = proposal
        return self.observe("measure", gauged=gauged, gauge_bin=gauge_bin, **query)

    def submit(
        self,
        ops: Iterable[dict[str, Any]] = (),
        *,
        mode: str = "apply",
        base_revision: int | None = None,
        proposal: str | None = None,
        attachments: Iterable[dict[str, Any]] = (),
        scopes: Iterable[str] = (),
        compile_project: bool = True,
        replace_clips: bool = True,
        exact: bool | Iterable[str] = False,
        delete_clips: Iterable[str] = (),
        disable_clips: Iterable[str] = (),
        gauged: str | Path | None = None,
        gauge_bin: str | Path | None = None,
    ) -> dict[str, Any]:
        """Commit this script's work as ONE transaction (`gauge tx`): one `TransactionEnvelope`
        of the agent's `tx` tool, so all of it is one proposal, accepted, rejected and undone
        as one.

        `mode` is `apply` (the default: a new proposal, accepted at once where the person lets
        an agent's edits through, and else left staged for their review) or `stage` (a new
        proposal always left for review); or, of the open `proposal`,
        `revise` (it is replaced by what this sends, written on the project), `extend` (this is
        added after what it does), `forward`, `accept`, `reject`, `undo` or `redo`.

        Where `mode` writes (`stage`, `apply`, `revise`, `extend`), its operations are, in
        order: this project compiled into one `script` op of `to_edit_script()` (with
        `replace_clips`, `exact`, `delete_clips` and `disable_clips`), then `ops`, each a `tx`
        op as `observe(op="catalog", help="tx")` lists them. The project is compiled against
        the document the transaction is written on: for `extend`, the proposal's, so what the
        proposal already does is not done twice; otherwise the project's. It is left out with
        `compile_project=False`, or where it changes nothing. The other modes take no
        operations: nothing is compiled for them, and `ops` or `attachments` given to them are
        sent, and refused.

        `attachments` are files written on accept, each `{"path": <project-relative place>}`
        with exactly one of `sha256` (a blob `solve` kept, in its `casArtifacts`), `from` (a
        project file to copy) or `base64` (the bytes). `base_revision` is the revision it is
        written on, read with `observe()` when not given; a project that moved on since refuses
        it (`REVISION_CONFLICT`).

        Where an agent's script runs, the transaction is that agent's: its proposal, and
        decided only as the agent's own `tx` would decide it. Returns `tx`'s answer.
        """
        writes = mode in ("stage", "apply", "revise", "extend")
        compiles = compile_project and writes
        state: dict[str, Any] | None = None
        if base_revision is None or compiles:
            # `extend` lowers its ops on the proposal's document, the others on the project's.
            on = proposal if mode == "extend" else None
            state = self.observe(
                "state",
                include=["document"] if compiles else None,
                proposal=on,
                gauged=gauged,
                gauge_bin=gauge_bin,
            )
        if base_revision is None:
            assert state is not None
            base_revision = int(state["revision"])
        all_ops: list[dict[str, Any]] = []
        if compiles:
            assert state is not None
            script = self.to_edit_script(
                existing_doc=str(state.get("document", "")),
                folder=self.dir,
                replace_clips=replace_clips,
                exact=exact,
                delete_clips=delete_clips,
                disable_clips=disable_clips,
            )
            if script.strip():
                all_ops.append({"op": "script", "script": script})
        all_ops.extend(dict(op) for op in ops)
        envelope: dict[str, Any] = {"baseRevision": base_revision, "mode": mode}
        if all_ops:
            envelope["ops"] = all_ops
        if proposal is not None:
            envelope["proposal"] = proposal
        attached = [dict(file) for file in attachments]
        if attached:
            envelope["attachments"] = attached
        verify = list(scopes)
        if verify:
            envelope["verify"] = {"scopes": verify}
        return self._tool("tx", envelope, gauged=gauged, gauge_bin=gauge_bin)

    def _doc_path(self, path: str | Path | None = None) -> Path:
        """Return the project document to read/render: write in-memory state when authored, else keep existing `project.gauge` intact."""
        target = Path(path) if path is not None else (self.dir / "project.gauge")
        if not self._sequences and not self._media and target.is_file():
            return target
        return self.save(path)

    def inspect(
        self,
        *,
        at: str | int | float = "0f",
        sequence: str | None = None,
        path: str | Path | None = None,
    ) -> dict[str, Any]:
        doc = self._doc_path(path)
        cmd = ["inspect", str(doc), "--at", _fmt_time(at, float(self.rate))]
        if sequence:
            cmd.extend(["--sequence", sequence])
        res = self._run_gauge(cmd)
        return json.loads(res.stdout)

    def frame(
        self,
        out: str | Path,
        *,
        at: str | int | float = "0f",
        sequence: str | None = None,
        pass_kind: str | None = None,
        matte: str | Sequence[str] | None = None,
        captions: bool = False,
        gpu: bool = False,
        aov: bool = False,
        frames: int | None = None,
        sheet: int | None = None,
        scale: float | None = None,
        geode: str = "auto",
        glint: str = "auto",
        path: str | Path | None = None,
    ) -> Path:
        doc = self._doc_path(path)
        out_p = Path(out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        at_str = _fmt_time(at, float(self.rate))
        matte_list = ([matte] if isinstance(matte, str) else [str(m) for m in matte]) if matte else []
        if not aov and geode == "auto" and glint == "auto":
            worker_params: dict[str, Any] = {
                "project": str(doc),
                "out": str(out_p.resolve()),
                "at": at_str,
                "captions": bool(captions),
                "gpu": bool(gpu),
            }
            if sequence:
                worker_params["sequence"] = sequence
            if pass_kind:
                worker_params["pass"] = pass_kind
            if matte_list:
                worker_params["matte"] = matte_list
            if frames is not None:
                worker_params["frames"] = int(frames)
            if sheet is not None:
                worker_params["sheet"] = int(sheet)
            if scale is not None:
                worker_params["scale"] = float(scale)
            via_worker = _call_project_worker(self.dir, "frame", worker_params)
            if via_worker is not None:
                return out_p

        cmd = ["frame", str(doc), "--at", at_str, "--out", str(out_p)]
        if sequence:
            cmd.extend(["--sequence", sequence])
        if pass_kind:
            cmd.extend(["--pass", pass_kind])
        for m in matte_list:
            cmd.extend(["--matte", m])
        if captions:
            cmd.append("--captions")
        if gpu:
            cmd.append("--gpu")
        if aov:
            cmd.append("--aov")
        if frames is not None:
            cmd.extend(["--frames", str(int(frames))])
        if sheet is not None:
            cmd.extend(["--sheet", str(int(sheet))])
        if scale is not None:
            cmd.extend(["--scale", _fmt_num(scale)])
        if geode is not None:
            cmd.extend(["--geode", str(geode)])
        if glint is not None:
            cmd.extend(["--glint", str(glint)])
        self._run_gauge(cmd)
        return out_p

    def render(
        self,
        out: str | Path,
        *,
        sequence: str | None = None,
        pass_kind: str | None = None,
        matte: str | Sequence[str] | None = None,
        preset: str | None = None,
        draft: bool = False,
        no_sound: bool = False,
        no_cache: bool = False,
        geode: str = "auto",
        glint: str = "auto",
        glint_nfe: int | None = None,
        paired_refs: Sequence[str] | None = None,
        path: str | Path | None = None,
    ) -> Path:
        doc = self._doc_path(path)
        out_p = Path(out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["render", str(doc), "--out", str(out_p)]
        if sequence:
            cmd.extend(["--sequence", sequence])
        if pass_kind:
            cmd.extend(["--pass", pass_kind])
        if matte:
            for m in ([matte] if isinstance(matte, str) else [str(x) for x in matte]):
                cmd.extend(["--matte", m])
        if preset is not None:
            cmd.extend(["--preset", preset])
        if draft:
            cmd.append("--draft")
        if no_sound:
            cmd.append("--no-sound")
        if no_cache:
            cmd.append("--no-cache")
        if geode is not None:
            cmd.extend(["--geode", str(geode)])
        if glint is not None:
            cmd.extend(["--glint", str(glint)])
        # Reserved forward-compat controls validated cleanly without breaking CLI invocation.
        if glint_nfe is not None and int(glint_nfe) < 1:
            raise ValueError(f"glint_nfe must be >= 1, got {glint_nfe!r}")
        if paired_refs is not None:
            _ = [str(r) for r in paired_refs]
        self._run_gauge(cmd)
        return out_p

    @staticmethod
    def gpb2_contract(*, gauge_bin: str | Path | None = None) -> dict[str, Any]:
        """Return the offline Posterior v2 (`.gpb2`) container schema (`gauge posterior contract`)."""
        exe = _spoken_for(gauge_bin) if gauge_bin is not None else _find_gauge_bin()
        res = _gauge_ran(exe, ["posterior", "contract"])
        text = res.stdout.strip()
        return json.loads(text) if text else {}

    def pack_gpb2(
        self,
        out_path: str | Path,
        *,
        sequence: str | None = None,
        frames: str | None = None,
        scale: float | None = None,
        policy: str | None = None,
        holdout: str | bool | None = None,
        refs: Iterable[str] = (),
        footage: str | None = None,
        trust: str | None = None,
        metres_per_frame_height: float | None = None,
        cpu: bool = False,
        gauge_bin: str | Path | None = None,
        path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Pack this project into a deterministic Posterior v2 (`.gpb2`) file (`gauge posterior pack`).

        `footage` is `"behind"`, `"clean"` or a media's id: what every frame observes beside the
        engine's picture; `trust` a media whose grey is how far each pixel of it is believed.
        """
        doc = self._doc_path(path)
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["posterior", "pack", str(doc), "--out", str(out_p)]
        if sequence is not None:
            cmd.extend(["--seq", str(sequence)])
        if frames is not None:
            cmd.extend(["--frames", str(frames)])
        if scale is not None:
            cmd.extend(["--scale", f"{float(scale):g}"])
        if policy is not None:
            cmd.extend(["--policy", str(policy)])
        if holdout is True:
            cmd.append("--holdout")
        elif isinstance(holdout, str) and holdout.strip():
            cmd.append(f"--holdout={holdout.strip()}")
        for ref in refs:
            cmd.extend(["--ref", str(ref)])
        if footage is not None:
            cmd.extend(["--footage", str(footage)])
        if trust is not None:
            cmd.extend(["--trust", str(trust)])
        if metres_per_frame_height is not None:
            cmd.extend(["--metres-per-frame-height", f"{float(metres_per_frame_height):g}"])
        if cpu:
            cmd.append("--cpu")
        exe = _spoken_for(gauge_bin) if gauge_bin is not None else _find_gauge_bin()
        res = _gauge_ran(exe, cmd)
        text = res.stdout.strip()
        return json.loads(text) if text else {}

    @staticmethod
    def inspect_gpb2(
        file: str | Path,
        *,
        verify: bool = False,
        gauge_bin: str | Path | None = None,
    ) -> dict[str, Any]:
        """Inspect a `.gpb2` Posterior v2 file (`gauge posterior inspect [--verify]`)."""
        cmd = ["posterior", "inspect", str(file)]
        if verify:
            cmd.append("--verify")
        exe = _spoken_for(gauge_bin) if gauge_bin is not None else _find_gauge_bin()
        res = _gauge_ran(exe, cmd)
        text = res.stdout.strip()
        return json.loads(text) if text else {}

    def export_gpb2(
        self,
        out_path: str | Path,
        *,
        sequence: str | None = None,
        frames: str | None = None,
        scale: float | None = None,
        policy: str | None = None,
        holdout: str | bool | None = None,
        refs: Iterable[str] = (),
        footage: str | None = None,
        trust: str | None = None,
        metres_per_frame_height: float | None = None,
        cpu: bool = False,
        gauge_bin: str | Path | None = None,
        path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Alias of `pack_gpb2(...)` (`gauge posterior pack`)."""
        return self.pack_gpb2(
            out_path,
            sequence=sequence,
            frames=frames,
            scale=scale,
            policy=policy,
            holdout=holdout,
            refs=refs,
            footage=footage,
            trust=trust,
            metres_per_frame_height=metres_per_frame_height,
            cpu=cpu,
            gauge_bin=gauge_bin,
            path=path,
        )

    def save_preset(
        self,
        out_path: str | Path,
        *,
        sequence: str | None = None,
        name: str | None = None,
        gauged: str | Path | None = None,
        gauge_bin: str | Path | None = None,
    ) -> Path:
        """Save the accepted sequence in `self.dir` to a portable `.gpreset` file (`gauge preset save`)."""
        out_p = Path(out_path)
        resolved = out_p if out_p.is_absolute() else (self.dir / out_p)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        worker_params: dict[str, Any] = {"op": "save", "file": str(out_p)}
        if sequence is not None:
            worker_params["sequence"] = str(sequence)
        if name is not None:
            worker_params["name"] = str(name)
        via_worker = _call_project_worker(
            self.dir,
            "preset",
            worker_params,
            gauged=gauged,
            gauge_bin=gauge_bin,
        )
        if via_worker is not None:
            return resolved
        cmd: list[str] = ["--dir", str(self.dir)]
        gauged_bin = str(gauged) if gauged is not None else os.environ.get("GAUGED_BIN")
        if gauged_bin:
            cmd.extend(["--gauged", gauged_bin])
        cmd.extend(["preset", "save", str(out_p)])
        if sequence is not None:
            cmd.extend(["--sequence", str(sequence)])
        if name is not None:
            cmd.extend(["--name", str(name)])
        self._run_gauge(cmd, gauge_bin=gauge_bin)
        return resolved

    def inspect_preset(
        self,
        preset: str | Path,
        *,
        gauged: str | Path | None = None,
        gauge_bin: str | Path | None = None,
    ) -> dict[str, Any]:
        """Inspect a `.gpreset` (v1 or v2) file via `gauge preset show`."""
        via_worker = _call_project_worker(
            self.dir,
            "preset",
            {"op": "show", "file": str(preset)},
            gauged=gauged,
            gauge_bin=gauge_bin,
        )
        if via_worker is not None:
            return via_worker
        cmd: list[str] = ["--dir", str(self.dir)]
        gauged_bin = str(gauged) if gauged is not None else os.environ.get("GAUGED_BIN")
        if gauged_bin:
            cmd.extend(["--gauged", gauged_bin])
        cmd.extend(["preset", "show", str(preset)])
        out = self._run_gauge(cmd, gauge_bin=gauge_bin)
        return json.loads(out.stdout)

    def apply_preset(
        self,
        preset: str | Path,
        *,
        bindings: dict[str, dict[str, Any]] | None = None,
        texts: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        sequence: str | None = None,
        mode: str = "apply",
        base_revision: int | None = None,
        gauged: str | Path | None = None,
        gauge_bin: str | Path | None = None,
    ) -> dict[str, Any]:
        """Apply a portable `.gpreset` (v1 or v2) template onto `self.dir` as a single `tx` transaction."""
        op: dict[str, Any] = {"op": "apply-preset", "preset": str(preset)}
        if sequence is not None:
            op["sequence"] = str(sequence)
        if bindings:
            op["bindings"] = dict(bindings)
        if texts:
            op["texts"] = {str(k): str(v) for k, v in texts.items()}
        if params:
            op["params"] = {str(k): str(v) for k, v in params.items()}
        return self.submit(
            [op],
            mode=mode,
            base_revision=base_revision,
            compile_project=False,
            gauged=gauged,
            gauge_bin=gauge_bin,
        )
