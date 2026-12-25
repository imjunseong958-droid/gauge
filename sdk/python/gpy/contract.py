"""What this SDK was written against, and what the `gauge` it finds says of itself.

The SDK reaches the engine through the `gauge` program alone: it runs its commands and reads
the JSON they print. `gauge contract` prints what a `gauge` speaks, and the names below are what
this package reads and writes. Where the two differ the SDK says so (`ContractMismatch`)
before a command is run, rather than misread what a `gauge` of another version prints; a
`gauge` that gives no answer is `EngineUnavailable`, as one that is not there to ask.
"""

from __future__ import annotations

import json
import subprocess
from typing import Any

__version__ = "0.1.9"
"""This package's version: the version of the Gauge it ships in."""

CLI_CONTRACT = 3
"""The version of `gauge`'s commands and the JSON they print that this package reads. A `gauge`
adds commands, flags and fields without moving it; it moves when a command or flag is renamed
or taken away, or a field of that JSON renamed, retyped or taken away."""

WORLD_ANCHOR_SCHEMA = "gauge.world.v2"
"""What a world's anchor file names itself by, under `asset.extras.gauge.schema`."""

WORLD_SHEET_SCHEMA = "gauge.world.sheet.v1"
"""What a world's matrix sheet names itself by."""

REQUIRES = ("errors-json", "proposals-json", "index", "picture", "scene", "worker", "view-written", "edit-view", "scene-png", "view-lines", "view-pose-keys", "look", "scene-project", "scene-vdtm", "world-block", "tx-observe")
"""What this package relies on that a `gauge` of this contract's version may be too early to
have, by the names `gauge contract` lists as `features`: failures as JSON (`--errors json`),
proposals read and answered as JSON (`--json`), a media file read by the engine
(`gauge index`), one picture's foreground and crop (`gauge picture`), a scene's `.glb`
and textures (`gauge scene`), commands answered by one process that stays (`gauge worker`), a
document's keyed parameters as it writes them, read even where it is refused
(`gauge check --view`), what an edit script sets, as the engine runs it (`gauge edit --view`),
a picture's pixels written as a PNG (`gauge scene`, op `png`), each line of a document as the
engine's lexer takes it apart (`lines` of `gauge check --view`), a clip's pose numbers keyed
frame by frame, on a world's own frames where it asks (`poseKeys` of the same view,
`--view-fps`), direct access to built-in `look` analyzers and Rust solvers (`gauge look`), and
multi-frame camera projection onto authored meshes (`gauge scene`, op `project`), UV-free
render-time novel-view VDTM projection (`gauge scene`, op `vdtm`), and a sequence's 4D world and
a clip's role as a document says them (`world` and `role` of the view, `world-block`), and the
project read and changed as an agent's `observe` and `tx` tools do (`gauge observe`, `gauge tx`,
`tx-observe`)."""

SCHEMAS = (WORLD_ANCHOR_SCHEMA, WORLD_SHEET_SCHEMA)
"""Every world schema this package names, which the `gauge` it runs must read."""


class EngineUnavailable(RuntimeError):
    """The `gauge` binary found here gave no answer: it does not start, or it is one from
    before what was asked of it (`gauge contract`, `gauge check --view`)."""


class GaugeError(RuntimeError):
    """A `gauge` command that failed. `code` is what a program decides by: gauged's own code
    where the failure is a refusal of gauged's or of reaching it (`RUNTIME_UNAVAILABLE`,
    `IPC_CONNECT_ERROR`, `REVISION_CONFLICT`, ...), and `FAILED` for any other. `message` is
    the engine's words, `engine_unreachable` whether gauged could not be started or reached
    (rather than refused what was asked), and `expected_revision` and `actual_revision` are
    given where the project had moved on."""

    def __init__(
        self,
        said: str,
        *,
        code: str = "FAILED",
        message: str = "",
        engine_unreachable: bool = False,
        expected_revision: int | None = None,
        actual_revision: int | None = None,
    ) -> None:
        super().__init__(said)
        self.code = code
        self.message = message or said
        self.engine_unreachable = engine_unreachable
        self.expected_revision = expected_revision
        self.actual_revision = actual_revision


def error_of(stderr: str) -> dict[str, Any] | None:
    """What `gauge --errors json` wrote of a failure: the `error` of the last line of its
    stderr, or `None` where that is no such line."""
    lines = [line for line in stderr.splitlines() if line.strip()]
    try:
        said = json.loads(lines[-1]) if lines else None
    except ValueError:
        return None
    error = said.get("error") if isinstance(said, dict) else None
    return error if isinstance(error, dict) and isinstance(error.get("code"), str) else None


class ContractMismatch(RuntimeError):
    """The `gauge` found says it speaks something other than this SDK was written against:
    another version of the command contract, or without a feature or a schema this package
    relies on. Its message names both sides."""


def engine_contract(gauge_bin: str) -> dict[str, Any]:
    """What the `gauge` at `gauge_bin` says it speaks (`gauge contract`): its version (`gauge`),
    the version of its commands (`cli`), of gauged's protocol (`ipc`), of MCP (`mcp`) and of
    the request a model is handed (`generation`), and the `schemas` its world files name. `EngineUnavailable` where it gives no such answer."""
    try:
        ran = subprocess.run(
            [gauge_bin, "contract"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise EngineUnavailable(
            f"the `gauge` at {gauge_bin} gave no answer to `gauge contract` in 30 seconds"
        ) from None
    except OSError as failed:
        raise EngineUnavailable(f"the `gauge` at {gauge_bin} did not start: {failed}") from failed
    # The answer is the last line: a program may warn of something before it.
    lines = [line for line in ran.stdout.splitlines() if line.strip()]
    try:
        said = json.loads(lines[-1]) if ran.returncode == 0 and lines else None
    except ValueError:
        said = None
    if not isinstance(said, dict):
        why = (ran.stderr.strip().splitlines() or ["nothing said"])[-1]
        raise EngineUnavailable(
            f"the `gauge` at {gauge_bin} did not say what it speaks (`gauge contract`: exit "
            f"{ran.returncode}, {why}): it does not start, or it is older than this SDK "
            f"({__version__}). Use the `gauge` this SDK came with, or set GAUGE_BIN to it."
        )
    return said


def check(gauge_bin: str) -> dict[str, Any]:
    """`engine_contract(gauge_bin)`, having made sure this SDK can work with it."""
    said = engine_contract(gauge_bin)
    theirs = f"the `gauge` at {gauge_bin} (version {said.get('gauge')})"
    if said.get("cli") != CLI_CONTRACT:
        raise ContractMismatch(
            f"{theirs} speaks version {said.get('cli')} of the command contract, and this SDK "
            f"({__version__}) version {CLI_CONTRACT}. Use the `gauge` this SDK came with, or "
            "set GAUGE_BIN to it."
        )
    has = said.get("features")
    lacking = [name for name in REQUIRES if not isinstance(has, list) or name not in has]
    if lacking:
        raise ContractMismatch(
            f"{theirs} is without {', '.join(lacking)}, which this SDK ({__version__}) relies "
            "on: it is an earlier one of the same contract. Use the `gauge` this SDK came "
            "with, or set GAUGE_BIN to it."
        )
    known = said.get("schemas")
    missing = [name for name in SCHEMAS if not isinstance(known, list) or name not in known]
    if missing:
        raise ContractMismatch(
            f"{theirs} does not read {', '.join(missing)}, which this SDK ({__version__}) names."
        )
    return said
