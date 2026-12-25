"""Measurements of reference pictures and videos: a frame's foreground, instance reference
crops, and a video's beats and cuts.

What is worked out of a picture here is worked out by the engine; this module hands it the
pixels (`numpy` + `PIL`) and reads what comes back:
1. What of a frame is not the colour of its border, as a mask (`gauge picture`, op `mask`).
2. Clean square-padded instance reference crops for multi-view conditioning (`gauge picture`,
   op `crop`).
3. A video's beats, onsets, cuts and white flashes (`gauge index`).
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import warnings
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]

from ._worker import WorkerUnavailable, get_worker
from .project import _find_gauge_bin, _gauge_ran

SHOW_IMAGES_ENV = "GAUGE_SHOW_IMAGES_FILE"
_SHOW_IMAGE_SEQ = 0


def _require_vision_deps() -> None:
    if np is None or Image is None:
        raise RuntimeError("`gauge.vision` requires `numpy` and `Pillow` (`PIL`)")


def _load_rgb(frame: str | Path | object) -> Any:
    _require_vision_deps()
    if isinstance(frame, (str, Path)):
        with Image.open(frame) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    if isinstance(frame, Image.Image):
        return np.asarray(frame.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    return arr[..., :3].astype(np.uint8)


def show_image(image: str | Path | object, *, label: str | None = None) -> str:
    """Attach an image (file path, `PIL.Image`, or `numpy.ndarray`) directly to the `python`
    tool's multimodal result so the agent can visually inspect it without an extra `observe` turn.

    Returns the image path recorded for attachment. Outside a `python` tool run (when
    `GAUGE_SHOW_IMAGES_FILE` is unset), saves in-memory images to a temporary PNG and returns
    its path as a no-op.
    """
    global _SHOW_IMAGE_SEQ
    manifest = os.environ.get(SHOW_IMAGES_ENV, "").strip()
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"image not found: {path}")
        resolved = str(path)
    else:
        _require_vision_deps()
        if isinstance(image, Image.Image):
            pil = image.convert("RGB")
        else:
            arr = np.asarray(image)
            if arr.ndim == 2:
                if arr.dtype == np.bool_:
                    arr = arr.astype(np.uint8) * 255
                pil = Image.fromarray(arr.astype(np.uint8), mode="L").convert("RGB")
            else:
                pil = Image.fromarray(arr[..., :3].astype(np.uint8), mode="RGB")
        _SHOW_IMAGE_SEQ += 1
        out_dir = Path(manifest).parent if manifest else Path(tempfile.gettempdir())
        out_path = out_dir / f"gpy-show-{os.getpid()}-{_SHOW_IMAGE_SEQ}.jpg"
        pil.save(out_path, format="JPEG", quality=85)
        resolved = str(out_path)
    if manifest:
        entry: dict[str, Any] = {"path": resolved}
        if label:
            entry["label"] = str(label)
        with open(manifest, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
    return resolved


def _asked_of_the_engine(
    op: str,
    rgb: Any,
    planes: dict[str, Any],
    outs: dict[str, tuple[str, Any]],
    **asked: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """What `gauge picture` makes of `rgb` for one `op`: its report, and each file of `outs`
    (a spec key to the file's name and NumPy dtype) read back. `planes` are pictures passed
    beside it or, with no `rgb`, in its place: a spec key to an array of bytes or `float32`."""
    with tempfile.TemporaryDirectory(prefix="gauge_picture_") as td:
        tmp = Path(td)
        spec: dict[str, Any] = {"op": op, **asked}
        if rgb is not None:
            if rgb.ndim != 3 or rgb.shape[2] != 3:
                raise ValueError(f"a frame is grey or has three colours or more, got shape {rgb.shape}")
            np.ascontiguousarray(rgb, dtype=np.uint8).tofile(tmp / "rgb.u8")
            spec.update(rgb_path="rgb.u8", width=rgb.shape[1], height=rgb.shape[0])
        for key, plane in planes.items():
            name = f"{key}.bin"
            np.ascontiguousarray(plane).tofile(tmp / name)
            spec[key] = {"path": name, "width": plane.shape[1], "height": plane.shape[0]}
        for key, (name, _dtype) in outs.items():
            spec[key] = name
        said: dict[str, Any] | None = None
        worker = get_worker(None, locate_gauge=_find_gauge_bin, match_dir=False)
        if worker is not None:
            try:
                said = worker.call("picture", {"spec": spec, "baseDir": str(tmp)})
            except WorkerUnavailable:
                said = None
        if said is None:
            spec_p = tmp / "picture.json"
            spec_p.write_text(json.dumps(spec), encoding="utf-8")
            said = json.loads(_gauge_ran(_find_gauge_bin(), ["picture", str(spec_p)]).stdout)
        return said, {key: np.fromfile(tmp / name, dtype=dtype) for key, (name, dtype) in outs.items()}


def extract_foreground_mask(
    frame: str | Path | Image.Image | np.ndarray,
    *,
    border_frac: float = 0.06,
    threshold: float = 34.0,
    keep_largest: bool = False,
) -> np.ndarray:
    """What of a frame is not the colour of its border, as a boolean `(H, W)` mask, found by
    the engine (`gauge picture`). `keep_largest` keeps only the largest piece."""
    rgb = _load_rgb(frame)
    h, w, _ = rgb.shape
    if not (math.isfinite(border_frac) and math.isfinite(threshold)):
        raise ValueError("`border_frac` and `threshold` are finite numbers")
    _said, read = _asked_of_the_engine(
        "mask",
        rgb,
        {},
        {"out": ("mask.u8", np.uint8)},
        border_frac=float(border_frac),
        threshold=float(threshold),
        keep_largest=bool(keep_largest),
    )
    return read["out"].reshape(h, w) > 0


def extract_instance_crop(
    frame: str | Path | object,
    mask: Any | None = None,
    *,
    size: int = 256,
    pad_frac: float = 0.08,
) -> Any:
    """Tight-crop and square-pad an instance reference image for multi-view conditioning:
    what `mask` covers of the frame with a margin of `pad_frac`, as large as fits a square of
    `size` pixels (1 to 8192), on the colour of its own border. Cut by the engine
    (`gauge picture`)."""
    _require_vision_deps()
    rgb = _load_rgb(frame)
    h, w, _ = rgb.shape
    size = int(size)
    if not math.isfinite(pad_frac):
        raise ValueError("`pad_frac` is a finite number")
    planes: dict[str, Any] = {}
    if mask is not None:
        m = np.asarray(mask) > 0
        if m.ndim != 2 or m.shape != (h, w):
            raise ValueError(f"mask shape {m.shape} does not match frame size {(h, w)}")
        planes["mask"] = m.astype(np.uint8) * 255
    _said, read = _asked_of_the_engine(
        "crop",
        rgb,
        planes,
        {"out": ("crop.u8", np.uint8)},
        size=size,
        pad_frac=float(pad_frac),
    )
    return Image.fromarray(read["out"].reshape(size, size, 3), mode="RGB")


def analyze_video_beats_and_cuts(
    video_path: str | Path,
    *,
    cut_threshold: float | None = None,
    flash_luma: float = 228.0,
) -> dict[str, Any]:
    """A video's cuts, white flashes, onsets, beats and tempo, as the engine reads them
    (`gauge index`): nothing is computed here, and no `numpy` is needed.

    `flash_luma` is the mean grey, of 255, a frame is a flash at or above. The engine finds
    cuts by its own scene detection, so `cut_threshold` is no longer read.

    Times are in seconds. Beside what this always gave (`bpm`, `onsets_s`, `cuts_s`,
    `flashes_s`), the engine's beat grid and drum hits are there: `beats_s`, `kicks_s`,
    `snares_s`, the pauses in the sound as `pauses_s`, and `tempo_confidence` (0 to 1; 0
    with no steady tempo, when `bpm` is 0 too).
    """
    vp = Path(video_path).resolve()
    if not vp.is_file():
        raise FileNotFoundError(f"video not found: {vp}")
    if cut_threshold is not None:
        warnings.warn(
            "`cut_threshold` is no longer read: the engine finds cuts by its own scene detection",
            DeprecationWarning,
            stacklevel=2,
        )
    said: dict[str, Any] | None = None
    worker = get_worker(None, locate_gauge=_find_gauge_bin, match_dir=False)
    if worker is not None:
        try:
            said = worker.call("index", {"path": str(vp), "flashLuma": float(flash_luma)})
        except WorkerUnavailable:
            said = None
    if said is None:
        ran = _gauge_ran(_find_gauge_bin(), ["index", str(vp), f"--flash-luma={float(flash_luma)!r}"])
        said = json.loads(ran.stdout)
    duration = float(said.get("duration") or 0.0)
    fps = float(said.get("rate") or 0.0)
    tempo = said.get("tempo") or {}

    def seconds(times: Any) -> list[float]:
        return [round(float(t), 3) for t in times or []]

    return {
        "video": str(vp),
        "duration_s": round(duration, 3),
        "fps": round(fps, 3),
        "frames": int(round(duration * fps)),
        "bpm": round(float(tempo.get("bpm") or 0.0), 1),
        "tempo_confidence": round(float(tempo.get("confidence") or 0.0), 3),
        "onsets_s": seconds(said.get("onsets")),
        "beats_s": seconds(said.get("beats")),
        "kicks_s": seconds(said.get("kicks")),
        "snares_s": seconds(said.get("snares")),
        "cuts_s": seconds(said.get("cuts")),
        "flashes_s": seconds(said.get("flashes")),
        "pauses_s": [[round(float(a), 3), round(float(b), 3)] for a, b in said.get("pauses") or []],
    }
