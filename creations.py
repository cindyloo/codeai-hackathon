"""A copy of what each character was made from, saved step by step.

Every render starts a folder under ``DATA_DIR/creations``, named for when it
was made, and each step adds its file as soon as it finishes:

    20261227-101502-3f9c.../
        1-drawing.png    what was drawn (or the photo, cut out)
        2-picture.png    the image fal.ai made from it
        3-model.glb      the rigged 3D model, if one was built
        4-posed.png      the T-pose image fal.ai made from the picture

So a step that fails still leaves the ones before it. Nothing is overwritten:
a second model for the same picture becomes ``3-model-2.glb``.

Saving is a side effect of making the character, never a reason to fail it:
a full disk is logged and the child carries on.
"""

from __future__ import annotations

import re
import secrets
from datetime import datetime
from pathlib import Path

import config
from logs import log

#: kind -> file stem, numbered in the order the steps happen.
STEPS = {
    "drawing": "1-drawing",
    "picture": "2-picture",
    "model": "3-model",
    "posed": "4-posed",
}

_EXTENSIONS = {"image/jpeg": ".jpg", "image/jpg": ".jpg",
               "image/webp": ".webp", "model/gltf-binary": ".glb"}

# Ids arrive from the browser and become folder names, so only ones this
# module could have made are looked up. The random part keeps them unguessable.
_ID = re.compile(r"\d{8}-\d{6}-[0-9a-f]{16}")


def start() -> str:
    """A new creation's id. Its folder appears with its first file."""
    return f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(8)}"


def find(creation_id: str | None) -> str | None:
    """``creation_id`` if it is a creation saved here, else None."""
    if creation_id and _ID.fullmatch(creation_id) and _folder(creation_id).is_dir():
        return creation_id
    return None


def save(creation_id: str | None, kind: str, data: bytes | None, mime: str) -> None:
    """Add one step's file to a creation. Logs, rather than raises, on failure."""
    if not creation_id or not data:
        return
    extension = _EXTENSIONS.get(mime, ".png")
    folder = _folder(creation_id)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        number = 1
        while True:
            suffix = f"-{number}" if number > 1 else ""
            path = folder / f"{STEPS[kind]}{suffix}{extension}"
            try:
                with path.open("xb") as file:
                    file.write(data)
                break
            except FileExistsError:
                number += 1
        log(f"[creation] saved {path}")
    except OSError as exc:
        log(f"[creation] couldn't save the {kind} of {creation_id}: {exc}")


def latest(creation_id: str, kind: str) -> Path | None:
    """The newest saved file of one kind, or None."""
    if kind not in STEPS or not find(creation_id):
        return None
    found = [p for p in _folder(creation_id).iterdir()
             if re.fullmatch(re.escape(STEPS[kind]) + r"(-\d+)?", p.stem)]
    # Shorter first, so -10 sorts after -9.
    return max(found, key=lambda p: (len(p.stem), p.stem), default=None)


def to_json(creation_id: str | None) -> dict | None:
    """What the browser needs to offer the copies: a link per saved kind."""
    if not find(creation_id):
        return None
    return {
        "id": creation_id,
        "copies": {kind: f"/api/creations/{creation_id}/{kind}"
                   for kind in STEPS if latest(creation_id, kind)},
    }


def _folder(creation_id: str) -> Path:
    return config.CREATIONS_DIR / creation_id
