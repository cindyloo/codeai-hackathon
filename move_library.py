"""Moves people made and kept, offered to other characters they'd work on.

Saving a move on Teach adds it here. A move is remembered as the bones it
turns and the way each of those pointed on the body it was made for. It is
offered to any avatar that has those bones pointing much the same way: a tail
wag made for a fish suits a horse. A couple that don't suit it are offered
too, marked odd: a horse waving its front legs like arms is worth seeing.

What is kept is only that: no drawing, no words anyone typed (a move's name
could be a child's), and no id that leads back to them. Moves are named here
from what they do.

One JSON file per move under DATA_DIR/moves.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

import config
from bodies import FLOOR_SLACK, Body, moved_bones
from logs import log
from schemas import BONE_SET, Clip, ContractError, Keyframe, validate_clip

#: Bones may point this far apart, in degrees, and still be "the same way".
MAX_ANGLE = 45.0
#: Stop keeping new moves at this many, so nobody can fill the disk.
MAX_MOVES = 1000

_ID = re.compile(r"[0-9a-f]{16}")

#: Words for a move that may be repeated to other people, if its name has one.
_WORDS = {
    "wave": "Wave", "waving": "Wave", "walk": "Walk", "trot": "Trot",
    "gallop": "Gallop", "run": "Run", "jump": "Jump", "hop": "Hop",
    "dance": "Dance", "dancing": "Dance", "jig": "Jig", "bow": "Bow",
    "kick": "Kick", "spin": "Spin", "twirl": "Spin", "swim": "Swim",
    "fly": "Fly", "flap": "Flap", "wag": "Wag", "swish": "Swish", "nod": "Nod",
    "shake": "Shake", "wiggle": "Wiggle", "wobble": "Wobble", "stretch": "Stretch",
    "squash": "Squash", "squish": "Squish", "rear": "Rear up", "stomp": "Stomp",
    "clap": "Clap", "march": "March", "sit": "Sit", "crouch": "Crouch",
    "cross": "Cross", "tilt": "Tilt", "skip": "Skip", "sway": "Sway",
    "bounce": "Bounce",
}


def remember(clip: Clip, body: Body, avatar_id: str) -> str | None:
    """Keep a move. Returns its id, or None if there was nothing to keep.

    Never raises for a disk problem: saving the move for its own avatar
    matters more than sharing it.
    """
    frames = body.turned(clip.keyframes, back=True)
    rest = body.turned([Keyframe(t=0, pose=body.rest_pose)], back=True)[0].pose
    bones = moved_bones(frames, rest)
    directions = {b: body.direction(b) for b in bones}
    # A bone we can't place can't be matched to anyone else's.
    if any(d is None for d in directions.values()):
        return None
    if not bones and not any(k.stretch for k in frames):
        return None

    keyframes = [{"t": k.t, "stretch": k.stretch,
                  "pose": {b: [round(v, 5) for v in k.pose.get(b, rest.get(b, (0, 0, 0, 1)))]
                           for b in bones}} for k in frames]
    move_id = hashlib.sha256(json.dumps(keyframes).encode()).hexdigest()[:16]
    record = {
        "word": next((_WORDS[w] for w in re.findall(r"[a-z]+", clip.name.lower())
                      if w in _WORDS), None),
        "directions": {b: [round(v, 4) for v in d] for b, d in directions.items()},
        "loop": clip.loop, "fps": clip.fps, "keyframes": keyframes,
        # So an avatar isn't offered its own move back. It means nothing
        # once the avatar is gone.
        "avatar_id": avatar_id,
    }
    folder = config.MOVES_DIR
    try:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{move_id}.json"
        if path.exists():
            return move_id
        if sum(1 for _ in folder.glob("*.json")) >= MAX_MOVES:
            log(f"[moves] library is full ({MAX_MOVES}); not keeping {move_id}")
            return None
        # Written whole, then named: a reader never sees half a move.
        part = folder / f"{move_id}.part"
        part.write_text(json.dumps(record))
        part.replace(path)
    except OSError as exc:
        log(f"[moves] couldn't keep a move: {exc}")
        return None
    log(f"[moves] learned {move_id} ({record['word'] or 'unnamed'}, {len(bones)} bones)")
    return move_id


def offers(body: Body, avatar_id: str, limit: int = 6, odd: int = 2) -> list[dict[str, Any]]:
    """Moves that suit this body, best match first, then up to `odd` that
    have the bones but were made for a quite different shape, because an arm
    wave done by a horse's front legs is funny: [{id, name, odd}]."""
    if not config.MOVES_DIR.is_dir():
        return []
    found = []
    for path in config.MOVES_DIR.glob("*.json"):
        record = _read(path.stem)
        if not record or record.get("avatar_id") == avatar_id:
            continue
        angle = _angle(record, body)
        if angle is None:
            continue
        if angle <= MAX_ANGLE and body.sinks(_keyframes(record, body)) > FLOOR_SLACK:
            continue
        found.append((angle, path.stem, _name(record, body)))
    # Several people's waves are one offer: the best fitting.
    best: dict[str, dict[str, Any]] = {}
    for angle, move_id, name in sorted(found):
        best.setdefault(name, {"id": move_id, "name": name, "odd": angle > MAX_ANGLE})
    fits = [m for m in best.values() if not m["odd"]][:limit]
    return fits + [m for m in best.values() if m["odd"]][:odd]


def adapt(move_id: str, body: Body) -> Clip | None:
    """A kept move as a clip for this body, or None if it lacks the bones."""
    record = _read(move_id)
    if not record or _angle(record, body) is None:
        return None
    return validate_clip(Clip(
        name=_name(record, body), loop=record["loop"], fps=record["fps"],
        keyframes=body.turned(_keyframes(record, body))))


def _keyframes(record, body: Body) -> list[Keyframe]:
    """Facing +Z, with everything the move leaves alone at this body's rest."""
    rest = body.turned([Keyframe(t=0, pose=body.rest_pose)], back=True)[0].pose
    return [Keyframe(t=k["t"], stretch=k["stretch"], pose={**rest, **k["pose"]})
            for k in record["keyframes"]]


def _read(move_id: str) -> dict[str, Any] | None:
    if not _ID.fullmatch(move_id or ""):
        return None
    try:
        record = json.loads((config.MOVES_DIR / f"{move_id}.json").read_text())
        validate_clip({"name": "move", "keyframes": record["keyframes"],
                       "fps": record["fps"]})
        assert set(record["directions"]) <= BONE_SET and "loop" in record
        return record
    except (OSError, ValueError, KeyError, TypeError, AttributeError,
            AssertionError, ContractError) as exc:
        if not isinstance(exc, FileNotFoundError):
            log(f"[moves] can't read {move_id}: {exc}")
        return None


def _angle(record, body: Body) -> float | None:
    """The furthest any of the move's bones points from where it did on the
    body it was made for, in degrees; None if this body lacks one of them."""
    worst = 0.0
    for bone, was in record["directions"].items():
        now = body.direction(bone) if bone in body.bones else None
        if now is None:
            return None
        dot = max(-1.0, min(1.0, sum(a * b for a, b in zip(was, now))))
        worst = max(worst, math.degrees(math.acos(dot)))
    return worst


def _name(record, body: Body) -> str:
    if record.get("word"):
        return record["word"]
    arms = {"four_legged": "front legs", "winged": "wings", "fish": "fins"}.get(
        body.kind, "arms")
    legs = "back legs" if body.kind == "four_legged" else "legs"
    moved = set(record["directions"])
    parts = [label for label, bones in (
        ("body", {"hips", "spine"}), ("head", {"neck", "head"}),
        (arms, {b for b in BONE_SET if b[2:] in ("shoulder", "elbow", "hand")}),
        (legs, {b for b in BONE_SET if b[2:] in ("hip", "knee", "foot")}),
        ("tail", {"tail", "tail_tip"})) if moved & bones]
    if not parts:
        return "Stretch and squash"
    text = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    return "Move the " + text
