"""In-memory registries for avatars, clips, training runs and behaviours.

PROTOTYPE SCOPE: single process, single user, wiped on restart. Uploaded images
are the only thing that touches disk. Swapping this for SQLite later means
changing this file only — nothing else reaches into the dicts.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from typing import Any

import config
import creations
import pose_library
from bodies import Body
from rewards import full_pose
from schemas import Clip, Rig, TrainConfig


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


@dataclass
class Avatar:
    id: str
    rig: Rig
    image_path: str | None = None
    name: str = "My avatar"
    #: Animations that came inside the avatar's GLB, as contract clips.
    clips: list[Clip] = field(default_factory=list)
    #: clip id -> index of the GLB animation it came from. Export keeps only
    #: these, so a model move deleted on Play is left out of the download.
    model_animations: dict[str, int] = field(default_factory=dict)
    #: Contract bones the model really has. A GLB may lack limbs, and only a
    #: fish has a tail; the Teach sliders offer only what can move.
    bones: list[str] = field(default_factory=list)
    #: What kind of body it has, read from its skeleton. The Teach sliders
    #: name a four-legged animal's arm bones as front legs.
    body: Body = field(default_factory=Body)
    #: Bumped each time the rig is rebuilt (moving joints), so the browser
    #: loads the new model instead of the one it has.
    rig_version: int = 0
    #: The last move of its joints, if it can still be undone: "rebuild"
    #: (seg_server keeps the joints before it) or "pivot" (undo_glb does).
    joints_undo: str | None = None
    #: The GLB before the last pivot-only move of its joints.
    undo_glb: bytes | None = None
    #: How it stands when nothing moves it: bone -> rotation, for the bones
    #: that differ from the T-pose (arms at its sides, say). Moves leave the
    #: bones they don't mention here, and training starts and measures from
    #: it. See pose_library.default_rest_pose.
    rest_pose: dict[str, list[float]] = field(default_factory=dict)
    #: Where copies of its drawing, picture and model are kept (creations.py).
    creation_id: str | None = None

    def to_json(self) -> dict[str, Any]:
        glb_url = (f"/api/avatars/{self.id}/glb"
                   + (f"?v={self.rig_version}" if self.rig_version else "")
                   if self.rig.format == "glb" else None)
        return {
            "id": self.id,
            "name": self.name,
            "image_url": f"/api/avatars/{self.id}/image" if self.image_path else None,
            # The viewport reads the resting pose off the rig, so every
            # screen stands the avatar the same way.
            "rig": {**self.rig.to_json(glb_url=glb_url),
                    "rest_pose": full_pose({}, self.rest_pose)},
            "clips": [clip.to_json() for clip in self.clips],
            "bones": self.bones,
            "four_legged": self.body.kind == "four_legged",
            # Degrees about Y from facing front, for one drawn side-on.
            "facing": self.body.facing,
            # Degrees about X from straight back to where its tail points.
            "tail_tilt": self.body.tail_tilt,
            # Things to ask it to do that suit its body.
            "ideas": pose_library.ideas(self.body),
            "joints_moved": self.joints_undo is not None,
            # How the last move was made: "rebuild" or "pivot" (or None).
            "joints_mode": self.joints_undo,
            "creation": creations.to_json(self.creation_id),
        }


@dataclass
class Behaviour:
    """A named, trained behaviour — the bridge from 'a pose' to 'a thing my
    avatar does', which is what the playground triggers."""

    id: str
    name: str
    clip: Clip
    avatar_id: str
    trained: bool = False
    best_reward: float = 0.0
    #: "taught" (made on the Teach step or learned in training) or "model"
    #: (an animation that came inside the avatar's GLB).
    source: str = "taught"

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "avatar_id": self.avatar_id,
            "trained": self.trained,
            "best_reward": self.best_reward,
            "source": self.source,
            "clip": self.clip.to_json(),
        }


class Store:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.avatars: dict[str, Avatar] = {}
        self.clips: dict[str, Clip] = {}
        self.behaviours: dict[str, Behaviour] = {}
        self.runs: dict[str, Any] = {}  # run_id -> TrainingRun (see training.py)
        self._run_order: list[str] = []

    # -- avatars ---------------------------------------------------------
    def add_avatar(self, rig: Rig, image_bytes: bytes | None = None,
                   mime: str = "image/png") -> Avatar:
        avatar_id = new_id("av")
        image_path = None
        if image_bytes:
            config.ensure_dirs()
            ext = {"image/png": ".png", "image/jpeg": ".jpg",
                   "image/webp": ".webp"}.get(mime, ".png")
            path = config.UPLOAD_DIR / f"{avatar_id}{ext}"
            path.write_bytes(image_bytes)
            image_path = str(path)

        avatar = Avatar(id=avatar_id, rig=rig, image_path=image_path)
        with self._lock:
            self.avatars[avatar_id] = avatar
        return avatar

    def get_avatar(self, avatar_id: str) -> Avatar | None:
        return self.avatars.get(avatar_id)

    # -- clips -----------------------------------------------------------
    def add_clip(self, clip: Clip) -> Clip:
        clip.id = clip.id or new_id("clip")
        with self._lock:
            self.clips[clip.id] = clip
        return clip

    def get_clip(self, clip_id: str) -> Clip | None:
        return self.clips.get(clip_id)

    # -- behaviours ------------------------------------------------------
    def add_behaviour(self, name: str, clip: Clip, avatar_id: str,
                      trained: bool = False, best_reward: float = 0.0,
                      source: str = "taught") -> Behaviour:
        behaviour = Behaviour(id=new_id("bhv"), name=name, clip=clip,
                              avatar_id=avatar_id, trained=trained,
                              best_reward=best_reward, source=source)
        with self._lock:
            self.behaviours[behaviour.id] = behaviour
        return behaviour

    def remove_behaviour(self, behaviour_id: str) -> Behaviour | None:
        """Delete a behaviour. A model move also leaves its avatar's moves."""
        with self._lock:
            behaviour = self.behaviours.pop(behaviour_id, None)
            if behaviour and behaviour.source == "model":
                avatar = self.avatars.get(behaviour.avatar_id)
                if avatar:
                    avatar.clips = [c for c in avatar.clips
                                    if c.id != behaviour.clip.id]
                    avatar.model_animations.pop(behaviour.clip.id, None)
        return behaviour

    def list_behaviours(self, avatar_id: str | None = None) -> list[Behaviour]:
        items = list(self.behaviours.values())
        if avatar_id:
            items = [b for b in items if b.avatar_id == avatar_id]
        return items

    # -- runs ------------------------------------------------------------
    #: Runs are the only records big enough to matter: each keeps every episode
    #: it produced so a browser can attach late and still draw the whole curve.
    #: At the 5000-episode ceiling that is tens of MB, and a class retraining all
    #: afternoon would accumulate them until the dyno is killed for memory. Keep
    #: a working set and drop the rest.
    MAX_RUNS = 20

    def add_run(self, run: Any) -> Any:
        with self._lock:
            self.runs[run.id] = run
            self._run_order.append(run.id)
            while len(self._run_order) > self.MAX_RUNS:
                evicted = self.runs.pop(self._run_order.pop(0), None)
                # Stop it first, or its worker thread keeps producing episodes
                # into a run nothing can reach any more.
                if evicted is not None:
                    evicted.stop()
        return run

    def get_run(self, run_id: str) -> Any | None:
        return self.runs.get(run_id)


#: The single process-wide store.
store = Store()
