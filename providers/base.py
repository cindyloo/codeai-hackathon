"""The three integration points.

If you are adding real functionality to this prototype, you are implementing
one of these three classes and nothing else. See docs/adding-a-provider.md for
a worked example.

Rules (enforced by tests/test_contract.py):
  1. Speak only schemas.py types, in and out.
  2. Import from schemas and rewards only — leave app, store, jobs and the
     other providers alone.
  3. Raise ProviderError(user_message=...) on failure. The user_message is
     shown verbatim to a child; anything else stays on the server.
  4. You run on a worker thread and may be slow, but you must call progress()
     and must remain interruptible.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
import math
from dataclasses import replace
from typing import Callable, Iterator

from rewards import full_pose, key_frames, match_to
from schemas import Clip, Episode, ProviderError, Rig, TrainConfig

#: progress(fraction 0..1, message shown to the user)
Progress = Callable[[float, str], None]


class Rigger(ABC):
    """Phase 1: a rendered character image becomes a rigged avatar."""

    @abstractmethod
    def rig(self, image_bytes: bytes, mime: str, progress: Progress) -> Rig:
        """Turn a rendered character image into a Rig.

        Return ``Rig(format="procedural", ...)`` to let the browser draw the
        figure from the bone tree, or ``Rig(format="glb", glb_bytes=...)`` with
        a real skinned mesh whose bone names match schemas.BONES exactly.

        The frontend renders both identically, so you can start procedural and
        switch to GLB later while the UI stays as it is.
        """

    def rig_glb(self, glb_bytes: bytes, progress: Progress) -> Rig:
        """Rig an uploaded GLB that has a mesh but no skeleton.

        Optional: a rigger that can't auto-rig meshes keeps this default.
        """
        raise ProviderError(
            "That model has no skeleton, and I can't add one right now. Try "
            "a rigged GLB, or draw your character instead!",
            detail=f"{type(self).__name__} cannot rig an uploaded GLB")

    def move_joints(self, source_id: str, positions: dict[str, list[float]],
                    progress: Progress, *, undo: bool = False) -> Rig:
        """Move joints of a rig this rigger built, by hand, and re-rig it.

        `source_id` is the Rig's; `positions` maps the rigger's own joint
        names to [x, y, z] in the rigged model's space. With `undo`, put the
        joints from before the last move back instead.

        Optional: a rigger that can't keeps this default.
        """
        raise ProviderError(
            "This avatar's joints can't be moved. Only avatars made by the "
            "avatar builder can.",
            detail=f"{type(self).__name__} cannot move joints")

    def to_usdz(self, glb_bytes: bytes, progress: Progress) -> bytes:
        """The same model as a USDZ, with every animation in it.

        USD has one timeline and no named clips, so the animations play one
        after another, in the GLB's order.

        Optional: a rigger that can't keeps this default.
        """
        raise ProviderError(
            "Only the avatar builder can make a USDZ, and it isn't connected. "
            "Pick GLB instead!",
            detail=f"{type(self).__name__} cannot make a USDZ")


class Poser(ABC):
    """Phase 2: words become a pose or a short animation."""

    @abstractmethod
    def pose(self, prompt: str, rig: Rig, progress: Progress) -> Clip:
        """Turn a prompt like "waves arms in the air" into a Clip.

        A single pose is a 1-keyframe clip. Poses are LOCAL rotations relative
        to rest, as quaternions [x, y, z, w]. You need only include the bones
        you move; the rest are filled from the rest pose.

        Only names in schemas.BONES are accepted — an unknown bone raises,
        loudly and immediately.

        ``rig.body`` (bodies.Body, or None) says what the avatar is. Author
        for a figure facing +Z; the app turns the result for one that doesn't.
        """

    def ideas(self, rig: Rig) -> list[str]:
        """Short things to ask this avatar to do ("rears up"), or [] to leave
        the ones the app already has. May be slow. Optional."""
        return []


class Trainer(ABC):
    """Phases 3 and 4: the avatar learns to hit a target pose."""

    @abstractmethod
    def train(self, rig: Rig, target: Clip, cfg: TrainConfig,
              stop: threading.Event) -> Iterator[Episode]:
        """Yield one Episode per training episode.

        Yield as you go: each Episode is pushed to the browser the moment it is
        produced, which is what makes the learning curve appear live.

        You MUST check ``stop.is_set()`` between episodes and return promptly
        when it is set — the child pressed stop.

        Score with rewards.reward() so that the reward sliders in the UI keep
        meaning what they say.
        """

    #: (goal, goal_stretch, episodes, start_pose, start_stretch, stop) ->
    #: Episodes numbered 1..episodes, `match` measured against that goal.
    PoseTrainer = Callable[..., Iterator[Episode]]

    @staticmethod
    def each_key_pose(target: Clip, cfg: TrainConfig, stop: threading.Event,
                      train_pose: "Trainer.PoseTrainer") -> Iterator[Episode]:
        """Train towards each of the target's key poses in turn.

        A squash then a stretch has two key poses (rewards.key_frames); a
        trainer that learned only one would drop the other. This splits
        cfg.episodes between them and runs `train_pose` on each, then
        renumbers its episodes into one run: `key`/`keys` say which key pose
        is being learned, `key_match` is the match to it, and `match` is the
        average over every key pose (the best each has reached so far, or
        where it starts), so the curve keeps climbing. A move with one key
        pose is a single call, exactly as before.
        """
        rest = cfg.rest_pose
        keys = key_frames(target, rest)[:max(1, cfg.episodes)]
        starts = []
        for i, (_t, goal, goal_stretch) in enumerate(keys):
            given = (cfg.start_keys or [])[i:i + 1]
            pose = full_pose(given[0]["pose"] if given else cfg.start_pose or {}, rest)
            stretch = given[0]["stretch"] if given else cfg.start_stretch
            starts.append((pose, stretch))
        reached = [match_to(pose, stretch, goal, goal_stretch, rest)
                   for (pose, stretch), (_t, goal, goal_stretch) in zip(starts, keys)]

        share, extra = divmod(cfg.episodes, len(keys))
        offset, best = 0, -math.inf
        for key, ((_t, goal, goal_stretch), (pose, stretch)) in enumerate(zip(keys, starts)):
            episodes = share + (1 if key < extra else 0)
            last_key = key == len(keys) - 1
            for ep in train_pose(goal, goal_stretch, episodes, pose, stretch, stop):
                reached[key] = max(reached[key], ep.match)
                best = max(best, ep.best_reward)
                stopped = ep.done and ep.note == "Stopped"
                yield replace(ep, episode=offset + ep.episode, best_reward=best,
                              key=key, keys=len(keys), key_match=ep.match,
                              match=sum(reached) / len(reached),
                              done=ep.done and (last_key or stopped))
                if stopped:
                    return
            offset += episodes
