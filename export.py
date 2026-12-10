"""Turn a finished training run into something the next stage can consume.

Two artifacts from one place, because they have different audiences:

  build_glb()      the avatar's GLB carrying a looping T-pose -> learned
                   pose -> T-pose animation, with both poses and the training
                   metadata embedded in asset.extras. For rendering, for
                   downstream 3D tools, for a human to open — and for loading
                   back into the app, which imports its animations as moves.

  build_document() a small JSON document — bones, start pose, end pose,
                   provenance. This is what the animation step should be given.

DO NOT SEND THE GLB TO AN LLM. A real Meshy export is ~3.6MB, which is ~5M
characters base64'd, and essentially all of it is mesh, textures and skin
weights that no language model can act on. The JSON document is a few hundred
tokens and carries every fact the animation step actually needs.
"""

from __future__ import annotations

from typing import Any

import gltf
from rewards import full_pose, key_frames
from schemas import (
    ARTICULATED_BONES,
    BONE_TREE,
    BONES,
    MIXAMO_BONE_MAP,
)

#: Bump when the shape of the exported document changes, so a consumer written
#: against an older export can say so rather than misread it.
SCHEMA_VERSION = 1

#: Seconds into the baked animation at which each pose is reached: ease out of
#: the T-pose, hold the learned pose, ease back so the clip loops seamlessly.
ANIMATION_TIMING = (("start", 0.0), ("end", 1.0), ("end", 2.0), ("start", 3.0))


class ExportError(Exception):
    """Export cannot proceed. ``user_message`` is safe to show a child."""

    def __init__(self, user_message: str, status: int = 400, detail: str = ""):
        super().__init__(detail or user_message)
        self.user_message = user_message
        self.status = status
        self.detail = detail


def final_pose(run) -> dict[str, list[float]]:
    """The pose the learner ended on.

    The hill-climber only ever accepts improvements, so the last episode's pose
    is also the best one. Taken from the end of history rather than tracked
    separately so that a run stopped early still exports what is on screen.
    """
    history = getattr(run, "_history", None)
    if not history:
        raise ExportError("That run hasn't produced a pose yet.", 409,
                          "no episodes in run history")
    return history[-1].pose


def final_stretch(run) -> float:
    """The squash/stretch the learner ended on, with final_pose."""
    final_pose(run)  # the same "no episodes yet" error
    return run._history[-1].stretch


def key_timing(clip, rest=None) -> tuple[list[tuple[float, dict, float]], float]:
    """The clip's key poses as the learned move plays them, and its loop.

    Returns ([(t, pose, stretch)], seconds): each key pose at its own time in
    the move, counted from the first, and how long one loop lasts, so the
    learned move keeps the move's rhythm.
    """
    keys = key_frames(clip, rest)
    first = keys[0][0]
    timed = [(round(t - first, 3), pose, stretch) for t, pose, stretch in keys]
    span = clip.keyframes[-1].t - clip.keyframes[0].t if clip.keyframes else 0.0
    seconds = span if span > timed[-1][0] else timed[-1][0] + 1.0
    return timed, round(seconds, 3)


def final_keys(run) -> list[tuple[dict[str, list[float]], float]]:
    """What the learner reached on each key pose, in order, as (pose, stretch).

    The last episode spent on each one. A run stopped early has only the key
    poses it got to.
    """
    final_pose(run)  # the same "no episodes yet" error
    reached: dict[int, Any] = {}
    for ep in run._history:
        reached[ep.key] = ep
    return [(reached[k].pose, reached[k].stretch) for k in sorted(reached)]


def learned_keyframes(run) -> list[tuple[float, dict[str, list[float]], float]]:
    """The learned move as (t, pose, stretch) keyframes, ready to bake.

    One key pose eases out of the T-pose, holds, and eases back
    (ANIMATION_TIMING). Several play one after another at the move's own
    timing, then back to the first, so the loop doesn't snap.
    """
    reached = final_keys(run)
    if len(reached) == 1:
        pose, stretch = reached[0]
        frames = {"start": (full_pose({}, run.cfg.rest_pose), 0.0), "end": (pose, stretch)}
        return [(t, *frames[which]) for which, t in ANIMATION_TIMING]
    timed, seconds = run.key_timing
    frames = [(t, pose, stretch) for (t, _p, _s), (pose, stretch) in zip(timed, reached)]
    if len(frames) < len(timed):
        # Stopped part way: space what it reached evenly instead.
        frames = [(float(i), pose, stretch) for i, (pose, stretch) in enumerate(reached)]
        seconds = float(len(frames))
    return frames + [(seconds, frames[0][1], frames[0][2])]


def build_document(run, avatar, clip) -> dict[str, Any]:
    """The compact, LLM-ready description of what was learned."""
    end = final_pose(run)
    last = run._history[-1]

    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run.id,
        "avatar_id": avatar.id,

        # The vocabulary. A consumer needs no other file to interpret the poses.
        "skeleton": {
            "bones": list(BONES),
            "articulated": list(ARTICULATED_BONES),
            "hierarchy": {b: BONE_TREE[b][0] for b in BONES},
            "rest_offsets": {b: list(BONE_TREE[b][1]) for b in BONES},
            "pose_format": ("bone name -> local rotation relative to rest, "
                            "quaternion [x, y, z, w]"),
        },

        # The two ends of the animation the next step has to fill in.
        "poses": {
            "start": {b: list(q) for b, q in full_pose({}, run.cfg.rest_pose).items()},
            "end": {b: list(q) for b, q in end.items()},
        },
        # Whole-figure squash/stretch at each end (see Keyframe.stretch).
        "stretches": {"start": 0.0, "end": final_stretch(run)},
        # A move with several key poses learns each one; "end" is the last.
        "key_poses": [{"pose": {b: list(q) for b, q in pose.items()},
                       "stretch": stretch} for pose, stretch in final_keys(run)],
        "start_pose_note": ("The avatar's resting pose (arms at its sides, "
                            "for one with arms). Every pose is a rotation "
                            "from the GLB's bind T-pose, where every bone is "
                            "at identity."),

        # Why this pose — the intent an animator would want.
        "target": {
            "name": clip.name,
            "prompt": clip.prompt,
        },

        "training": {
            "episodes": run.cfg.episodes,
            "episodes_run": last.episode,
            "best_reward": round(run.best_reward, 4),
            "match": round(last.match, 4),
            "reward_weights": dict(run.cfg.reward_weights),
        },
    }


def _open_avatar_glb(avatar):
    """(document, binary, bones) for the avatar's GLB, with only the model
    animations it still has as moves: one deleted on Play (an old
    "(learned)" bake, say) stays out of every export."""
    if avatar.rig.format != "glb" or not avatar.rig.glb_bytes:
        raise ExportError(
            "This avatar is drawn as a stick figure, so there's no model to "
            "export. Give it a rigged body first.",
            409, f"rig.format={avatar.rig.format!r}")

    try:
        document, binary = gltf.read_glb(avatar.rig.glb_bytes)
    except gltf.GlbError as exc:
        raise ExportError("That avatar's model file couldn't be read.", 500,
                          str(exc)) from exc

    bones = gltf.resolve_bones(document)
    if not bones:
        raise ExportError(
            "That avatar's model has no bones I recognise, so it can't be posed.",
            409, "no contract bones resolved in the GLB")

    animations = document.get("animations") or []
    keep = set(avatar.model_animations.values())
    document["animations"] = [a for i, a in enumerate(animations) if i in keep]
    return document, binary, bones


def clip_keyframes(clip, rest=None) -> list[tuple[float, dict[str, list[float]], float]]:
    """A clip as (t, pose, stretch) animation keyframes, every bone filled in.

    Bones a keyframe leaves out are at `rest`, the avatar's resting pose (the
    T-pose without one). A single pose (what training saves) becomes rest ->
    pose -> hold -> rest on ANIMATION_TIMING, as the browser plays it
    (performableClip in pose.js); a clip of several poses keeps its own timing.
    """
    def full(pose):
        return full_pose(pose, rest)

    if len(clip.keyframes) == 1:
        only = clip.keyframes[0]
        frames = {"start": (full({}), 0.0), "end": (full(only.pose), only.stretch)}
        return [(t, *frames[which]) for which, t in ANIMATION_TIMING]
    return [(k.t, full(k.pose), k.stretch) for k in clip.keyframes]


def build_avatar_glb(avatar, behaviours) -> tuple[bytes, dict[str, Any]]:
    """The avatar's GLB with every move it has, for the Render step.

    Each taught behaviour (learned, a caught sequence, hand-built, imagined)
    is baked in as an animation, in the order given; the model's own
    animations the avatar still has follow. Returns (bytes, summary).
    """
    document, binary, bones = _open_avatar_glb(avatar)
    kept = document["animations"]
    document["animations"] = []

    taken = {a.get("name", "") for a in kept}
    baked = []
    for behaviour in behaviours:
        if behaviour.source == "model" or not behaviour.clip.keyframes:
            continue
        # Unique names, so a player's animation menu can tell them apart.
        name, n = behaviour.name, 2
        while name in taken:
            name, n = f"{behaviour.name} ({n})", n + 1
        taken.add(name)
        baked.append((name, behaviour.clip))

    # A move that stretches needs the pivot; once there is one, every move we
    # bake drives it, so none inherits a stretch another left behind.
    pivot = gltf.find_stretch_pivot(document)
    if pivot is None and any(k.stretch for _name, clip in baked for k in clip.keyframes):
        pivot = gltf.ensure_stretch_pivot(document)

    # Each new animation goes first, so bake last to first.
    for name, clip in reversed(baked):
        frames = clip_keyframes(clip, avatar.rest_pose)
        binary = gltf.add_pose_animation(
            document, binary, [(t, pose) for t, pose, _s in frames], bones,
            name=name, stretches=[s for _t, _p, s in frames], pivot=pivot)

    document["animations"] += kept
    summary = {
        "schema_version": SCHEMA_VERSION,
        "avatar_id": avatar.id,
        "baked_animations": [name for name, _clip in baked],
        "kept_animations": [a.get("name", "") for a in kept],
        "posed": "start",
    }
    gltf.attach_extras(document, summary)
    return gltf.write_glb(document, binary), summary


def build_glb(run, avatar, clip) -> tuple[bytes, dict[str, Any]]:
    """The avatar's GLB with the learned move baked in as an animation.

    Returns (bytes, document). The animation moves from the START pose (the
    file's bind T-pose) to the END pose and back. The node rotations stay at
    bind: anything that reads a rig — this app included, when the file is
    loaded back — takes them as the rest pose, so baking the end pose into
    them would offset every later move by it.
    """
    document, binary, bones = _open_avatar_glb(avatar)
    payload = build_document(run, avatar, clip)
    payload["kept_animations"] = [a.get("name", "") for a in document["animations"]]

    # Named as "Save what it learned" names it, so loading the file back
    # doesn't give two moves called "Walk" when the rig brought its own.
    name = f"{clip.name} (learned)"
    learned = learned_keyframes(run)
    keyframes = [(t, pose) for t, pose, _s in learned]
    stretches = [s for _t, _p, s in learned]
    # A file that already has a stretch pivot drives it even when this move
    # doesn't stretch, or it would play on in another move's stretch.
    pivot = gltf.find_stretch_pivot(document)
    if pivot is None and any(stretches):
        pivot = gltf.ensure_stretch_pivot(document)
    binary = gltf.add_pose_animation(document, binary, keyframes, bones,
                                     name=name, stretches=stretches, pivot=pivot)

    # Record what actually moved. A rig missing bones still exports, but the
    # consumer should be able to tell which joints were driven and which were
    # left at bind rather than inferring it from the geometry.
    nodes = document.get("nodes", [])
    payload["node_map"] = {
        bone: nodes[index].get("name", f"node[{index}]")
        for bone, index in sorted(bones.items())
    }
    payload["unmapped_bones"] = [b for b in BONES if b not in bones]
    payload["bone_aliases"] = {"mixamo": dict(MIXAMO_BONE_MAP)}
    payload["posed"] = "start"
    if len(learned) == len(ANIMATION_TIMING) and len(payload["key_poses"]) == 1:
        described = [{"t": t, "pose": which} for which, t in ANIMATION_TIMING]
    else:
        count = len(learned) - 1
        described = [{"t": t, "pose": f"key_poses[{i % count}]"}
                     for i, (t, _p, _s) in enumerate(learned)]
    payload["animation"] = {
        "name": name,
        "duration": learned[-1][0],
        "keyframes": described,
    }

    gltf.attach_extras(document, payload)
    return gltf.write_glb(document, binary), payload
