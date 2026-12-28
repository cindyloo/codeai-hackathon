"""What kind of body an avatar has, read from its own skeleton.

A move is only right for the body it was made for: "walk" on a horse is four
legs, a snowman has no knees. ``Body`` is what the posers and the move
library know about the avatar in front of them: which joints it has, which
way each one points, what it stands on.

Everything in it is as if the avatar faced +Z, the contract's front. A
four-legged animal drawn side-on faces along X instead; ``facing`` is that
turn, and ``turned`` puts a pose made facing front onto it.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace

from rewards import full_pose, quat_angle, quat_from_euler, quat_mul, quat_rotate
from schemas import BONE_TREE, BONES, IDENTITY_QUAT, TAIL_BONES, Keyframe

#: The next joint along: which way a bone points is towards it.
_NEXT = {
    "hips": "spine", "spine": "neck", "neck": "head", "tail": "tail_tip",
    **{f"{s}_{a}": f"{s}_{b}" for s in "LR" for a, b in (
        ("shoulder", "elbow"), ("elbow", "hand"), ("hip", "knee"), ("knee", "foot"))},
}

#: How far below the ground, as a share of its height, a joint may go before
#: a move counts as going through the floor. Joints sit inside the body, and
#: a bent foot dips a little.
FLOOR_SLACK = 0.12


@dataclass
class Body:
    #: "person", "four_legged", "winged", "fish" or "other"
    kind: str = "person"
    bones: list[str] = field(default_factory=lambda: [
        b for b in BONES if b not in TAIL_BONES])
    #: contract bone -> where its joint is at rest in the T-pose
    positions: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    #: degrees about Y from facing +Z
    facing: float = 0.0
    #: degrees about X from straight back to the way a four-legged animal's tail
    #: points: -90 hangs straight down, 90 stands straight up
    tail_tilt: float = 0.0
    #: What the drawing was seen as ("horse"), if known.
    subject: str = ""
    #: How it stands when nothing moves it (Avatar.rest_pose).
    rest_pose: dict[str, list[float]] = field(default_factory=dict)

    def direction(self, bone: str) -> tuple[float, float, float] | None:
        """Unit vector along a bone. The last of a chain has nothing to
        point to, so it carries on the way its parent goes."""
        after = _NEXT.get(bone)
        if bone in self.positions and after in self.positions:
            d = [b - a for a, b in zip(self.positions[bone], self.positions[after])]
            length = math.sqrt(sum(v * v for v in d))
            if length > 1e-6:
                return (d[0] / length, d[1] / length, d[2] / length)
        parent = BONE_TREE[bone][0]
        if bone in self.positions and parent and _NEXT.get(parent) == bone:
            return self.direction(parent)
        return None

    def sinks(self, keyframes: list[Keyframe]) -> float:
        """How far the move pushes a joint through the floor, as a share of
        the body's height. 0 when it stays above."""
        if not self.positions or self.kind == "fish":   # it swims above it
            return 0.0
        heights = [p[1] for p in self.positions.values()]
        floor, tall = min(heights), max(heights) - min(heights)
        if tall <= 1e-6:
            return 0.0
        lowest = min(y for k in keyframes
                     for y in (p[1] for p in self._posed(k.pose).values()))
        return max(0.0, (floor - lowest) / tall)

    def _posed(self, pose) -> dict[str, tuple[float, float, float]]:
        pose = full_pose(pose, self.rest_pose)
        turn, at = {}, {}
        for bone, (parent, _offset) in BONE_TREE.items():
            local = tuple(pose[bone])
            turn[bone] = quat_mul(turn[parent], local) if parent else local
            if bone not in self.positions:
                continue
            here = self.positions[bone]
            if parent in at:
                before = self.positions[parent]
                moved = quat_rotate(turn[parent], tuple(
                    a - b for a, b in zip(here, before)))
                here = tuple(a + b for a, b in zip(at[parent], moved))
            at[bone] = here
        return at

    def turned(self, keyframes: list[Keyframe], back: bool = False) -> list[Keyframe]:
        """Keyframes made facing +Z, for the way this body faces; `back`
        undoes it."""
        if not self.facing:
            return list(keyframes)
        q = quat_from_euler(0, -self.facing if back else self.facing, 0)
        undo = (-q[0], -q[1], -q[2], q[3])
        return [replace(k, pose={b: list(quat_mul(quat_mul(q, r), undo))
                                 for b, r in k.pose.items()}) for k in keyframes]


    def aim_tail(self, keyframes: list[Keyframe]) -> list[Keyframe]:
        """Tail turns made for one pointing straight back, for the way this
        one points: a wag is side to side even if it hangs down, where a turn
        about Y would only twist it."""
        if not self.tail_tilt:
            return list(keyframes)
        q = quat_from_euler(self.tail_tilt, 0, 0)
        undo = (-q[0], -q[1], -q[2], q[3])
        return [replace(k, pose={
            b: list(quat_mul(quat_mul(q, r), undo)) if b in TAIL_BONES else r
            for b, r in k.pose.items()}) for k in keyframes]


def fill_rest(keyframes: list[Keyframe], body: Body | None) -> list[Keyframe]:
    """Bones a move leaves out stand at the avatar's resting pose.

    Validation fills them from the T-pose, so without this a bow throws a
    character's arms straight out.
    """
    if body is None or not body.rest_pose:
        return keyframes
    return [replace(k, pose={**body.rest_pose, **k.pose}) for k in keyframes]


def moved_bones(keyframes: list[Keyframe], rest: dict | None = None,
                degrees: float = 2.0) -> list[str]:
    """The bones a move turns away from rest, in contract order."""
    still = full_pose({}, rest)
    return [b for b in BONES if any(
        math.degrees(quat_angle(k.pose.get(b, still[b]), still[b])) > degrees
        for k in keyframes)]


def read_body(bones: list[str], joint_names, positions: dict | None = None,
              subject: str = "") -> Body:
    """Work out a body from its bones, joint names and joint positions."""
    words = {w for name in joint_names for w in name.lower().split("_")}
    has = set(bones)
    if "front" in words:
        kind = "four_legged"
    elif "wing" in words:
        kind = "winged"
    elif "fin" in words:
        kind = "fish"
    elif {"L_shoulder", "R_shoulder", "L_hip", "R_hip"} <= has:
        kind = "person"
    else:
        kind = "other"

    positions = {b: tuple(p) for b, p in (positions or {}).items() if b in has}
    facing = 0.0
    if kind == "four_legged" and {"head", "hips"} <= set(positions):
        # Drawn side-on, its head is off to one side of its hips.
        dx = positions["head"][0] - positions["hips"][0]
        dz = positions["head"][2] - positions["hips"][2]
        if abs(dx) > abs(dz):
            facing = math.copysign(90.0, dx)
            q = quat_from_euler(0, -facing, 0)
            positions = {b: quat_rotate(q, p) for b, p in positions.items()}
    tail_tilt = 0.0
    if kind == "four_legged" and TAIL_BONES <= set(positions):
        _, dy, dz = (b - a for a, b in zip(positions["tail"], positions["tail_tip"]))
        if math.hypot(dy, dz) > 1e-6:
            tail_tilt = math.degrees(math.atan2(dy, -dz))
    # It comes from a vision model reading a drawing: one short line of it.
    subject = re.sub(r"[^\w ,'()-]", " ", subject or "")
    return Body(kind=kind, bones=list(bones), positions=positions, facing=facing,
                tail_tilt=tail_tilt, subject=" ".join(subject.split())[:60])
