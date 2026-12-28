"""Shared move vocabulary for both posers: keyword-matched, hand-authored
clips as a cheap deterministic first pass, plus a hash-seeded fallback so an
unmatched prompt still produces something. Used by providers/mock/posing.py
directly, and by providers/real/posing.py as its fast path before it falls
back to LLM code-generation for anything this library doesn't cover.

Neither providers/mock nor providers/real imports the other (see
CONTRACT.md rule 2) — this module is the neutral home both import from
instead.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import replace

from rewards import quat_from_euler, target_distance
from schemas import ARTICULATED_BONES, MAX_CLIP_DURATION, MAX_KEYFRAMES, Keyframe

#: Rotation conventions for this skeleton, reused verbatim as domain
#: knowledge in both the hand-authored builders below and in
#: providers/real/posing.py's LLM system prompt — do not re-derive these,
#: they were worked out and verified by hand once already.
#: How far below the T-pose arms hang when resting at a character's sides.
ARMS_DOWN_DEGREES = 70.0

ROTATION_NOTES = """\
ARMS. The left arm rests along -X, the right along +X.
  raise:        L_shoulder z = -90 is straight up;  R_shoulder z = +90
                (past 90 the arm crosses the midline, so stay under ~110)
  swing fwd:    rotate about Y. +Y swings the LEFT arm forward and the
                RIGHT arm backward, which is what you want for a walk.
  (rotating an arm about X does nothing — it is already the X axis.)
  resting:      a character with arms stands with them down at its sides:
                L_shoulder z = +70, R_shoulder z = -70. A bone you leave out
                of a pose stays at rest, so arms you don't mention hang down.
                (Fins and wings rest spread out instead.)
  swing a hanging arm: keep its resting z and add x: -25 swings it forward,
                +25 back. e.g. L_shoulder = (-25, 0, 70).

LEGS. Both legs rest along -Y.
  swing fwd:    NEGATIVE x rotation (-30 = thigh forward)
  knee bend:    POSITIVE x rotation (knees bend backwards)
  spread out:   L_hip z = -25 opens left, R_hip z = +25 opens right

SPINE. +X leans forward, z tilts side to side.

TAIL (if it has one). A fish's tail points straight back, along -Z.
  wag:          tail y = +/-25 swings it side to side; tail_tip y bends the end
  lift:         tail x = +20 raises it

All angles are degrees, applied XYZ.
"""


def kf(t: float, **bones_degrees) -> Keyframe:
    """Author a keyframe as `bone=(x_deg, y_deg, z_deg)`."""
    return Keyframe(t=t, pose={bone: list(quat_from_euler(*angles))
                               for bone, angles in bones_degrees.items()})


def wave() -> list[Keyframe]:
    """Right arm up, hand swinging side to side."""
    return [
        kf(0.0, R_shoulder=(0, 0, 85), R_elbow=(0, 0, 30)),
        kf(0.4, R_shoulder=(0, 0, 95), R_elbow=(0, 0, -20)),
        kf(0.8, R_shoulder=(0, 0, 85), R_elbow=(0, 0, 30)),
        kf(1.2, R_shoulder=(0, 0, 95), R_elbow=(0, 0, -20)),
        kf(1.6, R_shoulder=(0, 0, 85), R_elbow=(0, 0, 30)),
    ]


def arms_up() -> list[Keyframe]:
    """Both arms overhead, waving. The canonical 'waves arms in the air'."""
    return [
        kf(0.0, L_shoulder=(0, 0, -80), R_shoulder=(0, 0, 80),
           L_elbow=(0, 0, -15), R_elbow=(0, 0, 15)),
        kf(0.5, L_shoulder=(0, 0, -65), R_shoulder=(0, 0, 95),
           L_elbow=(0, 0, -25), R_elbow=(0, 0, 25), spine=(0, 0, 6)),
        kf(1.0, L_shoulder=(0, 0, -95), R_shoulder=(0, 0, 65),
           L_elbow=(0, 0, -25), R_elbow=(0, 0, 25), spine=(0, 0, -6)),
        kf(1.5, L_shoulder=(0, 0, -80), R_shoulder=(0, 0, 80),
           L_elbow=(0, 0, -15), R_elbow=(0, 0, 15)),
    ]


def jump() -> list[Keyframe]:
    return [
        # crouch: thighs forward, knees bent, lean in
        kf(0.0, L_hip=(-35, 0, 0), R_hip=(-35, 0, 0),
           L_knee=(70, 0, 0), R_knee=(70, 0, 0), spine=(20, 0, 0)),
        # launch: straighten out, arms up
        kf(0.35, L_shoulder=(0, 0, -75), R_shoulder=(0, 0, 75),
           L_knee=(5, 0, 0), R_knee=(5, 0, 0)),
        kf(0.7, L_shoulder=(0, 0, -95), R_shoulder=(0, 0, 95)),
        # land
        kf(1.1, L_hip=(-30, 0, 0), R_hip=(-30, 0, 0),
           L_knee=(60, 0, 0), R_knee=(60, 0, 0), spine=(15, 0, 0)),
        kf(1.5),
    ]


def dance() -> list[Keyframe]:
    return [
        kf(0.0, L_shoulder=(0, 0, -100), R_shoulder=(0, 0, 30),
           spine=(0, 0, 10), L_hip=(-20, 0, 0)),
        kf(0.4, L_shoulder=(0, 0, -30), R_shoulder=(0, 0, 100),
           spine=(0, 0, -10), R_hip=(-20, 0, 0)),
        kf(0.8, L_shoulder=(0, 0, -100), R_shoulder=(0, 0, 30),
           spine=(0, 0, 10), L_hip=(-20, 0, 0)),
        kf(1.2, L_shoulder=(0, 0, -30), R_shoulder=(0, 0, 100),
           spine=(0, 0, -10), R_hip=(-20, 0, 0)),
        kf(1.6, L_shoulder=(0, 0, -100), R_shoulder=(0, 0, 30),
           spine=(0, 0, 10)),
    ]


def walk() -> list[Keyframe]:
    return [
        # left leg forward, right leg trailing with a bent knee; the arms
        # hang at the sides and swing opposite the legs
        kf(0.0, L_hip=(-30, 0, 0), R_hip=(30, 0, 0), R_knee=(25, 0, 0),
           L_shoulder=(25, 0, ARMS_DOWN_DEGREES), R_shoulder=(-25, 0, -ARMS_DOWN_DEGREES)),
        kf(0.5, L_hip=(30, 0, 0), R_hip=(-30, 0, 0), L_knee=(25, 0, 0),
           L_shoulder=(-25, 0, ARMS_DOWN_DEGREES), R_shoulder=(25, 0, -ARMS_DOWN_DEGREES)),
        kf(1.0, L_hip=(-30, 0, 0), R_hip=(30, 0, 0), R_knee=(25, 0, 0),
           L_shoulder=(25, 0, ARMS_DOWN_DEGREES), R_shoulder=(-25, 0, -ARMS_DOWN_DEGREES)),
    ]


def swim() -> list[Keyframe]:
    """A fish's swim: the tail wags side to side (+/-30, the size of a wag
    built and trained on Teach), its tip following through, while the fins
    flap up and down — up at each end of the wag, down as the tail passes
    the middle, so twice a stroke. The body curves a little into each wag.
    On a figure with arms and no tail it reads as flapping."""
    def frame(t, wag, tip, fins_up, curve):
        # Fins up: the left arm raises with negative z, the right positive.
        return kf(t, tail=(0, wag, 0), tail_tip=(0, tip, 0),
                  L_shoulder=(0, 0, -fins_up), R_shoulder=(0, 0, fins_up),
                  spine=(0, curve, 0), head=(0, -curve / 2, 0))
    return [
        frame(0.00, -30, -20, 25, 8),
        frame(0.25, 0, -15, -15, 0),
        frame(0.50, 30, 20, 25, -8),
        frame(0.75, 0, 15, -15, 0),
        frame(1.00, -30, -20, 25, 8),
    ]


def t_pose() -> list[Keyframe]:
    return [kf(0.0)]


def star_jump() -> list[Keyframe]:
    return [
        kf(0.0),
        # arms and legs out on the diagonal
        kf(0.4, L_shoulder=(0, 0, -45), R_shoulder=(0, 0, 45),
           L_hip=(0, 0, -25), R_hip=(0, 0, 25)),
        kf(0.8),
    ]


def bow() -> list[Keyframe]:
    return [
        kf(0.0),
        kf(0.6, spine=(60, 0, 0), neck=(20, 0, 0)),
        kf(1.4, spine=(60, 0, 0), neck=(20, 0, 0)),
        kf(2.0),
    ]


#: keyword-tuple -> (clip name, keyframe builder, loop). First match wins,
#: so more specific phrases are listed before more general ones.
LIBRARY: list[tuple[tuple[str, ...], str, callable, bool]] = [
    (("arms in air", "arms up", "both arms", "reach up", "hands up",
      "arms in the air"), "Arms in the air", arms_up, True),
    (("star jump", "jumping jack"), "Star jump", star_jump, False),
    (("wave", "waving", "hello", "hi ", "greet"), "Wave", wave, True),
    (("jump", "hop", "leap"), "Jump", jump, True),
    (("swim", "paddle", "flap fins", "flaps its fins"), "Swim", swim, True),
    (("dance", "dancing", "boogie", "wiggle"), "Dance", dance, True),
    (("walk", "walking", "step", "march"), "Walk", walk, True),
    (("bow", "bowing", "thank you"), "Bow", bow, False),
    (("t-pose", "t pose", "stand", "neutral", "rest", "still"), "Stand", t_pose, False),
]


#: Seg_server joint name words for "arms" that aren't arms: fins and wings
#: stick out, and a four-legged animal's front legs already stand on the
#: ground, so all stay as rigged rather than folding down.
SPREAD_LIMB_WORDS = ("fin", "wing", "front_")


def default_rest_pose(bones, joint_names=()) -> dict[str, list[float]]:
    """An avatar's resting pose to start from: arms at its sides.

    Only for real arms. A fish's fins, a bird's or bee's wings and a
    four-legged animal's front legs are its arm bones too (see
    providers/real/rigging.py), but they aren't arms at rest, so a rig whose
    joint names (`joint_names`, its seg_server names) say fin, wing or front
    keeps them as rigged. So does anything without both arms.
    Returns only the bones it changes; the rest are at the T-pose.
    """
    if not {"L_shoulder", "R_shoulder"} <= set(bones):
        return {}
    if any(word in name.lower() for name in joint_names for word in SPREAD_LIMB_WORDS):
        return {}
    return {
        # The left arm lies along -X, so lowering it is +Z; the right, -Z.
        "L_shoulder": list(quat_from_euler(0, 0, ARMS_DOWN_DEGREES)),
        "R_shoulder": list(quat_from_euler(0, 0, -ARMS_DOWN_DEGREES)),
    }


#: A move ending this far from where it started gets its way back added.
WAY_BACK_DISTANCE = 0.05


def with_way_back(keyframes: list[Keyframe]) -> list[Keyframe]:
    """The move there and back: its keyframes, then the same path in reverse.

    "Raise your arms" that stops at the top would snap back down when it
    loops; played backwards after itself, it lowers them again, so the twin
    of the motion is part of the move. A move that already ends where it
    began, or a single pose (which plays there and back by itself), comes
    back unchanged — as does one too long to double within the clip limits.
    """
    if len(keyframes) < 2:
        return list(keyframes)
    first, last = keyframes[0], keyframes[-1]
    if target_distance(last.pose, first.pose,
                       last.stretch, first.stretch) < WAY_BACK_DISTANCE:
        return list(keyframes)
    end = last.t
    back = [Keyframe(t=round(2 * end - k.t, 4), pose=dict(k.pose), stretch=k.stretch)
            for k in reversed(keyframes[:-1])]
    if (len(keyframes) + len(back) > MAX_KEYFRAMES
            or back[-1].t > MAX_CLIP_DURATION):
        return list(keyframes)
    return list(keyframes) + back


# --------------------------------------------------------------------------
# Moves for other bodies. A four-legged animal's front legs are its arm bones
# but turn like legs: about X, negative forward. It stands along Z, hips at
# the back, so turning the hips about -X lifts its front.
# --------------------------------------------------------------------------

def _stride(t, front_left, front_right, back_left, back_right, **more):
    """One moment of a four-legged gait: each leg's swing in degrees, forward
    positive. A leg on its way back to the front lifts by bending its knee,
    given as (swing, bend)."""
    pose = {}
    for (hip, knee), leg in zip((("L_shoulder", "L_elbow"), ("R_shoulder", "R_elbow"),
                                 ("L_hip", "L_knee"), ("R_hip", "R_knee")),
                                (front_left, front_right, back_left, back_right)):
        swing, bend = leg if isinstance(leg, tuple) else (leg, 0)
        pose[hip], pose[knee] = (-swing, 0, 0), (bend, 0, 0)
    return kf(t, **pose, **more)


def four_leg_walk() -> list[Keyframe]:
    # Each leg a quarter of a stride after the last: back left, front left,
    # back right, front right.
    legs = [20, 0, -20, (0, 40)]
    return [_stride(i * 0.3, legs[(i + 3) % 4], legs[(i + 1) % 4],
                    legs[i % 4], legs[(i + 2) % 4],
                    neck=(4 if i % 2 else -4, 0, 0)) for i in range(5)]


def four_leg_trot() -> list[Keyframe]:
    # Diagonal pairs together.
    a, b, up = 28, -28, (0, 60)
    return [_stride(0.0, a, b, b, a), _stride(0.2, 0, up, up, 0),
            _stride(0.4, b, a, a, b), _stride(0.6, up, 0, 0, up),
            _stride(0.8, a, b, b, a)]


def four_leg_gallop() -> list[Keyframe]:
    # Reach out, then gather all four under the body.
    return [
        _stride(0.0, 45, 35, -40, -30, hips=(-6, 0, 0)),
        _stride(0.2, -10, -20, (5, 40), (15, 40)),
        _stride(0.4, (-30, 60), (-40, 60), 40, 30, hips=(6, 0, 0)),
        _stride(0.6, (20, 50), (10, 50), 0, -10),
        _stride(0.8, 45, 35, -40, -30, hips=(-6, 0, 0)),
    ]


def rear_up() -> list[Keyframe]:
    # The whole body turns about the hips; the back legs turn back by as much,
    # so they stay standing.
    def up(t, tip, left, right):
        return _stride(t, (left, 70), (right, 70), -tip, -tip, hips=(-tip, 0, 0))
    return [kf(0.0), up(0.5, 45, 40, 20), up(0.8, 45, 15, 45),
            up(1.1, 45, 45, 15), up(1.4, 45, 20, 40), kf(2.0)]


def paw() -> list[Keyframe]:
    """One front foot lifts, reaches and scrapes the ground."""
    return [kf(0.0), kf(0.3, L_shoulder=(-40, 0, 0), L_elbow=(70, 0, 0)),
            kf(0.5, L_shoulder=(-35, 0, 0)), kf(0.8, L_shoulder=(15, 0, 0)),
            kf(1.1)]


def four_leg_bow() -> list[Keyframe]:
    down = dict(L_shoulder=(-35, 0, 0), R_shoulder=(-35, 0, 0),
                neck=(25, 0, 0), head=(15, 0, 0))
    return [kf(0.0), kf(0.6, **down), kf(1.4, **down), kf(2.0)]


def four_leg_dance() -> list[Keyframe]:
    # Side steps, front and back opposite.
    def step(t, way):
        return kf(t, L_shoulder=(0, 0, 14 * way), R_shoulder=(0, 0, 14 * way),
                  L_hip=(0, 0, -14 * way), R_hip=(0, 0, -14 * way),
                  neck=(0, 0, 12 * way), tail=(0, 25 * way, 0))
    return [step(0.0, 1), step(0.4, -1), step(0.8, 1)]


def four_leg_jump() -> list[Keyframe]:
    return [
        _stride(0.0, (15, 45), (15, 45), (15, 45), (15, 45)),
        _stride(0.3, 45, 45, -45, -45, hips=(-12, 0, 0)),
        _stride(0.6, 30, 30, -20, -20, hips=(8, 0, 0)),
        _stride(0.9, (15, 45), (15, 45), (15, 45), (15, 45)),
    ]


def flap() -> list[Keyframe]:
    def wings(t, up, tip):
        return kf(t, L_shoulder=(0, 0, -up), R_shoulder=(0, 0, up),
                  L_elbow=(0, 0, -tip), R_elbow=(0, 0, tip))
    return [wings(0.0, 45, -20), wings(0.25, -30, 20), wings(0.5, 45, -20)]


def nod() -> list[Keyframe]:
    return [kf(0.0), kf(0.3, head=(22, 0, 0)), kf(0.6, head=(-8, 0, 0)),
            kf(0.9, head=(22, 0, 0)), kf(1.3)]


def shake_head() -> list[Keyframe]:
    return [kf(0.0), kf(0.2, head=(0, 30, 0)), kf(0.5, head=(0, -30, 0)),
            kf(0.8, head=(0, 30, 0)), kf(1.0)]


def wobble() -> list[Keyframe]:
    # The top leans and the head leans back the other way.
    return [kf(0.0, spine=(0, 0, 14), head=(0, 0, -10)),
            kf(0.5, spine=(0, 0, -14), head=(0, 0, 10)),
            kf(1.0, spine=(0, 0, 14), head=(0, 0, -10))]


def spin() -> list[Keyframe]:
    return [kf(i * 0.4, hips=(0, 90 * i, 0)) for i in range(5)]


def swish() -> list[Keyframe]:
    return [kf(0.0, tail=(0, 30, 0), tail_tip=(0, 15, 0)),
            kf(0.4, tail=(0, -30, 0), tail_tip=(0, -15, 0)),
            kf(0.8, tail=(0, 30, 0), tail_tip=(0, 15, 0))]


# -- silly ones, for any body at all ------------------------------------------

def noodle() -> list[Keyframe]:
    """Every joint goes floppy: a wave that runs out along each limb."""
    chains = [("spine", "neck", "head"), ("tail", "tail_tip")] + [
        (f"{side}_{a}", f"{side}_{b}", f"{side}_{c}") for side in "LR"
        for a, b, c in (("shoulder", "elbow", "hand"), ("hip", "knee", "foot"))]
    frames = []
    for i in range(9):
        pose = {}
        for n, chain in enumerate(chains):
            for depth, bone in enumerate(chain):
                size = (10 if chain[0] == "spine" else 22) * (1 + depth * 0.7)
                turn = math.sin(2 * math.pi * (i / 8 - depth * 0.2 + n * 0.17))
                pose[bone] = (size * turn * 0.6, 0, size * turn)
        frames.append(kf(i * 0.2, **pose))
    return frames


def melt() -> list[Keyframe]:
    """Droops into a puddle, thinks about it, and pops back up."""
    droop = dict(spine=(12, 0, 8), neck=(20, 0, 10), head=(25, 0, 20))
    return [kf(0.0), replace(kf(1.2, **droop), stretch=-0.45),
            replace(kf(1.9, **droop), stretch=-0.5), replace(kf(2.1), stretch=0.4),
            replace(kf(2.3), stretch=-0.15), kf(2.6)]


def toast() -> list[Keyframe]:
    """Pops up like toast: squash, shoot up, boing."""
    return [kf(0.0), replace(kf(0.5), stretch=-0.4), replace(kf(0.65), stretch=0.5),
            replace(kf(0.85), stretch=-0.2), replace(kf(1.05), stretch=0.15), kf(1.3)]


def glitch() -> list[Keyframe]:
    """A robot with a loose wire: snaps between poses and holds each."""
    snaps = [dict(head=(0, 60, 0), L_shoulder=(0, 0, -50), R_hip=(-30, 0, 0)),
             dict(head=(0, -60, 25), R_shoulder=(0, 0, 60), spine=(0, 25, 0)),
             dict(head=(-30, 0, -30), L_elbow=(0, 0, -90), R_elbow=(0, 0, 90)),
             dict(head=(0, 60, 0), L_shoulder=(0, 0, -50), R_hip=(-30, 0, 0))]
    frames = []
    for i, snap in enumerate(snaps):
        frames += [kf(i * 0.4, **snap), kf(i * 0.4 + 0.33, **snap)]
    return frames


#: Moves any body can do.
ANY_BODY: list[tuple[tuple[str, ...], str, callable, bool]] = [
    (("noodle", "jelly", "floppy"), "Noodle", noodle, True),
    (("melt", "puddle"), "Melt", melt, True),
    (("toast", "boing"), "Pop up like toast", toast, True),
    (("glitch", "robot"), "Glitch", glitch, True),
    (("swish", "wag"), "Swish", swish, True),
    (("shake its head", "shakes its head", "shake head"), "Shake head", shake_head, False),
    (("nod",), "Nod", nod, False),
    (("wobble", "sway"), "Wobble", wobble, True),
    (("spin", "twirl", "turn around"), "Spin", spin, True),
]

#: The library for a kind of body, tried before ANY_BODY. "person" and
#: "other" have LIBRARY itself.
BY_KIND: dict[str, list[tuple[tuple[str, ...], str, callable, bool]]] = {
    "four_legged": [
        (("rear up", "rears up", "rearing", "hind legs", "back legs"), "Rear up", rear_up, False),
        (("gallop", "canter", "run"), "Gallop", four_leg_gallop, True),
        (("trot",), "Trot", four_leg_trot, True),
        (("wave", "waving", "hello", "greet", "paw"), "Paw", paw, True),
        (("jump", "hop", "leap"), "Jump", four_leg_jump, True),
        (("dance", "dancing", "boogie", "wiggle"), "Dance", four_leg_dance, True),
        (("walk", "step", "march"), "Walk", four_leg_walk, True),
        (("bow", "thank you"), "Bow", four_leg_bow, False),
        (("stand", "neutral", "still"), "Stand", t_pose, False),
    ],
    "winged": [(("flap", "fly", "flies", "flying"), "Flap", flap, True)],
}

#: What suits each body, best first: (words, the bones it needs). Each one is in
#: the library for that body, so it works with no language model.
_ARMS, _LEGS, _TAIL = ("L_shoulder", "R_shoulder"), ("L_hip", "R_hip"), ("tail",)
#: Offered to everyone, ahead of the ordinary moves.
_SILLY_IDEAS = [("turns to noodles", ()), ("melts into a puddle", ()),
                ("pops up like toast", ()), ("glitches like a robot", ())]
_ANY_IDEAS = [("swishes its tail", _TAIL), ("nods", ()), ("shakes its head", ()),
              ("wobbles", ()), ("spins around", ())]
IDEAS: dict[str, list[tuple[str, tuple[str, ...]]]] = {
    "four_legged": [("rears up", _LEGS), ("swishes its tail", _TAIL),
                    ("gallops", _LEGS), ("trots", _LEGS), ("walks along", _LEGS),
                    ("paws the ground", _ARMS),
                    ("dances", _LEGS), *_ANY_IDEAS[1:]],
    "winged": [("flaps its wings", _ARMS), ("jumps up high", _LEGS),
               ("walks along", _LEGS), *_ANY_IDEAS],
    "fish": [("swims", ()), *_ANY_IDEAS],
    "person": [("waves arms in the air", _ARMS), ("waves hello", _ARMS),
               ("jumps up high", _LEGS), ("does a star jump", _LEGS),
               ("walks along", _LEGS), ("does a silly dance", _ARMS),
               ("takes a bow", ())],
    "other": [("waves hello", _ARMS), ("walks along", _LEGS), ("jumps up high", _LEGS),
              *_ANY_IDEAS, ("takes a bow", ())],
}
MAX_IDEAS = 5


def ideas(body) -> list[str]:
    """Things to ask this body to do."""
    has = set(body.bones)
    fitting = [words for words, needs in IDEAS[body.kind] if set(needs) <= has]
    return [words for words, _ in _SILLY_IDEAS] + fitting[:MAX_IDEAS]


def match(prompt_lower: str, body=None) -> tuple[str, list[Keyframe], bool] | None:
    """First-match-wins keyword lookup. Returns (name, keyframes, loop) or None.

    With a body, only moves made for that kind of body, and that turn at least
    one bone it has: a walk is no use to something with no legs.
    """
    if body is None:
        libraries = [LIBRARY, ANY_BODY]
    elif body.kind == "four_legged":
        libraries = [BY_KIND["four_legged"], ANY_BODY]
    else:
        libraries = [BY_KIND.get(body.kind, []), LIBRARY, ANY_BODY]
    for library in libraries:
        for keywords, name, builder, loop in library:
            if not any(word in prompt_lower for word in keywords):
                continue
            keyframes = builder()
            if body is not None and name != "Stand":
                if name in ("Walk", "Jump", "Star jump"):
                    needed = set(_LEGS)
                else:
                    needed = {b for k in keyframes for b in k.pose}
                # None at all is a pure squash or stretch: anything can.
                if needed and not needed & set(body.bones):
                    continue
            return name, body.aim_tail(keyframes) if body else keyframes, loop
    return None


def fallback(prompt: str) -> list[Keyframe]:
    """Deterministic nonsense pose derived from the prompt.

    Same words always give the same pose, which matters: a child typing the same
    thing twice and getting a different avatar would undermine the whole lesson
    about inputs mapping to outputs.
    """
    digest = hashlib.sha256(prompt.encode("utf-8")).digest()
    keyframes = []
    for k in range(3):
        bones = {}
        for i, bone in enumerate(ARTICULATED_BONES):
            byte = digest[(i + k * 7) % len(digest)]
            # -70..70 degrees, mostly around the Z axis so it reads as a pose
            angle = (byte / 255.0) * 140.0 - 70.0
            bones[bone] = (angle * 0.3, 0.0, angle)
        keyframes.append(kf(k * 0.6, **bones))
    return keyframes
