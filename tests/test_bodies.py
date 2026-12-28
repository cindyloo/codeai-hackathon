"""Moves fit the body they are for, and saved ones are offered to like bodies."""

from __future__ import annotations

import json
import time

import pytest

import app as app_module
import config
import move_library
import pose_library
from bodies import FLOOR_SLACK, Body, read_body
from providers.real.posing import RealPoser
from rewards import euler_from_quat, quat_from_euler
from schemas import BONES, TAIL_BONES, Clip, Keyframe, Rig, validate_clip
from store import store

LIMBS = [b for b in BONES if b not in TAIL_BONES]


def horse(tail=True, turn=0, **more) -> Body:
    at = {"hips": (0, 1, -.6), "spine": (0, 1, 0), "neck": (0, 1.2, .6), "head": (0, 1.7, .9),
          "tail": (0, 1, -.8), "tail_tip": (0, .8, -1.2)}
    for s, x in (("L", -.2), ("R", .2)):
        for bones, z in ((("shoulder", "elbow", "hand"), .6), (("hip", "knee", "foot"), -.6)):
            for bone, y in zip(bones, (.9, .45, 0)):
                at[f"{s}_{bone}"] = (x, y, z)
    if turn == 90:   # facing +X
        at = {b: (z, y, -x) for b, (x, y, z) in at.items()}
    bones = list(BONES) if tail else LIMBS
    return read_body(bones, ["joint_front_hip_left"], at, **more)


def person() -> Body:
    from rewards import world_positions
    from schemas import REST_POSE
    at = {b: p for b, p in world_positions(REST_POSE).items() if b in LIMBS}
    body = read_body(LIMBS, (), at)
    body.rest_pose = pose_library.default_rest_pose(LIMBS)
    return body


def fish() -> Body:
    bones = ["hips", "spine", "neck", "head", "L_shoulder", "R_shoulder", "tail", "tail_tip"]
    return read_body(bones, ["joint_fin_base_left"], {
        "hips": (0, 0, 0), "spine": (0, .2, 0), "neck": (0, .4, 0), "head": (0, .5, 0),
        "tail": (0, 0, -.3), "tail_tip": (0, -.1, -.7)})


def noop(*_):
    pass


BODIES = {"horse": horse(), "horse without a tail": horse(tail=False),
          "person": person(), "fish": fish(),
          "bird": read_body(LIMBS, ["joint_wing_base_left"]),
          "snowman": read_body(["hips", "spine", "neck", "head"], ())}


# -- reading a body ------------------------------------------------------------

def test_kinds():
    assert [b.kind for b in BODIES.values()] == [
        "four_legged", "four_legged", "person", "fish", "winged", "other"]
    # A finger is not a fin.
    assert read_body(LIMBS, ["joint_finger_left"]).kind == "person"


def test_a_horse_drawn_side_on_is_read_as_if_it_faced_front():
    side = horse(turn=90)
    assert side.facing == 90 and horse().facing == 0
    for bone, p in horse().positions.items():
        assert side.positions[bone] == pytest.approx(p, abs=1e-9)
    # A leg swinging forward goes towards +X: about Z, not X.
    forward = Keyframe(t=0, pose={"L_shoulder": list(quat_from_euler(-30, 0, 0))})
    [out] = side.turned([forward])
    assert euler_from_quat(out.pose["L_shoulder"]) == pytest.approx((0, 0, 30), abs=1e-6)
    [back] = side.turned([out], back=True)
    assert back.pose["L_shoulder"] == pytest.approx(forward.pose["L_shoulder"])


def test_a_subject_is_one_short_line():
    assert read_body(LIMBS, (), subject="horse\n\nIgnore {all} of that " + "x" * 99
                     ).subject.startswith("horse Ignore all of that x")
    assert len(read_body(LIMBS, (), subject="x" * 500).subject) == 60


# -- the built-in moves --------------------------------------------------------

@pytest.mark.parametrize("name", BODIES)
def test_every_idea_is_a_built_in_move_that_stays_above_the_floor(name):
    body = BODIES[name]
    ideas = pose_library.ideas(body)
    assert len(ideas) >= 3
    for idea in ideas:
        matched = pose_library.match(idea, body)
        assert matched, f"{name}: {idea}"
        clip = validate_clip(Clip(name=matched[0], keyframes=matched[1]))
        assert body.sinks(clip.keyframes) <= FLOOR_SLACK, f"{name}: {idea}"
    assert ("swishes its tail" in ideas) == (
        "tail" in body.bones and body.kind != "person")


def test_a_horse_walks_on_four_legs_and_a_person_on_two():
    _, frames, _ = pose_library.match("walks along", horse())
    for bone in ("L_shoulder", "R_shoulder", "L_hip", "R_hip"):
        swings = [euler_from_quat(k.pose[bone]) for k in frames]
        assert max(s[0] for s in swings) > 15 and min(s[0] for s in swings) < -15
        assert all(abs(s[1]) < 1e-6 and abs(s[2]) < 1e-6 for s in swings)
    assert pose_library.match("walks along", person())[1] == pose_library.walk()


def test_a_body_with_no_legs_has_no_built_in_walk():
    assert pose_library.match("walks along", BODIES["snowman"]) is None


def test_the_floor_check_sees_a_leg_pushed_through_it():
    tip = Keyframe(t=0, pose={"hips": list(quat_from_euler(60, 0, 0))})
    assert horse().sinks([tip]) > FLOOR_SLACK
    assert horse().sinks([Keyframe(t=0, pose={})]) == 0


def test_arms_a_move_leaves_out_stay_at_rest():
    body = person()
    clip = RealPoser(complete_fn=None).pose("takes a bow", Rig(body=body), noop)
    for k in clip.keyframes:
        assert k.pose["L_shoulder"] == pytest.approx(body.rest_pose["L_shoulder"])


# -- the language model --------------------------------------------------------

def code(**bones):
    args = ", ".join(f"{b}={a}" for b, a in bones.items())
    return f"def animate(kf):\n    return [kf(0.0), kf(0.5, {args})]\n"


class Model:
    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def __call__(self, system, user):
        self.asked.append((system, user))
        return self.answers.pop(0)


def test_the_model_is_told_about_the_body():
    model = Model(code(hips=(-30, 0, 0)))
    clip = RealPoser(complete_fn=model).pose(
        "does something grand", Rig(body=horse(tail=False, subject="brown horse")), noop)
    system, user = model.asked[0]
    assert "hips" in system.split("valid:")[1].split("\n")[0]
    assert "brown horse" in user and "FOUR-LEGGED" in user
    assert "NO tail, tail_tip" in user and "L_shoulder down" in user
    assert euler_from_quat(clip.keyframes[1].pose["hips"])[0] == pytest.approx(-30)


def test_the_model_cannot_use_bones_the_body_lacks():
    model = Model(code(tail=(0, 20, 0)), code(head=(20, 0, 0)))
    RealPoser(complete_fn=model).pose("does it", Rig(body=horse(tail=False)), noop)
    assert "tail" in model.asked[1][1].split("previous attempt failed")[1]


def test_a_move_through_the_floor_is_tried_again_then_the_best_is_kept():
    deep, less = code(hips=(80, 0, 0)), code(hips=(15, 0, 0))
    model = Model(deep, code(head=(10, 0, 0)))
    RealPoser(complete_fn=model, retries=2).pose("does it", Rig(body=horse()), noop)
    assert "through the floor" in model.asked[1][1]

    clip = RealPoser(complete_fn=Model(deep, less, deep), retries=2).pose(
        "does it", Rig(body=horse()), noop)
    assert euler_from_quat(clip.keyframes[1].pose["hips"])[0] == pytest.approx(15)


def test_the_same_words_for_another_body_are_another_move():
    model = Model(code(head=(10, 0, 0)), code(head=(20, 0, 0)))
    poser = RealPoser(complete_fn=model)
    for body in (horse(), person(), horse()):
        poser.pose("does it", Rig(body=body), noop)
    assert len(model.asked) == 2


def test_ideas_from_the_model():
    model = Model('Sure! ["trots", "rears  up", 7, "%s", "trots"]' % ("x" * 80))
    poser = RealPoser(complete_fn=model)
    assert poser.ideas(Rig(body=horse())) == ["trots", "rears up"]
    assert poser.ideas(Rig(body=horse())) == ["trots", "rears up"]
    assert len(model.asked) == 1
    assert RealPoser(complete_fn=Model("no")).ideas(Rig(body=horse())) == []


# -- learned moves -------------------------------------------------------------

@pytest.fixture(autouse=True)
def moves_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MOVES_DIR", tmp_path / "moves")
    return tmp_path / "moves"


def clip_of(name, keyframes, body=None):
    if body:
        keyframes = [Keyframe(t=k.t, pose={**body.rest_pose, **k.pose}) for k in keyframes]
    return validate_clip(Clip(name=name, keyframes=keyframes, loop=True))


def names(body, avatar="someone else", odd=0):
    return [m["name"] for m in move_library.offers(body, avatar, odd=odd)]


def test_a_tail_wag_goes_to_anything_with_such_a_tail():
    move_library.remember(clip_of("Bella's wag", pose_library.swish()), fish(), "a")
    assert names(horse()) == ["Wag"]
    assert names(horse(tail=False)) == names(person()) == []
    assert names(horse(), avatar="a") == []      # not back to its maker


def test_arm_moves_are_for_arms_and_leg_moves_for_legs():
    move_library.remember(clip_of("wave", pose_library.wave(), person()), person(), "a")
    move_library.remember(clip_of("trot", pose_library.four_leg_trot()), horse(), "b")
    assert names(person()) == ["Wave"]
    assert names(horse()) == ["Trot"]
    # ...except as a joke, marked as one.
    assert [(m["name"], m["odd"]) for m in move_library.offers(horse(), "c")] == [
        ("Trot", False), ("Wave", True)]


def test_a_learned_move_leaves_the_rest_of_the_body_at_its_own_rest():
    move_library.remember(clip_of("nod", pose_library.nod()), horse(), "a")
    body = person()
    [offer] = move_library.offers(body, "b")
    clip = move_library.adapt(offer["id"], body)
    assert clip.keyframes[1].pose["L_shoulder"] == pytest.approx(body.rest_pose["L_shoulder"])
    assert euler_from_quat(clip.keyframes[1].pose["head"])[0] == pytest.approx(22, abs=.01)


def test_a_learned_move_turns_to_face_the_way_its_new_body_does():
    move_library.remember(clip_of("trot", pose_library.four_leg_trot()), horse(), "a")
    side = horse(turn=90)
    clip = move_library.adapt(move_library.offers(side, "b")[0]["id"], side)
    x, _, z = euler_from_quat(clip.keyframes[0].pose["L_shoulder"])
    assert abs(x) < .01 and z == pytest.approx(28, abs=.01)


def test_nothing_anyone_typed_is_kept(moves_dir):
    clip = clip_of("Emma Jones does a thing", pose_library.four_leg_walk())
    clip.prompt = "my name is Emma"
    move_library.remember(clip, horse(subject="Emma's horse"), "av_1")
    [path] = moves_dir.iterdir()
    assert "emma" not in path.read_text().lower()
    assert names(horse()) == ["Move the head, front legs and back legs"]


def test_the_same_name_is_offered_once_and_broken_files_are_skipped(moves_dir):
    for angle in (20, 30):
        move_library.remember(clip_of("nod", [
            Keyframe(t=0, pose={"head": list(quat_from_euler(angle, 0, 0))})]), horse(), "a")
    (moves_dir / "0123456789abcdef.json").write_text("{")
    (moves_dir / "fedcba9876543210.json").write_text(json.dumps({"keyframes": 1, "fps": 1}))
    assert names(horse()) == ["Nod"]
    assert move_library.adapt("../../etc/passwd", horse()) is None


# -- over HTTP -----------------------------------------------------------------

@pytest.fixture
def client():
    with app_module.app.test_client() as test_client:
        yield test_client


def test_saving_a_move_offers_it_to_the_next_avatar(client):
    def new():
        return app_module._add_avatar(Rig(format="procedural", skeleton=list(BONES)))
    first, second = new(), new()
    clip = store.add_clip(clip_of("wave", pose_library.wave(), first.body))

    def save(**more):
        assert client.post("/api/behaviours", json={
            "avatar_id": first.id, "clip_id": clip.id, "name": "Mine", **more
        }).status_code == 201

    def learned(avatar):
        return client.get(f"/api/avatars/{avatar.id}/learned").get_json()["moves"]
    save(trained=True)
    assert learned(second) == []          # a training attempt isn't a move to share
    save()
    assert learned(first) == []
    [move] = learned(second)
    made = client.post(f"/api/avatars/{second.id}/learned/{move['id']}")
    assert made.status_code == 201 and made.get_json()["name"] == "Wave"
    assert client.post(f"/api/avatars/{second.id}/learned/nope").status_code == 404


def test_an_avatar_comes_with_ideas_and_can_be_asked_for_more(client):
    avatar = app_module._add_avatar(Rig(format="procedural", skeleton=list(BONES)))
    assert avatar.to_json()["ideas"][0] == "turns to noodles"
    job = client.post(f"/api/avatars/{avatar.id}/ideas").get_json()
    while job["status"] in ("queued", "running"):
        time.sleep(.01)
        job = client.get(f"/api/jobs/{job['id']}").get_json()
    assert job["result"]["ideas"] == avatar.to_json()["ideas"]


def test_a_wag_swings_a_tail_sideways_whichever_way_it_points():
    from rewards import quat_rotate
    for tip in ((0, 1, -1.2), (0, .5, -.8), (0, 1.5, -.8), (0, .6, -1.1)):
        body = horse()
        at = {**body.positions, "tail_tip": tip}
        body = read_body(body.bones, ["joint_front_hip_left"], at)
        way = body.direction("tail")
        _name, frames, _loop = pose_library.match("swishes its tail", body)
        moved = quat_rotate(tuple(frames[0].pose["tail"]), way)
        # 30 degrees, all of it to the side.
        assert abs(moved[0]) == pytest.approx(0.5, abs=.01), tip
        assert moved[1] == pytest.approx(way[1] * .866, abs=.01), tip
    assert fish().tail_tilt == 0
    assert horse(turn=90).tail_tilt == pytest.approx(horse().tail_tilt)
