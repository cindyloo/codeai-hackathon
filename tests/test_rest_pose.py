"""Resting pose: an avatar stands with its arms at its sides, not in a T.

The rig still binds in a T-pose (skinning needs the arms apart), and every
pose is still a rotation from it. What changes is the neutral: how an avatar
stands when nothing moves it, what the bones a move leaves out do, where
training starts and what `match` is measured from. Fish fins and wings stay
spread, and the Teach step can set any resting pose.
"""

from __future__ import annotations

import io
import threading
import time
from pathlib import Path

import pytest

import app as app_module
import export
import gltf
from pose_library import ARMS_DOWN_DEGREES, default_rest_pose
from providers.mock.training import MockTrainer
from rewards import (
    euler_from_quat,
    full_pose,
    key_frames,
    match_to,
    pose_distance,
    quat_from_euler,
)
from schemas import BONES, REST_POSE, TAIL_BONES, Clip, Keyframe, Rig, TrainConfig

FIXTURE = Path(__file__).parent / "fixtures" / "mixamo-style.glb"
PERSON = [b for b in BONES if b not in TAIL_BONES]
ARMS_DOWN = default_rest_pose(PERSON)


@pytest.fixture
def client():
    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as test_client:
        yield test_client


# -- the default ---------------------------------------------------------------

def test_arms_rest_at_the_sides():
    left = euler_from_quat(ARMS_DOWN["L_shoulder"])
    right = euler_from_quat(ARMS_DOWN["R_shoulder"])
    # The left arm lies along -X, so down is +Z for it and -Z for the right.
    assert left[2] == pytest.approx(ARMS_DOWN_DEGREES)
    assert right[2] == pytest.approx(-ARMS_DOWN_DEGREES)
    assert set(ARMS_DOWN) == {"L_shoulder", "R_shoulder"}


@pytest.mark.parametrize("names", [
    ["joint_fin_base_left", "joint_fin_tip_left"],
    ["joint_wing_base_left", "joint_wing_tip_right"],
    ["L_shoulder", "joint_Wing_mid_left"],
    ["joint_front_hip_left", "joint_rear_hip_left"],
])
def test_fins_wings_and_front_legs_stay_as_rigged(names):
    assert default_rest_pose(PERSON, names) == {}


def test_a_four_legged_animal_says_its_arms_are_front_legs(client):
    document, binary = gltf.read_glb(FIXTURE.read_bytes())
    person = client.post("/api/avatars/glb", data={
        "glb": (io.BytesIO(FIXTURE.read_bytes()), "person.glb")}).get_json()
    assert person["four_legged"] is False

    # The same skeleton under seg_server's names for a horse's joints.
    names = {"hips": "joint_pelvis", "spine": "joint_spine",
             "neck": "joint_neck", "head": "joint_head"}
    for side, word in (("L", "left"), ("R", "right")):
        for bones, end in ((("shoulder", "elbow", "hand"), "front"),
                           (("hip", "knee", "foot"), "rear")):
            for bone, joint in zip(bones, ("hip", "knee", "foot")):
                names[f"{side}_{bone}"] = f"joint_{end}_{joint}_{word}"
    for bone, index in gltf.resolve_bones(document).items():
        document["nodes"][index]["name"] = names[bone]
    horse = client.post("/api/avatars/glb", data={
        "glb": (io.BytesIO(gltf.write_glb(document, binary)), "horse.glb")}).get_json()
    assert horse["four_legged"] is True
    assert {"L_shoulder", "R_hand", "L_hip"} <= set(horse["bones"])


def test_no_arms_no_resting_arms():
    legs_only = [b for b in PERSON if "shoulder" not in b and "elbow" not in b
                 and "hand" not in b]
    assert default_rest_pose(legs_only) == {}


def test_a_new_avatar_stands_with_its_arms_down(client):
    avatar = client.post("/api/avatars/glb", data={
        "glb": (io.BytesIO(FIXTURE.read_bytes()), "avatar.glb")}).get_json()
    rest = avatar["rig"]["rest_pose"]
    assert set(rest) == set(BONES)
    assert rest["L_shoulder"] == pytest.approx(ARMS_DOWN["L_shoulder"])
    assert rest["L_hip"] == list(REST_POSE["L_hip"])


def test_the_stick_figure_rests_its_arms_too():
    avatar = app_module._add_avatar(Rig(format="procedural", skeleton=list(BONES)))
    assert avatar.rest_pose == ARMS_DOWN


# -- setting it on Teach -------------------------------------------------------

def test_a_resting_pose_can_be_set_and_put_back(client):
    avatar = client.post("/api/avatars/glb", data={
        "glb": (io.BytesIO(FIXTURE.read_bytes()), "avatar.glb")}).get_json()
    hands_on_hips = {**REST_POSE,
                     "L_shoulder": list(quat_from_euler(0, 0, 45)),
                     "L_elbow": list(quat_from_euler(0, 0, -90))}
    url = f"/api/avatars/{avatar['id']}/rest_pose"

    custom = client.put(url, json={"pose": hands_on_hips}).get_json()
    assert custom["rig"]["rest_pose"]["L_elbow"] == pytest.approx(hands_on_hips["L_elbow"])
    # Only what differs from the T-pose is kept, like the default.
    assert set(app_module.store.get_avatar(avatar["id"]).rest_pose) == {"L_shoulder", "L_elbow"}

    back = client.put(url, json={"default": True}).get_json()
    assert back["rig"]["rest_pose"]["L_shoulder"] == pytest.approx(ARMS_DOWN["L_shoulder"])
    assert back["rig"]["rest_pose"]["L_elbow"] == list(REST_POSE["L_elbow"])


def test_a_bad_resting_pose_is_refused(client):
    avatar = client.post("/api/avatars/glb", data={
        "glb": (io.BytesIO(FIXTURE.read_bytes()), "avatar.glb")}).get_json()
    response = client.put(f"/api/avatars/{avatar['id']}/rest_pose",
                          json={"pose": {"L_shoulder": [1, 2]}})
    assert response.status_code == 400


# -- moves and training --------------------------------------------------------

def _legs_only_kick():
    kick = {"L_hip": list(quat_from_euler(-60, 0, 0))}
    return Clip(name="Kick", keyframes=[Keyframe(t=0, pose={}), Keyframe(t=0.5, pose=kick),
                                        Keyframe(t=1, pose={})])


def test_a_move_that_leaves_the_arms_out_keeps_them_at_rest():
    [(_t, pose, _s)] = key_frames(_legs_only_kick(), ARMS_DOWN)
    assert pose["L_shoulder"] == ARMS_DOWN["L_shoulder"]


def test_match_is_zero_at_rest_and_one_on_the_target():
    rest = full_pose({}, ARMS_DOWN)
    [(_t, goal, _s)] = key_frames(_legs_only_kick(), ARMS_DOWN)
    assert match_to(rest, 0.0, goal, 0.0, ARMS_DOWN) == 0.0
    assert match_to(goal, 0.0, goal, 0.0, ARMS_DOWN) == pytest.approx(1.0)


def test_training_starts_from_rest_and_never_drops_the_arms_to_a_t():
    episodes = list(MockTrainer().train(
        None, _legs_only_kick(), TrainConfig(seed=3, rest_pose=full_pose({}, ARMS_DOWN)),
        threading.Event()))
    first, last = episodes[0], episodes[-1]
    assert pose_distance(first.pose, full_pose({}, ARMS_DOWN)) < 0.2
    assert last.match > 0.6
    # The arms were never part of the move, so they finish near rest.
    assert pose_distance({"L_shoulder": last.pose["L_shoulder"]},
                         {"L_shoulder": ARMS_DOWN["L_shoulder"]}) < 0.2


def test_the_server_trains_from_the_avatars_resting_pose(client):
    avatar = client.post("/api/avatars/glb", data={
        "glb": (io.BytesIO(FIXTURE.read_bytes()), "avatar.glb")}).get_json()
    clip = client.post("/api/clips", json={
        "name": "Kick", "fps": 24, "loop": True,
        "keyframes": [k.to_json() for k in _legs_only_kick().keyframes]}).get_json()
    run = client.post("/api/training/runs", json={
        "avatar_id": avatar["id"], "target_clip_id": clip["id"],
        "config": {"episodes": 30, "seed": 3}, "speed": 50}).get_json()
    for _ in range(300):
        if client.get(f"/api/training/runs/{run['id']}").get_json()["status"] != "running":
            break
        time.sleep(0.02)
    stored = app_module.store.get_run(run["id"])
    assert stored.cfg.rest_pose["L_shoulder"] == pytest.approx(ARMS_DOWN["L_shoulder"])
    # The learned move eases out of rest, not out of a T.
    start = export.learned_keyframes(stored)[0][1]
    assert start["L_shoulder"] == pytest.approx(ARMS_DOWN["L_shoulder"])


def test_baked_moves_fill_left_out_bones_with_the_resting_pose():
    frames = export.clip_keyframes(_legs_only_kick(), ARMS_DOWN)
    assert all(pose["L_shoulder"] == ARMS_DOWN["L_shoulder"] for _t, pose, _s in frames)
    single = Clip(name="Up", keyframes=[Keyframe(t=0, pose={"head": list(quat_from_euler(20, 0, 0))})])
    start = export.clip_keyframes(single, ARMS_DOWN)[0][1]
    assert start["L_shoulder"] == ARMS_DOWN["L_shoulder"]
