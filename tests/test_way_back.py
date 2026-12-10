"""The twin of a motion: a move that ends somewhere new also comes back.

"Raise your arms" that stops with them up would snap down when it loops, so
a generated move gets the same path played in reverse after it: raise, then
lower. Moves that already come back are left alone.
"""

from __future__ import annotations

import pytest

import app as app_module
from pose_library import with_way_back
from rewards import quat_from_euler
from schemas import MAX_KEYFRAMES, Keyframe

UP = list(quat_from_euler(0, 0, -150))
HALF = list(quat_from_euler(0, 0, -75))


def _raise():
    return [Keyframe(t=0, pose={}), Keyframe(t=0.5, pose={"L_shoulder": HALF}),
            Keyframe(t=1, pose={"L_shoulder": UP}, stretch=0.2)]


def test_a_move_that_ends_up_somewhere_new_comes_back():
    there_and_back = with_way_back(_raise())
    assert [k.t for k in there_and_back] == [0, 0.5, 1, 1.5, 2]
    poses = [k.pose.get("L_shoulder") for k in there_and_back]
    assert poses == [None, HALF, UP, HALF, None]
    assert [k.stretch for k in there_and_back] == [0, 0, 0.2, 0, 0]


def test_a_move_that_already_comes_back_is_left_alone():
    wave = _raise() + [Keyframe(t=2, pose={})]
    assert with_way_back(wave) == wave


def test_a_single_pose_is_left_alone():
    # It already plays T-pose -> pose -> T-pose by itself.
    one = [Keyframe(t=0, pose={"L_shoulder": UP})]
    assert with_way_back(one) == one


def test_a_move_too_long_to_double_is_left_alone():
    long = [Keyframe(t=i * 0.01, pose={"L_shoulder": HALF if i < 150 else UP})
            for i in range(150)] + [Keyframe(t=2, pose={"L_shoulder": UP})]
    assert len(long) * 2 > MAX_KEYFRAMES
    assert with_way_back(long) == long


@pytest.fixture
def client():
    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as test_client:
        yield test_client


def test_a_generated_move_is_saved_there_and_back(client, monkeypatch):
    import time
    from schemas import BONES, Clip, Rig

    class OneWayPoser:
        def pose(self, prompt, rig, progress):
            return Clip(name="Raise arms", keyframes=_raise())

    monkeypatch.setattr(app_module.providers, "get_poser", lambda: OneWayPoser())
    avatar = app_module._add_avatar(Rig(format="procedural", skeleton=list(BONES)))
    job = client.post(f"/api/avatars/{avatar.id}/poses",
                      json={"prompt": "raise your arms"}).get_json()
    for _ in range(200):
        job = client.get(f"/api/jobs/{job['id']}").get_json()
        if job["status"] in ("done", "error"):
            break
        time.sleep(0.02)
    clip = job["result"]
    assert clip["loop"] is True
    assert [k["t"] for k in clip["keyframes"]] == [0, 0.5, 1, 1.5, 2]
