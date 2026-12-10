"""Moves with several key poses: each one is trained, not just the furthest.

A squash then a stretch used to train only one of the two, so the learned move
lost the other. Now training splits its tries between every key pose of the
move (rewards.key_frames) and the learned move plays them all. Mock trainer
throughout; see conftest.py.
"""

from __future__ import annotations

import io
import math
import threading
import time
from pathlib import Path

import pytest

import app as app_module
import export
import gltf
from pose_library import LIBRARY
from providers.mock.training import MockTrainer
from rewards import key_frames, quat_from_euler
from schemas import Clip, Keyframe, TrainConfig

FIXTURE = Path(__file__).parent / "fixtures" / "mixamo-style.glb"


def _squish_then_stretch():
    """As the combiner makes it: sampled at 12 fps, through rest between."""
    frames = []
    for i in range(25):
        t = i / 12
        s = (-0.35 * math.sin(math.pi * t) if t <= 1
             else 0.35 * math.sin(math.pi * (t - 1)))
        frames.append(Keyframe(t=round(t, 3), pose={}, stretch=round(s, 3)))
    return Clip(name="Squish then stretch", keyframes=frames)


def _library(name):
    [fn] = [fn for _w, n, fn, *_ in LIBRARY if n == name]
    return Clip(name=name, keyframes=fn())


def _train(clip, **cfg):
    return list(MockTrainer().train(None, clip, TrainConfig(seed=3, **cfg),
                                    threading.Event()))


# -- finding the key poses -----------------------------------------------------

def test_a_squish_then_a_stretch_has_both_as_key_poses():
    keys = key_frames(_squish_then_stretch())
    assert [(t, s) for t, _p, s in keys] == [(0.5, -0.35), (1.5, 0.35)]


def test_a_walk_has_a_stride_on_each_leg():
    keys = key_frames(_library("Walk"))
    assert [t for t, _p, _s in keys] == [0.0, 0.5]


def test_a_move_that_loops_back_does_not_count_its_first_pose_twice():
    # Swim ends where it started, to loop.
    assert [t for t, _p, _s in key_frames(_library("Swim"))] == [0.0, 0.5]


@pytest.mark.parametrize("name", ["Arms in the air", "Star jump", "Bow", "Stand"])
def test_a_one_pose_move_has_one_key_pose(name):
    assert len(key_frames(_library(name))) == 1


def test_frames_on_the_way_between_are_not_key_poses():
    up = list(quat_from_euler(0, 0, -90))
    halfway = list(quat_from_euler(0, 0, -45))
    clip = Clip(name="Raise", keyframes=[
        Keyframe(t=0, pose={}), Keyframe(t=0.5, pose={"L_shoulder": halfway}),
        Keyframe(t=1, pose={"L_shoulder": up})])
    assert [t for t, _p, _s in key_frames(clip)] == [1]


# -- training each one ---------------------------------------------------------

def test_every_key_pose_gets_trained():
    episodes = _train(_squish_then_stretch())
    assert [e.episode for e in episodes] == list(range(1, 301))
    assert {e.keys for e in episodes} == {2}
    assert [e.key for e in episodes] == [0] * 150 + [1] * 150
    squish, stretch = episodes[149], episodes[-1]
    assert squish.stretch == pytest.approx(-0.35, abs=0.05)
    assert stretch.stretch == pytest.approx(0.35, abs=0.05)
    assert [e.done for e in episodes].count(True) == 1 and episodes[-1].done


def test_match_averages_the_key_poses_and_keeps_climbing():
    episodes = _train(_squish_then_stretch())
    # Half way, the squish is learned and the stretch not started.
    assert episodes[149].match == pytest.approx(episodes[149].key_match / 2)
    assert episodes[-1].match > 0.9
    best = [e.best_reward for e in episodes]
    assert best == sorted(best)


def test_a_one_pose_move_trains_as_before():
    episodes = _train(_library("Arms in the air"))
    assert {(e.key, e.keys) for e in episodes} == {(0, 1)}
    assert all(e.match == e.key_match for e in episodes)


def test_stopping_part_way_stops_the_whole_run():
    stop = threading.Event()
    seen = []
    for ep in MockTrainer().train(None, _squish_then_stretch(),
                                  TrainConfig(seed=3), stop):
        seen.append(ep)
        if ep.episode == 40:
            stop.set()
    assert seen[-1].done and seen[-1].note == "Stopped"
    assert {e.key for e in seen} == {0}


def test_keep_training_starts_each_key_pose_where_it_ended():
    first = _train(_squish_then_stretch(), episodes=20)
    starts = [{"pose": first[9].pose, "stretch": first[9].stretch},
              {"pose": first[-1].pose, "stretch": first[-1].stretch}]
    again = _train(_squish_then_stretch(), episodes=2, start_keys=starts)
    assert again[0].stretch == pytest.approx(first[9].stretch, abs=0.1)
    assert again[1].stretch == pytest.approx(first[-1].stretch, abs=0.1)


# -- through the app -----------------------------------------------------------

@pytest.fixture
def client():
    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as test_client:
        yield test_client


def _trained_run(client, **extra):
    avatar = client.post("/api/avatars/glb", data={
        "glb": (io.BytesIO(FIXTURE.read_bytes()), "avatar.glb")}).get_json()
    clip = client.post("/api/clips", json={
        "name": "Bounce", "fps": 12, "loop": True,
        "keyframes": [k.to_json() for k in _squish_then_stretch().keyframes],
    }).get_json()
    run = client.post("/api/training/runs", json={
        "avatar_id": avatar["id"], "target_clip_id": clip["id"],
        "config": {"episodes": 200, "seed": 3}, "speed": 50, **extra}).get_json()
    for _ in range(500):
        if client.get(f"/api/training/runs/{run['id']}").get_json()["status"] != "running":
            break
        time.sleep(0.02)
    return avatar, clip, run


def test_a_run_says_what_its_key_poses_are(client):
    _avatar, _clip, run = _trained_run(client)
    assert [(k["t"], k["stretch"]) for k in run["key_poses"]] == [(0.0, -0.35), (1.0, 0.35)]
    assert run["loop_seconds"] == 2.0


def test_the_exported_glb_plays_every_learned_pose(client):
    _avatar, _clip, run = _trained_run(client)
    response = client.get(f"/api/training/runs/{run['id']}/export.glb")
    assert response.status_code == 200, response.get_json()
    document, binary = gltf.read_glb(response.data)

    pivot = gltf.find_stretch_pivot(document)
    [learned] = [a for a in document["animations"] if a["name"] == "Bounce (learned)"]
    [channel] = [c for c in learned["channels"] if c["target"]["node"] == pivot]
    sampler = learned["samplers"][channel["sampler"]]
    times = gltf._read_accessor(document, binary, sampler["input"])
    heights = [v[1] for v in gltf._read_accessor(document, binary, sampler["output"])]
    assert [round(t[0] if isinstance(t, tuple) else t, 3) for t in times] == [0.0, 1.0, 2.0]
    # Squashed, stretched, squashed again to close the loop.
    assert heights[0] == pytest.approx(0.65, abs=0.06)
    assert heights[1] == pytest.approx(1.35, abs=0.06)
    assert heights[2] == pytest.approx(heights[0])


def test_keep_training_carries_on_from_every_key_pose(client):
    from store import store
    _avatar, _clip, first = _trained_run(client)
    response = client.post("/api/training/runs", json={
        "avatar_id": first["avatar_id"], "target_clip_id": first["target_clip_id"],
        "config": {"episodes": 20, "seed": 4}, "continue_from": first["id"]})
    assert response.status_code == 201, response.get_json()
    cfg = store.get_run(response.get_json()["id"]).cfg
    reached = export.final_keys(store.get_run(first["id"]))
    assert [k["stretch"] for k in cfg.start_keys] == [s for _p, s in reached]
    assert len(reached) == 2
