"""Moving joints by hand: drag a joint, and seg_server re-rigs around it.

The app has to tell seg_server which record and which joint, but the GLB it
holds has contract names (L_elbow) where seg_server has its own
(joint_elbow_left). So the rename keeps the seg_server name on each joint and
the record id on the file, and both survive export and loading back.
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import pytest

import app as app_module
from providers.real.rigging import (
    remote_joint_names,
    rewrite_glb_joint_names,
    seg_server_id,
)
from schemas import BONES, ProviderError, Rig
from tests.test_real_rigging import REMOTE_NAMES, _skin_names, make_glb, rigger_with


# -- what the rename remembers -------------------------------------------------

def test_a_renamed_joint_remembers_its_seg_server_name():
    glb = rewrite_glb_joint_names(make_glb(), source_id="fish-1")
    names = remote_joint_names(glb)
    assert names["L_elbow"] == REMOTE_NAMES["L_elbow"]
    assert names["hips"] == REMOTE_NAMES["hips"]
    assert seg_server_id(glb) == "fish-1"


def test_renaming_twice_keeps_the_first_name():
    glb = rewrite_glb_joint_names(make_glb(), source_id="fish-1")
    again = rewrite_glb_joint_names(glb, verify=False)
    assert remote_joint_names(again)["L_elbow"] == REMOTE_NAMES["L_elbow"]
    assert seg_server_id(again) == "fish-1"


def test_a_glb_from_elsewhere_has_no_seg_server_id():
    assert seg_server_id(make_glb()) == ""
    assert seg_server_id(b"not a glb") == ""
    assert remote_joint_names(b"not a glb") == {}


# -- the real rigger -----------------------------------------------------------

def test_moving_joints_posts_them_then_forces_a_rebuild():
    rigger, opener = rigger_with([
        ("/joints/move?classify_id=fish%201", {"joint_hints": []}),
        ("/rig?classify_id=fish%201&force=true", {
            "status": "completed",
            "rigged_url": "http://worker.internal/files/rigged.glb"}),
        ("/files/rigged.glb", make_glb()),
    ])

    rig = rigger.move_joints("fish 1", {"joint_elbow_left": [0.1, 0.2, 0.3]},
                             lambda *_: None)

    assert json.loads(opener.requests[0].data) == {
        "positions": {"joint_elbow_left": [0.1, 0.2, 0.3]}}
    assert opener.responses == []
    assert rig.source_id == "fish 1"
    assert seg_server_id(rig.glb_bytes) == "fish 1"
    assert "L_elbow" in _skin_names(rig.glb_bytes)


def test_undo_asks_for_the_joints_back_then_rebuilds():
    rigger, opener = rigger_with([
        ("/joints/move?classify_id=fish-1&undo=true", {"joint_hints": []}),
        ("/rig?classify_id=fish-1&force=true", {
            "status": "completed",
            "rigged_url": "http://worker.internal/files/rigged.glb"}),
        ("/files/rigged.glb", make_glb()),
    ])
    rigger.move_joints("fish-1", {}, lambda *_: None, undo=True)
    assert opener.responses == []


def test_a_rig_built_by_the_real_rigger_knows_its_record():
    rigger, _opener = rigger_with([
        ("/classify", {"category": "humanoid", "classify_id": "cached-1"}),
        ("/results/cached-1/cached-1_rigged.glb", make_glb()),
    ])
    rig = rigger.rig(b"png", "image/png", lambda *_: None)
    assert rig.source_id == "cached-1"
    assert rig.to_json()["joints_rebuild"] is True


# -- the app -------------------------------------------------------------------

@pytest.fixture
def client():
    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as test_client:
        yield test_client


def _builder_avatar(client, source_id="fish-1"):
    glb = rewrite_glb_joint_names(make_glb(), source_id=source_id)
    response = client.post("/api/avatars/glb",
                           data={"glb": (io.BytesIO(glb), "avatar.glb")})
    assert response.status_code == 201, response.get_json()
    return response.get_json()


def _finish(client, job):
    for _ in range(200):
        job = client.get(f"/api/jobs/{job['id']}").get_json()
        if job["status"] in ("done", "error"):
            return job
        time.sleep(0.02)
    raise AssertionError("job never finished")


class FakeRigger:
    def __init__(self):
        self.calls = []

    def move_joints(self, source_id, positions, progress, *, undo=False):
        self.calls.append((source_id, positions, undo))
        return Rig(format="glb", skeleton=list(BONES), source_id=source_id,
                   glb_bytes=rewrite_glb_joint_names(make_glb(), source_id=source_id))


def test_a_loaded_builder_glb_can_still_be_rebuilt(client):
    avatar = _builder_avatar(client)
    assert avatar["rig"]["joints_rebuild"] is True


def test_a_glb_straight_from_seg_server_knows_its_record(client):
    # seg_server stamps its rigs with their id (asset.extras.seg_server_id),
    # so a file downloaded from it and loaded later can still be rebuilt.
    import gltf
    document, binary = gltf.read_glb(make_glb())
    document.setdefault("asset", {})["extras"] = {"seg_server_id": "fish-9"}
    response = client.post("/api/avatars/glb", data={
        "glb": (io.BytesIO(gltf.write_glb(document, binary)), "fish.glb")})
    assert response.get_json()["rig"]["joints_rebuild"] is True


def test_moving_joints_sends_seg_server_names_and_swaps_the_rig(client, monkeypatch):
    rigger = FakeRigger()
    monkeypatch.setattr(app_module.providers, "get_rigger", lambda: rigger)
    avatar = _builder_avatar(client)

    job = client.post(f"/api/avatars/{avatar['id']}/joints",
                      json={"positions": {"L_elbow": [0.1, 0.2, 0.3]}}).get_json()
    done = _finish(client, job)

    assert done["status"] == "done", done
    assert rigger.calls == [("fish-1", {REMOTE_NAMES["L_elbow"]: [0.1, 0.2, 0.3]}, False)]
    # A new URL, so the browser loads the new skeleton.
    assert done["result"]["rig"]["glb_url"].endswith("?v=1")
    assert done["result"]["id"] == avatar["id"]
    assert done["result"]["joints_moved"] is True


def test_undo_goes_to_the_rigger(client, monkeypatch):
    rigger = FakeRigger()
    monkeypatch.setattr(app_module.providers, "get_rigger", lambda: rigger)
    avatar = _builder_avatar(client)
    assert client.post(f"/api/avatars/{avatar['id']}/joints",
                       json={"undo": True}).status_code == 409, "nothing to undo yet"
    _finish(client, client.post(f"/api/avatars/{avatar['id']}/joints",
                                json={"positions": {"L_elbow": [0, 0, 0]}}).get_json())
    rigger.calls.clear()
    done = _finish(client, client.post(f"/api/avatars/{avatar['id']}/joints",
                                       json={"undo": True}).get_json())
    assert rigger.calls == [("fish-1", {}, True)]
    assert done["result"]["joints_moved"] is False
    # Only one step is kept, so an undo can't be undone.
    assert client.post(f"/api/avatars/{avatar['id']}/joints",
                       json={"undo": True}).status_code == 409


@pytest.mark.parametrize("body, message", [
    ({"positions": {"wing": [0, 0, 0]}}, "no joint called"),
    ({"positions": {"L_elbow": [0, 0]}}, "three numbers"),
    ({"positions": {"L_elbow": [0, "x", 0]}}, "three numbers"),
    ({"positions": {}}, "Move a joint first"),
])
def test_bad_moves_are_refused(client, body, message):
    avatar = _builder_avatar(client)
    response = client.post(f"/api/avatars/{avatar['id']}/joints", json=body)
    assert response.status_code == 400
    assert message in response.get_json()["error"]


FIXTURE = Path(__file__).parent / "fixtures" / "mixamo-style.glb"


def _skin_check(glb):
    """Each joint's world position, and world x inverse-bind per joint: the
    second is what places the skin at rest."""
    import gltf
    document, binary = gltf.read_glb(glb)
    parents, nodes, world = gltf._parents(document), document["nodes"], {}

    def world_of(i):
        if i not in world:
            local = gltf._local_matrix(nodes[i])
            world[i] = gltf._mat_mul(world_of(parents[i]), local) if i in parents else local
        return world[i]

    skin = document["skins"][0]
    ibms = gltf._read_accessor(document, binary, skin["inverseBindMatrices"])
    return ({nodes[j]["name"]: world_of(j)[12:15] for j in skin["joints"]},
            [gltf._mat_mul(world_of(j), list(ibms[k])) for k, j in enumerate(skin["joints"])])


def test_any_other_glb_moves_its_joints_as_pivots(client):
    avatar = client.post("/api/avatars/glb", data={
        "glb": (io.BytesIO(FIXTURE.read_bytes()), "avatar.glb")}).get_json()
    assert avatar["rig"]["joints_movable"] is True
    assert avatar["rig"]["joints_rebuild"] is False
    before = app_module.store.get_avatar(avatar["id"]).rig.glb_bytes
    places, skin = _skin_check(before)
    elbow = places["mixamorig:LeftForeArm"]
    target = [elbow[0] + 0.05, elbow[1] + 0.03, elbow[2]]

    # As three.js names it: GLTFLoader drops the colon.
    done = _finish(client, client.post(f"/api/avatars/{avatar['id']}/joints", json={
        "positions": {"mixamorigLeftForeArm": target}}).get_json())

    assert done["status"] == "done", done
    assert done["result"]["joints_moved"] is True
    after = app_module.store.get_avatar(avatar["id"]).rig.glb_bytes
    new_places, new_skin = _skin_check(after)
    assert new_places["mixamorig:LeftForeArm"] == pytest.approx(target, abs=1e-5)
    assert new_places["mixamorig:LeftHand"] == pytest.approx(places["mixamorig:LeftHand"], abs=1e-5)
    for a, b in zip(new_skin, skin):
        assert a == pytest.approx(b, abs=1e-5), "the skin must not move at rest"

    undone = _finish(client, client.post(f"/api/avatars/{avatar['id']}/joints",
                                         json={"undo": True}).get_json())
    assert undone["result"]["joints_moved"] is False
    assert app_module.store.get_avatar(avatar["id"]).rig.glb_bytes == before


def test_a_pivot_move_of_a_joint_it_lacks_fails_kindly(client):
    avatar = client.post("/api/avatars/glb", data={
        "glb": (io.BytesIO(FIXTURE.read_bytes()), "avatar.glb")}).get_json()
    done = _finish(client, client.post(f"/api/avatars/{avatar['id']}/joints", json={
        "positions": {"wing": [0, 0, 0]}}).get_json())
    assert done["status"] == "error"
    assert done["error"] == "Those joints couldn't be moved."


def test_the_stick_figure_cannot_move_its_joints(client):
    avatar = app_module._add_avatar(Rig(format="procedural", skeleton=list(BONES)))
    refused = client.post(f"/api/avatars/{avatar.id}/joints",
                          json={"positions": {"L_elbow": [0, 0, 0]}})
    assert refused.status_code == 409


def test_a_rigger_that_cannot_says_so():
    from providers.mock.rigging import MockRigger
    with pytest.raises(ProviderError):
        MockRigger().move_joints("x", {}, lambda *_: None)


def test_a_four_legged_animal_gets_arm_and_leg_bones():
    from providers.real.rigging import _REMOTE_JOINT_ALIASES as aliases
    assert aliases["joint_front_hip_left"] == "L_shoulder"
    assert aliases["joint_front_foot_right"] == "R_hand"
    assert aliases["joint_rear_knee_left"] == "L_knee"
    assert aliases["joint_rear_foot_right"] == "R_foot"


# -- a seg_server that can't rebuild -----------------------------------------

def test_a_404_from_joints_move_says_the_rebuild_is_unavailable():
    # An older seg_server has no /joints/move route; a redeployed one may no
    # longer have the record. Both answer 404.
    from tests.test_real_rigging import not_found
    from schemas import RebuildUnavailable
    rigger, _opener = rigger_with([
        ("/joints/move?classify_id=53281aae", not_found()),
    ])
    with pytest.raises(RebuildUnavailable):
        rigger.move_joints("53281aae", {"joint_elbow_left": [0, 0, 0]},
                           lambda *_: None)


SEG_SERVER_SAMPLE = Path(__file__).parent.parent / "sample-glbs" / "aaf17890_rigged.glb"


def test_when_seg_server_cannot_rebuild_the_joints_move_as_pivots(client, monkeypatch):
    from schemas import RebuildUnavailable

    class NoRebuild:
        def move_joints(self, *_args, **_kwargs):
            raise RebuildUnavailable("can't", detail="HTTP 404")

    monkeypatch.setattr(app_module.providers, "get_rigger", lambda: NoRebuild())
    glb = rewrite_glb_joint_names(SEG_SERVER_SAMPLE.read_bytes(), source_id="53281aae")
    avatar = client.post("/api/avatars/glb", data={
        "glb": (io.BytesIO(glb), "avatar.glb")}).get_json()
    assert avatar["rig"]["joints_rebuild"] is True
    places, skin = _skin_check(glb)
    target = [places["L_elbow"][0] - 0.02, places["L_elbow"][1], places["L_elbow"][2] + 0.01]

    done = _finish(client, client.post(f"/api/avatars/{avatar['id']}/joints", json={
        "positions": {"L_elbow": target}}).get_json())

    assert done["status"] == "done", done
    assert done["result"]["joints_mode"] == "pivot"
    after = app_module.store.get_avatar(avatar["id"]).rig.glb_bytes
    new_places, new_skin = _skin_check(after)
    assert new_places["L_elbow"] == pytest.approx(target, abs=1e-5)
    for a, b in zip(new_skin, skin):
        assert a == pytest.approx(b, abs=1e-4), "the skin must not move at rest"
    # Undo puts the pivots back, without asking seg_server.
    undone = _finish(client, client.post(f"/api/avatars/{avatar['id']}/joints",
                                         json={"undo": True}).get_json())
    assert undone["status"] == "done", undone
    assert app_module.store.get_avatar(avatar["id"]).rig.glb_bytes == glb
