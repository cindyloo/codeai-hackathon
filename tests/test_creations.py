"""Each step of making a character saves a copy of what it made."""

from __future__ import annotations

import io
import time
from pathlib import Path

import pytest

import app as app_module
import auth
import config
import creations
import fal_images
import providers
from jobs import runner
from schemas import BONES, Rig

GLB = (Path(__file__).parent / "fixtures" / "mixamo-style.glb").read_bytes()


class GlbRigger:
    def rig(self, image_bytes, mime, progress):
        return Rig(format="glb", skeleton=list(BONES), glb_bytes=GLB)

    def rig_glb(self, glb_bytes, progress):
        return self.rig(b"", "", progress)


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CREATIONS_DIR", tmp_path / "creations")
    monkeypatch.setattr(app_module, "render_limiter", auth.RateLimiter(
        "RENDER_RATE_PER_MINUTE", "RENDER_RATE_PER_DAY"))
    monkeypatch.setattr(app_module, "tpose_limiter", auth.RateLimiter(
        "TPOSE_RATE_PER_MINUTE", "TPOSE_RATE_PER_DAY"))
    monkeypatch.setattr(fal_images, "render_sketch", lambda *a, **k: {
        "image_bytes": b"picture", "output_format": "png", "seed": 1})
    monkeypatch.setattr(fal_images, "tpose_transform", lambda *a, **k: {
        "image_bytes": b"posed", "output_format": "png"})
    monkeypatch.setattr(providers, "get_rigger", GlbRigger)
    with app_module.app.test_client() as test_client:
        yield test_client


def finish(response):
    assert response.status_code == 202, response.get_json()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        job = runner.get(response.get_json()["id"])
        if job.status not in ("queued", "running"):
            return job
        time.sleep(0.01)
    pytest.fail("job did not finish")


def render(client):
    return finish(client.post("/api/renders", data={
        "image": (io.BytesIO(b"cleaned lines"), "sketch.png"),
        "drawing": (io.BytesIO(b"as drawn"), "drawing.png"),
        "prompt": "a robot"}))


def make_avatar(client, **fields):
    return finish(client.post("/api/avatars", data={
        "image": (io.BytesIO(b"picture"), "sketch.png"), **fields})).result


def files():
    """{file name: bytes} for each creation folder."""
    root = config.CREATIONS_DIR
    return [{p.name: p.read_bytes() for p in folder.iterdir()}
            for folder in sorted(root.iterdir())] if root.is_dir() else []


def test_each_step_adds_its_copy_to_one_folder(client):
    creation = render(client).result["creation"]
    assert files() == [{"1-drawing.png": b"as drawn", "2-picture.png": b"picture"}]
    assert set(creation["copies"]) == {"drawing", "picture"}

    avatar = make_avatar(client, creation_id=creation["id"])
    assert avatar["creation"]["id"] == creation["id"]
    finish(client.post(f"/api/avatars/{avatar['id']}/tpose"))
    assert files() == [{"1-drawing.png": b"as drawn", "2-picture.png": b"picture",
                        "3-model.glb": GLB, "4-posed.png": b"posed"}]

    for kind, data in (("drawing", b"as drawn"), ("picture", b"picture"),
                       ("model", GLB)):
        response = client.get(avatar["creation"]["copies"][kind])
        assert response.data == data
        assert f"my-{kind}." in response.headers["Content-Disposition"]


def test_a_failed_render_still_keeps_the_drawing(client, monkeypatch):
    def broken(*args, **kwargs):
        raise fal_images.FalError("No luck.")
    monkeypatch.setattr(fal_images, "render_sketch", broken)
    assert render(client).status == "error"
    assert files() == [{"1-drawing.png": b"as drawn"}]


def test_no_model_copy_without_a_3d_model(client, monkeypatch):
    monkeypatch.undo()   # the mock rigger's stick figure...
    monkeypatch.setattr(config, "MOCK_RIG_GLB", "")
    avatar = make_avatar(client)
    assert avatar["rig"]["format"] != "glb"
    assert set(avatar["creation"]["copies"]) == {"picture"}


def test_a_second_model_does_not_replace_the_first(client):
    creation_id = render(client).result["creation"]["id"]
    make_avatar(client, creation_id=creation_id)
    make_avatar(client, creation_id=creation_id)
    assert {"3-model.glb", "3-model-2.glb"} <= set(files()[0])
    assert creations.latest(creation_id, "model").name == "3-model-2.glb"


def test_an_unknown_creation_id_starts_a_new_folder(client):
    for bad in ("../../etc", "20260101-000000-0123456789abcdef"):
        avatar = make_avatar(client, creation_id=bad)
        assert avatar["creation"]["id"] != bad
        assert set(avatar["creation"]["copies"]) == {"picture", "model"}


def test_copies_that_are_not_there_are_404(client):
    creation_id = render(client).result["creation"]["id"]
    for path in (f"{creation_id}/model", f"{creation_id}/secrets",
                 "..%2F..%2Fuploads/drawing"):
        assert client.get(f"/api/creations/{path}").status_code == 404


def test_a_disk_that_cannot_be_written_does_not_stop_the_child(
        client, monkeypatch, tmp_path):
    blocker = tmp_path / "a-file"
    blocker.write_text("")
    monkeypatch.setattr(config, "CREATIONS_DIR", blocker)
    job = render(client)
    assert job.status == "done"
    assert job.result["creation"] is None
    assert make_avatar(client)["creation"] is None
