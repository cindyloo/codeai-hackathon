"""Flask app: JSON API + the static frontend, one process.

Routes are deliberately thin. They validate input, hand off to a provider, and
serialise the result — no domain logic lives here. See CONTRACT.md.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import threading
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_file, send_from_directory

import claude
import config
import creations
import cutout
import pose_library
import export
import fal_images
import gltf
import move_library
import providers
from auth import RateLimiter, limiter, require_token
from jobs import runner
from logs import log
from bodies import read_body
from pose_library import default_rest_pose, with_way_back
from providers.real.rigging import GlbError as RemoteGlbError
from providers.real.rigging import (
    remote_joint_names,
    rewrite_glb_joint_names,
    seg_server_id,
)
from rewards import TERM_LABELS, full_pose, quat_angle, world_positions
from schemas import (
    BONES,
    Clip,
    ContractError,
    IDENTITY_QUAT,
    Keyframe,
    ProviderError,
    REST_POSE,
    RebuildUnavailable,
    Rig,
    TAIL_BONES,
    TrainConfig,
    schema_json,
    validate_clip,
    validate_pose,
    validate_rig,
)
from store import Behaviour, store
from training import TrainingRun

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_BYTES

# --------------------------------------------------------------------------
# The animator/ directory (formerly phase2/) is a standalone CLI tool, not a
# package -- its files use bare `import gltf_utils` etc. assuming their own
# directory is on sys.path. Inserting it at position 0 makes `import animator`
# resolve to animator/animator.py (the CLI's dispatcher module) rather than
# the animator/ directory itself, which Python would otherwise also be
# willing to treat as an (empty) implicit namespace package from repo root.
# Deliberately does NOT import animator/main.py, which pulls in pywebview
# (a desktop GUI toolkit) at module level -- not something to load into a
# server process.
# --------------------------------------------------------------------------
ANIMATOR_DIR = Path(__file__).parent / "animator"
sys.path.insert(0, str(ANIMATOR_DIR))
import animator as llm_animator_core  # noqa: E402  (animator/animator.py)
import gltf_utils as llm_animator_gltf_utils  # noqa: E402
import llm_client as llm_animator_client  # noqa: E402

# Keep dict order as declared. The bone tree is written parents-first in
# schemas.py and reads far better that way in the API too; Flask would
# otherwise sort it alphabetically.
app.json.sort_keys = False

STATIC_DIR = Path(__file__).parent / "static"

# Separate bucket from the LLM-endpoint limiter in auth.py: this one guards a
# route with no bearer token, so it's keyed by client address alone.
render_limiter = RateLimiter("RENDER_RATE_PER_MINUTE", "RENDER_RATE_PER_DAY")
tpose_limiter = RateLimiter("TPOSE_RATE_PER_MINUTE", "TPOSE_RATE_PER_DAY")


# --------------------------------------------------------------------------
# Errors — every failure reaches the browser in the same shape, so the frontend
# has exactly one error path to render.
# --------------------------------------------------------------------------

def fail(message: str, status: int = 400):
    return jsonify({"error": message}), status


@app.errorhandler(404)
def _not_found(_):
    if request.path.startswith("/api/"):
        return fail("Not found.", 404)
    return send_from_directory(STATIC_DIR, "index.html")


@app.errorhandler(413)
def _too_large(_):
    if request.path == "/api/avatars/glb":
        mb = config.MAX_GLB_UPLOAD_BYTES // (1024 * 1024)
        return fail(f"That GLB is too big — keep it under {mb}MB.", 413)
    mb = config.MAX_UPLOAD_BYTES // (1024 * 1024)
    return fail(f"That image is too big — keep it under {mb}MB.", 413)


# --------------------------------------------------------------------------
# Static frontend
# --------------------------------------------------------------------------

@app.get("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.get("/<path:filename>")
def static_files(filename: str):
    return send_from_directory(STATIC_DIR, filename)


# --------------------------------------------------------------------------
# Schema + status
# --------------------------------------------------------------------------

@app.get("/api/schema")
def get_schema():
    """The browser reads bone names and reward terms from here rather than
    hard-coding them, so the contract can only ever be defined in one place."""
    return jsonify({
        **schema_json(),
        "reward_labels": TERM_LABELS,
        "providers": providers.active(),
    })


# --------------------------------------------------------------------------
# Phase 1 — rendered image to rigged avatar
# --------------------------------------------------------------------------

def _add_avatar(rig: Rig, **kwargs):
    """Store an avatar, with any animations its GLB carries as ready moves.

    A rigger's GLB may come with clips of its own (seg_server bakes idle,
    walk and wave), and one exported from here carries the move it learned.
    Each becomes a clip the Teach step can train toward and a behaviour the
    Play step can perform. A clip that won't convert is skipped, not fatal.
    """
    avatar = store.add_avatar(rig, **kwargs)
    if rig.format != "glb":
        # The stick figure: everything but the tail it doesn't draw.
        avatar.bones = [b for b in BONES if b not in TAIL_BONES]
        avatar.rest_pose = default_rest_pose(avatar.bones)
        avatar.body = read_body(avatar.bones, (), {
            b: p for b, p in world_positions(REST_POSE).items() if b in avatar.bones},
            rig.subject)
        return avatar
    # Fins and wings rest spread out; seg_server's names say which they are.
    remote = remote_joint_names(rig.glb_bytes)
    joint_names = [*remote, *remote.values()]
    try:
        document, binary = gltf.read_glb(rig.glb_bytes)
        _read_skeleton(avatar, document, joint_names)
        avatar.rest_pose = default_rest_pose(avatar.bones, joint_names)
        found = gltf.read_clips(document, binary)
    except gltf.GlbError as exc:
        log(f"[avatar] {avatar.id}: couldn't read its animations: {exc}")
        # Bones unknown: offer what a person has rather than nothing.
        if not avatar.bones:
            avatar.bones = [b for b in BONES if b not in TAIL_BONES]
            avatar.body = read_body(avatar.bones, joint_names, subject=rig.subject)
        avatar.rest_pose = default_rest_pose(avatar.bones, joint_names)
        return avatar

    for raw in found:
        index = raw.pop("index")
        raw["name"] = raw["name"][:1].upper() + raw["name"][1:]
        try:
            clip = store.add_clip(validate_clip(raw))
        except ContractError as exc:
            log(f"[avatar] {avatar.id}: skipped animation {raw['name']!r}: {exc}")
            continue
        avatar.clips.append(clip)
        avatar.model_animations[clip.id] = index
        store.add_behaviour(name=clip.name, clip=clip, avatar_id=avatar.id,
                            source="model")
    if avatar.clips:
        log(f"[avatar] {avatar.id}: imported "
            f"{', '.join(c.name for c in avatar.clips)} from its GLB")
    return avatar


def _read_skeleton(avatar, document, joint_names) -> None:
    """Which contract bones the model has, and what kind of body they make."""
    resolved = gltf.resolve_bones(document)
    avatar.bones = [b for b in BONES if b in resolved]
    avatar.body = read_body(avatar.bones, joint_names,
                            gltf.joint_positions(document, resolved),
                            avatar.rig.subject)


def _rig_with_body(avatar) -> Rig:
    """The avatar's rig as a poser wants it: with its body, as it rests now."""
    front = Keyframe(t=0, pose=avatar.rest_pose)
    rest = avatar.body.turned([front], back=True)[0].pose
    return replace(avatar.rig, body=replace(avatar.body, rest_pose=rest))


@app.post("/api/avatars")
def create_avatar():
    upload = request.files.get("image")
    if upload is None:
        return fail("No image was uploaded.")

    image_bytes = upload.read()
    if not image_bytes:
        return fail("That image was empty. Try drawing something!")
    mime = upload.mimetype or "image/png"

    rigger = providers.get_rigger()

    # The render that made this image already saved it with its drawing.
    # Without one (or if the disk was wiped since), start from the picture.
    creation_id = creations.find(request.form.get("creation_id"))
    if not creation_id:
        creation_id = creations.start()
        creations.save(creation_id, "picture", image_bytes, mime)

    def work(progress):
        rig = validate_rig(rigger.rig(image_bytes, mime, progress))
        avatar = _add_avatar(rig, image_bytes=image_bytes, mime=mime)
        avatar.creation_id = creation_id
        creations.save(creation_id, "model", rig.glb_bytes, "model/gltf-binary")
        return avatar.to_json()

    job = runner.submit(work, message="Waking up your avatar...")
    return jsonify(job.to_json()), 202


@app.post("/api/avatars/glb")
def sideload_avatar():
    """Create an avatar from a GLB.

    A compatible rigged GLB becomes an avatar immediately (201). A GLB with a
    mesh but no skeleton is sent to the rigger instead, as a job (202).
    """
    # Rigged models are routinely much larger than sketch images. Override the
    # app-wide sketch limit before Werkzeug parses the multipart body. This must
    # be a ceiling above the body size, not the body size itself: under gunicorn
    # (wsgi.input_terminated) Werkzeug enforces it as a hard stream cap, and
    # the parser's final read at exactly the cap raises 413.
    request.max_content_length = config.MAX_GLB_UPLOAD_BYTES
    upload = request.files.get("glb")
    if upload is None:
        return fail("No GLB was uploaded.")

    glb_bytes = upload.read()
    if not glb_bytes:
        return fail("That GLB was empty.")

    # A rig made by seg_server and downloaded from it names its joints
    # `joint_hip_left` and so on; give them contract names, as the rigger does
    # for rigs it fetches itself. Anything that isn't such a rig passes
    # through untouched and the validation below says what is wrong with it.
    try:
        glb_bytes = rewrite_glb_joint_names(glb_bytes, verify=False)
    except RemoteGlbError:
        pass

    try:
        gltf.validate_avatar_glb(glb_bytes)
    except gltf.GlbNotRiggedError:
        log(f"[GLB sideload] {upload.filename!r} has no skeleton; auto-rigging")
        return _auto_rig_glb(glb_bytes)
    except gltf.GlbError as exc:
        log(f"[GLB sideload] rejected {upload.filename!r}: {exc}")
        return fail(f"That GLB can't be used: {exc}.")

    rig = validate_rig(Rig(
        format="glb",
        skeleton=list(BONES),
        glb_bytes=glb_bytes,
        notes="Sideloaded rigged GLB.",
        # One built by the avatar builder (and exported from here) says which,
        # so its joints can still be moved.
        source_id=seg_server_id(glb_bytes),
    ))
    avatar = _add_avatar(rig)
    return jsonify(avatar.to_json()), 201


def _auto_rig_glb(glb_bytes: bytes):
    rigger = providers.get_rigger()

    def work(progress):
        rig = validate_rig(rigger.rig_glb(glb_bytes, progress))
        avatar = _add_avatar(rig)
        avatar.creation_id = creations.start()
        creations.save(avatar.creation_id, "model", rig.glb_bytes,
                       "model/gltf-binary")
        return avatar.to_json()

    job = runner.submit(work, message="Adding a skeleton to your model...")
    return jsonify(job.to_json()), 202


@app.get("/api/avatars/<avatar_id>")
def get_avatar(avatar_id: str):
    avatar = store.get_avatar(avatar_id)
    if not avatar:
        return fail("That avatar doesn't exist.", 404)
    return jsonify(avatar.to_json())


@app.post("/api/avatars/<avatar_id>/joints")
def move_avatar_joints(avatar_id: str):
    """Move joints by hand.

    Body: {"positions": {joint: [x, y, z]}} with joints named as in the
    avatar's GLB (or as three.js shows them) and positions in its model space
    at rest, or {"undo": true} to put back the joints from before the last
    move. A job; its result is the avatar with its new rig.

    A model the avatar builder (seg_server) made is re-rigged around the new
    joints, skin weights and all. Any other GLB has its joints moved as
    pivots: each turns about its new place, but the mesh keeps its weights
    (gltf.move_joint_pivots). {"mode": "pivot"} asks for that either way.
    """
    avatar = store.get_avatar(avatar_id)
    if not avatar:
        return fail("That avatar doesn't exist.", 404)
    if avatar.rig.format != "glb" or not avatar.rig.glb_bytes:
        return fail("The stick figure's joints can't be moved — load a 3D "
                    "model to move its joints.", 409)

    body = request.json or {}
    undo = bool(body.get("undo"))
    rebuild = bool(avatar.rig.source_id) and body.get("mode") != "pivot"
    if undo:
        if not avatar.joints_undo:
            return fail("There's nothing to undo.", 409)
        rebuild = avatar.joints_undo == "rebuild"

    positions: dict[str, list[float]] = {}   # what the rebuild is sent
    local: dict[str, list[float]] = {}       # by the GLB's names, for pivots
    if not undo:
        raw = body.get("positions")
        if not isinstance(raw, dict) or not raw:
            return fail("Move a joint first.")
        names = remote_joint_names(avatar.rig.glb_bytes)
        names.update({gltf.sanitize_node_name(k): v for k, v in list(names.items())})
        for joint, position in raw.items():
            try:
                xyz = [float(v) for v in position]
            except (TypeError, ValueError):
                xyz = []
            if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
                return fail(f"{joint}: a position is three numbers.")
            local[joint] = xyz
            if rebuild:
                if joint not in names:
                    return fail(f"This avatar has no joint called {joint!r}.")
                positions[names[joint]] = xyz
            else:
                positions[joint] = xyz

    def rebuilt(progress):
        rigger = providers.get_rigger()
        return validate_rig(rigger.move_joints(avatar.rig.source_id, positions,
                                               progress, undo=undo))

    def pivoted(_progress):
        if undo:
            glb = avatar.undo_glb
        else:
            document, binary = gltf.read_glb(avatar.rig.glb_bytes)
            try:
                binary = gltf.move_joint_pivots(document, binary, local)
            except gltf.GlbError as exc:
                raise ProviderError("Those joints couldn't be moved.",
                                    detail=str(exc)) from exc
            glb = gltf.write_glb(document, binary)
        return validate_rig(replace(avatar.rig, glb_bytes=glb))

    def work(progress):
        nonlocal rebuild
        before = avatar.rig.glb_bytes
        try:
            rig = rebuilt(progress) if rebuild else pivoted(progress)
        except RebuildUnavailable as exc:
            # seg_server can't rebuild (no /joints/move, or it lost the
            # record): move the joints as pivots instead, so the move still
            # happens. An undo of a rebuild has no pivot copy to go back to.
            if undo:
                raise
            log(f"[joints] {avatar.id}: rebuild unavailable ({exc.detail}); "
                f"moving them as pivots")
            progress(0.5, "Moving the joints...")
            rebuild = False
            rig = pivoted(progress)
        avatar.rig = rig = replace(rig, subject=rig.subject or avatar.rig.subject)
        avatar.rig_version += 1
        # One step of undo, either way: a move can be undone, an undo can't.
        avatar.joints_undo = None if undo else ("rebuild" if rebuild else "pivot")
        avatar.undo_glb = None if undo or rebuild else before
        try:
            document, _binary = gltf.read_glb(rig.glb_bytes)
            remote = remote_joint_names(rig.glb_bytes)
            _read_skeleton(avatar, document, [*remote, *remote.values()])
        except gltf.GlbError as exc:
            log(f"[joints] {avatar.id}: couldn't read the new rig's bones: {exc}")
        log(f"[joints] {avatar.id}: {'undid the last move' if undo else f'moved {sorted(positions)}'}"
            f" ({'rebuilt' if rebuild else 'pivots'}); rig v{avatar.rig_version}")
        return avatar.to_json()

    job = runner.submit(work, message="Moving the joints...")
    return jsonify(job.to_json()), 202


@app.put("/api/avatars/<avatar_id>/rest_pose")
def set_rest_pose(avatar_id: str):
    """How the avatar stands when nothing moves it.

    Body: {"pose": {bone: [x, y, z, w]}} (bones left out stay at the
    T-pose), or {"default": true} for arms at its sides again. Returns the
    avatar.
    """
    avatar = store.get_avatar(avatar_id)
    if not avatar:
        return fail("That avatar doesn't exist.", 404)
    body = request.json or {}
    if body.get("default"):
        remote = remote_joint_names(avatar.rig.glb_bytes) if avatar.rig.glb_bytes else {}
        avatar.rest_pose = default_rest_pose(avatar.bones, [*remote, *remote.values()])
    else:
        try:
            pose = validate_pose(body.get("pose") or {}, where="pose")
        except ContractError as exc:
            log(f"[rest pose] {avatar_id}: rejected: {exc}")
            return fail("That resting pose couldn't be saved.")
        # Keep only what differs from the T-pose, so it reads like the default.
        avatar.rest_pose = {b: q for b, q in pose.items()
                            if quat_angle(q, IDENTITY_QUAT) > 1e-4}
    return jsonify(avatar.to_json())


@app.get("/api/avatars/<avatar_id>/image")
def get_avatar_image(avatar_id: str):
    avatar = store.get_avatar(avatar_id)
    if not avatar or not avatar.image_path:
        return fail("No source image saved for that avatar.", 404)
    return send_file(avatar.image_path)


@app.get("/api/avatars/<avatar_id>/glb")
def get_avatar_glb(avatar_id: str):
    avatar = store.get_avatar(avatar_id)
    if not avatar or not avatar.rig.glb_bytes:
        return fail("That avatar has no GLB — it's drawn procedurally.", 404)
    # Without validators a browser heuristically caches a 3MB binary and never
    # asks again — so a swapped fixture keeps rendering the old body with no
    # sign anything is stale. An ETag over the bytes plus no-cache means the
    # browser always revalidates, but pays for the transfer only when the
    # content actually differs (304 otherwise).
    etag = hashlib.sha256(avatar.rig.glb_bytes).hexdigest()[:32]
    if request.if_none_match.contains(etag):
        return Response(status=304, headers={"ETag": f'"{etag}"',
                                             "Cache-Control": "no-cache"})

    return Response(avatar.rig.glb_bytes, mimetype="model/gltf-binary",
                    headers={"ETag": f'"{etag}"', "Cache-Control": "no-cache"})


@app.get("/api/creations/<creation_id>/<kind>")
def get_creation_copy(creation_id: str, kind: str):
    """Download a saved copy: the drawing, picture, model or posed image."""
    path = creations.latest(creation_id, kind)
    if not path:
        return fail("There's no saved copy of that.", 404)
    return send_file(path.resolve(), as_attachment=True,
                     download_name=f"my-{kind}{path.suffix}", max_age=0)


@app.post("/api/cutouts")
def cut_out_photo():
    """A photo's subject on a transparent background, colours kept."""
    upload = request.files.get("image")
    if upload is None:
        return fail("No photo was uploaded.")
    image_bytes = upload.read()
    if not image_bytes:
        return fail("That photo was empty.")
    try:
        png = cutout.remove_background(image_bytes)
    except cutout.CutoutError as exc:
        return fail(exc.message, exc.status)
    return Response(png, mimetype="image/png",
                    headers={"Cache-Control": "no-store"})


@app.post("/api/renders")
def render_sketch():
    """Render an uploaded drawing without creating or rigging an avatar."""
    upload = request.files.get("image")
    if upload is None:
        return fail("No image was uploaded.")

    image_bytes = upload.read()
    if not image_bytes:
        return fail("That image was empty. Try drawing something!")

    prompt = request.form.get("prompt", "").strip()
    if not prompt:
        return fail("Describe how you'd like this rendered.")
    if len(prompt) > config.MAX_PROMPT_CHARS:
        return fail(f"Prompt is too long — the limit is "
                    f"{config.MAX_PROMPT_CHARS} characters.", 413)

    style = request.form.get("style", fal_images.DEFAULT_RENDER_STYLE)
    if style not in fal_images.RENDER_STYLES:
        return fail("Pick a render style: "
                    + ", ".join(fal_images.RENDER_STYLES) + ".")

    refusal = render_limiter.check(request.remote_addr or "unknown")
    if refusal:
        return fail(refusal, 429)

    # `image` may have been traced into clean lines for the model; `drawing`,
    # when sent, is what the child actually drew. Saved before the render, so
    # a render that fails doesn't lose it.
    original = request.files.get("drawing")
    drawing = original.read() if original else b""
    creation_id = creations.start()
    creations.save(creation_id, "drawing", drawing or image_bytes,
                   (original if drawing else upload).mimetype)

    def work(progress):
        try:
            # Rigging and the later T-pose transform both consume this render,
            # so a close-up here cannot be recovered downstream.
            result = fal_images.render_sketch(
                image_bytes, prompt, style=style,
                negative_prompt=fal_images.FULL_BODY_NEGATIVE_HINT,
                on_slow_start=lambda: progress(
                    0.1, "Starting the drawing model — this can take a "
                         "minute the first time…"))
        except fal_images.FalError as exc:
            raise ProviderError(exc.message, detail=exc.detail) from exc
        creations.save(creation_id, "picture", result["image_bytes"],
                       f"image/{result['output_format']}")
        return {
            "image_base64": base64.b64encode(result["image_bytes"]).decode("ascii"),
            "output_format": result["output_format"],
            "seed": result["seed"],
            "creation": creations.to_json(creation_id),
        }

    job = runner.submit(work, message="Rendering your character...")
    return jsonify(job.to_json()), 202


@app.post("/api/avatars/<avatar_id>/tpose")
def tpose_avatar(avatar_id: str):
    """Turn the avatar into a forward-facing, T-pose, transparent-background
    PNG, via fal_images.tpose_transform. Fixed shape, no request body — always
    the same transform. The avatar image is the rendered PNG that was supplied
    to rigging, so both downstream operations use the same character design."""
    avatar = store.get_avatar(avatar_id)
    if not avatar or not avatar.image_path:
        return fail("That avatar doesn't exist.", 404)

    refusal = tpose_limiter.check(request.remote_addr or "unknown")
    if refusal:
        return fail(refusal, 429)

    image_bytes = Path(avatar.image_path).read_bytes()

    def work(progress):
        try:
            result = fal_images.tpose_transform(image_bytes)
        except fal_images.FalError as exc:
            raise ProviderError(exc.message, detail=exc.detail) from exc
        creations.save(avatar.creation_id, "posed", result["image_bytes"],
                       f"image/{result['output_format']}")
        return {
            "image_base64": base64.b64encode(result["image_bytes"]).decode("ascii"),
            "output_format": result["output_format"],
        }

    job = runner.submit(work, message="Posing your character...")
    return jsonify(job.to_json()), 202


# --------------------------------------------------------------------------
# Phase 2 — prompt to pose
# --------------------------------------------------------------------------

@app.post("/api/avatars/<avatar_id>/poses")
def create_pose(avatar_id: str):
    avatar = store.get_avatar(avatar_id)
    if not avatar:
        return fail("That avatar doesn't exist.", 404)

    prompt = (request.json or {}).get("prompt", "").strip()
    if not prompt:
        return fail("Tell me what you'd like your avatar to do!")

    poser = providers.get_poser()

    def work(progress):
        clip = validate_clip(poser.pose(prompt, _rig_with_body(avatar), progress))
        clip.keyframes = avatar.body.turned(clip.keyframes)
        clip.prompt = clip.prompt or prompt
        # "Raise your arms" lowers them again too, so the move loops smoothly.
        there_and_back = with_way_back(clip.keyframes)
        if len(there_and_back) != len(clip.keyframes):
            clip.keyframes, clip.loop = there_and_back, True
        return store.add_clip(clip).to_json()

    job = runner.submit(work, message="Thinking about that move...")
    return jsonify(job.to_json()), 202


@app.post("/api/avatars/<avatar_id>/ideas")
def think_of_ideas(avatar_id: str):
    """More particular things to ask this avatar to do than the `ideas` it
    came with, if the poser can think of any. A job -> {"ideas": [...]}"""
    avatar = store.get_avatar(avatar_id)
    if not avatar:
        return fail("That avatar doesn't exist.", 404)
    poser = providers.get_poser()

    def work(_progress):
        return {"ideas": poser.ideas(_rig_with_body(avatar))
                or pose_library.ideas(avatar.body)}

    return jsonify(runner.submit(work, message="Thinking of ideas...").to_json()), 202


@app.get("/api/avatars/<avatar_id>/learned")
def list_learned_moves(avatar_id: str):
    """Moves other people kept that would work on this avatar's skeleton."""
    avatar = store.get_avatar(avatar_id)
    if not avatar:
        return fail("That avatar doesn't exist.", 404)
    return jsonify({"moves": move_library.offers(
        _rig_with_body(avatar).body, avatar.id)})


@app.post("/api/avatars/<avatar_id>/learned/<move_id>")
def use_learned_move(avatar_id: str, move_id: str):
    """One of those moves as a clip for this avatar."""
    avatar = store.get_avatar(avatar_id)
    if not avatar:
        return fail("That avatar doesn't exist.", 404)
    clip = move_library.adapt(move_id, _rig_with_body(avatar).body)
    if not clip:
        return fail("That move doesn't fit this avatar.", 404)
    return jsonify(store.add_clip(clip).to_json()), 201


@app.post("/api/clips")
def create_clip():
    """Store a move built by hand on the Teach step's sliders."""
    body = request.json or {}
    if not (body.get("name") or "").strip():
        return fail("Give your move a name.")
    try:
        clip = validate_clip({**body, "name": body["name"].strip()[:60]})
    except ContractError as exc:
        log(f"[clips] rejected a hand-built move: {exc}")
        return fail("That move couldn't be saved — try adding a pose first.")
    return jsonify(store.add_clip(clip).to_json()), 201


@app.get("/api/clips/<clip_id>")
def get_clip(clip_id: str):
    clip = store.get_clip(clip_id)
    if not clip:
        return fail("That move doesn't exist.", 404)
    return jsonify(clip.to_json())


# --------------------------------------------------------------------------
# Jobs
# --------------------------------------------------------------------------

@app.get("/api/jobs/<job_id>")
def get_job(job_id: str):
    job = runner.get(job_id)
    if not job:
        return fail("That job has expired.", 404)
    return jsonify(job.to_json())


# --------------------------------------------------------------------------
# Phases 3 & 4 — training
# --------------------------------------------------------------------------

@app.post("/api/training/runs")
def create_run():
    body = request.json or {}
    avatar = store.get_avatar(body.get("avatar_id", ""))
    if not avatar:
        return fail("That avatar doesn't exist.", 404)

    target = store.get_clip(body.get("target_clip_id", ""))
    if not target:
        return fail("Pick a move to train towards first.", 404)

    cfg = TrainConfig.from_json(body.get("config"))
    # Start, and measure the match, from how the avatar stands at rest.
    cfg.rest_pose = full_pose({}, avatar.rest_pose)

    # "Keep training": start from the pose an earlier round ended on, so
    # practice adds up instead of starting from rest every time.
    previous = None
    if body.get("continue_from"):
        previous = store.get_run(body["continue_from"])
        if not previous or previous.avatar_id != avatar.id:
            return fail("That earlier round doesn't exist.", 404)
        try:
            cfg.start_pose = export.final_pose(previous)
            cfg.start_stretch = export.final_stretch(previous)
            cfg.start_keys = [{"pose": pose, "stretch": stretch}
                              for pose, stretch in export.final_keys(previous)]
        except export.ExportError as exc:
            return fail(exc.user_message, exc.status)

    run = TrainingRun(avatar.id, target, cfg, continued_from=previous)
    store.add_run(run)
    run.set_speed(body.get("speed", 1.0))
    run.start(providers.get_trainer(), avatar.rig)
    return jsonify(run.to_json()), 201


@app.get("/api/training/runs/<run_id>")
def get_run(run_id: str):
    run = store.get_run(run_id)
    if not run:
        return fail("That training run doesn't exist.", 404)
    return jsonify(run.to_json())


# --------------------------------------------------------------------------
# Training output
#
# What a finished run produces, for whatever comes next. Two artifacts because
# they have different audiences: the GLB is for rendering and 3D tools, the
# JSON is for the animation step. See export.py — in particular, do not hand
# the GLB to a language model.
# --------------------------------------------------------------------------

def _export_inputs(run_id: str):
    """Resolve a run to (run, avatar, clip), or raise ExportError."""
    run = store.get_run(run_id)
    if not run:
        raise export.ExportError("That training run doesn't exist.", 404)
    avatar = store.get_avatar(run.avatar_id)
    if not avatar:
        raise export.ExportError("That avatar is no longer around.", 404,
                                 "avatar evicted from the in-memory store")
    return run, avatar, run.target_clip


@app.get("/api/training/runs/<run_id>/export.glb")
def export_run_glb(run_id: str):
    """The learned pose, baked into the avatar's own model."""
    try:
        run, avatar, clip = _export_inputs(run_id)
        data, _ = export.build_glb(run, avatar, clip)
    except export.ExportError as exc:
        if exc.detail:
            log(f"[export] {run_id}: {exc.detail}")
        return fail(exc.user_message, exc.status)

    return _model_file(data, "glb", f"{clip.name}-{run_id}")


def _moves_to_export(avatar) -> list:
    """Every move on the Play list, after the one on screen (?clip=<id>) when
    it isn't saved yet: a download has the move someone is looking at."""
    moves = store.list_behaviours(avatar.id)
    clip = store.get_clip(request.args.get("clip", ""))
    if clip and all(b.clip.id != clip.id for b in moves):
        moves = [Behaviour(id="", name=clip.name, clip=clip,
                           avatar_id=avatar.id), *moves]
    return moves


@app.get("/api/avatars/<avatar_id>/export.glb")
def export_avatar_glb(avatar_id: str):
    """The avatar with every move on its Play list baked in."""
    avatar = store.get_avatar(avatar_id)
    if not avatar:
        return fail("That avatar doesn't exist.", 404)
    try:
        data, _ = export.build_avatar_glb(avatar, _moves_to_export(avatar))
    except export.ExportError as exc:
        if exc.detail:
            log(f"[export] avatar {avatar_id}: {exc.detail}")
        return fail(exc.user_message, exc.status)
    return _model_file(data, "glb", f"my-avatar-{avatar_id}")


# USDZ files made lately, (bytes, name) by the hash of the GLB each was made
# from: the browser fetches one once its job is done, and asking for the same
# model again doesn't convert it again.
_usdz_files: OrderedDict[str, tuple[bytes, str]] = OrderedDict()
_usdz_lock = threading.Lock()
_USDZ_KEPT = 8


def _model_file(data: bytes, kind: str, name: str) -> Response:
    """A model as a download. Move names can hold anything; headers can't."""
    safe = re.sub(r"[^a-z0-9_]+", "-", name.lower()).strip("-")
    return Response(
        data,
        mimetype="model/gltf-binary" if kind == "glb" else "model/vnd.usdz+zip",
        headers={"Content-Disposition": f'attachment; filename="{safe}.{kind}"',
                 "Cache-Control": "no-cache"})


def _usdz_job(glb: bytes, name: str):
    """Convert an exported GLB, moves and all. The job's result is {url}."""
    key = hashlib.sha256(glb).hexdigest()[:32]
    rigger = providers.get_rigger()

    def work(progress):
        with _usdz_lock:
            made = _usdz_files.get(key)
        usdz = made[0] if made else rigger.to_usdz(glb, progress)
        with _usdz_lock:
            _usdz_files[key] = (usdz, name)
            _usdz_files.move_to_end(key)
            while len(_usdz_files) > _USDZ_KEPT:
                _usdz_files.popitem(last=False)
        return {"url": f"/api/exports/{key}.usdz"}

    return jsonify(runner.submit(work, message="Making your USDZ...").to_json()), 202


@app.post("/api/avatars/<avatar_id>/export.usdz")
def export_avatar_usdz(avatar_id: str):
    """The avatar with every move on its Play list, as a USDZ."""
    avatar = store.get_avatar(avatar_id)
    if not avatar:
        return fail("That avatar doesn't exist.", 404)
    try:
        data, _ = export.build_avatar_glb(avatar, _moves_to_export(avatar))
    except export.ExportError as exc:
        return fail(exc.user_message, exc.status)
    return _usdz_job(data, f"my-avatar-{avatar_id}")


@app.post("/api/training/runs/<run_id>/export.usdz")
def export_run_usdz(run_id: str):
    """The learned move, then the model's own, as a USDZ."""
    try:
        run, avatar, clip = _export_inputs(run_id)
        data, _ = export.build_glb(run, avatar, clip)
    except export.ExportError as exc:
        return fail(exc.user_message, exc.status)
    return _usdz_job(data, f"{clip.name}-{run_id}")


@app.get("/api/exports/<key>.usdz")
def exported_usdz(key: str):
    with _usdz_lock:
        made = _usdz_files.get(key)
    if not made:
        return fail("That file isn't here any more. Make it again?", 404)
    return _model_file(made[0], "usdz", made[1])


@app.get("/api/training/runs/<run_id>/export.json")
def export_run_json(run_id: str):
    """Bones, start pose, end pose, provenance — the animation step's input."""
    try:
        run, avatar, clip = _export_inputs(run_id)
        document = export.build_document(run, avatar, clip)
    except export.ExportError as exc:
        if exc.detail:
            log(f"[export] {run_id}: {exc.detail}")
        return fail(exc.user_message, exc.status)
    return jsonify(document)


@app.get("/api/training/runs/<run_id>/events")
def stream_run(run_id: str):
    run = store.get_run(run_id)
    if not run:
        return fail("That training run doesn't exist.", 404)

    def generate():
        # Flush a comment straight away so the proxy commits to the response
        # and the browser's EventSource opens rather than sitting on a buffer.
        yield ": open\n\n"
        for episode in run.events():
            if episode is None:
                yield ": keepalive\n\n"
                continue
            # The id lets a reconnecting browser tell us where it got to.
            yield (f"id: {episode.episode}\n"
                   f"event: episode\ndata: {json.dumps(episode.to_json())}\n\n")
        yield f"event: end\ndata: {json.dumps(run.to_json())}\n\n"

    return Response(generate(), mimetype="text/event-stream", headers={
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",   # don't let a proxy swallow the stream
        "Connection": "keep-alive",
    })


@app.post("/api/training/runs/<run_id>/<action>")
def control_run(run_id: str, action: str):
    run = store.get_run(run_id)
    if not run:
        return fail("That training run doesn't exist.", 404)

    if action == "stop":
        run.stop()
    elif action == "pause":
        run.pause()
    elif action == "resume":
        run.resume()
    elif action == "speed":
        run.set_speed((request.json or {}).get("speed", 1.0))
    else:
        return fail(f"Unknown action '{action}'.", 404)
    return jsonify(run.to_json())


# --------------------------------------------------------------------------
# Behaviours — the bridge from "a pose" to "a thing my avatar does"
# --------------------------------------------------------------------------

@app.get("/api/behaviours")
def list_behaviours():
    avatar_id = request.args.get("avatar_id")
    return jsonify({"behaviours": [b.to_json()
                                   for b in store.list_behaviours(avatar_id)]})


@app.delete("/api/behaviours/<behaviour_id>")
def delete_behaviour(behaviour_id: str):
    """Remove a behaviour. Deleting one of the model's own moves also drops
    that animation from the avatar's exported GLB."""
    behaviour = store.remove_behaviour(behaviour_id)
    if not behaviour:
        return fail("That behaviour doesn't exist.", 404)
    avatar = store.get_avatar(behaviour.avatar_id)
    return jsonify({"avatar": avatar.to_json() if avatar else None})


@app.post("/api/behaviours")
def create_behaviour():
    body = request.json or {}
    avatar = store.get_avatar(body.get("avatar_id", ""))
    if not avatar:
        return fail("That avatar doesn't exist.", 404)

    name = (body.get("name") or "").strip()
    if not name:
        return fail("Give this behaviour a name.")

    clip_id = body.get("clip_id")
    if clip_id:
        clip = store.get_clip(clip_id)
        if not clip:
            return fail("That move doesn't exist.", 404)
    elif body.get("clip"):
        clip = store.add_clip(validate_clip(body["clip"]))
    else:
        return fail("A behaviour needs a move to play.")

    behaviour = store.add_behaviour(
        name=name, clip=clip, avatar_id=avatar.id,
        trained=bool(body.get("trained")),
        best_reward=float(body.get("best_reward", 0.0)))
    # A move someone made and kept is worth offering to similar characters.
    # One learned in training is only its best attempt at such a move.
    if not behaviour.trained:
        move_library.remember(
            clip, replace(avatar.body, rest_pose=avatar.rest_pose), avatar.id)
    return jsonify(behaviour.to_json()), 201


# --------------------------------------------------------------------------
# LLM animator — thin wrapper around the standalone animator/ CLI tool
#
# NOT part of the Rigger/Poser/Trainer contract (see CONTRACT.md): that
# contract's "next step: animation" is a future Animator provider working on
# the app's 16-bone skeleton and returning a Clip. This is a different, older
# tool that bakes a glTF Animation directly into a GLB on whatever skeleton
# the uploaded file has (e.g. a ~86-joint Mixamo rig) -- kept deliberately
# separate, not retrofitted into the contract. One request field per CLI arg;
# runs synchronously (no job/poll) since a call takes ~5-15s, and this
# prototype's OpenRouter account is capped, so no rate limiting either.
# --------------------------------------------------------------------------

_LLM_ANIMATOR_OPENROUTER_MODEL = "anthropic/claude-sonnet-5"
_LLM_ANIMATOR_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in ("1", "true", "yes", "on")


@app.post("/api/llm-animator/generate")
def llm_animator_generate():
    prompt = (request.form.get("prompt") or "").strip() or None
    input_file = request.files.get("input")
    pose_b_file = request.files.get("pose_b")

    if not prompt and not pose_b_file:
        return fail("Provide a prompt, a pose_b GLB, or both.")

    use_llm = not _truthy(request.form.get("no_llm"))
    loop = _truthy(request.form.get("loop"))
    model = (request.form.get("model") or "").strip() or None
    base_url = (request.form.get("base_url") or "").strip() or None

    if _truthy(request.form.get("openrouter")):
        if not os.environ.get("OPENROUTER_API_KEY"):
            return fail("Server isn't configured with an OpenRouter API key.", 500)
        llm_animator_client.DEFAULT_MODEL = model or _LLM_ANIMATOR_OPENROUTER_MODEL
        llm_animator_client.DEFAULT_BASE_URL = base_url or _LLM_ANIMATOR_OPENROUTER_BASE_URL
    elif model or base_url:
        llm_animator_client.DEFAULT_MODEL = model or llm_animator_client.DEFAULT_MODEL
        llm_animator_client.DEFAULT_BASE_URL = base_url or llm_animator_client.DEFAULT_BASE_URL

    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)

        if input_file:
            input_path = tmp / "input.glb"
            input_file.save(input_path)
        else:
            input_path = ANIMATOR_DIR / "rigged_human.glb"

        gltf, joints = llm_animator_gltf_utils.load_skeleton(str(input_path))

        try:
            if pose_b_file:
                pose_b_path = tmp / "pose_b.glb"
                pose_b_file.save(pose_b_path)
                _, joints_b = llm_animator_gltf_utils.load_skeleton(str(pose_b_path))
                name, tracks = llm_animator_core.generate_transition(
                    joints, joints_b, style_prompt=prompt, use_llm=use_llm, loop=loop)
            else:
                name, tracks = llm_animator_core.generate(prompt, gltf, joints, use_llm=use_llm)
        except Exception as exc:
            return fail(f"Animation generation failed: {exc}", 502)

        llm_animator_gltf_utils.add_rotation_animation(gltf, tracks, name=name)

        output_path = tmp / "result.glb"
        llm_animator_gltf_utils.save(gltf, str(output_path))
        data = output_path.read_bytes()

    return Response(data, mimetype="model/gltf-binary", headers={
        "X-Animation-Name": name,
        "Content-Disposition": 'attachment; filename="result.glb"',
    })


# --------------------------------------------------------------------------
# Claude prompt endpoint
#
# A utility for the teams building the real providers: run a prompt against a
# Claude model and see what comes back. Guarded by a bearer token, a model
# allowlist and rate limits — see auth.py and claude.py.
#
# NOT called by the frontend, and the token must never be shipped to the
# browser: anything the browser holds is public, and this endpoint spends money.
# --------------------------------------------------------------------------

@app.post("/api/llm/generate")
@require_token
def llm_generate():
    body = request.json or {}

    prompt = (body.get("prompt") or "").strip()
    if not prompt:
        return fail("A 'prompt' is required.")
    if len(prompt) > config.MAX_PROMPT_CHARS:
        return fail(f"Prompt is too long — the limit is "
                    f"{config.MAX_PROMPT_CHARS} characters.", 413)

    model_id = (body.get("model_id") or "").strip()
    if not model_id:
        return fail("A 'model_id' is required. GET /api/llm/models lists the "
                    "ones this server allows.")

    system = (body.get("system") or "").strip() or None
    if system and len(system) > config.MAX_PROMPT_CHARS:
        return fail("System prompt is too long.", 413)

    try:
        temperature = body.get("temperature")
        result = claude.converse(
            model_id, prompt,
            system=system,
            max_tokens=int(body.get("max_tokens", 1024)),
            temperature=None if temperature is None else float(temperature),
        )
    except claude.ClaudeError as exc:
        return fail(exc.message, exc.status)
    except (TypeError, ValueError) as exc:
        return fail(f"Invalid request: {exc}", 400)

    return jsonify(result)


@app.get("/api/llm/models")
@require_token
def llm_models():
    """What this deployment will actually run, plus current rate-limit usage."""
    return jsonify({
        "models": claude.allowed_models(),
        "limits": {
            **limiter.snapshot(),
            "max_tokens": config.CLAUDE_MAX_TOKENS,
            "max_prompt_chars": config.MAX_PROMPT_CHARS,
        },
    })


@app.errorhandler(ProviderError)
def _provider_error(exc: ProviderError):
    return fail(exc.user_message, 502)


if __name__ == "__main__":
    config.ensure_dirs()
    app.run(debug=True, threaded=True, port=5000)
