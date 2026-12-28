"""Real sketch-to-GLB rigging provider.

The remote service stays behind this adapter. Its temporary URLs are consumed
immediately and the resulting GLB bytes are returned through the normal Rig
contract, so browsers only ever request /api/avatars/<id>/glb from this app.
"""

from __future__ import annotations

import json
import logging
import struct
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, unquote, urljoin, urlsplit, urlunsplit
from urllib.request import Request, urlopen

import config
from providers.base import Progress, Rigger
from schemas import BONES, OPTIONAL_BONES, ProviderError, RebuildUnavailable, Rig

_JSON_CHUNK = b"JSON"
_log = logging.getLogger(__name__)
_MAX_JSON_BYTES = 2 * 1024 * 1024
_MAX_GLB_BYTES = 100 * 1024 * 1024
_PENDING_STATUSES = {
    "accepted", "created", "decimating", "downloading", "exporting_usdz",
    "finalizing", "in_progress", "inferring_skeleton", "injecting_keyframes",
    "meshy", "pending", "processing", "queued", "rigging", "rigging_blender",
    "running", "started", "uploading", "visualizing",
}
_SUCCESS_STATUSES = {"complete", "completed", "done", "ok", "success", "succeeded"}
_FAILED_STATUSES = {"cancelled", "canceled", "error", "failed", "failure"}
_HUMANOID_LABELS = {"biped", "human", "humanoid", "person"}
_ANIMAL_LABELS = {"animal", "dog", "cat", "quadruped"}
_VEHICLE_LABELS = {"car", "truck", "bike","automobile", "van"}
# seg_server files a walking broccoli or a tomato with legs under category
# "other" (food), but its rig_type still says it has a body we can rig.
_WALKING_RIG_TYPES = {"humanoid", "biped", "quadruped"}

# The rigging service uses semantic joint names but the Teach contract has its
# own stable vocabulary. Matching is normalized for case and separator style;
# values not listed here (notably root and chest) remain untouched.
_REMOTE_JOINT_ALIASES: dict[str, str] = {
    "joint_pelvis": "hips",
    "joint_hips": "hips",
    "joint_spine": "spine",
    "joint_neck": "neck",
    "joint_head": "head",

    "joint_left_shoulder": "L_shoulder",
    "joint_shoulder_left": "L_shoulder",
    "joint_l_shoulder": "L_shoulder",
    "joint_shoulder_l": "L_shoulder",
    "joint_left_elbow": "L_elbow",
    "joint_elbow_left": "L_elbow",
    "joint_l_elbow": "L_elbow",
    "joint_elbow_l": "L_elbow",
    "joint_left_hand": "L_hand",
    "joint_hand_left": "L_hand",
    "joint_l_hand": "L_hand",
    "joint_hand_l": "L_hand",

    "joint_right_shoulder": "R_shoulder",
    "joint_shoulder_right": "R_shoulder",
    "joint_r_shoulder": "R_shoulder",
    "joint_shoulder_r": "R_shoulder",
    "joint_right_elbow": "R_elbow",
    "joint_elbow_right": "R_elbow",
    "joint_r_elbow": "R_elbow",
    "joint_elbow_r": "R_elbow",
    "joint_right_hand": "R_hand",
    "joint_hand_right": "R_hand",
    "joint_r_hand": "R_hand",
    "joint_hand_r": "R_hand",

    "joint_left_hip": "L_hip",
    "joint_hip_left": "L_hip",
    "joint_l_hip": "L_hip",
    "joint_hip_l": "L_hip",
    "joint_left_knee": "L_knee",
    "joint_knee_left": "L_knee",
    "joint_l_knee": "L_knee",
    "joint_knee_l": "L_knee",
    "joint_left_foot": "L_foot",
    "joint_foot_left": "L_foot",
    "joint_l_foot": "L_foot",
    "joint_foot_l": "L_foot",

    "joint_right_hip": "R_hip",
    "joint_hip_right": "R_hip",
    "joint_r_hip": "R_hip",
    "joint_hip_r": "R_hip",
    "joint_right_knee": "R_knee",
    "joint_knee_right": "R_knee",
    "joint_r_knee": "R_knee",
    "joint_knee_r": "R_knee",
    "joint_right_foot": "R_foot",
    "joint_foot_right": "R_foot",
    "joint_r_foot": "R_foot",
    "joint_foot_r": "R_foot",

    # A fish's pectoral fins stick out sideways where arms would, so they
    # drive the arm bones: raising, swinging and flapping all read as fin
    # moves. Its dorsal fin has no contract bone and follows the body; its
    # tail is the contract's tail.
    "joint_fin_base_left": "L_shoulder",
    "joint_fin_left_base": "L_shoulder",
    "joint_left_fin_base": "L_shoulder",
    "joint_fin_tip_left": "L_elbow",
    "joint_fin_left_tip": "L_elbow",
    "joint_left_fin_tip": "L_elbow",
    "joint_fin_base_right": "R_shoulder",
    "joint_fin_right_base": "R_shoulder",
    "joint_right_fin_base": "R_shoulder",
    "joint_fin_tip_right": "R_elbow",
    "joint_fin_right_tip": "R_elbow",
    "joint_right_fin_tip": "R_elbow",

    # A bird's (or a bee's) wings are its arms: base, mid and tip are the
    # shoulder, elbow and hand, so the arm sliders raise and flap them.
    "joint_wing_base_left": "L_shoulder",
    "joint_wing_mid_left": "L_elbow",
    "joint_wing_tip_left": "L_hand",
    "joint_wing_base_right": "R_shoulder",
    "joint_wing_mid_right": "R_elbow",
    "joint_wing_tip_right": "R_hand",

    # A four-legged animal: its front legs drive the arm bones (hip, knee and
    # foot as shoulder, elbow and hand) and its back legs the leg bones, so
    # the arm sliders move the front legs and the leg sliders the back ones.
    "joint_front_hip_left": "L_shoulder",
    "joint_front_knee_left": "L_elbow",
    "joint_front_foot_left": "L_hand",
    "joint_front_hip_right": "R_shoulder",
    "joint_front_knee_right": "R_elbow",
    "joint_front_foot_right": "R_hand",
    "joint_rear_hip_left": "L_hip",
    "joint_rear_knee_left": "L_knee",
    "joint_rear_foot_left": "L_foot",
    "joint_rear_hip_right": "R_hip",
    "joint_rear_knee_right": "R_knee",
    "joint_rear_foot_right": "R_foot",

    # seg_server puts a wrist between elbow and hand, and an ankle between
    # knee and foot (add_wrists_ankles). Its hand joint is at the fingertips
    # and its foot joint mid-sole, so when there's a wrist, the wrist is
    # what our hand bone means (as in a Mixamo rig, whose Hand is at the
    # wrist) and turns the hand; the fingertip joint keeps its own name.
    # See _ENDS_BEHIND for that.
    "joint_wrist_left": "L_hand",
    "joint_wrist_right": "R_hand",
    "joint_ankle_left": "L_foot",
    "joint_ankle_right": "R_foot",
    "joint_front_ankle_left": "L_hand",
    "joint_front_ankle_right": "R_hand",
    "joint_rear_ankle_left": "L_foot",
    "joint_rear_ankle_right": "R_foot",

    # seg_server adds a tail to fish, birds and four-legged animals from the
    # mesh (add_tail).
    "joint_tail_base": "tail",
    "joint_tail": "tail",
    "joint_tail_tip": "tail_tip",
}


#: Contract bone -> the seg_server joints that, when present, take it over
#: from the joint the alias table would otherwise give it: a wrist from the
#: fingertip "hand", an ankle from the mid-sole "foot". A four-legged
#: animal's front ankles are its hand bones.
_ENDS_BEHIND: dict[str, frozenset[str]] = {
    "L_hand": frozenset({"joint_wrist_left", "joint_front_ankle_left"}),
    "R_hand": frozenset({"joint_wrist_right", "joint_front_ankle_right"}),
    "L_foot": frozenset({"joint_ankle_left", "joint_rear_ankle_left"}),
    "R_foot": frozenset({"joint_ankle_right", "joint_rear_ankle_right"}),
}


#: Words in the names of joints seg_server adds to stored joints after the
#: fact (add_tail, add_wrists_ankles), so an older cached rig may lack them.
_NEW_JOINT_WORDS = frozenset({"tail", "wrist", "ankle"})


def _may_lack_new_joints(names: set[str]) -> bool:
    """Whether a rig with these (normalised) joint names might be missing a
    tail, wrist or ankle seg_server would now add: no tail (it may be a fish,
    a bird or a horse), or an arm (leg) without its wrist (ankle)."""
    if not any("tail" in n for n in names):
        return True
    for chain in ("elbow_left", "elbow_right"):
        side = chain.rsplit("_", 1)[1]
        if f"joint_{chain}" in names and f"joint_wrist_{side}" not in names:
            return True
    for side in ("left", "right"):
        for leg in ("", "front_", "rear_"):
            if (f"joint_{leg}knee_{side}" in names
                    and f"joint_{leg}ankle_{side}" not in names):
                return True
    return False


def _glb_node_names(glb: bytes) -> list[str]:
    """Node names from a GLB's JSON chunk; empty if it can't be read."""
    try:
        length, kind = struct.unpack_from("<I4s", glb, 12)
        if kind != _JSON_CHUNK:
            return []
        document = json.loads(glb[20:20 + length].decode("utf-8"))
        return [n.get("name", "") for n in document.get("nodes", [])
                if isinstance(n, dict) and isinstance(n.get("name"), str)]
    except (struct.error, ValueError, UnicodeDecodeError, AttributeError):
        return []


#: asset.extras key for the seg_server classify_id a rig was built from.
SEG_SERVER_ID_KEY = "seg_server_id"


def _keep_remote_name(node: dict, name: str) -> None:
    """Remember a joint's seg_server name before it gets a contract name."""
    extras = node.setdefault("extras", {})
    if isinstance(extras, dict):
        extras.setdefault("remote_name", name)


def remote_joint_names(glb_bytes: bytes) -> dict[str, str]:
    """Skin joint name in this GLB -> its seg_server name.

    A joint renamed here recorded its seg_server name; one never renamed
    (joint_chest, a dorsal fin) still has it. Empty if the GLB can't be read.
    """
    try:
        length, kind = struct.unpack_from("<I4s", glb_bytes, 12)
        if kind != _JSON_CHUNK:
            return {}
        document = json.loads(glb_bytes[20:20 + length].decode("utf-8"))
    except (struct.error, ValueError, UnicodeDecodeError):
        return {}
    nodes = document.get("nodes") or []
    names: dict[str, str] = {}
    for skin in document.get("skins") or []:
        for index in skin.get("joints") or []:
            node = nodes[index] if isinstance(index, int) and 0 <= index < len(nodes) else {}
            name = node.get("name") if isinstance(node, dict) else None
            if not isinstance(name, str):
                continue
            extras = node.get("extras") if isinstance(node.get("extras"), dict) else {}
            remote = extras.get("remote_name")
            if isinstance(remote, str):
                names[name] = remote
            elif _normalise_joint_name(name).startswith("joint_"):
                names[name] = name
    return names


def seg_server_id(glb_bytes: bytes) -> str:
    """The seg_server classify_id a GLB was rigged from, or "" if unknown."""
    try:
        length, kind = struct.unpack_from("<I4s", glb_bytes, 12)
        if kind != _JSON_CHUNK:
            return ""
        document = json.loads(glb_bytes[20:20 + length].decode("utf-8"))
        value = document.get("asset", {}).get("extras", {}).get(SEG_SERVER_ID_KEY)
    except (struct.error, ValueError, UnicodeDecodeError, AttributeError):
        return ""
    return value if isinstance(value, str) else ""


class GlbError(ValueError):
    """The downloaded file is not a Teach-compatible binary glTF."""


def _normalise_joint_name(name: str) -> str:
    return name.strip().lower().replace("-", "_").replace(".", "_").replace(":", "_")


def rewrite_glb_joint_names(glb_bytes: bytes, *, verify: bool = True,
                            source_id: str | None = None) -> bytes:
    """Rename remote skin joints and verify the Teach bone contract.

    The arm bones (``OPTIONAL_BONES``) may be absent. With ``verify=False``
    the joints are only renamed, for a caller that validates separately.

    Each renamed joint keeps its seg_server name in ``extras.remote_name``,
    and ``source_id`` (the seg_server classify_id) goes in
    ``asset.extras.seg_server_id``: what moving a joint by hand needs to tell
    seg_server which joint of which record. Both ride along in any GLB
    exported from the avatar, so loading that file back keeps them.

    Only the JSON chunk is rebuilt. BIN and extension chunks are copied
    byte-for-byte and in their original order.
    """
    if len(glb_bytes) < 12:
        raise GlbError("file is shorter than a GLB header")

    magic, version, declared_length = struct.unpack_from("<4sII", glb_bytes)
    if magic != b"glTF" or version != 2:
        raise GlbError("file is not a version 2 binary glTF")
    if declared_length != len(glb_bytes):
        raise GlbError(
            f"GLB length header says {declared_length}, got {len(glb_bytes)} bytes")

    chunks: list[tuple[bytes, bytes]] = []
    json_index: int | None = None
    offset = 12
    while offset < len(glb_bytes):
        if offset + 8 > len(glb_bytes):
            raise GlbError("truncated GLB chunk header")
        chunk_length, chunk_type = struct.unpack_from("<I4s", glb_bytes, offset)
        start = offset + 8
        end = start + chunk_length
        if end > len(glb_bytes):
            raise GlbError("truncated GLB chunk data")
        if chunk_type == _JSON_CHUNK:
            if json_index is not None:
                raise GlbError("GLB contains more than one JSON chunk")
            json_index = len(chunks)
        chunks.append((chunk_type, glb_bytes[start:end]))
        offset = end

    if offset != len(glb_bytes) or json_index is None:
        raise GlbError("GLB has no valid JSON chunk")

    try:
        document = json.loads(
            chunks[json_index][1].rstrip(b" \t\r\n\x00").decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GlbError(f"invalid GLB JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise GlbError("GLB JSON root is not an object")

    nodes = document.get("nodes")
    skins = document.get("skins")
    if not isinstance(nodes, list) or not isinstance(skins, list) or not skins:
        raise GlbError("GLB does not contain a skinned skeleton")

    joint_indices: list[int] = []
    for skin_number, skin in enumerate(skins):
        joints = skin.get("joints") if isinstance(skin, dict) else None
        if not isinstance(joints, list):
            raise GlbError(f"skin {skin_number} has no joint list")
        for node_index in joints:
            if (not isinstance(node_index, int) or isinstance(node_index, bool)
                    or not 0 <= node_index < len(nodes)):
                raise GlbError(
                    f"skin {skin_number} references invalid joint {node_index!r}")
            joint_indices.append(node_index)

    present = {_normalise_joint_name(nodes[i]["name"]) for i in joint_indices
               if isinstance(nodes[i], dict) and isinstance(nodes[i].get("name"), str)}
    for node_index in set(joint_indices):
        node = nodes[node_index]
        if not isinstance(node, dict):
            raise GlbError(f"joint node {node_index} is not an object")
        name = node.get("name")
        if isinstance(name, str):
            normalised = _normalise_joint_name(name)
            replacement = _REMOTE_JOINT_ALIASES.get(normalised)
            # A wrist (ankle) is the hand (foot) bone; the fingertip (sole)
            # joint past it stays as seg_server named it.
            behind = _ENDS_BEHIND.get(replacement or "", frozenset())
            if behind & present and normalised not in behind:
                replacement = None
            if replacement:
                _keep_remote_name(node, name)
                node["name"] = replacement

    # seg_server's flying skeleton has no pelvis: its body, legs and wings
    # hang off joint_root, which then is the hips.
    names = {nodes[i].get("name") for i in joint_indices}
    if "hips" not in names:
        for node_index in joint_indices:
            name = nodes[node_index].get("name")
            if isinstance(name, str) and _normalise_joint_name(name) == "joint_root":
                _keep_remote_name(nodes[node_index], name)
                nodes[node_index]["name"] = "hips"
                break

    contract_nodes: dict[str, list[int]] = {bone: [] for bone in BONES}
    for node_index in joint_indices:
        name = nodes[node_index].get("name")
        if name in contract_nodes:
            contract_nodes[name].append(node_index)

    duplicates = {
        bone: indices for bone, indices in contract_nodes.items()
        if len(indices) > 1
    }
    missing = [bone for bone, indices in contract_nodes.items()
               if not indices and bone not in OPTIONAL_BONES]
    if verify and duplicates:
        names = ", ".join(sorted(duplicates))
        raise GlbError(f"skin has duplicate contract bones: {names}")
    if verify and missing:
        raise GlbError(f"skin is missing contract bones: {', '.join(missing)}")

    if source_id:
        document.setdefault("asset", {}).setdefault("extras", {})[
            SEG_SERVER_ID_KEY] = source_id

    json_payload = json.dumps(
        document, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    json_payload += b" " * (-len(json_payload) % 4)
    chunks[json_index] = (_JSON_CHUNK, json_payload)

    body = bytearray()
    for chunk_type, payload in chunks:
        body.extend(struct.pack("<I4s", len(payload), chunk_type))
        body.extend(payload)
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + bytes(body)


class RealRigger(Rigger):
    def __init__(
        self,
        service_url: str | None = None,
        timeout: float | None = None,
        poll_interval: float | None = None,
        *,
        opener: Callable[..., Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.service_url = (
            config.RIGGING_SERVICE_URL if service_url is None else service_url
        ).strip().rstrip("/")
        self.timeout = (
            config.RIGGING_SERVICE_TIMEOUT if timeout is None else float(timeout)
        )
        self.poll_interval = (
            config.RIGGING_POLL_INTERVAL
            if poll_interval is None else float(poll_interval)
        )
        self._open = opener or urlopen
        self._clock = clock
        self._sleep = sleep

    def rig(self, image_bytes: bytes, mime: str, progress: Progress) -> Rig:
        if not image_bytes:
            raise ProviderError(
                "I didn't get a drawing. Try sketching something first!",
                detail="empty image payload")
        deadline = self._start()

        progress(0.03, "Looking at your drawing...")
        classification = self._request_json(
            "POST", "/classify", deadline,
            raw_body=image_bytes, content_type=mime)
        encoded_id = self._accepted_classify_id(classification)
        classify_query = f"classify_id={encoded_id}"

        cached = self._cached_rig(encoded_id, deadline, progress)
        if cached is not None:
            return self._named(cached, classification)

        progress(0.14, "Posing your character for its new skeleton...")
        augmentation = self._request_json(
            "POST", f"/augment_image?{classify_query}", deadline)
        image_a_url = self._find_value(augmentation, "image_a_url")
        image_b_url = self._find_value(augmentation, "image_b_url")
        if not all(
            isinstance(url, str) and url.strip()
            for url in (image_a_url, image_b_url)
        ):
            raise ProviderError(
                "The avatar builder sent back an incomplete pose. Try again?",
                detail=(
                    "augment_image response had invalid image URLs: "
                    f"{augmentation!r}"
                ),
            )

        progress(0.22, "Choosing the first pose...")
        confirmation = self._request_json(
            "POST",
            f"/augment_image/confirm?{classify_query}&choice=a",
            deadline,
        )
        choice = self._find_value(confirmation, "choice")
        if not isinstance(choice, str) or choice.strip().lower() != "a":
            raise ProviderError(
                "The avatar builder couldn't choose a pose. Try again?",
                detail=f"augment_image confirmation was incomplete: {confirmation!r}",
            )

        progress(0.25, "Turning your drawing into a 3D shape...")
        mesh_task = self._request_json(
            "POST", f"/mesh?{classify_query}", deadline)
        mesh_url = self._await_url(
            "mesh", mesh_task, deadline, progress,
            progress_range=(0.26, 0.52),
            url_keys=(
                "mesh_url", "model_url", "glb_url", "download_url",
                "result_url", "output_url", "file_url", "url",
            ),
            message="Building the 3D shape...")

        return self._named(
            self._joints_and_rig(classify_query, deadline, progress), classification)

    def rig_glb(self, glb_bytes: bytes, progress: Progress) -> Rig:
        """Rig an uploaded GLB that has a mesh but no skeleton.

        seg_server's /mesh/upload stores the GLB as the record's mesh and
        renders a front view of it as the image /classify would have stored,
        so from there joints and rigging run exactly as for a drawing.
        """
        if not glb_bytes:
            raise ProviderError("That GLB was empty.", detail="empty GLB payload")
        deadline = self._start()

        progress(0.05, "Looking at your model...")
        classification = self._request_json(
            "POST", "/mesh/upload", deadline,
            raw_body=glb_bytes, content_type="model/gltf-binary")
        encoded_id = self._accepted_classify_id(classification)

        cached = self._cached_rig(encoded_id, deadline, progress)
        if cached is not None:
            return self._named(cached, classification)
        return self._named(self._joints_and_rig(
            f"classify_id={encoded_id}", deadline, progress), classification)

    def _named(self, rig: Rig, classification: dict[str, Any]) -> Rig:
        """The rig, with what seg_server saw in the drawing."""
        seen = self._find_value(classification, "object_type")
        return replace(rig, subject=seen if isinstance(seen, str) else "")

    def _start(self) -> float:
        """Check the service is configured; return the overall deadline."""
        if not self.service_url:
            raise ProviderError(
                "The avatar builder isn't ready right now. Ask a grown-up to check it.",
                detail="RIGGING_SERVICE_URL is not configured")
        if self.timeout <= 0:
            raise ProviderError(
                "Your avatar took too long to build. Try again?",
                detail=f"invalid rigging timeout: {self.timeout}")
        return self._clock() + self.timeout

    def _accepted_classify_id(self, classification: dict[str, Any]) -> str:
        """Refuse unsupported subjects; return the URL-encoded classify_id."""
        label = self._classification_label(classification)
        rig_type = self._find_value(classification, "rig_type")
        walks = (isinstance(rig_type, str)
                 and rig_type.strip().lower() in _WALKING_RIG_TYPES)
        if (not walks and label not in _HUMANOID_LABELS
                and label not in _ANIMAL_LABELS and label not in _VEHICLE_LABELS):
            raise ProviderError(
                "I can only wake up drawings of people, animals, and vehicles right now. Try drawing "
                "a person, animal with a head, two arms, and two legs. Or, draw a car from the side",
                detail=f"unrecognized classification: {label!r}")

        classify_id = self._find_value(classification, "classify_id")
        if not isinstance(classify_id, (str, int)) or isinstance(classify_id, bool):
            raise ProviderError(
                "I couldn't understand the avatar builder. Try again?",
                detail=f"classify response had no classify_id: {classification!r}")
        return quote(str(classify_id), safe="")

    def _cached_rig(self, encoded_id: str, deadline: float,
                    progress: Progress) -> Rig | None:
        progress(0.10, "Checking for an avatar we already built...")
        # This service currently raises 500 when the optional cached file does
        # not exist. Continue through the normal build path for either response.
        cached = self._request_bytes(
            "GET", f"/results/{encoded_id}/{encoded_id}_rigged.glb",
            deadline, _MAX_GLB_BYTES, missing_statuses=(404, 500))
        if cached is not None:
            cached = self._with_new_joints(encoded_id, cached, deadline, progress)
            progress(0.94, "Bringing your avatar home...")
            rig = self._make_rig(cached, encoded_id)
            progress(0.99, "Your avatar is ready!")
            return rig

        return None

    def _with_new_joints(self, encoded_id: str, cached: bytes, deadline: float,
                         progress: Progress) -> bytes:
        """A cached rig made before seg_server added tails, wrists and
        ankles, re-rigged with them.

        Asks for the stored joints with cached_only, which never runs the
        vision model: seg_server adds an animal's tail, and a wrist
        and ankle to each arm and leg, to the stored joints on that call and
        marks the rig stale. If the joints now have one the cached rig
        lacks, /rig rebuilds it in Blender. A rig that can't be missing any
        (it has its tail and every limb its wrist or ankle) isn't asked
        about. Anything else, or any failure here, keeps the cached rig —
        this is an upgrade, never a reason not to load an avatar.
        """
        have = {_normalise_joint_name(n) for n in _glb_node_names(cached)}
        if not _may_lack_new_joints(have):
            return cached
        try:
            raw = self._request_bytes(
                "POST", f"/infer_joints?classify_id={encoded_id}&cached_only=true",
                deadline, _MAX_JSON_BYTES, headers={"Accept": "application/json"},
                missing_statuses=(404,))
            if raw is None:
                return cached
            hints = json.loads(raw.decode("utf-8")).get("joint_hints") or []
            added = {_normalise_joint_name(str(h.get("name", "")))
                     for h in hints if isinstance(h, dict)} - have
            added = {n for n in added if _NEW_JOINT_WORDS & set(n.split("_"))}
            if not added:
                return cached
            progress(0.30, "Giving your avatar a tail..."
                     if any("tail" in n for n in added)
                     else "Giving your avatar wrists and ankles...")
            return self._rig_and_download(
                f"classify_id={encoded_id}", deadline, progress)
        except (ProviderError, ValueError, UnicodeDecodeError) as exc:
            _log.warning("kept the cached rig for %s; joint upgrade failed: %s",
                         encoded_id, getattr(exc, "detail", "") or exc)
            return cached

    def _joints_and_rig(self, classify_query: str, deadline: float,
                        progress: Progress) -> Rig:
        progress(0.57, "Finding the head, arms and legs...")
        joint_response = self._request_json(
            "POST", f"/infer_joints?{classify_query}", deadline)
        joints = self._find_value(
            joint_response, "joint_hints", "joints", "joint_positions",
            "joint_data", "skeleton")
        if joints is None:
            result = joint_response.get("result")
            if isinstance(result, (dict, list, str)):
                joints = result
        if joints is None:
            raise ProviderError(
                "I couldn't find all the joints in that avatar. Try a clearer drawing?",
                detail=f"infer_joints response had no joints: {joint_response!r}")

        rig = self._make_rig(self._rig_and_download(classify_query, deadline, progress),
                             classify_query.split("=", 1)[1])
        progress(0.99, "Your avatar is ready!")
        return rig

    def _rig_and_download(self, classify_query: str, deadline: float,
                          progress: Progress) -> bytes:
        """POST /rig, wait for it, and download the rigged GLB."""
        progress(0.68, "Connecting the joints...")
        rig_task = self._request_json(
            "POST", f"/rig?{classify_query}", deadline)
        glb_url = self._await_url(
            "rig", rig_task, deadline, progress,
            progress_range=(0.70, 0.90),
            url_keys=(
                "rigged_url", "rigged_glb_url", "rigged_model_url", "rigged_mesh_url",
                "glb_url", "download_url", "result_url", "output_url",
                "file_url", "url",
            ),
            message="Connecting the skeleton...")

        progress(0.94, "Bringing your avatar home...")
        return self._request_bytes("GET", glb_url, deadline, _MAX_GLB_BYTES)

    @staticmethod
    def _make_rig(downloaded: bytes, encoded_id: str) -> Rig:
        source_id = unquote(encoded_id)
        try:
            glb_bytes = rewrite_glb_joint_names(downloaded, source_id=source_id)
        except GlbError as exc:
            raise ProviderError(
                "The avatar came back muddled. Try that drawing again?",
                detail=f"invalid rigged GLB: {exc}") from exc

        return Rig(
            format="glb",
            skeleton=list(BONES),
            glb_bytes=glb_bytes,
            notes="I found a person and built a movable 3D avatar.",
            source_id=source_id,
        )

    def move_joints(self, source_id: str, positions: dict[str, list[float]],
                    progress: Progress, *, undo: bool = False) -> Rig:
        """Move joints of the rig seg_server built for `source_id`, re-rig.

        `positions` maps seg_server joint names to [x, y, z] in the rigged
        model's space. seg_server stores them (/joints/move) and rebuilds the
        rig from them; with `undo`, it puts the joints before the last move
        back instead.
        """
        deadline = self._start()
        encoded_id = quote(source_id, safe="")
        progress(0.05, "Putting the joints back..." if undo else "Moving the joints...")
        path = f"/joints/move?classify_id={encoded_id}" + ("&undo=true" if undo else "")
        body = None if undo else json.dumps(
            {"positions": positions}, separators=(",", ":")).encode("utf-8")
        # 404: a seg_server without /joints/move (older than the commit that
        # added it), or one that no longer has this record (a redeploy wiped
        # its results). Either way it can't rebuild, so say so distinctly.
        answer = self._request_bytes(
            "POST", path, deadline, _MAX_JSON_BYTES, body=body,
            headers={"Accept": "application/json",
                     **({} if body is None else {"Content-Type": "application/json"})},
            missing_statuses=(404,))
        if answer is None:
            _log.warning("POST %s: 404, can't rebuild around moved joints", path)
            raise RebuildUnavailable(
                "The avatar builder can't rebuild this skeleton right now.",
                detail=f"POST {path} returned HTTP 404: seg_server has no "
                       f"/joints/move route or no record {source_id!r}")
        # force: the stored rig is the one with the joints where they were.
        downloaded = self._rig_and_download(
            f"classify_id={encoded_id}&force=true", deadline, progress)
        rig = self._make_rig(downloaded, encoded_id)
        progress(0.99, "Your avatar's joints are moved!")
        return rig

    def to_usdz(self, glb_bytes: bytes, progress: Progress) -> bytes:
        """seg_server converts it in Blender (POST /convert_to_usdz)."""
        deadline = self._start()
        progress(0.2, "Packing your model and its moves...")
        usdz = self._request_bytes(
            "POST", "/convert_to_usdz", deadline, _MAX_GLB_BYTES, body=glb_bytes,
            headers={"Accept": "model/vnd.usdz+zip",
                     "Content-Type": "model/gltf-binary"})
        if usdz[:4] != b"PK\x03\x04":   # a USDZ is a zip
            raise ProviderError(
                "The avatar builder sent back something that isn't a USDZ. Try again?",
                detail=f"POST /convert_to_usdz returned {usdz[:80]!r}")
        return usdz

    def _classification_label(self, response: dict[str, Any]) -> str:
        humanoid = self._find_value(response, "is_humanoid", "humanoid")
        if isinstance(humanoid, bool):
            return "humanoid" if humanoid else "not_humanoid"
        value = self._find_value(
            response, "classification", "class", "category", "label", "object_type")
        if value is None and isinstance(response.get("result"), str):
            value = response["result"]
        if not isinstance(value, str):
            raise ProviderError(
                "I couldn't understand that drawing. Try one with clearer lines?",
                detail=f"classify response had no label: {response!r}")
        return value.strip().lower().replace("-", "_").replace(" ", "_")

    def _await_url(
        self,
        kind: str,
        response: dict[str, Any],
        deadline: float,
        progress: Progress,
        *,
        progress_range: tuple[float, float],
        url_keys: tuple[str, ...],
        message: str,
    ) -> str:
        task = response
        poll_number = 0
        active_poll_url: str | None = None
        while True:
            url = self._find_value(task, *url_keys)
            if url is None and isinstance(task.get("result"), str):
                url = task["result"]
            if isinstance(url, str) and url.strip():
                return self._service_url(url)

            status_value = self._find_value(task, "status", "state")
            status = (
                str(status_value).strip().lower().replace("-", "_").replace(" ", "_")
                if status_value is not None else ""
            )
            if status in _FAILED_STATUSES:
                reason = self._find_value(
                    task, "error", "detail", "message", "reason")
                raise ProviderError(
                    "I couldn't finish building that avatar. Try the drawing again?",
                    detail=f"{kind} task failed ({status}): {reason!r}")
            if status in _SUCCESS_STATUSES:
                raise ProviderError(
                    "The avatar builder sent back an incomplete result. Try again?",
                    detail=f"{kind} task completed without a download URL: {task!r}")
            if status and status not in _PENDING_STATUSES:
                raise ProviderError(
                    "I couldn't understand the avatar builder. Try again?",
                    detail=f"{kind} task returned unknown status {status!r}: {task!r}")

            poll_url = self._find_value(
                task, "status_url", "poll_url", "task_url", "status_endpoint")
            task_id = self._find_value(
                task, "task_id", "job_id", "request_id", "id")
            if not isinstance(poll_url, str) or not poll_url.strip():
                if isinstance(task_id, (str, int)) and not isinstance(task_id, bool):
                    poll_url = f"/{kind}/status/{quote(str(task_id), safe='')}"
                elif active_poll_url:
                    poll_url = active_poll_url
                else:
                    raise ProviderError(
                        "The avatar builder sent back an incomplete result. Try again?",
                        detail=f"{kind} response had no URL or task id: {task!r}")
            active_poll_url = poll_url

            self._sleep_for_poll(deadline)
            poll_number += 1
            start, end = progress_range
            remote_progress = self._find_value(task, "progress", "percent")
            if isinstance(remote_progress, (int, float)):
                fraction = start + (end - start) * max(
                    0.0, min(100.0, float(remote_progress))) / 100
            else:
                fraction = min(
                    end, start + (end - start) * (1 - 0.72 ** poll_number))
            progress(fraction, message)
            task = self._request_json("GET", active_poll_url, deadline)

    def _sleep_for_poll(self, deadline: float) -> None:
        remaining = self._remaining(deadline)
        delay = min(max(0.0, self.poll_interval), remaining)
        if delay:
            self._sleep(delay)
        self._remaining(deadline)

    def _request_json(
        self,
        method: str,
        path_or_url: str,
        deadline: float,
        *,
        json_body: dict[str, Any] | None = None,
        raw_body: bytes | None = None,
        content_type: str | None = None,
    ) -> dict[str, Any]:
        headers = {"Accept": "application/json"}
        body = None
        if json_body is not None:
            body = json.dumps(json_body, separators=(",", ":")).encode("utf-8")
            headers["Content-Type"] = "application/json"
        elif raw_body is not None:
            body = raw_body
            headers["Content-Type"] = content_type or "application/octet-stream"

        raw = self._request_bytes(
            method, path_or_url, deadline, _MAX_JSON_BYTES,
            body=body, headers=headers)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderError(
                "I couldn't understand the avatar builder. Try again?",
                detail=f"{method} {path_or_url} returned malformed JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ProviderError(
                "I couldn't understand the avatar builder. Try again?",
                detail=f"{method} {path_or_url} returned {type(data).__name__}, not object")
        return data

    def _request_bytes(
        self,
        method: str,
        path_or_url: str,
        deadline: float,
        limit: int,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        missing_statuses: tuple[int, ...] = (),
    ) -> bytes | None:
        request_headers = {
            "User-Agent": "CodeAI-Avatar-Rigger/1.0",
            "ngrok-skip-browser-warning": "true",
            **(headers or {}),
        }
        url = self._service_url(path_or_url)
        request = Request(
            url, data=body, headers=request_headers, method=method.upper())
        try:
            with self._open(request, timeout=self._remaining(deadline)) as response:
                data = response.read(limit + 1)
        except ProviderError:
            raise
        except HTTPError as exc:
            if exc.code in missing_statuses:
                return None
            try:
                detail = exc.read(4096).decode("utf-8", "replace")
            except Exception:  # noqa: BLE001 - preserve the original HTTP error
                detail = ""
            raise ProviderError(
                "The avatar builder couldn't finish that request. Try again?",
                detail=f"{method} {url} returned HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise ProviderError(
                "I couldn't reach the avatar builder. Try again?",
                detail=f"{method} {url} failed: {type(exc).__name__}: {exc}") from exc

        if len(data) > limit:
            raise ProviderError(
                "The avatar builder sent back a file that was too big. Try again?",
                detail=f"{method} {url} exceeded {limit} bytes")
        return data

    def _service_url(self, value: str) -> str:
        value = value.strip()
        parsed = urlsplit(value)
        base = urlsplit(self.service_url)
        if parsed.scheme == "http":
            # The remote worker often reports its internal HTTP origin. Route
            # the path back through the configured public HTTPS tunnel.
            return urlunsplit((
                base.scheme, base.netloc, parsed.path, parsed.query, parsed.fragment))
        if parsed.scheme:
            return value
        return urljoin(f"{self.service_url}/", value.lstrip("/"))

    def _remaining(self, deadline: float) -> float:
        remaining = deadline - self._clock()
        if remaining <= 0:
            raise ProviderError(
                "Your avatar took too long to build. Try again?",
                detail=f"rigging service exceeded {self.timeout:.3f}s deadline")
        return remaining

    @staticmethod
    def _find_value(data: Any, *keys: str) -> Any:
        if not isinstance(data, dict):
            return None
        for key in keys:
            if key in data and data[key] is not None:
                return data[key]
        for value in data.values():
            if isinstance(value, dict):
                found = RealRigger._find_value(value, *keys)
                if found is not None:
                    return found
        return None
