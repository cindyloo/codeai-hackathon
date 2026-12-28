// Pose the avatar by pulling on it: hold Shift, grab any part of the body and
// drag, and the joints above it turn, live, so that spot follows the pointer.
// Without Shift a drag turns the whole model, wherever it starts.
//
// This is inverse kinematics by cyclic coordinate descent: for each joint of
// the grabbed limb in turn, from the grabbed end up, swing it so the grabbed
// spot points at the pointer. A few rounds of that per pointer event is
// enough. Nothing stops a joint bending the wrong way: odd is welcome here.

import * as THREE from "three";

/**
 * The joints that answer when a part is pulled, nearest first. A hand moves by
 * its elbow and shoulder; pulling the head bends the neck and back too.
 * Hands and feet themselves only turn with their sliders, so they stay put
 * at the end of the limb.
 */
const LIMB = (side, a, b, c) => ({
  [`${side}_${a}`]: [`${side}_${a}`],
  [`${side}_${b}`]: [`${side}_${b}`, `${side}_${a}`],
  [`${side}_${c}`]: [`${side}_${b}`, `${side}_${a}`],
});
const PULLS = {
  hips: ["hips"], spine: ["spine"], neck: ["neck", "spine"],
  head: ["head", "neck", "spine"],
  tail: ["tail"], tail_tip: ["tail_tip", "tail"],
  ...LIMB("L", "shoulder", "elbow", "hand"), ...LIMB("R", "shoulder", "elbow", "hand"),
  ...LIMB("L", "hip", "knee", "foot"), ...LIMB("R", "hip", "knee", "foot"),
};
const ROUNDS = 8;
/** How much of the skin a limb must move to be grabbed ahead of the body. */
const LIMB_SHARE = 0.25;
/** The joints out along a limb: grabbing close to one grabs it. */
const LIMB_ENDS = ["elbow", "hand", "knee", "foot"].flatMap((j) => [`L_${j}`, `R_${j}`]);
/** How close, as a share of the picture's height. */
const REACH = 0.06;
/** A limb straighter than this (radians) can't fold; bend it this much first. */
const STRAIGHT = 0.12;
const IDENTITY = [0, 0, 0, 1];

/**
 * Let the figure in `viewport` be posed by dragging. `onPose(pose)` gets the
 * whole pose as it changes, `onGrab(pose)` the one a pull starts from, and
 * `onRelease()` is called when it ends. A finger has no Shift key: `touchPulls()` says
 * whether one on the body pulls it. Returns a function that turns it off again.
 */
export function startPoseDrag(viewport, onPose, touchPulls = () => false,
                              { onGrab, onRelease } = {}) {
  const { canvas, camera } = viewport;
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const plane = new THREE.Plane();
  const target = new THREE.Vector3();
  const spot = new THREE.Vector3();
  const joint = new THREE.Vector3();
  const swing = new THREE.Quaternion();
  let held = null;   // { bone, local, joints, pose, pointerId }

  const pulls = (event) => event.shiftKey
    || (event.pointerType === "touch" && touchPulls());

  function aim(event) {
    const rect = canvas.getBoundingClientRect();
    pointer.set(((event.clientX - rect.left) / rect.width) * 2 - 1,
                -((event.clientY - rect.top) / rect.height) * 2 + 1);
    raycaster.setFromCamera(pointer, camera);
  }

  /** The contract bone whose part of the body is under the pointer. */
  function pick() {
    const figure = viewport.figure;
    if (!figure) return null;
    figure.updateMatrixWorld(true);
    figure.traverse((node) => {
      // Cached from an earlier pose; a raised arm would be outside it.
      if (node.isSkinnedMesh) { node.boundingSphere = null; node.boundingBox = null; }
    });
    const [hit] = raycaster.intersectObject(figure, true);
    if (!hit) return nearLimb();   // just off a thin arm or a small foot
    const names = new Map(Object.entries(viewport.bones).map(([name, node]) => [node, name]));
    // A joint the contract doesn't have (a chest, a fingertip) moves with
    // the one above it.
    const known = (node) => {
      while (node && !names.has(node)) node = node.parent;
      return node && names.get(node);
    };
    const bone = hit.object.isSkinnedMesh
      ? grabbedBone(hit.object, hit.face, known) : known(hit.object);
    if (!bone) return null;
    // A stubby leg can be skinned mostly to the body, or to its hip.
    const near = /^(hips|spine|[LR]_(hip|shoulder))$/.test(bone) && nearLimb(hit.point, bone);
    return near || { bone, node: viewport.bones[bone], point: hit.point };
  }

  /**
   * The limb joint close to the pointer, to pull by the joint itself. Given
   * where the body was hit, only a joint near there: not one behind it, nor
   * another limb's when `bone` is already part of one.
   */
  function nearLimb(at = null, bone = "") {
    const aspect = canvas.clientWidth / canvas.clientHeight || 1;
    const height = new THREE.Box3().setFromObject(viewport.figure).getSize(new THREE.Vector3()).y;
    let best = null;
    let closest = REACH * 2;   // the picture is 2 tall in these units
    for (const name of LIMB_ENDS) {
      const node = viewport.bones[name];
      if (!node || (/^[LR]_/.test(bone) && !PULLS[name].includes(bone))) continue;
      const point = node.getWorldPosition(new THREE.Vector3());
      if (at && point.distanceTo(at) > 0.25 * height) continue;
      const seen = point.clone().project(camera);
      const away = Math.hypot((seen.x - pointer.x) * aspect, seen.y - pointer.y);
      if (away < closest) { closest = away; best = { bone: name, node, point }; }
    }
    return best;
  }

  function down(event) {
    if (held || event.button > 0 || !pulls(event)) return;
    aim(event);
    const found = pick();
    if (!found) return;   // the background: turn the model
    const pose = Object.fromEntries(Object.keys(viewport.boneTree).map(
      (b) => [b, [...(viewport.currentPose?.[b] || IDENTITY)]]));
    if (viewport.clip) {
      const stretch = viewport.currentStretch || 0;
      viewport.playClip(null);
      viewport.setStretch(stretch);
      viewport.applyPose(pose);
    }
    held = {
      node: found.node, pose, pointerId: event.pointerId,
      local: found.node.worldToLocal(found.point.clone()),
      joints: PULLS[found.bone].filter((b) => viewport.bones[b]),
    };
    // Move in the plane facing the camera, through the grabbed spot.
    plane.setFromNormalAndCoplanarPoint(
      camera.getWorldDirection(new THREE.Vector3()), found.point);
    // A joint grabbed from beside it keeps that gap, rather than jumping.
    if (raycaster.ray.intersectPlane(plane, target)) held.gap = found.point.clone().sub(target);
    if (viewport.controls) viewport.controls.enabled = false;
    canvas.setPointerCapture?.(event.pointerId);
    canvas.style.cursor = "grabbing";
    event.preventDefault();
    onGrab?.(structuredClone(pose));
  }

  function move(event) {
    if (!held) {
      if (event.buttons) return;
      if (event.shiftKey) aim(event);
      canvas.style.cursor = event.shiftKey && pick() ? "grab" : "";
      return;
    }
    if (event.pointerId !== held.pointerId) return;
    aim(event);
    if (!raycaster.ray.intersectPlane(plane, target)) return;
    if (held.gap) target.add(held.gap);
    unlock();
    for (let round = 0; round < ROUNDS; round++) {
      for (const bone of held.joints) turnTowards(bone);
    }
    onPose(structuredClone(held.pose));
  }

  /**
   * A dead straight limb pulled towards its own shoulder or hip already
   * points the right way at every joint, so nothing would turn. Bend its
   * middle a little, to give it somewhere to fold.
   */
  function unlock() {
    const [middle, top] = held.joints;
    if (!/_(knee|elbow)$/.test(middle) || !top) return;
    const from = viewport.bones[top].getWorldPosition(new THREE.Vector3());
    const mid = viewport.bones[middle].getWorldPosition(joint).clone();
    const upper = mid.clone().sub(from);
    const lower = held.node.localToWorld(spot.copy(held.local)).clone().sub(mid);
    const want = target.clone().sub(from);
    if (lower.length() < 1e-4 || upper.length() < 1e-4
        || upper.angleTo(lower) > STRAIGHT || upper.angleTo(want) > STRAIGHT
        || want.length() > 0.98 * (upper.length() + lower.length())) return;
    const axis = middle.endsWith("knee")
      ? new THREE.Vector3(1, 0, 0) : camera.getWorldDirection(new THREE.Vector3());
    swing.setFromAxisAngle(axis, 2 * STRAIGHT);
    turn(middle);
  }

  /** Swing one joint so the grabbed spot points at the target. */
  function turnTowards(bone) {
    viewport.bones[bone].getWorldPosition(joint);
    held.node.localToWorld(spot.copy(held.local)).sub(joint);
    const want = target.clone().sub(joint);
    if (spot.lengthSq() < 1e-8 || want.lengthSq() < 1e-8) return;
    swing.setFromUnitVectors(spot.normalize(), want.normalize());
    turn(bone);
  }

  /** Turn one joint by `swing`, and the figure with it. */
  function turn(bone) {
    // The swing is in world space; a pose is relative to the parent bone.
    const { parent } = viewport.boneTree[bone];
    const above = parent ? worldTurn(parent) : new THREE.Quaternion();
    const local = new THREE.Quaternion(...held.pose[bone]);
    held.pose[bone] = above.clone().invert().multiply(swing).multiply(above)
      .multiply(local).normalize().toArray();
    viewport.applyPose(held.pose);
    viewport.figure.updateMatrixWorld(true);
  }

  function worldTurn(bone) {
    const own = new THREE.Quaternion(...held.pose[bone]);
    const { parent } = viewport.boneTree[bone];
    return parent ? worldTurn(parent).multiply(own) : own;
  }

  function up(event) {
    if (!held || event.pointerId !== held.pointerId) return;
    held = null;
    if (viewport.controls) viewport.controls.enabled = true;
    canvas.style.cursor = "";
    onRelease?.();
  }

  // Captured, so a grab is seen before the camera controls start a turn.
  canvas.addEventListener("pointerdown", down, { capture: true });
  canvas.addEventListener("pointermove", move);
  window.addEventListener("pointerup", up);
  window.addEventListener("pointercancel", up);
  return () => {
    if (held && viewport.controls) viewport.controls.enabled = true;
    held = null;
    canvas.style.cursor = "";
    canvas.removeEventListener("pointerdown", down, { capture: true });
    canvas.removeEventListener("pointermove", move);
    window.removeEventListener("pointerup", up);
    window.removeEventListener("pointercancel", up);
  };
}

/**
 * The contract bone to pull when a face of a skinned mesh is grabbed: the one
 * that moves it most. But where a limb meets the body the skin is shared, and
 * someone grabbing there wants the leg, not the whole body tipped over: so a
 * limb with a fair share of it wins over the hips or back.
 */
function grabbedBone(mesh, face, known) {
  const { skinIndex, skinWeight } = mesh.geometry.attributes;
  const total = new Map();
  let all = 0;
  for (const vertex of [face.a, face.b, face.c]) {
    for (let i = 0; i < 4; i++) {
      const weight = skinWeight.getComponent(vertex, i);
      const bone = known(mesh.skeleton.bones[skinIndex.getComponent(vertex, i)]);
      if (!bone || !weight) continue;
      total.set(bone, (total.get(bone) || 0) + weight);
      all += weight;
    }
  }
  const ranked = [...total].sort((a, b) => b[1] - a[1]);
  if (!ranked.length) return null;
  const [most] = ranked[0];
  if (most !== "hips" && most !== "spine") return most;
  const limb = ranked.find(([bone, weight]) => /^[LR]_/.test(bone) && weight >= LIMB_SHARE * all);
  return limb ? limb[0] : most;
}
