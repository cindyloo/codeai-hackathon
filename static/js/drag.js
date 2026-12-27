// Pose the avatar by pulling on it: grab any part of the body and drag, and
// the joints above it turn, live, so that spot follows the pointer.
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
const IDENTITY = [0, 0, 0, 1];

/**
 * Let the figure in `viewport` be posed by dragging. `onPose(pose)` gets the
 * whole pose as it changes. Returns a function that turns it off again.
 */
export function startPoseDrag(viewport, onPose) {
  const { canvas, camera } = viewport;
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const plane = new THREE.Plane();
  const target = new THREE.Vector3();
  const spot = new THREE.Vector3();
  const joint = new THREE.Vector3();
  const swing = new THREE.Quaternion();
  let held = null;   // { bone, local, joints, pose, pointerId }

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
    if (!hit) return null;
    const names = new Map(Object.entries(viewport.bones).map(([name, node]) => [node, name]));
    let node = hit.object;
    if (node.isSkinnedMesh) node = heaviestBone(node, hit.face);
    // A joint the contract doesn't have (a chest, a fingertip) moves with
    // the one above it.
    while (node && !names.has(node)) node = node.parent;
    return node ? { bone: names.get(node), node, point: hit.point } : null;
  }

  function down(event) {
    if (held || event.button > 0) return;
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
    if (viewport.controls) viewport.controls.enabled = false;
    canvas.setPointerCapture?.(event.pointerId);
    canvas.style.cursor = "grabbing";
    event.preventDefault();
  }

  function move(event) {
    if (!held) {
      if (event.buttons) return;
      aim(event);
      canvas.style.cursor = pick() ? "grab" : "";
      return;
    }
    if (event.pointerId !== held.pointerId) return;
    aim(event);
    if (!raycaster.ray.intersectPlane(plane, target)) return;
    for (let round = 0; round < ROUNDS; round++) {
      for (const bone of held.joints) turnTowards(bone);
    }
    onPose(structuredClone(held.pose));
  }

  /** Swing one joint so the grabbed spot points at the target. */
  function turnTowards(bone) {
    viewport.bones[bone].getWorldPosition(joint);
    held.node.localToWorld(spot.copy(held.local)).sub(joint);
    const want = target.clone().sub(joint);
    if (spot.lengthSq() < 1e-8 || want.lengthSq() < 1e-8) return;
    swing.setFromUnitVectors(spot.normalize(), want.normalize());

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

/** The bone that moves a face of a skinned mesh the most. */
function heaviestBone(mesh, face) {
  const { skinIndex, skinWeight } = mesh.geometry.attributes;
  const total = new Map();
  for (const vertex of [face.a, face.b, face.c]) {
    for (let i = 0; i < 4; i++) {
      const index = skinIndex.getComponent(vertex, i);
      total.set(index, (total.get(index) || 0) + skinWeight.getComponent(vertex, i));
    }
  }
  const [index] = [...total].reduce((a, b) => (b[1] > a[1] ? b : a));
  return mesh.skeleton.bones[index];
}
