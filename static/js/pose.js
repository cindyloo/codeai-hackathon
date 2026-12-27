// Pose/clip maths shared by the viewport and the training screen.
// Mirrors the server-side helpers in rewards.py — keep the two in step.

import * as THREE from "three";

const _a = new THREE.Quaternion();
const _b = new THREE.Quaternion();
const _out = new THREE.Quaternion();

const IDENTITY = [0, 0, 0, 1];

/** Seconds between poses when a sequence of them plays as a move. */
export const POSE_SECONDS = 0.8;

/**
 * Poses in order -> keyframes, one every POSE_SECONDS. Two or more end on the
 * first pose again so the loop doesn't snap back; a single pose stays a
 * single keyframe, which plays as T-pose -> pose -> T-pose.
 *
 * `stretches`, if given, is one squash/stretch amount per pose (see
 * Keyframe.stretch in schemas.py); zero is left out of the keyframe.
 */
export function sequenceKeyframes(poses, stretches = []) {
  const frames = poses.map((pose, i) => {
    const frame = { t: i * POSE_SECONDS, pose };
    if (stretches[i]) frame.stretch = stretches[i];
    return frame;
  });
  if (frames.length > 1) {
    frames.push({ ...frames[0], t: frames.length * POSE_SECONDS });
  }
  return frames;
}

/**
 * A clip that visibly moves. A single pose (what training saves) is one
 * keyframe, which samples to a statue; play it as rest -> pose -> hold ->
 * rest instead, on a loop: `restPose` is the avatar's resting pose (the
 * T-pose without one). Timing matches ANIMATION_TIMING in export.py so the
 * browser and the downloaded GLB perform the same move.
 */
export function performableClip(clip, restPose = null) {
  if (clip?.keyframes?.length !== 1) return clip;
  const { pose, stretch = 0 } = clip.keyframes[0];
  const rest = Object.fromEntries(
    Object.keys(pose).map((b) => [b, restPose?.[b] || IDENTITY]));
  return {
    ...clip,
    loop: true,
    duration: 3,
    keyframes: [
      { t: 0, pose: rest },
      { t: 1, pose, stretch },
      { t: 2, pose, stretch },
      { t: 3, pose: rest },
    ],
  };
}

/** A clip's squash/stretch at time `t`, interpolated linearly; 0 if none. */
export function sampleStretch(clip, t) {
  const frames = clip?.keyframes;
  if (!frames?.length) return 0;
  if (frames.length === 1) return frames[0].stretch || 0;

  const duration = clip.duration || frames[frames.length - 1].t;
  const time = clip.loop && duration > 0 ? t % duration : Math.min(t, duration);

  let index = 0;
  while (index < frames.length - 2 && frames[index + 1].t <= time) index += 1;

  const from = frames[index];
  const to = frames[index + 1];
  const span = to.t - from.t;
  const alpha = span > 0 ? Math.min(Math.max((time - from.t) / span, 0), 1) : 0;
  return (from.stretch || 0) + ((to.stretch || 0) - (from.stretch || 0)) * alpha;
}

/** Sample a clip at time `t` (seconds), interpolating between keyframes. */
export function samplePose(clip, t) {
  const frames = clip.keyframes;
  if (!frames?.length) return {};
  if (frames.length === 1) return frames[0].pose;

  const duration = clip.duration || frames[frames.length - 1].t;
  const time = clip.loop && duration > 0 ? t % duration : Math.min(t, duration);

  let index = 0;
  while (index < frames.length - 2 && frames[index + 1].t <= time) index += 1;

  const from = frames[index];
  const to = frames[index + 1];
  const span = to.t - from.t;
  const alpha = span > 0 ? (time - from.t) / span : 0;

  const pose = {};
  for (const bone of Object.keys(from.pose)) {
    const q0 = from.pose[bone];
    const q1 = to.pose[bone] || q0;
    _a.set(q0[0], q0[1], q0[2], q0[3]);
    _b.set(q1[0], q1[1], q1[2], q1[3]);
    _out.slerpQuaternions(_a, _b, alpha);
    pose[bone] = [_out.x, _out.y, _out.z, _out.w];
  }
  return pose;
}

/** Angle in radians between two quaternions, 0..PI. */
export function quatAngle(a, b) {
  const dot = Math.abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]);
  return 2 * Math.acos(Math.min(1, Math.max(-1, dot)));
}

/**
 * The keyframe that best represents a clip — the one furthest from rest.
 *
 * This must match characteristic_pose() in providers/mock/training.py, because
 * it is what the training screen shows as "the target" and the server trains
 * towards. If they disagree, a child sees the avatar learning a pose that isn't
 * the one on screen.
 */
export function characteristicPose(clip, restPose) {
  return characteristicFrame(clip, restPose)?.pose || { ...restPose };
}

/** That keyframe itself, so its stretch can come along; null for no frames. */
export function characteristicFrame(clip, restPose) {
  if (!clip?.keyframes?.length) return null;
  let best = clip.keyframes[0];
  let bestDistance = -1;
  for (const frame of clip.keyframes) {
    // Bones a frame leaves out are at rest.
    const distance = poseDistance({ ...restPose, ...frame.pose }, restPose);
    // A move that only squashes is all rest poses: take its biggest stretch.
    const moreStretch = distance === 0 && bestDistance === 0 &&
      Math.abs(frame.stretch || 0) > Math.abs(best.stretch || 0);
    if (distance > bestDistance || moreStretch) {
      bestDistance = distance;
      best = frame;
    }
  }
  return best;
}

/** Mirrors pose_distance() in rewards.py: half the mean error, half the worst. */
export function poseDistance(current, target, bones) {
  const names = bones || Object.keys(target);
  if (!names.length) return 0;
  let sum = 0;
  let worst = 0;
  for (const bone of names) {
    const error = quatAngle(current[bone] || [0, 0, 0, 1],
                            target[bone] || [0, 0, 0, 1]) / Math.PI;
    sum += error;
    worst = Math.max(worst, error);
  }
  return 0.5 * (sum / names.length) + 0.5 * worst;
}

// -- combining moves ----------------------------------------------------

/** Frames per second a combined move is sampled at, like an imported one. */
export const COMBINE_FPS = 12;
/** The contract's limits on a clip (schemas.MAX_KEYFRAMES, MAX_CLIP_DURATION). */
const MAX_KEYFRAMES = 240;
const MAX_SECONDS = 20;

/** How long one pass of a clip lasts, as it plays (a single pose: 3s). */
export function clipSeconds(clip) {
  const played = performableClip(clip);
  return played.duration || played.keyframes.at(-1)?.t || 0;
}

/** Does `clip` move any of `bones` (or, with `stretch`, squash at all)? */
export function clipMoves(clip, { bones = [], stretch = false } = {}) {
  return clip.keyframes.some((k) => (stretch
    ? Boolean(k.stretch)
    : bones.some((b) => k.pose[b] && quatAngle(k.pose[b], IDENTITY) > 0.02)));
}

/**
 * Layer moves by body part into one move.
 *
 * `layers` is a list of { bones, steps, stretch }: each layer's bones come
 * from its own moves, `steps` = [{ clip, speed }], played one after another
 * and looped; bones in no layer stay at rest. A layer with `stretch` supplies
 * the whole-body squash and stretch instead, so a stretch then a squash makes
 * a bounce. (A layer may give { clip, speed } in place of `steps`.) The result
 * lasts one pass of the longest layer, so shorter ones repeat inside it — a
 * 0.5s flap over a 1s wag flaps twice — and every layer is looped, so the
 * combined move loops too.
 *
 * Returns keyframes for a clip, sampled at COMBINE_FPS.
 */
export function combineClips(layers, restPose) {
  const active = layers
    .map((l) => {
      const steps = (l.steps || [{ clip: l.clip, speed: l.speed }])
        .filter((s) => s.clip)
        .map((s) => {
          const speed = s.speed || 1;
          const clip = { ...performableClip(s.clip, restPose), loop: true };
          clip.duration = clipSeconds(s.clip);
          return { clip, speed, seconds: clip.duration / speed };
        })
        .filter((s) => s.seconds > 0);
      return { ...l, steps, seconds: steps.reduce((sum, s) => sum + s.seconds, 0) };
    })
    .filter((l) => l.seconds > 0);
  if (!active.length) return [];

  /** The step playing at layer time `t`, and how far into it (its own time). */
  const stepAt = (layer, t) => {
    let local = t % layer.seconds;
    for (const step of layer.steps) {
      if (local < step.seconds || step === layer.steps.at(-1)) {
        return [step.clip, Math.min(local, step.seconds) * step.speed];
      }
      local -= step.seconds;
    }
  };

  const seconds = Math.min(Math.max(...active.map((l) => l.seconds)), MAX_SECONDS);
  const count = Math.min(Math.round(seconds * COMBINE_FPS) + 1, MAX_KEYFRAMES);
  const frames = [];
  for (let i = 0; i < count; i += 1) {
    const t = count > 1 ? (i * seconds) / (count - 1) : 0;
    const pose = { ...restPose };
    let stretch = 0;
    for (const layer of active) {
      const [clip, local] = stepAt(layer, t);
      if (layer.stretch) {
        stretch = sampleStretch(clip, local);
        continue;
      }
      const sampled = samplePose(clip, local);
      for (const bone of layer.bones) pose[bone] = sampled[bone] || restPose[bone] || IDENTITY;
    }
    const frame = { t: Math.round(t * 1000) / 1000, pose };
    if (Math.abs(stretch) > 1e-4) frame.stretch = Math.round(stretch * 1000) / 1000;
    frames.push(frame);
  }
  return frames;
}

// -- the other side -----------------------------------------------------

/** Seconds to ease between the resting pose and a move that starts or ends away from it. */
const EASE_SECONDS = 0.5;
/** The contract's limit on a clip's length (schemas.MAX_CLIP_DURATION). */
const MAX_CLIP_SECONDS = 30;

/**
 * A pose as seen in a mirror: left and right swap, and every turn is
 * reflected through the YZ plane (y and z flip), so a head turned left
 * turns right. The same reflection as _term_symmetry() in rewards.py.
 */
export function mirrorPose(pose) {
  return Object.fromEntries(Object.entries(pose).map(([bone, [x, y, z, w]]) => [
    bone.replace(/^[LR]_/, (side) => (side === "L_" ? "R_" : "L_")),
    [x, -y, -z, w],
  ]));
}

/** Are two whole poses the same, to within about a degree on every bone? */
const samePose = (a, b) => Object.keys({ ...a, ...b }).every(
  (bone) => quatAngle(a[bone] || IDENTITY, b[bone] || IDENTITY) < 0.02);

/** Would a move look different mirrored? Raising both arms wouldn't. */
export function hasOtherSide(clip) {
  return clip.keyframes.some((k) => !samePose(k.pose, mirrorPose(k.pose)));
}

/**
 * A move, then the same move on the other side: wave with one hand, then
 * the other. Each half starts and ends at rest, easing there if the move
 * doesn't, so one side finishes before the other begins and the whole loops.
 *
 * Returns keyframes for a clip, or [] if they'd be longer than a clip can be.
 */
export function bothSidesKeyframes(clip, restPose) {
  const played = performableClip(clip, restPose);
  let frames = played.keyframes.map((k) => ({ ...k, pose: { ...restPose, ...k.pose } }));
  // Each half may gain a frame at either end; both must fit in one clip.
  const most = MAX_KEYFRAMES / 2 - 2;
  if (frames.length > most) {
    const whole = { keyframes: frames, loop: false };
    const [start, end] = [frames[0].t, frames.at(-1).t];
    frames = Array.from({ length: most }, (_, i) => {
      const t = start + ((end - start) * i) / (most - 1);
      return { t, pose: samplePose(whole, t), stretch: sampleStretch(whole, t) };
    });
  }

  const atRest = (k) => !k.stretch && samePose(k.pose, restPose);
  const out = [];
  for (const half of [frames, frames.map((k) => ({ ...k, pose: mirrorPose(k.pose) }))]) {
    const from = out.length ? out.at(-1).t : 0;
    const eased = !atRest(half[0]);
    if (eased && !out.length) out.push({ t: 0, pose: { ...restPose } });
    const shift = from + (eased ? EASE_SECONDS : 0) - half[0].t;
    // The second half's first frame is the rest the first half ended on.
    for (const k of eased || !out.length ? half : half.slice(1)) {
      out.push({ ...k, t: k.t + shift });
    }
    if (!atRest(half.at(-1))) {
      out.push({ t: out.at(-1).t + EASE_SECONDS, pose: { ...restPose } });
    }
  }
  if (out.at(-1).t > MAX_CLIP_SECONDS) return [];
  return out.map((k) => ({ ...k, t: Math.round(k.t * 1000) / 1000 }));
}
