// Shared reactive state. Small enough that a Vue `reactive` object beats
// pulling in a state library.

import { reactive } from "vue";
import { api } from "./api.js";

export const STEPS = [
  { id: "sketch", label: "Draw", hint: "Draw a character" },
  { id: "pose", label: "Teach", hint: "Describe a move" },
  { id: "train", label: "Train", hint: "Reward what you want" },
  { id: "play", label: "Play", hint: "Try it out" },
  { id: "render", label: "Render", hint: "Make a video" },
];

export const PLAYBACK_SPEEDS = [
  { value: 0.5, label: "Slow" },
  { value: 1, label: "Normal" },
  { value: 1.5, label: "Fast" },
  { value: 2, label: "Super fast" },
  { value: 4, label: "Turbo" },
];

export const state = reactive({
  ready: false,
  schema: null,       // bone names, rest pose, reward labels — from GET /api/schema
  providers: {},      // which of the three are mock vs real
  step: "sketch",
  avatar: null,
  // The copies the server saved of what is being made: { id, copies: { kind:
  // url } }. Set by a render, then by the avatar built from it.
  creation: null,
  clips: [],          // every move generated this session
  activeClip: null,   // the one being previewed / trained
  behaviours: [],
  activeBehaviour: null,
  // Playback speed for Play and Render, shared so the video matches the
  // preview. See PLAYBACK_SPEEDS.
  playbackSpeed: 1,
  // Poses caught from the learner on the Train step, in sequence order.
  // Kept across runs so one sequence can mix poses from different rewards.
  caughtPoses: [],    // { pose, reward, from }
  // Finished training rounds, so a child can compare them, pick the best and
  // keep training from it. { runId, clipId, round, continuedFrom, last }
  // where `last` is the round's final episode.
  attempts: [],
  error: null,
  // status: idle | running | done | error. Kept here rather than in
  // StepSketch so the download button survives navigating on to "Teach" —
  // the job is fired the moment the avatar is created, before the user has
  // had a chance to look at it.
  tpose: { status: "idle", progress: 0, message: "", dataUrl: null, error: null },
});

export async function boot() {
  try {
    const schema = await api.schema();
    state.schema = schema;
    state.providers = schema.providers;
    state.ready = true;
  } catch (err) {
    state.error = err.message;
  }
}

/** How the current avatar stands at rest: every bone (the T-pose without one). */
export function avatarRest() {
  return state.avatar?.rig?.rest_pose || state.schema.rest_pose;
}

export function goTo(step) {
  if (canEnter(step)) state.step = step;
}

/**
 * A move that came inside the avatar's GLB. It is already a finished
 * animation, so it is played, never trained — training toward it would only
 * give back a worse copy.
 */
export function isModelClip(clip) {
  return Boolean(clip && state.avatar?.clips?.some((c) => c.id === clip.id));
}

/** Steps unlock in order — you can't train a move you haven't made yet. */
export function canEnter(step) {
  if (step === "sketch") return true;
  if (step === "pose") return Boolean(state.avatar);
  if (step === "train") {
    return Boolean(state.avatar && state.clips.some((c) => !isModelClip(c)));
  }
  if (step === "play") return Boolean(state.avatar);
  if (step === "render") {
    return Boolean(state.avatar && state.behaviours.length);
  }
  return false;
}

// Bumped by every generatePosedAvatar() call (and on a new avatar) so a job
// for a since-replaced avatar cannot clobber the current result.
let tposeGeneration = 0;

export function setAvatar(avatar) {
  state.avatar = avatar;
  state.creation = avatar.creation || null;
  // Animations that came inside the avatar's GLB are moves from the start.
  state.clips = [...(avatar.clips || [])];
  state.activeClip = null;
  state.behaviours = [];
  state.activeBehaviour = null;
  state.caughtPoses = [];
  state.attempts = [];
  tposeGeneration++;
  state.tpose = { status: "idle", progress: 0, message: "", dataUrl: null, error: null };
}

/** Kick off the T-pose transform for the current avatar. Fire-and-forget —
 * callers don't await this, so it runs in the background while the wizard
 * moves on; progress is tracked on state.tpose instead of a return value. */
export async function generatePosedAvatar() {
  if (!state.avatar) return;
  const generation = ++tposeGeneration;
  state.tpose = { status: "running", progress: 0, message: "Posing your character...", dataUrl: null, error: null };
  try {
    const result = await api.tposeAvatar(state.avatar.id, (fraction, message) => {
      if (generation !== tposeGeneration) return;
      state.tpose.progress = fraction;
      state.tpose.message = message;
    });
    if (generation !== tposeGeneration) return;
    state.tpose.status = "done";
    state.tpose.dataUrl = `data:image/${result.output_format};base64,${result.image_base64}`;
  } catch (err) {
    if (generation !== tposeGeneration) return;
    state.tpose.status = "error";
    state.tpose.error = err.message;
  }
}

export function addClip(clip) {
  state.clips.unshift(clip);
  state.activeClip = clip;
}

export async function refreshBehaviours() {
  if (!state.avatar) return;
  const { behaviours } = await api.listBehaviours(state.avatar.id);
  state.behaviours = behaviours;
  const selectedId = state.activeBehaviour?.id;
  state.activeBehaviour = behaviours.find((item) => item.id === selectedId)
    || behaviours[0]
    || null;
}

/**
 * Delete a behaviour. A model move also leaves the avatar's moves and the
 * Teach list, and is left out of the next GLB export.
 */
export async function deleteBehaviour(behaviour) {
  const { avatar } = await api.deleteBehaviour(behaviour.id);
  if (avatar && state.avatar?.id === avatar.id) {
    state.avatar.clips = avatar.clips;
    if (behaviour.source === "model") {
      state.clips = state.clips.filter((c) => c.id !== behaviour.clip.id);
      if (state.activeClip?.id === behaviour.clip.id) state.activeClip = null;
    }
  }
  if (state.activeBehaviour?.id === behaviour.id) state.activeBehaviour = null;
  await refreshBehaviours();
}

export function setActiveBehaviour(behaviour) {
  state.activeBehaviour = behaviour;
}
