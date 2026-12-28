// Build a move by hand: a slider for each way the head, arms and legs can
// move, a strip of poses captured from them, and a save button.
//
// Sliders are in plain degrees from the T-pose and are turned into contract
// rotations here, using the conventions in CONTRACT.md. They start at the
// avatar's resting pose (arms at its sides, for most), and "Make this its
// resting pose" changes that. The parent shows the result: a live pose while
// sliders move, or the poses played as a clip.

import * as THREE from "three";
import { computed, reactive, ref, watch } from "vue";
import { api } from "../api.js";
import { sequenceKeyframes } from "../pose.js";
import { addClip, avatarRest, state } from "../store.js";

// Each slider turns one bone (`bone`, prefixed with the part's `side` for a
// limb) about one axis, and shows only if the avatar's model has that bone: a
// pufferfish gets a tail and no legs, the broccoli no tail, a bird its wings
// (as arms), legs and tail. A bird's leg has no knee, so no "Bend knee".
//
// `sign` is which way is positive. "mirror" is negative on the left and
// positive on the right, and "mirror-" the reverse, so the same number does
// the same thing on both sides: the left arm lies along -X, so raising it is
// a negative Z rotation, and swinging it forward a positive Y one.
//
// Sliders marked `free` are the directions a body doesn't usually bend. They
// show, and every slider turns all the way round, when "Bend any way" is on.
const ARM = [
  { id: "raise", label: "Raise", min: -80, max: 110, bone: "shoulder", axis: "z", sign: "mirror" },
  { id: "swing", label: "Forward / back", min: -70, max: 70, bone: "shoulder", axis: "y", sign: "mirror-" },
  // Turns about the body's side-to-side line: a hanging arm swings forward,
  // one held straight out twists.
  { id: "roll", label: "Swing / twist", bone: "shoulder", axis: "x", sign: "-", free: true },
  { id: "bend", label: "Bend elbow", min: 0, max: 130, bone: "elbow", axis: "z", sign: "mirror" },
  { id: "elbow_y", label: "Elbow forward / back", bone: "elbow", axis: "y", sign: "mirror-", free: true },
  { id: "elbow_x", label: "Twist elbow", bone: "elbow", axis: "x", sign: "-", free: true },
  // The hand bone turns at the wrist (seg_server's joint_wrist, Mixamo's
  // Hand): bends the same way as the elbow, + up in a T-pose.
  { id: "wrist", label: "Bend wrist", min: -70, max: 70, bone: "hand", axis: "z", sign: "mirror" },
  { id: "wrist_y", label: "Wrist forward / back", bone: "hand", axis: "y", sign: "mirror-", free: true },
  { id: "wrist_x", label: "Twist wrist", bone: "hand", axis: "x", sign: "-", free: true },
];
const LEG = [
  { id: "swing", label: "Forward / back", min: -70, max: 70, bone: "hip", axis: "x", sign: "-" },
  { id: "out", label: "Out to the side", min: 0, max: 45, bone: "hip", axis: "z", sign: "mirror" },
  { id: "turn", label: "Turn leg out / in", bone: "hip", axis: "y", sign: "mirror", free: true },
  { id: "bend", label: "Bend knee", min: 0, max: 120, bone: "knee", axis: "x" },
  { id: "knee_z", label: "Knee out / in", bone: "knee", axis: "z", sign: "mirror", free: true },
  { id: "knee_y", label: "Twist knee", bone: "knee", axis: "y", sign: "mirror", free: true },
  // The foot bone turns at the ankle: + points the toes down, - lifts them.
  { id: "point", label: "Point toes", min: -30, max: 50, bone: "foot", axis: "x" },
  { id: "foot_z", label: "Ankle out / in", bone: "foot", axis: "z", sign: "mirror", free: true },
  { id: "foot_y", label: "Turn foot out / in", bone: "foot", axis: "y", sign: "mirror", free: true },
];
// A four-legged animal's front legs are its arm bones (providers/real/
// rigging.py), but they point down like legs, so they turn like legs. They
// also cross in front of each other, so "out" goes both ways.
const FRONT_LEG_BONES = { hip: "shoulder", knee: "elbow", foot: "hand" };
const FRONT_LEG = LEG.map((c) => ({
  ...c, bone: FRONT_LEG_BONES[c.bone], ...(c.id === "out" ? { label: "Out / across", min: -45 } : {}),
}));
const PARTS = [
  { id: "body", label: "Whole body", controls: [
    // Percent of height: + is taller and thinner, - is shorter and wider.
    // Scales the whole model, so it needs no particular bone.
    { id: "stretch", label: "Stretch / squash", min: -40, max: 40, unit: "%" },
    { id: "tip", label: "Tip forward / back", bone: "hips", axis: "x", free: true },
    { id: "turn", label: "Turn around", bone: "hips", axis: "y", free: true },
    { id: "lean", label: "Lean sideways", bone: "hips", axis: "z", free: true },
    { id: "waist_x", label: "Waist forward / back", bone: "spine", axis: "x", free: true },
    { id: "waist_y", label: "Twist waist", bone: "spine", axis: "y", free: true },
    { id: "waist_z", label: "Waist sideways", bone: "spine", axis: "z", free: true },
  ] },
  { id: "head", label: "Head", controls: [
    { id: "nod", label: "Nod", min: -40, max: 40, bone: "head", axis: "x" },
    { id: "turn", label: "Turn", min: -70, max: 70, bone: "head", axis: "y" },
    { id: "tilt", label: "Tilt", min: -35, max: 35, bone: "head", axis: "z" },
    { id: "neck_x", label: "Neck forward / back", bone: "neck", axis: "x", free: true },
    { id: "neck_y", label: "Turn neck", bone: "neck", axis: "y", free: true },
    { id: "neck_z", label: "Neck sideways", bone: "neck", axis: "z", free: true },
  ] },
  { id: "L_arm", label: "Left arm", side: "L", controls: ARM },
  { id: "R_arm", label: "Right arm", side: "R", controls: ARM },
  { id: "L_leg", label: "Left leg", side: "L", controls: LEG },
  { id: "R_leg", label: "Right leg", side: "R", controls: LEG },
  // As if it pointed straight back from the hips; see turned().
  { id: "tail", label: "Tail", controls: [
    { id: "wag", label: "Wag", min: -45, max: 45, bone: "tail", axis: "y" },
    { id: "lift", label: "Lift", min: -30, max: 30, bone: "tail", axis: "x" },
    { id: "twist", label: "Twist", bone: "tail", axis: "z", free: true },
    { id: "curl", label: "Curl the tip", min: -45, max: 45, bone: "tail_tip", axis: "y" },
    { id: "tip_x", label: "Lift the tip", bone: "tail_tip", axis: "x", free: true },
    { id: "tip_z", label: "Twist the tip", bone: "tail_tip", axis: "z", free: true },
  ] },
];

const FOUR_LEGGED = {
  L_arm: { label: "Front left leg", controls: FRONT_LEG },
  R_arm: { label: "Front right leg", controls: FRONT_LEG },
  L_leg: { label: "Back left leg" },
  R_leg: { label: "Back right leg" },
};
const FOUR_LEGGED_PARTS = PARTS.map((part) => ({ ...part, ...FOUR_LEGGED[part.id] }));

/** Every part and slider for the current avatar's kind of body. */
const allParts = () => (state.avatar?.four_legged ? FOUR_LEGGED_PARTS : PARTS);

/** The contract bone a slider moves, or null for one that needs none. */
function boneOf(part, control) {
  if (!control.bone) return null;
  return part.side ? `${part.side}_${control.bone}` : control.bone;
}

/** +1 or -1: contract degrees per slider degree. */
function signOf(part, control) {
  const left = part.side === "L" ? -1 : 1;
  return { "-": -1, mirror: left, "mirror-": -left }[control.sign] || 1;
}

/**
 * How far a slider goes. Free, all the way round; the middle (Y) angle of an
 * XYZ rotation only has to reach a quarter turn to cover every direction
 * with the other two, and past it the numbers would read back differently.
 */
function rangeOf(control, free) {
  if (!free || !control.axis) return { min: control.min, max: control.max };
  return control.axis === "y" ? { min: -90, max: 90 } : { min: -180, max: 180 };
}

/** The parts and sliders for a model with these bones. */
export function partsFor(bones, free = false) {
  const has = new Set(bones);
  return allParts()
    .map((part) => ({
      ...part,
      controls: part.controls.filter((c) => {
        const bone = boneOf(part, c);
        return (free || !c.free) && (!bone || has.has(bone));
      }).map((c) => ({ ...c, ...rangeOf(c, free) })),
    }))
    .filter((part) => part.controls.length);
}

function zeroValues() {
  return Object.fromEntries(allParts().map((part) => [
    part.id, Object.fromEntries(part.controls.map((c) => [c.id, 0])),
  ]));
}

const _euler = new THREE.Euler();
const _quat = new THREE.Quaternion();

/** [x, y, z, w] -> XYZ Euler degrees: the inverse of quat() below. */
function euler(q) {
  const r = THREE.MathUtils.radToDeg;
  _euler.setFromQuaternion(_quat.set(...(q || [0, 0, 0, 1])), "XYZ");
  return [r(_euler.x), r(_euler.y), r(_euler.z)];
}

/**
 * A contract pose -> slider values: the inverse of toPose, so the sliders
 * can start from the avatar's resting pose, or follow it being dragged. To a
 * tenth of a degree: whole ones make a dragged hand jitter.
 */
function fromPose(pose) {
  const v = zeroValues();
  for (const part of allParts()) {
    for (const c of part.controls) {
      if (!c.axis) continue;
      const angle = euler(turned(pose[boneOf(part, c)], boneOf(part, c), true))["xyz".indexOf(c.axis)];
      v[part.id][c.id] = Math.round(signOf(part, c) * angle * 10) / 10 || 0;
    }
  }
  return v;
}

/** The sliders for how the avatar stands at rest. */
const restValues = () => fromPose(avatarRest());

/**
 * A four-legged animal drawn side-on faces along X, not +Z. Its sliders work
 * as if it faced front; this turns a rotation from that to the way it faces
 * (or `back`), as Body.turned does on the server. Its tail's sliders work as
 * if it pointed straight back, and turn to where it does (Body.aim_tail), so
 * "Wag" swings one that hangs down instead of twisting it.
 */
function turned(q, bone, back = false) {
  const facing = state.avatar?.facing || 0;
  const tilt = /^tail/.test(bone) ? state.avatar?.tail_tilt || 0 : 0;
  if (!(facing || tilt) || !q) return q;
  const turn = new THREE.Quaternion(...quat(0, facing, 0))
    .multiply(new THREE.Quaternion(...quat(tilt, 0, 0)));
  if (back) turn.invert();
  return turn.clone().multiply(new THREE.Quaternion(...q))
    .multiply(turn.clone().invert()).toArray();
}

/** XYZ Euler degrees -> [x, y, z, w], matching rewards.quat_from_euler. */
function quat(x, y, z) {
  const d = THREE.MathUtils.degToRad;
  _quat.setFromEuler(_euler.set(d(x), d(y), d(z), "XYZ"));
  return [_quat.x, _quat.y, _quat.z, _quat.w];
}

/** Slider values -> a contract pose. */
function toPose(v) {
  const angles = {};
  for (const part of allParts()) {
    for (const c of part.controls) {
      if (!c.axis) continue;
      (angles[boneOf(part, c)] ||= [0, 0, 0])["xyz".indexOf(c.axis)]
        = signOf(part, c) * v[part.id][c.id];
    }
  }
  // Every bone, so nothing a previous move bent stays bent.
  return {
    ...avatarRest(),
    ...Object.fromEntries(Object.entries(angles).map(([bone, xyz]) => [bone, turned(quat(...xyz), bone)])),
  };
}

/** Slider percent -> Keyframe.stretch. */
const toStretch = (v) => v.body.stretch / 100;

const copy = (values) => JSON.parse(JSON.stringify(values));

export const MoveBuilder = {
  // The pose the avatar was just dragged into, on the canvas.
  // grabbed: the one that pull started from.
  props: {
    dragged: { type: Object, default: null },
    grabbed: { type: Object, default: null },
  },
  emits: ["preview", "saved"],
  setup(props, { emit }) {
    // Opened by pulling the body: carry on from there.
    const values = reactive(props.dragged ? fromPose(props.dragged) : restValues());
    const poses = ref([]);         // captured slider snapshots
    const name = ref("My move");
    const busy = ref(false);
    const error = ref(null);

    const livePose = () => emit("preview", {
      pose: toPose(values), stretch: toStretch(values), clip: null,
    });

    // Undo goes back one pull, slider change or reset at a time. A pull is
    // hundreds of small changes, so `settled` keeps the values from when the
    // last one ended, and remember() files them once the next one has.
    const history = ref([]);
    let settled = props.dragged && props.grabbed
      ? fromPose(props.grabbed) : restValues();
    function remember() {
      if (JSON.stringify(settled) === JSON.stringify(values)) return;
      history.value.push(settled);
      if (history.value.length > 50) history.value.shift();
      settled = copy(values);
    }
    function undo() {
      remember();   // one that never said it ended
      if (!history.value.length) return;
      settled = history.value.pop();
      Object.assign(values, copy(settled));
      livePose();
    }

    // Dragging the body moves the sliders, so the two always agree.
    watch(() => props.dragged, (pose) => {
      if (!pose) return;
      const next = fromPose(pose);
      next.body.stretch = values.body.stretch;
      Object.assign(values, next);
      livePose();
    });

    const keyframes = () => sequenceKeyframes(
      poses.value.map(toPose), poses.value.map(toStretch));

    function addPose() {
      poses.value.push(copy(values));
    }

    function loadPose(index) {
      Object.assign(values, copy(poses.value[index]));
      remember();
      livePose();
    }

    function removePose(index) {
      poses.value.splice(index, 1);
    }

    function resetSliders() {
      Object.assign(values, restValues());
      remember();
      livePose();
    }

    // How the avatar stands when nothing moves it: every screen, the start
    // of training, and the bones a move leaves out.
    const restSaved = ref("");
    async function setRest(body, message) {
      error.value = null;
      try {
        const avatar = await api.setRestPose(state.avatar.id, body);
        state.avatar = { ...state.avatar, rig: avatar.rig };
        if (body.default) resetSliders();
        restSaved.value = message;
        setTimeout(() => { restSaved.value = ""; }, 2500);
      } catch (err) {
        error.value = err.message;
      }
    }
    const makeRest = () => setRest({ pose: toPose(values) }, "Saved as its resting pose.");
    const defaultRest = () => setRest({ default: true }, "Back to its usual resting pose.");

    function play() {
      emit("preview", {
        pose: null,
        stretch: 0,
        clip: { name: name.value, fps: 24, loop: true, keyframes: keyframes() },
      });
    }

    async function save() {
      if (!poses.value.length || busy.value) return;
      busy.value = true;
      error.value = null;
      try {
        const clip = await api.createClip({
          name: name.value.trim() || "My move", fps: 24, loop: true,
          keyframes: keyframes(),
        });
        addClip(clip);
        poses.value = [];
        resetSliders();
        emit("saved", clip);
      } catch (err) {
        error.value = err.message;
      } finally {
        busy.value = false;
      }
    }

    livePose();

    // "Bend any way": every joint in every direction. That is too many
    // sliders to show at once, so then it's one body part at a time.
    const free = ref(false);
    const partId = ref("body");
    const parts = computed(() => partsFor(state.avatar?.bones || [], free.value));
    const shownParts = computed(() => (free.value
      ? parts.value.filter((p) => p.id === partId.value) : parts.value));

    return {
      parts, shownParts, free, partId, values, poses, name, busy, error,
      canSave: computed(() => poses.value.length > 0 && name.value.trim()),
      livePose, addPose, loadPose, removePose, resetSliders, play, save,
      remember, undo, canUndo: computed(() => history.value.length > 0),
      makeRest, defaultRest, restSaved,
    };
  },
  template: `
    <div class="move-builder">
      <label class="free-toggle">
        <input type="checkbox" v-model="free">
        Bend any way
        <span class="muted small">every joint, every direction</span>
      </label>
      <div v-if="free" class="chips" role="group" aria-label="Body part">
        <button v-for="part in parts" :key="part.id" class="chip"
                :class="{ active: part.id === partId }"
                :aria-pressed="part.id === partId"
                @click="partId = part.id">{{ part.label }}</button>
      </div>
      <fieldset v-for="part in shownParts" :key="part.id">
        <legend>{{ part.label }}</legend>
        <div v-for="c in part.controls" :key="c.id" class="slider-row">
          <label :for="part.id + '-' + c.id">{{ c.label }}</label>
          <input :id="part.id + '-' + c.id" type="range"
                 :min="c.min" :max="c.max" step="1"
                 v-model.number="values[part.id][c.id]" @input="livePose"
                 @change="remember">
          <output>{{ Math.round(values[part.id][c.id]) }}{{ c.unit || '°' }}</output>
        </div>
      </fieldset>

      <div class="row">
        <button class="primary" @click="addPose">Add this pose</button>
        <button class="ghost" @click="resetSliders">Back to resting</button>
      </div>
      <div class="row">
        <button class="ghost small" @click="makeRest">Make this its resting pose</button>
        <button class="ghost small" @click="defaultRest">Usual resting pose</button>
        <span v-if="restSaved" class="muted small">{{ restSaved }}</span>
      </div>

      <template v-if="poses.length">
        <h3>Your poses</h3>
        <p class="muted">One pose holds still; two or more play in order, on
           a loop. Tap a pose to load it back into the sliders.</p>
        <div class="chips">
          <span v-for="(p, i) in poses" :key="i" class="chip pose-chip">
            <button class="ghost small" @click="loadPose(i)">Pose {{ i + 1 }}</button>
            <button class="ghost small" :aria-label="'Remove pose ' + (i + 1)"
                    @click="removePose(i)">×</button>
          </span>
        </div>
        <div class="prompt-row">
          <input v-model="name" maxlength="60" placeholder="Name your move">
          <button class="ghost" @click="play">Play</button>
          <button class="primary" :disabled="!canSave || busy" @click="save">
            {{ busy ? 'Saving…' : 'Save move' }}
          </button>
        </div>
      </template>
      <p v-if="error" class="error">{{ error }}</p>
    </div>
  `,
};
