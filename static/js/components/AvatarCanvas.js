// Wraps a Viewport in a Vue component and keeps it in sync with props.
// Every screen that shows an avatar uses this rather than touching three.js.

import { onBeforeUnmount, onMounted, ref, watch } from "vue";
import { startPoseDrag } from "../drag.js";
import { Viewport } from "../viewport.js";

export const AvatarCanvas = {
  props: {
    rig: { type: Object, required: true },
    pose: { type: Object, default: null },     // static pose to hold
    stretch: { type: Number, default: 0 },     // squash/stretch with that pose
    clip: { type: Object, default: null },     // clip to play on a loop
    ghostPose: { type: Object, default: null },// translucent comparison figure
    jointHeat: { type: Object, default: null },// bone -> 0..1 error, tints limbs
    label: { type: String, default: "" },
    speed: { type: Number, default: 1 },       // clip playback rate
    posable: { type: Boolean, default: false }, // Shift + drag to pose it
    touchPulls: { type: Boolean, default: false }, // posable: so does a finger
    editJoints: { type: Boolean, default: false }, // drag joints at rest
  },
  // jointMoves: { joint: [x, y, z] } dragged so far, as they change.
  // posed: the whole pose, as the body is dragged (posable), between grabbed
  // (the pose it starts from) and released.
  emits: ["jointMoves", "posed", "grabbed", "released"],
  setup(props, { emit, expose }) {
    const canvas = ref(null);
    let viewport = null;
    let stopPosing = null;

    onMounted(async () => {
      viewport = new Viewport(canvas.value, { ghost: true });
      await viewport.setRig(props.rig);
      viewport.setSpeed(props.speed);
      if (props.clip) viewport.playClip(props.clip);
      else if (props.pose) {
        viewport.applyPose(props.pose);
        viewport.setStretch(props.stretch);
      }
      if (props.ghostPose) viewport.setGhostPose(props.ghostPose);
      if (props.jointHeat) viewport.setJointHeat(props.jointHeat);
      if (props.editJoints) startJointEdit();
      if (props.posable) stopPosing = startPoseDrag(
        viewport, (pose) => emit("posed", pose), () => props.touchPulls,
        { onGrab: (pose) => emit("grabbed", pose), onRelease: () => emit("released") });
    });

    function startJointEdit() {
      viewport?.startJointEdit((moves) => emit("jointMoves", moves));
      emit("jointMoves", {});
    }
    // Put the pose (or clip) back once editing ends.
    function stopJointEdit() {
      viewport?.stopJointEdit();
      if (props.clip) viewport?.playClip(props.clip);
      else if (props.pose) viewport?.applyPose(props.pose);
    }
    expose({ resetJointMoves: () => viewport?.resetJointMoves() });

    onBeforeUnmount(() => { stopPosing?.(); viewport?.dispose(); });

    watch(() => props.rig, async (rig) => {
      if (viewport && rig) await viewport.setRig(rig);
      // A new rig (the joints just moved) keeps its dots on screen.
      if (viewport && rig && props.editJoints) startJointEdit();
    });
    watch(() => props.editJoints, (on) => (on ? startJointEdit() : stopJointEdit()));
    watch(() => props.clip, (clip) => {
      if (props.editJoints) return;
      viewport?.playClip(clip);
      // Dropping back from a clip to a pose: show the pose again.
      if (!clip && props.pose) {
        viewport?.applyPose(props.pose);
        viewport?.setStretch(props.stretch);
      }
    });
    watch(() => props.pose, (pose) => {
      // A clip is animating; a static pose would fight it for control.
      if (pose && !props.clip && !props.editJoints) viewport?.applyPose(pose);
    });
    watch(() => props.stretch, (stretch) => {
      if (!props.clip) viewport?.setStretch(stretch);
    });
    watch(() => props.speed, (speed) => viewport?.setSpeed(speed));
    watch(() => props.ghostPose, (pose) => viewport?.setGhostPose(pose));
    watch(() => props.jointHeat, (heat) => {
      if (heat) viewport.setJointHeat(heat);
      else viewport?.clearJointHeat();
    });

    return { canvas };
  },
  template: `
    <div class="stage">
      <span v-if="label" class="stage-label">{{ label }}</span>
      <canvas ref="canvas"></canvas>
    </div>
  `,
};
