// Move joints by hand: drag the dots on the avatar to where the elbows, hips
// or tail really are, then rebuild the skeleton around them.
//
// The dragging happens on the parent's canvas (AvatarCanvas editJoints);
// this panel shows what has moved and sends it to the server. A model the
// avatar builder made is re-rigged around the new joints (skin and all); any
// other model just has its joints moved as pivots.

import { computed, ref } from "vue";
import { api } from "../api.js";
import { state } from "../store.js";

export const JointEditor = {
  props: {
    // { joint: [x, y, z] } dragged so far, from the canvas.
    moves: { type: Object, default: () => ({}) },
  },
  emits: ["reset", "rebuilt"],
  setup(props, { emit }) {
    const busy = ref(false);
    const progress = ref(0);
    const message = ref("");
    const error = ref(null);
    const done = ref("");

    const movable = computed(() => Boolean(state.avatar?.rig?.joints_movable));
    // Re-rigged by the avatar builder, or only the pivots moved.
    const rebuild = computed(() => Boolean(state.avatar?.rig?.joints_rebuild));
    const moved = computed(() => Object.keys(props.moves));

    async function send(body, doneMessage) {
      if (busy.value) return;
      busy.value = true;
      error.value = null;
      done.value = "";
      try {
        const avatar = await api.moveJoints(state.avatar.id, body,
          (fraction, msg) => { progress.value = fraction; message.value = msg; });
        // Same avatar, new skeleton: keep its moves, swap its rig.
        state.avatar = { ...state.avatar, rig: avatar.rig, bones: avatar.bones,
                         joints_moved: avatar.joints_moved };
        done.value = typeof doneMessage === "function" ? doneMessage(avatar) : doneMessage;
        emit("rebuilt");
      } catch (err) {
        error.value = err.message;
      } finally {
        busy.value = false;
      }
    }

    // Say what happened, not what was asked: when the avatar builder can't
    // rebuild, the server moves the joints as pivots instead.
    const save = () => send({ positions: props.moves }, (avatar) =>
      avatar.joints_mode === "rebuild"
        ? "Done! The skeleton was rebuilt with your joints."
        : rebuild.value
          ? "The avatar builder couldn't rebuild the skeleton, so the joints " +
            "just moved: each turns about its new place."
          : "Done! The joints turn about their new places now.");
    const undo = () => send({ undo: true }, "The joints are back where they were.");

    return { busy, progress, message, error, done, movable, rebuild, moved, state,
             save, undo, reset: () => emit("reset"), pretty };
  },
  template: `
    <div class="move-builder joint-editor">
      <template v-if="movable">
        <p class="muted">Drag a dot to where that joint really is: an elbow
           at the bend, a hip at the top of the leg, the tail where the tail
           starts. Turn the model to drag it nearer or further.</p>
        <p v-if="rebuild" class="muted">Then rebuild the skeleton around them.
           The avatar builder works out again which parts of the model each
           joint moves; it takes a minute or so.</p>
        <p v-else class="muted">This model wasn't made by the avatar builder,
           so its joints just move: each one turns about its new place, but
           the same parts of the model follow it as before. Good for a joint
           that bends a bit off; a joint in the wrong body part needs a model
           from the avatar builder.</p>
        <p v-if="!moved.length" class="muted small">No joints moved yet.</p>
        <ul v-else class="joint-moves">
          <li v-for="name in moved" :key="name">{{ pretty(name) }}</li>
        </ul>
        <div class="row">
          <button class="primary" :disabled="busy || !moved.length" @click="save">
            {{ busy ? 'Moving…' : rebuild ? 'Rebuild the skeleton' : 'Move the joints' }}
          </button>
          <button class="ghost" :disabled="busy || !moved.length" @click="reset">
            Put the dots back
          </button>
          <button v-if="state.avatar.joints_moved" class="ghost" :disabled="busy" @click="undo">
            Undo the last move
          </button>
        </div>
        <div v-if="busy" class="progress">
          <div class="progress-bar" :style="{ width: (progress * 100) + '%' }"></div>
          <span>{{ message }}</span>
        </div>
        <p v-if="done" class="muted">{{ done }}</p>
      </template>
      <p v-else class="muted">The stick figure's joints can't be moved. Load
         a 3D model to move its joints.</p>
      <p v-if="error" class="error">{{ error }}</p>
    </div>
  `,
};

/** "L_elbow" -> "left elbow", "joint_chest" -> "chest". */
function pretty(name) {
  return name
    .replace(/^joint_/, "")
    .replace(/^L_/, "left ").replace(/^R_/, "right ")
    .replace(/_/g, " ");
}
