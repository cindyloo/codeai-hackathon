// Phase 2 — describe a move in words, get a clip of poses back.

import { computed, onMounted, ref } from "vue";
import { api } from "../api.js";
import { bothSidesKeyframes, hasOtherSide } from "../pose.js";
import { addClip, avatarRest, goTo, isModelClip, refreshBehaviours, state } from "../store.js";
import { AvatarCanvas } from "./AvatarCanvas.js";
import { MoveBuilder } from "./MoveBuilder.js";
import { JointEditor } from "./JointEditor.js";
import { MoveCombiner } from "./MoveCombiner.js";

// Ideas thought of for an avatar, so coming back to Teach doesn't ask again.
const thoughtOf = new Map();

export const StepPose = {
  components: { AvatarCanvas, JointEditor, MoveBuilder, MoveCombiner },
  setup() {
    // What this body can do: the server's list at once, then better ones if
    // its language model has any.
    const ideas = ref(thoughtOf.get(state.avatar.id) || state.avatar.ideas || []);
    const learned = ref([]);       // other people's moves that suit it
    const learning = ref(null);
    onMounted(async () => {
      const { id } = state.avatar;
      // Extras: without them the step still works, so failures stay quiet.
      api.learnedMoves(id).then((moves) => { learned.value = moves; }).catch(() => {});
      if (thoughtOf.has(id)) return;
      try {
        const found = await api.thinkOfIdeas(id);
        thoughtOf.set(id, found);
        ideas.value = found;
      } catch { /* the first list stays */ }
    });
    const prompt = ref(ideas.value[0] || "");
    const busy = ref(false);
    const progress = ref(0);
    const message = ref("");
    const error = ref(null);
    const saved = ref(null);
    // Building a move by hand ("build") or combining moves ("combine") takes
    // over the canvas: the sliders' live pose, the captured poses played, or
    // the combination as it's put together. Moving joints ("joints") turns
    // it into dots to drag.
    const mode = ref("");
    const building = computed(() => mode.value === "build" || mode.value === "combine");
    const dragged = ref(null);
    const grabbed = ref(null);
    const jointMoves = ref({});
    const jointCanvas = ref(null);
    const builder = ref(null);
    const builderPreview = ref({ pose: null, clip: null });
    // The usual view and the builder share one canvas, so pulling the body in
    // the usual view can open the builder without letting go of it.
    const shown = computed(() => (building.value ? builderPreview.value
      : { pose: avatarRest(), clip: state.activeClip }));
    function pulled(pose) {
      dragged.value = pose;
      if (mode.value === "build") return;
      builderPreview.value = { pose, clip: null };
      mode.value = "build";
    }

    async function generate() {
      if (!prompt.value.trim() || busy.value) return;
      busy.value = true;
      error.value = null;
      try {
        const clip = await api.createPose(state.avatar.id, prompt.value,
          (fraction, msg) => { progress.value = fraction; message.value = msg; });
        addClip(clip);
        // Show it: with the builder, combiner or joint dots open, the canvas
        // shows those, and the new move would only appear in the list.
        mode.value = "";
      } catch (err) {
        error.value = err.message;
      } finally {
        busy.value = false;
      }
    }

    async function saveAsBehaviour(clip) {
      // Untrained: this is the move as the model imagined it, not something the
      // avatar has learned yet. The playground marks the difference.
      await api.saveBehaviour({
        avatar_id: state.avatar.id, clip_id: clip.id, name: clip.name,
      });
      await refreshBehaviours();
      saved.value = clip.id;
      setTimeout(() => { saved.value = null; }, 1800);
    }

    // A new move: this one, then the same on the other side.
    const BOTH_SIDES = " (both sides)";
    const mirroring = ref(null);
    const canMirror = (clip) => !clip.name.endsWith(BOTH_SIDES) && hasOtherSide(clip);
    async function addOtherSide(clip) {
      if (mirroring.value) return;
      error.value = null;
      const keyframes = bothSidesKeyframes(clip, avatarRest());
      if (!keyframes.length) {
        error.value = "That move is too long to play on both sides.";
        return;
      }
      mirroring.value = clip.id;
      try {
        addClip(await api.createClip({
          name: clip.name.slice(0, 60 - BOTH_SIDES.length) + BOTH_SIDES,
          fps: clip.fps || 24, loop: true, keyframes,
        }));
        mode.value = "";
      } catch (err) {
        error.value = err.message;
      } finally {
        mirroring.value = null;
      }
    }

    async function useLearned(move) {
      if (learning.value) return;
      learning.value = move.id;
      error.value = null;
      try {
        addClip(await api.useLearnedMove(state.avatar.id, move.id));
        mode.value = "";
      } catch (err) {
        error.value = err.message;
      } finally {
        learning.value = null;
      }
    }

    // Built-in moves are saved as behaviours when the avatar loads and are
    // never trained, so they get neither button.
    const fromModel = isModelClip;

    return {
      prompt, busy, progress, message, error, state, saved, fromModel,
      ideas, learned, learning, useLearned, generate, saveAsBehaviour, goTo, building, builderPreview, mode, shown, pulled,
      dragged, grabbed, jointMoves, jointCanvas, mirroring, addOtherSide, canMirror,
      builder, resetPose: () => builder.value?.resetSliders(),
      undoPull: () => builder.value?.undo(),
      canUndo: computed(() => Boolean(builder.value?.canUndo)),
      released: () => builder.value?.remember(),
      resetJoints: () => jointCanvas.value?.resetJointMoves(),
      select: (clip) => { mode.value = ""; state.activeClip = clip; },
      open: (which) => {
        builderPreview.value = { pose: null, clip: null };
        dragged.value = null;
        mode.value = mode.value === which ? "" : which;
      },
      builderSaved: () => { mode.value = ""; },
      use: (text) => { prompt.value = text; generate(); },
    };
  },
  template: `
    <section class="step">
      <header class="step-head">
        <h2>Tell your avatar what to do</h2>
        <p>Describe a move in your own words. A language model turns your words
           into positions for each joint.</p>
      </header>

      <div class="split">
        <div class="panel">
          <div class="prompt-row">
            <input v-model="prompt" :placeholder="'e.g. ' + (ideas[0] || 'nods')"
                   @keyup.enter="generate" :disabled="busy">
            <button class="primary" :disabled="busy || !prompt.trim()"
                    @click="generate">
              {{ busy ? 'Thinking…' : 'Make the move' }}
            </button>
          </div>

          <div class="chips">
            <button v-for="s in ideas" :key="s" class="chip"
                    :disabled="busy" @click="use(s)">{{ s }}</button>
          </div>

          <template v-if="learned.length">
            <h4>Learned from characters like yours</h4>
            <div class="chips">
              <button v-for="m in learned" :key="m.id" class="chip"
                      :disabled="busy || Boolean(learning)"
                      :title="m.odd ? 'Made for a very different body. Could get weird!' : ''"
                      @click="useLearned(m)">{{ m.name }}{{ m.odd ? ' (weird!)' : '' }}</button>
            </div>
          </template>

          <div v-if="busy" class="progress">
            <div class="progress-bar" :style="{ width: (progress*100) + '%' }"></div>
            <span>{{ message }}</span>
          </div>
          <p v-if="error" class="error">{{ error }}</p>

          <div class="row">
            <button class="ghost" :class="{ active: mode === 'build' }"
                    @click="open('build')">
              {{ mode === 'build' ? 'Close the builder' : 'Build a move by hand' }}
            </button>
            <button class="ghost" :class="{ active: mode === 'combine' }"
                    :disabled="state.clips.length < 1" @click="open('combine')">
              {{ mode === 'combine' ? 'Close the combiner' : 'Combine moves' }}
            </button>
            <button v-if="state.avatar.rig.format === 'glb'" class="ghost"
                    :class="{ active: mode === 'joints' }" @click="open('joints')">
              {{ mode === 'joints' ? 'Done moving joints' : 'Move joints' }}
            </button>
          </div>
          <JointEditor v-if="mode === 'joints'" :moves="jointMoves"
                       @reset="resetJoints" />
          <MoveBuilder v-if="mode === 'build'" ref="builder" :dragged="dragged"
                       :grabbed="grabbed"
                       @preview="builderPreview = $event"
                       @saved="builderSaved" />
          <MoveCombiner v-if="mode === 'combine'"
                        @preview="builderPreview = $event"
                        @saved="builderSaved" />

          <h3 v-if="state.clips.length">Moves you've made</h3>
          <p v-if="state.clips.length" class="muted small">Moves you save can be
             offered to other people's characters, without their names or
             your drawing.</p>
          <ul class="clip-list">
            <li v-for="clip in state.clips" :key="clip.id"
                :class="{ active: state.activeClip?.id === clip.id }"
                @click="select(clip)">
              <div>
                <strong>{{ clip.name }}</strong>
                <small>{{ fromModel(clip) ? 'from your model · ' : '' }}{{ clip.keyframes.length }} poses ·
                       {{ clip.duration.toFixed(1) }}s</small>
              </div>
              <div class="clip-actions">
                <button v-if="canMirror(clip)" class="ghost small"
                        :disabled="Boolean(mirroring)"
                        title="Make a move that does this, then the same on the other side"
                        @click.stop="addOtherSide(clip)">
                  {{ mirroring === clip.id ? 'Adding…' : '+ Other side' }}
                </button>
                <button v-if="!fromModel(clip)" class="ghost small"
                        @click.stop="saveAsBehaviour(clip)">
                  {{ saved === clip.id ? 'Saved!' : 'Save' }}
                </button>
                <!-- A built-in move is already a finished animation; training
                     toward it would only give back a worse copy. -->
                <button v-if="!fromModel(clip)" class="primary small"
                        @click.stop="select(clip); goTo('train')">
                  Train it
                </button>
              </div>
            </li>
          </ul>
        </div>

        <div class="panel">
          <AvatarCanvas v-if="mode === 'joints'" ref="jointCanvas" :rig="state.avatar.rig"
                        :editJoints="Boolean(state.avatar.rig.joints_movable)"
                        @jointMoves="jointMoves = $event"
                        label="Joints" />
          <AvatarCanvas v-else :key="mode === 'combine' ? 'combine' : 'main'"
                        :posable="mode !== 'combine'" :touchPulls="mode === 'build'"
                        @grabbed="grabbed = $event" @posed="pulled"
                        @released="released" :rig="state.avatar.rig"
                        :pose="shown.pose" :stretch="shown.stretch || 0" :clip="shown.clip"
                        :label="mode === 'combine' ? (shown.clip ? 'Combined' : 'Pick some moves')
                               : mode === 'build' ? (shown.clip ? 'Your poses' : 'Sliders')
                               : shown.clip ? shown.clip.name : 'Waiting'" />
          <div v-if="mode === 'build'" class="row">
            <button class="ghost" :disabled="!canUndo" @click="undoPull"
                    title="Take back the last pull or slider change. Press again to go further back.">Undo</button>
            <button class="ghost" @click="resetPose"
                    title="Untwist everything. Poses you've added are kept.">Reset pose</button>
          </div>
          <p v-if="!mode"><strong>Hold Shift and drag</strong> a leg, an arm or
            any other part to pull it. Drag without Shift to turn the model.</p>
          <p class="muted" v-if="mode === 'joints'">
            Blue dots are joints. Drag one to move it; moved ones turn pink.
            Drag anywhere else to turn the model.
          </p>
          <p class="muted" v-else-if="mode === 'combine'">
            Each part of the body plays the move you picked for it, all at
            once. Try a tail wag with a fin flap at 2× speed.
          </p>
          <p class="muted" v-else-if="building">
            <strong>Hold Shift and drag</strong> any part of your avatar to pull
            it (on a touch screen, just drag it), or use the sliders, then add
            the pose. Add a few to make it move. Drag without Shift to turn the
            model.
          </p>
          <p class="muted" v-else-if="!state.activeClip">
            Make a move and it'll play here on a loop.
          </p>
          <p class="muted" v-else>
            This is what the model <em>imagined</em>. Your avatar hasn't learned
            it yet — that's the next step.
          </p>
        </div>
      </div>
    </section>
  `,
};
