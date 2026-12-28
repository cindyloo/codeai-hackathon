// Download the 3D model with its moves, as a GLB or a USDZ.
//
// Give it a runId for what one training round learned, or an avatarId for the
// avatar with every move on its Play list and the one on screen.

import { computed, ref, watch } from "vue";
import { api } from "../api.js";
import { state } from "../store.js";

const FORMATS = [
  { id: "glb", label: "GLB",
    hint: "For Blender, games and loading back in here. Each move is separate." },
  { id: "usdz", label: "USDZ (iPhone)",
    hint: "For iPhone, iPad and Mac. The moves play one after another." },
];

export const ModelDownload = {
  props: {
    avatarId: { type: String, default: null },
    runId: { type: String, default: null },
    label: { type: String, default: "Download 3D model" },
  },
  setup(props) {
    const format = ref("glb");
    const busy = ref(false);
    const error = ref(null);
    const readyUrl = ref(null);
    const hint = computed(() => FORMATS.find((f) => f.id === format.value).hint);

    // A finished file is only right for the model and format it was made for.
    watch([format, () => props.avatarId, () => props.runId], () => {
      error.value = null;
      readyUrl.value = null;
    });

    function save(url) {
      const link = document.createElement("a");
      link.href = url;
      link.download = "";
      document.body.append(link);
      link.click();
      link.remove();
    }

    async function download() {
      error.value = null;
      readyUrl.value = null;
      if (format.value === "glb") {
        save(props.runId ? api.exportGlbUrl(props.runId)
          : api.exportAvatarGlbUrl(props.avatarId, state.activeClip?.id));
        return;
      }
      busy.value = true;
      const asked = props.runId || props.avatarId;
      try {
        const url = await api.makeUsdz(
          { ...props, clipId: state.activeClip?.id });
        if (asked !== (props.runId || props.avatarId)) return;
        readyUrl.value = url;
        save(url);
        // Not for long: the next move they teach isn't in this file.
        setTimeout(() => {
          if (readyUrl.value === url) readyUrl.value = null;
        }, 60000);
      } catch (err) {
        error.value = err.message;
      } finally {
        busy.value = false;
      }
    }

    return { FORMATS, busy, download, error, format, hint, readyUrl };
  },
  template: `
    <span class="model-download">
      <select v-model="format" :disabled="busy" :title="hint"
              aria-label="File type for the 3D model">
        <option v-for="f in FORMATS" :key="f.id" :value="f.id">{{ f.label }}</option>
      </select>
      <button class="ghost" :disabled="busy" :title="hint" @click="download">
        {{ busy ? "Making your USDZ…" : label }}
      </button>
      <small v-if="error" class="error" role="alert">{{ error }}</small>
      <small v-else-if="readyUrl" class="muted">
        Didn't save? <a :href="readyUrl" download>Get it here</a>
      </small>
      <small v-else class="muted format-hint">{{ hint }}</small>
    </span>
  `,
};
