// Phase 1 — draw a character, get a rigged avatar back.

import { computed, onMounted, ref } from "vue";
import { api } from "../api.js";
import { PALETTE, shapeAt } from "../coloring.js";
import { generatePosedAvatar, setAvatar, goTo, state } from "../store.js";

export const StepSketch = {
  setup() {
    const canvas = ref(null);
    const busy = ref(false);
    const progress = ref(0);
    const message = ref("");
    const error = ref(null);
    const glbBusy = ref(false);
    const hasDrawing = ref(false);
    // The canvas holds an uploaded photo, which must never go through the
    // line pipeline: that traces it into black lines and drops its colours.
    const hasPhoto = ref(false);
    const renderPrompt = ref("");
    const renderStyle = ref("lines"); // "lines" | "animated"
    const renderBusy = ref(false);
    const renderProgress = ref(0);
    const renderMessage = ref("");
    const renderError = ref(null);
    const renderedImage = ref(null);
    const tool = ref("pen"); // "pen" | "brush" | "fill" | "eraser"
    const color = ref(PALETTE[0][1]);
    // Colors someone put on themselves: kept, where a plain line drawing
    // gets its colors from the image model.
    const hasColor = ref(false);
    const hint = ref("");
    const undoStack = ref([]);
    let renderedBlob = null;
    let renderedCreation = null; // the saved copies renderedBlob belongs to
    let ctx = null;
    // The canvas shows two layers: color (or a photo) under the drawn lines.
    let paint = null;
    let ink = null;
    let drawing = false;

    const PEN_WIDTH = 7;
    const BRUSH_WIDTH = 26;
    const ERASER_WIDTH = 28;
    const UNDO_HISTORY_LIMIT = 20;

    onMounted(() => {
      const el = canvas.value;
      // Fixed backing size keeps the exported image consistent whatever the
      // screen does; CSS scales it to fit.
      el.width = 640;
      el.height = 640;
      ctx = el.getContext("2d");
      [paint, ink] = [0, 1].map(() => {
        const layer = document.createElement("canvas");
        layer.width = el.width;
        layer.height = el.height;
        const g = layer.getContext("2d", { willReadFrequently: true });
        g.lineCap = g.lineJoin = "round";
        return g;
      });
      show();
    });

    function show() {
      const { width, height } = canvas.value;
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, width, height);
      ctx.drawImage(paint.canvas, 0, 0);
      ctx.drawImage(ink.canvas, 0, 0);
    }

    function pushUndoSnapshot() {
      const el = canvas.value;
      undoStack.value.push({
        layers: [paint, ink].map((g) => g.getImageData(0, 0, el.width, el.height)),
        hadColor: hasColor.value,
        hadDrawing: hasDrawing.value,
        hadPhoto: hasPhoto.value,
      });
      if (undoStack.value.length > UNDO_HISTORY_LIMIT) undoStack.value.shift();
    }

    function undo() {
      const entry = undoStack.value.pop();
      if (!entry) return;
      [paint, ink].forEach((g, i) => g.putImageData(entry.layers[i], 0, 0));
      show();
      hasColor.value = entry.hadColor;
      hint.value = "";
      hasDrawing.value = entry.hadDrawing;
      hasPhoto.value = entry.hadPhoto;
      clearRenderedImage();
    }

    function positionOf(event) {
      const rect = canvas.value.getBoundingClientRect();
      return {
        x: (event.clientX - rect.left) * (canvas.value.width / rect.width),
        y: (event.clientY - rect.top) * (canvas.value.height / rect.height),
      };
    }

    function start(event) {
      if (busy.value || renderBusy.value || glbBusy.value) return;
      hint.value = "";
      const { x, y } = positionOf(event);
      if (tool.value === "fill") { fillShape(x, y); return; }
      pushUndoSnapshot();
      clearRenderedImage();
      drawing = true;
      if (tool.value !== "eraser") hasDrawing.value = true;
      if (tool.value === "brush") hasColor.value = true;
      for (const g of layersInUse()) {
        g.globalCompositeOperation = tool.value === "eraser" ? "destination-out" : "source-over";
        g.strokeStyle = tool.value === "brush" ? color.value : "#1e293b";
        g.lineWidth = { pen: PEN_WIDTH, brush: BRUSH_WIDTH, eraser: ERASER_WIDTH }[tool.value];
        g.beginPath();
        g.moveTo(x, y);
      }
      canvas.value.setPointerCapture(event.pointerId);
      strokeTo(x + 0.1, y);                          // so a tap makes a dot
    }

    function layersInUse() {
      return { pen: [ink], brush: [paint], eraser: [paint, ink] }[tool.value];
    }

    function strokeTo(x, y) {
      for (const g of layersInUse()) { g.lineTo(x, y); g.stroke(); }
      show();
    }

    function fillShape(x, y) {
      const { width, height } = canvas.value;
      const lines = ink.getImageData(0, 0, width, height).data;
      const alpha = new Uint8Array(width * height);
      for (let i = 0; i < alpha.length; i++) alpha[i] = lines[i * 4 + 3];
      const shape = shapeAt(alpha, width, height, x, y);
      if (!shape) {
        hint.value = "That spot isn't closed in by lines. Tap inside a shape, or use the brush.";
        return;
      }
      pushUndoSnapshot();
      clearRenderedImage();
      const picture = paint.getImageData(0, 0, width, height);
      const rgb = [1, 3, 5].map((at) => parseInt(color.value.slice(at, at + 2), 16));
      shape.forEach((inside, i) => { if (inside) picture.data.set([...rgb, 255], i * 4); });
      paint.putImageData(picture, 0, 0);
      hasColor.value = true;
      show();
    }

    function pickColor(value) {
      color.value = value;
      if (tool.value !== "brush") tool.value = "fill";
    }

    function move(event) {
      if (!drawing) return;
      const { x, y } = positionOf(event);
      strokeTo(x, y);
    }

    function end() { drawing = false; }

    function clear() {
      for (const g of [paint, ink]) g.clearRect(0, 0, canvas.value.width, canvas.value.height);
      show();
      hasColor.value = false;
      hint.value = "";
      hasDrawing.value = false;
      hasPhoto.value = false;
      clearRenderedImage();
    }

    function clearCanvas() {
      pushUndoSnapshot();
      clear();
    }

    function drawBlobToCanvas(blob) {
      return new Promise((resolve, reject) => {
        const image = new Image();
        image.onload = () => {
          clear();
          // Fit the upload inside the square without distorting it.
          const scale = Math.min(canvas.value.width / image.width,
                                 canvas.value.height / image.height);
          const w = image.width * scale;
          const h = image.height * scale;
          paint.globalCompositeOperation = "source-over";
          paint.drawImage(image, (canvas.value.width - w) / 2,
                          (canvas.value.height - h) / 2, w, h);
          show();
          hasDrawing.value = true;
          URL.revokeObjectURL(image.src);
          resolve();
        };
        image.onerror = () => reject(new Error("Failed to load the selected file"));
        image.src = URL.createObjectURL(blob);
      });
    }

    async function cleanUpDrawing(blob, report = (text) => { message.value = text; }) {
      report("Cleaning up your drawing...");
      try {
        const { extractLineDrawing } = await import("/js/pipeline/pipeline.js");
        // White paper, not see-through: behind the default's transparency is
        // black, so a model that ignores alpha gets a solid black square.
        const { outputBlob } = await extractLineDrawing(
          blob, { outputBackground: "white" });
        return { blob: outputBlob, cleaned: true };
      } catch (err) {
        // A pipeline bug shouldn't block Phase 1 — fall back to the raw capture.
        console.warn("Line-extraction pipeline failed, using raw drawing:", err);
        return { blob, cleaned: false };
      } finally {
        report("");
      }
    }

    async function loadFile(event) {
      const file = event.target.files?.[0];
      if (!file || glbBusy.value) return;
      pushUndoSnapshot();
      busy.value = true;
      error.value = null;
      message.value = "Cutting out your photo...";
      try {
        // Background off, colours kept. drawBlobToCanvas lays the cut-out
        // on the canvas's white.
        await drawBlobToCanvas(await api.cutOutPhoto(file));
        hasPhoto.value = true;
      } catch (err) {
        error.value = err.message;
      } finally {
        busy.value = false;
        message.value = "";
        event.target.value = "";
      }
    }

    async function loadGlb(event) {
      const file = event.target.files?.[0];
      if (!file || busy.value || renderBusy.value || glbBusy.value) return;
      glbBusy.value = true;
      error.value = null;
      progress.value = 0;
      message.value = "Uploading your model...";
      try {
        const avatar = await api.sideloadAvatar(file, (fraction, msg) => {
          progress.value = fraction;
          message.value = msg;
        });
        setAvatar(avatar);
        goTo("pose");
      } catch (err) {
        error.value = err.message;
      } finally {
        glbBusy.value = false;
        event.target.value = "";
      }
    }

    function clearRenderedImage() {
      renderedBlob = null;
      renderedCreation = null;
      renderedImage.value = null;
      renderError.value = null;
    }

    // Redrawing needs to know what it is; neatening what's there doesn't.
    const needsPrompt = computed(() => renderStyle.value !== "lines"
      && !renderPrompt.value.trim());

    function canvasBlob() {
      return new Promise((resolve) => canvas.value.toBlob(resolve, "image/png"));
    }

    // The canvas as drawn, and the version the image model works from. The
    // clean-up turns everything into black lines, so anything colored skips it.
    async function drawingBlobs(report) {
      const raw = await canvasBlob();
      const image = hasPhoto.value || hasColor.value ? raw : (await cleanUpDrawing(raw, report)).blob;
      return { raw, image };
    }

    async function createAvatarFromImage(imageBlob, creationId, onProgress) {
      const avatar = await api.createAvatar(imageBlob, creationId, onProgress);
      setAvatar(avatar);
      return avatar;
    }

    async function bringToLife() {
      if (busy.value || renderBusy.value || glbBusy.value || !renderedBlob) return;
      busy.value = true;
      error.value = null;
      progress.value = 0;
      try {
        await createAvatarFromImage(renderedBlob, renderedCreation?.id, (fraction, msg) => {
          progress.value = fraction;
          message.value = msg;
        });
        // Fire-and-forget: shared state keeps the download available after
        // navigating to Teach.
        generatePosedAvatar();
        goTo("pose");
      } catch (err) {
        error.value = err.message;
      } finally {
        busy.value = false;
      }
    }

    function renderedResultBlob(result) {
      const binary = atob(result.image_base64);
      const bytes = new Uint8Array(binary.length);
      for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
      return new Blob([bytes], { type: `image/${result.output_format}` });
    }

    // Straight to the avatar builder, exactly as drawn: no image model.
    async function useAsDrawn() {
      if (renderBusy.value || busy.value || glbBusy.value || !hasDrawing.value) return;
      clearRenderedImage();
      renderedBlob = await canvasBlob();
      renderedImage.value = canvas.value.toDataURL("image/png");
    }

    async function renderImage() {
      if (renderBusy.value || busy.value || glbBusy.value
          || needsPrompt.value
          || !hasDrawing.value) return;
      renderBusy.value = true;
      renderProgress.value = 0;
      clearRenderedImage();
      try {
        const { raw, image } = await drawingBlobs(
          (text) => { renderMessage.value = text; });
        const result = await api.renderSketch(image, raw,
          renderPrompt.value.trim() || "a character",
          renderStyle.value === "lines" && (hasColor.value || hasPhoto.value)
            ? "colored" : renderStyle.value,
          (fraction, msg) => { renderProgress.value = fraction; renderMessage.value = msg; });
        renderedBlob = renderedResultBlob(result);
        renderedCreation = result.creation;
        state.creation = result.creation;
        renderedImage.value = `data:image/${result.output_format};base64,${result.image_base64}`;
      } catch (err) {
        renderError.value = err.message;
      } finally {
        renderBusy.value = false;
      }
    }

    return {
      canvas, busy, progress, message, error, hasDrawing,
      glbBusy,
      renderPrompt, renderStyle, renderBusy, renderError, renderedImage,
      tool, undoStack, color, hasColor, hint, palette: PALETTE, pickColor, useAsDrawn, needsPrompt,
      start, move, end, clearCanvas, loadFile, loadGlb, bringToLife, renderImage, undo,
      percent: computed(() => Math.round(progress.value * 100)),
      renderPercent: computed(() => Math.round(renderProgress.value * 100)),
      renderMessage,
    };
  },
  template: `
    <section class="step">
      <header class="step-head">
        <h2>Draw your character</h2>
        <p>A stick person works perfectly. We'll build a skeleton from it that
           you can teach to move.</p>
      </header>

      <div class="split">
        <div class="panel">
          <canvas ref="canvas" class="sketchpad"
                  @pointerdown="start" @pointermove="move"
                  @pointerup="end" @pointerleave="end"></canvas>
          <div class="tool-toggle">
            <button :class="{ active: tool === 'pen' }" title="Pen"
                    aria-label="Pen" @click="tool = 'pen'">
              <svg viewBox="0 0 24 24" width="16" height="16" fill="none"
                   stroke="currentColor" stroke-width="2" stroke-linecap="round"
                   stroke-linejoin="round" aria-hidden="true">
                <path d="M21.174 6.812a1 1 0 0 0-3.986-3.987L3.842 16.174a2 2 0 0 0-.5.83l-1.321 4.352a.5.5 0 0 0 .622.622l4.353-1.32a2 2 0 0 0 .83-.497z"/>
                <path d="m15 5 4 4"/>
              </svg>
            </button>
            <button :class="{ active: tool === 'brush' }" title="Color with a brush"
                    aria-label="Color with a brush" @click="tool = 'brush'">
              <svg viewBox="0 0 24 24" width="16" height="16" fill="none"
                   stroke="currentColor" stroke-width="2" stroke-linecap="round"
                   stroke-linejoin="round" aria-hidden="true">
                <path d="M9.5 13 19.6 2.9a1.5 1.5 0 0 1 2.1 2.1L11.5 15"/>
                <path d="M7 14a4 4 0 0 1 4 4c0 2.2-2 3.5-4.5 3.5C4 21.5 2.5 20.5 2 19c1.5 0 2-1 2-2a3 3 0 0 1 3-3z"/>
              </svg>
            </button>
            <button :class="{ active: tool === 'fill' }" title="Fill a shape"
                    aria-label="Fill a shape" @click="tool = 'fill'">
              <svg viewBox="0 0 24 24" width="16" height="16" fill="none"
                   stroke="currentColor" stroke-width="2" stroke-linecap="round"
                   stroke-linejoin="round" aria-hidden="true">
                <path d="m10 3 9 9-7.5 7.5a2 2 0 0 1-2.8 0l-6.2-6.2a2 2 0 0 1 0-2.8z"/>
                <path d="M3 12h15"/>
                <path d="M21 15s2 2.3 2 3.7a2 2 0 0 1-4 0c0-1.4 2-3.7 2-3.7z"/>
              </svg>
            </button>
            <button :class="{ active: tool === 'eraser' }" title="Eraser"
                    aria-label="Eraser" @click="tool = 'eraser'">
              <svg viewBox="0 0 24 24" width="16" height="16" fill="none"
                   stroke="currentColor" stroke-width="2" stroke-linecap="round"
                   stroke-linejoin="round" aria-hidden="true">
                <path d="m7 21-4.3-4.3c-1-1-1-2.5 0-3.4l9.6-9.6c1-1 2.5-1 3.4 0l5.6 5.6c1 1 1 2.5 0 3.4L13 21"/>
                <path d="M22 21H7"/>
                <path d="m5 11 9 9"/>
              </svg>
            </button>
          </div>
          <div class="palette" role="group" aria-label="Colors">
            <button v-for="[name, value] in palette" :key="value"
                    :class="{ active: color === value }" :title="name"
                    :aria-label="name" :aria-pressed="color === value"
                    :style="{ background: value }" @click="pickColor(value)"></button>
            <label class="any-color" title="Any color">
              <input type="color" aria-label="Any color" :value="color"
                     @input="pickColor($event.target.value)">
            </label>
          </div>
          <p class="muted" v-if="hint" role="status">{{ hint }}</p>
          <div class="row">
            <button class="ghost"
                    :disabled="!undoStack.length || busy || renderBusy || glbBusy"
                    @click="undo">Undo</button>
            <button class="ghost" :disabled="busy || renderBusy || glbBusy"
                    @click="clearCanvas">Clear</button>
            <label class="ghost file">
              Upload a photo
              <input type="file" accept="image/*"
                     :disabled="busy || renderBusy || glbBusy"
                     @change="loadFile" hidden>
            </label>
          </div>
        </div>

        <div class="panel">
          <h4>Rendering prompt</h4>
          <div class="prompt-row">
            <input v-model="renderPrompt" type="text"
                   placeholder="e.g. a friendly robot with a cape, bold colors"
                   @keyup.enter="renderImage"
                   :disabled="renderBusy || busy || glbBusy">
            <button class="primary"
                    :disabled="renderBusy || busy || glbBusy
                               || needsPrompt || !hasDrawing"
                    @click="renderImage">
              {{ renderBusy ? 'Rendering…' : 'Render' }}
            </button>
          </div>
          <div class="render-segmented two" role="group" aria-label="Render style">
            <button :class="{ active: renderStyle === 'lines' }"
                    :disabled="renderBusy || busy || glbBusy"
                    @click="renderStyle = 'lines'">Use my drawing</button>
            <button :class="{ active: renderStyle === 'animated' }"
                    :disabled="renderBusy || busy || glbBusy"
                    @click="renderStyle = 'animated'">Turn into a cartoon</button>
          </div>
          <p class="muted" v-if="!hasDrawing">Draw something
             on the left first.</p>
          <p class="muted" v-else>
             <template v-if="renderStyle === 'lines'">Tidies wobbly lines and
             {{ hasColor ? 'keeps your colors' : 'picks colors for you' }}.</template>
             <template v-else>Redraws it as a cartoon, which may change its
             shape.</template>
             Sends your drawing and this prompt to a fal.ai image model.</p>
          <div class="row as-drawn" v-if="renderStyle === 'lines'">
            <button class="ghost" :disabled="!hasDrawing || renderBusy || busy || glbBusy"
                    @click="useAsDrawn">Skip the tidying</button>
          </div>

          <div v-if="renderBusy" class="progress">
            <div class="progress-bar" :style="{ width: renderPercent + '%' }"></div>
            <span>{{ renderMessage }}</span>
          </div>
          <p v-if="renderError" class="error">{{ renderError }}</p>

          <img v-if="renderedImage" :src="renderedImage" alt="Rendered avatar"
               class="rendered-image">

          <button class="primary"
                  :disabled="!renderedImage || busy || renderBusy || glbBusy"
                  @click="bringToLife">
            {{ busy ? 'Working…' : 'Bring it to life' }}
          </button>
          <p class="muted">Pick your picture above, then build its skeleton and
             open Teach.</p>

          <div v-if="busy || glbBusy" class="progress">
            <div class="progress-bar" :style="{ width: percent + '%' }"></div>
            <span>{{ message }}</span>
          </div>

          <div class="sideload-row">
            <span class="muted">Already have a rigged model?</span>
            <label class="ghost file"
                   :class="{ disabled: busy || renderBusy || glbBusy }">
              {{ glbBusy ? 'Loading…' : 'Load GLB' }}
              <input type="file" accept=".glb,model/gltf-binary"
                     :disabled="busy || renderBusy || glbBusy"
                     @change="loadGlb" hidden>
            </label>
          </div>
          <p v-if="error" class="error">{{ error }}</p>
        </div>
      </div>
    </section>
  `,
};
