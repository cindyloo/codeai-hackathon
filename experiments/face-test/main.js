import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { FaceLandmarker, FilesetResolver } from "./vendor/tasks-vision/vision_bundle.mjs";
import { createFeature, expressionFor, faceParts } from "./features.js";
import { createMouth } from "./mouth.js";

const $ = (id) => document.getElementById(id);
const stage = $("stage"), ink = $("ink"), pen = ink.getContext("2d");
const REST = { closed: 0, wide: 0, up: 0, down: 0,
  open: 0, smileLeft: 0, smileRight: 0, frown: 0, pucker: 0 };
const state = { marks: [], features: [], scores: null, face: null, relaxed: null, wearing: false, settling: null, live: false, tracing: null, trace: [] };

// -- the character -------------------------------------------------------
const renderer = new THREE.WebGLRenderer({ canvas: $("view"), antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xeef2f7);
scene.add(new THREE.HemisphereLight(0xffffff, 0xb8c4d6, 2.2));
const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(2, 4, 5); scene.add(sun);
const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 100);
const controls = new OrbitControls(camera, $("view"));
controls.zoomToCursor = true;
let character, mixer, middle = 0;

function resize() {
  const { clientWidth: w, clientHeight: h } = stage;
  renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
  ink.width = w; ink.height = h;
}
new ResizeObserver(resize).observe(stage); resize();

async function loadCharacter() {
  const gltf = await new GLTFLoader().loadAsync("./horse.glb");
  gltf.scene.traverse((o) => { if (o.isSkinnedMesh) { character = o; o.frustumCulled = false; } });
  scene.add(gltf.scene); gltf.scene.updateWorldMatrix(true, true);
  const box = new THREE.Box3().setFromObject(gltf.scene);
  const size = box.getSize(new THREE.Vector3()).length();
  box.getCenter(controls.target); middle = controls.target.x;
  camera.position.copy(controls.target).add(new THREE.Vector3(0, size * 0.1, size * 1.5));
  controls.minDistance = size * 0.1; controls.update();
  mixer = new THREE.AnimationMixer(gltf.scene);
  gltf.animations.forEach((clip, i) => $("move").add(new Option(clip.name || `Move ${i + 1}`, i)));
  $("move").onchange = () => {
    mixer.stopAllAction();
    const clip = gltf.animations[$("move").value];
    if ($("move").value !== "" && clip) mixer.clipAction(clip).play();
    else character.skeleton.pose();
  };
  hint("");
}

// -- marking -------------------------------------------------------------
const hint = (text) => { $("hint").textContent = text; };
const PROMPTS = { eye: "Draw a loop around one eye", brow: "Draw a loop around one eyebrow",
  mouth: "Tap the mouth", newBrow: "Draw the shape of a new eyebrow" };

function startTracing(kind) {
  if (state.tracing === kind) return stopTracing();
  state.tracing = kind; state.trace = [];
  // Standing still, both sides of the body match, so a mark can be mirrored.
  $("move").value = ""; $("move").onchange();
  stage.classList.add("tracing"); hint(PROMPTS[kind]);
}
function stopTracing() {
  state.tracing = null; stage.classList.remove("tracing");
  pen.clearRect(0, 0, ink.width, ink.height); hint("");
}
for (const kind of Object.keys(PROMPTS)) $(kind).onclick = () => startTracing(kind);

const at = (e) => { const r = ink.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; };
ink.onpointerdown = (e) => { ink.setPointerCapture(e.pointerId); state.trace = [at(e)]; };
ink.onpointermove = (e) => {
  if (!state.trace.length || !e.buttons) return;
  state.trace.push(at(e));
  pen.clearRect(0, 0, ink.width, ink.height); pen.beginPath();
  state.trace.forEach((p) => pen.lineTo(p.x, p.y)); pen.closePath();
  pen.lineWidth = 3; pen.strokeStyle = "#f59e0b"; pen.stroke();
};
ink.onpointerup = () => {
  const { trace, tracing: kind } = state;
  const xs = trace.map((p) => p.x), ys = trace.map((p) => p.y);
  const big = trace.length > 4 && Math.max(...xs) - Math.min(...xs) > 6 && Math.max(...ys) - Math.min(...ys) > 4;
  if (state.tracing === "mouth") {
    const c = { x: (Math.min(...xs) + Math.max(...xs)) / 2, y: (Math.min(...ys) + Math.max(...ys)) / 2 };
    const spots = big ? trace : [0, 1, 2, 3, 4, 5, 6, 7].map((i) => ({ x: c.x + 6 * Math.cos(i), y: c.y + 6 * Math.sin(i) }));
    addFeature(kind, spots.map(toView)); return;
  }
  if (!big) { state.trace = []; hint("Draw a bigger loop, or zoom in first"); return; }
  addFeature(kind, trace.map(toView));
};
const toView = (p) => ({ x: (p.x / ink.width) * 2 - 1, y: 1 - (p.y / ink.height) * 2 });

function addFeature(kind, points) {
  const make = (view, trace) => (kind === "mouth" ? createMouth : createFeature)({ kind, points: trace, mesh: character, camera: view, renderer, scene, middle });
  const first = make(camera, points);
  stopTracing();
  if (!first) { hint("That loop missed the character. Try again."); return null; }
  const mark = [first];
  if (first.side && $("both").checked) {
    // The same trace, seen from the same place on the other side.
    const other = camera.clone(), flip = (v) => { v.x = 2 * middle - v.x; return v; };
    flip(other.position); other.lookAt(flip(controls.target.clone())); other.updateMatrixWorld();
    const twin = make(other, points.map((p) => ({ x: -p.x, y: p.y })));
    if (twin && twin.side !== first.side) mark.push(twin); else twin?.remove();
  }
  state.marks.push(mark); describeMarks(); return mark;
}
$("undo").onclick = () => { state.marks.pop()?.forEach((f) => f.remove()); describeMarks(); };

function describeMarks() {
  state.features = state.marks.flat();
  const count = (test, one) => {
    const n = state.features.filter(test).length; return n ? `${n} ${one}${n > 1 ? "s" : ""}` : null;
  };
  const mouths = state.marks.filter(([f]) => f.kind === "mouth").length;
  $("marks").textContent = [count((f) => f.kind === "eye", "eye"), count((f) => /brow/i.test(f.kind), "eyebrow"),
    mouths ? "mouth" : null].filter(Boolean).join(", ") || "Nothing marked yet.";
  $("undo").disabled = !state.marks.length;
}

// -- your face -----------------------------------------------------------
const picture = document.createElement("canvas"), pictureCtx = picture.getContext("2d", { willReadFrequently: true });
let landmarker, mode;

async function readyFor(wanted) {
  if (!landmarker) {
    const files = await FilesetResolver.forVisionTasks("./vendor/tasks-vision/wasm");
    landmarker = await FaceLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: "./vendor/face_landmarker.task" },
      runningMode: wanted, numFaces: 1, outputFaceBlendshapes: true });
  } else if (mode !== wanted) await landmarker.setOptions({ runningMode: wanted });
  mode = wanted;
}

/** Read one picture. Returns false when there is no face in it. */
function readFace(source, width, height) {
  if (picture.width !== width || picture.height !== height) { picture.width = width; picture.height = height; }
  pictureCtx.drawImage(source, 0, 0, width, height);
  const found = mode === "VIDEO" ? landmarker.detectForVideo(picture, performance.now()) : landmarker.detect(picture);
  const points = found.faceLandmarks[0];
  state.face = points ? faceParts(points, picture) : null;
  if (points) state.scores = Object.fromEntries(found.faceBlendshapes[0].categories.map((c) => [c.categoryName, c.score]));
  drawPreview();
  return Boolean(points);
}

/** The picture with what was found drawn on it, so you can see it working. */
function drawPreview() {
  const view = $("photo"), g = view.getContext("2d");
  view.hidden = false; view.width = picture.width; view.height = picture.height;
  g.drawImage(picture, 0, 0);
  if (!state.face) return;
  g.lineWidth = Math.max(2, view.width / 220); g.strokeStyle = "#22d3ee";
  for (const part of [state.face.eyes.Left, state.face.eyes.Right, state.face.mouth]) {
    g.beginPath(); part.outline.forEach((p) => g.lineTo(p.x, p.y)); g.closePath(); g.stroke();
  }
}

async function learn(source, width, height) {
  try {
    stopCamera(); await readyFor("IMAGE"); $("photo").classList.remove("mirror");
    state.relaxed = null; state.relaxedGap = 0;
    if (!readFace(source, width, height)) throw new Error("I couldn't find a face in that picture. Try one facing the camera with more light.");
    $("problem").textContent = ""; wear(true); showScores();
  } catch (err) { console.error(err); $("problem").textContent = err.message; }
}
function wear(on) {
  state.wearing = on; $("make").disabled = $("relax").disabled = !state.scores;
}
function showScores() {
  const e = expressionFor(state.scores, state.relaxed, null, Number($("more").value));
  $("scores").innerHTML = [["Eyes closed", e.closed], ["Eyes wide", e.wide], ["Brows up", e.up], ["Brows down", e.down],
    ["Mouth open", e.open], ["Smile", (e.smileLeft + e.smileRight) / 2], ["Frown", e.frown], ["Pucker", e.pucker]]
    .map(([name, v]) => `<tr><td>${name}</td><td><meter value="${v}"></meter></td></tr>`).join("");
}
const video = $("video");
function stopCamera() {
  video.srcObject?.getTracks().forEach((t) => t.stop());
  video.srcObject = null; state.live = false; describeCamera();
}
function describeCamera() {
  const on = Boolean(video.srcObject);
  $("camera").textContent = on ? "Turn off camera" : "Turn on camera";
  $("snap").disabled = $("relaxed").disabled = !on;
  $("snap").textContent = on && !state.live ? "Go live again" : "Freeze this face";
}
/** Learn what your face looks like at rest, so only changes from it count. */
function settle() {
  state.relaxed = null; state.relaxedGap = 0; state.settling = { until: performance.now() + 1300, seen: [], gap: 0 };
  hint("Relax your face for a moment…");
}
$("camera").onclick = async () => {
  if (video.srcObject) { stopCamera(); hint(""); return; }
  try {
    $("camera").disabled = true; hint("Starting…");
    video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, facingMode: "user" }, audio: false });
    await video.play(); await readyFor("VIDEO");
    $("problem").textContent = ""; $("photo").classList.add("mirror");
    state.live = true; settle();
  } catch (err) {
    console.error(err); stopCamera(); hint("");
    $("problem").textContent = `The camera didn't start (${err.name}). You can choose a photo instead.`;
  } finally { $("camera").disabled = false; describeCamera(); }
};
$("snap").onclick = () => { state.live = !state.live; describeCamera(); };
$("relaxed").onclick = () => { state.live = true; describeCamera(); settle(); };

let lastFrame = -1;
function followCamera() {
  if (!state.live || video.readyState < 2 || video.currentTime === lastFrame) return;
  lastFrame = video.currentTime;
  const found = readFace(video, video.videoWidth, video.videoHeight);
  $("problem").textContent = found ? "" : "I can't see a face. Move into view, with some light on you.";
  if (!found) return;
  const { settling } = state;
  if (settling) {
    settling.seen.push(state.scores); settling.gap += state.face.gap;
    if (performance.now() < settling.until || settling.seen.length < 5) return;
    state.relaxed = Object.fromEntries(Object.keys(state.scores).map((k) =>
      [k, settling.seen.reduce((sum, one) => sum + one[k], 0) / settling.seen.length]));
    state.relaxedGap = settling.gap / settling.seen.length;
    state.settling = null; hint("Now make a face!"); setTimeout(() => hint(""), 2500);
    wear(true);
  }
  showScores();
}
$("file").onchange = async (e) => {
  const file = e.target.files[0]; if (!file) return;
  const bitmap = await createImageBitmap(file), scale = Math.min(1, 1024 / Math.max(bitmap.width, bitmap.height));
  await learn(bitmap, Math.round(bitmap.width * scale), Math.round(bitmap.height * scale)); e.target.value = "";
};
$("make").onclick = () => wear(true);
$("relax").onclick = () => wear(false);
$("more").oninput = () => { if (state.scores) showScores(); };

// -- recording ----------------------------------------------------------
let recorder = null;
$("record").onclick = async () => {
  if (recorder) { recorder.stop(); return; }
  let voice = null;
  try {
    if ($("voice").checked) voice = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) { $("problem").textContent = `The microphone didn't start (${err.name}), so this has no sound.`; }
  // Only the character is filmed, never the camera picture beside it.
  const film = $("view").captureStream(30); voice?.getAudioTracks().forEach((t) => film.addTrack(t));
  const type = ["video/mp4", "video/webm"].find((t) => MediaRecorder.isTypeSupported(t));
  const parts = []; recorder = new MediaRecorder(film, { mimeType: type, videoBitsPerSecond: 8e6 });
  recorder.ondataavailable = (e) => { if (e.data.size) parts.push(e.data); };
  recorder.onstop = () => {
    voice?.getTracks().forEach((t) => t.stop());
    recorder = null; $("record").textContent = "Record a movie"; $("record").classList.remove("on");
    const link = document.createElement("a"), blob = new Blob(parts, { type });
    link.href = URL.createObjectURL(blob); link.download = `my-face-movie.${type.split("/")[1]}`; link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 10000); state.movie = blob;
  };
  recorder.start(); $("record").textContent = "Stop and save"; $("record").classList.add("on");
};

// -- every frame ---------------------------------------------------------
const clock = new THREE.Clock();
let nextBlink = 0, now = 0;
function frame() {
  const dt = Math.min(clock.getDelta(), 0.1); now += dt;
  mixer?.update(dt); controls.update(); followCamera();
  const real = $("real").checked && state.wearing && state.face;
  if (now > nextBlink + 0.24) nextBlink = now + 1.5 + Math.random() * 3.5;   // uneven, like a real one
  const blink = $("blinks").checked && now > nextBlink ? Math.sin(((now - nextBlink) / 0.24) * Math.PI) : 0;
  for (const f of state.features) {
    if (real && !/brow/i.test(f.kind)) { f.wear(state.face, 0.75 + Number($("more").value) * 0.2); continue; }
    const goal = state.wearing && state.scores
      ? expressionFor(state.scores, state.relaxed, f.side, Number($("more").value)) : REST;
    if (goal !== REST && state.face) {
      goal.open = Math.max(goal.open, Math.min(1, Math.max(0, state.face.gap - (state.relaxedGap || 0) - 0.03) * 2 * Number($("more").value)));
    }
    f.now ??= { ...REST };
    for (const k in REST) {
      f.now[k] += (goal[k] - f.now[k]) * (1 - Math.exp(-dt * (k === "open" ? 45 : 20)));
      if (Math.abs(goal[k] - f.now[k]) < 0.004) f.now[k] = goal[k];
    }
    f.set({ ...f.now, colour: $("inside").value, closed: Math.max(f.now.closed, blink) });
  }
  renderer.render(scene, camera);
}
await loadCharacter();
renderer.setAnimationLoop(frame);
window.faceTest = { state, camera, controls, addFeature, learn, frame, THREE, get character() { return character; } };
