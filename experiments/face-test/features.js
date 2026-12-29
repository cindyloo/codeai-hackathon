/**
 * Painted-on eyes and eyebrows, brought to life.
 *
 * A character is one surface with one picture on it, so there is no eyelid to
 * close. Each traced feature therefore gets a thin patch: the character's own
 * triangles under the trace, drawn again with a small canvas as their picture.
 * The canvas is empty at rest (the original shows through untouched) and is
 * painted on to close an eye or shift a brow, in colours lifted from the
 * character. The patch shares the character's skeleton, so it follows moves.
 */
import * as THREE from "three";

const SIZE = 256;          // canvas pixels per patch
const DEPTH_CELLS = 96;    // grid used to tell visible triangles from hidden

export const canvas2d = (n = SIZE) => {
  const c = document.createElement("canvas");
  c.width = c.height = n;
  return c;
};
const clamp01 = (v) => Math.min(1, Math.max(0, v));

/** The square of screen around a trace, with room to move, in NDC. */
function regionOf(points, aspect) {
  const xs = points.map((p) => p.x), ys = points.map((p) => p.y);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  // NDC is stretched by the aspect; half sizes are kept square on screen.
  const halfY = Math.max((x1 - x0) * aspect, y1 - y0) * 0.95;
  return { cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, halfX: halfY / aspect, halfY };
}

/** The triangles visible inside the region, as a skinned mesh of their own. */
function patchGeometry(mesh, camera, region, trace) {
  const src = mesh.geometry, index = src.index, count = src.attributes.position.count;
  const screen = new Float32Array(count * 3), v = new THREE.Vector3();
  for (let i = 0; i < count; i++) {
    mesh.getVertexPosition(i, v).applyMatrix4(mesh.matrixWorld);
    const distance = v.distanceTo(camera.position);
    v.project(camera);
    screen[i * 3] = (v.x - region.cx) / region.halfX / 2 + 0.5;
    screen[i * 3 + 1] = (v.y - region.cy) / region.halfY / 2 + 0.5;
    screen[i * 3 + 2] = distance;
  }

  const nearest = new Float32Array(DEPTH_CELLS ** 2).fill(Infinity);
  const candidates = [];
  const triangles = (index ? index.count : count) / 3;
  for (let t = 0; t < triangles; t++) {
    const id = [0, 1, 2].map((k) => (index ? index.getX(t * 3 + k) : t * 3 + k));
    const [a, b, c] = id.map((i) => screen.subarray(i * 3, i * 3 + 3));
    const area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
    if (area <= 0) continue;                       // faces away
    const lo = [0, 1].map((k) => Math.min(a[k], b[k], c[k]));
    const hi = [0, 1].map((k) => Math.max(a[k], b[k], c[k]));
    if (hi[0] < 0 || hi[1] < 0 || lo[0] > 1 || lo[1] > 1) continue;
    const cells = [];
    const from = lo.map((n) => Math.max(0, Math.floor(n * DEPTH_CELLS)));
    const to = hi.map((n) => Math.min(DEPTH_CELLS - 1, Math.floor(n * DEPTH_CELLS)));
    for (let y = from[1]; y <= to[1]; y++) for (let x = from[0]; x <= to[0]; x++) {
      const px = (x + 0.5) / DEPTH_CELLS, py = (y + 0.5) / DEPTH_CELLS;
      const wb = ((px - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (py - a[1])) / area;
      const wc = ((b[0] - a[0]) * (py - a[1]) - (px - a[0]) * (b[1] - a[1])) / area;
      if (wb < 0 || wc < 0 || wb + wc > 1) continue;
      const depth = a[2] + wb * (b[2] - a[2]) + wc * (c[2] - a[2]);
      const cell = y * DEPTH_CELLS + x;
      nearest[cell] = Math.min(nearest[cell], depth);
      cells.push([cell, depth]);
    }
    if (!cells.length) {                           // too small to hit a centre
      const at = [0, 1].map((k) => Math.min(DEPTH_CELLS - 1, Math.max(0,
        Math.floor(((a[k] + b[k] + c[k]) / 3) * DEPTH_CELLS))));
      cells.push([at[1] * DEPTH_CELLS + at[0], (a[2] + b[2] + c[2]) / 3]);
    }
    candidates.push({ id, cells });
  }

  const box = new THREE.Box3().setFromObject(mesh);
  const slack = box.getSize(v).length() * 0.004;
  // Only the front-most thing traced. A loop round a small chin mostly covers
  // the neck behind it, so go by the nearest points, not the typical ones.
  const under = trace.map((p) => nearest[
    Math.min(DEPTH_CELLS - 1, Math.max(0, Math.floor((1 - p.y / SIZE) * DEPTH_CELLS))) * DEPTH_CELLS
    + Math.min(DEPTH_CELLS - 1, Math.max(0, Math.floor((p.x / SIZE) * DEPTH_CELLS)))])
    .filter(Number.isFinite).sort((a, b) => a - b);
  if (!under.length) return null;
  const front = under[Math.floor(under.length * 0.08)];
  const reach = front * region.halfY * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
  const kept = [], covered = new Uint8Array(DEPTH_CELLS ** 2);
  for (const { id, cells } of candidates) {
    const seen = cells.filter(([cell, depth]) => depth <= nearest[cell] + slack
      && Math.abs(depth - front) < reach);
    if (!seen.length) continue;
    kept.push(...id); seen.forEach(([cell]) => { covered[cell] = 1; });
  }
  if (!kept.length) return null;

  const geometry = new THREE.BufferGeometry();
  for (const name of ["position", "normal", "skinIndex", "skinWeight"]) {
    if (src.attributes[name]) geometry.setAttribute(name, src.attributes[name]);
  }
  const uv = new Float32Array(count * 2);
  for (let i = 0; i < count; i++) uv.set([screen[i * 3], screen[i * 3 + 1]], i * 2);
  geometry.setIndex(kept);
  return { geometry, covered, uv, front };
}

/** What the character's own picture looks like in the region, without light. */
function captureColours(renderer, scene, mesh, geometry, camera, region) {
  const map = mesh.material.map?.clone();
  if (map) { map.colorSpace = THREE.NoColorSpace; map.needsUpdate = true; }
  const flat = new THREE.MeshBasicMaterial({ map, toneMapped: false });
  if (!map) flat.color.copy(mesh.material.color).convertLinearToSRGB();
  const target = new THREE.WebGLRenderTarget(SIZE, SIZE, { samples: 4 });
  const view = camera.clone();
  view.projectionMatrix.premultiply(new THREE.Matrix4().set(
    1 / region.halfX, 0, 0, -region.cx / region.halfX,
    0, 1 / region.halfY, 0, -region.cy / region.halfY,
    0, 0, 1, 0, 0, 0, 0, 1));
  view.projectionMatrixInverse.copy(view.projectionMatrix).invert();

  const whole = mesh.geometry;
  if (whole.attributes.uv) geometry.setAttribute("uv", whole.attributes.uv);
  const { material } = mesh, { background } = scene, hidden = [];
  scene.traverse((o) => { if (o.isMesh && o !== mesh && o.visible) { o.visible = false; hidden.push(o); } });
  mesh.geometry = geometry; mesh.material = flat; scene.background = null; mesh.frustumCulled = false;
  const clearAlpha = renderer.getClearAlpha();
  renderer.setClearAlpha(0);                       // off the face is empty, not black
  renderer.setRenderTarget(target); renderer.clear(); renderer.render(scene, view);
  const raw = new Uint8Array(SIZE * SIZE * 4);
  renderer.readRenderTargetPixels(target, 0, 0, SIZE, SIZE, raw);
  renderer.setRenderTarget(null); renderer.setClearAlpha(clearAlpha);
  mesh.geometry = whole; mesh.material = material; scene.background = background;
  hidden.forEach((o) => { o.visible = true; });
  target.dispose(); flat.dispose(); map?.dispose();

  const image = new ImageData(SIZE, SIZE);
  for (let y = 0; y < SIZE; y++) {
    image.data.set(raw.subarray((SIZE - 1 - y) * SIZE * 4, (SIZE - y) * SIZE * 4), y * SIZE * 4);
  }
  return image;
}

function outline(ctx, points) {
  ctx.beginPath();
  points.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
  ctx.closePath();
}

export function blurred(mask, soften, n) {
  for (const step of [1, n, 1, n]) {         // box blur, twice each way
    const next = new Float32Array(mask.length);
    for (let i = 0; i < mask.length; i++) {
      let sum = 0;
      for (let k = -soften; k <= soften; k++) sum += mask[i + k * step] ?? 0;
      next[i] = sum / (2 * soften + 1);
    }
    mask = next;
  }
  return mask;
}

/** How much each pixel belongs to the trace, 0..1, grown and softened. */
export function softMask(points, grow, soften, n = SIZE) {
  const c = canvas2d(n), ctx = c.getContext("2d", { willReadFrequently: true });
  outline(ctx, points); ctx.fill();
  if (grow) { ctx.lineWidth = grow * 2; ctx.lineJoin = "round"; ctx.stroke(); }
  const alpha = ctx.getImageData(0, 0, n, n).data;
  const mask = new Float32Array(n * n);
  for (let i = 0; i < mask.length; i++) mask[i] = alpha[i * 4 + 3] / 255;
  return blurred(mask, soften, n);
}

/** The same picture with the traced part filled in from the skin around it. */
export function fillFromAround(image, mask, n = SIZE) {
  const out = new Float32Array(image.data), inside = [], rim = [];
  const light = (i) => image.data[i * 4] + image.data[i * 4 + 1] + image.data[i * 4 + 2];
  for (let i = 0; i < mask.length; i++) {
    if (mask[i] > 0.02) { inside.push(i); continue; }
    const near = [1, -1, n, -n].some((d) => mask[i + d] > 0.02);
    if (near && image.data[i * 4 + 3] > 200) rim.push(i);
  }
  rim.sort((a, b) => light(a) - light(b));
  const usual = rim.length ? rim[rim.length >> 1] : 0;
  // Stray paint past the trace (lip ends, hair) is not skin: don't spread it.
  const usable = new Uint8Array(mask.length);
  for (let i = 0; i < mask.length; i++) {
    usable[i] = mask[i] > 0.02 || (image.data[i * 4 + 3] > 200 && light(i) > light(usual) * 0.75) ? 1 : 0;
  }
  for (const i of inside) {
    for (let k = 0; k < 3; k++) out[i * 4 + k] = image.data[usual * 4 + k];
    out[i * 4 + 3] = 255;
  }
  for (let pass = 0; pass < 500; pass++) {
    for (const i of inside) for (let k = 0; k < 3; k++) {
      const at = i * 4 + k;
      let total = 0, near = 0;
      for (const d of [-4, 4, -n * 4, n * 4]) {
        if (usable[i + d / 4]) { total += out[at + d]; near++; }
      }
      if (near) out[at] = total / near;
    }
  }
  return new ImageData(new Uint8ClampedArray(out), n, n);
}

export function masked(image, mask, n = SIZE) {
  const c = canvas2d(n), copy = new ImageData(new Uint8ClampedArray(image.data), n, n);
  for (let i = 0; i < mask.length; i++) copy.data[i * 4 + 3] *= mask[i];
  c.getContext("2d").putImageData(copy, 0, 0);
  return c;
}

/** Top and bottom of the trace at each column, so lids follow its own shape. */
function columnsOf(points) {
  const columns = [];
  for (let x = 0; x < SIZE; x++) {
    const ys = [];
    points.forEach((p, i) => {
      const q = points[(i + 1) % points.length];
      if ((p.x <= x) === (q.x <= x)) return;
      ys.push(p.y + ((x - p.x) / (q.x - p.x)) * (q.y - p.y));
    });
    if (ys.length > 1) columns.push({ x, top: Math.min(...ys), bottom: Math.max(...ys) });
  }
  return columns;
}

export function darkest(image, mask) {
  const pixels = [];
  for (let i = 0; i < mask.length; i += 3) {
    if (mask[i] > 0.9 && image.data[i * 4 + 3] > 200) pixels.push([...image.data.subarray(i * 4, i * 4 + 3)]);
  }
  pixels.sort((a, b) => a[0] + a[1] + a[2] - b[0] - b[1] - b[2]);
  const some = pixels.slice(0, Math.max(1, Math.floor(pixels.length * 0.1)));
  return [0, 1, 2].map((k) => Math.round(some.reduce((s, p) => s + p[k], 0) / some.length) || 0);
}

const cuts = new Map();
/**
 * Someone's own eye or mouth, cut from the camera picture and centred on
 * (x, y). Flipped, like a mirror, and turned upright however they tilt.
 */
export function drawPart(ctx, face, part, x, y, scale) {
  const n = ctx.canvas.width;
  if (!cuts.has(n)) cuts.set(n, [canvas2d(n).getContext("2d"), canvas2d(n).getContext("2d")]);
  const [cut, shape] = cuts.get(n);
  const place = (g) => {
    g.setTransform(1, 0, 0, 1, 0, 0); g.globalCompositeOperation = "source-over"; g.globalAlpha = 1;
    g.clearRect(0, 0, n, n);
    g.translate(x, y); g.scale(-scale, scale); g.rotate(-face.roll); g.translate(-part.x, -part.y);
  };
  place(cut); cut.drawImage(face.picture, 0, 0);
  // Undo the colour of the light on them, often blue from the screen.
  cut.setTransform(1, 0, 0, 1, 0, 0);
  cut.globalCompositeOperation = "multiply"; cut.fillStyle = face.light.tint; cut.fillRect(0, 0, n, n);
  cut.globalCompositeOperation = "color-dodge"; cut.fillStyle = face.light.lift; cut.fillRect(0, 0, n, n);
  // The outline, a little grown for lashes and lip edges, with a soft rim.
  place(shape); shape.lineJoin = "round";
  for (const [grow, alpha] of [[0.13, 0.2], [0.09, 0.4], [0.05, 0.7], [0, 1]]) {
    outline(shape, part.outline);
    shape.globalAlpha = alpha; shape.lineWidth = part.width * grow;
    shape.fill(); if (grow) shape.stroke();
  }
  cut.globalCompositeOperation = "destination-in"; cut.drawImage(shape.canvas, 0, 0);
  ctx.drawImage(cut.canvas, 0, 0);
}

/**
 * Make a traced part of the character movable.
 * @param points the trace, in normalised device coordinates
 * @param kind   "eye", "brow", or "newBrow" for one the character lacks
 */
export function createFeature({ kind, points, mesh, camera, renderer, scene, middle = 0 }) {
  mesh.updateWorldMatrix(true, false); camera.updateMatrixWorld();
  const region = regionOf(points, camera.aspect);
  const trace = points.map((p) => ({
    x: ((p.x - region.cx) / region.halfX / 2 + 0.5) * SIZE,
    y: (0.5 - (p.y - region.cy) / region.halfY / 2) * SIZE,
  }));
  const made = patchGeometry(mesh, camera, region, trace);
  if (!made) return null;
  const { geometry, covered, uv, front } = made;
  // Which side of the character this is on, or null for one across the middle.
  const across = [Math.min(...points.map((p) => p.x)), Math.max(...points.map((p) => p.x))].map((x) =>
    new THREE.Vector3(x, region.cy, 0.5).unproject(camera).sub(camera.position).setLength(front)
      .add(camera.position).x - middle);
  const spans = across[0] * across[1] < 0
    && Math.min(...across.map(Math.abs)) / (Math.abs(across[0]) + Math.abs(across[1])) > 0.2;
  // As in a mirror: what you see on the right copies your right.
  const side = spans ? null : across[0] + across[1] > 0 ? "Right" : "Left";
  const picture = captureColours(renderer, scene, mesh, geometry, camera, region);
  geometry.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
  const isEye = kind === "eye", isNew = kind === "newBrow";
  const tight = softMask(trace, 1, 1);
  const skin = isNew ? null : fillFromAround(picture, softMask(trace, 7, 2));
  const patchOfSkin = skin && masked(skin, softMask(trace, 5, 3));
  const cutOut = masked(picture, tight);
  const columns = columnsOf(trace);
  const height = Math.max(...trace.map((p) => p.y)) - Math.min(...trace.map((p) => p.y));
  const ink = darkest(picture, tight);
  if (isNew) {
    const g = cutOut.getContext("2d");
    g.globalCompositeOperation = "source-in";
    g.fillStyle = `rgb(${ink.map((n) => Math.round(n * 0.35))})`;
    g.fillRect(0, 0, SIZE, SIZE);
  }

  const canvas = canvas2d(), ctx = canvas.getContext("2d");
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = map.wrapT = THREE.ClampToEdgeWrapping;
  const material = mesh.material.clone();
  Object.assign(material, { map, transparent: true, premultipliedAlpha: true, depthWrite: false,
    side: THREE.FrontSide, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 });
  const patch = new THREE.SkinnedMesh(geometry, material);
  patch.position.copy(mesh.position); patch.quaternion.copy(mesh.quaternion); patch.scale.copy(mesh.scale);
  mesh.parent.add(patch); patch.updateWorldMatrix(true, false);
  patch.bind(mesh.skeleton, mesh.bindMatrix);
  patch.frustumCulled = false; patch.renderOrder = isEye ? 1 : 2;

  function drawEye({ closed: shut, wide }) {
    const closed = clamp01((shut - 0.12) / 0.88);    // a barely lowered lid is just an open eye
    if (wide > 0.01 && closed < 0.5) {
      ctx.save();
      ctx.translate(SIZE / 2, SIZE / 2); ctx.scale(1 + wide * 0.35, 1 + wide * 0.55);
      ctx.drawImage(cutOut, -SIZE / 2, -SIZE / 2); ctx.restore();
    }
    if (closed <= 0.01 || !columns.length) return;
    const lidAt = (c) => c.top + (c.bottom - c.top) * closed * 0.9;
    ctx.save(); ctx.beginPath();
    ctx.moveTo(0, 0); ctx.lineTo(0, columns[0].top);
    columns.forEach((c) => ctx.lineTo(c.x, lidAt(c)));
    ctx.lineTo(SIZE, columns.at(-1).top); ctx.lineTo(SIZE, 0);
    if (closed <= 0.97) ctx.clip();                // fully shut: skin all over
    ctx.drawImage(patchOfSkin, 0, 0); ctx.restore();
    ctx.beginPath();
    columns.forEach((c, i) => (i ? ctx.lineTo(c.x, lidAt(c)) : ctx.moveTo(c.x, lidAt(c))));
    ctx.lineWidth = Math.max(4, height * 0.09); ctx.lineCap = ctx.lineJoin = "round";
    ctx.strokeStyle = `rgb(${ink})`; ctx.stroke();
  }

  function drawBrow({ up, down }) {
    const shift = (down * 0.14 - up * 0.2) * SIZE;
    if (!isNew && Math.abs(shift) < 0.5) return;
    if (patchOfSkin) ctx.drawImage(patchOfSkin, 0, 0);
    ctx.save(); ctx.translate(SIZE / 2, SIZE / 2 + shift);
    ctx.rotate(down * 0.3 * (side === "Right" ? -1 : side ? 1 : 0));
    ctx.drawImage(cutOut, -SIZE / 2, -SIZE / 2); ctx.restore();
  }

  function drawReal(face, size) {
    const part = isEye && face.eyes[side ?? "Right"];
    if (!part) return;
    const xs = trace.map((p) => p.x), ys = trace.map((p) => p.y);
    const wide = Math.max(...xs) - Math.min(...xs);
    ctx.drawImage(patchOfSkin, 0, 0);
    drawPart(ctx, face, part, (Math.max(...xs) + Math.min(...xs)) / 2,
      (Math.max(...ys) + Math.min(...ys)) / 2, (wide / part.width) * 1.2 * size);
  }

  let last = "";
  const feature = {
    kind, patch, canvas,
    side,
    /** Show the person's own eye or mouth here instead of a cartoon one. */
    wear(face, size) {
      last = "";
      ctx.clearRect(0, 0, SIZE, SIZE);
      drawReal(face, size);
      map.needsUpdate = true;
    },
    set(values) {
      const key = JSON.stringify(values);
      if (key === last) return;
      last = key;
      ctx.clearRect(0, 0, SIZE, SIZE);
      (isEye ? drawEye : drawBrow)(values);
      map.needsUpdate = true;
    },
    remove() { patch.removeFromParent(); geometry.dispose(); material.dispose(); map.dispose(); },
  };
  return feature;
}

/**
 * MediaPipe's scores turned into what a side of the face should do. Scores
 * for a real, strong expression often stop well short of 1, hence the scales.
 */
export function expressionFor(scores, relaxed, side, more = 1) {
  const s = (name, full, floor = 0.05) => {
    const change = (scores[name] ?? 0) - (relaxed?.[name] ?? floor);
    return clamp01((change / full) * more);
  };
  // One marked eye answers to whichever of yours did the most.
  const sides = side ? [side] : ["Left", "Right"];
  const both = (name, full) => (s(`${name}Left`, full) + s(`${name}Right`, full)) / 2;
  const most = (...args) => Math.max(...sides.map((x) => s(args[0] + x, args[1])));
  return {
    closed: Math.max(most("eyeBlink", 0.5), most("eyeSquint", 0.8) * 0.45),
    wide: most("eyeWide", 0.4),
    up: Math.max(s("browInnerUp", 0.7), most("browOuterUp", 0.6)),
    down: most("browDown", 0.6),
    // Bared teeth count as a slightly open mouth, so a grin shows as one.
    open: Math.max(s("jawOpen", 0.6), both("mouthUpperUp", 0.6) * 0.4, both("mouthLowerDown", 0.6) * 0.4),
    // Each corner copies you as a mirror would.
    smileLeft: s("mouthSmileLeft", 0.8), smileRight: s("mouthSmileRight", 0.8),
    frown: both("mouthFrown", 0.35),
    pucker: Math.max(s("mouthPucker", 0.8), s("mouthFunnel", 0.6)),
  };
}

const EYES = {   // MediaPipe's face points round each eye; Left and Right are yours
  Right: [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
  Left: [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249],
};
const LIPS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146];

/** Where a person's eyes and mouth are in a picture, for drawReal. */
export function faceParts(landmarks, picture) {
  const at = (i) => ({ x: landmarks[i].x * picture.width, y: landmarks[i].y * picture.height });
  const [a, b] = [at(33), at(263)];
  const roll = Math.atan2(b.y - a.y, b.x - a.x);
  const part = (points, from, to) => {
    const outlineOf = points.map(at), [p, q] = [at(from), at(to)];
    const x = (p.x + q.x) / 2, y = (p.y + q.y) / 2;
    const down = outlineOf.map((o) => (o.y - y) * Math.cos(roll) - (o.x - x) * Math.sin(roll));
    return { outline: outlineOf, x, y, width: Math.hypot(p.x - q.x, p.y - q.y), below: Math.max(...down) };
  };
  const between = (i, j) => Math.hypot(at(i).x - at(j).x, at(i).y - at(j).y);
  // How far apart the lips are right now: quicker and finer than the scores,
  // which matters for talking.
  const gap = between(13, 14) / Math.max(between(61, 291), 1);
  return { picture, roll, gap, light: lightOn(picture, [50, 280, 151, 205, 425].map(at)), mouth: part(LIPS, 61, 291),
    eyes: { Right: part(EYES.Right, 33, 133), Left: part(EYES.Left, 263, 362) } };
}

/** How to correct for coloured or dim light, judged from cheeks and forehead. */
function lightOn(picture, spots) {
  const g = picture.getContext("2d"), sum = [0, 0, 0];
  for (const p of spots) {
    const [red, green, blue] = g.getImageData(Math.max(0, Math.round(p.x) - 2), Math.max(0, Math.round(p.y) - 2), 1, 1).data;
    [red, green, blue].forEach((v, k) => { sum[k] += v / spots.length; });
  }
  // Skin of any shade reflects red most and blue least; when it doesn't here,
  // that is the light. Only the balance is changed, and only part of the way.
  const ideal = [1, 0.76, 0.64], total = sum[0] + sum[1] + sum[2] || 1;
  const gain = ideal.map((v, k) => ((v / 2.4) / Math.max(sum[k] / total, 0.05)) ** 0.7);
  const top = Math.max(...gain), tint = gain.map((v) => Math.round((v / top) * 255));
  const lift = Math.round((1 - 1 / Math.min(1.6, Math.max(1, top))) * 255);
  return { tint: `rgb(${tint})`, lift: `rgb(${[lift, lift, lift]})` };
}
