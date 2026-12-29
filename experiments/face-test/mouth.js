/**
 * A mouth that wraps round the face.
 *
 * A muzzle's mouth runs from one cheek, under the nose, to the other, so no
 * single view shows all of it. The surface is therefore unwrapped, like a map
 * of a globe centred inside the muzzle, and everything happens on that map:
 * finding the painted mouth, removing it, and drawing one even new one.
 *
 * Expects the character upright, facing +z, and standing at rest.
 */
import * as THREE from "three";
import { blurred, canvas2d, darkest, drawPart, fillFromAround, masked } from "./features.js";

const N = 640;             // map pixels each way
const DEG = 180 / Math.PI;
const STRIP = 10;          // degrees below the lip that stretch open

/** The character's surface as it stands, for casting rays at. */
function stillSurface(mesh) {
  const { position } = mesh.geometry.attributes, points = new Float32Array(position.count * 3), v = new THREE.Vector3();
  for (let i = 0; i < position.count; i++) {
    mesh.getVertexPosition(i, v).applyMatrix4(mesh.matrixWorld).toArray(points, i * 3);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(points, 3));
  geometry.setIndex(mesh.geometry.index);
  const still = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ side: THREE.DoubleSide }));
  const ray = new THREE.Raycaster();
  return { points, geometry, hit: (from, direction) => {
    ray.set(from, direction); return ray.intersectObject(still)[0]?.point ?? null;
  } };
}

/**
 * The centre and half-sizes of the muzzle (or head) behind a mouth: go in
 * from the front until it is as deep as it is wide.
 */
function globeBehind(surface, middle, height, size) {
  let best = null;
  for (const up of [0, 0.015, 0.03, 0.05]) {
    const y = height + up * size;
    const front = surface.hit(new THREE.Vector3(middle, y, size * 4), new THREE.Vector3(0, 0, -1));
    if (!front) continue;
    for (let deep = size * 0.01; deep < size * 0.4; deep += size * 0.004) {
      const cheek = surface.hit(new THREE.Vector3(middle + size * 4, y, front.z - deep), new THREE.Vector3(-1, 0, 0));
      const half = cheek ? cheek.x - middle : 0;
      if (half <= 0) break;
      if (deep >= half) {
        if (!best || half > best.half) best = { half, deep, front: front.z };
        break;
      }
    }
  }
  if (!best) return null;
  return { centre: new THREE.Vector3(middle, height + best.half * 0.35, best.front - best.deep), ...best };
}

/** Around (longitude) and up (latitude), in degrees, with 0, 0 straight ahead. */
function onGlobe(globe, x, y, z) {
  const dx = (x - globe.centre.x) / globe.half, dy = (y - globe.centre.y) / globe.half, dz = (z - globe.centre.z) / globe.deep;
  return { around: Math.atan2(dx, dz) * DEG, up: Math.atan2(dy, Math.hypot(dx, dz)) * DEG, far: Math.hypot(dx, dy, dz) };
}

/** The piece of the character on the map, and what is painted there. */
function unwrap({ mesh, renderer, surface, globe, upCentre, reach }) {
  const src = mesh.geometry, index = src.index, count = src.attributes.position.count;
  const map = new Float32Array(count * 2), far = new Float32Array(count), flat = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    const p = onGlobe(globe, surface.points[i * 3], surface.points[i * 3 + 1], surface.points[i * 3 + 2]);
    map[i * 2] = p.around / reach / 2 + 0.5; map[i * 2 + 1] = (p.up - upCentre) / reach / 2 + 0.5;
    far[i] = p.far;
    flat.set([map[i * 2] * 2 - 1, map[i * 2 + 1] * 2 - 1, p.far], i * 3);
  }
  const kept = [], triangles = (index ? index.count : count) / 3;
  for (let t = 0; t < triangles; t++) {
    const id = [0, 1, 2].map((k) => (index ? index.getX(t * 3 + k) : t * 3 + k));
    const us = id.map((i) => map[i * 2]), vs = id.map((i) => map[i * 2 + 1]);
    if (Math.max(...us) < 0 || Math.min(...us) > 1 || Math.max(...vs) < 0 || Math.min(...vs) > 1) continue;
    if ((Math.max(...us) - Math.min(...us)) * reach * 2 > 90) continue;       // wraps round the back
    if (Math.max(...id.map((i) => far[i])) > 2.2) continue;                   // the neck, not the muzzle
    kept.push(...id);
  }
  if (!kept.length) return null;

  const geometry = new THREE.BufferGeometry();
  for (const name of ["position", "normal", "skinIndex", "skinWeight"]) {
    if (src.attributes[name]) geometry.setAttribute(name, src.attributes[name]);
  }
  geometry.setAttribute("uv", new THREE.BufferAttribute(map, 2)); geometry.setIndex(kept);

  // Paint the character's picture onto the map; the outermost surface wins.
  const sheet = new THREE.BufferGeometry();
  sheet.setAttribute("position", new THREE.BufferAttribute(flat, 3));
  if (src.attributes.uv) sheet.setAttribute("uv", src.attributes.uv);
  sheet.setIndex(kept);
  const paint = mesh.material.map?.clone();
  if (paint) { paint.colorSpace = THREE.NoColorSpace; paint.needsUpdate = true; }
  const plain = new THREE.ShaderMaterial({
    side: THREE.DoubleSide, uniforms: { paint: { value: paint ?? null }, tone: { value: mesh.material.color.clone().convertLinearToSRGB() } },
    vertexShader: "varying vec2 at; void main() { at = uv; gl_Position = vec4(position.xy, 0.5 - position.z * 0.3, 1.0); }",
    fragmentShader: `uniform sampler2D paint; uniform vec3 tone; varying vec2 at;
      void main() { gl_FragColor = vec4(${paint ? "texture2D(paint, at).rgb" : "tone"}, 1.0); }` });
  const stage = new THREE.Scene(), page = new THREE.Mesh(sheet, plain); page.frustumCulled = false; stage.add(page);
  const target = new THREE.WebGLRenderTarget(N, N), clearAlpha = renderer.getClearAlpha(), raw = new Uint8Array(N * N * 4);
  renderer.setClearAlpha(0); renderer.setRenderTarget(target); renderer.clear(); renderer.render(stage, new THREE.Camera());
  renderer.readRenderTargetPixels(target, 0, 0, N, N, raw);
  renderer.setRenderTarget(null); renderer.setClearAlpha(clearAlpha);
  target.dispose(); plain.dispose(); sheet.dispose(); paint?.dispose();
  const picture = new ImageData(N, N);
  for (let y = 0; y < N; y++) picture.data.set(raw.subarray((N - 1 - y) * N * 4, (N - y) * N * 4), y * N * 4);
  return { geometry, picture };
}

/** The whole painted mouth, both sides, from any point on or near it. */
function findPainted(picture, near, perDegree) {
  const { data } = picture, tones = [];
  const light = (i) => data[i * 4] + data[i * 4 + 1] + data[i * 4 + 2];
  const window = 40 * perDegree;
  for (let y = 0; y < N; y += 4) for (let x = 0; x < N; x += 4) {
    const i = y * N + x;
    if (data[i * 4 + 3] && near.some((p) => Math.hypot(p.x - x, p.y - y) < window)) tones.push(i);
  }
  if (!tones.length) return null;
  tones.sort((a, b) => light(a) - light(b));
  const skin = tones[Math.floor(tones.length * 0.6)] * 4;
  const painted = new Uint8Array(N * N);
  for (let i = 0; i < N * N; i++) {
    if (!data[i * 4 + 3]) continue;
    // Darker, or redder: a mouth is a dark line or a red shape.
    const change = [0, 1, 2].map((k) => data[skin + k] - data[i * 4 + k]);
    if (change[0] + change[1] + change[2] > 130 || (change[1] > 45 && change[0] < 15)) painted[i] = 1;
  }
  // Join across small breaks in the line, and both sides to each other.
  const gap = Math.max(1, Math.round(1.5 * perDegree)), joined = new Uint8Array(N * N);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    if (!painted[y * N + x]) continue;
    for (const at of [x, N - 1 - x]) {
      for (let j = Math.max(0, y - gap); j <= Math.min(N - 1, y + gap); j++) {
        joined.fill(1, j * N + Math.max(0, at - gap), j * N + Math.min(N, at + gap + 1));
      }
    }
  }
  let start = null, closest = 9 * perDegree;
  for (let i = 0; i < N * N; i++) {
    if (!joined[i]) continue;
    const x = i % N, y = (i - x) / N;
    for (const p of near) {
      const d = Math.hypot(p.x - x, p.y - y); if (d < closest) { closest = d; start = i; }
    }
  }
  if (start === null) return null;
  const mouth = new Uint8Array(N * N), queue = [start, start - (start % N) + (N - 1 - (start % N))];
  let area = 0;
  while (queue.length) {
    const i = queue.pop();
    if (!joined[i] || mouth[i]) continue;
    mouth[i] = 1; area++;
    const x = i % N;
    if (x) queue.push(i - 1); if (x < N - 1) queue.push(i + 1);
    if (i >= N) queue.push(i - N); if (i < N * (N - 1)) queue.push(i + N);
  }
  return area < N * N * 0.2 ? mouth : null;        // that big is not a mouth
}

/**
 * Finer triangles round the lips, so they bend and stretch smoothly. Each
 * chosen triangle becomes four. Where one meets a neighbour that was left
 * alone, the new point must stay on the straight edge between its ends or a
 * crack would open; those are listed in userData.pinned.
 */
function refine(mesh, globe, isNearLips) {
  const src = mesh.geometry, count = src.attributes.position.count;
  const index = src.index ? [...src.index.array] : Array.from({ length: count }, (_, i) => i);
  const values = Object.fromEntries(Object.entries(src.attributes).map(([name, a]) => {
    const flat = []; for (let i = 0; i < count; i++) for (let k = 0; k < a.itemSize; k++) flat.push(a.getComponent(i, k));
    return [name, flat];
  }));
  const pinned = [...(src.userData.pinned ?? [])], v = new THREE.Vector3();
  let total = count, triangles = index, places = [];
  const placeOf = (i) => places[i] ??= (v.fromArray(values.position, i * 3).applyMatrix4(mesh.matrixWorld),
    onGlobe(globe, v.x, v.y, v.z));
  const fromSkin = (a, b) => {                      // the four strongest bones of both ends
    const sum = new Map();
    for (const i of [a, b]) for (let k = 0; k < 4; k++) {
      const bone = values.skinIndex[i * 4 + k]; sum.set(bone, (sum.get(bone) ?? 0) + values.skinWeight[i * 4 + k] / 2);
    }
    const top = [...sum].sort((p, q) => q[1] - p[1]).slice(0, 4); while (top.length < 4) top.push([0, 0]);
    const all = top.reduce((t, p) => t + p[1], 0) || 1;
    values.skinIndex.push(...top.map((p) => p[0])); values.skinWeight.push(...top.map((p) => p[1] / all));
  };
  for (let pass = 0; pass < 2; pass++) {
    const next = [], chosen = [], uses = new Map(), middles = new Map();
    const key = (a, b) => (a < b ? `${a},${b}` : `${b},${a}`);
    for (let t = 0; t < triangles.length; t += 3) {
      const id = triangles.slice(t, t + 3);
      if (!isNearLips(id.map(placeOf))) { next.push(...id); continue; }
      chosen.push(id);
      for (let k = 0; k < 3; k++) { const e = key(id[k], id[(k + 1) % 3]); uses.set(e, (uses.get(e) ?? 0) + 1); }
    }
    const middleOf = (a, b) => {
      const e = key(a, b); if (middles.has(e)) return middles.get(e);
      for (const [name, flat] of Object.entries(values)) {
        if (name.startsWith("skin")) continue;
        const n = src.attributes[name].itemSize; for (let k = 0; k < n; k++) flat.push((flat[a * n + k] + flat[b * n + k]) / 2);
      }
      if (values.skinIndex) fromSkin(a, b);
      if (uses.get(e) < 2) pinned.push([total, a, b]);
      middles.set(e, total); return total++;
    };
    for (const [a, b, c] of chosen) {
      const ab = middleOf(a, b), bc = middleOf(b, c), ca = middleOf(c, a);
      next.push(a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca);
    }
    triangles = next;
  }
  const geometry = new THREE.BufferGeometry();
  for (const [name, flat] of Object.entries(values)) {
    const Kind = name === "skinIndex" ? Uint16Array : Float32Array;
    geometry.setAttribute(name, new THREE.BufferAttribute(new Kind(flat), src.attributes[name].itemSize));
  }
  geometry.setIndex(triangles); geometry.userData.pinned = pinned; geometry.userData.refined = true;
  mesh.geometry = geometry; mesh.boundingSphere = mesh.boundingBox = null;
}

/**
 * A jaw that drops: everything under the lip line swings down about a hinge
 * through the corners of the mouth. The strip just below the line stretches
 * open, and that strip is what gets painted as the inside of the mouth.
 */
function addJaw({ mesh, patch, surface, globe, line, upCentre, perDegree }) {
  const count = surface.points.length / 3, move = new Float32Array(count * 3), v = new THREE.Vector3();
  const lineAt = new Map(line.map((p) => [p.x, upCentre - (p.y - N / 2) / perDegree]));
  const first = line[0].x, last = line.at(-1).x;
  const toLocal = new THREE.Matrix3().setFromMatrix4(mesh.matrixWorld).invert();
  // The hinge sits where the ends of the line are on the character.
  let hinge = null, closest = Infinity;
  const end = { around: (last - N / 2) / perDegree, up: lineAt.get(last) };
  const all = [];
  for (let i = 0; i < count; i++) {
    const [x, y, z] = surface.points.subarray(i * 3, i * 3 + 3), p = onGlobe(globe, x, y, z);
    all.push(p);
    if (p.far > 2.2) continue;
    const d = Math.hypot(p.around - end.around, p.up - end.up);
    if (d < closest) { closest = d; hinge = { y, z }; }
  }
  const reachForward = globe.front - hinge.z, turn = THREE.MathUtils.degToRad(24);
  for (let i = 0; i < count; i++) {
    const p = all[i], z = surface.points[i * 3 + 2], y = surface.points[i * 3 + 1];
    if (p.far > 2.2 || z <= hinge.z) continue;
    const x = Math.round(Math.min(last, Math.max(first, N / 2 + p.around * perDegree)));
    const under = THREE.MathUtils.smoothstep((lineAt.get(x) ?? 0) - p.up, 0, STRIP);
    const w = under * THREE.MathUtils.smoothstep(z - hinge.z, 0, reachForward * 0.35);
    if (!w) continue;
    const dy = y - hinge.y, dz = z - hinge.z;
    v.set(0, dy * Math.cos(turn) - dz * Math.sin(turn) - dy, dy * Math.sin(turn) + dz * Math.cos(turn) - dz)
      .multiplyScalar(w).applyMatrix3(toLocal).toArray(move, i * 3);
  }
  for (const [i, a, b] of mesh.geometry.userData.pinned ?? []) {
    for (let k = 0; k < 3; k++) move[i * 3 + k] = (move[a * 3 + k] + move[b * 3 + k]) / 2;
  }
  const morph = new THREE.BufferAttribute(move, 3); morph.name = "jaw";
  for (const one of [mesh, patch]) {
    one.geometry.morphAttributes.position = [morph]; one.geometry.morphTargetsRelative = true;
    one.geometry.dispatchEvent({ type: "dispose" });      // make three.js upload it again
    one.updateMorphTargets(); one.material.needsUpdate = true;
  }
  return (amount) => { for (const one of [mesh, patch]) one.morphTargetInfluences[0] = amount; };
}

export function createMouth({ points, mesh, camera, renderer, middle = 0 }) {
  mesh.updateWorldMatrix(true, false); camera.updateMatrixWorld();
  mesh.morphTargetInfluences?.fill(0);
  let surface = stillSurface(mesh); const box = new THREE.Box3().setFromBufferAttribute(surface.geometry.attributes.position);
  const size = box.getSize(new THREE.Vector3()).length();

  // Where the mark landed, leaving out anything well behind it.
  const every = Math.max(1, Math.floor(points.length / 16));
  let marks = points.filter((_, i) => i % every === 0).map((p) => surface.hit(camera.position,
    new THREE.Vector3(p.x, p.y, 0.5).unproject(camera).sub(camera.position).normalize())).filter(Boolean);
  if (!marks.length) return null;
  const nearest = Math.min(...marks.map((m) => m.distanceTo(camera.position)));
  marks = marks.filter((m) => m.distanceTo(camera.position) < nearest + size * 0.07);
  const height = marks.reduce((sum, m) => sum + m.y, 0) / marks.length;
  const globe = globeBehind(surface, middle, height, size);
  if (!globe) return null;

  const where = marks.map((m) => onGlobe(globe, m.x, m.y, m.z));
  const upCentre = where.reduce((sum, p) => sum + p.up, 0) / where.length;
  const reach = 150, perDegree = N / (reach * 2);
  const made = unwrap({ mesh, renderer, surface, globe, upCentre, reach });
  if (!made) return null;
  let { geometry } = made; const { picture } = made;
  const near = where.map((p) => ({ x: N / 2 + p.around * perDegree, y: N / 2 - (p.up - upCentre) * perDegree }));
  const painted = findPainted(picture, near, perDegree);

  // The line of the mouth: along the painted lip, or a plain new one.
  let line = [];
  if (painted) {
    for (let x = 0; x < N; x++) {
      let top = -1, bottom = -1;
      for (let y = 0; y < N; y++) if (painted[y * N + x]) { if (top < 0) top = y; bottom = y; }
      // Near the top edge: below the lip there is often a dark chin as well.
      if (top >= 0) line.push({ x, y: Math.min((top + bottom) / 2, top + 5 * perDegree) });
    }
  }
  if (line.length < 8 * perDegree) {
    const half = Math.max(18, ...where.map((p) => Math.abs(p.around))) * perDegree;
    line = []; for (let x = Math.ceil(N / 2 - half); x <= N / 2 + half; x++) line.push({ x, y: N / 2 });
  }
  const smooth = Math.round(5 * perDegree);
  line = line.map((p, i) => {
    const some = line.slice(Math.max(0, i - smooth), i + smooth + 1);
    return { x: p.x, y: some.reduce((sum, q) => sum + q.y, 0) / some.length };
  });

  if (!mesh.geometry.userData.refined) {
    const heights = new Map(line.map((p) => [p.x, upCentre - (p.y - N / 2) / perDegree]));
    const [first, last] = [line[0].x, line.at(-1).x];
    refine(mesh, globe, (corners) => {
      if (corners.some((p) => p.far > 2.2)) return false;
      const above = corners.map((p) => p.up - heights.get(Math.round(Math.min(last, Math.max(first, N / 2 + p.around * perDegree)))));
      return Math.min(...above) < 14 && Math.max(...above) > -STRIP - 14
        && Math.min(...corners.map((p) => Math.abs(p.around))) < reach;
    });
    geometry.dispose(); surface.geometry.dispose();
    surface = stillSurface(mesh);
    ({ geometry } = unwrap({ mesh, renderer, surface, globe, upCentre, reach }));
  }

  const grown = (by) => {
    const mask = new Float32Array(N * N);
    if (painted) for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
      if (!painted[y * N + x]) continue;
      for (let j = Math.max(0, y - by); j <= Math.min(N - 1, y + by); j++) {
        mask.fill(1, j * N + Math.max(0, x - by), j * N + Math.min(N, x + by + 1));
      }
    }
    return blurred(mask, 2, N);
  };
  const skin = masked(fillFromAround(picture, grown(9), N), grown(6), N);
  const ink = painted ? darkest(picture, Float32Array.from(painted), N) : [40, 24, 20];

  const canvas = canvas2d(N), ctx = canvas.getContext("2d"), map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace; map.anisotropy = 4;
  const material = mesh.material.clone();
  Object.assign(material, { map, transparent: true, premultipliedAlpha: true, depthWrite: false,
    side: THREE.FrontSide, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 });
  const patch = new THREE.SkinnedMesh(geometry, material);
  patch.position.copy(mesh.position); patch.quaternion.copy(mesh.quaternion); patch.scale.copy(mesh.scale);
  mesh.parent.add(patch); patch.updateWorldMatrix(true, false); patch.bind(mesh.skeleton, mesh.bindMatrix);
  patch.frustumCulled = false; patch.renderOrder = 1;

  const jaw = addJaw({ mesh, patch, surface, globe, line, upCentre, perDegree });
  surface.geometry.dispose();

  const half = (line.at(-1).x - line[0].x) / 2;
  const tall = Math.min(half, 60 * perDegree);     // a wide mouth still opens a sensible amount
  const level = line.reduce((sum, p) => sum + p.y, 0) / line.length;

  function drawCartoon({ open, smileLeft, smileRight, frown, pucker, colour }) {
    if (Math.max(open, smileLeft, smileRight, frown, pucker) <= 0.01) return;
    ctx.drawImage(skin, 0, 0);
    const smile = (smileLeft + smileRight) / 2;
    const stretch = (1 + smile * 0.12 * (1 - Math.min(1, open * 6))) * (1 - pucker * 0.7);
    // Open, the upper lip sits just clear of the strip that stretches, and the
    // smile stays closer to the hinge of the jaw, so the two don't pull apart.
    const opened = Math.min(1, open * 6);
    const above = (open * 4 + opened * 1.8 + pucker * opened * 14) * perDegree, below = open * (STRIP + 3) * perDegree, upper = [], lower = [];
    for (const p of line) {
      const t = Math.max(-1, Math.min(1, (p.x - N / 2) / half)), right = (t + 1) / 2;
      const blend = right * right * (3 - 2 * right);
      const corner = smileLeft * (1 - blend) + smileRight * blend - frown;
      const x = N / 2 + t * half * stretch, y = p.y + (level - p.y) * pucker - corner * tall * (0.4 - 0.28 * opened) * (t * t - 0.25 * (1 - opened));
      const bulge = Math.min(1, Math.sqrt(1 - t * t) * (1.4 - pucker * 0.4));
      upper.push([x, y - above * bulge]); lower.push([x, y + below * bulge]);
    }
    if (open > 0.03) {
      ctx.beginPath(); [...upper, ...lower.toReversed()].forEach((p) => ctx.lineTo(...p));
      ctx.closePath(); ctx.fillStyle = colour; ctx.fill();
    }
    ctx.lineWidth = 3.2 * perDegree; ctx.lineCap = ctx.lineJoin = "round"; ctx.strokeStyle = `rgb(${ink})`;
    // One outline: a second one along the stretched edge only looks scratchy.
    for (const lip of open > 0.03 && pucker < 0.4 ? [upper] : [upper, lower]) { ctx.beginPath(); lip.forEach((p) => ctx.lineTo(...p)); ctx.stroke(); }
  }

  let last = "";
  return {
    kind: "mouth", side: null, patch, canvas, found: Boolean(painted),
    set(values) {
      const key = JSON.stringify(values);
      if (key === last) return;
      last = key; jaw(values.open * (1 - values.pucker * 0.6));
      ctx.clearRect(0, 0, N, N); drawCartoon(values); map.needsUpdate = true;
    },
    wear(face, bigger) {
      last = ""; jaw(0);
      ctx.clearRect(0, 0, N, N); ctx.drawImage(skin, 0, 0);
      // On the front of the face under the nose, where lips look like lips:
      // the lower one rests on the old mouth line, so all of it can be seen.
      const scale = (Math.min(half, 58 * perDegree) * 2 * bigger) / face.mouth.width;
      drawPart(ctx, face, face.mouth, N / 2, line[line.length >> 1].y + 5 * perDegree - face.mouth.below * scale, scale);
      map.needsUpdate = true;
    },
    remove() { jaw(0); patch.removeFromParent(); geometry.dispose(); material.dispose(); map.dispose(); },
  };
}
