// Filling in a line drawing: which pixels belong to the shape you tapped.

export const PALETTE = [
  ["Red", "#e5484d"], ["Orange", "#f5872f"], ["Yellow", "#ffcf3f"],
  ["Green", "#3fae5a"], ["Light blue", "#6cc4f5"], ["Blue", "#3b6fd9"],
  ["Purple", "#8e5bd0"], ["Pink", "#f79ac0"], ["Peach", "#f8cfa9"],
  ["Tan", "#c98f5c"], ["Brown", "#7a4a2b"], ["Gray", "#9aa3ad"],
  ["Black", "#22242c"], ["White", "#ffffff"],
];

/** Widest gap in an outline, in pixels, that color won't leak out through. */
const WIDEST_GAP = 36;
const UNDER_LINES = 4;     // how far color tucks under a line, so no white shows

/** Steps from the nearest marked pixel to every other, up to `limit`. */
function spread(starts, size, w, limit, open) {
  const steps = new Uint8Array(size).fill(255), queue = new Int32Array(size);
  let end = 0;
  for (const i of starts) { steps[i] = 0; queue[end++] = i; }
  for (let at = 0; at < end; at++) {
    const i = queue[at], x = i % w, next = steps[i] + 1;
    if (next > limit) break;
    for (const j of [x ? i - 1 : -1, x < w - 1 ? i + 1 : -1, i - w, i + w]) {
      if (j < 0 || j >= size || steps[j] !== 255 || (open && !open(j))) continue;
      steps[j] = next; queue[end++] = j;
    }
  }
  return { steps, reached: queue.subarray(0, end) };
}

const NONE = 0, SHAPE = 1, OTHER = 2, SLIVER = 3;

/** Mark everything joined to `start` as `owner`. */
function flood(start, owner, patch, w, free) {
  const size = patch.length, cells = [start];
  let atEdge = false;
  patch[start] = owner;
  for (let at = 0; at < cells.length; at++) {
    const i = cells[at], col = i % w;
    if (!col || col === w - 1 || i < w || i >= size - w) atEdge = true;
    for (const j of [col ? i - 1 : -1, col < w - 1 ? i + 1 : -1, i - w, i + w]) {
      if (j >= 0 && j < size && patch[j] === NONE && free(j)) { patch[j] = owner; cells.push(j); }
    }
  }
  return { cells, atEdge };
}

/**
 * The shape around (x, y), bounded by the drawn lines.
 *
 * Children's outlines rarely close, so the lines are thickened until the
 * shape holds: just enough to shut its gaps, and no more, since thicker lines
 * also shut off thin legs. What was lost to the thickening is then grown back.
 *
 * @param ink alpha of the line layer, one byte per pixel
 * @returns a mask (1 = color this), or null where nothing encloses the point
 */
export function shapeAt(ink, w, h, x, y) {
  const size = w * h, isLine = (i) => ink[i] > 100;
  let seed = Math.min(h - 1, Math.max(0, Math.round(y))) * w + Math.min(w - 1, Math.max(0, Math.round(x)));
  if (isLine(seed)) {                                // a tap on a line means the shape beside it
    seed = spread([seed], size, w, 8).reached.find((i) => !isLine(i)) ?? -1;
    if (seed < 0) return null;
  }
  const lines = []; for (let i = 0; i < size; i++) if (isLine(i)) lines.push(i);
  if (!lines.length) return null;
  const fromLine = spread(lines, size, w, WIDEST_GAP / 2 + 1).steps;

  for (let thick = 0; thick <= WIDEST_GAP / 2; thick += 2) {
    const free = (i) => fromLine[i] > thick;
    let start = seed;
    if (!free(start)) {                              // a tap close to a line: step away from it
      start = spread([seed], size, w, thick * 2 + 2, (i) => !isLine(i)).reached.find(free) ?? -1;
      if (start < 0) return null;
    }
    // Every separate patch the thickened lines leave: 1 is the one tapped.
    const patch = new Uint8Array(size);
    const shape = flood(start, SHAPE, patch, w, free);
    if (shape.atEdge) continue;                      // it runs off the page: still leaking
    // The page outside, and other big shapes, hold their own ground. Slivers
    // (the thin end of a leg) belong to whatever grows into them first.
    const growing = shape.cells;
    const area = growing.length;
    for (let i = 0; i < size; i++) {
      if (patch[i] !== NONE || !free(i)) continue;
      const other = flood(i, OTHER, patch, w, free);
      if (other.atEdge || other.cells.length > area * 0.1) for (const cell of other.cells) growing.push(cell);
      else for (const cell of other.cells) patch[cell] = SLIVER;
    }
    for (let at = 0; at < growing.length; at++) {    // both sides grow a step at a time, and meet at the gaps
      const cell = growing[at];
      for (const next of [cell - 1, cell + 1, cell - w, cell + w]) {
        if (next < 0 || next >= size || Math.abs((next % w) - (cell % w)) > 1) continue;
        if ((patch[next] === NONE || patch[next] === SLIVER) && !isLine(next)) { patch[next] = patch[cell]; growing.push(next); }
      }
    }
    const inside = patch.map((owner) => (owner === SHAPE ? 1 : 0));
    const colored = []; inside.forEach((yes, i) => { if (yes) colored.push(i); });
    for (const i of spread(colored, size, w, UNDER_LINES, isLine).reached) inside[i] = 1;
    return inside;
  }
  return null;
}
