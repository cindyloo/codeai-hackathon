// Every call to the backend lives here, mirroring CONTRACT.md one-to-one.
// Nothing else in the frontend calls fetch().

class ApiError extends Error {}

async function request(url, options = {}) {
  let response;
  try {
    response = await fetch(url, options);
  } catch (cause) {
    throw new ApiError("Can't reach the server. Is it still running?", { cause });
  }

  let body = null;
  try {
    body = await response.json();
  } catch {
    // Non-JSON response (a proxy error page, say) — fall through to the status.
  }

  if (!response.ok) {
    throw new ApiError(body?.error || `Something went wrong (${response.status}).`);
  }
  return body;
}

const json = (body) => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

/**
 * Poll a job until it finishes. Rigging and pose generation both use this, so
 * a real provider that takes 30 seconds needs no UI change — only the progress
 * messages it reports will differ.
 */
async function waitForJob(job, onProgress, { interval = 350 } = {}) {
  let current = job;
  while (current.status === "queued" || current.status === "running") {
    onProgress?.(current.progress, current.message);
    await new Promise((resolve) => setTimeout(resolve, interval));
    current = await request(`/api/jobs/${current.id}`);
  }
  if (current.status === "error") throw new ApiError(current.error);
  onProgress?.(1, "Done!");
  return current.result;
}

export const api = {
  ApiError,

  schema: () => request("/api/schema"),

  // -- phase 1 --------------------------------------------------------
  // creationId: the render this image came from, so the 3D model is saved
  // beside its drawing and picture.
  async createAvatar(imageBlob, creationId, onProgress) {
    const form = new FormData();
    form.append("image", imageBlob, "sketch.png");
    if (creationId) form.append("creation_id", creationId);
    const job = await request("/api/avatars", { method: "POST", body: form });
    return waitForJob(job, onProgress);
  },

  // A rigged GLB comes straight back as an avatar; one without a skeleton
  // comes back as a rigging job, which takes minutes.
  async sideloadAvatar(glbFile, onProgress) {
    const form = new FormData();
    form.append("glb", glbFile, glbFile.name || "avatar.glb");
    const body = await request("/api/avatars/glb", { method: "POST", body: form });
    return body.rig ? body : waitForJob(body, onProgress);
  },

  getAvatar: (id) => request(`/api/avatars/${id}`),

  // How the avatar stands at rest: { pose } or { default: true }. Returns it.
  setRestPose: (id, body) => request(`/api/avatars/${id}/rest_pose`,
                                     { ...json(body), method: "PUT" }),

  // A photo's subject on a transparent background, as a PNG blob.
  async cutOutPhoto(imageBlob) {
    const form = new FormData();
    form.append("image", imageBlob, imageBlob.name || "photo.png");
    let response;
    try {
      response = await fetch("/api/cutouts", { method: "POST", body: form });
    } catch (cause) {
      throw new ApiError("Can't reach the server. Is it still running?", { cause });
    }
    if (!response.ok) {
      const body = await response.json().catch(() => null);
      throw new ApiError(body?.error || `Something went wrong (${response.status}).`);
    }
    return response.blob();
  },

  // drawingBlob is the drawing as it was drawn, kept as the saved copy;
  // imageBlob is what the image model works from.
  async renderSketch(imageBlob, drawingBlob, prompt, style, onProgress) {
    const form = new FormData();
    form.append("image", imageBlob, "sketch.png");
    form.append("drawing", drawingBlob, "drawing.png");
    form.append("prompt", prompt);
    form.append("style", style);
    const job = await request("/api/renders", { method: "POST", body: form });
    return waitForJob(job, onProgress);
  },

  // Move joints by hand: { positions: { joint: [x, y, z] } }, or { undo: true }.
  // Rebuilding the rig takes a minute or so; resolves to the updated avatar.
  async moveJoints(avatarId, body, onProgress) {
    const job = await request(`/api/avatars/${avatarId}/joints`, json(body));
    return waitForJob(job, onProgress, { interval: 1000 });
  },

  async tposeAvatar(avatarId, onProgress) {
    const job = await request(`/api/avatars/${avatarId}/tpose`, { method: "POST" });
    return waitForJob(job, onProgress);
  },

  // -- phase 2 --------------------------------------------------------
  async createPose(avatarId, prompt, onProgress) {
    const job = await request(`/api/avatars/${avatarId}/poses`, json({ prompt }));
    return waitForJob(job, onProgress);
  },

  // Things to ask this avatar to do; the server may ask a language model.
  async thinkOfIdeas(avatarId) {
    const job = await request(`/api/avatars/${avatarId}/ideas`, { method: "POST" });
    return (await waitForJob(job)).ideas;
  },

  // Moves other people kept that suit this avatar's skeleton: [{ id, name }].
  learnedMoves: async (avatarId) =>
    (await request(`/api/avatars/${avatarId}/learned`)).moves,
  // One of them, as a clip for this avatar.
  useLearnedMove: (avatarId, moveId) =>
    request(`/api/avatars/${avatarId}/learned/${moveId}`, { method: "POST" }),

  getClip: (id) => request(`/api/clips/${id}`),

  // A move built by hand on the Teach step's sliders.
  createClip: (clip) => request("/api/clips", json(clip)),

  // -- phases 3 & 4 ---------------------------------------------------
  // continueFrom: an earlier run's id, to carry on from the pose it ended on.
  startRun: (avatarId, targetClipId, config, speed = 1, continueFrom = null) =>
    request("/api/training/runs",
      json({ avatar_id: avatarId, target_clip_id: targetClipId, config, speed,
             continue_from: continueFrom })),

  // A plain link, not a fetch: the server names the file and the browser
  // saves it.
  exportGlbUrl: (runId) => `/api/training/runs/${runId}/export.glb`,
  // The avatar with every move on its Play list baked in, and the clip on
  // screen (clipId) even if it isn't saved.
  exportAvatarGlbUrl: (avatarId, clipId) =>
    `/api/avatars/${avatarId}/export.glb${clipId ? `?clip=${clipId}` : ""}`,
  // The same two as a USDZ, which takes a moment to make. Resolves to its link.
  async makeUsdz({ runId, avatarId, clipId }, onProgress) {
    const job = await request(
      runId ? `/api/training/runs/${runId}/export.usdz`
        : `/api/avatars/${avatarId}/export.usdz${clipId ? `?clip=${clipId}` : ""}`,
      { method: "POST" });
    return (await waitForJob(job, onProgress)).url;
  },

  runControl: (runId, action, body = {}) =>
    request(`/api/training/runs/${runId}/${action}`, json(body)),

  /**
   * Subscribe to a run's episode stream. Returns a close() function.
   *
   * The stream always replays from episode 1, so attaching a moment after the
   * run starts still draws a complete learning curve.
   */
  streamRun(runId, { onEpisode, onEnd, onError }) {
    const source = new EventSource(`/api/training/runs/${runId}/events`);

    // EventSource reconnects on its own, and the server replays from episode 1,
    // so without this guard a dropped connection redraws the whole curve on top
    // of itself. Only shows up behind a proxy that closes idle connections.
    let lastEpisode = 0;
    source.addEventListener("episode", (e) => {
      const episode = JSON.parse(e.data);
      if (episode.episode <= lastEpisode) return;
      lastEpisode = episode.episode;
      onEpisode?.(episode);
    });
    source.addEventListener("end", (e) => {
      onEnd?.(JSON.parse(e.data));
      source.close();
    });
    source.onerror = () => {
      // EventSource retries by itself; only surface a failure once it has
      // actually given up, otherwise a normal reconnect looks like an error.
      if (source.readyState === EventSource.CLOSED) {
        onError?.(new ApiError("Lost contact with the training run."));
      }
    };
    return () => source.close();
  },

  // -- behaviours -----------------------------------------------------
  listBehaviours: (avatarId) =>
    request(`/api/behaviours?avatar_id=${encodeURIComponent(avatarId)}`),

  saveBehaviour: (body) => request("/api/behaviours", json(body)),

  // Returns { avatar } so a deleted model move can leave the avatar's moves.
  deleteBehaviour: (id) =>
    request(`/api/behaviours/${id}`, { method: "DELETE" }),
};
