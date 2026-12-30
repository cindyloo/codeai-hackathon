# Contract

Reference for the three provider integration points. Types in `schemas.py`,
signatures in `providers/base.py`, checks in `tests/test_contract.py`.

## Ownership

| Area | Owner | Touches | Leaves alone |
|---|---|---|---|
| Auto-rigging (phase 1) | rigging | `providers/real/rigging.py` | everything else |
| LLM pose generation (phase 2) | pose | `providers/real/posing.py` | everything else |
| Reinforcement learning (phases 3–4) | RL | `providers/real/training.py`, `rewards.py` (by proposal) | everything else |
| Glue, UI, contract | prototype | everything else | `providers/real/*` |

## Skeleton

18 bones. Defined in `schemas.BONE_TREE`, served at `GET /api/schema`.

```
root
└ hips ─┬ spine ─┬ neck ─ head
        │        ├ L_shoulder ─ L_elbow ─ L_hand
        │        └ R_shoulder ─ R_elbow ─ R_hand
        ├ L_hip ─ L_knee ─ L_foot
        ├ R_hip ─ R_knee ─ R_foot
        └ tail ─ tail_tip                      (animals only)
```

The set is closed: any other bone name raises `ContractError`.

A GLB rig may lack any of the twelve limb bones and the two tail bones
(`schemas.OPTIONAL_BONES`: the arms' shoulders, elbows and hands, the legs'
hips, knees and feet, and `tail`, `tail_tip`). An armless tomato with legs is
still an avatar, and so is a fish: seg_server rigs one as a spine with fins and
a tail; the pectoral fins drive the arm bones, `joint_tail_base` and
`joint_tail_tip` the tail, and it has no legs. Poses leave missing bones alone.
A bird and a four-legged animal can have a tail too. The body — hips, spine,
neck, head — is required. Each avatar's `bones` lists the ones its model really
has. The tail points straight back (-Z): `tail` y wags it, x lifts it. A
four-legged animal's may hang down or stand up instead; `tail_tilt` on the
avatar is that angle, and the sliders and built-in moves turn a wag to match.
The stick figure draws no tail. Training still scores against the full figure,
so a fish can be rewarded for leg moves it cannot show.

12 of the 18 are articulated (`schemas.ARTICULATED_BONES`) — training moves only
these. Hands and feet follow their parents.

## Pose

Bone name → local rotation relative to rest, quaternion `[x, y, z, w]`.

```json
{ "L_shoulder": [0, 0, -0.64, 0.77], "R_shoulder": [0, 0, 0.64, 0.77] }
```

- Omitted bones are filled from rest.
- Quaternions are normalised on the way in.
- Build them with `rewards.quat_from_euler(x_deg, y_deg, z_deg)`.

### Rotation conventions

| Movement | Rotation |
|---|---|
| Raise left arm | `L_shoulder` z = -90 (straight up) |
| Raise right arm | `R_shoulder` z = +90 |
| Swing arms forward/back | about Y (+Y = left arm forward, right arm back) |
| Swing leg forward | negative X |
| Bend knee | positive X |
| Bend wrist (`L_hand`, `R_hand`) | about Z like the elbow: `L_hand` z = -30 lifts the left hand in a T-pose, `R_hand` z = +30 the right |
| Point toes (`L_foot`, `R_foot`) | positive X points them down, negative lifts them |
| Spread legs | `L_hip` z = -25, `R_hip` z = +25 |
| Lean forward | `spine` x = +30 |

Rotating an arm about X has no effect; the arm lies along the X axis.

A pose may turn any bone about any axis, to any angle; nothing here is a
limit. The Teach sliders show the usual directions, and **Bend any way**
shows all three for every bone, a full turn each. Training searches only
`ARTICULATED_BONES`, so turns of the hips, hands, feet and tail tip play and
save but are not learned.

`L_hand` and `L_foot` turn at the wrist and ankle. seg_server's skeleton
has `joint_wrist_*` and `joint_ankle_*` for that (its `joint_hand_*` is at
the fingertips and `joint_foot_*` mid-sole); the rename makes the wrist
`L_hand` and the ankle `L_foot` (on four legs, `joint_front_ankle_*` is the
hand and `joint_rear_ankle_*` the foot) and leaves the fingertip and sole joints
with their seg_server names. A rig from before seg_server added them is
re-rigged with them the next time it loads from the cache.

### Resting pose

The rig binds in a T-pose, and every pose is a rotation from it. An avatar
also has a **resting pose**, `Avatar.rest_pose`, served as `rig.rest_pose`
(every bone): how it stands when nothing moves it. By default a character
with arms holds them down at its sides (`pose_library.default_rest_pose`,
shoulders ±70° about Z); fish fins and wings, known by their seg_server
joint names, stay spread. `PUT /api/avatars/<id>/rest_pose` sets another.

A bone a keyframe leaves out is at the resting pose, not the T-pose — on
screen, in training targets, and in exported GLBs (`rewards.full_pose`).
Training starts from it and measures `match` from it
(`TrainConfig.rest_pose`, set by the server).

### Squash and stretch

A keyframe may also carry `stretch`, a whole-figure squash and stretch as a
fraction of height, within ±0.5 (`schemas.MAX_STRETCH`). The figure scales
about its feet: `1 + stretch` tall and `1 / sqrt(1 + stretch)` wide, so its
volume holds. `0.4` is 40% taller and thinner, `-0.4` 40% shorter and wider.
Omitted means 0.

```json
{ "t": 0.8, "pose": { "spine": [0, 0, 0, 1] }, "stretch": -0.3 }
```

It is not part of the pose: training ignores it. In an exported GLB it is a
`scale` animation on a node named `stretch_pivot` at the model's feet, above
everything else in the scene, and loading that file back reads it as
`stretch` again.

## Clip

A single pose is a one-keyframe clip. Phases 2 and 3 use the same type.

```json
{
  "name": "Arms in the air",
  "fps": 24,
  "loop": true,
  "keyframes": [
    { "t": 0.0, "pose": {} },
    { "t": 0.5, "pose": {} }
  ]
}
```

`t` is seconds from start, strictly increasing. Limits: 240 keyframes, 30s.

## Rig

```json
{ "format": "procedural" | "glb", "skeleton": ["hips"], "glb_url": null }
```

- `procedural` — browser builds the figure from the bone tree; no asset needed.
- `glb` — browser loads a skinned mesh.

Both render through the same viewport path.

### GLB requirements

Verified against a synthetic fixture (`tests/fixtures/mixamo-style.glb`, 28KB,
committed) **and** a real Meshy export. Point the mock rigger at any GLB to
exercise the path:

```bash
MOCK_RIG_GLB=tests/fixtures/mixamo-style.glb flask --app app run
```

| Requirement | Why |
|---|---|
| **Bind in a T-pose** — arms out along ±X, legs down | A pose is defined as a rotation *away from bind*. An A-pose rig comes out with the arms wrong by the A/T difference. This is the one thing the browser cannot detect or correct. |
| Bone names either `schemas.BONES` or Mixamo convention | Resolved by contract name first, then `MIXAMO_BONE_MAP` |
| Any per-bone local axes | The browser reads each bone's bind rotation and retargets through world space, so `+Y`-down-the-limb rigs work unchanged |
| Any scale/units | Normalised to ~1.55 units tall on load; centimetre exports are fine |
| Baked animations | Imported as moves (`gltf.read_clips`): each becomes a clip on Teach and a "from your model" behaviour on Play. Rotations only — root translation (a bob) is dropped. The viewport never plays them directly, so they can't fight the trainer for the bones |

### Two traps, both of which load cleanly and then move wrongly

**1. Mixamo's `LeftShoulder` is the clavicle.** The upper arm — what our
`L_shoulder` means — is `LeftArm`.

**2. The sides are mirrored, deliberately.** Our `L_*` bones sit at **−x**
(screen-left). Mixamo's `Left` is the character's **anatomical** left, which is
**+x** for a character facing +z — screen-right. So `L_*` maps to `Right*`.

Get this backwards and nothing looks broken: bones resolve, the mesh renders,
and then every arm raise drives the arm *downwards*, because a −90° z rotation
lifts a limb lying along −x and lowers one lying along +x.

We keep screen-relative sides because that is what the poses and rotation
conventions above are written against, and because a child reads "the left one"
as the one on the left of the screen. The cost: a pose meaning the character's
anatomical left plays on its right — invisible for symmetric moves like waving,
wrong for "raise your right hand".

The mapping is in `schemas.MIXAMO_BONE_MAP` and ships to the browser on both
`/api/schema` and every rig object.

**Bone names arrive mangled, variously.** A bone authored as `mixamorig:LeftArm`
has been seen as `mixamorigLeftArm` (three's `sanitizeNodeName` strips `:`),
`mixamorig_LeftArm` (FBX conversion), and `mixamorig_LeftArm_011` (exporter
index). The viewport normalises all of these; the real Meshy export tested was
the last form.

A Mixamo rig has ~65 bones to our 16. Unmapped bones (fingers, toes, Spine1/2)
stay at bind — fine, though torso bends read as stiffer since our single `spine`
drives only the first of three spine joints.

**Proportions are still shared, not per-rig.** `rewards.py` scores `arm_height`
and `symmetry` using `BONE_TREE` offsets, so a GLB with different limb lengths is
scored against a differently-proportioned body than the one on screen. Poses
themselves are rotation-only and unaffected. Fixing it means letting `Rig` carry
its own offsets — worth doing once real rigs derive proportions from the drawing.

## Episode

One per training episode, streamed over SSE.

```json
{ "episode": 47, "reward": 0.68, "best_reward": 0.71, "match": 0.55,
  "exploration": 0.32, "pose": {}, "per_joint_error": { "L_shoulder": 0.12 },
  "stretch": 0.0, "key": 0, "keys": 1, "key_match": 0.55,
  "done": false, "note": "New best!" }
```

| Field | Meaning |
|---|---|
| `reward` | score of the pose tried this episode; depends on the slider weights |
| `best_reward` | high-water mark; never decreases |
| `match` | distance to target, 0 at the starting pose, 1 at the target |
| `per_joint_error` | 0..1 per articulated bone; drives the joint heat colours |
| `exploration` | 0..1, how large the random changes currently are |
| `stretch` | the learner's squash/stretch with `pose` |
| `key`, `keys` | which key pose is being learned (0-based), out of how many |
| `key_match` | match to that key pose; `match` is the average over all of them |

A move can have several **key poses** (`rewards.key_frames`): a squash then a
stretch has two, a walk has a stride on each leg. They are the frames where
the move is furthest out, skipping ones that are nearly a pose already chosen,
at most four. Trainers learn each in turn — `Trainer.each_key_pose` splits the
episodes between them and numbers them as one run — and the learned move
plays every one at the move's own timing. The run's JSON lists them as
`key_poses` (`t` from the first) with `loop_seconds`. A move with one key pose
trains exactly as a single target. Stretch is learned alongside the joints:
`pose_match` and `match` count a missed stretch through
`rewards.target_distance`, so a move that only squashes starts at 0%, not
100%. A trainer only needs to search stretch when the target has one. When a
round continues, `TrainConfig.start_keys` gives where each key pose ended
(`start_pose`/`start_stretch` start any it doesn't cover).

`reward` and `match` differ whenever the weights reward something other than
copying the target.

## Training output

A finished run exports two artifacts. They have different audiences, and the
split matters — see the warning below.

| Endpoint | What it is | For |
|---|---|---|
| `GET /api/training/runs/<id>/export.glb` | The avatar's own model, node rotations baked to the learned end pose, with everything below embedded in `asset.extras.avatarTrainer` | Rendering, 3D tools, humans |
| `GET /api/training/runs/<id>/export.json` | Bones, start pose, end pose, provenance. Nothing else | The animation step |

Built by `export.py`; GLB surgery and the server-side retarget live in
`gltf.py`. GLB-format rigs only — a procedural avatar returns 409 with
"there's no model to export".

### The two poses

**Start is the T-pose**: every bone at identity. That is our rest pose *and* the
GLB's bind pose, so both skeletons agree at frame zero of any animation. It
needs no baking — it is the file's natural state.

**End is what the learner reached** — the last episode's pose. The hill-climber
only accepts improvements, so the last pose is also the best one; taking it from
the end of history means a run stopped early still exports what was on screen.

A GLB can hold only one static pose in its node rotations, so the file *is* the
end state and the start pose rides in `extras`.

### The document

```json
{
  "schema_version": 1,
  "run_id": "run_…", "avatar_id": "av_…",
  "skeleton": { "bones": [...], "articulated": [...],
                "hierarchy": {...}, "rest_offsets": {...},
                "pose_format": "bone name -> local rotation relative to rest, quaternion [x, y, z, w]" },
  "poses":   { "start": { "hips": [0,0,0,1], ... },
               "end":   { "hips": [0,0,0,1], "L_shoulder": [...], ... } },
  "target":  { "name": "Arms in the air", "prompt": "waves arms in the air" },
  "training": { "episodes_run": 200, "best_reward": 0.9, "match": 0.7,
                "reward_weights": {...} }
}
```

`export.glb` adds `node_map` (contract bone → the GLB node actually driven),
`unmapped_bones`, `bone_aliases` and `posed: "end"`. It is self-describing on
purpose: a consumer needs no other file to interpret the poses.

### ⚠️ Do not send the GLB to a language model

A real Meshy export is ~3.6MB — roughly 5M characters base64'd, essentially all
mesh, textures and skin weights that no model can act on. `export.json` is ~3KB
and carries every fact the animation step needs. A test pins it under 20KB.

### Next step: animation (not built)

Turning start → end into in-between keyframes is the same shape as an existing
interface:

```
(start pose, end pose, intent) -> Clip
```

`Clip` already exists and the viewport already plays it, so the natural home is
a fourth provider alongside `Rigger`/`Poser`/`Trainer` rather than a new
pipeline. Worth knowing before building it:

- **Feed it `export.json`, not the GLB.** The bone list, `pose_format` and
  `rest_offsets` in that document are what make a pose interpretable.
- **The rotation conventions above are not guessable.** Put them in the prompt,
  or the model will invent a sign convention and limbs will bend backwards.
- **Ask for a `Clip`.** `validate_clip()` then enforces the bone names,
  normalises the quaternions and rejects out-of-order keyframes for free — the
  same guard rail the LLM poser gets.
- **Baking that clip into the GLB as a glTF `animation`** (channels + samplers)
  is a separate, later job. Nothing currently writes one, and the viewport
  deliberately ignores baked animations because they fight `applyPose`.

### Known duplication

The world-space retarget exists **twice**: `gltf.pose_glb` (Python, for export)
and `#applyPoseGlb` in `static/js/viewport.js` (browser, for display). Same
maths, two implementations — change one and you must change the other.
`tests/test_export.py` pins the Python side and asserts the two normalisers
agree, but it cannot see the browser. The eventual fix is to compute poses
once, server-side, and have the viewport apply what it is handed.

## Interfaces

```python
class Rigger(ABC):                                    # phase 1
    def rig(self, image_bytes: bytes, mime: str, progress) -> Rig: ...
    # optional: re-rig with joints moved by hand; Rig.source_id says which rig
    def move_joints(self, source_id: str, positions: dict, progress,
                    *, undo: bool = False) -> Rig: ...

class Poser(ABC):                                     # phase 2
    def pose(self, prompt: str, rig: Rig, progress) -> Clip: ...

class Trainer(ABC):                                   # phases 3 & 4
    def train(self, rig: Rig, target: Clip, cfg: TrainConfig,
              stop: threading.Event) -> Iterator[Episode]: ...
```

## Rules

All checked by `tests/test_contract.py`.

1. Accept and return only `schemas.py` types.
2. Import from `schemas` and `rewards` only.
3. Fail with `ProviderError(user_message=...)`. `user_message` is shown verbatim
   to an 11-year-old; everything else stays on the server.
4. Call `progress(fraction, message)`.
5. Trainers check `stop.is_set()` between episodes and return promptly.
6. Trainers do not sleep — the server paces the stream.
7. Posers are deterministic: same prompt, same clip. Pin temperature to 0 or
   cache by prompt.
8. Score with `rewards.reward()`, passing `stretch`/`target_stretch`; the UI
   sliders are labelled with its terms.

## Swapping in a real provider

```bash
cp providers/mock/posing.py providers/real/posing.py   # rename MockPoser -> RealPoser
export PROVIDER_POSING=real
pytest                                                  # same suite, your code
```

The three switches are independent:

```bash
PROVIDER_POSING=real flask --app app run
```

`PROVIDER_RIGGING`, `PROVIDER_POSING`, `PROVIDER_TRAINING` each take `mock` or
`real`. The UI status bar shows which are active. Worked example in
`docs/adding-a-provider.md`.

## HTTP API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/schema` | bone tree, rest pose, reward labels, active providers |
| POST | `/api/renders` | multipart `image`, `prompt`, optional `style` (`lines`, `colored` to keep the drawing's colors, or `animated`), optional `drawing` (the original, for the saved copy) → job → rendered PNG + `creation` (the saved copies: `{id, copies: {kind: url}}`) |
| POST | `/api/avatars` | multipart rendered `image`, optional `creation_id` from its render → rigging job |
| GET | `/api/creations/<id>/<kind>` | download a saved copy; `kind` is `drawing`, `picture`, `model` or `posed` |
| GET | `/api/avatars/<id>` | avatar record including rig |
| GET | `/api/avatars/<id>/image` | the rendered image supplied to rigging |
| GET | `/api/avatars/<id>/glb` | GLB bytes when `format == "glb"` |
| POST | `/api/avatars/<id>/tpose` | job → forward-facing, T-pose, transparent PNG, built from the image supplied to rigging |
| POST | `/api/avatars/<id>/poses` | `{prompt}` → job → clip; a move that ends away from its start gets its way back added (`pose_library.with_way_back`) |
| POST | `/api/avatars/<id>/ideas` | job → `{ideas: [...]}`, things to ask this body to do; the avatar's own `ideas` until then |
| GET | `/api/avatars/<id>/learned` | `{moves: [{id, name}]}`, moves other people saved that suit this skeleton (`move_library.py`) |
| POST | `/api/avatars/<id>/learned/<move>` | that move → clip for this avatar |
| PUT | `/api/avatars/<id>/rest_pose` | `{pose}` or `{default: true}` → the avatar with its new resting pose |
| POST | `/api/avatars/<id>/joints` | `{positions: {joint: [x, y, z]}}` (GLB joint names, model space at rest) or `{undo: true}` → job → avatar re-rigged with its joints moved; 409 unless `rig.joints_movable` |
| GET | `/api/clips/<id>` | a clip |
| GET | `/api/jobs/<id>` | `{status, progress, message, result, error}` |
| POST | `/api/training/runs` | `{avatar_id, target_clip_id, config, speed}` |
| GET | `/api/training/runs/<id>/events` | SSE: `episode` events, then `end` |
| POST | `/api/training/runs/<id>/{stop,pause,resume,speed}` | control |
| GET | `/api/training/runs/<id>/export.glb` | posed GLB + embedded metadata |
| GET | `/api/avatars/<id>/export.glb` | the avatar with every move on its Play list, each its own animation; `?clip=<id>` adds one that isn't saved yet, first |
| POST | `/api/avatars/<id>/export.usdz`, `/api/training/runs/<id>/export.usdz` | job → `{url}`, the same model as a USDZ (needs the real rigger); USD has one timeline, so the moves play one after another in the GLB's order |
| GET | `/api/exports/<key>.usdz` | the USDZ a job made; only the last few are kept |
| GET | `/api/training/runs/<id>/export.json` | poses + provenance, for the animation step |
| GET/POST | `/api/behaviours` | named behaviours |

- Rigging and pose generation return a job immediately; poll `/api/jobs/<id>`.
- Training uses SSE and replays from episode 1 on connect.
- Errors are always `{"error": "message safe to show a child"}`.
