# Train Your Avatar

We think engaging learners to create and train their own model is a compelling
computational exercise and generative AI collaboration.

You can draw a picture of your object or take a picture. You can also upload a GLB to train it for a new animation!

```text
draw or upload -> render image -> glb or upload ->rig -> teach -> train -> play -> render a WebM video
```

Go to the [project wiki](https://github.com/grega/codeai-hackathon/wiki) for
background and design notes.

Also see https://medium.com/@csbishopfilm/hacking-animaition-e38935e0cb27 for a deeper dive
<br/><br/>
<img width="600" height="400" alt="Screenshot 2026-10-10 at 9 39 24 AM" src="https://github.com/user-attachments/assets/09730e4c-4299-4b8f-9a8e-af60d9c0470a" />
<br/>Build a custom move!<br/>
<br/>
<img width="600" height="400" alt="custom move" src="https://github.com/user-attachments/assets/5d336a8d-5630-4b4e-9df9-1be9166ea70b" />
<br/><br/>Train the model to do the move!<br/><br/>
<img width="600" height="400" alt="Screenshot 2026-10-10 at 9 47 04 AM" src="https://github.com/user-attachments/assets/946f2238-10fe-45c4-b8dd-59401d7b975a" />
<br/><br/>How many rounds does it take to get a good animation?<br/><br/>
<img width="600" height="400" alt="Screenshot 2026-10-11 at 9 31 38 AM" src="https://github.com/user-attachments/assets/ecd0767b-2a51-4d18-8223-3f97ae0bf2b3" />
<br/><br/>Download the model or make a movie to show your friends!<br/><br/>
<img width="600" height="400" alt="Screenshot 2026-10-11 at 9 33 51 AM" src="https://github.com/user-attachments/assets/253983ba-4997-4650-ae10-829b14798818" />

https://github.com/user-attachments/assets/392460ca-f257-4e78-99aa-cbb683b954ec




## Setup

Python is pinned with [asdf](https://asdf-vm.com).
Google Chrome is required for the final video recording step.

```bash
asdf install                                  # python 3.13.9, per .tool-versions
python -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env                          # optional; all vars have defaults
```

`.env` is gitignored and never overrides a real environment variable, so the
same config works locally and as Heroku config vars.

## Run

```bash
.venv/bin/flask --app app run --debug         # http://localhost:5000
.venv/bin/pytest                              # contract suite
```

`--debug` restarts on file change and the store is in memory, so an edit
mid-session loses the current avatar. Drop the flag when demoing.

No npm install and no build step — Vue and three.js load from a CDN via the
import map in `static/index.html`.

## Final video rendering

The Render step turns a saved behaviour into a customizable five-second WebM
video. It combines the current avatar rig with the behaviour's JSON animation
clip, so the server does not need to bake another GLB:

```text
Rig (procedural or GLB) + Clip -> Three.js preview -> 1280x720 WebM
```

The learner can choose the move, stage lighting, and camera motion before
recording. Rendering uses `canvas.captureStream()` and `MediaRecorder`; the
finished video remains in the browser and is downloaded directly rather than
uploaded to Flask.

Real GLB rigs must expose the 16 contract bone names from `schemas.py`. The same
viewport path applies the JSON clip to procedural and GLB rigs, which keeps the
mock and real provider workflows aligned.

To skip drawing, use **Load GLB** on the Draw step. A skinned binary glTF with
all 16 contract bones, under their contract names or the supported Mixamo
aliases, is used as-is. A GLB with a mesh but no skeleton is auto-rigged
instead: with `PROVIDER_RIGGING=real` it goes to the rigging service's
`/mesh/upload`, which renders a front view to classify and place joints on,
then through `/infer_joints` and `/rig` as a drawing would. GLB sideloads are
not subject to the sketch upload limit.

## Saved copies

Each step of making a character saves its file to
`DATA_DIR/creations/<date>-<time>-<id>/`: `1-drawing.png`, `2-picture.png` (the
fal.ai image), `3-model.glb` (only if a 3D model was built) and `4-posed.png`.
Each render starts a new folder and nothing is overwritten or cleaned up. **Save
a copy** at the top of the page downloads the drawing, the picture and the 3D
model. The model comes with every move on the Play list, as a GLB (each move
separate) or a USDZ (the moves one after another, since USD has one timeline;
the avatar builder makes it, so it needs `PROVIDER_RIGGING=real`). On a
host with a temporary disk the folders are lost on restart unless `DATA_DIR` is
on a persistent volume.

## Posing by hand

On Teach, hold Shift and drag any part of the avatar: the joints above it turn
to follow, live (`static/js/drag.js`). That opens Build a move by hand, where
the sliders move to match. Under the picture, **Undo** takes back the last pull,
slider change or reset, one at a time, and **Reset pose** puts the body back to
its resting pose; both keep the poses already added. A drag without Shift
always turns the model. A touch screen has no Shift, so there a finger on the
body pulls it once the builder is open. Bones turn but don't move apart, so a
part can go only as far as its limb reaches.

## Moves that fit the body

`bodies.py` reads what kind of body an avatar has from its skeleton (person,
four-legged, winged, fish, other), which way each bone points and what was
drawn. Typed moves, the suggestions on Teach and the language model's prompt
all use it, so "walk" on a horse is a four-legged walk.

Saving a move on Teach also keeps it in `DATA_DIR/moves`, and it is offered to
any later character whose skeleton has the bones it turns pointing much the
same way (`move_library.py`). Drawings, prompts and typed names are not kept:
moves are named from a fixed word list or the parts they move. Like saved
copies, they last only as long as the disk does.

## Deploy

Heroku, via the `Procfile` / `.python-version` / `app.json` in this repo:

```bash
heroku create avatar-trainer
heroku ps:scale web=1            # must stay 1 — the store is in memory
git push heroku HEAD:main        # Heroku only builds its default branch
```

Use a Basic dyno or higher: Eco dynos sleep, and sleeping loses every avatar.
Full notes, including why one dyno and how SSE survives the router timeouts:
[docs/deploy.md](docs/deploy.md).

## Providers

Each phase reads a `mock`/`real` env var, independently:

```bash
PROVIDER_POSING=real .venv/bin/flask --app app run
```

| Var | Phase | Interface | Mock |
|---|---|---|---|
| `PROVIDER_RIGGING` | 1 — rendered image → rigged avatar | `Rigger` | returns the standard 16-bone figure |
| `PROVIDER_POSING` | 2 — prompt → pose | `Poser` | keyword-matches hand-authored clips |
| `PROVIDER_TRAINING` | 3–4 — train towards a pose | `Trainer` | hill-climber scored by `rewards.py` |

The UI status bar shows which are active. Adding one:
[docs/adding-a-provider.md](docs/adding-a-provider.md).

The real rigger calls the supplied ngrok service only from Flask:

```bash
RIGGING_SERVICE_URL=https://carie-spatterdashed-vella.ngrok-free.dev \
PROVIDER_RIGGING=real .venv/bin/flask --app app run
```

On a cache miss it classifies the rendered character image, generates two
T-pose augmentations, automatically confirms candidate A, and then runs mesh
generation, joint inference, and rigging. Existing completed rigs skip those
build steps.

`RIGGING_SERVICE_TIMEOUT` is the overall remote deadline (default 300 seconds)
including augmentation, and `RIGGING_POLL_INTERVAL` controls mesh/rig status
polling (default 5 seconds). Other vars: `EPISODE_RATE` (episodes/sec at speed
1, default 20), `DATA_DIR`, `MAX_UPLOAD_BYTES`, `MAX_GLB_UPLOAD_BYTES`.

## Claude prompt endpoint

`POST /api/llm/generate` runs a prompt against a Claude model for the teams
building the real providers. It costs money, so it is **off until configured**
and returns 404 to anyone without the token.

```bash
export LLM_API_TOKEN=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
export CLAUDE_ALLOWED_MODELS="claude-opus-5-5,claude-sonnet-5-5"   # empty = refuse everything
export ANTHROPIC_API_KEY=sk-ant-...

curl -s localhost:5000/api/llm/generate \
  -H "Authorization: Bearer $LLM_API_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"model_id":"claude-sonnet-5-5","prompt":"Say hello","max_tokens":100}'
```

`GET /api/llm/models` lists what this deployment allows and your current
rate-limit usage.

The sketch render (`POST /api/renders`) and T-pose (`POST
/api/avatars/<id>/tpose`) features use fal.ai instead — set `FAL_KEY`. Models
default to Qwen Image Edit (`fal-ai/qwen-image-edit-2511`) for the
"Use my drawing" render, FLUX.1 Kontext (`fal-ai/flux-pro/kontext`) for the
"Turn into a cartoon" render and posing, and BiRefNet (`fal-ai/birefnet/v2`) for
background removal; override with `FAL_LINES_MODEL`, `FAL_RENDER_MODEL`,
`FAL_TPOSE_MODEL` and `FAL_BG_REMOVAL_MODEL`.

**The token is server-side only — never ship it to the browser.** The frontend
does not call this endpoint. Details, including the threat model:
[docs/llm-endpoint.md](docs/llm-endpoint.md).

## Layout

```
app.py              routes
schemas.py          the contract — bones, poses, clips, validation
rewards.py          reward function; the UI sliders map to its terms
training.py         run lifecycle, SSE pacing, pause/stop/speed
jobs.py             thread-backed job runner for slow providers
store.py            in-memory registries, wiped on restart
providers/
  base.py           the three ABCs
  mock/             stand-ins to copy
  real/             implementations go here
static/
  index.html        importmap: vue + three
  js/api.js         every fetch call
  js/viewport.js    preview + final Three.js rendering for both rig formats
  js/recorder.js    fixed-duration browser WebM capture
  js/components/    one per screen
  js/pipeline/      built line-extraction bundle (generated, see below)
  vendor/           browser-only WebM duration metadata helper
pipeline/           line-extraction source + tests (see below)
tests/test_contract.py
```

## Image pipeline

On the Draw step people can color their drawing with a brush or a fill bucket
(`static/js/coloring.js`), always under the lines. "Use my drawing" neatens the
result with an image model; "Skip the tidying" uses it exactly as drawn.

`static/js/components/StepSketch.js` runs every uncolored line drawing through a
browser-side OpenCV.js pipeline (`pipeline/src/pipeline.ts`'s
`extractLineDrawing()`) before sending it to `/api/renders` — perspective
correction, denoise, illumination normalization, binarize, stroke cleanup.
The rendered PNG returned by that endpoint is then sent to `/api/avatars`, so
the rigger receives the designed character shown in the preview.

This is the one piece of Node tooling in an otherwise build-free app,
kept isolated in `pipeline/` on purpose:

```bash
cd pipeline
npm install
npm test              # vitest — per-stage unit tests + a golden-image e2e test
npm run build         # bundles to ../static/js/pipeline/pipeline.js
```

`static/js/pipeline/pipeline.js` is a committed, vendored build artifact —
rebuild and commit it after editing anything under `pipeline/src/`.

## Not built

Real providers, user auth, persistence across restarts, and the environments
themselves. The Play screen currently previews the behaviour library that
future environments will draw on.
