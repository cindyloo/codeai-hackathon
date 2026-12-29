# Face test

An experiment, separate from the app: a character copies your face, live.

Tap its mouth and trace an eye, turn on the camera, and it either moves its own
eyes and mouth ("Cartoonize my expression") or wears yours ("Mirror me").

## Run it

Three things are not in the repository. From this folder:

```bash
mkdir -p vendor/tasks-vision
npm pack @mediapipe/tasks-vision@1.5.0 --pack-destination vendor
tar xzf vendor/mediapipe-tasks-vision-1.5.0.tgz -C vendor/tasks-vision --strip-components=1
curl -L -o vendor/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
cp /path/to/a/rigged/character.glb horse.glb
python3 -m http.server 5090 --bind 127.0.0.1
```

Then open http://localhost:5090. The character must stand upright, face +z and
have a skeleton.

## Files

- `features.js`: eyes and eyebrows, reading expressions, "Mirror me" cut-outs
- `mouth.js`: finds the painted mouth, replaces it, and drops the jaw
- `main.js`: the page, camera and recording

## Privacy

Faces are read in the browser, and camera pictures are not saved. MediaPipe
normally sends usage data to Google; the Content-Security-Policy in
`index.html` stops this page connecting to other sites. Keep it, and get a
privacy review before children use this. A "Mirror me" movie shows the
person's real eyes and mouth.
