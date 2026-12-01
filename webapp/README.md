---
title: Oculus
sdk: docker
app_port: 7860
---

# Oculus demo web app

Upload a retinal fundus photo. The app:

1. Checks the image (size, brightness, blur, whether a retina is visible) and shows warnings.
2. Preprocesses it exactly as in training (02-preprocessing): crop black border, pad to square, resize to 512x512, Ben Graham lighting correction, JPEG quality 95 — unless **Image has already been processed** is checked.
3. Shows the preprocessed image.
4. **Stage 1:** DR vs no DR with the validation threshold (real `stage1_binary.pt`).
5. **Stage 2:** grade 1–4 when `stage2_grading.pt` is present; otherwise a placeholder.

The UI follows the Oculus screening mockup, with the WebGL aurora background from the aurora artifact.

## Run it

```bash
cd webapp
pip install -r requirements.txt
python server.py
```

Then open http://127.0.0.1:7860.

## Models

See `models/README.md` for the file names. `.pt` weights are gitignored.

## Layout

| Path | Role |
|---|---|
| `server.py` | FastAPI app + Stage 1 analyse API |
| `static/index.html` | Screening UI |
| `static/aurora.js` | WebGL aurora background |
| `models.py` / `preprocessing.py` / `quality.py` | Inference pipeline |
