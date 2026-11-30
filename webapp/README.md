# Oculus demo web app

Upload a retinal fundus photo. The app:

1. Checks the image (size, brightness, blur, whether a retina is visible) and shows warnings.
2. Preprocesses it exactly as in training (02-preprocessing): crop black border, pad to square, resize to 512x512, Ben Graham lighting correction, JPEG quality 95.
3. Shows the preprocessed image.
4. **Stage 1:** DR vs no DR, with the probability, using the validation threshold.
5. **Stage 2:** only if DR is detected, grade 1-4 with a confidence for each grade.

If a model file is missing, that stage shows **No model found**.

## Run it

```bash
cd webapp
pip install -r requirements.txt
python server.py
```

Then open http://127.0.0.1:7860. The UI matches the Oculus mockup (aurora background, gauges, cards). Stage 1 uses `models/stage1_binary.pt`. Stage 2 appears when `models/stage2_grading.pt` is added.

## Models

See `models/README.md` for the file names.

## Testing with dataset images

Images from `processed_bg/` are already preprocessed. Tick
**Image is already preprocessed** so they are not processed twice.

## Preprocessing

`preprocessing.py` is copied from the 02-preprocessing notebook (version 17):
same crop thresholds, Ben Graham sigma (size / 30), edge removal (3% erosion,
background set to black) and JPEG quality 95. If that notebook changes,
update this file to match.
