# Oculus local research demo

The FastAPI app accepts a retinal fundus photo, displays image-quality warnings and the preprocessed image, and runs the two-stage model. Stage 1 scores **any DR** (grade 0 versus grades 1–4). Stage 2 assigns one of grades 1–4 only when the Stage 1 score meets the threshold. With both stages available, the pipeline has five possible outcomes, including No DR. Oculus is a research prototype without clinical validation.

## Run from the repository root

```bash
python -m pip install -r webapp/requirements.txt
python -m webapp.server
```

Open <http://127.0.0.1:7860>. The app binds to localhost. Uploaded images are processed by the local server. The UI uses an animated WebGL aurora and may request fonts from Google Fonts.

The backend uses FastAPI, Uvicorn and python-multipart for HTTP and form uploads, Pillow, OpenCV and NumPy for images, and PyTorch and torchvision for inference. CUDA is used when available, otherwise the app uses CPU. The earlier Gradio entry point is also available with `cd webapp` and `python app.py`.

The published checkpoints are included in [the models directory](models/). See the [model guide](models/README.md) for filenames and fallback behavior. The default Stage 1 threshold is **0.3064**. With all four Stage 2 ensemble files present, the web app uses the three ResNet-18 backbones and the learned head. The best standalone test result in the research write-up belongs to the **control ResNet-18**. The app uses a single forward pass for Stage 1, while the reported Stage 1 experiment used flip test-time augmentation.

## API

| Route | Behavior |
|---|---|
| `GET /` | Demo interface. |
| `GET /assets/…` | Static UI assets. |
| `GET /api/status` | Stage 1 and Stage 2 load status, Stage 1 threshold and its source, and Stage 2 readiness. |
| `POST /api/analyse` | Multipart upload with required `image` and optional `already_processed` (defaults to `false`). Returns warnings, a heuristic quality score, a preprocessed preview, and model outputs when available. Returns HTTP 400 for unreadable images and HTTP 503 if Stage 1 is unavailable. |
| `GET /docs`, `GET /redoc`, `GET /openapi.json` | FastAPI API documentation and OpenAPI schema. |

The **heuristic image quality score** starts at 0.92 and deducts 0.18 per warning, with a floor of 0.25. The display cutoff has no effect on inference. The score has no clinical or probabilistic calibration.

For images from `processed_bg/`, select **Image has already been processed** to skip further preprocessing apart from resizing. Otherwise the app uses a color and brightness heuristic to detect already-processed inputs. See [Preprocessing.md](../Preprocessing.md) for the full workflow.

## Tests

From the repository root:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```
