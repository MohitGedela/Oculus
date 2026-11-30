"""Loading and running the two Oculus models.

Put the model files in webapp/models/:
  stage1_binary.pt        Stage 1: DR vs no DR (1 output)
  stage1_threshold.json   optional, {"threshold": 0.2713} chosen on validation
  stage2_grading.pt       Stage 2: grade 1-4 (4 outputs)

Both plain state_dicts (torch.save(model.state_dict(), ...)) and checkpoints
with a "state_dict" key work. ResNet-18 and ResNet-50 are detected automatically.
If a file is missing, that stage reports "No model found".
"""

import json
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, transforms

MODEL_DIR = Path(__file__).parent / "models"
STAGE1_FILE = MODEL_DIR / "stage1_binary.pt"
STAGE1_THRESHOLD_FILE = MODEL_DIR / "stage1_threshold.json"
STAGE2_FILE = MODEL_DIR / "stage2_grading.pt"
DEFAULT_THRESHOLD = 0.2713

GRADE_NAMES = {1: "Grade 1 - Mild", 2: "Grade 2 - Moderate",
               3: "Grade 3 - Severe", 4: "Grade 4 - Proliferative"}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

to_tensor = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def _get_state_dict(checkpoint):
    """Accept a plain state_dict or a checkpoint dict, and strip DataParallel prefixes."""
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
    return {k.replace("module.", "", 1): v for k, v in checkpoint.items()}


def _build_resnet(state_dict):
    """Pick ResNet-18 or ResNet-50 from the weights and size the output layer."""
    is_resnet50 = any(k.endswith("conv3.weight") for k in state_dict)
    model = models.resnet50(weights=None) if is_resnet50 else models.resnet18(weights=None)
    n_outputs = state_dict["fc.weight"].shape[0]
    model.fc = nn.Linear(model.fc.in_features, n_outputs)
    model.load_state_dict(state_dict)
    return model.to(DEVICE).eval(), ("ResNet-50" if is_resnet50 else "ResNet-18")


def _load(path, expected_outputs):
    """Return (model, description) or (None, reason)."""
    if not path.exists():
        return None, "No model found"
    try:
        state_dict = _get_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model, arch = _build_resnet(state_dict)
    except Exception as error:
        return None, f"Could not load {path.name}: {error}"
    n_outputs = model.fc.out_features
    if n_outputs != expected_outputs:
        return None, f"{path.name} has {n_outputs} outputs, expected {expected_outputs}"
    return model, f"{arch} ({path.name})"


def load_stage1():
    model, info = _load(STAGE1_FILE, expected_outputs=1)
    threshold, source = DEFAULT_THRESHOLD, "default 0.5 (no stage1_threshold.json)"
    if STAGE1_THRESHOLD_FILE.exists():
        threshold = float(json.loads(STAGE1_THRESHOLD_FILE.read_text())["threshold"])
        source = "from stage1_threshold.json"
    return model, info, threshold, source


def load_stage2():
    return _load(STAGE2_FILE, expected_outputs=4)


@torch.inference_mode()
def predict_dr(model, pil_image):
    """Probability that the image shows DR (grade 1 or higher)."""
    x = to_tensor(pil_image).unsqueeze(0).to(DEVICE)
    return float(torch.sigmoid(model(x)).item())


@torch.inference_mode()
def predict_grade(model, pil_image):
    """Probability for each grade 1-4."""
    x = to_tensor(pil_image).unsqueeze(0).to(DEVICE)
    probs = torch.softmax(model(x), dim=1)[0].cpu().tolist()
    return {grade: p for grade, p in zip((1, 2, 3, 4), probs)}
