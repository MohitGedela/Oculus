"""Loading and running the two Oculus models.

Put the model files in webapp/models/:
  stage1_binary.pt        Stage 1: DR vs no DR (1 output)
  stage1_threshold.json   optional, {"threshold": 0.3064} chosen on validation
  stage2_grading.pt       Stage 2: grade 1-4 (4 outputs), single model

Stage 2 can instead use the three-model ensemble. If ALL of these exist,
the ensemble is used instead of stage2_grading.pt:
  stage2_control.pt        Lohit's control ResNet-18 (4 outputs)
  stage2_sampler.pt        Manasvi's original sampler ResNet-18 (4 outputs)
  stage2_wce.pt         Nithya's weighted CE ResNet-18 (5 outputs)
  stage2_ensemble_head.pt  best_ensemble_head.pt (1536 -> 128 -> 4 head)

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
ENSEMBLE_BACKBONES = [MODEL_DIR / "stage2_control.pt",
                      MODEL_DIR / "stage2_sampler.pt",
                      MODEL_DIR / "stage2_wce.pt"]
ENSEMBLE_HEAD_FILE = MODEL_DIR / "stage2_ensemble_head.pt"
DEFAULT_THRESHOLD = 0.3064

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
    threshold, source = DEFAULT_THRESHOLD, f"default {DEFAULT_THRESHOLD:.4f} (no stage1_threshold.json)"
    if STAGE1_THRESHOLD_FILE.exists():
        threshold = float(json.loads(STAGE1_THRESHOLD_FILE.read_text())["threshold"])
        source = "from stage1_threshold.json"
    return model, info, threshold, source


def _torch_load(path):
    """torch.load, but also accept a checkpoint that was re-zipped on a Mac
    (extra __MACOSX entries break torch's reader, so drop them first)."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        import io, zipfile
        buffer = io.BytesIO()
        with zipfile.ZipFile(path) as src, zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as dst:
            for info in src.infolist():
                if info.filename.startswith("__MACOSX") or info.is_dir():
                    continue
                dst.writestr(info.filename, src.read(info.filename))
        buffer.seek(0)
        return torch.load(buffer, map_location="cpu", weights_only=True)


class EnsembleGrader(nn.Module):
    """Three frozen ResNet-18 backbones -> 3 x 512 features -> normalise -> small head.
    Matches the Stage 2 three-model ensemble notebook."""

    def __init__(self, backbones, head, feature_mean, feature_std):
        super().__init__()
        self.backbones = nn.ModuleList(backbones)
        self.head = head
        self.register_buffer("feature_mean", feature_mean)
        self.register_buffer("feature_std", feature_std)

    def forward(self, x):
        features = torch.cat([b(x) for b in self.backbones], dim=1)
        features = (features - self.feature_mean) / self.feature_std
        return self.head(features)


def _load_ensemble():
    backbones = []
    expected = {"stage2_control.pt": 4, "stage2_sampler.pt": 4, "stage2_wce.pt": 5}
    for path in ENSEMBLE_BACKBONES:
        state_dict = _get_state_dict(_torch_load(path))
        n_out = state_dict["fc.weight"].shape[0]
        if n_out != expected[path.name]:
            raise ValueError(f"{path.name} has {n_out} outputs, expected {expected[path.name]} "
                             "(wrong model file?)")
        net = models.resnet18(weights=None)
        net.fc = nn.Linear(net.fc.in_features, state_dict["fc.weight"].shape[0])
        net.load_state_dict(state_dict)
        net.fc = nn.Identity()          # keep the 512-d embedding only
        backbones.append(net)
    saved = _torch_load(ENSEMBLE_HEAD_FILE)
    head = nn.Sequential(
        nn.LayerNorm(1536),
        nn.Linear(1536, 128),
        nn.ReLU(),
        nn.Dropout(0.25),
        nn.Linear(128, 4),
    )
    head_state = {k.replace("net.", "", 1): v for k, v in saved["head_state_dict"].items()}
    head.load_state_dict(head_state)
    model = EnsembleGrader(backbones, head, saved["feature_mean"].float(), saved["feature_std"].float())
    return model.to(DEVICE).eval()


def stage2_ready():
    return STAGE2_FILE.exists() or all(p.exists() for p in ENSEMBLE_BACKBONES + [ENSEMBLE_HEAD_FILE])


_STAGE2_CACHE = {}


def load_stage2():
    """Cached: only reloads when the files in models/ change."""
    files = ENSEMBLE_BACKBONES + [ENSEMBLE_HEAD_FILE, STAGE2_FILE]
    key = tuple((p.name, p.stat().st_mtime) for p in files if p.exists())
    if key not in _STAGE2_CACHE:
        _STAGE2_CACHE.clear()
        _STAGE2_CACHE[key] = _load_stage2_uncached()
    return _STAGE2_CACHE[key]


def _load_stage2_uncached():
    ensemble_files = ENSEMBLE_BACKBONES + [ENSEMBLE_HEAD_FILE]
    if all(p.exists() for p in ensemble_files):
        try:
            return _load_ensemble(), "3-model ensemble (control + sampler + weighted CE)"
        except Exception as error:
            return None, f"Could not load the Stage 2 ensemble: {error}"
    present = [p.name for p in ensemble_files if p.exists()]
    if present and not STAGE2_FILE.exists():
        missing = [p.name for p in ensemble_files if not p.exists()]
        return None, "Ensemble incomplete, missing: " + ", ".join(missing)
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
