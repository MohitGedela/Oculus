# Model checkpoints

Place trusted checkpoints in this directory with the exact filenames below. The submission cleanup branch started before these artifacts were added. The original checkpoint files are available in the [published Oculus repository](https://github.com/MohitGedela/Oculus/tree/0fa82f1a954171e03db86f89c478a905961874bc/webapp/models). Copy them as-is for the ensemble demo.

| Filename | Role |
|---|---|
| `stage1_binary.pt` | Final Stage 1 ResNet-18 with one output for any DR (grades 1–4 versus grade 0). |
| `stage1_threshold.json` | Optional override, e.g. `{"threshold": 0.3064}`. The loader defaults to 0.3064 when the file is absent. |
| `stage2_control.pt` | Control ResNet-18, trained with four grade outputs. |
| `stage2_sampler.pt` | Weighted-sampler ResNet-18, trained with four grade outputs. |
| `stage2_wce.pt` | Weighted-cross-entropy ResNet-18, trained with five outputs. The ensemble uses its embedding before the classifier. |
| `stage2_ensemble_head.pt` | Feature normalization statistics and learned four-output head for the concatenated embeddings. |
| `stage2_grading.pt` | Optional standalone fallback. Copy the control checkpoint under this name to use it when the ensemble is incomplete. |

When all three backbone checkpoints and the ensemble head exist, the app loads the ensemble. It concatenates three 512-dimensional embeddings, applies the saved feature normalization, and predicts grades 1–4. A complete ensemble that fails to load is reported as unavailable. An incomplete ensemble falls back to the standalone checkpoint if present.

The standalone loader detects ResNet-18 and ResNet-50 and accepts a plain PyTorch state dictionary or a checkpoint with a `state_dict`, `model_state` or `model` dictionary. It requires one output for Stage 1 and four for standalone Stage 2. The control ResNet-18 had the strongest standalone test metrics and also outperformed the ensemble on the reported held-out comparison. See the [research results](../../README.md#-results).
