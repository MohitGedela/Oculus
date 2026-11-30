# Model files

Put the trained models here. Missing files show "No model found" in the app.

| File | What it is |
|---|---|
| `stage1_binary.pt` | Stage 1, DR vs no DR. ResNet with 1 output. For example `run7_plateau.pt` from the ResNet-18 sweep, renamed. |
| `stage1_threshold.json` | Optional. The validation threshold, e.g. `{"threshold": 0.2713}`. Without it the app uses 0.5. |
| `stage2_grading.pt` | Stage 2, grades 1-4. ResNet with 4 outputs, e.g. `best_model.pt` from a stage 2 notebook, renamed. |

ResNet-18 and ResNet-50 are detected automatically. Plain state_dicts and
checkpoints with a `state_dict` key both work.

The `.pt` files are ignored by git (see `.gitignore`) because they are large.
