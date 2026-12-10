# Oculus | RBC Borealis Let's SOLVE It

**Team Vector · Fall 2026 · December 10 submission**

### Motivation

Diabetic retinopathy (DR) can progress before symptoms appear. Regular retinal screening can help identify it earlier, but access to specialist care varies across communities. Oculus explores whether fundus photographs can support an initial DR flag and severity estimate in a research setting.

### Stage 1 | Detecting any DR

A ResNet-18 separates grade 0 from grades 1–4. Preprocessing crops the black border, pads the image to a square, resizes to 512 × 512, and applies Ben Graham illumination correction and edge masking. The final model achieved **0.920 AUROC, 0.863 sensitivity, and 0.815 specificity** on the held-out test split at a validation-selected threshold of approximately **0.306**. Mild DR was harder to detect than higher grades.

### Stage 2 | Grading DR-positive images

The four-grade task has a substantial class imbalance. The reported training counts include 9,922 grade 2 images and 713 grade 3 images. The standalone control ResNet-18, selected by validation macro-F1, achieved **0.7342 accuracy, 0.6331 macro-F1, 0.6531 quadratic weighted kappa, and 0.8589 macro AUROC** on the held-out DR-positive comparison. Severe grade 3 recall was about **0.355**, with severe cases often confused with moderate DR.

The embedding ensemble combined the control, weighted-sampler, and weighted-CE backbones. It achieved **0.7304 accuracy, 0.6024 macro-F1, 0.6410 quadratic weighted kappa, and 0.8488 AUROC**. It trailed the control on all four metrics. The test results show that combining these backbones did not improve grading. The experiments did not isolate the cause.

### Local application and lessons

The local FastAPI demo warns about input quality, shows the preprocessed photo, and grades images whose Stage 1 score reaches the DR threshold. The demo runs one Stage 1 forward pass. The reported Stage 1 evaluation used flip test-time augmentation. The demo uses the three-model ensemble when all its files are present. The reported stage-level results do not measure the full pipeline, where a missed Stage 1 case never reaches grading. Per-grade recall exposed errors that overall accuracy concealed.

### Limitations and future work

Oculus is a research prototype without external clinical validation. Splits separate identified patient groups, but cross-source duplicates and leakage through unmatched identifiers remain possible. Future work should audit duplicates, measure five-outcome pipeline performance, and test severe-grade recall, calibration, and subgroup performance on independent data.

[Oculus GitHub repository](https://github.com/MohitGedela/Oculus)
