# Oculus: Diabetic Retinopathy Detection and Severity Grading

**Team Vector | RBC Borealis – Let's SOLVE It | December 10, 2026**

### Project Overview

Diabetic retinopathy (DR) is a complication of diabetes that can cause vision loss if left undetected. Because early stages may not present noticeable symptoms, regular retinal screening is important. Our project, **Oculus**, investigates how deep learning can assist retinal screening through a two-stage pipeline that detects DR and estimates its severity from fundus photographs.

### Methodology

We used retinal images from the EyePACS and APTOS 2019 datasets, applying image normalization and Ben Graham illumination correction. Patient-group-aware splits were used to reduce data leakage, with image identifiers used as proxies where patient identifiers were unavailable.

**Stage 1 – DR Detection:** We developed a binary classifier to distinguish images without DR (grade 0) from DR-positive images (grades 1–4). We compared baseline CNNs trained with different loss functions and transfer-learning models, including ResNet-18, ResNet-50, and RETFound.

**Stage 2 – Severity Grading:** We trained ResNet-18 models to classify DR-positive images into mild, moderate, severe, and proliferative categories. To address class imbalance, we compared standard cross-entropy, weighted sampling, weighted cross-entropy, and an embedding-based ensemble.

### Results

Our final Stage 1 ResNet-18 achieved **0.920 AUROC, 86.3% sensitivity, and 81.5% specificity** on a held-out test set of 6,491 images using a validation-selected decision threshold.

For Stage 2, the strongest standalone model achieved **73.42% accuracy, 0.6331 macro-F1, and 0.6531 quadratic weighted kappa (QWK)** across 1,584 DR-positive test images. The ensemble achieved a slightly lower QWK of 0.6410, suggesting that increased model complexity did not improve performance in this experiment.

These results reflect individual stage performance rather than an end-to-end evaluation of the two-stage pipeline.

### Challenges and Future Work

Key challenges included class imbalance, inconsistent image quality, computational limitations, and difficulty detecting subtle disease features. Mild DR was particularly challenging in Stage 1, while severe DR recall remained limited in Stage 2.

We also developed a **local web application** that accepts retinal images, checks image quality, and displays model predictions as a proof of concept. Oculus is a research prototype, not a clinically validated diagnostic system. Future work includes external validation, improving minority-grade detection, and evaluating the complete two-stage pipeline.

**GitHub:** [Oculus](https://github.com/MohitGedela/Oculus)
