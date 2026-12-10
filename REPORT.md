# Oculus: A Two-Stage Deep Learning Pipeline for Diabetic Retinopathy Detection and Severity Grading

**Team Vector | RBC Borealis – Let's SOLVE It | December 10, 2026**

### Project Overview

Diabetic retinopathy (DR) is a complication of diabetes that can progressively damage vision, often without noticeable symptoms in its early stages. Although regular retinal screening can help identify the condition, access to specialized care remains a challenge. Our project, **Oculus**, explores how deep learning can support retinal image screening through a two-stage pipeline that first detects the presence of DR and then estimates its severity.

### Methodology

We developed Oculus using retinal fundus images from the EyePACS and APTOS 2019 datasets. Images underwent preprocessing, including black-border cropping, resizing, and Ben Graham illumination correction. We maintained separate training, validation, and test splits using available patient-group identifiers to reduce data leakage.

**Stage 1: Binary Classification.** The first stage distinguishes healthy retinal images (grade 0) from images showing any level of DR (grades 1–4). We initially trained a baseline CNN using several loss functions, including binary cross-entropy, focal loss, weighted BCE, label smoothing, and pairwise AUC loss. We then explored transfer learning using ResNet-18, ResNet-50, and RETFound, comparing preprocessing techniques and training configurations.

**Stage 2: Severity Grading.** Images identified as DR-positive are passed to a second model that classifies disease severity into four categories: mild, moderate, severe, and proliferative DR. To investigate the effects of class imbalance, we compared a standard cross-entropy control model, weighted sampling, and weighted cross-entropy. We also evaluated an ensemble combining features from the three models.

### Key Results

Our final Stage 1 ResNet-18 achieved a **test AUROC of 0.920, sensitivity of 86.3%, and specificity of 81.5%**, using a threshold selected on validation data. The model performed better at detecting more advanced DR than mild cases, highlighting the difficulty of recognizing subtle early-stage abnormalities.

For Stage 2, the strongest standalone ResNet-18 achieved **73.42% accuracy, 0.6331 macro-F1, and 0.6531 quadratic weighted kappa (QWK)** on 1,584 DR-positive test images. Severe DR remained particularly challenging, with recall of approximately 35.5%. The three-model ensemble achieved a QWK of 0.6410, slightly below the standalone control, demonstrating that combining models does not necessarily improve performance.

### Challenges, Limitations, and Future Work

Our primary challenges included class imbalance, variation in image quality and illumination, computational constraints, and difficulty distinguishing neighbouring severity grades. Although the models demonstrated promising performance, our evaluation was conducted at the individual stage level rather than across the complete pipeline. Patient identification limitations also leave some possibility of undetected data leakage.

As a proof of concept, we developed a local web application that accepts retinal images, performs image-quality checks, and displays predictions from the two-stage system. Oculus remains a research prototype and has not undergone clinical validation.

Future work will focus on independent dataset validation, improving detection of mild and severe DR, assessing end-to-end performance, and investigating model calibration and generalizability.

**Project Repository:** https://github.com/MohitGedela/Oculus
