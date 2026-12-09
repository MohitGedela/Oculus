<div align="center">

<img src="webapp/static/logo-512.png" alt="Oculus logo" width="150" />

# Oculus

### Two-stage diabetic retinopathy screening from retinal fundus photos

**Stage 1** flags referable DR. **Stage 2** grades its severity. A clinician always makes the call.

<br/>

![Status](https://img.shields.io/badge/status-research%20prototype-1b3a8a?style=for-the-badge)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--18-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-demo%20app-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Kaggle](https://img.shields.io/badge/trained%20on-Kaggle%20T4-20beff?style=for-the-badge&logo=kaggle&logoColor=white)

[**Results**](#-results) &nbsp;·&nbsp; [**How it works**](#-how-it-works) &nbsp;·&nbsp; [**Run the demo**](#-run-the-demo) &nbsp;·&nbsp; [**Data**](#-data) &nbsp;·&nbsp; [**Team**](#-team)

<sub>Team Vector · RBC Borealis "Let's SOLVE It" · Fall 2026 · Mentors: Soheil and Vamsi</sub>

</div>

<br/>

## ✨ At a glance

<table>
<tr>
<td align="center" valign="top" width="25%"><h2>0.920</h2><b>Stage 1 AUROC</b><br/><sub>balanced test set</sub></td>
<td align="center" valign="top" width="25%"><h2>86.3%</h2><b>Stage 1 sensitivity</b><br/><sub>threshold set on validation</sub></td>
<td align="center" valign="top" width="25%"><h2>81.5%</h2><b>Stage 1 specificity</b><br/><sub>at that same threshold</sub></td>
<td align="center" valign="top" width="25%"><h2>0.653</h2><b>Stage 2 grading QWK</b><br/><sub>1,584 DR test images</sub></td>
</tr>
</table>

> **Why this exists.** Diabetic retinopathy (DR) is a leading cause of preventable blindness and often has no early symptoms. In Ontario, only **57.3%** of newly diagnosed diabetics were screened within two years, and rural areas have far fewer ophthalmologists. Oculus is a first-pass screen that flags eyes for specialist review. It supports clinicians and does not replace them.

**Sensitivity comes first.** A missed DR case is the costliest error, while a false alarm is only an extra referral. So every model's decision threshold is chosen on validation data to reach 90% sensitivity, and we report the specificity we pay for it.

<br/>

## 🧭 Table of Contents

- [How it works](#-how-it-works)
- [Results](#-results)
- [Run the demo](#-run-the-demo)
- [Data](#-data)
- [Evaluation protocol](#-evaluation-protocol)
- [Experiments](#-experiments)
- [Repository layout](#-repository-layout)
- [Team](#-team)
- [Roadmap](#-roadmap)
- [Medical disclaimer](#-medical-disclaimer)
- [References](#-references)

<br/>

## 🔬 How it works

```mermaid
flowchart LR
    A([Upload<br/>fundus photo]) --> B[Quality check<br/>size, light, blur]
    B --> C[Preprocess<br/>crop, pad, 512 px,<br/>Ben Graham]
    C --> D{{Stage 1<br/>ResNet-18<br/>DR vs no DR}}
    D -- below threshold --> E([No DR detected])
    D -- above threshold --> F{{Stage 2<br/>ResNet-18<br/>grade 1 to 4}}
    F --> G([Referable DR<br/>with grade])

    style D fill:#0b1f5c,color:#fff,stroke:#0b1f5c
    style F fill:#0b1f5c,color:#fff,stroke:#0b1f5c
    style E fill:#e8f6ee,stroke:#2e9e5b
    style G fill:#fdeceb,stroke:#d9534f
```

| Step | What happens |
|---|---|
| **Quality check** | Warns about small, very dark, overexposed or blurry images, or images with little retina in them. It only warns. The image is still analysed. |
| **Preprocessing** | Crop the black border, pad to a square, resize to 512x512, apply Ben Graham lighting correction (`4 x image - 4 x Gaussian blur + 128`), and remove the bright edge ring. |
| **Stage 1** | A ResNet-18 with one output. If its DR probability is at or above the validation-chosen threshold (**0.306**), the eye is flagged as referable. |
| **Stage 2** | Only for flagged eyes. A ResNet-18 with four outputs gives probabilities for grades 1 (mild), 2 (moderate), 3 (severe) and 4 (proliferative). |

<br/>

## 📈 Results

All numbers are on the **test set, used once**, with the threshold frozen from validation. Stage 1 uses the balanced split (6,491 test images). Stage 2 uses the 1,584 DR images in that test set.

### Stage 1: DR vs no DR

<p align="center">
  <img src="assets/stage1-auroc.png" alt="Stage 1 test AUROC by model" width="780" />
</p>

| Model | Preprocessing | Test AUROC | Sensitivity | Specificity | Notes |
|---|---|---:|---:|---:|---|
| **Final ResNet-18** | Ben Graham, 512 px | **0.920** | 0.863 | **0.815** | Augmentation, flip TTA, AdamW 1e-4, threshold 0.306 |
| RETFound | Ben Graham | 0.884 | | | Stopped at epoch 6 (about 2 h per epoch) |
| ResNet-50 | Ben Graham | 0.883 | 0.866 | 0.647 | Val AUROC 0.904, best epoch 2 |
| ResNet-18 | Ben Graham | 0.882 | 0.872 | 0.666 | First ResNet-18 run |
| Baseline CNN | Ben Graham | 0.879 | 0.881 | 0.605 | From scratch, plain BCE, best epoch 27 |
| ResNet-50 | Normalized | 0.873 | 0.866 | 0.605 | Val AUROC 0.897, best epoch 3 |
| ResNet-18 | Normalized (224 px) | 0.833 | 0.881 | 0.487 | Val AUROC 0.855, best epoch 4, overfits fast |
| Baseline CNN | Normalized | 0.809 | 0.887 | 0.425 | Plain BCE, best epoch 37 |

<sub>Sensitivity lands a little below 0.90 on test because the threshold is fixed on validation and does not transfer perfectly. Rows come from different notebooks with slightly different recipes (epoch caps, patience, learning rates), so read small gaps with care. Blank cells were not recorded in the repo.</sub>

**What the table says**

- **Lighting correction is the biggest single lever.** Ben Graham added about **+0.070 AUROC** to the baseline CNN (0.809 to 0.879) and +0.010 to ResNet-50.
- **Bigger or pretrained backbones barely help on their own.** Once preprocessing is fixed, ResNet-18, ResNet-50 and RETFound all land between 0.882 and 0.884.
- **The jump to 0.920 came with a new training recipe on the same architecture**: 512 px input, augmentation (flips, rotation, zoom, brightness), a plateau scheduler, and flip test-time augmentation. We did not ablate which part mattered most.
- **Specificity is the cost of safety.** Early baselines caught 88% of DR but only 39% of healthy eyes. The final model keeps 86% sensitivity at 81.5% specificity.

<br/>

#### Where the final Stage 1 model misses

<p align="center">
  <img src="assets/stage1-sensitivity-by-grade.png" alt="Stage 1 sensitivity by DR grade" width="720" />
</p>

|  | Predicted DR | Predicted no DR |
|---|---:|---:|
| **Actually DR** | 1,367 (TP) | 217 (FN) |
| **Actually healthy** | 907 (FP) | 4,000 (TN) |

Precision is 0.601. Nearly all of the missed cases are **grade 1 (mild)** images, where the signs are tiny. Grades 3 and 4 are caught almost every time.

<br/>

### Stage 2: grading DR severity (1 to 4)

Grading is harder than detection. The training set is heavily skewed: grade 2 has **14x** more images than grade 3, and mild and moderate eyes differ only by tiny lesions. Accuracy hides the rare grades, so we use **quadratic weighted kappa (QWK)**, macro-F1 and per-grade recall.

| Grade | Name | Training images |
|---:|---|---:|
| 1 | Mild | 2,982 |
| 2 | Moderate | 9,922 |
| 3 | Severe | 713 |
| 4 | Proliferative | 1,544 |

<p align="center">
  <img src="assets/stage2-recall.png" alt="Stage 2 recall per grade for three loss variants" width="780" />
</p>

| Run | Owner | Accuracy | Macro-F1 | QWK | Macro AUROC |
|---|---|---:|---:|---:|---:|
| **Plain CE (control)** | Lohit | **0.734** | **0.633** | **0.653** | **0.859** |
| Weighted sampler | Manasvi | 0.696 | 0.579 | 0.601 | 0.829 |
| Weighted CE (5-class) | Nithya | 0.547 | 0.520 | 0.526 | n/a |

**Takeaway:** the simple control beat both imbalance fixes. Weighting and oversampling rare grades did not pay off here. The 5-class weighted CE run also called 24% of DR images "No DR", while the control never does.

**Final Stage 2 model (control):** ResNet-18 with 4 outputs, ImageNet weights, cross-entropy with label smoothing 0.05, AdamW at 3e-4 with StepLR (x0.3 every 3 epochs), imbalanced data with plain shuffling and flips, 512 px Ben Graham input, best validation macro-F1 at epoch 7. Per-grade recall: **G1 0.54, G2 0.84, G3 0.36, G4 0.69**. Most errors are neighbours: grade 3 is most often called grade 2.

<br/>

## 🚀 Run the demo

A web app that runs the whole pipeline on an uploaded photo, with an animated aurora background and confidence meters.

```bash
cd webapp
pip install -r requirements.txt
python server.py
```

Then open **http://127.0.0.1:7860**.

- **Local only.** We tried to deploy it, but the five model files are about 45 MB each (roughly 175 MB together), which was too much storage for free hosting. So there is no live link, and everything runs on your machine. Images are not sent anywhere.
- Tick **"Image has already been processed"** to skip preprocessing for images that already went through our pipeline.
- Trained weights live in [`webapp/models/`](webapp/models) (Stage 1 plus the Stage 2 models). If a file is missing the app says "No model found" for that stage.
- The Stage 2 panel loads the three Stage 2 ResNet-18 models (control, sampler, weighted CE) as an ensemble with a small head when all of their files are present. The Stage 2 numbers reported above are for the single control model.

<br/>

## 🗂️ Data

Images come from **APTOS 2019** and **EyePACS**. One shared notebook preprocessed them into two variants:

| Variant | Folder | Description |
|---|---|---|
| Normalized | `processed` | Crop the black border, pad to square, resize to 512x512, JPEG quality 95. |
| Ben Graham | `processed_bg` | The same, plus Ben Graham lighting correction and removal of the bright edge ring. |

A `manifest_v2.csv` lists each image's source, patient `group_id`, severity `grade`, binary `label` and split. Both eyes of a patient stay in the same split, and **no `group_id` appears in two splits**.

<details>
<summary><b>Balanced dataset</b> (used for the transfer-learning runs and Stage 1)</summary>

<br/>

Train was balanced by removing healthy images. Val and test keep the natural class mix on purpose.

| Split | Images | Healthy | Referable | % referable |
|---|---:|---:|---:|---:|
| Train | 30,287 | 15,126 | 15,161 | 50.1 |
| Val | 6,483 | 4,892 | 1,591 | 24.5 |
| Test | 6,491 | 4,907 | 1,584 | 24.4 |

</details>

<details>
<summary><b>Imbalanced dataset</b></summary>

<br/>

The original distribution, kept for the class-imbalance experiments (used by Stage 2). Train has 62,195 images (24.4% referable), val 13,326 and test 13,318. Its val and test sets are about twice the size of the balanced ones, so comparing across the two datasets changes more than one thing at once.

</details>

<details>
<summary><b>Label definition caveat</b></summary>

<br/>

`label` is 0 or 1, but it does not simply mean grade 2 to 4. The balanced test set's 1,584 referable images include 348 grade 1 images. That is why we report sensitivity by `grade`.

</details>

<br/>

## 📏 Evaluation protocol

Every run follows the same rules so results can be compared.

1. **Splits** come from the manifest. Validation drives early stopping and the threshold. Test is used **once**, at the end.
2. **Early stopping** keeps the best checkpoint by validation AUROC and stops after 5 epochs without improvement. The epoch cap is only a safety limit.
3. **Threshold:** score all validation images, scan cutoffs from 0.000 to 1.000 in steps of 0.001, take the highest cutoff whose validation sensitivity is at least 0.90, and freeze it in a JSON file.
4. **Test, run once:** apply the frozen threshold and report sensitivity, specificity, precision, F1, AUROC, PR-AUC and the confusion matrix.
5. **Confidence intervals:** 1,000 bootstrap resamples that resample whole patient groups, 95% percentile intervals.
6. **Breakdowns** by source (EyePACS vs APTOS) and sensitivity by severity grade.
7. **Graphs:** training curves, validation and test ROC, precision-recall, confusion matrix, performance by source and grade, confidence intervals, and a false-negative gallery.
8. **Settings:** fixed image size, ImageNet mean and std normalization, seed 42.

<br/>

## 🧪 Experiments

All training runs in Kaggle notebooks on a T4 GPU.

<details>
<summary><b>Baseline CNN: one loss function per team member</b></summary>

<br/>

A small CNN trained from scratch: four blocks of Conv 3x3, BatchNorm, ReLU, MaxPool (32, 64, 128, 256 channels), global average pooling, dropout 0.3 and a linear layer with one logit. Adam, learning rate 1e-3, weight decay 1e-4, batch size 32.

Loss variants: plain BCE (control), weighted BCE, focal loss (gamma 2), label smoothing (targets 0.05 and 0.95) and AUC loss.

| Loss | Preprocessing | Test AUROC | Sensitivity | Specificity |
|---|---|---:|---:|---:|
| Plain BCE | Ben Graham | 0.879 | 0.881 | 0.605 |
| AUC loss | Ben Graham | 0.878 | 0.877 | 0.598 |
| Focal loss | Ben Graham | 0.786 | 0.884 | 0.393 |
| Plain BCE | Normalized | 0.809 | 0.887 | 0.425 |

Weighted BCE and label smoothing results are not in the repo yet.

</details>

<details>
<summary><b>Transfer learning recipe</b> (ResNet-18, ResNet-50, RETFound)</summary>

<br/>

The team agreed on plain BCE for transfer learning and three pretrained models, each tried on both preprocessing variants. The fine-tuning recipe is copied from RETFound so models are comparable:

- **Epoch 1:** only the new output layer trains. Everything else is frozen.
- **Epoch 2 onward:** all layers train with layer-wise learning rates. The top group uses 6e-4 and each group closer to the input uses 0.65x the rate of the one above it. For ResNet-18 the six groups are `conv1 + bn1`, `layer1` to `layer4`, and `fc`.
- AdamW with weight decay 0.05, cosine schedule, no augmentation, batch size 32, early stopping on validation AUROC with patience 5 and a 30 epoch cap.

ImageNet vs retina-specific pretraining (RETFound) is the question this answers. RETFound is the heaviest model by far, which is why it only reached epoch 6.

</details>

<details>
<summary><b>Problems we hit</b></summary>

<br/>

- **Low specificity.** An early baseline reached 88% sensitivity but only 39% specificity.
- **Uneven lighting.** Ben Graham correction gave the single largest gain.
- **GPU limits.** RETFound took about 2 hours per epoch and was stopped at epoch 6.
- **Deployment storage.** The demo app's model files were too large to host, so it stays local-only.
- **Fast overfitting.** ResNet-18 on normalized images peaked at epoch 4 and then got worse.

</details>

<br/>

## 🧱 Repository layout

```text
Oculus/
├── webapp/                      Local demo app (FastAPI + WebGL UI)
│   ├── server.py                API and static hosting
│   ├── models.py                Loads Stage 1, Stage 2 and the ensemble
│   ├── preprocessing.py         Same preprocessing as training
│   ├── quality.py               Image quality warnings
│   ├── static/                  UI, aurora shader, logos
│   └── models/                  Trained weights
├── baseline-cnn-training/       From-scratch CNN, one folder per loss
├── transfer-learning/           ResNet-18, ResNet-50 and RETFound notebooks
├── stage1-screening/            DR vs no DR (final model weights ship in webapp/models)
├── stage2-grading/              Severity grading notebooks and final comparison
├── notebooks/                   Data collection and early training
├── src/quality_check.py         Image quality check
├── tests/                       Tests for the quality check
├── assets/                      Charts used in this README
├── model.py                     The baseline CNN
└── DATASET.md, Dataset_Research.md, Preprocessing.md, Tools_and_Technologies.md
```

<br/>

## 👥 Team

| Person | Baseline CNN loss | Transfer learning | Stage 2 grading | Also |
|---|---|---|---|---|
| **Manasvi** | Plain BCE (control) | ResNet-50, both preprocessings | Weighted sampler | Shared evaluation protocol |
| **Nithya** | Weighted BCE | ResNet-18, Ben Graham | Weighted CE (5-class) | |
| **Kabir** | Focal loss | RETFound | | Web app backend |
| **Lohit** | AUC loss | | Plain CE control, final comparison | Preprocessing notebook |
| **Mohit** | Label smoothing | ResNet-18, normalized | | Web app UI |

Mentors: **Soheil** and **Vamsi**.

<br/>

## 🗺️ Roadmap

- [x] Collect and inspect the datasets
- [x] Preprocess the images (normalized and Ben Graham)
- [x] Build balanced and imbalanced splits with no patient overlap
- [x] Baseline CNN with each loss function
- [x] Transfer learning with ResNet-18, ResNet-50 and RETFound
- [x] **Stage 1** final model: ResNet-18, 0.920 AUROC
- [x] **Stage 2** grading: three imbalance strategies compared
- [x] Local demo web app
- [ ] Record the remaining baseline rows (weighted BCE, label smoothing)
- [ ] Sanity checks: overfit a few images, shuffled-label control, majority-class dummy, green-channel logistic regression
- [ ] Benchmark the Stage 2 ensemble used by the demo app
- [ ] Write up findings, limitations and future work

<br/>

## ⚕️ Medical disclaimer

Oculus is a research prototype, **not a medical diagnostic tool**. It is not intended to replace professional screening, clinical judgment, or evaluation by a qualified healthcare professional. Model predictions must not be used as a substitute for medical advice.

<br/>

## 📚 References

1. Gulshan, V. et al. (2016). *Development and Validation of a Deep Learning Algorithm for Detection of Diabetic Retinopathy in Retinal Fundus Photographs.* [JAMA](https://doi.org/10.1001/jama.2016.17216)
2. Zhou, Y. et al. (2023). *A foundation model for generalizable disease detection from retinal images* (RETFound). [Nature](https://doi.org/10.1038/s41586-023-06555-x)
3. He, K. et al. (2016). *Deep Residual Learning for Image Recognition.* [CVPR](https://doi.org/10.1109/CVPR.2016.90)
4. Loshchilov, I. and Hutter, F. (2019). *Decoupled Weight Decay Regularization* (AdamW). [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)
5. Kaggle Diabetic Retinopathy Detection (EyePACS). [Competition page](https://www.kaggle.com/c/diabetic-retinopathy-detection)
6. APTOS 2019 Blindness Detection. [Kaggle competition](https://www.kaggle.com/competitions/aptos2019-blindness-detection)
7. EyePACS. [Official website](https://www.eyepacs.org/)

<br/>

<div align="center">

<img src="webapp/static/logo-192.png" alt="Oculus" width="48" />

<sub>**Oculus** · Team Vector · Computer Vision Research Project</sub>

</div>
