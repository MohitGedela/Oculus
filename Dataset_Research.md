# Dataset research for Oculus

## Used in the final dataset

The data collection notebook selected recognizable **EyePACS** and **APTOS 2019** filenames from a combined Kaggle collection. See [DATASET.md](DATASET.md) for access, splits, labels and preprocessing. The original sources are the [EyePACS competition](https://www.kaggle.com/competitions/diabetic-retinopathy-detection) and [APTOS 2019 competition](https://www.kaggle.com/competitions/aptos2019-blindness-detection).

The combined collection also advertises [Messidor](https://www.adcis.net/en/third-party/messidor/) and a [Gaussian-filtered APTOS derivative](https://www.kaggle.com/datasets/sovitrath/diabetic-retinopathy-224x224-gaussian-filtered). The final manifest has no separate source category for either. The underlying files were not independently audited for variants or cross-source duplicates.

## Researched for potential external evaluation

These datasets were considered for future work. Descriptions come from the initial dataset survey. Confirm current access requirements and label definitions with the providers before use.

| Dataset | What it is | Size | Where to find it | Access |
|---|---|---|---|---|
| IDRiD | Indian clinic fundus photos with DR and macular edema grades, plus lesion masks | 516 graded + 81 with masks | [IEEE DataPort](https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid) | Free IEEE account |
| DDR | Chinese hospital images, grades 0-4 plus a class 5 for ungradable | 13,673 images | [GitHub](https://github.com/nkicsl/DDR-dataset), also community copies on [Hugging Face](https://huggingface.co/datasets/ctmedtech/DDR-dataset) | Open download; CC BY-NC-SA 4.0 |
| Messidor-2 | French images, 1,748 images from 874 exams; official set has no DR labels | 1,748 images | [ADCIS](https://www.adcis.net/en/third-party/messidor2/) | Request form, emailed link; research only |
| BRSET | Brazilian tabletop camera images with ICDR grades, image quality and patient info | 16,266 images, 8,524 patients | [PhysioNet](https://physionet.org/content/brazilian-ophthalmological/) | Credentialed (CITI course + data use agreement) |
| mBRSET | Brazilian handheld smartphone camera images, ICDR grades, referable flag | 5,164 images, 1,291 patients | [PhysioNet](https://physionet.org/content/mbrset/1.0/) | Credentialed, same as BRSET |
| DeepDRiD | Regular and ultra-widefield images with DR grade and quality labels | 2,000 regular + 256 widefield | [GitHub](https://github.com/deepdrdoc/DeepDRiD) | Open download; licence not confirmed |
| FGADR | Images with pixel-level lesion masks and expert grades | 2,842 images | [Paper](https://arxiv.org/abs/2008.09772) | Access not confirmed |
| DRTiD | Two-field images per eye | 3,100 images | [GitHub](https://github.com/FDU-VTS/DRTiD) | Email application + signed EULA |

For an external comparison, audit overlap with the training inputs and map grade definitions explicitly. Messidor-1, for example, uses a 0–3 scale. BRSET and mBRSET were considered for subgroup or camera comparisons, and DeepDRiD and DDR for image-quality research.
