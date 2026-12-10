# Oculus dataset

## Sources and access

The final dataset uses EyePACS and APTOS 2019 images selected by filename from the Kaggle [EyePACS, APTOS, Messidor Diabetic Retinopathy collection](https://www.kaggle.com/datasets/ascanipek/eyepacs-aptos-messidor-diabetic-retinopathy). The collection includes other material. The [data collection notebook](notebooks/01-data-collection.ipynb) keeps filenames it recognizes as APTOS or EyePACS and skips the remaining files. See [Dataset_Research.md](Dataset_Research.md) for other sources the team considered.

To reproduce the data preparation, attach the Kaggle collection to the data collection notebook under the dataset's access terms. Check that `ROOT` points to the Kaggle input and that `BASE` resolves to its `dr_unified_v2/dr_unified_v2` directory. Run the notebook to generate `DR_all.csv`. Attach that output as input to the [preprocessing notebook](https://github.com/MohitGedela/Oculus/blob/73a949293055c9a027dc515e515805f6565fa3cf/02-preprocessing.ipynb), with the paths in the manifest available to that notebook. Preprocessing produces `processed/`, `processed_bg/` and `manifest_v2.csv`. The Stage 2 control notebook reads the manifest and Ben Graham images from the Kaggle preprocessing output archive. Keep the medical images and generated copies outside version control.

## Labels

| Grade | Severity | Stage 1 target | Final Stage 2 output |
|---|---|---|---|
| 0 | No DR | Negative | Outside the four-grade task |
| 1 | Mild | Positive | Grade 1 |
| 2 | Moderate | Positive | Grade 2 |
| 3 | Severe | Positive | Grade 3 |
| 4 | Proliferative | Positive | Grade 4 |

Stage 1 uses `label = int(grade >= 1)`. The clinically referable threshold commonly starts at grade 2. The five-class weighted CE experiment retained grade 0 as an output and was compared on DR-positive test images.

## Splits and preprocessing

The data collection notebook assigns source-specific group IDs. EyePACS left and right images with the same patient filename stem share an ID. APTOS grouping uses the recognized image identifier as a proxy. Groups are stratified by source and whether any image in the group shows DR, then assigned to train, validation or test at approximately 70/15/15 with seed 42. The balanced variant downsamples grade-0 training images and trims validation and test by group while aiming to preserve their class mix. The initial assignments preserve the original class distribution. Set `UNDERSAMPLE_TRAIN` and `MATCH_RATIO` to `False` to retain that variant.

The manifest tracks source, group ID, grade, binary label, split and preprocessing status. Images are cropped, padded, resized to 512 × 512 and encoded as quality-95 JPEGs. The Ben Graham variant adds illumination correction and edge masking. See [Preprocessing.md](Preprocessing.md).

Group separation applies to the identifiers the notebook constructs. It cannot rule out unidentified patients, augmented copies with unrelated filenames or cross-source duplicates. Camera and site differences, class imbalance, and limited severe cases constrain generalization. The reported held-out tests use the project data and do not establish clinical validation.
