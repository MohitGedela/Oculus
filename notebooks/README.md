# Oculus data preparation and early baseline

1. [01-data-collection.ipynb](01-data-collection.ipynb) derives binary diabetic retinopathy labels from severity grades, builds group-aware train, validation, and test splits, and exports `DR_all.csv`. The preprocessing workflow uses that manifest to prepare images for the baseline experiments. See [DATASET.md](../DATASET.md) for the data sources and split definitions.
2. [02-training-plain-bce-2.ipynb](02-training-plain-bce-2.ipynb) loads a prepared manifest and images, checks the dataset and loaders, and trains an early binary CNN with plain binary cross-entropy. It records exploratory training and validation outputs.

The dedicated [plain BCE experiments](../baseline-cnn-training/plain-bce/) compare Ben Graham and normalized inputs under balanced and imbalanced training setups. The other [baseline experiments](../baseline-cnn-training/) investigate alternative loss functions on the same binary screening task.
