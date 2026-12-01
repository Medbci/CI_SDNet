# CI_SDNet

> **Review-stage code notice:** This repository provides the model definition, training script, and performance-evaluation script for CI_SDNet for the purposes of manuscript review.

## Overview

`modelV1.py` contains the CI_SDNet implementation. `train_new_causal_gate3.py` provides training and cross-validation, while `performance_test.py` provides independent performance evaluation.

The implementation is designed for binary classification from functional-connectivity (FC) matrices and uses 116 nodes by default.

## Repository Files

| File | Description |
| --- | --- |
| `modelV1.py` | Model architecture, FC preprocessing, spectral computations, and loss components |
| `train_new_causal_gate3.py` | Dataset loading, stratified 10-fold training, validation, and checkpoint saving |
| `performance_test.py` | Per-fold and aggregate performance evaluation |

## Requirements

The code requires Python, PyTorch, NumPy, and scikit-learn:

Install a PyTorch build compatible with your operating system and CUDA version. No dependency lock file is currently included.

## Data Preparation

The scripts expect:

- One `.npy` file per subject containing a `116 × 116` FC matrix.
- A CSV file mapping subject IDs to diagnosis labels.
- Matching subject filenames and CSV IDs. The loader also attempts to match IDs prefixed by `00`.

The current scripts read the diagnosis label from CSV column 5 (zero-based index 4), map `dx == 2` to label `0`, and preserve other values. The CSV files are currently read with GBK encoding. Update these settings if they differ for your dataset.

Before training, replace all placeholder paths such as `/path/...` in the scripts.

## Training

The training script uses stratified 10-fold cross-validation. Each training fold reserves 10% of the training-validation data for validation.

Default settings include:

- Batch size: `32`
- Epochs: `100`
- Optimizer: Adam
- Learning rate: `1e-4`
- Weight decay: `1e-4`
- Random seed: `42`
- Checkpoints selected by best validation accuracy
- Keep ratio: `0.1`

Run:

```bash
python train_new_causal_gate3.py
```

The current entry point calls:

```python
main(hr=0.4, fr=0.5)
```

## Performance Evaluation

After training and configuring the checkpoint paths, run:

```bash
python performance_test.py
```

The script reports:

- Accuracy
- Precision
- Recall
- F1 score
- AUC
- Balanced accuracy
- Macro precision, recall, and F1
- Confusion matrices

It writes per-fold and summary results to CSV files.

The current entry point uses:

```python
main(hr=0.4, fr=0.5)
```

Ensure that this configuration matches the trained model. In particular, verify `DATA_DIR`, `CSV_PATH`, `SAVE_DIR`, and `CKPT_TEMPLATE`.

