# Next-day Wildfire Spread Prediction

## Project Overview

This project investigates pixel-wise prediction of next-day active wildfire locations using deep learning. Our goals are to improve predictions in newly affected regions and identify which environmental inputs contribute most to predictive performance.

Our primary model is a custom **three-channel Dilated ResNet** using elevation, NDVI (Normalized Difference Vegetation Index), and the current fire mask. It produces a 64 × 64 next-day fire score map. We compare conventional baselines, investigate the effect of dilation, and perform feature ablation to select a compact input representation.

This is a research prototype, not an operational wildfire forecasting or emergency decision system.

## Quick Start

Python 3.11 is recommended. The demo has been successfully run locally on macOS using the original pretrained model and a real held-out test sample. CPU inference is supported; CUDA is recommended for training.

From the repository root, create and activate an environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment using `.venv\Scripts\activate` instead. On Apple Silicon, use a native ARM64 Python environment.

### Pretrained models

The original trained weights are stored in `checkpoints/`. Download them from the following links if they are not already present in your local copy:

| Checkpoint | Purpose | Download |
|---|---|---|
| `selection_top2_fire_seed42.pt` | Default demo model | [Repository file](checkpoints/selection_top2_fire_seed42.pt) |
| `selection_top2_fire_seed43.pt` | Independent training run | [Repository file](checkpoints/selection_top2_fire_seed43.pt) |
| `selection_top2_fire_seed44.pt` | Independent training run | [Repository file](checkpoints/selection_top2_fire_seed44.pt) |

Public external checkpoint download: **[Download Pretrained Models (Google Drive)](https://drive.google.com/drive/folders/1tHtFZgFDUc8mXKj4M5kZ0tO4DxeMzTZ_?usp=drive_link)**.

If the checkpoints are missing locally, download them from the shared folder and place them in `checkpoints/`.

Preserve the original checkpoint filenames. Only seed 42 is needed for the demo; all three are used for the multi-seed evaluation and optional ensemble.

### Model serialization and loading

The trained models are saved as PyTorch `state_dict` checkpoints using `torch.save(model.state_dict(), path)`, following the recommended inference workflow in the [official PyTorch saving and loading documentation](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html).

The architecture is defined in `src/model.py`. The inference entry point reconstructs `ResNetDil(3)`, loads the learned parameters from the `.pt` checkpoint with CPU mapping and `weights_only=True`, and calls `model.eval()` before inference. No additional training is required.

### Run the demo

The demo uses `demo/sample.npz`, a preprocessed held-out test example (index 1062). No full dataset download, Google Colab connection, preprocessing, or training is needed when this sample and the seed-42 checkpoint are available.

```bash
python demo/demo.py
```

The default checkpoint is `checkpoints/selection_top2_fire_seed42.pt`, and the default validation-selected threshold is `0.08762313425440924`.

To specify paths explicitly:

```bash
python -m src.main \
    --checkpoint checkpoints/selection_top2_fire_seed42.pt \
    --sample demo/sample.npz \
    --threshold 0.08762313425440924 \
    --output results
```

### Expected output

The demo loads the trained model, selects the three required channels from the preprocessed input, performs inference, and saves:

- `results/prediction.png`: previous fire, next-day ground truth, predicted fire score, and new-fire error map.
- `results/prediction.npz`: numerical score map, binary prediction, and new-fire error map.
- Terminal output: new-fire precision, recall, F1, and IoU.

![Prediction on held-out test sample 1062](results/prediction.png)

The following metrics were obtained from the successful local demo run:

| Metric | Value |
|---|---:|
| New-fire Precision | 0.4277 |
| New-fire Recall | 0.5484 |
| New-fire F1 | 0.4806 |
| New-fire IoU | 0.3163 |

These are **single-sample metrics**, not aggregate test-set results. Small numerical differences may occur across hardware or software versions.

Error-map codes: 0 = true negative, 1 = true positive, 2 = false positive, 3 = false negative, and 4 = excluded pixel. The sigmoid scores are not necessarily calibrated probabilities.

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── evaluate.py
│   ├── main.py
│   ├── model.py
│   ├── preprocess.py
│   ├── train.py
│   └── utils.py
├── checkpoints/          # Pretrained weights and experiment configurations
├── data/                 # Preprocessing configuration; local dataset storage
├── demo/
│   ├── demo.py
│   ├── export_sample.py
│   └── sample.npz
├── notebooks/
│   ├── 00_data_processing.ipynb
│   ├── 01_simple_baselines.ipynb
│   ├── 02_dilated_resnet_final.ipynb
│   └── 04_error_aware_improvement.ipynb
└── results/              # Prediction outputs and experimental CSV files
```

## Dataset and Preprocessing

We use the **Next Day Wildfire Spread** dataset introduced by Huot et al. (2022). See the [original paper](https://arxiv.org/abs/2112.02447). The experiments use a Zarr distribution of the dataset (train, eval, and test archives).

Exact Zarr distribution: **[next-day-wildfire-spread]（https://huggingface.co/datasets/TheRootOf3/next-day-wildfire-spread/tree/main/data）**.

The dataset contains 18,545 samples: 14,979 training, 1,877 validation, and 1,689 test samples. Each sample contains a 64 × 64 spatial grid, 11 environmental/auxiliary feature maps, the current fire mask, and the next-day active-fire target.

The original channel order is:

```text
elevation, th, vs, tmmn, tmmx, sph, pr, pdsi, NDVI,
population, erc, PrevFireMask
```

Preprocessing includes feature-specific invalid-value handling, training-only 0.1st/99.9th percentile clipping, Z-score normalization using training statistics, and mean imputation for missing environmental values. The current fire mask preserves its original encoding (0, 1, and -1 for unknown). Unknown next-day labels are excluded through a validity mask.

The full processed dataset is not included in the public repository. To reproduce preprocessing, obtain and extract `train.zarr`, `eval.zarr`, and `test.zarr`, then run:

```bash
python -m src.preprocess --raw /path/to/extracted --data data
```

Alternatively, place the existing preprocessing configuration in `data/processing_config.json` and the nine processed arrays (`X`, `y`, and `mask` for train, val, and test) in `data/processed/`.

To regenerate the demo sample from the processed dataset:

```bash
python demo/export_sample.py --processed data/processed
```

## Model Architecture

The final model uses a 3 × 64 × 64 input containing elevation, NDVI, and the current fire mask. A 3 × 3 convolution projects the input into 48 hidden channels. Seven residual blocks with dilation rates `[1, 2, 4, 8, 4, 2, 1]` learn spatial representations without reducing the grid resolution. Each block uses two dilated convolutions, GroupNorm, SiLU, dropout, and an identity skip connection. A 1 × 1 output convolution produces a single logit map; sigmoid converts logits into fire scores during inference.

The three-channel model has 293,713 trainable parameters. Its theoretical convolutional receptive field is 91 × 91, compared with 31 × 31 for the matched standard ResNet with the same parameter count. Actual input coverage is limited by the 64 × 64 grid; the theoretical field does not imply uniformly effective use of all pixels.

## Training Configuration

| Hyperparameter | Value |
|---|---|
| Hidden channels | 48 |
| Residual blocks | 7 |
| Dilation rates | 1, 2, 4, 8, 4, 2, 1 |
| Dropout2d | 0.1 |
| Optimizer | AdamW |
| Initial learning rate | 0.001 |
| Minimum learning rate | 0.00001 |
| Learning rate schedule | Cosine annealing |
| Weight decay | 0.01 |
| Loss | Masked weighted BCE + Dice loss |
| Positive-class weight | 3 |
| Dice loss weight | 1.0 |
| Training batch size | 32 |
| Maximum epochs | 30 |
| Early-stopping patience | 8 |
| Gradient clipping norm | 1.0 |
| Augmentation | Random horizontal and vertical flips |
| Random seeds | 42, 43, 44 |

Checkpoints are selected by validation overall AP. The primary binary operating threshold maximizes new-fire F1 on validation data. The class-ratio statistic stored by preprocessing is distinct from the training positive-class weight of 3.

## Evaluation and Experimental Results

We evaluate overall fire prediction on pixels with known previous fire status and valid next-day labels. New-fire evaluation is restricted to eligible pixels that were not burning on the previous day. AP (Average Precision) summarizes precision-recall performance across score thresholds; it is not classification accuracy. Threshold-dependent metrics are computed using validation-selected thresholds rather than optimizing on the test set.

### Held-out test comparison

| Model | Input channels | Overall AP | New-fire AP | New-fire F1 |
|---|---:|---:|---:|---:|
| Persistence | 1 | 0.1072 | 0.0092 | 0.0000 |
| Distance-to-fire | 1 | 0.2059 | 0.1049 | 0.2126 |
| Simple CNN | 12 | 0.2552 | 0.1363 | 0.2187 |
| Matched ResNet | 3 | 0.2617 | 0.1517 | 0.2392 |
| Fire-only Dilated ResNet | 1 | 0.3334 | 0.2496 | 0.3155 |
| Full Dilated ResNet | 12 | 0.3392 | 0.2438 | 0.3050 |
| Remove Bottom 3 | 9 | 0.3480 | 0.2566 | 0.3143 |
| **Top-2 + Fire (primary model)** | **3** | **0.3448** | **0.2544** | **0.3213** |
| Three-seed Ensemble | 3 | 0.3586 | 0.2675 | 0.3267 |

The full, nine-channel, and three-channel configurations are means across seeds 42, 43, and 44. Simple CNN, matched ResNet, and fire-only results are individual runs. The ensemble is a separate experiment that averages the three models’ prediction scores before evaluation, not the mean of their metrics.

### Feature ablation and model selection

We remove individual input features, retrain the model, and rank their predictive contributions using changes in validation new-fire AP. Elevation and NDVI are the selected environmental features, combined with the current fire mask. Compared with the nine-channel configuration, the primary three-channel model retains approximately 99.1% of its test new-fire AP while requiring 75% fewer input channels than the full model. It also achieves the highest mean new-fire F1 among the three full/reduced feature configurations shown above. The nine-channel model has slightly higher new-fire AP, and the ensemble achieves the highest AP in the table at additional inference cost.

The primary model improves new-fire AP by approximately 86.6% relative to Simple CNN. The matched architecture comparison supports the benefit of expanded spatial context; these aggregate comparisons do not establish statistical significance or isolate every training difference.

### Saved experimental results

Key numerical results are available in `results/`:

- `final_test_comparison_with_cnn.csv`: main test comparison.
- `final_test_metrics_all_seeds.csv`: detailed test metrics across configurations, seeds and operating points (CNN results are saved separately in the original workflow).
- `final_test_mean_std.csv`: aggregate test statistics.
- `ablation_comparison.csv`: feature ablation results.
- `performance_by_fire_size.csv`: performance stratified by new-fire size.
- `error_contribution_by_size.csv`: false-positive and false-negative contributions.

These are saved results from the original experiments, not newly trained or recomputed results from the portable demo.

## Reproducibility

### Evaluate an existing checkpoint

With the complete processed test dataset available locally, run:

```bash
python -m src.evaluate \
    --data data \
    --checkpoint checkpoints/selection_top2_fire_seed42.pt \
    --features elevation NDVI PrevFireMask \
    --threshold 0.08762313425440924
```

For other seeds, use their corresponding validation-selected thresholds recorded in the original experiment configurations. Do not assume that seed 42’s threshold applies to the other seeds.

### Optional: reproduce training

Training is not required to run the demo. To train a new model with the processed training and validation arrays available:

```bash
python -m src.train \
    --data data \
    --out checkpoints/retrained_seed42.pt \
    --seed 42 \
    --features elevation NDVI PrevFireMask
```

Repeat with seeds 43 and 44 and distinct output paths if needed. The training script saves its own validation-selected threshold and history in an adjacent JSON file. Use that threshold for evaluation of the newly trained checkpoint. Use `--matched` to train the standard-dilation control, or specify other retained features in their original channel order.

Use separate output paths to avoid overwriting the original checkpoints. The portable scripts are refactored implementations of the primary workflow; exact numerical replication across environments is not guaranteed.

### Research notebooks

| Notebook | Purpose |
|---|---|
| `00_data_processing.ipynb` | Dataset preparation and normalization |
| `01_simple_baselines.ipynb` | Initial persistence, CNN, ResNet and dilated CNN experiments |
| `02_dilated_resnet_final.ipynb` | Full-feature baseline, leave-one-out ablation, feature selection, matched architecture comparison, multi-seed evaluation, ensemble and error analysis |
| `04_error_aware_improvement.ipynb` | Exploratory alternative loss functions and error-aware experiments |

The final Dilated ResNet notebook retains its original experimental outputs and figures and documents the complete research progression. The notebooks use the original Colab/Google Drive workflow and may require path adjustments and additional experiment checkpoints for execution. The three supplied final-model checkpoints are sufficient for the demo and primary-model evaluation, but not for recomputing every historical baseline and ablation result without additional weights or training. Later experiments using previously inspected test data should be treated as exploratory.

## Limitations and Future Work

The model captures general spatial fire patterns but can overpredict near existing fire boundaries and miss newly affected regions, particularly large expansions. In the original seed-42 error analysis, samples with more than 100 new-fire pixels represented approximately 8.5% of test samples but contributed approximately 55.5% of missed new-fire pixels. Single-day inputs, uncertain satellite observations, coarse spatial resolution, and limited representation of changing environmental conditions constrain performance.

Alternative loss functions yielded limited additional gains in the exploratory experiments. Future work should investigate multi-day fire history, improved environmental feature representation, and multi-scale spatial modeling. The results demonstrate improvement over the evaluated baselines, not readiness for operational use.

## Acknowledgments

Huot et al. (2022), *Next Day Wildfire Spread: A Machine Learning Dataset to Predict Wildfire Spreading from Remote-Sensing Data*. [Paper](https://arxiv.org/abs/2112.02447).

The project uses PyTorch, NumPy, scikit-learn, xarray, and Matplotlib. We acknowledge the original dataset authors and the providers of the Zarr distribution used in our experiments.
