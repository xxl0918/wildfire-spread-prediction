"""Portable inference on preprocessed sample arrays; no Colab dependency."""

import argparse
from pathlib import Path

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from .model import ResNetDil
from .config import FEATURES, TOP
from .utils import binary_scores


def main():
    # --------------------------------------------------
    # 1. Parse command-line arguments
    # --------------------------------------------------
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/selection_top2_fire_seed42.pt",
    )

    parser.add_argument(
        "--sample",
        default="demo/sample.npz",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.08762313425440924,
    )

    parser.add_argument(
        "--output",
        default="results",
    )

    args = parser.parse_args()

    # Validate the classification threshold.
    if not 0 <= args.threshold <= 1:
        parser.error("Threshold must be in [0, 1].")

    # Verify that the checkpoint and sample files exist.
    for file_path in (args.checkpoint, args.sample):
        if not Path(file_path).is_file():
            parser.error(
                f"Missing {file_path}; "
                "follow README setup/export instructions."
            )

    # --------------------------------------------------
    # 2. Load the preprocessed sample
    # --------------------------------------------------
    with np.load(args.sample, allow_pickle=False) as sample:
        X = sample["X"].astype(np.float32)
        y = sample["y"].reshape(64, 64)
        mask = sample["mask"].reshape(64, 64).astype(bool)

    if X.shape != (12, 64, 64):
        raise ValueError(
            "Expected preprocessed 12-channel sample "
            "with shape (12, 64, 64)."
        )

    # Extract the current fire mask.
    previous_fire = X[FEATURES.index("PrevFireMask")]

    # Select the three features used by the final model:
    # Elevation, NDVI, and current fire mask.
    feature_indices = [
        FEATURES.index(feature)
        for feature in TOP
    ]

    model_input = X[feature_indices]

    # --------------------------------------------------
    # 3. Initialize and load the pretrained model
    # --------------------------------------------------
    model = ResNetDil(3)

    model.load_state_dict(
        torch.load(
            args.checkpoint,
            map_location="cpu",
            weights_only=True,
        )
    )

    model.eval()

    # --------------------------------------------------
    # 4. Generate next-day fire predictions
    # --------------------------------------------------
    with torch.inference_mode():
        input_tensor = torch.from_numpy(model_input[None])

        logits = model(input_tensor)

        score = torch.sigmoid(logits)[0, 0].numpy()

    # Convert prediction scores into a binary fire mask.
    prediction = score >= args.threshold

    # Evaluate only valid pixels that were not burning
    # on the previous day.
    valid = mask & (previous_fire == 0)

    truth = y == 1

    # --------------------------------------------------
    # 5. Construct the new-fire error map
    # --------------------------------------------------
    # Error categories:
    # 0 = True Negative
    # 1 = True Positive
    # 2 = False Positive
    # 3 = False Negative
    # 4 = Excluded Pixel

    error = np.full((64, 64), 4)

    error[valid] = 0
    error[valid & prediction & truth] = 1
    error[valid & prediction & ~truth] = 2
    error[valid & ~prediction & truth] = 3

    # --------------------------------------------------
    # 6. Save numerical prediction results
    # --------------------------------------------------
    output_dir = Path(args.output)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        output_dir / "prediction.npz",
        score=score,
        prediction=prediction,
        new_fire_error=error,
    )

    # --------------------------------------------------
    # 7. Visualize prediction results
    # --------------------------------------------------
    fig, axes = plt.subplots(
        1,
        4,
        figsize=(12, 3),
        layout="constrained",
    )

    # Color map for fire masks.
    fire_cmap = ListedColormap([
        "#202a33",  # No fire
        "#ed963f",  # Fire
        "#aaaaaa",  # Unknown
    ])

    # Prepare previous fire and ground truth maps.
    previous_map = np.where(
        previous_fire < 0,
        2,
        previous_fire,
    )

    ground_truth_map = np.where(mask, y, 2)

    fire_maps = [
        previous_map,
        ground_truth_map,
    ]

    titles = [
        "Previous fire",
        "Ground truth",
    ]

    # Plot previous fire and ground truth.
    for ax, fire_map, title in zip(
        axes[:2],
        fire_maps,
        titles,
    ):
        ax.imshow(
            fire_map,
            cmap=fire_cmap,
            vmin=0,
            vmax=2,
            interpolation="nearest",
        )

        ax.set_title(title)

    # Plot the predicted fire score map.
    score_image = axes[2].imshow(
        score,
        cmap="inferno",
        vmin=0,
        vmax=1,
    )

    axes[2].set_title("Predicted score")

    fig.colorbar(
        score_image,
        ax=axes[2],
        fraction=0.05,
    )

    # Color map for new-fire prediction errors.
    error_cmap = ListedColormap([
        "#202a33",  # True Negative
        "#2ca02c",  # True Positive
        "#377eb8",  # False Positive
        "#e41a1c",  # False Negative
        "#aaaaaa",  # Excluded
    ])

    # Plot the new-fire error map.
    axes[3].imshow(
        error,
        cmap=error_cmap,
        vmin=0,
        vmax=4,
        interpolation="nearest",
    )

    axes[3].set_title("New-fire error")

    # Remove axis ticks and labels.
    for ax in axes:
        ax.axis("off")

    # Save the visualization.
    fig.savefig(
        output_dir / "prediction.png",
        dpi=180,
    )

    plt.close(fig)

    # --------------------------------------------------
    # 8. Report evaluation metrics
    # --------------------------------------------------
    metrics = binary_scores(
        score[valid],
        truth[valid],
        args.threshold,
    )

    print("New-fire metrics:", metrics)
    print("Saved", output_dir)


if __name__ == "__main__":
    main()