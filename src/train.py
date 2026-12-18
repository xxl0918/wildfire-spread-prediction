"""Train and validate the Dilated ResNet or Matched ResNet model."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .config import (
    TOP,
    MAX_EPOCHS,
    LEARNING_RATE,
    MIN_LEARNING_RATE,
    WEIGHT_DECAY,
    PATIENCE,
)

from .data import loader
from .model import ResNetDil, ResNetMatched
from .utils import (
    set_seed,
    model_loss,
    collect_predictions,
    score_ap,
    optimal_f1_threshold,
)


def train(
    root,
    out,
    retained,
    seed=42,
    epochs=MAX_EPOCHS,
    matched=False,
):

    # --------------------------------------------------
    # 1. Initialize the environment and model
    # --------------------------------------------------

    set_seed(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Select the model architecture.
    model_class = ResNetMatched if matched else ResNetDil

    model = model_class(len(retained)).to(device)

    # --------------------------------------------------
    # 2. Create training and validation data loaders
    # --------------------------------------------------

    train_loader = loader(
        root,
        "train",
        retained,
        True,
    )

    val_loader = loader(
        root,
        "val",
        retained,
    )

    # --------------------------------------------------
    # 3. Configure optimizer and learning rate scheduler
    # --------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        epochs,
        eta_min=MIN_LEARNING_RATE,
    )

    # --------------------------------------------------
    # 4. Initialize checkpoint and training history
    # --------------------------------------------------

    out = Path(out)

    out.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_ap = -1
    wait = 0
    history = []

    # --------------------------------------------------
    # 5. Training loop
    # --------------------------------------------------

    for epoch in range(1, epochs + 1):

        model.train()
        losses = []

        for X, y, mask, _ in train_loader:

            # Move input tensors to the selected device.
            X = X.to(device)
            y = y.to(device)
            mask = mask.to(device).bool()

            # Skip batches without valid target pixels.
            if not mask.any():
                continue

            # Reset gradients.
            optimizer.zero_grad()

            # Forward propagation.
            logits = model(X)

            # Calculate masked weighted BCE and Dice Loss.
            loss = model_loss(logits, y, mask)

            # Backpropagation.
            loss.backward()

            # Clip gradients to improve training stability.
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            # Update model parameters.
            optimizer.step()

            losses.append(loss.item())

        # Update the learning rate after each epoch.
        scheduler.step()

        # --------------------------------------------------
        # 6. Validation
        # --------------------------------------------------

        predictions, targets, new_fire_mask = collect_predictions(
            model,
            val_loader,
        )

        scores = score_ap(
            predictions,
            targets,
            new_fire_mask,
        )

        # Record training loss and validation metrics.
        epoch_result = {
            "epoch": epoch,
            "loss": float(np.mean(losses)),
            **scores,
        }

        history.append(epoch_result)

        print(epoch_result)

        # --------------------------------------------------
        # 7. Checkpoint selection and early stopping
        # --------------------------------------------------

        # Save the model with the highest validation overall AP.
        if scores["AP"] > best_ap:

            best_ap = scores["AP"]
            wait = 0

            torch.save(
                model.state_dict(),
                out,
            )

        else:

            wait += 1

            # Stop training if validation AP stops improving.
            if wait >= PATIENCE:
                break

    # --------------------------------------------------
    # 8. Restore the best validation checkpoint
    # --------------------------------------------------

    model.load_state_dict(
        torch.load(
            out,
            map_location=device,
            weights_only=True,
        )
    )

    # Collect validation predictions from the best model.
    predictions, targets, new_fire_mask = collect_predictions(
        model,
        val_loader,
    )

    # --------------------------------------------------
    # 9. Optimize the new-fire classification threshold
    # --------------------------------------------------

    # Select the threshold that maximizes validation new-fire F1.
    threshold, _ = optimal_f1_threshold(
        predictions[new_fire_mask],
        targets[new_fire_mask],
    )

    # --------------------------------------------------
    # 10. Save experiment configuration and training history
    # --------------------------------------------------

    experiment_config = {
        "features": retained,
        "seed": seed,
        "threshold": threshold,
        "architecture": "matched" if matched else "dilated",
        "history": history,
    }

    config_path = out.with_suffix(".json")

    config_path.write_text(
        json.dumps(
            experiment_config,
            indent=2,
        )
    )


def main():

    # Parse command-line arguments.
    parser = argparse.ArgumentParser(
        description="Train a wildfire prediction model."
    )

    parser.add_argument(
        "--data",
        default="data",
        help="Directory containing the processed dataset.",
    )

    parser.add_argument(
        "--out",
        required=True,
        help="Output path for the trained model checkpoint.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible training.",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=MAX_EPOCHS,
        help="Maximum number of training epochs.",
    )

    parser.add_argument(
        "--features",
        nargs="+",
        default=TOP,
        help="Input features retained for model training.",
    )

    parser.add_argument(
        "--matched",
        action="store_true",
        help="Train the matched standard ResNet instead.",
    )

    args = parser.parse_args()

    # Run the training pipeline.
    train(
        root=args.data,
        out=args.out,
        retained=args.features,
        seed=args.seed,
        epochs=args.epochs,
        matched=args.matched,
    )


if __name__ == "__main__":
    main()