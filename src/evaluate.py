import argparse
import json

import torch

from .model import ResNetDil
from .data import loader
from .config import TOP
from .utils import collect_predictions, score_ap, binary_scores


def main():
    # Parse command-line arguments.
    parser = argparse.ArgumentParser(
        description="Evaluate a trained Dilated ResNet model."
    )

    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="data")
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--features", nargs="+", default=TOP)

    args = parser.parse_args()

    # Initialize the model and load pretrained weights.
    model = ResNetDil(len(args.features))

    model.load_state_dict(
        torch.load(
            args.checkpoint,
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    # Load the held-out test dataset.
    test_loader = loader(
        args.data,
        "test",
        args.features
    )

    # Collect prediction scores, targets, and new-fire mask.
    predictions, targets, new_fire_mask = collect_predictions(
        model,
        test_loader
    )

    # Calculate overall and new-fire evaluation metrics.
    results = {
        **score_ap(predictions, targets, new_fire_mask),

        "overall": binary_scores(
            predictions,
            targets,
            args.threshold
        ),

        "new_fire": binary_scores(
            predictions[new_fire_mask],
            targets[new_fire_mask],
            args.threshold
        )
    }

    # Display evaluation results in JSON format.
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()