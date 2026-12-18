"""Preprocess wildfire data and save normalized arrays."""

import argparse
import json
from pathlib import Path

import numpy as np
import xarray as xr

from .config import FEATURES


ENV_FEATURES = FEATURES[:-1]


# Define feature-specific data cleaning rules.
def clean_feature(data, feature):

    # Convert to float32.
    data = np.array(data, dtype=np.float32, copy=True)

    # Replace NaN and infinite observations with NaN.
    data[~np.isfinite(data)] = np.nan

    # Remove physically invalid temperature observations.
    if feature in ["tmmn", "tmmx"]:
        data[(data < 200) | (data > 350)] = np.nan

    # Remove invalid wind direction observations.
    elif feature == "th":
        data[(data < 0) | (data > 360)] = np.nan

    # Remove invalid negative observations.
    elif feature in ["vs", "population", "erc"]:
        data[data < 0] = np.nan

    # Remove invalid specific humidity observations.
    elif feature == "sph":
        data[(data < 0) | (data > 1)] = np.nan

    # Handle negative precipitation values.
    elif feature == "pr":

        # Treat strongly negative values as invalid.
        data[data < -0.2] = np.nan

        # Convert small negative values to zero.
        data = np.maximum(data, 0)

    return data


# Calculate preprocessing statistics using training data only.
def compute_normalization_stats(train_ds):

    normalization_stats = {}

    for feature in ENV_FEATURES:

        raw_data = train_ds[feature].values
        data = clean_feature(raw_data, feature)

        # Calculate the proportion of invalid observations.
        invalid_percentage = (
            np.mean(~np.isfinite(data)) * 100
        )

        # Keep valid values for statistical calculations.
        valid_data = data[np.isfinite(data)]

        if valid_data.size == 0:
            raise ValueError(f"No valid data for {feature}")

        # Calculate feature-specific clipping bounds.
        lower, upper = np.percentile(
            valid_data,
            [0.1, 99.9],
        )

        # Calculate the percentage of valid values being clipped.
        clipped_percentage = np.mean(
            (valid_data < lower) | (valid_data > upper)
        ) * 100

        # Clip extreme observations.
        clipped = np.clip(valid_data, lower, upper)

        # Calculate statistics after clipping.
        mean = clipped.mean(dtype=np.float64)
        std = clipped.std(dtype=np.float64)

        # Save preprocessing parameters.
        normalization_stats[feature] = {
            "lower": float(lower),
            "upper": float(upper),
            "mean": float(mean),
            "std": float(max(std, 1e-6)),
            "invalid_percentage": float(invalid_percentage),
            "clipped_percentage": float(clipped_percentage),
        }

        # Release temporary arrays to reduce memory usage.
        del raw_data, data, valid_data, clipped

    return normalization_stats


# Normalize environmental features using training statistics.
def normalize_feature(data, feature, normalization_stats):

    # Clean invalid observations.
    data = clean_feature(data, feature)

    # Retrieve feature-specific preprocessing statistics.
    stats = normalization_stats[feature]

    # Clip extreme values.
    data = np.clip(
        data,
        stats["lower"],
        stats["upper"],
    )

    # Apply Z-score normalization.
    data = (data - stats["mean"]) / stats["std"]

    # Replace missing values with the normalized training mean.
    data = np.nan_to_num(
        data,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    return data.astype(np.float32)


# Process a dataset split and save disk-backed NumPy arrays.
def process_dataset(
    ds,
    split,
    processed_dir,
    normalization_stats,
    chunk_size=128,
):

    n = ds.sizes["time"]

    # Allocate disk-backed input arrays.
    X = np.lib.format.open_memmap(
        processed_dir / f"X_{split}.npy",
        mode="w+",
        dtype=np.float32,
        shape=(n, 12, 64, 64),
    )

    # Allocate target arrays.
    y = np.lib.format.open_memmap(
        processed_dir / f"y_{split}.npy",
        mode="w+",
        dtype=np.float32,
        shape=(n, 1, 64, 64),
    )

    # Allocate valid-label masks.
    mask = np.lib.format.open_memmap(
        processed_dir / f"mask_{split}.npy",
        mode="w+",
        dtype=np.bool_,
        shape=(n, 1, 64, 64),
    )

    # Process the dataset in chunks to reduce memory usage.
    for start in range(0, n, chunk_size):

        end = min(start + chunk_size, n)
        chunk = ds.isel(time=slice(start, end))

        # Normalize the 11 environmental features.
        for i, feature in enumerate(ENV_FEATURES):

            data = chunk[feature].transpose(
                "time", "y", "x"
            ).values

            X[start:end, i] = normalize_feature(
                data,
                feature,
                normalization_stats,
            )

        # Load the current fire mask.
        current = chunk["PrevFireMask"].transpose(
            "time", "y", "x"
        ).values

        # Preserve the original fire encoding:
        # 0 = No fire, 1 = Fire, -1 = Unknown.
        current = np.where(
            (current == 0) | (current == 1),
            current,
            -1,
        )

        # Store the current fire mask as channel 11.
        X[start:end, 11] = current

        # Load the next-day fire labels.
        target = chunk["FireMask"].transpose(
            "time", "y", "x"
        ).values

        # Identify valid target pixels.
        valid = (target == 0) | (target == 1)

        # Store binary targets.
        # Unknown targets are replaced with zero
        # and excluded through the validity mask.
        y[start:end, 0] = np.where(valid, target, 0)

        # Store valid-pixel masks.
        mask[start:end, 0] = valid

    # Save all arrays to disk.
    X.flush()
    y.flush()
    mask.flush()

    print(f"{split} processing completed.")
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Mask shape:", mask.shape)


def main():

    # --------------------------------------------------
    # 1. Parse command-line arguments
    # --------------------------------------------------
    parser = argparse.ArgumentParser(
        description="Preprocess the wildfire dataset."
    )

    parser.add_argument(
        "--raw",
        required=True,
        help=(
            "Directory with extracted train.zarr, "
            "eval.zarr, and test.zarr."
        ),
    )

    parser.add_argument(
        "--data",
        default="data",
        help="Directory for processed data and configuration.",
    )

    args = parser.parse_args()

    # --------------------------------------------------
    # 2. Configure dataset paths
    # --------------------------------------------------
    raw_dir = Path(args.raw)
    data_dir = Path(args.data)

    processed_dir = data_dir / "processed"

    processed_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------
    # 3. Calculate training-set normalization statistics
    # --------------------------------------------------
    train_ds = xr.open_zarr(raw_dir / "train.zarr")

    normalization_stats = compute_normalization_stats(
        train_ds
    )

    # --------------------------------------------------
    # 4. Calculate the positive-class weight
    # --------------------------------------------------
    target = train_ds["FireMask"].values

    negative_count = np.sum(target == 0)
    positive_count = np.sum(target == 1)

    pos_weight = negative_count / positive_count

    # --------------------------------------------------
    # 5. Save the preprocessing configuration
    # --------------------------------------------------
    processing_config = {
        "features": FEATURES,
        "target": "FireMask",
        "normalization": normalization_stats,
        "pos_weight": float(pos_weight),
        "clipping_percentiles": [0.1, 99.9],

        "cleaning_rules": {
            "temperature_range": [200, 350],
            "wind_direction_range": [0, 360],
            "specific_humidity_range": [0, 1],
            "invalid_precipitation_threshold": -0.2,
            "negative_precipitation": "clip_to_zero",
            "negative_vs_population_erc": "invalid",
            "missing_value_imputation": "training_mean",
            "current_fire_unknown": -1,
            "unknown_target": "masked",
        },
    }

    config_path = data_dir / "processing_config.json"

    with open(config_path, "w") as file:
        json.dump(processing_config, file, indent=4)

    print("Preprocessing configuration saved.")

    # --------------------------------------------------
    # 6. Process training, validation, and test datasets
    # --------------------------------------------------
    dataset_splits = [
        ("train", "train"),
        ("eval", "val"),
        ("test", "test"),
    ]

    for source, split in dataset_splits:

        ds = xr.open_zarr(
            raw_dir / f"{source}.zarr"
        )

        process_dataset(
            ds=ds,
            split=split,
            processed_dir=processed_dir,
            normalization_stats=normalization_stats,
        )


if __name__ == "__main__":
    main()