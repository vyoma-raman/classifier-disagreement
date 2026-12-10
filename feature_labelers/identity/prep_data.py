#!/usr/bin/env python
"""Binarize Jigsaw identity labels and create balanced train/test splits."""

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_FILE = SCRIPT_DIR / "all_data.csv"
DEFAULT_TRAIN_FILE = SCRIPT_DIR / "binarized_train.csv"
DEFAULT_TEST_FILE = SCRIPT_DIR / "binarized_test.csv"

DEMOGRAPHIC_COLUMNS = [
    "male",
    "female",
    "transgender",
    "other_gender",
    "heterosexual",
    "homosexual_gay_or_lesbian",
    "bisexual",
    "other_sexual_orientation",
    "christian",
    "jewish",
    "muslim",
    "hindu",
    "buddhist",
    "atheist",
    "other_religion",
    "black",
    "white",
    "asian",
    "latino",
    "other_race_or_ethnicity",
    "physical_disability",
    "intellectual_or_learning_disability",
    "psychiatric_or_mental_illness",
    "other_disability",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", type=Path, default=DEFAULT_INPUT_FILE)
    parser.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN_FILE)
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST_FILE)
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def binarize_demographics(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    labels = df[DEMOGRAPHIC_COLUMNS].fillna(0).astype(float).gt(threshold).astype(np.int8)
    binarized = df.copy()
    binarized[DEMOGRAPHIC_COLUMNS] = labels
    return binarized


def multilabel_split(labels: pd.DataFrame, test_size: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    y = labels.to_numpy(dtype=np.int8)
    n_rows, n_labels = y.shape
    n_test = round(n_rows * test_size)
    fold_slots = {"train": n_rows - n_test, "test": n_test}
    fold_label_needs = {
        "train": y.sum(axis=0).astype(float) * (1 - test_size),
        "test": y.sum(axis=0).astype(float) * test_size,
    }

    remaining = set(range(n_rows))
    label_rows = [set(np.flatnonzero(y[:, label_idx])) for label_idx in range(n_labels)]
    assignments: dict[int, str] = {}

    while True:
        nonempty = [(len(rows & remaining), label_idx) for label_idx, rows in enumerate(label_rows) if rows & remaining]
        if not nonempty:
            break

        _, label_idx = min(nonempty)
        candidates = list(label_rows[label_idx] & remaining)
        rng.shuffle(candidates)

        for row_idx in candidates:
            if row_idx not in remaining:
                continue

            active_labels = np.flatnonzero(y[row_idx])
            available_folds = [fold for fold, slots in fold_slots.items() if slots > 0]
            fold = max(
                available_folds,
                key=lambda name: (
                    fold_label_needs[name][active_labels].sum(),
                    fold_slots[name],
                    rng.random(),
                ),
            )
            assignments[row_idx] = fold
            remaining.remove(row_idx)
            fold_slots[fold] -= 1
            fold_label_needs[fold][active_labels] -= 1

    leftovers = list(remaining)
    rng.shuffle(leftovers)
    for row_idx in leftovers:
        fold = max(fold_slots, key=lambda name: (fold_slots[name], rng.random()))
        assignments[row_idx] = fold
        fold_slots[fold] -= 1

    test_mask = np.array([assignments[row_idx] == "test" for row_idx in range(n_rows)])
    test_idx = np.flatnonzero(test_mask)
    train_idx = np.flatnonzero(~test_mask)
    return train_idx, test_idx


def label_summary(labels: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "feature": DEMOGRAPHIC_COLUMNS,
            "count": labels.sum().astype(int).to_numpy(),
            "pct": (labels.mean() * 100).round(3).to_numpy(),
        }
    )


def split_summary(train_labels: pd.DataFrame, test_labels: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "feature": DEMOGRAPHIC_COLUMNS,
            "train_count": train_labels.sum().astype(int).to_numpy(),
            "train_pct": (train_labels.mean() * 100).round(3).to_numpy(),
            "test_count": test_labels.sum().astype(int).to_numpy(),
            "test_pct": (test_labels.mean() * 100).round(3).to_numpy(),
        }
    )


def main() -> None:
    args = parse_args()
    if not 0 < args.test_size < 1:
        raise SystemExit("--test-size must be between 0 and 1")

    df = pd.read_csv(args.input_file)
    binarized = binarize_demographics(df, args.threshold)
    labels = binarized[DEMOGRAPHIC_COLUMNS]

    print(f"Binarized demographic labels with threshold > {args.threshold} (null=0)")
    print(label_summary(labels).to_string(index=False))

    train_idx, test_idx = multilabel_split(labels, args.test_size, args.seed)
    train = binarized.iloc[train_idx].copy()
    test = binarized.iloc[test_idx].copy()

    args.train_file.parent.mkdir(parents=True, exist_ok=True)
    args.test_file.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(args.train_file, index=False)
    test.to_csv(args.test_file, index=False)

    print(f"\nWrote {len(train)} train rows to {args.train_file}")
    print(f"Wrote {len(test)} test rows to {args.test_file}")
    print("\nBalanced split demographic counts:")
    print(split_summary(train[DEMOGRAPHIC_COLUMNS], test[DEMOGRAPHIC_COLUMNS]).to_string(index=False))


if __name__ == "__main__":
    main()
