
"""Validate MERFISH brain-region predictions using held-out cells."""

import os

import numpy as np
import pandas as pd


DATA_DIR = "data/abc_atlas/metadata"
OUTPUT_DIR = "eda_results"

MERFISH_FILE = os.path.join(
    DATA_DIR,
    "MERFISH-C57BL6J-638850-CCF",
    "20231215",
    "views",
    "cell_metadata_with_parcellation_annotation.csv"
)

CHUNK_SIZE = 100000
TRAIN_FRACTION = 0.8
RANDOM_SEED = 42


def add_counts(existing, new):
    """Add new counts to an existing count table."""

    if existing is None:
        return new.fillna(0)

    return existing.add(new, fill_value=0).fillna(0)


def calculate_metrics(predicted, actual):
    """Calculate mean absolute error and correlation."""

    mae = np.mean(np.abs(predicted - actual))

    if np.std(predicted) == 0 or np.std(actual) == 0:
        correlation = np.nan
    else:
        correlation = np.corrcoef(
            predicted, actual
        )[0, 1]

    return mae, correlation


def load_training_and_testing_counts():
    """Split MERFISH cells and count classes across regions."""

    print("Reading MERFISH data in chunks...")

    train_counts = None
    test_counts = None

    random_generator = np.random.default_rng(RANDOM_SEED)

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            MERFISH_FILE,
            usecols=["class", "parcellation_structure"],
            chunksize=CHUNK_SIZE
        ),
        start=1
    ):

        # Remove cells without a class or assigned brain region.
        chunk = chunk.dropna(
            subset=["class", "parcellation_structure"]
        )

        chunk = chunk[
            ~chunk["parcellation_structure"]
            .astype(str)
            .str.contains("unassigned", case=False, na=False)
        ]

        # Randomly assign cells to training and testing sets.
        random_values = random_generator.random(len(chunk))

        training = chunk[
            random_values < TRAIN_FRACTION
        ]

        testing = chunk[
            random_values >= TRAIN_FRACTION
        ]

        # Count cells for each class and brain region.
        if not training.empty:
            training_counts = pd.crosstab(
                training["class"],
                training["parcellation_structure"]
            )

            train_counts = add_counts(
                train_counts, training_counts
            )

        if not testing.empty:
            testing_counts = pd.crosstab(
                testing["class"],
                testing["parcellation_structure"]
            )

            test_counts = add_counts(
                test_counts, testing_counts
            )

        if chunk_number % 5 == 0:
            print("Processed chunks:", chunk_number)

    print("\nMERFISH split complete.")

    print(
        "Training cells:",
        int(train_counts.to_numpy().sum())
    )

    print(
        "Testing cells:",
        int(test_counts.to_numpy().sum())
    )

    return train_counts, test_counts


def validate_predictions(train_counts, test_counts):
    """Predict held-out regional counts and evaluate accuracy."""

    print("\nCalculating training probabilities...")

    # Find cell classes and regions present in both sets.
    common_classes = train_counts.index.intersection(
        test_counts.index
    )

    common_regions = train_counts.columns.intersection(
        test_counts.columns
    )

    print("Shared cell classes:", len(common_classes))
    print("Shared brain regions:", len(common_regions))

    # Keep only shared classes and regions.
    train = train_counts.loc[
        common_classes, common_regions
    ]

    test = test_counts.loc[
        common_classes, common_regions
    ]

    # Calculate P(region | cell class) from training data.
    probabilities = train.div(
        train.sum(axis=1), axis=0
    )

    # Get held-out cell counts for each class.
    test_class_counts = test.sum(axis=1)

    # Predict held-out regional counts.
    predicted_counts = probabilities.mul(
        test_class_counts, axis=0
    )

    # Actual held-out regional counts.
    actual_region_counts = test.sum(axis=0)

    # Aggregate predictions across cell classes.
    predicted_region_counts = predicted_counts.sum(
        axis=0
    )

    # Baseline: use overall training region distribution,
    # without accounting for cell class.
    training_region_distribution = (
        train.sum(axis=0) / train.to_numpy().sum()
    )

    total_test_cells = test.to_numpy().sum()

    baseline_predictions = (
        training_region_distribution * total_test_cells
    )

    # Calculate evaluation metrics.
    model_mae, model_correlation = calculate_metrics(
        predicted_region_counts.to_numpy(),
        actual_region_counts.to_numpy()
    )

    baseline_mae, baseline_correlation = calculate_metrics(
        baseline_predictions.to_numpy(),
        actual_region_counts.to_numpy()
    )

    # Save regional prediction results.
    results = pd.DataFrame({
        "actual_cell_count": actual_region_counts,
        "predicted_cell_count": predicted_region_counts,
        "baseline_cell_count": baseline_predictions
    })

    results.index.name = "brain_region"

    results.to_csv(
        os.path.join(
            OUTPUT_DIR, "validation_region_predictions.csv"
        )
    )

    # Save class-specific predictions.
    predicted_counts.to_csv(
        os.path.join(
            OUTPUT_DIR, "validation_class_region_predictions.csv"
        )
    )

    # Save evaluation metrics.
    metrics = pd.DataFrame({
        "model": ["Cell-class model", "Baseline"],
        "MAE": [model_mae, baseline_mae],
        "Correlation": [
            model_correlation, baseline_correlation
        ]
    })

    metrics.to_csv(
        os.path.join(
            OUTPUT_DIR, "validation_metrics.csv"
        ),
        index=False
    )

    print("\nValidation results")
    print("------------------")
    print(metrics.to_string(index=False))

    print("\nTotal held-out cells evaluated:",
          int(total_test_cells))

    print("\nTop actual brain regions:")
    print(
        actual_region_counts.sort_values(
            ascending=False
        ).head(10)
    )

    return metrics


def main():
    """Run the MERFISH holdout validation."""

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    train_counts, test_counts = (
        load_training_and_testing_counts()
    )

    validate_predictions(train_counts, test_counts)

    print("\nValidation outputs saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

