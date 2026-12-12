
"""Visualize and analyze MERFISH validation results."""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OUTPUT_DIR = "eda_results"

VALIDATION_FILE = os.path.join(
    OUTPUT_DIR, "validation_region_predictions.csv"
)


def load_validation_results():
    """Load actual and predicted regional cell counts."""

    results = pd.read_csv(
        VALIDATION_FILE,
        index_col=0
    )

    return results


def calculate_errors(results):
    """Calculate prediction errors for each brain region."""

    results["model_absolute_error"] = (
        results["predicted_cell_count"]
        - results["actual_cell_count"]
    ).abs()

    results["baseline_absolute_error"] = (
        results["baseline_cell_count"]
        - results["actual_cell_count"]
    ).abs()

    # Calculate percentage errors.
    results["model_percentage_error"] = (
        results["model_absolute_error"]
        / results["actual_cell_count"]
    ) * 100

    results["baseline_percentage_error"] = (
        results["baseline_absolute_error"]
        / results["actual_cell_count"]
    ) * 100

    results.to_csv(
        os.path.join(
            OUTPUT_DIR, "validation_error_analysis.csv"
        )
    )

    # Calculate weighted absolute percentage error.
    total_actual = results["actual_cell_count"].sum()

    model_wape = (
        results["model_absolute_error"].sum()
        / total_actual
    ) * 100

    baseline_wape = (
        results["baseline_absolute_error"].sum()
        / total_actual
    ) * 100

    print("\nWeighted percentage error")
    print("--------------------------")
    print("Cell-class model:", round(model_wape, 2), "%")
    print("Baseline:", round(baseline_wape, 2), "%")

    return results


def plot_actual_vs_predicted(results):
    """Compare actual counts with model and baseline predictions."""

    actual = results["actual_cell_count"]

    fig, axes = plt.subplots(
        1, 2, figsize=(13, 5)
    )

    # Cell-class model.
    axes[0].scatter(
        actual,
        results["predicted_cell_count"],
        alpha=0.6
    )

    # Baseline.
    axes[1].scatter(
        actual,
        results["baseline_cell_count"],
        alpha=0.6
    )

    maximum = max(
        actual.max(),
        results["predicted_cell_count"].max(),
        results["baseline_cell_count"].max()
    )

    for ax in axes:
        ax.plot(
            [0, maximum],
            [0, maximum],
            linestyle="--"
        )

        ax.set_xlabel("Actual Cell Count")
        ax.set_ylabel("Predicted Cell Count")

    axes[0].set_title("Cell-Class Model")
    axes[1].set_title("Baseline")

    fig.suptitle(
        "Actual vs. Predicted Brain-Region Cell Counts"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR, "validation_actual_vs_predicted.png"
        ),
        dpi=300
    )

    plt.close()


def plot_absolute_errors(results):
    """Compare absolute errors in the 15 least accurate regions."""

    top_errors = results.sort_values(
        "model_absolute_error",
        ascending=False
    ).head(15)

    plot_data = top_errors[
        [
            "model_absolute_error",
            "baseline_absolute_error"
        ]
    ].copy()

    plot_data.columns = [
        "Cell-class model",
        "Baseline"
    ]

    plot_data = plot_data.sort_values(
        "Cell-class model"
    )

    plot_data.plot(
        kind="barh",
        figsize=(11, 7)
    )

    plt.title(
        "Prediction Errors in the 15 Regions with Largest Model Errors"
    )
    plt.xlabel("Absolute Error (Cells)")
    plt.ylabel("Brain Region")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR, "validation_largest_errors.png"
        ),
        dpi=300
    )

    plt.close()


def plot_percentage_errors(results):
    """Compare percentage errors in the 15 largest brain regions."""

    top_regions = results.nlargest(
        15, "actual_cell_count"
    )

    plot_data = top_regions[
        [
            "model_percentage_error",
            "baseline_percentage_error"
        ]
    ].copy()

    plot_data.columns = [
        "Cell-class model",
        "Baseline"
    ]

    plot_data = plot_data.sort_values(
        "Cell-class model"
    )

    plot_data.plot(
        kind="barh",
        figsize=(11, 7)
    )

    plt.title(
        "Percentage Error in the 15 Largest Brain Regions"
    )
    plt.xlabel("Absolute Percentage Error (%)")
    plt.ylabel("Brain Region")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR, "validation_percentage_errors.png"
        ),
        dpi=300
    )

    plt.close()


def main():
    """Generate validation visualizations and error analysis."""

    results = load_validation_results()

    results = calculate_errors(results)

    plot_actual_vs_predicted(results)
    plot_absolute_errors(results)
    plot_percentage_errors(results)

    print("\nValidation visualizations saved in:", OUTPUT_DIR)

    print("\nRegions with largest model errors:")
    print(
        results.nlargest(
            10, "model_absolute_error"
        )[
            [
                "actual_cell_count",
                "predicted_cell_count",
                "model_absolute_error",
                "model_percentage_error"
            ]
        ].to_string()
    )


if __name__ == "__main__":
    main()
