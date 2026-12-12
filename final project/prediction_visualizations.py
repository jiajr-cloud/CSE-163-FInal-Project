
"""Visualize predicted WMB-10Xv3 brain-region distributions."""

import os

import matplotlib.pyplot as plt
import pandas as pd


OUTPUT_DIR = "eda_results"

PREDICTION_FILE = os.path.join(
    OUTPUT_DIR, "predicted_wmb_region_counts.csv"
)


def load_predictions():
    """Load predicted cell counts across brain regions."""

    predictions = pd.read_csv(
        PREDICTION_FILE,
        index_col=0
    )

    return predictions


def plot_top_regions(predictions):
    """Plot the 15 brain regions with the highest predicted counts."""

    region_counts = predictions.sum(axis=0)

    top_regions = region_counts.sort_values(
        ascending=False
    ).head(15)

    plt.figure(figsize=(11, 6))

    top_regions.sort_values().plot(
        kind="barh"
    )

    plt.title("Top 15 Predicted Brain Regions")
    plt.xlabel("Predicted Cell Count")
    plt.ylabel("Brain Region")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR, "predicted_top_brain_regions.png"
        ),
        dpi=300
    )

    plt.close()


def plot_prediction_heatmap(predictions):
    """Plot predicted cell counts for cell classes and brain regions."""

    # Select the 20 most abundant brain regions.
    top_regions = (
        predictions.sum(axis=0)
        .sort_values(ascending=False)
        .head(20)
        .index
    )

    # Select the 15 most abundant cell classes.
    top_classes = (
        predictions.sum(axis=1)
        .sort_values(ascending=False)
        .head(15)
        .index
    )

    heatmap_data = predictions.loc[
        top_classes, top_regions
    ]

    plt.figure(figsize=(15, 8))

    plt.imshow(
        heatmap_data,
        aspect="auto",
        cmap="viridis"
    )

    plt.colorbar(label="Predicted Cell Count")

    plt.xticks(
        range(len(top_regions)),
        top_regions,
        rotation=90
    )

    plt.yticks(
        range(len(top_classes)),
        top_classes
    )

    plt.title(
        "Predicted Cell-Class Distribution Across Brain Regions"
    )
    plt.xlabel("Brain Region")
    plt.ylabel("Cell Class")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR, "predicted_cell_region_heatmap.png"
        ),
        dpi=300
    )

    plt.close()


def plot_stacked_bar(predictions):
    """Plot cell-class contributions to the top brain regions."""

    # Select the 15 regions with the highest predicted counts.
    top_regions = (
        predictions.sum(axis=0)
        .sort_values(ascending=False)
        .head(15)
        .index
    )

    plot_data = predictions[top_regions].T

    # Keep the 10 most abundant cell classes.
    top_classes = (
        plot_data.sum(axis=0)
        .sort_values(ascending=False)
        .head(10)
        .index
    )

    plot_data = plot_data[top_classes]

    plt.figure(figsize=(13, 7))

    plot_data.plot(
        kind="bar",
        stacked=True,
        figsize=(13, 7),
        colormap="tab20"
    )

    plt.title(
        "Cell-Class Contributions to Predicted Brain Regions"
    )
    plt.xlabel("Brain Region")
    plt.ylabel("Predicted Cell Count")
    plt.xticks(rotation=45, ha="right")
    plt.legend(
        title="Cell Class",
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR, "predicted_region_cell_classes.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def main():
    """Generate prediction visualizations."""

    predictions = load_predictions()

    plot_top_regions(predictions)
    plot_prediction_heatmap(predictions)
    plot_stacked_bar(predictions)

    print("Prediction visualizations saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
