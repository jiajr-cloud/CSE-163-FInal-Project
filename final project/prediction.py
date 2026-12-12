
"""Predict WMB-10Xv3 brain-region distributions using MERFISH."""

import os
import pandas as pd


DATA_DIR = "data/abc_atlas/metadata"
OUTPUT_DIR = "eda_results"

WMB_FILE = os.path.join(DATA_DIR, "wmb_cell_metadata.csv")
MEMBERSHIP_FILE = os.path.join(
    DATA_DIR, "cell_to_cluster_membership.csv"
)
ANNOTATION_FILE = os.path.join(
    DATA_DIR, "cluster_to_cluster_annotation_membership.csv"
)

PROBABILITY_FILE = os.path.join(
    OUTPUT_DIR, "merfish_region_percentages.csv"
)


def get_wmb_class_counts():
    """Get cell-class counts for WMB-10Xv3 only."""

    print("Loading WMB metadata...")

    # Load only the columns needed from the metadata.
    metadata = pd.read_csv(
        WMB_FILE,
        usecols=["cell_label", "dataset_label"]
    )

    # Keep WMB-10Xv3 cells only.
    metadata = metadata[
        metadata["dataset_label"] == "WMB-10Xv3"
    ].copy()

    total_cells = len(metadata)
    print("WMB-10Xv3 cells:", total_cells)

    # Load cell-to-cluster assignments.
    print("Loading cell-to-cluster membership...")
    membership = pd.read_csv(MEMBERSHIP_FILE)

    # Attach cluster assignments to the WMB metadata.
    wmb = metadata.merge(
        membership,
        on="cell_label",
        how="left"
    )

    # Load class annotations only.
    print("Loading class annotations...")
    annotations = pd.read_csv(
        ANNOTATION_FILE,
        usecols=[
            "cluster_alias",
            "cluster_annotation_term_set_name",
            "cluster_annotation_term_name"
        ]
    )

    annotations = annotations[
        annotations["cluster_annotation_term_set_name"]
        == "class"
    ]

    annotations = annotations.drop_duplicates(
        subset="cluster_alias"
    )

    # Attach cell-class labels.
    wmb = wmb.merge(
        annotations[["cluster_alias",
                     "cluster_annotation_term_name"]],
        on="cluster_alias",
        how="left"
    )

    wmb = wmb.rename(
        columns={"cluster_annotation_term_name": "class"}
    )

    # Count cells in each class.
    class_counts = wmb["class"].value_counts()

    class_counts.index.name = "class"
    class_counts.name = "cell_count"

    class_counts = class_counts.reset_index()

    # Save the WMB-10Xv3 class counts.
    output_file = os.path.join(
        OUTPUT_DIR, "wmb_10xv3_class_counts.csv"
    )
    class_counts.to_csv(output_file, index=False)

    print("\nWMB-10Xv3 class counts")
    print("Total cells:", total_cells)
    print("Cells with class annotations:",
          wmb["class"].notna().sum())
    print("Cells missing class:",
          wmb["class"].isna().sum())
    print("Number of classes:", len(class_counts))
    print("\nTop cell classes:")
    print(class_counts.head(10).to_string(index=False))

    return class_counts


def predict_region_counts(class_counts):
    """Predict WMB cell counts across MERFISH brain regions."""

    print("\nLoading MERFISH regional probabilities...")

    probabilities = pd.read_csv(
        PROBABILITY_FILE,
        index_col=0
    )

    # Remove columns that are not anatomical brain regions.
    invalid_regions = [
        region for region in probabilities.columns
        if region.lower() in ["x", "y"]
        or "unassigned" in region.lower()
    ]

    probabilities = probabilities.drop(
        columns=invalid_regions
    )

    # Remove cell classes without any assigned regions.
    probabilities = probabilities.dropna(axis=0, how="all")
    probabilities = probabilities.loc[
        probabilities.sum(axis=1) > 0
    ]

    # Renormalize probabilities after removing unassigned regions.
    probabilities = (
        probabilities.div(probabilities.sum(axis=1), axis=0)
        * 100
    )

    # Standardize class names by removing their numeric prefixes.
    probabilities.index = (
        probabilities.index.astype(str)
            .str.replace(r"^\d+\s+", "", regex=True)
    )
    # Convert WMB class counts into a Series.
    wmb_counts = class_counts.set_index("class")["cell_count"]
    wmb_counts.index = (
        wmb_counts.index.astype(str)
            .str.replace(r"^\d+\s+", "", regex=True)
    )
    # Find cell classes present in both datasets.
    common_classes = probabilities.index.intersection(
        wmb_counts.index
    )
    
    print("Shared cell classes:", len(common_classes))
    print("WMB classes without MERFISH probabilities:",
          len(wmb_counts.index.difference(probabilities.index)))

    # Keep only shared cell classes.
    probabilities = probabilities.loc[common_classes]
    wmb_counts = wmb_counts.loc[common_classes]

    # Estimate the number of WMB cells in each region.
    predicted_counts = probabilities.div(
        100
    ).multiply(wmb_counts, axis=0)

    # Save predictions in wide format.
    predicted_counts.to_csv(
        os.path.join(
            OUTPUT_DIR, "predicted_wmb_region_counts.csv"
        )
    )

    # Save predictions in long format.
    predicted_long = (
        predicted_counts
        .rename_axis("class")
        .reset_index()
        .melt(
            id_vars="class",
            var_name="region",
            value_name="predicted_cell_count"
        )
    )

    predicted_long.to_csv(
        os.path.join(
            OUTPUT_DIR, "predicted_wmb_region_counts_long.csv"
        ),
        index=False
    )

    print("\nPrediction results")
    print("Cell classes predicted:", len(common_classes))
    print("Brain regions predicted:", len(predicted_counts.columns))
    print("Total WMB cells represented:",
          int(wmb_counts.sum()))
    print("Total predicted cells:",
          round(predicted_counts.to_numpy().sum()))

    print("\nTop predicted brain regions:")
    print(
        predicted_counts.sum(axis=0)
        .sort_values(ascending=False)
        .head(10)
    )

    return predicted_counts


def main():
    """Run the WMB spatial prediction model."""

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    class_counts = get_wmb_class_counts()
    predict_region_counts(class_counts)

    print("\nPrediction outputs saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
