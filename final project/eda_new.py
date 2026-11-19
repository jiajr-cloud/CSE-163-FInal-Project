
"""EDA for MERFISH and WMB-10Xv3 datasets."""

from collections import Counter
import os

import pandas as pd


DATA_DIR = "data/abc_atlas/metadata"
OUTPUT_DIR = "eda_results"

MERFISH_FILE = (
    DATA_DIR
    + "/MERFISH-C57BL6J-638850-CCF/20231215/views/"
    + "cell_metadata_with_parcellation_annotation.csv"
)

WMB_FILE = DATA_DIR + "/wmb_cell_metadata.csv"
MEMBERSHIP_FILE = DATA_DIR + "/cell_to_cluster_membership.csv"
ANNOTATION_FILE = (
    DATA_DIR + "/cluster_to_cluster_annotation_membership.csv"
)


def missing_summary(data):
    """Return missing-value counts and percentages for a dataframe."""
    result = pd.DataFrame({
        "missing_count": data.isna().sum(),
        "missing_percent": data.isna().mean() * 100
    })
    return result


def top_counts(data, column, number=15):
    """Return the most common values in a dataframe column."""
    return data[column].value_counts().head(number)


def attach_class_annotations(metadata, membership, annotations):
    """Attach broad cell-class annotations to cell metadata."""
    class_annotations = annotations[
        annotations["cluster_annotation_term_set_name"] == "class"
    ][["cluster_alias", "cluster_annotation_term_name"]]

    class_annotations = class_annotations.drop_duplicates(
        subset="cluster_alias"
    )

    result = metadata.merge(
        membership,
        on="cell_label",
        how="left"
    )

    result = result.merge(
        class_annotations,
        on="cluster_alias",
        how="left"
    )

    result = result.rename(
        columns={
            "cluster_annotation_term_name": "class"
        }
    )

    return result


def analyze_merfish():
    """Analyze MERFISH metadata using chunked reading."""
    columns = [
        "class",
        "subclass",
        "parcellation_structure",
        "parcellation_division",
        "x_ccf",
        "y_ccf",
        "z_ccf",
        "neurotransmitter"
    ]

    class_counts = Counter()
    region_counts = Counter()
    division_counts = Counter()
    class_region_counts = Counter()
    missing_counts = Counter()
    total_rows = 0

    for chunk in pd.read_csv(
        MERFISH_FILE,
        usecols=columns,
        chunksize=100000,
        low_memory=False
    ):
        total_rows += len(chunk)
        missing_counts.update(chunk.isna().sum().to_dict())

        class_counts.update(
            chunk["class"].value_counts().to_dict()
        )
        region_counts.update(
            chunk["parcellation_structure"].value_counts().to_dict()
        )
        division_counts.update(
            chunk["parcellation_division"].value_counts().to_dict()
        )

        combinations = (
            chunk.groupby(
                ["class", "parcellation_structure"]
            ).size()
        )
        class_region_counts.update(combinations.to_dict())

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    pd.Series(class_counts, name="cell_count").rename_axis(
        "class"
    ).to_csv(OUTPUT_DIR + "/merfish_class_counts.csv")

    pd.Series(region_counts, name="cell_count").rename_axis(
        "region"
    ).to_csv(OUTPUT_DIR + "/merfish_region_counts.csv")

    pd.Series(division_counts, name="cell_count").rename_axis(
        "division"
    ).to_csv(OUTPUT_DIR + "/merfish_division_counts.csv")

    combinations_df = pd.DataFrame(
        [
            (cell_class, region, count)
            for (cell_class, region), count
            in class_region_counts.items()
        ],
        columns=["class", "region", "cell_count"]
    )
    combinations_df.to_csv(
        OUTPUT_DIR + "/merfish_class_region_counts.csv",
        index=False
    )

    missing_df = pd.DataFrame({
        "missing_count": pd.Series(missing_counts),
    })
    missing_df["missing_percent"] = (
        missing_df["missing_count"] / total_rows * 100
    )
    missing_df.to_csv(OUTPUT_DIR + "/merfish_missing.csv")

    print("\nMERFISH")
    print("Total cells:", total_rows)
    print("Unique classes:", len(class_counts))
    print("Unique regions:", len(region_counts))
    print("\nMissing values:")
    print(missing_df)
    print("\nTop 15 classes:")
    print(pd.Series(class_counts).sort_values(ascending=False).head(15))
    print("\nTop 15 regions:")
    print(pd.Series(region_counts).sort_values(ascending=False).head(15))


def analyze_wmb():
    """Analyze WMB-10Xv3 metadata and cell-class annotations."""
    metadata = pd.read_csv(WMB_FILE, low_memory=False)
    membership = pd.read_csv(MEMBERSHIP_FILE)
    annotations = pd.read_csv(ANNOTATION_FILE)

    # Keep only WMB-10Xv3 cells.
    metadata = metadata[
        metadata["dataset_label"] == "WMB-10Xv3"
    ].copy()

    wmb = attach_class_annotations(
        metadata,
        membership,
        annotations
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    class_counts = wmb["class"].value_counts()
    feature_counts = wmb["feature_matrix_label"].value_counts()

    class_counts.rename_axis("class").reset_index(
        name="cell_count"
    ).to_csv(
        OUTPUT_DIR + "/wmb_class_counts.csv",
        index=False
    )

    feature_counts.rename_axis("feature_matrix").reset_index(
        name="cell_count"
    ).to_csv(
        OUTPUT_DIR + "/wmb_feature_counts.csv",
        index=False
    )

    missing_summary(metadata).to_csv(
        OUTPUT_DIR + "/wmb_missing.csv"
    )

    print("\nWMB-10Xv3")
    print("Total cells:", len(wmb))
    print("Cells with class:", wmb["class"].notna().sum())
    print("Cells without class:", wmb["class"].isna().sum())
    print("Unique classes:", wmb["class"].nunique())
    print("\nTop 15 classes:")
    print(class_counts.head(15))
    print("\nFeature matrices:")
    print(feature_counts)


def main():
    """Run EDA for both datasets."""
    analyze_merfish()
    analyze_wmb()
    print("\nEDA results saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
