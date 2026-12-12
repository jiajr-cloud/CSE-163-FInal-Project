
"""EDA for MERFISH and WMB-10Xv3 datasets."""

from collections import Counter
import os

import pandas as pd


# Folder containing the Allen Brain Cell Atlas metadata files.
DATA_DIR = "data/abc_atlas/metadata"

# Folder where all EDA results will be saved.
OUTPUT_DIR = "eda_results"

# Paths to the MERFISH and WMB metadata files.
MERFISH_FILE = os.path.join(
    DATA_DIR,
    "MERFISH-C57BL6J-638850-CCF/20231215/views/"
    "cell_metadata_with_parcellation_annotation.csv"
)

WMB_FILE = os.path.join(DATA_DIR, "wmb_cell_metadata.csv")
MEMBERSHIP_FILE = os.path.join(
    DATA_DIR, "cell_to_cluster_membership.csv"
)
ANNOTATION_FILE = os.path.join(
    DATA_DIR, "cluster_to_cluster_annotation_membership.csv"
)


def missing_summary(data):
    """Return missing-value counts and percentages for a dataframe."""

    # Calculate the number and percentage of missing values per column.
    result = pd.DataFrame({
        "missing_count": data.isna().sum(),
        "missing_percent": data.isna().mean() * 100
    })

    return result


def analyze_missing_data(filename, name, output_file):
    """Analyze missing values across all columns in a dataset."""

    # Initialize the total number of rows and missing-value counts.
    total_rows = 0
    missing_counts = None

    # Read the dataset in chunks to avoid loading the entire file.
    for chunk in pd.read_csv(filename, chunksize=100000):
        total_rows += len(chunk)

        # Calculate missing values in the first chunk.
        if missing_counts is None:
            missing_counts = chunk.isna().sum()

        # Add missing values from later chunks.
        else:
            missing_counts += chunk.isna().sum()

    # Calculate the percentage of missing values in each column.
    missing_df = pd.DataFrame({
        "missing_count": missing_counts,
        "missing_percent": missing_counts / total_rows * 100
    })

    # Save the missing-value summary.
    missing_df.to_csv(
        os.path.join(OUTPUT_DIR, output_file)
    )

    # Display the dataset's missing-value summary.
    print("\n", name)
    print("Rows:", total_rows)
    print("Columns:", len(missing_counts))
    print("Column names:", list(missing_counts.index))
    print("\nMissing values:")
    print(missing_df.round(2))



def top_counts(data, column, number=15):
    """Return the most common values in a dataframe column."""

    # Count values and return the specified number of most common ones.
    return data[column].value_counts().head(number)


def attach_class_annotations(metadata, membership, annotations):
    """Attach broad cell-class annotations to cell metadata."""

    # Keep only annotations that describe broad cell classes.
    class_annotations = annotations[
        annotations["cluster_annotation_term_set_name"] == "class"
    ][["cluster_alias", "cluster_annotation_term_name"]]

    # Keep one class annotation per cluster.
    class_annotations = class_annotations.drop_duplicates(
        subset="cluster_alias"
    )

    # Connect each cell to its cluster using its cell label.
    result = metadata.merge(
        membership,
        on="cell_label",
        how="left"
    )

    # Connect each cluster to its corresponding cell-class annotation.
    result = result.merge(
        class_annotations,
        on="cluster_alias",
        how="left"
    )

    # Rename the annotation column to make it easier to use.
    result = result.rename(
        columns={
            "cluster_annotation_term_name": "class"
        }
    )

    return result


def analyze_merfish():
    """Analyze MERFISH cell types and anatomical brain regions."""

    # Select the columns needed for the analysis.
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

    # Initialize counters to combine counts across data chunks.
    class_counts = Counter()
    region_counts = Counter()
    division_counts = Counter()
    class_region_counts = Counter()
    missing_counts = Counter()

    total_rows = 0

    # Read the large MERFISH dataset in chunks of 100,000 rows.
    for chunk in pd.read_csv(
        MERFISH_FILE,
        usecols=columns,
        chunksize=100000,
        low_memory=False
    ):
        total_rows += len(chunk)

        # Track missing values in each selected column.
        missing_counts.update(chunk.isna().sum().to_dict())

        # Count cells belonging to each cell type.
        class_counts.update(
            chunk["class"].value_counts().to_dict()
        )

        # Count cells belonging to each anatomical brain region.
        region_counts.update(
            chunk["parcellation_structure"].value_counts().to_dict()
        )

        # Count cells belonging to each major brain division.
        division_counts.update(
            chunk["parcellation_division"].value_counts().to_dict()
        )

        # Count each combination of cell type and brain region.
        combinations = chunk.groupby(
            ["class", "parcellation_structure"]
        ).size()

        # Add the counts from this chunk to the overall counts.
        class_region_counts.update(combinations.to_dict())

    # Create the output folder if it does not already exist.
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Save total cell counts for each cell type.
    pd.Series(class_counts, name="cell_count").rename_axis(
        "class"
    ).to_csv(
        os.path.join(OUTPUT_DIR, "merfish_class_counts.csv")
    )

    # Save total cell counts for each brain region.
    pd.Series(region_counts, name="cell_count").rename_axis(
        "region"
    ).to_csv(
        os.path.join(OUTPUT_DIR, "merfish_region_counts.csv")
    )

    # Save total cell counts for each major brain division.
    pd.Series(division_counts, name="cell_count").rename_axis(
        "division"
    ).to_csv(
        os.path.join(OUTPUT_DIR, "merfish_division_counts.csv")
    )

    # Convert cell type and region counts into a DataFrame.
    combinations_df = pd.DataFrame(
        [
            (cell_class, region, count)
            for (cell_class, region), count
            in class_region_counts.items()
        ],
        columns=["class", "region", "cell_count"]
    )

    # Save the raw cell type and brain region combinations.
    combinations_df.to_csv(
        os.path.join(
            OUTPUT_DIR, "merfish_class_region_counts.csv"
        ),
        index=False
    )

    # Calculate missing-value counts and percentages.
    missing_df = pd.DataFrame({
        "missing_count": pd.Series(missing_counts)
    })

    missing_df["missing_percent"] = (
        missing_df["missing_count"] / total_rows * 100
    )

    missing_df.to_csv(
        os.path.join(OUTPUT_DIR, "merfish_missing.csv")
    )

    # Create a table with cell types as rows and brain regions
    # as columns. Each value represents the number of cells.
    class_region_table = combinations_df.pivot(
        index="class",
        columns="region",
        values="cell_count"
    ).fillna(0)

    # Exclude unassigned and missing brain regions from
    # the regional percentage calculations.
    assigned_regions = [
        region for region in class_region_table.columns
        if pd.notna(region) and str(region).lower() != "unassigned"
    ]

    assigned_table = class_region_table[assigned_regions]

    # Calculate the percentage of each cell type found
    # in each brain region. Each row adds up to 100%.
    region_percentages = (
        assigned_table.div(
            assigned_table.sum(axis=1).replace(0, pd.NA),
            axis=0
        ) * 100
    )

    # Calculate the percentage of each brain region
    # made up of each cell type. Each column adds up to 100%.
    cell_type_percentages = (
        assigned_table.div(
            assigned_table.sum(axis=0).replace(0, pd.NA),
            axis=1
        ) * 100
    )

    # Save both percentage tables.
    region_percentages.to_csv(
        os.path.join(
            OUTPUT_DIR, "merfish_region_percentages.csv"
        )
    )

    cell_type_percentages.to_csv(
        os.path.join(
            OUTPUT_DIR, "merfish_cell_type_percentages.csv"
        )
    )

    # Display summary information.
    print("\nMERFISH")
    print("Total cells:", total_rows)
    print("Unique classes:", len(class_counts))
    print("Unique regions:", len(region_counts))

    print("\nMissing values:")
    print(missing_df)

    print("\nTop 15 classes:")
    print(pd.Series(class_counts).sort_values(
        ascending=False
    ).head(15))

    print("\nTop 15 regions:")
    print(pd.Series(region_counts).sort_values(
        ascending=False
    ).head(15))

    print("\nPercentage of each cell type in each brain region:")
    print(region_percentages.round(2))

    print("\nPercentage of each brain region made up of each cell type:")
    print(cell_type_percentages.round(2))


def analyze_wmb():
    """Analyze WMB-10Xv3 metadata and cell-class annotations."""

    # Load the WMB metadata and annotation files.
    metadata = pd.read_csv(WMB_FILE, low_memory=False)
    membership = pd.read_csv(MEMBERSHIP_FILE)
    annotations = pd.read_csv(ANNOTATION_FILE)

    # Keep only cells belonging to the WMB-10Xv3 dataset.
    metadata = metadata[
        metadata["dataset_label"] == "WMB-10Xv3"
    ].copy()

    # Attach cell-class annotations to each cell.
    wmb = attach_class_annotations(
        metadata,
        membership,
        annotations
    )

    # Create the output folder if it does not already exist.
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Count cells belonging to each cell class.
    class_counts = wmb["class"].value_counts()

    # Count cells belonging to each feature matrix.
    feature_counts = wmb["feature_matrix_label"].value_counts()

    # Save cell-class counts.
    class_counts.rename_axis("class").reset_index(
        name="cell_count"
    ).to_csv(
        os.path.join(OUTPUT_DIR, "wmb_class_counts.csv"),
        index=False
    )

    # Save feature matrix counts.
    feature_counts.rename_axis("feature_matrix").reset_index(
        name="cell_count"
    ).to_csv(
        os.path.join(OUTPUT_DIR, "wmb_feature_counts.csv"),
        index=False
    )

    # Calculate missing values in the original WMB metadata.
    missing_summary(metadata).to_csv(
        os.path.join(OUTPUT_DIR, "wmb_missing.csv")
    )

        # Display summary information.
    print("\nWMB-10Xv3")
    print("Total cells:", len(wmb))
    print(
        "Cells with cluster assignment:",
        wmb["cluster_alias"].notna().sum()
    )
    print("Cells with class:", wmb["class"].notna().sum())
    print("Cells without class:", wmb["class"].isna().sum())
    print(
        "Missing class percentage:",
        wmb["class"].isna().mean() * 100
    )
    print("Unique classes:", wmb["class"].nunique())

    print("\nTop 15 classes:")
    print(class_counts.head(15))

    print("\nFeature matrices:")
    print(feature_counts)



def main():
    """Run EDA for both MERFISH and WMB-10Xv3."""

    analyze_merfish()
    analyze_wmb()

    # Check missing values across every column in both datasets.
    analyze_missing_data(
        MERFISH_FILE,
        "MERFISH Full Dataset",
        "merfish_full_missing.csv"
    )

    analyze_missing_data(
        WMB_FILE,
        "WMB Full Dataset",
        "wmb_full_missing.csv"
    )

    print("\nEDA results saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
