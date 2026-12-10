
import pandas as pd


# Path to the MERFISH cell metadata file
FILE = (
    "data/abc_atlas/metadata/"
    "MERFISH-C57BL6J-638850-CCF/20231215/views/"
    "cell_metadata_with_parcellation_annotation.csv"
)


def main():
    """Analyze MERFISH cell types and anatomical brain regions."""

    # Load only the columns needed for this analysis.
    usecols = [
        "cell_label",
        "class",
        "subclass",
        "parcellation_structure",
        "parcellation_division",
        "parcellation_index",
        "x_ccf",
        "y_ccf",
        "z_ccf"
    ]

    # Store counts for each cell type, region, and division.
    class_counts = pd.Series(dtype="int64")
    region_counts = pd.Series(dtype="int64")
    division_counts = pd.Series(dtype="int64")

    # Store counts for each cell type and brain region combination.
    class_region_counts = {}
    total_rows = 0

    # Read the large dataset in chunks to reduce memory usage.
    for chunk in pd.read_csv(
        FILE,
        usecols=usecols,
        chunksize=100000
    ):
        total_rows += len(chunk)

        # Count cells belonging to each cell type.
        class_counts = class_counts.add(
            chunk["class"].value_counts(),
            fill_value=0
        )

        # Count cells belonging to each brain region.
        region_counts = region_counts.add(
            chunk["parcellation_structure"].value_counts(),
            fill_value=0
        )

        # Count cells belonging to each major brain division.
        division_counts = division_counts.add(
            chunk["parcellation_division"].value_counts(),
            fill_value=0
        )

        # Count each cell type and brain region combination.
        class_region = chunk.groupby(
            ["class", "parcellation_structure"]
        ).size()

        # Combine counts across all chunks.
        for key, count in class_region.items():
            if key in class_region_counts:
                class_region_counts[key] += count
            else:
                class_region_counts[key] = count

    # Convert counts to integers.
    class_counts = class_counts.astype(int)
    region_counts = region_counts.astype(int)
    division_counts = division_counts.astype(int)

    # Convert the dictionary into a Series.
    class_region_series = pd.Series(class_region_counts)

    # Convert the Series into a DataFrame.
    # Rows represent cell types and columns represent brain regions.
    class_region_table = class_region_series.unstack(
        fill_value=0
    )

    # Calculate the percentage of each cell type found in each region.
    # Each row adds up to approximately 100%.
    region_percentages = (
        class_region_table
        .div(class_region_table.sum(axis=1), axis=0)
        * 100
    )

    # Calculate the percentage of each brain region made up of
    # each cell type.
    # Each column adds up to approximately 100%.
    cell_type_percentages = (
        class_region_table
        .div(class_region_table.sum(axis=0), axis=1)
        * 100
    )

    # Print basic dataset information.
    print("TOTAL ROWS:", total_rows)
    print("TOTAL COLUMNS: 38")

    print("\nNUMBER OF CELL TYPES:")
    print(len(class_counts))

    print("\nNUMBER OF BRAIN REGIONS:")
    print(len(region_counts))

    print("\nTOP 20 BRAIN REGIONS:")
    print(region_counts.sort_values(ascending=False).head(20))

    print("\nTOP 15 CELL TYPE COUNTS:")
    print(class_counts.sort_values(ascending=False).head(15))

    print("\nBRAIN DIVISION COUNTS:")
    print(division_counts.sort_values(ascending=False))

    print("\nTOP 20 CELL TYPE-BRAIN REGION COMBINATIONS:")
    print(class_region_series.sort_values(ascending=False).head(20))

    # Display percentage distributions.
    print("\nPERCENTAGE OF EACH CELL TYPE IN EACH BRAIN REGION:")
    print(region_percentages.round(2))

    print("\nPERCENTAGE OF EACH BRAIN REGION MADE UP OF EACH CELL TYPE:")
    print(cell_type_percentages.round(2))

    # Save all count tables.
    class_counts.to_csv("merfish_class_counts.csv")
    region_counts.to_csv("merfish_region_counts.csv")
    class_region_series.to_csv("merfish_class_region_counts.csv")

    # Save both percentage tables.
    region_percentages.to_csv("merfish_region_percentages.csv")
    cell_type_percentages.to_csv("merfish_cell_type_percentages.csv")


if __name__ == "__main__":
    main()
