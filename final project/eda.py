import pandas as pd


FILE = (
    "data/abc_atlas/metadata/"
    "MERFISH-C57BL6J-638850-CCF/20231215/views/"
    "cell_metadata_with_parcellation_annotation.csv"
)


def main():
    """Analyze MERFISH cell types and anatomical brain regions."""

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

    class_counts = pd.Series(dtype="int64")
    region_counts = pd.Series(dtype="int64")
    division_counts = pd.Series(dtype="int64")
    class_region_counts = {}
    total_rows = 0

    for chunk in pd.read_csv(
        FILE,
        usecols=usecols,
        chunksize=100000
    ):
        total_rows += len(chunk)

        class_counts = class_counts.add(
            chunk["class"].value_counts(), fill_value=0
        )

        region_counts = region_counts.add(
            chunk["parcellation_structure"].value_counts(),
            fill_value=0
        )

        division_counts = division_counts.add(
            chunk["parcellation_division"].value_counts(),
            fill_value=0
        )

        class_region = chunk.groupby(
            ["class", "parcellation_structure"]
        ).size()

        for key, count in class_region.items():
            if key in class_region_counts:
                class_region_counts[key] += count
            else:
                class_region_counts[key] = count

    class_counts = class_counts.astype(int)
    region_counts = region_counts.astype(int)
    division_counts = division_counts.astype(int)

    class_region_series = pd.Series(class_region_counts)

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
    print(
        class_region_series
        .sort_values(ascending=False)
        .head(20)
    )

    # Save summary tables for later visualizations
    class_counts.to_csv("merfish_class_counts.csv")
    region_counts.to_csv("merfish_region_counts.csv")
    class_region_series.to_csv("merfish_class_region_counts.csv")


if __name__ == "__main__":
    main()