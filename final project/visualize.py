import pandas as pd
import matplotlib.pyplot as plt


def main():
    """Create visualizations of MERFISH cell types and brain regions."""

    # Load the summary files created by eda.py
    class_counts = pd.read_csv(
        "merfish_class_counts.csv", index_col=0
    )

    region_counts = pd.read_csv(
        "merfish_region_counts.csv", index_col=0
    )

    class_region_counts = pd.read_csv(
        "merfish_class_region_counts.csv",
        index_col=[0, 1]
    )

    # Plot 1: Most common cell types
    top_classes = class_counts.sort_values(
        by=class_counts.columns[0],
        ascending=False
    ).head(15)

    plt.figure(figsize=(12, 6))
    plt.bar(top_classes.index, top_classes.iloc[:, 0])
    plt.title("Top 15 Most Common MERFISH Cell Types")
    plt.xlabel("Cell Type")
    plt.ylabel("Number of Cells")
    plt.xticks(rotation=75, ha="right")
    plt.tight_layout()
    plt.savefig("merfish_top_cell_types.png")
    plt.show()

    # Plot 2: Most common brain regions
    top_regions = region_counts.sort_values(
        by=region_counts.columns[0],
        ascending=False
    ).head(15)

    plt.figure(figsize=(12, 6))
    plt.bar(top_regions.index, top_regions.iloc[:, 0])
    plt.title("Top 15 Brain Regions by Cell Count")
    plt.xlabel("Brain Region")
    plt.ylabel("Number of Cells")
    plt.xticks(rotation=75, ha="right")
    plt.tight_layout()
    plt.savefig("merfish_top_brain_regions.png")
    plt.show()

    # Plot 3: Cell type distribution across brain regions
    class_region_counts.columns = ["count"]
    class_region_table = class_region_counts.reset_index()
    class_region_table.columns = [
        "class", "region", "count"
    ]

    top_classes = class_counts.sort_values(
        by=class_counts.columns[0],
        ascending=False
    ).head(10).index

    top_regions = region_counts.drop(
        index="unassigned", errors="ignore"
    ).sort_values(
        by=region_counts.columns[0],
        ascending=False
    ).head(15).index

    selected = class_region_table[
        class_region_table["class"].isin(top_classes)
        & class_region_table["region"].isin(top_regions)
    ]

    heatmap_data = selected.pivot(
        index="class",
        columns="region",
        values="count"
    ).fillna(0)

    # Convert counts to percentages within each cell type
    heatmap_data = heatmap_data.div(
        heatmap_data.sum(axis=1), axis=0
    ) * 100

    plt.figure(figsize=(14, 7))
    plt.imshow(heatmap_data, aspect="auto")
    plt.colorbar(label="Percentage of Cells")
    plt.title("Cell Type Distribution Across Major Brain Regions")
    plt.xlabel("Brain Region")
    plt.ylabel("Cell Type")
    plt.xticks(
        range(len(heatmap_data.columns)),
        heatmap_data.columns,
        rotation=75,
        ha="right"
    )
    plt.yticks(
        range(len(heatmap_data.index)),
        heatmap_data.index
    )
    plt.tight_layout()
    plt.savefig("merfish_cell_region_heatmap.png")
    plt.show()

if __name__ == "__main__":
    main()