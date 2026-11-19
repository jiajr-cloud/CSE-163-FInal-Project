import pandas as pd
import matplotlib.pyplot as plt


def main():
    metadata = pd.read_csv(
        "data/abc_atlas/metadata/wmb_cell_metadata.csv",
        low_memory=False
    )

    membership = pd.read_csv(
        "data/abc_atlas/metadata/cell_to_cluster_membership.csv"
    )

    annotations = pd.read_csv(
        "data/abc_atlas/metadata/cluster_to_cluster_annotation_membership.csv"
    )

    # Filter to WMB-10Xv3
    wmb = metadata[
        metadata["dataset_label"] == "WMB-10Xv3"
    ]

    # Get class annotations
    annotations = annotations[
        annotations["cluster_annotation_term_set_name"] == "class"
    ][["cluster_alias", "cluster_annotation_term_name"]]

    # Join annotations
    wmb = wmb.merge(membership, on="cell_label", how="left")
    wmb = wmb.merge(annotations, on="cluster_alias", how="left")

    # Calculate class counts
    class_counts = (
        wmb["cluster_annotation_term_name"]
        .value_counts()
        .head(15)
    )

    plt.figure(figsize=(10, 6))
    class_counts.sort_values().plot(kind="barh")
    plt.title("Top 15 Cell Classes in WMB-10Xv3")
    plt.xlabel("Number of Cells")
    plt.ylabel("Cell Class")
    plt.tight_layout()
    plt.savefig("wmb_cell_classes.png")
    plt.close()

    # Feature matrix counts
    feature_counts = wmb["feature_matrix_label"].value_counts()

    plt.figure(figsize=(10, 6))
    feature_counts.sort_values().plot(kind="barh")
    plt.title("WMB-10Xv3 Cells by Feature Matrix")
    plt.xlabel("Number of Cells")
    plt.ylabel("Feature Matrix")
    plt.tight_layout()
    plt.savefig("wmb_feature_matrices.png")
    plt.close()


if __name__ == "__main__":
    main()