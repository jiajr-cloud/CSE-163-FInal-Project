import pandas as pd

metadata_path = "data/abc_atlas/metadata/wmb_cell_metadata.csv"
membership_path = "data/abc_atlas/metadata/cell_to_cluster_membership.csv"
annotations_path = (
    "data/abc_atlas/metadata/cluster_to_cluster_annotation_membership.csv"
)

# Load WMB cell IDs
wmb_cells = pd.read_csv(
    metadata_path,
    usecols=["cell_label"]
)

# Load cell-to-cluster mapping
cell_clusters = pd.read_csv(
    membership_path,
    usecols=["cell_label", "cluster_alias"]
)

# Keep only broad cell class annotations
annotations = pd.read_csv(annotations_path)

class_annotations = annotations[
    annotations["cluster_annotation_term_set_name"] == "class"
][["cluster_alias", "cluster_annotation_term_name"]]

class_annotations = class_annotations.drop_duplicates(
    subset="cluster_alias"
)

# Attach cluster IDs to WMB cells
wmb = wmb_cells.merge(
    cell_clusters,
    on="cell_label",
    how="left"
)

# Attach cell class names
wmb = wmb.merge(
    class_annotations,
    on="cluster_alias",
    how="left"
)

wmb = wmb.rename(
    columns={"cluster_annotation_term_name": "class"}
)

print("WMB cells:", len(wmb))
print("Cells with cluster assignment:", wmb["cluster_alias"].notna().sum())
print("Cells with class assignment:", wmb["class"].notna().sum())
print("Missing class percentage:", wmb["class"].isna().mean() * 100)

print("\nNumber of unique classes:", wmb["class"].nunique())

print("\nTop 15 WMB classes:")
print(wmb["class"].value_counts().head(15))

print("\nClass counts:")
print(wmb["class"].value_counts().sort_index())

# Save the results for plotting and later analysis
wmb["class"].value_counts().rename_axis("class").reset_index(
    name="cell_count"
).to_csv(
    "data/abc_atlas/metadata/wmb_class_counts.csv",
    index=False
)