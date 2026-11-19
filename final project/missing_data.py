
import pandas as pd


MERFISH_FILE = (
    "data/abc_atlas/metadata/"
    "MERFISH-C57BL6J-638850-CCF/20231215/views/"
    "cell_metadata_with_parcellation_annotation.csv"
)
WMB_FILE = "data/abc_atlas/metadata/wmb_cell_metadata.csv"


def analyze_file(filename, name):
    """Print dataset dimensions and missing-value counts."""
    total_rows = 0
    missing_counts = None
    columns = None

    for chunk in pd.read_csv(filename, chunksize=100000):
        total_rows += len(chunk)

        if missing_counts is None:
            columns = chunk.columns
            missing_counts = chunk.isna().sum()
        else:
            missing_counts += chunk.isna().sum()

    print("\n", name)
    print("Rows:", total_rows)
    print("Columns:", len(columns))
    print("Column names:", list(columns))
    print("\nMissing values:")
    print(missing_counts)
    print("\nPercent missing:")
    print((missing_counts / total_rows * 100).round(2))


def main():
    analyze_file(MERFISH_FILE, "MERFISH")
    analyze_file(WMB_FILE, "WMB")


if __name__ == "__main__":
    main()
