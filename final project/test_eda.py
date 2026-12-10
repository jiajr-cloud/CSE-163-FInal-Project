
"""Unit tests for the EDA helper functions."""

import unittest

import pandas as pd

from eda_new import (
    attach_class_annotations,
    missing_summary,
    top_counts
)


class TestEDA(unittest.TestCase):
    """Test the EDA helper functions."""

    def test_missing_summary(self):
        """Test missing-value counts and percentages."""

        # Create a small dataframe with missing values.
        data = pd.DataFrame({
            "A": [1, 2, None, 4],
            "B": ["a", None, "c", "d"]
        })

        # Calculate the missing-value summary.
        result = missing_summary(data)

        # Check that each column has one missing value.
        self.assertEqual(result.loc["A", "missing_count"], 1)
        self.assertEqual(result.loc["B", "missing_count"], 1)

        # Check that column A has 25% missing values.
        self.assertEqual(result.loc["A", "missing_percent"], 25.0)

    def test_top_counts(self):
        """Test that the most common values are returned."""

        # Create a dataframe with repeated cell-class labels.
        data = pd.DataFrame({
            "class": ["A", "B", "A", "C", "A", "B"]
        })

        # Get the two most common classes.
        result = top_counts(data, "class", 2)

        # Check the returned classes and their counts.
        self.assertEqual(result.index.tolist(), ["A", "B"])
        self.assertEqual(result.tolist(), [3, 2])

    def test_attach_class_annotations(self):
        """Test that cell metadata receives the correct class labels."""

        # Create example cell metadata.
        metadata = pd.DataFrame({
            "cell_label": ["cell1", "cell2", "cell3"]
        })

        # Connect each cell to a cluster.
        membership = pd.DataFrame({
            "cell_label": ["cell1", "cell2", "cell3"],
            "cluster_alias": [10, 20, 30]
        })

        # Create class and subclass annotations.
        annotations = pd.DataFrame({
            "cluster_alias": [10, 20, 30, 10],
            "cluster_annotation_term_set_name": [
                "class", "class", "subclass", "subclass"
            ],
            "cluster_annotation_term_name": [
                "Class A", "Class B", "Subclass C", "Subclass A"
            ]
        })

        # Attach the class annotations to the cell metadata.
        result = attach_class_annotations(
            metadata,
            membership,
            annotations
        )

        # Check that the correct class labels were attached.
        self.assertEqual(
            result["class"].iloc[0], "Class A"
        )
        self.assertEqual(
            result["class"].iloc[1], "Class B"
        )
        self.assertTrue(
            pd.isna(result["class"].iloc[2])
        )

if __name__ == "__main__":
    unittest.main()
