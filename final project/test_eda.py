
"""Unit tests for the EDA helper functions."""

import unittest

import pandas as pd

from eda import (
    attach_class_annotations,
    missing_summary,
    top_counts
)


class TestEDA(unittest.TestCase):
    """Test the EDA helper functions."""

    def test_missing_summary(self):
        """Check missing-value counts and percentages."""
        data = pd.DataFrame({
            "A": [1, 2, None, 4],
            "B": ["a", None, "c", "d"]
        })

        result = missing_summary(data)

        self.assertEqual(result.loc["A", "missing_count"], 1)
        self.assertEqual(result.loc["B", "missing_count"], 1)
        self.assertEqual(result.loc["A", "missing_percent"], 25.0)

    def test_top_counts(self):
        """Check that the most common values are returned."""
        data = pd.DataFrame({
            "class": ["A", "B", "A", "C", "A", "B"]
        })

        result = top_counts(data, "class", 2)

        self.assertEqual(result.index.tolist(), ["A", "B"])
        self.assertEqual(result.tolist(), [3, 2])

    def test_attach_class_annotations(self):
        """Check that cell classes are joined correctly."""
        metadata = pd.DataFrame({
            "cell_label": ["cell1", "cell2", "cell3"]
        })

        membership = pd.DataFrame({
            "cell_label": ["cell1", "cell2", "cell3"],
            "cluster_alias": [10, 20, 30]
        })

        annotations = pd.DataFrame({
            "cluster_alias": [10, 20, 30, 10],
            "cluster_annotation_term_set_name": [
                "class", "class", "subclass", "subclass"
            ],
            "cluster_annotation_term_name": [
                "Class A", "Class B", "Subclass C", "Subclass A"
            ]
        })

        result = attach_class_annotations(
            metadata,
            membership,
            annotations
        )

        self.assertEqual(
            result["class"].tolist(),
            ["Class A", "Class B", None]
        )


if __name__ == "__main__":
    unittest.main()
