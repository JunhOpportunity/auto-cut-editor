import unittest

from edit_benchmark import label_rows, overlap_metrics


class EditBenchmarkTests(unittest.TestCase):
    def test_keep_everything_has_full_recall_and_low_precision(self):
        result = overlap_metrics([[0, 100]], [[0, 100]], [[40, 50]])
        self.assertEqual(result["kept_recall_percent"], 100)
        self.assertEqual(result["kept_precision_percent"], 10)
        self.assertEqual(result["automatic_only_seconds"], 90)

    def test_fixed_window_labels_use_fraction_and_include_tail(self):
        self.assertEqual(list(label_rows("1113", 11, [[0, 1], [4, 6], [10, 10.5]])), [
            ["1113", 0, 5, 2, 0.4], ["1113", 5, 10, 1, 0.2], ["1113", 10, 11, 0.5, 0.5],
        ])
