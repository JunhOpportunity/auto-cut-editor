import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from review_server import ReviewProject, timeline_overview
from style_model import apply_model, fit, probability, select_game


class StyleModelTests(unittest.TestCase):
    def test_regularized_model_learns_relative_selection(self):
        rows = [([1., -1.], 0., 1.), ([1., 1.], 1., 1.)]
        weights = fit(rows, .035)
        self.assertLess(probability(weights, rows[0][0]), .5)
        self.assertGreater(probability(weights, rows[1][0]), .5)

    def test_rejects_training_source_at_validation(self):
        with self.assertRaisesRegex(ValueError, "홀드아웃"):
            apply_model({"training": [{"video": "/game.mp4"}]}, {"video": "/game.mp4"}, {})

    def test_late_match_uses_learned_fraction(self):
        data = {"windows": [[start, start+5, float(start)] for start in range(1470, 1510, 5)]}
        chosen, scores = select_game({"weights": [0., 1., 0., 0., 0.], "per_match_fraction": .25},
                                      data, 1470, 1510)
        self.assertEqual(chosen, [[1500, 1510]])
        self.assertEqual(len(scores), 8)

    def test_timeline_savings_use_actual_manual_decisions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            project = ReviewProject("p", "p", root/"plan", root/"video", root/"decisions", 10,
                                    [{"id": "a", "group": "exclude", "start": 3, "end": 6}],
                                    False)
            self.assertEqual(timeline_overview(project, {})["reduction_percent"], 30)
            saved = timeline_overview(project, {"a": {"decision": "keep"}})
            self.assertEqual(saved["kept"], [[0, 10]])
            self.assertEqual(saved["reduction_percent"], 0)
