import unittest

from scene_feedback import reviewed_ranges, supervised_windows
from style_model import fit


class SceneFeedbackTests(unittest.TestCase):
    def test_only_explicit_seconds_contribute_to_window_target(self):
        scenes = [(0, 30, [1, 2]), (40, 60, [1, 3])]
        self.assertEqual(list(supervised_windows(scenes, [[6, 7]], [[8, 11]])),
                         [([1, 2], .25, 4)])

    def test_latest_explicit_decision_controls_the_overlap(self):
        labels = [
            {"kept": [], "removed": [[3, 5]], "reviewed_at": "2026-01-02"},
            {"kept": [[0, 4]], "removed": [], "reviewed_at": "2026-01-01"},
        ]
        self.assertEqual(reviewed_ranges(labels), ([[0, 3]], [[3, 5]]))

    def test_prior_is_preserved_in_dimensions_without_evidence(self):
        prior = [0., .8]
        weights = fit([([1., 0.], 1., 1.)], .1, prior=prior)
        self.assertGreater(weights[0], 0)
        self.assertEqual(weights[1], prior[1])
