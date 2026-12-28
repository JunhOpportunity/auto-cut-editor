import unittest

from highlight_candidates import interval_seconds
from style_refine import add_context, allocate


class StyleRefineTests(unittest.TestCase):
    def test_allocate_respects_time_budget_and_hard_gaps(self):
        self.assertEqual(allocate([(0, 10, .4), (10, 20, .8)], [[0, 3], [5, 20]],
                                  [[0, 1]], 6), [[0, 1], [10, 15]])

    def test_context_extension_preserves_old_and_respects_cap(self):
        previous = [[5, 10]]
        extra = add_context([(0, 20, .5)], [[0, 12], [15, 20]], previous,
                            {"review_cues": []}, 2.5, "boundary")
        self.assertAlmostEqual(interval_seconds(extra), 2.5)
        self.assertTrue(all(end <= 5 or start >= 10 for start, end in extra))
        self.assertTrue(all(end <= 12 or start >= 15 for start, end in extra))

    def test_reaction_reserve_is_clipped_to_eligible_time(self):
        audio = {"review_cues": [{"start_seconds": 6, "end_seconds": 7, "evidence": "laughter"}]}
        extra = add_context([(0, 15, .5)], [[0, 3], [14, 15]], [], audio, 2.5, "boundary_guard")
        self.assertAlmostEqual(interval_seconds(extra), 2.5)
        self.assertTrue(all(end <= 3 or start >= 14 for start, end in extra))
