import unittest

from feedback_exchange import exchange_game, ranked_candidates
from independent_scenes import score_sources


class IndependentSceneTests(unittest.TestCase):
    def test_candidates_can_start_inside_a_gap_without_touching_old_clips(self):
        rows = [(a, a + 5, .5) for a in range(0, 60, 5)]
        options = {"min_seconds": 5, "span_seconds": 15, "spacing_seconds": 2, "connected": False}
        candidates = ranked_candidates([[0, 10], [50, 60]], [[0, 60]], [[30, 33]], rows, options)
        spans = {(a, b) for _, a, b in candidates}
        self.assertIn((15, 25), spans)
        self.assertIn((35, 45), spans)
        self.assertNotIn((25, 35), spans)
        self.assertTrue(all(12 <= a < b <= 48 for a, b in spans))

    def test_exchange_preserves_protected_context_and_exact_length(self):
        rows = [(a, a + 5, .9 if 15 <= a < 25 else .2) for a in range(0, 40, 5)]
        options = {"min_seconds": 5, "span_seconds": 10, "spacing_seconds": 2, "connected": False,
                   "fraction": .25, "margin": .05, "diverse": True}
        kept, moves = exchange_game([[0, 10], [30, 40]], [[0, 40]], [], [[0, 10]], rows, options)
        self.assertEqual(kept, [[0, 10], [15, 20], [35, 40]])
        self.assertEqual(moves[0]["added"], [[15, 20]])
        self.assertEqual(moves[0]["removed"], [[30, 35]])

    def test_local_feature_alignment_is_required(self):
        with self.assertRaisesRegex(ValueError, "일치"):
            score_sources([(0, 5, .3)], [], [(1, 6, [1])], [0], [0], 0, .5)
