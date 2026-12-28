import unittest

from feedback_exchange import exchange_game, old_gate, reviewed_gain


class FeedbackExchangeTests(unittest.TestCase):
    def test_extends_an_existing_clip_and_trims_an_unprotected_edge(self):
        rows = [(a, a + 5, score) for a, score in
                [(0, .2), (5, .2), (10, .4), (15, .9), (20, .9), (25, .9)]]
        config = {"fraction": .5, "margin": .1, "span_seconds": 5, "connected": True}
        result, moves = exchange_game([[0, 15]], [[0, 30]], [[20, 30]], [[5, 10]], rows, config)
        self.assertEqual(result, [[5, 20]])
        self.assertEqual(moves[0]["added"], [[15, 20]])
        self.assertEqual(moves[0]["removed"], [[0, 5]])

    def test_no_donors_means_no_exchange(self):
        config = {"fraction": .5, "margin": 0, "span_seconds": 5, "connected": False}
        result, moves = exchange_game([[0, 10]], [[0, 15]], [], [[0, 10]],
                                      [(0, 10, .1), (10, 15, 1.)], config)
        self.assertEqual(result, [[0, 10]])
        self.assertFalse(moves)

    def test_only_explicit_feedback_counts_in_policy_score(self):
        score = reviewed_gain([[0, 10]], [[5, 15]],
                              {"positive": [[1, 2], [11, 13]], "negative": [[3, 5]]})
        self.assertEqual(score, {"delta": 3, "correct_seconds": 4, "wrong_seconds": 1,
                                 "swapped_seconds": 5})

    def test_legacy_gate_marks_bridge_that_does_not_clear_margin(self):
        result = old_gate([[0, 10], [15, 25]], [[0, 25]], [], [],
                          [(0, 25, .6)], [{"start": 10, "end": 15, "scene_start": 5, "scene_end": 20}],
                          .5, .14)
        self.assertEqual(result["margin"], [[10, 15]])
        self.assertFalse(result["passed"])
