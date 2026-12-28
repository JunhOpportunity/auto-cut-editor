import unittest

from hard_negative_review import edited_matches, gameplay_marks


class HardNegativeReviewTests(unittest.TestCase):
    def test_scope_requires_completed_game_and_multiple_manual_cuts(self):
        games = [
            {"start_time": 10, "end_time": 120, "result": "win"},
            {"start_time": 130, "end_time": 240, "result": "win"},
            {"start_time": 250, "end_time": 360, "result": "unknown"},
            {"start_time": None, "end_time": 450, "result": "win"},
        ]
        selected = [[15, 35], [70, 85], [140, 200], [255, 285], [340, 355]]
        self.assertEqual(list(edited_matches(games, selected)), [(games[0], [[15, 35], [70, 85]])])

    def test_ocr_progress_needs_a_nearby_prior_reading(self):
        marks = gameplay_marks([(0, ["0% 4%"]), (2, ["0% 6%"]), (10, ["0% 9%"])])
        self.assertEqual(marks, [[0, True, False], [2, True, True], [10, True, False]])
