import unittest

from match_first_pass import plan_for_matches, style_label_rows


class FullFirstPassTests(unittest.TestCase):
    def setUp(self):
        self.analysis = {
            "video": "/test.mp4", "duration_seconds": 1900, "analysis_start": 0, "analysis_end": 1900,
            "matches": [
                dict(match_id=1, start_time=10, end_time=50, result="win"),
                dict(match_id=2, start_time=60, end_time=120, result="loss"),
                dict(match_id=3, start_time=1350, end_time=1450, result="win"),
            ],
        }

    def test_loss_and_wait_removed_no_twenty_minute_limit(self):
        result = plan_for_matches(self.analysis)
        self.assertEqual(result["keep_for_first_pass"], [[10, 53], [1350, 1453]])
        self.assertEqual(result["signals"]["loss"], [[60, 120]])
        self.assertEqual(result["signals"]["outside_match"], [[0, 10], [53, 60], [120, 1350], [1453, 1900]])

    def test_late_unseen_games_and_losses_are_not_negative_labels(self):
        rows = list(style_label_rows(self.analysis["matches"], [[11, 12], [61, 62]]))
        self.assertTrue(rows)
        self.assertEqual({row[0] for row in rows}, {1})
        self.assertEqual(rows[0][-1], 0.2)

    def test_partial_input_rejected(self):
        self.analysis["analysis_end"] = 1199
        with self.assertRaises(ValueError):
            plan_for_matches(self.analysis)

    def test_off_game_content_does_not_restore_queue_or_losses(self):
        self.analysis["non_match_content"] = [[1450, 1900], [60, 85]]
        result = plan_for_matches(self.analysis, {
            "silence_cut_intervals": [],
            "review_cues": [dict(start_seconds=t, end_seconds=t + 1, evidence="laughter")
                            for t in (70, 125, 1850)],
        })
        self.assertEqual(result["signals"]["off_game_kept"], [[1845, 1858]])
        self.assertEqual(result["keep_for_first_pass"], [[10, 53], [1350, 1453], [1845, 1858]])

    def test_reaction_protects_part_of_a_quiet_scene(self):
        result = plan_for_matches(self.analysis, {
            "silence_cut_intervals": [[21, 30]],
            "review_cues": [dict(start_seconds=22, end_seconds=23, evidence="laughter")],
        })
        self.assertEqual(result["review_required_before_exclusion"], [[21, 26]])
        self.assertIn([26, 30], result["exclusion_candidates"])
