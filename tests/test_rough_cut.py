import unittest

from rough_audio import select_silence
from rough_cut import compare_rough_cut, plan_rough_cut


class FirstPassTests(unittest.TestCase):
    def report(self):
        return {
            "video": "/game.mp4", "duration_seconds": 30,
            "matches": [{
                "start_time": 0, "end_time": 20,
                "respawn_intervals": [
                    {"start_seconds": 2, "end_seconds": 7},
                    {"start_seconds": 10, "end_seconds": 15},
                ],
                "overtime": [{"start_seconds": 5, "end_seconds": 9}],
            }],
        }

    def test_overtime_priority_keeps_death_and_review_defers_other_cut(self):
        sweep = {
            "silence_cut_intervals": [[6, 8], [12, 16], [18, 19.8]],
            "review_cues": [{"start_seconds": 6, "end_seconds": 6.4, "evidence": "laughter"},
                            {"start_seconds": 13, "end_seconds": 13.4, "evidence": "vocal_burst"}],
        }
        plan = plan_rough_cut(self.report(), sweep)
        self.assertEqual(plan["overtime_protected"], [[2, 9]])
        self.assertEqual(plan["review_required_before_exclusion"], [[12, 14.4]])
        self.assertEqual(plan["exclusion_candidates"], [[10, 12], [14.4, 16], [18, 19.8]])
        self.assertEqual(plan["review_markers"], [[5, 7.4], [12, 14.4]])

    def test_whisper_cue_alone_delays_cut_with_no_capcut_inputs(self):
        sweep = {"silence_cut_intervals": [], "review_cues": []}
        feature = {"video": "/game.mp4", "duration_seconds": 30,
                   "reaction_candidates": [{"start_seconds": 12, "end_seconds": 13,
                                            "evidence": "whisper_expression"}]}
        plan = plan_rough_cut(self.report(), sweep, feature)
        self.assertEqual(plan["review_required_before_exclusion"], [[11, 14]])
        self.assertEqual(plan["exclusion_candidates"], [[10, 11], [14, 15]])

    def test_capcut_difference_is_bidirectional_on_shared_scope(self):
        plan = plan_rough_cut(self.report(), {"silence_cut_intervals": [], "review_cues": []})
        capcut = {"draft": "draft.json", "sources": [{
            "path": "/game.mp4", "duration_seconds": 30, "selected_intervals": [[0, 12], [18, 25]],
        }]}
        diff = compare_rough_cut(plan, capcut)
        self.assertEqual(diff["auto_only_intervals"], [[10, 12]])
        self.assertEqual(diff["capcut_only_intervals"], [[15, 18]])
        self.assertEqual(diff["both_excluded_seconds"], 3)

    def test_short_silence_pieces_join_across_audio_chunk_boundary(self):
        self.assertEqual(select_silence([[3, 4], [4, 5], [8, 9]]), [[3.2, 4.8]])
