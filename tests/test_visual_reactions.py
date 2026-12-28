import unittest

from rough_cut import compare_visual_review, plan_rough_cut
from visual_reactions import pose_signals, track_visual, visual_windows


class VisualReactionTests(unittest.TestCase):
    def test_three_consecutive_poses_hold_a_visible_gesture(self):
        hand = {"face": True, "handsAtMouth": 1, "handsCoveringMouth": 1, "mouthRatio": .08}
        no_hand = {**hand, "handsAtMouth": 0, "handsCoveringMouth": 0}
        samples = [(0, hand), (1/3, hand), (2/3, hand), (1, no_hand), (4/3, hand)]
        self.assertEqual(track_visual(samples, 2), [{
            "start_seconds": 0, "end_seconds": 1, "evidence": "visual_mouth_cover", "samples": 3,
        }])

    def test_cheek_touch_and_raised_hands_do_not_trigger_mouth_cover(self):
        cheek_touch = {"face": True, "handsAtMouth": 1, "handsCoveringMouth": 0, "mouthRatio": .12}
        self.assertEqual(pose_signals(cheek_touch), set())
        self.assertEqual(pose_signals({**cheek_touch, "handsAtMouth": 0, "mouthRatio": .55}),
                         {"visual_wide_mouth"})

    def test_no_inference_without_detected_face(self):
        self.assertEqual(pose_signals({"face": False, "handsAtMouth": 2,
                                       "handsCoveringMouth": 2, "mouthRatio": .65}), set())

    def test_visual_cue_only_moves_overlap_to_review_and_keeps_source_scope(self):
        r = {"video": "/x.mp4", "duration_seconds": 25,
             "matches": [{"start_time": 2, "end_time": 20,
                          "respawn_intervals": [], "overtime": []}]}
        sweep = {"silence_cut_intervals": [[2, 9], [18, 20]], "review_cues": []}
        before = plan_rough_cut(r, sweep)
        self.assertEqual(visual_windows(before), [[2, 10.25], [16.75, 20]])
        after = plan_rough_cut(r, sweep, visual={"cues": [
            {"start_seconds": 5, "end_seconds": 6, "evidence": "visual_mouth_cover"},
        ]})
        self.assertEqual(after["review_required_before_exclusion"], [[4, 7]])
        self.assertEqual(after["exclusion_candidates"], [[2, 4], [7, 9], [18, 20]])
        self.assertEqual(compare_visual_review(before, after)["newly_held_seconds"], 3)
