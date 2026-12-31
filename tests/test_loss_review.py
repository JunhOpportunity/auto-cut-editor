import unittest

from capcut_export import edit_intervals
from loss_review import add_loss_review
from review_server import make_items


class LossReviewTest(unittest.TestCase):
    def setUp(self):
        self.names = ["game_peak_motion", "game_motion", "red_fraction", "audio_dynamic"]
        self.features = dict(video="/unseen.mp4", duration_seconds=150, names=self.names,
                             windows=[[index, index + 1, 0, 0, 0, 0] for index in range(150)])
        self.audio = dict(video="/unseen.mp4", duration_seconds=150, review_cues=[], silence_cut_intervals=[])
        self.hud = dict(matches=[dict(respawn_intervals=[], overtime=[])])
        self.plan = dict(video="/unseen.mp4", duration_seconds=150, scope=[[0, 150]],
                         matches=[dict(match_id=1, start_time=0, end_time=120, result="loss"),
                                  dict(match_id=2, start_time=120, end_time=150, result="win")],
                         signals={"loss": [[0, 120]]}, high_priority_review=[], policies={},
                         exclusion_candidates=[[0, 120]], keep_for_first_pass=[[120, 150]])
        width = 4 * len(self.names) + 9
        self.donor = {"weights": [0] * (width - 6)}
        self.model = {"weights": [0] * (width + 11), "mix": .35,
                      "training": [{"project": "0718", "video": "/trained.mp4"}]}

    def apply(self, marks=()):
        return add_loss_review(self.plan, self.features, self.audio, self.hud, marks, self.donor, self.model)

    def test_reaction_candidates_require_approval_and_are_capped(self):
        self.audio["review_cues"] = [dict(evidence="laughter", start_seconds=t, end_seconds=t + 1)
                                     for t in (10, 30, 50, 70, 90, 110, 130)]
        updated = self.apply()
        rows = updated["loss_review_candidates"]
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(0 <= row["start_seconds"] < row["end_seconds"] <= 120 for row in rows))
        self.assertTrue(all(row["end_seconds"] - row["start_seconds"] <= 15 for row in rows))
        self.assertEqual(updated["exclusion_candidates"], self.plan["exclusion_candidates"])
        items = make_items(updated, [[0, 20]])
        scene = next(item for item in items if "loss_review" in item["reasons"])
        self.assertTrue(any(evidence["kind"] == "laughter" for evidence in scene["evidence"]))
        self.assertEqual(edit_intervals(items, {}, 150), [[120_000_000, 150_000_000]])
        selected = {scene["id"]: {"decision": "keep"}}
        self.assertEqual(edit_intervals(items, selected, 150)[0],
                         [round(scene["start"] * 1e6), round(scene["end"] * 1e6)])

    def test_only_static_game_and_winner_audio_create_no_candidates(self):
        self.audio["review_cues"] = [dict(evidence="vocal_burst", start_seconds=127, end_seconds=128)]
        self.assertEqual(self.apply()["loss_review_candidates"], [])

    def test_respawn_requires_reaction_or_explicit_kill_signal(self):
        for row in self.features["windows"][:20]:
            row[2:] = [1, 1, 1, 1]
        marks = [(time, True, False) for time in range(0, 20, 2)]
        self.assertTrue(self.apply(marks)["loss_review_candidates"])
        self.hud["matches"][0]["respawn_intervals"] = [dict(start_seconds=0, end_seconds=25)]
        self.assertFalse(self.apply(marks)["loss_review_candidates"])
        self.audio["review_cues"] = [dict(evidence="laughter", start_seconds=7, end_seconds=9)]
        self.assertTrue(self.apply(marks)["loss_review_candidates"])

    def test_training_original_cannot_enter_validation(self):
        self.model["training"][0]["video"] = self.plan["video"]
        with self.assertRaises(ValueError):
            self.apply()


if __name__ == "__main__":
    unittest.main()
