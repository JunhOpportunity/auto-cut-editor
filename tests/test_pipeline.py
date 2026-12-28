import unittest
from unittest.mock import patch

from dataset_builder import build_dataset
from match_tracker import MatchTracker
from screen_detector import Detection, classify


class MatchTrackingTests(unittest.TestCase):
    def setUp(self):
        self.tracker = MatchTracker()

    def detect(self, time, state, result=None):
        self.tracker.observe(time, Detection(state, result))
        self.tracker.observe(time + 0.5, Detection(state, result))

    def test_round_selection_and_rank_screen_do_not_duplicate_match(self):
        self.detect(10, "HERO_SELECT")
        self.detect(20, "PLAYING")
        self.detect(50, "HERO_SELECT")
        self.detect(60, "PLAYING")
        self.detect(90, "BANNER", "win")
        self.detect(92, "PLAYING")
        self.detect(100, "RANK_RESULT", "win")
        self.detect(110, "QUEUE")
        self.detect(120, "HERO_SELECT")
        self.detect(150, "BANNER", "loss")

        first, second = self.tracker.finish(155)
        self.assertEqual((first["start_time"], first["end_time"]), (10, 90))
        self.assertEqual(first["verification"], "cross_checked")
        self.assertEqual((second["start_time"], second["result"]), (120, "loss"))

    def test_preserve_rank_only_and_truncated_match(self):
        self.detect(10, "RANK_RESULT", "loss")
        self.detect(14, "QUEUE")
        self.detect(20, "PLAYING")
        first, second = self.tracker.finish(25)
        self.assertIsNone(first["start_time"])
        self.assertEqual(first["result"], "loss")
        self.assertEqual(second["end_evidence"], "end_of_input")

    def test_conflicting_result_is_unknown(self):
        self.detect(10, "HERO_SELECT")
        self.detect(30, "BANNER", "win")
        self.detect(40, "RANK_RESULT", "loss")
        match, = self.tracker.finish(45)
        self.assertEqual((match["result"], match["verification"]), ("unknown", "conflict"))


    def test_loss_subtitle_sets_end_time_before_rank_result(self):
        self.detect(10, "HERO_SELECT")
        self.detect(29.5, "ANNOUNCER_SUBTITLE", "loss")
        self.detect(32, "PLAYING")
        self.detect(40, "RANK_RESULT", "loss")
        match, = self.tracker.finish(45)
        self.assertEqual((match["end_time"], match["result"]), (29.5, "loss"))
        self.assertEqual(match["end_evidence"], "announcer_subtitle")
        self.assertEqual(match["verification"], "cross_checked")

    def test_warmup_hud_and_result_do_not_create_match(self):
        self.detect(10, "QUEUE")
        self.detect(20, "WARMUP")
        self.detect(23, "PLAYING")
        self.detect(25, "ANNOUNCER_SUBTITLE", "loss")
        self.detect(29, "BANNER", "loss")
        self.detect(33, "HERO_SELECT")
        self.detect(36, "PLAYING")
        self.detect(62, "BANNER", "win")
        match, = self.tracker.finish(65)
        self.assertEqual((match["start_time"], match["result"]), (33, "win"))

    def test_orphan_loss_subtitle_is_not_a_match(self):
        self.detect(10, "ANNOUNCER_SUBTITLE", "loss")
        self.assertEqual(self.tracker.finish(15), [])


class ScreenClassificationTests(unittest.TestCase):
    @patch("screen_detector.is_loss_template", return_value=False)
    def test_athena_loss_subtitle_uses_speaker_and_exact_outcome(self, _template):
        for text in ("[아테나] 패배.", "1아테나] 패배.", "아테니! 패배."):
            with self.subTest(text=text):
                observation = classify({"subtitle": [{"text": text}]}, b"")
                self.assertEqual(observation, Detection("ANNOUNCER_SUBTITLE", "loss"))
        for text in ("[아테나] 곧 전투가 시작됩니다.", "패배", "[시청자] 패배",
                     "[아테나] 적이 패배했습니다."):
            with self.subTest(text=text):
                self.assertEqual(classify({"subtitle": [{"text": text}]}, b""), Detection())

    def test_role_queue_overlay_takes_priority_over_playing_hud(self):
        lines = {
            "warmup": [{"text": "경쟁전: 역할 고정"}, {"text": "3:16"}],
            "health": [{"text": "250/250"}],
            "subtitle": [{"text": "[아테나] 패배."}],
        }
        self.assertEqual(classify(lines, b""), Detection("WARMUP"))


class DatasetTests(unittest.TestCase):
    def test_split_on_selection_and_match_boundaries(self):
        project = {
            "draft": "edit.json", "clips": [],
            "sources": [{"path": "C:/recording/game.mp4", "duration_seconds": 30,
                         "selected_intervals": [[7, 14]]}],
        }
        analysis = {
            "video": "/recording/game.mp4", "analysis_start": 5,
            "analysis_end": 17, "duration_seconds": 30,
            "matches": [{"start_time": 9, "end_time": 16, "match_id": 1, "result": "win"}],
        }
        rows = build_dataset(analysis, project)["rows"]
        labels = [(x["start_seconds"], x["end_seconds"], x["selected"], x["match_id"]) for x in rows]
        self.assertEqual(labels, [
            (5, 7, False, None), (7, 9, True, None), (9, 14, True, 1),
            (14, 16, False, 1), (16, 17, False, None),
        ])
