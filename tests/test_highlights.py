import unittest

from elimination_detector import IconHit, NoticeTracker, merge_repeated_labels, notice_text
from highlight_candidates import compare_edits, group_fights


class NoticeTests(unittest.TestCase):
    def test_persistent_icon_is_one_notice_and_single_frame_flash_is_ignored(self):
        tracker = NoticeTracker(5)
        icon = IconHit(170, 100, 70, 12345)
        tracker.observe(10, [icon])
        tracker.observe(10.2, [IconHit(172, 100, 77, 12349)])
        tracker.observe(10.4, [icon])
        tracker.observe(13, [icon])
        notice, = tracker.finish(20)
        self.assertEqual((notice["time"], notice["visible_until"], notice["peak_time"]),
                         (10, 10.6, 10.2))

    def test_replay_title_matches_ocr_variant(self):
        for text in ("처치 영상", "쳐치 영상", "쳐치 영삼"):
            with self.subTest(text=text):
                lines = {"replay": [{"text": text}]}
                self.assertEqual(notice_text(lines, 180, 100, 512), ("replay", None))

    def test_multi_kill_achievement_is_not_counted_as_a_name(self):
        lines = {"notice": [{"text": "2명 동시 처치", "box": [.35, .265, .65, .315]}]}
        self.assertEqual(notice_text(lines, 174, 100, 512), ("achievement", None))

    def test_duplicate_ocr_label_merges_across_position_change(self):
        notices = [
            {"time": 8, "visible_until": 8.6, "label": "EZTARGET", "sample_count": 3},
            {"time": 8.8, "visible_until": 10, "label": "EZTARG3T", "sample_count": 4},
            {"time": 9, "visible_until": 10, "label": "다른대상", "sample_count": 5},
        ]
        first, second = merge_repeated_labels(notices)
        self.assertEqual((first["time"], first["visible_until"], first["sample_count"]), (8, 10, 7))
        self.assertEqual(second["label"], "다른대상")


class FightTests(unittest.TestCase):
    def test_consecutive_notices_group_and_padding_stays_in_match(self):
        notices = [
            {"time": 12, "visible_until": 13},
            {"time": 20, "visible_until": 21},
            {"time": 31, "visible_until": 32},
        ]
        first, second = group_fights(notices, 10, 33)
        self.assertEqual((first["start_seconds"], first["end_seconds"], first["notice_count"]),
                         (10, 24, 2))
        self.assertEqual((second["start_seconds"], second["end_seconds"], second["notice_count"]),
                         (26, 33, 1))

    def test_overlap_uses_unique_source_time_and_scanned_match_scope(self):
        project = {"draft": "draft.json", "sources": [{
            "path": "/work/a.mp4", "duration_seconds": 60, "clip_count": 3,
            "selected_intervals": [[0, 5], [12, 30], [20, 35]],
        }]}
        result = {
            "video": "/work/a.mp4", "duration_seconds": 60, "matches": [{
                "start_time": 10, "end_time": 40, "candidates": [{
                    "start_seconds": 15, "end_seconds": 25,
                }],
            }],
        }
        compare_edits(result, project)
        stats = result["capcut_overlap"]
        self.assertEqual((stats["all_edited_seconds"], stats["edited_seconds_in_scan"]), (28, 23))
        self.assertEqual((stats["overlap_seconds"], stats["percent_of_candidates_overlapping"]),
                         (10, 100))
        self.assertAlmostEqual(stats["percent_of_edits_in_scan_covered"], 43.48)
