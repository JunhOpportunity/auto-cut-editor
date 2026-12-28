import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from review_server import ReviewProject, make_items, read_decisions, save_decision, select_byte_range


class ReviewServerTests(unittest.TestCase):
    def test_capcut_use_and_adjacent_candidates(self):
        report = {
            "duration_seconds": 30,
            "high_priority_review": [
                {"start_seconds": 2, "end_seconds": 3, "signs": ["laughter"], "chat_events": []}
            ],
            "review_required_before_exclusion": [[1, 4]],
            "exclusion_candidates": [[7, 10], [10, 12]],
        }
        items = make_items(report, [[2.5, 4], [8, 11]])
        self.assertEqual([(i["group"], i["start"], i["end"]) for i in items], [
            ("priority", 2, 3), ("review", 1, 2), ("review", 3, 4),
            ("exclude", 7, 10), ("exclude", 10, 12),
        ])
        self.assertEqual(items[-2]["capcut_kept"], [[8, 10]])
        self.assertEqual(items[-1]["capcut_kept_seconds"], 1)
        self.assertIsNone(make_items(report, None)[0]["capcut_kept"])

    def test_video_byte_ranges(self):
        self.assertEqual(select_byte_range("bytes=7-", 10), (7, 9))
        self.assertEqual(select_byte_range("bytes=-3", 10), (7, 9))
        self.assertEqual(select_byte_range("bytes=7-25", 10), (7, 9))
        with self.assertRaises(ValueError):
            select_byte_range("bytes=10-", 10)

    def test_decisions_are_saved_and_cleared_by_item(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = make_items({
                "duration_seconds": 10, "exclusion_candidates": [[1, 2], [4, 5]],
            }, None)
            project = ReviewProject("demo", "demo", root / "rough-cut.json", root / "video.mp4",
                                    root / "review-decisions.json", 10, [first, second], False)
            save_decision(project, first["id"], "keep")
            save_decision(project, second["id"], "cut")
            save_decision(project, first["id"], None)
            self.assertEqual(set(read_decisions(project)), {second["id"]})
            self.assertEqual(read_decisions(project)[second["id"]]["decision"], "cut")
