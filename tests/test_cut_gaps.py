import unittest

from cut_gaps import find_cut_gaps, subtract_intervals


class CutGapTests(unittest.TestCase):
    def test_one_candidate_spans_multiple_edited_clips(self):
        self.assertEqual(
            subtract_intervals([[1, 5], [7, 12], [18, 20]], [[3, 9], [10, 11], [19, 20]]),
            [[1, 3], [9, 10], [11, 12], [18, 19]],
        )

    def test_comparison_merges_source_time_and_clamps_to_match(self):
        highlights = {
            "video": "/video.mp4", "duration_seconds": 35, "matches": [{
                "match_id": 2, "result": "win", "start_time": 10, "end_time": 30,
                "candidates": [{"candidate_id": 4, "start_seconds": 14, "end_seconds": 18}],
            }],
        }
        capcut = {"draft": "draft.json", "sources": [{
            "path": "/video.mp4", "duration_seconds": 35, "selected_intervals": [[5, 17], [16, 20]],
        }]}
        result = find_cut_gaps(highlights, capcut, [2])
        self.assertEqual((result["gap_count"], result["missed_seconds"]), (2, 6))
        self.assertEqual([x["adjacent_candidate_ids"] for x in result["matches"][0]["gaps"]], [[4], [4]])
        with self.assertRaisesRegex(ValueError, "경기 번호"):
            find_cut_gaps(highlights, capcut, [5])
