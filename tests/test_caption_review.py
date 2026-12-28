import unittest
from caption_review import captions_on_source, mapped_pairs, suggest


class CaptionReviewTests(unittest.TestCase):
    def test_ambiguous_or_cross_cut_captions_are_excluded(self):
        project = {
            "clips": [{"source_path": "/video.mp4", "speed": 1, "reverse": False,
                       "source_range": {"start": 5, "end": 15}, "timeline_range": {"start": 0, "end": 10}}],
            "subtitles": [{"timeline_range": {"start": 2, "end": 3}, "text": "오버워치 갑니다"},
                          {"timeline_range": {"start": 9, "end": 11}, "text": "컷 경계"}],
        }
        self.assertEqual(list(captions_on_source(project, "/video.mp4")), [(7, 8, "오버워치 갑니다")])
        self.assertEqual(list(mapped_pairs([(7, 8, "오버워치 갑니다")], [
            {"start_seconds": 1, "end_seconds": 2, "text": "오버워치 갑니다"}])), [])

    def test_suggestion_leaves_subtitle_text_and_timing_as_review_input(self):
        srt = "1\n00:00:02,000 --> 00:00:03,500\n옵어워치 갑니다"
        rows = suggest(srt, {"corrections":[{"heard":"옵어워치","suggested":"오버워치"}]})
        self.assertEqual(rows, [{"cue":"1", "time":"00:00:02,000 --> 00:00:03,500",
                                 "original":"옵어워치 갑니다", "options":{"옵어워치":["오버워치"]}}])
