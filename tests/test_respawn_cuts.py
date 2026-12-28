import unittest

from respawn_cuts import comparison, match_protection, subtitles_on_source
from respawn_hud import hud_intervals, read_hud


class RespawnTests(unittest.TestCase):
    def test_hud_uses_region_specific_phrases(self):
        lines = {"top": [{"text": "부활 대기 (12"}, {"text": "추가 시간*"}],
                 "left": [{"text": "관전 중."}],
                 "bottom": [{"text": "쳐치 영삼"}]}
        self.assertEqual(set(read_hud(lines)), {
            "respawn_countdown", "death_or_spectate", "killcam", "overtime",
        })
        self.assertEqual(read_hud({"bottom": [{"text": "아테나 음성 부활 대기"}]}), [])

    def test_tracks_wait_through_one_ocr_gap(self):
        events = hud_intervals([(3, ["killcam"]), (4, []), (5, ["respawn_countdown"]),
                               (6, []), (7, []), (8, ["killcam"])], 9)
        first, = events["respawn"]
        self.assertEqual((first["start_seconds"], first["end_seconds"]), (3, 6))

    def test_protects_entire_overtime_and_part_with_caption(self):
        r = {"start_seconds": 20, "end_seconds": 30}
        protected = match_protection(r, [[23, 27]], [], [[24, 25]])
        self.assertEqual(protected["exclude_candidates"], [])
        protected = match_protection(r, [], [], [[24, 25]])
        self.assertEqual(protected["exclude_without_capcut_captions"], [[20, 30]])
        self.assertEqual(protected["exclude_candidates"], [[20, 22], [27, 30]])

    def test_subtitle_is_mapped_from_edit_to_source(self):
        p = {
            "clips": [{"source_path": "/video.mp4", "source_range": {"start": 100, "end": 120},
                       "timeline_range": {"start": 25, "end": 45}, "speed": 1, "reverse": False}],
            "subtitles": [{"text": "여기서 놀랐어", "timeline_range": {"start": 36, "end": 37}}],
        }
        self.assertEqual(subtitles_on_source(p, {"path": "/video.mp4"}), [[111, 112]])
        p["clips"][0]["speed"] = 2
        self.assertEqual(subtitles_on_source(p, {"path": "/video.mp4"}), [])

    def test_overlap_counts_capcut_complement_only_within_match(self):
        result = comparison([[5, 15]], [[10, 20]], [[0, 30]])
        self.assertEqual(result["also_cut_in_capcut_seconds"], 5)
        self.assertEqual(result["retained_in_capcut_seconds"], 5)
        self.assertEqual(result["percent_of_capcut_cut_seconds_covered"], 25)
