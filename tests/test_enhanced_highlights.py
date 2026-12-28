import unittest

from enhanced_highlights import fuse_candidates, result_event
from overwatch_hud_events import recognize_banners, track_banners


class HudEventTests(unittest.TestCase):
    def test_only_large_centered_banners_are_read(self):
        lines = [
            {"text": "다음 플래시포민트", "box": [.41, .204, .57, .257]},
            {"text": "전원 저치!", "box": [.46, .205, .54, .254]},
            {"text": "거점 확보", "box": [.32, .23, .39, .245]},
            {"text": "전원 처치 토론", "box": [.43, .23, .57, .28]},
        ]
        self.assertEqual(set(recognize_banners(lines)), {"next_objective", "team_wipe"})

    def test_debounce_merges_brief_ocr_gap_and_drops_single_hit(self):
        runs = track_banners([
            (10, {"team_wipe": "전원 처치"}), (10.5, {}), (11, {"team_wipe": "전원 저치"}),
            (12, {}), (13, {"next_objective": "다음 거점"}), (15, {}),
        ])
        self.assertEqual([(r["time"], r["last_seen"], r["kind"]) for r in runs],
                         [(10, 11, "team_wipe")])


class CandidateFusionTests(unittest.TestCase):
    def test_overlapping_screen_and_kill_candidate_merge_with_trace(self):
        match = {"start_time": 10, "end_time": 40, "candidates": [{
            "candidate_id": 1, "start_seconds": 11, "end_seconds": 20,
            "notices": [{"time": 15, "visible_until": 17, "label": "A"}],
        }]}
        events = [{"kind": "team_wipe", "time": 20, "last_seen": 22},
                  {"kind": "match_result", "time": 40, "last_seen": 40}]
        first, last = fuse_candidates(match, events, 42)
        self.assertEqual((first["start_seconds"], first["end_seconds"]), (11, 28))
        self.assertEqual((first["base_candidate_ids"], first["notice_count"]), ([1], 1))
        self.assertEqual((last["start_seconds"], last["end_seconds"]), (30, 42))

    def test_loss_uses_subtitle_and_does_not_treat_rank_as_banner(self):
        match = {"result": "loss", "evidence": {
            "RANK_RESULT": {"time": 120, "result": "loss"},
            "ANNOUNCER_SUBTITLE": {"time": 100, "result": "loss"},
        }}
        self.assertEqual(result_event(match)["source"], "announcer_subtitle")
        self.assertEqual(result_event(match)["time"], 100)
        del match["evidence"]["ANNOUNCER_SUBTITLE"]
        self.assertIsNone(result_event(match))
