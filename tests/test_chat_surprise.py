import unittest

from chat_reactions import find_new_chat, label_chat, prioritize_review
from visual_reactions import SURPRISE_LABEL, surprise_signal, track_visual


class ChatReviewTests(unittest.TestCase):
    def test_old_rows_are_seeded_and_new_confirmed_lines_are_counted_once(self):
        events = find_new_chat([
            (0, ["기존사람 ㅋㅋㅋㅋ"]),
            (.5, ["기존사람 ㅋㅋㅋㅋㅋ"]),
            (1, ["기존사람 ㅋㅋㅋㅋㅋ", "새사람 와!"]),
            (1.5, ["기존사람 ㅋㅋㅋ", "새사람 와"]),
            (2, ["새사람 와!"]),
            (2.5, ["순간 잡음 ㅋㅋㅋㅋ"]),
            (3, ["일반 채팅 메시지"]),
        ])
        self.assertEqual(events, [{"time": 1, "evidence": "chat_exclamation"}])
        self.assertIsNone(label_chat("다음 방에 와서 이야기하자"))

    def test_priority_requires_nearby_cue_and_groups_overlaps(self):
        events = [{"time": 11, "evidence": "chat_laughter"}, {"time": 90, "evidence": "chat_exclamation"}]
        cues = [{"start_seconds": 9, "end_seconds": 10.2, "evidence": "visual_surprise_candidate"},
                {"start_seconds": 10, "end_seconds": 11, "evidence": "laughter"},
                {"start_seconds": 42, "end_seconds": 43, "evidence": "visual_mouth_cover"}]
        result, = prioritize_review(events, cues)
        self.assertEqual((result["start_seconds"], result["end_seconds"]), (9, 11))
        self.assertEqual(result["signs"], ["visual_surprise_candidate", "laughter"])
        self.assertEqual(result["chat_events"], [events[0]])


class SurpriseTests(unittest.TestCase):
    def test_mouth_alone_does_not_trigger_surprise(self):
        rest = {"face": True, "handsAtMouth": 0, "handsCoveringMouth": 0,
                "mouthRatio": .14, "eyeRatio": .24, "browGap": .15}
        self.assertFalse(surprise_signal({**rest, "mouthRatio": .36}, [rest] * 3))
        self.assertTrue(surprise_signal({**rest, "mouthRatio": .36, "eyeRatio": .29}, [rest] * 3))
        self.assertFalse(surprise_signal(
            {**rest, "mouthRatio": .36, "eyeRatio": .31, "handsAtMouth": 1}, [rest] * 3
        ))

    def test_surprise_requires_two_frames_after_local_baseline(self):
        still = {"face": True, "handsAtMouth": 0, "handsCoveringMouth": 0,
                 "mouthRatio": .11, "eyeRatio": .24, "browGap": .15}
        surprised = {**still, "mouthRatio": .40, "eyeRatio": .32, "browGap": .18}
        frames = [(i / 3, still) for i in range(6)]
        cue, = track_visual(frames + [(2, surprised), (7 / 3, surprised), (8 / 3, still)], 3)
        self.assertEqual((cue["start_seconds"], cue["evidence"], cue["samples"]), (2, SURPRISE_LABEL, 2))
        self.assertEqual(track_visual(frames + [(2, surprised), (7 / 3, still)], 3), [])
