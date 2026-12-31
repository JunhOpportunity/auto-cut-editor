import unittest

from clip_evidence import ClipEvidence, observed_hud


class ClipEvidenceTests(unittest.TestCase):
    def test_persistent_hud_indicators_not_single_frame_noise(self):
        records = [
            (1,{"clip_notice":[{"text":"3명 동시 처치"}],"clip_death":[{"text":"낙사"}]}),
            (2,{"clip_notice":[{"text":"3명 동시 처치"}]}),
            (3,{"clip_notice":[{"text":"3명 동시 처치"}]}),
        ]
        events = observed_hud(records,5)
        self.assertEqual([row["kind"] for row in events], ["multikill"])
        self.assertIn("3인",events[0]["text"])

    def test_chat_messages_deduplicate_across_report_sources_and_keep_time_bounds(self):
        event = {"time":5,"evidence":"chat_laughter"}
        report = {
            "chat_review":{"events":[event]},
            "high_priority_review":[{"start_seconds":2,"end_seconds":10,"chat_events":[event]}],
            "signals":{"review":{"laughter":[[4,6]]}},
        }
        rows = ClipEvidence(report).between(3,7)
        self.assertTrue(any("1건" in row["text"] for row in rows))
        self.assertFalse(any("2건" in row["text"] for row in rows))
        self.assertEqual(ClipEvidence(report).between(11,12),[])
