import unittest

from capcut_export import edit_intervals


class EditIntervalsTests(unittest.TestCase):
    def test_manual_keep_and_cut_override_automatic_plan(self):
        items = [
            dict(id="restore", group="exclude", start=2, end=4),
            dict(id="automatic", group="exclude", start=5, end=6),
            dict(id="approved", group="exclude", start=8, end=9),
            dict(id="reviewed", group="review", start=10, end=11),
            dict(id="pending", group="priority", start=12, end=13),
        ]
        choices = {
            "restore": {"decision": "keep"},
            "reviewed": {"decision": "cut"},
            "approved": {"decision": "cut"},
            "stale": {"decision": "cut"},
        }
        self.assertEqual(edit_intervals(items, choices, 15), [
            [0, 5_000_000], [6_000_000, 8_000_000],
            [9_000_000, 10_000_000], [11_000_000, 15_000_000],
        ])

    def test_manual_keep_wins_over_an_overlapping_cut(self):
        items = [
            dict(id="keep", group="review", start=3, end=5),
            dict(id="cut", group="priority", start=2, end=6),
        ]
        self.assertEqual(edit_intervals(items, {
            "keep": {"decision": "keep"}, "cut": {"decision": "cut"},
        }, 10), [[0, 2_000_000], [3_000_000, 5_000_000], [6_000_000, 10_000_000]])
