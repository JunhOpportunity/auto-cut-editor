import unittest

from caption_feedback import learned_suggestions, overlap_groups, source_parts, token_rules


class CaptionFeedbackTests(unittest.TestCase):
    def test_reordered_clip_matches_source_time_instead_of_timeline_time(self):
        before = {"start": 8, "end": 10}
        after = {"start": 0, "end": 2}
        old_clip = {"timeline_range": {"start": 8, "end": 12}, "source_range": {"start": 80, "end": 84}}
        new_clip = {"timeline_range": {"start": 0, "end": 4}, "source_range": {"start": 80, "end": 84}}
        left = {**before, "source": source_parts(before, [old_clip])}
        right = {**after, "source": source_parts(after, [new_clip])}
        self.assertEqual(list(overlap_groups([left], [right])), [([0], [0])])

    def test_splitting_a_caption_keeps_alignment_without_enabling_word_rules(self):
        original = [{"start":0, "end":4, "source":[[20,24]]}]
        split = [{"start":0, "end":2, "source":[[20,22]]}, {"start":2, "end":4, "source":[[22,24]]}]
        self.assertEqual(list(overlap_groups(original, split)), [([0], [0,1])])
        self.assertEqual(token_rules([{"kind":"text_changed","alignment":"split_or_merge"}]), [])

    def test_one_off_correction_requires_matching_context(self):
        model = {"rules":[{"heard":["허드숨이"],"suggested":["헛웃음이"],"left":"난","right":"나와"}]}
        self.assertEqual(learned_suggestions("난 허드숨이 나와 오늘도",model), ["난 헛웃음이 나와 오늘도"])
        self.assertEqual(learned_suggestions("허드숨이 다르게 들려",model), [])
