import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from web_captions import (apply_suggestions, capcut_lines, clean_suggestion, options_for,
                          save_correction, set_caption_excluded, srt, without_game_callouts)


class WebCaptionTests(unittest.TestCase):
    def test_reads_native_subtitle_and_ignores_decorative_text(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)/"draft_info.json"
            materials = [{"id":"voice","type":"subtitle","content": '{"text":"제1 먼저"}'},
                         {"id":"title","type":"text","content": '{"text":"제목"}'}]
            rows = [{"material_id": one["id"], "target_timerange":{"start":2500000,"duration":1000000}}
                    for one in materials]
            path.write_text(json.dumps({"materials":{"texts":materials},"tracks":[{"type":"text","segments":rows}]}))
            self.assertEqual(capcut_lines(path), [{"start":2.5,"end":3.5,"text":"제1 먼저"}])

    def test_saves_original_and_correction_and_uses_native_timing_in_srt(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            cue = {"id":"test","start":2.5,"end":3.5,"text":"제1 먼저"}
            (root/"caption-review.json").write_text(json.dumps({"origin":"capcut","rows":[cue],"cues":[cue]}))
            project=SimpleNamespace(report_path=root/"rough-cut.json")
            saved=save_correction(project,"test","제일 먼저")
            self.assertEqual(saved["original"],"제1 먼저")
            self.assertIn("00:00:02,500 --> 00:00:03,500\n제일 먼저",srt(project))
            self.assertEqual(options_for(cue,{},[saved])[1],["제일 먼저"])

    def test_batch_uses_selected_proposals_and_preserves_saved_edits(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [
                {"id": "a", "start": 1, "end": 2, "text": "오인식", "suggestions": ["제안 하나"]},
                {"id": "b", "start": 2, "end": 3, "text": "원문", "suggestions": ["첫 제안", "두 번째 제안"]},
                {"id": "c", "start": 3, "end": 4, "text": "미선택", "suggestions": ["다른 제안"]},
            ]
            (root / "caption-review.json").write_text(json.dumps({"origin":"capcut","rows":rows,"cues":rows}))
            project = SimpleNamespace(report_path=root/"rough-cut.json")
            save_correction(project, "a", "직접 고친 문장")
            result = apply_suggestions(project, [{"id":"a","suggestion":"제안 하나"},
                                                 {"id":"b","suggestion":"두 번째 제안"}])
            self.assertEqual(result["skipped"]["a"]["corrected"],"직접 고친 문장")
            self.assertEqual(result["applied"]["b"]["original"],"원문")
            self.assertIn("두 번째 제안", srt(project))
            self.assertIn("미선택", srt(project))

    def test_batch_rejects_stale_proposal_before_writing(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [{"id": "a", "start": 1, "end": 2, "text": "원문", "suggestions": ["현재 제안"]}]
            (root/"caption-review.json").write_text(json.dumps({"origin":"capcut","rows":rows,"cues":rows}))
            project = SimpleNamespace(report_path=root/"rough-cut.json")
            with self.assertRaises(ValueError):
                apply_suggestions(project, [{"id":"a","suggestion":"현재 제안"},
                                            {"id":"missing","suggestion":"이전 제안"}])
            self.assertFalse((root/"caption-fixes.json").exists())

    def test_suggestion_format_and_game_callouts_preserve_streamer_words(self):
        self.assertEqual(clean_suggestion("‘캐서디’, 밴했나？!"), "캐서디 밴했나?")
        self.assertEqual(without_game_callouts("발굴 배신 아씨"), ("아씨", 1))
        self.assertEqual(without_game_callouts("화물이 이동 중이야"), ("", 1))
        self.assertEqual(without_game_callouts("내가 화물 밀게"), ("내가 화물 밀게", 0))

    def test_excluding_and_restoring_updates_the_exported_file(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            cue = {"id": "test", "start": 2.5, "end": 3.5, "text": "직접 고칠 문장"}
            (root/"caption-review.json").write_text(json.dumps({"origin":"capcut","rows":[cue],"cues":[cue]}))
            project = SimpleNamespace(report_path=root/"rough-cut.json")
            save_correction(project, "test", "수정 자막?")
            output = root/"reviewed-captions.srt"
            self.assertIn("수정 자막?", output.read_text())
            set_caption_excluded(project, "test", True)
            self.assertEqual(output.read_text(), "")
            set_caption_excluded(project, "test", False)
            self.assertIn("수정 자막?", output.read_text())
