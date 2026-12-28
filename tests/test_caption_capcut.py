import json
import unittest

from caption_capcut import replace_captions, text_payload


class CaptionCapCutTests(unittest.TestCase):
    def setUp(self):
        self.draft = {
            "tracks": [
                {"type": "video", "segments": [{"material_id":"movie","effect":"keep"}]},
                {"type": "text", "segments": [
                    {"id":"1","material_id":"sub","target_timerange":{"start":0,"duration":10}},
                    {"id":"2","material_id":"sub","target_timerange":{"start":10,"duration":10}},
                    {"id":"3","material_id":"title","target_timerange":{"start":0,"duration":25}},
                ]},
            ],
            "materials": {"videos":[{"id":"movie"}],"texts":[
                {"id":"sub","type":"subtitle","content":'{"text":"원문","styles":[{"range":[0,2]}]}'},
                {"id":"title","type":"text","content":'{"text":"제목"}'},
            ]},
        }

    def test_replace_only_caption_segments_and_allocate_style_to_new_text(self):
        result, changed, removed = replace_captions(self.draft,{(0,10,"원문"):"새 문장?",(10,10,"원문"):""})
        self.assertEqual((changed,removed),(1,1))
        self.assertEqual(result["tracks"][0],self.draft["tracks"][0])
        self.assertEqual(result["materials"]["videos"], self.draft["materials"]["videos"])
        self.assertEqual(result["tracks"][1]["segments"][-1],self.draft["tracks"][1]["segments"][-1])
        self.assertEqual(len(self.draft["tracks"][1]["segments"]),3)
        subtitle = next(t for t in result["materials"]["texts"] if t["type"]=="subtitle")
        self.assertEqual(json.loads(subtitle["content"])["styles"][0]["range"],[0,5])

    def test_refuses_stale_caption_times(self):
        with self.assertRaisesRegex(ValueError,"검토한 버전"):
            replace_captions(self.draft,{(0,9,"원문"):"수정"})

    def test_preserves_style_boundaries_when_text_has_utf16_symbols(self):
        result = text_payload({"text":"글😊","styles":[{"range":[0,3],"size":10}]},"말?")
        self.assertEqual(result["styles"],[{"range":[0,2],"size":10}])
