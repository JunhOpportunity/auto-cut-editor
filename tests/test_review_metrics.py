import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from review_metrics import overview, save_time
from review_server import ReviewProject
from style_model import write
from web_captions import save_correction


class ReviewMetricsTests(unittest.TestCase):
    def test_cut_delta_against_automatic_cut_and_idempotent_time(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            items = [{"id":"omitted","group":"exclude","start":10,"end":15},
                     {"id":"kept","group":"priority","start":25,"end":28}]
            p = ReviewProject("demo","demo",root/"rough-cut.json",root/"source.mp4",
                              root/"review-decisions.json",60,items,False)
            result = overview(p,{"omitted":{"decision":"keep"},"kept":{"decision":"cut"}})
            self.assertEqual(result["cuts"],{"restored_seconds":5,"trimmed_seconds":3})
            self.assertEqual(save_time(p,"a"*32,"cut",17)["cut"],17)
            self.assertEqual(save_time(p,"a"*32,"cut",8)["cut"],17)
            self.assertEqual(save_time(p,"b"*32,"caption",3),{"cut":17,"caption":3})

    def test_caption_metrics_classify_choice_and_find_unflagged_edits(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            p = ReviewProject("demo","demo",root/"rough-cut.json",root/"source.mp4",
                              root/"review-decisions.json",60,[],False)
            rows = [{"id":"one","text":"원문","suggestions":["제안"],"flagged":True,"start":0,"end":1},
                    {"id":"two","text":"원문 2","suggestions":[],"flagged":False,"start":1,"end":2}]
            write(root/"caption-review.json",{"origin":"capcut","rows":rows[:1],"cues":rows,"all_rows":rows})
            save_correction(p,"one","제안")
            save_correction(p,"two","직접 수정")
            self.assertEqual(overview(p,{})["captions"],{
                "suggestion":1,"manual":1,"missed":1,"excluded":0,"legacy":0,
            })
