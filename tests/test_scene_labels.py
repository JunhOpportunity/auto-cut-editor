import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from review_server import ReviewProject, read_decisions, save_decision, scene_labels, timeline_overview
from scene_rank import feedback_target, fit_scene


class SceneLabelsTests(unittest.TestCase):
    def test_boundary_roundtrip_and_timeline(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = {"id":"r", "group":"priority", "start":10, "end":20, "reasons":["objective_flow"]}
            project=ReviewProject("p","p",root/"rough-cut.json",root/"clip.mp4",
                                  root/"review-decisions.json",30,[item],True)
            save_decision(project, "r", "boundary", [12,23])
            decisions=read_decisions(project)
            self.assertEqual(decisions["r"]["adjusted_seconds"],[12,23])
            self.assertEqual(timeline_overview(project,decisions)["kept"],[[0,10],[12,30]])
            on_disk=json.loads(project.decision_path.read_bytes())["training_labels"]
            self.assertEqual(on_disk,scene_labels(project,decisions))
            self.assertEqual(on_disk["labels"][0]["original_seconds"],[10,20])
            self.assertEqual(on_disk["labels"][0]["kept"],[[12,23]])
            self.assertEqual(on_disk["labels"][0]["removed"],[[10,12]])
            with self.assertRaises(ValueError):
                save_decision(project, "r", "boundary", [21,24])
            self.assertEqual(read_decisions(project),decisions)
            save_decision(project,"r",None)
            self.assertEqual(scene_labels(project,read_decisions(project))["labels"],[])

    def test_explicit_feedback_changes_only_the_allowed_match(self):
        labels=[{"kept":[[8,12]],"removed":[[2,4],[33,40]]}]
        self.assertEqual(feedback_target([[0,10]],labels,[[0,11]]),[[0,2],[4,11]])

    def test_rejects_holdout_before_opening_manual_labels(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            video=root/"verification.mp4"
            features=root/"features.json"
            features.write_text(json.dumps({"video":str(video)}))
            hud=root/"hud.json"
            hud.write_text("[]")
            manifest=root/"training.json"
            manifest.write_text(json.dumps([{"id":"held","features":str(features),"hud":str(hud)}]))
            with self.assertRaisesRegex(ValueError,"검증 원본"):
                fit_scene(manifest,{}, {},video)
