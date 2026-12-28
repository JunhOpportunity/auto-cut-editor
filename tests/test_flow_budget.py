import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from flow_budget import prioritize
from review_server import ReviewProject, budget_export_input, budget_preview, timeline_overview


class FlowBudgetTests(unittest.TestCase):
    def test_priority_adds_whole_scene_and_preserves_length(self):
        prior = [[0, 35], [41, 80]]
        new, changes = prioritize(prior, [[0,100]], [31,45], [], [[5,20]],
                                  [(0,35,.2),(35,100,.8)], .10)
        self.assertEqual(new, [[5,79]])
        self.assertEqual(changes[0]["added"], [[35,41]])
        self.assertEqual(changes[0]["removed"], [[0,5],[79,80]])

    def test_priority_respects_exclusion_and_maximum_transfer(self):
        with self.assertRaisesRegex(ValueError, "제외 조건"):
            prioritize([[0,35],[41,80]],[[0,100]],[31,45],[[37,39]],[],[],.10)
        with self.assertRaisesRegex(ValueError, "교체 한도"):
            prioritize([[0,35],[41,80]],[[0,100]],[31,45],[],[],[],.03)

    def test_preview_and_export_use_same_source_intervals(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary).resolve()
            src=root/"game.mp4"
            project=ReviewProject("game","game",root/"rough-cut.json",src,root/"decisions.json",400,[
                dict(id="flow",group="priority",start=140,end=161,reasons=["objective_flow"]),
                dict(id="gap",group="exclude",start=149,end=152,reasons=[]),
            ],True)
            project.budget_path.write_text(json.dumps(dict(video=str(src),zones=[[0,400]],hard=[],
                protected=[[10,40]],scored=[[0,149,.2],[149,400,.8]],fraction=.05)))
            plan=budget_preview(project,"flow",{})
            self.assertEqual(plan["duration_seconds"],397)
            self.assertEqual(timeline_overview(budget_export_input(project,plan),{})["kept"],plan["kept"])
            with self.assertRaisesRegex(ValueError,"제외 조건"):
                budget_preview(project,"flow",{"gap":{"decision":"cut"}})
