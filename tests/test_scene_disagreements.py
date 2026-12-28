import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from review_server import ReviewProject, make_items, read_decisions, save_decision, timeline_overview
from scene_disagreements import boundary_pairs, candidate_parts
from scene_rank import notes_for_source


class SceneDisagreementTests(unittest.TestCase):
    def test_boundary_must_not_include_another_scene(self):
        self.assertEqual(boundary_pairs([[10, 30]], [[8, 29]]), [[8, 30]])
        self.assertEqual(boundary_pairs([[7, 9], [10, 30]], [[8, 29]]), [])
        self.assertEqual(candidate_parts([[10, 30], [35, 38]], [[8, 29], [45, 50]]), [
            ("boundary_difference", 8, 30), ("manual_only", 35, 38), ("model_only", 45, 50),
        ])
        self.assertEqual(candidate_parts([[10, 30]], [], policy_loss=True), [("policy_loss", 10, 30)])

    def test_queue_preserves_priority_and_saves_feedback_for_training(self):
        report = {"duration_seconds": 60, "review_only": True, "model_kept": [[25, 40]],
                  "review_candidates": [
                      {"kind": "boundary_difference", "direction": "boundary_difference",
                       "start_seconds": 25, "end_seconds": 44, "model_score": .5},
                      {"kind": "manual_only", "direction": "manual_only",
                       "start_seconds": 10, "end_seconds": 15, "model_score": .9},
                  ]}
        items = make_items(report, [[25, 44], [10, 15]])
        self.assertEqual([item["start"] for item in items], [25, 10])
        self.assertEqual(items[0]["model_kept_seconds"], 15)
        self.assertEqual(items[0]["capcut_kept_seconds"], 19)
        self.assertEqual(items[1]["model_kept"], [])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            project = ReviewProject("test", "test", root / "rough-cut.json", root / "clip.mp4",
                                    root / "feedback.json", 60, items, True, review_only=True)
            save_decision(project, items[0]["id"], "boundary", [24, 43])
            self.assertIsNone(timeline_overview(project, read_decisions(project)))
            labels = notes_for_source({"review_labels": [str(root / "old.json"), str(project.decision_path)]},
                                      project.video)
            self.assertEqual(labels[0]["review_kind"], "boundary_difference")
            self.assertEqual(labels[0]["kept"], [[24, 43]])
            self.assertEqual(labels[0]["removed"], [[43, 44]])
