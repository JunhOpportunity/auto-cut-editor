import unittest

from objective_flow import choose_bridges, flow_edges, select_flow


def edge(start, end, match, progress=.6):
    return dict(start=start,end=end,match=match,activity_before=.7,activity_inside=.4,
                activity_after=.7,objective_hud=.9,objective_progress=progress)


class ObjectiveFlowTests(unittest.TestCase):
    def test_connects_both_flanks_without_crossing_a_protected_cut(self):
        timeline=[[0,100]]
        prior=[[0,25],[40,55],[60,95]]
        motion=[(0,100,.65)]
        normal=flow_edges(timeline,prior,[],motion,[],30)
        self.assertEqual([(e["start"],e["end"]) for e in normal],[(25,40),(55,60)])
        blocked=flow_edges(timeline,prior,[[33,35]],motion,[],30)
        self.assertEqual([(e["start"],e["end"]) for e in blocked],[(55,60)])

    def test_budget_adds_only_complete_bridges(self):
        a,b=edge(10,22.5,1),edge(40,46.2,2)
        self.assertEqual(choose_bridges([a,b],18,"objective"),[a])
        self.assertEqual(choose_bridges([a,b],20,"objective"),[a,b])

    def test_long_candidate_can_stay_in_review_only(self):
        important=edge(5,27,1)
        needed=edge(100,140,2)
        picked=select_flow([important,needed,edge(150,155,2)],30,18,"objective","objective",1)
        self.assertEqual(picked,[important,edge(150,155,2)])

    def test_no_progress_long_gap_is_never_automatically_joined(self):
        low=edge(5,30,1,progress=0)
        self.assertEqual(select_flow([low],40,18,"objective","objective",1),[])
