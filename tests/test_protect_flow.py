import unittest

from flow_budget import prioritize
from protect_flow import protect_candidates


class ProtectFlowTests(unittest.TestCase):
    def test_flow_context_never_becomes_a_donor(self):
        edges = [{"scene_start": 8, "scene_end": 19}, {"scene_start": 55, "scene_end": 59}]
        zones = [[0, 45], [51, 100]]
        protected = protect_candidates(edges, zones, 0)
        self.assertEqual(protected, [[8,19],[55,59]])
        _, moves = prioritize([[0,40],[45,100]], [[0,100]], [35,50], [], protected,
                              [(0,45,.2),(45,100,.8)], .10)
        self.assertEqual(moves[0]["added"], [[40,45]])
        self.assertEqual(moves[0]["removed"], [[0,5]])

    def test_padding_does_not_cross_match_edges(self):
        edges = [{"scene_start": 10, "scene_end": 17}, {"scene_start": 38, "scene_end": 42}]
        self.assertEqual(protect_candidates(edges, [[10,20],[35,45]], 6), [[10,20],[35,45]])
