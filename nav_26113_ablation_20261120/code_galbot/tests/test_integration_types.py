import json
import unittest
import numpy as np
from spatialvln.runner import enrich


class PolicyBoundaryTest(unittest.TestCase):
    def test_numpy_odometry_produces_json_safe_policy_candidates(self):
        evidence={"views":[{"view_index":0,"description":"A hallway"}]}
        candidate={"id":"wp0","bearing":0.0,"distance":1.0,"view_index":0}
        result=enrich([candidate],evidence,np.zeros(3),0.0,[np.array([0,0,-1])],[])
        self.assertEqual(result[0]["visited_count"],1)
        self.assertIs(type(result[0]["visited_count"]),int)
        self.assertEqual(json.loads(json.dumps(result)),result)


if __name__ == "__main__":
    unittest.main()
