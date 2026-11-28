import copy
import json
import unittest
from fractions import Fraction

import numpy as np

from research.free_gate_cost import tri_search as search
from research.shared_budget import core


class TriangleCertificates(unittest.TestCase):
    @staticmethod
    def saved(case_id):
        return json.loads((search.HERE / f"triangle_candidates_{case_id}.json").read_bytes())

    def test_complete_partition_replays_for_both_teachers(self):
        for case in search.CASES:
            with self.subTest(case=case):
                record = self.saved(case)
                self.assertLess(search.replay(case, record), 0.01)
                model = record["witness"]["model"]
                self.assertTrue(all(0 < Fraction(w) <= 1 for w in model["weights"]))
                self.assertEqual(len({core.fingerprint(s) for s in model["shapes"]}), 3)

    def test_incomplete_cover_and_swapped_teacher_fail(self):
        case = search.CASES[0]
        original = self.saved(case)
        altered = copy.deepcopy(original)
        altered["witness"]["certificate"]["leaves"].pop()
        with self.assertRaisesRegex(ValueError, "full domain"):
            search.replay(case, altered)
        with self.assertRaisesRegex(ValueError, "source differ"):
            search.replay(search.CASES[1], original)

    def test_quadratic_score_to_native_gaussian_conversion(self):
        p = np.array([0.5, -2, 0.3, -0.7, 1.1, -0.2, 1.2, 3.5, 0, 0.8, -4, 6])
        scales = ["3/7", "7/13"]
        model = search.native_model(p, scales)
        x = np.linspace(0, 1, 33)
        expected = search.fitted_values(p, search.basis(x))
        actual = search.teacher_values({"teacher": model, "scales": scales}, x)
        np.testing.assert_allclose(expected, actual, atol=1e-13, rtol=1e-13)


if __name__ == "__main__":
    unittest.main()
