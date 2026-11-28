"""Tests of the compactified two-rule exclusion replay."""
import copy
import json
import unittest
from fractions import Fraction as Q

from flint import ctx

from . import lower_B_scalar as proof


class ScalarCertificates(unittest.TestCase):
    def test_circuits_annihilate_quadratics(self):
        for indices in ([0, 1, 2, 3], [1, 4, 7, 18], [0, 14, 16, 24]):
            weights = proof.circuit_weights(indices)
            for degree in range(3):
                self.assertEqual(sum(w * i**degree for w, i in zip(weights, indices)), 0)

    def test_quadratic_limit_cannot_be_excluded(self):
        # At p=q=0, H is the identity. This symmetric quadratic fits one
        # parameter corner, so a certificate over the whole square must fail.
        values = [[Q(i*i, 16), Q(i*i, 16)] for i in range(4)]
        with ctx.workprec(192):
            for sign in (-1, 1):
                with self.assertRaisesRegex(ValueError, "strict separation"):
                    proof.check_cover(values, [["", [0,1,2,3], sign]])

    def test_tampering_rejected(self):
        case = json.loads(proof.REPORT.read_bytes())["cases"][1]
        problem, _ = proof.archived_problem(case["id"])
        with ctx.workprec(192):
            bounds = proof.normalized_envelopes(proof.scalar_problem(problem, 0))
            leaves = case["outputs"][0]["exclusion_leaves"]
            with self.assertRaisesRegex(ValueError, "cover"):
                proof.check_cover(bounds, leaves[:-1])
            changed = copy.deepcopy(leaves)
            changed[0][2] *= -1
            with self.assertRaises(ValueError):
                proof.check_cover(bounds, changed)


if __name__ == "__main__":
    unittest.main()
