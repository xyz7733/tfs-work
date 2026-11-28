"""Independent checks of shape arithmetic, collision handling and archive coverage."""
import json
import unittest
from itertools import combinations, permutations

from research.free_gate_cost.audit_exact import REPORT, assess, audit, free_model, lattice_teacher


class ShapeTest(unittest.TestCase):
    def test_sums_agree_with_ordered_difference_test(self):
        # Different computation of the Sidon premise, including three-term progressions.
        for keys in combinations(range(9), 4):
            differences = [a - b for a, b in permutations(keys, 2)]
            result = assess([(k,) for k in keys], [(k,) for k in keys])
            self.assertEqual(result["sidon"], len(set(differences)) == len(differences))

    def test_repeated_and_distinct_consequents(self):
        shapes = [(1, 0), (1, 1), (2, 0), (4, 2)]
        for values, bound, minimum in [
            ([2, 2, 7, 7], 3, None),
            ([2, 2, 2, 2], 1, None),
            ([1, 2, 3, 4], 4, 4),
        ]:
            result = assess(shapes, [(v,) for v in values])
            self.assertTrue(result["sidon"])
            self.assertEqual(result["lower_bound"], bound)
            self.assertEqual(result["minimum"], minimum)

    def test_reducible_factor_and_duplicate_shapes(self):
        # (1 + z^3)(1 + z) and z^3(1 + z) reduce to a two-gate target.
        result = assess([(0,), (1,), (3,), (4,)], [(0,), (0,), (1,), (1,)])
        self.assertFalse(result["sidon"])
        self.assertIsNone(result["minimum"])
        self.assertFalse(assess([(0,), (0,)], [(0,), (1,)])["sidon"])

    def test_saved_free_parameters_and_shared_envelope(self):
        model = {
            "kind": "gaussian", "centers": [0.25, 0.5, 0.875], "widths": [1, 1, 1],
            "masses": [1, 0.1, 2], "coefficients": [[0, 0], [0, 1], [1, 0]],
        }
        result = free_model(model)
        self.assertEqual(result["minimum"], 3)
        self.assertEqual(result, free_model(dict(model, centers=[10.25, 10.5, 10.875])))
        with self.assertRaises(ValueError):
            free_model(dict(model, widths=[1, 0, 1]))
        with self.assertRaises(ValueError):
            free_model(dict(model, masses=[1, -1, 1]))

    def test_denominator_scales_and_sparse_numerators(self):
        inputs = {
            "denominator": {"0": "1", "1": "3", "3": "2"},
            "dictionary": [0, 1, 3], "numerators": [{"0": "1", "1": "3"}, {"3": "5/3"}],
        }
        result = lattice_teacher({"input": inputs})
        self.assertEqual(result["lower_bound"], 2)
        self.assertIsNone(result["minimum"])

    def test_close_sums_are_distinguished_after_binary64_import(self):
        large = float(2**53)
        centers = [large, large + 2, large + 8]
        self.assertEqual(centers[0] + centers[0], centers[0] + centers[1])
        result = free_model({
            "kind": "gaussian", "centers": centers, "widths": [1, 1, 1],
            "masses": None, "coefficients": [[0], [1], [2]],
        })
        self.assertEqual(result["distinct_pair_sums"], 6)
        self.assertEqual(result["minimum"], 3)


class ArchiveTest(unittest.TestCase):
    def test_individual_archived_models_and_lattice_exceptions(self):
        report = audit()
        self.assertEqual(report, json.loads(REPORT.read_bytes()))
        free = report["free_models"]
        self.assertEqual((free["distinct_propellers"], free["distinct_runs"], free["distinct_folds"]), (30, 87, 435))
        self.assertEqual(set(free["by_rule_count"]), {"2", "3", "4", "6"})
        for k, row in free["by_rule_count"].items():
            n = int(k)
            self.assertEqual(row["models"], 435)
            self.assertEqual(row["unrestricted_minimum_equals_rule_count"], 435)
            self.assertEqual(row["distinct_pair_sums_histogram"], {str(n * (n + 1) // 2): 435})
        teacher = report["lattice_teachers"]["by_rule_count"]["12"]
        self.assertEqual(teacher["models"], 585)
        self.assertEqual(teacher["all_consequents_distinct"], 585)
        self.assertEqual(teacher["distinct_pair_sums_histogram"], {"23": 585})
        self.assertEqual(teacher["unrestricted_minimum_equals_rule_count"], 0)


if __name__ == "__main__":
    unittest.main()
