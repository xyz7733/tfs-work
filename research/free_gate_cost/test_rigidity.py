import json
import unittest
from itertools import combinations

from research.free_gate_cost.rigidity import REPORT, assess, audit, chord_direction


class RigidityTest(unittest.TestCase):
    def test_chords_are_unoriented_and_dimension_independent(self):
        self.assertEqual(chord_direction((0, 2, -3)), chord_direction((0, -4, 6)))
        self.assertNotEqual(chord_direction((0, 1, 1)), chord_direction((0, 1, 0)))
        self.assertIsNone(chord_direction((0, 0)))

    def test_consequent_geometry_and_shape_conditions_are_independent(self):
        triangle = [(0, 0), (0, 2), (1, 0)]
        self.assertEqual(assess([(10,), (11,), (13,)], triangle), (True, True))
        self.assertEqual(assess([(10,), (11,), (12,)], triangle), (False, True))
        self.assertEqual(assess([(10,), (11,), (13,)], [(0,), (1,), (2,)]), (True, False))
        self.assertEqual(assess([(10,), (11,)], [(0, 0), (0, 0)]), (True, False))

    def test_minimal_equivalent_table_has_one_singleton_and_no_triples(self):
        teacher = [0, 1, 4, 6]  # distinct positive differences 1 through 6
        permutation = [2, 0, 3, 1]
        competitor = [teacher[i] + 9 for i in permutation]
        columns = [[i + j for i in teacher] for j in competitor]
        flat = [x for col in columns for x in col]
        for j, col in enumerate(columns):
            self.assertEqual([i for i, x in enumerate(col) if flat.count(x) == 1], [permutation[j]])
            self.assertTrue(all(flat.count(x) in (1, 2) for x in col))
        for j, k in combinations(range(len(columns)), 2):
            self.assertEqual(set(columns[j]) & set(columns[k]), {columns[j][permutation[k]]})

    def test_frozen_archive(self):
        result = audit()
        self.assertEqual(result, json.loads(REPORT.read_bytes()))
        self.assertEqual(result["source_files"], 30)
        self.assertEqual(result["selected_fold_models"], 1740)
        self.assertEqual(result["distinct_shape_and_consequent_tuples"], 1740)
        self.assertEqual(set(result["by_rule_count"]), {"2", "3", "4", "6"})
        for row in result["by_rule_count"].values():
            self.assertEqual(row["models"], 435)
            self.assertEqual(row["all_rigidity_hypotheses_satisfied"], 435)


if __name__ == "__main__":
    unittest.main()
