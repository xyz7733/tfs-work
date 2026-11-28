"""Geometry edge cases and complete replay against the frozen report."""
import json
from fractions import Fraction

from research.free_gate_cost import three_point
from research.shared_budget.core import ball


def test_known_triangle_in_linf():
    values = [[ball(x), ball(y)] for x, y in ((0, 0), (2, 0), (0, 1))]
    joint, scalar = three_point.geometric_lower_bounds(values)
    assert joint == Fraction(1, 3)
    assert scalar == [1, Fraction(1, 2)]


def test_degenerate_line_and_point():
    for coords in (((0, 0), (1, 2), (2, 4)), ((7, 3), (7, 3), (7, 3))):
        values = [[ball(x), ball(y)] for x, y in coords]
        assert three_point.geometric_lower_bounds(values)[0] == 0


def test_frozen_certificates():
    report = three_point.build_report()
    assert json.loads(three_point.REPORT.read_bytes()) == report
    for case in report["cases"]:
        assert case["unrestricted_zero_order_gaussian_minima_joint_and_scalars"] == [3, 2, 2]
    for case in report["additional_bounds"]:
        assert case["free_gaussian_rule_count_intervals_joint_and_scalars"] == [[3, 4], [2, 3], [2, 3]]
