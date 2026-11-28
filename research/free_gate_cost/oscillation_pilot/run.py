"""Certified sign-change lower bounds for Gaussian TS rule counts."""

from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np
from flint import ctx

from research.free_gate_cost.revision import common
from research.shared_budget import core


PRECISION = 192
UIUC_GRID = 1025
DIRECTION_DENOMINATOR = 32


def check_witness(points, signs, values_at, direction, threshold, epsilon):
    """Replay strict alternation against Arb enclosures at ordered exact inputs."""
    if len(points) != len(signs) or not points or any(a >= b for a, b in zip(points, points[1:])):
        raise ValueError("A nonempty ordered witness is required")
    if signs[0] not in (-1, 1) or any(b != -a for a, b in zip(signs, signs[1:])):
        raise ValueError("Witness signs must alternate")
    if sum(map(abs, direction)) != 1:
        raise ValueError("Projection must have unit L1 norm")
    with ctx.workprec(PRECISION):
        margins = []
        for point, sign in zip(points, signs):
            projected = sum(core.ball(a) * value for a, value in zip(direction, values_at(point)))
            margin = core.lower(sign * (projected - core.ball(threshold)))
            if margin <= epsilon:
                return None
            margins.append(margin)
    return {
        "direction": direction,
        "threshold": threshold,
        "points": points,
        "signs": signs,
        "strict_margin_lower": min(margins),
        "rule_count_lower": 1 + (len(points) // 2),
        "affine_rule_count_lower": (len(points) + 1) // 2,
    }


def teacher_values(problem):
    def values_at(x):
        values = core.model_value(problem["teacher"], [x])
        return [v / core.ball(s) for v, s in zip(values, problem["scales"])]

    return values_at


def scan_projection(points, projected, values_at, direction, epsilon):
    """Find sampled alternations in floating point and replay the proposed witness."""
    delta = np.diff(projected)
    turning = ((delta[:-1] >= 0) & (delta[1:] <= 0)) | ((delta[:-1] <= 0) & (delta[1:] >= 0))
    turning &= (delta[:-1] != 0) | (delta[1:] != 0)
    extrema = np.r_[0, np.flatnonzero(turning) + 1, len(points) - 1]
    values = projected[extrema]
    radius = float(epsilon)
    thresholds = np.unique(np.r_[values - radius, values + radius])
    best = None
    for left, right in zip(thresholds, thresholds[1:]):
        midpoint = (left + right) / 2
        distance = values - midpoint
        active = np.flatnonzero(np.abs(distance) > radius)
        if len(active) == 0:
            continue
        signs = np.sign(distance[active]).astype(int)
        keep = np.r_[True, signs[1:] != signs[:-1]]
        selected = active[keep]
        if best is not None and len(selected) <= len(best["points"]):
            continue
        result = check_witness(
            [points[i] for i in extrema[selected]], signs[keep].tolist(), values_at,
            direction, Fraction(str(midpoint)), epsilon,
        )
        if result is not None:
            best = result
    return best


def scan_uiuc(case, epsilon, measured=False):
    problem = common.problem_at(case, epsilon)
    if measured:
        scaled_rows = {
            common.normalized_input(case, row[0]): [
                y / Fraction(s) for y, s in zip(row[1:3], problem["scales"])
            ]
            for row in common.raw_rows(case)
        }
        points = sorted(scaled_rows)
        samples = np.array([[float(v) for v in scaled_rows[x]] for x in points])

        def values_at(x):
            return list(map(core.ball, scaled_rows[x]))
    else:
        left, right = map(Fraction, problem["box"][0])
        points = [left + (right - left) * Fraction(i, UIUC_GRID - 1) for i in range(UIUC_GRID)]
        samples = common.teacher_scaled(problem, list(map(float, points)))
        values_at = teacher_values(problem)

    thrust = (Fraction(1), Fraction(0))
    power = (Fraction(0), Fraction(1))
    mixed = [
        (Fraction(i, DIRECTION_DENOMINATOR), sign * Fraction(DIRECTION_DENOMINATOR - i, DIRECTION_DENOMINATOR))
        for i in range(1, DIRECTION_DENOMINATOR)
        for sign in (-1, 1)
    ]
    all_projections = [
        scan_projection(points, samples @ np.array(direction, dtype=float), values_at, direction, epsilon)
        for direction in [thrust, power, *mixed]
    ]
    valid = [w for w in all_projections if w is not None]
    joint = max(valid, key=lambda w: len(w["points"])) if valid else None
    witnesses = [joint, *all_projections[:2]]
    return {
        "sample_count": len(points),
        "witnesses_joint_thrust_power": witnesses,
        "lower_bounds_joint_thrust_power": [w["rule_count_lower"] if w else 1 for w in witnesses],
        "affine_lower_bounds_joint_thrust_power": [w["affine_rule_count_lower"] if w else 1 for w in witnesses],
    }


def synthetic_case(count):
    # Each secondary output of a narrow rule remains at the broad rule's zero level.
    model = core.validate_model({
        "dimension": 1,
        "shapes": [{"center": ["0"], "precision": [["2"]]}] + [
            {"center": [str(Fraction(i, count))], "precision": [[str(128 * count**2)]]}
            for i in range(1, count)
        ],
        "weights": ["1"] + ["4"] * (count - 1),
        "consequents": [["0", "0"]] + [["-1", "0"] if i % 2 else ["0", "-1"] for i in range(1, count)],
    })
    extra_weight = Fraction(1, 1000)
    teacher = core.validate_model(dict(
        model,
        shapes=model["shapes"] + [{"center": ["1/7"], "precision": [["8"]]}],
        weights=model["weights"] + [str(extra_weight)],
        consequents=model["consequents"] + [["0", "0"]],
    ))
    problem = core.validate_problem({
        "schema_version": 1, "teacher": teacher, "dictionary": model["shapes"],
        "box": [["0", "1"]], "scales": ["1", "1"], "tolerance": "0.01",
    })
    with ctx.workprec(PRECISION):
        extra_error = core.ball(1).exp() * core.ball(extra_weight)
        scalar_error = extra_error + 4 * (count - 1) * core.ball(-15).exp()
        upper_errors = [core.upper(extra_error), core.upper(scalar_error), core.upper(scalar_error)]

    values_at = teacher_values(problem)
    groups = [list(range(1, count)), list(range(1, count, 2)), list(range(2, count, 2))]
    directions = [(Fraction(1, 2), Fraction(1, 2)), (Fraction(1), Fraction(0)), (Fraction(0), Fraction(1))]
    thresholds = [Fraction(-1, 4), Fraction(-1, 2), Fraction(-1, 2)]
    upper_counts = [len(g) + 1 for g in groups]
    levels = {}
    for epsilon in map(Fraction, ("0.01", "0.02", "0.05", "0.10")):
        witnesses = []
        for groups_indices, direction, threshold, upper_count, upper_error in zip(
            groups, directions, thresholds, upper_counts, upper_errors,
        ):
            points = [Fraction(0)]
            for i in groups_indices:
                points.extend([Fraction(i, count), Fraction(2 * i + 1, 2 * count)])
            signs = [1 if i % 2 == 0 else -1 for i in range(len(points))]
            witness = check_witness(points, signs, values_at, direction, threshold, epsilon)
            if (witness is None or witness["rule_count_lower"] != upper_count
                    or witness["affine_rule_count_lower"] != upper_count or upper_error > epsilon):
                raise ArithmeticError(f"Failed to certify synthetic {count}-rule case at {epsilon}")
            witnesses.append(witness)
        levels[str(epsilon)] = {
            "minima_joint_first_second": upper_counts,
            "shared_surplus": upper_counts[0] - max(upper_counts[1:]),
            "witnesses_joint_first_second": witnesses,
        }
    return {
        "teacher": teacher,
        "matching_upper_model": model,
        "matching_scalar_rule_indices": [[0, *groups[1]], [0, *groups[2]]],
        "continuous_error_upper_joint_first_second": upper_errors,
        "levels": levels,
    }


def affine_case(count):
    """One broad ramp, then separated narrow dips, attains the affine sign cap."""
    centers = [Fraction(1, 2) + Fraction(i, 2 * count) for i in range(1, count)]
    narrow = [{"center": [str(x)], "precision": [[str(512 * count**2)]]} for x in centers]
    broad = {"center": ["0"], "precision": [["2"]]}
    # The two auxiliary outputs give the broad activation and negative narrow sum.
    firing_model = core.validate_model({
        "dimension": 1, "shapes": [broad, *narrow], "weights": ["1"] + ["4"] * (count - 1),
        "consequents": [["1", "0"]] + [["0", "-1"]] * (count - 1),
    })

    def values_at(x):
        broad_value, narrow_value = core.model_value(firing_model, [x])
        return [core.ball(x - Fraction(1, 4)) * broad_value + narrow_value]

    points = [Fraction(0), Fraction(1, 2)]
    for center in centers:
        points.extend([center, center + Fraction(1, 4 * count)])
    signs = [-1 if i % 2 == 0 else 1 for i in range(len(points))]
    step = Fraction(1, 100)
    offset = step / 2
    singleton = core.validate_model({
        "dimension": 1,
        "shapes": [{"center": [str(x)], "precision": [["2"]]} for x in [offset, -offset]] + narrow,
        "weights": ["1/2", "1/2"] + ["4"] * (count - 1),
        "consequents": [[str(s / step - Fraction(1, 4))] for s in (1, -1)] + [["-1"]] * (count - 1),
    })
    with ctx.workprec(PRECISION):
        t = core.ball(step)
        factor = (-(t * t) / 4).exp()
        denominator_error = t.cosh() - 1 + (1 - factor)
        numerator_error = t.sinh() / t - 1 + (1 - factor) + denominator_error / 4
        singleton_error = core.upper((denominator_error + numerator_error) / factor)

    levels = {}
    for epsilon in map(Fraction, ("0.01", "0.02", "0.05", "0.10")):
        witness = check_witness(points, signs, values_at, (Fraction(1),), Fraction(0), epsilon)
        if (witness is None or witness["affine_rule_count_lower"] != count
                or witness["rule_count_lower"] != len(singleton["shapes"]) or singleton_error > epsilon):
            raise ArithmeticError(f"Failed to certify the first-order control with {count} rules at {epsilon}")
        levels[str(epsilon)] = {
            "minimum_affine": count,
            "minimum_singleton": len(singleton["shapes"]),
            "witness": witness,
        }
    return {
        "teacher_shapes": firing_model["shapes"],
        "teacher_weights": firing_model["weights"],
        "teacher_affine_consequents_intercept_slope": [["-1/4", "1"]] + [["-1", "0"]] * (count - 1),
        "matching_singleton_model": singleton,
        "continuous_error_upper_singleton": singleton_error,
        "levels": levels,
    }


def run(out):
    census = common.census_rows()
    report = {
        "schema_version": 1,
        "arb_precision_bits": PRECISION,
        "uiuc_cases_sha256": common.sha256_file(common.FULL / "cases.json"),
        "uiuc_census_sha256": common.sha256_file(common.CENSUS),
        "uiuc_projection_denominator": DIRECTION_DENOMINATOR,
        "uiuc": [],
        "synthetic": {str(count): synthetic_case(count) for count in (4, 6, 8)},
        "affine_controls": {str(count): affine_case(count) for count in (3, 5, 7)},
    }
    for case in common.load_cases():
        for level in common.LEVELS:
            teacher = scan_uiuc(case, Fraction(level))
            measured = scan_uiuc(case, Fraction(level), measured=True)
            minima = census[case["id"], level]["free_minima_joint_thrust_power"]
            if any(a > b for a, b in zip(teacher["lower_bounds_joint_thrust_power"], minima)):
                raise ArithmeticError(f"Oscillation lower bound conflicts with census for {case['id']}, {level}")
            report["uiuc"].append({
                "curve": case["id"], "tolerance": level, "existing_teacher_minima_joint_thrust_power": minima,
                "teacher": teacher, "measured": measured,
            })
    common.write_json(out, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Path for the new JSON report")
    args = parser.parse_args()
    result = run(args.out)
    for row in result["uiuc"]:
        print(row["curve"][:7], row["tolerance"], row["existing_teacher_minima_joint_thrust_power"],
              row["teacher"]["lower_bounds_joint_thrust_power"], row["measured"]["lower_bounds_joint_thrust_power"])
